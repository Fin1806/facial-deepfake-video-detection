"""Face-swap video detector: web page and streamed CPU assessment endpoint."""
import asyncio
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from deepfake.bundle import MODEL_NAMES
from deepfake.names import GEND_REPO, GEND_REVISION  # noqa: F401 (used by tests)
from deepfake.service import (  # noqa: F401 (re-exported for tests and tools)
    ANALYSIS_LOCK, MAX_BYTES, MAX_SECONDS, ProgressCropper, assess, demo_bundle, read_bundle, runtime,
    validate_video, verdict, warm_up,
)

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
PROCESSING_ERROR = "The detector could not process the video right now. Try again."
log = logging.getLogger(__name__)


def ndjson(event):
    return (json.dumps(event) + "\n").encode()


async def receive_upload(request, path):
    bytes_read = 0
    with path.open("wb") as file:
        async for chunk in request.stream():
            bytes_read += len(chunk)
            if bytes_read > MAX_BYTES:
                raise HTTPException(413, "The MP4 exceeds 50 MB.")
            file.write(chunk)
    if not bytes_read:
        raise HTTPException(400, "The upload was empty. Choose the video again.")
    return bytes_read


def create_app(upload_parent=None):
    api = FastAPI(title="Face-swap video detector", docs_url=None, redoc_url=None)

    @api.post("/assess-video")
    async def assess_video(request: Request):
        """Stream newline-delimited JSON stages; the last line has stage "result" or "error"."""
        filename = request.headers.get("x-video-filename", "")
        if not filename.lower().endswith(".mp4"):
            raise HTTPException(400, "Choose an MP4 file.")
        if not (demo_bundle() / "demo.json").is_file():
            raise HTTPException(503, "The validated detector checkpoint is pending.")
        # Each request owns one temporary directory, including concurrent identical uploads.
        directory = TemporaryDirectory(prefix="face-swap-upload-", dir=upload_parent)
        path = Path(directory.name) / "upload.mp4"
        try:
            bytes_read = await receive_upload(request, path)
            details = await run_in_threadpool(validate_video, path)
        except ValueError as exc:
            directory.cleanup()
            raise HTTPException(400, str(exc)) from exc
        except BaseException:
            directory.cleanup()
            raise

        loop = asyncio.get_running_loop()
        events = asyncio.Queue()

        def emit(event):
            loop.call_soon_threadsafe(events.put_nowait, event)

        def work():
            # Runs to the end even if the client leaves, so the upload is always removed.
            try:
                final = {"stage": "result"} | assess(path, emit)
            except Exception:
                log.exception("Assessment failed")
                final = {"stage": "error", "detail": PROCESSING_ERROR}
            finally:
                directory.cleanup()
            emit(final)

        loop.run_in_executor(None, work)

        async def stream():
            yield ndjson({"stage": "received", "bytes": bytes_read})
            yield ndjson({"stage": "checked"} | details)
            while True:
                event = await events.get()
                yield ndjson(event)
                if event["stage"] in ("result", "error"):
                    break

        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @api.get("/model-info")
    async def model_info():
        """Name and threshold of the bundled detector, without loading it."""
        if not (demo_bundle() / "demo.json").is_file():
            return {"ready": False}
        try:
            config = read_bundle()
        except (KeyError, ValueError):
            return {"ready": False}
        models = [{"name": MODEL_NAMES.get(entry["model"], entry["model"]), "run": entry["run"],
                   "threshold": entry["threshold"], "main": entry["main"]} for entry in config["models"]]
        return {"ready": True, "models": models}

    @api.get("/", include_in_schema=False)
    async def page():
        return FileResponse(WEB / "index.html")

    api.mount("/static", StaticFiles(directory=WEB), name="static")
    return api


if __name__ == "__main__":
    import uvicorn

    if (demo_bundle() / "demo.json").is_file():
        Thread(target=warm_up, daemon=True).start()
    uvicorn.run(create_app(),
                host=os.getenv("HOST", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"),
                port=int(os.getenv("PORT", "7860")))
