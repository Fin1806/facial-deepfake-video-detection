"""Gradio interface and temporary CPU video assessment endpoint."""
from functools import lru_cache
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
import gradio as gr
from starlette.concurrency import run_in_threadpool

from deepfake.files import file_sha256, read_json
from deepfake.inference import configure_cpu, get_device, score_crops
from deepfake.models import GEND, GEND_REPO, GEND_REVISION, restore_model
from deepfake.video import DECODE_ERRORS, MIN_CROPS, FaceCropper, extract_frames, open_video

BASE = Path(__file__).resolve().parent
MAX_BYTES = 50_000_000
MAX_SECONDS = 60
ANALYSIS_LOCK = Lock()
log = logging.getLogger(__name__)


def validate_video(path):
    with path.open("rb") as file:
        header = file.read(12)
    if len(header) < 12 or header[4:8] != b"ftyp" or header[8:12] == b"qt  ":
        raise ValueError("Choose a valid MP4 video.")
    try:
        with open_video(path) as container:
            if not container.streams.video:
                raise ValueError("The file has no video track.")
            stream = container.streams.video[0]
            durations = []
            if stream.duration and stream.time_base:
                durations.append(float(stream.duration * stream.time_base))
            if container.duration:
                durations.append(container.duration / 1_000_000)
    except DECODE_ERRORS[:2] as exc:
        raise ValueError("The MP4 could not be opened. Try exporting it again.") from exc
    if not durations or max(durations) <= 0:
        raise ValueError("The video duration could not be verified.")
    if max(durations) > MAX_SECONDS:
        raise ValueError("Choose a video that is 60 seconds or shorter.")


def demo_bundle():
    return Path(os.environ.get("DEEPFAKE_DEMO_BUNDLE", BASE / "deployment")).resolve()


@lru_cache(maxsize=1)
def runtime():
    bundle = demo_bundle()
    config_file = bundle / "demo.json"
    if not config_file.is_file():
        raise FileNotFoundError(config_file)
    selected = read_json(config_file)
    if selected["model"] == GEND and selected["gend_base"] != f"{GEND_REPO}@{GEND_REVISION}":
        raise ValueError("Demo GenD base revision mismatch.")
    checkpoint = bundle / "model.pt" if selected["checkpoint"] else None
    if checkpoint and file_sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Demo checkpoint checksum mismatch.")
    if selected["model"] != GEND and checkpoint is None:
        raise ValueError("Demo CNN bundle must contain trained weights.")
    configure_cpu()
    cpu = get_device("cpu")
    model = restore_model(selected["model"], checkpoint)
    return model, selected, FaceCropper(cpu), cpu


def assess(path):
    with ANALYSIS_LOCK:
        model, config, cropper, device = runtime()
        started = perf_counter()
        crops, info = extract_frames(path, cropper)
        score = score_crops(model, config["model"], list(crops.values()), device, config["batch_size"])
        seconds = perf_counter() - started
    if score is None:
        result = "Unable to assess"
        status = f"Found {len(crops)} usable face frames. At least {MIN_CROPS} are required."
        if info["decode_error"] or info["decode_failures"]:
            status += " Some frames could not be decoded."
    else:
        result = "Likely face-swapped" if score >= config["threshold"] else "Likely authentic"
        status = f"Assessed {len(crops)} usable face frames."
    return {"result": result, "status": status, "score": score, "processing_seconds": seconds,
            "usable_crops": len(crops), "decode_failures": info["decode_failures"],
            "face_failures": info["face_failures"]}


def create_app(upload_parent=None):
    api = FastAPI()

    @api.post("/assess-video")
    async def assess_video(request: Request):
        filename = request.headers.get("x-video-filename", "")
        if not filename.lower().endswith(".mp4"):
            raise HTTPException(400, "Choose an MP4 file.")
        if not (demo_bundle() / "demo.json").is_file():
            raise HTTPException(503, "The validated detector checkpoint is pending.")
        # Each request owns one temporary directory, including concurrent identical uploads.
        with TemporaryDirectory(prefix="face-swap-upload-", dir=upload_parent) as directory:
            path = Path(directory) / "upload.mp4"
            bytes_read = 0
            with path.open("wb") as file:
                async for chunk in request.stream():
                    bytes_read += len(chunk)
                    if bytes_read > MAX_BYTES:
                        raise HTTPException(413, "The MP4 exceeds 50 MB.")
                    file.write(chunk)
            try:
                await run_in_threadpool(validate_video, path)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            try:
                return await run_in_threadpool(assess, path)
            except Exception as exc:
                log.exception("Assessment failed")
                raise HTTPException(503, "The detector could not process the video right now.") from exc

    assets = BASE / "web"
    with gr.Blocks(title="Face-swap video detector", css=(assets / "demo.css").read_text(encoding="utf-8-sig"),
                   js=(assets / "demo.js").read_text(encoding="utf-8-sig")) as demo:
        gr.HTML((assets / "demo.html").read_text(encoding="utf-8-sig"))
    return gr.mount_gradio_app(api, demo, path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1",
                port=int(os.getenv("PORT", "7860")))
