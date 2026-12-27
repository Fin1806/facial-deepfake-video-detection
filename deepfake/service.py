"""Video checks, model loading and scoring shared by the FastAPI app and the Streamlit app."""
from functools import lru_cache
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

from .bundle import MODEL_NAMES
from .files import file_sha256, read_json
from .inference import configure_cpu, frame_scores, get_device
from .models import restore_model
from .names import GEND, GEND_REPO, GEND_REVISION
from .sampling import sample_indices
from .video import DECODE_ERRORS, MAX_FRAMES, MIN_CROPS, FaceCropper, extract_frames, open_video, stream_frame_count

PROJECT = Path(__file__).resolve().parents[1]
MAX_BYTES = 50_000_000
MAX_SECONDS = 60
ANALYSIS_LOCK = Lock()
log = logging.getLogger(__name__)


def validate_video(path):
    """Check the upload is a decodable MP4 of at most MAX_SECONDS; return its duration and frame rate."""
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
            fps = float(stream.average_rate) if stream.average_rate else None
    except DECODE_ERRORS[:2] as exc:
        raise ValueError("The MP4 could not be opened. Try exporting it again.") from exc
    if not durations or max(durations) <= 0:
        raise ValueError("The video duration could not be verified.")
    if max(durations) > MAX_SECONDS:
        raise ValueError("Choose a video that is 60 seconds or shorter.")
    return {"seconds": round(max(durations), 2), "fps": round(fps, 2) if fps else None}


def demo_bundle():
    return Path(os.environ.get("DEEPFAKE_DEMO_BUNDLE", PROJECT / "deployment")).resolve()


def read_bundle(verify=False):
    """Read demo.json, refusing any model without a trained checkpoint; verify also checks the files."""
    bundle = demo_bundle()
    config = read_json(bundle / "demo.json")
    models = config.get("models") or []
    if not models or any(not entry.get("checkpoint") or not entry.get("file") for entry in models):
        # Only trained checkpoints may run, so the public GenD release can never answer in their place.
        raise ValueError("Every model in the demo bundle must name a trained checkpoint.")
    if sum(bool(entry.get("main")) for entry in models) != 1:
        raise ValueError("The demo bundle must mark exactly one main model.")
    if any(entry["model"] == GEND for entry in models) and config["gend_base"] != f"{GEND_REPO}@{GEND_REVISION}":
        raise ValueError("Demo GenD base revision mismatch.")
    if verify:
        for entry in models:
            if file_sha256(bundle / entry["file"]) != entry["checkpoint_sha256"]:
                raise ValueError(f"Demo checkpoint checksum mismatch: {entry['file']}")
    # The main model leads every list the app returns.
    config["models"] = sorted(models, key=lambda entry: not entry["main"])
    return config


@lru_cache(maxsize=1)
def runtime():
    config = read_bundle(verify=True)
    configure_cpu()
    cpu = get_device("cpu")
    detectors = [(entry, restore_model(entry["model"], demo_bundle() / entry["file"])) for entry in config["models"]]
    return detectors, config, FaceCropper(cpu), cpu


class ProgressCropper:
    """Wraps FaceCropper to report each sampled frame as it is searched for a face."""

    def __init__(self, cropper, total, emit):
        self.cropper, self.total, self.emit = cropper, total, emit
        self.done = self.found = 0

    def crop(self, bgr):
        face = self.cropper.crop(bgr)
        self.done += 1
        self.found += face is not None
        self.emit({"stage": "faces", "done": self.done, "total": self.total, "found": self.found})
        return face


def verdict(score, threshold):
    if score is None:
        return "Unable to assess"
    return "Likely face-swapped" if score >= threshold else "Likely authentic"


def assess(path, emit=lambda event: None):
    """Find the main face once, then score it with every bundled model. emit receives progress events."""
    if not ANALYSIS_LOCK.acquire(blocking=False):
        emit({"stage": "queued" if runtime.cache_info().currsize else "loading"})
        ANALYSIS_LOCK.acquire()
    try:
        if not runtime.cache_info().currsize:
            emit({"stage": "loading"})
        detectors, config, cropper, device = runtime()
        started = perf_counter()
        try:
            target = sample_indices(stream_frame_count(path), MAX_FRAMES) or None
        except DECODE_ERRORS:
            target = None
        progress = ProgressCropper(cropper, len(target) if target else MAX_FRAMES, emit)
        crops, info = extract_frames(path, progress, fixed_indices=target)
        face_seconds = perf_counter() - started
        models = []
        for position, (entry, model) in enumerate(detectors, start=1):
            name = MODEL_NAMES.get(entry["model"], entry["model"])
            scores, score, scored = [], None, perf_counter()
            if len(crops) >= MIN_CROPS:
                emit({"stage": "scoring", "faces": len(crops), "model": name, "index": position, "count": len(detectors)})
                per_frame = frame_scores(model, entry["model"], list(crops.values()), device, config["batch_size"])
                score, scores = per_frame.mean().item(), per_frame.tolist()
            models.append({"name": name, "run": entry["run"], "main": entry["main"], "threshold": entry["threshold"],
                           "score": score, "verdict": verdict(score, entry["threshold"]), "frame_scores": scores,
                           "seconds": perf_counter() - scored})
        seconds = perf_counter() - started
    finally:
        ANALYSIS_LOCK.release()
    main = models[0]
    if main["score"] is None:
        status = f"Found {len(crops)} usable face frames. At least {MIN_CROPS} are needed."
        if info["decode_error"] or info["decode_failures"]:
            status += " Some frames could not be decoded."
    else:
        side = "above" if main["verdict"] == "Likely face-swapped" else "below"
        status = f"The main face scored {side} {main['name']}'s threshold."
    return {"result": main["verdict"], "status": status, "score": main["score"], "threshold": main["threshold"],
            "frame_scores": main["frame_scores"], "frame_indices": [int(index) for index in crops],
            "sampled_frames": len(info["sample_indices"]), "usable_crops": len(crops),
            "decode_failures": info["decode_failures"], "face_failures": info["face_failures"],
            "processing_seconds": seconds, "face_seconds": face_seconds, "model": main["name"], "models": models,
            "agree": sum(entry["verdict"] == main["verdict"] for entry in models)}


def warm_up():
    """Load the detector in the background at startup so the first visitor doesn't wait for it."""
    with ANALYSIS_LOCK:
        try:
            runtime()
        except Exception:
            log.exception("The detector could not be loaded at startup")
