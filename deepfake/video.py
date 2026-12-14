"""Shared raw-video decoder, RetinaFace alignment and crop cache."""
import hashlib
from pathlib import Path
import subprocess
from threading import Lock
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image
import torch

from .files import file_sha256, read_json, write_json
from .sampling import sample_indices

MIN_CROPS = 8
MAX_FRAMES = 32
CACHE_VERSION = "retinaface-mobile-960-margin1.3-v1"
FACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                          [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
DECODE_ERRORS = (av.FFmpegError, OSError, ValueError)


def open_video(path):
    return av.open(str(path), options={"protocol_whitelist": "file,pipe"})


def stream_frame_count(path):
    with open_video(path) as container:
        if not container.streams.video:
            return 0
        stream = container.streams.video[0]
        return stream.frames or sum(1 for _ in container.decode(stream))


class FaceCropper:
    def __init__(self, device):
        from facexlib.detection import init_detection_model

        self.device = torch.device(device)
        weights_dir = Path(torch.hub.get_dir()) / "checkpoints"
        self.detector = init_detection_model(
            "retinaface_mobile0.25", device=self.device, model_rootpath=weights_dir
        )
        self.lock = Lock()

    @torch.inference_mode()
    def crop(self, bgr):
        height, width = bgr.shape[:2]
        scale = min(1.0, 960 / max(height, width))
        detection_input = bgr if scale == 1.0 else cv2.resize(bgr, None, fx=scale, fy=scale)
        with self.lock:
            findings = self.detector.detect_faces(detection_input, conf_threshold=0.8)
        if not len(findings):
            return None
        boxes = findings[:, :4] / scale
        xy1 = np.maximum(boxes[:, :2], 0)
        xy2 = np.minimum(boxes[:, 2:], [width, height])
        size = np.maximum(xy2 - xy1, 0)
        idx = np.argmax(size.prod(axis=1))
        if min(size[idx]) < 12:
            return None
        return align_crop(bgr, boxes[idx], findings[idx, 5:].reshape(5, 2) / scale)


def align_crop(image, box, landmarks):
    if not np.isfinite(landmarks).all():
        return None
    transform, _ = cv2.estimateAffinePartial2D(landmarks, FACE_TEMPLATE, method=cv2.LMEDS)
    if transform is None or not np.isfinite(transform).all():
        return None
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x1, y2], [x2, y1], [x2, y2]], dtype=np.float32)
    aligned = corners @ transform[:, :2].T + transform[:, 2]
    lower, upper = aligned.min(axis=0), aligned.max(axis=0)
    side = max(upper - lower) * 1.3
    if side <= 0:
        return None
    center = (lower + upper) / 2
    output_size = 320
    factor = output_size / side
    transform *= factor
    transform[:, 2] += output_size / 2 - center * factor
    crop = cv2.warpAffine(image, transform, (output_size, output_size),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def extract_frames(path, cropper, fixed_indices=None):
    started = perf_counter()
    frames, outcomes, error = {}, {}, None
    target = list(fixed_indices) if fixed_indices is not None else []
    try:
        if fixed_indices is None:
            target = sample_indices(stream_frame_count(path), MAX_FRAMES)
        if not target:
            raise ValueError("No video frames found")
        target_set = set(target)
        with open_video(path) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index in target_set:
                    crop = cropper.crop(frame.to_ndarray(format="bgr24"))
                    outcomes[index] = "usable" if crop is not None else "face_failure"
                    if crop is not None:
                        frames[index] = crop
                if index >= target[-1]:
                    break
    except DECODE_ERRORS as exc:
        error = str(exc)
    for index in target:
        outcomes.setdefault(index, "decode_failure")
    return frames, {
        "sample_indices": target,
        "frame_outcomes": {str(key): outcomes[key] for key in sorted(outcomes)},
        "usable_crops": len(frames),
        "decode_failures": sum(state == "decode_failure" for state in outcomes.values()),
        "face_failures": sum(state == "face_failure" for state in outcomes.values()),
        "decode_error": error,
        "preprocess_seconds": perf_counter() - started,
    }


def cached_crops(path, cropper, cache, fixed_indices=None):
    identity = f"{file_sha256(path)}:{CACHE_VERSION}:{cropper.device.type}:{fixed_indices}"
    folder = Path(cache) / hashlib.sha256(identity.encode()).hexdigest()
    info_path = folder / "frames.json"
    if info_path.is_file():
        info = read_json(info_path)
        if all((folder / name).is_file() for name in info["crop_names"]):
            return info | {"crop_paths": [folder / name for name in info["crop_names"]]}
    folder.mkdir(parents=True, exist_ok=True)
    frames, info = extract_frames(path, cropper, fixed_indices)
    filenames = []
    for index, image in frames.items():
        name = f"{index:06d}.png"
        image.save(folder / name)
        filenames.append(name)
    info["crop_names"] = filenames
    write_json(info_path, info)
    return info | {"crop_paths": [folder / name for name in filenames]}


def crf40_copy(path, output, source_digest):
    destination = Path(output) / f"{source_digest}.mp4"
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".working.mp4")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-noautorotate", "-i", str(path), "-map", "0:v:0", "-an", "-sn",
               "-c:v", "libx264", "-preset", "medium", "-crf", "40",
               "-pix_fmt", "yuv420p", "-vsync", "0", str(temporary)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise ValueError(result.stderr.strip())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
