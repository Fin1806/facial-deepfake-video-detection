"""Model scoring shared by experiments and the web demo."""
import os
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from .models import image_transform, probabilities
from .video import MIN_CROPS


def get_device(name="auto"):
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else
                        "cpu" if name == "auto" else name)


def configure_cpu():
    torch.set_num_threads(max(1, min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def score_crops(model, architecture, images, device, batch_size=8, transform=None):
    if len(images) < MIN_CROPS:
        return None
    return frame_scores(model, architecture, images, device, batch_size, transform).mean().item()


@torch.inference_mode()
def frame_scores(model, architecture, images, device, batch_size=8, transform=None):
    """Fake probability of each face crop, in input order."""
    transform = transform or image_transform(architecture)
    batches = []
    for start in range(0, len(images), batch_size):
        pixels = []
        for image in images[start:start + batch_size]:
            if isinstance(image, Path):
                with Image.open(image) as handle:
                    pixels.append(transform(handle.convert("RGB")))
            else:
                pixels.append(transform(image))
        batches.append(probabilities(model, architecture, torch.stack(pixels).to(device)).cpu())
    scores = torch.cat(batches)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite detector scores")
    return scores


def prediction_row(row, info, score, processing_seconds):
    return {
        "video_id": row.video_id, "label": row.label, "source_group": row.source_group,
        "score": score, "usable_crops": info["usable_crops"],
        "decode_failures": info["decode_failures"], "face_failures": info["face_failures"],
        "decode_error": info["decode_error"], "preprocess_seconds": info["preprocess_seconds"],
        "processing_seconds": processing_seconds, "sample_indices": info["sample_indices"],
        "compression_error": info.get("compression_error"),
    }


def predict_cached(model, architecture, entries, device, batch_size):
    transform = image_transform(architecture)
    model.eval()
    rows = []
    for row, info in entries:
        started = perf_counter()
        score = score_crops(model, architecture, info["crop_paths"], device, batch_size, transform)
        sync(device)
        seconds = (info["preprocess_seconds"] + perf_counter() - started
                   if info["preprocess_seconds"] is not None else None)
        rows.append(prediction_row(row, info, score, seconds))
    return rows
