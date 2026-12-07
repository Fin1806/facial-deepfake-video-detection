"""Run, resume and calibrate training using only Celeb-DF-v2 train/validation."""
from collections import Counter
from importlib import metadata
import os
from pathlib import Path
import platform
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .files import file_sha256, read_json, write_csv, write_json
from .inference import predict_cached, sync
from .metrics import best_threshold, validation_auc
from .models import GEND, GEND_REPO, GEND_REVISION, apply_checkpoint, build_model, gend_loss, image_transform, restore_model, trainable_modules
from .video import MIN_CROPS


def processor_name():
    windows_name = os.environ.get("PROCESSOR_IDENTIFIER")
    if windows_name:
        return windows_name
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment(device):
    package_names = ("torch", "torchvision", "transformers", "timm", "facexlib", "av",
                     "opencv-python", "scikit-learn", "numpy", "Pillow", "gradio")
    packages = {}
    for name in package_names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "processor": processor_name(),
        "cpu_threads": torch.get_num_threads(), "device": str(device),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda, "packages": packages,
    }


def seed_epoch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CropDataset(Dataset):
    def __init__(self, entries, transform):
        self.samples = [(path, row.label) for row, info in entries if info["usable_crops"] >= MIN_CROPS
                        for path in info["crop_paths"]]
        self.transform = transform
        self.counts = Counter(label for _, label in self.samples)
        if len(self.counts) != 2:
            raise ValueError("Training needs usable crops from both authorized classes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def make_loader(crops, batch_size, seed):
    rng = torch.Generator().manual_seed(seed)
    sampler = None
    if crops.counts[0] != crops.counts[1]:
        weights = [1 / crops.counts[label] for _, label in crops.samples]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=rng)
    return DataLoader(crops, batch_size=batch_size, sampler=sampler, shuffle=sampler is None, generator=rng)


def save_torch(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_state(model, architecture):
    if architecture == GEND:
        # Only LayerNorm and the linear classifier can differ from the pinned release.
        return {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
    return {name: tensor.cpu() for name, tensor in model.state_dict().items()}


def train_epoch(model, architecture, loader, optimizer, scaler, device):
    loss_total, count = 0.0, 0
    criterion = torch.nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"
    precision = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    for pixels, labels in loader:
        pixels, labels = pixels.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=precision):
            output = model(pixels)
            loss = gend_loss(*output, labels) if architecture == GEND else criterion(
                output.squeeze(1), labels.float()
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_total += loss.item() * len(labels)
        count += len(labels)
    return loss_total / count


def run_training(run, settings, train_entries, val_entries, output, device, manifest_digest):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    architecture = run["model"]
    config = (settings | {"run": run, "manifest_sha256": manifest_digest,
                          "gend_base": f"{GEND_REPO}@{GEND_REVISION}"}).copy()
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Run configuration changed in {output}. Use a new output directory.")
    write_json(config_path, config)
    if (output / "result.json").is_file():
        return read_json(output / "result.json")

    crops = CropDataset(train_entries, image_transform(architecture, run["augment"]))
    seed_epoch(settings["seed"])
    state = torch.load(latest, map_location="cpu", weights_only=True) if latest.is_file() else None
    model = build_model(architecture, pretrained=state is None)
    if state:
        apply_checkpoint(model, architecture, state["weights"])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=run["lr"], betas=tuple(settings["adam_betas"]),
                                 weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    if state:
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
    history = state["history"] if state else []
    stale = state["stale"] if state else 0
    best_epoch = state["best_epoch"] if state else None
    best_auc = state["best_auc"] if state else -1.0
    machines = state["environments"] if state else []
    machine = environment(device)
    if machine not in machines:
        machines.append(machine)
    write_json(output / "environment.json", machines)

    for epoch in range(len(history) + 1, settings["max_epochs"] + 1):
        if stale >= settings["patience"]:
            break
        started = perf_counter()
        seed = settings["seed"] + epoch
        seed_epoch(seed)
        trainable_modules(model, architecture, epoch, run["frozen"])
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
        loader = make_loader(crops, settings["batch_size"], seed)
        loss = train_epoch(model, architecture, loader, optimizer, scaler, device)
        sync(device)
        training_seconds = perf_counter() - started
        rows = predict_cached(model, architecture, val_entries, device, settings["batch_size"])
        auc = validation_auc(rows)
        weights = checkpoint_state(model, architecture)
        eligible = architecture == GEND or epoch > settings["cnn_warmup_epochs"]
        if auc > best_auc:
            best_auc, best_epoch, stale = auc, epoch, 0
            save_torch(output / f"best-epoch-{epoch}.pt", {"model": architecture, "weights": weights})
            write_json(output / f"val-epoch-{epoch}.json", rows)
        elif eligible:
            stale += 1
        history.append({
            "epoch": epoch, "train_loss": loss, "val_video_auc": auc, "trainable_parameters": trainable,
            "training_seconds": training_seconds, "epoch_seconds": perf_counter() - started,
            "early_stop_eligible": eligible, "epochs_without_improvement": stale,
        })
        save_torch(latest, {"weights": weights, "optimizer": optimizer.state_dict(),
                           "scaler": scaler.state_dict(), "history": history, "stale": stale,
                           "best_epoch": best_epoch, "best_auc": best_auc, "environments": machines})
        write_csv(output / "epochs.csv", history)
        print(f'{run["id"]} epoch {epoch}  loss {loss:.4f}  validation AUROC {auc:.4f}', flush=True)

    write_csv(output / "epochs.csv", history)
    rows = read_json(output / f"val-epoch-{best_epoch}.json")
    write_json(output / "validation_predictions.json", rows)
    write_csv(output / "validation_predictions.csv", rows)
    result = {
        "run": run["id"], "model": architecture, "val_auc": best_auc,
        "threshold": best_threshold(rows), "best_epoch": best_epoch,
        "checkpoint": f"{run['id']}/best-epoch-{best_epoch}.pt",
        "checkpoint_sha256": file_sha256(output / f"best-epoch-{best_epoch}.pt"),
        "epochs_run": len(history), "training_seconds": sum(row["training_seconds"] for row in history),
        "total_parameters": sum(param.numel() for param in model.parameters()),
        "best_epoch_trainable_parameters": history[best_epoch - 1]["trainable_parameters"],
        "training_crop_counts": {str(label): count for label, count in crops.counts.items()},
        "environments": machines,
    }
    write_json(output / "result.json", result)
    return result


def run_released(entries, output, device, batch_size, manifest_digest):
    output = Path(output)
    config = {"manifest_sha256": manifest_digest, "batch_size": batch_size,
              "base_checkpoint": f"{GEND_REPO}@{GEND_REVISION}"}
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Released GenD configuration changed in {output}.")
    write_json(config_path, config)
    if (output / "result.json").is_file():
        return read_json(output / "result.json")
    model = restore_model(GEND).to(device)
    rows = predict_cached(model, GEND, entries, device, batch_size)
    result = {
        "run": "G0-released", "model": GEND, "checkpoint": None,
        "checkpoint_sha256": None, "val_auc": validation_auc(rows),
        "threshold": best_threshold(rows), "epochs_run": 0, "best_epoch": None,
        "training_seconds": 0, "total_parameters": sum(param.numel() for param in model.parameters()),
        "best_epoch_trainable_parameters": 0, "environments": [environment(device)],
        "base_checkpoint": f"{GEND_REPO}@{GEND_REVISION}",
    }
    write_json(output / "validation_predictions.json", rows)
    write_csv(output / "validation_predictions.csv", rows)
    write_json(output / "result.json", result)
    return result
