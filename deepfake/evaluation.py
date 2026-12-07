"""Lock model selection on validation data and evaluate paired test videos."""
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

from .files import file_sha256, read_json, resolve_inside, write_csv, write_json
from .inference import configure_cpu, get_device, predict_cached, prediction_row, score_crops
from .metrics import calculate_metrics
from .models import ARCHITECTURES, GEND_REPO, GEND_REVISION, restore_model
from .training import environment
from .video import DECODE_ERRORS, FaceCropper, cached_crops, crf40_copy, extract_frames

MAIN_RUNS = ("E1", "E2", "X1", "X2", "G1", "G2")
ABLATIONS = ("E1-no-augmentation", "E1-frozen")
GEND_CONTROL = "G0-released"


def choose_candidates(runs, manifest_digest):
    results = {}
    for name in (*MAIN_RUNS, *ABLATIONS, GEND_CONTROL):
        folder = Path(runs) / name
        config = read_json(folder / "config.json")
        if config["manifest_sha256"] != manifest_digest:
            raise ValueError(f"The frozen Celeb-DF-v2 cohort does not match run {name}.")
        results[name] = read_json(folder / "result.json")
    candidates = [min((results[name] for name in MAIN_RUNS if results[name]["model"] == architecture),
                      key=lambda result: (-result["val_auc"], result["run"]))
                  for architecture in ARCHITECTURES]
    return candidates + [results[GEND_CONTROL]]


def benchmark_rows(rows, size_per_class=10):
    rng = random.Random(42)
    selected = []
    for label in (0, 1):
        group = sorted((row for row in rows if row.label == label), key=lambda row: row.video_id)
        rng.shuffle(group)
        selected.extend(group[:size_per_class])
    return selected


def selected_model(candidate, runs):
    checkpoint = resolve_inside(runs, candidate["checkpoint"]) if candidate["checkpoint"] else None
    if checkpoint and file_sha256(checkpoint) != candidate["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash changed for {candidate['run']}.")
    return restore_model(candidate["model"], checkpoint)


def lock_selection(rows, root, runs, output, batch_size, manifest_digest):
    output = Path(output)
    lock = output / "selection.json"
    candidates = choose_candidates(runs, manifest_digest)
    if lock.is_file():
        selection = read_json(lock)
        if selection["celeb_manifest_sha256"] != manifest_digest or selection["candidates"] != candidates:
            raise ValueError("Validation cohort or checkpoints changed after selection was locked.")
        return selection

    cpu = get_device("cpu")
    configure_cpu()
    cropper = FaceCropper(cpu)
    validation = benchmark_rows([row for row in rows if row.split == "val"])
    timings = []
    for candidate in candidates:
        model = selected_model(candidate, runs)
        scores = []
        for row in validation:
            start = perf_counter()
            crops, info = extract_frames(resolve_inside(root, row.path), cropper)
            score = score_crops(model, candidate["model"], list(crops.values()), cpu, batch_size)
            scores.append(prediction_row(row, info, score, perf_counter() - start))
        metrics = calculate_metrics(scores, candidate["threshold"])
        if not metrics["assessed"]:
            raise ValueError(f"No assessable CPU validation videos for {candidate['run']}")
        timing = {
            "run": candidate["run"], "median_seconds": metrics["median_seconds"],
            "p95_seconds": metrics["p95_seconds"], "coverage": metrics["coverage"],
            "videos": len(scores), "assessed": metrics["assessed"],
        }
        timings.append(timing)
        write_json(output / "cpu-validation" / f"{candidate['run']}.json", scores)
        del model

    medians = {row["run"]: row["median_seconds"] for row in timings}
    strongest = max(candidate["val_auc"] for candidate in candidates)
    demo = min((candidate for candidate in candidates if candidate["val_auc"] >= strongest - 0.01),
               key=lambda candidate: (medians[candidate["run"]], -candidate["val_auc"], candidate["run"]))
    selection = {
        "policy": "Fastest CPU median within 0.01 validation video AUROC of the best finalist",
        "candidates": candidates, "demo": demo, "cpu_environment": environment(cpu),
        "celeb_manifest_sha256": manifest_digest, "cpu_benchmark": timings, "batch_size": batch_size,
        "cpu_video_ids": [row.video_id for row in validation],
        "gend_base": f"{GEND_REPO}@{GEND_REVISION}",
    }
    write_csv(output / "cpu_validation.csv", timings)
    write_json(lock, selection)
    return selection


def prepare_entries(rows, root, cropper, work):
    entries = []
    for row in rows:
        path = resolve_inside(root, row.path)
        info = cached_crops(path, cropper, work)
        entries.append((row, info))
    return entries


def compression_entries(original, root, cropper, work):
    entries = []
    for row, source in original:
        path = resolve_inside(root, row.path)
        try:
            if not source["sample_indices"]:
                raise ValueError("Original clip did not yield sample indices.")
            compressed = crf40_copy(path, work / "crf40", file_sha256(path))
            info = cached_crops(compressed, cropper, work / "cache", source["sample_indices"])
        except DECODE_ERRORS as exc:
            info = {
                "crop_paths": [], "usable_crops": 0, "decode_failures": 0, "face_failures": 0,
                "decode_error": None, "preprocess_seconds": None,
                "sample_indices": source["sample_indices"], "compression_error": str(exc),
            }
        entries.append((row, info))
    return entries


def evaluate_test(rows, root, runs, output, work, selection, device, manifest_digest):
    if not rows or any(row.split != "test" for row in rows):
        raise ValueError("Only a frozen test cohort can be evaluated here.")
    output = Path(output) / rows[0].dataset
    runtime_environment = environment(device)
    ffmpeg_version = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                                    check=True).stdout.splitlines()[0]
    runtime_key = sha256(json.dumps(runtime_environment, sort_keys=True).encode()).hexdigest()[:16]
    cache_root = work / "evaluation-cache" / rows[0].dataset / runtime_key
    metadata = {
        "dataset": rows[0].dataset, "videos": len(rows), "manifest_sha256": manifest_digest,
        "environment": runtime_environment, "ffmpeg": ffmpeg_version, "selection": selection,
        "timing": "Shared raw decode and detection time plus measured PNG input, transforms and model scoring",
        "compression": "Video-only H.264 libx264 medium CRF 40, passthrough frame rate and original sample indices",
    }
    metadata_path = output / "context.json"
    if metadata_path.is_file() and read_json(metadata_path) != metadata:
        raise ValueError(f"Evaluation context changed in {output}. Use the original runtime or a new output root.")
    if not metadata_path.is_file():
        write_json(metadata_path, metadata)
    missing = [
        (candidate, condition, output / f"{candidate['run']}-{condition}.json")
        for candidate in selection["candidates"] for condition in ("original", "crf40")
        if not (output / f"{candidate['run']}-{condition}.json").is_file()
    ]
    if not missing:
        return
    cropper = FaceCropper(device)
    original = prepare_entries(rows, root, cropper, cache_root / "cache")
    compressed = compression_entries(original, root, cropper, cache_root)
    for candidate in selection["candidates"]:
        work_items = [(condition, path) for item, condition, path in missing if item == candidate]
        if not work_items:
            continue
        model = selected_model(candidate, runs).to(device)
        for condition, path in work_items:
            entries = original if condition == "original" else compressed
            predictions = predict_cached(model, candidate["model"], entries, device, selection["batch_size"])
            for row in predictions:
                row["prediction"] = int(row["score"] >= candidate["threshold"]) if row["score"] is not None else None
            write_csv(path.with_suffix(".csv"), predictions)
            write_json(path, predictions)
            print(f"Predictions saved to {path}", flush=True)
        del model
