"""Build the web app's model bundle from trained runs, and stage a Hugging Face Space. No torch needed."""
from pathlib import Path
import shutil

from .files import file_sha256, read_json, write_json
from .names import ARCHITECTURES, GEND, GEND_REPO, GEND_REVISION

MODEL_NAMES = {GEND: "GenD-CLIP", "efficientnet_b0": "EfficientNet-B0", "xception": "Xception"}
SPACE_FILES = ("app.py", "requirements.txt", "Dockerfile", ".dockerignore")
SPACE_FOLDERS = ("deepfake", "web")
SPACE_README = """---
title: Face-swap video detector
emoji: 🎞️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Scores whether the main face in a short video was swapped
---

# Face-swap video detector

Upload an MP4 of up to 60 seconds. The app samples up to 32 frames, finds the main face in each with
RetinaFace, and scores the faces with every model trained for this project:

{models}

The verdict comes from {main}; the other models are shown for comparison.
Uploads are deleted as soon as the assessment ends.

Deep Learning (COMP6826001) final project, BINUS University.
"""


def read_run(run_folder):
    """Check a run folder's result.json against its validation-selected checkpoint."""
    run_folder = Path(run_folder)
    result = read_json(run_folder / "result.json")
    if result["model"] not in ARCHITECTURES:
        raise ValueError(f"Unknown model in result.json: {result['model']}")
    checkpoint = Path(result["checkpoint"])
    if checkpoint.parent.name != result["run"] or run_folder.name != result["run"]:
        raise ValueError(f"{run_folder} does not hold run {result['run']} ({result['checkpoint']}).")
    source = run_folder / checkpoint.name
    if file_sha256(source) != result["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum differs from result.json: {source}")
    return result, source


def bundle_runs(run_folders, bundle, main=None, batch_size=8):
    """Copy each run's checkpoint into the bundle and describe them all in bundle/demo.json.

    The main run gives the app's headline verdict: the one named, else the GenD-CLIP run, else the first.
    """
    runs = [read_run(folder) for folder in run_folders]
    names = [result["run"] for result, _ in runs]
    if len(set(names)) != len(names):
        raise ValueError("Each run can be bundled only once.")
    if main is None:
        main = next((result["run"] for result, _ in runs if result["model"] == GEND), names[0])
    if main not in names:
        raise ValueError(f"The main run {main} is not among the bundled runs: {', '.join(names)}")
    bundle = Path(bundle)
    bundle.mkdir(parents=True, exist_ok=True)
    for stale in [*bundle.glob("*.pt"), *bundle.glob("*.partial")]:
        stale.unlink()
    models = []
    # The main model comes first so the app loads and reports it first.
    for result, source in sorted(runs, key=lambda item: item[0]["run"] != main):
        file = f"{result['run']}.pt"
        partial = bundle / (file + ".partial")
        shutil.copyfile(source, partial)
        if file_sha256(partial) != result["checkpoint_sha256"]:
            partial.unlink()
            raise ValueError(f"The copied checkpoint for {result['run']} is incomplete.")
        partial.replace(bundle / file)
        models.append({
            "run": result["run"], "model": result["model"], "main": result["run"] == main,
            "best_epoch": result["best_epoch"], "val_auc": result["val_auc"], "threshold": result["threshold"],
            "checkpoint": result["checkpoint"], "checkpoint_sha256": result["checkpoint_sha256"], "file": file,
        })
    demo = {"models": models, "batch_size": batch_size, "gend_base": f"{GEND_REPO}@{GEND_REVISION}",
            "policy": "Validation-selected checkpoints of the reported training runs; the main run gives the verdict"}
    write_json(bundle / "demo.json", demo)
    return demo


def stage_space(project, bundle, output):
    """Copy only what the hosted app needs into an empty folder, ready to upload as a Docker Space."""
    project, bundle, output = Path(project), Path(bundle), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty.")
    demo = read_json(bundle / "demo.json")
    for entry in demo["models"]:
        if file_sha256(bundle / entry["file"]) != entry["checkpoint_sha256"]:
            raise ValueError(f"The bundle's {entry['file']} does not match its demo.json.")
    output.mkdir(parents=True, exist_ok=True)
    for name in SPACE_FILES:
        shutil.copy2(project / name, output / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for name in SPACE_FOLDERS:
        shutil.copytree(project / name, output / name, ignore=ignore)
    (output / "deployment").mkdir()
    for name in ["demo.json", *(entry["file"] for entry in demo["models"])]:
        shutil.copy2(bundle / name, output / "deployment" / name)
    lines = [f"- {MODEL_NAMES[entry['model']]}, training run {entry['run']} (threshold {entry['threshold']:.4f})"
             for entry in demo["models"]]
    main = next(MODEL_NAMES[entry["model"]] for entry in demo["models"] if entry["main"])
    (output / "README.md").write_text(SPACE_README.format(models="\n".join(lines), main=main), encoding="utf-8")
    return sorted(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file())
