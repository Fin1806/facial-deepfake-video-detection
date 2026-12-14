"""Project entry points shared by the notebook and the command line."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .files import file_sha256, read_json, write_csv, write_json
from .manifests import CELEB, FULL, PREVIEW, build_celeb, build_dfdc, load_manifest

PROJECT = Path(__file__).resolve().parents[1]


def settings_file(path):
    settings = read_json(path)
    return {key: value for key, value in settings.items() if key != "runs"}, settings["runs"]


def show_manifest(rows_dir):
    print(json.dumps(read_json(rows_dir / "summary.json"), indent=2))


def manifests(args):
    if args.dataset == CELEB:
        target = args.work / "manifests" / CELEB
        build_celeb(args.celeb_root, target, args.celeb_links)
    else:
        target = args.work / "manifests" / args.dataset
        build_dfdc(args.dfdc_root, target, args.dataset, args.dfdc_evidence)
    show_manifest(target)


def prepare(args):
    from PIL import Image, ImageDraw, ImageOps

    from .evaluation import benchmark_rows, prepare_entries
    from .inference import configure_cpu, get_device
    from .video import MIN_CROPS, FaceCropper

    rows = [row for row in load_manifest(args.work / "manifests" / CELEB) if row.split in ("train", "val")]
    if args.review:
        rows = benchmark_rows(rows, size_per_class=3)
    device = get_device(args.device)
    if device.type == "cpu":
        configure_cpu()
    entries = prepare_entries(rows, args.celeb_root, FaceCropper(device), args.work / "cache")
    out = args.work / ("preprocessing-review" if args.review else "preprocessing")
    records = []
    for row, info in entries:
        records.append({"video_id": row.video_id, "label": row.label, "split": row.split,
                        "assessment_eligible": info["usable_crops"] >= MIN_CROPS} |
                       {key: val for key, val in info.items() if key not in {"crop_names", "crop_paths"}})
    write_json(out / "diagnostics.json", records)
    write_csv(out / "diagnostics.csv", records)
    if args.review:
        sheet = Image.new("RGB", (660, 118 * len(entries)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (row, info) in enumerate(entries):
            y = 118 * index
            draw.text((6, y + 3), f"{row.path} | label {row.label} | crops {info['usable_crops']}", fill="black")
            thumbnails = info["crop_paths"]
            stride = max(1, len(thumbnails) // 6)
            for column, path in enumerate(thumbnails[::stride][:6]):
                with Image.open(path) as image:
                    sheet.paste(ImageOps.contain(image, (90, 90)), (6 + 109 * column, y + 22))
        sheet.save(out / "contact-sheet.png")
    print(f"Prepared {len(entries)} videos. Diagnostics at {out}")


def train(args):
    from .evaluation import GEND_CONTROL, prepare_entries
    from .inference import configure_cpu, get_device
    from .training import run_released, run_training
    from .video import FaceCropper

    where = args.work / "manifests" / CELEB
    rows = load_manifest(where)
    settings, runs = settings_file(args.config)
    device = get_device(args.device)
    if device.type == "cpu":
        configure_cpu()
    selected = [run for run in runs if not args.run or run["id"] in args.run]
    control = not args.run or GEND_CONTROL in args.run
    known = {run["id"] for run in runs} | {GEND_CONTROL}
    if args.run and (unknown := set(args.run) - known):
        raise ValueError(f"Unknown run IDs: {sorted(unknown)}")
    cropper = FaceCropper(device)
    train_entries = prepare_entries([row for row in rows if row.split == "train"],
                                    args.celeb_root, cropper, args.work / "cache") if selected else []
    validation = prepare_entries([row for row in rows if row.split == "val"],
                                 args.celeb_root, cropper, args.work / "cache")
    del cropper
    for run in selected:
        result = run_training(run, settings, train_entries, validation, args.work / "runs" / run["id"],
                              device, file_sha256(where / "manifest.json"))
        print(f"Locked validation result for {run['id']}: {result['val_auc']:.4f}")
    if control:
        result = run_released(validation, args.work / "runs" / GEND_CONTROL, device, settings["batch_size"],
                              file_sha256(where / "manifest.json"))
        print(f"Locked released GenD validation AUROC: {result['val_auc']:.4f}")


def select(args):
    from .evaluation import lock_selection

    where = args.work / "manifests" / CELEB
    settings, _ = settings_file(args.config)
    lock_selection(load_manifest(where), args.celeb_root, args.work / "runs", args.work,
                   settings["batch_size"], file_sha256(where / "manifest.json"))
    print(f"Selection locked at {args.work / 'selection.json'}")


def test(args):
    from .evaluation import evaluate_test
    from .inference import configure_cpu, get_device

    selection = read_json(args.work / "selection.json")
    device = get_device(args.device)
    if device.type == "cpu":
        configure_cpu()
    datasets = args.dataset or [CELEB]
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("Install FFmpeg with libx264 to run the paired compression evaluation.")
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True)
    if not any(line.split()[1:2] == ["libx264"] for line in encoders.stdout.splitlines()):
        raise ValueError("This FFmpeg build does not include the libx264 encoder.")
    for release in datasets:
        where = args.work / "manifests" / release
        digest = file_sha256(where / "manifest.json")
        if release == CELEB and digest != selection["celeb_manifest_sha256"]:
            raise ValueError("The Celeb-DF-v2 manifest changed after selection.")
        root = args.celeb_root if release == CELEB else args.dfdc_root
        rows = [row for row in load_manifest(where) if row.split == "test"]
        evaluate_test(rows, root, args.work / "runs", args.work / "test",
                      args.work, selection, device, digest)


def export_demo(args):
    selection = read_json(args.work / "selection.json")
    candidate = selection["demo"]
    args.bundle.mkdir(parents=True, exist_ok=True)
    if candidate["checkpoint"]:
        source = args.work / "runs" / candidate["checkpoint"]
        if file_sha256(source) != candidate["checkpoint_sha256"]:
            raise ValueError("The selected demo checkpoint changed.")
        shutil.copyfile(source, args.bundle / "model.pt")
    write_json(args.bundle / "demo.json", candidate | {
        "batch_size": selection["batch_size"], "policy": selection["policy"], "gend_base": selection["gend_base"]})
    print(f"Demo bundle exported to {args.bundle}")


def verify_demo(args):
    import os

    from fastapi.testclient import TestClient

    from app import MAX_BYTES, create_app, validate_video
    from .files import resolve_inside

    os.environ["DEEPFAKE_DEMO_BUNDLE"] = str(args.bundle.resolve())
    manifest = load_manifest(args.work / "manifests" / CELEB)
    validation = {row.video_id: row for row in manifest if row.split == "val"}
    selected = read_json(args.bundle / "demo.json")
    timed = read_json(args.work / "cpu-validation" / f"{selected['run']}.json")
    checks = []
    with TemporaryDirectory() as upload_parent, TestClient(create_app(upload_parent)) as client:
        if client.get("/").status_code != 200:
            raise RuntimeError("The web page could not be served.")
        for label in (0, 1):
            for entry in timed:
                if entry["label"] != label or entry["score"] is None:
                    continue
                row = validation[entry["video_id"]]
                path = resolve_inside(args.celeb_root, row.path)
                if path.stat().st_size > MAX_BYTES:
                    continue
                try:
                    validate_video(path)
                except ValueError:
                    continue
                video = path.read_bytes()
                response = client.post("/assess-video", content=video, headers={"x-video-filename": "review.mp4"})
                response.raise_for_status()
                if any(Path(upload_parent).iterdir()):
                    raise RuntimeError("The server did not clear its temporary upload.")
                result = json.loads(response.text.splitlines()[-1])
                if result.pop("stage") != "result":
                    raise RuntimeError(f"The assessment failed: {result['detail']}")
                if result["result"] != "Unable to assess":
                    checks.append({"video_id": row.video_id, "official_label": row.label} | result)
                    break
            else:
                raise ValueError(f"No eligible assessed CPU validation clip for official label {label}.")
        bad = client.post("/assess-video", content=video, headers={"x-video-filename": "review.txt"})
        if bad.status_code != 400:
            raise RuntimeError("Unsupported upload was accepted.")
    write_json(args.work / "demo-verification.json", {"device": "cpu", "checks": checks,
                                                     "unsupported_extension_status": bad.status_code, "uploads_removed": True})
    print(f"CPU demo endpoint verified on {len(checks)} authorized videos.")


def bundle(args):
    from .bundle import bundle_runs

    demo = bundle_runs(args.run, args.bundle, args.main)
    for entry in demo["models"]:
        print(f"Bundled run {entry['run']} ({entry['model']}, epoch {entry['best_epoch']}, "
              f"threshold {entry['threshold']:.4f}){' as the main model' if entry['main'] else ''}")
    print(f"Bundle written to {args.bundle}")


def stage(args):
    from .bundle import stage_space

    files = stage_space(PROJECT, args.bundle, args.out)
    print(f"Staged {len(files)} files for the Space in {args.out}")


def report(args):
    from .reporting import regenerate

    output = regenerate(args.work)
    if args.verify:
        with TemporaryDirectory() as directory:
            reproduced = regenerate(args.work, directory).parent
            names = {path.name for path in reproduced.iterdir()}
            if names != {path.name for path in output.parent.iterdir()}:
                raise RuntimeError("Report output file sets differ.")
            if any(file_sha256(reproduced / name) != file_sha256(output.parent / name) for name in names):
                raise RuntimeError("Regenerated report files differ.")
        print(f"Reproduced {len(names)} files from saved predictions.")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=PROJECT / "work")
    parser.add_argument("--celeb-root", type=Path, default=PROJECT / "data" / "Celeb-DF-v2")
    parser.add_argument("--dfdc-root", type=Path, default=PROJECT / "data" / "dfdc_preview_set")
    parser.add_argument("--config", type=Path, default=PROJECT / "experiments.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    commands = parser.add_subparsers(required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("dataset", choices=[CELEB, PREVIEW, FULL])
    manifest.add_argument("--celeb-links", type=Path)
    manifest.add_argument("--dfdc-evidence", type=Path)
    manifest.set_defaults(action=manifests)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--review", action="store_true")
    prepare_parser.set_defaults(action=prepare)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--run", nargs="+")
    train_parser.set_defaults(action=train)
    commands.add_parser("select").set_defaults(action=select)
    test_parser = commands.add_parser("test")
    test_parser.add_argument("--dataset", nargs="+", choices=[CELEB, PREVIEW, FULL])
    test_parser.set_defaults(action=test)
    for name, action in (("export-demo", export_demo), ("verify-demo", verify_demo)):
        demo_parser = commands.add_parser(name)
        demo_parser.add_argument("--bundle", type=Path, default=PROJECT / "deployment")
        demo_parser.set_defaults(action=action)
    bundle_parser = commands.add_parser("bundle-run", help="Bundle trained runs' checkpoints for the web app")
    bundle_parser.add_argument("--run", type=Path, nargs="+", required=True,
                               help="Run folders with result.json, e.g. .../runs/G1-full .../runs/X1-full")
    bundle_parser.add_argument("--main", help="Run that gives the verdict (default: the GenD-CLIP run)")
    bundle_parser.add_argument("--bundle", type=Path, default=PROJECT / "deployment")
    bundle_parser.set_defaults(action=bundle)
    stage_parser = commands.add_parser("stage-space", help="Copy the app and its bundle into a folder for a Docker Space")
    stage_parser.add_argument("--out", type=Path, required=True)
    stage_parser.add_argument("--bundle", type=Path, default=PROJECT / "deployment")
    stage_parser.set_defaults(action=stage)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--verify", action="store_true")
    report_parser.set_defaults(action=report)
    args = parser.parse_args()
    try:
        args.action(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
