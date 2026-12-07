"""Freeze cohorts from dataset metadata before opening video frames."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
import random
import re

from .files import file_sha256, read_csv, read_json, resolve_inside, write_csv, write_json

CELEB = "celeb-df-v2"
PREVIEW = "dfdc-preview"
FULL = "dfdc-full"
CELEB_LABELS = {"Celeb-real": 0, "YouTube-real": 0, "Celeb-synthesis": 1}
SEED = 42


@dataclass(frozen=True)
class Video:
    dataset: str
    path: str
    label: int
    split: str
    source_group: str
    provenance: str
    donor_identity: str = ""

    @property
    def video_id(self):
        return f"{self.dataset}/{self.path}"


def parse_test_line(line):
    flag, filename = line.strip().split(maxsplit=1)
    path = PurePosixPath(filename.replace("\\", "/"))
    if len(path.parts) != 2 or path.suffix.lower() != ".mp4":
        raise ValueError(f"Unexpected Celeb-DF-v2 test path: {line}")
    label = CELEB_LABELS.get(path.parts[0])
    # The release lists authentic=1 and face-swap=0.
    if flag not in ("0", "1") or label != 1 - int(flag):
        raise ValueError(f"Unexpected Celeb-DF-v2 test label: {line}")
    return path.as_posix(), label


def recording_keys(relative):
    path = PurePosixPath(relative)
    if path.parts[0] == "YouTube-real":
        return (f"youtube:{path.stem}",)
    pattern = r"(id\d+)_(\d+)" if path.parts[0] == "Celeb-real" else r"(id\d+)_id\d+_(\d+)"
    match = re.fullmatch(pattern, path.stem)
    if not match:
        raise ValueError(f"Unrecognized Celeb-DF-v2 recording name: {relative}")
    target, take = match.groups()
    return (f"celeb:{target}_{take}",)


def source_groups(paths, provenance_csv=None):
    parent = {}

    def find(key):
        while key in parent:
            key = parent[key]
        return key

    def link(left, right):
        first, second = sorted((find(left), find(right)))
        if first != second:
            parent[second] = first

    keys = {path: recording_keys(path)[0] for path in paths}
    if provenance_csv:
        for row in read_csv(provenance_csv):
            left, right = row["video_path"], row["related_video_path"]
            if left not in keys or right not in keys or not row["evidence"].strip():
                raise ValueError(f"Unverified or unknown source link: {row}")
            link(keys[left], keys[right])
    return {path: find(key) for path, key in keys.items()}


def select_pilot(eligible):
    rng = random.Random(SEED)
    groups = defaultdict(lambda: [[], []])
    for row in eligible:
        groups[row.source_group][row.label].append(row)
    names = sorted(groups)
    rng.shuffle(names)
    authentic = [row for name in names for row in groups[name][0]]
    fake = [row for name in names for row in groups[name][1]]
    target = min(500, len(authentic), len(fake))
    if target < 2:
        raise ValueError("Too few eligible clips to create train and validation partitions.")
    rng.shuffle(authentic)
    rng.shuffle(fake)
    authentic.sort(key=lambda row: not groups[row.source_group][1])
    authentic = authentic[:target]
    real_groups = {row.source_group for row in authentic}
    seen = set()
    matched = []
    for row in fake:
        if row.source_group in real_groups and row.source_group not in seen:
            matched.append(row)
            seen.add(row.source_group)
    matched_ids = {row.path for row in matched}
    remainder = [row for row in fake if row.path not in matched_ids]
    remainder.sort(key=lambda row: row.source_group not in real_groups)
    return authentic + (matched + remainder)[:target]


def split_pilot(pilot):
    rng = random.Random(SEED)
    group_counts = defaultdict(Counter)
    for row in pilot:
        group_counts[row.source_group][row.label] += 1
    groups = sorted(group_counts)
    totals = Counter(row.label for row in pilot)
    best = None
    desired = {label: max(1, round(total * 0.2)) for label, total in totals.items()}
    for _ in range(384):
        rng.shuffle(groups)
        counts = Counter()
        for end, name in enumerate(groups[:-1], 1):
            counts.update(group_counts[name])
            if any(not 0 < counts[label] < totals[label] for label in (0, 1)):
                continue
            error = sum(abs(counts[label] - desired[label]) for label in (0, 1))
            if best is None or error < best[0]:
                best = (error, set(groups[:end]))
            if error == 0:
                break
        if best and best[0] == 0:
            break
    if best is None:
        raise ValueError("Cannot hold out both classes without splitting linked sources.")
    return [replace(row, split="val" if row.source_group in best[1] else "train") for row in pilot]


def freeze(output, rows, exclusions, metadata):
    output = Path(output)
    rows = sorted(rows, key=lambda row: (row.split, row.path))
    records = [asdict(row) | {"video_id": row.video_id} for row in rows]
    counts = Counter((row.split, row.label) for row in rows)
    summary = metadata | {
        "seed": SEED,
        "counts": {split: {str(label): counts[split, label] for label in (0, 1)}
                   for split in sorted({row.split for row in rows})},
        "exclusions": dict(Counter(row["reason"] for row in exclusions)),
    }
    snapshot = {"videos": records, "exclusions": exclusions, "summary": summary}
    if (output / "manifest.json").exists() and read_json(output / "manifest.json") != snapshot:
        raise ValueError(f"{output} already contains a different frozen cohort. Use a new output root.")
    write_csv(output / "manifest.csv", records)
    write_csv(output / "exclusions.csv", exclusions)
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", snapshot)
    return rows


def build_celeb(root, output, provenance_csv=None):
    root = Path(root)
    test_list = root / "List_of_testing_videos.txt"
    if not test_list.is_file():
        raise FileNotFoundError(f"Need authorized Celeb-DF-v2 and {test_list}")
    test_lines = [parse_test_line(line) for line in test_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    test_labels = dict(test_lines)
    if len(test_lines) != 518 or len(test_labels) != 518:
        raise ValueError("Expected 518 distinct entries in the official Celeb-DF-v2 test list.")
    labels = {}
    for folder, label in CELEB_LABELS.items():
        files = sorted((root / folder).glob("*.mp4"))
        if not files:
            raise FileNotFoundError(f"Need authorized Celeb-DF-v2 videos in {root / folder}")
        labels.update({file.relative_to(root).as_posix(): label for file in files})
    missing = sorted(test_labels.keys() - labels.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} reserved clips. First: {root / missing[0]}")
    groups = source_groups(labels, provenance_csv)
    reserved = {groups[path] for path in test_labels}
    test, eligible, exclusions = [], [], []
    for path, label in labels.items():
        stem = PurePosixPath(path).stem
        donor = stem.split("_")[1] if label else ""
        provenance = ("release triplet targetID-donorID-targetVidIdx" if label else
                      "release authentic filename")
        row = Video(CELEB, path, label, "unselected", groups[path], provenance, donor)
        if path in test_labels:
            test.append(replace(row, split="test"))
        elif row.source_group in reserved:
            exclusions.append(asdict(row) | {"reason": "reserved_source_overlap"})
        else:
            eligible.append(row)
    pilot = split_pilot(select_pilot(eligible))
    selected = {row.path for row in pilot}
    exclusions.extend(asdict(row) | {"reason": "outside_pilot"} for row in eligible if row.path not in selected)
    return freeze(output, test + pilot, exclusions, {
        "official_list_sha256": file_sha256(test_list),
        "additional_links_sha256": file_sha256(provenance_csv) if provenance_csv else None,
        "unverified_overlap": ["donor recording identifiers", "identities across partitions",
                               "cross-category original YouTube recording matches unless supplied"],
    })


def preview_group(path, info):
    if info.get("original"):
        path = PurePosixPath(info["original"])
    parts = path.stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        return f"preview:{'_'.join(parts[-3:-1])}"
    return ""


def dfdc_candidates(root, release, evidence_csv):
    if release == PREVIEW:
        metadata = root / "dataset.json"
        if not metadata.is_file():
            raise FileNotFoundError(f"Need the authorized DFDC Preview archive and {metadata}")
        for relative, info in sorted(read_json(metadata).items()):
            path = PurePosixPath(relative.replace("\\", "/"))
            method = path.parts[0].lower()
            label = str(info.get("label", "")).upper()
            verified = method in {"method_a", "method_b"}
            provenance = f"official dataset.json {relative} (method A/B documented as face swaps)"
            yield path.as_posix(), label, verified, provenance, preview_group(path, info)
        return
    if not evidence_csv or not Path(evidence_csv).is_file():
        raise FileNotFoundError("Full DFDC requires an authorized clip-level face-swap provenance CSV.")
    evidence = {row["path"]: row for row in read_csv(evidence_csv)}
    metadata_files = sorted(root.rglob("metadata.json"))
    if not metadata_files:
        raise FileNotFoundError(f"Need authorized DFDC part directories with metadata.json in {root}")
    for metadata in metadata_files:
        for filename, info in sorted(read_json(metadata).items()):
            relative = (metadata.parent / filename).relative_to(root).as_posix()
            proof = evidence.get(relative, {})
            verified = proof.get("manipulation") == "face_swap" and bool(proof.get("evidence", "").strip())
            original = info.get("original")
            label = str(info.get("label", "")).upper()
            group = Path(original).name if original else Path(filename).name if label == "REAL" else ""
            yield relative, label, verified, proof.get("evidence") or f"official {metadata.name}", group


def build_dfdc(root, output, release=PREVIEW, evidence_csv=None):
    if release not in (PREVIEW, FULL):
        raise ValueError(f"Unsupported release: {release}")
    root = Path(root)
    classes, exclusions = {0: [], 1: []}, []
    for relative, label, verified, provenance, group in dfdc_candidates(root, release, evidence_csv):
        row = {"path": relative, "official_label": label, "provenance": provenance, "source_group": group}
        if label not in ("REAL", "FAKE"):
            exclusions.append(row | {"reason": "unknown_official_label"})
        elif label == "FAKE" and not verified:
            exclusions.append(row | {"reason": "face_swap_unverified"})
        elif not resolve_inside(root, relative).is_file():
            exclusions.append(row | {"reason": "video_missing"})
        else:
            bit = int(label == "FAKE")
            classes[bit].append(Video(release, relative, bit, "test", group, provenance))
    count = min(500, len(classes[0]), len(classes[1]))
    if not count:
        raise ValueError("DFDC needs authentic and verified face-swapped clips. Check the release and metadata.")
    rng = random.Random(SEED)
    selected = []
    for rows in classes.values():
        rng.shuffle(rows)
        selected.extend(rows[:count])
        exclusions.extend(asdict(row) | {"reason": "outside_external_subset"} for row in rows[count:])
    return freeze(output, selected, exclusions, {
        "release": release, "target_per_class": 500,
        "eligible_counts": {str(label): len(rows) for label, rows in classes.items()},
        "metadata_sha256": file_sha256(root / "dataset.json") if release == PREVIEW else None,
        "provenance_sha256": file_sha256(evidence_csv) if evidence_csv else None,
    })


def load_manifest(output):
    rows = read_json(Path(output) / "manifest.json")["videos"]
    return [Video(**{key: value for key, value in row.items() if key != "video_id"}) for row in rows]
