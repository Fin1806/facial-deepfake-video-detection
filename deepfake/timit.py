"""Prepare paired clips from the public DeepfakeTIMIT and VidTIMIT releases."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import tarfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .files import resolve_inside
from .manifests import SEED, Video, freeze

FAKE_URL = "https://zenodo.org/api/records/4068245/files/DeepfakeTIMIT.tar.gz/content"
FAKE_MD5 = "79b5dcee896ab825db43f1dfbdc8fdb5"
REAL_URL = "https://zenodo.org/api/records/158963/files/{subject}.zip/content"
QUALITY = {"HQ": "higher_quality", "LQ": "lower_quality"}
SUBJECT = re.compile(r"[fm][a-z]{3}[0-9]")
FAKE_NAME = re.compile(r"((?:sa|si|sx)[0-9]+)-video-([fm][a-z]{3}[0-9])\.avi", re.I)


@dataclass(frozen=True)
class Recording:
    target: str
    utterance: str
    donor: str
    hq_member: str
    lq_member: str

    @property
    def group(self):
        return "+".join(sorted((self.target, self.donor)))

    @property
    def name(self):
        return f"{self.target}/{self.utterance}"


def download_file(url, path, checksum=None):
    path = Path(path)
    if path.is_file():
        if checksum:
            with path.open("rb") as file:
                if file_digest(file, "md5").hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch. Move the damaged archive aside: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    request = Request(url, headers={"User-Agent": "DeepfakeTIMIT academic pilot"})
    try:
        with urlopen(request, timeout=60) as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        if checksum:
            with temporary.open("rb") as file:
                if file_digest(file, "md5").hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch for {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_recordings(fake_archive):
    variants = defaultdict(dict)
    folders = {folder: quality for quality, folder in QUALITY.items()}
    with tarfile.open(fake_archive, "r|*") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or len(path.parts) < 3 or path.parts[-3] not in folders:
                continue
            match = FAKE_NAME.fullmatch(path.name)
            target = path.parts[-2]
            if not match or not SUBJECT.fullmatch(target):
                continue
            utterance, donor = match.groups()
            key = (target, utterance.lower(), donor.lower())
            quality = folders[path.parts[-3]]
            if quality in variants[key]:
                raise ValueError(f"Duplicate {quality} recording: {key}")
            variants[key][quality] = member.name

    records = [Recording(*key, names["HQ"], names["LQ"])
               for key, names in sorted(variants.items()) if set(names) == set(QUALITY)]
    if not records:
        raise ValueError("No paired HQ and LQ videos were found in the DeepfakeTIMIT archive.")
    identity_groups = defaultdict(set)
    for record in records:
        for subject in (record.target, record.donor):
            identity_groups[subject].add(record.group)
    if any(len(groups) != 1 for groups in identity_groups.values()):
        raise ValueError("Overlapping identity pairs need a different split.")
    return records


def select_recordings(records, pair_count, utterances_per_subject):
    groups = sorted({record.group for record in records})
    if not 3 <= pair_count <= len(groups) or utterances_per_subject < 1:
        raise ValueError(f"Choose 3–{len(groups)} pairs and at least one recording per person.")
    rng = random.Random(SEED)
    rng.shuffle(groups)
    holdout = max(1, pair_count // 5)
    test_groups = set(groups[:holdout])
    val_groups = set(groups[holdout:2 * holdout])
    selected_groups = set(groups[:pair_count])
    by_target = defaultdict(list)
    for record in records:
        if record.group in selected_groups:
            by_target[record.target].append(record)

    selected = []
    for target in sorted(by_target):
        candidates = sorted(by_target[target], key=lambda item: item.utterance)
        if len(candidates) < utterances_per_subject:
            raise ValueError(f"{target} has only {len(candidates)} matching recordings.")
        for record in sorted(rng.sample(candidates, utterances_per_subject), key=lambda item: item.utterance):
            split = "test" if record.group in test_groups else "val" if record.group in val_groups else "train"
            selected.append((record, split))
    return selected


def extract_fake_videos(archive_path, wanted, folder):
    paths = {name: resolve_inside(folder, name) for name in wanted}
    missing = {name for name, path in paths.items() if not path.is_file()}
    if missing:
        with tarfile.open(archive_path, "r|*") as archive:
            for member in archive:
                if not member.isfile() or member.name not in missing:
                    continue
                destination = paths[member.name]
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".part")
                try:
                    with archive.extractfile(member) as source, temporary.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
                missing.remove(member.name)
                if not missing:
                    break
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} selected videos in the DeepfakeTIMIT archive.")
    return paths


def vidtimit_frames(archive, recording):
    frames = {}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if (path.parts[-4:-1] != (recording.target, "video", recording.utterance)
                or path.suffix.lower() not in {"", ".jpeg", ".jpg"} or not path.stem.isdigit()):
            continue
        frame = int(path.stem)
        if frame in frames:
            raise ValueError(f"Duplicate authentic frame: {name}")
        frames[frame] = name
    if not frames:
        raise FileNotFoundError(f"No authentic VidTIMIT frames found for {recording.name}")
    return [frames[frame] for frame in sorted(frames)]


def original_images(archive, names):
    import cv2
    import numpy as np

    for name in names:
        image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode VidTIMIT frame {name}")
        yield image


def fake_images(path):
    from .video import open_video

    with open_video(path) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="bgr24")


def save_video(images, path, fps):
    from itertools import chain
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".working.mp4")
    iterator = iter(images)
    first = next(iterator, None)
    if first is None:
        raise ValueError(f"No decodable frames for {path}")
    count = 0
    try:
        with av.open(str(temporary), mode="w", format="mp4") as video:
            stream = video.add_stream("libx264", rate=fps, options={"crf": "0", "preset": "ultrafast"})
            stream.height, stream.width = first.shape[:2]
            stream.pix_fmt = "yuv420p"
            for image in chain((first,), iterator):
                if image.shape != first.shape:
                    raise ValueError(f"Frame dimensions changed in {path}")
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                for packet in stream.encode(frame):
                    video.mux(packet)
                count += 1
            for packet in stream.encode():
                video.mux(packet)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def prepare_recordings(selected, fake_archive, source_dir, clip_dir, primary="HQ", compare_quality=True):
    from .video import open_video, stream_frame_count

    if primary not in QUALITY:
        raise ValueError("Select HQ or LQ.")
    other = "LQ" if primary == "HQ" else "HQ"
    variants = [primary, other] if compare_quality else [primary]
    members_by_quality = {"HQ": "hq_member", "LQ": "lq_member"}
    needed = {getattr(record, members_by_quality[variant])
              for record, split in selected for variant in variants
              if variant == primary or split == "test"}
    fake_paths = extract_fake_videos(fake_archive, needed, source_dir / "fake")
    by_target = defaultdict(list)
    for record, split in selected:
        by_target[record.target].append((record, split))

    rows, quality_test, frame_counts = [], [], []
    release = f"deepfake-timit-{primary.lower()}"
    for target, items in sorted(by_target.items()):
        authentic_zip = download_file(REAL_URL.format(subject=target), source_dir / f"{target}.zip")
        with ZipFile(authentic_zip) as original:
            for record, split in items:
                source = fake_paths[getattr(record, members_by_quality[primary])]
                with open_video(source) as container:
                    fps = container.streams.video[0].average_rate or Fraction(25, 1)
                authentic_name = f"real/{record.name}.mp4"
                authentic_path = clip_dir / authentic_name
                if not authentic_path.is_file():
                    images = original_images(original, vidtimit_frames(original, record))
                    save_video(images, authentic_path, fps)
                real = Video(release, authentic_name, 0, split, record.group, "VidTIMIT numbered JPEG sequence")
                rows.append(real)
                if compare_quality and split == "test":
                    quality_test.append(real)

                counts = {"recording": record.name, "split": split, "authentic": stream_frame_count(authentic_path)}
                for variant in variants:
                    if variant != primary and split != "test":
                        continue
                    name = f"{variant}/{record.name}.mp4"
                    path = clip_dir / name
                    if not path.is_file():
                        source = fake_paths[getattr(record, members_by_quality[variant])]
                        save_video(fake_images(source), path, fps)
                    counts[variant] = stream_frame_count(path)
                    row = Video(release, name, 1, split, record.group,
                                f"Idiap DeepfakeTIMIT {variant} archive", record.donor)
                    (rows if variant == primary else quality_test).append(row)
                frame_counts.append(counts)
    return rows, quality_test, frame_counts


def write_pilot_manifest(output, rows, quality_rows, primary, frame_counts):
    groups = Counter((row.split, row.source_group) for row in rows)
    metadata = {"primary_quality": primary, "identity_pair_counts":
                {split: sum(name == split for name, _ in groups) for split in ("train", "val", "test")},
                "recordings": frame_counts, "sources": {"deepfake": FAKE_URL, "authentic": REAL_URL}}
    freeze(output, rows, [], metadata)
    if quality_rows:
        freeze(Path(output) / "paired-quality-test", quality_rows, [], {"primary_quality": primary})
