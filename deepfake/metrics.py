"""Video-level metrics and confidence intervals from saved prediction rows."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score


def assessed(rows):
    return [row for row in rows if row["score"] is not None]


def validation_auc(rows):
    available = assessed(rows)
    if len({row["label"] for row in available}) < 2:
        raise ValueError("Validation needs assessed authentic and face-swapped videos.")
    return float(roc_auc_score([row["label"] for row in available], [row["score"] for row in available]))


def best_threshold(rows):
    available = assessed(rows)
    validation_auc(rows)
    precision, recall, thresholds = precision_recall_curve(
        [row["label"] for row in available], [row["score"] for row in available]
    )
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def calculate_metrics(rows, threshold):
    available = assessed(rows)
    labels = [row["label"] for row in available]
    scores = [row["score"] for row in available]
    predictions = [int(score >= threshold) for score in scores]
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    times = [row["processing_seconds"] for row in rows if row["processing_seconds"] is not None]
    return {
        "videos": len(rows), "authentic": sum(row["label"] == 0 for row in rows),
        "face_swapped": sum(row["label"] == 1 for row in rows), "assessed": len(available),
        "coverage": len(available) / len(rows) if rows else None,
        "coverage_authentic": (tn + fp) / sum(row["label"] == 0 for row in rows) if any(row["label"] == 0 for row in rows) else None,
        "coverage_face_swapped": (tp + fn) / sum(row["label"] == 1 for row in rows) if any(row["label"] == 1 for row in rows) else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / len(available) if available else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold": threshold,
        "median_seconds": float(np.median(times)) if times else None,
        "p95_seconds": float(np.percentile(times, 95)) if times else None,
        "decode_frame_failures": sum(row["decode_failures"] for row in rows),
        "face_frame_failures": sum(row["face_failures"] for row in rows),
        "videos_with_decode_failures": sum(bool(row["decode_failures"] or row["decode_error"]) for row in rows),
        "videos_with_face_failures": sum(bool(row["face_failures"]) for row in rows),
        "videos_with_compression_failures": sum(bool(row.get("compression_error")) for row in rows),
    }


def auc_interval(reference, comparison=None, repetitions=1000, seed=42):
    left = {row["video_id"]: row for row in assessed(reference)}
    right = {row["video_id"]: row for row in assessed(comparison)} if comparison is not None else None
    ids = sorted(left if right is None else left.keys() & right.keys())
    if right is not None and any(left[key]["label"] != right[key]["label"] for key in ids):
        raise ValueError("Paired prediction rows disagree on labels.")
    labels = np.array([left[key]["label"] for key in ids])
    first = np.array([left[key]["score"] for key in ids])
    second = np.array([right[key]["score"] for key in ids]) if right is not None else None
    authentic, fake = np.where(labels == 0)[0], np.where(labels == 1)[0]
    if min(len(authentic), len(fake)) < 2:
        return {"videos": len(ids), "estimate": None, "ci95": None}

    def estimate(indices):
        base = roc_auc_score(labels[indices], first[indices])
        return base if second is None else roc_auc_score(labels[indices], second[indices]) - base

    rng = np.random.default_rng(seed)
    samples = [estimate(np.concatenate([rng.choice(authentic, len(authentic)),
                                        rng.choice(fake, len(fake))])) for _ in range(repetitions)]
    return {"videos": len(ids), "estimate": float(estimate(np.arange(len(ids)))),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}
