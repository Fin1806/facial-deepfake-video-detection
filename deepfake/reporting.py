"""Regenerate evaluation tables, plots and report Markdown from prediction files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn.metrics import roc_curve

from .evaluation import ABLATIONS, GEND_CONTROL
from .files import read_json, write_csv, write_json
from .manifests import load_manifest
from .metrics import assessed, auc_interval, best_threshold, calculate_metrics, validation_auc
from .models import GEND


def display(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def table(columns, rows):
    header = "|" + "|".join(title for _, title in columns) + "|"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    values = ["|" + "|".join(display(row.get(key)) for key, _ in columns) + "|" for row in rows]
    return "\n".join([header, rule, *values])


def plot_roc(groups, output, dataset):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4.6), layout="constrained")
    for axis, condition in zip(axes, ("original", "crf40")):
        for (run, variant), predictions in groups.items():
            if variant != condition:
                continue
            rows = assessed(predictions)
            if len({row["label"] for row in rows}) == 2:
                fpr, tpr, _ = roc_curve([row["label"] for row in rows], [row["score"] for row in rows])
                axis.plot(fpr, tpr, label=run)
        axis.plot([0, 1], [0, 1], ":", color="gray")
        axis.set(title="Original release" if condition == "original" else "H.264 CRF 40",
                 xlabel="False-positive rate", xlim=(0, 1), ylim=(0, 1))
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="lower right")
    axes[0].set_ylabel("True-positive rate")
    fig.suptitle(f"Video-level ROC | {dataset}")
    fig.savefig(output / f"{dataset}-roc.png", dpi=160)
    plt.close(fig)


def regenerate(work, output=None):
    work = Path(work)
    selection = read_json(work / "selection.json")
    output = Path(output) if output else work / "report"
    output.mkdir(parents=True, exist_ok=True)
    metrics, intervals, figures, contexts = [], [], [], []
    validation = [
        read_json(work / "runs" / run / "result.json")
        for run in ("E1", "E2", "X1", "X2", "G1", "G2", *ABLATIONS, GEND_CONTROL)
    ]
    for result in validation:
        rows = read_json(work / "runs" / result["run"] / "validation_predictions.json")
        if validation_auc(rows) != result["val_auc"] or best_threshold(rows) != result["threshold"]:
            raise ValueError(f"Saved validation predictions do not reproduce {result['run']}.")
    for context_file in sorted((work / "test").glob("*/context.json")):
        context = read_json(context_file)
        dataset, folder = context["dataset"], context_file.parent
        manifest = load_manifest(work / "manifests" / dataset)
        expected = {row.video_id: row.label for row in manifest if row.split == "test"}
        contexts.append(context)
        groups = {}
        for candidate in selection["candidates"]:
            run = candidate["run"]
            for condition in ("original", "crf40"):
                path = folder / f"{run}-{condition}.json"
                if not path.is_file():
                    continue
                predictions = read_json(path)
                found = {row["video_id"]: row["label"] for row in predictions}
                if len(predictions) != len(found) or found != expected:
                    raise ValueError(f"Prediction IDs and labels do not match the frozen manifest in {path}.")
                groups[run, condition] = predictions
                result = calculate_metrics(predictions, candidate["threshold"])
                metrics.append({"dataset": dataset, "run": run, "condition": condition} | result)
                intervals.append({"dataset": dataset, "comparison": f"{run} {condition} AUROC"} | auc_interval(predictions))
            if (run, "original") in groups and (run, "crf40") in groups:
                intervals.append({"dataset": dataset, "comparison": f"{run} CRF 40 minus original"} |
                                 auc_interval(groups[run, "original"], groups[run, "crf40"]))
        tuned = next(item["run"] for item in selection["candidates"] if item["model"] == GEND and item["run"] != GEND_CONTROL)
        for condition in ("original", "crf40"):
            if (tuned, condition) in groups and (GEND_CONTROL, condition) in groups:
                intervals.append({"dataset": dataset, "comparison": f"GenD tuned minus released ({condition})"} |
                                 auc_interval(groups[GEND_CONTROL, condition], groups[tuned, condition]))
        if groups:
            plot_roc(groups, output, dataset)
            figures.append(f"![Video-level ROC curves for {dataset}]({dataset}-roc.png)")
    write_csv(output / "metrics.csv", metrics)
    write_json(output / "metrics.json", metrics)
    write_json(output / "auc_intervals.json", intervals)
    write_csv(output / "auc_intervals.csv", intervals)
    write_json(output / "test_hardware.json", {context["dataset"]: context["environment"] for context in contexts})
    write_csv(output / "validation.csv", validation)
    completeness = []
    for dataset in ("celeb-df-v2", "dfdc-preview", "dfdc-full"):
        matches = [row for row in metrics if row["dataset"] == dataset]
        if matches or dataset == "celeb-df-v2":
            completeness.append(f"{dataset} recorded {len(matches)} of 8 expected model/condition results.")
    if not any(row["dataset"].startswith("dfdc") for row in metrics):
        completeness.append("External evaluation pending.")
    validation_columns, metric_columns = column_sets()
    compact_intervals = [row | {"ci95": " to ".join(display(x) for x in row["ci95"]) if row["ci95"] else None}
                         for row in intervals]
    prefix = Path(__file__).resolve().parents[1] / "REPORT.md"
    methodology = prefix.read_text(encoding="utf-8-sig").split("<!-- GENERATED RESULTS -->")[0].rstrip()
    sections = [
        methodology, "## Measured results", "### Validation and training",
        table(validation_columns, validation),
        "### CPU validation and demo selection",
        f"Selected **{selection['demo']['run']}** using the locked rule. {selection['policy']}.",
        table([("run", "Run"), ("videos", "Videos"), ("assessed", "Assessed"), ("coverage", "Coverage"),
               ("median_seconds", "Median seconds"), ("p95_seconds", "P95 seconds")], selection["cpu_benchmark"]),
        "### Reserved and external tests",
        " ".join(completeness),
        table(metric_columns, metrics) if metrics else "Test runs pending.",
        "### Confusion matrices and failures",
        table([("dataset", "Dataset"), ("condition", "Input"), ("run", "Run"),
               ("tn", "TN"), ("fp", "FP"), ("fn", "FN"), ("tp", "TP"),
               ("videos_with_decode_failures", "Videos with decode failure"),
               ("videos_with_face_failures", "Videos with face failure"),
               ("decode_frame_failures", "Decode frame failures"), ("face_frame_failures", "Face frame failures"),
               ("videos_with_compression_failures", "CRF failures")], metrics) if metrics else "Pending.",
        "### AUROC and paired differences",
        table([("dataset", "Dataset"), ("comparison", "Comparison"), ("videos", "Videos"),
               ("estimate", "Estimate"), ("ci95", "95% interval")], compact_intervals) if intervals else "Pending.",
        *findings(metrics, intervals, validation),
        "### Hardware",
        table([("dataset", "Stage"), ("processor", "Processor"), ("cpu_threads", "CPU threads"),
               ("device", "Device"), ("accelerator", "Accelerator"), ("cuda", "CUDA")],
              [dict(dataset=result["run"] + " validation/training", **hardware)
               for result in validation for hardware in result["environments"]] +
              [dict(dataset="Demo CPU", **selection["cpu_environment"])] +
              [dict(dataset=item["dataset"], **item["environment"]) for item in contexts]),
        *figures,
    ]
    (output / "FINAL_REPORT.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return output / "FINAL_REPORT.md"


def column_sets():
    validation = [("run", "Run"), ("val_auc", "Validation AUROC"), ("threshold", "Threshold"),
                  ("best_epoch", "Best epoch"), ("epochs_run", "Epochs"),
                  ("training_seconds", "Training seconds"), ("total_parameters", "Parameters"),
                  ("best_epoch_trainable_parameters", "Trainable parameters at best epoch")]
    metrics = [("dataset", "Dataset"), ("condition", "Input"), ("run", "Run"), ("authentic", "Authentic"),
               ("face_swapped", "Face-swapped"), ("assessed", "Assessed"), ("coverage", "Coverage"),
               ("roc_auc", "AUROC"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
               ("accuracy", "Accuracy"), ("false_positive_rate", "FPR"), ("threshold", "Threshold"),
               ("median_seconds", "Median s"), ("p95_seconds", "P95 s")]
    return validation, metrics


def findings(metrics, intervals, validation):
    sections = ["### Interpretation"]
    baselines = {row["run"]: row["val_auc"] for row in validation}
    for run in ABLATIONS:
        delta = baselines[run] - baselines["E1"]
        sections.append(f"- {run} changed validation AUROC by {delta:+.3f} relative to E1.")
    external = [row for row in metrics if row["dataset"].startswith("dfdc") and row["condition"] == "original"
                and row["roc_auc"] is not None]
    if external:
        highest = max(row["roc_auc"] for row in external)
        leaders = ", ".join(row["run"] for row in external if row["roc_auc"] == highest)
        sections.append(f"- {leaders} had the highest observed original external AUROC ({highest:.3f}).")
    else:
        sections.append("- The external generalization ranking is pending.")
    for interval in intervals:
        if "minus" in interval["comparison"] and interval["estimate"] is not None:
            sections.append(f"- {interval['dataset']} {interval['comparison']} changed paired AUROC "
                            f"by {interval['estimate']:+.3f} across {interval['videos']} videos.")
    lacking = [row for row in metrics if row["coverage"] is not None]
    if lacking:
        weakest = min(lacking, key=lambda row: row["coverage"])
        sections.append(f"- The lowest assessment coverage was {weakest['coverage']:.1%} "
                        f"for {weakest['run']} on {weakest['dataset']} ({weakest['condition']}).")
    sections.append("Review the recorded failures before describing qualitative causes. Add study findings after participants complete the protocol.")
    return sections
