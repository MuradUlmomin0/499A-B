"""Export compact dashboard charts from the verified N-BaIoT result directory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def curve_summary(scores, attack):
    """Integrate over every distinct threshold, then reduce only display points."""
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    boundaries = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    true_alerts = np.cumsum(attack[order])[boundaries]
    false_alerts = boundaries + 1 - true_alerts
    recall = np.r_[0.0, true_alerts / true_alerts[-1]]
    fpr = np.r_[0.0, false_alerts / false_alerts[-1]]
    precision = np.r_[1.0, true_alerts / (boundaries + 1)]
    sample = np.unique(np.linspace(0, len(recall) - 1, num=73, dtype=int))
    return {
        "rocAuc": float(np.trapezoid(recall, fpr)),
        "averagePrecision": float(np.dot(np.diff(recall), precision[1:])),
        "roc": np.round(np.column_stack((fpr[sample], recall[sample])), 6).tolist(),
        "pr": np.round(np.column_stack((recall[sample], precision[sample])), 6).tolist(),
    }


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(root, snapshot_path):
    summary_path = root / "analysis/verified_summary.json"
    snapshot = json.loads(snapshot_path.read_text())
    if digest(summary_path) != snapshot["summarySha256"] or digest(root / "freeze.json") != snapshot["freezeSha256"]:
        raise ValueError("The results do not match the dashboard snapshot")
    summary = json.loads(summary_path.read_text())
    class_names = summary["classes"]
    source_points = {
        (row["fold"], row["seed"], row["scorer"]): row["counts"]
        for row in summary["per_case_counts_and_metrics"]
        if row["policy"] == "source_cutoff_full_target"
    }
    cases = {}
    for case in snapshot["cases"]:
        device, seed = case["device"], case["seed"]
        folder = root / f"fold-{device}/seed-{seed}"
        artifact = json.loads((folder / "result.json").read_text())
        data_path = folder / "data.npz"
        if artifact["freeze_sha256"] != snapshot["freezeSha256"] or digest(data_path) != artifact["artifact_sha256"]["data.npz"]:
            raise ValueError(f"Artifact digest mismatch for {folder}")
        with np.load(data_path, allow_pickle=False) as data:
            labels, scores = data["labels"], data["scores"]
        class_support = np.bincount(labels, minlength=len(class_names)).tolist()
        attack = labels != 0
        case_details = {}
        for index, scorer in enumerate(snapshot["scorers"]):
            key = (device, seed, scorer)
            point = source_points.pop(key)
            column = scores[:, index]
            threshold = artifact["scorers"][scorer]["source_cutoff"]["threshold"]
            if not np.isfinite(column).all():
                raise ValueError(f"Invalid scores for {key}")
            counts = np.bincount(labels[column > threshold], minlength=len(class_names)).tolist()
            saved = case["scores"][scorer]
            if (class_support != point["support"] or counts != point["alerted"]
                or (counts[0], sum(counts[1:])) != (saved["falseAlerts"], saved["attackAlerts"])):
                raise ValueError(f"Operating-point mismatch for {key}")
            case_details[scorer] = {"alerted": counts, **curve_summary(column, attack)}
        cases[f"{device}-{seed}"] = {"support": class_support, "scores": case_details}
    if source_points:
        raise ValueError("Dashboard omitted verified cases")
    return {"summarySha256": snapshot["summarySha256"], "classes": class_names, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    details = build(args.results, args.snapshot)
    args.output.write_text(json.dumps(details, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Exported {sum(len(case['scores']) for case in details['cases'].values())} verified cases")


if __name__ == "__main__":
    main()
