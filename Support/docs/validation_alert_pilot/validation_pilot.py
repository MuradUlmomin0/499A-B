#!/usr/bin/env python3
"""Describe binary alert operating points for frozen PRIVATE SHIELD models on validation."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import statistics
import sys
import time

import numpy as np
import torch


CAPS_BASIS_POINTS = (50, 100, 200, 500)
METHODS = ("fedavg", "fedmade", "temporal", "fusion")
PARTITIONS = ("iid", "dirichlet")
SEEDS = (42, 43, 44)
VALIDATION_NAMES = (
    "validation.manifest.json",
    "validation_features.npy",
    "validation_labels.npy",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_metadata(path):
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def load_registry(registry_path):
    registry, registry_hash = read_metadata(registry_path)
    if (
        registry["protocol"] != "cp7_final_comparison_v1"
        or registry["model_selection"] != "previously_frozen_final_round"
    ):
        raise ValueError("Expected the frozen CP7 final-round model registry")
    cases = registry["cases"]
    expected = {
        (method, partition, seed, attacked)
        for method in METHODS
        for partition in PARTITIONS
        for seed in SEEDS
        for attacked in (False, True)
    }
    identified = {
        (case["method"], case["condition"], case["seed"], case["attacked"])
        for case in cases
    }
    names = {case["name"] for case in cases}
    if (
        len(cases) != len(expected)
        or identified != expected
        or names != set(registry["archive_authenticated_cases"])
    ):
        raise ValueError("Frozen registry does not identify the expected 48 cases")
    return cases, registry["input_sha256"], registry_hash


def fpr_threshold(benign_scores, cap_bp):
    """Return the strict lower boundary and integer benign false-alert budget."""
    budget = len(benign_scores) * cap_bp // 10_000
    ascending_rank = len(benign_scores) - budget - 1
    return float(np.partition(benign_scores, ascending_rank)[ascending_rank]), budget


def alert_metrics(labels, alerts, support, benign_id, target_id):
    flagged = np.bincount(labels[alerts], minlength=len(support))
    correct = flagged.copy()
    correct[benign_id] = support[benign_id] - flagged[benign_id]
    attack_ids = np.arange(len(support)) != benign_id
    attack_supported = attack_ids & (support != 0)
    class_recall = [
        int(count) / int(n) if n else None for count, n in zip(correct, support)
    ]
    return {
        "fp": int(flagged[benign_id]),
        "tn": int(correct[benign_id]),
        "tp": int(flagged[attack_ids].sum()),
        "fn": int((support[attack_ids] - flagged[attack_ids]).sum()),
        "fpr": int(flagged[benign_id]) / int(support[benign_id]),
        "attack_recall": int(flagged[attack_ids].sum()) / int(support[attack_ids].sum()),
        "macro_attack_recall": float(
            np.mean(correct[attack_supported] / support[attack_supported])
        ),
        "target_class_recall": class_recall[target_id],
        "per_class_binary_correct_count": correct.tolist(),
        "per_class_binary_recall": class_recall,
    }


def predict(model, features, num_classes, benign_id, batch_size):
    attack_cols = [index for index in range(num_classes) if index != benign_id]
    scores = np.empty(len(features), dtype=np.float64)
    argmax_ids = np.empty(len(features), dtype=np.int32)
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            stop = min(start + batch_size, len(features))
            batch = torch.from_numpy(features[start:stop].copy())
            if not torch.isfinite(batch).all():
                raise ValueError(f"Nonfinite features in rows {start}:{stop}")
            logits = model(batch)
            if logits.shape != (stop - start, num_classes) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid logits for rows {start}:{stop}")
            argmax_ids[start:stop] = logits.argmax(dim=1).numpy()
            logits = logits.to(torch.float64)
            scores[start:stop] = (
                torch.logsumexp(logits[:, attack_cols], dim=1) - logits[:, benign_id]
            ).numpy()
    return scores, argmax_ids


def evaluate(model, features, labels, support, benign_id, target_id, batch_size):
    scores, argmax_ids = predict(model, features, len(support), benign_id, batch_size)
    argmax_alerts = argmax_ids != benign_id
    points = {"argmax": alert_metrics(labels, argmax_alerts, support, benign_id, target_id)}
    benign_scores = scores[labels == benign_id]
    for cap_bp in CAPS_BASIS_POINTS:
        threshold, budget = fpr_threshold(benign_scores, cap_bp)
        point = alert_metrics(labels, scores > threshold, support, benign_id, target_id)
        ties = int(np.count_nonzero(benign_scores == threshold))
        if not point["fp"] <= budget < point["fp"] + ties:
            raise RuntimeError(f"Threshold failed cap or maximality at {cap_bp} bp")
        point.update(
            threshold_log_odds=threshold,
            requested_fpr=cap_bp / 10_000,
            benign_false_positive_budget=budget,
            benign_ties_excluded=ties,
            attack_ties_excluded=int(np.count_nonzero(scores == threshold)) - ties,
        )
        points[f"{cap_bp}bp"] = point
    return points


def distribution(values):
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
    }


def grouped_summaries(runs):
    group = defaultdict(dict)
    for run in runs:
        group[(run["method"], run["condition"], run["attacked"])][run["seed"]] = run
    metrics = ("fpr", "attack_recall", "macro_attack_recall", "target_class_recall")
    group_rows, paired_rows = [], []
    for (method, partition, attacked), by_seed in sorted(group.items()):
        seeds = sorted(by_seed)
        for point in by_seed[seeds[0]]["points"]:
            summary = {
                metric: distribution([by_seed[seed]["points"][point][metric] for seed in seeds])
                for metric in metrics
            }
            group_rows.append({
                "method": method, "condition": partition, "attacked": attacked,
                "seeds": seeds, "point": point, **summary,
            })
        if not attacked or (method, partition, False) not in group:
            continue
        clean = group[method, partition, False]
        paired_seeds = sorted(clean.keys() & by_seed.keys())
        if not paired_seeds:
            continue
        for point in by_seed[paired_seeds[0]]["points"]:
            deltas = {}
            for metric in metrics[1:]:
                values = [
                    by_seed[seed]["points"][point][metric] - clean[seed]["points"][point][metric]
                    for seed in paired_seeds
                ]
                deltas[metric] = {"by_seed": dict(zip(paired_seeds, values)), **distribution(values)}
            paired_rows.append({
                "method": method, "condition": partition, "seeds": paired_seeds, "point": point,
                "poisoned_minus_clean": deltas,
            })
    return group_rows, paired_rows


def build_report(args):
    from Support.data.manifest import load_data_manifest
    from Support.models.artifact import load_model_artifact

    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    provenance, provenance_hash = read_metadata(args.provenance)
    validation_hashes = {}
    for name in VALIDATION_NAMES:
        found = digest(args.validation_dir / name)
        if found != provenance["source_sha256"][name]:
            raise ValueError(f"Validation fingerprint mismatch for {name}")
        validation_hashes[name] = found

    manifest = load_data_manifest(args.validation_dir / VALIDATION_NAMES[0])
    if manifest.role != "validation" or manifest.partition_name != "validation" or manifest.testing_only:
        raise ValueError("Only the research validation partition is supported")
    features = np.load(args.validation_dir / VALIDATION_NAMES[1], mmap_mode="r", allow_pickle=False)
    labels = np.load(args.validation_dir / VALIDATION_NAMES[2], mmap_mode="r", allow_pickle=False)
    names = manifest.contract.class_names
    benign_id = names.index("BenignTraffic")
    target_id = names.index("DoS-HTTP_Flood")
    if (
        labels.ndim != 1 or labels.dtype != np.int64 or not len(labels)
        or features.shape != (len(labels), manifest.contract.input_dim)
        or features.dtype != np.float32
        or labels.min() < 0 or labels.max() >= len(names)
    ):
        raise ValueError("Unexpected validation feature/label shape, dtype, or class IDs")
    support = np.bincount(labels, minlength=len(names))
    if not 0 < support[benign_id] < len(labels) or not support[target_id]:
        raise ValueError("Expected both benign and attack rows including the poisoning target")

    cases, model_hashes, registry_hash = load_registry(args.registry)
    smoke = [case for case in cases if (
        case["condition"] == "iid" and case["seed"] == 42 and not case["attacked"]
    )]
    priority = [case for case in cases if case["condition"] == "dirichlet"]
    ordered = smoke if args.smoke else smoke + priority + [
        case for case in cases if case not in smoke and case not in priority
    ]
    runs = []
    for case in ordered:
        run_start = time.perf_counter()
        frozen_path = Path(case["run_path"]) / "model_artifact.pt"
        path = frozen_path
        if args.results_root is not None:
            path = args.results_root / frozen_path.parent.parent.parent.name / "runs" / frozen_path.parent.name / path.name
        artifact = load_model_artifact(path)
        if artifact.artifact_sha256 != model_hashes[str(frozen_path)]:
            raise ValueError(f"Frozen model fingerprint mismatch for {case['name']}")
        if artifact.testing_only or not artifact.training_completed:
            raise ValueError(f"Expected completed research model for {case['name']}")
        artifact.contract.assert_compatible(manifest.contract)
        summary, summary_hash = read_metadata(path.with_name("run_summary.json"))
        if (
            summary["status"] != "completed" or summary["testing_only"]
            or summary["selected_round"] != 20 or summary["selection_policy"] != "final_round"
            or summary["model_artifact_sha256"] != artifact.artifact_sha256
        ):
            raise ValueError(f"Run summary does not confirm final model for {case['name']}")
        points = evaluate(artifact.model, features, labels, support, benign_id, target_id, args.batch_size)
        runs.append({
            **case, "artifact_path": str(artifact.artifact_path), "artifact_sha256": artifact.artifact_sha256,
            "run_summary_sha256": summary_hash, "selected_round": summary["selected_round"],
            "points": points,
        })
        elapsed = time.perf_counter() - run_start
        print(
            f"{case['name']} ({elapsed:.2f}s) "
            + " ".join(
                f"{name}={100 * point['fpr']:.5f}% FPR/{100 * point['attack_recall']:.3f}% recall"
                for name, point in points.items()
            ),
            flush=True,
        )

    group_rows, paired_rows = grouped_summaries(runs)
    return {
        "schema_version": 1,
        "purpose": "Exploratory validation-only descriptive operating points",
        "interpretation": (
            "Thresholds were fitted per model and per cap to these same validation rows. "
            "Rates describe the reused validation rows. Across-seed sample SDs are descriptive "
            "for three saved seeds with shared validation rows. Poisoned-minus-clean pairing is "
            "within method and partition, with separately fitted thresholds at each cap. "
            "No training, final-test reads, scoring, or method superiority claim."
        ),
        "scoring": {
            "threshold_score": "float64 logsumexp(attack logits) minus float64 benign logit",
            "threshold_units": "natural-log attack-versus-benign odds",
            "threshold_decision": "alert iff score > (FP budget + 1)th-highest benign score",
            "fp_budget": "floor(benign_support * requested_fpr) using integer basis points",
            "argmax_decision": "alert iff multiclass largest logit names an attack class",
            "per_class_binary_recall": (
                "For attack classes, fraction labeled attack regardless of predicted family. "
                "For benign, fraction labeled benign (specificity)."
            ),
            "macro_attack_recall": "Arithmetic mean of binary recall across supported attack classes",
            "rates": "fractions; multiply by 100 for percent and paired differences for percentage points",
            "fpr_caps_basis_points": list(CAPS_BASIS_POINTS),
        },
        "validation": {
            "directory": str(args.validation_dir.resolve()), "source_sha256": validation_hashes,
            "manifest_preprocessing_sha256": manifest.contract.preprocessing_sha256,
            "rows": len(labels), "benign_class_id": benign_id, "target_class_id": target_id,
            "benign_support": int(support[benign_id]), "attack_support": int(support.sum() - support[benign_id]),
            "class_names": names, "class_support": support.tolist(),
        },
        "provenance": {
            "validation_hash_source": str(args.provenance.resolve()),
            "validation_hash_source_sha256": provenance_hash,
            "frozen_model_registry": str(args.registry.resolve()),
            "frozen_model_registry_sha256": registry_hash,
            "artifact_loader_path": str(Path(sys.modules["Support.models.artifact"].__file__).resolve()),
        },
        "runtime": {
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(), "batch_size": args.batch_size,
            "numpy_version": np.__version__, "torch_version": torch.__version__,
            "python_version": sys.version.split()[0], "elapsed_seconds": time.perf_counter() - started,
            "max_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "runs": runs,
        "group_by_seed": group_rows,
        "paired_poisoned_minus_clean": paired_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, help="Override the frozen results directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--smoke", action="store_true", help="Four clean IID seed-42 models")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size requires a positive integer")
    report = build_report(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print(f"Wrote {len(report['runs'])} models to {args.output}", flush=True)


if __name__ == "__main__":
    main()
