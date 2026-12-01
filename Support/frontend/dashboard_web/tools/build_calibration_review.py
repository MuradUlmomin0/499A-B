"""Export a post-review, grouped offline calibration comparison from frozen scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FRACTIONS = (5, 10, 20, 50)
SPLIT_SEEDS = tuple(range(20))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cutoff(benign_scores):
    """The fixed one-percent budget uses a strict greater-than comparison."""
    budget = len(benign_scores) // 100
    index = len(benign_scores) - 1 - budget
    return np.partition(benign_scores, index)[index]


def groups_for_calibration(group_ids, benign):
    unique, indices, sizes = np.unique(group_ids[benign], return_inverse=True, return_counts=True)
    eligible = np.flatnonzero(~np.isin(unique, np.unique(group_ids[~benign])))
    if not len(eligible):
        raise ValueError("No benign-only exact-input groups are available.")
    return indices, sizes, eligible


def selections(indices, sizes, eligible, count):
    """Choose whole groups. Reusing each permutation makes sizes nested."""
    for seed in SPLIT_SEEDS:
        order = np.random.default_rng(seed).permutation(eligible)
        totals = np.cumsum(sizes[order])
        group_mask = np.zeros(len(sizes), dtype=bool)
        previous = 0
        for fraction in FRACTIONS:
            target = count * fraction / 100
            length = min(len(order), int(np.searchsorted(totals, target)) + 1)
            if length > 1 and abs(totals[length - 2] - target) <= abs(totals[length - 1] - target):
                length -= 1
            group_mask[order[previous:length]] = True
            previous = length
            yield seed, fraction, group_mask[indices]


def summary(values):
    return [float(np.mean(values)), float(np.min(values)), float(np.max(values))]


def histogram(normal, attack, before, after):
    low = min(normal.min(), attack.min(), before, after)
    high = max(normal.max(), attack.max(), before, after)
    edges = np.linspace(low, high if high > low else low + 1, 33)
    return {
        "edges": edges.round(7).tolist(),
        "normal": (np.histogram(normal, bins=edges)[0] / len(normal)).round(6).tolist(),
        "attack": (np.histogram(attack, bins=edges)[0] / len(attack)).round(6).tolist(),
        "sourceCutoff": float(before), "deviceCutoff": float(after),
    }


def evaluate_case(labels, scores, groups, artifact, frozen_scores, scorer_names):
    benign = labels == 0
    n_benign = int(benign.sum())
    group_indices, group_sizes, eligible = groups_for_calibration(groups, benign)
    normal = scores[benign]
    attack = scores[~benign]
    sorted_normal = np.ascontiguousarray(np.sort(normal.T, axis=1))
    sorted_attack = np.ascontiguousarray(np.sort(attack.T, axis=1))
    results = {scorer: {fraction: [] for fraction in FRACTIONS} for scorer in scorer_names}
    samples = {}
    source_thresholds = []
    for index, scorer in enumerate(scorer_names):
        value = artifact["scorers"][scorer]["source_cutoff"]["threshold"]
        source_thresholds.append(value)
        source = frozen_scores[scorer]
        normal_count = len(normal) - sorted_normal[index].searchsorted(value, "right")
        attack_count = len(attack) - sorted_attack[index].searchsorted(value, "right")
        if (normal_count, attack_count, len(normal), len(attack)) != (
            source["falseAlerts"], source["attackAlerts"], source["benignRows"], source["attackRows"]
        ):
            raise ValueError(f"Frozen score counts do not match for {scorer}.")
    for split_seed, fraction, calibration in selections(group_indices, group_sizes, eligible, n_benign):
        count = int(calibration.sum())
        if not 100 <= count < n_benign:
            raise ValueError("Insufficient calibration rows or no remaining benign evaluation rows.")
        cal = normal[calibration]
        for index, name in enumerate(scorer_names):
            original = source_thresholds[index]
            device = cutoff(cal[:, index])
            local_fp = np.count_nonzero(cal[:, index] > device)
            if local_fp > count // 100:
                raise ValueError("Calibration budget exceeded.")
            remaining = n_benign - count
            original_fp = n_benign - sorted_normal[index].searchsorted(original, "right") - np.count_nonzero(cal[:, index] > original)
            device_fp = n_benign - sorted_normal[index].searchsorted(device, "right") - local_fp
            before_recall = 1 - sorted_attack[index].searchsorted(original, "right") / len(attack)
            after_recall = 1 - sorted_attack[index].searchsorted(device, "right") / len(attack)
            results[name][fraction].append([count, original_fp / remaining, device_fp / remaining,
                                            before_recall, after_recall, device])
            if split_seed == 0:
                samples[name, fraction] = histogram(normal[~calibration, index], attack[:, index], original, device)
    return {
        name: {
            fraction: {
                **dict(zip(("calibrationRows", "sourceFpr", "deviceFpr", "sourceRecall", "deviceRecall", "deviceThreshold"),
                           map(summary, zip(*runs, strict=True)), strict=True)),
                "histogram": samples[name, fraction],
                "sourceThreshold": source_thresholds[index],
            } for fraction, runs in results[name].items()
        } for index, name in enumerate(scorer_names)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("dashboard_snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    snapshot = json.loads(args.dashboard_snapshot.read_text())
    freeze = args.study / "freeze.json"
    if digest(freeze) != snapshot["freezeSha256"]:
        raise ValueError("This directory is not the study used by the saved dashboard results.")
    scorers = json.loads(freeze.read_text())["scorers"]
    if scorers != list(snapshot["scorers"]):
        raise ValueError("Unexpected scorer order.")
    cases = {}
    for case in snapshot["cases"]:
        device, seed = case["device"], case["seed"]
        source = args.study / f"fold-{device}/seed-{seed}"
        artifact = json.loads((source / "result.json").read_text())
        path = source / "data.npz"
        if artifact["freeze_sha256"] != snapshot["freezeSha256"] or digest(path) != artifact["artifact_sha256"]["data.npz"]:
            raise ValueError(f"Artifact does not match the frozen case: {source}")
        with np.load(path, allow_pickle=False) as values:
            cases[f"{device}-{seed}"] = evaluate_case(values["labels"], values["scores"],
                                                       values["target_input_groups"], artifact, case["scores"], scorers)
        print(f"Verified and evaluated device {device}, training run {seed}.", flush=True)
    data = {"freezeSha256": snapshot["freezeSha256"], "splitSeeds": SPLIT_SEEDS, "fractions": FRACTIONS, "cases": cases}
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
