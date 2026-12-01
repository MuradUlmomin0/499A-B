"""Export a balanced demonstration sample from the frozen CP1 test split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text())
    names = ("test.manifest.json", "test_features.npy", "test_labels.npy")
    hashes = {name: digest(args.source / name) for name in names}
    if not frozen["cp1_complete"] or any(
        value != frozen["prepared_file_sha256"][name] for name, value in hashes.items()
    ):
        raise ValueError("Input does not match the frozen CP1 test split.")

    manifest = json.loads((args.source / names[0]).read_text())
    if manifest["role"] != "test" or manifest["testing_only"]:
        raise ValueError("Automatic replay requires the recorded test partition.")
    contract = manifest["contract"]
    classes = contract["class_names"]
    benign = classes.index("BenignTraffic")
    features = np.load(args.source / names[1], mmap_mode="r", allow_pickle=False)
    labels = np.load(args.source / names[2], mmap_mode="r", allow_pickle=False)
    rng = np.random.default_rng(42)
    chosen = rng.permutation(np.concatenate((
        rng.choice(np.flatnonzero(labels == benign), size=24, replace=False),
        rng.choice(np.flatnonzero(labels != benign), size=24, replace=False),
    )))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "features.npz", features=np.array(features[chosen], copy=True),
        feature_names=np.array(contract["feature_names"]), class_names=np.array(classes),
    )
    manifest.update(partition_name="automatic_replay", role="predict", data_path="features.npz",
                    preprocessing_path="../research_cp1_v1/preprocessing.json")
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "answers.json", {"class_ids": labels[chosen].tolist()})
    write_json(args.output / "provenance.json", {
        "source_role": "test",
        "source_sha256": hashes,
        "freeze_sha256": digest(args.freeze),
        "sampling_seed": 42,
        "normal_rows": 24,
        "attack_rows": 24,
        "source_indices_in_replay_order": chosen.tolist(),
        "selection": "Random without replacement within binary label groups, then shuffled. No model outputs used.",
    })


if __name__ == "__main__":
    main()
