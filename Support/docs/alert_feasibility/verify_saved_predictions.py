#!/usr/bin/env python3
"""Independently verify the derived CP7 CSVs against stored labels and predictions."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def verify(repository, output):
    evidence = repository / 'support/docs/cp7_evidence'
    freeze = json.loads((evidence / 'frozen_manifest.json').read_bytes())
    manifest_path = repository / 'data/processed/research_cp1_v1/test.manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    class_names = manifest['contract']['class_names']
    benign_id = class_names.index('BenignTraffic')
    labels_bytes = manifest_path.with_name('test_labels.npy').read_bytes()
    frozen_labels_path = str(Path(freeze['test_manifest']).with_name('test_labels.npy'))
    assert sha256(labels_bytes).hexdigest() == freeze['input_sha256'][frozen_labels_path]
    labels = np.load(BytesIO(labels_bytes), allow_pickle=False)
    assert labels.dtype.kind in 'iu' and labels.shape == (freeze['test_rows'],)
    assert ((0 <= labels) & (labels < len(class_names))).all()
    label_support = np.bincount(labels, minlength=len(class_names))
    class_rows = read_csv(output / 'binary_label_support.csv')
    assert len(class_rows) == len(class_names)
    for class_id, row in enumerate(class_rows):
        assert row['class_id'] == str(class_id)
        assert row['class_name'] == class_names[class_id]
        assert row['binary_label'] == ('benign' if class_id == benign_id else 'attack')
        assert int(row['test_support']) == label_support[class_id]

    truth = labels != benign_id
    runs = read_csv(output / 'binary_metrics_per_run.csv')
    assert len(runs) == len({row['case'] for row in runs}) == 48
    rates_by_group = defaultdict(dict)
    with ZipFile(evidence / 'test_results_and_analysis.zip') as archive:
        for row in runs:
            result_member = Path(row['source_archive_member'])
            saved_result = json.loads(archive.read(result_member.as_posix()))
            case = saved_result['case']
            attack_state = 'poisoned' if case['attacked'] else 'clean'
            assert (row['case'], row['method'], row['partition'], row['attack_state'], row['seed']) == (
                case['name'], case['method'], case['condition'], attack_state, str(case['seed']))
            member = result_member.with_name('predictions.npz').as_posix()
            with np.load(BytesIO(archive.read(member)), allow_pickle=False) as arrays:
                prediction = arrays['predictions']
            assert prediction.dtype.kind in 'iu' and prediction.shape == labels.shape
            assert ((0 <= prediction) & (prediction < len(class_names))).all()
            prediction = prediction != benign_id
            tp = int(np.count_nonzero(truth & prediction))
            tn = int(np.count_nonzero(~truth & ~prediction))
            fp = int(np.count_nonzero(~truth & prediction))
            fn = int(np.count_nonzero(truth & ~prediction))
            assert tuple(int(row[k]) for k in ('tp', 'tn', 'fp', 'fn')) == (tp, tn, fp, fn), row['case']
            assert int(row['test_rows']) == tp + tn + fp + fn
            assert int(row['attack_support']) == tp + fn
            assert int(row['benign_support']) == tn + fp
            rates = dict(attack_recall=Fraction(tp, tp + fn),
                         false_positive_rate=Fraction(fp, fp + tn),
                         attack_precision=Fraction(tp, tp + fp))
            for rate, value in rates.items():
                assert isclose(float(value), float(row[rate]), rel_tol=0, abs_tol=1e-15), row['case']
            rates_by_group[case['method'], case['condition'], attack_state][case['seed']] = rates

    summary = read_csv(output / 'binary_metrics_summary.csv')
    seen_groups = set()
    for row in summary:
        group = (row['method'], row['partition'], row['attack_state'])
        assert group not in seen_groups, group
        seen_groups.add(group)
        rates_by_seed = rates_by_group[group]
        assert sorted(rates_by_seed) == [42, 43, 44] and row['seeds'] == '42,43,44'
        assert int(row['seed_count']) == len(rates_by_seed)
        assert int(row['test_rows_per_run']) == len(truth)
        assert int(row['attack_support_per_run']) == int(np.count_nonzero(truth))
        assert int(row['benign_support_per_run']) == int(np.count_nonzero(~truth))
        for rate in ('attack_recall', 'false_positive_rate', 'attack_precision'):
            values = [rates[rate] for rates in rates_by_seed.values()]
            exact_mean = sum(values) / len(values)
            sample_variance = sum((value - exact_mean) ** 2 for value in values) / (len(values) - 1)
            assert isclose(float(exact_mean), float(row[f'{rate}_mean']), rel_tol=0, abs_tol=1e-15), group
            assert isclose(sqrt(sample_variance), float(row[f'{rate}_sample_sd']), rel_tol=0, abs_tol=1e-15), group
    assert len(seen_groups) == 16 and seen_groups == set(rates_by_group)
    print('Independently matched 48 binary count tables and 16 seed summaries to the archived predictions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.repo, args.output)


if __name__ == '__main__':
    main()
