#!/usr/bin/env python3
"""Calculate binary detection metrics from the frozen CP7 test confusion matrices."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
from zipfile import ZipFile

EVIDENCE = Path('support/docs/cp7_evidence')
TEST_MANIFEST = Path('data/processed/research_cp1_v1/test.manifest.json')
EVALUATIONS = PurePosixPath('support/results/cp7_v1/evaluations')
METHODS = ('fedavg', 'fedmade', 'temporal', 'fusion')
PARTITIONS = ('iid', 'dirichlet')
ATTACK_STATES = ('clean', 'poisoned')
SEEDS = (42, 43, 44)
GROUP_FIELDS = ('method', 'partition', 'attack_state')
RATES = ('attack_recall', 'false_positive_rate', 'attack_precision')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_digest(path):
    with path.open('rb') as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def binary_counts(result, class_names, benign_id, expected_rows):
    metrics = result['metrics']
    matrix = metrics['confusion_matrix']
    n_classes = len(class_names)
    require(len(matrix) == n_classes and all(len(row) == n_classes for row in matrix),
            'Unexpected confusion matrix shape')
    require(all(type(value) is int and value >= 0 for row in matrix for value in row),
            'Confusion matrices must contain nonnegative integer counts')
    supports = [sum(row) for row in matrix]
    require(sum(supports) == result['test_rows'] == expected_rows,
            'Matrix totals differ from the frozen test population')
    require([(c['class_id'], c['class_name'], c['support']) for c in metrics['per_class']]
            == list((i, name, supports[i]) for i, name in enumerate(class_names)),
            'Result classes and support differ from the frozen label map and confusion matrix')

    tn = matrix[benign_id][benign_id]
    fp = supports[benign_id] - tn
    fn = sum(row[benign_id] for row in matrix) - tn
    tp = expected_rows - tn - fp - fn
    require(tp >= 0 and tp + fn > 0 and tn + fp > 0 and tp + fp > 0,
            'The binary confusion matrix has an invalid count or undefined metric')
    return supports, dict(tp=tp, tn=tn, fp=fp, fn=fn,
                          attack_recall=tp / (tp + fn), false_positive_rate=fp / (fp + tn),
                          attack_precision=tp / (tp + fp))


def audit(repository):
    evidence_dir = repository / EVIDENCE
    verification = json.loads((evidence_dir / 'verification.json').read_bytes())
    freeze_bytes = (evidence_dir / 'frozen_manifest.json').read_bytes()
    freeze_digest = sha256(freeze_bytes).hexdigest()
    require(freeze_digest == verification['freeze_sha256'], 'Frozen manifest digest mismatch')
    freeze = json.loads(freeze_bytes)
    expected_rows = freeze['test_rows']
    require(freeze['protocol'] == 'cp7_final_comparison_v1' and expected_rows == 724_992,
            'Unexpected CP7 freeze protocol or population')
    frozen_test_manifest = freeze['test_manifest']
    require(PurePosixPath(frozen_test_manifest).parts[-len(TEST_MANIFEST.parts):] == TEST_MANIFEST.parts,
            'Unexpected frozen test manifest location')
    test_manifest = repository / TEST_MANIFEST
    test_manifest_bytes = test_manifest.read_bytes()
    require(sha256(test_manifest_bytes).hexdigest() == freeze['input_sha256'][frozen_test_manifest],
            'Frozen test manifest digest mismatch')
    contract = json.loads(test_manifest_bytes)['contract']
    class_names = contract['class_names']
    require(contract['num_classes'] == len(class_names) == len(set(class_names)) == 34
            and 'BenignTraffic' in class_names, 'Invalid frozen class map')
    benign_id = class_names.index('BenignTraffic')

    archive_path = evidence_dir / 'test_results_and_analysis.zip'
    require(file_digest(archive_path) == verification['results_archive_sha256'],
            'Results archive digest mismatch')
    archive_manifest = json.loads((evidence_dir / 'results_archive_manifest.json').read_bytes())
    expected_groups = set(product(METHODS, PARTITIONS, ATTACK_STATES, SEEDS))
    frozen_cases = {case['name']: case for case in freeze['cases']}
    require(len(freeze['cases']) == len(frozen_cases) == len(expected_groups),
            'Frozen case registry is incomplete or has duplicate entries')

    rows = []
    per_class_alerts = []
    shared_supports = None
    seen_groups = set()
    with ZipFile(archive_path) as archive:
        registry_bytes = archive.read(str(EVALUATIONS / 'progress.json'))
        require(sha256(registry_bytes).hexdigest() == verification['registry_sha256'],
                'Completed evaluation registry digest mismatch')
        registry = json.loads(registry_bytes)
        require(len(registry) == len(expected_groups) and {r['name'] for r in registry} == set(frozen_cases),
                'Completed evaluations differ from the frozen matrix')
        archived_results = {name for name in archive.namelist()
                            if name.startswith(f'{EVALUATIONS}/') and name.endswith('/result.json')}
        require(len(archived_results) == len(expected_groups), 'Incorrect number of saved test results')
        for entry in registry:
            member = str(EVALUATIONS / PurePosixPath(entry['directory']).name / 'result.json')
            require(member in archived_results, f'Missing saved result for {entry["name"]}')
            result_bytes = archive.read(member)
            digest = sha256(result_bytes).hexdigest()
            require(digest == archive_manifest.get(member), f'Result digest mismatch in {member}')
            result = json.loads(result_bytes)
            case = result['case']
            require(case == frozen_cases[entry['name']] and result['freeze_sha256'] == freeze_digest,
                    f'Saved result case/freeze mismatch in {member}')
            require(result['evaluation_role'] == 'test' and result['test_scored'] is True
                    and result['training_performed'] is False and type(case['attacked']) is bool,
                    f'Unexpected evaluation declaration in {member}')
            attack_state = 'poisoned' if case['attacked'] else 'clean'
            group = (case['method'], case['condition'], attack_state, case['seed'])
            require(group in expected_groups and group not in seen_groups,
                    f'Unexpected or duplicate experiment case in {member}')
            seen_groups.add(group)
            supports, metrics = binary_counts(result, class_names, benign_id, expected_rows)
            for class_id, (name, counts) in enumerate(zip(class_names, result['metrics']['confusion_matrix'])):
                support = supports[class_id]
                per_class_alerts.append(dict(case=case['name'], class_id=class_id, true_class=name,
                                             test_records=support, nonbenign_predictions=support - counts[benign_id],
                                             exact_class_predictions=counts[class_id]))
            if shared_supports is None:
                shared_supports = supports
            require(supports == shared_supports, f'Class support differs in {member}')
            rows.append(dict(case=case['name'], method=case['method'], partition=case['condition'],
                             attack_state=attack_state, seed=case['seed'], test_rows=expected_rows,
                             attack_support=expected_rows - supports[benign_id],
                             benign_support=supports[benign_id], **metrics,
                             source_archive_member=member, source_sha256=digest))
    require(seen_groups == expected_groups, 'The full 48-case experiment matrix is required')
    rows.sort(key=lambda row: tuple(row[key] for key in (*GROUP_FIELDS, 'seed')))
    label_rows = [dict(class_id=i, class_name=name, binary_label='benign' if i == benign_id else 'attack',
                       test_support=shared_supports[i]) for i, name in enumerate(class_names)]
    return rows, label_rows, sorted(per_class_alerts, key=lambda row: (row["case"], row["class_id"]))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in GROUP_FIELDS)].append(row)
    summary = []
    for group, cases in groups.items():
        require(tuple(row['seed'] for row in cases) == SEEDS, f'Unexpected seeds in {group}')
        entry = dict(zip(GROUP_FIELDS, group))
        entry.update(seed_count=len(cases), seeds=','.join(map(str, SEEDS)),
                     test_rows_per_run=cases[0]['test_rows'],
                     attack_support_per_run=cases[0]['attack_support'],
                     benign_support_per_run=cases[0]['benign_support'])
        for metric in RATES:
            values = [row[metric] for row in cases]
            entry[f'{metric}_mean'] = mean(values)
            entry[f'{metric}_sample_sd'] = stdev(values)
        summary.append(entry)
    return summary


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd(), help='Project root, defaulting to current directory')
    parser.add_argument('--output', type=Path, required=True, help='Directory for the derived CSV files')
    args = parser.parse_args()
    results, labels, per_class_alerts = audit(args.repo)
    summary = summarize(results)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'binary_metrics_per_run.csv', results)
    write_csv(args.output / 'binary_metrics_summary.csv', summary)
    write_csv(args.output / 'binary_label_support.csv', labels)
    write_csv(args.output / "per_class_alerts.csv", per_class_alerts)
    print(f'Verified {len(results)} saved cases and {len(labels)} label supports. Produced {len(summary)} groups.')
    print(f'Each run: {results[0]["attack_support"]:,} attack and {results[0]["benign_support"]:,} benign records.')


if __name__ == '__main__':
    main()
