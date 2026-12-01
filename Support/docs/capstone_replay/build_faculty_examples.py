"""Rebuild curated demo from the validation split and saved IID seed-42 models.

Run from the project root with its Python environment. Never reads test data.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from Support.models.artifact import load_model_artifact
from Support.data.contract import ModelDataContract

ROOT = Path.cwd()
WEIGHTS = {
    'fedavg': ROOT / 'Support/results/cp2_v1/runs/cp2_iid_seed42_20261110T161835890702Z_f7a41338/model_artifact.pt',
    'fedmade': ROOT / 'Support/results/cp3_v1/runs/cp3_iid_seed42_20261112T115908901406Z_bc653a86/model_artifact.pt',
}

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation', type=Path, help='Directory containing prepared validation arrays')
    parser.add_argument('output', type=Path, help='New directory for demonstration assets')
    args = parser.parse_args()
    source = args.validation
    output = args.output
    torch.set_num_threads(1)
    manifest = json.loads((source / 'validation.manifest.json').read_text())
    if manifest['role'] != 'validation':
        raise ValueError('Faculty replay must be built from the validation role.')
    contract = ModelDataContract.from_dict(manifest['contract'])
    x = np.load(source / 'validation_features.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(source / 'validation_labels.npy', mmap_mode='r', allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != contract.input_dim or len(y) != len(x):
        raise ValueError('Validation arrays do not match their manifest.')
    # This bounded, ordered scan is deliberately not a performance evaluation.
    n = min(20000, len(y))
    scanned = torch.from_numpy(np.array(x[:n], dtype=np.float32, copy=True))
    predictions = {}
    hashes = {}
    for key, path in WEIGHTS.items():
        artifact = load_model_artifact(path)
        contract.assert_compatible(artifact.contract)
        hashes[key] = artifact.artifact_sha256
        with torch.inference_mode():
            predictions[key] = artifact.model(scanned).argmax(dim=1).numpy()
    labels = np.asarray(y[:n])
    # First record for each specified class gives visible, varied categories.
    wanted = ['BenignTraffic', 'DDoS-ICMP_Flood', 'DDoS-SYN_Flood',
              'DoS-TCP_Flood', 'Mirai-udpplain', 'Recon-PortScan']
    chosen = []
    for name in wanted:
        matches = np.flatnonzero(labels == contract.class_names.index(name))
        if not len(matches):
            raise ValueError(f'{name} missing from first {n} validation rows')
        chosen.append(int(matches[0]))
    disagreement = np.flatnonzero(predictions['fedavg'] != predictions['fedmade'])
    if not len(disagreement):
        raise ValueError('No model disagreement in bounded scan')
    chosen.append(int(disagreement[0]))
    wrong = np.flatnonzero((predictions['fedavg'] != labels) | (predictions['fedmade'] != labels))
    if not len(wrong):
        raise ValueError('No wrong prediction in bounded scan')
    chosen.append(int(wrong[0]))
    chosen = list(dict.fromkeys(chosen))
    rows = []
    for i, src in enumerate(chosen):
        class_id = int(y[src])
        rows.append({'row_index': i, 'source_index': src, 'true_class_id': class_id,
                     'true_class_name': contract.class_names[class_id]})
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'features.npz', features=np.array(x[chosen], copy=True),
                        feature_names=np.array(contract.feature_names), class_names=np.array(contract.class_names))
    manifest.update(partition_name='faculty_replay', role='predict', data_path='features.npz',
                    preprocessing_path='../research_cp1_v1/preprocessing.json')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'answers.json').write_text(json.dumps({'rows': rows}, indent=2) + '\n')
    record = {'scan': {'partition': 'validation', 'start_inclusive': 0, 'end_exclusive': n,
                       'selection': 'first occurrence of each named class, first disagreement, first error; deduplicate in order'},
              'source_sha256': {name: digest(source / name) for name in ['validation.manifest.json', 'validation_features.npy', 'validation_labels.npy']},
              'model_sha256': hashes,
              'predictions': [{'row_index': i, **{k: {'class_id': int(v[src]), 'class_name': contract.class_names[int(v[src])]} for k, v in predictions.items()}} for i, src in enumerate(chosen)],
              'note': 'Curated illustrative validation examples, selected using model outputs. Not a benchmark or an unbiased performance estimate; no final-test records were read.'}
    (output / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'rows': rows, 'predictions': record['predictions'], 'model_sha256': hashes}, indent=2))

if __name__ == '__main__':
    main()
