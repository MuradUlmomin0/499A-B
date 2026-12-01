"""Load bundled checkpoints and run predictions for the dashboard."""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from threading import RLock
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from Support.Utils.prepared_config import load_prepared_config
from Support.Utils.runtime_paths import load_json
from Support.data.manifest import load_data_manifest
from Support.data.prepared import load_prepared_data
from Support.evaluation.predict import predict_prepared_data
from Support.models.artifact import load_model_artifact

ROOT=Path(__file__).resolve().parents[2]
FACULTY_REPLAY = Path('data/processed/faculty_replay')
SENSITIVITY_GROUPS = {
    'timing': ('Timing measurements', ('flow_duration', 'IAT')),
    'rate': ('Traffic-rate measurements', ('Rate', 'Srate', 'Drate')),
}
MODELS={
    'fedavg':('FedAvg','cp2_iid_seed42'),
    'fedmade':('FedMADE (adapted)','cp3_iid_seed42'),
    'temporal':('Temporal trust','cp4_iid_seed42'),
    'fusion':('Fusion','cp6_fused_clean_iid_seed42'),
}


class FrontendError(ValueError):
    """A local demonstration input is invalid or incompatible."""


class UnavailableError(FrontendError):
    """An optional asset is absent from this package."""


@dataclass(frozen=True)
class ModelChoice:
    key:str
    label:str
    artifact_path:Path|None
    available:bool
    reason:str=''


@dataclass(frozen=True)
class PredictionView:
    model_key:str
    model_label:str
    model_name:str
    artifact_sha256:str
    frame:pd.DataFrame
    feature_preview:pd.DataFrame
    class_names:tuple[str,...]
    testing_only:bool
    inference_ms: float = 0.0

    def csv_bytes(self):
        return self.frame.to_csv(index=False).encode('utf-8')


def _local(path,root):
    path=Path(path).resolve()
    if not path.is_relative_to(root):
        raise FrontendError('Demo assets must be inside this project folder.')
    return path


def _checksum(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _check_asset(path,root):
    """Verify installed assets when the full package inventory is present."""
    path=_local(path,root)
    if not path.is_file():raise UnavailableError('A required local demo asset is missing.')
    actual=_checksum(path)
    inventory=root/'Support/runtime_manifest.json'
    if inventory.is_file():
        try:
            record=json.loads(inventory.read_text());expected=record['assets'][str(path.relative_to(root))]
        except (KeyError,ValueError) as exc:
            raise FrontendError('The demo asset is not listed in the runtime package.') from exc
        if actual!=expected:raise FrontendError('The demo asset does not match its packaged checksum.')
    return actual


class PredictionService:
    """Cache one artifact and serialize inference across browser sessions."""
    def __init__(self,root=ROOT):
        self.root=Path(root).resolve();self._lock=RLock();self._artifact=None;self._cache_key=None
        torch.set_num_threads(1)

    def catalog(self):
        choices=[]
        for key,(label,_) in MODELS.items():
            config=self.root/f'Support/configs/demo_{key}.yaml'
            if key=='fedavg' and not config.is_file():config=self.root/'Support/configs/demo_predict.yaml'
            try:
                c=load_prepared_config(config);path=_local(c['model']['artifact_path'],self.root)
                available=path.is_file()
                choices.append(ModelChoice(key,label,path,available,'' if available else 'Saved model is not included in this package.'))
            except (OSError,ValueError,TypeError):
                choices.append(ModelChoice(key,label,None,False,'Demo configuration is missing or invalid.'))
        return choices

    def _demo(self, contract=None, *, faculty=False):
        try:
            if faculty:
                path = _local(self.root / FACULTY_REPLAY / 'manifest.json', self.root)
            else:
                config = load_prepared_config(self.root / 'Support/configs/demo_predict.yaml')
                dataset = config['dataset']
                path = _local(dataset['manifest_path'], self.root)
                expected_path = self.root / 'data/processed/demo_predict/manifest.json'
                if config['mode'] != 'predict' or dataset['expected_role'] != 'predict' or path != expected_path:
                    raise FrontendError('This screen accepts the bundled prediction demo only.')

            _check_asset(path, self.root)
            manifest = load_data_manifest(path)
            if manifest.role != 'predict':
                raise FrontendError('Demo data must have the prediction role.')
            _check_asset(manifest.data_path, self.root)
            if manifest.preprocessing_path is not None:
                _check_asset(manifest.preprocessing_path, self.root)

            # Check the uncompressed size and array shape before loading the records.
            with ZipFile(manifest.data_path) as archive:
                if sum(member.file_size for member in archive.infolist()) > 2 * 1024**2:
                    raise FrontendError('The bundled prediction data exceeds the demo size limit.')
                with archive.open('features.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, _ = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise FrontendError('Unsupported prediction array format.')
                if len(shape) != 2 or not 1 <= shape[0] <= 20:
                    raise FrontendError('The demo input must contain 1 to 20 records.')

            data = load_prepared_data(path, expected_role='predict', expected_contract=contract)
            if faculty and data.has_labels:
                raise FrontendError('The comparison inputs must be packaged separately from their labels.')
            return data
        except FrontendError:
            raise
        except Exception as exc:
            raise FrontendError('Prepared demo data is missing, invalid, or incompatible with the model contract.') from exc

    def demo_summary(self):
        data = self._demo()
        contract = data.manifest.contract
        return {
            'records': len(data.dataset),
            'features': contract.input_dim,
            'classes': contract.num_classes,
            'hidden_dims': list(contract.hidden_dims),
            'testing_only': data.manifest.testing_only,
        }

    def faculty_count(self):
        return len(self._demo(faculty=True).dataset)

    def faculty_answer(self, row_index):
        path = self.root / FACULTY_REPLAY / 'answers.json'
        _check_asset(path, self.root)
        data = self._demo(faculty=True)
        answers = load_json(path.read_text())['rows']
        if len(answers) != len(data.dataset) or not 0 <= row_index < len(answers):
            raise FrontendError('Faculty replay answer is unavailable.')
        answer = answers[row_index]
        class_names = data.manifest.contract.class_names
        label_id = answer['true_class_id']
        if (answer['row_index'] != row_index or type(label_id) is not int
                or not 0 <= label_id < len(class_names) or answer['true_class_name'] != class_names[label_id]):
            raise FrontendError('Faculty replay answer does not match the class contract.')
        return answer

    def faculty_sensitivity(self, row_index, group, target):
        if group not in SENSITIVITY_GROUPS:
            raise FrontendError('Choose a supported input group.')
        label, fields = SENSITIVITY_GROUPS[group]
        results = []
        features = None
        for key in ('fedavg', 'fedmade'):
            original = self.predict_record(key, row_index, faculty=True)
            if target not in original.class_names:
                raise FrontendError('Choose a class in the saved model contract.')
            score_column = f'probability_{original.class_names.index(target)}'
            adjusted = self._predict(key, row_index, faculty=True, replace_group=fields)
            if adjusted.artifact_sha256 != original.artifact_sha256:
                raise FrontendError('The saved model changed during the comparison.')
            changed = [
                {'name': name, 'original': float(original.feature_preview[name].iloc[0]),
                 'adjusted': float(adjusted.feature_preview[name].iloc[0])}
                for name in fields
            ]
            if features is not None and changed != features:
                raise FrontendError('The two models received different input measurements.')
            features = changed
            results.append({
                'name': original.model_label,
                'original_class': original.frame['class_name'].iloc[0],
                'adjusted_class': adjusted.frame['class_name'].iloc[0],
                'score_before': float(original.frame[score_column].iloc[0]),
                'score_after': float(adjusted.frame[score_column].iloc[0]),
            })
        return {'index': row_index, 'label': label, 'target': target, 'features': features, 'models': results}

    @staticmethod
    def _replace_training_mean(data, features, group):
        path = data.manifest.preprocessing_path
        if path is None:
            raise FrontendError('Sensitivity checks require saved training preprocessing.')
        statistics = load_json(path.read_text())
        names = tuple(statistics['feature_names'])
        mean = statistics['mean']
        scale = statistics['scale']
        if (statistics['method'] != 'population_standardization'
                or statistics['fit_role'] != 'selected_client_training_only'
                or names != data.manifest.contract.feature_names
                or len(mean) != len(names) or len(scale) != len(names)
                or any(not math.isfinite(value) for value in mean)
                or any(not math.isfinite(value) or value <= 0 for value in scale)
                or not set(group).issubset(names)):
            raise FrontendError('Sensitivity checks require compatible training-only standardization.')
        adjusted = features.clone()
        # CP1 transforms each measurement as (value - training_mean) / scale.
        adjusted[:, [names.index(name) for name in group]] = 0
        return adjusted

    def predict(self, model_key):
        return self._predict(model_key)

    def predict_record(self, model_key, row_index, *, faculty=False):
        """Run one forward pass on the requested bundled record."""
        if type(row_index) is not int or row_index < 0:
            raise FrontendError('Choose a valid replay record.')
        return self._predict(model_key, row_index, faculty=faculty)

    def _predict(self, model_key, row_index=None, *, faculty=False, replace_group=None):
        with self._lock:
            choice = next((choice for choice in self.catalog() if choice.key == model_key), None)
            if choice is None or not choice.available:
                raise UnavailableError('The selected saved model is unavailable in this package.')
            try:
                artifact_path = choice.artifact_path
                if artifact_path.stat().st_size > 8 * 1024**2:
                    raise FrontendError('The saved model exceeds the demo size limit.')
                digest = _check_asset(artifact_path, self.root)
                cache_key = (model_key, str(artifact_path), digest)
                if cache_key != self._cache_key:
                    self._artifact = None
                    self._cache_key = None
                    artifact = load_model_artifact(artifact_path)
                    if artifact.artifact_sha256 != digest:
                        raise FrontendError('The saved model changed while loading.')
                    if artifact.model_name != MODELS[model_key][1]:
                        raise FrontendError('The saved model identity does not match the selected experiment.')
                    self._artifact = artifact
                    self._cache_key = cache_key

                artifact = self._artifact
                data = self._demo(artifact.contract, faculty=faculty)
                first_index = 0
                if row_index is not None:
                    if row_index >= len(data.dataset):
                        raise FrontendError('The replay record is outside the bundled data.')
                    first_index = row_index
                    features = data.dataset.tensors[0][row_index:row_index + 1]
                    if replace_group is not None:
                        features = self._replace_training_mean(data, features, replace_group)
                    data = replace(data, dataset=TensorDataset(features))

                started = perf_counter()
                result = predict_prepared_data(
                    artifact.model, data, model_contract=artifact.contract, batch_size=128,
                )
                inference_ms = (perf_counter() - started) * 1_000
                probabilities = result.probabilities.numpy()
                predicted_ids = result.class_ids.numpy()
                frame = pd.DataFrame({
                    'row_index': np.arange(first_index, first_index + len(predicted_ids)),
                    'class_id': predicted_ids,
                    'class_name': result.predicted_labels,
                    'model_score': probabilities[np.arange(len(predicted_ids)), predicted_ids],
                    'model_method': model_key,
                })
                for class_id in range(probabilities.shape[1]):
                    frame[f'probability_{class_id}'] = probabilities[:, class_id]
                preview = pd.DataFrame(
                    data.dataset.tensors[0].numpy().copy(), columns=artifact.contract.feature_names,
                )
                return PredictionView(
                    model_key=model_key,
                    model_label=choice.label,
                    model_name=artifact.model_name,
                    artifact_sha256=artifact.artifact_sha256,
                    frame=frame,
                    feature_preview=preview,
                    class_names=artifact.contract.class_names,
                    testing_only=artifact.testing_only or data.manifest.testing_only,
                    inference_ms=inference_ms,
                )
            except FrontendError:
                raise
            except Exception as exc:
                self._artifact = None
                self._cache_key = None
                raise FrontendError('Could not load the saved model or prepared inputs.') from exc


def _number(value,minimum=0,maximum=1):
    if type(value) not in (int,float) or not math.isfinite(value) or not minimum<=value<=maximum:
        raise FrontendError('Saved results contain an invalid metric.')
    return float(value)


def load_research_results(root=ROOT,condition='iid'):
    root=Path(root).resolve();path=root/'Support/results/cp7_v1/analysis/comparison.json'
    if not path.is_file():raise UnavailableError('Saved research results are not included in this package.')
    try:
        _check_asset(path,root);record=load_json(path.read_text())
        if (record['evaluation_role']!='test' or record['test_scored'] is not True
            or record['training_performed'] is not False or record['case_count']!=48):
            raise FrontendError('Expected the saved 48-case final-test comparison.')
        rows=record['summary'];expected={(k,c) for k in MODELS for c in ['iid','dirichlet']}
        if len(rows)!=8 or {(r['method'],r['condition']) for r in rows}!=expected or any(r['n_seeds']!=3 for r in rows):
            raise FrontendError('Expected all four methods, both partitions, and three seeds.')
        if condition not in ('iid','dirichlet'):raise FrontendError('Unknown client partition.')
        result=[]
        for method,(label,_) in MODELS.items():
            row=next(r for r in rows if (r['method'],r['condition'])==(method,condition))
            result.append({'method':method,'Model':label,
                'Clean accuracy (%)':100*_number(row['clean_accuracy_mean']),
                'Poisoned accuracy (%)':100*_number(row['attacked_accuracy_mean']),
                'Clean macro F1':_number(row['clean_macro_f1_mean']),
                'Poisoned macro F1':_number(row['attacked_macro_f1_mean']),
                'Target recall drop (pp)':100*_number(row['recall_degradation_mean'],-1,1)})
        return pd.DataFrame(result)
    except FrontendError:raise
    except Exception as exc:raise FrontendError('Saved research results could not be read or validated.') from exc


def load_training_history(model_key,root=ROOT):
    api=PredictionService(root);choice=next((c for c in api.catalog() if c.key==model_key),None)
    if choice is None or not choice.available:raise UnavailableError('The selected model is unavailable.')
    path=choice.artifact_path.parent/'round_metrics.csv'
    if not path.is_file():raise UnavailableError('Saved training history is not included in this package.')
    try:
        _check_asset(path,api.root);frame=pd.read_csv(path)
        if len(frame)!=20 or frame['round_id'].tolist()!=list(range(1,21)) or not frame['evaluation_role'].eq('validation').all():
            raise FrontendError('Expected 20 ordered rounds of saved validation history.')
        for column in ['accuracy','macro_f1']:
            for value in frame[column]:_number(value)
        return frame[['round_id','accuracy','macro_f1']].copy()
    except FrontendError:raise
    except Exception as exc:raise FrontendError('Saved training history could not be read or validated.') from exc


def load_alert_results(root=ROOT, condition='iid', attack_state='poisoned'):
    """Read the verified offline binary summary for one experiment group."""
    root = Path(root).resolve()
    path = root / 'Support/docs/alert_feasibility/binary_metrics_summary.csv'
    fields = {'attack_recall_mean': 'Attack records flagged (%)',
              'false_positive_rate_mean': 'Benign records flagged (%)'}
    try:
        _check_asset(path, root)
        table = pd.read_csv(path)
        rows = table.loc[(table['partition'] == condition) & (table['attack_state'] == attack_state)]
        if len(rows) != len(MODELS) or set(rows['method']) != set(MODELS) or not rows['seed_count'].eq(3).all():
            raise FrontendError('Expected one three-seed alert summary per method.')
        rows = rows.set_index('method')
        return pd.DataFrame([
            {'Model': label, **{display: 100 * _number(float(rows.at[method, source]))
                                for source, display in fields.items()}}
            for method, (label, _) in MODELS.items()
        ])
    except FrontendError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise FrontendError('Saved alert results could not be read.') from exc
