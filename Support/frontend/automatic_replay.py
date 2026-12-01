"""Stream separately scored holdout examples through the saved FedAvg model."""
from collections import OrderedDict
from dataclasses import replace
import json
from threading import Lock
from uuid import uuid4

from torch.utils.data import TensorDataset

from Support.data.manifest import load_data_manifest
from Support.data.prepared import load_prepared_data
from Support.evaluation.predict import predict_prepared_data
from Support.frontend.service import FrontendError, MODELS, UnavailableError, _check_asset
from Support.models.artifact import load_model_artifact

REPLAY_PATH = "data/processed/automatic_replay"
BENIGN = "BenignTraffic"
RECORD_COUNT = 48
MAX_RUNS = 8


class AutomaticReplay:
    def __init__(self, prediction_service):
        self._service = prediction_service
        self._lock = Lock()
        self._runs = OrderedDict()
        self._model = None
        self._data = None

    @property
    def class_names(self):
        return self._model.contract.class_names

    def _load(self):
        root = self._service.root
        path = root / REPLAY_PATH / "manifest.json"
        _check_asset(path, root)
        manifest = load_data_manifest(path)
        _check_asset(manifest.data_path, root)
        if manifest.preprocessing_path:
            _check_asset(manifest.preprocessing_path, root)

        choice = next((item for item in self._service.catalog() if item.key == "fedavg" and item.available), None)
        if choice is None:
            raise UnavailableError("The saved FedAvg model is unavailable.")
        digest = _check_asset(choice.artifact_path, root)
        model = load_model_artifact(choice.artifact_path)
        if (model.artifact_sha256, model.model_name) != (digest, MODELS["fedavg"][1]):
            raise FrontendError("The saved replay model does not match its checkpoint.")
        data = load_prepared_data(path, expected_role="predict", expected_contract=model.contract)
        if data.has_labels or len(data.dataset) != RECORD_COUNT or model.testing_only or manifest.testing_only:
            raise FrontendError("The automatic replay requires 48 recorded inputs packaged without labels.")
        self._model = model
        self._data = data

    def start(self):
        with self._lock:
            if self._data is None:
                self._load()
            if len(self._runs) == MAX_RUNS:
                self._runs.popitem(last=False)
            run_id = uuid4().hex
            self._runs[run_id] = []
            return {"run_id": run_id, "total": RECORD_COUNT, "model": "FedAvg"}

    def _run(self, run_id):
        if not isinstance(run_id, str) or run_id not in self._runs:
            raise FrontendError("This replay has expired. Start a new run.")
        return self._runs[run_id]

    def next_record(self, run_id, index):
        with self._lock:
            run = self._run(run_id)
            if type(index) is not int or not 0 <= index < RECORD_COUNT or index > len(run):
                raise FrontendError("Replay records must be requested in order.")
            if index == len(run):
                row = self._data.dataset.tensors[0][index:index + 1]
                result = predict_prepared_data(self._model.model, replace(self._data, dataset=TensorDataset(row)),
                                               model_contract=self._model.contract)
                run.append(result.predicted_labels[0])
            return {"index": index, "class_name": run[index], "alert": run[index] != BENIGN}

    def reveal(self, run_id):
        with self._lock:
            run = self._run(run_id)
            if len(run) != RECORD_COUNT:
                raise FrontendError("Finish the replay before revealing scores.")
            path = self._service.root / REPLAY_PATH / "answers.json"
            _check_asset(path, self._service.root)
            ids = json.loads(path.read_text())["class_ids"]
            if len(ids) != RECORD_COUNT or any(type(i) is not int or not 0 <= i < len(self.class_names) for i in ids):
                raise FrontendError("Replay labels do not match the class order.")
            labels = [self.class_names[index] for index in ids]
            counts = {"caught": 0, "missed": 0, "false_alarms": 0, "normal_accepted": 0}
            for prediction, actual in zip(run, labels, strict=True):
                if actual == BENIGN:
                    counts["normal_accepted" if prediction == BENIGN else "false_alarms"] += 1
                else:
                    counts["missed" if prediction == BENIGN else "caught"] += 1
            return {"labels": labels, "counts": counts}
