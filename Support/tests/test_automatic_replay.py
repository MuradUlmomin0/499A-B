"""Check label isolation and reveal accounting with the packaged FedAvg model."""
import json

import pytest

from Support.frontend import automatic_replay
from Support.frontend.service import FrontendError, PredictionService


def test_completed_replay_keeps_labels_out_of_inference(monkeypatch):
    service = PredictionService()
    replay = automatic_replay.AutomaticReplay(service)
    original = automatic_replay._check_asset
    answer_checks = []

    def check_asset(path, root):
        if path.name == "answers.json":
            answer_checks.append(path)
        return original(path, root)

    monkeypatch.setattr(automatic_replay, "_check_asset", check_asset)
    state = replay.start()
    key = state["run_id"]
    with pytest.raises(FrontendError, match="Finish"):
        replay.reveal(key)
    with pytest.raises(FrontendError, match="in order"):
        replay.next_record(key, 1)

    first = replay.next_record(key, 0)
    assert replay.next_record(key, 0) == first
    results = [first, *(replay.next_record(key, index) for index in range(1, state["total"]))]
    assert all(set(row) == {"index", "class_name", "alert"} for row in results)
    assert answer_checks == []

    answers = replay.reveal(key)
    assert len(answer_checks) == 1
    assert state["total"] == len(answers["labels"]) == 48
    assert set(answers["counts"]) == {"caught", "missed", "false_alarms", "normal_accepted"}
    assert answers["counts"]["caught"] + answers["counts"]["missed"] == 24
    assert answers["counts"]["false_alarms"] + answers["counts"]["normal_accepted"] == 24
    raw = json.loads(answer_checks[0].read_text())["class_ids"]
    benign_id = replay.class_names.index("BenignTraffic")
    expected = {
        "caught": sum(label != benign_id and row["alert"] for label, row in zip(raw, results)),
        "missed": sum(label != benign_id and not row["alert"] for label, row in zip(raw, results)),
        "false_alarms": sum(label == benign_id and row["alert"] for label, row in zip(raw, results)),
        "normal_accepted": sum(label == benign_id and not row["alert"] for label, row in zip(raw, results)),
    }
    assert answers["counts"] == expected


def test_replay_sessions_are_bounded_and_separate():
    replay = automatic_replay.AutomaticReplay(PredictionService())
    old = replay.start()["run_id"]
    another = replay.start()["run_id"]
    replay.next_record(another, 0)
    with pytest.raises(FrontendError, match="in order"):
        replay.next_record(old, 1)
    for _ in range(8):
        replay.start()
    with pytest.raises(FrontendError, match="expired"):
        replay.next_record(old, 0)
