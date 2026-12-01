"""Test dashboard controls and the boundary between model and gateway alerts."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from Support.frontend import lab_view, replay, sensor_lab, service

APP = Path(__file__).resolve().parents[1] / 'frontend/app.py'


def boot():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def click(app, key):
    app.button(key=key).click().run()
    assert not app.exception


def test_single_record_matches_batch_inference():
    api = service.PredictionService()
    batch = api.predict('fedavg')
    for index in [0, len(batch.frame) - 1]:
        result = api.predict_record('fedavg', index)
        assert len(result.frame) == 1
        assert result.frame.iloc[0]['row_index'] == index
        assert result.frame.iloc[0]['class_name'] == batch.frame.iloc[index]['class_name']
        np.testing.assert_allclose(
            result.frame.filter(regex='^probability_').to_numpy()[0],
            batch.frame.filter(regex='^probability_').to_numpy()[index],
            rtol=1e-5, atol=1e-7,
        )
        assert result.feature_preview.iloc[0].equals(batch.feature_preview.iloc[index])
    for index in [-1, len(batch.frame), True]:
        with pytest.raises(service.FrontendError):
            api.predict_record('fedavg', index)


def test_replay_steps_pauses_and_resets_when_model_changes(monkeypatch):
    monkeypatch.setattr(replay, 'monotonic', lambda: 10.0)
    app = boot()
    assert app.sidebar.radio(key='page').value == 'Traffic replay'
    assert not app.dataframe
    click(app, 'replay_step')
    assert len(app.dataframe[0].value) == 1
    assert len(app.dataframe[1].value) == 3
    assert len(app.dataframe[2].value) == 46
    click(app, 'replay_step')
    app.selectbox(key='replay_inspect').set_value(1).run()
    click(app, 'replay_start')
    assert app.session_state['_replay']['running']
    assert len(app.dataframe[0].value) == 3
    assert app.selectbox(key='replay_inspect').value == 1
    click(app, 'replay_pause')
    assert not app.session_state['_replay']['running']
    assert len(app.dataframe[0].value) == 3
    app.sidebar.selectbox(key='model').set_value('fusion').run()
    assert not app.exception and not app.dataframe
    click(app, 'replay_step')
    assert app.session_state['_replay']['records'][0].model_key == 'fusion'
    click(app, 'replay_reset')
    assert not app.dataframe


def test_replay_errors_stop_without_creating_prediction(monkeypatch):
    def fail(*_):
        raise service.FrontendError('Cannot read prepared record.')

    monkeypatch.setattr(service.PredictionService, 'predict_record', fail)
    app = boot()
    click(app, 'replay_start')
    assert not app.session_state['_replay']['running']
    assert not app.dataframe
    assert 'Cannot read prepared record' in app.error[0].value


def test_sensor_view_distinguishes_gateway_from_predictions(monkeypatch):
    requested = []

    def simulate(*, registered):
        requested.append(registered)
        return sensor_lab.Observation(
            datetime.now(timezone.utc), 'test-sensor', 22.5,
            'accepted' if registered else 'alert', None if registered else 'ID outside allowlist', 0.5,
        )

    monkeypatch.setattr(lab_view, 'monotonic', lambda: 10.0)
    monkeypatch.setattr(sensor_lab, 'observe_reading', simulate)
    app = boot()
    app.sidebar.radio(key='page').set_value('Live sensor lab').run()
    assert not app.sidebar.selectbox
    click(app, 'lab_start')
    click(app, 'lab_pause')
    click(app, 'lab_unknown')
    assert requested == [True, False]
    assert not app.session_state['_lab']['running']
    assert app.dataframe[0].value['Decision'].tolist() == ['Alert', 'Accepted']
    assert app.warning[0].value == 'ID outside allowlist'
    click(app, 'lab_reset')
    assert not app.dataframe


def test_research_view_reads_both_training_conditions():
    app = boot()
    app.sidebar.radio(key='page').set_value('Saved research results').run()
    app.radio(key='condition').set_value('dirichlet').run()
    assert not app.exception
    alerts = app.dataframe[1].value.set_index('Model')
    assert alerts.at['Fusion', 'Benign records flagged (%)'] == pytest.approx(8.05916, abs=1e-5)
    app.radio(key='alert_training').set_value('Clean').run()
    assert not app.exception
    clean = app.dataframe[1].value.set_index('Model')
    assert clean.at['Fusion', 'Benign records flagged (%)'] == pytest.approx(8.08344, abs=1e-5)


@pytest.mark.parametrize('payload', [
    b'not JSON',
    b'{"device_id":"d","temperature_c":true}',
    b'{"device_id":"d","temperature_c":NaN}',
    b'{"device_id":"","temperature_c":22.5}',
    b'X' * 1025,
])
def test_gateway_rejects_invalid_input(payload):
    with pytest.raises(ValueError):
        sensor_lab._decode_reading(payload)
