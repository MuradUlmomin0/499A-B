"""Check what the local console serves to the browser."""
import io
from email.message import Message
import json
from types import SimpleNamespace

import pytest

from Support.frontend.dashboard import DashboardHandler, WEB_ROOT
from Support.frontend.service import PredictionService


@pytest.fixture(scope='module')
def service():
    return PredictionService()


def invoke(service, path, body=None, *, host='127.0.0.1:8502', origin=None):
    handler = DashboardHandler.__new__(DashboardHandler)
    handler.server = SimpleNamespace(
        server_address=('127.0.0.1', 8502), service=service, web_root=WEB_ROOT,
    )
    handler.path = path
    handler.headers = Message()
    handler.headers['Host'] = host
    handler.wfile = io.BytesIO()
    handler.send_response = lambda status: setattr(handler, 'status', status)
    handler.send_header = lambda *_: None
    handler.end_headers = lambda: None
    if body is None:
        handler.do_GET()
    else:
        payload = json.dumps(body).encode()
        handler.headers['Content-Length'] = str(len(payload))
        handler.headers['Content-Type'] = 'application/json'
        if origin:
            handler.headers['Origin'] = origin
        handler.rfile = io.BytesIO(payload)
        handler.do_POST()
    return handler.status, handler.wfile.getvalue()


def test_console_serves_built_entrypoint(service):
    status, body = invoke(service, '/')
    assert status == 200
    assert b'<div id="root">' in body
    assert b'/assets/' in body


def test_replay_api_returns_the_actual_model_decision(service):
    status, body = invoke(service, '/api/replay', {'model': 'fedavg', 'index': 0})
    data = json.loads(body)
    expected = service.predict_record('fedavg', 0)
    assert status == 200
    assert data['index'] == 0
    assert data['category'] == expected.frame.iloc[0]['class_name']
    assert len(data['top']) == 3 and data['top'][0]['category'] == data['category']
    assert data['inputs'] == [
        dict(feature=name, value=value) for name, value in expected.feature_preview.iloc[0].items()
    ]


def test_saved_non_iid_alert_summary(service):
    status, body = invoke(service, '/api/research?partition=dirichlet&labels=poisoned')
    data = json.loads(body)
    assert status == 200
    assert len(data['comparisons']) == len(data['alerts']) == 4
    fusion = next(item for item in data['alerts'] if item['Model'] == 'Fusion')
    assert fusion['Attack records flagged (%)'] == pytest.approx(98.89219, abs=1e-5)


@pytest.mark.parametrize(('path', 'body', 'options', 'status'), [
    ('/api/bootstrap', None, {'host': 'unrelated.invalid'}, 403),
    ('/api/sensor', {'registered': False}, {'origin': 'https://unrelated.invalid'}, 403),
    ('/api/sensor', {'registered': 1}, {}, 400),
    ('/api/replay', {'model': 'fedavg', 'index': True}, {}, 400),
    ('/api/research?partition=other&labels=clean', None, {}, 400),
    ('/%2E%2e/dashboard.py', None, {}, 404),
])
def test_request_boundaries(service, path, body, options, status):
    actual, _ = invoke(service, path, body, **options)
    assert actual == status


def test_comparison_does_not_read_the_validation_answer(service, monkeypatch):
    def forbidden(_):
        raise AssertionError('Inference must not read the answer sidecar.')

    monkeypatch.setattr(service, 'faculty_answer', forbidden)
    status, body = invoke(service, '/api/faculty/compare', {'index': 6})
    data = json.loads(body)
    assert status == 200
    assert not service._demo(faculty=True).has_labels
    assert len(data['inputs']) == 46
    assert 'true_class_name' not in body.decode()
    assert data['fedavg']['category'] == 'DoS-SYN_Flood'
    assert data['fedmade']['category'] == 'DDoS-SYN_Flood'


def test_reveal_validation_answer(service):
    status, body = invoke(service, '/api/faculty/answer', {'index': 6})
    assert status == 200
    assert json.loads(body)['true_class_name'] == 'DDoS-SYN_Flood'


def test_peak_capture_alert_is_separate_from_the_labeled_start(service):
    status, body = invoke(service, '/api/packet-window', {'scene': 'peak', 'index': 10})
    window = json.loads(body)
    assert status == 200
    assert window['alert'] is True and window['triggers'] == ['bytes']
    assert (window['packets'], window['bytes']) == (14, 8694)
    assert 'starts' not in window
    status, body = invoke(service, '/api/packet-labels?scene=peak')
    assert status == 200
    starts, = json.loads(body)['starts']
    assert starts['offset'] == 9 and starts['within_second_us'] == 43510


@pytest.mark.parametrize('payload', [
    {'scene': '../', 'index': 0}, {'scene': 'starts', 'index': 60}, {'scene': 'starts', 'index': True},
])
def test_packet_api_rejects_outside_excerpt(service, payload):
    status, _ = invoke(service, '/api/packet-window', payload)
    assert status == 400


@pytest.mark.parametrize(('group', 'features', 'fedavg_score', 'fedmade_score', 'fedavg_class', 'fedmade_class'), [
    ('timing', ['flow_duration', 'IAT'], 0.3990280, 0.4586211, 'DoS-SYN_Flood', 'DoS-SYN_Flood'),
    ('rate', ['Rate', 'Srate', 'Drate'], 0.5934836, 0.6457517, 'DDoS-SYN_Flood', 'DDoS-SYN_Flood'),
])
def test_sensitivity_reruns_both_models_without_using_answers(
    service, monkeypatch, group, features, fedavg_score, fedmade_score, fedavg_class, fedmade_class,
):
    def hidden(_):
        raise AssertionError('Sensitivity calculation must not read the answer.')

    monkeypatch.setattr(service, 'faculty_answer', hidden)
    payload = {'index': 6, 'group': group, 'target': 'DDoS-SYN_Flood'}
    status, body = invoke(service, '/api/faculty/sensitivity', payload)
    result = json.loads(body)
    assert status == 200 and result['target'] == payload['target']
    assert 'true_class_name' not in body.decode()
    original = service.predict_record('fedavg', 6, faculty=True)
    assert result['features'] == [
        {'name': name, 'original': float(original.feature_preview[name].iloc[0]), 'adjusted': 0}
        for name in features
    ]
    for model, score, category in zip(result['models'], [fedavg_score, fedmade_score], [fedavg_class, fedmade_class]):
        assert model['score_after'] == pytest.approx(score, abs=1e-6)
        assert model['adjusted_class'] == category
    assert result['models'][0]['score_before'] == pytest.approx(0.4787023, abs=1e-6)
    assert result['models'][1]['score_before'] == pytest.approx(0.5280362, abs=1e-6)
    assert original.frame['class_name'].iloc[0] == 'DoS-SYN_Flood'


@pytest.mark.parametrize('payload', [
    {'index': 6, 'group': 'other', 'target': 'DDoS-SYN_Flood'},
    {'index': 6, 'group': 'timing', 'target': 'unknown'},
    {'index': True, 'group': 'timing', 'target': 'DDoS-SYN_Flood'},
])
def test_rejects_unsupported_sensitivity_requests(service, payload):
    status, _ = invoke(service, '/api/faculty/sensitivity', payload)
    assert status == 400
