from random import Random
from time import monotonic, sleep

from Support.frontend.autonomous_lab import AutonomousLab, FleetDetector, PROFILES
from Support.frontend.incident_store import IncidentStore


def test_learning_then_reports_every_simultaneous_failed_check():
    key = PROFILES[0].key
    detector = FleetDetector(0, learning_seconds=8)
    for start in range(0, 8, 2):
        detector.observe(key, 50, start + .5)
        detector.observe(key, 55, start + 1)
        detector.advance(start + 2)
        if start < 6:
            assert detector.snapshot()['devices'][0]['status'] == 'learning'
            assert detector.snapshot()['incident'] is None
    device = detector.snapshot()['devices'][0]
    assert device['status'] == 'healthy'
    assert device['packet_limit'] == 3 and device['size_limit'] == 63
    for start in (8, 10):
        for i in range(5):
            detector.observe(key, 95, start + .1 * i)
        detector.advance(start + 2)
    incident = detector.snapshot()['incident']
    assert {x['kind'] for x in incident['checks']} == {'large_payload', 'reporting_burst'}
    assert incident['confirmation_windows'] == 2


def test_incidents_and_operator_actions_survive_reopening(tmp_path):
    store = IncidentStore(tmp_path / 'dashboard.sqlite3')
    detector = FleetDetector(0, 'approval', on_event=store.record)
    key = PROFILES[0].key
    detector.observe(key, 260, .1)
    detector.observe(key, 260, 2.1)
    detector.advance(4)
    detector.approve_isolation(4.1)
    detector.observe(key, 60, 5)
    detector.advance(6)
    detector.release(6.1)
    for start in (8, 10, 12):
        detector.observe(key, 60, start + .2)
        detector.advance(start + 2)
    history = IncidentStore(tmp_path / 'dashboard.sqlite3').history()
    assert len(history) == 1
    incident = history[0]
    assert incident['device_name'] == 'Thermostat'
    assert incident['confirmation_seconds'] == 2
    assert incident['approved_by'] == 'Local operator'
    assert incident['outcome'] == 'Recovered'
    assert [(e['name'], e['actor']) for e in incident['events']][2:5] == [
        ('approved', 'Local operator'), ('isolated', 'Gateway'), ('released', 'Local operator'),
    ]


def test_automatic_scenario_advances_without_snapshot_polling(tmp_path):
    store = IncidentStore(tmp_path / 'ops.sqlite3')
    lab = AutonomousLab(rng=Random(7), normal_seconds=(2.6, 2.6), learning_seconds=0, store=store)
    try:
        lab.set_operation('presenter')
        deadline = monotonic() + 27
        while monotonic() < deadline:
            if any(incident['outcome'] == 'Recovered' for incident in store.history()):
                return
            sleep(.1)
        assert False, 'Automatic scenario did not complete recovery on the backend'
    finally:
        lab.close()
