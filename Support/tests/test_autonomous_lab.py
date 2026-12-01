"""Behavior, recovery and independence checks for the autonomous lab."""
from random import Random
from time import monotonic, sleep

import pytest

from Support.frontend.autonomous_lab import AutonomousLab, FleetDetector, PROFILES, TelemetrySchedule


def test_normal_jitter_respects_each_devices_limits():
    detector = FleetDetector(0)
    traffic = TelemetrySchedule(0, Random(3), (30, 30), simulated_change=False)
    while traffic.next_time < 100:
        now = traffic.next_time
        for key, payload in traffic.readings(now):
            assert detector.observe(key, len(payload), now)
    snapshot = detector.snapshot()
    assert snapshot["incident"] is None
    assert len(snapshot["devices"]) == 6
    assert all(d["status"] == "healthy" and d["blocked"] == 0 for d in snapshot["devices"])


@pytest.mark.parametrize(("size", "packets", "category"), [
    (250, 2, "large_payload"),
    (60, 6, "reporting_burst"),
])
def test_one_warning_is_not_an_incident_and_isolation_only_blocks_the_affected_device(size, packets, category):
    detector = FleetDetector(0)
    changed, neighbor = PROFILES[0].key, PROFILES[1].key

    def window(start):
        for i in range(packets):
            assert detector.observe(changed, size, start + .1 * i)
        detector.advance(start + 2)

    window(0)
    assert detector.snapshot()["devices"][0]["status"] == "suspicious"
    detector.advance(4)
    assert detector.snapshot()["incident"] is None
    assert detector.snapshot()["devices"][0]["status"] == "healthy"

    window(4)
    window(6)
    snapshot = detector.snapshot()
    assert snapshot["incident"]["device_key"] == changed
    assert snapshot["incident"]["category"] == category
    assert snapshot["devices"][0]["status"] == "confirmed"
    detector.advance(9)
    assert not detector.observe(changed, 60, 9.2)
    assert detector.observe(neighbor, 70, 9.2)
    with pytest.raises(ValueError, match="Wait"):
        detector.release(9.3)
    detector.advance(10)
    detector.release(10.1)
    assert detector.snapshot()["devices"][0]["status"] == "probation"
    for start in (12, 14, 16):
        assert detector.observe(changed, 60, start + .2)
        detector.advance(start + 2)
    snapshot = detector.snapshot()
    assert snapshot["devices"][0]["status"] == "healthy"
    assert snapshot["devices"][0]["blocked"] == 1
    assert snapshot["devices"][1]["accepted"] == 1
    assert [event["name"] for event in snapshot["incident"]["timeline"]] == [
        "warning", "confirmed", "isolated", "released", "resolved",
    ]


def test_actual_udp_run_changes_only_after_normal_readings():
    lab = AutonomousLab(rng=Random(6), normal_seconds=(2.5, 2.5))
    try:
        lab.start()
        initial = False
        deadline = monotonic() + 11
        while monotonic() < deadline:
            snapshot = lab.snapshot()
            if not snapshot["incident"] and all(d["accepted"] > 0 for d in snapshot["devices"]):
                initial = True
            if snapshot["incident"] and snapshot["incident"]["approval_required"] and not any(
                d["status"] == "quarantined" for d in snapshot["devices"]
            ):
                lab.approve_isolation()
            if snapshot["incident"] and any(d["blocked"] > 0 for d in snapshot["devices"]):
                break
            sleep(.05)
        assert initial
        assert snapshot["gateway_pid"] != snapshot["generator_pid"]
        assert len([d for d in snapshot["devices"] if d["status"] == "quarantined"]) == 1
        assert all(d["status"] == "healthy" for d in snapshot["devices"] if d["blocked"] == 0)
    finally:
        lab.close()
    assert not lab.snapshot()["active"]


@pytest.mark.parametrize(("mode", "device_index", "requires_approval"), [
    ("monitor", 0, False),
    ("approval", 0, True),
    ("auto", 5, True),
])
def test_mode_controls_isolation_and_requires_operator_recovery(mode, device_index, requires_approval):
    detector = FleetDetector(0, mode)
    key = PROFILES[device_index].key
    detector.observe(key, 260, 0.1)
    detector.observe(key, 260, 2.1)
    detector.advance(5)
    snapshot = detector.snapshot()
    assert snapshot["incident"]["approval_required"] == requires_approval
    assert snapshot["devices"][device_index]["status"] == "confirmed"
    assert detector.observe(key, 60, 5.1)
    if not requires_approval:
        with pytest.raises(ValueError, match="isolation"):
            detector.approve_isolation(5.2)
        assert detector.snapshot()["devices"][device_index]["blocked"] == 0
        return
    detector.approve_isolation(5.2)
    assert not detector.observe(key, 60, 5.3)
    detector.advance(6)
    assert detector.snapshot()["devices"][device_index]["status"] == "quarantined"
    detector.release(6.1)
    assert detector.snapshot()["devices"][device_index]["status"] == "probation"
