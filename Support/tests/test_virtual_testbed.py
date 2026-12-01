"""Exercise the real localhost UDP listener and HTTP representations."""
import json
import socket
import time

from Support.frontend.sensor_lab import REGISTERED_DEVICE_ID, UNREGISTERED_DEVICE_ID
from Support.frontend.virtual_testbed import VirtualGateway


def wait_for(gateway, count):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        status = gateway.snapshot()
        if status["received"] >= count:
            return status
        time.sleep(.01)
    raise AssertionError(f"Gateway did not receive {count} readings: {gateway.snapshot()}")


def send_reading(sock, port, device_id):
    payload = json.dumps({"device_id": device_id, "temperature_c": 22.5}).encode()
    sock.sendto(payload, ("127.0.0.1", port))


def test_listener_checks_readings_from_an_independent_socket():
    with VirtualGateway(0) as gateway, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        assert gateway.snapshot()["received"] == 0
        send_reading(sender, gateway.port, REGISTERED_DEVICE_ID)
        send_reading(sender, gateway.port, UNREGISTERED_DEVICE_ID)
        sender.sendto(b"invalid", ("127.0.0.1", gateway.port))
        report = wait_for(gateway, 3)
        assert (report["accepted"], report["alerts"], report["invalid"]) == (1, 1, 1)
        assert [row["verdict"] for row in report["readings"]] == ["accepted", "alert"]
        assert report["readings"][1]["device_id"] == UNREGISTERED_DEVICE_ID
        assert report["readings"][1]["alert_reason"]


def test_history_is_bounded_but_totals_are_preserved():
    with VirtualGateway(0) as gateway, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        for _ in range(52):
            send_reading(sender, gateway.port, REGISTERED_DEVICE_ID)
        report = wait_for(gateway, 52)
        assert report["accepted"] == 52
        assert [row["sequence"] for row in report["readings"]] == list(range(5, 53))
