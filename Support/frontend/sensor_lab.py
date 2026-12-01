"""Local-only UDP sensor policy demonstration.

Device IDs are self-reported and can be forged. This allowlist illustrates a
policy decision; it does not authenticate a device. Readings are synthetic.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import socket
import time

REGISTERED_DEVICE_ID = "simulated-sensor-01"
UNREGISTERED_DEVICE_ID = "synthetic-unregistered-01"
ALLOWLIST = frozenset({REGISTERED_DEVICE_ID})
MAX_DATAGRAM_BYTES = 1024
_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class Observation:
    timestamp: datetime
    device_id: str
    temperature_c: float
    verdict: str
    alert_reason: str | None
    elapsed_ms: float


def _decode_reading(payload: bytes) -> tuple[str, float]:
    """Decode and validate an untrusted gateway datagram."""
    if len(payload) > MAX_DATAGRAM_BYTES:
        raise ValueError("Sensor datagram is too large")
    try:
        reading = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid sensor datagram") from exc
    if not isinstance(reading, dict) or set(reading) != {"device_id", "temperature_c"}:
        raise ValueError("Sensor datagram must contain device_id and temperature_c")
    device_id = reading["device_id"]
    temperature = reading["temperature_c"]
    if not isinstance(device_id, str) or not device_id or len(device_id) > 128:
        raise ValueError("Invalid device ID")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("Invalid temperature")
    try:
        temperature = float(temperature)
    except OverflowError as exc:
        raise ValueError("Invalid temperature") from exc
    if not math.isfinite(temperature) or not -100 <= temperature <= 150:
        raise ValueError("Invalid temperature")
    return device_id, temperature


def observe_reading(*, registered: bool) -> Observation:
    """Send one synthetic reading over ephemeral IPv4 loopback UDP.

    ``registered=False`` uses a safe, synthetic unregistered device ID. The
    gateway checks only the self-reported ID against the local allowlist.
    Socket failures and timeouts are reported as RuntimeError.
    """
    if not isinstance(registered, bool):
        raise TypeError("registered must be a bool")
    device_id = REGISTERED_DEVICE_ID if registered else UNREGISTERED_DEVICE_ID
    payload = json.dumps({"device_id": device_id, "temperature_c": 22.5}).encode("utf-8")
    started = time.monotonic()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as gateway:
            gateway.settimeout(_TIMEOUT_SECONDS)
            gateway.bind(("127.0.0.1", 0))
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sensor:
                sensor.sendto(payload, gateway.getsockname())
            received, _ = gateway.recvfrom(MAX_DATAGRAM_BYTES + 1)
    except OSError as exc:
        raise RuntimeError("Local sensor UDP transport failed or timed out") from exc
    return inspect_datagram(received, started=started)


def inspect_datagram(payload: bytes, *, started: float) -> Observation:
    """Apply the gateway policy to the device ID read from a datagram."""
    received_id, temperature = _decode_reading(payload)
    accepted = received_id in ALLOWLIST
    return Observation(
        timestamp=datetime.now(timezone.utc),
        device_id=received_id,
        temperature_c=temperature,
        verdict="accepted" if accepted else "alert",
        alert_reason=None if accepted else "Self-reported device ID is not allowlisted",
        elapsed_ms=(time.monotonic() - started) * 1000,
    )
