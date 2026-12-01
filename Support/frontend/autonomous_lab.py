"""Local IoT device simulation and a detector driven by UDP measurements."""
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from random import Random
import socket
import subprocess
import sys
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from Support.frontend.virtual_testbed import LOOPBACK

WINDOW_SECONDS = 2.0
CONFIRM_WINDOWS = 2
REVIEW_WINDOWS = 3
ISOLATION_DELAY = .8
CHANGE_SECONDS = 7.0
NORMAL_DELAY = (30.0, 120.0)
DEMO_DELAY = (8.0, 11.0)
MODES = ("monitor", "approval", "auto")
OPERATIONS = ("monitoring", "demo", "presenter")
LEARNING_SECONDS = 120
PRESENTER_LEARNING_SECONDS = 12
MIN_LEARNING_WINDOWS = 4


@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    room: str
    period: float
    detail_bytes: int
    packet_limit: int
    size_limit: int
    critical: bool = False


PROFILES = (
    Profile("thermostat", "Thermostat", "Living room", 1.06, 18, 3, 90),
    Profile("camera", "Camera", "Front porch", .78, 100, 4, 170),
    Profile("doorbell", "Doorbell", "Entryway", 1.70, 38, 2, 105),
    Profile("light", "Smart light", "Hallway", 1.42, 14, 2, 80),
    Profile("plug", "Smart plug", "Office", 1.22, 30, 3, 95),
    Profile("water", "Leak sensor", "Utility room", 1.81, 22, 2, 85, critical=True),
)
CHANGE_TYPES = ("large_payload", "reporting_burst")


class TelemetrySchedule:
    """Produces only bounded application readings. The detector never sees the schedule."""

    def __init__(self, start, rng, delay, *, simulated_change=True, excluded_devices=()):
        self._rng = rng
        profiles = tuple(profile for profile in PROFILES if profile.key not in excluded_devices)
        self.profile = rng.choice(profiles) if simulated_change else None
        self.category = rng.choice(CHANGE_TYPES) if simulated_change else None
        self.change_at = start + rng.uniform(*delay)
        self.first_changed_reading = None
        self._next = {profile.key: start + .09 * i for i, profile in enumerate(PROFILES)}

    @property
    def next_time(self):
        return min(self._next.values())

    def readings(self, now):
        for profile in PROFILES:
            if now < self._next[profile.key]:
                continue
            varied = profile == self.profile and self.change_at <= now < self.change_at + CHANGE_SECONDS
            if varied and self.first_changed_reading is None:
                self.first_changed_reading = now
            length = profile.detail_bytes + self._rng.randint(-5, 5)
            period = profile.period + self._rng.uniform(-.06, .06)
            if varied and self.category == "large_payload":
                length = profile.size_limit + 50
            if varied and self.category == "reporting_burst":
                period = .25
            self._next[profile.key] = now + period
            payload = json.dumps({"value": round(self._rng.uniform(18, 26), 2), "detail": "x" * length})
            yield profile.key, payload.encode("utf-8")


@dataclass
class DeviceStatus:
    accepted: int = 0
    blocked: int = 0
    state: str = "waiting"
    last_seen: float | None = None
    learned_windows: int = 0
    learned_count: int = 0
    learned_size: int = 0
    packet_limit: int | None = None
    size_limit: int | None = None
    packets: int = 0
    peak_bytes: int = 0
    pending_checks: set[str] = field(default_factory=set)
    streak: int = 0
    warning_at: float = 0.0
    isolate_at: float | None = None
    review_remaining: int = 0
    review_after: float = 0.0
    can_release: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=16))


class FleetDetector:
    """Compare each device with its allowed rates and payload sizes."""

    def __init__(self, started, mode="auto", *, learning_seconds=0, on_event=None,
                 critical_devices=None, operation="monitoring"):
        if mode not in MODES:
            raise ValueError("Choose a valid lab action mode.")
        self._mode = mode
        self._started = started
        self._clock = started
        self._wall_start = datetime.now(timezone.utc)
        self._learning_until = started + learning_seconds
        self._on_event = on_event
        self._operation = operation
        self._critical = ({profile.key for profile in PROFILES if profile.critical}
                          if critical_devices is None else set(critical_devices))
        self._window_end = started + WINDOW_SECONDS
        self._lock = Lock()
        self._devices = {
            profile.key: DeviceStatus(state="learning") if learning_seconds else
            DeviceStatus(packet_limit=profile.packet_limit, size_limit=profile.size_limit)
            for profile in PROFILES
        }
        self._incidents = {}
        self._latest = None
        self._confirmed_count = 0
        self._error = None

    def advance(self, timestamp):
        with self._lock:
            self._advance(timestamp)

    def _advance(self, timestamp):
        self._clock = max(self._clock, timestamp)
        while timestamp >= self._window_end:
            for profile in PROFILES:
                self._finish_window(profile, self._devices[profile.key], self._window_end)
            self._window_end += WINDOW_SECONDS
        for profile in PROFILES:
            device = self._devices[profile.key]
            if device.state == "confirmed" and device.isolate_at is not None and timestamp >= device.isolate_at:
                device.state = "quarantined"
                self._event(profile.key, "isolated", timestamp)

    def observe(self, key, packet_bytes, timestamp):
        with self._lock:
            self._advance(timestamp)
            device = self._devices[key]
            device.last_seen = timestamp
            device.packets += 1
            device.peak_bytes = max(device.peak_bytes, packet_bytes)
            if device.state == "quarantined":
                device.blocked += 1
                return False
            device.accepted += 1
            if device.state == "waiting":
                device.state = "healthy"
            return True

    def _finish_window(self, profile, device, timestamp):
        packets, size = device.packets, device.peak_bytes
        device.history.append({"packets": packets, "bytes": size})
        device.packets = device.peak_bytes = 0
        if device.state == "learning":
            if packets:
                device.learned_windows += 1
                device.learned_count = max(device.learned_count, packets)
                device.learned_size = max(device.learned_size, size)
            if timestamp >= self._learning_until and device.learned_windows >= MIN_LEARNING_WINDOWS:
                device.packet_limit = device.learned_count + 1
                device.size_limit = device.learned_size + 8
                device.state = "healthy"
            return

        checks = []
        if size > device.size_limit:
            checks.append({"kind": "large_payload", "observed": size, "limit": device.size_limit})
        if packets > device.packet_limit:
            checks.append({"kind": "reporting_burst", "observed": packets, "limit": device.packet_limit})
        kinds = {check["kind"] for check in checks}

        if device.state == "confirmed":
            if self._incidents[profile.key]["response_mode"] == "monitor":
                device.streak = device.streak + 1 if packets and not checks else 0
                if device.streak >= REVIEW_WINDOWS:
                    device.state = "healthy"
                    device.streak = 0
                    device.pending_checks.clear()
                    self._event(profile.key, "resolved", timestamp)
            return
        if device.state == "quarantined":
            device.can_release = bool(packets and not checks)
            return
        if not checks:
            device.pending_checks.clear()
            device.streak = 0
            if device.review_remaining:
                if timestamp > device.review_after:
                    device.review_remaining = device.review_remaining - 1 if packets else REVIEW_WINDOWS
                    if not device.review_remaining:
                        self._event(profile.key, "resolved", timestamp)
                device.state = "probation" if device.review_remaining else "healthy"
            elif device.state != "waiting":
                device.state = "healthy"
            return

        if not kinds.intersection(device.pending_checks):
            device.streak = 1
            device.warning_at = timestamp
        else:
            device.streak += 1
        device.pending_checks = kinds
        kind, observed, limit = (checks[0][key] for key in ("kind", "observed", "limit"))
        if device.review_remaining:
            device.review_remaining = REVIEW_WINDOWS
        device.state = "suspicious"
        if device.streak < CONFIRM_WINDOWS:
            return
        device.state = "confirmed"
        approval = self._mode == "approval" or (self._mode == "auto" and profile.key in self._critical)
        device.isolate_at = timestamp + ISOLATION_DELAY if self._mode == "auto" and not approval else None
        device.review_remaining = 0
        if self._mode == "monitor":
            device.streak = 0
        device.can_release = False
        self._confirmed_count += 1
        self._latest = profile.key
        self._incidents[profile.key] = {
            "id": uuid4().hex, "device_key": profile.key, "device_name": profile.name,
            "category": kind, "observed": observed, "limit": limit, "checks": checks,
            "window_seconds": WINDOW_SECONDS if kind == "reporting_burst" else None,
            "confirmation_windows": CONFIRM_WINDOWS, "approval_required": approval, "timeline": [],
            "confirmed_at": self._wall_at(timestamp), "confirmation_seconds": round(timestamp - device.warning_at, 2),
            "approved_by": None, "outcome": "Awaiting approval" if approval else "Confirmed",
            "operation": self._operation, "response_mode": self._mode, "events": [],
        }
        self._event(profile.key, "warning", device.warning_at)
        self._event(profile.key, "confirmed", timestamp)

    def _wall_at(self, when):
        return (self._wall_start + timedelta(seconds=when - self._started)).isoformat(timespec="milliseconds")

    def _event(self, key, name, when, actor="Gateway"):
        incident = self._incidents.get(key)
        if incident is None:
            return
        incident["timeline"].append({"name": name, "seconds": round(when - self._started, 2)})
        incident["events"].append({"name": name, "at": self._wall_at(when), "actor": actor})
        if name == "approved":
            incident["approved_by"] = actor
        outcome = {"isolated": "Isolated", "released": "Recovery check", "resolved": "Recovered",
                   "ended": "Run ended before recovery"}.get(name)
        if outcome is not None:
            incident["outcome"] = outcome
        if self._on_event is not None and name != "warning":
            self._on_event(incident)

    def _current(self, incident_id=None):
        if incident_id is not None:
            return next((row for row in self._incidents.values() if row["id"] == incident_id), None)
        return self._incidents.get(self._latest)

    def configure(self, mode, critical):
        with self._lock:
            self._mode = mode
            self._critical = set(critical)

    def end_run(self, timestamp):
        with self._lock:
            for key, incident in self._incidents.items():
                if incident["outcome"] != "Recovered":
                    self._event(key, "ended", timestamp)


    def approve_isolation(self, timestamp, incident_id=None):
        with self._lock:
            self._advance(timestamp)
            incident = self._current(incident_id)
            if incident is None or not incident["approval_required"]:
                raise ValueError("There is no isolation request to approve.")
            key = incident["device_key"]
            device = self._devices[key]
            if device.state != "confirmed":
                raise ValueError("This device has already been isolated.")
            device.state = "quarantined"
            device.can_release = False
            self._event(key, "approved", timestamp, "Local operator")
            self._event(key, "isolated", timestamp)

    def release(self, timestamp, incident_id=None, *, actor="Local operator"):
        with self._lock:
            self._advance(timestamp)
            incident = self._current(incident_id)
            if incident is None:
                raise ValueError("There is no device to reconnect.")
            key = incident["device_key"]
            device = self._devices[key]
            if device.state != "quarantined" or not device.can_release:
                raise ValueError("Wait until the device starts sending normal readings again.")
            device.state = "probation"
            device.review_remaining = REVIEW_WINDOWS
            device.review_after = self._window_end
            device.can_release = False
            device.streak = 0
            device.pending_checks.clear()
            device.packets = device.peak_bytes = 0
            self._event(key, "released", timestamp, actor)

    def record_error(self):
        with self._lock:
            self._error = "The local device feed stopped."

    def snapshot(self):
        with self._lock:
            devices = []
            for profile in PROFILES:
                device = self._devices[profile.key]
                devices.append({
                    "key": profile.key, "name": profile.name, "room": profile.room,
                    "status": device.state, "accepted": device.accepted, "blocked": device.blocked,
                    "critical": profile.key in self._critical, "role": profile.name,
                    "last_seen": self._wall_at(device.last_seen) if device.last_seen is not None else None,
                    "learning_remaining": max(0, self._learning_until - self._clock) if device.state == "learning" else 0,
                    "packet_limit": device.packet_limit, "size_limit": device.size_limit,
                    "review_remaining": device.review_remaining,
                    "can_release": device.can_release, "history": list(device.history),
                })
            incidents = [{**row, "timeline": list(row["timeline"]), "events": list(row["events"])}
                         for row in self._incidents.values()]
            incident = next((row for row in incidents if row["device_key"] == self._latest), None)
            return {"active": True, "mode": self._mode, "operation": self._operation, "devices": devices,
                    "incident": incident, "incidents": incidents, "confirmed_count": self._confirmed_count,
                    "error": self._error}


def _open_socket(stack):
    connection = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    connection.bind((LOOPBACK, 0))
    return connection


class AutonomousLab:
    """Own a loopback fleet and stop its workers before restarting."""

    def __init__(self, *, rng=None, normal_seconds=None, learning_seconds=None, store=None):
        self._rng = rng
        self._generator = None
        self._normal_seconds = normal_seconds
        self._learning_seconds = learning_seconds
        self._store = store
        self._lock = Lock()
        self._resources = None
        self._detector = None
        self._controller = None
        self._stop = Event()
        self._repeat_after = None
        self._operation = "monitoring"
        self._settings = (store.settings() if store else None) or {
            "mode": "auto", "critical": [profile.key for profile in PROFILES if profile.critical],
        }

    def start(self, *, demo=False, mode="auto"):
        """Compatibility entry point for one-run callers."""
        with self._lock:
            self._operation = "single"
            delay = self._normal_seconds or (DEMO_DELAY if demo else NORMAL_DELAY)
            self._start_run(mode, delay=delay, learning=0, simulate=True)
            return self._snapshot()

    def set_operation(self, operation):
        with self._lock:
            if operation not in OPERATIONS:
                raise ValueError("Choose a valid operating mode.")
            if operation == "presenter" and len(self._settings["critical"]) == len(PROFILES):
                raise ValueError("An automatic scenario needs a noncritical device.")
            if self._controller is None:
                self._stop.clear()
                self._controller = Thread(target=self._run_controller, daemon=True)
                self._controller.start()
            self._operation = operation
            self._start_operation()
            return self._snapshot()

    def _start_operation(self):
        presenter = self._operation == "presenter"
        learning = self._learning_seconds
        if learning is None:
            learning = PRESENTER_LEARNING_SECONDS if presenter else LEARNING_SECONDS
        delay = self._normal_seconds or DEMO_DELAY
        self._start_run(
            "auto" if presenter else self._settings["mode"],
            delay=tuple(learning + value for value in delay),
            learning=learning,
            simulate=self._operation != "monitoring",
            excluded=self._settings["critical"] if presenter else (),
        )
        self._repeat_after = None

    def _start_run(self, mode, *, delay, learning, simulate, excluded=()):
        self._close_run()
        with ExitStack() as resources:
            gateway = _open_socket(resources)
            gateway.settimeout(.13)
            senders = {profile.key: _open_socket(resources) for profile in PROFILES}
            sources = {connection.getsockname(): key for key, connection in senders.items()}
            stopped = Event()
            detector = FleetDetector(
                monotonic(), mode, learning_seconds=learning,
                on_event=self._store.record if self._store else None,
                critical_devices=self._settings["critical"], operation=self._operation,
            )
            fds = tuple(connection.fileno() for connection in senders.values())
            command = [sys.executable, "-m", "Support.frontend.lab_telemetry",
                       str(gateway.getsockname()[1]), *(str(fd) for fd in fds),
                       "--delay", *(str(value) for value in delay)]
            if not simulate:
                command.append("--normal-only")
            if excluded:
                command.extend(("--exclude-devices", *excluded))
            if self._rng is not None:
                command.extend(("--seed", str(self._rng.getrandbits(64))))
            generator = subprocess.Popen(command, pass_fds=fds)
            resources.callback(self._stop_child, generator)

            worker = Thread(target=self._receive, args=(gateway, sources, detector, stopped), daemon=True)
            worker.start()
            resources.callback(self._stop_worker, stopped, worker)
            self._resources = resources.pop_all()
            self._detector = detector
            self._generator = generator

    def _run_controller(self):
        while not self._stop.wait(.2):
            with self._lock:
                if self._operation not in ("demo", "presenter") or self._detector is None:
                    continue
                snapshot = self._snapshot()
                if snapshot["error"]:
                    continue
                now = monotonic()
                for incident in snapshot["incidents"]:
                    device = next(row for row in snapshot["devices"] if row["key"] == incident["device_key"])
                    if self._operation == "presenter" and device["can_release"] and not device["critical"]:
                        try:
                            self._detector.release(now, incident["id"], actor="Scenario controller")
                        except ValueError:
                            # A new reading can change eligibility between the snapshot and release.
                            continue
                if not snapshot["incidents"] or any(row["outcome"] != "Recovered" for row in snapshot["incidents"]):
                    self._repeat_after = None
                elif self._repeat_after is None:
                    self._repeat_after = now + 4.2
                elif now >= self._repeat_after:
                    try:
                        self._start_operation()
                    except OSError:
                        self._operation = "monitoring"

    def configure(self, mode, critical):
        keys = {profile.key for profile in PROFILES}
        if mode not in MODES or not isinstance(critical, list) or any(
            not isinstance(key, str) or key not in keys for key in critical
        ):
            raise ValueError("Choose a valid response mode and devices.")
        with self._lock:
            if self._operation == "presenter":
                raise ValueError("Settings are locked during an automatic scenario.")
            settings = {"mode": mode, "critical": sorted(set(critical))}
            if self._store is not None:
                self._store.save_settings(settings)
            self._settings = settings
            if self._detector is not None:
                self._detector.configure(mode, critical)
            return self._snapshot()

    @staticmethod
    def _stop_worker(stopped, worker):
        stopped.set()
        worker.join()

    @staticmethod
    def _stop_child(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def _close_run(self):
        if self._resources is not None:
            self._resources.close()
            self._resources = None
        if self._detector is not None:
            self._detector.end_run(monotonic())
        self._detector = None
        self._generator = None

    def close(self):
        self._stop.set()
        controller = self._controller
        if controller is not None:
            controller.join()
        with self._lock:
            self._controller = None
            self._close_run()

    def approve_isolation(self, incident_id=None):
        with self._lock:
            if self._detector is None:
                raise ValueError("Start the lab first.")
            self._detector.approve_isolation(monotonic(), incident_id)
            return self._snapshot()

    def release(self, incident_id=None):
        with self._lock:
            if self._detector is None:
                raise ValueError("Start the lab first.")
            self._detector.release(monotonic(), incident_id)
            return self._snapshot()

    def _snapshot(self):
        counts = self._store.dashboard_counts() if self._store else {"today": 0, "last_alert": None}
        common = {"settings": self._settings, "counts": counts}
        if self._detector is None:
            return {**common, "active": False}
        if self._generator.poll() is not None:
            self._detector.record_error()
        return {**common, **self._detector.snapshot(), "gateway_pid": os.getpid(), "generator_pid": self._generator.pid}

    def snapshot(self):
        with self._lock:
            return self._snapshot()

    @staticmethod
    def _receive(gateway, sources, detector, stopped):
        while not stopped.is_set():
            try:
                payload, address = gateway.recvfrom(1024)
            except socket.timeout:
                detector.advance(monotonic())
                continue
            except OSError:
                detector.record_error()
                stopped.set()
                return
            key = sources.get(address)
            if key is not None:
                detector.observe(key, len(payload), monotonic())
