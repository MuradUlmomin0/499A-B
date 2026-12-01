"""Persistent loopback gateway and sender for the synthetic sensor testbed."""
import argparse
from collections import deque
from dataclasses import asdict
import json
import socket
from threading import Event, Lock, Thread
from time import monotonic, sleep

from Support.frontend.sensor_lab import (
    MAX_DATAGRAM_BYTES,
    REGISTERED_DEVICE_ID,
    UNREGISTERED_DEVICE_ID,
    inspect_datagram,
)

LOOPBACK = "127.0.0.1"
DEFAULT_SENSOR_PORT = 8765
HISTORY_LIMIT = 48


class VirtualGateway:
    """Receive UDP readings independently of browser requests."""

    def __init__(self, port=DEFAULT_SENSOR_PORT):
        self.port = port
        self._stop = Event()
        self._lock = Lock()
        self._history = deque(maxlen=HISTORY_LIMIT)
        self._received = self._accepted = self._alerts = self._invalid = 0
        self._error = None

    def __enter__(self):
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._udp.bind((LOOPBACK, self.port))
            self.port = self._udp.getsockname()[1]
            self._udp.settimeout(0.2)
            self._worker = Thread(target=self._receive, daemon=True)
            self._worker.start()
        except BaseException:
            self._udp.close()
            raise
        return self

    def __exit__(self, *_):
        self._stop.set()
        try:
            self._worker.join()
        finally:
            self._udp.close()

    def _receive(self):
        while not self._stop.is_set():
            try:
                payload, _ = self._udp.recvfrom(MAX_DATAGRAM_BYTES + 1)
            except socket.timeout:
                continue
            except OSError:
                with self._lock:
                    self._error = "The local UDP listener stopped."
                return

            try:
                result = inspect_datagram(payload, started=monotonic())
            except ValueError:
                with self._lock:
                    self._received += 1
                    self._invalid += 1
                continue

            with self._lock:
                self._received += 1
                if result.verdict == "accepted":
                    self._accepted += 1
                else:
                    self._alerts += 1
                reading = asdict(result)
                reading["timestamp"] = result.timestamp.isoformat()
                reading["sequence"] = self._received
                self._history.append(reading)

    def snapshot(self):
        with self._lock:
            return {
                "enabled": True,
                "port": self.port,
                "error": self._error,
                "received": self._received,
                "accepted": self._accepted,
                "alerts": self._alerts,
                "invalid": self._invalid,
                "readings": list(self._history),
            }


def main():
    parser = argparse.ArgumentParser(description="Send synthetic temperature readings on localhost.")
    parser.add_argument("--port", type=int, default=DEFAULT_SENSOR_PORT, help="Local gateway UDP port")
    parser.add_argument("--scenario", choices=("registered", "unregistered"), default="registered")
    parser.add_argument("--count", type=int, default=8, help="Number of readings at one per second (1–60)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.count <= 60:
        parser.error("Port must be 1–65535 and count must be 1–60.")
    device_id = REGISTERED_DEVICE_ID if args.scenario == "registered" else UNREGISTERED_DEVICE_ID
    payload = json.dumps({"device_id": device_id, "temperature_c": 22.5}).encode("utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        for index in range(args.count):
            sender.sendto(payload, (LOOPBACK, args.port))
            print(f"{index + 1}/{args.count} Sent {device_id} | 22.5 °C | UDP {LOOPBACK}:{args.port}", flush=True)
            if index + 1 < args.count:
                sleep(1)


if __name__ == "__main__":
    main()
