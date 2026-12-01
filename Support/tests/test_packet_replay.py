"""Tests for the actual packaged replay and its bounded, label-free inference."""

import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from Support.frontend.packet_replay import CLIP_SECONDS, ipv4_transport, load_replay, read_pcap


DEMO_PACKETS = Path(__file__).resolve().parents[1] / "frontend" / "demo_packets"


class PackagedReplayTest(unittest.TestCase):
    def test_first_matched_start_clip(self):
        replay = load_replay(DEMO_PACKETS)
        info = replay.info()
        self.assertEqual(info["total"], CLIP_SECONDS)
        self.assertEqual(info["clip_start"], 1538573123)
        self.assertEqual(info["thresholds"], {"packets": 22, "bytes": 5980})
        windows = [replay.window(index) for index in range(info["total"])]
        self.assertEqual([window["index"] for window in windows], list(range(60)))
        self.assertEqual(windows[-1]["end_second"], 1538573183)
        self.assertEqual(sum(window["packets"] for window in windows), 29)
        self.assertEqual(sum(not window["packets"] for window in windows), 46)
        self.assertFalse(any(window["alert"] for window in windows))
        self.assertEqual(
            [row["offset"] for row in replay.labels()["starts"]], [10, 17, 25],
        )
        self.assertEqual(replay.labels()["starts"][0]["within_second_us"], 455854)
        for index in (-1, 60, "0", True):
            with self.assertRaises(IndexError):
                replay.window(index)

    def test_peak_clip(self):
        replay = load_replay(DEMO_PACKETS / "peak")
        windows = [replay.window(index) for index in range(60)]
        self.assertEqual([window["index"] for window in windows if window["alert"]], [10])
        self.assertEqual(replay.window(10), {
            "index": 10,
            "packets": 14,
            "bytes": 8694,
            "alert": True,
            "triggers": ["bytes"],
            "end_second": 1538573218,
        })
        self.assertEqual(replay.labels(), {"starts": [{
            "second": 1538573216,
            "offset": 9,
            "within_second_us": 43510,
            "category": "C&C-Torii",
        }]})
        self.assertEqual(replay.window(0), {
            "index": 0,
            "packets": 0,
            "bytes": 0,
            "alert": False,
            "triggers": [],
            "end_second": 1538573208,
        })

    def test_only_normalized_headers_are_packaged(self):
        for directory in (DEMO_PACKETS, DEMO_PACKETS / "peak"):
            packets = list(read_pcap(directory / "replay.pcap"))
            self.assertTrue(packets)
            for packet in packets:
                frame = packet.frame
                self.assertEqual(frame[12:15], b"\x08\x00\x45")
                self.assertEqual(frame[22], 1)
                self.assertEqual((frame[26], frame[30]), (0, 0))
                self.assertEqual(len(frame), 54 if frame[23] == 6 else 42)
                self.assertEqual(len(frame) - 14, struct.unpack_from(">H", frame, 16)[0])
                self.assertGreaterEqual(packet.wire_length, len(frame))
                self.assertIsNotNone(ipv4_transport(packet))

    def test_labels_optional_and_returns_independent_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("calibration.json", "replay.pcap"):
                shutil.copyfile(DEMO_PACKETS / "peak" / name, directory / name)
            replay = load_replay(directory)
            expected = replay.window(10)
            actual = replay.window(10)
            actual["triggers"].append("modified")
            self.assertEqual(replay.window(10), expected)
            with self.assertRaises(FileNotFoundError):
                replay.labels()
            (directory / "labels.json").write_text("{malformed}", encoding="utf-8")
            self.assertEqual(replay.window(10), expected)
            with self.assertRaises(json.JSONDecodeError):
                replay.labels()

    def test_strict_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shutil.copyfile(DEMO_PACKETS / "peak" / "replay.pcap", directory / "replay.pcap")
            config = json.loads((DEMO_PACKETS / "peak" / "calibration.json").read_text())
            config["thresholds"] = {"packets": 14, "bytes": 8694}
            (directory / "calibration.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertFalse(load_replay(directory).window(10)["alert"])
            config["thresholds"]["packets"] -= 1
            (directory / "calibration.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(load_replay(directory).window(10)["triggers"], ["packets"])

    def test_truncated_records_and_malformed_config_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config_path = directory / "calibration.json"
            shutil.copyfile(DEMO_PACKETS / "calibration.json", config_path)
            raw = (DEMO_PACKETS / "replay.pcap").read_bytes()
            (directory / "replay.pcap").write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "truncated record"):
                load_replay(directory)
            config = json.loads(config_path.read_text())
            config["thresholds"]["packets"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "calibration metadata"):
                load_replay(directory)


if __name__ == "__main__":
    unittest.main()
