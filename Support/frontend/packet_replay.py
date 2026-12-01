"""Read a fixed, offline IPv4 TCP/UDP packet replay and score one second."""

from dataclasses import dataclass
import json
from pathlib import Path
import struct


CLIP_SECONDS = 60
MAX_SOURCE_BYTES = 128 * 1024 * 1024
MAX_REPLAY_BYTES = 4 * 1024 * 1024
MAX_PACKET_BYTES = 1024 * 1024
MAX_RECORDS = 1_000_000
MAX_JSON_BYTES = 64 * 1024
MICROSECONDS = 1_000_000
PCAP_ENDIAN = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">"}


@dataclass(frozen=True, slots=True)
class CapturePacket:
    second: int
    within_second_us: int
    wire_length: int
    frame: bytes

    @property
    def timestamp_us(self):
        return self.second * MICROSECONDS + self.within_second_us


def read_pcap(path, *, max_bytes=MAX_SOURCE_BYTES):
    """Yield classic microsecond Ethernet records, checking file framing."""
    with Path(path).open("rb") as capture:
        file_size = capture.seek(0, 2)
        if file_size > max_bytes:
            raise ValueError("PCAP exceeds the file size limit")
        capture.seek(0)
        header = capture.read(24)
        endian = PCAP_ENDIAN.get(header[:4])
        if len(header) != 24 or endian is None:
            raise ValueError("Expected classic microsecond-resolution PCAP")
        major, minor, _, _, snaplen, linktype = struct.unpack(f"{endian}HHIIII", header[4:])
        if (major, minor, linktype) != (2, 4, 1) or not snaplen:
            raise ValueError("Expected PCAP 2.4 with Ethernet link type and positive snaplen")

        packet_header = struct.Struct(f"{endian}IIII")
        records = 0
        while raw_header := capture.read(packet_header.size):
            if len(raw_header) != packet_header.size:
                raise ValueError("Truncated PCAP record header")
            second, within_second_us, included, original = packet_header.unpack(raw_header)
            if within_second_us >= MICROSECONDS or included > min(snaplen, original, MAX_PACKET_BYTES):
                raise ValueError("Invalid PCAP record timestamp or length")
            records += 1
            if records > MAX_RECORDS or capture.tell() + included > file_size:
                raise ValueError("PCAP exceeds the record limit or has a truncated record")
            frame = capture.read(included)
            if len(frame) != included:
                raise ValueError("Truncated PCAP record")
            yield CapturePacket(second, within_second_us, original, frame)


def ipv4_transport(packet):
    """Return directional IPv4 TCP/UDP keys for frames with visible ports."""
    frame = packet.frame
    if len(frame) < 14:
        return None
    ether_type = int.from_bytes(frame[12:14], "big")
    ip = 14
    for _ in range(2):
        if ether_type not in (0x8100, 0x88A8, 0x9100) or len(frame) < ip + 4:
            break
        ether_type = int.from_bytes(frame[ip + 2:ip + 4], "big")
        ip += 4
    if ether_type != 0x0800 or len(frame) < ip + 20:
        return None
    version, words = divmod(frame[ip], 16)
    transport = ip + 4 * words
    if version != 4 or words < 5 or len(frame) < transport + 4:
        return None
    total_length = int.from_bytes(frame[ip + 2:ip + 4], "big")
    protocol = frame[ip + 9]
    fragment = int.from_bytes(frame[ip + 6:ip + 8], "big")
    if protocol not in (6, 17) or fragment & 0x1FFF or total_length < 4 * words + 4:
        return None
    source_port, destination_port = struct.unpack_from("!HH", frame, transport)
    return frame[ip + 12:ip + 16], frame[ip + 16:ip + 20], protocol, source_port, destination_port


def _read_json(path):
    with path.open("rb") as source:
        raw = source.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("Packet replay metadata exceeds the size limit")
    return json.loads(raw)


def _natural(value):
    return type(value) is int and value >= 0


def _nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


class PacketReplay:
    def __init__(self, directory, source, reference, clip_start, thresholds, windows):
        self._directory = directory
        self._source = source
        self._reference = reference
        self._clip_start = clip_start
        self._thresholds = thresholds
        self._windows = windows

    def info(self):
        return {
            "total": CLIP_SECONDS,
            "source": self._source,
            "reference": self._reference,
            "clip_start": self._clip_start,
            "thresholds": dict(self._thresholds),
        }

    def window(self, index):
        if not _natural(index) or index >= CLIP_SECONDS:
            raise IndexError("Packet replay window index outside available range")
        packets = 0
        wire_bytes = 0
        for packet in self._windows[index]:
            if ipv4_transport(packet) is not None:
                packets += 1
                wire_bytes += packet.wire_length
        features = {"packets": packets, "bytes": wire_bytes}
        triggers = [name for name, value in features.items() if value > self._thresholds[name]]
        return {
            "index": index,
            **features,
            "alert": bool(triggers),
            "triggers": triggers,
            "end_second": self._clip_start + index + 1,
        }

    def labels(self):
        document = _read_json(self._directory / "labels.json")
        starts = document.get("starts") if isinstance(document, dict) else None
        if not isinstance(starts, list):
            raise ValueError("Expected a packet replay starts list")
        output = []
        for row in starts:
            if not isinstance(row, dict):
                raise ValueError("Invalid packet replay label row")
            second = row.get("second")
            offset = row.get("offset")
            within_second_us = row.get("within_second_us")
            category = row.get("category")
            if (
                not _natural(offset)
                or offset >= CLIP_SECONDS
                or not _natural(second)
                or second != self._clip_start + offset
                or not _natural(within_second_us)
                or within_second_us >= MICROSECONDS
                or not _nonempty_text(category)
            ):
                raise ValueError("Invalid packet replay label metadata")
            output.append({
                "second": second,
                "offset": offset,
                "within_second_us": within_second_us,
                "category": category,
            })
        return {"starts": output}


def load_replay(directory):
    """Load detector configuration and a bounded local capture. Labels are opt-in."""
    directory = Path(directory)
    config = _read_json(directory / "calibration.json")
    if not isinstance(config, dict):
        raise ValueError("Expected a packet replay calibration object")
    source = config.get("source")
    reference = config.get("reference")
    clip_start = config.get("clip_start")
    thresholds = config.get("thresholds")
    if (
        not _nonempty_text(source)
        or not _nonempty_text(reference)
        or not _natural(clip_start)
        or type(config.get("total")) is not int
        or config["total"] != CLIP_SECONDS
        or not isinstance(thresholds, dict)
        or set(thresholds) != {"packets", "bytes"}
        or not all(_natural(value) for value in thresholds.values())
    ):
        raise ValueError("Invalid packet replay calibration metadata")
    windows = [[] for _ in range(CLIP_SECONDS)]
    for packet in read_pcap(directory / "replay.pcap", max_bytes=MAX_REPLAY_BYTES):
        index = packet.second - clip_start
        if not 0 <= index < CLIP_SECONDS:
            raise ValueError("Packet timestamp falls outside the replay clip")
        windows[index].append(packet)
    return PacketReplay(directory, source, reference, clip_start, thresholds, windows)
