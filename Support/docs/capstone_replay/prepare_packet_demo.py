#!/usr/bin/env python3
"""Derive the two payload-free IoT-23 packet replay clips and their reference limits."""

import argparse
from collections import Counter
import hashlib
import ipaddress
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from Support.frontend.packet_replay import CLIP_SECONDS, MICROSECONDS, ipv4_transport, load_replay, read_pcap


SOURCE = "IoT-23 CTU-IoT-Malware-Capture-21-1"
REFERENCE = "IoT-23 CTU-Honeypot-Capture-7-1 (Somfy-01)"
MAX_LABEL_BYTES = 8 * 1024 * 1024
PRELUDE_SECONDS = 10


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def exact_microseconds(timestamp):
    second, _, fraction = timestamp.partition(".")
    fraction = fraction.rstrip("0")
    if not second.isdecimal() or (fraction and not fraction.isdecimal()) or len(fraction) > 6:
        raise ValueError("Expected Zeek time in epoch seconds with microsecond precision")
    return int(second) * MICROSECONDS + int(fraction.ljust(6, "0"))


def source_labels(path):
    fields = None
    counts = Counter()
    malicious = []
    required = {
        "ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "label", "detailed-label",
    }
    with path.open("r", encoding="utf-8") as source:
        if source.seek(0, 2) > MAX_LABEL_BYTES:
            raise ValueError("Label file exceeds the size limit")
        source.seek(0)
        for line in source:
            if line.startswith("#fields"):
                fields = line.split()[1:]
                if len(set(fields)) != len(fields) or not required.issubset(fields):
                    raise ValueError("Missing or duplicate Zeek fields")
                continue
            if line.startswith("#") or not line.strip():
                continue
            values = line.split()
            if fields is None or len(fields) != len(values):
                raise ValueError("Unexpected Zeek row format")
            row = dict(zip(fields, values))
            src = ipaddress.ip_address(row["id.orig_h"])
            dst = ipaddress.ip_address(row["id.resp_h"])
            protocol = {"tcp": 6, "udp": 17}.get(row["proto"].lower())
            if src.version != 4 or dst.version != 4 or protocol is None:
                continue
            source_port = int(row["id.orig_p"])
            destination_port = int(row["id.resp_p"])
            if not (0 <= source_port <= 65535 and 0 <= destination_port <= 65535):
                raise ValueError("Invalid port in Zeek row")
            key = (
                exact_microseconds(row["ts"]),
                (src.packed, dst.packed, protocol, source_port, destination_port),
            )
            counts[key] += 1
            if row["label"].lower() == "malicious":
                malicious.append((key, row["detailed-label"]))
    if not counts:
        raise ValueError("No eligible label rows")
    return counts, malicious


def scan_capture(path, relevant=None):
    packets = Counter()
    wire_bytes = Counter()
    matches = Counter()
    first = last = None
    record_count = 0
    for packet in read_pcap(path):
        first = packet.second if first is None else min(first, packet.second)
        last = packet.second if last is None else max(last, packet.second)
        record_count += 1
        transport = ipv4_transport(packet)
        if transport is not None:
            packets[packet.second] += 1
            wire_bytes[packet.second] += packet.wire_length
            if relevant is not None:
                key = (packet.timestamp_us, transport)
                if key in relevant:
                    matches[key] += 1
    if not packets:
        raise ValueError("Capture has no eligible packets")
    return first, last, record_count, packets, wire_bytes, matches


def calibrate(path):
    first, last, records, packets, wire_bytes, _ = scan_capture(path)
    complete_nonempty = [second for second in packets if first < second < last]
    samples = len(complete_nonempty)
    if not samples:
        raise ValueError("Calibration has no nonempty complete seconds")
    rank = (99 * samples + 99) // 100
    return {
        "thresholds": {
            "packets": sorted(packets[second] for second in complete_nonempty)[rank - 1],
            "bytes": sorted(wire_bytes[second] for second in complete_nonempty)[rank - 1],
        },
        "reference_capture": {
            "sha256": digest(path),
            "records": records,
            "first_second": first,
            "last_second": last,
            "complete_seconds": last - first - 1,
            "eligible_nonempty_complete_seconds": samples,
            "nearest_rank": rank,
        },
    }


def checksum(data):
    words = struct.unpack(f"!{len(data) // 2}H", data)
    result = sum(words)
    while result >> 16:
        result = (result & 0xFFFF) + (result >> 16)
    return 0xFFFF - result


def header_only(packet, transport, address_map):
    source, destination, protocol, source_port, destination_port = transport
    # Assign consistent, non-routable 0/8 aliases and do not emit the mapping.
    for address in (source, destination):
        if address not in address_map:
            address_map[address] = (len(address_map) + 1).to_bytes(4, "big")
    source = address_map[source]
    destination = address_map[destination]
    # Retain at least the first four bytes (ports). Use a normalized, payload-free
    # transport header whenever the original wire length can hold it.
    if protocol == 6 and packet.wire_length >= 54:
        tcp = struct.pack("!HHIIBBHHH", source_port, destination_port, 0, 0, 0x50, 0, 0, 0, 0)
        transport_length = len(tcp)
        pseudo = struct.pack("!4s4sBBH", source, destination, 0, protocol, transport_length)
        layer4 = tcp[:16] + struct.pack("!H", checksum(pseudo + tcp)) + tcp[18:]
    elif protocol == 17 and packet.wire_length >= 42:
        layer4 = struct.pack("!HHHH", source_port, destination_port, 8, 0)
    else:
        layer4 = struct.pack("!HH", source_port, destination_port)
    ip = struct.pack(
        "!BBHHHBBH4s4s", 0x45, 0, 20 + len(layer4), 0, 0, 1, protocol, 0, source, destination,
    )
    ip = ip[:10] + struct.pack("!H", checksum(ip)) + ip[12:]
    ethernet = b"\x02\x00\x00\x00\x00\x01\x02\x00\x00\x00\x00\x02\x08\x00"
    return ethernet + ip + layer4


def write_clips(path, clips):
    address_map = {}
    pcap_header = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 54, 1)
    for directory, start in clips:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "replay.pcap").open("wb") as capture:
            capture.write(pcap_header)
            for packet in read_pcap(path):
                if start <= packet.second < start + CLIP_SECONDS:
                    transport = ipv4_transport(packet)
                    if transport is None:
                        continue
                    frame = header_only(packet, transport, address_map)
                    capture.write(struct.pack(
                        "<IIII", packet.second, packet.within_second_us, len(frame), packet.wire_length,
                    ))
                    capture.write(frame)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def prepare(malicious_path, labels_path, reference_path, output):
    limits = calibrate(reference_path)
    label_counts, malicious = source_labels(labels_path)
    first, last, records, packets, wire_bytes, found = scan_capture(malicious_path, label_counts)
    matched = sorted(
        (timestamp, category) for (timestamp, transport), category in malicious
        if label_counts[(timestamp, transport)] == found[(timestamp, transport)] == 1
    )
    if not matched:
        raise ValueError("No uniquely matched malicious starts")
    first_start = matched[0][0] // MICROSECONDS
    peak = min(wire_bytes, key=lambda second: (-wire_bytes[second], second))
    selections = [
        ("", first_start - PRELUDE_SECONDS, "First uniquely matched malicious connection start"),
        ("peak", peak - PRELUDE_SECONDS, "Peak eligible original-frame byte count"),
    ]
    if any(not (first < start and start + CLIP_SECONDS - 1 < last) for _, start, _ in selections):
        raise ValueError("Capture does not span each selected clip in complete seconds")

    output.mkdir(parents=True, exist_ok=True)
    result = {
        "source_records": records,
        "unique_malicious_starts": len(matched),
        "eligible_malicious_start_rows": len(malicious),
        "thresholds": limits["thresholds"],
        "reference_capture": limits["reference_capture"],
        "clips": {},
    }
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        write_clips(malicious_path, [(staging / name, start) for name, start, _ in selections])
        source_details = {"pcap_sha256": digest(malicious_path), "labels_sha256": digest(labels_path)}
        for name, start, selection in selections:
            directory = staging / name
            starts = [
                {
                    "second": timestamp // MICROSECONDS,
                    "offset": timestamp // MICROSECONDS - start,
                    "within_second_us": timestamp % MICROSECONDS,
                    "category": category,
                }
                for timestamp, category in matched
                if start * MICROSECONDS <= timestamp < (start + CLIP_SECONDS) * MICROSECONDS
            ]
            write_json(directory / "labels.json", {"starts": starts})
            write_json(directory / "calibration.json", {
                "source": SOURCE,
                "reference": REFERENCE,
                "total": CLIP_SECONDS,
                "clip_start": start,
                "selection": selection,
                "source_inputs": source_details,
                **limits,
            })
            replay = load_replay(directory)
            alerts = []
            for index in range(CLIP_SECONDS):
                window = replay.window(index)
                second = start + index
                if (window["packets"], window["bytes"]) != (packets[second], wire_bytes[second]):
                    raise ValueError("Sanitized replay does not reproduce raw capture features")
                if window["alert"]:
                    alerts.append(index)
            if replay.labels()["starts"] != starts:
                raise ValueError("Sanitized replay label sidecar differs from the selected labels")
            result["clips"][name or "first_start"] = {
                "start_second": start,
                "matched_malicious_starts": len(starts),
                "alert_offsets": alerts,
                "pcap_sha256": digest(directory / "replay.pcap"),
            }
        for name, _, _ in selections:
            destination = output / name
            destination.mkdir(exist_ok=True)
            for filename in ("replay.pcap", "labels.json", "calibration.json"):
                (staging / name / filename).replace(destination / filename)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("malicious_capture", type=Path)
    parser.add_argument("connection_labels", type=Path)
    parser.add_argument("benign_reference", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    try:
        result = prepare(
            options.malicious_capture, options.connection_labels, options.benign_reference, options.output,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
