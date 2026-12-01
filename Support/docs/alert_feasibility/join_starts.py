#!/usr/bin/env python3
"""Passively audit exact connection-start joins; emit aggregate JSON to stdout."""
import argparse
import collections
import decimal
import hashlib
import ipaddress
import json
import struct
import sys

MAX_PACKET_BYTES = 16 * 1024 * 1024


def digest(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def labels(path):
    rows = []
    names = None
    with open(path, encoding='utf-8') as source:
        for line in source:
            if line.startswith('#fields'):
                names = line.split()[1:]
                required = ['ts', 'id.orig_h', 'id.orig_p', 'id.resp_h', 'id.resp_p', 'proto', 'label']
                if len(set(names)) != len(names) or not set(required) <= set(names):
                    raise ValueError('missing or duplicate label fields')
            elif line.strip() and not line.startswith('#'):
                if names is None:
                    raise ValueError('data before fields')
                values = line.split()
                if len(values) != len(names):
                    raise ValueError('label row width mismatch')
                record = dict(zip(names, values))
                label = record['label'].lower()
                if label not in ('benign', 'malicious'):
                    raise ValueError('unexpected label ' + label)
                try:
                    timestamp = decimal.Decimal(record['ts']) * 1000000
                    if timestamp != timestamp.to_integral_value():
                        raise ValueError('timestamp not microsecond exact')
                    origin = ipaddress.ip_address(record['id.orig_h'])
                    responder = ipaddress.ip_address(record['id.resp_h'])
                    protocol = record['proto'].lower()
                    origin_port = int(record['id.orig_p'])
                    responder_port = int(record['id.resp_p'])
                    if not (0 <= origin_port <= 65535 and 0 <= responder_port <= 65535):
                        raise ValueError('invalid port')
                    key = None
                    if origin.version == responder.version == 4 and protocol in ('tcp', 'udp'):
                        key = (int(timestamp), origin.packed, responder.packed, protocol, origin_port, responder_port)
                except (decimal.InvalidOperation, ValueError) as error:
                    raise ValueError('invalid label row: ' + str(error)) from error
                rows.append((label, key))
    if names is None or not rows:
        raise ValueError('missing schema or rows')
    return rows


def packets(path, relevant):
    stats = collections.Counter()
    matches = collections.Counter()
    with open(path, 'rb') as source:
        header = source.read(24)
        if len(header) != 24:
            raise ValueError('short pcap header')
        magic = header[:4]
        if magic == b'\xd4\xc3\xb2\xa1':
            endian = '<'
        elif magic == b'\xa1\xb2\xc3\xd4':
            endian = '>'
        else:
            raise ValueError('requires microsecond classic pcap')
        major, minor, _, _, snaplen, link = struct.unpack(endian + 'HHIIII', header[4:])
        if (major, minor) != (2, 4) or link != 1 or not snaplen:
            raise ValueError('requires pcap 2.4 Ethernet with valid snaplen')
        while True:
            packet_header = source.read(16)
            if not packet_header:
                break
            if len(packet_header) != 16:
                raise ValueError('short packet header')
            seconds, microseconds, included_length, original_length = struct.unpack(endian + 'IIII', packet_header)
            if microseconds >= 1000000 or included_length > snaplen or included_length > original_length:
                raise ValueError('invalid packet length/timestamp')
            if included_length > MAX_PACKET_BYTES:
                raise ValueError('packet exceeds size limit')
            packet = source.read(included_length)
            if len(packet) != included_length:
                raise ValueError('short packet')
            stats['all_packets'] += 1
            if included_length < 14:
                stats['short_ethernet'] += 1
                continue
            ether_type = struct.unpack('!H', packet[12:14])[0]
            offset = 14
            while ether_type in (0x8100, 0x88a8, 0x9100):
                if len(packet) < offset + 4:
                    raise ValueError('truncated vlan header')
                ether_type = struct.unpack('!H', packet[offset + 2:offset + 4])[0]
                offset += 4
            if ether_type != 0x0800:
                stats['non_ipv4'] += 1
                continue
            if len(packet) < offset + 20:
                stats['short_ipv4'] += 1
                continue
            version = packet[offset] >> 4
            ip_header_length = (packet[offset] & 15) * 4
            ip_total_length = struct.unpack('!H', packet[offset + 2:offset + 4])[0]
            if version != 4 or ip_header_length < 20 or ip_total_length < ip_header_length:
                raise ValueError('malformed ipv4')
            if len(packet) < offset + ip_header_length:
                stats['short_ipv4'] += 1
                continue
            protocol = packet[offset + 9]
            fragment_offset = struct.unpack('!H', packet[offset + 6:offset + 8])[0] & 0x1fff
            if protocol not in (6, 17):
                stats['other_ipv4_protocol'] += 1
                continue
            if fragment_offset:
                stats['noninitial_fragment'] += 1
                continue
            if ip_total_length < ip_header_length + 4:
                raise ValueError('malformed transport length')
            if len(packet) < offset + ip_header_length + 4:
                stats['short_transport'] += 1
                continue
            origin_port, responder_port = struct.unpack('!HH', packet[offset + ip_header_length:offset + ip_header_length + 4])
            protocol_name = 'tcp' if protocol == 6 else 'udp'
            key = (seconds * 1000000 + microseconds, packet[offset + 12:offset + 16],
                   packet[offset + 16:offset + 20], protocol_name, origin_port, responder_port)
            stats['eligible_ipv4_tcp_udp'] += 1
            if key in relevant:
                matches[key] += 1
    assert stats['all_packets'] == sum(value for key, value in stats.items() if key != 'all_packets')
    return stats, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pcap')
    parser.add_argument('labels')
    args = parser.parse_args()
    rows = labels(args.labels)
    keys = collections.Counter(key for _, key in rows if key is not None)
    stats, found = packets(args.pcap, keys)
    output = {}
    for label in ('benign', 'malicious'):
        counts = collections.Counter()
        for row_label, key in rows:
            if row_label != label:
                continue
            counts['total_label_rows'] += 1
            if key is None:
                counts['ineligible_non_ipv4_or_non_tcp_udp'] += 1
                continue
            counts['eligible_label_rows'] += 1
            if not found[key]:
                counts['unmatched_rows'] += 1
            elif keys[key] == 1 and found[key] == 1:
                counts['unique_one_to_one_rows'] += 1
            else:
                counts['ambiguous_collision_rows'] += 1
        for field in ('total_label_rows', 'ineligible_non_ipv4_or_non_tcp_udp', 'eligible_label_rows',
                      'unmatched_rows', 'unique_one_to_one_rows', 'ambiguous_collision_rows'):
            counts[field] += 0
        assert counts['total_label_rows'] == counts['eligible_label_rows'] + counts['ineligible_non_ipv4_or_non_tcp_udp']
        assert counts['eligible_label_rows'] == counts['unmatched_rows'] + counts['unique_one_to_one_rows'] + counts['ambiguous_collision_rows']
        total = counts['total_label_rows']
        counts['unique_coverage_all_rows'] = counts['unique_one_to_one_rows'] / total if total else None
        output[label] = dict(counts)
    result = {
        'pcap_sha256': digest(args.pcap),
        'labels_sha256': digest(args.labels),
        'packet_counts': dict(stats),
        'label_rows': output,
        'collision_summary': {
            'label_keys_with_multiple_rows': sum(count > 1 for count in keys.values()),
            'matched_keys_with_multiple_packets': sum(count > 1 for count in found.values()),
            'distinct_label_keys_matched': len(found),
        },
        'join': 'exact microsecond timestamp and directional IPv4 TCP/UDP source/destination address and ports',
        'limitations': [
            'Only connection-start matches are checked; no packet labels are assigned.',
            'Label strings are source claims, not incident verification.',
            'No inference, traffic transmission, model training, tolerance matching, or replay is performed.',
            'No IPv6, non-TCP/UDP, or noninitial IPv4 fragments are matched.',
            'Unique joins do not establish provenance, incident truth, or model compatibility.',
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, struct.error) as error:
        print('error: ' + str(error), file=sys.stderr)
        sys.exit(1)
