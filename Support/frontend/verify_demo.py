"""Verify the bundled capstone demo through its localhost HTTP interface."""
import json
from threading import Thread
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from Support.frontend.dashboard import DashboardHandler, DashboardServer


LOCAL_OPENER = build_opener(ProxyHandler({}))


class EvidenceHandler(DashboardHandler):
    def log_request(self, code='-', size='-'):
        pass


def read_json(base, path, body=None):
    request = Request(base + path)
    if body is not None:
        request.data = json.dumps(body).encode('utf-8')
        request.add_header('Content-Type', 'application/json')
    with LOCAL_OPENER.open(request, timeout=15) as response:
        return json.load(response)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_sensor(base):
    normal = read_json(base, '/api/sensor', {'registered': True})
    outside = read_json(base, '/api/sensor', {'registered': False})
    require(normal['device_id'] == 'simulated-sensor-01' and normal['verdict'] == 'accepted',
            'Registered sensor should be accepted')
    require(outside['device_id'] == 'synthetic-unregistered-01' and outside['verdict'] == 'alert',
            'Unregistered sensor should raise a policy alert')
    require(normal['temperature_c'] == outside['temperature_c'] == 22.5,
            'Both sensor packets should carry the same temperature')
    print(f"Sensor policy | {normal['device_id']}: accepted | {outside['device_id']}: alert | "
          f"{outside['alert_reason']}")


def check_clip(base, scene, label_count, alert_offsets):
    query = urlencode({'scene': scene})
    info = read_json(base, f'/api/packet-info?{query}')
    require(info['total'] == 60, 'Expected a one-minute packet clip')
    windows = [read_json(base, '/api/packet-window', {'scene': scene, 'index': index})
               for index in range(info['total'])]
    actual_offsets = [window['index'] for window in windows if window['alert']]
    require(actual_offsets == alert_offsets, f'Unexpected alert windows in {scene}: {actual_offsets}')
    labels = read_json(base, f'/api/packet-labels?{query}')['starts']
    matched = sum(label['offset'] in actual_offsets for label in labels)
    require(len(labels) == label_count and matched == 0,
            f'Unexpected labeled-start evidence in {scene}')
    print(f"IoT-23 {scene} | {len(actual_offsets)}/{len(windows)} windows alerted | "
          f"{matched}/{len(labels)} labeled starts in alerted windows")
    if scene == 'peak':
        peak = windows[10]
        require(peak['bytes'] == 8694 and peak['triggers'] == ['bytes'],
                'Expected a frame-byte alert in peak window 10')
        print(f"IoT-23 peak | window +10 s recorded {peak['bytes']:,} frame bytes | "
              f"threshold {info['thresholds']['bytes']:,} bytes")


def check_models(base):
    example = {'index': 6}
    comparison = read_json(base, '/api/faculty/compare', example)
    require(comparison['fedavg']['category'] == 'DoS-SYN_Flood' and
            comparison['fedmade']['category'] == 'DDoS-SYN_Flood',
            'Saved models returned unexpected Example 7 predictions')
    print(f"Example 7 | FedAvg: {comparison['fedavg']['category']} | "
          f"Adapted FedMADE: {comparison['fedmade']['category']}")
    answer = read_json(base, '/api/faculty/answer', example)
    require(answer['true_class_name'] == 'DDoS-SYN_Flood', 'Unexpected Example 7 validation label')
    print(f"Example 7 | separately fetched label: {answer['true_class_name']}")


def main():
    with DashboardServer(0) as server:
        server.RequestHandlerClass = EvidenceHandler
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_address[1]}'
        try:
            check_sensor(base)
            check_clip(base, 'starts', 3, [])
            check_clip(base, 'peak', 1, [10])
            check_models(base)
        finally:
            server.shutdown()
            thread.join()
    print('PASS: sensor policy, two recorded packet clips, and saved-model replay.')


if __name__ == '__main__':
    main()
