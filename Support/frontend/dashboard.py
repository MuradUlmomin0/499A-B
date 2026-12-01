"""Local HTTP adapter for the bundled dashboard and demonstration assets.

Run with ``python -m Support.frontend.dashboard`` from the project environment.
The server listens exclusively on IPv4 loopback and serves only the built UI.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from Support.frontend.automatic_replay import AutomaticReplay
from Support.frontend.autonomous_lab import AutonomousLab, MODES, OPERATIONS
from Support.frontend.incident_store import IncidentStore
from Support.frontend.packet_replay import load_replay
from Support.frontend.sensor_lab import observe_reading
from Support.frontend.service import (
    FrontendError, PredictionService, SENSITIVITY_GROUPS, UnavailableError, _check_asset,
    load_alert_results, load_research_results,
)

from Support.frontend.virtual_testbed import DEFAULT_SENSOR_PORT, VirtualGateway

WEB_ROOT = Path(__file__).resolve().parent / 'dashboard_web' / 'dist'
MAX_BODY = 4096
AUTOMATIC_REPLAY_ROUTES = {
    '/api/automatic-replay/start': ('start', ()),
    '/api/automatic-replay/next': ('next_record', ('run_id', 'index')),
    '/api/automatic-replay/reveal': ('reveal', ('run_id',)),
}


def serialize_prediction(view):
    row = view.frame.iloc[0]
    top = sorted(
        ({'category': name, 'score': float(row[f'probability_{i}'])}
         for i, name in enumerate(view.class_names)),
        key=lambda item: (item['category'] != row['class_name'], -item['score']),
    )[:3]
    return {
        'index': int(row['row_index']),
        'category': str(row['class_name']),
        'score': float(row['model_score']),
        'elapsed_ms': float(view.inference_ms),
        'model_name': view.model_name,
        'artifact_sha256': view.artifact_sha256,
        'top': top,
        'inputs': [{'feature': str(name), 'value': float(value)}
                   for name, value in view.feature_preview.iloc[0].items()],
        'testing_only': bool(view.testing_only),
    }


def packet_directory(root, scene):
    folder = root / 'Support/frontend/demo_packets'
    if scene == 'starts':
        return folder
    if scene == 'peak':
        return folder / 'peak'
    raise ValueError('Unknown packet excerpt.')


@lru_cache(maxsize=1)
def packet_replay(root, scene):
    folder = packet_directory(root, scene)
    for filename in ('replay.pcap', 'calibration.json'):
        _check_asset(folder / filename, root)
    return load_replay(folder)


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8502, *, service=None, web_root=WEB_ROOT, gateway=None, store=None):
        self.service = service if service is not None else PredictionService()
        self.automatic_replay = AutomaticReplay(self.service)
        self.incident_store = store
        self.autonomous_lab = AutonomousLab(store=store)
        self.web_root = Path(web_root).resolve()
        self.gateway = gateway
        super().__init__(('127.0.0.1', port), DashboardHandler)

    def server_close(self):
        try:
            self.autonomous_lab.close()
        finally:
            super().server_close()

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = 'LocalDashboard'
    sys_version = ''

    def _json(self, status, value):
        body = json.dumps(value, allow_nan=False, separators=(',', ':')).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message):
        self._json(status, {'error': message})

    def _local_host(self):
        # Reject DNS-rebinding Host headers even for requests without Origin.
        port = self.server.server_address[1]
        return self.headers.get('Host', '').lower() == f'127.0.0.1:{port}'

    def _body(self):
        if self.headers.get('Transfer-Encoding'):
            raise ValueError('Transfer encoding is not supported.')
        length = self.headers.get('Content-Length')
        if length is None or not length.isascii() or not length.isdecimal():
            raise ValueError('A valid Content-Length is required.')
        if len(length) > 8 or int(length) > MAX_BODY:
            raise ValueError('Request body is too large.')
        if self.headers.get_content_type() != 'application/json':
            raise ValueError('Content-Type must be application/json.')
        try:
            value = json.loads(self.rfile.read(int(length)).decode('utf-8'),
                               parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError('Invalid JSON body.') from exc
        if not isinstance(value, dict):
            raise ValueError('Request body must be a JSON object.')
        return value

    def do_GET(self):
        if not self._local_host():
            return self._error(HTTPStatus.FORBIDDEN, 'Invalid host.')
        parsed = urlsplit(self.path)
        try:
            if parsed.path == '/api/bootstrap':
                if parsed.query:
                    raise ValueError('Unexpected query parameters.')
                models = [{'key': c.key, 'label': c.label}
                          for c in self.server.service.catalog() if c.available]
                return self._json(HTTPStatus.OK, {'models': models,
                    'records': self.server.service.demo_summary()['records']})
            if parsed.path == '/api/incidents':
                if parsed.query:
                    raise ValueError('Unexpected query parameters.')
                store = self.server.incident_store
                return self._json(HTTPStatus.OK, {"incidents": store.history() if store else []})
            if parsed.path == '/api/autonomous-lab':
                if parsed.query:
                    raise ValueError('Unexpected query parameters.')
                return self._json(HTTPStatus.OK, self.server.autonomous_lab.snapshot())
            if parsed.path == '/api/virtual-testbed':
                if parsed.query:
                    raise ValueError('Unexpected query parameters.')
                gateway = self.server.gateway
                return self._json(HTTPStatus.OK, gateway.snapshot() if gateway else {'enabled': False})
            if parsed.path == '/api/faculty':
                if parsed.query:
                    raise ValueError('Unexpected query parameters.')
                return self._json(HTTPStatus.OK, {
                    'records': self.server.service.faculty_count(),
                    'groups': [{'key': key, 'label': label}
                               for key, (label, _) in SENSITIVITY_GROUPS.items()],
                })
            if parsed.path in ('/api/packet-info', '/api/packet-labels'):
                params = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
                if set(params) != {'scene'} or len(params['scene']) != 1:
                    raise ValueError('One packet excerpt is required.')
                scene = params['scene'][0]
                root = self.server.service.root
                replay = packet_replay(root, scene)
                if parsed.path == '/api/packet-info':
                    return self._json(HTTPStatus.OK, replay.info())
                _check_asset(packet_directory(root, scene) / 'labels.json', root)
                return self._json(HTTPStatus.OK, replay.labels())
            if parsed.path == '/api/research':
                params = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
                if (set(params) != {'partition', 'labels'} or
                    any(len(v) != 1 for v in params.values()) or
                    params['partition'][0] not in ('iid', 'dirichlet') or
                    params['labels'][0] not in ('clean', 'poisoned')):
                    raise ValueError('Invalid research parameters.')
                partition, labels = params['partition'][0], params['labels'][0]
                alerts = load_alert_results(condition=partition, attack_state=labels)
                comparisons = load_research_results(condition=partition)
                return self._json(HTTPStatus.OK, {'alerts': alerts.to_dict(orient='records'),
                                                  'comparisons': comparisons.to_dict(orient='records')})
            if parsed.path.startswith('/api/') or parsed.path == '/api':
                return self._error(HTTPStatus.NOT_FOUND, 'Not found.')
            return self._static(parsed.path)
        except ValueError as exc:
            if isinstance(exc, FrontendError):
                return self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
            return self._error(HTTPStatus.BAD_REQUEST, 'Invalid request.')
        except Exception:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, 'Dashboard request failed.')

    def _static(self, url_path):
        try:
            decoded = unquote(url_path, errors='strict')
            if '\x00' in decoded or '\\' in decoded or any(p in ('.', '..') for p in decoded.split('/')):
                return self._error(HTTPStatus.NOT_FOUND, 'Not found.')
            path = (self.server.web_root / decoded.lstrip('/')).resolve()
            if decoded == '/':
                path = (self.server.web_root / 'index.html').resolve()
            if not path.is_relative_to(self.server.web_root) or not path.is_file():
                return self._error(HTTPStatus.NOT_FOUND, 'Not found.')
            content = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(len(content)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)
        except (OSError, UnicodeError, ValueError):
            return self._error(HTTPStatus.NOT_FOUND, 'Not found.')

    def do_POST(self):
        if not self._local_host():
            self.close_connection = True
            return self._error(HTTPStatus.FORBIDDEN, 'Invalid host.')
        origin = self.headers.get('Origin')
        if origin is not None and origin != f'http://127.0.0.1:{self.server.server_address[1]}':
            self.close_connection = True
            return self._error(HTTPStatus.FORBIDDEN, 'Cross-origin requests are not allowed.')
        if self.path not in ('/api/sensor', '/api/replay', '/api/faculty/compare',
                             '/api/faculty/answer', '/api/faculty/sensitivity', '/api/packet-window',
                             '/api/autonomous-lab/start', '/api/autonomous-lab/release',
                             '/api/autonomous-lab/approve-isolation', '/api/autonomous-lab/operation',
                             '/api/autonomous-lab/settings', *AUTOMATIC_REPLAY_ROUTES):
            self.close_connection = True
            return self._error(HTTPStatus.NOT_FOUND, 'Not found.')
        try:
            body = self._body()
            if self.path == '/api/autonomous-lab/start':
                mode = body.get('mode', 'auto')
                if set(body) - {'demo', 'mode'} or type(body.get('demo', False)) is not bool or mode not in MODES:
                    raise ValueError('Choose a lab mode without selecting a device or scenario.')
                result = self.server.autonomous_lab.start(demo=body.get('demo', False), mode=mode)
            elif self.path == '/api/autonomous-lab/operation':
                if set(body) != {'operation'} or body['operation'] not in OPERATIONS:
                    raise ValueError('Choose a valid operating mode.')
                try:
                    result = self.server.autonomous_lab.set_operation(body['operation'])
                except ValueError as exc:
                    raise FrontendError(str(exc)) from exc
            elif self.path == '/api/autonomous-lab/settings':
                if set(body) != {'mode', 'critical'}:
                    raise ValueError('Choose response settings.')
                try:
                    result = self.server.autonomous_lab.configure(body['mode'], body['critical'])
                except ValueError as exc:
                    raise FrontendError(str(exc)) from exc
            elif self.path in ('/api/autonomous-lab/release', '/api/autonomous-lab/approve-isolation'):
                incident_id = body.get('id')
                if body and (set(body) != {'id'} or not isinstance(incident_id, str)
                             or not re.fullmatch(r'[a-f0-9]{32}', incident_id)):
                    raise ValueError('Choose a valid incident.')
                lab = self.server.autonomous_lab
                try:
                    action = lab.release if self.path.endswith('/release') else lab.approve_isolation
                    result = action(incident_id)
                except ValueError as exc:
                    raise FrontendError(str(exc)) from exc
            elif self.path in AUTOMATIC_REPLAY_ROUTES:
                method, fields = AUTOMATIC_REPLAY_ROUTES[self.path]
                if set(body) != set(fields):
                    raise ValueError('Invalid automatic replay request.')
                result = getattr(self.server.automatic_replay, method)(*(body[field] for field in fields))
            elif self.path == '/api/sensor':
                if set(body) != {'registered'} or type(body['registered']) is not bool:
                    raise ValueError('Invalid sensor request.')
                result = asdict(observe_reading(registered=body['registered']))
                result['timestamp'] = result['timestamp'].isoformat()
            elif self.path == '/api/replay':
                if (set(body) != {'model', 'index'} or not isinstance(body['model'], str)
                    or type(body['index']) is not int or body['index'] < 0):
                    raise ValueError('Invalid replay request.')
                view = self.server.service.predict_record(body['model'], body['index'])
                result = serialize_prediction(view)
            elif self.path == '/api/faculty/sensitivity':
                if (set(body) != {'index', 'group', 'target'} or type(body['index']) is not int
                        or body['index'] < 0 or not isinstance(body['group'], str)
                        or not isinstance(body['target'], str)):
                    raise ValueError('Invalid sensitivity request.')
                result = self.server.service.faculty_sensitivity(body['index'], body['group'], body['target'])
            elif self.path == '/api/packet-window':
                if (set(body) != {'index', 'scene'} or type(body['index']) is not int
                        or body['index'] < 0 or body['scene'] not in ('starts', 'peak')):
                    raise ValueError('Invalid packet window.')
                try:
                    result = packet_replay(self.server.service.root, body['scene']).window(body['index'])
                except IndexError as exc:
                    raise ValueError('Invalid packet window.') from exc
            else:
                if set(body) != {'index'} or type(body['index']) is not int or body['index'] < 0:
                    raise ValueError('Invalid record or window index.')
                index = body['index']
                api = self.server.service
                if self.path == '/api/faculty/compare':
                    fedavg = serialize_prediction(api.predict_record('fedavg', index, faculty=True))
                    fedmade = serialize_prediction(api.predict_record('fedmade', index, faculty=True))
                    if fedavg['inputs'] != fedmade['inputs']:
                        raise FrontendError('The selected models did not receive the same input.')
                    inputs = fedavg.pop('inputs')
                    del fedmade['inputs']
                    result = {'index': index, 'inputs': inputs, 'fedavg': fedavg, 'fedmade': fedmade}
                else:
                    result = api.faculty_answer(index)
            return self._json(HTTPStatus.OK, result)
        except UnavailableError as exc:
            return self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        except FrontendError as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except RuntimeError as exc:
            return self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        except ValueError:
            self.close_connection = True
            return self._error(HTTPStatus.BAD_REQUEST, 'Invalid request.')
        except Exception:
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, 'Dashboard request failed.')


def main():
    parser = argparse.ArgumentParser(description='Run the local dashboard on 127.0.0.1.')
    state_directory = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    parser.add_argument('--state-db', type=Path, default=state_directory / 'private-shield/dashboard.sqlite3',
                        help='Local SQLite file for incidents and settings')
    parser.add_argument('--port', type=int, default=8502, help='Local port (default: 8502)')
    parser.add_argument('--virtual-testbed', action='store_true', help='Listen for virtual sensor readings over local UDP')
    parser.add_argument('--sensor-port', type=int, default=DEFAULT_SENSOR_PORT, help='UDP port for the virtual testbed')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.sensor_port <= 65535:
        parser.error('Ports must be between 1 and 65535')
    listener = VirtualGateway(args.sensor_port) if args.virtual_testbed else nullcontext()
    try:
        store = IncidentStore(args.state_db)
        with listener as gateway, DashboardServer(args.port, gateway=gateway, store=store) as server:
            server.autonomous_lab.set_operation("monitoring")
            print(f'Dashboard: http://127.0.0.1:{server.server_address[1]}/', flush=True)
            if gateway is not None:
                print(f'Virtual gateway listening on UDP 127.0.0.1:{gateway.port}', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f'Could not start the local dashboard or virtual gateway: {exc}\n')


if __name__ == '__main__':
    main()
