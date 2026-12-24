"""Loopback HTTP regressions for budgeted upstream payload-size failover."""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from verify_dispatch_timing import free_port


HTML_413 = b'<head><title>413 Request Entity Too Large</title></head>'
RESPONSES = {'id': 'resp_fixture', 'object': 'response', 'status': 'completed',
             'model': 'm', 'output': [{'type': 'message', 'role': 'assistant',
                                      'content': [{'type': 'output_text', 'text': 'OK'}]}]}
CHAT = {'id': 'chat_fixture', 'object': 'chat.completion', 'model': 'm',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'},
                     'finish_reason': 'stop'}]}


def frame(kind, **fields):
    return f'event: {kind}\ndata: {json.dumps(dict(type=kind, **fields))}\n\n'.encode()


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        name = self.path.split('/')[1]
        request = self.rfile.read(int(self.headers['Content-Length']))
        shared = self.server
        shared.hits.append((name, request))
        mode = shared.mode
        status, mime, data = 413, 'text/html', HTML_413
        if mode == 'hedge' and name in ('first', 'unknown'):
            if name == 'first':
                assert shared.hedged.wait(4), 'ordinary hedge never started'
                time.sleep(0.06)
            elif name == 'unknown':
                shared.hedged.set()
                time.sleep(0.14)
                shared.hedge_done.set()
        elif mode == 'heartbeat' and name == 'first':
            time.sleep(0.15)
        elif (mode == 'model_limit' and name == 'first') or (mode == 'late_limit' and name == 'known'):
            mime = 'application/json'
            data = b'{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}'
        elif mode == 'remapped' and name == 'first':
            status, mime = 502, 'application/json'
            data = b'{"error":{"code":"string_above_max_length"}}'
        elif mode == 'semantic' and name == 'first':
            status, mime = 200, 'text/event-stream'
            data = frame('error', error={'message': 'payload too large', 'status_code': 413})
        elif mode == 'mixed' and name == 'known':
            status, mime, data = 503, 'application/json', b'{"error":{"message":"offline"}}'
        elif mode == 'bad_request' and name == 'known':
            status, mime, data = 400, 'application/json', b'{"error":{"message":"invalid input"}}'
        elif name != 'first' and mode != 'all_413' and not (mode == 'two_413' and name == 'known'):
            if mode == 'hedge':
                assert shared.hedge_done.is_set(), 'large request was sent alongside a pending hedge'
            if mode == 'slow' and name == 'known':
                time.sleep(0.45)  # Cross the hedge trigger while a 413 fallback is active.
            status, mime = 200, 'application/json'
            value = RESPONSES if self.path.endswith('/responses') else CHAT
            data = json.dumps(value).encode()
            if json.loads(request)['stream']:
                mime = 'text/event-stream'
                if value is RESPONSES:
                    data = frame('response.output_text.delta', delta='OK') + frame(
                        'response.completed', response=RESPONSES)
                else:
                    data = b'data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


def verify(binary, native, stream, hedging, heartbeat=False):
    upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    worker = threading.Thread(target=upstream.serve_forever, daemon=True)
    worker.start()
    providers = ('first', 'unknown', 'tiny', 'known', 'tail')
    path = '/v1/responses' if native else '/v1/chat/completions'
    with tempfile.TemporaryDirectory(prefix='uni-upstream413-') as directory:
        root, port = Path(directory), free_port()
        config = {'providers': [], 'api_keys': [], 'preferences': {
            'hedging': {'enabled': hedging, 'max_inflight_attempts': 2},
            'cooldown_period': 120, 'keepalive_interval': {'default': 0.03 if heartbeat else 0},
        }}
        for name in providers:
            limits = {'tiny': 128, 'known': '4KiB'}
            config['providers'].append(dict(provider=name, engine='gpt', api='fixture-key',
                base_url=f'http://127.0.0.1:{upstream.server_port}/{name}{path}', model=['m'],
                preferences={'timeout_policy': {'default': {'first_byte': 0.23, 'total': 5}},
                             **({'max_request_body_bytes': limits[name]} if name in limits else {})}))
        for key, order, retry in (
            ('full', providers, True), ('disabled', providers, False),
            ('one', providers, 1), ('two', providers, 2),
            ('unknown-limit-key', ('first', 'unknown', 'tail'), True),
            ('tiny-limit-key', ('first', 'tiny'), True), ('single', ('first',), True),
            ('admin', providers, True),
        ):
            config['api_keys'].append(dict(api=key, model=[f'{name}/*' for name in order],
                role='admin' if key == 'admin' else 'user',
                preferences={'AUTO_RETRY': retry, 'SCHEDULING_ALGORITHM': 'fixed_priority'}))
        (root/'config').write_text(json.dumps(config))
        env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR', 'LANG')}
        env.update(PORT=str(port), DISABLE_DATABASE='true', UNI_API_CONFIG_PATH=str(root/'config'),
                   RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root/'snapshot'),
                   UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root/'ledger'),
                   RUST_REQUEST_SPOOL_DIRECTORY=str(root/'spool'), REQUEST_MAX_BODY_BYTES='8192',
                   RUST_REQUEST_SPOOL_DISK_RESERVE_BPS='0', RUST_REQUEST_SPOOL_INODE_RESERVE_BPS='0',
                   NO_PROXY='127.0.0.1,localhost')

        def call(payload=None, key='full', target=False):
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=8)
            try:
                headers = {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
                if target:
                    headers['X-Uni-API-Provider'] = 'first'
                    if not native:
                        headers['X-Uni-API-Fingerprint-Protocol'] = 'chat'
                connection.request('POST' if payload else 'GET', path if payload else '/healthz',
                                   json.dumps(payload) if payload else None, headers)
                result = connection.getresponse()
                return result.status, result.read()
            finally:
                connection.close()

        def check(mode, names, expected, key='full', target=False, size=800):
            upstream.mode, upstream.hits = mode, []
            upstream.hedged = threading.Event()
            upstream.hedge_done = threading.Event()
            body = {'model': 'm', 'stream': stream,
                    ('input' if native else 'messages'): [{'role': 'user', 'content': 'x'*size}]}
            log_start = (root/'log').stat().st_size
            status, data = call(body, key, target)
            context = (native, stream, hedging, heartbeat, mode, key)
            assert status == expected, (context, status, data[:250])
            hits = [name for name, _ in upstream.hits]
            assert hits == list(names), (context, hits, names)
            if len(names) > 1:
                assert all(wire == upstream.hits[0][1] for _, wire in upstream.hits), context
            if mode in ('two_413', 'mixed'):
                lines = (root/'log').read_bytes()[log_start:].splitlines()
                events = [json.loads(line) for line in lines if b'"event":"upstream_413_failover"' in line]
                expected_fallbacks = names[1:] if mode == 'two_413' else names[1:2]
                assert [e['provider'] for e in events] == list(expected_fallbacks), context
                for n, event in enumerate(events, 1):
                    assert event['original_attempt_id'] == f"{event['request_id']}-r{n}", context
                    assert event['attempt_id'] == f"{event['request_id']}-r{n+1}", context
            if status == 200:
                assert (b'"status_code":413' if heartbeat else b'OK') in data, (context, data[:250])

        with (root/'log').open('w+') as log:
            gateway = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
            try:
                for _ in range(100):
                    try:
                        if call()[0] == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(0.05)
                else:
                    raise AssertionError('gateway did not start')
                if heartbeat:
                    check('heartbeat', ('first',), 200)
                    return
                check('ok', ('first', 'known'), 200)
                check('ok', ('first', 'known'), 200)  # no cooldown on the first channel
                check('ok', ('first', 'unknown'), 200, key='unknown-limit-key')
                check('two_413', ('first', 'known', 'unknown'), 200)
                check('two_413', ('first', 'known'), 413, key='one')
                check('all_413', ('first', 'known', 'unknown'), 413, key='two')
                check('all_413', ('first', 'known', 'unknown', 'tail'), 413)
                check('late_limit', ('first', 'known'), 413)
                check('bad_request', ('first', 'known'), 400)
                check('ok', ('first',), 413, key='disabled')
                check('ok', ('first',), 413, key='tiny-limit-key')
                check('ok', ('first',), 413, key='single')
                check('ok', ('first',), 413, key='admin', target=True)
                check('model_limit', ('first',), 413)
                check('remapped', ('first',), 413)
                check('ok', (), 413, size=9000)
                if native and stream:
                    check('semantic', ('first',), 413)
                if hedging:
                    check('hedge', ('first', 'unknown', 'known'), 200)
                    check('slow', ('first', 'known'), 200)
                check('mixed', ('first', 'known', 'unknown'), 200)
            except Exception:
                log.seek(0)
                print(log.read()[-9000:], file=sys.stderr)
                raise
            finally:
                gateway.terminate()
                gateway.wait(timeout=10)
                upstream.shutdown()
                upstream.server_close()
    worker.join(timeout=2)


if __name__ == '__main__':
    binary = Path(sys.argv[1]).resolve()
    for native, stream, hedging in (
        (True, True, False), (True, True, True), (True, False, False),
        (False, False, False), (False, False, True), (False, True, False),
    ):
        verify(binary, native, stream, hedging)
    verify(binary, False, True, False, heartbeat=True)
    print('upstream HTTP 413 failover verified')
