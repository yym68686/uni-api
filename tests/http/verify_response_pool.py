"""Exercise Responses prefix storage with isolated upstreams and a bounded local disk."""
import concurrent.futures
import http.client
import socket
import hashlib
import json
import time
from request_contract_fixture import Peer, completed, event, gateway
from verify_dispatch_timing import get_json

original = Peer.do_POST
fallback = (event('response.created', response={'id': 'resp_fallback', 'status': 'in_progress', 'output': []})
            + event('response.output_text.delta', item_id='msg_fallback', output_index=0, content_index=0, delta='OK')
            + event('response.completed', response=completed('fallback')))
large = event('response.in_progress', response={'padding': 'x' * 32000}) * 39
tiny = event('response.in_progress', response={}) * 180
opening = event('response.created', response={'id': 'resp_first', 'status': 'in_progress', 'output': []})
success = event('response.output_text.delta', delta='wave') + event('response.completed', response=completed('first'))
failure = event('response.failed', response={'status': 'failed', 'error': {'message': 'fixture rejected'}})


def serve(self):
    if not self.path.endswith('/v1/responses'):
        return original(self)
    role = self.path.split('/')[1]
    scenario = getattr(self.server, 'scenario', 'small')
    if role != 'first' and scenario != 'exhausted':
        return original(self)
    body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
    self.server.hits.append({'role': role, 'case': body['model']})
    progress = tiny if scenario == 'small' else large
    if scenario == 'chat':
        progress = event('response.reasoning_summary_text.delta', delta='b' * 32000) * 39
    elif scenario == 'slow':
        progress = progress * 10
    payload = opening + progress + (failure if scenario == 'retry' else success)
    self.send_response(200)
    self.send_header('Content-Type', 'text/event-stream')
    self.send_header('Content-Length', str(len(payload)))
    self.end_headers()
    try:
        self.wfile.write(payload[:333])
        self.wfile.flush()
        self.wfile.write(payload[333:])
    except (BrokenPipeError, ConnectionResetError):
        pass


Peer.do_POST = serve


def stats(peer):
    return get_json(peer.port, '/v1/observability/runtime')['response_buffers']


def released(peer):
    for _ in range(100):
        data = stats(peer)
        if not any(data[k] for k in ('spool_bytes', 'memory_bytes', 'open_files', 'write_queue_bytes')):
            assert not list((peer.root / 'responses').glob('*'))
            return data
        time.sleep(.02)
    raise AssertionError(data)


def roles(result):
    return [hit['role'] for hit in result['hits']]


for mixed in (False, True):
    with gateway(f'prefix-{mixed}', mixed=mixed) as (call, peer):
        small = call('ok')
        assert roles(small) == ['first'] and small['wire_completed']
        assert released(peer)['spills'] == 0
        peer.scenario = 'spill'
        result = call('ok')
        assert result['wire_sha256'] == hashlib.sha256(opening + large + success).hexdigest(), result
        data = released(peer)
        assert data['spills'] == 1 and data['read_bytes'] == data['written_bytes'] > 0, data
        peer.scenario = 'retry'
        result = call('ok')
        assert roles(result) == ['first', 'fallback'] and result['wire_completed'], result
        assert result['wire_sha256'] == hashlib.sha256(fallback).hexdigest(), result
        assert released(peer)['spills'] == 2
    with gateway(f'capacity-{mixed}', mixed=mixed, provider_preferences={'cooldown_period': 30},
                 runtime_env={'RUST_RESPONSE_SPOOL_BYTES': '65536'}) as (call, peer):
        peer.scenario = 'spill'
        result = call('ok')
        assert roles(result) == ['first', 'fallback'] and result['wire_completed'], result
        peer.scenario = 'small'
        assert roles(call('ok')) == ['first']
        peer.scenario = 'exhausted'
        result = call('ok')
        assert len(roles(result)) == 2 and not result['wire_completed'], result
        assert released(peer)['resource_denied'] == 3
    with gateway(f'no-retries-{mixed}', mixed=mixed,
                 runtime_env={'RUST_RETRY_BUDGET_PER_SECOND': '0'}) as (call, peer):
        peer.scenario = 'retry'
        result = call('ok')
        assert roles(result) == ['first'] and not result['wire_completed'], result
        assert released(peer)['retry_denied'] >= 1

with gateway('parallel-prefix', runtime_env={'RUST_RESPONSE_POOL_BYTES': '1048576',
                                             'RUST_RESPONSE_SPILL_BYTES': '65536'}) as (call, peer):
    peer.scenario = 'spill'
    expected = hashlib.sha256(opening + large + success).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as workers:
        results = list(workers.map(call, ['ok'] * 48))
    assert all(result['wire_sha256'] == expected for result in results)
    data = released(peer)
    assert data['peak_memory_bytes'] <= 1048576 and data['spills'] == 48, data
    assert data['written_bytes'] == data['read_bytes'] and not data['resource_denied'], data
    print('PASS 48 responses, 16 concurrent clients, peak prefix memory', data['peak_memory_bytes'],
          'peak disk', data['peak_spool_bytes'])
print('PASS private prefixes, spill, cleanup, limited retry and fallback')

for mixed in (False, True):
    with gateway(f'slow-client-{mixed}', mixed=mixed, runtime_env={'RUST_DOWNSTREAM_WRITE_TIMEOUT_SECONDS': '0.2'}) as (_, peer):
        peer.scenario = 'slow'
        conn = http.client.HTTPConnection('127.0.0.1', peer.port, timeout=10)
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        conn.request('POST', '/v1/responses', json.dumps({'model': 'ok', 'input': 'slow', 'stream': True}),
                     {'Authorization': 'Bearer fixture-key', 'Content-Type': 'application/json'})
        response = conn.getresponse()
        assert response.status == 200
        try:
            for _ in range(200):
                if stats(peer)['slow_clients']:
                    break
                time.sleep(.05)
            data = released(peer)
            assert data['slow_clients'] == 1 and data['spills'] == 1, data
            assert len(peer.hits) == 1
        finally:
            response.close()
            conn.close()
        print('PASS slow reader releases unlinked file without replay')

with gateway('chat-prefix') as (call, peer):
    peer.scenario = 'chat'
    result = call('ok', '/v1/chat/completions')
    data = released(peer)
    assert roles(result) == ['first'] and result['status'] == 200, result
    assert data['spills'] == 1 and data['read_bytes'] == data['written_bytes'] > 0, data
    print('PASS Responses-to-Chat reasoning prefix')
