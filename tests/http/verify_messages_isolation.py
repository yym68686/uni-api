"""Cross-endpoint admission and local Responses limits, with synthetic loopback peers."""
import json
from request_contract_fixture import Peer, completed, event, gateway
from verify_dispatch_timing import get_json

MESSAGES, RESPONSES = '/v1/messages', '/v1/responses'
original = Peer.do_POST


def serve(self):
    messages = self.path.endswith(MESSAGES)
    first = self.path.startswith('/first/')
    if not messages and not (first and getattr(self.server, 'overflow', False)):
        return original(self)
    body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
    self.server.hits.append({'role': self.path.split('/')[1], 'case': body['model']})
    status, mime = 200, 'application/json'
    if messages and first:
        status = 403
        raw = json.dumps({'type': 'error', 'error': {'type': 'permission_error',
                          'message': self.server.denial}}).encode()
    elif messages:
        raw = json.dumps({'id': 'msg_ok', 'type': 'message', 'role': 'assistant',
                          'model': body['model'], 'content': [{'type': 'text', 'text': 'OK'}],
                          'stop_reason': 'end_turn', 'usage': {'input_tokens': 1, 'output_tokens': 1}}).encode()
    else:
        progress = event('response.in_progress', response={'padding': 'x' * 262144}) * 65 if (
            self.server.overflow == 'byte') else event('response.in_progress', response={}) * 4100
        self.server.overflow = False
        response = {'id': 'resp_first', 'status': 'in_progress', 'output': []}
        mime = 'text/event-stream'
        raw = (event('response.created', response=response)
               + progress
               + event('response.completed', response=completed('first')))
    self.send_response(status)
    self.send_header('Content-Type', mime)
    self.send_header('Content-Length', str(len(raw)))
    self.end_headers()
    try:
        self.wfile.write(raw)
    except (BrokenPipeError, ConnectionResetError):
        pass  # The gateway may abandon the oversized prefix before the final event.


Peer.do_POST = serve


def check(endpoint, *expected):
    extra = {'messages': [{'role': 'user', 'content': 'fixture'}], 'stream': False,
             'max_tokens': 8} if endpoint == MESSAGES else {}
    result = call('ok', endpoint, extra=extra)
    assert result['status'] == 200, result['status']
    actual = tuple(hit['role'] for hit in result['hits'])
    assert actual == expected, (endpoint, actual, expected)
    if endpoint == RESPONSES:
        assert result['wire_completed']
    return result['request_id']


with gateway('messages-isolated', provider_preferences={'cooldown_period': 30}) as (call, peer):
    peer.denial = 'This group does not allow /v1/messages dispatch'
    check(MESSAGES, 'first', 'fallback')
    check(RESPONSES, 'first')
    skipped = check(MESSAGES, 'fallback')
    for endpoint in (MESSAGES, RESPONSES, 'all'):
        rows = get_json(peer.port, f'/v1/channel-metrics?endpoint={endpoint}&model=ok&stream=false')['data']
        first = next(row for row in rows if row['provider'] == 'first')
        assert first['reason'] == ('endpoint_cooldown' if endpoint == MESSAGES else 'eligible'), first
assert any(f.get('request_id') == skipped and f.get('trace_detail', {}).get('skip_reason') ==
           'provider_endpoint_cooldown' for f in peer.facts)

with gateway('messages-auth', provider_preferences={'cooldown_period': 30}) as (call, peer):
    peer.denial = 'Insufficient account balance'
    check(MESSAGES, 'first', 'fallback')
    check(RESPONSES, 'fallback')

with gateway('messages-import', provider_preferences={'cooldown_period': 30},
             first_exclude_endpoints=[MESSAGES]) as (call, peer):
    check(MESSAGES, 'fallback')
    check(RESPONSES, 'first')

for mixed in (False, True):
    with gateway(f'local-buffer-{mixed}', mixed=mixed,
                 provider_preferences={'cooldown_period': 30}) as (call, peer):
        failures = {}
        for limit in ('item', 'byte'):
            peer.overflow = limit
            failures[limit] = check(RESPONSES, 'first', 'fallback')
            check(RESPONSES, 'first')
    for limit, failed in failures.items():
        assert any(f.get('kind') == 'attempt' and f.get('request_id') == failed
                   and f.get('failure_reason') == f'responses_precommit_{limit}_limit'
                   for f in peer.facts), (mixed, limit)
print('PASS Messages permission isolation, import exclusions and request-local Responses limits')
