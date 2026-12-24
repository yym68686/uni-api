"""Shared routing health. Only isolated loopback upstreams and fixture keys."""
import json
import time

from request_contract_fixture import completed, event, gateway
from verify_dispatch_timing import get_json

RESP = '/v1/responses'
CHAT = '/v1/chat/completions'
MESSAGES = '/v1/messages'
OTHER = {'Authorization': 'Bearer fixture-other'}
TARGET = {'X-Uni-API-Provider': 'first'}


def config(multi=False, only_first=False, retries=2):
    def apply(cfg):
        if multi:
            cfg['providers'][0]['api'] = ['fixture-upstream', 'fixture-two']
        if only_first:
            cfg['api_keys'][0]['model'] = ['first/*']
        cfg['api_keys'][0]['preferences']['AUTO_RETRY'] = retries
        cfg['api_keys'].append({'api': 'fixture-other', 'model': ['first/*', 'fallback/*'],
                               'preferences': {'SCHEDULING_ALGORITHM': 'fixed_priority'}})
    return apply


def error(status, code, message='failure'):
    return status, json.dumps({'error': {'code': code, 'type': code, 'message': message}}).encode(), 'application/json'


def tag(hit):
    if hit['role'] == 'fallback':
        return 'B'
    return '2' if any(v.endswith('fixture-two') for v in hit['headers'].values()) else '1'


def check(expected, endpoint=RESP, *, headers=None, model='ok', stream=False, failure=False):
    extra = {'stream': stream}
    if endpoint == MESSAGES:
        extra.update(messages=[{'role': 'user', 'content': 'fixture'}], max_tokens=20)
    reply = call(model, endpoint, extra=extra, extra_headers=headers)
    actual = ''.join(map(tag, reply['hits']))
    assert actual == expected and (reply['status'] >= 400 if failure else reply['status'] == 200), (
        reply['variant'], endpoint, model, actual, expected, reply['status'])
    return reply['request_id']


def first(reply):
    return lambda hit: reply if tag(hit) == '1' else None


def traces(stage):
    return [f['trace_detail'] for f in peer.facts if f.get('stage') == stage]


prefs = {'cooldown_period': 30, 'api_key_schedule_algorithm': 'fixed_priority'}
with gateway('request-local', configure=config(), provider_preferences=prefs) as (call, peer):
    for status, code in [(422, 'invalid_request_error'), (403, 'content_policy_violation'),
                         (404, 'previous_response_not_found'), (422, 'context_length_exceeded')]:
        peer.respond = lambda _: error(status, code)
        check('1B1', MESSAGES, failure=True)
        peer.respond = None
        check('1', MESSAGES, headers=OTHER)
        check('1', headers=OTHER)
    peer.respond = first((200, event('response.failed', response={'status': 'failed', 'error': {
        'code': 'content_policy_violation', 'message': 'blocked', 'status_code': 403}}), 'text/event-stream'))
    check('1B', stream=True)
    peer.respond = None
    check('1', headers=OTHER)
assert not traces('cooldown_started')

with gateway('endpoint-only', configure=config(), provider_preferences=prefs) as (call, peer):
    peer.respond = first(error(403, 'permission_error',
                               'This group does not allow /v1/messages dispatch. (request id: fixture)'))
    trigger = check('1B', MESSAGES)
    peer.respond = None
    check('B', MESSAGES, headers=OTHER)
    check('1', headers=OTHER)
    check('1', MESSAGES, model='rules')
started, = traces('cooldown_started')
hit, = traces('cooldown_hit')
assert started['cooldown_scope'] == 'endpoint' and started['cooldown_id'] == hit['cooldown_id']
assert started['cooldown_ms'] > 0 and started['failure_class'] == 'endpoint_unavailable'
assert 'fixture' not in json.dumps(started)
assert any(f.get('stage') == 'cooldown_started' and f.get('request_id') == trigger
           and f.get('attempt_id') for f in peer.facts)

for endpoint in (RESP, CHAT):
    with gateway('key-' + endpoint.split('/')[-1], configure=config(multi=True),
                 provider_preferences=prefs) as (call, peer):
        peer.respond = first(error(429, 'rate_limit_exceeded'))
        check('12', endpoint)
        peer.respond = None
        check('2', headers=OTHER)
        check('1', headers=OTHER, model='rules')
    assert {t['cooldown_scope'] for t in traces('cooldown_started')} == {'key_model'}

with gateway('all-keys', configure=config(multi=True), provider_preferences=prefs) as (call, peer):
    peer.respond = lambda hit: error(429, 'rate_limit_exceeded') if tag(hit) != 'B' else None
    check('12B')
    peer.respond = None
    check('B', headers=OTHER)
    check('1', headers=OTHER, model='rules')
    rows = get_json(peer.port, '/v1/channel-metrics?endpoint=/v1/responses&model=ok&stream=false')['data']
    assert next(r for r in rows if r['provider'] == 'first')['reason'] == 'keys_cooldown'

with gateway('auth-no-ttl', configure=config(multi=True), provider_preferences=prefs) as (call, peer):
    peer.respond = first(error(401, 'invalid_api_key'))
    check('12')
    peer.respond = first(error(403, 'INSUFFICIENT_BALANCE'))
    check('12')
    peer.respond = None
    check('2', headers=OTHER, model='rules')
assert {t['cooldown_scope'] for t in traces('cooldown_started')} == {'key'}

with gateway('key-budget', configure=config(multi=True, retries=0), provider_preferences=prefs) as (call, peer):
    peer.respond = first(error(429, 'rate_limit_exceeded'))
    check('1', failure=True)

with gateway('probe', configure=config(multi=True), provider_preferences=prefs) as (call, peer):
    for status, code in [(429, 'rate_limit_exceeded')] + [(404, 'model_not_found')] * 3:
        peer.respond = first(error(status, code))
        check('1', headers=TARGET, failure=True)
    peer.respond = None
    check('1', headers=OTHER)
assert not traces('cooldown_started')

with gateway('service', configure=config(multi=True),
             provider_preferences=dict(prefs, api_key_cooldown_period=60)) as (call, peer):
    peer.respond = first(error(503, 'server_error'))
    check('1B')
    peer.respond = None
    check('B', headers=OTHER)
    check('1', headers=OTHER, model='rules')
assert {t['cooldown_scope'] for t in traces('cooldown_started')} == {'provider_model'}

# Three attempts in one request count once. Three distinct gateway requests
# sharing the same external request ID count three times.
for cd, threshold in [(30, 3), (0, 3), (30, 0)]:
    with gateway(f'votes-{cd}-{threshold}', configure=config(only_first=True),
                 provider_preferences=dict(prefs, cooldown_period=cd),
                 runtime_env={'PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD': str(threshold)}) as (call, peer):
        peer.respond = first(error(404, 'model_not_found'))
        for i in range(3):
            # At threshold the first failure blocks new dispatches immediately.
            expected = '1' if i == 2 and cd and threshold else '111'
            check(expected, headers={'X-Request-ID': 'reused'}, failure=True)
        peer.respond = None
        check('B' if cd and threshold else '1', headers=OTHER)
    assert len(traces('cooldown_started')) == (1 if cd and threshold else 0)
    if cd and threshold:
        assert traces('cooldown_started')[0]['distinct_failed_requests'] == 3

with gateway('deadline', configure=config(), provider_preferences=dict(prefs, cooldown_period=.12),
             runtime_env={'PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD': '1',
                          'PROVIDER_MODEL_CIRCUIT_OPEN_SECONDS': '8'}) as (call, peer):
    peer.respond = first(error(404, 'model_not_found'))
    check('1B')
    time.sleep(.25)
    peer.respond = None
    check('B', headers=OTHER)
assert traces('cooldown_hit')[-1]['cooldown_scope'] == 'model_circuit'

for mode in ('native', 'mixed', 'chat'):
    options = prefs if mode == 'chat' else dict(prefs, upstream_stream_mode='stream_only')
    with gateway('local-' + mode, configure=config(), mixed=mode == 'mixed', provider_preferences=options,
                 runtime_env={'RUST_GENERIC_UPSTREAM_RESPONSE_MAX_BYTES': '4096'}) as (call, peer):
        if mode == 'chat':
            peer.respond = first((200, json.dumps({'body': 'x' * 12000}).encode(), 'application/json'))
            check('1B', CHAT)
        else:
            stream = event('response.in_progress', response={'padding': 'x' * 12000})
            stream += event('response.completed', response=completed('first'))
            peer.respond = first((200, stream, 'text/event-stream'))
            check('1B')
        peer.respond = None
        check('1', headers=OTHER)
    reason = 'upstream_body_buffer_limit' if mode == 'chat' else 'responses_collection_byte_limit'
    assert any(f.get('kind') == 'attempt' and f.get('failure_reason') == reason for f in peer.facts), mode
    assert not traces('cooldown_started')

print('PASS request/endpoint/model/key health, probes, attempts, circuit votes/deadlines and local limits')
