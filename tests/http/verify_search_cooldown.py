"""A relay without alpha search can still serve conversations on the same model."""
from request_contract_fixture import gateway
from verify_dispatch_timing import get_json

SEARCH = '/v1/alpha/search'
RESPONSES = '/v1/responses'
CHAT = '/v1/chat/completions'

with gateway('search-cooldown', engine='codex', provider_preferences={'cooldown_period': 30}) as (call, peer):
    def check(model, endpoint, *expected):
        result = call(model, endpoint, extra={'stream': False})
        assert result['status'] == 200, result
        actual = tuple(hit['role'] for hit in result['hits'])
        assert actual == expected, (model, endpoint, actual, expected)
        return result['request_id']

    peer.search_error = {'error': {'type': 'new_api_error', 'code': 'invalid_request', 'param': '',
        'message': 'channel does not support /v1/alpha/search (request id: fixture-123)'}}
    check('ok', SEARCH, 'first', 'fallback')
    for endpoint in [SEARCH, RESPONSES, CHAT, 'all']:
        rows = get_json(peer.port, f'/v1/channel-metrics?endpoint={endpoint}&model=ok&stream=false')['data']
        first = next(row for row in rows if row['provider'] == 'first')
        assert first['eligible'] == (endpoint != SEARCH), first
        assert first['reason'] == ('endpoint_cooldown' if endpoint == SEARCH else 'eligible'), first
    check('ok', RESPONSES, 'first')
    check('ok', CHAT, 'first')
    skipped = check('ok', SEARCH, 'fallback')

    # Another model still tries the first channel. A generic 500 cools all endpoints.
    peer.search_error['error']['message'] = 'upstream temporarily unavailable'
    check('rules', SEARCH, 'first', 'fallback')
    check('rules', RESPONSES, 'fallback')
    check('rules', CHAT, 'fallback')

assert any(f.get('request_id') == skipped and f.get('trace_detail', {}).get('skip_reason') == 'provider_endpoint_cooldown'
           for f in peer.facts), 'missing endpoint cooldown skip reason'
print('PASS alpha search cooldown isolation, fallback, routing facts and shared failures')
