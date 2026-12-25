"""Claude tool history and streaming round trip, using only loopback servers."""
import http.client
import json

from request_contract_fixture import event, gateway


def configure(config):
    for provider in config['providers']:
        provider['base_url'] = provider['base_url'].replace('/v1/responses', '/v1/messages')


def reply(hit):
    if not hit['body'].get('stream'):
        body = {'type': 'message', 'role': 'assistant', 'id': 'msg_example', 'model': 'ok',
                'content': [{'type': 'text', 'text': 'OK'}], 'stop_reason': 'end_turn'}
        return 200, json.dumps(body).encode(), 'application/json'
    chunks = [
        event('message_start', message={'id': 'msg_test', 'role': 'assistant', 'content': []}),
        event('content_block_start', index=0, content_block={'type': 'text', 'text': 'Checking'}),
        event('content_block_stop', index=0),
        event('content_block_start', index=1, content_block={
            'type': 'tool_use', 'id': 'toolu_new', 'name': 'lookup', 'input': {}}),
        event('content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': '{"q":'}),
        event('content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': '"next"}'}),
        event('content_block_stop', index=1),
        event('message_delta', delta={'stop_reason': 'tool_use'}, usage={'output_tokens': 5}),
        event('message_stop'),
    ]
    return 200, b''.join(chunks), 'text/event-stream'


def history():
    result = [{'role': 'user', 'content': 'offline fixture'}]
    for i in range(23):
        stem = f'{i:016x}'
        original, generated = f'toolu_{i}', f'call_{stem}_1'
        result.extend([
            {'type': 'function_call', 'id': f'fc_{stem}_0', 'status': 'completed',
             'name': 'lookup', 'call_id': original, 'arguments': ''},
            {'type': 'function_call', 'id': f'fc_{stem}_1', 'status': 'completed',
             'name': '', 'call_id': generated, 'arguments': json.dumps({'q': str(i)})},
            {'type': 'function_call_output', 'call_id': original,
             'output': 'failed to parse function arguments: EOF while parsing a value at line 1 column 0'},
            {'type': 'function_call_output', 'call_id': generated, 'output': 'unsupported call: '},
        ])
    return result


def check_history(body, items):
    messages = body['messages']
    assert len(messages) == 47
    for i in range(23):
        call = messages[1 + i * 2]['content'][0]
        result = messages[2 + i * 2]['content'][0]
        assert call == {'type': 'tool_use', 'name': 'lookup', 'id': f'toolu_{i}', 'input': {'q': str(i)}}
        assert result['is_error'] is True and result['tool_use_id'] == call['id']
        assert json.loads(result['content']) == {
            'status': 'failed', 'original_results': [
                {k: items[j][k] for k in ('call_id', 'output')} for j in (3 + 4*i, 4 + 4*i)]}


def main():
    extra = {'input': history(), 'tools': [{'type': 'function', 'name': 'lookup',
             'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}]}
    with gateway('claude-tools', engine='claude', configure=configure) as (call, peer):
        peer.respond = reply
        nonstream = call('ok', extra={**extra, 'stream': False})
        assert nonstream['status'] == 200 and len(nonstream['hits']) == 1
        check_history(nonstream['hits'][0]['body'], extra['input'])
        conn = http.client.HTTPConnection('127.0.0.1', peer.port, timeout=8)
        try:
            conn.request('POST', '/v1/responses', json.dumps({'model': 'ok', 'stream': True, **extra}),
                         {'Authorization': 'Bearer fixture-key', 'Content-Type': 'application/json'})
            response = conn.getresponse()
            assert response.status == 200
            events = [json.loads(line[5:]) for line in response.read().splitlines()
                      if line.startswith(b'data:') and line[5:].strip() != b'[DONE]']
        finally:
            conn.close()
        assert len(peer.hits) == 2
        check_history(peer.hits[-1]['body'], extra['input'])
        assert events[-1]['type'] == 'response.completed'
        calls = [item for item in events[-1]['response']['output'] if item['type'] == 'function_call']
        assert len(calls) == 1 and calls[0]['name'] == 'lookup' and calls[0]['call_id'] == 'toolu_new'
        assert json.loads(calls[0]['arguments']) == {'q': 'next'}
        done = [e['item'] for e in events if e['type'] == 'response.output_item.done'
                and e['item']['type'] == 'function_call']
        assert done == calls
    with gateway('native-tools') as (call, _):
        native = call('ok', extra=extra)
        assert native['status'] == 200 and native['hits'][0]['body']['input'] == extra['input']
    print('PASS Claude split calls, error preservation, streamed tool arguments and native isolation')


if __name__ == '__main__':
    main()
