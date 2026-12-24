"""Synthetic Gemini tool identity/parallel-history contracts; loopback only."""
import base64
import copy
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from verify_dispatch_timing import free_port

SIG = 'fixture-real-opaque-signature'
ENDPOINTS = ['/v1/chat/completions', '/v1/responses']
SCREENSHOT = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jF9sAAAAASUVORK5CYII='


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.hits.append(body)
        if self.server.mode == 'error':
            value = {'error': {'message': 'fixture rejection', 'type': 'invalid_request_error',
                               'code': 'specific_fixture_code', 'param': 'contents[1]'}}
            status = 400
        elif self.server.mode in {'calls', 'progress'}:
            value = {'candidates': [{'content': {'parts': [
                {'functionCall': {'id': f'native-{i}', 'name': 'read', 'args': {'path': f'{i}.md'}},
                 **({'thoughtSignature': SIG + str(i)} if i != 1 else {})}
                for i in range(3)]}, 'finishReason': 'STOP'}]}
            if self.server.mode == 'progress':
                parts = value['candidates'][0]['content']['parts']
                parts.insert(0, {'text': '先检查。'})
                parts.insert(2, {'text': 'Checking the next file.'})
                parts.append({'text': '\n\n'})
            status = 200
        else:
            value = {'candidates': [{'content': {'parts': [{'text': 'fixture complete'}]}, 'finishReason': 'STOP'}]}
            status = 200
        streaming = ':streamGenerateContent' in self.path and status == 200
        values = [value]
        if streaming and self.server.mode == 'calls':
            # A native-ID call can receive its signature in a later frame.
            parts = value['candidates'][0]['content']['parts']
            first = copy.deepcopy(parts[0]); first.pop('thoughtSignature')
            first['functionCall']['args'] = {}
            values = [{'candidates': [{'content': {'parts': [first]}}]}, value]
        if streaming and self.server.mode == 'progress':
            parts = value['candidates'][0]['content']['parts']
            first_call = copy.deepcopy(parts[1]); first_call.pop('thoughtSignature')
            first_call['functionCall']['args'] = {}
            values = [{'candidates': [{'content': {'parts': [parts[0], first_call]}}]},
                      {'candidates': [{'content': {'parts': [parts[2]]}}]},
                      {'candidates': [{'content': {'parts': [parts[1]] + parts[3:]}, 'finishReason': 'STOP'}]}]
        if streaming and self.server.mode == 'postcommit':
            values = [{'candidates': [{'content': {'parts': [{'text': 'partial text'}]}}]},
                      {'error': {'message': 'fixture rejection', 'type': 'invalid_request_error',
                                 'code': 'specific_fixture_code', 'param': 'contents[1]'}}]
        raw = (''.join('data: ' + json.dumps(v) + '\n\n' for v in values)
               if streaming else json.dumps(value)).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'text/event-stream' if streaming else 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        # Exercise byte fragmentation as well as logical SSE frame boundaries.
        for pos in range(0, len(raw), 17): self.wfile.write(raw[pos:pos+17])


def calls_from(raw, endpoint, stream):
    if not stream:
        value = json.loads(raw)
        if endpoint.endswith('responses'):
            return [v for v in value['output'] if v['type'] == 'function_call']
        return value['choices'][0]['message']['tool_calls']
    events = [json.loads(line[6:]) for line in raw.decode().splitlines()
              if line.startswith('data: ') and line != 'data: [DONE]']
    if endpoint.endswith('responses'):
        final = next(v['response'] for v in events if v.get('type') == 'response.completed')
        return [v for v in final['output'] if v['type'] == 'function_call']
    out = {}
    for event in events:
        for choice in event.get('choices', []):
            for call in choice.get('delta', {}).get('tool_calls', []):
                target = out.setdefault(call['index'], {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if call.get('id'):
                    assert not target['id'], 'tool ID must be emitted exactly once'
                    target['id'] = call['id']
                for field in ['name', 'arguments']:
                    target['function'][field] += call.get('function', {}).get(field, '')
    return list(out.values())


def history(endpoint, calls, reverse=True):
    start = {'role': 'user', 'content': 'read fixtures'}
    if endpoint.endswith('responses'):
        results = [{'type': 'function_call_output', 'call_id': c['call_id'], 'output': f'result-{i}'}
                   for i, c in enumerate(calls)]
        return {'input': [start, *calls, *(results[::-1] if reverse else results)]}
    results = [{'role': 'tool', 'tool_call_id': c['id'], 'content': f'result-{i}'} for i, c in enumerate(calls)]
    return {'messages': [start, {'role': 'assistant', 'content': '', 'tool_calls': calls},
                         *(results[::-1] if reverse else results)]}


def underscore_ordinal_history(endpoint, calls):
    calls_with_underscores = copy.deepcopy(calls)
    id_field = 'call_id' if endpoint.endswith('responses') else 'id'
    for call in calls_with_underscores:
        encoded, ordinal = call[id_field].rsplit('.', 1)
        assert ordinal.isdigit()
        call[id_field] = f'{encoded}_{ordinal}'
    return history(endpoint, calls_with_underscores)


def verify(binary):
    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    server.hits, server.mode = [], 'calls'
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cases = 0
    with tempfile.TemporaryDirectory(prefix='gemini-tool-history-') as directory:
        root, port = Path(directory), free_port()
        config = {'providers': [{'provider': 'fixture', 'engine': 'gemini',
                                'base_url': f'http://127.0.0.1:{server.server_port}/v1beta',
                                'api': 'fixture', 'model': ['gemini-fixture']}],
                  'api_keys': [{'api': 'fixture-client', 'model': ['all'], 'preferences': {'AUTO_RETRY': False}}]}
        config['providers'].append({'provider': 'vertex-fixture', 'engine': 'vertex',
                                    'base_url': f'http://127.0.0.1:{server.server_port}',
                                    'api': ['ab.fixture'], 'model': ['vertex-fixture']})
        (root / 'config.json').write_text(json.dumps(config))
        env = {k: v for k, v in os.environ.items() if not k.startswith(('FACTS_', 'UNI_API_CONTROL_RESTORE_', 'OTEL_', 'FUGUE_OTEL_')) and k != 'CONFIG_URL'}
        env.update(PORT=str(port), DISABLE_DATABASE='true', UNI_API_CONFIG_PATH=str(root / 'config.json'),
                   RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / 'snapshot'), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / 'ledger'),
                   RUST_REQUEST_SPOOL_DIRECTORY=str(root / 'spool'), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS='0',
                   RUST_REQUEST_SPOOL_INODE_RESERVE_BPS='0', NO_PROXY='127.0.0.1,localhost')

        def call(endpoint, body=None):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            try:
                conn.request('GET' if body is None else 'POST', endpoint,
                             None if body is None else json.dumps({'model': 'gemini-fixture', **body}),
                             {'Authorization': 'Bearer fixture-client', 'Content-Type': 'application/json'})
                response = conn.getresponse()
                return response.status, response.read()
            finally: conn.close()

        with (root / 'log').open('w') as log:
            process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
            try:
                for _ in range(150):
                    try:
                        if call('/healthz')[0] == 200: break
                    except OSError: pass
                    time.sleep(.05)
                else: raise AssertionError('fixture gateway did not become healthy')
                for endpoint in ENDPOINTS:
                    collection = 'input' if endpoint.endswith('responses') else 'messages'
                    for stream in [False, True]:
                        server.mode = 'calls'
                        status, raw = call(endpoint, {'stream': stream, collection: [{'role': 'user', 'content': 'start'}]})
                        assert status == 200, (status, raw)
                        calls = calls_from(raw, endpoint, stream)
                        assert len(calls) == 3, calls
                        original = history(endpoint, calls)
                        server.mode = 'text'
                        status, raw = call(endpoint, {**original, 'stream': stream})
                        assert status == 200, (status, raw)
                        wire = server.hits[-1]['contents']
                        assert len(wire) == 3, wire
                        assert [len(c['parts']) for c in wire] == [1, 3, 3], wire
                        for i in range(3):
                            part = wire[1]['parts'][i]
                            assert part['functionCall'] == {'id': f'native-{i}', 'name': 'read', 'args': {'path': f'{i}.md'}}, part
                            assert part.get('thoughtSignature') == (SIG + str(i) if i != 1 else None), part
                            assert wire[2]['parts'][i]['functionResponse'] == {
                                'id': f'native-{i}', 'name': 'read', 'response': {'result': f'result-{i}'}}, wire
                        assert history(endpoint, calls) == original
                        cases += 1
                        placeholders = copy.deepcopy(calls)
                        placeholders[0]['extra_content'] = {'google': {
                            'thought_signature': 'skip_thought_signature_validator'}}
                        status, raw = call(endpoint, {**history(endpoint, placeholders), 'stream': stream})
                        assert status == 200, (status, raw)
                        assert server.hits[-1]['contents'] == wire
                        cases += 1
                        # Only the unsigned call should gain the client-supplied nested value.
                        camel = copy.deepcopy(calls)
                        for item in camel:
                            item['extra_content'] = {'google': {'thoughtSignature': 'skip_thought_signature_validator'}}
                        status, raw = call(endpoint, {**history(endpoint, camel), 'stream': stream})
                        assert status == 200, (status, raw)
                        expected = copy.deepcopy(wire)
                        expected[1]['parts'][1]['thoughtSignature'] = 'skip_thought_signature_validator'
                        assert server.hits[-1]['contents'] == expected
                        cases += 1
                        underscored = underscore_ordinal_history(endpoint, calls)
                        status, raw = call(endpoint, {**underscored, 'stream': stream})
                        assert status == 200, (status, raw)
                        if stream and endpoint.endswith('responses'):
                            assert b'response.completed' in raw, raw
                        assert server.hits[-1]['contents'] == wire
                        cases += 1
                        if collection == 'input':
                            notification = {
                                'type': 'function_call_output', 'namespace': 'agent', 'name': 'browser_tabs',
                                'internal_chat_message_metadata_passthrough': {'turn_id': 'fixture'},
                                'output': 'desktop notification',
                            }
                            changed = copy.deepcopy(original)
                            changed[collection].insert(-1, notification)
                            status, raw = call(endpoint, {**changed, 'stream': stream})
                            assert status == 200, (status, raw)
                            if stream:
                                assert b'response.completed' in raw, raw
                            assert server.hits[-1]['contents'] == wire
                            cases += 1
                            for fields in ({'call_id': None}, {'call_id': 'orphan'},
                                           {'namespace': 'other'}, {'name': 'browser_tabs_other'},
                                           {'internal_chat_message_metadata_passthrough': None}):
                                changed[collection][-2] = {**notification, **fields}
                                before = len(server.hits)
                                status, raw = call(endpoint, {**changed, 'stream': stream})
                                assert status == 400 and json.loads(raw)['error']['code'] == 'gemini_tool_history', raw
                                assert len(server.hits) == before
                                cases += 1
                        # Multiple turns remain separate; reverse results are reordered only inside each batch.
                        multi = copy.deepcopy(original)
                        multi[collection] += [{'role': 'user', 'content': 'next round'}, *copy.deepcopy(original[collection][1:])]
                        assert call(endpoint, {**multi, 'stream': stream})[0] == 200
                        multiwire = server.hits[-1]['contents']
                        assert [len(c['parts']) for c in multiwire] == [1, 3, 3, 1, 3, 3], multiwire
                        assert multiwire[:3] == wire and multiwire[4:] == wire[1:]
                        cases += 1
                        # Codex sends images in structured tool results, not as user messages.
                        # Exercise a mixed result and two parallel calls returning images.
                        visual = copy.deepcopy(original)
                        result_key = 'output' if collection == 'input' else 'content'
                        text = {'type': 'input_text' if collection == 'input' else 'text', 'text': 'before'}
                        url = 'data:image/png;base64,' + SCREENSHOT
                        if collection == 'input':
                            image = {'type': 'input_image', 'image_url': url}
                            another = {'type': 'computer_screenshot', 'image_url': url}
                        else:
                            image = {'type': 'image_url', 'image_url': {'url': url}}
                            another = image
                        visual[collection][-1][result_key] = [text, image, {'arbitrary': 42}, another]
                        visual[collection][-2][result_key] = [image]
                        for model in ['gemini-fixture', 'vertex-fixture']:
                            status, raw = call(endpoint, {**visual, 'stream': stream, 'model': model})
                            assert status == 200, (status, raw)
                            results = server.hits[-1]['contents'][2]['parts']
                            assert [p['functionResponse']['id'] for p in results] == ['native-0', 'native-1', 'native-2']
                            for i, indexes in enumerate([[1, 3], [0]]):
                                function = results[i]['functionResponse']
                                names = [f'uni-api-tool-image-{i}-{j}' for j in indexes]
                                refs = [{'$ref': name} for name in names]
                                expected = [text, refs[0], {'arbitrary': 42}, refs[1]] if i == 0 else refs
                                assert function['response']['result'] == expected, function
                                assert function['parts'] == [
                                    {'inlineData': {'mimeType': 'image/png', 'data': SCREENSHOT, 'displayName': name}}
                                    for name in names
                                ], function
                                assert SCREENSHOT not in json.dumps(function['response'])
                            assert results[2] == wire[2]['parts'][2]
                            cases += 1
                        for content in [None, [{'type': 'text', 'text': ''}], ' ', 'visible']:
                            if collection == 'messages':
                                changed = copy.deepcopy(original); changed[collection][1]['content'] = content
                            else:
                                continue
                            assert call(endpoint, {**changed, 'stream': stream, 'model': 'vertex-fixture'})[0] == 200
                            parts = server.hits[-1]['contents'][1]['parts']
                            assert len(parts) == (4 if isinstance(content, str) else 3), parts
                            if isinstance(content, str): assert parts[0] == {'text': content}
                            cases += 1
                        for mutation in ['missing', 'duplicate', 'orphan', 'interrupted']:
                            bad = copy.deepcopy(original)
                            if mutation == 'missing': bad[collection].pop()
                            elif mutation == 'duplicate': bad[collection].append(copy.deepcopy(bad[collection][-1]))
                            elif mutation == 'orphan':
                                bad[collection][-1]['call_id' if collection == 'input' else 'tool_call_id'] = 'orphan'
                            else: bad[collection].insert(-1, {'role': 'user', 'content': 'do not cross this turn'})
                            before = len(server.hits)
                            status, raw = call(endpoint, {**bad, 'stream': stream})
                            assert status == 400, (mutation, status, raw)
                            assert len(server.hits) == before, mutation
                            assert b'gemini_tool_history' in raw, raw
                            err = json.loads(raw)['error']
                            assert err['code'] == 'gemini_tool_history' and err['param'].startswith('messages'), err
                            cases += 1
                        server.mode = 'error'
                        status, raw = call(endpoint, {collection: [{'role': 'user', 'content': 'start'}]})
                        assert status == 400 and json.loads(raw)['error']['code'] == 'upstream_invalid_request', raw
                        assert b'contents[1]' not in raw and b'fixture rejection' not in raw, raw
                        cases += 1
                        server.mode = 'postcommit'
                        before = len(server.hits)
                        status, raw = call(endpoint, {'stream': True, collection: [{'role': 'user', 'content': 'start'}]})
                        assert status == 200 and b'partial text' in raw and b'"error"' in raw, raw
                        assert b'specific_fixture_code' not in raw and b'contents[1]' not in raw, raw
                        assert len(server.hits) == before + 1
                        if collection == 'input': assert b'response.failed' in raw and b'response.completed' not in raw
                        cases += 1
                # Real text may bracket a tool batch. Emit phase on completed
                # items, then replay the same items without breaking call/result pairing.
                for stream in (False, True):
                    server.mode = 'progress'
                    endpoint = '/v1/responses'
                    start = {'role': 'user', 'content': 'read fixtures'}
                    status, raw = call(endpoint, {'input': [start], 'stream': stream})
                    assert status == 200, raw
                    if stream:
                        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: {')]
                        response = events[-1]['response']
                        assert events[-1]['type'] == 'response.completed'
                        assert response['output'] == [e['item'] for e in events if e['type'] == 'response.output_item.done']
                        assert next(i for i, e in enumerate(events) if e['type'] == 'response.output_text.delta') < next(
                            i for i, e in enumerate(events) if e.get('item', {}).get('type') == 'function_call')
                    else:
                        response = json.loads(raw)
                    # Codex accepts absent usage details, not an empty object
                    # missing cached_tokens or reasoning_tokens.
                    assert response['usage'] == {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
                    items = response['output']
                    assert [i['type'] for i in items] == [
                        'message', 'function_call', 'message', 'function_call', 'function_call', 'message']
                    assert [(i['content'][0]['text'], i.get('phase')) for i in items if i['type'] == 'message'] == [
                        ('先检查。', 'commentary'), ('Checking the next file.', 'commentary'), ('\n\n', None)]
                    calls = [i for i in items if i['type'] == 'function_call']
                    results = history(endpoint, calls)['input'][-len(calls):]
                    server.mode = 'text'
                    status, raw = call(endpoint, {'input': [start, *items, *results]})
                    assert status == 200 and json.loads(raw)['output'][0]['phase'] == 'final_answer', raw
                    native = [p for c in server.hits[-1]['contents'] for p in c['parts']]
                    assert [p['functionCall']['id'] for p in native if 'functionCall' in p] == [
                        'native-0', 'native-1', 'native-2']
                    assert [p.get('thoughtSignature') for p in native if 'functionCall' in p] == [
                        SIG + '0', None, SIG + '2']
                    assert {'text': 'Checking the next file.'} in native
                    cases += 1
                # Legacy IDs remain readable; unsigned IDs must not become fabricated signatures.
                for cid in ['call_1', 'call_' + base64.urlsafe_b64encode(SIG.encode()).decode().rstrip('=') + '.1']:
                    c = {'id': cid, 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}
                    server.mode = 'text'
                    assert call(ENDPOINTS[0], history(ENDPOINTS[0], [c]))[0] == 200
                    assert server.hits[-1]['contents'][1]['parts'][0].get('thoughtSignature') == (None if cid == 'call_1' else SIG)
                    cases += 1
                for value in ['', 'data:image/png;base64,', 'data:image/png;base64,not base64']:
                    before = len(server.hits)
                    status, raw = call(ENDPOINTS[0], {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': value}}]}]})
                    assert status == 400 and len(server.hits) == before, (value, status, raw)
                    cases += 1
                for endpoint in ENDPOINTS:
                    cid = 'explicit-signature-call'
                    c = {'id': cid, 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'},
                         'extra_content': {'google': {'thought_signature': SIG}}}
                    if endpoint.endswith('responses'):
                        c = {'type': 'function_call', 'call_id': cid, 'name': 'read', 'arguments': '{}',
                             'extra_content': c['extra_content']}
                    server.mode = 'text'
                    assert call(endpoint, history(endpoint, [c]))[0] == 200
                    assert server.hits[-1]['contents'][1]['parts'][0]['thoughtSignature'] == SIG
                    assert not any('inlineData' in p for turn in server.hits[-1]['contents'] for p in turn['parts'])
                    cases += 1
                print(f'PASS Gemini tool-history HTTP contracts: {cases} cases (local mock only)')
            finally:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                server.shutdown(); server.server_close()


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve())
    SIG = 's' * 76927  # Appended ordinal makes the incident signature 76,928 bytes.
    verify(Path(sys.argv[1]).resolve())
