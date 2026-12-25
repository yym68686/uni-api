"""Offline strict Bedrock validation regression; no real provider calls."""
import copy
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
from urllib.parse import parse_qs, urlsplit
from verify_dispatch_timing import free_port

ERROR = {"type": "<nil>", "message": (
    "InvokeModelWithResponseStream: operation error Bedrock Runtime: "
    "InvokeModelWithResponseStream, https response error StatusCode: 400, "
    "RequestID: fixture-request, ValidationException: messages: text content "
    "blocks must contain non-whitespace text")}
THINKING = {"type": "thinking", "thinking": "fixture reasoning", "signature": "preserve-exactly"}
TOOL = {"type": "tool_use", "id": "tool_1", "name": "read", "input": {"text": " "}}
RESULT = {"type": "tool_result", "tool_use_id": "tool_1", "content": " "}
MESSAGE = {"role": "assistant", "content": [THINKING, {"type": "text", "text": " \n\t"}, TOOL]}
AUTO_BETA = 'dangerous-tool-use-2026-09-03'
SAFEGUARDS = [{"type": "dangerous_tool_use", "classifier_context": {"permission_mode": "auto",
               "future_field": {"fixture": [1, None]}}}]
VERDICTS = {TOOL['id']: {"decision": "block", "future_field": ["fixture"]}}


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        target = urlsplit(self.path)
        channel = target.path.split('/')[1]
        self.server.hits.append((channel, payload))
        if 'safeguards' in payload:
            self.server.auto_hits.append((target, self.headers, payload))
        blank = any(isinstance(m.get('content'), list) and any(
            b.get('type') == 'text' and isinstance(b.get('text'), str) and not b['text'].strip()
            for b in m['content']) for m in payload.get('messages', []))
        if self.server.fail_first and channel == 'first':
            status, content_type, raw = 503, 'application/json', b'{"error":{"message":"temporarily unavailable"}}'
        elif blank and channel != 'gpt':
            status, content_type, raw = 400, 'application/json', json.dumps(ERROR).encode()
        else:
            status = 200
            if channel == 'gpt':
                response = {"id": "chat_fixture", "object": "chat.completion", "model": "test-model",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "test"}, "finish_reason": "stop"}]}
                content_type, raw = 'application/json', json.dumps(response).encode()
            else:
                response = {"id": "msg_fixture", "type": "message", "role": "assistant", "model": "test-model",
                            "content": [{"type": "text", "text": "test"}], "stop_reason": "end_turn",
                            "usage": {"input_tokens": 10, "output_tokens": 1}}
                if 'safeguards' in payload:
                    block, delta, stop = TOOL, {"type": "input_json_delta", "partial_json": "{}"}, {
                        "stop_reason": "tool_use", "safeguard_results": VERDICTS}
                else:
                    block, delta, stop = {"type": "text", "text": ""}, {"type": "text_delta", "text": "test"}, {
                        "stop_reason": "end_turn"}
                events = [
                    {"type": "message_start", "message": {**response, "content": [], "stop_reason": None}},
                    {"type": "content_block_start", "index": 0, "content_block": block},
                    {"type": "content_block_delta", "index": 0, "delta": delta},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}},
                    {"type": "message_stop"},
                ]
                content_type = 'text/event-stream' if payload.get('stream') else 'application/json'
                raw = (''.join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
                       if payload.get('stream') else json.dumps(response).encode())
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main(binary):
    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    server.hits, server.fail_first = [], False
    server.auto_hits = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='anthropic-blank-') as directory:
        root, port = Path(directory), free_port()
        providers = [{"provider": n, "engine": "claude", "base_url": f"http://127.0.0.1:{server.server_port}/{n}/v1/messages",
                      "api": "fixture", "model": ["test-model"], "preferences": {"cooldown_period": 0}}
                     for n in ['first', 'fallback']]
        providers.append({"provider": "gpt", "engine": "gpt", "base_url": f"http://127.0.0.1:{server.server_port}/gpt/v1/chat/completions",
                          "api": "fixture", "model": ["test-model"]})
        for channel, engine, endpoint in [('native', 'claude', 'messages'), ('compatible', 'gpt', 'responses')]:
            providers.append({"provider": channel, "engine": engine, "api": "fixture", "model": ["test-model"],
                              "base_url": f"http://127.0.0.1:{server.server_port}/{channel}/v1/{endpoint}?region=fixture&beta=false"})
        config = {"providers": providers, "api_keys": [
            {"api": "retry", "model": ["first/*", "fallback/*"]},
            {"api": "no-retry", "model": ["first/*", "fallback/*"], "preferences": {"AUTO_RETRY": False}},
            {"api": "gpt-only", "model": ["gpt/*"]},
            {"api": "native-client", "model": ["native/*"]},
            {"api": "compatible-client", "model": ["compatible/*"]}], "preferences": {"hedging": {"enabled": False}}}
        config_path = root / 'api.json'
        config_path.write_text(json.dumps(config))
        env = {k: v for k, v in os.environ.items() if not k.startswith(('FACTS_', 'OTEL_', 'FUGUE_OTEL_', 'UNI_API_CONTROL_RESTORE_')) and k != 'CONFIG_URL'}
        env.update(PORT=str(port), DISABLE_DATABASE='true', UNI_API_CONFIG_PATH=str(config_path),
                   RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root/'snapshot'), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root/'ledger'),
                   RUST_REQUEST_SPOOL_DIRECTORY=str(root/'spool'), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS='0',
                   RUST_REQUEST_SPOOL_INODE_RESERVE_BPS='0', PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD='1000', NO_PROXY='127.0.0.1,localhost')
        def request(path, body=None, key='retry', extra_headers=()):
            c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            try:
                if extra_headers:
                    raw = json.dumps(body).encode()
                    c.putrequest('POST', path)
                    c.putheader('Authorization', 'Bearer '+key)
                    c.putheader('Content-Type', 'application/json')
                    c.putheader('Content-Length', str(len(raw)))
                    for name, value in extra_headers:
                        c.putheader(name, value)
                    c.endheaders(raw)
                else:
                    c.request('POST' if body is not None else 'GET', path, json.dumps(body) if body is not None else None,
                              {'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
                r = c.getresponse()
                return r.status, r.read()
            finally:
                c.close()
        with (root/'gateway.log').open('w') as log:
            proc = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
            try:
                for _ in range(100):
                    try:
                        if request('/healthz')[0] == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(.05)
                else:
                    raise AssertionError('gateway did not start: ' + (root/'gateway.log').read_text()[-4000:])
                count = 0
                for streaming in [False, True]:
                    for key in ['retry', 'no-retry']:
                        for fail_first in ([False, True] if key == 'retry' else [False]):
                            body = {"model": "test-model", "max_tokens": 100, "stream": streaming, "messages": [
                                {"role": "user", "content": "fixture"}, copy.deepcopy(MESSAGE), {"role": "user", "content": [RESULT]}]}
                            before = copy.deepcopy(body)
                            server.hits, server.fail_first = [], fail_first
                            status, raw = request('/v1/messages', body, key)
                            assert status == 200 and b'test' in raw, (status, raw)
                            assert [n for n, _ in server.hits] == (['first', 'fallback'] if fail_first else ['first'])
                            for _, sent in server.hits:
                                assert sent['messages'][1]['content'] == [THINKING, TOOL]
                                assert sent['messages'][2]['content'] == [RESULT]
                                assert sent['messages'][0] == before['messages'][0]
                            assert body == before
                            if streaming:
                                assert b'message_stop' in raw
                            count += 1
                    server.fail_first = False
                    for content in [[{"type": "text", "text": " "}], [THINKING, {"type": "text", "text": " "}],
                                    [THINKING, {"type": "text", "text": " ", "cache_control": {"type": "ephemeral"}}, TOOL]]:
                        body = {"model": "test-model", "max_tokens": 100, "stream": streaming,
                                "messages": [{"role": "assistant", "content": content}]}
                        server.hits = []
                        status, raw = request('/v1/messages', body)
                        assert status == 400 and json.loads(raw)['error']['code'] == 'upstream_invalid_request', (status, raw)
                        assert b'ValidationException' not in raw, raw
                        assert len(server.hits) == 1 and server.hits[0][1]['messages'] == body['messages']
                        count += 1
                # A Messages tool result may contain Responses-formatted inline screenshots.
                text = {'type': 'text', 'text': 'before'}
                images = [('image/png', 'AQID'), ('image/jpeg', '/9j/2Q==')]
                mixed = [text, *[{'type': 'input_image', 'image_url': f'data:{mime};base64,{data}',
                                  'detail': 'high'} for mime, data in images], text]
                expected = [text, *[{'type': 'image', 'source': {'type': 'base64', 'media_type': mime,
                                                                  'data': data}} for mime, data in images], text]
                for streaming in [False, True]:
                    body = {'model': 'test-model', 'max_tokens': 16, 'stream': streaming,
                            'metadata': {'user_id': 'keep'}, 'client_metadata': {'session_id': 'fixture'},
                            'messages': [{'role': 'assistant', 'content': [THINKING, TOOL]},
                                         {'role': 'user', 'content': [{**RESULT, 'content': mixed, 'is_error': False}]}]}
                    server.hits, server.fail_first = [], True
                    status, raw = request('/v1/messages', body)
                    assert status == 200 and [k for k, _ in server.hits] == ['first', 'fallback'], (status, raw)
                    wanted = copy.deepcopy(body)
                    del wanted['client_metadata']
                    wanted['messages'][1]['content'][0]['content'] = expected
                    for _, sent in server.hits:
                        assert sent == wanted, sent
                    count += 1
                # The last nested text ends at the same cache boundary as its
                # parent. Keep all four cache points on both attempts.
                for streaming in (False, True):
                    marker = {'type': 'ephemeral', 'ttl': '5m'}
                    prefix = [{'type': 'text', 'text': f'context {i}', 'cache_control': marker}
                              for i in range(3)]
                    result = {**RESULT, 'is_error': False, 'content': [
                        {'type': 'text', 'text': 'first'},
                        {'type': 'text', 'text': ' final ', 'cache_control': marker}]}
                    body = {'model': 'test-model', 'max_tokens': 16, 'stream': streaming, 'system': prefix,
                            'messages': [{'role': 'assistant', 'content': [THINKING, TOOL]},
                                         {'role': 'user', 'content': [result]}]}
                    wanted = copy.deepcopy(body)
                    outer = wanted['messages'][1]['content'][0]
                    outer['cache_control'] = outer['content'][-1].pop('cache_control')
                    server.hits, server.fail_first = [], True
                    status, raw = request('/v1/messages', body)
                    assert status == 200 and [k for k, _ in server.hits] == ['first', 'fallback'], (status, raw)
                    assert all(sent == wanted for _, sent in server.hits), server.hits
                    count += 1
                # Converted OpenAI tool turns are cleaned only at the Claude wire boundary.
                for streaming in [False, True]:
                    server.hits, server.fail_first = [], False
                    body = {"model": "test-model", "stream": streaming, "messages": [
                        {"role": "assistant", "content": " ", "tool_calls": [{"id": "tool_1", "type": "function",
                         "function": {"name": "read", "arguments": '{"text":" "}'}}]},
                        {"role": "tool", "tool_call_id": "tool_1", "content": " "}]}
                    status, raw = request('/v1/chat/completions', body)
                    assert status == 200 and b'test' in raw, (status, raw)
                    assert server.hits[0][1]['messages'][0]['content'] == [TOOL]
                    count += 1
                server.hits = []
                body = {"model": "test-model", "messages": [copy.deepcopy(MESSAGE)]}
                status, _ = request('/v1/chat/completions', body, 'gpt-only')
                assert status == 200 and server.hits[0][1]['messages'] == body['messages']
                count += 1
                body = {"model": "test-model", "messages": [{"role": "user", "content": "fixture"}],
                        "max_tokens": 100, "stream": True, "safeguards": SAFEGUARDS}
                for channel in ['native', 'compatible']:
                    status, raw = request('/v1/messages?beta=true&access_token=caller-secret', body, channel+'-client', [
                        ('Anthropic-Version', '2023-06-01'),
                        ('Anthropic-Beta', AUTO_BETA),
                        ('Anthropic-Beta', 'future-beta, another-beta'),
                    ])
                    assert status == 200, (status, raw)
                    target, headers, sent = server.auto_hits[-1]
                    assert target.path == f'/{channel}/v1/messages', target
                    assert parse_qs(target.query) == {'region': ['fixture'], 'beta': ['true']}, target
                    assert headers.get_all('Anthropic-Beta') == [AUTO_BETA, 'future-beta, another-beta']
                    assert headers['Anthropic-Version'] == '2023-06-01'
                    assert headers.get('X-Api-Key' if channel == 'native' else 'Authorization') == (
                        'fixture' if channel == 'native' else 'Bearer fixture')
                    assert sent['safeguards'] == SAFEGUARDS
                    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b'data: ')]
                    tool_event = next(e for e in events if e['type'] == 'content_block_start')
                    delta_event = next(e for e in events if e['type'] == 'message_delta')
                    assert tool_event['content_block']['id'] == TOOL['id']
                    assert delta_event['delta']['safeguard_results'] == VERDICTS
                    assert events[-1]['type'] == 'message_stop'
                    count += 1
                print(f'PASS Anthropic blank tool text: {count} HTTP cases, signed/tool content preserved, strict validation and fallback')
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                server.shutdown()
                server.server_close()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
