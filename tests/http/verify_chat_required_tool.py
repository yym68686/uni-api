"""Chat tool requirements apply before success, independent of the upstream protocol."""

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

ARGS = '{"apples":7}'
TOOL = {"type": "function", "function": {"name": "submit_inventory",
        "parameters": {"type": "object", "properties": {"apples": {"type": "integer"}},
                       "required": ["apples"], "additionalProperties": False}}}
NAMED = {"type": "function", "function": {"name": "submit_inventory"}}
MISSING = "required_tool_call_missing"
DISCARDED = "This text does not satisfy the required call."


def frame(value):
    return 'data: ' + (json.dumps(value) if isinstance(value, dict) else value) + '\n\n'


def choice(message, finish=None, stream=False):
    return {"choices": [{"index": 0, "delta" if stream else "message": message, "finish_reason": finish}]}


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        provider = self.path.split('/')[1]
        self.server.hits.append((provider, body))
        protocol, behavior = provider.split('-', 1)
        stream = ('streamGenerateContent' in self.path if protocol == 'gemini' else body.get('stream'))
        if behavior == 'slow':
            time.sleep(.18)
        if protocol == 'gemini':
            part = ({"functionCall": {"name": "submit_inventory", "args": {"apples": 7}}}
                    if behavior == 'good' else {"text": DISCARDED})
            result = {"candidates": [{"index": 0, "content": {"role": "model", "parts": [part]},
                                      "finishReason": "STOP"}]}
            raw = frame(result) if stream else json.dumps(result)
        elif protocol == 'responses':
            item = ({"id": "fc_fixture", "type": "function_call", "name": "submit_inventory",
                     "call_id": "call_fixture", "arguments": ARGS, "status": "completed"}
                    if behavior == 'good' else
                    {"id": "msg_fixture", "type": "message", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": DISCARDED}]})
            if behavior == 'refusal':
                item['content'] = [{"type": "refusal", "refusal": "I cannot assist."}]
            result = {"id": "resp_fixture", "object": "response", "status": "completed", "output": [item]}
            first = ({"type": "response.output_item.added", "output_index": 0, "item": {**item, "arguments": ""}}
                     if behavior == 'good' else {"type": "response.output_text.delta", "delta": DISCARDED})
            args = (frame({"type": "response.function_call_arguments.delta", "item_id": "fc_fixture",
                           "output_index": 0, "delta": ARGS}) if behavior == 'good' else '')
            raw = (('' if behavior == 'refusal' else frame(first) + args)
                   + frame({"type": "response.completed", "response": result})
                   if stream else json.dumps(result))
        else:
            if behavior == 'json':
                stream = False  # Compatibility route returns a complete JSON object despite stream=true.
            name = "unrequested" if behavior == 'wrong' else "submit_inventory"
            tool = {"id": "call_fixture", "type": "function", "function": {"name": name, "arguments": ARGS}}
            if behavior in ('good', 'wrong', 'json'):
                message, finish = {"role": "assistant", "tool_calls": [tool]}, "tool_calls"
            elif behavior == 'fake':
                message, finish = {"role": "assistant", "tool_calls": [{"id": "placeholder"}]}, "tool_calls"
            elif behavior == 'refusal':
                message, finish = {"role": "assistant", "refusal": "I cannot assist."}, "stop"
            else:
                message = {"role": "assistant", "content": DISCARDED}
                finish = behavior if behavior in ('length', 'content_filter') else "stop"
            raw = (frame(choice(message, stream=True)) + frame(choice({}, finish, stream=True)) + frame('[DONE]')
                   if stream else json.dumps(choice(message, finish)))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.end_headers()
        self.wfile.write(raw.encode())


def verify(binary):
    upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    upstream.hits = []
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    routes = {
        'gemini-then-chat': ['gemini-bad', 'chat-good'],
        'chat-then-gemini': ['chat-bad', 'gemini-good'],
        'responses-then-chat': ['responses-bad', 'chat-good'],
        'named-then-correct': ['chat-wrong', 'chat-good'],
        **{name: [name] for name in ('gemini-bad', 'chat-bad', 'responses-bad', 'responses-good', 'chat-wrong',
                                    'responses-refusal',
                                    'chat-fake', 'chat-refusal', 'chat-length', 'chat-content_filter',
                                    'chat-json', 'chat-slow')},
    }
    endpoints = {'gemini': '/v1beta', 'chat': '/v1/chat/completions', 'responses': '/v1/responses'}
    providers = []
    for name in sorted({p for route in routes.values() for p in route}):
        protocol = name.split('-')[0]
        preferences = {'cooldown_period': 30, 'keepalive_interval': {'default': .03 if name == 'chat-slow' else 0}}
        providers.append({'provider': name, 'engine': 'gemini' if protocol == 'gemini' else 'gpt',
                          'base_url': f'http://127.0.0.1:{upstream.server_port}/{name}{endpoints[protocol]}',
                          'api': 'fixture-upstream', 'model': ['gemini-4-argon'], 'preferences': preferences})
    with tempfile.TemporaryDirectory(prefix='uni-required-chat-') as directory:
        root = Path(directory)
        port = free_port()
        config = {'providers': providers,
                  'api_keys': [{'api': 'test-' + key, 'model': [p + '/*' for p in route],
                                'preferences': {'AUTO_RETRY': len(route) > 1, 'SCHEDULING_ALGORITHM': 'fixed_priority'}}
                               for key, route in routes.items()],
                  'preferences': {'hedging': {'enabled': False}, 'keepalive_interval': {'default': 0}}}
        (root/'api.json').write_text(json.dumps(config))
        env = {k: v for k, v in os.environ.items() if k in ['PATH', 'HOME', 'TMPDIR', 'LANG']}
        env.update(PORT=str(port), DISABLE_DATABASE='true', UNI_API_CONFIG_PATH=str(root/'api.json'),
                   RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root/'snapshot.json'),
                   UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root/'ledger'),
                   RUST_REQUEST_SPOOL_DIRECTORY=str(root/'spool'), NO_PROXY='127.0.0.1,localhost',
                   RUST_REQUEST_SPOOL_DISK_RESERVE_BPS='0', RUST_REQUEST_SPOOL_INODE_RESERVE_BPS='0')

        def request(key, payload=None):
            with_body = payload is not None
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            try:
                conn.request('POST' if with_body else 'GET', '/v1/chat/completions' if with_body else '/readyz',
                             json.dumps(payload) if with_body else None,
                             {'Authorization': 'Bearer test-' + key, 'Content-Type': 'application/json'})
                response = conn.getresponse()
                return response.status, response.read().decode()
            finally:
                conn.close()

        def replay(key, stream, tool_choice='required', finish=None, error=False):
            upstream.hits.clear()
            payload = {'model': 'gemini-4-argon', 'stream': stream, 'max_tokens': 512, 'tools': [TOOL],
                       'tool_choice': tool_choice, 'messages': [{'role': 'user', 'content': 'Submit 7 apples.'}]}
            status, body = request(key, payload)
            expected_routes = routes[key]
            assert [name for name, _ in upstream.hits] == expected_routes, (key, body, upstream.hits)
            for name, sent in upstream.hits:
                if name.startswith('gemini-'):
                    assert sent['tools'][0]['functionDeclarations'][0]['name'] == 'submit_inventory', sent
                    assert sent['toolConfig']['functionCallingConfig']['mode'] == 'ANY', sent
            heartbeat = stream and key == 'chat-slow'
            diagnostic = (key, stream, status, body)
            if error:
                assert status == (200 if heartbeat else 502), diagnostic
                result = [json.loads(line[6:]) for line in body.splitlines() if line.startswith('data: ')] if heartbeat else [json.loads(body)]
                assert len(result) == 1 and result[0]['error']['code'] == MISSING, diagnostic
                assert result[0]['error']['status_code'] == 502 and DISCARDED not in body and '[DONE]' not in body, diagnostic
            else:
                assert status == 200 and ('[DONE]' in body) == stream, diagnostic
                events = ([json.loads(line[6:]) for line in body.splitlines()
                           if line.startswith('data: ') and line[6:] != '[DONE]'] if stream else [json.loads(body)])
                choices = [c for event in events for c in event.get('choices', [])]
                assert [c['finish_reason'] for c in choices if c.get('finish_reason')] == [finish], diagnostic
                if finish == 'tool_calls':
                    assert DISCARDED not in body, diagnostic
                    tools = [call for c in choices for call in c['delta' if stream else 'message'].get('tool_calls', [])]
                    assert [t['function']['name'] for t in tools if t['function'].get('name')] == ['submit_inventory'], diagnostic
                    assert json.loads(''.join(t['function'].get('arguments', '') for t in tools)) == {'apples': 7}, diagnostic
                    if stream and key == 'chat-json':
                        assert tools[0]['index'] == 0, diagnostic
                if key.endswith('-refusal'):
                    assert 'I cannot assist.' in body, diagnostic

        with (root/'log').open('w+') as log:
            process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
            try:
                for _ in range(100):
                    try:
                        if request('chat-bad')[0] == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(.03)
                else:
                    raise RuntimeError('fixture did not start')
                for stream in (False, True):
                    for key in ('gemini-then-chat', 'chat-then-gemini', 'responses-then-chat',
                                'responses-good', 'chat-json'):
                        replay(key, stream, finish='tool_calls')
                    replay('named-then-correct', stream, NAMED, finish='tool_calls')
                    for key in ('gemini-bad', 'chat-bad', 'responses-bad', 'chat-fake', 'chat-wrong', 'chat-slow'):
                        replay(key, stream, error=True)
                    replay('chat-bad', stream, 'auto', finish='stop')
                    replay('chat-refusal', stream, finish='stop')
                    replay('responses-refusal', stream, finish='stop')
                    replay('chat-length', stream, finish='length')
                    replay('chat-content_filter', stream, finish='content_filter')
                print('Required Chat tool calls: all 34 protocol, fallback, error and control cases passed')
            except Exception:
                log.flush()
                print((root/'log').read_text()[-7000:])
                raise
            finally:
                process.terminate()
                process.wait(timeout=10)
                upstream.shutdown()
                upstream.server_close()


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve())
