"""Offline HTTP protocol matrix. No provider credentials or paid requests."""
import base64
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

USAGE = {"promptTokenCount":100,"cachedContentTokenCount":60,"candidatesTokenCount":12,"thoughtsTokenCount":8,"totalTokenCount":120}
CHAT_USAGE = {"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":60},"completion_tokens_details":{"reasoning_tokens":8}}

def candidate(reason, parts=()):
    return {'candidates': [{'content': {'role': 'model', 'parts': list(parts)}, 'finishReason': reason}]}

TOOL_PART = {'functionCall': {'id': 'native-lookup', 'name': 'lookup', 'args': {'term': 'fixture'}},
             'thoughtSignature': 'opaque-fixture-signature'}
PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aGx0AAAAASUVORK5CYII='
ANIMATED_GIF = 'R0lGODlhAgACAIEAAP8AAAAAAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQACgAAACwAAAAAAgACAAAIBgABCAQQEAAh+QQACgAAACwAAAAAAgACAIEAAP8AAAAAAAAAAAAIBgABCAQQEAA7'
GEMINI_CHAT_CASES = {
    'empty-object': ({}, 502, None),
    'empty-candidates': ({'candidates': [], 'usageMetadata': USAGE}, 502, None),
    'empty-stop': (candidate('STOP', [{'text': '  '}]), 502, None),
    'blocked-prompt': ({'promptFeedback': {'blockReason': 'SAFETY', 'blockReasonMessage': 'do not echo'}}, 400, None),
    'invalid-tool-finish': (candidate('MALFORMED_FUNCTION_CALL'), 502, None),
    'nameless-tool': (candidate('STOP', [{'functionCall': {'args': {}}}]), 502, None),
    'tool-stop': ({**candidate('STOP', [TOOL_PART]), 'usageMetadata': USAGE}, 200, 'tool_calls'),
    'tool-with-text': ({**candidate('STOP', [{'text': 'checking'}, TOOL_PART]), 'usageMetadata': USAGE}, 200, 'tool_calls'),
    'undeclared-search': (candidate('STOP', [{'functionCall': {'name': 'search_web', 'args': {'query': 'fixture'}}}]), 502, None),
    'empty-filtered-candidate': (candidate('SAFETY'), 200, 'content_filter'),
    'empty-truncated-candidate': (candidate('MAX_TOKENS'), 200, 'length'),
    'tool-truncated': (candidate('MAX_TOKENS', [TOOL_PART]), 200, 'length'),
    'text-without-usage': (candidate('STOP', [{'text': 'hello without usage'}]), 200, 'stop'),
    'image-without-text': (candidate('STOP', [{'inlineData': {'mimeType': 'image/png', 'data': 'iVBORw0KGgo='}}]), 200, 'stop'),
}
EMPTY_NATIVE_USAGE = {'promptTokenCount': 100, 'candidatesTokenCount': 0, 'totalTokenCount': 100}
GEMINI_NATIVE_CASES = {
    'usage-only': {'usageMetadata': EMPTY_NATIVE_USAGE},
    'empty-stop-with-usage': {**candidate('STOP'), 'usageMetadata': EMPTY_NATIVE_USAGE},
    'metadata-only-part': candidate('STOP', [{'thoughtSignature': 'opaque-fixture-signature'}]),
    'zero-text': {**candidate('STOP', [{'text': '0'}]), 'usageMetadata': EMPTY_NATIVE_USAGE},
    'later-candidate': {'candidates': [
        {'index': 0, 'finishReason': 'STOP'},
        {'index': 1, 'finishReason': 'STOP', 'content': {'parts': [{'text': 'second'}]}},
    ]},
    'file-output': candidate('STOP', [
        {'fileData': {'mimeType': 'video/mp4', 'fileUri': 'gs://fixture/video.mp4'}},
    ]),
    'code-output': candidate('STOP', [{'codeExecutionResult': {'outcome': 'OUTCOME_OK'}}]),
}

# A recognizable MP4 container header is sufficient for the recording mock.
MP4_BYTES = b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00mp42"
MP4 = base64.b64encode(MP4_BYTES).decode()


def verify_chat_mp4(call, upstream, upstream_base):
    chat = '/v1/chat/completions'

    def send(model, url, stream=False, role='user'):
        upstream.hits.clear()
        payload = {'model': model, 'stream': stream, 'messages': [{'role': role, 'content': [
            {'type': 'image_url', 'image_url': {'url': url, 'detail': 'low'}},
            {'type': 'text', 'text': 'describe the video'},
        ]}]}
        return call(chat, payload, 'bearer')

    for stream, url in (
        (False, f'data:video/mp4;base64,{MP4}'),
        (True, f'DATA:VIDEO/MP4;BASE64,{MP4.rstrip("=")}'),
        (False, upstream_base + '/fixture.mp4'),
    ):
        status, _, raw = send('gemini', url, stream)
        assert status == 200, (status, raw)
        if stream:
            assert b'chat.completion.chunk' in raw and b'hello' in raw and b'[DONE]' in raw, raw
        else:
            assert json.loads(raw)['choices'][0]['message']['content'] == 'hello', raw
        assert len(upstream.hits) == 1, upstream.hits
        path, wire, _ = upstream.hits[0]
        action = 'streamGenerateContent' if stream else 'generateContent'
        assert f'/models/gemini:{action}' in path, path
        assert wire['contents'] == [{'role': 'user', 'parts': [
            {'inlineData': {'mimeType': 'video/mp4', 'data': MP4}},
            {'text': 'describe the video'},
        ]}], wire

    for model, url, role, expected_status, detail in (
        ('chat', f'data:video/mp4;base64,{MP4}', 'user', 415, 'requires a Gemini native channel'),
        ('gemini', f'data:video/mp4;base64,{PNG}', 'user', 400, 'Invalid MP4 video input'),
        ('gemini', 'data:video/mp4;base64,!!!', 'user', 400, 'Invalid MP4 base64'),
        ('gemini', f'data:video/webm;base64,{MP4}', 'user', 415, 'Unsupported image media type'),
        ('gemini', f'data:video/mp4;base64,{MP4}', 'assistant', 415, 'Unsupported image media type'),
    ):
        status, _, raw = send(model, url, role=role)
        assert status == expected_status and detail.encode() in raw, (status, raw)
        assert not upstream.hits, upstream.hits

    status, _, raw = send('mixed', f'data:video/mp4;base64,{MP4}')
    assert status == 200 and b'hello' in raw, (status, raw)
    assert len(upstream.hits) == 1 and '/models/mixed:generateContent' in upstream.hits[0][0], upstream.hits

    upstream.hits.clear()
    status, _, raw = call('/v1/responses', {'model': 'gemini', 'input': [{'role': 'user', 'content': [
        {'type': 'input_image', 'image_url': f'data:video/mp4;base64,{MP4}'},
    ]}]}, 'bearer')
    assert status == 415 and b'Unsupported image media type' in raw, (status, raw)
    assert not upstream.hits, upstream.hits
    print('Chat MP4 passed: Gemini wire body, streamed and non-streamed Chat output, and local rejections')


def verify_image_data_urls(call, upstream):
    chat = '/v1/chat/completions'
    responses = '/v1/responses'
    canonical = f'data:image/png;base64,{PNG}'

    def send(endpoint, model, url):
        if endpoint == chat:
            fields = {'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': 'describe the image'},
                {'type': 'image_url', 'image_url': {'url': url, 'detail': 'low'}},
            ]}]}
        else:
            fields = {'input': [{'role': 'user', 'content': [
                {'type': 'input_text', 'text': 'describe the image'},
                {'type': 'input_image', 'image_url': url, 'detail': 'low'},
            ]}]}
        upstream.hits.clear()
        status, _, raw = call(endpoint, {'model': model, 'stream': True, **fields}, 'bearer')
        return status, raw

    for endpoint in (chat, responses):
        for url in (canonical, f'data:image/jpeg;base64,{PNG}',
                    f'DATA:IMAGE/JPG;BASE64,{PNG.rstrip("=")}'):
            status, raw = send(endpoint, 'gemini', url)
            assert status == 200 and b'hello' in raw, (endpoint, status, raw)
            assert (b'[DONE]' if endpoint == chat else b'response.completed') in raw, raw
            assert len(upstream.hits) == 1, upstream.hits
            path, wire, _ = upstream.hits[0]
            assert '/models/gemini:streamGenerateContent' in path, path
            assert wire['contents'][0]['parts'][1] == {'inlineData': {
                'mimeType': 'image/png', 'data': PNG,
            }}, wire

        for url, expected_status, message in (
            ('data:image/png;base64,!!!', 400, 'Invalid image base64'),
            ('data:image/png;base64,', 400, 'not a recognized PNG'),
            ('data:image/png;base64,dGV4dA==', 400, 'not a recognized PNG'),
            ('data:image/png;base64,R0lGODlh', 400, 'Invalid GIF image input'),
            (f'data:image/png;base64,{ANIMATED_GIF}', 415, 'Animated GIF'),
            (f'data:application/octet-stream;base64,{PNG}', 415, 'Unsupported image media type'),
        ):
            status, raw = send(endpoint, 'gemini', url)
            assert status == expected_status and message.encode() in raw, (endpoint, status, raw)
            assert not upstream.hits, upstream.hits

    status, raw = send(chat, 'chat', f'data:image/jpeg;base64,{PNG}')
    assert status == 200 and b'hello' in raw, (status, raw)
    assert len(upstream.hits) == 1, upstream.hits
    _, wire, _ = upstream.hits[0]
    assert wire['messages'][0]['content'][1]['image_url'] == {'url': canonical, 'detail': 'low'}, wire
    print('Inline image URL normalization passed: Chat and Responses → Gemini, Chat passthrough, local rejections')

class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        if self.path != '/fixture.mp4':
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(len(MP4_BYTES)))
        self.end_headers()
        self.wfile.write(MP4_BYTES)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.hits.append((self.path,body,dict(self.headers)))
        if self.path.startswith('/search-unsupported/'):
            self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Unsupported fields: googleSearch"}}')
            return
        if '/models/platform-limited:' in self.path or '/models/platform-also-limited:' in self.path:
            self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(self.server.platform_error).encode())
            return
        stream = body.get('stream') or ':streamGenerateContent' in self.path
        model = body.get('model','')
        if ':countTokens' in self.path:
            value = {'totalTokens':17}
        elif '/models/' in self.path:
            assert 'contents' in body and 'model' not in body and 'stream' not in body, body
            value = {'candidates':[{'index':0,'content':{'role':'model','parts':[{'text':'hello','thoughtSignature':'preserved'}]},'finishReason':'STOP'}],'usageMetadata':USAGE,'modelVersion':'native-upstream','extraNativeField':{'untouched':True}}
            events = [value]
            mode = body.get('contents',[{}])[0].get('parts',[{}])[0].get('text')
            if self.path.startswith('/search-compat/'):
                value['candidates'][0]['grounding_metadata'] = {
                    'grounding_chunks': [{'web': {'uri': 'https://example.com/source', 'title': 'Fixture'}}],
                }
            if mode == 'late-usage':
                terminal = dict(value); terminal.pop('usageMetadata')
                events = [terminal, {'usageMetadata': USAGE}]
            if mode == 'late-error': events = [value, {'error': {'code':503, 'message':'late failure'}}]
            if mode == 'truncated':
                value['candidates'][0]['finishReason'] = 'MAX_TOKENS'
            if mode == 'json-error': value = {'error': {'code':503,'message':'semantic failure'}}
            if mode in GEMINI_CHAT_CASES:
                value = GEMINI_CHAT_CASES[mode][0]
                events = [value]
                if mode == 'tool-stop':
                    # Metadata, function call, and terminal may arrive in separate SSE frames.
                    events = [{'usageMetadata': {'promptTokenCount': 100}},
                              {'candidates': [{'content': {'parts': [TOOL_PART]}}]},
                              candidate('STOP'), {'usageMetadata': USAGE}]
            if mode in GEMINI_NATIVE_CASES:
                value = GEMINI_NATIVE_CASES[mode]
                events = [value]
                if mode == 'zero-text':
                    events = [candidate('FINISH_REASON_UNSPECIFIED', [{'text': '  '}]), value]
            if mode in GEMINI_CHAT_CASES or mode in GEMINI_NATIVE_CASES:
                if '/models/gemini-failover:' in self.path and self.path.startswith('/fallback/'):
                    value = {**candidate('STOP', [{'text': 'fallback completed'}]), 'usageMetadata': USAGE}
                    events = [value]
        elif self.path.endswith('/responses'):
            assert 'input' in body and 'messages' not in body, body
            value = {'id':'resp_fixture','object':'response','status':'completed','output':[{'type':'message','role':'assistant','content':[{'type':'output_text','text':'hello'}]}],'usage':{'input_tokens':100,'output_tokens':20,'total_tokens':120,'input_tokens_details':{'cached_tokens':60},'output_tokens_details':{'reasoning_tokens':8}}}
            events = [{'type':'response.created','response':{'id':'resp_fixture','status':'in_progress'}},{'type':'response.output_text.delta','delta':'hello'},{'type':'response.completed','response':value}]
        elif self.path.endswith('/messages'):
            assert 'messages' in body and body['max_tokens']>0, body
            value = {'id':'msg_fixture','type':'message','role':'assistant','content':[{'type':'text','text':'hello'}],'stop_reason':'end_turn','usage':{'input_tokens':40,'cache_read_input_tokens':60,'output_tokens':20}}
            events = [{'type':'message_start','message':{'id':'msg_fixture','usage':value['usage']}},{'type':'content_block_delta','index':0,'delta':{'type':'text_delta','text':'hello'}},{'type':'message_delta','delta':{'stop_reason':'end_turn'},'usage':{'output_tokens':20}},{'type':'message_stop'}]
        else:
            assert 'messages' in body, body
            value = {'id':'chat_fixture','choices':[{'index':0,'message':{'role':'assistant','content':'hello'},'finish_reason':'stop'}],'usage':CHAT_USAGE}
            events = [{'choices':[{'index':0,'delta':{'content':'hello'},'finish_reason':None}]},{'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]},{'choices':[],'usage':CHAT_USAGE}]
        if model == 'tool':
            events = [{'choices':[{'index':0,'delta':{'tool_calls':[{'index':0,'id':'call_fixture','function':{'name':'weather','arguments':'{"city":'}}]},'finish_reason':None}]},{'choices':[{'index':0,'delta':{'tool_calls':[{'index':0,'function':{'arguments':'"Paris"}'}}]},'finish_reason':None}]},{'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]},{'choices':[],'usage':CHAT_USAGE}]
        if model == 'broken': events = [{'choices':[{'index':0,'delta':{'content':'partial'}}]}]
        if model == 'error': events = [{'error':{'message':'fixture failure','code':429}}]
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream' if stream else 'application/json')
        self.end_headers()
        raw = ''.join('data: '+json.dumps(e)+'\n\n' for e in events).encode() if stream else json.dumps(value).encode()
        try:
            for offset in range(0,len(raw),7): self.wfile.write(raw[offset:offset+7]); self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError): pass

def verify(binary):
    upstream=ThreadingHTTPServer(('127.0.0.1',0),Upstream); upstream.hits=[]
    upstream.platform_error = {'code': 400, 'message': 'API key group platform is not gemini', 'status': 'INVALID_ARGUMENT'}
    threading.Thread(target=upstream.serve_forever,daemon=True).start()
    with tempfile.TemporaryDirectory(prefix='uni-gemini-') as directory:
        root=Path(directory); port=free_port(); base=f'http://127.0.0.1:{upstream.server_port}'
        providers=[]
        providers.append({'provider':'vertex','engine':'vertex','base_url':base,'api':['ab.fixture'],'model':[{'vertex':'vertex'}]})
        for name,engine,path in [('gemini','gemini','/v1beta'),('responses','gpt','/v1/responses'),('codex','codex','/v1/responses'),('claude','claude','/v1/messages'),('chat','gpt','/v1/chat/completions')]:
            providers.append({'provider':name,'engine':engine,'base_url':base+path,'api':'fixture-provider','model':[{name:name}]+([{'tool':'tool'},{'broken':'broken'},{'error':'error'}] if name=='chat' else [])})
        providers.append({'provider': 'response-alias', 'engine': 'gpt', 'base_url': base+'/v1/responses',
                          'api': 'fixture-provider', 'model': [{'actual-model': 'public-model'}]})
        providers.extend([
            {'provider': 'mixed-chat', 'engine': 'gpt', 'base_url': base + '/v1/chat/completions',
             'api': 'fixture-provider', 'model': ['mixed']},
            {'provider': 'mixed-gemini', 'engine': 'gpt', 'base_url': base + '/v1/chat/completions',
             'api': 'fixture-provider', 'model': ['mixed'], 'model_upstream_protocols': {'mixed': 'gemini'}},
        ])
        providers.append({'provider':'openrouter','engine':'openrouter','base_url':base+'/v1/chat/completions',
                          'api':'fixture-provider','model':['openrouter']})
        for name in ['primary', 'fallback']:
            providers.append({'provider': 'chat-gemini-'+name, 'engine': 'gemini', 'base_url': base+'/'+name+'/v1beta',
                              'api': 'fixture-provider', 'model': ['gemini-failover'],
                              'preferences': {'cooldown_period': 0}})
        for name in ['limited', 'fallback', 'also-limited']:
            providers.append({'provider': 'platform-'+name, 'engine': 'gemini', 'base_url': base+'/v1beta',
                              'api': 'fixture-provider', 'model': [{'platform-'+name: 'platform'}],
                              'preferences': {'cooldown_period': 0}})
        for name in ['search-text', 'search-unsupported', 'search-compat']:
            providers.append({'provider': name, 'engine': 'gemini', 'base_url': base+'/'+name+'/v1beta',
                              'api': 'fixture-provider', 'model': [{'search': 'gemini-search'}],
                              'preferences': {'cooldown_period': 300}})
        providers.append({'provider': 'search-chat', 'engine': 'gpt', 'base_url': base+'/v1/chat/completions',
                          'api': 'fixture-provider', 'model': ['gemini-search']})
        keys = [{'api':'fixture-client','model':['all'],'preferences':{'AUTO_RETRY':False}},
                {'api':'gemini-failover','model':['chat-gemini-primary/*','chat-gemini-fallback/*']},
                {'api':'platform-retry','model':['platform-limited/*','platform-fallback/*']},
                {'api':'platform-no-retry','model':['platform-limited/*','platform-fallback/*'], 'preferences':{'AUTO_RETRY':False}},
                {'api':'platform-exhausted','model':['platform-limited/*','platform-also-limited/*']},
                {'api':'gemini-search','model':['search-text/*','search-chat/*','search-unsupported/*','search-compat/*']}]
        (root/'config.json').write_text(json.dumps({'providers':providers,'api_keys':keys,'preferences':{'unknown_upstream_400_retries':1}}))
        env={k:v for k,v in os.environ.items() if not k.startswith(('FACTS_','UNI_API_CONTROL_RESTORE_','OTEL_','FUGUE_OTEL_')) and k!='CONFIG_URL'}
        env.update(PORT=str(port),DISABLE_DATABASE='true',UNI_API_CONFIG_PATH=str(root/'config.json'),RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root/'snapshot.json'),UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root/'ledger'),RUST_REQUEST_SPOOL_DIRECTORY=str(root/'spool'),RUST_REQUEST_SPOOL_DISK_RESERVE_BPS='0',RUST_REQUEST_SPOOL_INODE_RESERVE_BPS='0',NO_PROXY='127.0.0.1,localhost',PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD='1000')
        def call(path,body=None,auth='header',extra=None):
            headers={'Content-Type':'application/json'}
            if auth=='header': headers['x-goog-api-key']='fixture-client'
            elif auth=='bearer': headers['Authorization']='Bearer fixture-client'
            elif auth=='query': path+=('&' if '?' in path else '?')+'key=fixture-client'
            headers.update(extra or {})
            conn=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
            try:
                conn.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),headers)
                res=conn.getresponse(); raw=res.read(); return res.status,dict(res.getheaders()),raw
            finally: conn.close()
        def decode(raw): return [json.loads(line[5:]) for line in raw.decode().splitlines() if line.startswith('data:')]
        with (root/'gateway.log').open('w+') as log:
            process=subprocess.Popen([str(binary)],cwd=root,env=env,stdout=log,stderr=log)
            try:
                for _ in range(160):
                    try:
                        if call('/healthz')[0]==200: break
                    except OSError: pass
                    time.sleep(.05)
                body={'contents':[{'role':'user','parts':[{'text':'hello'}]}]}
                client_ids = {'session_id': 'session', 'thread_id': 'thread',
                              'x-codex-installation-id': 'install', 'x-codex-window-id': 'window'}
                for version, action in [('v1beta', 'generateContent'), ('v1', 'streamGenerateContent?alt=sse')]:
                    for name in ['public-model', 'chat', 'claude', 'gemini']:
                        path = f'/{version}/models/{name}:{action}'
                        upstream.hits.clear()
                        status, _, raw = call(path, {**body, 'model': name, 'client_metadata': client_ids,
                                                     'generationConfig': {'maxOutputTokens': 16}})
                        assert status == 200 and len(upstream.hits) == 1, (name, status, raw)
                        wire = upstream.hits[0][1]
                        assert 'client_metadata' not in wire
                        if name == 'public-model':
                            assert wire['model'] == 'actual-model' and wire['max_output_tokens'] == 16, wire
                        elif name in ('chat', 'claude'):
                            assert wire['model'] == name and wire['max_tokens'] == 16, wire
                        else:
                            assert 'model' not in wire and wire['contents'] == body['contents'], wire
                            assert wire['generationConfig']['maxOutputTokens'] == 16
                        upstream.hits.clear()
                        for mismatch in ['actual-model', name + ' ', None, 7]:
                            status, _, raw = call(path, {**body, 'model': mismatch})
                            assert status == 400 and json.loads(raw)['error']['status'] == 'INVALID_ARGUMENT', raw
                            assert not upstream.hits
                # Unknown client fields still require a native provider.
                mixed = {**body, 'client_metadata': {**client_ids, 'other': 'keep'}}
                status, _, _ = call('/v1beta/models/chat:generateContent', mixed)
                assert status == 400 and not upstream.hits
                status, _, _ = call('/v1beta/models/gemini:generateContent', mixed)
                assert status == 200 and upstream.hits[-1][1]['client_metadata'] == mixed['client_metadata']
                status, _, _ = call('/v1/responses', {'model': 'responses', 'input': 'hello',
                                                       'client_metadata': client_ids}, 'bearer')
                assert status == 200 and upstream.hits[-1][1]['client_metadata'] == client_ids
                search_headers = {'Authorization': 'Bearer gemini-search'}
                search_path = '/v1beta/models/gemini-search:generateContent'
                strict = search_path + '?requireGrounding=true'
                search_body = {**body, 'tools': [{'googleSearch': {}}]}
                upstream.hits.clear()
                status, _, raw = call(strict, body, 'none', search_headers)
                assert status == 400 and not upstream.hits, (status, raw, upstream.hits)
                status, _, raw = call(strict, search_body, 'none', search_headers)
                assert status == 200 and b'https://example.com/source' in raw, (status, raw)
                assert [path.split('/')[1] for path, _, _ in upstream.hits] == [
                    'search-text', 'search-unsupported', 'search-compat',
                ], upstream.hits
                assert all('/models/search:generateContent' in path and 'requireGrounding' not in path
                           and wire['tools'] == search_body['tools'] for path, wire, _ in upstream.hits)
                upstream.hits.clear()
                status, _, raw = call(search_path, body, 'none', search_headers)
                assert status == 200 and b'grounding_metadata' not in raw, (status, raw)
                assert [path.split('/')[1] for path, _, _ in upstream.hits] == ['search-text'], upstream.hits
                for stream in (False, True):
                    upstream.hits.clear()
                    payload = {'model': 'gemini-search', 'stream': stream, 'web_search_options': {},
                               'messages': [{'role': 'user', 'content': 'hello'}]}
                    status, _, raw = call('/v1/chat/completions', payload, 'none', search_headers)
                    assert status == 200, (status, raw)
                    frames = ([json.loads(line[5:]) for line in raw.decode().splitlines()
                               if line.startswith('data:') and line[5:].strip() != '[DONE]']
                              if stream else [json.loads(raw)])
                    choice = next(choice for frame in frames for choice in frame.get('choices', []))
                    message = choice['delta' if stream else 'message']
                    assert message['content'] == 'hello' and message['annotations'] == [{
                        'type': 'url_citation', 'url_citation': {
                            'url': 'https://example.com/source', 'title': 'Fixture', 'start_index': 0, 'end_index': 5,
                        },
                    }], message
                    assert [path.split('/')[1] for path, _, _ in upstream.hits] == [
                        'search-text', 'search-unsupported', 'search-compat',
                    ], upstream.hits
                    assert all(':generateContent' in path and 'web_search_options' not in wire
                               and wire['tools'] == search_body['tools'] for path, wire, _ in upstream.hits)
                print('Gemini search passed: unsupported protocol and tool, text-only failover, compatible links, and ordinary routing')
                verify_image_data_urls(call, upstream)
                verify_chat_mp4(call, upstream, base)
                for stream in (False, True):
                    for mode, (_, expected_status, finish) in GEMINI_CHAT_CASES.items():
                        payload = {'model': 'gemini', 'messages': [{'role': 'user', 'content': mode}], 'stream': stream}
                        if mode in ('tool-stop', 'tool-with-text'):
                            payload['tools'] = [{'type': 'function', 'function': {'name': 'lookup'}}]
                            payload['tool_choice'] = 'required'
                            payload['messages'] += [
                                {'role': 'assistant', 'tool_calls': [
                                    {'id': 'prior-call', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}]},
                                {'role': 'tool', 'tool_call_id': 'prior-call', 'content': 'prior tool result'},
                                {'role': 'user', 'content': 'Look up the next item'},
                            ]
                        if stream:
                            payload['stream_options'] = {'include_usage': True}
                        status, _, raw = call('/v1/chat/completions', payload, 'bearer')
                        assert status == expected_status, (mode, stream, status, raw)
                        if status != 200:
                            assert json.loads(raw).get('error') and b'"choices"' not in raw, (mode, stream, raw)
                            if mode == 'blocked-prompt':
                                assert b'SAFETY' in raw and b'do not echo' not in raw, raw
                            continue
                        frames = ([json.loads(line[5:]) for line in raw.decode().splitlines()
                                   if line.startswith('data:') and line[5:].strip() != '[DONE]']
                                  if stream else [json.loads(raw)])
                        choices = [choice for frame in frames for choice in frame.get('choices', [])]
                        assert [c['finish_reason'] for c in choices if c.get('finish_reason')] == [finish], (mode, choices)
                        usage = [f['usage'] for f in frames if f.get('usage') is not None]
                        if mode in ('tool-stop', 'tool-with-text'):
                            calls = [call for c in choices for call in c.get('delta' if stream else 'message', {}).get('tool_calls', [])]
                            assert len(calls) == 1 and calls[0]['function']['name'] == 'lookup', calls
                            assert json.loads(calls[0]['function']['arguments']) == {'term': 'fixture'}, calls
                            assert usage[-1]['total_tokens'] == 120, usage
                        else:
                            assert not usage, (mode, stream, usage)
                        if mode == 'image-without-text':
                            assert b'data:image/png;base64,iVBORw0KGgo=' in raw, raw
                for stream in (False, True):
                    for mode, expected, paths in [('empty-stop', 200, ['primary', 'fallback']),
                                                  ('undeclared-search', 200, ['primary', 'fallback']),
                                                  ('blocked-prompt', 400, ['primary'])]:
                        upstream.hits.clear()
                        payload = {'model': 'gemini-failover', 'messages': [{'role': 'user', 'content': mode}], 'stream': stream}
                        status, _, raw = call('/v1/chat/completions', payload, 'none',
                                              extra={'Authorization': 'Bearer gemini-failover'})
                        assert status == expected, (mode, stream, status, raw)
                        assert [path.split('/')[1] for path, _, _ in upstream.hits] == paths, upstream.hits
                        if mode in ('empty-stop', 'undeclared-search'):
                            assert b'fallback completed' in raw, raw
                    path = '/v1beta/models/gemini:' + ('streamGenerateContent?alt=sse' if stream else 'generateContent')
                    status, _, raw = call(path, {'contents': [{'parts': [{'text': 'blocked-prompt'}]}]})
                    assert status == 200 and b'"blockReason":"SAFETY"' in raw, (stream, status, raw)
                print(f'Gemini Chat response outcome matrix passed: {2 * (len(GEMINI_CHAT_CASES) + 4)} cases')
                invalid_native = (
                    'empty-object', 'empty-candidates', 'empty-stop', 'usage-only',
                    'empty-stop-with-usage', 'metadata-only-part', 'nameless-tool',
                )
                valid_native = (
                    'zero-text', 'later-candidate', 'tool-stop', 'image-without-text', 'file-output',
                    'code-output', 'blocked-prompt', 'empty-filtered-candidate',
                    'empty-truncated-candidate', 'text-without-usage',
                )
                for version, action in (
                    ('v1beta', 'generateContent'),
                    ('v1beta', 'streamGenerateContent?alt=sse'),
                    ('v1', 'streamGenerateContent'),
                ):
                    stream = action.startswith('stream')
                    for mode in invalid_native + valid_native:
                        upstream.hits.clear()
                        payload = {'contents': [{'parts': [{'text': mode}]}]}
                        status, _, raw = call(f'/{version}/models/gemini-failover:{action}', payload, 'none',
                                              extra={'Authorization': 'Bearer gemini-failover'})
                        assert status == 200, (action, mode, status, raw)
                        paths = [path.split('/')[1] for path, _, _ in upstream.hits]
                        if mode in invalid_native:
                            assert paths == ['primary', 'fallback'] and b'fallback completed' in raw, (mode, paths, raw)
                            upstream.hits.clear()
                            status, _, raw = call(f'/{version}/models/gemini:{action}', payload)
                            assert status == 502 and json.loads(raw)['error']['code'] == 502, (action, mode, status, raw)
                            assert len(upstream.hits) == 1, upstream.hits
                            continue
                        assert paths == ['primary'], (mode, paths)
                        frames = (decode(raw) if '?alt=sse' in action else
                                  (json.loads(raw) if stream else [json.loads(raw)]))
                        if stream and mode == 'tool-stop':
                            assert any(TOOL_PART in c.get('content', {}).get('parts', [])
                                       for frame in frames for c in frame.get('candidates', [])), frames
                        else:
                            expected = (GEMINI_NATIVE_CASES if mode in GEMINI_NATIVE_CASES else GEMINI_CHAT_CASES)[mode]
                            assert frames[-1] == (expected if mode in GEMINI_NATIVE_CASES else expected[0]), (action, mode, frames)
                    print(f'Gemini {version} {action} output validation passed')
                for model in ['gemini','responses','codex','claude','chat']:
                    for version in ['v1beta','v1']:
                        for action,suffix in [('generateContent',''),('streamGenerateContent','?alt=sse'),('streamGenerateContent','')]:
                            status,headers,raw=call(f'/{version}/models/{model}:{action}{suffix}',body)
                            assert status==200,(model,action,status,raw)
                            frames=decode(raw) if suffix else (json.loads(raw) if action.startswith('stream') else [json.loads(raw)])
                            assert any(f.get('candidates') for f in frames),(model,frames)
                            assert not any(f.get('error') for f in frames),(model,frames)
                            usage=[f['usageMetadata'] for f in frames if 'usageMetadata' in f][-1]
                            assert usage['promptTokenCount']==100 and usage['candidatesTokenCount']+usage.get('thoughtsTokenCount',0)==20,(model,usage)
                            assert usage['cachedContentTokenCount']==60,(model,usage)
                            if model=='gemini': assert frames[-1]['extraNativeField']=={'untouched':True}
                thinking_history = {
                    'contents': [
                        {'role': 'user', 'parts': [{'text': 'Look up a result'}]},
                        {'role': 'model', 'parts': [TOOL_PART]},
                        {'role': 'user', 'parts': [{'functionResponse': {
                            'id': 'native-lookup', 'name': 'lookup', 'response': {'value': 42}}}]},
                    ],
                    'generationConfig': {'thinkingConfig': {'thinkingLevel': 'HIGH'}},
                }
                for model in ['gemini', 'codex', 'chat']:
                    upstream.hits.clear()
                    path = f'/v1/models/{model}:streamGenerateContent?alt=sse'
                    status, _, raw = call(path, thinking_history)
                    assert status == 200 and not any(f.get('error') for f in decode(raw)), (status, raw)
                    assert len(upstream.hits) == 1, upstream.hits
                    wire = upstream.hits[0][1]
                    if model == 'gemini':
                        assert wire == thinking_history, wire
                    elif model == 'codex':
                        assert wire['reasoning'] == {'effort': 'high'}, wire
                        assert [i.get('type', i.get('role')) for i in wire['input']] == [
                            'user', 'function_call', 'function_call_output'], wire
                    else:
                        assert wire['reasoning_effort'] == 'high', wire
                        assistant = wire['messages'][1]
                        assert 'content' not in assistant and assistant['tool_calls'][0]['id'] == 'native-lookup', wire
                for auth in ['query','bearer']:
                    assert call('/v1beta/models/chat:generateContent',body,auth)[0]==200
                assert call('/v1beta/models/chat:generateContent',body,'none')[0] in [401,403]
                assert call('/v1beta/models/gemini:countTokens',body)[0]==200
                assert call('/v1beta/models/vertex:countTokens',body)[0]==200
                assert call('/v1beta/models/chat:countTokens',body)[0]>=400
                status,_,raw=call('/v1beta/models',auth='query'); assert status==200 and any(m['name']=='models/responses' for m in json.loads(raw)['models'])
                status,_,raw=call('/v1beta/models/chat:streamGenerateContent?alt=sse',body,extra={'Idempotency-Key':'native-fixture'}); assert status==200 and decode(raw)[-1]['usageMetadata']['totalTokenCount']==120
                status,_,raw=call('/v1beta/models/tool:streamGenerateContent?alt=sse',body)
                calls=[p['functionCall'] for f in decode(raw) for c in f.get('candidates',[]) for p in c['content']['parts'] if 'functionCall' in p]
                assert calls==[{'id':'call_fixture','name':'weather','args':{'city':'Paris'}}],calls
                status,_,raw=call('/v1beta/models/broken:streamGenerateContent?alt=sse',body)
                assert status==200 and decode(raw)[-1].get('error'),raw
                status,_,raw=call('/v1beta/models/error:streamGenerateContent?alt=sse',body)
                assert status>=400,(status,raw)
                for streaming in [False,True]:
                    status,_,raw=call('/v1/responses',{'model':'gemini','input':'hello','stream':streaming},'bearer')
                    assert status==200,(status,raw)
                    response=decode(raw)[-1]['response'] if streaming else json.loads(raw)
                    assert response['usage']['input_tokens']==100 and response['usage']['output_tokens']==20,response
                    assert response['usage']['input_tokens_details']['cached_tokens']==60,response
                companion_output = {
                    'type': 'function_call_output', 'id': 'fco_fixture', 'name': 'codex_apps_open_page',
                    'namespace': 'agent', 'output': 'companion event',
                    'internal_chat_message_metadata_passthrough': {'turn_id': 'fixture'},
                }
                desktop_output = dict(companion_output, id='fco_desktop_fixture',
                                      namespace='codex_app', name='create_thread',
                                      output='desktop thread notification')
                paired_history = [
                    {'role': 'user', 'content': 'Look up a result'},
                    {'type': 'function_call', 'name': 'lookup', 'call_id': 'call_fixture',
                     'arguments': '{}'},
                    {'type': 'function_call_output', 'call_id': 'call_fixture', 'output': 'paired result'},
                    {'role': 'user', 'content': 'Continue'},
                ]
                with_sideband = paired_history[:-1] + [
                    companion_output,
                    dict(companion_output, id='fco_fixture_2', name='codex_apps_selected_page_part_1_of_1'),
                ] + paired_history[-1:]
                for model in ['gemini', 'openrouter', 'responses']:
                    wires = []
                    for history in [paired_history, with_sideband, paired_history + [desktop_output]]:
                        upstream.hits.clear()
                        status, _, raw = call('/v1/responses', {
                            'model': model, 'input': history, 'stream': True,
                        }, 'bearer')
                        assert status == 200 and decode(raw)[-1]['type'] == 'response.completed', (model, status, raw)
                        assert len(upstream.hits) == 1, upstream.hits
                        wires.append(upstream.hits[0][1])
                    assert 'paired result' in json.dumps(wires[1]), (model, wires[1])
                    assert 'paired result' in json.dumps(wires[2]), (model, wires[2])
                    if model == 'responses':
                        assert 'companion event' in json.dumps(wires[1]), wires[1]
                        assert 'desktop thread notification' in json.dumps(wires[2]), wires[2]
                    else:
                        assert wires[0] == wires[1] == wires[2], (model, wires)
                for streaming in [False, True]:
                    # The desktop can append its notification before any model tool call.
                    upstream.hits.clear()
                    status, _, raw = call('/v1/responses', {
                        'model': 'gemini', 'input': [paired_history[0], desktop_output], 'stream': streaming,
                    }, 'bearer')
                    assert status == 200, (status, raw)
                    assert len(upstream.hits) == 1, upstream.hits
                    assert upstream.hits[0][1]['contents'] == [
                        {'role': 'user', 'parts': [{'text': 'Look up a result'}]},
                    ], upstream.hits
                for bad_result in [
                    {'type': 'function_call_output', 'output': 'ordinary malformed result'},
                    dict(companion_output, call_id='unmatched_fixture'),
                    dict(companion_output, namespace='ordinary'),
                    dict(desktop_output, call_id='unmatched_fixture'),
                    dict(desktop_output, call_id=None),
                    dict(desktop_output, name='unrecognized_tool'),
                    dict(desktop_output, internal_chat_message_metadata_passthrough=None),
                ]:
                    upstream.hits.clear()
                    status, _, raw = call('/v1/responses', {
                        'model': 'gemini', 'input': paired_history[:-1] + [bad_result] + paired_history[-1:],
                    }, 'bearer')
                    assert status == 400 and json.loads(raw)['error']['code'] == 'gemini_tool_history', (status, raw)
                    assert not upstream.hits, upstream.hits
                print('Responses companion history compatibility passed for Gemini, OpenRouter and native Responses')
                resize_notice = (
                    '<image_resize_notice>\n'
                    'Image 1 of 1 in the preceding tool output was resized from 390x2893 to 276x2048 pixels.\n'
                    '</image_resize_notice>'
                )
                parallel_history = paired_history[:-1] + [
                    {'type': 'function_call', 'name': 'lookup', 'call_id': 'call_image',
                     'arguments': '{}'},
                    {'type': 'function_call', 'name': 'lookup', 'call_id': 'call_next',
                     'arguments': '{}'},
                    {'type': 'function_call_output', 'call_id': 'call_image', 'output': 'image result'},
                    {'type': 'function_call_output', 'call_id': 'call_next', 'output': 'next result'},
                ] + paired_history[-1:]
                with_resize_notice = parallel_history[:4] + [
                    {'type': 'reasoning', 'summary': []},
                    *parallel_history[4:6],
                    {'role': 'developer', 'content': [{'type': 'input_text', 'text': resize_notice}]},
                    companion_output,
                    *parallel_history[6:],
                ]
                wires = []
                for history in [parallel_history, with_resize_notice]:
                    upstream.hits.clear()
                    status, _, raw = call('/v1/responses', {
                        'model': 'gemini', 'input': history, 'stream': True,
                    }, 'bearer')
                    assert status == 200 and decode(raw)[-1]['type'] == 'response.completed', (status, raw)
                    assert len(upstream.hits) == 1, upstream.hits
                    wires.append(upstream.hits[0][1])
                before, after = wires
                assert before['contents'][:3] == after['contents'][:3], wires
                results = after['contents'][4]['parts']
                assert [part['functionResponse']['id'] for part in results] == ['call_image', 'call_next'], results
                assert results[0]['functionResponse']['response'].pop('image_resize_notice') == resize_notice
                assert before == after, wires
                upstream.hits.clear()
                arbitrary_developer = dict(with_resize_notice[7], content='Arbitrary developer instruction')
                status, _, raw = call('/v1/responses', {
                    'model': 'gemini', 'input': with_resize_notice[:7] + [arbitrary_developer] + with_resize_notice[8:],
                }, 'bearer')
                assert status == 400 and json.loads(raw)['error']['code'] == 'gemini_tool_history', (status, raw)
                assert not upstream.hits, upstream.hits
                print('Gemini parallel tool batches preserve image-resize notices and the prior wire prefix')
                for streaming in [False, True]:
                    status,_,raw=call('/v1/responses',{'model':'gemini','input':'truncated','stream':streaming},'bearer')
                    response=decode(raw)[-1]['response'] if streaming else json.loads(raw)
                    assert status==200 and response['status']=='incomplete' and response['incomplete_details']['reason']=='max_output_tokens',response
                status,_,raw=call('/v1/responses',{'model':'gemini','input':'late-usage','stream':True},'bearer')
                assert decode(raw)[-1]['response']['usage']['input_tokens_details']['cached_tokens']==60,raw
                for marker in ['json-error','late-error']:
                    payload={'contents':[{'parts':[{'text':marker}]}]}
                    endpoint='streamGenerateContent?alt=sse' if marker=='late-error' else 'generateContent'
                    status,_,raw=call('/v1beta/models/gemini:'+endpoint,payload)
                    assert (status>=400 if marker=='json-error' else decode(raw)[-1].get('error')),raw
                platform_cases = 0
                for version in ['v1beta', 'v1']:
                    for action in ['generateContent', 'streamGenerateContent?alt=sse', 'countTokens']:
                        for key, expected, hits in [
                            ('platform-retry', 200, ['limited', 'fallback']),
                            ('platform-no-retry', 200, ['limited', 'fallback']),
                            ('platform-exhausted', 400, ['limited', 'also-limited']),
                        ]:
                            upstream.hits.clear()
                            status, _, raw = call(f'/{version}/models/platform:{action}', body,
                                                  extra={'x-goog-api-key':key})
                            actual = [path.split('/models/platform-',1)[1].split(':',1)[0] for path,_,_ in upstream.hits]
                            assert status == expected and actual == hits, (version,action,key,status,raw,actual)
                            if expected == 200:
                                assert b'API key group' not in raw, raw
                            platform_cases += 1
                        upstream.platform_error = {'code':400,'message':'Missing required parameter: contents','status':'INVALID_ARGUMENT'}
                        upstream.hits.clear()
                        status, _, raw = call(f'/{version}/models/platform:{action}', body,
                                              extra={'x-goog-api-key':'platform-retry'})
                        assert status == 200 and len(upstream.hits) == 2, (status,raw,upstream.hits)
                        upstream.platform_error = {'code':400,'message':'API key group platform is not gemini','status':'INVALID_ARGUMENT'}
                        platform_cases += 1
                print(f'Gemini platform-mismatch retry matrix passed: {platform_cases} cases')
                # The incident enters as Chat and is converted to Gemini wire.
                # A generic relay 400 must retry that same wire body unchanged.
                chinese_error = {'error': {'message':'上游错误', 'type':'upstream_error',
                                           'param':'', 'code':'upstream_error'}}
                chinese_cases = 0
                for path, payload in [
                    ('/v1/chat/completions', {'model':'platform','messages':[{'role':'user','content':'hello'}]}),
                    ('/v1/responses', {'model':'platform','input':'hello'}),
                    ('/v1beta/models/platform:generateContent', body),
                    ('/v1beta/models/platform:streamGenerateContent?alt=sse', body),
                ]:
                    for key, expected, hits in [
                        ('platform-retry',200,['limited','fallback']),
                        ('platform-no-retry',200,['limited','fallback']),
                        ('platform-exhausted',400,['limited','also-limited']),
                    ]:
                        upstream.platform_error = chinese_error
                        upstream.hits.clear()
                        status, _, raw = call(path,payload,'bearer',{'Authorization':'Bearer '+key})
                        actual = [p.split('/models/platform-',1)[1].split(':',1)[0] for p,_,_ in upstream.hits]
                        assert status == expected and actual == hits, (path,key,status,raw,actual)
                        assert all(sent == upstream.hits[0][1] for _,sent,_ in upstream.hits), 'fallback mutated Gemini wire'
                        chinese_cases += 1
                    for field,value in [('param','contents'),('code','invalid_type')]:
                        upstream.platform_error = {'error':{**chinese_error['error'],field:value}}
                        upstream.hits.clear()
                        status, _, raw = call(path,payload,'bearer',{'Authorization':'Bearer platform-retry'})
                        assert status == 200 and len(upstream.hits) == 2, (path,status,raw)
                        chinese_cases += 1
                print(f'Gemini Chinese upstream-error matrix passed: {chinese_cases} cases')
                assert all('fixture-client' not in path and headers.get('X-Goog-Api-Key') is None for path,_,headers in upstream.hits)
                print('Gemini HTTP matrix passed: 30 generation combinations, auth, catalog, countTokens, idempotency, tools, failures, Responses reverse conversion')
            except Exception:
                log.flush(); log.seek(0); print(log.read()[-7000:]); raise
            finally:
                process.terminate(); process.wait(timeout=10); upstream.shutdown(); upstream.server_close()

if __name__=='__main__': verify(Path(sys.argv[1]).resolve())
