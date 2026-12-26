"""Offline Responses -> Chat image fidelity, frame limits and retry isolation."""
import base64
import http.client
import json
import random
import struct
import time
import zlib

from request_contract_fixture import Peer, completed, event, gateway
from verify_dispatch_timing import get_json


MODEL = "gpt-image-2.5"
original = Peer.do_POST


def png(side):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rng = random.Random(123)
    raw = b"".join(b"\0" + rng.randbytes(side) for _ in range(side))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def configure(config):
    for provider in config["providers"]:
        provider["model"] = [MODEL]
        provider["preferences"]["cooldown_period"] = 45
    config["api_keys"][0]["preferences"]["AUTO_RETRY"] = 1


def serve(self):
    if not self.path.endswith("/v1/responses"):
        return original(self)
    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
    assert body["model"] == MODEL
    role = self.path.split("/")[1]
    self.server.hits.append(role)
    prefix, output = self.server.scenario if role == "first" else ([], completed(role)["output"])
    response = dict(completed(role), model=MODEL, output=output)
    if body.get("stream"):
        data = b"".join([event("response.created", response=dict(response, output=[], status="in_progress")),
                         *prefix, event("response.completed", response=response)])
        mime = "text/event-stream"
    else:
        data = json.dumps(response).encode()
        mime = "application/json"
    self.send_response(200)
    self.send_header("Content-Type", mime)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    try:
        for start in range(0, len(data), 16384):
            self.wfile.write(data[start:start + 16384])
            if start == 1024 * 1024:
                time.sleep(.025)
    except (BrokenPipeError, ConnectionResetError):
        pass


Peer.do_POST = serve


def call(peer, name, prefix, output, expected, *, stream=True, native=False, failure=None, retry=False):
    peer.scenario = prefix, output
    before = len(peer.hits)
    payload = {"model": MODEL, "stream": stream,
               "input" if native else "messages": [{"role": "user", "content": "offline fixture"}]}
    conn = http.client.HTTPConnection("127.0.0.1", peer.port, timeout=30)
    conn.request("POST", "/v1/responses" if native else "/v1/chat/completions", json.dumps(payload),
                 {"Content-Type": "application/json", "Authorization": "Bearer fixture-key", "X-Request-ID": name})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    assert response.status == 200, (name, response.status, len(data))
    assert peer.hits[before:] == (["first", "fallback"] if retry else ["first"]), (name, peer.hits[before:])
    if native:
        assert b"response.completed" in data and expected.encode() in data
    elif stream:
        lines = [line[5:].strip() for line in data.splitlines() if line.startswith(b"data:")]
        assert max(map(len, lines)) < 128 * 1024, name
        chunks = [json.loads(line) for line in lines if line != b"[DONE]"]
        text = "".join(choice["delta"].get("content") or "" for c in chunks for choice in c.get("choices", []))
        assert text == expected, (name, len(text), len(expected))
        if failure and not retry:
            assert b"[DONE]" not in lines and chunks[-1].get("error"), name
        else:
            assert lines.count(b"[DONE]") == 1 and lines[-1] == b"[DONE]", name
            assert sum(c.get("usage", {}).get("total_tokens") == 2 for c in chunks if c.get("usage")) == 1
            assert not any(c.get("error") for c in chunks)
    else:
        result = json.loads(data)
        assert result["choices"][0]["message"]["content"] == expected, name
        assert result["usage"]["total_tokens"] == 2
    if failure:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            facts = [f for f in peer.facts if f.get("request_id") == name]
            if any(f.get("kind") == "request" for f in facts):
                break
            time.sleep(.05)
        reasons = [f.get("failure_reason") for f in facts if f.get("kind") == "attempt"]
        assert failure in reasons, (name, reasons)
        assert not any(f.get("stage") == "cooldown_started" for f in facts)
    assert get_json(peer.port, "/v1/observability/runtime")["response_buffers"]["memory_bytes"] == 0


def delta(text):
    return event("response.output_text.delta", item_id="msg", output_index=0, content_index=0, delta=text)


def done(item, index=0):
    return event("response.output_item.done", item=item, output_index=index)


b64 = base64.b64encode(png(1024)).decode()
assert len(b64) > 1024 * 1024
image = dict(id="ig_1", type="image_generation_call", status="completed", result=b64)
url = "data:image/png;base64," + b64
markdown = "\n![image](" + url + ")"
message = dict(id="msg", type="message", role="assistant", content=[dict(type="output_text", text=url)])
preview = event("response.image_generation_call.partial_image", item_id="ig_1", output_index=0,
                partial_image_b64=b64, partial_image_index=0)
with gateway("images", engine="codex", configure=configure) as (_, peer):
    call(peer, "large-delta", [delta(url), done(message)], [message], url)
    call(peer, "large-tail", [delta(url[:32]), delta(url[32:]), done(message)], [message], url)
    call(peer, "final-text", [], [message], url)
    call(peer, "preview", [preview, done(image)], [image], markdown)
    call(peer, "image-only", [], [image], markdown)
    call(peer, "nonstream", [done(image)], [image], markdown, stream=False)
    call(peer, "native", [done(image)], [image], b64, native=True)
    second = dict(image, id="ig_2", result="YWJj", output_format="webp")
    call(peer, "mixed", [delta(url), done(image, 1)], [message, image, second],
         url + markdown + "\n![image](data:image/webp;base64,YWJj)")
    call(peer, "utf8", [delta("x" * 65535 + "图")], [], "x" * 65535 + "图")
    call(peer, "preview-only", [preview], [], "OK", retry=True)

for label, env, before, after in [
    ("frame", {"RUST_RESPONSES_MAX_EVENT_BYTES": "1024"},
     "responses_precommit_event_byte_limit", "responses_stream_event_byte_limit"),
    ("pool", {"RUST_RESPONSE_POOL_BYTES": "65536"},
     "responses_precommit_resource_limit", "responses_stream_resource_limit"),
]:
    with gateway(label, engine="codex", configure=configure, runtime_env=env) as (_, peer):
        call(peer, label + "-before", [done(image)], [image], "OK", failure=before, retry=True)
        call(peer, label + "-after", [delta("first"), done(image, 1)], [image], "first", failure=after)
        call(peer, label + "-next", [delta("OK")], [], "OK")
        counts = get_json(peer.port, "/v1/observability/runtime")["response_buffers"]
        assert counts["byte_limit"] == 0
        assert counts["event_byte_limit" if label == "frame" else "resource_denied"] == 2, counts

print("Responses Chat image fidelity, bounded frames and local retry isolation passed")
