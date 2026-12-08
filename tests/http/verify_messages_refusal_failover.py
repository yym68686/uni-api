"""Offline HTTP regression: native streaming /v1/messages pre-output refusal failover."""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from verify_dispatch_timing import free_port
from fact_sink import accept_facts


def sse_bytes(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, separators=(",", ":"))}\n\n" for e in events).encode()


def refusal_events(msg_id, category="cyber"):
    return [
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [],
                "stop_reason": None,
                "usage": {
                    "input_tokens": 10,
                    "cache_read_input_tokens": 100,
                    "cache_creation_input_tokens": 50,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 20,
                        "ephemeral_1h_input_tokens": 30,
                    },
                    "output_tokens": 0,
                },
            },
        },
        {"type": "ping"},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": category},
            },
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]


def tool_use_events(msg_id):
    return [
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [],
                "stop_reason": None,
                "usage": {
                    "input_tokens": 12,
                    "cache_read_input_tokens": 80,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 0,
                },
            },
        },
        {"type": "ping"},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_b_1",
                "name": "bash",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{\"cmd\":\"pwd\"}"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    ]


def post_output_refusal_events(msg_id):
    return [
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 5, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Sorry, I cannot do that."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_details": {"type": "refusal", "category": "policy"},
            },
            "usage": {"output_tokens": 6},
        },
        {"type": "message_stop"},
    ]


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path == "/facts":
            return accept_facts(self, self.server.facts)
        raw_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.loads(raw_body)
        self.server.hits.append(
            {
                "payload": payload,
                "beta": self.headers.get("anthropic-beta"),
                "stream": payload.get("stream"),
            }
        )
        mode = self.server.mode
        if callable(mode):
            mode = mode(payload, self.server.hits)

        if mode == "drop_before_commit":
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse_bytes(tool_use_events("msg_b_truncated")[:2]))
            self.wfile.flush()
            return

        if mode == "drop_after_commit":
            self.close_connection = True
            partial = sse_bytes(tool_use_events("msg_b_partial")[:4])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Client-Request-Id", f"cid-{self.server.name}-{len(self.server.hits)}")
            self.send_header("Content-Length", str(len(partial) + 128))
            self.end_headers()
            self.wfile.write(partial)
            self.wfile.flush()
            time.sleep(0.15)
            return

        if mode == "http_400":
            err = json.dumps({"error": {"type": "invalid_request_error", "message": "bad beta"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        if mode == "http_502":
            err = json.dumps({"error": {"message": "upstream down"}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        if mode == "refusal":
            body = sse_bytes(refusal_events(f"msg_refusal_{self.server.name}"))
        elif mode == "post_output_refusal":
            body = sse_bytes(post_output_refusal_events(f"msg_post_{self.server.name}"))
        elif mode == "tool_use":
            body = sse_bytes(tool_use_events(f"msg_tool_{self.server.name}"))
        else:
            raise AssertionError(f"unexpected mode: {mode}")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("X-Upstream-Provider", self.server.name)
        self.send_header("X-Client-Request-Id", f"cid-{self.server.name}-{len(self.server.hits)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_upstream(name, mode="tool_use"):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server.name = name
    server.mode = mode
    server.hits = []
    server.facts = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def send_messages(port, payload, key="retry-on", extra_headers=None):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "anthropic-beta": "interleaved-thinking-2025-05-14",
    }
    if extra_headers:
        headers.update(extra_headers)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/v1/messages", json.dumps(payload), headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, dict(resp.getheaders()), raw
    finally:
        conn.close()


def wait_for_health(port):
    for _ in range(50):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            conn.request("GET", "/healthz")
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                conn.close()
                return
            conn.close()
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError("gateway failed healthz")


def wait_for_facts(sink, predicate, timeout=6.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate(list(sink.facts)):
            return list(sink.facts)
        time.sleep(0.15)
    return list(sink.facts)


def main(binary):
    prov_a = start_upstream("prov-a", "refusal")
    prov_diff = start_upstream("prov-diff", "tool_use")
    prov_b = start_upstream("prov-b", "tool_use")
    fact_sink = start_upstream("facts")

    with tempfile.TemporaryDirectory(prefix="messages-refusal-failover-") as tmp:
        root = Path(tmp)
        port = free_port()
        providers = [
            {
                "provider": "prov-a",
                "engine": "claude",
                "base_url": f"http://127.0.0.1:{prov_a.server_port}/v1/messages",
                "api": "key-a",
                "model": [{"claude-opus-4-6": "claude-alias"}],
                "preferences": {"cooldown_period": 60},
            },
            {
                "provider": "prov-diff",
                "engine": "claude",
                "base_url": f"http://127.0.0.1:{prov_diff.server_port}/v1/messages",
                "api": "key-diff",
                "model": [{"claude-sonnet-4-6": "claude-alias"}],
                "preferences": {"cooldown_period": 60},
            },
            {
                "provider": "prov-b",
                "engine": "claude",
                "base_url": f"http://127.0.0.1:{prov_b.server_port}/v1/messages",
                "api": "key-b",
                "model": [{"claude-opus-4-6": "claude-alias"}],
                "preferences": {"cooldown_period": 0},
            },
        ]
        config = {
            "providers": providers,
            "api_keys": [
                {
                    "api": "retry-on",
                    "role": "admin",
                    "model": ["prov-a/*", "prov-diff/*", "prov-b/*"],
                    "preferences": {
                        "AUTO_RETRY": True,
                        "SCHEDULING_ALGORITHM": "fixed_priority",
                    },
                },
                {
                    "api": "retry-off",
                    "model": ["prov-a/*", "prov-b/*"],
                    "preferences": {
                        "AUTO_RETRY": False,
                        "SCHEDULING_ALGORITHM": "fixed_priority",
                    },
                },
                {
                    "api": "single-channel",
                    "model": ["prov-a/*"],
                    "preferences": {
                        "AUTO_RETRY": True,
                        "SCHEDULING_ALGORITHM": "fixed_priority",
                    },
                },
            ],
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config))
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("FACTS_", "OTEL_", "FUGUE_OTEL_", "UNI_API_CONTROL_RESTORE_"))
            and k != "CONFIG_URL"
        }
        env.update(
            PORT=str(port),
            DISABLE_DATABASE="true",
            UNI_API_CONFIG_PATH=str(config_path),
            RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot"),
            UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
            RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"),
            RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0",
            RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0",
            FACTS_INGEST_URL=f"http://127.0.0.1:{fact_sink.server_port}/facts",
            FACTS_INGEST_TOKEN="fixture",
            FACTS_SPOOL_DIR=str(root / "facts-spool"),
            NO_PROXY="127.0.0.1,localhost",
        )
        proc = subprocess.Popen(
            [str(binary)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_for_health(port)

            base_payload = {
                "model": "claude-alias",
                "max_tokens": 64,
                "stream": True,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "prior",
                                "signature": "sig-123",
                            }
                        ],
                    },
                    {"role": "user", "content": "run pwd"},
                ],
            }

            # Case 1: A refuses before output, prov-diff skipped due to different actual model, B returns tool_use
            status, headers, raw = send_messages(port, base_payload)
            assert status == 200, (status, raw)
            assert headers.get("x-client-request-id") == "cid-prov-b-1", headers
            assert b"msg_tool_prov-b" in raw, raw
            assert b"msg_refusal_prov-a" not in raw, raw
            assert raw.count(b"event: message_start") == 1, raw
            assert len(prov_a.hits) == 1
            assert len(prov_diff.hits) == 0, prov_diff.hits
            assert len(prov_b.hits) == 1
            assert prov_a.hits[0]["payload"]["model"] == "claude-opus-4-6"
            assert prov_b.hits[0]["payload"]["model"] == "claude-opus-4-6"
            assert prov_a.hits[0]["payload"]["messages"] == prov_b.hits[0]["payload"]["messages"]
            assert prov_b.hits[0]["beta"] == "interleaved-thinking-2025-05-14"

            facts = wait_for_facts(
                fact_sink,
                lambda ev: sum(1 for e in ev if e.get("kind") == "attempt") >= 2
                and sum(1 for e in ev if e.get("kind") == "billing") >= 2
                and any(e.get("kind") == "request" for e in ev),
            )
            attempts = [e for e in facts if e.get("kind") == "attempt"]
            billings = [e for e in facts if e.get("kind") == "billing"]
            requests = [e for e in facts if e.get("kind") == "request"]
            a_attempt = next(e for e in attempts if e["provider"] == "prov-a")
            b_attempt = next(e for e in attempts if e["provider"] == "prov-b")
            assert a_attempt["status"] == 200, a_attempt
            assert a_attempt["failure_reason"] == "model_refusal", a_attempt
            assert a_attempt["cache_read_tokens"] == 100, a_attempt
            assert a_attempt["cache_write_tokens"] == 50, a_attempt
            assert a_attempt["cache_write_1h_tokens"] == 30, a_attempt
            assert a_attempt["input_tokens"] == 160, a_attempt
            assert b_attempt["outcome"] == "success", b_attempt
            assert requests[0]["provider"] == "prov-b", requests[0]
            assert requests[0]["cache_read_tokens"] == 80, requests[0]
            assert requests[0]["output_tokens"] == 7, requests[0]
            a_bill = next(e for e in billings if e["provider"] == "prov-a")
            assert a_bill["status"] == 200
            assert "client:cid-prov-a-1" in a_bill["billing_request_ids"]
            assert a_bill["trace_detail"]["refusal"]["reason"] == "model_refusal"

            # Case 2: prov-a was NOT cooled down by refusal -> next normal request still hits prov-a first
            prov_a.mode = "post_output_refusal"
            status, headers, raw = send_messages(port, base_payload)
            assert status == 200
            assert headers.get("x-client-request-id") == "cid-prov-a-2", headers
            assert b"Sorry, I cannot do that." in raw, raw
            assert b'"stop_reason":"refusal"' in raw, raw
            assert len(prov_a.hits) == 2
            assert len(prov_b.hits) == 1

            # Case 3: A refuses, B drops before commit -> client gets A's full native refusal & stop_details
            fact_sink.facts.clear()
            prov_a.mode = "refusal"
            prov_b.mode = "drop_before_commit"
            status, headers, raw = send_messages(port, base_payload)
            assert status == 200, (status, raw)
            assert b"msg_refusal_prov-a" in raw, raw
            assert b'"stop_details":{"type":"refusal","category":"cyber"}' in raw, raw
            assert raw.count(b"event: message_start") == 1, raw

            facts3 = wait_for_facts(
                fact_sink,
                lambda ev: any(
                    e.get("kind") == "request"
                    and e.get("provider") == "prov-a"
                    and e.get("failure_reason") == "model_refusal"
                    for e in ev
                ),
            )
            req3 = next(
                e
                for e in facts3
                if e.get("kind") == "request"
                and e.get("provider") == "prov-a"
                and e.get("failure_reason") == "model_refusal"
            )
            req3_id = req3["request_id"]
            facts3 = wait_for_facts(
                fact_sink,
                lambda ev: sum(
                    1 for e in ev if e.get("kind") == "attempt" and e.get("request_id") == req3_id
                )
                >= 2
                and sum(
                    1 for e in ev if e.get("kind") == "billing" and e.get("request_id") == req3_id
                )
                >= 2,
            )
            a_attempts3 = [
                e
                for e in facts3
                if e.get("kind") == "attempt"
                and e.get("request_id") == req3_id
                and e["provider"] == "prov-a"
            ]
            a_bills3 = [
                e
                for e in facts3
                if e.get("kind") == "billing"
                and e.get("request_id") == req3_id
                and e["provider"] == "prov-a"
            ]
            assert len(a_attempts3) == 1, a_attempts3
            assert len(a_bills3) == 1, a_bills3
            assert req3["status"] == 200
            assert req3["provider"] == "prov-a"
            assert req3["cache_read_tokens"] == 100
            assert req3["cache_write_tokens"] == 50

            # Case 3b: A refuses, B returns HTTP 400 -> client still gets A's full native refusal
            prov_a.mode = "refusal"
            prov_b.mode = "http_400"
            status, headers, raw = send_messages(port, base_payload)
            assert status == 200, (status, raw)
            assert b"msg_refusal_prov-a" in raw, raw
            assert b'"stop_details":{"type":"refusal","category":"cyber"}' in raw, raw

            # Case 4: A refuses, B commits tool_use and then drops mid-stream -> only B's message_start appears
            prov_b.mode = "drop_after_commit"
            try:
                status, headers, raw = send_messages(port, base_payload)
            except http.client.IncompleteRead as exc:
                raw = exc.partial
                status = 200
            assert status == 200
            assert b"msg_b_partial" in raw, raw
            assert b"msg_refusal_prov-a" not in raw, raw
            assert raw.count(b"event: message_start") == 1, raw

            # Case 5: AUTO_RETRY=False and targeted provider header do not retry refusal
            before_b = len(prov_b.hits)
            prov_b.mode = "tool_use"
            status, _, raw = send_messages(port, base_payload, key="retry-off")
            assert status == 200
            assert b"msg_refusal_prov-a" in raw
            assert len(prov_b.hits) == before_b

            status, _, raw = send_messages(
                port,
                base_payload,
                key="retry-on",
                extra_headers={
                    "x-uni-api-provider": "prov-a",
                    "x-uni-api-fingerprint-protocol": "endpoint-messages",
                },
            )
            assert status == 200, (status, raw)
            assert b"msg_refusal_prov-a" in raw, raw
            assert len(prov_b.hits) == before_b

            status, _, raw = send_messages(port, base_payload, key="single-channel")
            assert status == 200, (status, raw)
            assert b"msg_refusal_prov-a" in raw, raw
            assert len(prov_b.hits) == before_b
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            for s in (prov_a, prov_diff, prov_b, fact_sink):
                s.shutdown()


if __name__ == "__main__":
    main(sys.argv[1])
