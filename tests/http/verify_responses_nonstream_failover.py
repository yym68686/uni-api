"""Offline regression for pre-commit validation of native Responses JSON."""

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

from verify_dispatch_timing import accept_facts, free_port, get_json


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


CALL = {"type": "function_call", "call_id": "call_fixture", "name": "lookup"}
META = {"type": "video_metadata_call", "execution": "client", "id": "vmc_1", "call_id": "call_meta", "video_id": "demo"}
READ = {**META, "type": "video_read_call", "id": "vrc_1", "call_id": "call_read", "status": "completed",
        "start_seconds": 0, "end_seconds": 0.5, "modalities": ["frames", "audio"], "frames": {"fps": 2}, "compression": 0.05}
RETRY = {
    "video-missing-source": [{**META, "video_id": " "}],
    "video-shell": [{**READ, "call_id": ""}],
    "video-invalid-range": [{**READ, "start_seconds": 1}],
    "video-pending": [{**READ, "status": "in_progress"}],
    "empty-array": [],
    "missing-output": None,
    "whitespace": [message(" \t\n")],
    "tool-placeholder": [CALL],
    "unfinished-call": [{**CALL, "status": "in_progress", "arguments": "{}"}],
    "reasoning-placeholder": [{"type": "reasoning", "id": "rs_fixture", "summary": []}],
    "builtin-placeholder": [{"type": "web_search_call", "id": "ws_fixture", "status": "completed"}],
    "image-placeholder": [{"type": "image_generation_call", "action": "generate", "status": "generating"}],
    "invalid-json": b"<html>private-upstream-body</html>",
}
ACCEPT = {
    "video-metadata": [META],
    "video-read": [READ],
    "video-file": [{**READ, "execution": "server", "video_id": None, "file_id": "file-123"}],
    "real-zero-usage": [message("real output with zero usage")],
    "function-call": [{**CALL, "arguments": "{}"}],
    "custom-call": [{"type": "custom_tool_call", "call_id": "call_custom", "name": "echo", "input": ""}],
    "refusal": [{"type": "message", "content": [{"type": "refusal", "refusal": "fixture refusal"}]}],
    "builtin-call": [{"type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "fixture"}}],
    "image-result": [{"type": "image_generation_call", "status": "completed", "result": "Zml4dHVyZQ=="}],
    "image-moderation": [{"type": "image_generation_call", "status": "failed", "error": {"code": "moderation_blocked", "type": "image_error"}}],
    "empty-tool-catalog": [{"type": "mcp_list_tools", "server_label": "fixture-server", "tools": []}],
    "opaque-reasoning": [{"type": "reasoning", "encrypted_content": "opaque-state", "summary": []}],
    "incomplete": [],
    "queued": [],
    "in_progress": [],
}
MODELS = {**RETRY, **ACCEPT, "exhausted": [], "cache-success": [], "cache-failure": []}


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path == "/facts":
            return accept_facts(self, self.server.facts)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model, channel = payload["model"], self.path.split("/")[1]
        assert payload["stream"] is False, payload
        self.server.hits.append((model, channel, payload))
        empty_on_both = model == "exhausted" or model == "cache-failure" and not self.server.recovered
        output = MODELS[model] if channel == "first" or empty_on_both else [message("fallback output")]
        if model == "cache-failure" and self.server.recovered:
            output = [message("recovered output")]
        result = {
            "id": f"resp_{channel}_{model}", "object": "response", "model": model,
            "status": model if model in {"incomplete", "queued", "in_progress"} else "completed",
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        if model == "incomplete":
            result["incomplete_details"] = {"reason": "max_output_tokens"}
        if output is not None:
            result["output"] = output
        body = output if isinstance(output, bytes) else json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(binary):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server.hits, server.facts, server.recovered = [], [], False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="uni-responses-nonstream-failover-") as directory:
            root, port = Path(directory), free_port()
            config = {
                "providers": [{"provider": channel, "engine": "gpt", "api": "fixture",
                    "base_url": f"http://127.0.0.1:{server.server_port}/{channel}/v1/responses",
                    "model": list(MODELS), "preferences": {"cooldown_period": 0, "api_key_cooldown_period": 0}}
                    for channel in ("first", "fallback")],
                "api_keys": [{"api": key, "model": ["first/*", "fallback/*"],
                    "preferences": {"AUTO_RETRY": retry, "SCHEDULING_ALGORITHM": "fixed_priority"}}
                    for key, retry in (("fixture-retry", 1), ("fixture-no-retry", False))],
            }
            (root / "api.json").write_text(json.dumps(config))
            env = {name: os.environ[name] for name in ("PATH", "HOME", "TMPDIR", "LANG") if name in os.environ}
            env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root / "api.json"),
                RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot"), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
                RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0",
                RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0", NO_PROXY="127.0.0.1,localhost",
                FACTS_INGEST_URL=f"http://127.0.0.1:{server.server_port}/facts", FACTS_INGEST_TOKEN="fixture",
                FACTS_SPOOL_DIR=str(root / "facts"))

            def call(model, retry=True, key=None):
                offset = len(server.hits)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {"Content-Type": "application/json", "X-Request-ID": f"nonstream-{model}",
                    "Authorization": "Bearer fixture-retry" if retry else "Bearer fixture-no-retry"}
                if key:
                    headers["Idempotency-Key"] = key
                payload = {"model": model, "input": "fixture", "stream": False}
                if model in {"queued", "in_progress"}:
                    payload["background"] = True
                try:
                    conn.request("POST", "/v1/responses", json.dumps(payload), headers)
                    response = conn.getresponse()
                    status, raw = response.status, response.read()
                finally:
                    conn.close()
                hits = server.hits[offset:]
                assert all(hit[0] == model and hit[2] == hits[0][2] for hit in hits), hits
                assert b"private-upstream-body" not in raw, raw
                return status, json.loads(raw), [channel for _, channel, _ in hits]

            with (root / "runtime.log").open("w") as log:
                process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
                try:
                    for _ in range(100):
                        try:
                            get_json(port, "/healthz")
                            break
                        except OSError:
                            time.sleep(.05)
                    else:
                        raise AssertionError("gateway did not start")
                    for model in RETRY:
                        status, body, hits = call(model)
                        assert (status, body.get("id"), hits) == (200, f"resp_fallback_{model}", ["first", "fallback"]), (model, status, body, hits)
                    for model, output in ACCEPT.items():
                        status, body, hits = call(model)
                        assert (status, body.get("output"), hits) == (200, output, ["first"]), (model, status, body, hits)
                        assert body["usage"]["total_tokens"] == 0, body
                    for model, retry, expected in (("exhausted", True, ["first", "fallback"]), ("empty-array", False, ["first"])):
                        status, body, hits = call(model, retry=retry)
                        assert status == 502 and "error" in body and "id" not in body and hits == expected, (model, status, body, hits)
                    status, body, hits = call("cache-success", key="cache-success")
                    assert status == 200 and hits == ["first", "fallback"], (status, body, hits)
                    assert call("cache-success", key="cache-success") == (200, body, [])
                    status, body, hits = call("cache-failure", key="cache-failure")
                    assert status == 502 and hits == ["first", "fallback"], (status, body, hits)
                    server.recovered = True
                    status, body, hits = call("cache-failure", key="cache-failure")
                    assert status == 200 and body.get("output") == [message("recovered output")] and hits, (status, body, hits)
                    deadline = time.monotonic() + 8
                    for model, reason in (("tool-placeholder", "empty_output"), ("invalid-json", "invalid_responses_body")):
                        while True:
                            trace = [row["trace_detail"] for row in server.facts
                                if row["request_id"] == f"nonstream-{model}" and row.get("stage") == "upstream_attempt"]
                            if len(trace) >= 2 or time.monotonic() >= deadline:
                                break
                            time.sleep(.05)
                        assert len(trace) == 2, (model, trace)
                        trace.sort(key=lambda row: row["attempt_index"])
                        failed, succeeded = trace
                        assert (failed["attempt_status_code"], failed["semantic_status_code"], failed["failure_reason"]) == (200, 502, reason), failed
                        assert succeeded["attempt_outcome"] == "completed" and "failure_reason" not in succeeded, succeeded
                except Exception:
                    print((root / "runtime.log").read_text()[-6000:], file=sys.stderr)
                    raise
                finally:
                    process.terminate()
                    process.wait(timeout=10)
    finally:
        server.shutdown()
        server.server_close()
    print("PASS native Responses JSON empty-output failover, valid zero usage, and idempotency")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
