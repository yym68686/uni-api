"""Responses failover must survive mixed candidate fallback and HTTP/SSE chunking."""
from fact_sink import accept_facts
from verify_dispatch_timing import free_port, get_json
import hashlib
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

EMPTY_TOOL_RETRY = {"empty-function-mismatch", "empty-custom-mismatch", "empty-function-eof", "empty-custom-completed"}
RETRY = EMPTY_TOOL_RETRY | {"failed", "coalesced", "eof", "whitespace-failed", "empty-completed",
         "whitespace-completed", "empty-incomplete", "malformed", "wrong-type",
         "wrong-content-type", "done-only", "multiline-failed", "timeout", "overflow", "flat-error",
         "reasoning-failed", "reasoning-eof", "reasoning-read-error", "reasoning-timeout",
         "audio-marker-eof", "audio-marker-completed"}
NO_RETRY = {"function-delta-failed", "custom-delta-failed", "text-failed", "tool-failed", "custom-tool-failed", "partial-incomplete", "flat-error-after-output",
            "reasoning-then-text-failed", "reasoning-then-tool-failed", "real-audio-failed"}
RETRYABLE_TERMINALS = {"agent-unavailable-split", "agent-unavailable-coalesced"}
PRESERVED_TERMINALS = {"agent-unavailable-tool", "agent-unavailable-disabled", "agent-unavailable-receipt"}
SUCCESS = {"completed-prefix", "tool-only", "empty-custom-success", "terminal-only", "whitespace-success", "opaque-reasoning", "refusal", "long-reasoning-success"}
SEMANTIC_400 = {"semantic-400", "flat-400", "audio-marker-400", "audio-marker-coalesced-400"}
CASES = sorted(RETRY | NO_RETRY | SUCCESS | SEMANTIC_400 | RETRYABLE_TERMINALS | PRESERVED_TERMINALS | {"exhausted"})
VARIANTS = [("gpt", False, 0, False), ("codex", False, 0, True),
            ("gpt", True, 0, False), ("gpt", True, 3, False), ("codex", True, 3, False)]


def large_input():
    return [
        {"role": "user", "content": [{"type": "input_text", "text": '测试 "esc" \\\n' * 20000}]},
        {"type": "function_call", "name": "lookup", "call_id": "call_x",
         "arguments": json.dumps({"query": "q" * 80000})},
        {"type": "function_call_output", "call_id": "call_x", "output": "result" * 20000},
    ]


def event(kind, **fields):
    return (f"event: {kind}\ndata: " + json.dumps({"type": kind, **fields}) + "\n\n").encode()


def fixture(case, role):
    rid = f"resp_{role}_{case}"
    created = event("response.created", response={"id": rid, "status": "in_progress", "output": []})
    text = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}
    tool = {"type": "function_call", "name": "lookup", "call_id": "call_fixture", "arguments": "{}"}
    custom = {"type": "custom_tool_call", "name": "lookup", "call_id": "call_fixture", "input": "fixture"}
    reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "opaque-fixture"}
    failure = event("response.failed", response={"id": rid, "status": "failed", "error": {
        "type": "invalid_request_error" if case == "semantic-400" else "upstream_error",
        "code": "fixture_error", "message": "synthetic failure"}})
    complete = lambda items: event("response.completed", response={"id": rid, "status": "completed", "output": items,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}})
    ok = created + event("response.output_text.delta", delta="OK") + complete([text])
    if role != "first" and case != "exhausted":
        return [ok]
    if case in EMPTY_TOOL_RETRY or case in {"function-delta-failed", "custom-delta-failed", "empty-custom-success"}:
        is_custom = "custom" in case
        item = (dict(custom, id="ctc_probe", input="") if is_custom else dict(tool, id="fc_probe", arguments=""))
        kind = "response.custom_tool_call_input.delta" if is_custom else "response.function_call_arguments.delta"
        loc = dict(item_id=item["id"], output_index=0)
        start = event("response.output_item.added", output_index=0, item=dict(item, status="in_progress"))
        prefix = [created, start + event(kind, **loc, delta="")]
        if case.endswith("-mismatch"):
            # The SSE event claims text, but the JSON payload is a tool delta.
            bad = event(kind, **loc, delta="x").replace(kind.encode(), b"response.output_text.delta", 1)
            return [*prefix, bad]
        if case.endswith("-eof"):
            return prefix
        if case.endswith("-completed"):
            return [*prefix, complete([])]
        if case == "empty-custom-success":
            done = dict(item, status="completed")
            return [*prefix, event("response.output_item.done", output_index=0, item=done), complete([done])]
        return [*prefix, event(kind, **loc, delta="x" if is_custom else "{"), failure]
    if case == "completed-prefix":
        loc = dict(output_index=0, item_id="msg_prime", content_index=0)
        msg = dict(type="message", id="msg_prime", role="assistant", status="in_progress", content=[])
        part = dict(type="output_text", text=" ", annotations=[])
        blank = dict(msg, status="completed", content=[part])
        reasoning.update(id="rs_real")
        tool.update(id="fc_real")
        # Deliberately omit the initial response ID. Split before the match,
        # inside the first post-commit delta, and before the final response.
        prefix = (event("response.created", response={"status": "in_progress", "output": []}) +
                  event("response.in_progress", response={"status": "in_progress"}) +
                  event("response.output_item.added", output_index=0, item=msg) +
                  event("response.content_part.added", **loc, part=dict(part, text="")) +
                  event("response.output_text.delta", **loc, delta=" ") +
                  b": keepalive\n\n" + event("response.output_text.done", **loc, text=" ") +
                  event("response.content_part.done", **loc, part=part) +
                  event("response.output_item.done", output_index=0, item=blank))
        real = (event("response.output_item.added", output_index=1, item=reasoning) +
                event("response.output_item.done", output_index=1, item=reasoning) +
                event("response.output_item.added", output_index=2, item=dict(tool, arguments="")))
        delta = event("response.function_call_arguments.delta", output_index=2, item_id="fc_real", delta="{}")
        return [prefix, real + delta[:24], delta[24:] + event("response.output_item.done", output_index=2, item=tool),
                complete([blank, reasoning, tool])]
    if case.startswith("audio-marker-"):
        prefix = created + event("response.queued", response={"id": rid, "status": "queued"})
        prefix += event("response.audio.delta", sequence_number=2, delta="AAAAAAAAAAAAAAAA")
        rejected = event("response.failed", response={"id": rid, "status": "failed", "error": {
            "type": "invalid_request_error", "code": "invalid_encrypted_content", "message": "synthetic failure"}})
        if case == "audio-marker-400": return [prefix, rejected]
        if case == "audio-marker-coalesced-400": return [prefix + rejected]
        if case == "audio-marker-eof": return [prefix]
        if case == "audio-marker-completed": return [prefix, complete([])]
    if case == "real-audio-failed":
        return [created + event("response.audio.delta", delta="AQIDBA=="), failure]
    if case in ("flat-error", "flat-400", "flat-error-after-output"):
        flat = event("error", code="invalid_request_error" if case == "flat-400" else "rate_limit_exceeded",
                     message="synthetic flat error", param=None, sequence_number=2)
        prefix = created + event("response.output_text.delta", delta="OK") if case == "flat-error-after-output" else created
        return [prefix, flat]
    if case in ("failed", "semantic-400", "exhausted", "wrong-content-type"):
        return [created, failure]
    if case == "coalesced": return [created + failure]
    if case == "multiline-failed":
        return [created, failure.replace(b', "response":', b',\r\ndata: "response":').replace(b"\n\n", b"\r\n\r\n")]
    if case in ("eof", "timeout"): return [created]
    if case in ("reasoning-eof", "reasoning-read-error", "reasoning-timeout", "long-reasoning-success",
                "reasoning-then-text-failed", "reasoning-then-tool-failed"):
        secret = "fixture-private-reasoning"
        prefix = (event("response.output_item.added", item=reasoning) +
                  event("response.reasoning_summary_text.delta", delta=secret) * 256 +
                  event("response.reasoning_summary_text.done", text=secret) +
                  event("response.output_item.done", item=reasoning))
        if case == "long-reasoning-success":
            return [created, prefix, event("response.output_text.delta", delta="OK"), complete([reasoning, text])]
        if case == "reasoning-then-text-failed":
            return [created, prefix, event("response.output_text.delta", delta="OK"), failure]
        if case == "reasoning-then-tool-failed":
            return [created, prefix, event("response.output_item.added", item=tool), failure]
        return [created, prefix]
    if case == "whitespace-failed": return [created + event("response.output_text.delta", delta=" \n\t"), failure]
    if case == "empty-completed": return [created, complete([])]
    if case == "whitespace-completed":
        return [created + event("response.output_text.delta", delta=" \n\t"), complete([
            {"type": "message", "content": [{"type": "output_text", "text": "  "}]}])]
    if case == "empty-incomplete": return [created, event("response.incomplete", response={"id": rid, "status": "incomplete", "output": []})]
    if case == "malformed": return [created, b"event: response.in_progress\ndata: not-json\n\n"]
    if case == "wrong-type": return [created, b'event: response.completed\ndata: {"type":"response.in_progress"}\n\n']
    if case == "done-only": return [created, b"data: [DONE]\n\n"]
    if case == "overflow": return [created, event("response.in_progress", response={"status": "in_progress"}) * 4100]
    if case == "text-failed": return [created + event("response.output_text.delta", delta="OK") + failure]
    if case in RETRYABLE_TERMINALS | PRESERVED_TERMINALS:
        prefix = created + event("response.output_text.delta", delta="OK")
        if case == "agent-unavailable-tool":
            prefix += event("response.output_item.done", item=tool)
        usage = {"input_tokens": 11, "output_tokens": 2, "total_tokens": 13, "vendor_note": "private fixture"}
        if case == "agent-unavailable-receipt":
            usage["oaix_settlement_receipt"] = "fixture"
        terminal = event("response.incomplete", sequence_number=9, response={
            "id": rid, "status": "incomplete", "output": [text], "usage": usage,
            "incomplete_details": {"reason": "agent_task_unavailable"}})
        if case == "agent-unavailable-coalesced":
            return [prefix + terminal]
        return [prefix + terminal[:17], terminal[17:]]
    if case == "partial-incomplete": return [created + event("response.output_text.delta", delta="OK"),
        event("response.incomplete", response={"id": rid, "status": "incomplete", "output": [text],
              "incomplete_details": {"reason": "max_output_tokens"}})]
    if case in ("tool-failed", "custom-tool-failed", "reasoning-failed"):
        item = {"tool-failed": tool, "custom-tool-failed": custom, "reasoning-failed": reasoning}[case]
        return [created + event("response.output_item.added", item=item), failure]
    if case == "tool-only": return [created + event("response.output_item.added", item=tool), complete([tool])]
    if case == "opaque-reasoning": return [created, complete([reasoning])]
    if case == "refusal": return [created, complete([{"type": "message", "content": [{"type": "refusal", "refusal": "fixture refusal"}]}])]
    if case == "terminal-only": return [created, complete([text])]
    if case == "whitespace-success": return [created + event("response.output_text.delta", delta=" \n\t"), event("response.output_text.delta", delta="OK") + complete([text])]
    raise AssertionError(case)


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_POST(self):
        if self.path == "/facts": return accept_facts(self, self.server.facts)
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        case, role = json.loads(raw)["model"], self.path.split("/")[1]
        if case == "failed" and not self.server.converted:
            assert json.loads(raw)["input"] == large_input(), (case, role, "lost input on retry")
            assert b"__uni_" not in raw
        self.server.hits.append((case, role, hashlib.sha256(raw).hexdigest()))
        chunks = fixture(case, role)
        if self.path.endswith("/chat/completions"):
            def chat(**fields): return ("data: " + json.dumps(fields) + "\n\n").encode()
            delta = lambda **fields: chat(choices=[{"index": 0, "delta": fields, "finish_reason": None}])
            finish = chat(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]) + b"data: [DONE]\n\n"
            error = chat(error={"status_code": 400 if case == "semantic-400" else 503, "message": "synthetic failure"})
            chunks = {
                "failed": [error], "semantic-400": [error], "exhausted": [error],
                "eof": [delta(role="assistant")],
                "empty-completed": [finish],
                "whitespace-completed": [delta(content=" \n\t"), finish],
                "whitespace-failed": [delta(content=" \n\t"), error],
                "text-failed": [delta(content="OK"), error],
                "tool-only": [delta(tool_calls=[{"index": 0, "id": "call_fixture", "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"}}]), finish],
            }[case]
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if case == "wrong-content-type" and role == "first" else "text/event-stream")
        self.send_header("X-Oaix-Fixture", role)
        if case == "reasoning-read-error" and role == "first":
            self.send_header("Content-Length", str(sum(map(len, chunks)) + 512))
        self.end_headers()
        try:
            for index, chunk in enumerate(chunks):
                if index: time.sleep(.045)
                # Exercise JSON, UTF-8 and SSE separators across reads.
                if case == "multiline-failed":
                    for offset in range(0, len(chunk), 7):
                        self.wfile.write(chunk[offset:offset + 7]); self.wfile.flush()
                else:
                    self.wfile.write(chunk); self.wfile.flush()
            if case in ("timeout", "reasoning-timeout") and role == "first": time.sleep(.5)
        except (BrokenPipeError, ConnectionResetError): pass


def verify(binary, engine, mixed, budget, hedging, converted=False):
    label = f"{engine}-mixed={mixed}-400={budget}-hedging={hedging}-converted={converted}"
    cases = (["failed", "semantic-400", "eof", "empty-completed", "whitespace-completed",
              "whitespace-failed", "text-failed", "tool-only", "exhausted"] if converted else CASES)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server.hits, server.facts = [], []
    server.converted = converted
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="uni-responses-precommit-") as directory:
            root, port = Path(directory), free_port()
            providers = []
            for role in ("first", "fallback"):
                endpoint = "chat/completions" if converted and role == "first" else "responses"
                providers.append({"provider": role, "engine": engine, "api": "fixture",
                    "base_url": f"http://127.0.0.1:{server.server_port}/{role}/v1/{endpoint}", "model": cases,
                    "preferences": {"cooldown_period": 0, "api_key_cooldown_period": 0,
                        "keepalive_interval": .02,
                        "timeout_policy": {"default": {"first_byte": .3, "total": 2}}}})
            if not converted:
                # Give enabled cases their own channel so cooldown does not affect the baseline cases.
                enabled = sorted(RETRYABLE_TERMINALS | (PRESERVED_TERMINALS - {"agent-unavailable-disabled"}))
                first = providers[0]
                canary = {**first, "provider": "first-canary", "model": enabled,
                    "preferences": {**first["preferences"], "cooldown_period": 30,
                                    "responses_retry_agent_task_unavailable": True}}
                first["model"] = [case for case in cases if case not in enabled]
                providers.insert(0, canary)
            if mixed:
                providers.append({"provider": "unused-chat", "engine": "gpt", "api": "fixture", "model": CASES,
                    "base_url": f"http://127.0.0.1:{server.server_port}/unused/v1/chat/completions"})
            config = {"providers": providers, "api_keys": [{"api": "fixture-key", "model": [p["provider"] + "/*" for p in providers],
                "preferences": {"AUTO_RETRY": 1, "SCHEDULING_ALGORITHM": "fixed_priority"}}],
                "preferences": {"unknown_upstream_400_retries": budget, "hedging": {"enabled": hedging}}}
            (root / "api.json").write_text(json.dumps(config))
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "DYLD_LIBRARY_PATH")}
            env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root / "api.json"),
                RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot"), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
                RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0", RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0",
                FACTS_INGEST_URL=f"http://127.0.0.1:{server.server_port}/facts", FACTS_INGEST_TOKEN="fixture",
                FACTS_SPOOL_DIR=str(root / "facts"), NO_PROXY="127.0.0.1,localhost")
            with (root / "runtime.log").open("w") as log:
                process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
                try:
                    for _ in range(100):
                        try: get_json(port, "/healthz"); break
                        except OSError: time.sleep(.05)
                    else: raise AssertionError("gateway did not start")
                    for case in cases:
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
                        payload = large_input() if case == "failed" and not converted else "fixture"
                        conn.request("POST", "/v1/responses", json.dumps({"model": case, "stream": True, "input": payload}),
                            {"Authorization": "Bearer fixture-key", "Content-Type": "application/json", "X-Request-ID": case})
                        response = conn.getresponse()
                        try: wire = response.read()
                        except http.client.IncompleteRead as error: wire = error.partial
                        conn.close()
                        hits = [role for model, role, _ in server.hits if model == case]
                        retried = case in RETRY or case == "exhausted" or case in SEMANTIC_400 and budget > 0
                        assert hits == (["first", "fallback"] if retried else ["first"]), (label, case, hits, wire)
                        if not converted:
                            assert len({sha for model, _, sha in server.hits if model == case}) == 1, (label, case, "request mutated")
                        completed = b"response.completed" in wire
                        expected_success = case in SUCCESS or retried and case != "exhausted"
                        assert completed == expected_success, (label, case, response.status, wire)
                        if retried:
                            assert f"resp_first_{case}".encode() not in wire, (label, case, "failed metadata leaked", wire)
                            assert b"fixture-private-reasoning" not in wire and b"opaque-fixture" not in wire, (label, case)
                        if case in EMPTY_TOOL_RETRY:
                            assert b"call_fixture" not in wire and b"response.output_item.added" not in wire, (label, case, wire)
                            assert wire.count(b"event: response.completed\n") == 1, (label, case, wire)
                        if case in {"empty-custom-success", "function-delta-failed", "custom-delta-failed"}:
                            assert wire.count(b"event: response.output_item.added\n") == 1, (label, case, wire)
                        if case.startswith("audio-marker-"):
                            assert b"response.audio.delta" not in wire, (label, case, "placeholder leaked", wire)
                        if not converted and case in {"text-failed", "tool-failed", "custom-tool-failed", "real-audio-failed"}:
                            assert wire.count(b"event: response.failed\n") == 1 and b"synthetic failure" not in wire, (label, case, wire)
                            assert b"[DONE]" not in wire, (label, case, wire)
                        if case in RETRYABLE_TERMINALS:
                            assert response.status == 200 and wire.count(b"event: response.failed\n") == 1, (label, wire)
                            assert b"response.output_text.delta" in wire and b"response.incomplete" not in wire, (label, wire)
                            values = [json.loads(line[5:]) for line in wire.splitlines() if line.startswith(b"data:")]
                            terminal = values[-1]
                            assert terminal["sequence_number"] == 9, (label, wire)
                            assert terminal["response"]["error"]["code"] == "server_error", (label, wire)
                            assert terminal["response"]["usage"] == {"input_tokens": 11, "output_tokens": 2, "total_tokens": 13}, (label, wire)
                            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
                            conn.request("POST", "/v1/responses", json.dumps({"model": case, "stream": True, "input": payload}),
                                {"Authorization": "Bearer fixture-key", "Content-Type": "application/json", "X-Request-ID": case + "-client-retry"})
                            retry = conn.getresponse()
                            assert retry.status == 200 and b"response.completed" in retry.read(), label
                            conn.close()
                            assert [role for model, role, _ in server.hits if model == case] == ["first", "fallback"], label
                        if case in PRESERVED_TERMINALS:
                            assert b"event: response.incomplete\n" in wire and b"event: response.failed\n" not in wire, (label, wire)
                        if case == "long-reasoning-success":
                            assert wire.count(b"fixture-private-reasoning") == 257, (label, case)
                            assert wire.index(b"fixture-private-reasoning") < wire.index(b"response.output_text.delta")
                        if case == "completed-prefix" and engine == "codex":
                            values = [json.loads(line[5:]) for line in wire.splitlines() if line.startswith(b"data:")]
                            assert b"msg_prime" not in wire and b": keepalive" in wire, (label, wire)
                            assert [e["output_index"] for e in values if "output_index" in e] == [0, 0, 1, 1, 1], (label, wire)
                            result = values[-1]["response"]
                            assert [v["id"] for v in result["output"]] == ["rs_real", "fc_real"], (label, result)
                            assert result["usage"]["total_tokens"] == 2 and result["output"][1]["call_id"] == "call_fixture"
                        elif case == "completed-prefix":
                            assert b"msg_prime" in wire, (label, wire)
                        if mixed and case in SUCCESS and not converted and not (case == "completed-prefix" and engine == "codex"):
                            # Gateway comments may be added, while upstream event bytes stay exact.
                            expected = b"".join(fixture(case, "first")).replace(b": keepalive\n\n", b"")
                            business = b"".join(frame + b"\n\n" for frame in wire.split(b"\n\n")
                                                if frame and not frame.startswith(b": keepalive"))
                            assert business == expected, (label, case, wire)
                        if mixed and case in ("exhausted", "semantic-400") and not expected_success:
                            values = [json.loads(line[5:]) for line in wire.splitlines() if line.startswith(b"data:")]
                            assert any(v.get("type") == "error" for v in values), (label, case, values)
                    if not converted and not mixed:
                        records = [json.loads(line[line.index("{"):]) for line in (root / "runtime.log").read_text().splitlines()
                                   if '"disk_input_bytes"' in line and '"failed"' in line]
                        assert any(r.get("disk_input_bytes", 0) > 256 * 1024 for r in records), label
                    deadline = time.monotonic() + 8
                    while time.monotonic() < deadline and sum(f.get("kind") == "request" for f in server.facts) < len(cases): time.sleep(.1)
                    for case in [c for c in cases if c in EMPTY_TOOL_RETRY or c.startswith("audio-marker-") or c in
                                 ("whitespace-failed", "whitespace-completed", "empty-completed", "failed")]:
                        fact = next(f for f in server.facts if f.get("kind") == "attempt" and f.get("request_id") == case and f.get("provider") == "first")
                        assert fact.get("first_output_ms") is None and fact.get("first_text_ms") is None, (label, case, fact)
                    if not mixed and not converted:
                        for case in ("reasoning-eof", "reasoning-read-error"):
                            first = next(f for f in server.facts if f.get("kind") == "attempt" and f.get("request_id") == case and f.get("provider") == "first")
                            assert first.get("first_output_ms") is not None and first.get("first_text_ms") is None, (label, case, first)
                    if not converted:
                        fact = next(f for f in server.facts if f.get("kind") == "request" and f.get("request_id") == "partial-incomplete")
                        assert fact["outcome"] == "failed" and fact["failure_reason"] == "responses_max_output_tokens", (label, fact)
                        for case in ("flat-error", "flat-400", "flat-error-after-output"):
                            fact = next(f for f in server.facts if f.get("kind") == "attempt" and f.get("request_id") == case and f.get("provider") == "first")
                            assert fact["failure_reason"] in ("upstream_response_failed", "upstream_400_sse"), (label, case, fact)
                    print(f"PASS {label}: {len(cases)} failover, commit, wire, timing and budget contracts", flush=True)
                except Exception:
                    print((root / "runtime.log").read_text()[-10000:], file=sys.stderr)
                    raise
                finally:
                    process.terminate(); process.wait(timeout=5)
    finally:
        server.shutdown(); server.server_close()


if __name__ == "__main__":
    for variant in VARIANTS:
        verify(Path(sys.argv[1]).resolve(), *variant)
    for budget in (0, 3):
        verify(Path(sys.argv[1]).resolve(), "gpt", False, budget, False, converted=True)
