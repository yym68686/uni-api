"""Request trace regression: local gateway, local upstreams and local fact ingestion only."""
from fact_sink import accept_facts
import hashlib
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

facts = []
POLICY_ERROR = {
    "error": {
        "code": 400,
        "status": "INVALID_ARGUMENT",
        "message": "Request blocked by upstream content policy: fixture-upstream-secret https://private-channel.example/v1",
    },
    "debug": "private-prompt",
}
POLICY_BODY = json.dumps(POLICY_ERROR).encode()

class Stub(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path == "/facts": return accept_facts(self, facts)
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.startswith("/policy/"):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(POLICY_BODY)))
            self.end_headers()
            self.wfile.write(POLICY_BODY)
            return
        rejected = self.path.startswith("/reject/")
        body = json.dumps({"code": "INSUFFICIENT_BALANCE", "message": "Insufficient account balance", "debug": "private-prompt"} if rejected else {
            "id": "resp_fixture", "object": "response", "status": "completed", "model": "m",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }).encode()
        self.send_response(403 if rejected else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory(prefix="uni-request-trace-") as directory:
    root = Path(directory)
    port = free_port()
    config = {"providers": [{"provider": name, "engine": "gpt", "base_url": f"http://127.0.0.1:{server.server_port}/{name}/v1/responses",
        "api": "fixture-upstream-secret", "model": ["m"]} for name in ["reject", "success"]],
        "api_keys": [{"api": "fixture-admin", "model": ["all"]}]}
    config["providers"].append({"provider": "policy", "engine": "gemini",
        "base_url": f"http://127.0.0.1:{server.server_port}/policy/v1beta",
        "api": "fixture-upstream-secret", "model": ["gemini-policy"]})
    (root / "api.json").write_text(json.dumps(config))
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG", "DYLD_LIBRARY_PATH")}
    env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root / "api.json"),
        RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot.json"), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
        RUST_REQUEST_SPOOL_DIRECTORY=str(root / "body-spool"), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0", RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0",
        NO_PROXY="127.0.0.1,localhost", FACTS_INGEST_URL=f"http://127.0.0.1:{server.server_port}"+"/facts", FACTS_INGEST_TOKEN="fixture", FACTS_SPOOL_DIR=str(root / "facts-spool"))

    def call(path, request_id=None, authorized=True, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
        headers = {"Content-Type": "application/json"}
        if authorized: headers["Authorization"] = "Bearer fixture-admin"
        if request_id: headers["X-Request-ID"] = request_id
        if request_id and payload is None:
            payload = {"model": "m", "input": "private-prompt", "stream": False}
        conn.request("POST" if request_id else "GET", path, json.dumps(payload) if request_id else None, headers)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        return response.status, raw

    with (root / "gateway.log").open("w") as log:
        process = subprocess.Popen([str(Path(sys.argv[1]).resolve())], cwd=root, env=env, stdout=log, stderr=log)
        try:
            for _ in range(100):
                try:
                    if call("/healthz")[0] == 200: break
                except OSError: pass
                time.sleep(.05)
            status, body = call("/v1/responses", "trace-retry")
            assert status == 200 and b"done" in body, (status, body)
            status, body = call("/v1/responses", "trace-auth", False)
            assert status in (401, 403), status
            status, body = call("/v1beta/models/gemini-policy:generateContent", "trace-policy",
                payload={"contents": [{"role": "user", "parts": [{"text": "private-prompt"}]}]})
            assert status == 400, (status, body)
            assert b"The upstream service rejected the request" in body, body
            for hidden in (b"content policy", b"fixture-upstream-secret", b"private-channel.example", b"private-prompt"):
                assert hidden not in body, body
            deadline = time.monotonic() + 8
            policy = None
            while time.monotonic() < deadline:
                policy = next((f for f in facts if f["request_id"] == "trace-policy" and f["kind"] == "billing"), None)
                if policy and any(f.get("stage") == "response_body_finished" and f["request_id"] == "trace-auth" for f in facts):
                    break
                time.sleep(.1)
            assert policy is not None and policy["status"] == 400, policy
            assert policy["trace_detail"]["error"] == {
                "error_code": "INVALID_ARGUMENT", "error_message": "上游内容策略拦截",
            }, policy
            assert policy["upstream_error_sha256"] == hashlib.sha256(POLICY_BODY).hexdigest(), policy
            selected = [f for f in facts if f["request_id"] == "trace-retry"]
            for stage in ["request_received", "response_headers", "response_body_finished"]:
                assert len([f for f in selected if f.get("stage") == stage]) == 1, (stage, selected)
            for provider in ["reject", "success"]:
                assert any(f["kind"] == "dispatch" and f["provider"] == provider for f in selected), selected
            assert len([f for f in selected if f["kind"] == "request"]) == 1
            assert next(f for f in selected if f["kind"] == "request")["outcome"] == "success"
            assert any(f.get("trace_detail", {}).get("error", {}).get("error_code") == "INSUFFICIENT_BALANCE" for f in selected)
            assert any(f.get("stage") == "routing_attempt" for f in selected)
            assert any(f.get("stage") == "request_received" and f["request_id"] == "trace-auth" for f in facts)
            encoded = json.dumps(facts)
            for secret in ["fixture-admin", "fixture-upstream-secret", "private-prompt", "private-channel.example"]:
                assert secret not in encoded, secret
            print("PASS request trace: retry, final success, admission rejection, admin policy reason and public error isolation")
        except Exception:
            print((root / "gateway.log").read_text()[-8000:], file=sys.stderr)
            raise
        finally:
            process.terminate()
            process.wait(timeout=5)
server.shutdown()
server.server_close()
