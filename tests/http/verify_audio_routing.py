"""End-to-end audio settings, probing and live rejection across both wire formats."""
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

from verify_dispatch_timing import free_port, get_json
from verify_responses_nonstream_failover import message

MODEL = "gpt-6.3-astra"
CLIP = {"type": "input_audio", "input_audio": {"format": "wav", "data": "YWJj"}}
PROBE = "/v1/channel-settings/service-tier-probe"


class Peer(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.hits.append((self.path, body))
        status = 200
        if "input_audio" in json.dumps(body) and self.server.fault:
            status, text = self.server.fault
            reply = {"error": {"type": "invalid_request_error", "message": text}}
        elif self.path.endswith("completions"):
            reply = {"id": "chatcmpl_a", "model": MODEL, "object": "chat.completion",
                     "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "3"}}]}
        else:
            reply = {"id": "resp_a", "model": MODEL, "object": "response",
                     "status": "completed", "output": [message("3")]}
        raw = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def verify(binary, root, peer):
    port = free_port()
    config = {
        "providers": [{"provider": name, "engine": "gpt", "api": "fixture", "model": [MODEL, "other"],
                       "base_url": f"http://127.0.0.1:{peer.server_port}/{name}/v1/{path}",
                       "preferences": {"allow_audio": False} if name == "off" else {}}
                      for name, path in [("off", "responses"), ("chat", "chat/completions"), ("native", "responses")]],
        "api_keys": [{"api": "admin", "role": "admin", "model": ["all"]}] + [
            {"api": key, "model": [name + "/*" for name in names],
             "preferences": {"AUTO_RETRY": False, "SCHEDULING_ALGORITHM": "fixed_priority"}}
            for key, names in [("mixed", ["off", "chat"]), ("only-off", ["off"]), ("direct", ["native"]), ("chat-only", ["chat"])]]}
    (root / "api.json").write_text(json.dumps(config))
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ}
    env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root / "api.json"),
               RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot"), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
               RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0",
               RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0", NO_PROXY="127.0.0.1,localhost")

    def call(path, body=None, key="admin", status=200, method=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        peer.hits.clear()
        try:
            conn.request(method or ("POST" if body else "GET"), path, json.dumps(body) if body else None,
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read()
            assert res.status == status, (path, key, res.status, raw[:300])
            return json.loads(raw)
        finally:
            conn.close()

    process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            try:
                get_json(port, "/healthz")
                break
            except OSError:
                time.sleep(.05)
        assert "audio" not in call("/v1/codex/models", key="only-off")["models"][0].get("input_modalities", [])
        for name in ["chat", "native"]:
            probe = {"provider": name, "model": MODEL, "tier": "audio"}
            target = call(PROBE, dict(probe, verify_only=True))
            assert target["status"] == "ready" and not peer.hits, target
            probe["expected_scope"] = target["scope"]
            result = call(PROBE, probe)
            assert result["status"] == "supported" and len(peer.hits) == 1, result
            path, body = peer.hits[0]
            assert path.startswith("/" + name + "/") and "service_tier" not in body
            audio = body.get("input", body.get("messages"))[0]["content"][1]
            data = audio["audio_url"].split(",")[1] if name == "native" else audio["input_audio"]["data"]
            assert base64.b64decode(data)[:4] == b"RIFF"
            peer.fault = (400, "This model does not support audio inputs.")
            assert call(PROBE, probe)["status"] == "unsupported"
            peer.fault = (429, "This model does not support audio inputs.")
            assert call(PROBE, probe)["status"] == "inconclusive" and len(peer.hits) == 1
            peer.fault = (400, "Unsupported audio format")
            assert call(PROBE, probe)["status"] == "inconclusive" and len(peer.hits) == 1
            if name == "native":
                peer.fault = (400, "Invalid request")
                assert call(PROBE, probe)["observed"] == "audio_control" and len(peer.hits) == 3
            peer.fault = None
            assert call(PROBE, probe)["status"] == "supported"
        for path, field, key, name in [("/v1/chat/completions", "messages", "chat-only", "chat"),
                                       ("/v1/responses", "input", "direct", "native")]:
            payload = {"model": MODEL, field: [{"role": "user", "content": [CLIP]}]}
            assert "input_audio" in str(call(path, payload, "only-off", 400)) and not peer.hits
            call(path, payload, "mixed" if name == "chat" else key)
            assert peer.hits[0][0].startswith("/" + name + "/") and peer.hits[0][1][field][0]["content"] == [CLIP]
            peer.fault = (400, "Invalid audio format")
            call(path, payload, key, 400)
            assert name not in call("/v1/channel-controls").get("audio_denials", [])
            peer.fault = (400, "This model does not support audio inputs.")
            call(path, payload, key, 400)
            controls = call("/v1/channel-controls")
            assert not controls.get("audio_denials")
            assert any(q["provider"] == name and q["model"] == MODEL for q in controls["audio_quarantines"])
            peer.fault = None
            call(path, payload, key, 400)
            assert not peer.hits
            call(path, {"model": MODEL, field: [{"role": "user", "content": "input_audio"}]}, key)
            assert len(peer.hits) == 1
            call(path, dict(payload, model="other"), key)
            assert len(peer.hits) == 1
            assert call(PROBE, {"provider":name, "model":MODEL, "tier":"audio"})["status"] == "supported"
            call(path, payload, key)
            assert len(peer.hits) == 1
        controls = call("/v1/channel-controls")
        assert not controls.get("audio_quarantines")
        mutation = {"operation_id": "test-audio", "revision": controls["revision"], "changes": [
            {"provider": name, "set": {"/preferences/allow_audio": False}} for name in ["chat", "native"]]}
        call("/v1/channel-settings", mutation, method="PATCH")
        assert not call("/v1/channel-controls").get("audio_denials")
        for name in ["chat", "native"]:
            view = call("/v1/channel-settings?provider=" + name)
            assert view["effective"]["preferences"]["allow_audio"] is False
        assert call(PROBE, {"provider":"native", "model":MODEL, "tier":"audio"})["status"] == "supported"
        call(path, payload, key, 400)
        assert not peer.hits
        mutation.update(operation_id="reopen", revision=view["revision"], changes=[
            {"provider": "native", "set": {"/preferences/allow_audio": True}}])
        call("/v1/channel-settings", mutation, method="PATCH")
        call(path, payload, key)
        assert len(peer.hits) == 1
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Peer) as server:
        server.hits, server.fault = [], None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            verify(Path(sys.argv[1]).resolve(), Path(directory), server)
        finally:
            server.shutdown()
    print("PASS audio probe, Chat/Responses routing, quarantine, persistence and manual recovery")
