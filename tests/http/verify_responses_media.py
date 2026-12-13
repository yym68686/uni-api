"""Offline media round trips and fail-closed routing across Responses and Chat."""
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
from verify_responses_nonstream_failover import META, READ, message

MODEL = "gpt-6.3-astra"
AUDIO = {"type": "input_audio", "audio_url": "data:audio/wav;base64,YXVkaW8="}
TOOLS = [{"type": "video_read", "execution": "client"}]


class Peer(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.hits.append((self.path, body))
        if self.path.endswith("/chat/completions"):
            result = {"id": "chatcmpl_mock", "object": "chat.completion", "model": MODEL,
                      "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
        else:
            result = {"id": "resp_mock", "object": "response", "model": MODEL,
                      "status": "completed", "output": [self.server.output]}
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def verify(binary, root, peer):
    port = free_port()
    providers = [("chat", "gpt", "chat/completions"), ("native", "codex", "responses"), ("stateful", "gpt", "responses")]
    config = {
        "providers": [{"provider": name, "engine": engine, "api": "fixture", "model": [MODEL],
                       "base_url": f"http://127.0.0.1:{peer.server_port}/{name}/v1/{path}"}
                      for name, engine, path in providers],
        "api_keys": [{"api": key, "model": [name + "/*" for name in names],
                      "preferences": {"AUTO_RETRY": True, "SCHEDULING_ALGORITHM": "fixed_priority"}}
                     for key, names in [("mixed", ["chat", "native", "stateful"]), ("chat-only", ["chat"]), ("codex-only", ["native"])]]}
    (root / "api.json").write_text(json.dumps(config))
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG") if k in os.environ}
    env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root / "api.json"),
               RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot"), UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
               RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"), RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0",
               RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0", NO_PROXY="127.0.0.1,localhost")

    def call(key, payload=None, status=200):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        peer.hits.clear()
        try:
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            if payload is None:
                conn.request("GET", "/v1/codex/models", headers=headers)
            else:
                conn.request("POST", "/v1/responses", json.dumps({"model": MODEL, "stream": False, **payload}), headers)
            res = conn.getresponse()
            data = json.loads(res.read())
            assert res.status == status, (key, res.status, data)
            assert len(peer.hits) == int(payload is not None and status == 200), peer.hits
            return data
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
        assert "audio" in call("mixed")["models"][0]["input_modalities"]
        assert "audio" not in call("chat-only")["models"][0].get("input_modalities", [])
        for mime, fmt in [("wav", "wav"), ("mpeg", "mp3")]:
            audio = {**AUDIO, "audio_url": AUDIO["audio_url"].replace("wav", mime)}
            call("chat-only", {"input": [{"role": "user", "content": [audio]}]})
            assert peer.hits[0][1]["messages"][0]["content"] == [{"type": "input_audio", "input_audio": {"format": fmt, "data": "YXVkaW8="}}]
        peer.output = message("ok")
        for item in [{"role": "user", "content": [{"type": "input_audio", "file_id": "file-a"}]},
                     {"type": "function_call_output", "call_id": "call_f", "output": [AUDIO]}]:
            call("chat-only", {"input": [item]}, 400)
            call("mixed", {"input": [item]})
            assert peer.hits[0][0] == "/native/v1/responses" and peer.hits[0][1]["input"] == [item]
        history = [{"role": "user", "content": [{"type": "input_video_reference", "execution": "client", "video_id": "demo"}]}]
        for output, result in [(META, {"duration_seconds": 1, "width": 128, "height": 128, "source_fps": 2, "has_audio": True}),
                               (READ, {"audio": {"start_seconds": 0, "audio_url": AUDIO["audio_url"]}}), (message("ok"), None)]:
            peer.output = output
            request = {"input": history, "tools": TOOLS, "store": False, "include": ["reasoning.encrypted_content"]}
            assert call("mixed", request)["output"] == [output]
            path, body = peer.hits[0]
            assert path == "/native/v1/responses" and body["input"] == history and body["tools"] == TOOLS
            if result:
                reply = {"type": output["type"] + "_output", "call_id": output["call_id"], "execution": "client", "output": result}
                if output == READ:
                    reply["status"] = "completed"
                history.extend([output, reply])
        for item in history:
            call("chat-only", {"input": [item]}, 400)
        call("chat-only", {"input": "read", "tools": TOOLS}, 400)
        followup = {"input": [history[-1]], "previous_response_id": "resp_prior"}
        assert "full input history" in str(call("codex-only", followup, 400))
        call("mixed", followup)
        assert peer.hits[0][0] == "/stateful/v1/responses" and peer.hits[0][1]["previous_response_id"] == "resp_prior"
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Peer) as server:
        server.hits = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            verify(Path(sys.argv[1]).resolve(), Path(directory), server)
        finally:
            server.shutdown()
    print("PASS media catalog, audio conversion, native video replay, stateful routing and pre-dispatch rejection")
