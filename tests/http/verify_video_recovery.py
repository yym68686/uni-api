"""No external service or model. Restart with a task on the second slot."""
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

TASK = "fixture-sensitive-task-id"
SECRET = "fixture-video-secret"
CALLER = "fixture-owner"


class Peer(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def handle_task(self):
        self.server.hits.append((self.command, self.headers.get("Authorization")))
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        data = json.dumps({"id": TASK, "status": "queued" if self.command == "POST" else "completed"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = handle_task


def run(binary, root, peer):
    db = root / "tasks.sqlite"
    port = free_port()
    env = {k:v for k,v in os.environ.items() if k in ("PATH","HOME","LANG","TMPDIR")}
    env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(root/"api.json"),
               RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root/"snapshot.json"),
               UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root/"ledger"),
               RUST_REQUEST_SPOOL_DIRECTORY=str(root/"spool"), UNI_API_VIDEO_TASK_DB=str(db),
               RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0", RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0",
               NO_PROXY="127.0.0.1,localhost")

    def call(method, path, key=CALLER, body=None):
        conn = http.client.HTTPConnection("127.0.0.1",port,timeout=5)
        try:
            conn.request(method,path,json.dumps(body) if body else None,
                         {"Authorization":"Bearer "+key,"Content-Type":"application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    for n, keys in enumerate([[SECRET], ["other-slot",SECRET], ["new-key"]]):
        config = {"providers":[{"provider":"callxyq","api":keys,"engine":"gpt","model":["sora-2"],
                               "base_url":f"http://127.0.0.1:{peer.server_port}"}],
                  "api_keys":[{"api":key,"role":"user","model":["all"]} for key in [CALLER,"second-user"]]}
        (root/"api.json").write_text(json.dumps(config))
        with subprocess.Popen([binary],cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as gateway:
            try:
                for _ in range(200):
                    try:
                        if call("GET","/healthz")[0] == 200:
                            break
                    except OSError:
                        time.sleep(.05)
                if n == 0:
                    code, response = call("POST","/v1/video/tasks",body={"model":"sora-2","prompt":"fixture"})
                    assert code == 200 and response["id"] == TASK, (code,response)
                    assert db.is_file()
                    assert all(v.encode() not in db.read_bytes() for v in (TASK,SECRET,CALLER))
                elif n == 1:
                    assert call("GET","/v1/video/tasks/"+TASK,"second-user")[0] == 404
                    code, response = call("GET","/v1/video/tasks/"+TASK)
                    assert code == 200 and response["status"] == "succeeded", (code,response)
                else:
                    assert call("GET","/v1/video/tasks/"+TASK)[0] == 503
            finally:
                gateway.terminate()
                gateway.wait(timeout=10)
    assert peer.hits == [("POST","Bearer "+SECRET),("GET","Bearer "+SECRET)]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root, ThreadingHTTPServer(("127.0.0.1",0),Peer) as peer:
        peer.hits = []
        threading.Thread(target=peer.serve_forever,daemon=True).start()
        try:
            run(str(Path(sys.argv[1]).resolve()), Path(root),peer)
        finally:
            peer.shutdown()
    print("PASS video affinity across restart, caller isolation, slot reorder and removal")
