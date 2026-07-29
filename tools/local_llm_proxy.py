#!/usr/bin/env python3
"""ssh越しWSL内LLMへのOpenAI互換HTTP中継。

a remote GPU host's WSL-internal, only reachable via ssh llama.cpp (127.0.0.1:8003) を、
Mac上の http://127.0.0.1:18003 として見せる。TCPフォワードはWSLの
ネットワーク分離で不通のため、a comparable
`ssh <host> wsl.exe bash -s` + stdin スクリプト方式で中継する。

使い方:
  python3 tools/local_llm_proxy.py [--port 18003] [--ssh-host your-gpu-host] \
      [--remote-base http://127.0.0.1:8003]
  FORGE_CHEAP_BASE_URL=http://127.0.0.1:18003/v1 で forge から利用。

依存: ssh設定にControlMaster(接続使い回し)があること。無いと1呼び出し毎の
ssh確立で遅くなる(動作はする)。
"""
import argparse
import base64
import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REMOTE_TEMPLATE = """python3 - <<'PYEOF'
import base64, json, time, urllib.request, urllib.error
p = json.loads(base64.b64decode("{b64}"))
# サーバはオンデマンドロード式: 未ロード時は503即返し(実測ロード約40秒)。
# 503は最大90秒リトライして吸収する(the same retry behavior as a typical remote-LLM proxy)。
deadline = time.time() + 90
while True:
    req = urllib.request.Request(
        "{base}" + p["path"],
        data=json.dumps(p["body"]).encode() if p["body"] is not None else None,
        headers={{"Content-Type": "application/json"}},
        method=p["method"],
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = {{"status": r.status, "body": r.read().decode()}}
        break
    except urllib.error.HTTPError as e:
        out = {{"status": e.code, "body": e.read().decode(errors="replace")}}
        if e.code == 503 and time.time() < deadline:
            time.sleep(3)
            continue
        break
print(json.dumps(out))
PYEOF
"""


def make_handler(ssh_host: str, remote_base: str):
    class Handler(BaseHTTPRequestHandler):
        def _relay(self, method: str, body):
            payload = {"method": method, "path": self.path, "body": body}
            b64 = base64.b64encode(json.dumps(payload).encode()).decode()
            script = REMOTE_TEMPLATE.format(b64=b64, base=remote_base)
            proc = subprocess.run(
                ["ssh", ssh_host, "wsl.exe", "bash", "-s"],
                input=script, text=True, capture_output=True, timeout=330,
            )
            line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            try:
                out = json.loads(line)
            except (json.JSONDecodeError, IndexError):
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(
                    {"error": {"message": f"relay failed: {proc.stderr[:300]}"}}
                ).encode())
                return
            data = out["body"].encode()
            self.send_response(out["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._relay("GET", None)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n)) if n else None
            self._relay("POST", body)

        def log_message(self, fmt, *args):
            print(f"[proxy] {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18003)
    ap.add_argument("--ssh-host", default="your-gpu-host")
    ap.add_argument("--remote-base", default="http://127.0.0.1:8003")
    args = ap.parse_args()
    srv = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(args.ssh_host, args.remote_base)
    )
    print(f"[proxy] 127.0.0.1:{args.port} -> ssh {args.ssh_host} -> {args.remote_base}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
