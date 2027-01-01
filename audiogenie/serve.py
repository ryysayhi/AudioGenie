"""Run one long-lived model per process. Local clients share the same filesystem."""

import argparse
import importlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import traceback

from .tools import TOOLS
from .media import validate_wav


def make_server(model, adapter, port):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, obj):
            binary = isinstance(obj, bytes)
            data = obj if binary else json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type", "audio/wav" if binary else "application/json"
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                health = {"model": model, "ready": True}
                for key in ("model_name", "model_type"):
                    value = getattr(adapter, key, None)
                    if isinstance(value, str):
                        health[key] = value
                self.reply(200, health)
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            expected = "/listen" if model == "listener" else "/generate"
            if self.path != expected:
                return self.reply(404, {"error": "Unknown route"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2**20:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                with lock, TemporaryDirectory() as tmp:
                    if model == "listener":
                        result = {
                            "answer": adapter.listen(
                                Path(payload["audio"]), payload["question"]
                            )
                        }
                    else:
                        out = Path(tmp) / "output.wav"
                        adapter.generate(payload, out)
                        validate_wav(out)
                        result = out.read_bytes()
            except Exception as exc:
                traceback.print_exc()
                return self.reply(500, {"error": str(exc)})
            self.reply(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TOOLS)
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--options", type=Path, help="Local JSON object of adapter options"
    )
    parser.add_argument("--load-only", action="store_true")
    args = parser.parse_args()
    tool = TOOLS[args.name]
    module, cls = tool.adapter.split(".")
    factory = getattr(
        importlib.import_module(".adapters." + module, package="audiogenie"), cls
    )
    options = json.loads(args.options.read_text()) if args.options else {}
    adapter = factory(args.project.resolve(), args.device, **options)
    if getattr(adapter, "model_name", None):
        print(f"{args.name} checkpoint={adapter.model_name}", flush=True)
    if args.load_only:
        print(args.name, "loaded")
        return
    with make_server(args.name, adapter, args.port or tool.port) as server:
        print(args.name, "ready on", server.server_address, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
