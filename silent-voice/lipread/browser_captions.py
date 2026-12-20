"""Local, read-only feed for the optional browser overlay."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class CaptionFeed:
    def __init__(self, port=18792):
        self.text = ""

        class Handler(BaseHTTPRequestHandler):
            def do_GET(handler):
                if (handler.path != "/caption" or
                        handler.headers.get("Host") != f"127.0.0.1:{handler.server.server_port}" or
                        handler.headers.get("X-Silent-Voice") != "overlay"):
                    handler.send_error(403)
                    return
                payload = json.dumps({"text": self.text}).encode()
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Cache-Control", "no-store")
                handler.send_header("Content-Length", str(len(payload)))
                handler.end_headers()
                handler.wfile.write(payload)

            def log_message(handler, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
