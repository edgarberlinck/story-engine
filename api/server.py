"""Local HTTP API: POST JSON, receive the generated media bytes."""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer

from api.media import OPERATIONS, InvalidRequest

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 64 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error_response(self, status, message):
        self.respond(status, json.dumps({"error": message}).encode(), "application/json")

    def do_POST(self):
        operation = OPERATIONS.get(self.path.strip("/"))
        if operation is None:
            self.error_response(404, "Unknown endpoint")
            return
        if self.headers.get_content_type() != "application/json":
            self.error_response(415, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.error_response(400, "Invalid Content-Length")
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self.error_response(400, "Content-Length is missing or exceeds 64 MiB")
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise InvalidRequest("Request body must be a JSON object")
            body, content_type = operation(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, InvalidRequest) as exc:
            self.error_response(400, str(exc))
            return
        except Exception:
            logger.exception("Media generation failed")
            self.error_response(500, "Media generation failed; check server logs")
            return
        self.respond(200, body, content_type)


def main():
    parser = argparse.ArgumentParser(description="Story Engine media API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with HTTPServer((args.host, args.port), Handler) as server:
        logger.info("Serving on http://%s:%s", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
