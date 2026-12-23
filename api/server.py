"""Local HTTP API.

Synchronous: ``POST /<operation>`` with a JSON body returns the media bytes.
Jobs (for long generations or short client timeouts):
``POST /jobs/<operation>`` returns 202 with a job id, ``GET /jobs/<id>``
reports progress and ``GET /jobs/<id>/result`` returns the media bytes.
"""

import argparse
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from api.jobs import default_queue
from api.media import OPERATIONS
from service import version

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 64 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, status, data, headers=None):
        self.respond(status, json.dumps(data).encode(), "application/json", headers)

    def error_response(self, status, message):
        self.json_response(status, {"error": message})

    def read_payload(self):
        if self.headers.get_content_type() != "application/json":
            raise _HttpError(415, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise _HttpError(400, "Invalid Content-Length") from None
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise _HttpError(400, "Content-Length is missing or exceeds 64 MiB")
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _HttpError(400, f"Invalid JSON: {exc}") from None
        if not isinstance(payload, dict):
            raise _HttpError(400, "Request body must be a JSON object")
        return payload

    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if parts == ["health"]:
            self.json_response(200, {
                "status": "ok", "version": version(), "operations": sorted(OPERATIONS),
                "jobs": default_queue().snapshot(),
            })
            return
        if len(parts) in (2, 3) and parts[0] == "jobs":
            job = default_queue().get(parts[1])
            if job is None:
                self.error_response(404, "Unknown or expired job")
            elif len(parts) == 2:
                self.json_response(200, job.summary())
            elif parts[2] != "result":
                self.error_response(404, "Unknown endpoint")
            else:
                self.send_result(job)
            return
        self.error_response(404, "Unknown endpoint")

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        background = len(parts) == 2 and parts[0] == "jobs"
        name = parts[1] if background else parts[0]
        if name not in OPERATIONS or len(parts) > (2 if background else 1):
            self.error_response(404, "Unknown endpoint")
            return
        try:
            payload = self.read_payload()
        except _HttpError as exc:
            self.error_response(exc.status, exc.message)
            return
        job = default_queue().submit(name, payload)
        if background:
            self.json_response(202, job.summary(), {"Location": f"/jobs/{job.id}"})
            return
        job.done.wait()
        self.send_result(job)

    def send_result(self, job):
        if not job.done.is_set():
            self.json_response(409, {"error": "Job is not finished", **job.summary()})
        elif job.status == "failed":
            self.error_response(400 if job.invalid else 500, job.error)
        else:
            self.respond(200, job.data, job.content_type)

    def log_request(self, code="-", size="-"):
        # Polling is frequent; only log requests that start work or fail.
        failed = str(code).isdigit() and int(code) >= 400
        level = logging.INFO if self.command == "POST" or failed else logging.DEBUG
        logger.log(level, "%s %s %s", self.command, self.path, code)

    def log_message(self, format, *args):
        logger.warning("%s: %s", self.address_string(), format % args)


class _HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


LOG_MAX_BYTES = 20 * 1024 * 1024
LOG_BACKUPS = 3


def redirect_output(log_file: Path) -> None:
    """Send stdout/stderr, including model subprocesses, to a rotated log file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if log_file.is_file() and log_file.stat().st_size > LOG_MAX_BYTES:
        for index in range(LOG_BACKUPS - 1, 0, -1):
            older = log_file.with_name(f"{log_file.name}.{index}")
            if older.exists():
                older.replace(log_file.with_name(f"{log_file.name}.{index + 1}"))
        log_file.replace(log_file.with_name(f"{log_file.name}.1"))
    fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Story Engine media API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-file", type=Path, help="Append all output to this file (rotated at 20 MB)")
    args = parser.parse_args(argv)
    if args.log_file:
        redirect_output(args.log_file)
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Story Engine %s starting", version())
    ThreadingHTTPServer.daemon_threads = True
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        logger.info("Serving on http://%s:%s", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
