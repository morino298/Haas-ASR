"""Local web dictation UI server shared by the ONNX and GGUF examples.

Uses only Python's stdlib ``http.server`` so it runs on macOS, Linux, and Windows
without extra dependencies.

A POST body is the audio as raw little-endian float32 samples. A request that starts a
transcription may put the custom word list (UTF-8, one entry per line) before the audio
and give its size in bytes in the ``X-Words-Bytes`` header.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import numpy as np

_HTML_PATH = Path(__file__).with_suffix(".html")
# Cap raw PCM request bodies (~16 minutes of 16 kHz float32 audio).
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_WORDS_BYTES = 1024 * 1024
SOCKET_TIMEOUT_SECONDS = 15.0
# A request body must arrive within BODY_GRACE_SECONDS plus the time its size takes at
# MIN_BODY_BYTES_PER_SECOND: the server handles one request at a time, so a client that
# sends slowly would otherwise hold up every other one.
BODY_GRACE_SECONDS = 10.0
MIN_BODY_BYTES_PER_SECOND = 64 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_HEADER_INT = re.compile(r"[0-9]{1,12}")
# Live transcription while recording (``ondevice.common.live``): "stream" (models with
# streaming) or "draft" (draft and commit, any model).
LIVE_METHODS = ("stream", "draft")


class DictationBackend(Protocol):
    def info(self) -> dict[str, Any]: ...
    def transcribe(
        self, audio: np.ndarray, *, mode: str | None, follow: bool, words: list[str]
    ) -> dict[str, Any]: ...
    def enroll(self, audio: np.ndarray) -> dict[str, Any]: ...
    def stream_start(
        self, *, mode: str | None, follow: bool, words: list[str], method: str
    ) -> str: ...
    def stream_push(self, session_id: str, audio: np.ndarray) -> dict[str, Any]: ...
    def stream_finish(self, session_id: str, tail: np.ndarray) -> dict[str, Any]: ...


def _parse_words(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip()]


def result(text: str, seconds: float, elapsed: float) -> dict[str, Any]:
    """What a backend returns for a transcript: the text, the audio's length and the
    compute time in seconds, and their ratio."""
    return {
        "text": text,
        "seconds": seconds,
        "elapsed": elapsed,
        "rtfx": seconds / elapsed if elapsed > 0 else 0.0,
    }


def add_server_arguments(parser: argparse.ArgumentParser, port: int = 8765) -> None:
    """The options every dictation example takes for its server; `port` is the default."""
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on; a request is answered only if its Host header names "
        "this address or a loopback name (127.0.0.1, localhost, [::1])",
    )
    parser.add_argument("--port", type=int, default=port, help="port to listen on")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")


class _RequestError(Exception):
    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def make_dictation_server(
    backend: DictationBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create the local dictation HTTP server (exposed for testing)."""
    html_bytes = _HTML_PATH.read_bytes()
    lock = threading.Lock()
    loopback_hosts = {"127.0.0.1", "localhost", "::1", "[::1]"}
    # Filled in once the server is bound and its port is known (port 0 picks a free one).
    allowed_hosts: set[str] = set()
    allowed_origins: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        timeout = SOCKET_TIMEOUT_SECONDS

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_origin_and_host(self) -> bool:
            req_host = (self.headers.get("Host") or "").strip().lower()
            if req_host not in allowed_hosts:
                self._send_json({"error": "forbidden host"}, status=HTTPStatus.FORBIDDEN)
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in allowed_origins:
                self._send_json({"error": "forbidden origin"}, status=HTTPStatus.FORBIDDEN)
                return False
            return True

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _header_int(self, name: str, default: int | None = None) -> int:
            """A header holding a size: ASCII digits only. `default` stands for a missing
            header; without one the header is required."""
            value = self.headers.get(name)
            if value is None:
                if default is None:
                    raise _RequestError(f"missing {name}", HTTPStatus.LENGTH_REQUIRED)
                return default
            if not _HEADER_INT.fullmatch(value):
                raise _RequestError(f"invalid {name}")
            return int(value)

        def _read_exactly(self, length: int) -> bytes:
            """`length` bytes of the body, or a 408 if they do not arrive in time."""
            deadline = time.monotonic() + BODY_GRACE_SECONDS + length / MIN_BODY_BYTES_PER_SECOND
            parts, remaining = [], length
            try:
                while remaining:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError
                    self.connection.settimeout(min(left, SOCKET_TIMEOUT_SECONDS))
                    part = self.rfile.read1(min(remaining, _READ_CHUNK_BYTES))
                    if not part:
                        raise _RequestError("truncated request body")
                    parts.append(part)
                    remaining -= len(part)
            except TimeoutError:
                self.close_connection = True
                raise _RequestError(
                    "the request body took too long to arrive", HTTPStatus.REQUEST_TIMEOUT
                ) from None
            finally:
                self.connection.settimeout(SOCKET_TIMEOUT_SECONDS)
            return b"".join(parts)

        def _read_body(self) -> tuple[list[str], np.ndarray]:
            """The word list and the audio of a POST body. A body within the size limit is
            read whole before anything else is checked, so that the client, which may still
            be sending it, gets the error message; a larger one is refused unread. A POST
            must give its Content-Length (an empty body has 0); chunked bodies are refused."""
            try:
                if self.headers.get("Transfer-Encoding") is not None:
                    raise _RequestError(
                        "Transfer-Encoding is not supported", HTTPStatus.NOT_IMPLEMENTED
                    )
                length = self._header_int("Content-Length")
                if length > MAX_BODY_BYTES:
                    raise _RequestError(
                        "request body too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                    )
            except _RequestError:
                self.close_connection = True  # the unread body cannot be skipped
                raise
            raw = self._read_exactly(length)
            words_length = self._header_int("X-Words-Bytes", default=0)
            if words_length > min(length, MAX_WORDS_BYTES):
                raise _RequestError("invalid X-Words-Bytes")
            if (length - words_length) % 4 != 0:
                raise _RequestError("PCM float32 body length must be a multiple of 4 bytes")
            try:
                words = _parse_words(raw[:words_length].decode("utf-8"))
            except UnicodeDecodeError as err:
                raise _RequestError("the word list is not UTF-8") from err
            return words, np.frombuffer(raw[words_length:], dtype="<f4").copy()

        def do_GET(self) -> None:
            if not self._check_origin_and_host():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/api/info":
                try:
                    self._send_json(backend.info())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_origin_and_host():
                return
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", [None])[0]
            follow = qs.get("follow", ["0"])[0] == "1"
            sid = qs.get("session_id", [""])[0]
            method = qs.get("method", ["stream"])[0]
            try:
                # One request at a time, its body included: at most one body is in memory.
                with lock:
                    words, pcm = self._read_body()
                    if parsed.path == "/api/transcribe":
                        out = backend.transcribe(pcm, mode=mode, follow=follow, words=words)
                    elif parsed.path == "/api/enroll":
                        out = backend.enroll(pcm)
                    elif parsed.path == "/api/stream/start":
                        if method not in LIVE_METHODS:
                            raise _RequestError(f"method must be one of {LIVE_METHODS}")
                        out = {
                            "session_id": backend.stream_start(
                                mode=mode, follow=follow, words=words, method=method
                            )
                        }
                    elif parsed.path == "/api/stream/push":
                        out = backend.stream_push(sid, pcm)
                    elif parsed.path == "/api/stream/finish":
                        out = backend.stream_finish(sid, pcm)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                self._send_json(out)
            except _RequestError as exc:
                self._send_json({"error": str(exc)}, status=exc.status)
            except KeyError:
                self._send_json({"error": "unknown stream session"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    if host not in loopback_hosts:
        print(
            f"warning: binding unauthenticated dictation server to non-loopback host {host}",
            file=sys.stderr,
        )
    server = ThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_address[1]
    allowed_hosts.update(f"{h}:{actual_port}" for h in (host, "127.0.0.1", "localhost", "[::1]"))
    allowed_origins.update(f"http://{h}" for h in allowed_hosts)
    return server


def serve_dictation_ui(
    backend: DictationBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    server = make_dictation_server(backend, host=host, port=port)
    actual_port = server.server_address[1]
    url_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{url_host}:{actual_port}"
    print(f"Haas dictation UI running at {url} (Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping…")
    finally:
        server.server_close()
