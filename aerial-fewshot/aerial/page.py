"""The live page: a small web server on this machine, and the messages that it sends to the browser.

Messages go one way, as they happen (server-sent events). A browser that arrives late, or that is reloaded, first
gets everything since the beginning."""
from __future__ import annotations

import json
import queue
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HTML = Path(__file__).with_name("page.html")
PORT = 8765


class Page:
    def __init__(self, hello: dict, photo: Callable[[int], np.ndarray], port: int = PORT, wifi: bool = False) -> None:
        """hello: the first message, which describes the test. photo(i): the picture number i."""
        self.past, self.listeners, self.lock = [{"is": "hello", **hello}], set(), threading.Lock()
        self.photo, self.maps, self.examples = photo, {}, []
        self.go = threading.Event()              # cleared by the Pause button
        self.go.set()
        self.server = self._listen("0.0.0.0" if wifi else "127.0.0.1", port)
        port = self.server.server_port
        self.links = [f"http://127.0.0.1:{port}"] + ([f"http://{my_address()}:{port}"] if wifi else [])
        self.hosts = {link.removeprefix("http://") for link in self.links} | {f"localhost:{port}"}
        self.server.page, self.server.daemon_threads = self, True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def _listen(host: str, port: int) -> ThreadingHTTPServer:
        for p in range(port, port + 10):         # the first free one
            try:
                return ThreadingHTTPServer((host, p), Handler)
            except OSError:
                continue
        raise SystemExit(f"No free port between {port} and {port + 9}. Choose another one with --port.")

    def send(self, kind: str, keep: bool = True, **message) -> None:
        """keep: also for the browsers that arrive later."""
        message = {"is": kind, **message}
        with self.lock:
            if keep:
                self.past.append(message)
            for q in self.listeners:
                q.put(message)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def my_address() -> str:
    """Address of this machine on the local network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 1))          # nothing is sent: it only tells which way packets would go
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_) -> None:
        pass

    def _answer(self, content: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        page: Page = self.server.page
        if self.headers.get("Host") not in page.hosts:       # another web site trying to read this one
            return self._answer(b"", "text/plain", 403)
        path, _, side = self.path.partition("?side=")
        what, *numbers = path.strip("/").split("/")
        try:
            if what == "":
                self._answer(HTML.read_bytes(), "text/html; charset=utf-8")
            elif what == "events":
                self._events(page)
            elif what in ("photo", "example"):
                img = page.photo(int(numbers[0])) if what == "photo" else page.examples[int(numbers[0])]
                k = int(side or 1400) / max(img.shape[:2])
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
                self._answer(cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")
            elif what == "map":
                self._answer(page.maps[int(numbers[0])], "image/png")
            else:
                self._answer(b"", "text/plain", 404)
        except (ConnectionError, TimeoutError):
            pass                                              # the browser has left
        except (ValueError, IndexError, KeyError):
            self._answer(b"", "text/plain", 404)

    def do_POST(self) -> None:
        page: Page = self.server.page
        if self.headers.get("Host") not in page.hosts or self.path not in ("/pause", "/go"):
            return self._answer(b"", "text/plain", 403)
        page.go.set() if self.path == "/go" else page.go.clear()
        page.send("pause", on=self.path == "/pause")
        self._answer(b"ok", "text/plain")

    def _events(self, page: Page) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        q: queue.Queue = queue.Queue()
        with page.lock:
            for message in page.past:
                q.put(message)
            page.listeners.add(q)
        try:
            while True:
                try:
                    data = f"data: {json.dumps(q.get(timeout=15))}\n\n"
                except queue.Empty:
                    data = ": still here\n\n"                 # or the browser thinks that the line is dead
                self.wfile.write(data.encode())
                self.wfile.flush()
        finally:
            with page.lock:
                page.listeners.discard(q)
