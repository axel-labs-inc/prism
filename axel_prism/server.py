"""Zero-dependency local HTTP viewer server for `axel-prism` (PyPI / uvx)."""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen
import webbrowser

from . import __version__

KNOWN_TRACES: dict[str, str] = {
    "microscope.json": "a098bbea73aad25583074a6c443c66a0a95499958faacbb4fa1f3186dd8b7100",
    "deepseek_v41.json": "81e05ce885d8e33b3816b5af8c68f2dc0ffdd8312ce3a494b7ed5e15b036c0a1",
    "pelican.json": "ad51e433ee052a7af924fb95c2142c611add63db2c9077430c536d39a69739c2",
    "batch100.json": "9ae0de4dd00ee4ac4ba068e6b173db94cff8bdbc884f494ee9fd4b5ee2730c5f",
    "append511k.json": "606f4f331700da2c3b0bbaa8cce608ce05180ce58c2cf49d38c9dda86b52b6b3",
}

TRACE_MIRRORS: tuple[str, ...] = (
    "https://axel-labs.com/prism/traces",
    "https://raw.githubusercontent.com/axel-labs-inc/prism/main/traces",
)


def _cache_dir() -> Path:
    env = os.environ.get("AXEL_PRISM_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "axel-prism" / "traces").resolve()


def _index_html_bytes() -> bytes:
    pkg_dir = Path(__file__).resolve().parent
    for candidate in (pkg_dir / "_assets" / "index.html", pkg_dir.parent / "index.html"):
        if candidate.is_file():
            return candidate.read_bytes()
    raise FileNotFoundError("Axel Prism index.html asset not found")


def _local_trace_dir() -> Path | None:
    d = Path(__file__).resolve().parent.parent / "traces"
    return d if d.is_dir() else None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _TraceFetcher:
    def __init__(self, *, allow_download: bool = True) -> None:
        self.allow_download = allow_download
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _lock_for(self, name: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = threading.Lock()
                self._locks[name] = lock
            return lock

    def get(self, name: str) -> bytes | None:
        if name not in KNOWN_TRACES:
            return None
        local_dir = _local_trace_dir()
        if local_dir is not None:
            local = local_dir / name
            if local.is_file():
                return local.read_bytes()

        expected = KNOWN_TRACES[name]
        cache_dir = _cache_dir()
        cached = cache_dir / name
        with self._lock_for(name):
            if cached.is_file():
                data = cached.read_bytes()
                if _sha256(data) == expected:
                    return data
            if not self.allow_download:
                return None
            for mirror in TRACE_MIRRORS:
                url = f"{mirror}/{name}"
                try:
                    print(f"Caching verified Blackwell trace {name} from {mirror}...")
                    req = Request(url, headers={"User-Agent": f"axel-prism/{__version__}"})
                    with urlopen(req, timeout=45) as resp:
                        if getattr(resp, "status", 200) != 200:
                            continue
                        data = resp.read()
                    got = _sha256(data)
                    if got != expected:
                        print(f"SHA-256 mismatch for {name} from {url}: got {got}, expected {expected}")
                        continue
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp = cache_dir / f".{name}.{os.getpid()}.{time.time_ns()}.tmp"
                    try:
                        tmp.write_bytes(data)
                        tmp.replace(cached)
                        print(f"Cached {name} ({len(data) / 1048576:.2f} MB, SHA-256 verified) -> {cached}")
                    except OSError:
                        try:
                            tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                    return data
                except Exception as exc:
                    print(f"Mirror failed ({url}): {exc}")
            return None


def serve_viewer(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = False,
    model: str = "",
    allow_download: bool = True,
) -> None:
    """Serve the Axel Prism UI and local/verified Blackwell traces."""
    index_bytes = _index_html_bytes()
    fetcher = _TraceFetcher(allow_download=allow_download)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def do_GET(self) -> None:
            try:
                path = unquote(urlparse(self.path).path)
            except ValueError:
                self._send(400, "text/plain; charset=utf-8", b"Bad request")
                return
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", index_bytes)
                return
            if path.startswith("/prism/traces/"):
                path = path[len("/prism") :]
            if path.startswith("/traces/"):
                name = path[len("/traces/") :]
                if "/" not in name and name in KNOWN_TRACES:
                    data = fetcher.get(name)
                    if data is not None:
                        self._send(200, "application/json; charset=utf-8", data)
                        return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

    if not (0 <= port <= 65535):
        raise ValueError(f"Invalid --port {port} (expected 0..65535)")
    srv = ThreadingHTTPServer((host, port), Handler)
    actual_port = srv.server_address[1]
    host_url = f"[{host}]" if ":" in host and not host.startswith("[") else host
    base = f"http://{host_url}:{actual_port}"
    target = f"{base}/?model={quote(model)}" if model else base
    print(f"Axel Prism ready at {target}", flush=True)
    if open_browser:
        try:
            webbrowser.open(target)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
