"""Zero-dependency Python producer and Q8Blob helpers for Axel Prism v1–v1.2."""

from __future__ import annotations

import base64
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import struct
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid


def encode_q8(values: Sequence[float]) -> dict[str, Any]:
    """Encode finite floats into a Prism v1.1/v1.2 symmetric Q8Blob (~6x-46x smaller)."""
    nums = [float(x) for x in values]
    if not nums:
        raise ValueError("values must be non-empty")
    peak = 0.0
    for x in nums:
        if not math.isfinite(x):
            raise ValueError("encode_q8 requires strictly finite numbers")
        ax = abs(x)
        if ax > peak:
            peak = ax
    scale = max(peak / 127.0, 1e-30) if peak > 0.0 else 1e-6
    inv = 1.0 / scale
    if not math.isfinite(inv):
        scale = 1e-6
        inv = 1e6
    buf = bytearray(len(nums))
    for i, x in enumerate(nums):
        q = int(round(x * inv))
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        buf[i] = q & 0xFF
    return {"q8": base64.b64encode(bytes(buf)).decode("ascii"), "scale": scale}


def decode_q8(blob: dict[str, Any]) -> list[float]:
    """Decode a Prism Q8Blob back into Python floats."""
    raw = base64.b64decode(blob["q8"])
    scale = float(blob["scale"])
    bias = float(blob.get("bias", 0.0))
    return [bias + (b - 256 if b > 127 else b) * scale for b in raw]


class PrismTap:
    """Thread-safe bounded ring buffer + read-only SSE/poll server for Axel Prism.

    Check ``tap.active`` on your decode hot path and skip tensor capture whenever
    it is ``False`` to keep detached inference overhead at 0.00%.
    """

    def __init__(
        self,
        *,
        model: str,
        layers: list[str],
        experts: int,
        top_k: int,
        hardware: str = "Local GPU",
        rev: str = "dev",
        mode: str = "custom",
        truth: str = "LIVE ENGINE",
        capacity: int = 512,
        hidden_size: int | None = None,
        moe_intermediate: int | None = None,
        hc_mult: int | None = None,
        kv_sources: list[int] | None = None,
        index_layers: list[int] | None = None,
        engram_layers: list[int] | None = None,
        compress_boundary: int | None = None,
        dspark_layers: list[int] | None = None,
        prompt_tokens: list[str] | None = None,
    ) -> None:
        if truth not in ("LIVE ENGINE", "SIMULATED LIVE"):
            raise ValueError("truth must be 'LIVE ENGINE' or 'SIMULATED LIVE'")
        identity: dict[str, Any] = {
            "boot_id": str(uuid.uuid4()),
            "truth": truth,
            "mode": mode,
            "model": model,
            "rev": rev,
            "hardware": hardware,
            "layers": list(layers),
            "experts": int(experts),
            "topK": int(top_k),
        }
        if hidden_size is not None:
            identity["hiddenSize"] = int(hidden_size)
        if moe_intermediate is not None:
            identity["moeIntermediate"] = int(moe_intermediate)
        if hc_mult is not None:
            identity["hcMult"] = int(hc_mult)
        if kv_sources is not None:
            identity["kvSources"] = [int(i) for i in kv_sources]
        if index_layers is not None:
            identity["indexLayers"] = [int(i) for i in index_layers]
        if engram_layers is not None:
            identity["engramLayers"] = [int(i) for i in engram_layers]
        if compress_boundary is not None:
            identity["compressBoundary"] = int(compress_boundary)
        if dspark_layers is not None:
            identity["dsparkLayers"] = [int(i) for i in dspark_layers]
        if prompt_tokens is not None:
            identity["promptTokens"] = list(prompt_tokens)
        self.identity = identity

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._routes: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._events: deque[dict[str, Any]] = deque(maxlen=128)
        self._route_seq = 0
        self._event_seq = 0
        self._t0_ns = time.monotonic_ns()
        self._last_t_us = 0
        self._stats: dict[str, Any] = {"tokS": 0.0, "acceptedLen": 1.0, "roundMs": 0.0, "draftKV": 0}
        self._states_hash = "0"
        self._states: dict[str, str] | None = None
        self._embedding_source: dict[str, Any] | None = None
        self._embedding_reader: Callable[[int], bytes] | None = None
        self._embedding_cache: OrderedDict[int, str] = OrderedDict()
        self._embedding_lock = threading.Lock()
        self._subscribers = 0
        self._poll_lease_until = 0.0

    def set_embedding_source(
        self, *, checkpoint: str, revision: str, tensor: str, row_count: int,
        read_bf16: Callable[[int], bytes], prompt_last_id: int | None = None,
    ) -> None:
        """Opt in before the first token. Read one unmodified little-endian BF16 row
        from local CPU storage by vocabulary ID. Reads run on the subscriber thread.
        Only enable this for weights you intend to share with connected viewers.
        """
        if not all(isinstance(s, str) and 0 < len(s) <= 1024 for s in (checkpoint, revision, tensor)):
            raise ValueError("Missing embedding source")
        if type(row_count) is not int or not 0 < row_count <= (1 << 53) - 1 or not callable(read_bf16):
            raise ValueError("Invalid row count or reader")
        if prompt_last_id is not None and (
            not self.identity.get("promptTokens") or type(prompt_last_id) is not int or not 0 <= prompt_last_id < row_count
        ):
            raise ValueError("Expected a last prompt token and its vocabulary ID")
        with self._lock:
            if self._route_seq or self._embedding_source is not None:
                raise RuntimeError("Choose one embedding source before recording")
            if prompt_last_id is not None:
                self.identity["promptLastId"] = prompt_last_id
            self._embedding_reader = read_bf16
            self._embedding_source = {
                "checkpoint": checkpoint, "revision": revision, "tensor": tensor,
                "rowCount": row_count, "encoding": "bf16le",
            }

    def _embedding_rows(self, ids: set[int]) -> dict[str, str]:
        source = self._embedding_source
        reader = self._embedding_reader
        assert source and reader
        default_width = 5120 if self.identity["model"].startswith("DeepSeek-V4.1-Flash") else 2048
        width = self.identity.get("hiddenSize", default_width)
        result = {}
        # Separate lock from push_token. Slow disk reads cannot block the producer.
        with self._embedding_lock:
            for token_id in sorted(ids):
                if not 0 <= token_id < source["rowCount"]:
                    continue
                if token_id not in self._embedding_cache:
                    buf = reader(token_id)
                    if len(buf) != 2 * width or any(
                        (v & 0x7F80) == 0x7F80 for (v,) in struct.iter_unpack("<H", buf)
                    ):
                        raise ValueError(f"Invalid BF16 row {token_id}")
                    self._embedding_cache[token_id] = base64.b64encode(buf).decode("ascii")
                    if len(self._embedding_cache) > min(2048, 16777216 // width):
                        self._embedding_cache.popitem(last=False)
                self._embedding_cache.move_to_end(token_id)
                result[str(token_id)] = self._embedding_cache[token_id]
        return result

    @property
    def active(self) -> bool:
        """True while at least one SSE viewer or recent poller is attached."""
        with self._lock:
            return self._subscribers > 0 or time.monotonic() < self._poll_lease_until

    def _next_t_us(self) -> int:
        now = (time.monotonic_ns() - self._t0_ns) // 1000
        if now < self._last_t_us:
            now = self._last_t_us
        self._last_t_us = now
        return now

    def set_residency(self, tiers: str) -> None:
        """Update per-expert tier residency string ('G'/'R'/'N'/'?', length = layers * experts)."""
        expected = len(self.identity["layers"]) * self.identity["experts"]
        if len(tiers) != expected:
            raise ValueError(f"tiers length {len(tiers)} != {expected}")
        if any(ch not in "GRN?" for ch in tiers):
            raise ValueError("tiers must contain only 'G', 'R', 'N', or '?'")
        with self._lock:
            nxt = int(self._states_hash, 16) + 1
            self._states_hash = format(nxt, "x")
            self._states = {"tiers": tiers}
            self._cond.notify_all()

    def push_event(self, message: str) -> None:
        with self._lock:
            self._event_seq += 1
            self._events.append({"seq": self._event_seq, "tUs": self._next_t_us(), "message": message[:1024]})
            self._cond.notify_all()

    def push_token(
        self,
        *,
        token: int,
        routes: list[list[int] | None],
        weights: list[list[float] | None] | None = None,
        text: str | None = None,
        token_id: int | None = None,
        spec: str | None = None,
        vector: list[float] | None = None,
        probs: list[dict[str, Any]] | None = None,
        logit_lens: list[list[dict[str, Any]] | None] | None = None,
        layer_norms: list[float] | None = None,
        parents: list[int] | None = None,
        node_text: list[str] | None = None,
        verdicts: list[str] | None = None,
        slices: dict[str, dict[str, Any]] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        """Record one committed token step. Safe to call from any thread."""
        with self._lock:
            self._route_seq += 1
            t_us = self._next_t_us()
            row: dict[str, Any] = {
                "seq": self._route_seq,
                "tUs": t_us,
                "token": int(token),
                "routes": routes,
            }
            if weights is not None:
                row["weights"] = weights
            if text is not None:
                row["text"] = text
            if token_id is not None:
                row["id"] = int(token_id)
            if spec is not None:
                row["spec"] = spec
            if vector is not None:
                row["vector"] = vector
            if probs is not None:
                row["probs"] = probs
            if logit_lens is not None:
                row["logitLens"] = logit_lens
            if layer_norms is not None:
                row["layerNorms"] = layer_norms
            if parents is not None:
                row["parents"] = parents
            if node_text is not None:
                row["nodeText"] = node_text
            if verdicts is not None:
                row["verdicts"] = verdicts
            if slices is not None:
                row["slices"] = slices
            if stats is not None:
                self._stats = dict(stats)
                row["stats"] = dict(stats)
            if self._states is not None:
                row["stateHash"] = self._states_hash
            # Validate strict RFC 8259 JSON (rejects NaN/Infinity before entering the ring buffer).
            json.dumps(row, allow_nan=False)
            self._routes.append(row)
            self._cond.notify_all()

    def _pack_routes(self, routes: list[list[int] | None]) -> str | None:
        if any(layer is None for layer in routes):
            return None
        wide = self.identity["experts"] > 256
        buf = bytearray()
        for layer in routes:
            assert layer is not None
            for eid in layer:
                buf += struct.pack("<H" if wide else "B", eid)
        return base64.b64encode(bytes(buf)).decode("ascii")

    def build_delta(
        self,
        *,
        since: int,
        events_since: int,
        compact: bool,
        states_hash: str,
        boot_id: str,
    ) -> tuple[dict[str, Any], int, int, str]:
        with self._lock:
            reset = (
                (bool(boot_id) and boot_id != self.identity["boot_id"])
                or since > self._route_seq
                or events_since > self._event_seq
            )
            out_routes = []
            for row in self._routes:
                if not reset and row["seq"] <= since:
                    continue
                if compact:
                    packed = self._pack_routes(row["routes"])
                    if packed is not None:
                        copy = {k: v for k, v in row.items() if k != "routes"}
                        copy["packed"] = packed
                        out_routes.append(copy)
                        continue
                out_routes.append(row)
            out_events = [e for e in self._events if reset or e["seq"] > events_since]
            payload: dict[str, Any] = {
                **self.identity,
                "stats": self._stats,
                "route_seq": self._route_seq,
                "event_seq": self._event_seq,
                "states_hash": self._states_hash,
                "routes": out_routes,
                "events": out_events,
            }
            if self._states is not None and (reset or states_hash != self._states_hash):
                payload["states"] = self._states
            source = self._embedding_source
            if source is not None:
                ids = {r["id"] for r in out_routes if "id" in r}
                if out_routes and out_routes[0]["seq"] == 1 and "promptLastId" in self.identity:
                    ids.add(self.identity["promptLastId"])
                if not reset and since and ids:
                    # A reconnect without a cursor needs a full window, including cached IDs.
                    ids.difference_update(r["id"] for r in self._routes if r["seq"] <= since and "id" in r)
        if source is not None and ids:
            payload["embeddings"] = {**source, "rows": self._embedding_rows(ids)}
        return payload, payload["route_seq"], payload["event_seq"], payload["states_hash"]

    def serve_forever(self, host: str = "127.0.0.1", port: int = 8001) -> ThreadingHTTPServer:
        """Create and return the ThreadingHTTPServer exposing /v1/prism/{stream,poll}."""
        tap = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache, no-store, no-transform")

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self._cors()
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path not in ("/v1/prism/poll", "/v1/prism/stream", "/v1/atlas/poll", "/v1/atlas/stream"):
                    self.send_response(404)
                    self._cors()
                    self.end_headers()
                    return
                q = parse_qs(parsed.query)
                try:
                    since = int(q.get("since", ["0"])[0])
                    ev_since = int(q.get("events_since", ["0"])[0])
                    if since < 0 or ev_since < 0:
                        raise ValueError
                except ValueError:
                    self.send_response(400)
                    self._cors()
                    self.end_headers()
                    return
                compact = q.get("compact", ["0"])[0] == "1"
                shash = q.get("states_hash", [""])[0]
                bid = q.get("boot_id", [""])[0]

                if parsed.path.endswith("/poll"):
                    with tap._lock:
                        tap._poll_lease_until = time.monotonic() + 2.0
                    payload, _, _, _ = tap.build_delta(
                        since=since, events_since=ev_since, compact=compact, states_hash=shash, boot_id=bid
                    )
                    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    self.send_response(200)
                    self._cors()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.close_connection = True
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                with tap._lock:
                    tap._subscribers += 1
                try:
                    cur_since, cur_ev, cur_hash, cur_boot = since, ev_since, shash, bid
                    first_frame = True
                    last_heartbeat = time.monotonic()
                    while True:
                        payload, next_since, next_ev, next_hash = tap.build_delta(
                            since=cur_since,
                            events_since=cur_ev,
                            compact=compact,
                            states_hash=cur_hash,
                            boot_id=cur_boot,
                        )
                        now_m = time.monotonic()
                        has_change = (
                            first_frame
                            or next_since != cur_since
                            or next_ev != cur_ev
                            or next_hash != cur_hash
                            or cur_boot != tap.identity["boot_id"]
                        )
                        if has_change or (now_m - last_heartbeat) >= 1.0:
                            cur_since, cur_ev, cur_hash = next_since, next_ev, next_hash
                            cur_boot = tap.identity["boot_id"]
                            first_frame = False
                            last_heartbeat = now_m
                            frame = f"data: {json.dumps(payload, separators=(',', ':'), allow_nan=False)}\n\n".encode("utf-8")
                            self.wfile.write(frame)
                            self.wfile.flush()
                        with tap._lock:
                            tap._cond.wait(timeout=0.06)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with tap._lock:
                        tap._subscribers -= 1

        return ThreadingHTTPServer((host, port), Handler)

    def start(self, host: str = "127.0.0.1", port: int = 8001) -> tuple[ThreadingHTTPServer, threading.Thread]:
        """Start the telemetry server on a daemon thread in one call."""
        srv = self.serve_forever(host, port)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        return srv, thread


def run_demo(host: str = "127.0.0.1", port: int = 8001) -> None:
    """Run a simulated live Qwen4-topology PrismTap stream for quick connection testing."""
    layers = ["QSA" if i % 4 == 3 else "GDN" for i in range(40)]
    tap = PrismTap(
        model="Qwen4-35B-A3B-FP8",
        layers=layers,
        experts=256,
        top_k=8,
        hardware="Python demo producer",
        rev="python-example-1",
        mode="qwen4",
        truth="SIMULATED LIVE",
    )
    words = ["Hello", " from", " Python", " PrismTap", "!", " Real", " engines", " emit", " router", " IDs", " here", ".\n"]

    def feed() -> None:
        step = 0
        while True:
            step += 1
            routes = [[(l * 7 + step * 3 + j * 19) % 256 for j in range(8)] for l in range(40)]
            raw = [1.0 / (j + 1) for j in range(8)]
            s = sum(raw)
            weights = [[round(w / s, 5) for w in raw] for _ in range(40)]
            vec = [round(0.7 * math.sin(i * 0.4 + step * 0.2), 4) for i in range(64)]
            tap.push_token(
                token=step,
                routes=routes,
                weights=weights,
                text=words[(step - 1) % len(words)],
                token_id=100 + (step % 500),
                spec="accepted" if step % 3 else "target",
                vector=vec,
                stats={"tokS": 240.0, "acceptedLen": 3.2, "roundMs": 13.3, "draftKV": 0},
            )
            if step % 6 == 0:
                tap.push_event(f"Step {step} · 240.0 tok/s")
            time.sleep(0.12)

    threading.Thread(target=feed, daemon=True).start()
    srv = tap.serve_forever(host, port)
    print(f"Python PrismTap demo running on http://{host}:{port}")
    print(f"Connect from Axel Prism -> http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
