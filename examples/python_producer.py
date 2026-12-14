#!/usr/bin/env python3
"""Minimal zero-dependency Python producer for the Axel Prism live protocol v1.

Drop PrismTap into any Python inference loop (PyTorch, vLLM, SGLang, HuggingFace,
MLX) and call tap.push_token(...) from your host completion callback. When no
browser tab is attached (tap.active is False), skip telemetry work completely so
detached decode overhead stays at 0%.

Quick demo:
    python3 examples/python_producer.py --demo --port 8001
    # Then open Axel Prism -> Traces & live source -> Connect -> http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import struct
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid


class PrismTap:
    """Thread-safe bounded ring buffer + SSE/poll server for Axel Prism v1."""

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
    ) -> None:
        if truth not in ("LIVE ENGINE", "SIMULATED LIVE"):
            raise ValueError("truth must be 'LIVE ENGINE' or 'SIMULATED LIVE'")
        self.identity = {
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
        self._subscribers = 0
        self._poll_lease_until = 0.0

    @property
    def active(self) -> bool:
        """True while at least one SSE client or recent poller is attached."""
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
            return payload, self._route_seq, self._event_seq, self._states_hash

    def serve_forever(self, host: str = "127.0.0.1", port: int = 8001) -> ThreadingHTTPServer:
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
                    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                    self.send_response(200)
                    self._cors()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                with tap._lock:
                    tap._subscribers += 1
                try:
                    cur_since, cur_ev, cur_hash, cur_boot = since, ev_since, shash, bid
                    while True:
                        payload, cur_since, cur_ev, cur_hash = tap.build_delta(
                            since=cur_since,
                            events_since=cur_ev,
                            compact=compact,
                            states_hash=cur_hash,
                            boot_id=cur_boot,
                        )
                        cur_boot = tap.identity["boot_id"]
                        frame = f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                        with tap._lock:
                            tap._cond.wait(timeout=0.06)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with tap._lock:
                        tap._subscribers -= 1

        server = ThreadingHTTPServer((host, port), Handler)
        return server


def _run_demo(host: str, port: int) -> None:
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Axel Prism v1 zero-dependency Python producer")
    p.add_argument("--demo", action="store_true", help="Run a simulated live stream to test the connection")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    args = p.parse_args()
    if args.demo:
        _run_demo(args.host, args.port)
    else:
        p.print_help()
