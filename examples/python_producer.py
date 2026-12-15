#!/usr/bin/env python3
"""Minimal zero-dependency Python producer for Axel Prism v1–v1.2.

Re-exports PrismTap, encode_q8, and decode_q8 from axel_prism.tap so there is
a single canonical implementation whether run from a git clone or installed via pip.

Quick demo:
    python3 examples/python_producer.py --demo --port 8001
    # Then open Axel Prism -> Traces & live source -> Connect -> http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct execution from a git checkout without `pip install`.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from axel_prism.tap import PrismTap, decode_q8, encode_q8, run_demo  # noqa: E402

__all__ = ["PrismTap", "encode_q8", "decode_q8", "run_demo"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Axel Prism v1.2 zero-dependency Python producer")
    p.add_argument("--demo", action="store_true", help="Run a simulated live stream to test the connection")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    args = p.parse_args()
    if args.demo:
        run_demo(args.host, args.port)
    else:
        p.print_help()
