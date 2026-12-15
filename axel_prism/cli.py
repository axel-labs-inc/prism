"""Command-line entry point for `axel-prism` (PyPI / uvx)."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .server import serve_viewer
from .tap import run_demo


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Default subcommand to `serve` when invoked as `axel-prism` or `axel-prism --port 8080`.
    if not raw or (raw[0].startswith("-") and raw[0] not in ("-h", "--help", "-v", "-V", "--version")):
        raw = ["serve", *raw]

    parser = argparse.ArgumentParser(
        prog="axel-prism",
        description="Axel Prism — real-time 3D GPU tensor microscope for MoE LLMs",
    )
    parser.add_argument("-v", "-V", "--version", action="version", version=f"axel-prism {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start the local Axel Prism explorer (default)")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    p_serve.add_argument("--open", action="store_true", help="Open Prism in the default browser")
    p_serve.add_argument("--model", default="", help="Default model query (e.g. deepseek)")
    p_serve.add_argument(
        "--no-download",
        action="store_true",
        help="Disable on-demand SHA-256 caching of official Blackwell traces",
    )

    p_demo = sub.add_parser("demo", help="Run a simulated live PrismTap SSE telemetry producer")
    p_demo.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_demo.add_argument("--port", type=int, default=8001, help="Port to bind (default: 8001)")

    args = parser.parse_args(raw)
    if args.command in ("serve", "demo") and not (0 <= args.port <= 65535):
        parser.error(f"invalid --port {args.port} (expected 0..65535)")
    if args.command == "demo":
        run_demo(host=args.host, port=args.port)
        return 0
    if args.command == "serve":
        serve_viewer(
            host=args.host,
            port=args.port,
            open_browser=args.open,
            model=args.model,
            allow_download=not args.no_download,
        )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
