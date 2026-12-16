"""Command line interface: ``mpa serve | demo | hardware | db upgrade | run-spec``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mpa.api.app import configure_logging, create_app
    from mpa.settings import Mode, get_settings

    settings = get_settings()
    host = args.host or settings.host
    if (
        settings.mode == Mode.LOCAL
        and host not in ("127.0.0.1", "localhost", "::1")
        and not settings.api_token
        and not args.i_understand
    ):
        print(
            "Refusing to bind to a non-loopback address without authentication. Set MPA_API_TOKEN "
            "(recommended), or pass --i-understand-this-exposes-my-machine to run without it.",
            file=sys.stderr,
        )
        return 2
    configure_logging()
    app = create_app(settings, static_dir=Path(args.static) if args.static else None)
    # The app logs its own requests (as JSON, with request ids).
    uvicorn.run(app, host=host, port=args.port or settings.port, log_config=None, access_log=False)
    return 0


def _demo(args: argparse.Namespace) -> int:
    try:
        from mpa.demo.pipeline import main
    except ImportError as exc:
        print(f"The demo needs extra libraries ({exc}). Run: pip install '.[demo]'", file=sys.stderr)
        return 2

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main(Path(args.out))
    return 0


def _hardware(args: argparse.Namespace) -> int:
    from mpa.engine.hardware.detect import detect

    print(json.dumps(detect().to_dict(), indent=2))
    return 0


def _db(args: argparse.Namespace) -> int:
    from mpa.migrations import upgrade
    from mpa.settings import get_settings

    s = get_settings()
    s.ensure_dirs()
    upgrade(s.effective_database_url)
    print(f"Database upgraded: {s.effective_database_url.split('://')[0]} at {s.home}")
    return 0


def _run_spec(args: argparse.Namespace) -> int:
    from mpa.engine.jobs.worker import main as worker_main

    return worker_main([args.spec])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mpa", description="MetaPerformanceAnalyzer")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="Run the API (and web UI if --static is given)")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--static", help="Directory containing the built web app")
    s.add_argument("--i-understand-this-exposes-my-machine", dest="i_understand", action="store_true")
    s.set_defaults(fn=_serve)
    d = sub.add_parser("demo", help="Run the original meta-learning demo pipeline")
    d.add_argument("--out", default="mpa-demo", help="Folder for the demo's data and plots")
    d.set_defaults(fn=_demo)
    sub.add_parser("hardware", help="Print detected hardware as JSON").set_defaults(fn=_hardware)
    db = sub.add_parser("db", help="Database maintenance")
    db.add_argument("action", choices=["upgrade"])
    db.set_defaults(fn=_db)
    r = sub.add_parser("run-spec", help="Run one job spec in this process (event stream on stdout)")
    r.add_argument("spec")
    r.set_defaults(fn=_run_spec)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
