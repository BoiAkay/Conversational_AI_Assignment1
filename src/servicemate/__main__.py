"""Command line: python -m servicemate demo | chat | smoke.

demo   runs the scripted offline demo (no network, no key).
chat   talks to the assistant in the terminal; --fake-backend uses the fake tools and in-memory stores
       with the real model (set the SERVICEMATE_LLM_* variables, see .env.example). Without the flag it
       needs the real tools, state store, memory and logger of M2, M3 and M4.
smoke  checks a real model endpoint: connection, token usage, the 3,000-token cap, the JSON steps and
       one booking through the agent. The output never contains the key.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from servicemate.app.bootstrap import MissingComponent, build_app, build_dev_app
from servicemate.config import ConfigError, load_env_file, load_settings
from servicemate.demo import run_demo
from servicemate.observability.logger import ListLogger
from servicemate.smoke import run_smoke

DEFAULT_CONFIG = "configs/settings.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="servicemate", description="ServiceMate grooming assistant"
    )
    commands = parser.add_subparsers(dest="command")

    demo = commands.add_parser("demo", help="scripted offline demo")
    demo.add_argument("--session-date", default="2026-12-07", help="simulated today, YYYY-MM-DD")

    chat = commands.add_parser("chat", help="talk to the assistant in the terminal")
    chat.add_argument("--customer", required=True, help="customer id, for example C-101")
    chat.add_argument("--session-id", default="cli-1")
    chat.add_argument("--session-date", required=True, help="simulated today, YYYY-MM-DD")
    chat.add_argument("--config", default=DEFAULT_CONFIG)
    chat.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    chat.add_argument("--agent", choices=("react", "baseline"), help="overrides agent.kind")
    chat.add_argument(
        "--fake-backend",
        action="store_true",
        help="fake tools and in-memory stores with the real model",
    )

    smoke = commands.add_parser("smoke", help="check a real model endpoint")
    smoke.add_argument("--config", default=DEFAULT_CONFIG)
    smoke.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    smoke.add_argument("--session-date", default="2026-12-07", help="simulated today, YYYY-MM-DD")
    smoke.add_argument("--repeats", type=int, default=2, help="runs of the repeatability check")
    return parser


def _chat(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    load_env_file(args.env_file)
    if args.agent:
        settings.agent.kind = args.agent
    if args.fake_backend:
        app = build_dev_app(settings, session_date=args.session_date)
    else:
        app = build_app(settings, session_date=args.session_date)  # raises MissingComponent for now
    print(
        f"ServiceMate ({settings.agent.kind} agent). Simulated today: {args.session_date}. Type /quit to leave."
    )

    def read_line() -> str | None:
        try:
            return input("You: ")
        except (EOFError, KeyboardInterrupt):
            return None

    app.manager.run_session(
        args.customer, args.session_id, read_line, lambda reply: print(f"ServiceMate: {reply}\n")
    )
    if isinstance(app.logger, ListLogger):
        calls = app.logger.of_type("llm_call")
        tokens = sum(c.get("prompt_tokens_api", 0) + c.get("completion_tokens", 0) for c in calls)
        print(f"Model calls: {len(calls)}, tokens used: {tokens}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(session_date=args.session_date)
    if args.command == "chat":
        try:
            return _chat(args)
        except MissingComponent as exc:
            print(
                f"servicemate: {exc}. Use --fake-backend to try the agent with fake tools.",
                file=sys.stderr,
            )
            return 2
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "smoke":
        try:
            settings = load_settings(args.config)
            load_env_file(args.env_file)
            return run_smoke(settings, session_date=args.session_date, repeats=args.repeats)
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
