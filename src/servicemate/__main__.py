"""Command line: python -m servicemate demo | chat | models | cases | smoke | experiment | trace.

demo        runs the scripted offline demo (no network, no key).
chat        talks to the assistant in the terminal; --fake-backend uses the fake tools and in-memory stores
            with the real model (set the SERVICEMATE_LLM_* variables, see .env.example); --db FILE uses the
            real SQLite tools (the file is created and seeded when missing); --state-db FILE keeps the
            conversation state and the memory in SQLite between runs. Without any of the three flags it
            needs the logger of M4 as well.
models      list | download <id> | verify <id>: the local model files of configs/models.yaml (resumable,
            sha256 checked).
cases       list | run: the test cases of tests/cases. run plays them with the scripted model replies
            (no network) or, with --live, with the real model; both against the real SQLite tools.
smoke       checks a real model endpoint: connection, token usage, the 3,000-token cap, the JSON steps and
            one booking through the agent. The output never contains the key.
experiment  compare: ReAct against the baseline (Task 3(c)); optimise: the optimisations off and on
            (Task 5(b)). Runs the real model against fake tools and prints the tables.
trace       prints the lifecycle of one request from a JSON-lines log (Task 1(d)).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from servicemate.app.bootstrap import MissingComponent, build_app, build_dev_app
from servicemate.config import ConfigError, load_env_file, load_settings, make_llm_client
from servicemate.demo import run_demo
from servicemate.eval.cases import CATEGORIES, CaseError, load_cases
from servicemate.eval.runner import format_report, run_cases
from servicemate.experiments import run_experiment
from servicemate.llm.tokens import make_counter
from servicemate.models import (
    DEFAULT_CATALOG,
    HF_BASE,
    DownloadError,
    ModelCatalogError,
    run_models,
)
from servicemate.observability.logger import ListLogger
from servicemate.smoke import run_smoke
from servicemate.trace import lifecycle, pick_turn, read_jsonl, to_markdown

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
    chat.add_argument(
        "--db",
        help="SQLite file for the real tools (created and seeded when missing)",
    )
    chat.add_argument(
        "--state-db",
        help="SQLite file for the conversation state and the memory; they stay between runs",
    )

    smoke = commands.add_parser("smoke", help="check a real model endpoint")
    smoke.add_argument("--config", default=DEFAULT_CONFIG)
    smoke.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    smoke.add_argument("--session-date", default="2026-12-07", help="simulated today, YYYY-MM-DD")
    smoke.add_argument("--repeats", type=int, default=2, help="runs of the repeatability check")

    experiment = commands.add_parser("experiment", help="ReAct versus baseline, or optimisations")
    experiment.add_argument("kind", choices=("compare", "optimise"))
    experiment.add_argument("--config", default=DEFAULT_CONFIG)
    experiment.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )
    experiment.add_argument("--repeats", type=int, default=3, help="runs per scenario and variant")
    experiment.add_argument("--scenario", action="append", default=[], help="only this scenario")
    experiment.add_argument("--session-date", default="2026-12-07", help="simulated today")
    experiment.add_argument("--csv", help="write every run to this CSV file")
    experiment.add_argument(
        "--sessions-per-day", type=float, default=200, help="for the monthly cost"
    )
    experiment.add_argument(
        "--turns-per-session", type=float, default=6, help="for the monthly cost"
    )

    models = commands.add_parser("models", help="local model files: list, download, verify")
    models.add_argument("action", choices=("list", "download", "verify"))
    models.add_argument("model", nargs="?", help="model id, see 'models list'")
    models.add_argument("--catalog", default=DEFAULT_CATALOG)
    models.add_argument("--dest", default="models", help="folder for the model files")
    models.add_argument(
        "--base-url", default=HF_BASE, help="download server (default Hugging Face)"
    )

    cases = commands.add_parser("cases", help="list or run the test cases of tests/cases")
    cases.add_argument("action", choices=("list", "run"))
    cases.add_argument("--dir", default="tests/cases", help="folder with the case files")
    cases.add_argument("--category", choices=tuple(CATEGORIES))
    cases.add_argument("--case", action="append", default=[], help="only this case id")
    subset = cases.add_mutually_exclusive_group()
    subset.add_argument("--dev", action="store_true", help="only the dev (tuning) cases")
    subset.add_argument("--held-out", action="store_true", help="only the held-out cases")
    cases.add_argument("--live", action="store_true", help="real model instead of the scripts")
    cases.add_argument("--config", default=DEFAULT_CONFIG)
    cases.add_argument(
        "--env-file", default=".env", help="KEY=VALUE file; variables already set win"
    )

    trace = commands.add_parser("trace", help="lifecycle of one request from a JSON-lines log")
    trace.add_argument("--log", required=True, help="JSON-lines log file")
    trace.add_argument("--session", help="session id (default: the turn with the most model calls)")
    trace.add_argument("--turn", type=int, help="turn number within the session")
    return parser


def _chat(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    load_env_file(args.env_file)
    if args.agent:
        settings.agent.kind = args.agent
    if args.fake_backend and args.db:
        print("Use either --fake-backend or --db, not both.", file=sys.stderr)
        return 2
    if args.fake_backend or args.db or args.state_db:
        app = build_dev_app(
            settings, session_date=args.session_date, db_path=args.db, state_db=args.state_db
        )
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


def _cases(args: argparse.Namespace) -> int:
    dev = True if args.dev else (False if args.held_out else None)
    cases = load_cases(args.dir, category=args.category, dev=dev)
    if args.case:
        cases = [c for c in cases if c.id in set(args.case)]
    if not cases:
        print("servicemate: no case matches the filters", file=sys.stderr)
        return 2
    if args.action == "list":
        for case in cases:
            subset = "dev" if case.dev else "held-out"
            print(f"{case.id:<4} {subset:<9} {case.turn_count:>2} turns  {case.title}")
        print(f"{len(cases)} cases, {sum(c.dev for c in cases)} of them dev")
        return 0
    settings = load_settings(args.config)
    llm_for = None
    if args.live:
        load_env_file(args.env_file)
        client = make_llm_client(settings, None, make_counter(settings.llm.tokenizer))
        llm_for = lambda case: client  # noqa: E731
    results = run_cases(cases, settings=settings, llm_for=llm_for)
    for line in format_report(results):
        print(line)
    return 0 if all(r.passed for r in results) else 1


def _trace(args: argparse.Namespace) -> int:
    events = read_jsonl(args.log)
    picked = pick_turn(events)
    session = args.session or (picked[0] if picked else "")
    turn = args.turn or (picked[1] if picked else 0)
    rows = lifecycle(events, session_id=session, turn_id=turn)
    if not rows:
        print(
            f"servicemate: no events for session '{session}' turn {turn} in {args.log}",
            file=sys.stderr,
        )
        return 1
    print(f"Lifecycle of session {session}, turn {turn}\n")
    for line in to_markdown(rows):
        print(line)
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
                f"servicemate: {exc}. Use --fake-backend, --db or --state-db to try the agent.",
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
    if args.command == "experiment":
        try:
            settings = load_settings(args.config)
            load_env_file(args.env_file)
            return run_experiment(
                args.kind,
                settings,
                repeats=args.repeats,
                session_date=args.session_date,
                only=args.scenario,
                csv_path=args.csv,
                sessions_per_day=args.sessions_per_day,
                turns_per_session=args.turns_per_session,
            )
        except ConfigError as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "models":
        try:
            return run_models(
                args.action,
                args.model,
                catalog_path=args.catalog,
                dest=args.dest,
                base_url=args.base_url,
            )
        except (ModelCatalogError, DownloadError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "cases":
        try:
            return _cases(args)
        except (CaseError, ConfigError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    if args.command == "trace":
        try:
            return _trace(args)
        except (OSError, ValueError) as exc:
            print(f"servicemate: {exc}", file=sys.stderr)
            return 2
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
