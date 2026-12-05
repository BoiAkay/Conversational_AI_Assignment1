"""Play test cases against the real SQLite tools.

Scripted mode (no model): the replies of the model come from the ``script`` of each turn, so the run is
deterministic and CI can check the router, the manager, the tools and the database together. Live mode: pass
an LLM client; the scripts are ignored and the same gold checks and the end state are applied to what the
model did.

A session is a fresh process: the app and the database connection are rebuilt for every session (and after a
simulated crash), the database file and the conversation state persist between them.
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from servicemate.app.bootstrap import App, build_offline_app
from servicemate.clock import FrozenClock
from servicemate.config import Settings, load_settings
from servicemate.db import repo
from servicemate.eval.cases import Case, Gold, Op, ScriptStep, SessionSpec
from servicemate.llm.client import LLMClient
from servicemate.testing.fakes import FakeLLM, InMemoryMemoryStore, InMemoryStateStore, act, final
from servicemate.tools.faults import FaultInjector, SimulatedCrash
from servicemate.tools.grooming import SqliteToolRegistry

Booking = tuple[str, str, str, str, str, str]  # pet, service, date, start, groomer, status


@dataclass
class TurnOutcome:
    session: str
    user: str
    reply: str = ""
    route: str = ""
    intent: str = ""
    mode: str = ""
    tools: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    llm_calls: int = 0
    crashed: bool = False
    problems: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    case: Case
    turns: list[TurnOutcome] = field(default_factory=list)
    bookings: list[Booking] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # end state and database
    error: str = ""  # the run itself failed

    def all_problems(self) -> list[str]:
        found = [f"turn {i}: {p}" for i, t in enumerate(self.turns, 1) for p in t.problems]
        return ([self.error] if self.error else []) + found + self.problems

    @property
    def passed(self) -> bool:
        return not self.all_problems()


def script_items(steps: Sequence[ScriptStep]) -> list[str]:
    """The replies of the model as the agent protocol writes them."""
    items = []
    for step in steps:
        if step.kind == "tool":
            items.append(act(step.tool, step.args, step.thought))
        elif step.kind == "final":
            items.append(final(step.text, step.thought))
        else:
            items.append(step.text)
    return items


def _in_order(expected: Sequence[str], actual: Sequence[str]) -> bool:
    seen = iter(actual)
    return all(any(name == candidate for candidate in seen) for name in expected)


def check_turn(gold: Gold, outcome: TurnOutcome) -> list[str]:
    """Compare one turn with its gold labels."""
    problems = []
    if gold.no_tools and outcome.tools:
        problems.append(f"expected no tool call, got {outcome.tools}")
    if gold.tools and not _in_order(gold.tools, outcome.tools):
        problems.append(f"expected tools {list(gold.tools)} in this order, got {outcome.tools}")
    absent = [code for code in gold.errors if code not in outcome.errors]
    if absent:
        problems.append(f"expected tool error(s) {absent}, got {outcome.errors}")
    if gold.mode and outcome.mode != gold.mode:
        problems.append(f"expected mode {gold.mode}, got {outcome.mode}")
    reply = outcome.reply.lower()
    lacking = [w for w in gold.reply_has if w.lower() not in reply]
    if lacking:
        problems.append(f"the reply lacks {lacking}: {outcome.reply[:120]!r}")
    if gold.reply_has_any and not any(w.lower() in reply for w in gold.reply_has_any):
        problems.append(
            f"the reply has none of {list(gold.reply_has_any)}: {outcome.reply[:120]!r}"
        )
    present = [w for w in gold.reply_lacks if w.lower() in reply]
    if present:
        problems.append(f"the reply must not contain {present}: {outcome.reply[:120]!r}")
    return problems


class _Process:
    """One process: a registry with fault injection, a model and an app, over the shared database."""

    def __init__(
        self,
        case: Case,
        session: SessionSpec,
        settings: Settings,
        db_path: Path,
        states: InMemoryStateStore,
        memory: InMemoryMemoryStore,
        live_llm: LLMClient | None,
        pending_script: list[str],
    ) -> None:
        self.case = case
        self.clock = FrozenClock(session.date, settings.session.start_time)
        self.registry = SqliteToolRegistry(
            db_path, self.clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
        self.injector = FaultInjector(self.registry)
        self.fake = None if live_llm is not None else FakeLLM(pending_script)
        self.app: App = build_offline_app(
            settings=settings,
            session_date=session.date,
            llm=live_llm or self.fake,
            tools=self.injector,
            states=states,
            memory=memory,
            clock=self.clock,
            run_id=f"{case.id}/{session.id}",
            sleep=lambda seconds: None,
        )

    def apply(self, ops: Sequence[Op]) -> None:
        conn = self.registry.conn
        for op in ops:
            a = op.args
            if op.name == "book":
                with repo.transaction(conn):
                    repo.insert_booking(
                        conn,
                        repo.next_id(conn, "booking", "B"),
                        a.get("customer", self.case.customer),
                        repo.pet(conn, a["pet"]),
                        a["service"],
                        repo.slot(conn, a["slot"]),
                        self.clock.now(),
                    )
            elif op.name == "take_slot":
                self.registry.take_slot(a["slot"])
            elif op.name == "fail_next":
                self.injector.fail_next(a["tool"], a["code"], a["times"])
            elif op.name == "lose_response":
                self.injector.lose_next_response(a["tool"])
            elif op.name == "crash_next":
                self.injector.crash_next(a["tool"])

    def close(self) -> None:
        self.registry.close()


def _end_state(conn: Any, customer: str) -> list[Booking]:
    rows = conn.execute(
        "SELECT pet_id, service_type, date, start, groomer, status FROM bookings "
        "WHERE customer_id = ? ORDER BY date, start, booking_id",
        (customer,),
    ).fetchall()
    return [
        (r["pet_id"], r["service_type"], r["date"], r["start"], r["groomer"], r["status"])
        for r in rows
    ]


def _integrity(conn: Any) -> list[str]:
    problems = []
    twice_in_slot = conn.execute(
        "SELECT slot_id FROM bookings WHERE status = 'booked' GROUP BY slot_id HAVING COUNT(*) > 1"
    ).fetchall()
    twice_a_day = conn.execute(
        "SELECT pet_id, date FROM bookings WHERE status = 'booked' "
        "GROUP BY pet_id, date HAVING COUNT(*) > 1"
    ).fetchall()
    if twice_in_slot:
        problems.append(
            f"a slot holds two active bookings: {[r['slot_id'] for r in twice_in_slot]}"
        )
    if twice_a_day:
        problems.append(
            f"a pet has two active bookings on one day: {[tuple(r) for r in twice_a_day]}"
        )
    return problems


class _Stop(Exception):
    """Ends a case after a problem that makes the rest meaningless."""


def run_case(
    case: Case,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    workdir: str | Path | None = None,
) -> CaseResult:
    """Play one case on a fresh database. With ``llm`` the model is live, otherwise scripted."""
    settings = settings or load_settings()
    folder = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="servicemate-case-"))
    db_path = folder / f"{case.id}.db"
    for leftover in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        leftover.unlink(missing_ok=True)
    result = CaseResult(case)
    states = InMemoryStateStore()
    memory = InMemoryMemoryStore(FrozenClock(case.sessions[0].date, settings.session.start_time))
    process: _Process | None = None
    try:
        for session in case.sessions:
            script = [item for turn in session.turns for item in script_items(turn.script)]
            process = _Process(case, session, settings, db_path, states, memory, llm, script)
            process.apply(session.setup)
            for turn in session.turns:
                process.apply(turn.before)
                outcome = TurnOutcome(session.id, turn.user)
                result.turns.append(outcome)
                left_before = process.fake.remaining if process.fake else 0
                try:
                    turn_result = process.app.manager.handle_turn(
                        case.customer, session.id, turn.user
                    )
                except SimulatedCrash:  # the process dies; the next turn starts a new one
                    outcome.crashed = True
                    outcome.reply = "(the process crashed)"
                    remaining = process.fake.unused if process.fake else []
                    process.close()
                    process = _Process(
                        case, session, settings, db_path, states, memory, llm, remaining
                    )
                    outcome.problems.extend(check_turn(turn.gold, outcome))
                    continue
                except AssertionError as exc:
                    outcome.problems.append(f"the script has too few model replies ({exc})")
                    raise _Stop from exc
                outcome.reply = turn_result.reply
                outcome.route = turn_result.route
                outcome.intent = turn_result.intent
                outcome.mode = turn_result.mode
                outcome.llm_calls = turn_result.llm_calls
                outcome.tools = [t.tool for t in turn_result.tool_trace]
                outcome.errors = [t.error_code for t in turn_result.tool_trace if t.error_code]
                outcome.problems.extend(check_turn(turn.gold, outcome))
                if process.fake is not None:
                    used = left_before - process.fake.remaining
                    if used != len(turn.script):
                        outcome.problems.append(
                            f"the turn used {used} scripted model reply(ies), the script has {len(turn.script)}"
                        )
                        # keep the next turns in step: drop or skip nothing, just report
            if process is not None:
                process.close()
                process = None
        conn = repo.connect(db_path)
        try:
            result.bookings = _end_state(conn, case.customer)
            result.problems.extend(_integrity(conn))
        finally:
            conn.close()
        expected = Counter(b.key for b in case.bookings)
        actual = Counter(result.bookings)
        if expected != actual:
            result.problems.append(
                f"end state differs: expected {sorted(expected.elements())}, got {sorted(actual.elements())}"
            )
    except _Stop:
        pass
    except Exception as exc:  # a crash of the run is a result, not a reason to stop the other cases
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        if process is not None:
            process.close()
        if workdir is None:
            shutil.rmtree(folder, ignore_errors=True)
    return result


def run_cases(
    cases: Sequence[Case],
    *,
    settings: Settings | None = None,
    llm_for: Callable[[Case], LLMClient] | None = None,
    workdir: str | Path | None = None,
) -> list[CaseResult]:
    settings = settings or load_settings()
    return [
        run_case(
            case,
            settings=settings,
            llm=llm_for(case) if llm_for else None,
            workdir=workdir,
        )
        for case in cases
    ]


def format_report(results: Sequence[CaseResult]) -> list[str]:
    """One line per case, the problems indented below a failing case, and a summary line."""
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        dev = " dev" if r.case.dev else ""
        lines.append(f"{mark} {r.case.id:<4}{dev:<4} {r.case.title} ({r.case.turn_count} turns)")
        for problem in r.all_problems():
            lines.append(f"       - {problem}")
    passed = sum(r.passed for r in results)
    lines.append(f"{passed} of {len(results)} cases passed")
    return lines
