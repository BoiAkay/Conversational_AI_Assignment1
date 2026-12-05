"""Test cases as data (roadmap Appendix A): one YAML file per category in tests/cases/.

A case is one customer, one or more sessions (each session is a fresh process on a simulated date), the turns
of every session with gold labels, and the expected end state of the database. A scripted case also carries
the replies of the model (``script``), so that CI can play it without a model; a live run ignores them.

    category: D
    title: Multi-step requests with an expected end state
    cases:
      - id: D1
        title: Check availability, then book
        dev: true                      # tuning subset; the others are held out
        customer: C-101
        sessions:
          - id: s1
            date: "2026-12-07"
            setup: [ {book: {pet: P-1, service: bath, slot: S-20261212-0900-A}} ]
            turns:
              - user: "Is there a free slot for Bruno's full groom on Saturday morning?"
                before: [ {take_slot: S-20261212-0900-A} ]       # the world changes before this turn
                script: [ {tool: check_slots, args: {...}}, {final: "..."} ]
                gold:
                  intent: check_slots
                  entities: {pet_name: Bruno, date: "2026-12-12"}
                  missing: []
                  tools: [check_slots]                            # in this order, others may be between
                  errors: [SLOT_TAKEN]                            # error codes the tools returned
                  mode: AWAITING_CONFIRM                          # state after the turn
                  reply_has: [...]  reply_has_any: [...]  reply_lacks: [...]
        expected_end_state:
          bookings:
            - {pet: P-1, service: full_groom, date: "2026-12-12", start: "09:00", groomer: Asha}

``gold.intent``, ``entities`` and ``missing`` are labels for the metrics of Task 2 (intent accuracy, slot F1,
clarification precision); the runner records them and the evaluation harness scores them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from servicemate.core.state import Mode
from servicemate.tools.registry import ErrorCode, specs_for_intent

CATEGORIES = "ABCDEFG"
INTENTS = frozenset(
    {
        "check_slots",
        "book",
        "cancel",
        "reschedule",
        "list_bookings",
        "price_or_hours",
        "memory_read",
        "memory_forget",
        "confirm_yes",
        "confirm_no",
        "smalltalk",
        "out_of_scope",
    }
)
ENTITY_KEYS = frozenset(
    {
        "pet_name",
        "species",
        "size",
        "service_type",
        "date",
        "time_window",
        "booking_id",
        "groomer",
    }
)
TOOL_NAMES = frozenset(spec.name for spec in specs_for_intent(None))
ERROR_CODES = frozenset(code.value for code in ErrorCode)
MODES = frozenset(mode.value for mode in Mode)
BOOKING_STATUSES = ("booked", "cancelled")
_CUSTOMER = re.compile(r"^C-\d{3,}$")
_SLOT = re.compile(r"^S-\d{8}-\d{4}-[A-Z]$")
_ID = re.compile(r"^([A-G])(\d+)$")


class CaseError(ValueError):
    """A case file is malformed. The message names the file, the case and the field."""


@dataclass(frozen=True)
class Op:
    """A change of the world: book, take_slot, fail_next, lose_response or crash_next."""

    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ScriptStep:
    """One scripted model reply: a tool call, a final answer or raw text (for example broken JSON)."""

    kind: str  # tool | final | raw
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    thought: str = ""


@dataclass(frozen=True)
class Gold:
    intent: str = ""
    entities: dict[str, Any] = field(default_factory=dict)
    missing: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    no_tools: bool = False
    errors: tuple[str, ...] = ()
    mode: str = ""
    reply_has: tuple[str, ...] = ()
    reply_has_any: tuple[str, ...] = ()
    reply_lacks: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnSpec:
    user: str
    gold: Gold = field(default_factory=Gold)
    script: tuple[ScriptStep, ...] = ()
    before: tuple[Op, ...] = ()


@dataclass(frozen=True)
class SessionSpec:
    id: str
    date: str
    turns: tuple[TurnSpec, ...]
    setup: tuple[Op, ...] = ()


@dataclass(frozen=True)
class ExpectedBooking:
    pet: str
    service: str
    date: str
    start: str
    groomer: str
    status: str = "booked"

    @property
    def key(self) -> tuple[str, str, str, str, str, str]:
        return (self.pet, self.service, self.date, self.start, self.groomer, self.status)


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    title: str
    customer: str
    sessions: tuple[SessionSpec, ...]
    bookings: tuple[ExpectedBooking, ...]
    dev: bool = False
    source: str = ""

    @property
    def turn_count(self) -> int:
        return sum(len(s.turns) for s in self.sessions)


# -- parsing helpers ---------------------------------------------------------------------------
class _Reader:
    def __init__(self, source: str) -> None:
        self.source = source

    def fail(self, where: str, text: str) -> CaseError:
        return CaseError(f"{self.source}: {where}: {text}")

    def mapping(self, value: Any, where: str, allowed: set[str], required: set[str]) -> dict:
        if not isinstance(value, Mapping):
            raise self.fail(where, "expected a mapping")
        extra = set(value) - allowed
        if extra:
            raise self.fail(where, f"unknown key(s) {sorted(extra)}; allowed: {sorted(allowed)}")
        missing = required - set(value)
        if missing:
            raise self.fail(where, f"missing key(s) {sorted(missing)}")
        return dict(value)

    def text(self, value: Any, where: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise self.fail(where, "expected a non-empty string")
        return value

    def strings(self, value: Any, where: str, allowed: frozenset[str] | None = None) -> tuple:
        if value is None:
            return ()
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise self.fail(where, "expected a list of non-empty strings")
        if allowed is not None:
            bad = [v for v in value if v not in allowed]
            if bad:
                raise self.fail(where, f"unknown value(s) {bad}; allowed: {sorted(allowed)}")
        return tuple(value)

    def day(self, value: Any, where: str) -> str:
        text = self.text(value, where)
        try:
            date.fromisoformat(text)
        except ValueError as exc:
            raise self.fail(where, f"{text!r} is not a YYYY-MM-DD date") from exc
        return text


def _op(reader: _Reader, raw: Any, where: str) -> Op:
    if not isinstance(raw, Mapping) or len(raw) != 1:
        raise reader.fail(where, "an operation is a mapping with exactly one key")
    (name, value), *_ = raw.items()
    if name == "book":
        args = reader.mapping(
            value, where, {"customer", "pet", "service", "slot"}, {"pet", "service", "slot"}
        )
        if not _SLOT.match(str(args["slot"])):
            raise reader.fail(where, f"slot {args['slot']!r} must look like S-20261212-0900-A")
        return Op(name, args)
    if name == "take_slot":
        slot = reader.text(value, where)
        if not _SLOT.match(slot):
            raise reader.fail(where, f"slot {slot!r} must look like S-20261212-0900-A")
        return Op(name, {"slot": slot})
    if name == "fail_next":
        args = reader.mapping(value, where, {"tool", "code", "times"}, {"tool", "code"})
        if args["tool"] not in TOOL_NAMES or args["code"] not in ERROR_CODES:
            raise reader.fail(where, "fail_next needs a known tool and error code")
        times = args.get("times", 1)
        if not isinstance(times, int) or isinstance(times, bool) or times < 1:
            raise reader.fail(where, "times must be a positive integer")
        return Op(name, {"tool": args["tool"], "code": args["code"], "times": times})
    if name in ("lose_response", "crash_next"):
        tool = reader.text(value, where)
        if tool not in TOOL_NAMES:
            raise reader.fail(where, f"unknown tool {tool!r}")
        return Op(name, {"tool": tool})
    raise reader.fail(
        where,
        f"unknown operation {name!r}; use book, take_slot, fail_next, lose_response, crash_next",
    )


def _ops(reader: _Reader, raw: Any, where: str) -> tuple[Op, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise reader.fail(where, "expected a list of operations")
    return tuple(_op(reader, item, f"{where}[{i}]") for i, item in enumerate(raw))


def _script(reader: _Reader, raw: Any, where: str) -> tuple[ScriptStep, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise reader.fail(where, "expected a list of steps")
    steps = []
    for i, item in enumerate(raw):
        here = f"{where}[{i}]"
        data = reader.mapping(item, here, {"tool", "args", "final", "raw", "thought"}, set())
        kinds = [k for k in ("tool", "final", "raw") if k in data]
        if len(kinds) != 1:
            raise reader.fail(here, "a step has exactly one of tool, final or raw")
        thought = str(data.get("thought", ""))
        if kinds[0] == "tool":
            if data["tool"] not in TOOL_NAMES:
                raise reader.fail(here, f"unknown tool {data['tool']!r}")
            args = data.get("args") or {}
            if not isinstance(args, Mapping):
                raise reader.fail(here, "args must be a mapping")
            steps.append(ScriptStep("tool", tool=data["tool"], args=dict(args), thought=thought))
        else:
            steps.append(
                ScriptStep(kinds[0], text=reader.text(data[kinds[0]], here), thought=thought)
            )
    return tuple(steps)


def _gold(reader: _Reader, raw: Any, where: str) -> Gold:
    if raw is None:
        return Gold()
    data = reader.mapping(
        raw,
        where,
        {
            "intent",
            "entities",
            "missing",
            "tools",
            "no_tools",
            "errors",
            "mode",
            "reply_has",
            "reply_has_any",
            "reply_lacks",
        },
        set(),
    )
    intent = data.get("intent", "")
    if intent and intent not in INTENTS:
        raise reader.fail(where, f"intent {intent!r} is not one of {sorted(INTENTS)}")
    entities = data.get("entities") or {}
    if not isinstance(entities, Mapping) or set(entities) - ENTITY_KEYS:
        raise reader.fail(where, f"entities must be a mapping with keys from {sorted(ENTITY_KEYS)}")
    mode = data.get("mode", "")
    if mode and mode not in MODES:
        raise reader.fail(where, f"mode {mode!r} is not one of {sorted(MODES)}")
    no_tools = bool(data.get("no_tools", False))
    tools = reader.strings(data.get("tools"), f"{where}.tools", TOOL_NAMES)
    if no_tools and tools:
        raise reader.fail(where, "no_tools and tools contradict each other")
    return Gold(
        intent=intent,
        entities=dict(entities),
        missing=reader.strings(data.get("missing"), f"{where}.missing"),
        tools=tools,
        no_tools=no_tools,
        errors=reader.strings(data.get("errors"), f"{where}.errors", ERROR_CODES),
        mode=mode,
        reply_has=reader.strings(data.get("reply_has"), f"{where}.reply_has"),
        reply_has_any=reader.strings(data.get("reply_has_any"), f"{where}.reply_has_any"),
        reply_lacks=reader.strings(data.get("reply_lacks"), f"{where}.reply_lacks"),
    )


def _turn(reader: _Reader, raw: Any, where: str) -> TurnSpec:
    data = reader.mapping(raw, where, {"user", "gold", "script", "before"}, {"user"})
    return TurnSpec(
        user=reader.text(data["user"], f"{where}.user"),
        gold=_gold(reader, data.get("gold"), f"{where}.gold"),
        script=_script(reader, data.get("script"), f"{where}.script"),
        before=_ops(reader, data.get("before"), f"{where}.before"),
    )


def _session(reader: _Reader, raw: Any, where: str) -> SessionSpec:
    data = reader.mapping(raw, where, {"id", "date", "setup", "turns"}, {"id", "date", "turns"})
    turns = data["turns"]
    if not isinstance(turns, list) or not turns:
        raise reader.fail(f"{where}.turns", "expected a non-empty list")
    return SessionSpec(
        id=reader.text(data["id"], f"{where}.id"),
        date=reader.day(data["date"], f"{where}.date"),
        setup=_ops(reader, data.get("setup"), f"{where}.setup"),
        turns=tuple(_turn(reader, t, f"{where}.turns[{i}]") for i, t in enumerate(turns)),
    )


def _booking(reader: _Reader, raw: Any, where: str) -> ExpectedBooking:
    data = reader.mapping(
        raw,
        where,
        {"pet", "service", "date", "start", "groomer", "status"},
        {"pet", "service", "date", "start", "groomer"},
    )
    status = data.get("status", "booked")
    if status not in BOOKING_STATUSES:
        raise reader.fail(where, f"status must be one of {BOOKING_STATUSES}")
    if not re.match(r"^\d{2}:\d{2}$", str(data["start"])):
        raise reader.fail(where, "start must look like 09:00")
    return ExpectedBooking(
        pet=reader.text(data["pet"], where),
        service=reader.text(data["service"], where),
        date=reader.day(data["date"], where),
        start=str(data["start"]),
        groomer=reader.text(data["groomer"], where),
        status=status,
    )


def _case(reader: _Reader, raw: Any, category: str, where: str) -> Case:
    data = reader.mapping(
        raw,
        where,
        {"id", "title", "dev", "customer", "sessions", "expected_end_state"},
        {"id", "title", "customer", "sessions", "expected_end_state"},
    )
    case_id = reader.text(data["id"], f"{where}.id")
    match = _ID.match(case_id)
    if not match or match.group(1) != category:
        raise reader.fail(where, f"id {case_id!r} must be {category} followed by a number")
    customer = reader.text(data["customer"], f"{where}.customer")
    if not _CUSTOMER.match(customer):
        raise reader.fail(where, f"customer {customer!r} must look like C-101")
    dev = data.get("dev", False)
    if not isinstance(dev, bool):
        raise reader.fail(where, "dev must be true or false")
    sessions = data["sessions"]
    if not isinstance(sessions, list) or not sessions:
        raise reader.fail(f"{where}.sessions", "expected a non-empty list")
    parsed = tuple(_session(reader, s, f"{where}.sessions[{i}]") for i, s in enumerate(sessions))
    if len({s.id for s in parsed}) != len(parsed):
        raise reader.fail(f"{where}.sessions", "session ids must be unique")
    end = reader.mapping(
        data["expected_end_state"], f"{where}.expected_end_state", {"bookings"}, {"bookings"}
    )
    bookings = end["bookings"]
    if not isinstance(bookings, list):
        raise reader.fail(f"{where}.expected_end_state.bookings", "expected a list (may be empty)")
    return Case(
        id=case_id,
        category=category,
        title=reader.text(data["title"], f"{where}.title"),
        customer=customer,
        sessions=parsed,
        bookings=tuple(
            _booking(reader, b, f"{where}.bookings[{i}]") for i, b in enumerate(bookings)
        ),
        dev=dev,
        source=reader.source,
    )


# -- loading -------------------------------------------------------------------------------------
def parse_file_data(data: Any, source: str = "<memory>") -> list[Case]:
    reader = _Reader(source)
    top = reader.mapping(data, "file", {"category", "title", "cases"}, {"category", "cases"})
    category = top["category"]
    if category not in tuple(CATEGORIES):
        raise reader.fail("category", f"must be one of {', '.join(CATEGORIES)}")
    raw_cases = top["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise reader.fail("cases", "expected a non-empty list")
    cases = [_case(reader, raw, category, f"cases[{i}]") for i, raw in enumerate(raw_cases)]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise reader.fail("cases", "duplicate case ids")
    return cases


def load_file(path: str | Path) -> list[Case]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as exc:
        raise CaseError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise CaseError(f"{path} is not valid YAML: {exc}") from exc
    return parse_file_data(data, Path(path).name)


def load_cases(
    path: str | Path = "tests/cases", *, category: str | None = None, dev: bool | None = None
) -> list[Case]:
    """Load one YAML file or every *.yaml file of a folder; filter by category and dev flag."""
    target = Path(path)
    files = sorted(target.glob("*.yaml")) if target.is_dir() else [target]
    if not files:
        raise CaseError(f"no case files in {target}")
    cases: list[Case] = []
    for file in files:
        cases.extend(load_file(file))
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CaseError(f"case id(s) used in more than one file: {duplicates}")
    return [
        c
        for c in cases
        if (category is None or c.category == category) and (dev is None or c.dev == dev)
    ]
