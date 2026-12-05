"""Composition root: one place that wires the real implementations; tests wire fakes.

M1 provides the LLM client, token counter, clock, prompt assembly, router, agents and manager. The
tool registry (M2), the state and memory stores (M3) and the audit logger (M4) are passed in until
those modules exist; build_offline_app wires the fakes for tests, CI and the demo.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from servicemate.agent.base import AgentConfig
from servicemate.agent.baseline import BaselineAgent
from servicemate.agent.protocol import (
    BASELINE_PLAN_PROTOCOL,
    BASELINE_REPLY_PROTOCOL,
    REACT_PROTOCOL,
    build_system_text,
    load_persona,
)
from servicemate.agent.react import ReActAgent
from servicemate.checks.verifier import ClaimVerifier
from servicemate.clock import Clock, FrozenClock, SessionClock
from servicemate.config import Settings, load_settings, make_llm_client
from servicemate.core.manager import ConversationManager, ManagerConfig
from servicemate.core.prompt import SimplePromptBuilder
from servicemate.core.router import IntentRouter
from servicemate.core.state import StateStore
from servicemate.llm.client import LLMClient
from servicemate.llm.tokens import TokenCounter, make_counter
from servicemate.memory.store import MemoryStore
from servicemate.observability.logger import AuditLogger, ListLogger
from servicemate.testing.fakes import (
    FakeBackend,
    FakeLLM,
    FakeToolRegistry,
    InMemoryMemoryStore,
    InMemoryStateStore,
    ScriptItem,
)
from servicemate.tools.grooming import SqliteToolRegistry
from servicemate.tools.registry import ToolRegistry


class MissingComponent(RuntimeError):
    pass


@dataclass
class App:
    manager: ConversationManager
    llm: LLMClient
    tools: ToolRegistry
    states: StateStore
    memory: MemoryStore
    logger: AuditLogger
    clock: Clock
    counter: TokenCounter
    settings: Settings
    run_id: str


def assemble(
    settings: Settings,
    *,
    llm: LLMClient,
    tools: ToolRegistry,
    states: StateStore,
    memory: MemoryStore,
    logger: AuditLogger,
    clock: Clock,
    counter: TokenCounter,
    verifier: ClaimVerifier | None = None,
    run_id: str = "",
    persona_path: str | None = None,
    sleep: Any = time.sleep,
) -> App:
    persona = load_persona(persona_path)
    budget = settings.budget
    agent_cfg = AgentConfig(
        max_steps=settings.agent.max_steps,
        temperature=settings.agent.temperature,
        max_tokens=settings.agent.max_tokens,
        retry_wait_s=settings.agent.tool_retry_wait_s,
        context_total=budget.context_total,
        reply_reserve=budget.reply_reserve,
    )
    prompts = SimplePromptBuilder(counter, limit=budget.prompt_target)
    react = ReActAgent(
        llm=llm,
        tools=tools,
        prompts=prompts,
        logger=logger,
        config=agent_cfg,
        system_text=build_system_text(persona, REACT_PROTOCOL),
        sleep=sleep,
    )
    baseline = BaselineAgent(
        llm=llm,
        tools=tools,
        prompts=prompts,
        logger=logger,
        config=agent_cfg,
        plan_system=build_system_text(persona, BASELINE_PLAN_PROTOCOL),
        reply_system=build_system_text(persona, BASELINE_REPLY_PROTOCOL),
        sleep=sleep,
    )
    manager = ConversationManager(
        tools=tools,
        state_store=states,
        memory=memory,
        agents={"react": react, "baseline": baseline},
        logger=logger,
        clock=clock,
        router=IntentRouter(),
        verifier=verifier,
        config=ManagerConfig(
            agent=settings.agent.kind,
            recent_turn_pairs=settings.agent.recent_turn_pairs,
            memory_tokens=budget.memory_tokens,
            read_back=settings.confirmation.read_back,
            retry_wait_s=settings.agent.tool_retry_wait_s,
            fast_path=settings.optimisations.fast_path,
            tool_pruning=settings.optimisations.tool_pruning,
        ),
        run_id=run_id,
        sleep=sleep,
    )
    return App(manager, llm, tools, states, memory, logger, clock, counter, settings, run_id)


def build_app(
    settings: Settings,
    *,
    session_date: str | date,
    tools: ToolRegistry | None = None,
    state_store: StateStore | None = None,
    memory: MemoryStore | None = None,
    logger: AuditLogger | None = None,
    llm: LLMClient | None = None,
    verifier: ClaimVerifier | None = None,
    run_id: str = "",
    persona_path: str | None = None,
) -> App:
    """Real wiring. Components that belong to M2, M3 and M4 must be supplied until they exist."""
    owners = (
        ("tools", tools, "M2: db/ and tools/grooming.py"),
        ("state_store", state_store, "M3: core/state.py SQLite store"),
        ("memory", memory, "M3: memory/ store"),
        ("logger", logger, "M4: observability/logger.py JSONL writer"),
    )
    missing = [f"{name} ({owner})" for name, value, owner in owners if value is None]
    if missing:
        raise MissingComponent("not available yet: " + ", ".join(missing))
    counter = make_counter(settings.llm.tokenizer)
    clock = SessionClock(session_date, settings.session.start_time)
    return assemble(
        settings,
        llm=llm or make_llm_client(settings, counter=counter),
        tools=tools,
        states=state_store,
        memory=memory,
        logger=logger,
        clock=clock,
        counter=counter,
        verifier=verifier,
        run_id=run_id,
        persona_path=persona_path,
    )


def build_dev_app(
    settings: Settings,
    *,
    session_date: str | date,
    env: Mapping[str, str] | None = None,
    run_id: str = "dev",
    persona_path: str | None = None,
    llm: LLMClient | None = None,
    backend: FakeBackend | None = None,
    db_path: str | Path | None = None,
    sleep: Any = time.sleep,
) -> App:
    """Real model, in-memory stores and log; fake tools, or the real SQLite tools when db_path is given."""
    counter = make_counter(settings.llm.tokenizer)
    clock = SessionClock(session_date, settings.session.start_time)
    tools: ToolRegistry
    if db_path is not None:
        tools = SqliteToolRegistry(
            db_path, clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
    else:
        tools = FakeToolRegistry(
            backend, clock, expiry_minutes=settings.confirmation.expiry_minutes
        )
    return assemble(
        settings,
        llm=llm or make_llm_client(settings, env, counter),
        tools=tools,
        states=InMemoryStateStore(),
        memory=InMemoryMemoryStore(clock, counter),
        logger=ListLogger(),
        clock=clock,
        counter=counter,
        run_id=run_id,
        persona_path=persona_path,
        sleep=sleep,
    )


def build_offline_app(
    script: Sequence[ScriptItem] = (),
    *,
    settings: Settings | None = None,
    session_date: str | date = "2026-12-07",
    backend: FakeBackend | None = None,
    states: StateStore | None = None,
    memory: MemoryStore | None = None,
    logger: AuditLogger | None = None,
    clock: Clock | None = None,
    llm: LLMClient | None = None,
    verifier: ClaimVerifier | None = None,
    run_id: str = "offline",
    sleep: Any = lambda seconds: None,
    tools: ToolRegistry | None = None,
) -> App:
    """Scripted model and in-memory stores and log by default; tools may be any registry."""
    settings = settings or load_settings()
    clock = clock or FrozenClock(session_date, settings.session.start_time)
    counter = make_counter("heuristic")
    tools = tools or FakeToolRegistry(
        backend, clock, expiry_minutes=settings.confirmation.expiry_minutes
    )
    return assemble(
        settings,
        llm=llm or FakeLLM(script, counter=counter),
        tools=tools,
        states=states or InMemoryStateStore(),
        memory=memory or InMemoryMemoryStore(clock),
        logger=logger or ListLogger(),
        clock=clock,
        counter=counter,
        verifier=verifier,
        run_id=run_id,
        sleep=sleep,
    )
