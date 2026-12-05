"""ReAct loop (think -> act -> observe -> repeat) with stopping rules and error adaptation.

Stopping rules (roadmap, Task 3(b)): final answer; pending confirmation; step limit; the same tool call
with the same arguments twice in a row; budget overflow; two consecutive tool errors of the same code.
Write tools never execute here: the tool layer answers pending_confirmation and the turn ends so the
customer can confirm. Adaptation calls made by code (not chosen by the model) do not reset the error
streak and are not subject to the repeated-call rule.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from servicemate.agent.adapter import ErrorAdapter
from servicemate.agent.base import AgentBase, AgentConfig, Usage, observation_text
from servicemate.agent.decision import ParseOutcome, StepDecision, parse_decision
from servicemate.agent.messages import (
    SAFE_INVALID_OUTPUT,
    SAFE_LLM_DOWN,
    SAFE_REPEATED,
    SAFE_SHORTEN,
    SAFE_STEP_LIMIT,
    already_done_text,
    confirmation_text,
    honest_failure,
)
from servicemate.agent.protocol import DEFAULT_PERSONA, REACT_PROTOCOL, build_system_text
from servicemate.agent.types import AgentRequest, AgentResult, ToolCallRecord
from servicemate.core.prompt import PromptBuilder
from servicemate.core.state import PendingAction
from servicemate.llm.client import LLMClient, LLMError, Message
from servicemate.observability.logger import AuditLogger, BoundLogger
from servicemate.tools.registry import ErrorCode, ToolRegistry, ToolSpec

DecisionValidator = Callable[[StepDecision, AgentRequest], list[str]]


class ReActAgent(AgentBase):
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: ToolRegistry,
        prompts: PromptBuilder,
        logger: AuditLogger,
        config: AgentConfig | None = None,
        system_text: str | None = None,
        adapter: ErrorAdapter | None = None,
        validator: DecisionValidator | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            llm=llm,
            tools=tools,
            prompts=prompts,
            logger=logger,
            system_text=system_text or build_system_text(DEFAULT_PERSONA, REACT_PROTOCOL),
            config=config,
            sleep=sleep,
        )
        self._adapter = adapter or ErrorAdapter(self.cfg.retry_wait_s)
        self._validator = validator

    def run(self, req: AgentRequest) -> AgentResult:
        cfg = self.cfg
        log = self._bind(req)
        specs = self._specs(req)
        kinds = {s.name: s.kind.value for s in specs}
        all_kinds = self._all_kinds()
        scratch: list[Message] = []
        trace: list[ToolCallRecord] = []
        usage = Usage()
        slots: dict[str, Any] = {}
        missing: list[str] | None = None
        memory: dict[str, Any] | None = None
        last_signature: tuple[str, str] | None = None
        streak_code, streak_len = "", 0
        corrections = 0
        retried: set[tuple[str, str]] = set()
        limit = req.max_steps or cfg.max_steps

        def finish(
            reply: str,
            stop: str,
            step: int,
            pending: PendingAction | None = None,
            last_error: dict[str, Any] | None = None,
        ) -> AgentResult:
            return AgentResult(
                reply=reply,
                stop_reason=stop,
                tool_trace=trace,
                pending_action=pending,
                slots_update=slots,
                missing=missing,
                memory_candidate=memory,
                last_error=last_error,
                llm_calls=usage.llm_calls,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                steps=step,
            )

        for step in range(1, limit + 1):
            ctx = req.ctx.with_step(step)
            packed = self._pack(req, specs, scratch, "react_step", log, step)
            if packed is None:
                return finish(SAFE_SHORTEN, "budget_overflow", step)
            try:
                response = self._call_llm(
                    packed, "react_step", step, cfg.max_tokens, cfg.temperature, log, usage
                )
            except LLMError as exc:
                log.event(
                    "error", kind="llm_error", step_id=step, status=exc.status, message=str(exc)
                )
                return finish(SAFE_LLM_DOWN, "llm_error", step)

            decision = self._accept(
                parse_decision(response.text), response.text, req, specs, scratch, step, log, usage
            )
            if decision is None:
                return finish(SAFE_INVALID_OUTPUT, "invalid_output", step)
            slots.update(decision.slots)
            if decision.missing is not None:
                missing = decision.missing
            if decision.memory:
                memory = decision.memory
            if decision.final is not None:
                return finish(decision.final, "final", step)

            call = decision.action
            assert call is not None  # parse_decision guarantees one of action/final
            if call.signature == last_signature:
                log.event("error", kind="repeated_call", step_id=step, tool_name=call.tool)
                return finish(SAFE_REPEATED, "repeated_call", step)
            last_signature = call.signature

            action_json = json.dumps(
                {"thought": decision.thought, "action": {"tool": call.tool, "args": call.args}},
                separators=(",", ":"),
            )
            result = self._execute(call, ctx, kinds, "model", log, trace)
            while True:
                if result.is_pending:
                    pending = PendingAction.from_result(result)
                    if pending is None:
                        err = {
                            "code": ErrorCode.INTERNAL.value,
                            "tool": call.tool,
                            "message": "incomplete pending action",
                        }
                        return finish(
                            honest_failure(ErrorCode.INTERNAL.value),
                            "tool_error",
                            step,
                            last_error=err,
                        )
                    return finish(
                        confirmation_text(pending.summary), "pending_confirmation", step, pending
                    )
                if result.is_already_done:
                    return finish(already_done_text(result.data), "already_done", step)
                if result.is_ok:
                    streak_code, streak_len = "", 0
                    scratch += [
                        Message("assistant", action_json),
                        Message("user", observation_text(call.tool, result)),
                    ]
                    break

                code = result.error_code
                streak_len = streak_len + 1 if code == streak_code else 1
                streak_code = code
                last_error = {"code": code, "tool": call.tool, "message": result.message}
                if streak_len >= 2:
                    return finish(
                        honest_failure(code, result.message),
                        "repeated_error",
                        step,
                        last_error=last_error,
                    )
                plan = self._adapter.adapt(
                    code,
                    call,
                    trace,
                    message=result.message,
                    retried=call.signature in retried,
                    corrections=corrections,
                )
                log.event(
                    "recovery",
                    step_id=step,
                    kind="tool_error",
                    error_code=code,
                    adaptation=plan.action,
                )
                if plan.action == "stop":
                    return finish(
                        plan.reply or honest_failure(code, result.message),
                        "tool_error",
                        step,
                        last_error=last_error,
                    )
                if plan.action == "retry":
                    retried.add(call.signature)
                    self._sleep(plan.wait_s)
                    result = self._execute(call, ctx, kinds, "adaptation", log, trace)
                    continue
                if code == ErrorCode.INVALID_ARGS:
                    corrections += 1
                note = plan.hint
                if plan.action == "auto_call" and plan.auto_call is not None:
                    auto = self._execute(plan.auto_call, ctx, all_kinds, "adaptation", log, trace)
                    note += "\n" + observation_text(plan.auto_call.tool, auto)
                scratch += [
                    Message("assistant", action_json),
                    Message("user", observation_text(call.tool, result, note)),
                ]
                break

        return finish(SAFE_STEP_LIMIT, "step_limit", limit)

    # -- validation and recovery ------------------------------------------
    def _accept(
        self,
        outcome: ParseOutcome,
        raw: str,
        req: AgentRequest,
        specs: list[ToolSpec],
        scratch: list[Message],
        step: int,
        log: BoundLogger,
        usage: Usage,
    ) -> StepDecision | None:
        decision, errors = outcome.decision, list(outcome.errors)
        if decision is not None and self._validator is not None:
            errors = list(self._validator(decision, req))
            if errors:
                decision = None
        log.event(
            "validation",
            step_id=step,
            ok=decision is not None,
            errors=errors,
            repaired=outcome.repaired,
            text=raw,
        )
        if decision is not None:
            if outcome.repaired:
                log.event("recovery", step_id=step, rung=1, outcome="fixed")
            return decision
        return self._reask(raw, errors, req, specs, scratch, step, log, usage)

    def _reask(
        self,
        raw: str,
        errors: list[str],
        req: AgentRequest,
        specs: list[ToolSpec],
        scratch: list[Message],
        step: int,
        log: BoundLogger,
        usage: Usage,
    ) -> StepDecision | None:
        """Recovery rung 2: one re-ask at temperature 0 with the validator message."""
        note = (
            "Your last reply was not valid: "
            + "; ".join(errors)
            + ". Reply again with ONE valid JSON object as specified."
        )
        retry_scratch = scratch + [Message("assistant", raw), Message("user", note)]
        packed = self._pack(req, specs, retry_scratch, "recovery", log, step)
        if packed is None:
            log.event("recovery", step_id=step, rung=2, outcome="budget_overflow")
            return None
        try:
            response = self._call_llm(
                packed, "recovery", step, self.cfg.recovery_max_tokens, 0.0, log, usage
            )
        except LLMError as exc:
            log.event("recovery", step_id=step, rung=2, outcome="llm_error", message=str(exc))
            return None
        outcome = parse_decision(response.text)
        decision = outcome.decision
        if decision is not None and self._validator is not None and self._validator(decision, req):
            decision = None
        log.event(
            "recovery",
            step_id=step,
            rung=2,
            outcome="fixed" if decision else "failed",
            errors=outcome.errors,
        )
        return decision
