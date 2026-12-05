"""Claim verifier contract (own improvement, M4).

The verifier sees the drafted reply and the tool calls of the turn and returns the reply to send.
M4's implementation replaces any reply that claims a booking, cancellation or change without a
matching successful tool result (and read-back). The manager always calls it; PassThroughVerifier is
the 'without verifier' arm of the false-success-claim experiment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from servicemate.agent.types import ToolCallRecord
from servicemate.core.state import ConversationState
from servicemate.tools.registry import CallContext


@runtime_checkable
class ClaimVerifier(Protocol):
    def verify(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
    ) -> str: ...


class PassThroughVerifier:
    def verify(
        self,
        reply: str,
        trace: Sequence[ToolCallRecord],
        state: ConversationState,
        ctx: CallContext,
    ) -> str:
        return reply
