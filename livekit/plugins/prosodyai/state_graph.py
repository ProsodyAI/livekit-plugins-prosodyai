"""Live fleet state, Merkle-UUIDv5 StateGraph REST client, and XGrammar 2 reasoning handles."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from opentelemetry.propagate import inject as inject_trace_context
from pydantic import BaseModel, ConfigDict

from .gateway import API_KEY_HEADER, DEFAULT_ORIGIN, gateway_http_origin
from .slot import (
    DirectiveRead,
    Firing,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ReasonStarted,
    SlotFirstAudio,
    SlotProsodyState,
    SlotStateGraph,
    SlotUsage,
)

__all__ = [
    "LiveFleetState",
    "ReasonHandle",
    "StateGraphClient",
    "StateGraphSnapshot",
    "StateGraphTransitionsPage",
]


class StateGraphSnapshot(BaseModel):
    """Typed wrapper around ``GET /v1/calls/{call}/state``."""

    model_config = ConfigDict(extra="allow")

    state: dict[str, Any] | None = None


class StateGraphTransitionsPage(BaseModel):
    """Typed wrapper around ``GET /v1/calls/{call}/transitions``."""

    model_config = ConfigDict(extra="allow")

    transitions: tuple[dict[str, Any], ...] = ()
    next: int = 0


class StateGraphClient:
    """Async REST client for the gateway's Merkle-UUIDv5 dialogue StateGraph API."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_ORIGIN,
        timeout_s: float = 15.0,
    ) -> None:
        self._api_key = api_key
        self._origin = gateway_http_origin(base_url)
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)

    def _headers(self) -> dict[str, str]:
        headers = {
            API_KEY_HEADER: self._api_key,
            "accept": "application/json",
        }
        inject_trace_context(headers)
        return headers

    async def get_state(self, call_id: str) -> StateGraphSnapshot:
        """Fetch the materialized dialogue StateGraph snapshot for ``call_id``."""
        url = f"{self._origin}/v1/calls/{call_id}/state"
        async with aiohttp.ClientSession(timeout=self._timeout) as http:
            async with http.get(url, headers=self._headers()) as resp:
                resp.raise_for_status()
                payload = await resp.json()
        return StateGraphSnapshot.model_validate(payload)

    async def list_transitions(
        self,
        call_id: str,
        *,
        after: int = 0,
        limit: int = 100,
    ) -> StateGraphTransitionsPage:
        """Fetch ordered StateGraph transitions for ``call_id`` after sequence ``after``."""
        url = f"{self._origin}/v1/calls/{call_id}/transitions"
        params = {"after": str(max(0, after)), "limit": str(max(1, limit))}
        async with aiohttp.ClientSession(timeout=self._timeout) as http:
            async with http.get(url, headers=self._headers(), params=params) as resp:
                resp.raise_for_status()
                payload = await resp.json()
        return StateGraphTransitionsPage.model_validate(payload)


class ReasonHandle:
    """Streaming, awaitable handle for one in-flight reasoning model request.

    Supports both streaming deltas (``async for delta in handle``) and
    awaiting completion (``done = await handle``), exposing XGrammar 2
    constraint metadata, TTFT, and cooperative cancellation.
    """

    def __init__(
        self,
        request_id: str,
        *,
        cancel_fn: Callable[[str], None],
    ) -> None:
        self.request_id = request_id
        self._cancel_fn = cancel_fn
        self._queue: asyncio.Queue[ReasonDelta | None] = asyncio.Queue()
        self._done_fut: asyncio.Future[ReasonDone] = asyncio.get_running_loop().create_future()
        self._started: ReasonStarted | None = None
        self._done: ReasonDone | None = None
        self._error: ReasonError | None = None
        self._chunks: list[str] = []

    @property
    def started(self) -> ReasonStarted | None:
        return self._started

    @property
    def done(self) -> ReasonDone | None:
        return self._done

    @property
    def error(self) -> ReasonError | None:
        return self._error

    @property
    def text(self) -> str:
        return "".join(self._chunks)

    @property
    def grammar_constrained(self) -> bool:
        if self._done is not None:
            return self._done.grammar_constrained
        if self._started is not None:
            return self._started.grammar_constrained
        return False

    @property
    def grammar_backend(self) -> str:
        if self._done is not None and self._done.grammar_backend:
            return self._done.grammar_backend
        if self._started is not None:
            return self._started.grammar_backend
        return ""

    @property
    def ttft_ms(self) -> int | None:
        return self._done.ttft_ms if self._done is not None else None

    @property
    def duration_ms(self) -> int | None:
        return self._done.duration_ms if self._done is not None else None

    def cancel(self) -> None:
        """Send ``reason.cancel`` for this request."""
        self._cancel_fn(self.request_id)

    def _on_started(self, event: ReasonStarted) -> None:
        self._started = event

    def _on_delta(self, event: ReasonDelta) -> None:
        if event.content:
            self._chunks.append(event.content)
        self._queue.put_nowait(event)

    def _on_done(self, event: ReasonDone) -> None:
        self._done = event
        self._queue.put_nowait(None)
        if not self._done_fut.done():
            self._done_fut.set_result(event)

    def _on_error(self, event: ReasonError) -> None:
        self._error = event
        self._queue.put_nowait(None)
        if not self._done_fut.done():
            self._done_fut.set_exception(
                RuntimeError(f"reasoner error ({event.code}): {event.message}")
            )

    def _on_close(self) -> None:
        self._queue.put_nowait(None)
        if not self._done_fut.done():
            self._done_fut.cancel()

    def __aiter__(self) -> AsyncIterator[ReasonDelta]:
        return self._iter_deltas()

    async def _iter_deltas(self) -> AsyncIterator[ReasonDelta]:
        while True:
            item = await self._queue.get()
            if item is None:
                if self._error is not None:
                    raise RuntimeError(
                        f"reasoner error ({self._error.code}): {self._error.message}"
                    )
                return
            yield item

    def __await__(self):
        return self._done_fut.__await__()


@dataclass
class LiveFleetState:
    """Real-time view of every trained ProsodyAI fleet surface for one duplex session."""

    # Admission + compiled directive bundle identity
    session_id: str = ""
    bundle_id: str = ""
    bundle_degraded: bool = False
    directed: bool = False
    know_enabled: bool = False
    transcribing: bool = False
    clock_interval_us: int | None = None
    replica_slots: int | None = None

    # Semantic HAMT + Merkle-UUIDv5 StateGraph
    state_root: str = ""
    parent_root: str = ""
    hamt_seq: int = 0
    delta_sem: float = 0.0
    added_datoms: int = 0
    removed_datoms: int = 0
    changed_datoms: int = 0
    executable_tools: tuple[str, ...] = ()
    unready_tools: tuple[str, ...] = ()
    tool_bindings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reasoner_prefix_ready: bool = False
    state_graph_history: deque[SlotStateGraph] = field(default_factory=lambda: deque(maxlen=128))

    # Time to First Audio (TTFA)
    first_audio_ttfa_ms: int | None = None
    last_ttfa_ms: int | None = None
    last_first_audio: SlotFirstAudio | None = None
    ttfa_history: deque[SlotFirstAudio] = field(default_factory=lambda: deque(maxlen=64))

    # Reasoning model visibility (ProsodyReasoner / Qwen4 + XGrammar 2)
    reasoning_in_flight: dict[str, ReasonStarted] = field(default_factory=dict)
    last_reason_started: ReasonStarted | None = None
    last_reason_done: ReasonDone | None = None
    reason_history: deque[ReasonDone] = field(default_factory=lambda: deque(maxlen=64))

    # Mamba-3 46-head ProsodySSM (causal frame + unbounded open-SPAN)
    latest_prosody_state: SlotProsodyState | None = None

    # Directive runtime & identity tracking
    latest_firings: deque[Firing] = field(default_factory=lambda: deque(maxlen=64))
    latest_directive_reads: deque[DirectiveRead] = field(default_factory=lambda: deque(maxlen=64))
    active_speaker_id: str | None = None
    active_person_id: str | None = None
    active_display_name: str | None = None
    latest_usage: SlotUsage | None = None

    @property
    def is_reasoning(self) -> bool:
        """True while one or more reasoning-model calls are currently executing."""
        return bool(self.reasoning_in_flight)

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe snapshot for logging, OTel attributes, or dashboards."""
        return {
            "session_id": self.session_id,
            "bundle_id": self.bundle_id,
            "bundle_degraded": self.bundle_degraded,
            "directed": self.directed,
            "know_enabled": self.know_enabled,
            "state_root": self.state_root,
            "hamt_seq": self.hamt_seq,
            "delta_sem": self.delta_sem,
            "executable_tools": list(self.executable_tools),
            "unready_tools": list(self.unready_tools),
            "first_audio_ttfa_ms": self.first_audio_ttfa_ms,
            "last_ttfa_ms": self.last_ttfa_ms,
            "is_reasoning": self.is_reasoning,
            "last_reason_model": (
                self.last_reason_done.model
                if self.last_reason_done is not None
                else (self.last_reason_started.model if self.last_reason_started else "")
            ),
            "last_reason_grammar": (
                self.last_reason_done.grammar_backend
                if self.last_reason_done is not None
                else (self.last_reason_started.grammar_backend if self.last_reason_started else "")
            ),
            "active_person_id": self.active_person_id,
        }
