"""Gateway event routing, LiveKit transcription/metrics emission, and LiveFleetState tracking."""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from livekit.agents import llm, metrics, utils
from livekit.agents.metrics.base import Metadata

from ..events import (
    AgentText,
    AgentToolStatusEvent,
    BackchannelEmitted,
    BargeInEvent,
    DirectiveRead,
    Firing,
    GatewayEvent,
    IdentityResolvedEvent,
    LiveSlotEvent,
    NewSpeakerEvent,
    ReadyEvent,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ReasonStarted,
    ResponseInterrupted,
    SlotAdmitted,
    SlotBundle,
    SlotEventType,
    SlotFirstAudio,
    SlotProsodyState,
    SlotRefused,
    SlotSpeechActivity,
    SlotStateGraph,
    SlotUsage,
    SpeakerChangeEvent,
    SpeechRole,
    TextEvent,
    ThoughtDone,
    ToolCall,
    TranscriptEvent,
    TranscriptRevisionEvent,
    TurnBoundaryEvent,
)
from ..frames import FRAME_MS
from ..interruption import NeuralAudioGate
from ..state_graph import LiveFleetState, ReasonHandle
from ..wire import AGENT_SPEAKER_ID, ToolCallStatus, WireEventType

__all__ = ["GatewayEventRouter", "SessionEventSink"]


class SessionEventSink(Protocol):
    """Session boundary callbacks consumed by :class:`GatewayEventRouter`."""

    @property
    def is_closed(self) -> bool: ...

    @property
    def input_started_at(self) -> float | None: ...

    @property
    def model_label(self) -> str: ...

    def flush_audio(self) -> int: ...

    def emit(self, event: Any, *args: Any) -> Any: ...

    def emit_plugin(self, name: WireEventType, event: object) -> None: ...


class GatewayEventRouter:
    """Translates typed gateway events into LiveKit session events, metrics, and LiveFleetState."""

    def __init__(self, *, gate: NeuralAudioGate, sink: SessionEventSink) -> None:
        self._gate = gate
        self._sink = sink
        self._fleet_state = LiveFleetState()
        self._user_speaking_from_activity = False
        self._barge_in_started_speech = False
        self._reason_handles: dict[str, ReasonHandle] = {}
        # Stable per-turn LiveKit lk.transcription tracking
        self._active_user_turn_item_id: str | None = None
        self._active_user_turn_finals: list[str] = []
        self._last_user_turn_item_id: str | None = None
        self._last_user_turn_started_at: float | None = None
        # Client-side TTFA fallback (when speech backend does not emit SlotFirstAudio)
        self._session_opened_mono = time.monotonic()
        self._pending_ttfa_mono: float | None = None
        self._pending_ttfa_trigger: str = "session_open"
        self._pending_ttfa_thought_id: str = ""
        self._pending_ttfa_reason_id: str = ""
        self._emitted_session_ttfa = False
        self._server_first_audio_seen = False

    @property
    def fleet_state(self) -> LiveFleetState:
        """Live snapshot of every ProsodyAI fleet surface for this session."""
        return self._fleet_state

    @property
    def latest_prosody_state(self) -> SlotProsodyState | None:
        """Most recent ``SlotProsodyState`` emitted by the speech slot's embedded ProsodySSM."""
        return self._fleet_state.latest_prosody_state

    def register_reason_handle(self, handle: ReasonHandle) -> None:
        self._reason_handles[handle.request_id] = handle

    def close_reason_handles(self) -> None:
        handles = list(self._reason_handles.values())
        self._reason_handles.clear()
        self._fleet_state.reasoning_in_flight.clear()
        for handle in handles:
            handle._on_close()

    def note_uplink_started(self) -> None:
        if self._pending_ttfa_mono is None and not self._emitted_session_ttfa:
            self._pending_ttfa_mono = time.monotonic()
            self._pending_ttfa_trigger = "session_open"

    def note_commentary_sent(self, thought_id: str | None = None) -> None:
        self._pending_ttfa_mono = time.monotonic()
        self._pending_ttfa_trigger = "thought"
        self._pending_ttfa_thought_id = thought_id or ""
        self._pending_ttfa_reason_id = ""

    def note_downlink_audio(self, audio_frame_idx: int) -> None:
        """Client-side TTFA fallback for speech backends that omit ``slot.first_audio``."""
        if self._server_first_audio_seen or self._sink.is_closed:
            return
        if self._pending_ttfa_mono is None:
            if self._emitted_session_ttfa:
                return
            anchor = self._session_opened_mono
            trigger = "session_open"
        else:
            anchor = self._pending_ttfa_mono
            trigger = self._pending_ttfa_trigger
        ttfa_ms = max(0, int(round((time.monotonic() - anchor) * 1000.0)))
        session_first = not self._emitted_session_ttfa
        event = SlotFirstAudio(
            frame=audio_frame_idx,
            audio_frame=audio_frame_idx,
            ttfa_ms=ttfa_ms,
            trigger=trigger,
            thought_id=self._pending_ttfa_thought_id,
            reason_id=self._pending_ttfa_reason_id,
            bundle=self._fleet_state.bundle_id,
            state_root=self._fleet_state.state_root,
            session_first=session_first,
        )
        self._pending_ttfa_mono = None
        self._pending_ttfa_thought_id = ""
        self._pending_ttfa_reason_id = ""
        self._record_first_audio(event)

    def handle_event(self, event: GatewayEvent) -> None:
        if isinstance(event, ReadyEvent):
            return
        if isinstance(event, SlotAdmitted):
            self._fleet_state.session_id = event.session
            self._fleet_state.bundle_id = event.bundle
            self._fleet_state.bundle_degraded = event.degraded
            self._fleet_state.directed = event.directed
            self._fleet_state.know_enabled = event.know
            self._fleet_state.transcribing = event.transcribing
            self._fleet_state.clock_interval_us = event.clock_interval_us
            self._fleet_state.replica_slots = event.replica_slots
            self._sink.emit_plugin(SlotEventType.ADMITTED, event)
            return
        if isinstance(event, SlotRefused):
            self._sink.emit_plugin(SlotEventType.REFUSED, event)
            return
        if isinstance(event, SlotBundle):
            self._fleet_state.bundle_id = event.bundle
            self._fleet_state.bundle_degraded = event.degraded
            self._sink.emit_plugin(SlotEventType.BUNDLE, event)
            return
        if isinstance(event, SlotStateGraph):
            self._fleet_state.state_root = event.state_root
            self._fleet_state.parent_root = event.parent_root
            if event.bundle:
                self._fleet_state.bundle_id = event.bundle
            self._fleet_state.hamt_seq = event.seq
            self._fleet_state.delta_sem = event.delta_sem
            self._fleet_state.added_datoms = event.added_datoms
            self._fleet_state.removed_datoms = event.removed_datoms
            self._fleet_state.changed_datoms = event.changed_datoms
            self._fleet_state.executable_tools = event.executable_tools
            self._fleet_state.unready_tools = event.unready_tools
            self._fleet_state.tool_bindings = {k: tuple(v) for k, v in event.tool_bindings.items()}
            self._fleet_state.reasoner_prefix_ready = event.reasoner_prefix_ready
            self._fleet_state.state_graph_history.append(event)
            self._sink.emit_plugin(SlotEventType.STATE_GRAPH, event)
            return
        if isinstance(event, SlotFirstAudio):
            self._server_first_audio_seen = True
            self._pending_ttfa_mono = None
            self._record_first_audio(event)
            return
        if isinstance(event, ReasonStarted):
            self._fleet_state.reasoning_in_flight[event.id] = event
            self._fleet_state.last_reason_started = event
            if event.state_root:
                self._fleet_state.state_root = event.state_root
            if event.bundle:
                self._fleet_state.bundle_id = event.bundle
            handle = self._reason_handles.get(event.id)
            if handle is not None:
                handle._on_started(event)
            self._sink.emit_plugin(SlotEventType.REASON_STARTED, event)
            return
        if isinstance(event, ReasonDelta):
            handle = self._reason_handles.get(event.id)
            if handle is not None:
                handle._on_delta(event)
            self._sink.emit_plugin(SlotEventType.REASON_DELTA, event)
            return
        if isinstance(event, ReasonDone):
            self._fleet_state.reasoning_in_flight.pop(event.id, None)
            self._fleet_state.last_reason_done = event
            self._fleet_state.reason_history.append(event)
            if event.state_root:
                self._fleet_state.state_root = event.state_root
            if event.bundle:
                self._fleet_state.bundle_id = event.bundle
            self._pending_ttfa_mono = time.monotonic()
            self._pending_ttfa_trigger = "reasoner"
            self._pending_ttfa_reason_id = event.id
            handle = self._reason_handles.pop(event.id, None)
            if handle is not None:
                handle._on_done(event)
            self._emit_reason_metrics(event)
            self._sink.emit_plugin(SlotEventType.REASON_DONE, event)
            return
        if isinstance(event, ReasonError):
            self._fleet_state.reasoning_in_flight.pop(event.id, None)
            handle = self._reason_handles.pop(event.id, None)
            if handle is not None:
                handle._on_error(event)
            self._sink.emit_plugin(SlotEventType.REASON_ERROR, event)
            return
        if isinstance(event, TextEvent):
            if event.text and not self._sink.is_closed:
                self._gate.note_text_output()
                self._sink.emit(
                    "transcript_delta",
                    llm.DuplexOutputTranscriptDelta(text=event.text),
                )
                self._sink.emit_plugin(event.TYPE, event)
            return
        if isinstance(event, AgentText):
            if event.piece and not self._sink.is_closed:
                self._gate.note_text_output()
                self._sink.emit(
                    "transcript_delta",
                    llm.DuplexOutputTranscriptDelta(
                        text=event.piece,
                        start_ms=event.audio * FRAME_MS,
                    ),
                )
                self._sink.emit_plugin(SlotEventType.AGENT_TEXT, event)
            return
        if isinstance(event, TranscriptEvent):
            self.handle_transcript(event)
            return
        if isinstance(event, TranscriptRevisionEvent):
            self.handle_transcript_revision(event)
            return
        if isinstance(event, SlotProsodyState):
            self._fleet_state.latest_prosody_state = event
            self._sink.emit_plugin(SlotEventType.PROSODY, event)
            return
        if isinstance(event, SlotSpeechActivity):
            self._handle_speech_activity(event)
            return
        if isinstance(event, ResponseInterrupted):
            if not self._sink.is_closed:
                self._gate.deactivate()
                self._sink.flush_audio()
            self._sink.emit_plugin(SlotEventType.RESPONSE_INTERRUPTED, event)
            return
        if isinstance(event, BackchannelEmitted):
            self._sink.emit_plugin(SlotEventType.BACKCHANNEL, event)
            return
        if isinstance(event, ThoughtDone):
            if event.state_root:
                self._fleet_state.state_root = event.state_root
            self._sink.emit_plugin(SlotEventType.THOUGHT_DONE, event)
            return
        if isinstance(event, Firing):
            self._fleet_state.latest_firings.append(event)
            self._sink.emit_plugin(SlotEventType.DIRECTIVE_FIRING, event)
            return
        if isinstance(event, DirectiveRead):
            self._fleet_state.latest_directive_reads.append(event)
            self._sink.emit_plugin(SlotEventType.DIRECTIVE_READ, event)
            return
        if isinstance(event, SlotUsage):
            self._fleet_state.latest_usage = event
            self._sink.emit_plugin(SlotEventType.USAGE, event)
            return
        if isinstance(event, ToolCall):
            if not self._sink.is_closed:
                self._sink.emit(
                    "function_call",
                    llm.FunctionCall(
                        call_id=event.call,
                        name=event.tool,
                        arguments=json.dumps(event.arguments),
                    ),
                )
            self._sink.emit_plugin(SlotEventType.TOOL_CALL, event)
            return
        if isinstance(event, LiveSlotEvent):
            self._sink.emit_plugin(SlotEventType(event.wire_type), event)
            return
        if isinstance(event, SpeakerChangeEvent):
            self._fleet_state.active_speaker_id = event.speaker_id
            if event.person_id is not None:
                self._fleet_state.active_person_id = event.person_id
            if event.display_name is not None:
                self._fleet_state.active_display_name = event.display_name
        elif isinstance(event, (IdentityResolvedEvent, NewSpeakerEvent)):
            self._fleet_state.active_speaker_id = event.speaker_id
            if event.person_id is not None:
                self._fleet_state.active_person_id = event.person_id
            if event.display_name is not None:
                self._fleet_state.active_display_name = event.display_name
        elif isinstance(event, TurnBoundaryEvent):
            self._close_user_turn()
            self._pending_ttfa_mono = time.monotonic()
            self._pending_ttfa_trigger = "turn_boundary"
            self._pending_ttfa_thought_id = ""
            self._pending_ttfa_reason_id = ""
        if isinstance(event, AgentToolStatusEvent) and event.status is ToolCallStatus.STARTED:
            # The call decided one of this agent's tools should run. LiveKit
            # runs it and hands the output back through ``_append_items``.
            self._sink.emit(
                "function_call",
                llm.FunctionCall(
                    call_id=event.call_id,
                    name=event.name,
                    arguments=json.dumps(event.arguments),
                ),
            )
        if isinstance(event, BargeInEvent) and not self._sink.is_closed:
            self._handle_barge_in(event)
        if event.TYPE is None:
            return
        self._sink.emit_plugin(event.TYPE, event)

    def _record_first_audio(self, event: SlotFirstAudio) -> None:
        self._emitted_session_ttfa = True
        if event.session_first or self._fleet_state.first_audio_ttfa_ms is None:
            self._fleet_state.first_audio_ttfa_ms = event.ttfa_ms
        self._fleet_state.last_ttfa_ms = event.ttfa_ms
        self._fleet_state.last_first_audio = event
        self._fleet_state.ttfa_history.append(event)
        if not self._sink.is_closed:
            request_id = (
                event.thought_id or event.reason_id or f"ttfa-{event.trigger}-{event.audio_frame}"
            )
            self._sink.emit(
                "metrics_collected",
                metrics.RealtimeModelMetrics(
                    label=self._sink.model_label,
                    request_id=request_id,
                    timestamp=time.time(),
                    duration=event.ttfa_ms / 1000.0,
                    session_duration=max(0.0, time.monotonic() - self._session_opened_mono),
                    ttft=event.ttfa_ms / 1000.0,
                    input_token_details=metrics.RealtimeModelMetrics.InputTokenDetails(),
                    output_token_details=metrics.RealtimeModelMetrics.OutputTokenDetails(),
                    metadata=Metadata(
                        model_name="semplex-duplex",
                        model_provider="prosodyai",
                    ),
                ),
            )
        self._sink.emit_plugin(SlotEventType.FIRST_AUDIO, event)

    def _emit_reason_metrics(self, event: ReasonDone) -> None:
        if self._sink.is_closed:
            return
        duration_s = (event.duration_ms / 1000.0) if event.duration_ms is not None else 0.0
        ttft_s = (event.ttft_ms / 1000.0) if event.ttft_ms is not None else -1.0
        prompt_tokens = int(event.prompt_tokens or 0)
        completion_tokens = int(event.completion_tokens or 0)
        cached_tokens = int(event.cached_tokens or 0)
        total_tokens = prompt_tokens + completion_tokens
        tps = (completion_tokens / duration_s) if duration_s > 0 and completion_tokens > 0 else 0.0
        self._sink.emit(
            "metrics_collected",
            metrics.LLMMetrics(
                label=event.model or self._sink.model_label,
                request_id=event.id,
                timestamp=time.time(),
                duration=duration_s,
                ttft=ttft_s,
                cancelled=event.finish == "cancelled",
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                prompt_cached_tokens=cached_tokens,
                total_tokens=total_tokens,
                tokens_per_second=tps,
                metadata=Metadata(
                    model_name=event.model or "prosody-reasoner",
                    model_provider=event.backend or "prosodyai",
                ),
            ),
        )

    def _close_user_turn(self) -> None:
        if self._active_user_turn_item_id is not None:
            self._last_user_turn_item_id = self._active_user_turn_item_id
        self._active_user_turn_item_id = None
        self._active_user_turn_finals.clear()

    def _handle_speech_activity(self, event: SlotSpeechActivity) -> None:
        if not self._sink.is_closed:
            if event.role is SpeechRole.USER:
                self._user_speaking_from_activity = event.active
                self._barge_in_started_speech = False
                if event.active:
                    self._sink.emit("input_speech_started", llm.InputSpeechStartedEvent())
                else:
                    self._close_user_turn()
                    self._pending_ttfa_mono = time.monotonic()
                    self._pending_ttfa_trigger = "turn_boundary"
                    self._sink.emit(
                        "input_speech_stopped",
                        llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
                    )
            elif event.role is SpeechRole.ASSISTANT:
                self._gate.set_assistant_speaking(event.active)
        self._sink.emit_plugin(SlotEventType.SPEECH_ACTIVITY, event)

    def _handle_barge_in(self, event: BargeInEvent) -> None:
        if not event.resolved:
            self._gate.deactivate()
            self._sink.flush_audio()
            if not self._user_speaking_from_activity:
                self._barge_in_started_speech = True
                self._sink.emit("input_speech_started", llm.InputSpeechStartedEvent())
        elif self._barge_in_started_speech and not self._user_speaking_from_activity:
            self._barge_in_started_speech = False
            self._close_user_turn()
            self._sink.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
            )

    def handle_transcript(self, event: TranscriptEvent) -> None:
        # The room hears every delta, interim words included.
        self._sink.emit_plugin(event.TYPE, event)
        # The gateway also publishes completed assistant lines for room clients.
        # LiveKit already gets assistant text via AgentText on lk.transcription.
        if self._sink.is_closed or event.speaker_id == AGENT_SPEAKER_ID:
            return
        finals = [delta for delta in event.deltas if delta.final and delta.text.strip()]
        interims = [delta for delta in event.deltas if not delta.final and delta.text.strip()]
        if not finals and not interims:
            return

        if self._active_user_turn_item_id is None:
            self._active_user_turn_item_id = utils.shortuuid("prosodyai-turn-")
            self._active_user_turn_finals.clear()
        item_id = self._active_user_turn_item_id

        input_started_at = self._sink.input_started_at
        first = finals[0] if finals else interims[0]
        turn_started_at = (
            input_started_at + first.start_ms / 1000
            if input_started_at is not None and 0 <= first.start_ms < first.end_ms
            else None
        )
        if turn_started_at is not None:
            self._last_user_turn_started_at = turn_started_at

        if finals:
            final_text = " ".join(delta.text.strip() for delta in finals).strip()
            self._active_user_turn_finals.append(final_text)
            self._last_user_turn_item_id = item_id
            committed = " ".join(self._active_user_turn_finals).strip()
            self._sink.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=item_id,
                    transcript=committed,
                    is_final=True,
                    turn_started_at=turn_started_at,
                ),
            )
            if not interims:
                self._active_user_turn_item_id = None
                self._active_user_turn_finals.clear()
        if interims:
            interim_text = " ".join(
                [*self._active_user_turn_finals, *(d.text.strip() for d in interims)]
            ).strip()
            self._sink.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=item_id,
                    transcript=interim_text,
                    is_final=False,
                    turn_started_at=turn_started_at,
                ),
            )

    def handle_transcript_revision(self, event: TranscriptRevisionEvent) -> None:
        self._sink.emit_plugin(event.TYPE, event)
        if self._sink.is_closed or event.speaker_id == AGENT_SPEAKER_ID:
            return
        text = " ".join(delta.text.strip() for delta in event.deltas if delta.text.strip()).strip()
        if not text:
            return
        item_id = (
            self._active_user_turn_item_id
            or self._last_user_turn_item_id
            or utils.shortuuid("prosodyai-rev-")
        )
        self._sink.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=True,
                turn_started_at=self._last_user_turn_started_at,
            ),
        )
