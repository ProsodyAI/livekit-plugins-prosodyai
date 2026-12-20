"""The ProsodyAI gateway as a LiveKit Agents duplex model.

    from livekit.plugins import prosodyai

    session = AgentSession(llm=prosodyai.DuplexModel())

``AgentSession`` wraps a :class:`livekit.agents.llm.DuplexModel` in its duplex
adapter. Audio out is ``audio_stream``. The model's own words are
``transcript_delta``. Caller words are
``input_audio_transcription_completed``. Identity and conversation events
still emit on the model, so a listener can attach before ``session.start``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import weakref
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass

from pydantic import BaseModel

from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.utils.aio.channel import ChanClosed, ChanEmpty

from ..bridge import FullDuplexBridge
from ..events import (
    AgentText,
    AgentToolStatusEvent,
    BackchannelEmitted,
    BargeInEvent,
    GatewayEvent,
    LiveSlotEvent,
    OverlapKind,
    ReadyEvent,
    ReasonError,
    ResponseInterrupted,
    SlotEventType,
    SlotProsodyState,
    SlotSpeakerContext,
    SlotSpeechActivity,
    SlotVoiceTarget,
    SpeechRole,
    TextEvent,
    ToolCall,
    TranscriptEvent,
    TurnBoundaryEvent,
)
from ..frames import FRAME_MS
from ..gateway import SAMPLE_RATE, GatewayConnection, SessionOptions
from ..interruption import (
    NeuralAudioGate,
    OverlapClassification,
    ProsodyInterruptionDetector,
    ProsodyInterruptionStream,
    ProsodyOverlapDecision,
)
from ..log import logger
from ..thinking import (
    ThoughtWrite,
    ToolDefinition,
    ToolResult,
    ToolsUpdate,
)
from ..tracks import HamtTransitionFrame, Intent, StateGraphDelta
from ..wire import (
    AGENT_SPEAKER_ID,
    ConversationEventType,
    GatewayEventType,
    RoomEventType,
    ToolCallStatus,
    WireEventType,
)

NUM_CHANNELS = 1

__all__ = [
    "BackchannelEmitted",
    "BargeInEvent",
    "ConversationEventType",
    "DuplexModel",
    "DuplexSession",
    "GatewayEventType",
    "NeuralAudioGate",
    "OverlapClassification",
    "OverlapKind",
    "ProsodyInterruptionDetector",
    "ProsodyInterruptionStream",
    "ProsodyOverlapDecision",
    "RoomEventType",
    "SlotEventType",
    "SlotProsodyState",
    "SlotSpeakerContext",
    "SlotVoiceTarget",
    "TurnBoundaryEvent",
]


@dataclass
class _RealtimeOptions:
    api_key: str
    url: str
    call_binding: str | None = None


class DuplexModel(llm.DuplexModel, rtc.EventEmitter[WireEventType]):
    """Full-duplex speech with persistent speaker identity."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        call_binding: str | None = None,
        voice: str | None = None,
        capabilities: tuple[str, ...] = (),
        reasoning_model: str | None = None,
        options: SessionOptions | None = None,
    ) -> None:
        """Connect a LiveKit AgentSession to the ProsodyAI speech model.

        Args:
            api_key: ProsodyAI API key. Defaults to ``PROSODYAI_API_KEY``.
            base_url: Gateway origin, for example ``https://api.prosodyai.app``
                or ``wss://api.prosodyai.app``. Defaults to the production origin.
            call_binding: Optional signed gateway call-binding token forwarded
                from room dispatch metadata.
            voice: Optional gateway speech backend selection.
            capabilities: Optional listening capabilities (e.g. ``transcription``,
                ``diarization``, ``acoustic_state``).
            reasoning_model: Optional reasoning model spec for tool/policy decisions.
            options: Optional grouped :class:`SessionOptions` (overrides flat kwargs).
        """
        llm.DuplexModel.__init__(
            self,
            capabilities=llm.DuplexCapabilities(
                user_transcription=True,
                # A tool's result is a thought, and the model speaks from a
                # thought on its own.
                auto_tool_reply_generation=True,
                mutable_chat_context=True,
                mutable_instructions=True,
                mutable_tools=True,
            ),
        )
        rtc.EventEmitter.__init__(self)
        resolved_opts = options or (
            SessionOptions(
                voice=voice,
                capabilities=tuple(capabilities),
                reasoning_model=reasoning_model,
            )
            if (voice or capabilities or reasoning_model)
            else None
        )
        connection = GatewayConnection.from_environment(
            api_key=api_key,
            base_url=base_url if is_given(base_url) else None,
            options=resolved_opts,
        )
        self._opts = _RealtimeOptions(
            api_key=connection.api_key,
            url=connection.url,
            call_binding=call_binding,
        )
        self._sessions = weakref.WeakSet[DuplexSession]()
        self._pending_gate: NeuralAudioGate | None = None

    @property
    def model(self) -> str:
        return "prosodyai-gateway"

    @property
    def provider(self) -> str:
        return "prosodyai"

    def audio_gate(self) -> llm.AudioGate:
        """Return a neural ``AudioGate`` backed by ``SlotSpeechActivity(ASSISTANT)`` (zero PCM RMS)."""
        gate = NeuralAudioGate()
        self._pending_gate = gate
        return gate

    def interruption_detector(self) -> ProsodyInterruptionDetector:
        """Create a typed neural interruption detector attached to this model's event stream."""
        return ProsodyInterruptionDetector(self)

    def session(self) -> DuplexSession:
        gate, self._pending_gate = self._pending_gate, None
        sess = DuplexSession(self, gate=gate)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        await asyncio.gather(
            *(sess.aclose() for sess in list(self._sessions)),
            return_exceptions=True,
        )


class DuplexSession(llm.DuplexSession[WireEventType]):
    """One conversation: one bridge, one continuous audio stream."""

    def __init__(
        self,
        duplex_model: DuplexModel,
        *,
        gate: NeuralAudioGate | None = None,
    ) -> None:
        super().__init__(duplex_model)
        self._model = duplex_model
        self._gate = gate if gate is not None else NeuralAudioGate()
        self._tools = llm.ToolContext.empty()
        self._uplink = utils.aio.Chan[bytes]()
        self._audio_ch = utils.aio.Chan[rtc.AudioFrame]()
        self._bridge: FullDuplexBridge | None = None
        self._bridge_task: asyncio.Task[None] | None = None
        self._input_resampler: rtc.AudioResampler | None = None
        self._input_started_at: float | None = None
        self._closed = False
        self._muted = False
        self._user_speaking_from_activity = False
        self._barge_in_started_speech = False
        self._latest_prosody_state: SlotProsodyState | None = None
        #: Thinking-track messages, in order, sent once the call is open.
        self._controls = utils.aio.Chan[BaseModel]()
        self._controls_task: asyncio.Task[None] | None = None

    @property
    def neural_audio_gate(self) -> NeuralAudioGate:
        """The neural ``AudioGate`` controlling LiveKit output burst boundaries."""
        return self._gate

    @property
    def latest_prosody_state(self) -> SlotProsodyState | None:
        """Most recent ``SlotProsodyState`` emitted by the speech slot's embedded ProsodySSM."""
        return self._latest_prosody_state

    def flush_audio(self) -> int:
        """Immediately discard stale buffered agent audio frames (e.g. on unresolved barge-in)."""
        flushed = 0
        while True:
            try:
                self._audio_ch.recv_nowait()
                flushed += 1
            except (ChanEmpty, ChanClosed):
                return flushed

    def send_speaker_context(self, context: SlotSpeakerContext) -> None:
        """Bind or switch the speech slot's active caller lineage to a verified ``person_id``."""
        self._control(context)

    def set_voice_target(self, target: SlotVoiceTarget) -> None:
        """Update or clear the speech slot's output voice / prosody target mid-call."""
        self._control(target)

    def _emit_plugin(self, name: WireEventType, event: object) -> None:
        self.emit(name, event)
        self._model.emit(name, event)

    # ------------------------------------------------------------- audio in

    def mute_input(self) -> None:
        """Mute uplink microphone audio while keeping the 80 ms audio clock advancing."""
        self._muted = True

    def unmute_input(self) -> None:
        """Restore uplink microphone audio."""
        self._muted = False

    @utils.log_exceptions(logger=logger)
    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            return
        if self._input_started_at is None and frame.samples_per_channel:
            self._input_started_at = time.time() - frame.samples_per_channel / frame.sample_rate
        if self._bridge_task is None:
            self._start_bridge()
        for resampled in self._resample_audio(frame):
            pcm = bytes(len(resampled.data)) if self._muted else bytes(resampled.data)
            with contextlib.suppress(utils.aio.ChanClosed):
                self._uplink.send_nowait(pcm)

    def _resample_audio(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._input_resampler is not None:
            if frame.sample_rate != self._input_resampler._input_rate:
                self._input_resampler = None

        if self._input_resampler is None and (
            frame.sample_rate != SAMPLE_RATE or frame.num_channels != NUM_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
            )

        if self._input_resampler is not None:
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    def _start_bridge(self) -> None:
        self._bridge = FullDuplexBridge(
            url=self._model._opts.url,
            api_key=self._model._opts.api_key,
            room_sample_rate=SAMPLE_RATE,
            publish_sample_rate=SAMPLE_RATE,
            call_binding=self._model._opts.call_binding,
        )
        self._bridge_task = asyncio.create_task(self._run_bridge(), name="prosodyai-duplex")
        self._controls_task = asyncio.create_task(
            self._send_controls(self._bridge), name="prosodyai-thinking"
        )

    @utils.log_exceptions(logger=logger)
    async def _send_controls(self, bridge: FullDuplexBridge) -> None:
        async for control in self._controls:
            await bridge.send_control(control)

    def _control(self, control: BaseModel) -> None:
        if not self._closed:
            with contextlib.suppress(utils.aio.ChanClosed):
                self._controls.send_nowait(control)

    # ------------------------------------------------------- thinking track

    def append_instructions(self, text: str, *, thought_id: str | None = None) -> None:
        """Append a standing instruction rule onto the session's ``Intent.INSTRUCTIONS`` track."""
        cleaned = text.strip()
        if cleaned:
            self._control(
                ThoughtWrite(
                    id=thought_id,
                    text=cleaned,
                    intent=Intent.INSTRUCTIONS,
                )
            )

    def append_thinking(
        self,
        text: str = "",
        *,
        thought_id: str | None = None,
        state_root: str | None = None,
        parent_root: str | None = None,
        graph_delta: StateGraphDelta | None = None,
        transition_frame: HamtTransitionFrame | None = None,
    ) -> None:
        """Write silent context or a Merkle-HAMT transition onto the ``Intent.KNOW`` track."""
        cleaned = text.strip()
        if not cleaned and transition_frame is None:
            return
        self._control(
            ThoughtWrite(
                id=thought_id,
                text=cleaned,
                intent=Intent.KNOW,
                state_root=state_root,
                parent_root=parent_root,
                graph_delta=graph_delta,
                transition_frame=transition_frame,
            )
        )

    def append_commentary(
        self,
        text: str,
        *,
        thought_id: str | None = None,
        interruptible: bool = True,
    ) -> None:
        """Ask the speech model to speak this guidance aloud via ``Intent.COMMENTARY``."""
        cleaned = text.strip()
        if cleaned:
            self._control(
                ThoughtWrite(
                    id=thought_id,
                    text=cleaned,
                    intent=Intent.COMMENTARY,
                    interruptible=interruptible,
                )
            )

    def think(self, text: str, *, say: bool = False) -> None:
        """Tell the speech model something. It holds it as context, or with
        ``say`` speaks it now."""
        if text:
            self._control(
                ThoughtWrite(
                    text=text,
                    intent=Intent.SAY if say else Intent.KNOW,
                )
            )

    @utils.log_exceptions(logger=logger)
    async def _run_bridge(self) -> None:
        assert self._bridge is not None
        try:
            await self._bridge.run(
                self._uplink,
                on_downlink_pcm16=self._on_downlink,
                on_event=self._on_event,
            )
        except Exception as exc:
            if not self._closed:
                self.emit(
                    "error",
                    llm.RealtimeModelError(
                        timestamp=time.time(),
                        label=self._model.label,
                        error=exc,
                        recoverable=False,
                    ),
                )

    # ------------------------------------------------------------ audio out

    async def _on_downlink(self, pcm: bytes) -> None:
        if self._closed or not pcm:
            return
        pcm_view = memoryview(pcm)
        if len(pcm_view) < 2:
            return
        aligned = bytes(pcm_view[: len(pcm_view) - (len(pcm_view) % 2)])
        with contextlib.suppress(utils.aio.ChanClosed):
            self._audio_ch.send_nowait(
                rtc.AudioFrame(
                    data=aligned,
                    sample_rate=SAMPLE_RATE,
                    num_channels=NUM_CHANNELS,
                    samples_per_channel=len(aligned) // 2,
                )
            )

    async def _on_event(self, event: GatewayEvent) -> None:
        if isinstance(event, ReadyEvent):
            return
        if isinstance(event, TextEvent):
            if event.text and not self._closed:
                self._gate.note_text_output()
                self.emit(
                    "transcript_delta",
                    llm.DuplexOutputTranscriptDelta(text=event.text),
                )
                self._emit_plugin(event.TYPE, event)
            return
        if isinstance(event, AgentText):
            if event.piece and not self._closed:
                self._gate.note_text_output()
                self.emit(
                    "transcript_delta",
                    llm.DuplexOutputTranscriptDelta(text=event.piece, start_ms=event.audio * FRAME_MS),
                )
                self._emit_plugin(SlotEventType.AGENT_TEXT, event)
            return
        if isinstance(event, TranscriptEvent):
            self._on_transcript(event)
            return
        if isinstance(event, SlotProsodyState):
            self._latest_prosody_state = event
            self._emit_plugin(SlotEventType.PROSODY, event)
            return
        if isinstance(event, SlotSpeechActivity):
            if not self._closed:
                if event.role is SpeechRole.USER:
                    self._user_speaking_from_activity = event.active
                    self._barge_in_started_speech = False
                    if event.active:
                        self.emit("input_speech_started", llm.InputSpeechStartedEvent())
                    else:
                        self.emit(
                            "input_speech_stopped",
                            llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
                        )
                elif event.role is SpeechRole.ASSISTANT:
                    self._gate.set_assistant_speaking(event.active)
            self._emit_plugin(SlotEventType.SPEECH_ACTIVITY, event)
            return
        if isinstance(event, ResponseInterrupted):
            if not self._closed:
                self._gate.deactivate()
                self.flush_audio()
            self._emit_plugin(SlotEventType.RESPONSE_INTERRUPTED, event)
            return
        if isinstance(event, BackchannelEmitted):
            self._emit_plugin(SlotEventType.BACKCHANNEL, event)
            return
        if isinstance(event, ToolCall):
            if not self._closed:
                self.emit(
                    "function_call",
                    llm.FunctionCall(
                        call_id=event.call,
                        name=event.tool,
                        arguments=json.dumps(event.arguments),
                    ),
                )
            self._emit_plugin(SlotEventType.TOOL_CALL, event)
            return
        if isinstance(event, (LiveSlotEvent, ReasonError)):
            self._emit_plugin(SlotEventType(event.wire_type), event)
            return
        if isinstance(event, AgentToolStatusEvent) and event.status is ToolCallStatus.STARTED:
            # The call decided one of this agent's tools should run. LiveKit
            # runs it and hands the output back through ``_append_items``.
            self.emit(
                "function_call",
                llm.FunctionCall(
                    call_id=event.call_id,
                    name=event.name,
                    arguments=json.dumps(event.arguments),
                ),
            )
        if isinstance(event, BargeInEvent) and not self._closed:
            if not event.resolved:
                self._gate.deactivate()
                self.flush_audio()
                if not self._user_speaking_from_activity:
                    self._barge_in_started_speech = True
                    self.emit("input_speech_started", llm.InputSpeechStartedEvent())
            elif self._barge_in_started_speech and not self._user_speaking_from_activity:
                self._barge_in_started_speech = False
                self.emit(
                    "input_speech_stopped",
                    llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
                )
        if event.TYPE is None:
            return
        self._emit_plugin(event.TYPE, event)

    def _on_transcript(self, event: TranscriptEvent) -> None:
        # The room hears every delta, interim words included. The session's
        # transcription is the whole words: an interim is replaced, not said.
        self._emit_plugin(event.TYPE, event)
        # The gateway also publishes completed assistant lines for room clients.
        # LiveKit already got those fragments on the assistant output stream.
        if self._closed or event.speaker_id == AGENT_SPEAKER_ID:
            return
        words = [delta for delta in event.deltas if delta.final and delta.text.strip()]
        if not words:
            return
        first = words[0]
        # Gateway spans are on the input audio clock. The Python SDK expects epoch seconds.
        turn_started_at = (
            self._input_started_at + first.start_ms / 1000
            if self._input_started_at is not None and 0 <= first.start_ms < first.end_ms
            else None
        )
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=utils.shortuuid("prosodyai-words-"),
                transcript=" ".join(delta.text for delta in words).strip(),
                is_final=True,
                turn_started_at=turn_started_at,
            ),
        )

    @property
    def audio_stream(self) -> AsyncIterator[llm.DuplexAudioFrame]:
        return self._iter_audio()

    async def _iter_audio(self) -> AsyncIterator[llm.DuplexAudioFrame]:
        async for frame in self._audio_ch:
            yield llm.DuplexAudioFrame(frame=frame)

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    async def _update_instructions(self, instructions: str) -> None:
        self.append_instructions(instructions)

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        for item in items:
            if isinstance(item, llm.FunctionCallOutput):
                self._control(
                    ToolResult(
                        call_id=item.call_id,
                        output="" if item.is_error else item.output,
                        error=item.output if item.is_error else None,
                    )
                )
            elif isinstance(item, llm.ChatMessage) and item.text_content:
                if item.role == "system":
                    self.append_instructions(item.text_content)
                else:
                    self.append_thinking(item.text_content)

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._control(
            ToolsUpdate(
                tools=[
                    ToolDefinition.model_validate(
                        llm.utils.build_legacy_openai_schema(tool, internally_tagged=True)
                    )
                    for tool in self._tools.function_tools.values()
                ],
            )
        )

    def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        """Ask the model to speak now, from these instructions."""
        del tool_choice, tools
        if is_given(instructions):
            self.append_commentary(instructions)

    def _update_options(
        self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN
    ) -> None:
        del tool_choice

    async def aclose(self) -> None:
        await super().aclose()
        if self._closed:
            return
        self._closed = True
        if self._bridge is not None:
            self._bridge.close()
        self._uplink.close()
        self._controls.close()
        if self._controls_task is not None:
            await utils.aio.cancel_and_wait(self._controls_task)
        if self._bridge_task is not None:
            await utils.aio.cancel_and_wait(self._bridge_task)
        self._audio_ch.close()
        self._bridge = None
        self._bridge_task = None
