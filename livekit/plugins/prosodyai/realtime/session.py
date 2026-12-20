"""Full-duplex LiveKit session backed by a ProsodyAI gateway bridge."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.utils.aio.channel import ChanClosed, ChanEmpty

from ..bridge import FullDuplexBridge
from ..events import (
    GatewayEvent,
    SlotProsodyState,
    SlotSpeakerContext,
    SlotVoiceTarget,
    TranscriptEvent,
)
from ..frames import FRAME_MS
from ..gateway import SAMPLE_RATE
from ..interruption import NeuralAudioGate
from ..log import logger
from ..slot import (
    ReasonCancel,
    ReasonRequest,
    SayCancel,
    SlotAudioFixture,
    SlotChooseNoResponse,
    SlotDtmfCommand,
    SlotExternalId,
    SlotMute,
    SlotPromptUpdate,
    SlotReset,
    ToolCall,
    TurnTakingProfile,
)
from ..state_graph import LiveFleetState, ReasonHandle, StateGraphSnapshot
from ..thinking import (
    ThoughtWrite,
    ToolDefinition,
    ToolResult,
    ToolsUpdate,
)
from ..tracks import HamtTransitionFrame, Intent, StateGraphDelta
from ..wire import WireEventType
from .event_router import GatewayEventRouter

if TYPE_CHECKING:
    from .realtime_model import DuplexModel

NUM_CHANNELS = 1

__all__ = ["DuplexSession", "NUM_CHANNELS"]


class DuplexSession(llm.DuplexSession[WireEventType]):
    """One conversation: one bridge, one continuous audio stream, full fleet control."""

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
        self._output_audio_frames = 0
        self._closed = False
        self._muted = False
        self._router = GatewayEventRouter(gate=self._gate, sink=self)
        #: Thinking-track messages, in order, sent once the call is open.
        self._controls = utils.aio.Chan[BaseModel]()
        self._controls_task: asyncio.Task[None] | None = None

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def input_started_at(self) -> float | None:
        return self._input_started_at

    @property
    def model_label(self) -> str:
        return self._model.label

    @property
    def background_work_running(self) -> bool:
        """True while ProsodyReasoner / Qwen4 or gateway ToolDecider is reasoning."""
        return self._router.fleet_state.is_reasoning

    @property
    def neural_audio_gate(self) -> NeuralAudioGate:
        """The neural ``AudioGate`` controlling LiveKit output burst boundaries."""
        return self._gate

    @property
    def fleet_state(self) -> LiveFleetState:
        """Live snapshot of every ProsodyAI fleet surface (Mamba-3, HAMT, TTFA, reasoner, bundle)."""
        return self._router.fleet_state

    @property
    def bundle_id(self) -> str:
        """Compiled directive bundle ID active on the SemPlex slot."""
        return self._router.fleet_state.bundle_id

    @property
    def state_root(self) -> str:
        """Latest Merkle-UUIDv5 Semantic HAMT StateGraph root hash."""
        return self._router.fleet_state.state_root

    @property
    def ttfa_ms(self) -> int | None:
        """Most recent Time to First Audio measurement in milliseconds."""
        return self._router.fleet_state.last_ttfa_ms

    @property
    def latest_prosody_state(self) -> SlotProsodyState | None:
        """Most recent 46-head Mamba-3 ``SlotProsodyState`` (causal frame + open-SPAN)."""
        return self._router.latest_prosody_state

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

    def cancel_speech(self, *, thought_id: str = "*") -> None:
        """Cancel in-flight speech output on the SemPlex slot (``say.cancel``)."""
        self._gate.deactivate()
        self.flush_audio()
        self._control(SayCancel(id=thought_id.strip() or "*"))

    def update_prompt(self, role_prompt: str) -> None:
        """Update the speech slot's active system prompt mid-call."""
        cleaned = role_prompt.strip()
        if cleaned:
            self._control(SlotPromptUpdate(role_prompt=cleaned))

    def reset_slot(
        self,
        *,
        role_prompt: str | None = None,
        voice: str | None = None,
        voice_fetch: str | None = None,
        turn_taking: TurnTakingProfile | None = None,
        audio_speed: float | None = None,
        enable_backchannel: bool | None = None,
        backchannel_aggressiveness: float | None = None,
    ) -> None:
        """Reset the SemPlex slot state (optionally loading a new prompt/voice)."""
        self._control(
            SlotReset(
                role_prompt=role_prompt,
                voice=voice,
                voice_fetch=voice_fetch,
                turn_taking=turn_taking,
                audio_speed=audio_speed,
                enable_backchannel=enable_backchannel,
                backchannel_aggressiveness=backchannel_aggressiveness,
            )
        )

    def mute_slot(self) -> None:
        """Send ``slot.mute`` (``muted=True``) to silence uplink audio on the remote slot."""
        self._control(SlotMute(muted=True))

    def unmute_slot(self) -> None:
        """Send ``slot.mute`` (``muted=False``) to resume uplink audio on the remote slot."""
        self._control(SlotMute(muted=False))

    def send_dtmf(self, digits: str) -> None:
        """Emit DTMF tones on the speech slot."""
        cleaned = digits.strip()
        if cleaned:
            self._control(SlotDtmfCommand(digits=cleaned))

    def play_audio_fixture(
        self,
        *,
        fixture_id: str | None = None,
        fetch: str | None = None,
        pcm_base64: str | None = None,
        sample_rate: int = SAMPLE_RATE,
        interruptible: bool = True,
    ) -> None:
        """Play a pre-recorded audio fixture through the speech slot."""
        if fetch or pcm_base64:
            self._control(
                SlotAudioFixture(
                    id=fixture_id or utils.shortuuid("fixture-"),
                    fetch=fetch,
                    pcm_base64=pcm_base64,
                    sample_rate=sample_rate,
                    interruptible=interruptible,
                )
            )

    def choose_no_response(self, *, reason: str = "") -> None:
        """Explicitly instruct the speech slot to stay silent for the current turn."""
        self._control(SlotChooseNoResponse(reason=reason))

    def set_external_id(self, external_id: str) -> None:
        """Attach an external correlation ID to the active call slot."""
        cleaned = external_id.strip()
        if cleaned:
            self._control(SlotExternalId(external_id=cleaned))

    def request_tool_gate(
        self,
        tool: str,
        *,
        arguments: Mapping[str, Any] | None = None,
        call_id: str | None = None,
    ) -> str:
        """Ask the Semantic HAMT / Rust directive engine to gate a candidate tool call."""
        cid = call_id or utils.shortuuid("gate-")
        self._control(ToolCall(call=cid, tool=tool, arguments=dict(arguments or {})))
        return cid

    async def fetch_state_graph(self, call_id: str | None = None) -> StateGraphSnapshot:
        """Fetch the materialized Merkle-UUIDv5 dialogue StateGraph over REST."""
        cid = call_id or self._router.fleet_state.session_id
        if not cid:
            raise RuntimeError("No call_id available yet: wait for slot.admitted or pass call_id")
        return await self._model.state_graph_client().get_state(cid)

    # ---------------------------------------------------- reasoning + XGrammar 2

    def reason(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        json_schema: Mapping[str, Any] | None = None,
        structured_outputs: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: Any = None,
        model: str | None = None,
        request_id: str | None = None,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        enable_thinking: bool = False,
        response_format: Mapping[str, Any] | None = None,
    ) -> ReasonHandle:
        """Dispatch a direct reasoning call to ProsodyReasoner (Qwen4-35B-A3B + LoRA).

        Passing ``json_schema`` automatically enables vLLM **XGrammar 2**
        structured decoding (``structured_outputs={"json": json_schema}``) on
        the dedicated H100 reasoner, with automatic fallback to ``response_format``
        on serverless OpenAI-compatible backends.
        """
        rid = request_id or utils.shortuuid("reason-")
        body: dict[str, Any] = {
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if model is not None:
            body["model"] = model
        if tools is not None:
            body["tools"] = [dict(t) for t in tools]
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if max_completion_tokens is not None:
            body["max_completion_tokens"] = max_completion_tokens
        if response_format is not None:
            body["response_format"] = dict(response_format)
        so: dict[str, Any] | None = dict(structured_outputs) if structured_outputs else None
        if json_schema is not None:
            so = {"json": dict(json_schema), **(so or {})}
        if so is not None:
            body["structured_outputs"] = so
        handle = ReasonHandle(rid, cancel_fn=self.cancel_reason)
        self._router.register_reason_handle(handle)
        self._control(ReasonRequest(id=rid, body=body))
        return handle

    def reason_decide(
        self,
        state: Mapping[str, Any],
        questions: Sequence[str],
        *,
        request_id: str | None = None,
    ) -> ReasonHandle:
        """Dispatch a structured XGrammar 2 policy decision against the current StateGraph."""
        rid = request_id or utils.shortuuid("decide-")
        handle = ReasonHandle(rid, cancel_fn=self.cancel_reason)
        self._router.register_reason_handle(handle)
        self._control(
            ReasonRequest(
                id=rid,
                body={
                    "decide": True,
                    "state": dict(state),
                    "questions": [str(q) for q in questions],
                },
            )
        )
        return handle

    def cancel_reason(self, request_id: str) -> None:
        """Cooperatively cancel an in-flight reasoning request."""
        self._control(ReasonCancel(id=request_id))

    def emit_plugin(self, name: WireEventType, event: object) -> None:
        self.emit(name, event)
        self._model.emit(name, event)

    def _emit_plugin(self, name: WireEventType, event: object) -> None:
        self.emit_plugin(name, event)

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
            self._router.note_uplink_started()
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
            self._router.note_commentary_sent(thought_id)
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
            if say:
                self._router.note_commentary_sent()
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
        self._router.handle_event(event)

    def _on_transcript(self, event: TranscriptEvent) -> None:
        self._router.handle_transcript(event)

    @property
    def audio_stream(self) -> AsyncIterator[llm.DuplexAudioFrame]:
        return self._iter_audio()

    async def _iter_audio(self) -> AsyncIterator[llm.DuplexAudioFrame]:
        async for frame in self._audio_ch:
            frame_idx = self._output_audio_frames
            self._output_audio_frames += 1
            if self._gate.is_speaking or frame_idx == 0:
                self._router.note_downlink_audio(frame_idx)
            yield llm.DuplexAudioFrame(frame=frame, start_ms=frame_idx * FRAME_MS)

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
        self._router.close_reason_handles()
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
