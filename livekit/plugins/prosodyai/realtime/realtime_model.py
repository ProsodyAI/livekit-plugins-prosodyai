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
import weakref
from dataclasses import dataclass

from livekit import rtc
from livekit.agents import llm
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ..events import (
    BackchannelEmitted,
    BargeInEvent,
    OverlapKind,
    ReasonDone,
    ReasonStarted,
    SlotAdmitted,
    SlotBundle,
    SlotEventType,
    SlotFirstAudio,
    SlotProsodyState,
    SlotSpeakerContext,
    SlotStateGraph,
    SlotVoiceTarget,
    TurnBoundaryEvent,
)
from ..gateway import DEFAULT_ORIGIN, GatewayConnection, SessionOptions
from ..interruption import (
    NeuralAudioGate,
    OverlapClassification,
    ProsodyInterruptionDetector,
    ProsodyInterruptionStream,
    ProsodyOverlapDecision,
)
from ..state_graph import (
    LiveFleetState,
    ReasonHandle,
    StateGraphClient,
    StateGraphSnapshot,
    StateGraphTransitionsPage,
)
from ..wire import (
    ConversationEventType,
    GatewayEventType,
    RoomEventType,
    WireEventType,
)
from .session import NUM_CHANNELS, DuplexSession

__all__ = [
    "BackchannelEmitted",
    "BargeInEvent",
    "ConversationEventType",
    "DuplexModel",
    "DuplexSession",
    "GatewayEventType",
    "LiveFleetState",
    "NUM_CHANNELS",
    "NeuralAudioGate",
    "OverlapClassification",
    "OverlapKind",
    "ProsodyInterruptionDetector",
    "ProsodyInterruptionStream",
    "ProsodyOverlapDecision",
    "ReasonDone",
    "ReasonHandle",
    "ReasonStarted",
    "RoomEventType",
    "SlotAdmitted",
    "SlotBundle",
    "SlotEventType",
    "SlotFirstAudio",
    "SlotProsodyState",
    "SlotSpeakerContext",
    "SlotStateGraph",
    "SlotVoiceTarget",
    "StateGraphClient",
    "StateGraphSnapshot",
    "StateGraphTransitionsPage",
    "TurnBoundaryEvent",
]


@dataclass
class _RealtimeOptions:
    api_key: str
    url: str
    base_url: str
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
        bundle: str | None = None,
        bundle_fetch: str | None = None,
        directed: bool | None = None,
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
            bundle: Optional compiled directive bundle ID for SemPlex slots.
            bundle_fetch: Optional signed presigned URL to fetch the directive bundle.
            directed: Enable directed Semantic HAMT / Director control on the slot.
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
                bundle=bundle,
                bundle_fetch=bundle_fetch,
                directed=directed,
            )
            if (
                voice
                or capabilities
                or reasoning_model
                or bundle
                or bundle_fetch
                or directed is not None
            )
            else None
        )
        origin = base_url if is_given(base_url) else DEFAULT_ORIGIN
        connection = GatewayConnection.from_environment(
            api_key=api_key,
            base_url=origin,
            options=resolved_opts,
        )
        self._opts = _RealtimeOptions(
            api_key=connection.api_key,
            url=connection.url,
            base_url=origin,
            call_binding=call_binding,
        )
        self._sessions = weakref.WeakSet[DuplexSession]()
        self._pending_gate: NeuralAudioGate | None = None

    def state_graph_client(self) -> StateGraphClient:
        """Return an async REST client for ``/v1/calls/{call}/state`` & ``/transitions``."""
        return StateGraphClient(api_key=self._opts.api_key, base_url=self._opts.base_url)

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
