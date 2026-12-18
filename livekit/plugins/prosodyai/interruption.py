"""Neural speech gating and interruption detection backed by ProsodyAI events.

Both :class:`NeuralAudioGate` and :class:`ProsodyInterruptionDetector` derive
every decision from model-committed neural readouts (``SlotSpeechActivity``,
``BargeInEvent``, ``ResponseInterrupted``, ``InputCancelled``,
``BackchannelEmitted``, and ``TurnBoundaryEvent``) rather than downstream PCM
RMS or VAD heuristics.
"""

from __future__ import annotations

import contextlib
import time
import weakref
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.inference.interruption import (
    InterruptionDataFrameType,
    OverlappingSpeechEvent,
)
from livekit.agents.language import LanguageCode
from livekit.agents.metrics.base import InterruptionMetrics, Metadata
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.voice.turn import InterruptionOptions, TurnHandlingOptions

from .events import (
    BackchannelEmitted,
    BargeInEvent,
    InputCancelled,
    ResponseInterrupted,
    SlotEventType,
    SlotSpeechActivity,
    SpeechRole,
    TurnBoundaryEvent,
)
from .gateway import SAMPLE_RATE
from .tracks import StrEnum
from .wire import ConversationEventType

__all__ = [
    "NeuralAudioGate",
    "OverlapClassification",
    "ProsodyInterruptionDetector",
    "ProsodyInterruptionStream",
    "ProsodyOverlapDecision",
]

_TEXT_FALLBACK_HOLD_FRAMES = 5
_EOT_UNLIKELY_THRESHOLD = 0.5


class NeuralAudioGate:
    """``llm.AudioGate`` driven by neural ``SlotSpeechActivity(ASSISTANT)`` (zero PCM RMS).

    Eliminates the 500 ms PCM RMS silence tail of LiveKit's fallback
    ``AdaptiveNoiseGate`` by opening and closing output bursts directly on
    committed assistant speech edges, ``ResponseInterrupted``, and unresolved
    ``BargeInEvent``.
    """

    def __init__(self, *, text_fallback_frames: int = _TEXT_FALLBACK_HOLD_FRAMES) -> None:
        self._assistant_speaking = False
        self._neural_activity_seen = False
        self._text_fallback_remaining = 0
        self._text_fallback_frames = max(1, int(text_fallback_frames))

    @property
    def active(self) -> bool:
        if self._neural_activity_seen:
            return self._assistant_speaking
        return self._assistant_speaking or self._text_fallback_remaining > 0

    @property
    def neural_activity_seen(self) -> bool:
        return self._neural_activity_seen

    def set_assistant_speaking(self, active: bool) -> None:
        self._neural_activity_seen = True
        self._assistant_speaking = bool(active)
        if not self._assistant_speaking:
            self._text_fallback_remaining = 0

    def note_text_output(self) -> None:
        """Open a bounded non-RMS window only before any neural ``SlotSpeechActivity`` arrives."""
        if not self._neural_activity_seen:
            self._text_fallback_remaining = self._text_fallback_frames

    def deactivate(self) -> None:
        self._assistant_speaking = False
        self._text_fallback_remaining = 0

    def update(self, frame: rtc.AudioFrame) -> bool:
        del frame  # Gated strictly by neural speech activity, never PCM RMS.
        if self._neural_activity_seen:
            return self._assistant_speaking
        if self._text_fallback_remaining > 0:
            self._text_fallback_remaining -= 1
            return True
        return self._assistant_speaking


class OverlapClassification(StrEnum):
    """Typed classification of overlapping speech reported by ProsodyAI."""

    INTERRUPTION = "interruption"
    BACKCHANNEL = "backchannel"
    FALSE_INTERRUPTION = "false_interruption"
    RESOLVED = "resolved"


class ProsodyOverlapDecision(BaseModel):
    """Typed neural overlap verdict paired with LiveKit ``OverlappingSpeechEvent`` emission."""

    model_config = ConfigDict(frozen=True)

    classification: OverlapClassification
    is_interruption: bool
    frame: int = 0
    duration_ms: int = 0
    token: str = ""
    spoken_text: str = ""


class ProsodyInterruptionStream:
    """Async stream of LiveKit ``OverlappingSpeechEvent`` values fed by neural ProsodyAI events."""

    def __init__(self, *, detector: ProsodyInterruptionDetector) -> None:
        self._detector = detector
        self._event_ch = utils.aio.Chan[OverlappingSpeechEvent]()
        self._input_ended = False

    def push_frame(self, frame: InterruptionDataFrameType) -> None:
        """Accept LiveKit audio/sentinel frames without computing PCM RMS or remote VAD."""
        del frame
        if self._input_ended:
            raise RuntimeError("ProsodyInterruptionStream input ended")
        if self._event_ch.closed:
            raise RuntimeError("ProsodyInterruptionStream is closed")

    def flush(self) -> None:
        if self._input_ended:
            raise RuntimeError("ProsodyInterruptionStream input ended")
        if self._event_ch.closed:
            raise RuntimeError("ProsodyInterruptionStream is closed")

    def end_input(self) -> None:
        self._input_ended = True

    def emit_event(self, event: OverlappingSpeechEvent) -> None:
        if not self._event_ch.closed:
            with contextlib.suppress(utils.aio.ChanClosed):
                self._event_ch.send_nowait(event)

    async def aclose(self) -> None:
        self._input_ended = True
        self._event_ch.close()

    def __aiter__(self) -> AsyncIterator[OverlappingSpeechEvent]:
        return self

    async def __anext__(self) -> OverlappingSpeechEvent:
        try:
            return await self._event_ch.recv()
        except utils.aio.ChanClosed:
            raise StopAsyncIteration from None


class ProsodyInterruptionDetector(
    rtc.EventEmitter[Literal["overlapping_speech", "error", "metrics_collected"]]
):
    """Neural interruption and turn-handling adapter for LiveKit Agents.

    Subscribes to a ProsodyAI :class:`DuplexModel` or :class:`DuplexSession`
    (or accepts direct typed event observations) and translates committed
    neural ``BargeInEvent``, ``ResponseInterrupted``, ``InputCancelled``,
    ``BackchannelEmitted``, ``TurnBoundaryEvent``, and ``SlotSpeechActivity``
    readouts into LiveKit ``OverlappingSpeechEvent`` emissions and
    ``TurnHandlingOptions`` configuration.
    """

    def __init__(self, source: rtc.EventEmitter[Any] | None = None) -> None:
        super().__init__()
        self._label = f"{type(self).__module__}.{type(self).__name__}"
        self._streams = weakref.WeakSet[ProsodyInterruptionStream]()
        self._subscriptions: list[tuple[rtc.EventEmitter[Any], Any, Callable[[Any], None]]] = []
        self._latest_decision: ProsodyOverlapDecision | None = None
        self._user_speaking = False
        self._assistant_speaking = False
        self._overlap_started_at: float | None = None
        self._last_turn_boundary_at: float | None = None
        if source is not None:
            self.attach(source)

    @property
    def model(self) -> str:
        return "prosody-neural-interruption"

    @property
    def provider(self) -> str:
        return "prosodyai"

    @property
    def label(self) -> str:
        return self._label

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def latest_decision(self) -> ProsodyOverlapDecision | None:
        return self._latest_decision

    @property
    def user_speaking(self) -> bool:
        return self._user_speaking

    @property
    def assistant_speaking(self) -> bool:
        return self._assistant_speaking

    def attach(self, source: rtc.EventEmitter[Any]) -> None:
        """Bind this detector to a ``DuplexModel`` or ``DuplexSession`` event emitter."""
        self.detach()
        bindings: tuple[tuple[Any, Callable[[Any], None]], ...] = (
            (ConversationEventType.BARGE_IN, self.observe_barge_in),
            (ConversationEventType.TURN_BOUNDARY, self.observe_turn_boundary),
            (SlotEventType.RESPONSE_INTERRUPTED, self.observe_response_interrupted),
            (SlotEventType.INPUT_CANCELLED, self.observe_input_cancelled),
            (SlotEventType.BACKCHANNEL, self.observe_backchannel),
            (SlotEventType.SPEECH_ACTIVITY, self.observe_speech_activity),
        )
        for event_name, handler in bindings:
            source.on(event_name, handler)
            self._subscriptions.append((source, event_name, handler))

    def detach(self) -> None:
        for source, event_name, handler in self._subscriptions:
            with contextlib.suppress(Exception):
                source.off(event_name, handler)
        self._subscriptions.clear()

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ProsodyInterruptionStream:
        del conn_options
        stream = ProsodyInterruptionStream(detector=self)
        self._streams.add(stream)
        return stream

    def turn_handling_options(
        self,
        *,
        enabled: bool = True,
        resume_false_interruption: bool = True,
        false_interruption_timeout: float | None = 2.0,
        min_words: int = 0,
        use_detector_for_turn_detection: bool = False,
    ) -> TurnHandlingOptions:
        """Build LiveKit ``TurnHandlingOptions`` wired to ProsodyAI neural turn-taking."""
        interruption: InterruptionOptions = {
            "enabled": enabled,
            "discard_audio_if_uninterruptible": False,
            "min_words": max(0, int(min_words)),
            "resume_false_interruption": resume_false_interruption,
            "false_interruption_timeout": false_interruption_timeout,
        }
        return TurnHandlingOptions(
            turn_detection=self if use_detector_for_turn_detection else "realtime_llm",
            interruption=interruption,
        )

    # ------------------------------------------------- LiveKit _TurnDetector

    async def unlikely_threshold(self, language: LanguageCode | None) -> float | None:
        del language
        return _EOT_UNLIKELY_THRESHOLD

    async def supports_language(self, language: LanguageCode | None) -> bool:
        del language
        return True

    async def predict_end_of_turn(
        self,
        chat_ctx: llm.ChatContext,
        *,
        timeout: float | None = None,
    ) -> float:
        del chat_ctx, timeout
        if self._user_speaking:
            return 0.0
        if self._last_turn_boundary_at is not None:
            return 1.0
        return 0.5

    # ---------------------------------------------------- neural observations

    def observe_speech_activity(self, event: SlotSpeechActivity) -> None:
        if event.role is SpeechRole.USER:
            self._user_speaking = event.active
            if event.active and self._assistant_speaking and self._overlap_started_at is None:
                self._overlap_started_at = time.time()
            elif not event.active:
                self._overlap_started_at = None
        elif event.role is SpeechRole.ASSISTANT:
            self._assistant_speaking = event.active
            if not event.active:
                self._overlap_started_at = None

    def observe_turn_boundary(self, event: TurnBoundaryEvent) -> None:
        del event
        self._user_speaking = False
        self._overlap_started_at = None
        self._last_turn_boundary_at = time.time()

    def observe_barge_in(self, event: BargeInEvent) -> ProsodyOverlapDecision:
        now = time.time()
        if not event.resolved:
            if self._overlap_started_at is None:
                self._overlap_started_at = now
            decision = ProsodyOverlapDecision(
                classification=OverlapClassification.INTERRUPTION,
                is_interruption=True,
                duration_ms=event.duration_ms,
            )
            self._emit_overlap(
                decision,
                detected_at=now,
                started_at=self._overlap_started_at,
                agent_ended=False,
            )
            return decision

        started_at = self._overlap_started_at
        self._overlap_started_at = None
        decision = ProsodyOverlapDecision(
            classification=OverlapClassification.RESOLVED,
            is_interruption=False,
            duration_ms=event.duration_ms,
        )
        self._emit_overlap(
            decision,
            detected_at=now,
            started_at=started_at,
            agent_ended=True,
        )
        return decision

    def observe_response_interrupted(
        self,
        event: ResponseInterrupted,
    ) -> ProsodyOverlapDecision:
        now = time.time()
        started_at = self._overlap_started_at or now
        self._assistant_speaking = False
        self._overlap_started_at = None
        decision = ProsodyOverlapDecision(
            classification=OverlapClassification.INTERRUPTION,
            is_interruption=True,
            frame=event.frame,
            spoken_text=event.spoken_text,
        )
        self._emit_overlap(
            decision,
            detected_at=now,
            started_at=started_at,
            agent_ended=False,
        )
        return decision

    def observe_input_cancelled(self, event: InputCancelled) -> ProsodyOverlapDecision:
        now = time.time()
        started_at = self._overlap_started_at
        self._user_speaking = False
        self._overlap_started_at = None
        decision = ProsodyOverlapDecision(
            classification=OverlapClassification.FALSE_INTERRUPTION,
            is_interruption=False,
            frame=event.frame,
        )
        self._emit_overlap(
            decision,
            detected_at=now,
            started_at=started_at,
            agent_ended=False,
        )
        return decision

    def observe_backchannel(self, event: BackchannelEmitted) -> ProsodyOverlapDecision:
        now = time.time()
        decision = ProsodyOverlapDecision(
            classification=OverlapClassification.BACKCHANNEL,
            is_interruption=False,
            frame=event.frame,
            token=event.token,
        )
        self._emit_overlap(
            decision,
            detected_at=now,
            started_at=self._overlap_started_at or now,
            agent_ended=False,
        )
        return decision

    def _emit_overlap(
        self,
        decision: ProsodyOverlapDecision,
        *,
        detected_at: float,
        started_at: float | None,
        agent_ended: bool,
    ) -> None:
        self._latest_decision = decision
        delay = max(0.0, detected_at - started_at) if started_at is not None else 0.0
        ev = OverlappingSpeechEvent(
            created_at=detected_at,
            detected_at=detected_at,
            is_interruption=decision.is_interruption,
            agent_ended=agent_ended,
            overlap_started_at=started_at,
            detection_delay=delay,
            num_requests=1,
        )
        for stream in list(self._streams):
            stream.emit_event(ev)
        self.emit("overlapping_speech", ev)
        self.emit(
            "metrics_collected",
            InterruptionMetrics(
                timestamp=detected_at,
                total_duration=0.0,
                prediction_duration=0.0,
                detection_delay=delay,
                num_interruptions=1 if decision.is_interruption else 0,
                num_backchannels=1
                if decision.classification is OverlapClassification.BACKCHANNEL
                else 0,
                num_requests=1,
                metadata=Metadata(model_name=self.model, model_provider=self.provider),
            ),
        )

    async def aclose(self) -> None:
        self.detach()
        for stream in list(self._streams):
            await stream.aclose()
