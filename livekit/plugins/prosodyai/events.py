"""Gateway control-frame parse. Event shapes live in ``wire``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .frames import GatewayControlFrame
from .slot import (
    AgentText,
    AssistantChoseNotToRespond,
    BackchannelEmitted,
    DirectiveRead,
    Firing,
    InputCancelled,
    LiveServerSlotEvent,
    LiveSlotEvent,
    MultilingualMode,
    OverlapKind,
    PronunciationEntry,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ReasonStarted,
    ResponseInterrupted,
    ServerSlotEvent,
    SlotAdmitted,
    SlotAudioFixtureEvent,
    SlotBundle,
    SlotDegraded,
    SlotDropped,
    SlotDtmfEvent,
    SlotFirstAudio,
    SlotMuteAck,
    SlotProsodyState,
    SlotRefused,
    SlotSpeakerContext,
    SlotSpeechActivity,
    SlotStateGraph,
    SlotUsage,
    SlotVoiceTarget,
    SlotWarning,
    SpeechRole,
    ThoughtDone,
    ToolCall,
    ToolCallInterrupted,
    ToolCallProcessed,
    ToolGate,
    TurnTakingProfile,
    VoicemailToneDetected,
    parse_live_server_event,
    parse_server_slot_event,
)
from .wire import (
    AgentStateEvent,
    ConversationBargeInEvent as BargeInEvent,
    ConversationEntitySpanEvent as EntitySpanEvent,
    ConversationIntonationPhraseEvent as IntonationPhraseEvent,
    ConversationProminenceEvent as ProminenceEvent,
    ConversationStateDeltaEvent as StateDeltaEvent,
    ConversationTurnBoundaryEvent as TurnBoundaryEvent,
    ConversationWireEvent as ConversationEvent,
    GatewayAgentToolEvent as AgentToolEvent,
    GatewayAgentToolStatusEvent as AgentToolStatusEvent,
    GatewayIdentityResolvedEvent as IdentityResolvedEvent,
    GatewayModelEvent as ModelEvent,
    GatewayNewSpeakerEvent as NewSpeakerEvent,
    GatewaySpeakerChangeEvent as SpeakerChangeEvent,
    IdentityEvent,
    IntonationTerminal,
    MomentRecordEvent,
    SpeakerVerdictEvent,
    TextEvent,
    TranscriptDelta,
    TranscriptEvent,
    TranscriptRevisionEvent,
    WireEventType,
    parse_identity_payload,
    parse_room_event,
    parse_transcript_payload,
)


class SlotEventType(WireEventType):
    """Canonical ``0x03`` control event types emitted by the full-duplex speech slot."""

    ADMITTED = SlotAdmitted.WIRE_TYPE
    AGENT_TEXT = AgentText.WIRE_TYPE
    ASSISTANT_NO_RESPONSE = AssistantChoseNotToRespond.WIRE_TYPE
    AUDIO_FIXTURE = SlotAudioFixtureEvent.WIRE_TYPE
    BACKCHANNEL = BackchannelEmitted.WIRE_TYPE
    BUNDLE = SlotBundle.WIRE_TYPE
    DEGRADED = SlotDegraded.WIRE_TYPE
    DIRECTIVE_FIRING = Firing.WIRE_TYPE
    DIRECTIVE_READ = DirectiveRead.WIRE_TYPE
    DROPPED = SlotDropped.WIRE_TYPE
    DTMF = SlotDtmfEvent.WIRE_TYPE
    FIRST_AUDIO = SlotFirstAudio.WIRE_TYPE
    INPUT_CANCELLED = InputCancelled.WIRE_TYPE
    MUTE_ACK = SlotMuteAck.WIRE_TYPE
    PROSODY = SlotProsodyState.WIRE_TYPE
    REASON_DELTA = ReasonDelta.WIRE_TYPE
    REASON_DONE = ReasonDone.WIRE_TYPE
    REASON_ERROR = ReasonError.WIRE_TYPE
    REASON_STARTED = ReasonStarted.WIRE_TYPE
    REFUSED = SlotRefused.WIRE_TYPE
    RESPONSE_INTERRUPTED = ResponseInterrupted.WIRE_TYPE
    SPEECH_ACTIVITY = SlotSpeechActivity.WIRE_TYPE
    STATE_GRAPH = SlotStateGraph.WIRE_TYPE
    THOUGHT_DONE = ThoughtDone.WIRE_TYPE
    TOOL_CALL = ToolCall.WIRE_TYPE
    TOOL_GATE = ToolGate.WIRE_TYPE
    TOOL_INTERRUPTED = ToolCallInterrupted.WIRE_TYPE
    TOOL_PROCESSED = ToolCallProcessed.WIRE_TYPE
    USAGE = SlotUsage.WIRE_TYPE
    VOICEMAIL_TONE = VoicemailToneDetected.WIRE_TYPE
    WARNING = SlotWarning.WIRE_TYPE


__all__ = [
    "AgentStateEvent",
    "AgentText",
    "AgentToolEvent",
    "AgentToolStatusEvent",
    "AssistantChoseNotToRespond",
    "BackchannelEmitted",
    "BargeInEvent",
    "ConversationEvent",
    "DirectiveRead",
    "EntitySpanEvent",
    "Firing",
    "GatewayEvent",
    "IdentityEvent",
    "IdentityResolvedEvent",
    "InputCancelled",
    "IntonationPhraseEvent",
    "IntonationTerminal",
    "LiveServerSlotEvent",
    "LiveSlotEvent",
    "ModelEvent",
    "MomentRecordEvent",
    "MultilingualMode",
    "NewSpeakerEvent",
    "OverlapKind",
    "ProminenceEvent",
    "PronunciationEntry",
    "ReasonDelta",
    "ReasonDone",
    "ReasonError",
    "ReasonStarted",
    "ReadyEvent",
    "ResponseInterrupted",
    "ServerSlotEvent",
    "SlotAdmitted",
    "SlotAudioFixtureEvent",
    "SlotBundle",
    "SlotDegraded",
    "SlotDropped",
    "SlotDtmfEvent",
    "SlotEventType",
    "SlotFirstAudio",
    "SlotMuteAck",
    "SlotProsodyState",
    "SlotRefused",
    "SlotSpeakerContext",
    "SlotSpeechActivity",
    "SlotStateGraph",
    "SlotUsage",
    "SlotVoiceTarget",
    "SlotWarning",
    "SpeakerChangeEvent",
    "SpeakerVerdictEvent",
    "SpeechRole",
    "StateDeltaEvent",
    "TextEvent",
    "ThoughtDone",
    "ToolCall",
    "ToolCallInterrupted",
    "ToolCallProcessed",
    "ToolGate",
    "TranscriptDelta",
    "TranscriptEvent",
    "TranscriptRevisionEvent",
    "TurnBoundaryEvent",
    "TurnTakingProfile",
    "VoicemailToneDetected",
    "parse_control_event",
    "parse_live_server_event",
    "parse_room_event",
    "parse_server_slot_event",
]


@dataclass
class ReadyEvent:
    """The session handshake completed."""


GatewayEvent = (
    ReadyEvent
    | AgentStateEvent
    | TextEvent
    | IdentityEvent
    | TranscriptEvent
    | TranscriptRevisionEvent
    | SpeakerVerdictEvent
    | MomentRecordEvent
    | ModelEvent
    | ConversationEvent
    | ServerSlotEvent
)


def _json_object(payload: bytes) -> Mapping[str, Any] | None:
    try:
        frame = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(frame, dict):
        return None
    return frame


def parse_control_event(frame: GatewayControlFrame) -> GatewayEvent | None:
    if frame.kind == GatewayControlFrame.HANDSHAKE:
        return ReadyEvent()
    if frame.kind == GatewayControlFrame.TEXT:
        return TextEvent(text=frame.payload.decode("utf-8", errors="replace"))
    if frame.kind == GatewayControlFrame.CONTROL:
        return parse_server_slot_event(frame.payload)
    body = _json_object(frame.payload)
    if body is None:
        return None
    if frame.kind == GatewayControlFrame.EVENT:
        return parse_room_event(body)
    if frame.kind == GatewayControlFrame.TRANSCRIPT:
        return parse_transcript_payload(body)
    if frame.kind == GatewayControlFrame.IDENTITY:
        return parse_identity_payload(body)
    return None
