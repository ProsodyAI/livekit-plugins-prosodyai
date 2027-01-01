"""The ProsodyAI event wire, declared once (stdlib-only).

Two frozen wires: the model wire (committed tracker/conversation events on
prediction envelopes) and the gateway wire (kind-tagged frames on caller sockets).
"""

from __future__ import annotations

import collections.abc
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, Mapping, Optional, Union, get_args, get_origin, get_type_hints

WIRE_TYPE_KEY = "type"


class WireEventType(str, Enum):
    """Base for wire event-type enums whose values are the wire bytes."""

    def __str__(self) -> str:
        return self.value


KIND_HANDSHAKE = 0x00
KIND_AUDIO = 0x01
KIND_TEXT = 0x02
KIND_CONTROL = 0x03
KIND_IDENTITY = 0x04
KIND_TRANSCRIPT = 0x05
KIND_EVENT = 0x06
KIND_CODES = 0x07


def speaker_label(lane: int) -> str:
    """Serialize one integer identity/state lane as its stable internal key."""
    return f"speaker_{lane}"


def _is_optional(annotation: Any) -> bool:
    return get_origin(annotation) is Union and type(None) in get_args(annotation)


def _unwrap_optional(annotation: Any) -> Any:
    return (
        next(a for a in get_args(annotation) if a is not type(None))
        if _is_optional(annotation)
        else annotation
    )


def _coerce_item(annotation: Any, item: Any, key: str, owner: str) -> Any:
    if get_origin(annotation) is Union:
        if not isinstance(item, Mapping):
            return None
        by_type = {cls.TYPE.value: cls for cls in get_args(annotation)}
        shape = by_type.get(str(item.get(WIRE_TYPE_KEY)))
        return None if shape is None else parse_wire(shape, item, f"{owner} {key}")
    return _coerce(annotation, item, key, owner)


def _coerce(annotation: Any, value: Any, key: str, owner: str) -> Any:
    if annotation in (int, float, bool, str):
        return annotation(value)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(str(value))
    if get_origin(annotation) is tuple:
        inner = get_args(annotation)[0]
        return tuple(
            p for p in (_coerce_item(inner, i, key, owner) for i in value) if p is not None
        )
    if get_origin(annotation) in (dict, collections.abc.Mapping):
        if not isinstance(value, Mapping):
            raise ValueError(f"{owner} field {key!r} must be an object")
        return dict(value)
    if isinstance(annotation, type) and is_dataclass(annotation):
        return parse_wire(annotation, value, f"{owner} {key}")
    return value


def parse_wire(cls: type, entry: Mapping[str, Any], owner: str) -> Any:
    """Build one declared wire shape from its payload; strict on required fields."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"{owner} must be an object")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for declared in fields(cls):
        annotation = hints[declared.name]
        value = entry.get(declared.name)
        if value is None:
            if declared.default is not MISSING or declared.default_factory is not MISSING:
                continue
            if _is_optional(annotation):
                kwargs[declared.name] = None
                continue
            raise ValueError(f"{owner} is missing required field {declared.name!r}")
        kwargs[declared.name] = _coerce(_unwrap_optional(annotation), value, declared.name, owner)
    return cls(**kwargs)


def _event_shape(family: type, union: Any, entry: Mapping[str, Any]) -> Any:
    try:
        event_type = family(str(entry.get(WIRE_TYPE_KEY)))
    except ValueError:
        return None
    shape = {cls.TYPE: cls for cls in get_args(union)}[event_type]
    return parse_wire(shape, entry, f"{event_type.value} event")


class WireShape:
    """One declared wire shape; fields are the full serialize contract."""

    TYPE: ClassVar[Optional[WireEventType]] = None

    def to_dict(self) -> dict[str, Any]:
        return to_wire(self)

    def to_payload(self) -> dict[str, Any]:
        body = to_wire(self)
        body.pop(WIRE_TYPE_KEY, None)
        return body


def to_wire(value: Any) -> Any:
    """Serialize one declared shape, or one field of one, to its payload form."""
    if isinstance(value, WireShape):
        payload: dict[str, Any] = {} if value.TYPE is None else {WIRE_TYPE_KEY: value.TYPE.value}
        for declared in fields(value):
            payload[declared.name] = to_wire(getattr(value, declared.name))
        return payload
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [to_wire(item) for item in value]
    if isinstance(value, Mapping):
        return {key: to_wire(item) for key, item in value.items()}
    return value


class TrackerEventType(WireEventType):
    SPEAKER_CHANGE = "speaker_change"
    NEW_SPEAKER = "new_speaker"
    IDENTITY_RESOLVED = "identity_resolved"


@dataclass(frozen=True)
class _TrackerEvent(WireShape):
    frame_ms: int
    lane: int


@dataclass(frozen=True)
class TrackerSpeakerChangeEvent(_TrackerEvent):
    TYPE: ClassVar[TrackerEventType] = TrackerEventType.SPEAKER_CHANGE
    previous_lane: Optional[int]
    known_id: Optional[str] = None
    previous_known_id: Optional[str] = None


@dataclass(frozen=True)
class TrackerNewSpeakerEvent(_TrackerEvent):
    TYPE: ClassVar[TrackerEventType] = TrackerEventType.NEW_SPEAKER
    evidence_seconds: float


@dataclass(frozen=True)
class TrackerIdentityResolvedEvent(_TrackerEvent):
    TYPE: ClassVar[TrackerEventType] = TrackerEventType.IDENTITY_RESOLVED
    person_id: str
    verified: bool


TrackerEvent = Union[
    TrackerSpeakerChangeEvent,
    TrackerNewSpeakerEvent,
    TrackerIdentityResolvedEvent,
]


class ConversationEventType(WireEventType):
    STATE_DELTA = "state_delta"
    TURN_BOUNDARY = "turn_boundary"
    BARGE_IN = "barge_in"
    ENTITY_SPAN = "entity_span"
    INTONATION_PHRASE = "intonation_phrase"
    PROMINENCE = "prominence"


@dataclass(frozen=True)
class _TimedConversationEvent(WireShape):
    frame_ms: int
    commit_ms: int


@dataclass(frozen=True)
class _SpanConversationEvent(_TimedConversationEvent):
    duration_ms: int


@dataclass(frozen=True)
class ConversationStateDeltaEvent(_SpanConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.STATE_DELTA
    magnitude: float
    resolved: bool


@dataclass(frozen=True)
class ConversationTurnBoundaryEvent(_TimedConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.TURN_BOUNDARY


@dataclass(frozen=True)
class ConversationBargeInEvent(_SpanConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.BARGE_IN
    resolved: bool


@dataclass(frozen=True)
class ConversationEntitySpanEvent(_SpanConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.ENTITY_SPAN
    kind: str


class IntonationTerminal(WireEventType):
    FALL = "fall"
    RISE = "rise"
    LEVEL = "level"


@dataclass(frozen=True)
class ConversationIntonationPhraseEvent(_SpanConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.INTONATION_PHRASE
    terminal: IntonationTerminal
    glide_st: float


@dataclass(frozen=True)
class ConversationProminenceEvent(_SpanConversationEvent):
    TYPE: ClassVar[ConversationEventType] = ConversationEventType.PROMINENCE


ConversationWireEvent = Union[
    ConversationStateDeltaEvent,
    ConversationTurnBoundaryEvent,
    ConversationBargeInEvent,
    ConversationEntitySpanEvent,
    ConversationIntonationPhraseEvent,
    ConversationProminenceEvent,
]

IDENTITY_TIMELINE_SCHEMA_VERSION = 1


class IdentityDecision(WireEventType):
    COMMIT = "commit"
    MINT = "mint"
    HOLD = "hold"


@dataclass(frozen=True)
class IdentitySpan(WireShape):
    start_ms: int
    end_ms: int
    commit_ms: int
    lane: int
    speaker_id: Optional[str]
    decision: IdentityDecision
    late_resolved: bool = False
    unique_voice: bool = False


@dataclass(frozen=True)
class IdentityLane(WireShape):
    lane: int
    speaker_id: str
    person_id: Optional[str] = None
    display_name: Optional[str] = None
    resumed: bool = False
    is_agent: bool = False


@dataclass(frozen=True)
class IdentityTimeline(WireShape):
    schema_version: int
    model_provenance: Mapping[str, Any]
    spans: tuple[IdentitySpan, ...]
    lanes: tuple[IdentityLane, ...]
    events: tuple[TrackerEvent, ...] = ()


def parse_identity_span(entry: Mapping[str, Any]) -> IdentitySpan:
    return parse_wire(IdentitySpan, entry, "identity span")


def parse_identity_lane(entry: Mapping[str, Any]) -> IdentityLane:
    return parse_wire(IdentityLane, entry, "identity lane")


def parse_identity_timeline(entry: Mapping[str, Any]) -> IdentityTimeline:
    return parse_wire(IdentityTimeline, entry, "identity timeline")


def parse_conversation_event(entry: Mapping[str, Any]) -> Optional[ConversationWireEvent]:
    return _event_shape(ConversationEventType, ConversationWireEvent, entry)


def parse_tracker_event(entry: Mapping[str, Any]) -> Optional[TrackerEvent]:
    return _event_shape(TrackerEventType, TrackerEvent, entry)


class GatewayEventType(WireEventType):
    SPEAKER_CHANGE = "prosodyai.speaker_change"
    NEW_SPEAKER = "prosodyai.new_speaker"
    IDENTITY_RESOLVED = "prosodyai.identity_resolved"
    AGENT_TOOL = "prosodyai.agent_tool"
    AGENT_TOOL_STATUS = "prosodyai.agent_tool_status"


@dataclass(frozen=True)
class _GatewaySpeakerEvent(WireShape):
    timestamp_ms: int
    session_id: str
    speaker_id: str


@dataclass(frozen=True)
class GatewaySpeakerChangeEvent(_GatewaySpeakerEvent):
    TYPE: ClassVar[GatewayEventType] = GatewayEventType.SPEAKER_CHANGE
    previous_speaker_id: Optional[str]
    person_id: Optional[str]
    display_name: Optional[str]
    is_agent: bool


@dataclass(frozen=True)
class GatewayNewSpeakerEvent(_GatewaySpeakerEvent):
    TYPE: ClassVar[GatewayEventType] = GatewayEventType.NEW_SPEAKER
    evidence_seconds: float
    person_id: Optional[str]
    display_name: Optional[str]


@dataclass(frozen=True)
class GatewayIdentityResolvedEvent(_GatewaySpeakerEvent):
    TYPE: ClassVar[GatewayEventType] = GatewayEventType.IDENTITY_RESOLVED
    person_id: Optional[str]
    display_name: Optional[str]
    verified: bool
    peg_id: Optional[str] = None
    rung: Optional[int] = None
    resumed: Optional[bool] = None


@dataclass(frozen=True)
class GatewayAgentToolEvent(WireShape):
    TYPE: ClassVar[GatewayEventType] = GatewayEventType.AGENT_TOOL
    session_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: str = ""


class ToolCallStatus(WireEventType):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class GatewayAgentToolStatusEvent(WireShape):
    TYPE: ClassVar[GatewayEventType] = GatewayEventType.AGENT_TOOL_STATUS
    session_id: str
    call_id: str
    name: str
    status: ToolCallStatus
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Optional[str] = None
    error: Optional[str] = None


GatewayModelEvent = Union[
    GatewaySpeakerChangeEvent,
    GatewayNewSpeakerEvent,
    GatewayIdentityResolvedEvent,
    GatewayAgentToolEvent,
    GatewayAgentToolStatusEvent,
]


def parse_gateway_model_event(frame: Mapping[str, Any]) -> Optional[GatewayModelEvent]:
    return _event_shape(GatewayEventType, GatewayModelEvent, frame)


class RoomEventType(WireEventType):
    AGENT_STATE = "agent.state"
    SPEECH_WAKE = "speech.wake"
    TEXT = "prosodyai.text"
    IDENTITY = "prosodyai.identity"
    TRANSCRIPT = "prosodyai.transcript"
    TRANSCRIPT_REVISION = "prosodyai.transcript_revision"
    SPEAKER_VERDICT = "prosodyai.speaker_verdict"
    MOMENT = "prosodyai.moment"


AGENT_SPEAKER_ID = "agent"
UNKNOWN_SPEAKER_ID = "unknown"


@dataclass(frozen=True)
class AgentStateEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.AGENT_STATE
    state: str


@dataclass(frozen=True)
class SpeechWakeEvent(WireShape):
    """Live replica readiness for one fleet service, published on the room topic."""

    TYPE: ClassVar[RoomEventType] = RoomEventType.SPEECH_WAKE
    service: str
    status: str
    ready: bool
    active_replicas: int
    wake_requested: bool


@dataclass(frozen=True)
class TextEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.TEXT
    text: str


@dataclass(frozen=True)
class TranscriptDelta(WireShape):
    text: str
    start_ms: int
    end_ms: int
    final: bool = True
    frame: Optional[int] = None
    ipa: Optional[str] = None
    entity_kind: Optional[str] = None
    tempo_sps: Optional[float] = None
    terminal_glide_st: Optional[float] = None
    prominent: Optional[bool] = None
    # A bounded phonetic onset that can support speaker attribution without
    # changing the RNNT word, its timestamps, or its result identity.
    acoustic_support_start_ms: Optional[int] = None
    acoustic_support_end_ms: Optional[int] = None


@dataclass(frozen=True)
class IdentityEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.IDENTITY
    speaker_id: str
    person_id: str
    display_name: Optional[str]
    resumed: bool
    resolved_at_ms: int
    peg_id: Optional[str] = None
    rung: Optional[int] = None


@dataclass(frozen=True)
class TranscriptEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.TRANSCRIPT
    speaker_id: str
    deltas: tuple[TranscriptDelta, ...] = ()
    speaker_authority: Optional[str] = None
    source_speaker_id: Optional[str] = None


@dataclass(frozen=True)
class TranscriptRevisionEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.TRANSCRIPT_REVISION
    speaker_id: str
    start_ms: int
    end_ms: int
    result_id: str
    deltas: tuple[TranscriptDelta, ...]
    origin: str
    authority_id: str
    source_uri: str
    content_sha256: str
    record_version: str
    rung: Optional[int] = None
    peg_id: Optional[str] = None
    target_id: Optional[str] = None
    authority: Optional[str] = None
    raw_text: Optional[str] = None
    raw_ipa: Optional[str] = None
    canonical_ipa: Optional[str] = None
    evidence_quote: Optional[str] = None
    support_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpeakerVerdictEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.SPEAKER_VERDICT
    session_id: str
    start_ms: int
    end_ms: int
    source_speaker_id: str
    speaker_id: str
    authority: str
    peg_id: Optional[str] = None
    rung: Optional[int] = None
    display_name: Optional[str] = None
    resumed: Optional[bool] = None


@dataclass(frozen=True)
class MomentRecordEvent(WireShape):
    TYPE: ClassVar[RoomEventType] = RoomEventType.MOMENT
    session_id: str
    speaker_id: str
    person_id: Optional[str]
    start_ms: int
    end_ms: int
    text: str
    delta: Optional[ConversationStateDeltaEvent] = None


def parse_identity_payload(frame: Mapping[str, Any]) -> IdentityEvent:
    return parse_wire(IdentityEvent, frame, f"{RoomEventType.IDENTITY.value} event")


def parse_transcript_payload(frame: Mapping[str, Any]) -> Optional[TranscriptEvent]:
    event = parse_wire(TranscriptEvent, frame, f"{RoomEventType.TRANSCRIPT.value} event")
    return event if event.deltas else None


SESSION_EVENT_ENVELOPE_VERSION = 1
SESSION_ENVELOPE_KEYS = ("version", "session_id", "generation", "seq", "type")
SESSION_ENVELOPE_ENTRY = "session.envelope"

SESSION_STARTED = "session.started"
SESSION_RESET = "session.reset"
SESSION_FINALIZED = "session.finalized"
SESSION_PROCESSOR_ERROR = "session.processor_error"
PROSODY_DIRECTIVE = "prosody.directive"
ANALYSIS_FINAL = "analysis.final"


@dataclass(frozen=True)
class SessionEvent:
    version: int
    session_id: str
    generation: int
    seq: int
    type: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**{k: getattr(self, k) for k in SESSION_ENVELOPE_KEYS}, **dict(self.fields)}


ROOM_TOPIC_EVENTS: tuple[type, ...] = (
    AgentStateEvent,
    SpeechWakeEvent,
    TextEvent,
    IdentityEvent,
    TranscriptEvent,
    TranscriptRevisionEvent,
    SpeakerVerdictEvent,
    MomentRecordEvent,
    GatewaySpeakerChangeEvent,
    GatewayNewSpeakerEvent,
    GatewayIdentityResolvedEvent,
    GatewayAgentToolEvent,
    GatewayAgentToolStatusEvent,
    ConversationStateDeltaEvent,
    ConversationTurnBoundaryEvent,
    ConversationBargeInEvent,
    ConversationEntitySpanEvent,
    ConversationIntonationPhraseEvent,
    ConversationProminenceEvent,
)


def parse_room_event(payload: Mapping[str, Any]) -> Optional[Any]:
    if not isinstance(payload, Mapping):
        return None
    shape = {s.TYPE.value: s for s in ROOM_TOPIC_EVENTS}.get(str(payload.get(WIRE_TYPE_KEY)))
    return None if shape is None else parse_wire(shape, payload, f"{shape.TYPE.value} event")


def _field_names(event_class: type) -> tuple[str, ...]:
    return tuple(f.name for f in fields(event_class))


def vocabulary() -> dict[str, tuple[str, ...]]:
    """Every event type string mapped to its field names, in wire order."""
    entries: dict[str, tuple[str, ...]] = {
        event_class.TYPE.value: _field_names(event_class)
        for event_class in (
            TrackerSpeakerChangeEvent,
            TrackerNewSpeakerEvent,
            TrackerIdentityResolvedEvent,
            *ROOM_TOPIC_EVENTS,
        )
    }
    entries[SESSION_ENVELOPE_ENTRY] = SESSION_ENVELOPE_KEYS
    return entries
