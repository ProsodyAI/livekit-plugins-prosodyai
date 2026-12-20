import base64
import json
import secrets
import time
from abc import ABC, abstractmethod
from typing import Annotated, Any, ClassVar, Literal, Mapping, Protocol, Sequence, TypeVar, Union

from annotated_types import Ge, Gt
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel

from .tracks import StrEnum, Thought

NonNegativeInt = Annotated[int, Ge(0)]
PositiveInt = Annotated[int, Gt(0)]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
T_co = TypeVar("T_co", covariant=True)


class FlatComposite(BaseModel):
    """Composes sub-models while preserving a flat JSON wire schema and attribute access."""

    _FLAT_PARTS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def _part_index(cls) -> tuple[dict[str, str], dict[str, str], set[str]]:
        key_map: dict[str, str] = {}
        attr_map: dict[str, str] = {}
        direct: set[str] = set()
        for fname, finfo in cls.model_fields.items():
            if fname in cls._FLAT_PARTS:
                for sname, sinfo in finfo.annotation.model_fields.items():
                    attr_map[sname] = key_map[sname] = fname
                    if sinfo.alias:
                        key_map[sinfo.alias] = fname
            else:
                direct.update((fname, finfo.alias) if finfo.alias else (fname,))
        return key_map, attr_map, direct

    @model_validator(mode="before")
    @classmethod
    def _unpack_flat(cls, data: Any) -> Any:
        if not cls._FLAT_PARTS or not isinstance(data, Mapping):
            return data
        key_map, _, direct = cls._part_index()
        part_keys = {
            k: p
            for p in cls._FLAT_PARTS
            for k in ((p, cls.model_fields[p].alias) if cls.model_fields[p].alias else (p,))
        }
        out: dict[str, Any] = {}
        buckets: dict[str, dict[str, Any]] = {p: {} for p in cls._FLAT_PARTS}
        for k, v in data.items():
            if k in direct:
                out[k] = v
            elif k in part_keys and isinstance(
                v, (Mapping, cls.model_fields[part_keys[k]].annotation)
            ):
                out[part_keys[k]] = v
            elif k in key_map:
                buckets[key_map[k]][k] = v
            else:
                out[k] = v
        for part, bucket in buckets.items():
            if part in out and bucket:
                base = (
                    out[part].model_dump() if isinstance(out[part], BaseModel) else dict(out[part])
                )
                out[part] = {**base, **bucket}
            elif part not in out and (bucket or cls.model_fields[part].is_required()):
                out[part] = bucket
        return out

    @model_serializer(mode="wrap")
    def _serialize_flat(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        raw = handler(self)
        if not self._FLAT_PARTS or not isinstance(raw, dict):
            return raw
        part_names = set(self._FLAT_PARTS) | {
            a for p in self._FLAT_PARTS if (a := type(self).model_fields[p].alias)
        }
        flat: dict[str, Any] = {}
        for k, v in raw.items():
            flat.update(v) if (k in part_names and isinstance(v, dict)) else flat.__setitem__(k, v)
        return flat

    def __getattr__(self, name: str) -> Any:
        if (
            not name.startswith("_")
            and self._FLAT_PARTS
            and (part := type(self)._part_index()[1].get(name))
        ):
            return getattr(object.__getattribute__(self, part), name)
        return super().__getattr__(name)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: Any, handler: GetJsonSchemaHandler
    ) -> dict[str, Any]:
        schema = handler(core_schema)
        if not cls._FLAT_PARTS:
            return schema
        resolved = handler.resolve_ref_schema(schema)
        props = resolved.get("properties")
        if not isinstance(props, dict):
            return schema
        part_keys = {
            cls.model_fields[p].alias or p for p in cls._FLAT_PARTS if p in cls.model_fields
        } | set(cls._FLAT_PARTS)
        flat_props: dict[str, Any] = {}
        flat_req = [r for r in resolved.get("required", []) if r not in part_keys]
        for k, prop in props.items():
            if k in part_keys:
                sub = handler.resolve_ref_schema(prop)
                flat_props.update(sub.get("properties", {}))
                flat_req.extend(r for r in sub.get("required", []) if r not in flat_req)
            else:
                flat_props[k] = prop
        resolved["properties"] = flat_props
        if flat_req:
            resolved["required"] = flat_req
        else:
            resolved.pop("required", None)
        return schema


class _Wire(FlatComposite):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)

    def json_bytes(self) -> bytes:
        return self.model_dump_json(by_alias=True, exclude_none=True).encode()


class MessageDirection(StrEnum):
    CLIENT_TO_SLOT = "client_to_slot"
    SLOT_TO_CLIENT = "slot_to_client"
    BIDIRECTIONAL = "bidirectional"


class MessageCategory(StrEnum):
    COMMAND = "command"
    EVENT = "event"
    ERROR = "error"


class Refusal(StrEnum):
    FULL = "REFUSAL_FULL"
    SHARE = "REFUSAL_SHARE"
    TOKEN = "REFUSAL_TOKEN"


class LimitKind(StrEnum):
    RATE = "LIMIT_KIND_RATE"
    CAPACITY = "LIMIT_KIND_CAPACITY"
    BUDGET = "LIMIT_KIND_BUDGET"


class TenancyLevel(StrEnum):
    PLATFORM = "TENANCY_LEVEL_PLATFORM"
    ORGANIZATION = "TENANCY_LEVEL_ORGANIZATION"
    ACCOUNT = "TENANCY_LEVEL_ACCOUNT"


class ThoughtOutcome(StrEnum):
    DELIVERED = "delivered"
    CUT = "cut"
    HELD = "held"
    LOST = "lost"


class TurnTakingProfile(StrEnum):
    EAGER = "eager"
    BALANCED = "balanced"
    PATIENT = "patient"
    VERY_PATIENT = "very_patient"


class MultilingualMode(StrEnum):
    AUTO = "auto"
    REQUEST = "request"


class SpeechRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class DtmfDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class AudioFixtureState(StrEnum):
    PLAYING = "playing"
    PLAYED = "played"


class OverlapKind(StrEnum):
    BACKCHANNEL = "backchannel"
    INTERRUPTION = "interruption"
    FALSE_INTERRUPTION = "false_interruption"


class PronunciationEntry(_Wire):
    word: NonEmptyStr
    pronunciation: NonEmptyStr


class ReasonErrorCode(StrEnum):
    UNAVAILABLE = "unavailable"
    DUPLICATE = "duplicate"
    BUSY = "busy"
    CANCELLED = "cancelled"
    UNREACHABLE = "unreachable"
    BAD_JSON = "bad_json"
    NOT_FOUND = "not_found"
    UPSTREAM = "upstream"
    GATEWAY = "gateway"
    UNCONFIGURED = "unconfigured"
    ERROR = "error"

    @classmethod
    def from_http_status(cls, status: int) -> "ReasonErrorCode":
        if status == 404:
            return cls.NOT_FOUND
        if status == 429:
            return cls.BUSY
        if status == 503:
            return cls.UNAVAILABLE
        return cls.UPSTREAM

    @classmethod
    def coerce(cls, raw: Any) -> "ReasonErrorCode":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, str):
            raise ValueError(f"reason error code must be a string, got {type(raw).__name__}")
        cleaned = raw.strip().lower()
        if not cleaned:
            return cls.ERROR
        if cleaned.isdigit():
            return cls.from_http_status(int(cleaned))
        try:
            return cls(cleaned)
        except ValueError:
            return cls.ERROR


class AdmissionDecision(_Wire):
    admitted: bool
    limit: LimitKind | None = None
    limited_at: TenancyLevel | None = None
    retry_after_ms: NonNegativeInt | None = None


class CallSubject(_Wire):
    model_config = ConfigDict(extra="forbid")
    call: NonEmptyStr
    organization: NonEmptyStr
    account: NonEmptyStr
    agent: NonEmptyStr
    version: NonNegativeInt


class CallGrant(_Wire):
    model_config = ConfigDict(extra="forbid")
    bundle: str = ""
    fetch: str = ""
    weight: PositiveInt = 1
    seats: NonNegativeInt = 0
    expires: int
    directed: bool = False
    nonce: str = Field(default_factory=lambda: secrets.token_urlsafe(12))


class CallClaims(_Wire):
    model_config = ConfigDict(extra="forbid")
    _FLAT_PARTS: ClassVar[tuple[str, ...]] = ("subject", "grant")
    subject: CallSubject
    grant: CallGrant

    @property
    def tenant(self) -> str:
        return tenant_key(self.organization, self.account)


def tenant_key(organization: str, account: str) -> str:
    """Canonical slot tenant key: an account exists inside its organization."""
    return f"{organization}/{account}"


class SlotProtocolException(RuntimeError):
    """Typed domain exception materialized from a wire ``SlotError``."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


class SlotRefusedError(SlotProtocolException):
    def __init__(self, refusal: Refusal, decision: AdmissionDecision | None = None) -> None:
        super().__init__(refusal.value)
        self.refusal = refusal
        self.decision = decision


class ReasonFailed(SlotProtocolException):
    def __init__(self, code: ReasonErrorCode, message: str = "", *, request_id: str = "") -> None:
        super().__init__(code.value, message)
        self.reason_code = code
        self.request_id = request_id


# ---------------------------------------------------------------------------
# Polymorphic slot wire message hierarchy (Command / Event / Error)
# ---------------------------------------------------------------------------


class SlotMessage(_Wire, ABC):
    """Polymorphic base for every JSON control frame on the slot socket."""

    WIRE_TYPE: ClassVar[str]
    DIRECTION: ClassVar[MessageDirection]
    CATEGORY: ClassVar[MessageCategory]

    @property
    def wire_type(self) -> str:
        return type(self).WIRE_TYPE


class SlotCommand(SlotMessage, ABC):
    """Client -> slot control command."""

    DIRECTION: ClassVar[MessageDirection] = MessageDirection.CLIENT_TO_SLOT
    CATEGORY: ClassVar[MessageCategory] = MessageCategory.COMMAND


class LiveSlotCommand(SlotCommand, ABC):
    """Client -> slot command legal only after admission."""

    @abstractmethod
    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co: ...


class SlotEvent(SlotMessage, ABC):
    """Slot -> client control event."""

    DIRECTION: ClassVar[MessageDirection] = MessageDirection.SLOT_TO_CLIENT
    CATEGORY: ClassVar[MessageCategory] = MessageCategory.EVENT


class LiveSlotEvent(SlotEvent, ABC):
    """Slot -> client event emitted on a live admitted session."""

    @abstractmethod
    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co: ...


class SlotError(SlotEvent, ABC):
    """Slot -> client protocol error frame that converts cleanly to a typed exception."""

    CATEGORY: ClassVar[MessageCategory] = MessageCategory.ERROR

    @property
    @abstractmethod
    def error_code(self) -> str: ...

    @property
    @abstractmethod
    def error_message(self) -> str: ...

    @abstractmethod
    def to_exception(self) -> SlotProtocolException: ...


# ---------------------------------------------------------------------------
# Handshake messages (pre-admission typestate)
# ---------------------------------------------------------------------------


class SlotConfigure(SlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.configure"
    type: Literal["slot.configure"] = "slot.configure"
    token: NonEmptyStr
    role_prompt: str | None = None
    voice: str | None = None
    voice_fetch: str | None = None
    turn_taking: TurnTakingProfile | None = None
    min_words_to_interrupt: NonNegativeInt | None = None
    speech_presence_threshold: float | None = None
    audio_speed: float | None = None
    default_language: str | None = None
    additional_languages: tuple[str, ...] = ()
    multilingual_mode: MultilingualMode | None = None
    push_to_talk: bool | None = None
    boosted_keywords: tuple[str, ...] = ()
    pronunciation_dictionary: tuple[PronunciationEntry, ...] = ()
    detect_voicemail_tone: bool | None = None
    enable_backchannel: bool | None = None
    backchannel_aggressiveness: float | None = None
    external_id: str | None = None


class SlotAdmitted(SlotEvent):
    WIRE_TYPE: ClassVar[str] = "slot.admitted"
    type: Literal["slot.admitted"] = "slot.admitted"
    session: NonEmptyStr
    bundle: str = ""
    degraded: bool = False
    transcribing: bool = False
    know: bool | None = None
    directed: bool | None = None
    clock_interval_us: PositiveInt | None = None
    next_tick_in_us: NonNegativeInt | None = None
    replica_slots: PositiveInt | None = None
    memory_checkpoint: str | None = None


class SlotRefused(SlotError):
    WIRE_TYPE: ClassVar[str] = "slot.refused"
    type: Literal["slot.refused"] = "slot.refused"
    refusal: Refusal
    decision: AdmissionDecision | None = None

    @property
    def error_code(self) -> str:
        return self.refusal.value

    @property
    def error_message(self) -> str:
        if self.decision and self.decision.limit is not None:
            return f"{self.refusal.value} ({self.decision.limit.value})"
        return self.refusal.value

    def to_exception(self) -> SlotRefusedError:
        return SlotRefusedError(self.refusal, self.decision)


# ---------------------------------------------------------------------------
# Live session lifecycle messages
# ---------------------------------------------------------------------------


class SlotEnd(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.end"
    type: Literal["slot.end"] = "slot.end"

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_end(self)


class SlotMute(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.mute"
    type: Literal["slot.mute"] = "slot.mute"
    muted: bool

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_mute(self)


class SlotReset(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.reset"
    type: Literal["slot.reset"] = "slot.reset"
    role_prompt: str | None = None
    voice: str | None = None
    voice_fetch: str | None = None
    turn_taking: TurnTakingProfile | None = None
    audio_speed: float | None = None
    enable_backchannel: bool | None = None
    backchannel_aggressiveness: float | None = None

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_reset(self)


class SlotPromptUpdate(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.prompt_update"
    type: Literal["slot.prompt_update"] = "slot.prompt_update"
    role_prompt: NonEmptyStr

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_prompt_update(self)


class SlotExternalId(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.external_id"
    type: Literal["slot.external_id"] = "slot.external_id"
    external_id: NonEmptyStr

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_external_id(self)


class SlotDtmfCommand(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.dtmf.send"
    type: Literal["slot.dtmf.send"] = "slot.dtmf.send"
    digits: NonEmptyStr

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_dtmf_send(self)


class SlotAudioFixture(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.audio_fixture"
    type: Literal["slot.audio_fixture"] = "slot.audio_fixture"
    id: NonEmptyStr
    fetch: NonEmptyStr | None = None
    pcm_base64: str | None = None
    sample_rate: PositiveInt = 24000
    interruptible: bool = True

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_audio_fixture(self)


class SlotChooseNoResponse(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "slot.no_response"
    type: Literal["slot.no_response"] = "slot.no_response"
    reason: str = ""

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_no_response(self)


class SlotSpeakerContext(LiveSlotCommand):
    """Verified caller lineage switch and optional speaker-relative acoustic baseline seed."""

    WIRE_TYPE: ClassVar[str] = "slot.speaker_context"
    type: Literal["slot.speaker_context"] = "slot.speaker_context"
    person_id: NonEmptyStr
    speaker_id: str | None = None
    resumed: bool = False
    trunk_baseline: tuple[float, ...] = ()
    trunk_state: tuple[float, ...] = ()
    prosody_embedding: tuple[float, ...] = ()
    valence: float | None = None
    arousal: float | None = None
    dominance: float | None = None

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_speaker_context(self)


class SlotCallerVoice(LiveSlotCommand):
    """Which caller voice was heard over a span of the slot's own caller-audio clock."""

    WIRE_TYPE: ClassVar[str] = "slot.caller_voice"
    type: Literal["slot.caller_voice"] = "slot.caller_voice"
    speaker_id: NonEmptyStr
    start_ms: NonNegativeInt
    end_ms: NonNegativeInt

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_caller_voice(self)


class SlotPersonMemory(LiveSlotCommand):
    """Where one verified caller's long-term neural memory is loaded from and saved to."""

    WIRE_TYPE: ClassVar[str] = "slot.person_memory"
    type: Literal["slot.person_memory"] = "slot.person_memory"
    speaker_id: NonEmptyStr
    person_id: NonEmptyStr
    fetch: NonEmptyStr
    store: NonEmptyStr

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_person_memory(self)


class SlotVoiceTarget(LiveSlotCommand):
    """Mid-call update of the slot's output voice or prosody target condition."""

    WIRE_TYPE: ClassVar[str] = "slot.voice_target"
    type: Literal["slot.voice_target"] = "slot.voice_target"
    voice: str | None = None
    voice_fetch: str | None = None
    prosody_condition: tuple[float, ...] = ()
    clear: bool = False

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_slot_voice_target(self)


class SessionEvent(LiveSlotEvent, ABC):
    """Live session health, bundle seating, and final usage events."""


class SlotBundle(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.bundle"
    type: Literal["slot.bundle"] = "slot.bundle"
    bundle: str = ""
    degraded: bool = False

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_bundle(self)


class SlotDropped(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.dropped"
    type: Literal["slot.dropped"] = "slot.dropped"
    at_heard: NonNegativeInt
    count: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_dropped(self)


class SlotDegraded(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.degraded"
    type: Literal["slot.degraded"] = "slot.degraded"
    transcribing: bool
    directives: bool
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_degraded(self)


class SlotUsage(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.usage"
    type: Literal["slot.usage"] = "slot.usage"
    frames: NonNegativeInt
    session_ms: NonNegativeInt
    active_ms: NonNegativeInt | None = None
    paused_ms: NonNegativeInt | None = None
    context_usage_ratio: float | None = None
    pass_ms: float | None = None
    final: bool = True

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_usage(self)


class SlotSpeechActivity(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "speech.activity"
    type: Literal["speech.activity"] = "speech.activity"
    role: SpeechRole
    active: bool
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_speech_activity(self)


class ResponseInterrupted(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "response.interrupted"
    type: Literal["response.interrupted"] = "response.interrupted"
    id: str = ""
    spoken_text: str = ""
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_response_interrupted(self)


class InputCancelled(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "input.cancelled"
    type: Literal["input.cancelled"] = "input.cancelled"
    frame: NonNegativeInt
    false_interruption: bool = True

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_input_cancelled(self)


class AssistantChoseNotToRespond(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "assistant.no_response"
    type: Literal["assistant.no_response"] = "assistant.no_response"
    reason: str = ""
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_assistant_no_response(self)


class SlotMuteAck(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.mute.ack"
    type: Literal["slot.mute.ack"] = "slot.mute.ack"
    muted: bool
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_mute_ack(self)


class SlotDtmfEvent(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.dtmf"
    type: Literal["slot.dtmf"] = "slot.dtmf"
    direction: DtmfDirection
    digits: NonEmptyStr
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_dtmf(self)


class VoicemailToneDetected(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "voicemail.tone"
    type: Literal["voicemail.tone"] = "voicemail.tone"
    frequency_hz: float
    duration_ms: NonNegativeInt
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_voicemail_tone(self)


class SlotAudioFixtureEvent(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "audio.fixture"
    type: Literal["audio.fixture"] = "audio.fixture"
    id: NonEmptyStr
    state: AudioFixtureState
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_audio_fixture_event(self)


class ToolCallProcessed(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "tool.processed"
    type: Literal["tool.processed"] = "tool.processed"
    call: NonEmptyStr
    tool: NonEmptyStr
    duration_ms: NonNegativeInt = 0
    timed_out: bool = False
    error: str | None = None
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_tool_call_processed(self)


class ToolCallInterrupted(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "tool.interrupted"
    type: Literal["tool.interrupted"] = "tool.interrupted"
    call: NonEmptyStr
    tool: NonEmptyStr
    frame: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_tool_call_interrupted(self)


class SlotWarning(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.warning"
    type: Literal["slot.warning"] = "slot.warning"
    code: NonEmptyStr
    message: str = ""
    frame: NonNegativeInt = 0

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_warning(self)


class SlotProsodyState(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.prosody"
    type: Literal["slot.prosody"] = "slot.prosody"
    frame: NonNegativeInt
    voiced: bool
    tempo_norm: float
    terminal_glide: float
    valence: float
    arousal: float
    dominance: float
    state_delta_active: bool
    # Open-span Mamba-3 acoustic_state (all 10 heads; unbounded between committed turn/barge-in events)
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    f0_median_hz: float | None = None
    f0_range_semitones: float | None = None
    f0_slope_semitones_per_second: float | None = None
    spectral_tilt_db_per_octave: float | None = None
    voiced_ratio: float | None = None
    pause_ratio: float | None = None
    clipping_ratio: float | None = None
    voice_onset_rate_hz: float | None = None
    # Causal Mamba-3 frame-by-frame acoustic_frame + rolling variability (all 6 regression/std channels)
    frame_rms_dbfs: float | None = None
    frame_f0_hz: float | None = None
    frame_spectral_tilt_db_per_octave: float | None = None
    frame_rms_std_db: float | None = None
    frame_f0_std_oct: float | None = None
    frame_spectral_tilt_std: float | None = None
    # Speaker-relative h_t - h_0 acoustic_change (all 9 delta heads)
    rms_db_change: float | None = None
    peak_db_change: float | None = None
    f0_median_semitone_change: float | None = None
    f0_range_semitone_change: float | None = None
    f0_slope_semitones_per_second_change: float | None = None
    spectral_tilt_db_per_octave_change: float | None = None
    voiced_ratio_change: float | None = None
    pause_ratio_change: float | None = None
    voice_onset_rate_hz_change: float | None = None
    # ProsodyGrid (all 7 channels: tempo + prominence + terminal glide)
    tempo_sps: float | None = None
    tempo_std: float | None = None
    prominence_rate: float | None = None
    prominence_peak: float | None = None
    terminal_glide_mean: float | None = None
    terminal_glide_std: float | None = None
    # Continuation head (all 6 next-frame acoustic prediction channels)
    continuation_rms_dbfs: float | None = None
    continuation_f0_hz: float | None = None
    continuation_spectral_tilt_db_per_octave: float | None = None
    continuation_rms_std_db: float | None = None
    continuation_f0_std_oct: float | None = None
    continuation_spectral_tilt_std: float | None = None
    # Committed conversation event flags & open-span duration
    turn_boundary_active: bool = False
    barge_in_active: bool = False
    window_ms: NonNegativeInt | None = None

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_prosody(self)


class SlotStateGraph(SessionEvent):
    """Semantic HAMT / Merkle-StateGraph transition & tool-readiness readout."""

    WIRE_TYPE: ClassVar[str] = "slot.state_graph"
    type: Literal["slot.state_graph"] = "slot.state_graph"
    state_root: str = ""
    parent_root: str = ""
    bundle: str = ""
    seq: NonNegativeInt = 0
    delta_sem: float = 0.0
    added_datoms: NonNegativeInt = 0
    removed_datoms: NonNegativeInt = 0
    changed_datoms: NonNegativeInt = 0
    executable_tools: tuple[str, ...] = ()
    unready_tools: tuple[str, ...] = ()
    tool_bindings: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    reasoner_prefix_ready: bool = False
    frame: NonNegativeInt = 0

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_state_graph(self)


class SlotFirstAudio(SessionEvent):
    """Time-to-first-audio (TTFA) measurement for session open or turn/thought/reasoner trigger."""

    WIRE_TYPE: ClassVar[str] = "slot.first_audio"
    type: Literal["slot.first_audio"] = "slot.first_audio"
    frame: NonNegativeInt = 0
    audio_frame: NonNegativeInt = 0
    ttfa_ms: NonNegativeInt = 0
    trigger: str = ""
    thought_id: str | None = None
    reason_id: str | None = None
    bundle: str = ""
    state_root: str = ""
    session_first: bool = False

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_slot_first_audio(self)


class BackchannelEmitted(SessionEvent):
    WIRE_TYPE: ClassVar[str] = "slot.backchannel"
    type: Literal["slot.backchannel"] = "slot.backchannel"
    frame: NonNegativeInt
    token: str = ""
    overlap_kind: OverlapKind = OverlapKind.BACKCHANNEL

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_backchannel_emitted(self)


# ---------------------------------------------------------------------------
# Speech & thought messages
# ---------------------------------------------------------------------------


class SayCancel(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "say.cancel"
    type: Literal["say.cancel"] = "say.cancel"
    id: NonEmptyStr

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_say_cancel(self)


class SpeechEvent(LiveSlotEvent, ABC):
    """Live agent speech & guided-thought delivery events."""

    frame: NonNegativeInt


class AgentText(SpeechEvent):
    WIRE_TYPE: ClassVar[str] = "agent.text"
    type: Literal["agent.text"] = "agent.text"
    piece: str
    audio: NonNegativeInt

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_agent_text(self)


class ThoughtDone(SpeechEvent):
    WIRE_TYPE: ClassVar[str] = "thought.done"
    type: Literal["thought.done"] = "thought.done"
    id: NonEmptyStr
    spoken: NonNegativeInt
    total: NonNegativeInt
    outcome: ThoughtOutcome
    state_root: str | None = None
    ttfa_ms: NonNegativeInt | None = None

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_thought_done(self)


# ---------------------------------------------------------------------------
# Directive events
# ---------------------------------------------------------------------------


class DirectiveEvent(LiveSlotEvent, ABC):
    """Directive classifier readings emitted after each classified final."""

    frame: NonNegativeInt


class Firing(DirectiveEvent):
    WIRE_TYPE: ClassVar[str] = "directive.firing"
    type: Literal["directive.firing"] = "directive.firing"
    directive: str
    version: NonNegativeInt
    label: str
    score: float

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_firing(self)


class DirectiveRead(DirectiveEvent):
    WIRE_TYPE: ClassVar[str] = "directive.read"
    type: Literal["directive.read"] = "directive.read"
    labels: tuple[str, ...] = ()

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_directive_read(self)


# ---------------------------------------------------------------------------
# Tool gating & execution messages
# ---------------------------------------------------------------------------


class ToolCall(LiveSlotCommand):
    WIRE_TYPE: ClassVar[str] = "tool.call"
    DIRECTION: ClassVar[MessageDirection] = MessageDirection.BIDIRECTIONAL
    type: Literal["tool.call"] = "tool.call"
    call: NonEmptyStr
    tool: NonEmptyStr
    arguments: dict[str, Any] = Field(default_factory=dict)

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_tool_call(self)

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_tool_call(self)


class ToolGate(LiveSlotEvent):
    WIRE_TYPE: ClassVar[str] = "tool.gate"
    type: Literal["tool.gate"] = "tool.gate"
    call: NonEmptyStr
    allow: bool
    directive: str = ""

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_tool_gate(self)


# ---------------------------------------------------------------------------
# Reasoning stream protocol (Command / Stream Event / Stream Error)
# ---------------------------------------------------------------------------


class ReasonCommand(LiveSlotCommand, ABC):
    """Client -> slot command scoped to one reasoning request id."""

    id: NonEmptyStr


class ReasonRequest(ReasonCommand):
    WIRE_TYPE: ClassVar[str] = "reason.request"
    type: Literal["reason.request"] = "reason.request"
    body: dict[str, Any]

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_reason_request(self)


class ReasonCancel(ReasonCommand):
    WIRE_TYPE: ClassVar[str] = "reason.cancel"
    type: Literal["reason.cancel"] = "reason.cancel"

    def dispatch_command(self, handler: "LiveCommandHandler[T_co]") -> T_co:
        return handler.on_reason_cancel(self)


class ReasonEvent(LiveSlotEvent, ABC):
    """Slot -> client stream event scoped to one reasoning request id."""

    id: NonEmptyStr

    @property
    def is_terminal(self) -> bool:
        return False


class ReasonStarted(ReasonEvent):
    """Emitted immediately when a reasoning request hits the reasoning model."""

    WIRE_TYPE: ClassVar[str] = "reason.started"
    type: Literal["reason.started"] = "reason.started"
    model: str = ""
    backend: str = ""
    grammar_constrained: bool = False
    grammar_backend: str = ""
    state_root: str = ""
    bundle: str = ""
    hamt_seq: NonNegativeInt = 0
    ready_tools: tuple[str, ...] = ()
    unready_tools: tuple[str, ...] = ()
    frame: NonNegativeInt = 0

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_reason_started(self)


class ReasonDelta(ReasonEvent):
    WIRE_TYPE: ClassVar[str] = "reason.delta"
    type: Literal["reason.delta"] = "reason.delta"
    content: str

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_reason_delta(self)


class ReasonDone(ReasonEvent):
    WIRE_TYPE: ClassVar[str] = "reason.done"
    type: Literal["reason.done"] = "reason.done"
    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    cached_tokens: NonNegativeInt = 0
    finish: str = ""
    model: str = ""
    backend: str = ""
    grammar_constrained: bool = False
    grammar_backend: str = ""
    ttft_ms: NonNegativeInt | None = None
    duration_ms: NonNegativeInt | None = None
    state_root: str = ""
    bundle: str = ""

    @property
    def is_terminal(self) -> bool:
        return True

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_reason_done(self)


class ReasonError(SlotError):
    """Slot -> client terminal error on one reasoning stream."""

    WIRE_TYPE: ClassVar[str] = "reason.error"
    type: Literal["reason.error"] = "reason.error"
    id: NonEmptyStr
    code: Annotated[ReasonErrorCode, BeforeValidator(ReasonErrorCode.coerce)]
    message: str = ""

    @property
    def is_terminal(self) -> bool:
        return True

    @property
    def error_code(self) -> str:
        return self.code.value

    @property
    def error_message(self) -> str:
        return self.message

    def to_exception(self) -> ReasonFailed:
        return ReasonFailed(self.code, self.message, request_id=self.id)

    def dispatch_event(self, handler: "LiveServerEventHandler[T_co]") -> T_co:
        return handler.on_reason_error(self)

    @classmethod
    def from_exception(
        cls, request_id: str, exc: ReasonFailed, *, max_chars: int = 500
    ) -> "ReasonError":
        return cls(id=request_id, code=exc.reason_code, message=exc.message[:max_chars])


# ---------------------------------------------------------------------------
# Polymorphic dispatch protocols
# ---------------------------------------------------------------------------


class LiveCommandHandler(Protocol[T_co]):
    def on_slot_end(self, command: SlotEnd) -> T_co: ...
    def on_slot_mute(self, command: SlotMute) -> T_co: ...
    def on_slot_reset(self, command: SlotReset) -> T_co: ...
    def on_slot_prompt_update(self, command: SlotPromptUpdate) -> T_co: ...
    def on_slot_external_id(self, command: SlotExternalId) -> T_co: ...
    def on_slot_dtmf_send(self, command: SlotDtmfCommand) -> T_co: ...
    def on_slot_audio_fixture(self, command: SlotAudioFixture) -> T_co: ...
    def on_slot_no_response(self, command: SlotChooseNoResponse) -> T_co: ...
    def on_slot_speaker_context(self, command: SlotSpeakerContext) -> T_co: ...
    def on_slot_caller_voice(self, command: SlotCallerVoice) -> T_co: ...
    def on_slot_person_memory(self, command: SlotPersonMemory) -> T_co: ...
    def on_slot_voice_target(self, command: SlotVoiceTarget) -> T_co: ...
    def on_say_cancel(self, command: SayCancel) -> T_co: ...
    def on_tool_call(self, command: ToolCall) -> T_co: ...
    def on_reason_request(self, command: ReasonRequest) -> T_co: ...
    def on_reason_cancel(self, command: ReasonCancel) -> T_co: ...


class LiveServerEventHandler(Protocol[T_co]):
    def on_slot_bundle(self, event: SlotBundle) -> T_co: ...
    def on_slot_dropped(self, event: SlotDropped) -> T_co: ...
    def on_slot_degraded(self, event: SlotDegraded) -> T_co: ...
    def on_slot_usage(self, event: SlotUsage) -> T_co: ...
    def on_speech_activity(self, event: SlotSpeechActivity) -> T_co: ...
    def on_response_interrupted(self, event: ResponseInterrupted) -> T_co: ...
    def on_input_cancelled(self, event: InputCancelled) -> T_co: ...
    def on_assistant_no_response(self, event: AssistantChoseNotToRespond) -> T_co: ...
    def on_slot_mute_ack(self, event: SlotMuteAck) -> T_co: ...
    def on_slot_dtmf(self, event: SlotDtmfEvent) -> T_co: ...
    def on_voicemail_tone(self, event: VoicemailToneDetected) -> T_co: ...
    def on_audio_fixture_event(self, event: SlotAudioFixtureEvent) -> T_co: ...
    def on_tool_call_processed(self, event: ToolCallProcessed) -> T_co: ...
    def on_tool_call_interrupted(self, event: ToolCallInterrupted) -> T_co: ...
    def on_slot_warning(self, event: SlotWarning) -> T_co: ...
    def on_slot_prosody(self, event: SlotProsodyState) -> T_co: ...
    def on_slot_state_graph(self, event: SlotStateGraph) -> T_co: ...
    def on_slot_first_audio(self, event: SlotFirstAudio) -> T_co: ...
    def on_backchannel_emitted(self, event: BackchannelEmitted) -> T_co: ...
    def on_agent_text(self, event: AgentText) -> T_co: ...
    def on_thought_done(self, event: ThoughtDone) -> T_co: ...
    def on_directive_read(self, event: DirectiveRead) -> T_co: ...
    def on_firing(self, event: Firing) -> T_co: ...
    def on_tool_call(self, event: ToolCall) -> T_co: ...
    def on_tool_gate(self, event: ToolGate) -> T_co: ...
    def on_reason_started(self, event: ReasonStarted) -> T_co: ...
    def on_reason_delta(self, event: ReasonDelta) -> T_co: ...
    def on_reason_done(self, event: ReasonDone) -> T_co: ...
    def on_reason_error(self, error: ReasonError) -> T_co: ...


# ---------------------------------------------------------------------------
# Caller transcript frames
# ---------------------------------------------------------------------------

CALLER = "caller"


class TranscriptDelta(_Wire):
    text: str
    start_ms: NonNegativeInt
    end_ms: NonNegativeInt
    final: bool = True
    frame: NonNegativeInt | None = None
    ipa: str | None = None


class Transcript(_Wire):
    speaker_id: str
    deltas: tuple[TranscriptDelta, ...]

    def json_bytes(self) -> bytes:
        return self.model_dump_json(exclude_none=True).encode()


# ---------------------------------------------------------------------------
# Phase- and direction-scoped Pydantic v2 discriminated unions & parsers
# ---------------------------------------------------------------------------

HandshakeCommand = SlotConfigure
AdmissionAnswer = Annotated[Union[SlotAdmitted, SlotRefused], Field(discriminator="type")]
LiveClientSlotCommand = Annotated[
    Union[
        SlotEnd,
        SlotMute,
        SlotReset,
        SlotPromptUpdate,
        SlotExternalId,
        SlotDtmfCommand,
        SlotAudioFixture,
        SlotChooseNoResponse,
        SlotSpeakerContext,
        SlotCallerVoice,
        SlotPersonMemory,
        SlotVoiceTarget,
        SayCancel,
        ToolCall,
        ReasonRequest,
        ReasonCancel,
    ],
    Field(discriminator="type"),
]
ClientSlotCommand = Annotated[
    Union[
        SlotConfigure,
        SlotEnd,
        SlotMute,
        SlotReset,
        SlotPromptUpdate,
        SlotExternalId,
        SlotDtmfCommand,
        SlotAudioFixture,
        SlotChooseNoResponse,
        SlotSpeakerContext,
        SlotCallerVoice,
        SlotPersonMemory,
        SlotVoiceTarget,
        SayCancel,
        ToolCall,
        ReasonRequest,
        ReasonCancel,
    ],
    Field(discriminator="type"),
]
ReasonStreamEvent = Annotated[
    Union[ReasonStarted, ReasonDelta, ReasonDone, ReasonError],
    Field(discriminator="type"),
]
LiveServerSlotEvent = Annotated[
    Union[
        SlotBundle,
        SlotDropped,
        SlotDegraded,
        SlotUsage,
        SlotSpeechActivity,
        ResponseInterrupted,
        InputCancelled,
        AssistantChoseNotToRespond,
        SlotMuteAck,
        SlotDtmfEvent,
        VoicemailToneDetected,
        SlotAudioFixtureEvent,
        ToolCallProcessed,
        ToolCallInterrupted,
        SlotWarning,
        SlotProsodyState,
        SlotStateGraph,
        SlotFirstAudio,
        BackchannelEmitted,
        AgentText,
        ThoughtDone,
        DirectiveRead,
        Firing,
        ToolCall,
        ToolGate,
        ReasonStarted,
        ReasonDelta,
        ReasonDone,
        ReasonError,
    ],
    Field(discriminator="type"),
]
ServerSlotEvent = Annotated[
    Union[
        SlotAdmitted,
        SlotRefused,
        SlotBundle,
        SlotDropped,
        SlotDegraded,
        SlotUsage,
        SlotSpeechActivity,
        ResponseInterrupted,
        InputCancelled,
        AssistantChoseNotToRespond,
        SlotMuteAck,
        SlotDtmfEvent,
        VoicemailToneDetected,
        SlotAudioFixtureEvent,
        ToolCallProcessed,
        ToolCallInterrupted,
        SlotWarning,
        SlotProsodyState,
        SlotStateGraph,
        SlotFirstAudio,
        BackchannelEmitted,
        AgentText,
        ThoughtDone,
        DirectiveRead,
        Firing,
        ToolCall,
        ToolGate,
        ReasonStarted,
        ReasonDelta,
        ReasonDone,
        ReasonError,
    ],
    Field(discriminator="type"),
]
SlotControl = Annotated[
    Union[
        SlotConfigure,
        SlotAdmitted,
        SlotRefused,
        ToolCall,
        ToolGate,
        Firing,
        SlotUsage,
        SlotBundle,
        SlotDropped,
        SlotDegraded,
        SlotSpeechActivity,
        ResponseInterrupted,
        InputCancelled,
        AssistantChoseNotToRespond,
        SlotMute,
        SlotMuteAck,
        SlotReset,
        SlotPromptUpdate,
        SlotExternalId,
        SlotDtmfCommand,
        SlotDtmfEvent,
        VoicemailToneDetected,
        SlotAudioFixture,
        SlotAudioFixtureEvent,
        SlotChooseNoResponse,
        SlotSpeakerContext,
        SlotCallerVoice,
        SlotPersonMemory,
        SlotVoiceTarget,
        ToolCallProcessed,
        ToolCallInterrupted,
        SlotWarning,
        SlotProsodyState,
        SlotStateGraph,
        SlotFirstAudio,
        BackchannelEmitted,
        AgentText,
        ThoughtDone,
        SayCancel,
        DirectiveRead,
        SlotEnd,
        ReasonRequest,
        ReasonStarted,
        ReasonDelta,
        ReasonDone,
        ReasonError,
        ReasonCancel,
    ],
    Field(discriminator="type"),
]

_HANDSHAKE_COMMAND: TypeAdapter[SlotConfigure] = TypeAdapter(SlotConfigure)
_ADMISSION_ANSWER: TypeAdapter[AdmissionAnswer] = TypeAdapter(AdmissionAnswer)
_LIVE_CLIENT_COMMAND: TypeAdapter[LiveClientSlotCommand] = TypeAdapter(LiveClientSlotCommand)
_REASON_STREAM_EVENT: TypeAdapter[ReasonStreamEvent] = TypeAdapter(ReasonStreamEvent)
_LIVE_SERVER_EVENT: TypeAdapter[LiveServerSlotEvent] = TypeAdapter(LiveServerSlotEvent)
_SERVER_SLOT_EVENT: TypeAdapter[ServerSlotEvent] = TypeAdapter(ServerSlotEvent)
_SLOT_CONTROL: TypeAdapter[SlotControl] = TypeAdapter(SlotControl)


def parse_handshake_command(body: bytes) -> SlotConfigure | None:
    try:
        return _HANDSHAKE_COMMAND.validate_json(body)
    except ValidationError:
        return None


def parse_admission_answer(body: bytes) -> SlotAdmitted | SlotRefused | None:
    try:
        return _ADMISSION_ANSWER.validate_json(body)
    except ValidationError:
        return None


def parse_client_slot_command(body: bytes) -> LiveClientSlotCommand | None:
    try:
        return _LIVE_CLIENT_COMMAND.validate_json(body)
    except ValidationError:
        return None


def parse_reason_stream_event(body: bytes) -> ReasonStreamEvent | None:
    try:
        return _REASON_STREAM_EVENT.validate_json(body)
    except ValidationError:
        return None


def parse_live_server_event(body: bytes) -> LiveServerSlotEvent | None:
    try:
        return _LIVE_SERVER_EVENT.validate_json(body)
    except ValidationError:
        return None


def parse_server_slot_event(body: bytes) -> ServerSlotEvent | None:
    try:
        return _SERVER_SLOT_EVENT.validate_json(body)
    except ValidationError:
        return None


def parse_slot_control(body: bytes) -> SlotControl | None:
    try:
        return _SLOT_CONTROL.validate_json(body)
    except ValidationError:
        return None


# ---------------------------------------------------------------------------
# Signed call tokens
# ---------------------------------------------------------------------------


class TokenRejected(ValueError):
    pass


class TokenReplayed(TokenRejected):
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_call(claims: CallClaims, private_key: bytes) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    body = claims.json_bytes()
    signature = Ed25519PrivateKey.from_private_bytes(private_key).sign(body)
    return f"{_b64(body)}.{_b64(signature)}"


def verify_call(token: str, public_key: bytes, now: float | None = None) -> CallClaims:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        encoded_body, encoded_signature = token.split(".")
        body, signature = _unb64(encoded_body), _unb64(encoded_signature)
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, body)
        claims = CallClaims.model_validate(json.loads(body))
    except (ValueError, InvalidSignature, ValidationError) as exc:
        raise TokenRejected(type(exc).__name__) from exc
    if claims.expires <= (time.time() if now is None else now):
        raise TokenRejected("expired")
    return claims


class CallTokenLedger:
    """Admits each signed call token once inside its lifetime."""

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}

    def admit(self, token: str, claims: CallClaims, now: float | None = None) -> None:
        moment = time.time() if now is None else now
        for sig in [k for k, exp in self._seen.items() if exp <= moment]:
            del self._seen[sig]
        signature = token.rsplit(".", 1)[-1]
        if signature in self._seen:
            raise TokenReplayed("token already admitted a call")
        self._seen[signature] = claims.expires


DirectiveAction = Union[Thought, ToolGate, Firing, DirectiveRead]


class DirectiveRuntime(Protocol):
    def seat(self, row: int, account: str, bundle: str | None) -> None: ...
    def unseat(self, row: int) -> None: ...
    def caller_words(self, row: int, text: str, final: bool, frame: int) -> None: ...
    def agent_text(self, row: int, piece: str) -> None: ...
    def tool_call(self, row: int, call: ToolCall) -> ToolGate: ...
    def masked(self, row: int) -> Sequence[int]: ...
    def take(self, row: int) -> Sequence[DirectiveAction]: ...
    def alive(self) -> bool: ...
