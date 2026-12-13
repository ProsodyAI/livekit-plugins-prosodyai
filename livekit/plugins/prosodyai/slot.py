from __future__ import annotations

import base64
import json
import secrets
import time
from typing import Annotated, Any, ClassVar, Literal, Mapping, Protocol, Sequence, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    model_serializer,
    model_validator,
)
from pydantic.alias_generators import to_camel

from .tracks import StrEnum, Thought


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


class SlotControlType(StrEnum):
    CONFIGURE = "slot.configure"
    ADMITTED = "slot.admitted"
    REFUSED = "slot.refused"
    TOOL_CALL = "tool.call"
    TOOL_GATE = "tool.gate"
    FIRING = "directive.firing"
    USAGE = "slot.usage"
    BUNDLE = "slot.bundle"
    DROPPED = "slot.dropped"
    DEGRADED = "slot.degraded"
    AGENT_TEXT = "agent.text"
    THOUGHT_DONE = "thought.done"
    SAY_CANCEL = "say.cancel"
    READ = "directive.read"
    END = "slot.end"
    REASON = "reason.request"
    REASON_DELTA = "reason.delta"
    REASON_DONE = "reason.done"
    REASON_ERROR = "reason.error"
    REASON_CANCEL = "reason.cancel"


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


class AdmissionDecision(_Wire):
    admitted: bool
    limit: LimitKind | None = None
    limited_at: TenancyLevel | None = None
    retry_after_ms: int | None = None


class CallSubject(_Wire):
    model_config = ConfigDict(extra="forbid")
    call: str
    organization: str
    account: str
    agent: str
    version: int


class CallGrant(_Wire):
    model_config = ConfigDict(extra="forbid")
    bundle: str = ""
    fetch: str = ""
    weight: int = 1
    seats: int = 0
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


class SlotConfigure(_Wire):
    type: Literal[SlotControlType.CONFIGURE] = SlotControlType.CONFIGURE
    token: str
    role_prompt: str | None = None
    voice: str | None = None
    voice_fetch: str | None = None


class SlotAdmitted(_Wire):
    type: Literal[SlotControlType.ADMITTED] = SlotControlType.ADMITTED
    session: str
    bundle: str = ""
    degraded: bool = False
    transcribing: bool = False
    know: bool | None = None
    directed: bool | None = None
    clock_interval_us: int | None = None
    next_tick_in_us: int | None = None
    replica_slots: int | None = None


class SlotBundle(_Wire):
    type: Literal[SlotControlType.BUNDLE] = SlotControlType.BUNDLE
    bundle: str
    degraded: bool = False


class SlotDropped(_Wire):
    type: Literal[SlotControlType.DROPPED] = SlotControlType.DROPPED
    at_heard: int
    count: int


class SlotDegraded(_Wire):
    type: Literal[SlotControlType.DEGRADED] = SlotControlType.DEGRADED
    transcribing: bool
    directives: bool
    frame: int


class AgentText(_Wire):
    type: Literal[SlotControlType.AGENT_TEXT] = SlotControlType.AGENT_TEXT
    piece: str
    frame: int
    audio: int


class ThoughtOutcome(StrEnum):
    DELIVERED = "delivered"
    CUT = "cut"
    HELD = "held"
    LOST = "lost"


class ThoughtDone(_Wire):
    type: Literal[SlotControlType.THOUGHT_DONE] = SlotControlType.THOUGHT_DONE
    id: str
    frame: int
    spoken: int
    total: int
    outcome: ThoughtOutcome


class SayCancel(_Wire):
    type: Literal[SlotControlType.SAY_CANCEL] = SlotControlType.SAY_CANCEL
    id: str


class DirectiveRead(_Wire):
    type: Literal[SlotControlType.READ] = SlotControlType.READ
    frame: int
    labels: tuple[str, ...] = ()


class SlotEnd(_Wire):
    type: Literal[SlotControlType.END] = SlotControlType.END


class SlotRefused(_Wire):
    type: Literal[SlotControlType.REFUSED] = SlotControlType.REFUSED
    refusal: Refusal
    decision: AdmissionDecision | None = None


class ToolCall(_Wire):
    type: Literal[SlotControlType.TOOL_CALL] = SlotControlType.TOOL_CALL
    call: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolGate(_Wire):
    type: Literal[SlotControlType.TOOL_GATE] = SlotControlType.TOOL_GATE
    call: str
    allow: bool
    directive: str = ""


class Firing(_Wire):
    type: Literal[SlotControlType.FIRING] = SlotControlType.FIRING
    directive: str
    version: int
    label: str
    score: float
    frame: int


class ReasonRequest(_Wire):
    type: Literal[SlotControlType.REASON] = SlotControlType.REASON
    id: str
    body: dict[str, Any]


class ReasonDelta(_Wire):
    type: Literal[SlotControlType.REASON_DELTA] = SlotControlType.REASON_DELTA
    id: str
    content: str


class ReasonDone(_Wire):
    type: Literal[SlotControlType.REASON_DONE] = SlotControlType.REASON_DONE
    id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    finish: str = ""


class ReasonErrorCode(StrEnum):
    UNAVAILABLE = "unavailable"
    DUPLICATE = "duplicate"
    BUSY = "busy"
    CANCELLED = "cancelled"
    UNREACHABLE = "unreachable"


class ReasonError(_Wire):
    type: Literal[SlotControlType.REASON_ERROR] = SlotControlType.REASON_ERROR
    id: str
    code: ReasonErrorCode | str
    message: str = ""


class ReasonCancel(_Wire):
    type: Literal[SlotControlType.REASON_CANCEL] = SlotControlType.REASON_CANCEL
    id: str


class SlotUsage(_Wire):
    type: Literal[SlotControlType.USAGE] = SlotControlType.USAGE
    frames: int
    session_ms: int


CALLER = "caller"


class TranscriptDelta(_Wire):
    text: str
    start_ms: int
    end_ms: int
    final: bool = True
    frame: int | None = None


class Transcript(_Wire):
    speaker_id: str
    deltas: tuple[TranscriptDelta, ...]

    def json_bytes(self) -> bytes:
        return self.model_dump_json(exclude_none=True).encode()


SlotControl = Union[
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
    AgentText,
    ThoughtDone,
    SayCancel,
    DirectiveRead,
    SlotEnd,
    ReasonRequest,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ReasonCancel,
]
_SLOT_CONTROL: TypeAdapter[SlotControl] = TypeAdapter(
    Annotated[SlotControl, Field(discriminator="type")]
)


def parse_slot_control(body: bytes) -> SlotControl | None:
    try:
        return _SLOT_CONTROL.validate_json(body)
    except ValidationError:
        return None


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
    def know(self, row: int, sort: str, name: str, text: str) -> None: ...
    def configure(self, row: int, sort: str, name: str, text: str) -> None: ...
    def revoke(self, row: int, sort: str, name: str) -> None: ...
    def memory(self, row: int) -> tuple[str, bytes] | None: ...
    def alive(self) -> bool: ...
