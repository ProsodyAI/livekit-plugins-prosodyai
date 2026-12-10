from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Mapping, Protocol, Sequence, TypeVar

from pydantic import BaseModel, Field, model_validator

from .slot import TenancyLevel, _Wire
from .tracks import StrEnum

Int32 = Annotated[int, Field(ge=-(2**31), le=2**31 - 1)]
_Case = TypeVar("_Case", bound=StrEnum)


def _present(model: BaseModel, cases: type[_Case]) -> list[_Case]:
    return [case for case in cases if getattr(model, case.value) is not None]


def _exactly_one(model: BaseModel, cases: type[_Case]) -> None:
    if len(_present(model, cases)) != 1:
        raise ValueError(f"exactly one of {', '.join(cases)} must be set")


class _OneOf(_Wire):
    _CASES: ClassVar[type[StrEnum]]

    @model_validator(mode="after")
    def _validate_one(self) -> _OneOf:
        _exactly_one(self, self._CASES)
        return self

    def _active_case(self) -> Any:
        return _present(self, self._CASES)[0]


class EffectKind(StrEnum):
    SET = "EFFECT_KIND_SET"
    READER = "EFFECT_KIND_READER"
    WRITER = "EFFECT_KIND_WRITER"
    CONT = "EFFECT_KIND_CONT"
    MAYBE = "EFFECT_KIND_MAYBE"
    FOCUS = "EFFECT_KIND_FOCUS"
    STATE = "EFFECT_KIND_STATE"
    DYNAMIC = "EFFECT_KIND_DYNAMIC"


class SemTypeKind(StrEnum):
    BASIC = "basic"
    FN = "fn"
    PROD = "prod"
    EFF = "eff"


class SemTermKind(StrEnum):
    VAR = "var"
    CONSTANT = "constant"
    LIT = "lit"
    LAM = "lam"
    APP = "app"
    SUM = "sum"
    PAIR = "pair"
    FST = "fst"
    SND = "snd"


class LitTermValue(StrEnum):
    BOOLEAN = "boolean"
    INTEGER = "integer"
    TEXT = "text"


class Effect(_Wire):
    kind: EffectKind
    index: tuple[SemType, ...] = ()


class BasicType(_Wire):
    name: str


class FnType(_Wire):
    dom: SemType
    cod: SemType


class ProdType(_Wire):
    left: SemType
    right: SemType


class EffType(_Wire):
    effect: Effect
    arg: SemType


class SemType(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = SemTypeKind
    basic: BasicType | None = None
    fn: FnType | None = None
    prod: ProdType | None = None
    eff: EffType | None = None

    kind = property(_OneOf._active_case)


class VarTerm(_Wire):
    name: str
    ty: SemType


class ConstTerm(_Wire):
    name: str
    ty: SemType


class LitTerm(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = LitTermValue
    boolean: bool | None = None
    integer: Int32 | None = None
    text: str | None = None
    ty: SemType

    value = property(_OneOf._active_case)


class LamTerm(_Wire):
    param: str
    domain: SemType
    body: SemTerm


class AppTerm(_Wire):
    fun: SemTerm
    arg: SemTerm


class SumTerm(_Wire):
    parts: tuple[SemTerm, ...] = ()


class PairTerm(_Wire):
    left: SemTerm
    right: SemTerm


class ProjTerm(_Wire):
    of: SemTerm


class SemTerm(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = SemTermKind
    var: VarTerm | None = None
    constant: ConstTerm | None = None
    lit: LitTerm | None = None
    lam: LamTerm | None = None
    app: AppTerm | None = None
    sum: SumTerm | None = None
    pair: PairTerm | None = None
    fst: ProjTerm | None = None
    snd: ProjTerm | None = None

    kind = property(_OneOf._active_case)


class LexicalEntry(_Wire):
    word: str
    category: str
    meaning: SemTerm
    ty: SemType


class Lexicon(_Wire):
    entries: tuple[LexicalEntry, ...] = ()


class SemioticClass(StrEnum):
    CARDINAL = "SEMIOTIC_CLASS_CARDINAL"
    DECIMAL = "SEMIOTIC_CLASS_DECIMAL"
    MONEY = "SEMIOTIC_CLASS_MONEY"
    DATE = "SEMIOTIC_CLASS_DATE"
    TIME = "SEMIOTIC_CLASS_TIME"
    TELEPHONE = "SEMIOTIC_CLASS_TELEPHONE"


class Rendering(StrEnum):
    WORDS = "RENDERING_WORDS"
    DIGITS = "RENDERING_DIGITS"


class Entity(StrEnum):
    ADDRESS = "ENTITY_ADDRESS"
    PHONE = "ENTITY_PHONE"
    EMAIL = "ENTITY_EMAIL"
    AMOUNT = "ENTITY_AMOUNT"
    DATE = "ENTITY_DATE"
    NAME = "ENTITY_NAME"


class BundleStatus(StrEnum):
    COMPILING = "BUNDLE_STATUS_COMPILING"
    TRAINING = "BUNDLE_STATUS_TRAINING"
    READY = "BUNDLE_STATUS_READY"
    FAILED = "BUNDLE_STATUS_FAILED"


class DirectiveKind(StrEnum):
    SAY = "say"
    KNOW = "know"
    FORM = "form"
    BEFORE = "before"
    NEVER = "never"
    ALWAYS = "always"


class BeforeFirst(StrEnum):
    READBACK = "readback"
    CALLER = "caller"


class Situation(_Wire):
    label: str
    meaning: SemTerm


class Say(_Wire):
    when: Situation
    text: str


class Know(_Wire):
    when: Situation
    text: str


class Form(_Wire):
    semiotic: SemioticClass
    rendering: Rendering


class Readback(_Wire):
    entity: Entity


class Before(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = BeforeFirst
    readback: Readback | None = None
    caller: Situation | None = None
    tool: str

    first = property(_OneOf._active_case)


class Never(_Wire):
    phrases: tuple[str, ...] = Field(min_length=1)


class Always(_Wire):
    text: str


class Directive(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = DirectiveKind
    id: str = ""
    version: Int32 = 0
    scope: TenancyLevel = TenancyLevel.ACCOUNT
    updated: datetime | None = None
    say: Say | None = None
    know: Know | None = None
    form: Form | None = None
    before: Before | None = None
    never: Never | None = None
    always: Always | None = None

    kind = property(_OneOf._active_case)

    def situations(self) -> tuple[Situation, ...]:
        if self.say is not None:
            return (self.say.when,)
        if self.know is not None:
            return (self.know.when,)
        if self.before is not None and self.before.caller is not None:
            return (self.before.caller,)
        return ()


class DirectiveRef(_Wire):
    id: str
    version: Int32 = 0


class LabelMetrics(_Wire):
    label: str
    precision: float = 0.0
    recall: float = 0.0
    positives: Int32 = 0
    negatives: Int32 = 0
    threshold: float = 0.0


class BundleHeader(_Wire):
    id: str
    organization: str = ""
    account: str
    status: BundleStatus
    directives: tuple[DirectiveRef, ...] = ()


class BundleBuild(_Wire):
    engine: str = ""
    encoder: str = ""
    job: str = ""
    metrics: tuple[LabelMetrics, ...] = ()
    failure: str = ""
    created: datetime | None = None
    ready: datetime | None = None


class Bundle(_Wire):
    _FLAT_PARTS: ClassVar[tuple[str, ...]] = ("header", "build")
    header: BundleHeader
    build: BundleBuild = Field(default_factory=BundleBuild)


class BundleManifest(_Wire):
    bundle: str
    organization: str = ""
    account: str
    engine: str = ""
    encoder: str = ""
    tokenizer: str = ""
    directives: tuple[DirectiveRef, ...] = ()
    files: dict[str, str] = Field(default_factory=dict)
    lexicon: Int32 = 0


class PutDirectiveRequest(_Wire):
    account_id: str = ""
    directive: Directive
    expected_version: Int32 | None = None


class PutDirectiveResponse(_Wire):
    directive: Directive


class ListDirectivesRequest(_Wire):
    account_id: str = ""
    page_size: Int32 = 0
    page_token: str = ""


class ListDirectivesResponse(_Wire):
    directives: tuple[Directive, ...] = ()
    next_page_token: str = ""


class PutLexiconRequest(_Wire):
    account_id: str = ""
    lexicon: Lexicon


class PutLexiconResponse(_Wire):
    entries: Int32 = 0


class CreateBundleRequest(_Wire):
    account_id: str = ""
    directives: tuple[DirectiveRef, ...] = ()
    idempotency_key: str = ""


class CreateBundleResponse(_Wire):
    bundle: Bundle


class GetBundleRequest(_Wire):
    account_id: str = ""
    bundle_id: str = ""


class GetBundleResponse(_Wire):
    bundle: Bundle
    dataset_url: str = ""
    artifact_url: str = ""


class BundleObject(StrEnum):
    ARCHIVE = "bundle.tar"
    DATASET = "dataset.jsonl"
    RESULT = "bundle.json"


class BundleDispatch(Protocol):
    def __call__(
        self,
        bundle: Bundle,
        directives: Sequence[Directive],
        lexicon: Lexicon,
        uploads: Mapping[BundleObject, str],
        *,
        lexicon_version: int,
        attempt: int,
    ) -> str: ...


for _recursive in (
    Effect,
    FnType,
    ProdType,
    EffType,
    SemType,
    VarTerm,
    ConstTerm,
    LitTerm,
    LamTerm,
    AppTerm,
    SumTerm,
    PairTerm,
    ProjTerm,
    SemTerm,
):
    _recursive.model_rebuild()
