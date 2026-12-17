from __future__ import annotations

from typing import Annotated, Any, ClassVar

from pydantic import AwareDatetime, Field, PlainSerializer

from .directives import Form, Int32, Lexicon, SemTerm, Situation, _OneOf, _Wire
from .tracks import StrEnum

Int64 = Annotated[
    int,
    Field(ge=-(2**63), le=2**63 - 1),
    PlainSerializer(str, return_type=str, when_used="json"),
]


class Participant(StrEnum):
    CALLER = "PARTICIPANT_CALLER"
    AGENT = "PARTICIPANT_AGENT"


class Force(StrEnum):
    ASSERT = "FORCE_ASSERT"
    ASK = "FORCE_ASK"
    DIRECT = "FORCE_DIRECT"
    CONFIRM = "FORCE_CONFIRM"
    REVERSE = "FORCE_REVERSE"
    CORRECT = "FORCE_CORRECT"
    ACKNOWLEDGE = "FORCE_ACKNOWLEDGE"
    GREET = "FORCE_GREET"
    CLOSE = "FORCE_CLOSE"


class Relation(StrEnum):
    ANSWER = "RELATION_ANSWER"
    ELABORATION = "RELATION_ELABORATION"
    EXPLANATION = "RELATION_EXPLANATION"
    CORRECTION = "RELATION_CORRECTION"
    SUBQUESTION = "RELATION_SUBQUESTION"
    ACKNOWLEDGEMENT = "RELATION_ACKNOWLEDGEMENT"
    CONTINUATION = "RELATION_CONTINUATION"
    BACKGROUND = "RELATION_BACKGROUND"


class Terminal(StrEnum):
    FALL = "TERMINAL_FALL"
    RISE = "TERMINAL_RISE"
    LEVEL = "TERMINAL_LEVEL"
    RISE_FALL_RISE = "TERMINAL_RISE_FALL_RISE"


class Floor(StrEnum):
    HOLD = "FLOOR_HOLD"
    YIELD = "FLOOR_YIELD"
    OVERLAP = "FLOOR_OVERLAP"


class Binding(StrEnum):
    BOUND = "BINDING_BOUND"
    ACCOMMODATED = "BINDING_ACCOMMODATED"
    UNBOUND = "BINDING_UNBOUND"
    REFUSED = "BINDING_REFUSED"


class Evidence(StrEnum):
    FRAGMENT = "EVIDENCE_FRAGMENT"
    CLASSIFIER = "EVIDENCE_CLASSIFIER"
    FRAGMENT_AND_CLASSIFIER = "EVIDENCE_FRAGMENT_AND_CLASSIFIER"
    ENTITY_SPAN = "EVIDENCE_ENTITY_SPAN"


class Grounding(StrEnum):
    PRESENTED = "GROUNDING_PRESENTED"
    ACCEPTED = "GROUNDING_ACCEPTED"
    DISPUTED = "GROUNDING_DISPUTED"


class IssueStatus(StrEnum):
    OPEN = "ISSUE_STATUS_OPEN"
    RESOLVED = "ISSUE_STATUS_RESOLVED"
    DROPPED = "ISSUE_STATUS_DROPPED"


class Answerhood(StrEnum):
    NONE = "ANSWERHOOD_NONE"
    PARTIAL = "ANSWERHOOD_PARTIAL"
    COMPLETE = "ANSWERHOOD_COMPLETE"


class TaskStatus(StrEnum):
    PENDING = "TASK_STATUS_PENDING"
    BLOCKED = "TASK_STATUS_BLOCKED"
    ACTIVE = "TASK_STATUS_ACTIVE"
    DONE = "TASK_STATUS_DONE"
    DECLINED = "TASK_STATUS_DECLINED"
    FAILED = "TASK_STATUS_FAILED"


class Source(StrEnum):
    TOOL = "SOURCE_TOOL"
    WEB = "SOURCE_WEB"
    VISION = "SOURCE_VISION"
    AUDIO = "SOURCE_AUDIO"
    CONNECTOR = "SOURCE_CONNECTOR"
    KNOWLEDGE = "SOURCE_KNOWLEDGE"


class Scope(StrEnum):
    MOVE = "SCOPE_MOVE"
    COMMON_GROUND = "SCOPE_COMMON_GROUND"
    CALLER_COMMITMENTS = "SCOPE_CALLER_COMMITMENTS"
    TOP_ISSUE = "SCOPE_TOP_ISSUE"
    ANY_ISSUE = "SCOPE_ANY_ISSUE"


class Delivery(StrEnum):
    SAY = "DELIVERY_SAY"
    KNOW = "DELIVERY_KNOW"


class Verdict(StrEnum):
    ALLOW = "VERDICT_ALLOW"
    HOLD = "VERDICT_HOLD"
    REJECT = "VERDICT_REJECT"


class Objection(StrEnum):
    INCONSISTENT = "OBJECTION_INCONSISTENT"
    IRRELEVANT = "OBJECTION_IRRELEVANT"
    UNBOUND_PRESUPPOSITION = "OBJECTION_UNBOUND_PRESUPPOSITION"
    FORBIDDEN = "OBJECTION_FORBIDDEN"
    UNGROUNDED_REFERENT = "OBJECTION_UNGROUNDED_REFERENT"
    FLOOR = "OBJECTION_FLOOR"
    UNSUPPORTED = "OBJECTION_UNSUPPORTED"
    ILL_TYPED = "OBJECTION_ILL_TYPED"


class DeliveryOutcome(StrEnum):
    DELIVERED = "DELIVERY_OUTCOME_DELIVERED"
    CUT = "DELIVERY_OUTCOME_CUT"
    HELD = "DELIVERY_OUTCOME_HELD"
    LOST = "DELIVERY_OUTCOME_LOST"
    PRIME = "DELIVERY_OUTCOME_PRIME"


class RequirementNeed(StrEnum):
    GROUNDED = "grounded"
    ESTABLISHED = "established"
    RESOLVED = "resolved"
    COMPLETED = "completed"


class ConditionTest(StrEnum):
    ENTAILS = "entails"
    ISSUE = "issue"
    TASK = "task"
    REFERENT = "referent"
    PROSODY = "prosody"
    FLOOR = "floor"
    FORCE = "force"
    ALL = "all"
    ANY = "any"
    NEGATED = "negated"


class HandoffTarget(StrEnum):
    SIP = "sip"
    PHONE = "phone"


class ActionAct(StrEnum):
    INJECT = "inject"
    ASK = "ask"
    GROUND = "ground"
    PERFORM = "perform"
    FORBID = "forbid"
    CEDE = "cede"
    RESOLVE = "resolve"
    HANDOFF = "handoff"
    PUSH = "push"
    DROP = "drop"


class TransitionCause(StrEnum):
    UTTERANCE = "utterance"
    OBSERVATION = "observation"
    SELECTION = "selection"
    TASK = "task"
    POLICY = "policy"
    DELIVERED = "delivered"
    SLOT_SESSION = "slot_session"


class Span(_Wire):
    start: Int32 = 0
    end: Int32 = 0


class Prominence(_Wire):
    first: Int32 = 0
    last: Int32 = 0


class Prosody(_Wire):
    terminal: Terminal | None = None
    prominence: tuple[Prominence, ...] = ()
    floor: Floor | None = None
    delta: float = 0.0


class Presupposition(_Wire):
    id: str = ""
    content: SemTerm | None = None
    binding: Binding | None = None
    antecedent: str = ""


class Move(_Wire):
    id: str = ""
    force: Force | None = None
    content: SemTerm | None = None
    referents: tuple[str, ...] = ()
    presuppositions: tuple[Presupposition, ...] = ()
    relation: Relation | None = None
    target: str = ""
    evidence: Evidence | None = None


class Utterance(_Wire):
    id: str = ""
    speaker: Participant | None = None
    span: Span | None = None
    prosody: Prosody | None = None
    readings: tuple[Move, ...] = ()
    chosen: str = ""
    voice: str = ""


class Commitment(_Wire):
    id: str = ""
    proposition: SemTerm | None = None
    by: Participant | None = None
    move: str = ""
    grounding: Grounding | None = None
    session: str = ""
    voice: str = ""


class Realization(_Wire):
    text: str = ""


class Answer(_Wire):
    move: str = ""
    proposition: SemTerm | None = None
    answerhood: Answerhood | None = None
    realization: Realization | None = None


class Issue(_Wire):
    id: str = ""
    question: SemTerm | None = None
    owner: Participant | None = None
    raised: str = ""
    parent: str = ""
    status: IssueStatus | None = None
    answers: tuple[Answer, ...] = ()


class Mention(_Wire):
    utterance: str = ""
    span: Span | None = None


class Referent(_Wire):
    id: str = ""
    kind: str = ""
    value: SemTerm | None = None
    introduced: str = ""
    mentions: tuple[Mention, ...] = ()
    rank: Int32 = 0
    grounding: Grounding | None = None
    presented: Participant | None = None
    dictated: bool = False
    session: str = ""
    voice: str = ""


class Grounded(_Wire):
    referent: str = ""
    kind: str = ""
    grounding: Grounding | None = None


class Established(_Wire):
    proposition: SemTerm | None = None


class Resolved(_Wire):
    issue: str = ""


class Completed(_Wire):
    task: str = ""


class Requirement(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = RequirementNeed
    grounded: Grounded | None = None
    established: Established | None = None
    resolved: Resolved | None = None
    completed: Completed | None = None

    need = property(_OneOf._active_case)


class Argument(_Wire):
    parameter: str = ""
    referent: str = ""


class Task(_Wire):
    id: str = ""
    owner: Participant | None = None
    property: SemTerm | None = None
    source: str = ""
    status: TaskStatus | None = None
    requirements: tuple[Requirement, ...] = ()
    tool: str = ""
    arguments: tuple[Argument, ...] = ()


class Observation(_Wire):
    id: str = ""
    source: Source | None = None
    origin: str = ""
    content: SemTerm | None = None
    raw: dict[str, Any] | None = None
    at: AwareDatetime | None = None
    issue: str = ""


class StateHeader(_Wire):
    call: str = ""
    version: Int64 = 0
    updated: AwareDatetime | None = None
    session: str = ""


class StateRecords(_Wire):
    commitments: tuple[Commitment, ...] = ()
    table: tuple[Issue, ...] = ()
    tasks: tuple[Task, ...] = ()
    referents: tuple[Referent, ...] = ()
    pending: tuple[Presupposition, ...] = ()


class StateActivity(_Wire):
    utterances: tuple[Utterance, ...] = ()
    observations: tuple[Observation, ...] = ()
    floor: Participant | None = None
    awaiting: tuple[str, ...] = ()


class State(_Wire):
    _FLAT_PARTS: ClassVar[tuple[str, ...]] = ("header", "records", "activity")
    header: StateHeader = Field(default_factory=StateHeader)
    records: StateRecords = Field(default_factory=StateRecords)
    activity: StateActivity = Field(default_factory=StateActivity)


class Entails(_Wire):
    situation: SemTerm | None = None
    scope: Scope | None = None


class IssueIs(_Wire):
    question: SemTerm | None = None
    status: IssueStatus | None = None


class TaskIs(_Wire):
    property: SemTerm | None = None
    status: TaskStatus | None = None


class ReferentIs(_Wire):
    kind: str = ""
    grounding: Grounding | None = None


class ProsodyIs(_Wire):
    terminal: Terminal | None = None
    floor: Floor | None = None
    delta: float = 0.0


class FloorIs(_Wire):
    holder: Participant | None = None


class Conditions(_Wire):
    conditions: tuple[Condition, ...] = ()


class Condition(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = ConditionTest
    entails: Entails | None = None
    issue: IssueIs | None = None
    task: TaskIs | None = None
    referent: ReferentIs | None = None
    prosody: ProsodyIs | None = None
    floor: FloorIs | None = None
    force: Force | None = None
    all: Conditions | None = None
    any: Conditions | None = None
    negated: Condition | None = None

    test = property(_OneOf._active_case)


class Inject(_Wire):
    delivery: Delivery | None = None
    content: SemTerm | None = None
    realization: Realization | None = None


class Ask(_Wire):
    question: SemTerm | None = None


class Ground(_Wire):
    kind: str = ""
    referent: str = ""


class Perform(_Wire):
    tool: str = ""
    arguments: tuple[Argument, ...] = ()
    requirements: tuple[Requirement, ...] = ()


class Forbid(_Wire):
    phrases: tuple[Realization, ...] = ()


class Cede(_Wire):
    pass


class Resolve(_Wire):
    question: SemTerm | None = None
    sources: tuple[Source, ...] = ()


class SipTransfer(_Wire):
    uri: str = ""


class PhoneTransfer(_Wire):
    trunk_id: str = ""
    number: str = ""


class Handoff(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = HandoffTarget
    sip: SipTransfer | None = None
    phone: PhoneTransfer | None = None

    target = property(_OneOf._active_case)


class Push(_Wire):
    question: SemTerm | None = None
    parent: str = ""


class Drop(_Wire):
    issue: str = ""


class Action(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = ActionAct
    inject: Inject | None = None
    ask: Ask | None = None
    ground: Ground | None = None
    perform: Perform | None = None
    forbid: Forbid | None = None
    cede: Cede | None = None
    resolve: Resolve | None = None
    handoff: Handoff | None = None
    push: Push | None = None
    drop: Drop | None = None

    act = property(_OneOf._active_case)


class Rule(_Wire):
    id: str = ""
    version: Int32 = 0
    directive: str = ""
    when: tuple[Condition, ...] = ()
    then: tuple[Action, ...] = ()
    priority: Int32 = 0
    once: bool = False


class Goal(_Wire):
    id: str = ""
    question: SemTerm | None = None
    parent: str = ""


class DialoguePolicy(_Wire):
    id: str = ""
    account: str = ""
    version: Int32 = 0
    goals: tuple[Goal, ...] = ()
    rules: tuple[Rule, ...] = ()
    standing: tuple[Task, ...] = ()
    lexicon: str = ""
    updated: AwareDatetime | None = None
    forms: tuple[Form, ...] = ()
    situations: tuple[Situation, ...] = ()


class Candidate(_Wire):
    id: str = ""
    action: Action | None = None
    rule: str = ""


class Judgment(_Wire):
    candidate: str = ""
    verdict: Verdict | None = None
    objections: tuple[Objection, ...] = ()
    answerhood: Answerhood | None = None
    support: tuple[str, ...] = ()


class Selection(_Wire):
    candidates: tuple[Candidate, ...] = ()
    judgments: tuple[Judgment, ...] = ()
    chosen: str = ""


class TaskChange(_Wire):
    task: str = ""
    status: TaskStatus | None = None


class Delivered(_Wire):
    candidate: str = ""
    frame: Int32 = 0
    spoken: Int32 = 0
    total: Int32 = 0
    outcome: DeliveryOutcome | None = None


class SlotSession(_Wire):
    session: str = ""
    previous: str = ""


class DialogueStateDelta(_Wire):
    version: Int64 = 0
    changed: State | None = None
    removed: tuple[str, ...] = ()
    table: tuple[str, ...] = ()
    floor_changed: bool = False
    awaiting_changed: bool = False


class TransitionMeta(_Wire):
    seq: Int64 = 0
    at: AwareDatetime | None = None
    rules: tuple[str, ...] = ()
    delta: DialogueStateDelta | None = None


class TransitionPayload(_Wire):
    utterance: Utterance | None = None
    observation: Observation | None = None
    selection: Selection | None = None
    task: TaskChange | None = None
    policy: DialoguePolicy | None = None
    delivered: Delivered | None = None
    slot_session: SlotSession | None = None


class Transition(_OneOf):
    _CASES: ClassVar[type[StrEnum]] = TransitionCause
    _FLAT_PARTS: ClassVar[tuple[str, ...]] = ("meta", "payload")
    meta: TransitionMeta = Field(default_factory=TransitionMeta)
    payload: TransitionPayload = Field(default_factory=TransitionPayload)

    cause = property(_OneOf._active_case)


class ResolveRequest(_Wire):
    call: str = ""
    issue: Issue | None = None
    ground: tuple[Commitment, ...] = ()
    referents: tuple[Referent, ...] = ()
    observations: tuple[Observation, ...] = ()
    lexicon: Lexicon | None = None


class ResolveResponse(_Wire):
    answers: tuple[Answer, ...] = ()
    gathered: tuple[Observation, ...] = ()
    asks: tuple[Ask, ...] = ()


class PutPolicyRequest(_Wire):
    account: str = ""
    policy: DialoguePolicy | None = None


class PutPolicyResponse(_Wire):
    policy: DialoguePolicy | None = None


class GetPolicyRequest(_Wire):
    account: str = ""
    version: Int32 = 0
    policy: str = ""


class GetPolicyResponse(_Wire):
    policy: DialoguePolicy | None = None


class GetCallStateRequest(_Wire):
    call: str = ""


class GetCallStateResponse(_Wire):
    state: State | None = None


class ListTransitionsRequest(_Wire):
    call: str = ""
    after: Int64 = 0
    limit: Int32 = 0


class ListTransitionsResponse(_Wire):
    transitions: tuple[Transition, ...] = ()
    next: Int64 = 0


for _recursive in (Conditions, Condition):
    _recursive.model_rebuild()
