"""ProsodyAI plugin for LiveKit Agents.

Full-duplex speech with persistent speaker identity.

See https://prosodyai.app/docs and https://docs.livekit.io/agents/
"""

from . import realtime
from .bridge import FullDuplexBridge
from .events import (
    AgentStateEvent,
    AgentText,
    AgentToolEvent,
    AgentToolStatusEvent,
    AssistantChoseNotToRespond,
    BackchannelEmitted,
    BargeInEvent,
    ConversationEvent,
    DirectiveRead,
    EntitySpanEvent,
    Firing,
    GatewayEvent,
    IdentityEvent,
    IdentityResolvedEvent,
    InputCancelled,
    IntonationPhraseEvent,
    IntonationTerminal,
    LiveServerSlotEvent,
    ModelEvent,
    MomentRecordEvent,
    MultilingualMode,
    NewSpeakerEvent,
    OverlapKind,
    ProminenceEvent,
    PronunciationEntry,
    ReadyEvent,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ReasonStarted,
    ResponseInterrupted,
    ServerSlotEvent,
    SlotAdmitted,
    SlotBundle,
    SlotEventType,
    SlotFirstAudio,
    SlotProsodyState,
    SlotRefused,
    SlotSpeakerContext,
    SlotSpeechActivity,
    SlotStateGraph,
    SlotUsage,
    SlotVoiceTarget,
    SlotWarning,
    SpeakerChangeEvent,
    SpeakerVerdictEvent,
    SpeechRole,
    StateDeltaEvent,
    TextEvent,
    ThoughtDone,
    ToolCall,
    ToolCallInterrupted,
    ToolCallProcessed,
    ToolGate,
    TranscriptDelta,
    TranscriptEvent,
    TranscriptRevisionEvent,
    TurnBoundaryEvent,
    TurnTakingProfile,
    parse_control_event,
    parse_live_server_event,
    parse_room_event,
    parse_server_slot_event,
)
from .gateway import (
    RECONNECTABLE_ERRORS,
    GatewayConnection,
    GatewayEnvError,
    SessionOptions,
    gateway_http_origin,
    gateway_ws_url,
)
from .interruption import (
    NeuralAudioGate,
    OverlapClassification,
    ProsodyInterruptionDetector,
    ProsodyInterruptionStream,
    ProsodyOverlapDecision,
)
from .realtime import DuplexModel, DuplexSession
from .room_tools import (
    ROOM_TOOL_METHOD_PREFIX,
    ROOM_TOOL_PAGE_METHOD,
    ROOM_TOOLS_METHOD,
    RoomToolManifest,
    RoomToolReply,
    RoomTools,
    room_tool_method,
)
from .state_graph import (
    LiveFleetState,
    ReasonHandle,
    StateGraphClient,
    StateGraphSnapshot,
    StateGraphTransitionsPage,
)
from .thinking import ThoughtWrite, ToolDefinition, ToolResult, ToolsUpdate
from .tracks import HamtTransitionFrame, Intent, StateGraphDelta, Thought
from .version import __version__
from .wire import ConversationEventType, GatewayEventType, RoomEventType

__all__ = [
    "AgentStateEvent",
    "AgentText",
    "AgentToolEvent",
    "AgentToolStatusEvent",
    "AssistantChoseNotToRespond",
    "BackchannelEmitted",
    "BargeInEvent",
    "ConversationEvent",
    "ConversationEventType",
    "DirectiveRead",
    "GatewayEventType",
    "LiveFleetState",
    "RoomEventType",
    "ServerSlotEvent",
    "SlotAdmitted",
    "SlotBundle",
    "SlotEventType",
    "SlotFirstAudio",
    "SlotRefused",
    "SlotStateGraph",
    "StateGraphClient",
    "StateGraphSnapshot",
    "StateGraphTransitionsPage",
    "EntitySpanEvent",
    "Firing",
    "FullDuplexBridge",
    "GatewayConnection",
    "GatewayEnvError",
    "GatewayEvent",
    "HamtTransitionFrame",
    "IdentityEvent",
    "IdentityResolvedEvent",
    "InputCancelled",
    "IntonationPhraseEvent",
    "IntonationTerminal",
    "LiveServerSlotEvent",
    "ModelEvent",
    "MomentRecordEvent",
    "MultilingualMode",
    "NeuralAudioGate",
    "NewSpeakerEvent",
    "OverlapClassification",
    "OverlapKind",
    "ProminenceEvent",
    "PronunciationEntry",
    "ProsodyInterruptionDetector",
    "ProsodyInterruptionStream",
    "ProsodyOverlapDecision",
    "RECONNECTABLE_ERRORS",
    "ReadyEvent",
    "ReasonDelta",
    "ReasonDone",
    "ReasonError",
    "ReasonHandle",
    "ReasonStarted",
    "ResponseInterrupted",
    "DuplexModel",
    "DuplexSession",
    "Intent",
    "StateGraphDelta",
    "Thought",
    "ThoughtDone",
    "ThoughtWrite",
    "ROOM_TOOL_METHOD_PREFIX",
    "ROOM_TOOL_PAGE_METHOD",
    "ROOM_TOOLS_METHOD",
    "RoomToolManifest",
    "RoomToolReply",
    "RoomTools",
    "SessionOptions",
    "SlotProsodyState",
    "SlotSpeakerContext",
    "SlotSpeechActivity",
    "SlotUsage",
    "SlotVoiceTarget",
    "SlotWarning",
    "ToolCall",
    "ToolCallInterrupted",
    "ToolCallProcessed",
    "ToolDefinition",
    "ToolGate",
    "ToolResult",
    "ToolsUpdate",
    "room_tool_method",
    "SpeakerChangeEvent",
    "SpeakerVerdictEvent",
    "SpeechRole",
    "StateDeltaEvent",
    "TextEvent",
    "TranscriptDelta",
    "TranscriptEvent",
    "TranscriptRevisionEvent",
    "TurnBoundaryEvent",
    "TurnTakingProfile",
    "gateway_http_origin",
    "gateway_ws_url",
    "parse_control_event",
    "parse_live_server_event",
    "parse_room_event",
    "parse_server_slot_event",
    "realtime",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class ProsodyAIPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(ProsodyAIPlugin())

_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
