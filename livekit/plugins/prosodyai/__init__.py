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
    EntitySpanEvent,
    GatewayEvent,
    IdentityEvent,
    IdentityResolvedEvent,
    InputCancelled,
    IntonationPhraseEvent,
    IntonationTerminal,
    LiveServerSlotEvent,
    ModelEvent,
    MomentRecordEvent,
    NewSpeakerEvent,
    OverlapKind,
    ProminenceEvent,
    ReadyEvent,
    ReasonDelta,
    ReasonDone,
    ReasonError,
    ResponseInterrupted,
    SlotEventType,
    SlotProsodyState,
    SlotSpeakerContext,
    SlotSpeechActivity,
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
    parse_control_event,
    parse_live_server_event,
    parse_room_event,
)
from .gateway import (
    RECONNECTABLE_ERRORS,
    GatewayConnection,
    GatewayEnvError,
    SessionOptions,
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
    "GatewayEventType",
    "RoomEventType",
    "SlotEventType",
    "EntitySpanEvent",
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
    "NeuralAudioGate",
    "NewSpeakerEvent",
    "OverlapClassification",
    "OverlapKind",
    "ProminenceEvent",
    "ProsodyInterruptionDetector",
    "ProsodyInterruptionStream",
    "ProsodyOverlapDecision",
    "RECONNECTABLE_ERRORS",
    "ReadyEvent",
    "ReasonDelta",
    "ReasonDone",
    "ReasonError",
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
    "gateway_ws_url",
    "parse_control_event",
    "parse_live_server_event",
    "parse_room_event",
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
