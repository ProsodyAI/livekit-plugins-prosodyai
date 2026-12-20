# `livekit.plugins.prosodyai` Package

Implementation namespace for the [`livekit-plugins-prosodyai`](../../../README.md) LiveKit Agents plugin.

## Submodules

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Public symbol surface (`__all__`) and `ProsodyAIPlugin` registration with `livekit.agents.Plugin` |
| `realtime/realtime_model.py` | `DuplexModel` (`livekit.agents.llm.DuplexModel` subclass) |
| `realtime/session.py` | `DuplexSession` audio streaming, instructions/thought writes, and tool dispatch |
| `realtime/event_router.py` | Dispatches parsed gateway, slot, and conversation events to LiveKit session callbacks |
| `bridge.py` | `FullDuplexBridge` owning the gateway WebSocket send/receive tasks and control channel |
| `gateway.py` | `GatewayConnection`, `SessionOptions`, `GatewayEnvError`, `RECONNECTABLE_ERRORS`, URL helpers |
| `frames.py` | Binary WebSocket frame encoding/decoding (`GatewayControlFrame`, including `CODES = 0x07`) |
| `events.py` | Typed Pydantic models and boundary parsers (`parse_room_event`, `parse_server_slot_event`, `parse_control_event`, `parse_live_server_event`) |
| `wire.py` | Vendored wire enums (`ConversationEventType`, `GatewayEventType`, `RoomEventType`) synced from `shared/` |
| `slot.py` | SemPlex speech slot event models (`SlotAdmitted`, `SlotFirstAudio`, `SlotProsodyState`, `SlotStateGraph`, `SlotUsage`) |
| `tracks.py` | `Intent`, `Thought`, `StateGraphDelta`, `HamtTransitionFrame` |
| `thinking.py` | `ThoughtWrite`, `ToolDefinition`, `ToolsUpdate`, `ToolResult` |
| `state_graph.py` | `StateGraphClient`, `LiveFleetState`, `StateGraphSnapshot`, `StateGraphTransitionsPage`, `ReasonHandle` |
| `interruption.py` | `ProsodyInterruptionDetector`, `ProsodyInterruptionStream`, `NeuralAudioGate`, `OverlapClassification` |
| `room_tools.py` | `RoomTools` RPC manifest collection (`prosodyai.tools`) and participant tool invocation (`prosodyai.tool.<name>`) |
| `dialogue.py` / `directives.py` | Typed account `DialoguePolicy` rules and `ListDirectivesResponse` directive models |
| `audio_resample.py` | Sample-rate conversion between LiveKit audio frames and gateway audio streams |
| `simulation.py` | Real-audio simulation integration hooks |
| `log.py` / `version.py` | Logger (`livekit.plugins.prosodyai`) and package version string |

See the [package-root README](../../../README.md) for installation, usage examples, and event reference.
