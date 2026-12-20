# livekit-plugins-prosodyai

LiveKit Agents full-duplex speech plugin for **ProsodyAI** — bridges LiveKit room audio to the ProsodyAI realtime gateway (`WS /v1/realtime`), streams bidirectional Opus/PCM audio with persistent speaker identity, exposes semantic steering (`Intent.{instructions,know,commentary}`), neural overlap/interruption gating, participant RPC tools, and live state-graph inspection.

## Architecture & Module Map

```text
livekit/plugins/prosodyai/
├── __init__.py               # Public exports & LiveKit Plugin.register_plugin(ProsodyAIPlugin())
├── realtime/
│   ├── realtime_model.py     # DuplexModel (LiveKit llm.DuplexModel implementation)
│   ├── session.py            # DuplexSession lifecycle, audio pump, thinking, tool execution
│   └── event_router.py       # Routes gateway, slot, conversation, and room events onto session listeners
├── bridge.py                 # FullDuplexBridge: bidirectional audio & control plane over GatewayConnection
├── gateway.py                # GatewayConnection, SessionOptions, reconnectable errors, URL derivation
├── frames.py                 # Binary framing & GatewayControlFrame (including CODES=0x07 Mimi RVQ frames)
├── tracks.py                 # Thought, Intent, StateGraphDelta, HamtTransitionFrame
├── thinking.py               # ThoughtWrite, ToolDefinition, ToolsUpdate, ToolResult
├── slot.py                   # Slot protocol types (admitted, first audio, prosody, speaker context, usage)
├── events.py                 # Typed Pydantic events & parsers (parse_room_event, parse_server_slot_event, parse_control_event)
├── wire.py                   # Vendored canonical enums: ConversationEventType, GatewayEventType, RoomEventType
├── state_graph.py            # StateGraphClient, LiveFleetState, StateGraphSnapshot, ReasonHandle
├── interruption.py           # ProsodyInterruptionDetector, ProsodyInterruptionStream, NeuralAudioGate
├── room_tools.py             # RoomTools: participant RPC tool discovery (prosodyai.tools) & invocation
├── dialogue.py               # Typed DialoguePolicy, Rule, Condition, Entails, Established, Inject, Perform
├── directives.py             # Account directive & lexicon response models (ListDirectivesResponse)
├── audio_resample.py         # Audio frame resampling between LiveKit 48 kHz and gateway codec clock
├── simulation.py             # Simulation hooks for running DuplexModel against real-audio test harnesses
├── log.py                    # Package logger
└── version.py                # Dynamic package version
```

> `wire.py` is synced from `shared/` in the monorepo via `python3 ci/sync_wire.py`. Never edit vendored copies directly.

## Installation & Prerequisites

```bash
pip install livekit-plugins-prosodyai
```

- **Python**: `>= 3.10`
- **Core dependencies**: `livekit >= 1.2.1`, `livekit-agents >= 1.8.13` (provides `DuplexModel`), `pydantic >= 2.7`, `websockets >= 16`, `numpy >= 1.26`, `sphn >= 0.1.4`, `opentelemetry-api >= 1.30`.
- **Environment**:
  - `PROSODYAI_API_KEY` — organization API key (`psk_*`)
  - `PROSODYAI_API_URL` — optional gateway origin (defaults to `https://api.prosodyai.app`; WebSocket URL derived by `gateway_ws_url()`)

## Usage

### 1. Full-Duplex `AgentSession`

```python
from livekit.agents import Agent, AgentSession
from livekit.plugins import prosodyai

model = prosodyai.DuplexModel(
    voice="semplex",  # optional speech backend selector ("semplex" or signed call_binding)
    # api_key=..., base_url=..., call_binding=...
)
session = AgentSession(llm=model)

await session.start(
    room=ctx.room,
    agent=Agent(instructions="You are the support line for Acme."),
)
```

For signed room calls dispatched from ProsodyAI's control plane, pass `call_binding` from room dispatch metadata so the gateway binds the call to its tenant account, agent config, and speech backend automatically.

### 2. Mid-Utterance Steering & Tool Execution

Because a full-duplex model runs continuously on the audio clock rather than waiting for turn boundaries, steer it asynchronously via `think()` or `generate_reply()`:

```python
duplex = session.current_agent.duplex_session

duplex.think("The caller is a premium customer.")  # Intent.know (background context)
duplex.think(
    "Tell the caller their refund was approved.", say=True
)  # Intent.commentary (speak now)
```

Standard LiveKit `@function_tool` definitions on `Agent` are forwarded via `ToolsUpdate` and executed automatically when `ToolCall` arrives. For client-hosted browser/device tools over LiveKit RPC (`prosodyai.tools` manifest + `prosodyai.tool.<name>` handlers; compatible with `@prosodyai/sdk`'s `registerRoomTools`):

```python
from livekit.plugins.prosodyai import RoomTools

tools = RoomTools(ctx.room, bridge.send_control)
await tools.collect()  # once the gateway session is open
tools.observe(event)  # for every gateway event emitted by the bridge
```

### 3. Acoustic Events, Speaker Identity & Neural Interruption Gating

Subscribe on `DuplexModel` or `DuplexSession` for typed Pydantic event payloads:

| Event Enum | Key Payload Types | Meaning |
| --- | --- | --- |
| `RoomEventType.TRANSCRIPT` | `TranscriptEvent`, `TranscriptDelta`, `TranscriptRevisionEvent` | Caller & agent committed/revised words |
| `RoomEventType.IDENTITY` | `IdentityEvent`, `IdentityResolvedEvent`, `NewSpeakerEvent` | Session-local `speaker_id` committed to persistent `person_id` |
| `RoomEventType.MOMENT` | `MomentRecordEvent` | Committed turn joined to its acoustic state delta (`δ_t`) |
| `RoomEventType.AGENT_STATE` | `AgentStateEvent` | Agent speaking/listening state transitions |
| `GatewayEventType.*` | `SpeakerChangeEvent`, `SpeakerVerdictEvent`, `AgentToolStatusEvent` | Floor changes, lineage verdicts, and tool execution status |
| `ConversationEventType.*` | `TurnBoundaryEvent`, `BargeInEvent`, `StateDeltaEvent`, `EntitySpanEvent`, `IntonationPhraseEvent`, `ProminenceEvent` | Acoustic 80 ms frame-clock readouts from ProsodySSM |
| `SlotEventType.*` | `SlotAdmitted`, `SlotFirstAudio`, `SlotProsodyState`, `SlotStateGraph`, `ToolCall`, `ToolGate`, `ReasonDelta` | SemPlex speech slot lifecycle, prosody/state-graph updates, and async reasoner stream |

For acoustic barge-in and backchannel classification without heuristic RMS/VAD thresholds, compose `ProsodyInterruptionDetector` / `NeuralAudioGate` from `livekit.plugins.prosodyai.interruption`.

### 4. Account Dialogue Policies & Directives

`livekit.plugins.prosodyai.dialogue` and `directives` provide typed builders for account-level semantic policies compiled against the account lexicon (`GET /v1/accounts/{account}/directives` → `PUT /v1/accounts/{account}/policies/{id}`):

```python
from livekit.plugins.prosodyai.dialogue import (
    Action,
    Condition,
    Delivery,
    DialoguePolicy,
    Entails,
    Established,
    Inject,
    Perform,
    Realization,
    Requirement,
    Rule,
    Scope,
)
from livekit.plugins.prosodyai.directives import ListDirectivesResponse
```

Every `Rule` matches on semantic entailment (`Entails`) and establishes preconditions (`Established`) before permitting side-effecting `Perform(tool=...)` actions.

### 5. Live State Graph Client

`StateGraphClient` (`state_graph.py`) queries `LiveFleetState`, `StateGraphSnapshot`, and paginated `StateGraphTransitionsPage` from the gateway and wraps async reasoning tasks via `ReasonHandle`.

## Development & Verification

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

## License

MIT © [ProsodyAI](https://prosodyai.app)
