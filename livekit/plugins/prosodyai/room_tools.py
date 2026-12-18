from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError

from livekit import rtc

from .events import AgentToolStatusEvent, GatewayEvent, ToolCall
from .thinking import ToolDefinition, ToolResult, ToolsUpdate
from .wire import ToolCallStatus

logger = logging.getLogger(__name__)

ROOM_TOOLS_METHOD = "prosodyai.tools"
ROOM_TOOL_METHOD_PREFIX = "prosodyai.tool."
ROOM_TOOL_PAGE_METHOD = "prosodyai.tool_page"
ROOM_TOOL_MAX_PAGES = 32
MANIFEST_TIMEOUT_S = 10.0
TOOL_CALL_TIMEOUT_S = 30.0
UNSUPPORTED_RETRY_S = 0.2

SendControl = Callable[[BaseModel], Awaitable[None]]
OnInstructions = Callable[[str], Awaitable[None]]


def room_tool_method(name: str) -> str:
    return f"{ROOM_TOOL_METHOD_PREFIX}{name}"


class RoomToolManifest(BaseModel):
    tools: list[ToolDefinition] = Field(default_factory=list)
    instructions: Optional[str] = None
    instructions_chunk: Optional[str] = None
    next_cursor: Optional[str] = None


class RoomToolReply(BaseModel):
    output: Optional[str] = None
    error: Optional[str] = None
    next_cursor: Optional[str] = None


class RoomTools:
    """The tools the room's participants offer the agent, and the loop that runs them.

    Each participant is asked ``prosodyai.tools`` (following ``next_cursor`` pagination)
    and its manifest is forwarded to the gateway as the call's tool set. When the
    gateway's thinking track or speech slot starts a call, the tool runs on the
    participant that declared it over ``prosodyai.tool.<name>`` (reassembling
    ``prosodyai.tool_page`` chunks when paginated), and the reply goes back as the
    tool's result.
    """

    def __init__(
        self,
        room: rtc.Room,
        send_control: SendControl,
        *,
        on_instructions: Optional[OnInstructions] = None,
        manifest_timeout_s: float = MANIFEST_TIMEOUT_S,
        call_timeout_s: float = TOOL_CALL_TIMEOUT_S,
    ) -> None:
        self._room = room
        self._send = send_control
        self._on_instructions = on_instructions
        self._manifest_timeout_s = manifest_timeout_s
        self._call_timeout_s = call_timeout_s
        self._owners: dict[str, str] = {}
        self._definitions: dict[str, ToolDefinition] = {}
        self._instructions_by_participant: dict[str, str] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def tools(self) -> list[ToolDefinition]:
        return list(self._definitions.values())

    @property
    def instructions(self) -> Optional[str]:
        values = [v for v in self._instructions_by_participant.values() if v]
        return values[-1] if values else None

    def owner(self, name: str) -> Optional[str]:
        return self._owners.get(name)

    async def collect(self) -> None:
        for identity in list(self._room.remote_participants):
            await self.declare(identity)

    async def _fetch_manifest_page(
        self, identity: str, cursor: Optional[str]
    ) -> Optional[RoomToolManifest]:
        payload = "{}" if cursor is None else json.dumps({"cursor": cursor}, separators=(",", ":"))
        for attempt in range(2):
            try:
                raw = await self._room.local_participant.perform_rpc(
                    destination_identity=identity,
                    method=ROOM_TOOLS_METHOD,
                    payload=payload,
                    response_timeout=self._manifest_timeout_s,
                )
            except rtc.RpcError as exc:
                if exc.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD:
                    if attempt == 0 and cursor is None:
                        await asyncio.sleep(UNSUPPORTED_RETRY_S)
                        continue
                    return None
                logger.warning("tool manifest from %s failed: %s", identity, exc.message)
                return None
            try:
                return RoomToolManifest.model_validate_json(raw)
            except ValidationError as exc:
                logger.warning(
                    "tool manifest from %s unreadable: %s", identity, exc.errors()[0]["msg"]
                )
                return None
        return None

    async def declare(self, identity: str) -> None:
        participant = self._room.remote_participants.get(identity)
        if participant is not None and getattr(participant, "kind", None) in (
            rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
            rtc.ParticipantKind.PARTICIPANT_KIND_AGENT,
        ):
            return
        collected_tools: list[ToolDefinition] = []
        instruction_parts: list[str] = []
        cursor: Optional[str] = None
        for _ in range(ROOM_TOOL_MAX_PAGES):
            manifest = await self._fetch_manifest_page(identity, cursor)
            if manifest is None:
                return
            collected_tools.extend(manifest.tools)
            if manifest.instructions_chunk is not None:
                instruction_parts.append(manifest.instructions_chunk)
            elif manifest.instructions is not None:
                instruction_parts.append(manifest.instructions)
            next_cursor = (manifest.next_cursor or "").strip() or None
            if next_cursor is None:
                break
            cursor = next_cursor
        self._drop(identity)
        for tool in collected_tools:
            self._owners[tool.name] = identity
            self._definitions[tool.name] = tool
        participant_instructions = "".join(instruction_parts).strip()
        if participant_instructions:
            self._instructions_by_participant[identity] = participant_instructions
            if self._on_instructions is not None:
                await self._on_instructions(participant_instructions)
        logger.info("tools declared by %s: %s", identity, [tool.name for tool in collected_tools])
        await self._announce()

    async def forget(self, identity: str) -> None:
        if self._drop(identity):
            await self._announce()

    def _drop(self, identity: str) -> bool:
        self._instructions_by_participant.pop(identity, None)
        gone = [name for name, owner in self._owners.items() if owner == identity]
        for name in gone:
            del self._owners[name]
            del self._definitions[name]
        return bool(gone)

    async def _announce(self) -> None:
        await self._send(ToolsUpdate(tools=self.tools))

    def observe(self, event: GatewayEvent) -> None:
        if isinstance(event, AgentToolStatusEvent) and event.status == ToolCallStatus.STARTED:
            call_id, name, arguments = event.call_id, event.name, dict(event.arguments)
        elif isinstance(event, ToolCall):
            call_id, name, arguments = event.call, event.tool, dict(event.arguments)
        else:
            return
        task = asyncio.create_task(
            self.run(call_id, name, arguments),
            name=f"room-tool-{call_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def run(self, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        owner = self._owners.get(name)
        if owner is None:
            await self._result(call_id, error=f"no participant on the call offers {name}")
            return
        try:
            raw = await self._room.local_participant.perform_rpc(
                destination_identity=owner,
                method=room_tool_method(name),
                payload=json.dumps(arguments, separators=(",", ":")),
                response_timeout=self._call_timeout_s,
            )
        except rtc.RpcError as exc:
            await self._result(call_id, error=exc.message or f"{name} failed ({exc.code})")
            return
        try:
            reply = RoomToolReply.model_validate_json(raw)
        except ValidationError:
            reply = RoomToolReply(error=f"{name} answered with something that is not a tool reply")
        if reply.error is not None:
            await self._result(call_id, error=reply.error)
            return
        output_parts = [reply.output or ""]
        cursor = (reply.next_cursor or "").strip() or None
        for _ in range(1, ROOM_TOOL_MAX_PAGES):
            if cursor is None:
                break
            try:
                page_raw = await self._room.local_participant.perform_rpc(
                    destination_identity=owner,
                    method=ROOM_TOOL_PAGE_METHOD,
                    payload=json.dumps({"cursor": cursor}, separators=(",", ":")),
                    response_timeout=self._call_timeout_s,
                )
            except rtc.RpcError as exc:
                await self._result(call_id, error=exc.message or f"{name} page failed ({exc.code})")
                return
            try:
                page_reply = RoomToolReply.model_validate_json(page_raw)
            except ValidationError:
                await self._result(call_id, error=f"{name} answered with an invalid tool page")
                return
            if page_reply.error is not None:
                await self._result(call_id, error=page_reply.error)
                return
            output_parts.append(page_reply.output or "")
            cursor = (page_reply.next_cursor or "").strip() or None
        await self._result(call_id, output="".join(output_parts))

    async def _result(self, call_id: str, *, output: str = "", error: Optional[str] = None) -> None:
        await self._send(ToolResult(call_id=call_id, output=output, error=error))

    async def aclose(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
