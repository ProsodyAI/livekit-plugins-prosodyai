from __future__ import annotations

import logging
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.alias_generators import to_camel

from .tracks import Intent, StateGraphDelta, StrEnum

logger = logging.getLogger(__name__)


class ClientControlType(StrEnum):
    THOUGHT = "thought"
    TOOLS_UPDATE = "tools.update"
    TOOL_RESULT = "tool.result"


class ToolDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ThoughtWrite(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    type: Literal[ClientControlType.THOUGHT]
    id: str | None = None
    text: str
    intent: Intent = Intent.KNOW
    state_root: str | None = None
    parent_root: str | None = None
    graph_delta: StateGraphDelta | None = None
    transition_frame: dict[str, Any] | None = None


class ToolsUpdate(BaseModel):
    type: Literal[ClientControlType.TOOLS_UPDATE]
    tools: list[ToolDefinition]


class ToolResult(BaseModel):
    type: Literal[ClientControlType.TOOL_RESULT]
    call_id: str
    output: str = ""
    error: str | None = None


ClientControl = Union[ThoughtWrite, ToolsUpdate, ToolResult]
_CLIENT_CONTROL: TypeAdapter[ClientControl] = TypeAdapter(
    Annotated[ClientControl, Field(discriminator="type")]
)


def parse_client_control(body: bytes) -> ClientControl | None:
    try:
        return _CLIENT_CONTROL.validate_json(body)
    except ValidationError as exc:
        logger.warning("unreadable control frame: %s", exc.errors()[0]["msg"])
        return None
