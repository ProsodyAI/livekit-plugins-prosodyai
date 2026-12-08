from __future__ import annotations

import logging
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.alias_generators import to_camel

from .tracks import Intent, StateGraphDelta, StrEnum

logger = logging.getLogger(__name__)


class ClientControlType(StrEnum):
    """What a caller's agent sends on the control kind."""

    THOUGHT = "thought"
    TOOLS_UPDATE = "tools.update"
    TOOL_RESULT = "tool.result"


class ToolDefinition(BaseModel):
    """One function the agent can run, as it declares it."""

    name: str
    description: str = ""
    #: The arguments' JSON Schema, passed through to the deciding model.
    parameters: dict[str, Any] = Field(default_factory=dict)


class ThoughtWrite(BaseModel):
    """The agent tells the speech model something, now."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    type: Literal[ClientControlType.THOUGHT]
    #: The slot drops a thought whose id it already saw this session.
    id: Optional[str] = None
    text: str
    intent: Intent = Intent.KNOW
    #: Authoritative Merkle-UUIDv5 state root from the semantic HAMT graph.
    state_root: Optional[str] = None
    #: Prior Merkle-UUIDv5 root this thought was derived from (for stale-root fencing).
    parent_root: Optional[str] = None
    #: Compact O(Delta) datom diff summary attached by the semantic Director.
    graph_delta: Optional[StateGraphDelta] = None


class ToolsUpdate(BaseModel):
    """The tools the agent can run; replaces any earlier set."""

    type: Literal[ClientControlType.TOOLS_UPDATE]
    tools: list[ToolDefinition]


class ToolResult(BaseModel):
    """What a tool the gateway asked for returned."""

    type: Literal[ClientControlType.TOOL_RESULT]
    call_id: str
    output: str = ""
    error: Optional[str] = None


ClientControl = Union[ThoughtWrite, ToolsUpdate, ToolResult]
_CLIENT_CONTROL: TypeAdapter[ClientControl] = TypeAdapter(
    Annotated[ClientControl, Field(discriminator="type")]
)


def parse_client_control(body: bytes) -> Optional[ClientControl]:
    """The control message a frame body holds, or None for one that is not."""
    try:
        return _CLIENT_CONTROL.validate_json(body)
    except ValidationError as exc:
        logger.warning("unreadable control frame: %s", exc.errors()[0]["msg"])
        return None
