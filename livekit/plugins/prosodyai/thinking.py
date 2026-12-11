from __future__ import annotations

import logging
from typing import Annotated, Any, Literal, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from pydantic.alias_generators import to_camel

from .tracks import HamtTransitionFrame, Intent, StateGraphDelta, StrEnum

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
    text: str = ""
    intent: Intent = Intent.KNOW
    state_root: str | None = None
    parent_root: str | None = None
    graph_delta: StateGraphDelta | None = None
    transition_frame: HamtTransitionFrame | None = None

    @model_validator(mode="after")
    def _validate_merkle_hamt(self) -> ThoughtWrite:
        if self.transition_frame is not None:
            after_root = str(self.transition_frame.after_root)
            if self.state_root is None:
                self.state_root = after_root
            elif self.state_root != after_root:
                raise ValueError(
                    f"state_root ({self.state_root}) does not match transition_frame.after_root ({after_root})"
                )
            if self.parent_root is None and self.transition_frame.before_root != UUID(int=0):
                self.parent_root = str(self.transition_frame.before_root)
        return self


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
