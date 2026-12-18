import logging
from abc import ABC, abstractmethod
from typing import Annotated, Any, ClassVar, Literal, Protocol, TypeVar, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from pydantic.alias_generators import to_camel

from .tracks import HamtTransitionFrame, Intent, StateGraphDelta

logger = logging.getLogger(__name__)
T_co = TypeVar("T_co", covariant=True)


class ToolDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    execution_mode: Literal["sync", "async"] = "sync"
    timeout_ms: int | None = None
    uninterruptible: bool = False
    can_run_during_user_speech: bool = False


class ThinkingCommand(BaseModel, ABC):
    """Polymorphic client -> slot thinking/tool control command."""

    WIRE_TYPE: ClassVar[str]

    @property
    def wire_type(self) -> str:
        return type(self).WIRE_TYPE

    @abstractmethod
    def dispatch_command(self, handler: "ThinkingCommandHandler[T_co]") -> T_co: ...


class ThoughtWrite(ThinkingCommand):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    WIRE_TYPE: ClassVar[str] = "thought"
    type: Literal["thought"] = "thought"
    id: str | None = None
    text: str = ""
    intent: Intent = Intent.KNOW
    interruptible: bool = True
    state_root: str | None = None
    parent_root: str | None = None
    graph_delta: StateGraphDelta | None = None
    transition_frame: HamtTransitionFrame | None = None

    @model_validator(mode="after")
    def _validate_merkle_hamt(self) -> "ThoughtWrite":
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

    def dispatch_command(self, handler: "ThinkingCommandHandler[T_co]") -> T_co:
        return handler.on_thought_write(self)


class ToolsUpdate(ThinkingCommand):
    WIRE_TYPE: ClassVar[str] = "tools.update"
    type: Literal["tools.update"] = "tools.update"
    tools: list[ToolDefinition]

    def dispatch_command(self, handler: "ThinkingCommandHandler[T_co]") -> T_co:
        return handler.on_tools_update(self)


class ToolResult(ThinkingCommand):
    WIRE_TYPE: ClassVar[str] = "tool.result"
    type: Literal["tool.result"] = "tool.result"
    call_id: str
    output: str = ""
    error: str | None = None

    def dispatch_command(self, handler: "ThinkingCommandHandler[T_co]") -> T_co:
        return handler.on_tool_result(self)


class ThinkingCommandHandler(Protocol[T_co]):
    def on_thought_write(self, command: ThoughtWrite) -> T_co: ...
    def on_tools_update(self, command: ToolsUpdate) -> T_co: ...
    def on_tool_result(self, command: ToolResult) -> T_co: ...


ClientControl = Annotated[
    Union[ThoughtWrite, ToolsUpdate, ToolResult], Field(discriminator="type")
]
_CLIENT_CONTROL: TypeAdapter[ClientControl] = TypeAdapter(ClientControl)


def parse_client_control(body: bytes) -> ClientControl | None:
    try:
        return _CLIENT_CONTROL.validate_json(body)
    except ValidationError as exc:
        logger.warning("unreadable control frame: %s", exc.errors()[0]["msg"])
        return None
