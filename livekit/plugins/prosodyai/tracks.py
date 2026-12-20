"""Tracks: what a full-duplex session is made of, and how stages compose over them."""

from __future__ import annotations

import sys
import threading
from typing import Any, Mapping, Protocol, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


class Track(StrEnum):
    LISTENING = "listening"
    SPEAKING = "speaking"
    THINKING = "thinking"


class Intent(StrEnum):
    INSTRUCTIONS = "instructions"
    KNOW = "know"
    COMMENTARY = "commentary"
    SAY = "say"


class StateGraphDelta(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)

    before_root: str
    after_root: str
    added_datoms: tuple[str, ...] = ()
    removed_datoms: tuple[str, ...] = ()
    changed_datoms: tuple[str, ...] = ()
    referents_changed: int = 0
    commitments_changed: int = 0
    tasks_changed: int = 0


class HamtTopology(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, frozen=True, extra="ignore"
    )

    root_bitmap: int = 0
    level_bitmaps: tuple[int, int, int, int] = (0, 0, 0, 0)
    branches: int = 0
    leaves: int = 0
    max_depth: int = 0


class HamtDatomDelta(BaseModel):
    """One `O(Delta)` datom transition carrying pure structural UUIDv5s and 32-bit HAMT path bitmaps."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, frozen=True, extra="ignore"
    )

    added: bool
    id: UUID
    entity: UUID
    attribute: UUID
    value: UUID
    witness: UUID
    path_bitmaps: tuple[int, int, int, int] = (0, 0, 0, 0)
    event_ms: int = 0
    know_ms: int = 0


class HamtTransitionFrame(BaseModel):
    """Exact Rust-emitted 32-way Merkle `UuidHamt` transition frame for `Intent.KNOW`."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, frozen=True, extra="ignore"
    )

    seq: int = 0
    before_root: UUID = UUID(int=0)
    after_root: UUID = UUID(int=0)
    datom_root_bitmap: int = 0
    entity_root_bitmap: int = 0
    attr_root_bitmap: int = 0
    ref_root_bitmap: int = 0
    level_bitmaps: tuple[int, int, int, int] = (0, 0, 0, 0)
    topology: HamtTopology = HamtTopology()
    deltas: tuple[HamtDatomDelta, ...] = ()


class Thought(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: str
    text: str = ""
    intent: Intent = Intent.KNOW
    id: str | None = None
    interruptible: bool = True
    state_root: str | None = None
    parent_root: str | None = None
    graph_delta: StateGraphDelta | None = None
    transition_frame: HamtTransitionFrame | None = None


Frame = Mapping[Track, Any]


class Stage(Protocol):
    reads: frozenset[Track]
    writes: frozenset[Track]

    def start(self, slot: int) -> None: ...
    def end(self, slot: int) -> None: ...
    def step(self, frames: Sequence[Frame | None]) -> Sequence[Frame | None]: ...


class ScoreError(ValueError):
    """Stages that cannot be composed: something is read that nothing provides."""


class Score:
    """Stages composed by dataflow into one component."""

    def __init__(self, *stages: Stage, inputs: frozenset[Track]) -> None:
        self._inputs = inputs
        self._order = _ordered(stages, inputs)

    @property
    def order(self) -> tuple[Stage, ...]:
        return self._order

    def seat(self, slot: int, tenant: str) -> None:
        for stage in self._order:
            if (seat := getattr(stage, "seat", None)) is not None:
                seat(slot, tenant)

    def start(self, slot: int) -> None:
        for stage in self._order:
            stage.start(slot)

    def end(self, slot: int) -> None:
        for stage in self._order:
            stage.end(slot)

    def step(self, frames: Sequence[Frame | None]) -> list[dict[Track, Any] | None]:
        rows: list[dict[Track, Any] | None] = [None if f is None else dict(f) for f in frames]
        for stage in self._order:
            given = [
                {t: r[t] for t in stage.reads}
                if r is not None and stage.reads <= r.keys()
                else None
                for r in rows
            ]
            if not any(f is not None for f in given):
                continue
            for row, out in zip(rows, stage.step(given), strict=True):
                if row is None or out is None:
                    continue
                for track, value in out.items():
                    row[track] = (*row.get(track, ()), *value) if track is Track.THINKING else value
        return rows


def _ordered(stages: Sequence[Stage], inputs: frozenset[Track]) -> tuple[Stage, ...]:
    single_writer: dict[Track, Stage] = {}
    for stage in stages:
        for track in stage.writes - {Track.THINKING}:
            if track in inputs or track in single_writer:
                raise ScoreError(f"{track.value} has more than one source")
            single_writer[track] = stage
    available = set(inputs)
    pending = list(stages)
    ordered: list[Stage] = []
    while pending:
        ready = [
            s
            for s in pending
            if (s.reads - {Track.THINKING}) <= available
            and (
                Track.THINKING not in s.reads
                or not any(
                    Track.THINKING in other.writes
                    for other in pending
                    if other is not s and Track.THINKING not in other.reads
                )
            )
        ]
        if not ready:
            missing = sorted(
                t.value for s in pending for t in s.reads - available - {Track.THINKING}
            )
            raise ScoreError(f"nothing provides: {', '.join(missing) or 'a thinking order'}")
        for stage in ready:
            ordered.append(stage)
            pending.remove(stage)
            available |= stage.writes
    return tuple(ordered)


class ThinkingTrack:
    """Thread-safe queue of external thoughts awaiting the next frame pass."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiting: list[Thought] = []

    def write(self, thought: Thought) -> None:
        with self._lock:
            self._waiting.append(thought)

    def take(self) -> tuple[Thought, ...]:
        with self._lock:
            taken, self._waiting = tuple(self._waiting), []
        return taken
