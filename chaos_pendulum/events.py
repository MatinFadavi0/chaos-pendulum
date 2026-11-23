"""Input events, independent of where they come from.

The app consumes these from the mouse/keyboard and from any number of external
sources (e.g. a webcam hand tracker). Positions are normalized window coordinates:
``(0, 0)`` is the top-left corner and ``(1, 1)`` the bottom-right, which is also what
MediaPipe landmarks use, so a hand tracker can forward them directly.

This module has no pygame dependency, so external producers can import it freely.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterable, Protocol


@dataclass(frozen=True)
class Grab:
    """Pick up the nearest bob, if one is within reach of ``(x, y)``."""

    x: float
    y: float


@dataclass(frozen=True)
class Move:
    """Move the held bob towards ``(x, y)``. Ignored when nothing is held."""

    x: float
    y: float


@dataclass(frozen=True)
class Release:
    """Let go of the held bob, flinging it with its recent velocity."""


@dataclass(frozen=True)
class SpawnButterfly:
    """Switch to butterfly mode with ``n`` pendulums (default from config)."""

    n: int | None = None


class Action(Enum):
    """Discrete commands, normally bound to keys."""

    PAUSE = auto()
    RESET = auto()
    TOGGLE_TRAIL = auto()
    FASTER = auto()
    SLOWER = auto()
    NEXT_GRAVITY = auto()
    SCREENSHOT = auto()
    TOGGLE_HUD = auto()
    TOGGLE_BUTTERFLY = auto()
    TOGGLE_MAP = auto()
    SINGLE = auto()
    TOGGLE_PLOTS = auto()
    CLEAR_PLOT = auto()
    TOGGLE_GHOST = auto()
    SWITCH_MAP = auto()
    TOGGLE_CHAIN = auto()
    MORE_LINKS = auto()
    FEWER_LINKS = auto()
    QUIT = auto()


Event = Grab | Move | Release | SpawnButterfly | Action


class InputSource(Protocol):
    """Anything the app can poll once per frame for new events."""

    def poll(self) -> Iterable[Event]: ...


class EventQueue:
    """Thread-safe source: producers on any thread call ``post``, the app drains it each frame."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Event] = queue.SimpleQueue()

    def post(self, event: Event) -> None:
        self._queue.put(event)

    def poll(self) -> list[Event]:
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                return events
