"""The agent's states (the plan's S1 table): what it's doing (State), why it's halted (Halt), and a snapshot of it for
whoever asks how it is (Snapshot). Nothing here does anything."""

import enum
from dataclasses import dataclass


class State(enum.Enum):
    """What the agent is doing: waiting for the game (WAITING), between hunts (IDLE), hunting (HUNTING: a hunt's
    segment), parking her (PARKING), retreating from the Lie Detector (RETREATING), or halted (HALTED: nothing that
    sends input runs; Halt says why)."""
    WAITING = "waiting"
    IDLE = "idle"
    HUNTING = "hunting"
    PARKING = "parking"
    RETREATING = "retreating"
    HALTED = "halted"


class Halt(enum.Enum):
    """Why the agent is halted: the Lie Detector's alarm is up (until it clears), a Truth Booth (until it's cleared and
    her map confirmed), or an error it can't go on from (until it's told to)."""
    LIE_DETECTOR = "lie detector"
    TRUTH_BOOTH = "truth booth"
    ERROR = "error"


@dataclass(frozen=True)
class Snapshot:
    """The agent at a moment: its state and why it's halted (None: it isn't), its hunt's summary, how her last park or
    retreat came out, the park it wants, the guard's mode, and the Lie Detector alarm's record (None: not up)."""
    state: State
    halt: Halt | None = None
    session: dict | None = None
    last_outcome: str | None = None
    wanted_park: dict | None = None
    guard_mode: str | None = None
    alarm: dict | None = None
