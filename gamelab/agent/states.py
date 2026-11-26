"""The agent's states (the plan's S1 table): what it's doing (State), why it's halted (Halt), the park it wants
(WantedPark), a snapshot of it for whoever asks how it is (Snapshot), and a command's answer (Reply: here, not in
agent.supervisor, so `ctl` and `stop-player`, its control pipe's clients, load none of the stack). Nothing here does
anything."""

import enum
from dataclasses import dataclass, field


class State(enum.Enum):
    """What the agent is doing: waiting for the game (WAITING), between hunts (IDLE), hunting (HUNTING: a hunt's
    segment), parking her (PARKING), retreating from the Lie Detector (RETREATING), or halted (HALTED: nothing of the
    agent's that sends input runs, but for the window fix's Alt+Enter twice in a Lie Detector's pass dialog's wait, its
    look not known with the game in front at another client size, by the fix's own gate: agent.supervisor's
    `dialog_unseen`, `_quit_fix`; Halt says why)."""
    WAITING = "waiting"
    IDLE = "idle"
    HUNTING = "hunting"
    PARKING = "parking"
    RETREATING = "retreating"
    HALTED = "halted"


class Halt(enum.Enum):
    """Why the agent is halted: the Lie Detector's alarm is up (until it clears), a Truth Booth (until it's cleared and
    her map confirmed), an error it can't go on from (until it's told to), or stopped by hand (the hard stop: `ctl stop
    --now`, `stop-player`, a lab/STOP the agent didn't write; until `ctl resume`)."""
    LIE_DETECTOR = "lie detector"
    TRUTH_BOOTH = "truth booth"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass(frozen=True)
class WantedPark:
    """A park wanted and not made (the Supervisor's wanted_park, in place of lab/park_note.json): her retreat didn't get
    her to a safe place, or none was made. Why, in words (Outcome.said: how it came out); whether it's urgent (nobody's
    asking: a hunt that died); when it was wanted (wall time); and for whom her retreat was (Outcome.by: the stop, the
    guard; one from the Lie Detector "lie detector", one spelling whichever way it came), or who wants it ("lie
    detector" after one, "crash" for an agent that died)."""
    why: str
    urgent: bool
    t: float
    by: str


@dataclass(frozen=True)
class Snapshot:
    """The agent at a moment: its state and why it's halted (None: it isn't), its hunt's summary, how her last park or
    retreat came out, the park it wants, the guard's mode, the Lie Detector alarm's record (None: not up), the map it
    watches, why it waits, is halted or its hunt stands still (in words: "waiting for the game (...)"), what runs
    (an activity's telemetry name), its care features' statuses by name (agent.care: the guard, her pet, her vitals,
    the window fix; None: none), how its last hunt session ended (`last_hunt`: its count among the sessions this agent
    ran, `n`, why it's over and the exit code `tour --loop` had for that end, `exit`: `ctl hunt --wait`'s; None: none
    yet), whether a hunt asked for while the game was away waits for it (`hunt_asked`: until its session is known as
    running, `session`, or it's refused; never neither as it starts), and what a `ctl stop --quit` or `run --restart`
    taken and not answered yet waits on, in words (`quit`; None: none waits)."""
    state: State
    halt: Halt | None = None
    session: dict | None = None
    last_outcome: str | None = None
    wanted_park: dict | None = None
    guard_mode: str | None = None
    alarm: dict | None = None
    map: int | None = None
    why: str | None = None
    activity: str | None = None
    care: dict | None = None
    last_hunt: dict | None = None
    hunt_asked: bool = False
    quit: str | None = None

    def as_dict(self) -> dict:
        """Plain JSON data (`ctl status`): the state and the halt by their values."""
        return {"state": self.state.value, "halt": None if self.halt is None else self.halt.value,
                "session": self.session, "last_outcome": self.last_outcome, "wanted_park": self.wanted_park,
                "guard_mode": self.guard_mode, "alarm": self.alarm, "map": self.map, "why": self.why,
                "activity": self.activity, "care": self.care, "last_hunt": self.last_hunt,
                "hunt_asked": self.hunt_asked, "quit": self.quit}


@dataclass(frozen=True)
class Reply:
    """A command's answer: whether it did what was asked (`ctl` exits 0 or 1 by it), in words, and the status
    (`Status`: Snapshot.as_dict; the agent's process's, agent.main.Agent.status). A hunt's that leaves it standing
    (taken: running, waiting for the game, or its stack still being built past the reply's time, not ok then) carries
    the number its session has, or gets once it starts (`hunt`: the snapshot's last_hunt `n` at its end), which `ctl
    hunt --wait` and `tour --loop` follow; a hunt's reply with none leaves no hunt standing. (`hunt` isn't compared:
    two replies are the same answer by what they say.)"""
    ok: bool
    said: str
    status: dict | None = None
    hunt: int | None = field(default=None, compare=False)
