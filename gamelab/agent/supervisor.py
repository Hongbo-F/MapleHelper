"""The Supervisor: runs an activity (a hunting command's body, the simulator's hunt) and handles how it ends, in one
place (`_after`). For now it runs one activity and returns (`run_once`: the dev commands of gamelab.__main__, and the
simulator's scenarios and harness), in place of behavior.retreat's on_alarm, doing exactly what that did, in its order
(the golden traces, unchanged, are the proof):
- on the Lie Detector alarm (client.LieDetectorAlarm, with the refusal's payload if it carried one): her retreat
  (behavior.retreat.retreat: within the player's window, by the form seen first), and how it came out told
  (`on_outcome`; by default behavior.retreat.told: lab/parked.json, and a note for the guard if she isn't there);
- on a stop (behavior.safety.HuntStop: the safety stop, out of darts or MP, a key check's or the stat window's stop, a
  stop asked for): the stop in capitals in the log ("<label>: <stop>. The hunt ends: <ends>") and its telemetry event,
  her retreat from it (behavior.retreat.why_of: a park's terms for a stop asked for) unless it's for later (the game
  away), how it came out told, whoever is at the PC paged once her retreat is over (her moves first; through the
  ports' notifier), and for a stop that keeps the rolling recording its last minutes kept (control.alarm.keep_recent),
  the log saying where;
- what goes wrong in her retreat is logged ("retreat: failed (...)") and hides neither;
then the pages are flushed (FLUSH_S at most) and the alarm or the stop goes on, raised again: gamelab.__main__'s
handlers and exit codes as before. What came of it (Done: her retreat, the recording kept, the end) is
`supervisor.done`, set before it's raised again. Anything else an activity raises goes on untouched, nothing done.

What it knows of the world outside the hunt is its ports' (agent.ports: LivePorts; the simulator's sim.fakes.SimPorts).
It says nothing of its own: the lines above are said through the activity's hunter's log, as they were before.
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .. import telemetry
from ..behavior import retreat as retreats
from ..behavior.retreat import Outcome, Retreat
from ..behavior.safety import HuntStop
from ..control import alarm, client

FLUSH_S = 10.0  # s an activity's end waits for its pages to go before it goes on (control.alarm.page beeps 1.2 s)
# Each stop's page's kind of alert (gamelab.settings.Alerts, [alerts]), by its telemetry event; any other stop's is
# "hunt_stop" (out of darts, out of MP, too strong, her HP number not read)
ALERT_OF = {"safety_stop": "safety_stop", "key_check_stop": "key_check", "stat_window_stop": "stat_window"}


def alert_of(stop: HuntStop) -> str:
    """The kind of alert `stop`'s page is (ALERT_OF)."""
    return ALERT_OF.get(stop.event, "hunt_stop")


class Activity(Protocol):
    """What the Supervisor runs: `run()` (what it returns is the activity's end; what it raises ends it too), with the
    `hunter` that knows her map (its senses, danger model, actions and log: her retreat's), its telemetry command's
    `name` (tour, hunt-kill, hunt-clear, nav, nav-walk, nav-park), whether she's to be parked at its time up
    (`parks_at_end`: a hunt session's segment; an activity that parks her does so itself), and the `rng` her retreat's
    trips go by (None: the navigator's own)."""
    name: str
    hunter: object
    parks_at_end: bool
    rng: random.Random | None

    def run(self) -> object: ...


@dataclass
class FnActivity:
    """An Activity that runs `fn()`: a dev command's body, a scenario's hunt."""
    name: str
    hunter: object
    fn: Callable[[], object]
    parks_at_end: bool = False
    rng: random.Random | None = None

    def run(self) -> object:
        return self.fn()


@dataclass
class Done:
    """What an activity's end came to (Supervisor.done): her retreat (None: none was made, it failed, or the activity
    ended by itself), what came of keeping the recording after a stop that keeps it (`kept`: what the log said; None:
    none), and the end itself (`end`: what its run returned, or what it raised, raised again)."""
    retreat: Retreat | None = None
    kept: str | None = None
    end: object = None


def outcome_of(out: Retreat | None) -> Outcome:
    """A retreat as its Outcome (behavior.retreat.retreat_to_safety's), `retreat` the whole record; None: none made."""
    if out is None:
        return Outcome(False, None, "no retreat", None)
    return Outcome(out.there(), out.place, out.result, out.took, out)


class Supervisor:
    """Runs an activity and handles its end (see the top). `ports`: what it knows of the world outside a hunt and
    whom it pages through (agent.ports.Ports). `on_outcome(outcome, by)`: how her retreat came out (an Outcome, its
    Retreat with it) and for whom ("the Lie Detector", the stop), told; None: behavior.retreat.told (lab/parked.json),
    as before. `settings` (gamelab.settings.Features), `agent` (the agent's own, not a dev command's) and `log` (its
    own lines) are the agent's loop's: run_once says nothing of its own."""

    def __init__(self, ports, settings=None, *, agent: bool = False,
                 on_outcome: Callable[[Outcome, str], None] | None = None, log: Callable[[str], None] = print):
        self.ports, self.settings, self.agent = ports, settings, agent
        self.on_outcome, self.log = on_outcome, log
        self.done: Done | None = None  # what the last activity's end came to (run_once)

    def run_once(self, activity: Activity) -> Done:
        """Run `activity`, and its end (`_after`): what came of it is `self.done`, and returned; the Lie Detector alarm
        or a stop that ended it is raised again once it's handled (`self.done` set before), anything else it raises as
        it came. Its hunter is stoppable meanwhile (`gamelab stop`: Hunter._stop_now), as before."""
        activity.hunter.stoppable = True
        self.done = None
        try:
            end = activity.run()
        except (client.LieDetectorAlarm, HuntStop) as e:
            try:
                self._after(e, activity)
            finally:
                self.ports.notifier.flush(FLUSH_S)
            raise
        self.done = Done(end=end)
        return self.done

    def _after(self, end: BaseException, activity: Activity) -> None:
        """An activity's end by the Lie Detector alarm or a stop (`end`), handled as the top says, what came of it in
        `self.done`."""
        h, rng = activity.hunter, getattr(activity, "rng", None)
        done = self.done = Done(end=end)
        if isinstance(end, client.LieDetectorAlarm):
            try:  # (her window from the refusal's payload, if it carried one: the alarm file may not be written yet)
                done.retreat = retreats.retreat(h, None, rng, alarm=getattr(end, "alarm", None))
            except Exception as e:  # the alarm is what the activity stops on
                h.log(f"retreat: failed ({type(e).__name__}: {e})")
            finally:
                self._told(done.retreat, "the Lie Detector")
            return
        say = h.log
        say(f"{end.label}: {end}. The hunt ends: {end.ends}")
        telemetry.emit("event", kind=end.event, text=str(end))
        try:
            if not end.later:
                done.retreat = retreats.away(h, time.monotonic(), retreats.why_of(end), None, rng)
        except Exception as e:  # the stop is what the activity stops on
            say(f"retreat: failed ({type(e).__name__}: {e})")
        finally:
            self._told(done.retreat, str(end))
            if (page := end.page()) is not None:
                self.ports.notifier.page(*page, True, alert_of(end))
            if end.keep_s:
                done.kept = alarm.keep_recent(end.keep_s, end.event.replace("_", "-"))
                say(f"{end.label}: {done.kept}")

    def _told(self, out: Retreat | None, by: str) -> None:
        """How her retreat came out (`out`; None: none), for whoever asked: `on_outcome`, or behavior.retreat.told."""
        if self.on_outcome is None:
            retreats.told(out, by)
        else:
            self.on_outcome(outcome_of(out), by)
