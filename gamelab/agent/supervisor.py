"""The Supervisor: runs an activity (a hunting command's body, the simulator's hunt) and handles how it ends, in one
place (`_after`). For now it runs one activity and returns (`run_once`: the dev commands of gamelab.__main__, and the
simulator's scenarios and harness), in place of behavior.retreat's on_alarm, by the user's decisions of 2026-11-16
(1: on the Lie Detector she retreats while its countdown runs, and nothing past it; 4: a stop sends its alert, then
finds her safety, then stops), in this order:
- the Lie Detector alarm first: on client.LieDetectorAlarm (with the refusal's payload if it carried one), or with the
  alarm up (`ports.alarm.info()`) whatever else ended the activity, her retreat is the Lie Detector's
  (behavior.retreat.retreat_to_safety by lie_detector_terms: her window as the player has it, by the form seen first,
  from the refusal's payload, else the alarm file's, polled for half a second at most: lie_detector_window); with no
  window known, none left or its test on screen, she stays and nothing is sent, the log saying which;
- on a stop (behavior.safety.HuntStop: the safety stop, out of darts or MP, a key check's or the stat window's stop, a
  stop asked for): the stop in capitals in the log ("<label>: <stop>. The hunt ends: <ends>") and its telemetry event,
  then whoever is at the PC paged at once, before her retreat (through the ports' notifier, on a thread of its own: the
  page never holds up her moves; its text says she's going to a safe place), then her retreat from it by its terms
  (behavior.retreat.why_of: a park's for a stop asked for) unless it's for later (the game away), and for a stop that
  keeps the rolling recording its last minutes kept after her retreat (control.alarm.keep_recent), the log saying where;
- what goes wrong in her retreat is logged ("retreat: failed (...)") and hides neither;
- how her retreat came out (behavior.retreat.Outcome, with its wall time and for whom) is `last_outcome`, and a park
  is wanted (`wanted_park`: WantedPark, for the guard) if she isn't there; `on_outcome` is told it too, when given.
  It writes no file: gamelab.__main__'s dev commands tell lab/parked.json and the guard's note through `on_outcome`
  (behavior.retreat.told) while the pet host's guard reads them; the simulator's hunts tell nothing;
then the pages are flushed (FLUSH_S at most) and the alarm or the stop goes on, raised again: gamelab.__main__'s
handlers and exit codes as before. What came of it (Done: her retreat, the recording kept, the end) is
`supervisor.done`, set before it's raised again. Anything else an activity raises goes on untouched, nothing done.

What it knows of the world outside the hunt is its ports' (agent.ports: LivePorts; the simulator's sim.fakes.SimPorts),
and her retreat asks them before it sends anything. It says nothing of its own: the lines above are said through the
activity's hunter's log.
"""

import dataclasses
import random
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
LIE_DETECTOR_BY = "the Lie Detector"  # for whom a retreat from the Lie Detector was (Outcome.by, WantedPark.by)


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
    """What an activity's end came to (Supervisor.done): her retreat (None: none was made, it failed, nothing was sent
    for it, or the activity ended by itself), what came of keeping the recording after a stop that keeps it (`kept`:
    what the log said; None: none), and the end itself (`end`: what its run returned, or what it raised, raised
    again)."""
    retreat: Retreat | None = None
    kept: str | None = None
    end: object = None


@dataclass(frozen=True)
class WantedPark:
    """A park wanted and not made (Supervisor.wanted_park, in place of lab/park_note.json): her retreat didn't get her
    to a safe place, or none was made. Why, in words (Outcome.said: how it came out); whether it's urgent (nobody's
    asking: a hunt that died); when it was wanted (wall time); and for whom her retreat was (Outcome.by: the Lie
    Detector, the stop)."""
    why: str
    urgent: bool
    t: float
    by: str


@dataclass
class Driver:
    """What her retreat drives her by (behavior.retreat.retreat_to_safety's `session`): the activity's hunter, the log
    and rng her trips go by (None: the hunter's log, the navigator's own rng), and the ports it asks first."""
    hunter: object
    log: Callable[[str], None] | None
    rng: random.Random | None
    ports: object


def outcome_of(out: Retreat | None) -> Outcome:
    """A retreat as its Outcome (behavior.retreat.retreat_to_safety's), `retreat` the whole record; None: none made."""
    if out is None:
        return Outcome(False, None, "no retreat", None)
    return Outcome(out.there(), out.place, out.result, out.took, out)


class Supervisor:
    """Runs an activity and handles its end (see the top). `ports`: what it knows of the world outside a hunt and
    whom it pages through (agent.ports.Ports). `on_outcome(outcome, by)`: how her retreat came out (`last_outcome`:
    an Outcome, its Retreat with it) and for whom ("the Lie Detector", the stop), told; None: nobody (no file).
    `settings` (gamelab.settings.Features), `agent` (the agent's own, not a dev command's) and `log` (its own lines) are
    the agent's loop's: run_once says nothing of its own."""

    def __init__(self, ports, settings=None, *, agent: bool = False,
                 on_outcome: Callable[[Outcome, str], None] | None = None, log: Callable[[str], None] = print):
        self.ports, self.settings, self.agent = ports, settings, agent
        self.on_outcome, self.log = on_outcome, log
        self.done: Done | None = None  # what the last activity's end came to (run_once)
        self.last_outcome: Outcome | None = None  # how her last retreat came out, with its wall time and for whom
        self.wanted_park: WantedPark | None = None  # the park wanted since, if her last retreat didn't get her there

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
        `self.done`, `last_outcome` and `wanted_park`."""
        h = activity.hunter
        say, done = h.log, Done(end=end)
        self.done = done
        driver = Driver(h, None, getattr(activity, "rng", None), self.ports)
        stop = end if isinstance(end, HuntStop) else None
        if stop is not None:
            say(f"{stop.label}: {stop}. The hunt ends: {stop.ends}")
            telemetry.emit("event", kind=stop.event, text=str(stop))
            if (page := stop.page()) is not None:  # first: on the notifier's thread, her retreat not held up by it
                try:
                    self.ports.notifier.page(*page, True, alert_of(stop))
                except Exception as e:  # (a page lost never keeps her from her retreat)
                    say(f"page: not sent ({type(e).__name__}: {e}): {page[0]}")
        outcome, by = None, LIE_DETECTOR_BY if stop is None else str(stop)
        try:
            # the alarm first, whatever ended it: her retreat the Lie Detector's, within her window, nothing past it
            if stop is None or self.ports.alarm.info() is not None:
                by = LIE_DETECTOR_BY
                outcome = self._lie_detector(driver, getattr(end, "alarm", None))
            elif not stop.later:
                outcome = retreats.retreat_to_safety(driver, retreats.why_of(stop))
        except Exception as e:  # the alarm or the stop is what the activity stops on
            say(f"retreat: failed ({type(e).__name__}: {e})")
            outcome = Outcome(False, None, "her retreat failed", None)  # (its words the log's alone)
        finally:
            self._came_out(outcome or outcome_of(None), by)
            if stop is not None and stop.keep_s:
                done.kept = alarm.keep_recent(stop.keep_s, stop.event.replace("_", "-"))
                say(f"{stop.label}: {done.kept}")

    @staticmethod
    def _lie_detector(driver: Driver, payload: dict | None) -> Outcome:
        """Her retreat from the Lie Detector, from its sighting, within her window as the player has it
        (behavior.retreat.lie_detector_window: from `payload`, the refusal's, else the alarm file's, polled for half a
        second at most): retreat_to_safety by lie_detector_terms. With no window known she stays where she is, nothing
        sent (fail closed, as the player has it: a countdown whose start isn't known has no known end); with none left,
        or its test on screen, retreat's away says so and sends nothing."""
        log, label = driver.hunter.log, retreats.LIE_DETECTOR.label
        got = retreats.lie_detector_window(payload)
        if got is None:
            log(f"{label}: the Lie Detector's window isn't known: she stays where she is")
            return outcome_of(Retreat(0.0, result="its window not known"))
        seen, window_s, form, closed = got
        if window_s > 0:  # (none: away says so, "too late", and why: a test seen first, or on screen now)
            log(f"{label}: her window is {window_s:g} s from the sighting, the {form or 'Lie Detector'} seen first")
        return retreats.retreat_to_safety(driver, retreats.lie_detector_terms(window_s, form, closed), None, since=seen)

    def _came_out(self, outcome: Outcome, by: str) -> None:
        """How her retreat came out (`outcome`), for whom (`by`): `done.retreat`, `last_outcome` with its wall time
        (the ports' clock), a WantedPark unless she's there (none then), and `on_outcome` told."""
        now = self.ports.clock.time()
        self.done.retreat = outcome.retreat
        self.last_outcome = dataclasses.replace(outcome, t=now, by=by)
        self.wanted_park = None if outcome.there else WantedPark(outcome.said(), False, now, by)
        if self.on_outcome is not None:
            self.on_outcome(self.last_outcome, by)
