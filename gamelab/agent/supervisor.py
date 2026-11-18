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

A hunt session (agent.session.HuntSession: `ctl hunt`'s, the simulator's) it drives from its start to its end
(`run_session`), synchronously, on the thread that calls it: its stack built once, then segment after segment, each
segment's end typed (agent.session.SegmentEnd) and through the same end handler, `_after`, her retreats and park there
ended at her next look by the session's cancel once it's set (from any thread): its time up parks her (PARK, a
segment's parks_at_end) and ends it; a stop ends it (a safety stop with no resume: decision 4); the Lie Detector halts
it, the alarm looked at every TICK_S on the ports' clock until it clears, the Truth Booth is seen in its cycle, it's
left unanswered for the policy's alarm_wait_s or a stop is asked; cleared with the session resumable, it resumes
RESUME_SETTLE_S later with the same stack (decision 2), else it ends with no park of its own, the park wanted left to
the guard (`wanted_park`; none after the Truth Booth, the alarm unanswered or the game gone: she may not be where she
was). The alarm wins over a time up and a failure too, not over the game gone. Two ends skip the end handler: a
failure (Over.ERROR; the game gone, Over.GAME_GONE: no park), raised again as it came, and a hard stop (the session's
Stop asked `now`: Over.STOPPED, nothing more sent, whatever else ended the segment).

What it knows of the world outside the hunt is its ports' (agent.ports: LivePorts; the simulator's sim.fakes.SimPorts),
and her retreat asks them before it sends anything. It says nothing of its own: the lines above are said through the
activity's hunter's log, a session's through the session's.
"""

import dataclasses
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .. import gcstats, telemetry
from ..behavior import retreat as retreats
from ..behavior.retreat import Cancel, Outcome, Retreat
from ..behavior.safety import HuntStop, SafetyStop
from ..control import alarm, client
from ..control.lie_recorder import TRUTH_BOOTH
from .session import Failed, HuntSession, HuntStopped, LieDetected, Over, SegmentEnd, Stopped, TimeUp

FLUSH_S = 10.0  # s an activity's end waits for its pages to go before it goes on (control.alarm.page beeps 1.2 s)
TICK_S = 0.25   # s between looks at the Lie Detector's alarm while a session waits on it (the Watchdog's 4 a second)
RESUME_SETTLE_S = 2.0  # s from its alarm's clear to a session's resume (the grind loop's 2 s)
# (owner question 36) A cycle whose test wasn't seen (none of its forms a test's) is resumed no sooner than its
# warning's lead (control.alarm.WARNING_LEAD_S) and this long more from its sighting: a test the spotter doesn't know
# (the 2026-11-05 "Click all bats" quiz) runs its 10 s answer time out unseen, and the watchdog's END_S may clear its
# alarm meanwhile, with the test still on screen.
UNSEEN_TEST_S = 10.0
OCR_WAIT_S = 3.0  # s a session's freeze waits for its OCR's models' load (the hunter's ocr_warm), as __main__._freeze
TIME_UP_BY = "the hunt's time up"  # for whom a session's last park was (Outcome.by)
# The park wanted after a Lie Detector a session didn't resume from (WantedPark's why, and for whom): no park of the
# Supervisor's own, the person has just answered the test at the keyboard; the guard decides, by hand or not, its mode.
AFTER_LIE_DETECTOR = "after the Lie Detector"
LIE_DETECTOR_WANTED = "lie detector"
STOPPED_NOW = "stopped now"  # (a hard stop: Stop.ask(now=True)) the park wanted after it, no park of its own made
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
        self._part = ""  # (run_session) what part of a session runs now, for what fails in it: its log line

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

    def _after(self, end: BaseException | TimeUp, activity: Activity, cancel: Cancel | None = None) -> None:
        """An activity's end by the Lie Detector alarm or a stop (`end`), handled as the top says, or a hunt session's
        segment's time up (a TimeUp: she parks, `_park`, if it's to be parked at its end); what came of it in
        `self.done`, `last_outcome` and `wanted_park`. `cancel` (a session's; None: none, run_once's) ends her retreat
        or park at her next look once it's set (behavior.retreat.retreat_to_safety)."""
        h = activity.hunter
        if isinstance(end, TimeUp):
            self.done = Done(end=end.report)
            if activity.parks_at_end:
                self._park(activity, cancel)
            return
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
                outcome = self._lie_detector(driver, getattr(end, "alarm", None), cancel)
            elif not stop.later:
                outcome = retreats.retreat_to_safety(driver, retreats.why_of(stop), cancel)
        except Exception as e:  # the alarm or the stop is what the activity stops on
            say(f"retreat: failed ({type(e).__name__}: {e})")
            outcome = Outcome(False, None, "her retreat failed", None)  # (its words the log's alone)
        finally:
            self._came_out(outcome or outcome_of(None), by)
            if stop is not None and stop.keep_s:
                done.kept = alarm.keep_recent(stop.keep_s, stop.event.replace("_", "-"))
                say(f"{stop.label}: {done.kept}")

    @staticmethod
    def _lie_detector(driver: Driver, payload: dict | None, cancel: Cancel | None = None) -> Outcome:
        """Her retreat from the Lie Detector, from its sighting, within her window as the player has it
        (behavior.retreat.lie_detector_window: from `payload`, the refusal's, else the alarm file's, polled for half a
        second at most): retreat_to_safety by lie_detector_terms, ended at her next look by `cancel` once it's set. With
        no window known she stays where she is, nothing sent (fail closed, as the player has it: a countdown whose start
        isn't known has no known end); with none left, or its test on screen, retreat's away says so and sends
        nothing."""
        log, label = driver.hunter.log, retreats.LIE_DETECTOR.label
        got = retreats.lie_detector_window(payload)
        if got is None:
            log(f"{label}: the Lie Detector's window isn't known: she stays where she is")
            return outcome_of(Retreat(0.0, result="its window not known"))
        seen, window_s, form, closed = got
        if window_s > 0:  # (none: away says so, "too late", and why: a test seen first, or on screen now)
            log(f"{label}: her window is {window_s:g} s from the sighting, the {form or 'Lie Detector'} seen first")
        return retreats.retreat_to_safety(driver, retreats.lie_detector_terms(window_s, form, closed), cancel,
                                          since=seen)

    def _park(self, activity: Activity, cancel: Cancel | None = None) -> None:
        """A hunt session's segment's time up: she parks from where its stand-by left her (behavior.retreat.
        retreat_to_safety, PARK, ended at her next look by `cancel` once it's set), how it came out kept (`last_outcome`
        for TIME_UP_BY, `wanted_park` if she isn't there; `done.retreat`)."""
        h = activity.hunter
        try:
            outcome = retreats.retreat_to_safety(Driver(h, None, getattr(activity, "rng", None), self.ports),
                                                 retreats.PARK, cancel)
        except Exception as e:  # (a park that fails is said; the session is over all the same)
            h.log(f"park: failed ({type(e).__name__}: {e})")
            outcome = Outcome(False, None, "her park failed", None)
        self._came_out(outcome, TIME_UP_BY)

    def _came_out(self, outcome: Outcome, by: str) -> None:
        """How her retreat came out (`outcome`), for whom (`by`): `done.retreat`, `last_outcome` with its wall time
        (the ports' clock), a WantedPark unless she's there (none then), and `on_outcome` told."""
        now = self.ports.clock.time()
        self.done.retreat = outcome.retreat
        self.last_outcome = dataclasses.replace(outcome, t=now, by=by)
        self.wanted_park = None if outcome.there else WantedPark(outcome.said(), False, now, by)
        if self.on_outcome is not None:
            self.on_outcome(self.last_outcome, by)

    # --- a hunt session -----------------------------------------------------------------------------------------

    def run_session(self, session: HuntSession, between: Callable[[], None] | None = None) -> Over:
        """Drive `session` from its start to its end (see the top), on this thread: its stack built (`start`), a gc
        freeze then (its own, gcstats.freeze, once: unless `session.freeze` is off, the simulator's), its hunter
        stoppable (by the session's Stop), then its segments. Each segment's end goes through the one end handler,
        `_after`, its retreat or park ended at her next look by the session's `cancel` once it's set:
        - its time up (with the Lie Detector's alarm down: up, it's the Lie Detector's end) ends it (Over.TIME_UP) and
          she parks (PARK, the segment's parks_at_end: as `tour --loop` parked at its time up);
        - a stop: the end handler's lines, page and retreat, then it's over (Over.SAFETY_STOP for the safety stop,
          never resumed: decision 4; Over.STOPPED for a stop asked for; Over.STOP for the rest);
        - the Lie Detector: her retreat within her window, then the wait (`_halted`, `between()` called at every look
          at the alarm: what goes on while she's halted, nothing that sends input), which ends it or resumes it.
        Two don't: anything else a segment raises (Failed) ends it (Over.GAME_GONE for the game gone, with no park
        wanted, else Over.ERROR) and is raised again, untouched, as run_once lets it go, unless the Lie Detector's
        alarm is up (then it's the Lie Detector's end, the failure said; the game gone aside: no retreat could go, and
        a resume would act on a game relaunched meanwhile); and a hard stop (the session's Stop asked `now`) ends it
        (Over.STOPPED) whatever ended its segment, the alarm too, with no retreat, no park and no wait, a park wanted
        left. What fails its start is raised too (Over.BUILD_FAILED), and so is anything that escapes it later, the
        session over then if it isn't yet (Over.ERROR: one reason, once), said with the part it failed in. Its pages
        are flushed (FLUSH_S at most) before it returns why it's over."""
        say = session.log
        try:
            session.start()
        except BaseException:
            session.end(Over.BUILD_FAILED)
            raise
        policy = session.policy
        say(f"session: map {policy.map_id}, "
            + ("until stopped" if policy.minutes is None else f"{policy.minutes:g} minutes, the time halted counted")
            + f"; resumed after an answered Lie Detector: {'yes' if policy.resume else 'no'}")
        self._part = "its gc freeze"
        try:
            self._freeze(session)
            session.hunter.stoppable = True  # (the session's Stop: Hunter.stop_asked)
            while session.over is None:
                self._segment(session, between)
        except BaseException as e:  # (a segment's failure is over and said already: its own reason kept)
            over = session.end(Over.ERROR)
            if self._part:
                say(f"session: {'over on ' if over else ''}an error in {self._part} ({type(e).__name__}: {e})")
            raise
        finally:
            self.ports.notifier.flush(FLUSH_S)
        say(f"session over: {session.over.value} ({len(session.segments)} segment(s), {session.resumes} resume(s))")
        return session.over

    def _freeze(self, session: HuntSession) -> None:
        """Everything the session built left alone by the garbage collector from here on (gcstats.freeze), its OCR's
        models' load waited for first (OCR_WAIT_S at most), said; not with `session.freeze` off."""
        if not session.freeze:
            return
        warm = getattr(session.hunter, "ocr_warm", None)
        if warm is not None:
            warm.join(OCR_WAIT_S)
        frozen, took = gcstats.freeze()
        session.log(f"session: {frozen:,} objects frozen for the garbage collector in {1000 * took:.0f} ms")

    def _segment(self, session: HuntSession, between: Callable[[], None] | None) -> None:
        """The session's next segment, and its end (see run_session)."""
        clock = self.ports.clock
        segment = session.segment()
        self.done = None
        self._part = "a segment"
        try:
            end: SegmentEnd = segment.run()
        except Exception as e:
            end = segment.end_of(e)
        finally:
            if segment.record is not None:
                segment.record.ended = clock.monotonic()
        self._part = "a segment's end"
        if session.stop.now:  # (a hard stop: whatever ended it, the alarm up or not)
            return self._stopped_now(session, segment, end)
        gone = isinstance(end, Failed) and end.where == "game"
        if isinstance(end, (TimeUp, Failed)) and not gone and self.ports.alarm.info() is not None:
            # (the alarm wins over its time up, and over a failure: a look lost to the test's board, say)
            if isinstance(end, Failed):
                session.log(f"session: the hunt failed with the Lie Detector's alarm up ({end.where}: "
                            f"{type(end.exc).__name__}: {end.exc}): the Lie Detector's end")
            alarmed = client.LieDetectorAlarm("the Lie Detector alarm is up at the hunt's "
                                              + ("time up" if isinstance(end, TimeUp) else "failure"))
            alarmed.__cause__ = end.raised
            end = LieDetected(alarmed)
        if segment.record is not None:
            segment.record.end = end
        if isinstance(end, Failed):
            session.end(Over.GAME_GONE if gone else Over.ERROR)
            session.log(f"session: the hunt failed ({end.where}: {type(end.exc).__name__}: {end.exc})"
                        + (": no park, none wanted (after a relaunch she's at login or in town)" if gone else ""))
            if gone:
                self.wanted_park = None
            self._part = ""  # (said)
            raise end.exc
        if isinstance(end, TimeUp):
            session.end(Over.TIME_UP)
        elif isinstance(end, Stopped):
            session.end(Over.STOPPED)
        elif isinstance(end, HuntStopped):  # (with the alarm up too: the stop's own reason, no resume)
            session.end(Over.SAFETY_STOP if isinstance(end.stop, SafetyStop) else Over.STOP)
        try:
            self._after(end if isinstance(end, TimeUp) else end.raised, segment, session.cancel)
        finally:
            self.ports.notifier.flush(FLUSH_S)
        if self.done.retreat is not None:
            session.retreats.append({"for": self.last_outcome.by, **self.done.retreat.record()})
        if isinstance(end, LieDetected):
            session.lie_detectors += 1
            self._part = "the wait on the Lie Detector"
            self._halted(session, between)

    def _stopped_now(self, session: HuntSession, segment, end: SegmentEnd) -> None:
        """A hard stop asked (the session's Stop asked `now`: every input stopped): the session over (Over.STOPPED)
        whatever ended its segment, with no end handler (no page, no retreat, no park), no wait and no resume, said; a
        park wanted (STOPPED_NOW, by whom it was asked), for the guard once it may move her again. What the segment's
        end was is kept in its record."""
        if segment.record is not None:
            segment.record.end = end
        self.done = Done(end=end.raised if end.raised is not None else getattr(end, "report", None))
        session.end(Over.STOPPED)
        self.wanted_park = WantedPark(f"not parked: {STOPPED_NOW}", False, self.ports.clock.time(),
                                      session.stop.by or "stop")
        session.log(f"session: {STOPPED_NOW} ({session.stop.by}): no park, no resume (its segment's end: {end.what}"
                    + ("" if end.raised is None else f", {type(end.raised).__name__}: {end.raised}") + ")")

    def _halted(self, session: HuntSession, between: Callable[[], None] | None) -> None:
        """The wait after a segment ended on the Lie Detector (the agent's HALTED: nothing here sends input), the alarm
        looked at every TICK_S on the ports' clock, `between()` after each look, the cycle's record kept from the last
        look that had it up. It ends the session: the Truth Booth in the cycle (`forms`; paged: the map to confirm,
        Over.TRUTH_BOOTH), the alarm still up `alarm_wait_s` into the wait (paged, Over.UNANSWERED), neither with a park
        wanted after it (`_no_park`: she may not be where she was), a stop asked for (Over.STOPPED), or the alarm
        cleared with the session not resumable (`_no_resume`). Or it returns with the session to resume,
        RESUME_SETTLE_S after the clear and, unless a test was seen in the cycle, not before its warning's lead and
        UNSEEN_TEST_S more from its sighting (`_unseen_until`); a sighting meanwhile is waited out as one."""
        clock, policy, say = self.ports.clock, session.policy, session.log
        began, began_wall = clock.monotonic(), clock.time()
        info, cleared = self.ports.alarm.info(), None
        say(f"session: halted on the Lie Detector: its alarm waited for {policy.alarm_wait_s:g} s at most")
        while True:
            now_info, now = self.ports.alarm.info(), clock.monotonic()
            if now_info is not None:
                info, cleared = now_info, None
            if info is not None and TRUTH_BOOTH in (info.get("forms") or ()):
                session.end(Over.TRUTH_BOOTH)
                self._page_over("MapleStory: Truth Booth", "Truth Booth: the hunt is over; clear the alarm and "
                                "confirm the map", "truth_booth", say)
                self._no_park(say, "she may be on another map")
                return
            if session.stop.asked():
                session.end(Over.STOPPED)
                say(f"session: stopped while halted ({session.stop.by}): no resume")
                return
            if now_info is not None:
                if now - began >= policy.alarm_wait_s:
                    session.end(Over.UNANSWERED)
                    self._page_over("MapleStory: the Lie Detector unanswered",
                                    f"The Lie Detector wasn't answered in {policy.alarm_wait_s / 60:g} minutes: the "
                                    "hunt is over", "lie_detector", say)
                    self._no_park(say, "she may not be where she was")
                    return
            else:
                if cleared is None:
                    cleared = now
                    say(f"session: the Lie Detector's alarm cleared {now - began:.1f} s into the wait")
                    if not session.can_resume(now):
                        return self._no_resume(session, now)
                unseen = _unseen_until(info, began_wall)
                if now - cleared >= RESUME_SETTLE_S and (unseen is None or clock.time() >= unseen):
                    if not session.can_resume(now):
                        return self._no_resume(session, now)
                    session.resumes += 1
                    say(f"session: resumed ({session.resumes}) {now - began:.1f} s after the halt, the same hunter: "
                        f"{session.left_s(now) / 60:.1f} minutes left")
                    return
            if between is not None:
                between()
            clock.sleep(TICK_S)

    def _no_resume(self, session: HuntSession, now: float) -> None:
        """The Lie Detector's alarm cleared, the session not resumable: over (Over.LIE_DETECTOR with resume off, else
        Over.TIME_UP: under the shortest segment left), and no park of the Supervisor's own: unless her retreat got
        her there, a park wanted (AFTER_LIE_DETECTOR), the guard's to make."""
        over = Over.LIE_DETECTOR if not session.policy.resume else Over.TIME_UP
        session.end(over)
        out = self.last_outcome
        if out is None or not out.there:
            self.wanted_park = WantedPark(AFTER_LIE_DETECTOR, False, self.ports.clock.time(), LIE_DETECTOR_WANTED)
        session.log(f"session: no resume ({'resume off' if over is Over.LIE_DETECTOR else 'too little time left'}"
                    f", {session.left_s(now):.0f} s): she stays where her retreat left her"
                    + ("" if self.wanted_park is None else "; a park wanted, the guard's"))

    def _no_park(self, say: Callable[[str], None], why: str) -> None:
        """A session over with no park wanted after it (the Truth Booth, the Lie Detector unanswered: `why`), though
        her retreat left one (`wanted_park`, by how it came out): dropped, said."""
        if self.wanted_park is not None:
            say(f"session: no park wanted after it ({why}), not the one her retreat left ({self.wanted_park.why})")
            self.wanted_park = None

    def _page_over(self, title: str, text: str, kind: str, say: Callable[[str], None]) -> None:
        """A session's end paged (critical, alert `kind`), said; a page lost is said and stops nothing."""
        say(f"session: {text}")
        try:
            self.ports.notifier.page(title, text, True, kind)
        except Exception as e:
            say(f"page: not sent ({type(e).__name__}: {e}): {title}")


def _unseen_until(info: dict | None, began_wall: float) -> float | None:
    """(owner question 36) When a cleared cycle may be resumed at the soonest (wall time), its test never seen in it:
    its sighting (`at`; the wait's start if it isn't known) and its warning's lead (control.alarm.WARNING_LEAD_S, by
    the form seen first; the longest if that isn't known) and UNSEEN_TEST_S more. None once a test was seen in it: a
    form among its `forms` that isn't a warning, the countdown a test only when the cycle wasn't first seen as its
    box, which the spotter names the same."""
    info = info or {}
    first = info.get("seen_first") or info.get("form")
    forms = set(info.get("forms") or ())
    if first == "countdown box":
        forms.discard("countdown")
    if forms - set(alarm.WARNING_LEAD_S):
        return None
    at = info.get("at")
    at = at if isinstance(at, (int, float)) else began_wall
    return at + alarm.WARNING_LEAD_S.get(first, max(alarm.WARNING_LEAD_S.values())) + UNSEEN_TEST_S
