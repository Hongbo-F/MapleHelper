"""The agent's Supervisor (gamelab.agent.supervisor): one activity and its end (`run_once`), handled in place of
behavior.retreat's on_alarm by the user's decisions of 2026-11-16: on a stop the same lines, whoever is at the PC paged
first, then her retreat by the stop's terms (behavior.retreat.retreat_to_safety: the ports asked first), the recording
kept after it; on the Lie Detector, or with its alarm up whatever else ended the activity, her retreat within the
player's window, from the refusal's payload before the alarm file is there; how it came out kept (`last_outcome`, and
`wanted_park` when she isn't there) and told to `on_outcome`, no file written; then the alarm or the stop raised
again. Its live ports (gamelab.agent.ports.LivePorts): the game's window, the alarm, the player and the desktop as
asked, and the pages on a thread of their own, each kind of alert to the channels lab/settings.toml's [alerts] gives it.

The agent's loop (`loop`, `submit`/`post`, `request_park`, `shutdown`), on a fake world (World: its clock moves by
sleep alone, running what's due as it goes; the game's window, the alarm, the player and the desktop as it says; every
plan the fake hunt and her fake retreats and parks send kept): its states and their transitions (the game away while
she hunts, the Lie Detector come while she parks among them), the commands, its three decisions over the specs (no
park of its own after a Lie Detector; `ctl stop` in every state; the hard stop, which overtakes what waits), its
invariants (nothing sent halted; the alarm read first at every tick and after every activity; one end handler; one
reason a session; the features ticked only IDLE or WAITING, never with the alarm up or held), the crash marker, its
telemetry and the PC kept awake while it hunts; window.keep_awake and window.desktop_locked on fake Windows calls. A
session's own ends and waits are tests/test_session.py's. In the simulator, end to end: every scenario a hunt's Lie
Detector or stop ends runs by run_once (tests/test_sim.py), a session by run_session, their golden traces (`python -m
gamelab.sim.golden check`)."""

import ctypes
import dataclasses
import heapq
import json
import os
import random
import re
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from gamelab import paths, settings, telemetry, window
from gamelab.agent import marker
from gamelab.agent.ports import LivePorts, Notifier, routed
from gamelab.agent.session import GAME_GONE_S, HuntPolicy, HuntSession, Over
from gamelab.agent.states import Halt, State
from gamelab.agent.control import FRONT_QUIET_S, QUIT_WAIT_S
from gamelab.agent.supervisor import (ALARM_CLEARED, ALARM_LEFT, ALARM_STAYS, ALARM_UP, BY_HAND, FLUSH_S, IN_USE,
                                      KEPT_IN_USE, NO_CLEARER, NOT_KNOWN, NOTHING_TO_PARK, ONE_HUNT, QUIT_HOLDS,
                                      QUIT_PARKS, QUIT_SAY_S, QUIT_TITLE, QUIT_WAITS_OUT, QUITTING, RAN_ON, REPLY_S,
                                      RESUME_HUNTED, RESUME_SETTLE_S, SESSION_ENDING, STAYS_PARK, STOP_SAY_S,
                                      TAKEN_NO_PARK, TICK_S, UNSEEN_TEST_S, WITH_QUIT, Done, FnActivity, Guard,
                                      HardStop, Hunt, Park, Reply, Resume, Status, Stop, Supervisor, Ticket,
                                      WantedPark, telemetry_activity)
from gamelab.agent.supervisor import (QUIT_FRONTS, QUIT_PARKS_AFTER, RESTART_HOLDS, RESTART_WAITS_OUT, RESTARTING,
                                      RESTARTS, RUN_RESTART, SENT_BEHIND, TAKEN_TITLE, UNTOLD_IN_FRONT, WITHDRAWN)
from gamelab.agent.supervisor import FRONT_NOT_KNOWN, INPUT_IN_IT, INPUT_UNTOLD_IN_IT, QUIT_BACK, QUIT_QUIET
from gamelab.agent.supervisor import QUIT_HUNT_PARKS, QUITTING_AFTER, QUITTING_HUNT
from gamelab.agent.supervisor import FIRST, NEXT_ALERT, NEXT_OFF, NEXT_UNTOLD, UNTOLD_LEFT, WONT_PARK
from gamelab.agent.supervisor import FIRST_OTHER, WONT_PARK_OTHER
from gamelab.agent.supervisor import DIALOG_UNSURE, OVERTAKEN, TRAIL_GAP_S
from gamelab.agent.supervisor import HOLD_S, KEPT_UNSEEN, KEPT_WHEN, STEP_S, UNSEEN_START, _Quiet
from gamelab.agent.supervisor import (CLICK_S, DIALOG_GONE_S, DIALOG_LEFT, DIALOG_PAGE, DIALOG_PAGE_UNKNOWN,
                                      DIALOG_TITLE, DIALOG_UNKNOWN, DIALOG_UP, LOCKED, LOOK_FRONT, NO_WINDOW,
                                      RESUME_WAITS)
from gamelab.agent.supervisor import (DIALOG_PAGE_IDLE, DIALOG_PAGE_SPENT, DIALOG_PAGE_TRIED, IDLE_AGAIN, IDLE_LOOK,
                                      IDLE_LOOKS, IDLE_NEVER, IDLE_RAN_OUT, IDLE_SPENT, STOP_THERE, dialog_page_yours,
                                      idle_yours)
from gamelab.agent.control import PASS_DIALOG_S
from gamelab.behavior import darts, retreat
from gamelab.behavior.darts import OUT_OF_MP_EXIT, OutOfDarts, OutOfMp
from gamelab.behavior.retreat import Place, Retreat
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import alarm, client, notify

REAL_KEEP_AWAKE, REAL_DESKTOP_LOCKED = window.keep_awake, window.desktop_locked  # (before conftest refuses them)
EPOCH = 1_700_000_000.0  # the fake world's wall time at its monotonic 0
MAP = 10002073
GAME = (4321, 133_000_000_000_000_000)  # the fake world's game process: its pid, and when Windows says it started

NOTICE = {"age": 0.3, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False}  # a refusal's payload


class Ports:
    """Ports as the Supervisor sees them (agent.ports.Ports), all well: the game window there, not minimized and in
    front, the player up, the alarm's record `alarm` (None: not up), the process's clock; its pages and flushes put in
    `order` (a page with its title)."""

    def __init__(self, order: list | None = None, alarm: dict | None = None):
        self.order, self.pages, self.info = [] if order is None else order, [], alarm
        self.window = SimpleNamespace(present=lambda: True, minimized=lambda: False, in_front=lambda: True)
        self.alarm = SimpleNamespace(info=lambda: self.info)
        self.input = SimpleNamespace(up=lambda: True)
        self.clock = time
        self.notifier = SimpleNamespace(page=self._page, flush=self._flush)

    def _page(self, title, text, critical=True, kind="hunt_stop"):
        self.pages.append((title, text, critical, kind))
        self.order.append(("page", title))

    def _flush(self, timeout=None):
        self.order.append(("flush", timeout))
        return True


def _raises(error: BaseException):
    """An activity's body that ends by raising `error`."""
    def fn():
        raise error
    return fn


WENT = Retreat(0.0, Place(27, None, "a safe platform", 3.0), "arrived", 4.0, (27, 80.0))


def _away(order: list, out: Retreat = WENT):
    """behavior.retreat.away as retreat_to_safety calls it, her retreat put in `order` by its terms (label, kind, its
    seconds), its log and rng, and the s from its start to now; `out` how it went."""
    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        order.append(("retreat", why.label, why.kind, why.seconds, log, rng, round(time.monotonic() - seen, 1)))
        return out
    return away


def test_run_once_reraises_and_logs_only_what_on_alarm_logged(monkeypatch):
    """Supervisor.run_once in place of on_alarm, by the decisions: an activity that ends by itself returns what it
    returned, nothing said, sent, paged or kept. On the Lie Detector alarm her retreat from its sighting within the
    player's window (the refusal's payload: its line "her window is ..."), nothing paged, the same alarm raised again.
    On a stop: "<label>: <stop>. The hunt ends: <ends>", its telemetry event, then the page (its title and line,
    critical, its kind of alert) before her retreat, then her retreat by its terms, then the recording kept and said,
    the pages flushed, and the same stop raised again; a retreat that fails is said and hides nothing; a stop for later
    sends no retreat and pages nobody. Anything else goes on untouched. What came of it is `done`, set before it's
    raised again; how her retreat came out `last_outcome` (its wall time, and for whom), and a park wanted when she
    isn't there. No file is written (lab/parked.json and the guard's note, which gamelab.__main__'s dev commands told
    through `on_outcome`, went in S1). An `on_outcome` is told it. The Supervisor's own lines go where the hunter's do
    (`said`): it says nothing of its own."""
    order, said, emitted = [], [], []
    monkeypatch.setattr(retreat, "away", _away(order))
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept: lab/recent/x")
    monkeypatch.setattr(telemetry, "emit", lambda record, **kw: emitted.append((record, kw)))
    ports = Ports(order)
    sup = Supervisor(ports, log=said.append)
    h, rng = SimpleNamespace(log=said.append), random.Random(3)

    # By itself: what it returned, and nothing more.
    done = sup.run_once(FnActivity("tour", h, lambda: "report", rng=rng))
    assert done is sup.done and done == Done(None, None, "report") and h.stoppable
    assert said == [] and emitted == [] and order == [] and sup.last_outcome is None and sup.wanted_park is None

    # The Lie Detector: her retreat by her window, 0.3 s of it gone; its one line; nothing paged.
    seen = client.LieDetectorAlarm("Lie Detector on screen: all input stopped", alarm=NOTICE)
    before = time.time()
    with pytest.raises(client.LieDetectorAlarm) as e:
        sup.run_once(FnActivity("tour", h, _raises(seen), rng=rng))
    assert e.value is seen and sup.done == Done(WENT, None, seen)
    assert order == [("retreat", "LIE DETECTOR", "lie_detector", 9.0, None, rng, 0.3), ("flush", FLUSH_S)]
    assert said == ["LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first"]
    assert emitted == [] and ports.pages == []
    out = sup.last_outcome
    assert (out.there, out.place, out.outcome, out.took_s, out.retreat, out.by) == (
        True, WENT.place, "arrived", 4.0, WENT, "the Lie Detector")
    assert before <= out.t <= time.time() and out.said() == WENT.said() and sup.wanted_park is None

    # A stop that keeps the recording (out of darts): paged first, then her retreat, then the recording.
    del said[:], order[:]
    stop = OutOfDarts(32, 28.4, 0.35, said="")
    with pytest.raises(OutOfDarts) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(WENT, "kept: lab/recent/x", stop)
    assert said == [f"OUT OF DARTS: {stop}. The hunt ends: {stop.ends}", "OUT OF DARTS: kept: lab/recent/x"]
    assert emitted == [("event", {"kind": "out_of_darts", "text": str(stop)})]
    assert order == [("page", "MapleStory: out of darts"), ("retreat", "OUT OF DARTS", "stop", retreat.STOP_S, None,
                                                            rng, 0.0),
                     ("kept", darts.KEEP_S, "out-of-darts"), ("flush", FLUSH_S)]
    assert ports.pages == [(*stop.page(), True, "hunt_stop")] and "She's going to a safe place." in stop.page()[1]
    assert sup.last_outcome.by == str(stop) and sup.last_outcome.there and sup.wanted_park is None

    # A retreat that fails: said, and the page and the stop all the same (the safety stop: no recording kept); a park
    # wanted, its words not the error's.
    def broken(*a, **k):
        raise RuntimeError("no dot")
    monkeypatch.setattr(retreat, "away", broken)
    del said[:], emitted[:], order[:]
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    with pytest.raises(SafetyStop) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(None, None, stop)
    assert said == [f"SAFETY STOP: {stop}. The hunt ends: {stop.ends}", "retreat: failed (RuntimeError: no dot)"]
    assert order == [("page", "MapleStory: her HP stayed low"), ("flush", FLUSH_S)]
    assert ports.pages[-1] == (*stop.page(), True, "safety_stop")
    out = sup.last_outcome
    assert not out.there and out.retreat is None and out.by == str(stop)
    assert sup.wanted_park == WantedPark("not parked: her retreat failed", False, out.t, str(stop))

    # A stop for later (the game away): no retreat, nobody paged, a park wanted.
    del said[:], order[:]
    stop = StopAsked(later=True)
    with pytest.raises(StopAsked) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(None, None, stop)
    assert said == [f"STOP ASKED: {stop}. The hunt ends: {stop.ends}"] and order == [("flush", FLUSH_S)]
    assert sup.wanted_park == WantedPark("not parked: no retreat", False, sup.last_outcome.t, str(stop))

    # Anything else: untouched, nothing done.
    del said[:], emitted[:], order[:]
    last = sup.last_outcome
    for error in (client.PlayerError("game not in front"), ValueError("no dot")):
        with pytest.raises(type(error)) as e:
            sup.run_once(FnActivity("tour", h, _raises(error), rng=rng))
        assert e.value is error and sup.done is None
    assert said == [] and emitted == [] and order == [] and sup.last_outcome is last

    # An on_outcome is told how it came out, and for whom: what's kept as last_outcome.
    monkeypatch.setattr(retreat, "away", _away(order))
    outcomes = []
    sup = Supervisor(ports, on_outcome=lambda outcome, by: outcomes.append((outcome, by)))
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(seen), rng=rng))
    assert [(o.retreat, o.there, o.by, by) for o, by in outcomes] == [(WENT, True, str(stop), str(stop)),
                                                                      (WENT, True, "the Lie Detector",
                                                                       "the Lie Detector")]
    assert outcomes[-1][0] is sup.last_outcome


def test_a_safety_stop_pages_first_parks_with_safety_terms_and_never_resumes(monkeypatch):
    """Decision 4 at the end handler: a safety stop sends its alert, then finds her safety, then stops. The page is
    handed to the notifier first (the live one: on its own thread, so her retreat sets off while it's still beeping:
    control.alarm.page takes over a second), her retreat goes by the safety stop's terms (SAFETY: STOP_S to the
    nearest safe place, STOP_TRIES goes, from the stop; no heal wait), nothing is kept of the recording, the pages are
    flushed before it goes on, and the stop is raised again: the activity runs once, nothing resumes it."""
    order, said, sent = [], [], threading.Event()
    beeping = threading.Event()

    def page(title, text, critical, kind):  # (control.alarm.page's beeps and toast, held until her retreat has gone)
        beeping.set()
        assert sent.wait(5.0), "her retreat held up by the page"
        order.append(("paged", title, text, critical, kind))
    ports = Ports(order)
    ports.notifier = Notifier(page)

    def away(h, seen, why, log=None, rng=None, *, before_play=None):  # (the page handed over before it)
        assert beeping.wait(5.0), "her retreat before the page"
        order.append(("retreat", why))
        sent.set()
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept")
    stop, ran = SafetyStop(250, 0.7, 4, 3 * 151, max_hp=840, why="3 Horny Mushroom touches of 151"), []
    sup = Supervisor(ports)
    with pytest.raises(SafetyStop) as e:
        sup.run_once(FnActivity("tour", SimpleNamespace(log=said.append), lambda: ran.append(1) or _raises(stop)()))
    assert e.value is stop and ran == [1] and beeping.is_set()
    assert order == [("retreat", retreat.SAFETY), ("paged", *stop.page(), True, "safety_stop")]
    assert retreat.SAFETY == retreat.why_of(stop) and (retreat.SAFETY.seconds, retreat.SAFETY.tries) == (
        retreat.STOP_S, retreat.STOP_TRIES) and not retreat.SAFETY.park and retreat.SAFETY.kind == "stop"
    assert stop.page()[1].endswith("She's going to a safe place. Check her potions and her pet.")
    assert said == [f"SAFETY STOP: {stop}. The hunt ends: {stop.ends}"] and "no waiting for HP" in stop.ends
    assert sup.done.retreat is WENT and sup.done.kept is None and sup.last_outcome.there and sup.wanted_park is None


def test_out_of_mp_pages_parks_and_keeps_the_recording_after(monkeypatch):
    """Out of MP (the magician's pet out of MP potions): paged first ("out of MP", she's going to a safe place), her
    retreat by a stop's terms, then the rolling recording's last minutes kept and said, once she's there; its own exit
    code, raised again."""
    order, said = [], []
    monkeypatch.setattr(retreat, "away", _away(order))
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept: lab/recent/y")
    ports = Ports(order)
    stop = OutOfMp(30.0, 40.0, 12.5)
    sup = Supervisor(ports)
    with pytest.raises(OutOfMp) as e:
        sup.run_once(FnActivity("tour", SimpleNamespace(log=said.append), _raises(stop)))
    assert e.value is stop and stop.exit_code == OUT_OF_MP_EXIT
    assert order == [("page", "MapleStory: out of MP"), ("retreat", "OUT OF MP", "stop", retreat.STOP_S, None, None, 0.0),
                     ("kept", darts.KEEP_S, "out-of-mp"), ("flush", FLUSH_S)]
    assert ports.pages == [("MapleStory: out of MP", f"gamelab stopped the hunt: {stop}. She's going to a safe place.",
                            True, "hunt_stop")]
    assert said == [f"OUT OF MP: {stop}. The hunt ends: {stop.ends}", "OUT OF MP: kept: lab/recent/y"]
    assert sup.done == Done(WENT, "kept: lab/recent/y", stop) and sup.last_outcome.there


def test_the_alarm_wins_over_any_other_end(monkeypatch):
    """With the Lie Detector's alarm up (the ports' record), whatever else ended the activity (a stop, one for later),
    her retreat is the Lie Detector's, within the player's window by the form seen first (the alarm file's: no payload
    with a stop), never the stop's 60 s (whose retreat would send nothing with the alarm up, and could plan past the
    countdown); the stop is still said, its page sent first and its recording kept, and it's the stop that's raised
    again. With no window known she stays, nothing sent, and the log says so."""
    order, said = [], []
    monkeypatch.setattr(retreat, "away", _away(order))
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept")
    monkeypatch.setattr(client, "alarm_retreat", lambda: (1.0, 14.0, "countdown box"))  # (the alarm file's)
    ports = Ports(order, alarm={"reason": "lie_detector", "form": "countdown", "seen_first": "countdown box"})
    sup = Supervisor(ports)
    h = SimpleNamespace(log=said.append)
    stop = OutOfDarts(32, 28.4, 0.35, said="")
    with pytest.raises(OutOfDarts) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop)))
    assert e.value is stop
    assert order == [("page", "MapleStory: out of darts"), ("retreat", "LIE DETECTOR", "lie_detector", 14.0, None, None,
                                                            1.0),
                     ("kept", darts.KEEP_S, "out-of-darts"), ("flush", FLUSH_S)]
    assert said[:2] == [f"OUT OF DARTS: {stop}. The hunt ends: {stop.ends}",
                        "LIE DETECTOR: her window is 14 s from the sighting, the countdown box seen first"]
    assert sup.last_outcome.by == "the Lie Detector" and sup.done.retreat is WENT
    # A stop for later: the alarm's retreat all the same (the ports say whether anything can be sent).
    del order[:], said[:]
    with pytest.raises(StopAsked):
        sup.run_once(FnActivity("tour", h, _raises(StopAsked(later=True))))
    assert order == [("retreat", "LIE DETECTOR", "lie_detector", 14.0, None, None, 1.0), ("flush", FLUSH_S)]
    # No window known (no payload, the file not read in half a second): she stays, nothing sent, said; the park wanted
    # after it by "lie detector", as after its clear (one spelling for the one cause; her outcome's for whom as told)
    monkeypatch.setattr(retreat, "lie_detector_window", lambda alarm=None, poll_s=0.5: None)
    del order[:], said[:]
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(SafetyStop(300.0, 2.0, 5, 378.0))))
    assert order == [("page", "MapleStory: her HP stayed low"), ("flush", FLUSH_S)]
    assert said[-1] == "LIE DETECTOR: the Lie Detector's window isn't known: she stays where she is"
    assert not sup.last_outcome.there and sup.wanted_park.why == "not parked: its window not known"
    assert sup.wanted_park.by == "lie detector" and sup.last_outcome.by == "the Lie Detector"
    # The alarm down: the stop's own retreat, as ever.
    ports.info = None
    del order[:]
    with pytest.raises(OutOfDarts):
        sup.run_once(FnActivity("tour", h, _raises(stop)))
    assert order[1][:4] == ("retreat", "OUT OF DARTS", "stop", retreat.STOP_S)


def test_a_lie_detector_end_takes_its_window_from_the_refusal_before_the_file_exists(monkeypatch):
    """The player refuses her hunt's next plan a few ms before it writes the alarm file: the end handler takes her
    window from the refusal (client.LieDetectorAlarm.alarm: `age` s since the sighting on the player's clock), so her
    retreat has `window - age` left, at once, never a 0 s window from a file that isn't there; the file isn't looked
    for. With no payload (the client's own check), the file's, looked for every 0.05 s until it's there (here 0.2 s
    in, on a fake clock), its own age then."""
    clock = {"t": 100.0}
    monkeypatch.setattr(retreat, "time", SimpleNamespace(monotonic=lambda: clock["t"],
                                                         sleep=lambda s: clock.update(t=clock["t"] + s)))
    asked = []

    def alarm_retreat():  # (the file written 0.2 s from now, its alarm 0.5 s old then)
        asked.append(clock["t"])
        return None if clock["t"] < 100.2 - 1e-9 else (0.5, 9.0, "mini-game notice")
    monkeypatch.setattr(client, "alarm_retreat", alarm_retreat)
    went = []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        went.append((round(clock["t"], 3), round(clock["t"] - seen, 3), why.seconds, why.form, why.kind))
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    said = []
    sup = Supervisor(Ports())  # (its alarm's record not up: the file isn't there yet)
    h = SimpleNamespace(log=said.append)
    payload = {"age": 0.4, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False}
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("Lie Detector on screen: all input "
                                                                           "stopped", alarm=payload))))
    assert went == [(100.0, 0.4, 9.0, "mini-game notice", "lie_detector")] and asked == []  # (8.6 s of it left)
    assert sup.last_outcome.there and sup.done.retreat is WENT
    # No payload: the file's once it's there.
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("Lie Detector seen at 21:02:00"))))
    assert went[-1] == (100.2, 0.5, 9.0, "mini-game notice", "lie_detector") and len(asked) == 5
    # A test on screen when it refused (`closed`): no window at all, her retreat "too late" from the start.
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("x", alarm=dict(payload, closed=True)))))
    assert went[-1][2:4] == (0.0, "mini-game notice")


def test_the_live_notifier_pages_on_a_thread_of_its_own_and_flush_waits_for_it(monkeypatch):
    """LivePorts' notifier: a page goes on a thread of its own (to its channels; a hunt's stop and the safety stop to
    the PC, control.alarm.page, among them: its beeps take more than a second), so `page` returns at once and her moves
    aren't held up; `flush` waits for the pages so far and says whether they all went in its time, none failed since
    the last flush; a page that fails is said, and the next goes. Its senders are the ones there as the ports were
    made: what control.alarm.page is later (the real one, once a test's patches are undone at its end) gets no page
    of theirs. The test lets its pages go and waits for them whatever it finds, so none outlives it."""
    release, sent, logged, later = threading.Event(), [], [], []

    def page(title, text):
        release.wait(5.0)
        if title == "broken":
            raise OSError("no toast")
        sent.append((title, text, threading.current_thread().name))
    monkeypatch.setattr(alarm, "page", page)
    notifier = LivePorts("MapleStory", log=logged.append).notifier
    monkeypatch.setattr(alarm, "page", lambda title, text: later.append(title))  # (as at the test's end)
    try:
        t = time.monotonic()
        notifier.page("MapleStory: out of darts", "gamelab stopped the hunt", True, "hunt_stop")
        notifier.page("broken", "x")
        notifier.page("MapleStory: her HP stayed low", "gamelab stopped the hunt", True, "safety_stop")
        assert time.monotonic() - t < 0.5 and sent == []
        assert notifier.flush(0.05) is False  # (all three still to go)
        release.set()
        assert notifier.flush(5.0) is False  # (all went their way, "broken" not sent)
        assert sent == [("MapleStory: out of darts", "gamelab stopped the hunt", "gamelab-notifier"),
                        ("MapleStory: her HP stayed low", "gamelab stopped the hunt", "gamelab-notifier")]
        assert logged == ["page: not sent to pc (OSError: no toast): broken"]
        assert notifier.flush(0.0) is True  # (none waiting, none failed since)
        notifier.page("MapleStory: the hunt stopped", "again")  # (a thread again for a page after the last went)
        assert notifier.flush(5.0) is True and sent[-1][0] == "MapleStory: the hunt stopped"
        assert later == []
    finally:
        release.set()
        notifier.flush(10.0)


def test_a_page_a_test_doesnt_fake_is_refused_and_the_test_sees_it(offline):
    """conftest's `offline` refuses control.alarm.page, and a page refused on the live notifier's thread is seen
    all the same, though routed's send says what its channel raised and goes on: the notifier's flush says it didn't
    go, and the refusal is kept for the test's end (`offline`'s), where it fails a test that pages by mistake (this
    one takes it back after looking at it)."""
    logged = []
    notifier = LivePorts("MapleStory", log=logged.append).notifier
    try:
        notifier.page("MapleStory: out of darts", "gamelab stopped the hunt", True, "hunt_stop")
        assert notifier.flush(5.0) is False
    finally:
        notifier.flush(10.0)
    assert logged == ["page: not sent to pc (AssertionError: gamelab.control.alarm.page called in a test): "
                      "MapleStory: out of darts"]
    assert offline == [("MapleStory: out of darts", "gamelab stopped the hunt")]
    offline.clear()


INNER_PAGES = '''
import time

from gamelab.agent import ports
from gamelab.agent.ports import LivePorts
from gamelab.control import alarm


def test_flushed():
    notifier = LivePorts("MapleStory", log=lambda line: None).notifier
    notifier.page("MapleStory: out of darts", "flushed", True, "hunt_stop")
    assert notifier.flush(5.0) is False


def test_never_flushed(monkeypatch):
    channels = ports.channels
    monkeypatch.setattr(ports, "channels", lambda kind: time.sleep(0.3) or channels(kind))  # (sent after the test)
    LivePorts("MapleStory", log=lambda line: None).notifier.page("MapleStory: out of darts", "never flushed", True,
                                                                  "hunt_stop")


def test_faked(monkeypatch):
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    notifier = LivePorts("MapleStory", log=lambda line: None).notifier
    notifier.page("MapleStory: out of darts", "faked", True, "hunt_stop")
    assert notifier.flush(5.0) is True
'''


def test_a_page_refused_in_a_test_fails_it_at_its_end_flushed_or_not(tmp_path):
    """The review of S1S-care: under the repo's conftest (`offline`, copied beside three tests of its own, run in a
    process of their own), a test that pages through the live ports without faking control.alarm.page fails at its end
    whoever caught the refusal (the notifier's thread, routed's send: the test itself sees nothing), flushed or not: a
    page its notifier's thread sends after the test's own end (here its channels looked up 0.3 s late) is waited for
    before the refusals are looked at. Its refusal had landed after that look, and the test passed; and no test had
    seen the look itself fail one. A test that fakes the page passes."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_inner_pages.py").write_text(INNER_PAGES, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(root))
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rE",
                          f"--basetemp={tmp_path / 'inner'}", "test_inner_pages.py"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    out = run.stdout + run.stderr
    assert "3 passed, 2 errors" in out, out  # (each of the two passed, then failed at its end)
    errors = re.findall(r"ERROR at teardown of (\w+) _+\n(.*)\n", out)
    said = "gamelab.control.alarm.page called in a test (1, the first ('MapleStory: out of darts', '{}')), its refusal " \
           "caught on the way: a test that pages fakes it"
    assert errors == [("test_flushed", said.format("flushed")), ("test_never_flushed", said.format("never flushed"))], out


def test_the_live_ports_ask_the_game_window_the_alarm_and_the_player(monkeypatch):
    """LivePorts' window, alarm and player, as the parker asks them (behavior.retreat.retreat_to_safety): the game
    window by its title at each question (gone: not there, and whether it's minimized isn't known), the one in front by
    its title, the alarm's record (control.alarm.alarm_info) and the player's (control.client.player_up); and the
    game's process (the agent's loop's: the park it keeps for its next start on that process alone), its window's pid
    and when Windows says it started (none with no window)."""
    shown = {"hwnd": 7, "iconic": False, "front": "MapleStory"}

    def find_game(title):
        assert title == "MapleStory"
        if shown["hwnd"] is None:
            raise RuntimeError(f"no window titled {title!r}; is the game running?")
        return shown["hwnd"]
    monkeypatch.setattr(window, "find_game", find_game)
    monkeypatch.setattr(window, "minimized", lambda hwnd: shown["iconic"])
    monkeypatch.setattr(window, "foreground_title", lambda: shown["front"])
    monkeypatch.setattr(window, "_process", lambda hwnd: {7: 4321}.get(hwnd, 0))
    monkeypatch.setattr(client, "started", lambda pid: {4321: 99}.get(pid))
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(alarm, "alarm_info", lambda: {"reason": "lie_detector"})
    ports = LivePorts("MapleStory")
    assert (ports.window.present(), ports.window.minimized(), ports.window.in_front()) == (True, False, True)
    assert ports.alarm.info() == {"reason": "lie_detector"} and ports.input.up() is True and ports.clock is time
    assert ports.window.process() == (4321, 99)
    shown.update(iconic=True, front="Claude")
    assert (ports.window.present(), ports.window.minimized(), ports.window.in_front()) == (True, True, False)
    shown["hwnd"] = 8  # (a window Windows names no process for)
    assert ports.window.process() is None
    shown["hwnd"] = None
    assert (ports.window.present(), ports.window.minimized(), ports.window.process()) == (False, None, None)
    # The player's plans cut (control.client.cut_running), and the desktop (window.desktop_locked, window.keep_awake).
    cut, awake = [], []
    monkeypatch.setattr(client, "cut_running", lambda: cut.append(1))
    monkeypatch.setattr(window, "desktop_locked", lambda: shown.get("locked"))
    monkeypatch.setattr(window, "keep_awake", lambda on: awake.append(on) or True)
    ports.input.cut_running()
    assert cut == [1] and ports.desktop.locked() is None and ports.desktop.keep_awake(True) and awake == [True]
    shown["locked"] = True
    assert ports.desktop.locked() is True


def test_the_live_ports_read_the_pass_dialog_off_a_perception_client_of_their_own_and_her_last_lie_click(
        monkeypatch, tmp_path):
    """LivePorts' `dialog.look()`: the Lie Detector's pass dialog as the perception service's last look had it, off a
    client of its own (made at the first ask by the agent's factory, agent.host: never one of her hunters', so known
    whether or not her idle hunter is built), the newest state it was handed (any: one the game isn't on screen for
    too, ServiceClient.newest_state), its `pass_dialog`, since when and when that look was; not known with no factory
    (a dev command's ports), the client not connected or no state yet, or a state older than ports.DIALOG_AGE_S. `close`
    lets the client go. The key player's Lie Detector clicks (`input.lie_clicks`): its log's played lie_ok, lie_answer
    or lie_cursor plans ("ran <id>: ok"; one refused says its error), by their whole-second stamps, dated, each with
    when its line was written where it's the log's last (its file's last write; else None)."""
    from gamelab.agent import ports as live
    from gamelab.behavior import guard as guard_mod
    from gamelab.localization.service import ServiceClient
    from gamelab.localization.worldstate import WorldState
    assert LivePorts("MapleStory").dialog.look() == (None, None, None)  # (no factory: none made)
    made = []

    def make():
        c = ServiceClient("agent-dialog", start=False, ensure=None)
        made.append(c)
        return c
    ports = LivePorts("MapleStory", dialog=make)
    assert ports.dialog.look() == (None, None, None) and len(made) == 1  # (made, not connected yet)
    c = made[0]
    c.alive = True
    now = time.monotonic()
    c.states.append(WorldState(1, now - 0.1, False, pass_dialog=True, pass_dialog_since=now - 5.0,
                               pass_dialog_at=now - 0.2))
    assert ports.dialog.look() == (True, now - 5.0, now - 0.2) and len(made) == 1  # (the client kept)
    c.states.append(WorldState(2, now, True, pass_dialog=False, pass_dialog_since=now - 0.5, pass_dialog_at=now))
    assert ports.dialog.look() == (False, now - 0.5, now)
    c.states.append(WorldState(3, now - live.DIALOG_AGE_S - 1.0, True))  # (stale: says nothing)
    assert ports.dialog.look() == (None, None, None)
    c.alive = False
    assert ports.dialog.look() == (None, None, None) and c.newest_state() is None
    closed = []
    c.close = lambda: closed.append(1)
    ports.dialog.close()
    assert closed == [1]
    # Her Lie Detector clicks, by the key player's log (behavior.guard.player_lie_clicks).
    log = tmp_path / "player.log"
    monkeypatch.setattr(paths, "PLAYER_LOG", log)
    assert ports.input.lie_clicks() == []
    stamp = time.strftime("%H:%M:%S", time.localtime(time.time() - 3))
    log.write_text(f"{stamp} ran 101010_lie_ok_0a1b2c3d: ok\n"
                   f"{stamp} ran 101011_lie_ok_0a1b2c3e: Lie Detector on screen: no input goes any more\n",
                   encoding="utf-8")
    [(at, written)] = ports.input.lie_clicks()
    assert at == pytest.approx(time.time() - 3, abs=1.1) and written is None  # (a line after it)
    assert guard_mod.player_lie_clicks(time.time()) == ports.input.lie_clicks()
    log.write_text(f"{stamp} ran 101010_lie_ok_0a1b2c3d: ok\n", encoding="utf-8")
    wrote = int(time.time() - 3) + 0.25  # (its line written then, the log's last)
    os.utime(log, (wrote, wrote))
    assert ports.input.lie_clicks() == [(pytest.approx(time.time() - 3, abs=1.1), wrote)]


def test_the_live_window_port_brings_the_game_forward_through_the_hard_stops_gate(monkeypatch):
    """LivePorts' window `bring_forward` (a `ctl stop --quit`'s own, Supervisor._quit_front): the game brought to the
    front with no wait (window.bring_to_front, the title alone) as one step with the hard stop's check
    (control.client.while_open), in front then: True, nothing waited for; not yet: its wait outside that step,
    ports.FRONT_WAIT_S, its switch through the gate again (window.come_to_front's `through`), whether it came. False
    with the gate shut (nothing brought), no game window (gone since) or Windows raising in the wait."""
    from gamelab.agent import ports as live
    gate = {"open": True}
    asked, waits = [], []

    def while_open(act):
        if not gate["open"]:
            return False
        act()
        return True
    monkeypatch.setattr(client, "while_open", while_open)
    front = {"now": True, "came": True}

    def bring_to_front(title, *wait):
        asked.append((title, wait))
        if front["now"] is None:
            raise RuntimeError(f"no window titled {title!r}; is the game running?")
        return front["now"]

    def come_to_front(title, wait, through=None):
        waits.append((title, wait, through))
        if front["came"] is None:
            raise OSError("access denied")
        return front["came"]
    monkeypatch.setattr(window, "bring_to_front", bring_to_front)
    monkeypatch.setattr(window, "come_to_front", come_to_front)
    port = LivePorts("MapleStory").window
    assert port.bring_forward() is True and asked == [("MapleStory", ())] and waits == []
    front["now"] = False
    assert port.bring_forward() is True and waits == [("MapleStory", live.FRONT_WAIT_S, while_open)]
    front["came"] = False
    assert port.bring_forward() is False and len(waits) == 2
    front["came"] = None
    assert port.bring_forward() is False and len(waits) == 3
    front["now"] = None  # (no game window: nothing waited for)
    assert port.bring_forward() is False and len(waits) == 3
    gate["open"], front["now"] = False, True  # (the hard stop's gate shut: nothing brought forward)
    asked.clear()
    assert port.bring_forward() is False and asked == [] and len(waits) == 3


def test_the_notifier_routes_each_kind_by_the_settings_alerts(monkeypatch):
    """Each kind of alert goes to the channels lab/settings.toml's [alerts] gives it, read at each page: "pc" the PC's
    beeps and toast (control.alarm.page), "phone" a push (control.notify.phone, critical as the page is), "text" a mail
    (control.notify.mail through lab/smtp.json's account); the defaults (the safety stop to the PC and the phone: owner
    question 61; a hunt's stop to the PC; the guard to the phone; the Truth Booth to the phone and a text); a kind
    [alerts] doesn't know goes where a hunt's stop does; a change to the file is followed at the next page; a channel
    that fails is said, and the others still go; the send says whether every channel went. Each channel's sender is
    the one there as the send was made, not looked up at each page."""
    sent, logged = [], []
    monkeypatch.setattr(alarm, "page", lambda title, text: sent.append(("pc", title)))
    monkeypatch.setattr(notify, "phone", lambda title, text, critical=False, log=None: sent.append(
        ("phone", title, critical)))
    monkeypatch.setattr(notify, "load_mail", lambda: {"to": ["text address"]})
    monkeypatch.setattr(notify, "mail", lambda cfg, subject, text, log=None: sent.append(("text", subject, cfg["to"])))
    send = routed(logged.append)
    assert send("MapleStory: her HP stayed low", "x", True, "safety_stop") is True
    send("MapleStory: out of darts", "x", True, "hunt_stop")
    send("Parking her", "x", False, "guard")
    send("MapleStory: Truth Booth", "x", True, "truth_booth")
    send("MapleStory: what", "x", True, "no such kind")
    assert sent == [("pc", "MapleStory: her HP stayed low"), ("phone", "MapleStory: her HP stayed low", True),
                    ("pc", "MapleStory: out of darts"), ("phone", "Parking her", False),
                    ("phone", "MapleStory: Truth Booth", True), ("text", "MapleStory: Truth Booth", ["text address"]),
                    ("pc", "MapleStory: what")]
    settings.save({"alerts": {"hunt_stop": ["phone", "text"]}})
    sent.clear()
    send("MapleStory: out of darts", "x", True, "hunt_stop")
    assert sent == [("phone", "MapleStory: out of darts", True), ("text", "MapleStory: out of darts", ["text address"])]

    def broken(title, text):
        raise OSError("no toast")
    monkeypatch.setattr(alarm, "page", broken)
    sent.clear()
    assert send("MapleStory: her HP stayed low", "x", True, "safety_stop") is True  # (its PC's as it was made)
    assert sent == [("pc", "MapleStory: her HP stayed low"), ("phone", "MapleStory: her HP stayed low", True)]
    send = routed(logged.append)  # (made now: the broken one its PC's)
    sent.clear()
    assert send("MapleStory: her HP stayed low", "x", True, "safety_stop") is False
    assert sent == [("phone", "MapleStory: her HP stayed low", True)]
    assert logged == ["page: not sent to pc (OSError: no toast): MapleStory: her HP stayed low"]

    # [alerts] that can't be read at all: the PC's alone, said (a page is never lost to the settings).
    def unreadable(path=None, log=None):
        raise RuntimeError("no settings")
    monkeypatch.setattr(alarm, "page", lambda title, text: sent.append(("pc", title)))
    monkeypatch.setattr(settings, "current", unreadable)
    send = routed(logged.append)
    sent.clear()
    assert send("MapleStory: Truth Booth", "x", True, "truth_booth") is True
    assert sent == [("pc", "MapleStory: Truth Booth")]
    assert logged[-1] == ("page: [alerts] not read (RuntimeError: no settings): MapleStory: Truth Booth to the PC "
                          "alone")


def test_window_helpers_keep_awake_and_desktop_locked(monkeypatch):
    """window.keep_awake: SetThreadExecutionState with ES_CONTINUOUS, the PC and its display kept awake (on) or left to
    Windows' own settings again (off), for the calling thread; whether Windows took it. window.desktop_locked: the
    input desktop opened and its name read (UOI_NAME), closed again: "Default" is the user's (not locked); Winlogon's
    (locked, Ctrl+Alt+Del) or any other is; one that can't be opened counts as locked (a program can't open the secure
    desktop); a name that can't be read, None. On fake Windows calls (conftest refuses the real helpers)."""
    class Kernel32:
        def __init__(self):
            self.flags, self.answer = [], 0x80000000

        def SetThreadExecutionState(self, flags):  # noqa: N802 (Windows' names)
            self.flags.append(flags)
            return self.answer

    class User32:
        def __init__(self):
            self.name, self.opened, self.reads, self.closed = "Default", True, True, []

        def OpenInputDesktop(self, flags, inherit, access):  # noqa: N802
            assert (flags, inherit, access) == (0, False, window.DESKTOP_READOBJECTS)
            return 7 if self.opened else None

        def GetUserObjectInformationW(self, desk, index, buf, size, needed):  # noqa: N802
            assert desk == 7 and index == window.UOI_NAME and size == ctypes.sizeof(buf)
            if not self.reads:
                return 0
            buf.value = self.name
            return 1

        def CloseDesktop(self, desk):  # noqa: N802
            self.closed.append(desk)
            return 1
    k32, u32 = Kernel32(), User32()
    monkeypatch.setattr(window, "kernel32", k32)
    monkeypatch.setattr(window, "user32", u32)
    assert REAL_KEEP_AWAKE(True) is True and REAL_KEEP_AWAKE(False) is True
    assert k32.flags == [0x80000000 | 0x1 | 0x2, 0x80000000]
    k32.answer = 0  # (Windows refused it)
    assert REAL_KEEP_AWAKE(True) is False
    assert REAL_DESKTOP_LOCKED() is False and u32.closed == [7]
    u32.name = "Winlogon"
    assert REAL_DESKTOP_LOCKED() is True and u32.closed == [7, 7]
    u32.reads = False
    assert REAL_DESKTOP_LOCKED() is None and u32.closed == [7, 7, 7]
    u32.opened = False
    assert REAL_DESKTOP_LOCKED() is True and u32.closed == [7, 7, 7]  # (none opened, none closed)


# --- the agent's loop, on a fake world ------------------------------------------------------------------------------

class World:
    """The world the agent's loop sees, faked: a clock whose time moves by sleep alone, running what's due as it goes
    (`at`); the game's window (`present`, `minimized`, `front`; its process, `game`: its pid and when it started, none
    with no window), the Lie Detector's alarm (`alarm`: its record; None, not up), the player (`up`), the desktop
    (`locked`; the last keyboard or mouse input, anyone's, `input_at`, its clock's) and what the next step of a hunt
    raises (`failure`). The agent's own bring-forward (its window port's `bring_forward`: a `ctl stop --quit`'s) as
    Windows does it: with `brings` (False: its foreground lock, nothing done), the game restored and in front, kept in
    `fronted` (when), and Windows' word of it told to each of `told` (Supervisor.foreground, as the agent's desktop
    thread tells it). The Lie Detector's pass dialog as the perception service's looks have it with the game in view
    (`dialog`: True seen, False not seen, None not known even so; `dialog_since`, since when: none by default, ever;
    `pass_dialog` sets it in time), and as the live service hands it on (`look`): not known while the game isn't in
    view (no game window, minimized, behind: its frames unfit), and back in view, its first look `look_lag` s on (0: at
    once), each look's verdict running from then at the soonest, its last look now; and the key player's Lie Detector
    clicks of the agent's own as its log says them (`lie_clicks`: their whole-second stamps, and when each line was
    written where it's the log's last, None else, wall times). Kept: every
    plan sent (`sent`: by the fake hunt and her fake retreats and parks), every cut, page and keep-awake, the ports
    asked in turn (`asked`), and how old the alarm was as each of her fake retreats and parks began (`began`)."""
    VIEW = ("present", "minimized", "front")

    def __init__(self, t: float = 1000.0):
        self.t, self._due, self._n = t, [], 0
        self.alarm, self.alarm_at = None, None
        self.present, self.minimized, self.front, self.up, self.locked = True, False, True, True, False
        self._viewed, self.look_lag = float("-inf"), 0.0  # (when the game last came into view or went out of it)
        self.game = GAME
        self.input_at = t
        self.failure = None
        self.dialog, self.dialog_since, self.lie_clicks, self.dialog_closed = False, float("-inf"), [], []
        self.sent, self.cuts, self.pages, self.awake, self.asked, self.began = [], [], [], [], [], []
        self.brings, self.fronted, self.told = True, [], []

    def __setattr__(self, name: str, value) -> None:
        """The game's window set: when it came into view or went out of it kept (`_viewed`: the dialog's look)."""
        if name in World.VIEW and "_viewed" in self.__dict__:
            before = self.in_view()
            object.__setattr__(self, name, value)
            if self.in_view() != before:
                object.__setattr__(self, "_viewed", self.t)
            return
        object.__setattr__(self, name, value)

    def in_view(self) -> bool:
        return bool(self.present and not self.minimized and self.front)

    def look(self) -> tuple:
        """The pass dialog's look as the live ports hand it (DialogPort.look): (seen, since, when its last look was)."""
        if not self.in_view() or self.t < self._viewed + self.look_lag:
            return None, self._viewed, self._viewed
        if self.dialog is None:
            return None, self.dialog_since, self.t
        return self.dialog, max(self.dialog_since, self._viewed + self.look_lag), self.t

    def monotonic(self) -> float:
        return self.t

    def time(self) -> float:
        return EPOCH + self.t

    def sleep(self, seconds: float) -> None:
        end = self.t + max(0.0, seconds)
        while self._due and self._due[0][0] <= end:
            at, _, fn = heapq.heappop(self._due)
            self.t = max(self.t, at)
            fn()
        self.t = end

    def at(self, t: float, fn) -> None:
        heapq.heappush(self._due, (t, self._n, fn))
        self._n += 1

    def ask(self, port: str, value):
        self.asked.append(port)
        return value

    def send(self, what: str) -> None:
        self.sent.append((round(self.t, 2), what))

    def page(self, title, text, critical=True, kind="hunt_stop") -> None:
        self.pages.append((round(self.t, 2), title, text, critical, kind))

    def keep_awake(self, on: bool) -> bool:
        self.awake.append((round(self.t, 2), on))
        return True

    def bring_forward(self) -> bool:
        """The agent's own bring-forward of the game (see the class): whether it's in front then."""
        if not self.present or not self.brings:
            return False
        self.fronted.append(round(self.t, 2))
        self.front, self.minimized = True, False
        for tell in self.told:
            tell(True)
        return True

    def lie_detector(self, at: float, clear: float | None, forms=("mini-game notice", "mini-game"),
                     shown: float | None = None) -> None:
        """The Lie Detector's alarm up from `at` until `clear` (None: never), its record as the player writes it: its
        `forms` those seen in the cycle so far, as its watchdog adds each, the first from the sighting and the rest
        `shown` s after it (None: the first one's warning lead, control.alarm.WARNING_LEAD_S, the mini-game's board
        10 s after its notice; at once after a test seen first)."""
        lead = alarm.WARNING_LEAD_S.get(forms[0], 0.0) if shown is None else shown
        record = {"reason": "lie_detector", "at": EPOCH + at, "form": forms[0], "seen_first": forms[0],
                  "retreat_s": 9.0, "forms": list(forms[:1] if lead > 0 else forms)}

        def up():
            self.alarm, self.alarm_at = record, at
        self.at(at, up)
        if lead > 0 and len(forms) > 1:
            def more():  # (its test on screen: the record written again with its form)
                if self.alarm is record:
                    self.alarm = dict(record, forms=list(forms))
            self.at(at + lead, more)
        if clear is not None:
            self.at(clear, lambda: setattr(self, "alarm", None))

    def pass_dialog(self, at: float, seen: bool | None) -> None:
        """The Lie Detector's pass dialog as the perception service's looks have it from `at` on: `seen` (True up,
        False not seen, None not known), since `at` (a change), as its states say it."""
        def look():
            if seen is not self.dialog:
                self.dialog, self.dialog_since = seen, at
        self.at(at, look)

    def ports(self) -> SimpleNamespace:
        w = self
        return SimpleNamespace(
            window=SimpleNamespace(present=lambda: w.ask("window", w.present),
                                   minimized=lambda: w.ask("window", w.minimized),
                                   in_front=lambda: w.ask("window", w.front),
                                   process=lambda: w.game if w.present else None, bring_forward=w.bring_forward),
            alarm=SimpleNamespace(info=lambda: w.ask("alarm", w.alarm)),
            input=SimpleNamespace(up=lambda: w.ask("input", w.up), cut_running=lambda: w.cuts.append(round(w.t, 2)),
                                  lie_clicks=lambda: list(w.lie_clicks)),
            clock=w, notifier=SimpleNamespace(page=w.page, flush=lambda timeout=None: True),
            desktop=SimpleNamespace(locked=lambda: w.ask("desktop", w.locked), keep_awake=w.keep_awake,
                                    input_age=lambda: w.t - w.input_at),
            dialog=SimpleNamespace(look=w.look, close=lambda: w.dialog_closed.append(round(w.t, 2))))


def _hunter(world: World, said: list) -> SimpleNamespace:
    """A fake hunter: its log, its senses' hooks (a session's GameWatch, her retreats' and parks' cancel), and what a
    session carries."""
    return SimpleNamespace(log=said.append, clock=world, memory=object(), drops=object(), ledger=object(),
                           ocr_warm=None, senses=SimpleNamespace(waits=[], listeners=[], checks=[], glance_checks=[]))


def _grinds(monkeypatch, world: World, stop_waits: bool = False) -> None:
    """The segments' Grind faked (as agent.session.Segment makes it): its run a step every 0.5 s of the world's clock
    for its minutes, each step her stop read first (StopAsked: for later with no game window; `stop_waits`, as the real
    hunter has it, behavior.hunter.Hunter._stop_waiting: at a look that would pass, and for later once looks with
    nothing to act on have met it for STOP_WAIT_S), then the alarm
    (LieDetectorAlarm with the player's payload), then the world's failure, then her look: with the desktop locked, no
    game window, the game minimized or behind it has nothing to act on (Senses.waits told, by the fault's kind: the
    session's GameWatch and the agent's FrontWatch among them; then, as Senses.look has it, her feed's bring_forward
    where her hunter has a feed that has one, her stop not asked: her hands not off), else it passes (Senses.listeners,
    then Senses.checks told: the agent's FrontWatch among them) and a plan is sent; "report" at its time up."""
    from gamelab.behavior import grind
    from gamelab.behavior.hunter import STOP_WAIT_S

    class Runner:
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            h, end = self.tour.h, world.t + 60.0 * minutes
            waited = None  # (`stop_waits`: when a look with nothing to act on first met her stop)
            while world.t < end - 1e-9:
                away = world.locked or not world.present or world.minimized or not world.front
                if h.stop_asked() and stop_waits and away:
                    waited = world.t if waited is None else waited
                    if world.t - waited >= STOP_WAIT_S:
                        raise StopAsked(later=True)
                elif h.stop_asked():
                    raise StopAsked(later=not world.present)
                if world.alarm is not None:
                    raise client.LieDetectorAlarm("Lie Detector on screen: all input stopped", alarm={
                        "age": world.t - world.alarm_at, "retreat_s": 9.0, "seen_first": "mini-game notice",
                        "closed": False})
                if world.failure is not None:
                    failure, world.failure = world.failure, None
                    raise failure
                if world.locked:
                    for wait in list(h.senses.waits):
                        wait(SimpleNamespace(kind="perception", why="no frame since the desktop locked"))
                elif not world.present or world.minimized or not world.front:
                    problem = (SimpleNamespace(kind="gone", why="no game window") if not world.present else
                               SimpleNamespace(kind="minimized", why="the game is minimized") if world.minimized else
                               SimpleNamespace(kind="window", why="the game isn't in front"))
                    for wait in list(h.senses.waits):
                        wait(problem)
                    bring = getattr(getattr(h.senses, "feed", None), "bring_forward", None)
                    if bring is not None and not h.stop_asked():
                        bring(problem)
                else:
                    for passed in list(h.senses.listeners):
                        passed(SimpleNamespace(t=world.t))
                    for check in list(h.senses.checks):
                        check(SimpleNamespace(t=world.t))
                    world.send("hunt")
                world.sleep(0.5)
            return "report"
    monkeypatch.setattr(grind, "Grind", Runner)


def _moves(monkeypatch, world: World, took: dict | None = None, there: bool = True) -> list:
    """Her retreats and parks faked (behavior.retreat.away, as retreat_to_safety calls it): each takes `took` s of the
    world's clock by its kind (2 s by default), a plan of hers sent every 0.25 s, the one check retreat_to_safety
    gives asked before each (before_play: its cancel, Cancelled once it's set, and she stays; the agent's park or stop's
    retreat, AlarmUp once the Lie Detector's alarm is up: "stopped"); with the alarm up, her plans taken as the player
    takes them, every one of hers being of her retreat's kind (alarm.RETREAT: Actions.moves_only, a park's too): while
    the alarm's window lasts, from its sighting (its record's retreat_s), and refused from its end
    (client.LieDetectorAlarm: "stopped"); there (`there`) or not ("too late") at its end. Each kept: (when it ended, its
    label, its kind, how); the world's alarm's age as each began, in the world's `began`, by its kind."""
    went, took = [], took or {}

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        world.began.append((why.kind, round(time.monotonic() - seen, 2)))  # (the alarm's age: lie_detector_window's)
        end = world.t + took.get(why.kind, 2.0)
        try:
            while world.t < end - 1e-9:
                if before_play is not None:
                    before_play()
                if world.alarm is not None and world.t - world.alarm_at >= world.alarm["retreat_s"]:
                    raise client.LieDetectorAlarm("the Lie Detector's countdown is over: no more moves")
                world.send(why.kind)
                world.sleep(0.25)
        except retreat.AlarmUp as e:  # (retreat.away's: "stopped: <it>")
            went.append((round(world.t, 2), why.label, why.kind, "stopped"))
            out = Retreat(0.0, None, f"stopped: {e}")
        except retreat.Cancelled:
            went.append((round(world.t, 2), why.label, why.kind, "cancelled"))
            out = Retreat(0.0, None, "cancelled")
        except client.LieDetectorAlarm as e:  # (retreat.away's: "stopped: <it>")
            went.append((round(world.t, 2), why.label, why.kind, "stopped"))
            out = Retreat(0.0, None, f"stopped: {e}")
        else:
            went.append((round(world.t, 2), why.label, why.kind, "there" if there else "not there"))
            out = WENT if there else Retreat(0.0, None, "too late")
        world.asked.append("activity over")
        return out
    monkeypatch.setattr(retreat, "away", away)
    return went


def _agent(world: World, *, build: bool = True, features=(), by_hand=lambda: False, map_id: int | None = MAP,
           **kw) -> Supervisor:
    """The agent on `world`: her idle hunter built on its map (`build`; each build kept in `sup.built`), its sessions
    made on the world's clock with fake stacks (`sup.sessions`), its lines in `sup.said`."""
    said, built, sessions = [], [], []

    def idle(map_id):
        built.append(("idle", map_id))
        return _hunter(world, said)

    def session_for(policy):
        def stack(policy):
            built.append(("session", policy.map_id))
            h = _hunter(world, said)
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        session = HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                              again=lambda policy, before: stack(policy))  # (a fake's builds send nothing)
        sessions.append(session)
        return session
    sup = Supervisor(world.ports(), log=said.append, build=idle if build else None, session_for=session_for,
                     features=features, by_hand=by_hand, map_id=map_id, **kw)
    sup.said, sup.built, sup.sessions = said, built, sessions
    return sup


def _told(monkeypatch, world: World, sup: Supervisor) -> Supervisor:
    """`sup`'s gate on bringing the game forward as live (a `ctl stop --quit`'s own: Supervisor._quit_front): the key
    player up past the ports' input (`_held_player`: its mutex held), and Windows telling the foreground's changes
    (Supervisor.foreground: as the agent's desktop thread's hook is set, and at each bring-forward of the agent's own,
    World.bring_forward)."""
    _held_player(monkeypatch)
    sup.foreground(world.front)
    world.told.append(sup.foreground)
    return sup


def _run(sup: Supervisor, world: World, until: float, posts=()) -> list:
    """The agent's loop until `until` (the world's time), each (t, command) of `posts` submitted then: their tickets,
    in the order posted."""
    tickets = []
    for t, cmd in posts:
        world.at(t, lambda cmd=cmd: tickets.append(sup.submit(cmd)))
    world.at(until, lambda: sup.shutdown("the test's end"))
    sup.loop()
    return tickets


@pytest.fixture
def states(monkeypatch) -> list:
    """The agent's states in turn while its loop runs (Supervisor._to): (when, "state" or "state (halt)")."""
    seen = []
    real = Supervisor._to

    def to(self, state, halt=None, why=None, **kw):
        real(self, state, halt, why, **kw)
        if self._looping:
            entry = state.value if halt is None else f"{state.value} ({halt.value})"
            if not seen or seen[-1][1] != entry:
                seen.append((round(self.ports.clock.monotonic(), 2), entry))
    monkeypatch.setattr(Supervisor, "_to", to)
    return seen


def _seq(states: list) -> list:
    return [s for _, s in states]


def _spans(states: list, entry: str, until: float) -> list:
    """When the agent was in `entry`: [(from, to)], to the next state or `until`."""
    out = []
    for i, (at, s) in enumerate(states):
        if s == entry:
            out.append((at, states[i + 1][0] if i + 1 < len(states) else until))
    return out


class Feature:
    """A care feature faked: each tick kept with the agent's state and whether the alarm was up (`ticks`), each hook
    called (`hooks`); `ask` a park at its first tick at or after that time (request_park, as the guard's would)."""

    def __init__(self, world: World, ask: float | None = None):
        self.world, self.sup, self.ask = world, None, ask
        self.ticks, self.hooks = [], []

    def tick(self, now: float) -> None:
        self.ticks.append((now, self.sup.state.value, self.world.alarm is not None))
        if self.ask is not None and now >= self.ask:
            self.ask = None
            self.sup.request_park("the guard")

    def hunt_began(self) -> None:
        self.hooks.append(("hunt_began", self.world.t, self.sup.last_outcome, self.sup.wanted_park))

    def on_start(self, record) -> None:
        self.hooks.append(("on_start", self.world.t, record))

    def on_stood_down(self, by: str) -> None:
        self.hooks.append(("on_stood_down", self.world.t, by))


def _with(feature: Feature, sup: Supervisor) -> Supervisor:
    feature.sup = sup
    return sup


def test_a_hunt_starts_only_idle_with_no_alarm_and_no_hold(monkeypatch, states):
    """`ctl hunt` starts a hunt session from IDLE: the last outcome and the park wanted reset first, the features told
    (hunt_began), its map the agent's when it names none, its reply once its stack is built. Waiting for the game it
    starts once the game is back (said at once); with the Lie Detector's alarm up, refused; held by a hard stop
    (HALTED(STOPPED)), refused at once until `ctl resume`; with a hunt running, refused at once."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    sup.wanted_park = WantedPark("not parked: too late", False, EPOCH, "the Lie Detector")
    world.present = False
    world.at(1003.0, lambda: setattr(world, "present", True))
    t = _run(sup, world, 1080.0, [(1001.0, Hunt(HuntPolicy(0, 1.0))), (1010.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply == Reply(True, "the hunt starts once the game is back (no game window)")
    assert t[1].reply == Reply(False, "hunting: `ctl stop` first")
    assert _seq(states) == ["waiting", "idle", "hunting", "parking", "idle"]
    assert 1003.0 <= next(at for at, s in states if s == "hunting") <= 1003.25
    assert len(sup.sessions) == 1 and sup.sessions[0].policy.map_id == MAP and sup.sessions[0].over is Over.TIME_UP
    began = [h for h in feature.hooks if h[0] == "hunt_began"]
    assert len(began) == 1 and began[0][2:] == (None, None)  # (reset before the hunt)

    # With the alarm up: halted on it, refused.
    world = World()
    _grinds(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    world.lie_detector(1001.0, None)
    t = _run(sup, world, 1010.0, [(1005.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply == Reply(False, ALARM_UP) and not sup.sessions

    # Held by a hard stop: refused at once, a hunt and a park, until `ctl resume`.
    world = World()
    _grinds(monkeypatch, world)
    _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Stop(now=True, by="ctl stop --now")), (1002.0, Hunt(HuntPolicy(0, 1.0))),
                                  (1002.5, Park()), (1004.0, Resume()), (1005.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[1].reply == Reply(False, BY_HAND) and t[2].reply == Reply(False, BY_HAND)
    assert t[3].reply == Reply(True, "resumed: idle")
    assert t[4].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 1


def test_time_up_ends_the_session_and_parks_with_no_page(monkeypatch, states):
    """A hunt's time up ends its session (Over.TIME_UP) and she parks (PARK's terms), nobody paged; the session's
    hunter is her idle hunter after it (its memory warm), stoppable no more; the PC kept awake while it ran."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply == Reply(True, f"hunting on map {MAP} for 1 min")
    assert _seq(states) == ["waiting", "idle", "hunting", "parking", "idle"]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and world.pages == []
    session = sup.sessions[0]
    assert session.over is Over.TIME_UP and sup.last_outcome.by == "the hunt's time up" and sup.last_outcome.there
    assert sup.hunter is session.hunter and session.hunter.stoppable is False and sup.wanted_park is None
    assert sup.built == [("idle", MAP), ("session", MAP)]
    assert [on for _, on in world.awake] == [True, False]
    assert world.awake[0][0] <= session.started and world.awake[1][0] >= went[0][0]


def test_the_idle_hunter_a_session_leaves_has_nothing_of_its_hunt(monkeypatch, states):
    """The session's hunter her idle hunter after it, with nothing of its hunt's: not stoppable, its stop asked never
    (the session's no more), and no window fix (agent.build.hunter_for gives a hunting command's hunter Alt+Enter twice
    on a client of another size): the session's own park at its time up has it, as `tour --loop`'s had, but no park of
    the agent's tries one after it (owner question 57: as `nav --park`'s hunter never did)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    fixes, moved, fix = [], retreat.away, object()  # (`fix`: the session hunter's control.window_size.SizeFix)
    monkeypatch.setattr(retreat, "away", lambda h, *a, **k: fixes.append(getattr(h.senses, "window_fix", None))
                        or moved(h, *a, **k))
    sup = _agent(world)
    made = sup.session_for

    def session_for(policy):
        session = made(policy)
        build = session.build

        def with_fix(policy):
            h, nav, tour = build(policy)
            h.senses.window_fix = fix  # (as hunter_for sets it for a command that hunts)
            return h, nav, tour
        session.build = with_fix
        return session
    sup.session_for = session_for
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 1.0))), (1080.0, Park())])
    session = sup.sessions[0]
    assert sup.hunter is session.hunter and t[1].reply.ok and fixes == [fix, None]
    assert session.hunter.senses.window_fix is None and session.hunter.stoppable is False
    assert session.hunter.stop_asked() is False
    session.stop.ask("ctl stop")
    assert session.hunter.stop_asked() is False


def test_a_stop_ends_the_session_parks_and_pages_nobody(monkeypatch, states):
    """`ctl stop` while she hunts: her hunt's stop asked and its plans cut at once (the alarm down), StopAsked at its
    next look, the session over (Over.STOPPED) and she parks (PARK's terms), nobody paged; its reply once her park is
    over, as `gamelab stop` said it: short of a safe place, with the park wanted, the guard's (the game is there: not
    "once the game is back")."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
    assert world.cuts == [1011.0] and sup.sessions[0].over is Over.STOPPED
    assert [w[1:] for w in went] == [("STOP ASKED", "park", "there")] and world.pages == []
    assert t[1].reply == Reply(True, WENT.said())
    assert _seq(states)[-3:] == ["hunting", "parking", "idle"]
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] > 1011.5]

    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
    assert t[1].reply == Reply(False, "not parked: too late; a park wanted, the guard's")
    assert sup.wanted_park.by == "`ctl stop`" and not sup.wanted_park.urgent


def test_a_stop_with_the_game_away_leaves_a_wanted_park_and_no_keys(monkeypatch, states):
    """`ctl stop` with the game away: waiting with no hunt running, a park wanted (the guard's at the game's return),
    nothing sent; a hunt whose game went away, its stop for later (no retreat, nobody paged, a park wanted), WAITING
    after it, nothing sent after it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.present = False
    t = _run(sup, world, 1010.0, [(1002.0, Stop())])
    assert t[0].reply == Reply(True, "no hunt is running; no game window: a park wanted, the guard's once it's back")
    want = sup.wanted_park
    assert (want.why, want.urgent, want.by) == ("`ctl stop` with no hunt running (no game window)", False, "ctl stop")
    assert went == [] and world.sent == [] and world.cuts == []

    world = World()
    _grinds(monkeypatch, world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1010.0, lambda: setattr(world, "present", False))
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
    assert sup.sessions[0].over is Over.STOPPED and went == [] and world.pages == []
    assert t[1].reply == Reply(False, "not parked: no retreat; a park wanted, the guard's once the game is back")
    assert sup.wanted_park is not None and not [s for s in world.sent if s[0] >= 1010.0]
    assert _seq(states)[-2:] == ["hunting", "waiting"]


# `ctl stop` in place of `gamelab stop`'s own (behavior.guard.stop, retired in C29: `stop` is `ctl stop`'s alias), each
# test what test_guard's stop test proved, by [GVP] 10.1's names (and test_agent_control's
# test_ctl_stop_while_hunting_parks_her_and_says_where, through the control pipe)

def test_ctl_stop_while_idle_parks_her_and_with_the_game_away_leaves_a_note(monkeypatch, states):
    """`ctl stop` with no hunt running (test_guard's test_stop_with_no_hunt_parks_her_and_with_the_game_away_leaves_the
    _note): idle, she parks now (PARK's terms, for `ctl stop`, nobody paged, nothing cut) and its reply says where, ok
    (`ctl stop` exits 0); the game there but behind another window, nothing sent, a park wanted (the guard's note, for
    `ctl stop`), its reply says why and whose that park is (the guard's: the review of C29), not ok."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1020.0, [(1002.0, Stop())])
    assert t[0].reply == Reply(True, WENT.said())
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and world.pages == [] and world.cuts == []
    assert _seq(states) == ["waiting", "idle", "parking", "idle"]
    assert sup.last_outcome.by == "ctl stop" and sup.wanted_park is None

    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False  # (the game there and not minimized: IDLE all the same)
    t = _run(sup, world, 1020.0, [(1002.0, Stop())])
    assert t[0].reply == Reply(False, "not parked: blocked: the game isn't in front; a park wanted, the guard's")
    assert went == [] and world.sent == [] and world.cuts == [] and world.pages == []
    want = sup.wanted_park
    assert (want.why, want.urgent, want.by) == ("not parked: blocked: the game isn't in front", False, "ctl stop")
    assert _seq(states)[-1] == "idle"


def test_ctl_stop_during_a_sessions_resume_wait_ends_the_session(monkeypatch, states):
    """`ctl stop` as a hunt is about to resume after an answered Lie Detector (its alarm cleared, in the session's
    RESUME_SETTLE_S settle): the session over there (Over.STOPPED), no resume and nothing hunted after it, nothing cut;
    its reply says so, ok; the agent waits out the settle on the cycle, then IDLE with a park wanted for the guard (her
    retreat didn't get her there), none of its own. (test_guard's
    test_stop_looks_again_after_parking_for_a_grind_the_loop_began_meanwhile: `gamelab stop`'s race with the next grind
    the grind loop began goes with the loop; a session's resume is the agent's own, and a stop asked as it's due ends
    the session.)"""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1031.0, 1060.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1061.0, Stop())])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert t[1].reply == Reply(True, f"the hunt is over (stopped while it waited on the Lie Detector); {ALARM_CLEARED}")
    assert world.cuts == [] and [w[2] for w in went] == ["lie_detector"] and world.pages == []
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] >= 1060.0]
    assert _seq(states)[-3:] == ["retreating", "halted (lie detector)", "idle"]
    assert 1060.0 + RESUME_SETTLE_S <= states[-1][0] <= 1060.0 + RESUME_SETTLE_S + TICK_S
    assert sup.wanted_park == WantedPark("after the Lie Detector", False, sup.wanted_park.t, "lie detector")


def test_ctl_stop_with_the_alarm_up_cuts_no_plan_and_leaves_a_note(monkeypatch, states):
    """`ctl stop` as the Lie Detector's alarm comes up while she hunts (HUNTING, its next look not come yet): her hunt's
    stop asked and no plan cut, the alarm up (the plans then are her retreat's, and the Lie Detector's cursor and OK:
    test_guard's test_stop_cuts_no_plan_with_the_alarm_up); the alarm wins over the stop's park, her retreat from it
    within her window (from the alarm's record), the session over (Over.STOPPED: no resume), and short of a safe place
    a park wanted for the guard (its note), said in the reply, not ok."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1011.0, 1040.0)
    t = _run(sup, world, 1080.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
    assert world.cuts == []
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "not there")] and world.pages == []
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert t[1].reply == Reply(False, "not parked: too late; a park wanted, the guard's")
    assert _seq(states)[-4:] == ["hunting", "retreating", "halted (lie detector)", "idle"]
    assert sup.wanted_park == WantedPark("after the Lie Detector", False, sup.wanted_park.t, "lie detector")


def test_ctl_stop_with_the_guard_off_doesnt_say_it_parks_her_later(monkeypatch, states):
    """With the guard off, or on alert only (lab/settings.toml's [guard] mode, `ctl guard off`'s or `alert`'s: on alert
    it pages and makes no moves, behavior.guard.Guard.act), a stop or a park that leaves a park wanted says nothing
    parks her (test_guard's test_with_the_guard_off_stop_doesnt_say_it_parks_her: `gamelab stop`'s words then,
    behavior.guard.later), never "the guard's": `ctl stop` and `ctl park` waiting for the game; idle with the game
    behind another window, the retired test's own case (the review of C29: idle, its replies said nothing of whose
    park it left, and on alert the guard's was promised); and a hunt's `ctl stop` with the game gone away meanwhile.
    The park is wanted all the same (the guard turned on makes it). With it on, the guard's."""
    for mode, nothing in (("off", "a park wanted, but the guard is off: nothing parks her then"),
                          ("alert", "a park wanted, but the guard is on alert only: it pages, and nothing parks her "
                                    "then")):
        settings.save({"guard": {"mode": mode}})
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.present = False
        t = _run(sup, world, 1010.0, [(1002.0, Stop()), (1003.0, Park())])
        assert t[0].reply == Reply(True, f"no hunt is running; no game window: {nothing}"), mode
        assert t[1].reply == Reply(False, f"no game window: nothing sent; {nothing}"), mode
        assert sup.wanted_park is not None and went == [] and world.sent == []

        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.front = False  # (idle: the game there, behind another window)
        t = _run(sup, world, 1020.0, [(1002.0, Stop()), (1010.0, Park())])
        for ticket in t:
            assert ticket.reply == Reply(False, f"not parked: blocked: the game isn't in front; {nothing}"), mode
        assert sup.wanted_park is not None and went == [] and world.sent == [] and world.cuts == []

        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.at(1010.0, lambda: setattr(world, "present", False))
        t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
        assert t[1].reply == Reply(False, f"not parked: no retreat; {nothing}"), mode
        assert sup.wanted_park is not None and went == []

    settings.save({"guard": {"mode": "on"}})
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.present = False
    t = _run(sup, world, 1010.0, [(1002.0, Stop())])
    assert t[0].reply == Reply(True, "no hunt is running; no game window: a park wanted, the guard's once it's back")
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    t = _run(sup, world, 1020.0, [(1002.0, Stop()), (1010.0, Park())])
    assert [ticket.reply for ticket in t] == [Reply(False, "not parked: blocked: the game isn't in front; a park "
                                                           "wanted, the guard's")] * 2


# `ctl stop --quit` (Stop's `quit`; `run --restart` asks it): she parks before the agent ends whenever she can be
# parked (the owner's answer 2 of 2026-11-22 to the audit of S1, whose probe had it typed in a console: the console in
# front, her park blocked at once, the reply promising the guard's park as the agent ended, the park it wanted lost)

UNPARKED = "she's where she was, and nothing watches her until the agent starts again"
# (the park kept for the next start, the guard on) whose it is then, on the same game and map alone (marker.carried):
# the next start's guard's, none of this one's promised (the guard ends with the agent: "the guard's" never said)
KEPT = " (its next start wants her parked, on this game and map: its guard's once the game is in front)"
# ... and one kept at a quit's Lie Detector pass dialog's bound, that dialog not seen gone: its guard holds it for a
# look that has the dialog not up (the audit of S1J: KEPT_WHEN)
KEPT_HELD = KEPT.replace("in front)", f"in front {KEPT_WHEN})")
# ... and that dialog as the crash marker keeps it for the next start, apart from any park (its `dialog`, on the fake
# world's game: marker.dialog; the audit of run J found it kept inside a kept park alone)
DIALOG_KEPT = marker.dialog(GAME)
# (a park or her retreat from the Lie Detector made for it that fell short) where it left her, and then UNPARKED's rest
PARK_LEFT = "she's where her park left her, and nothing watches her until the agent starts again"
RETREAT_LEFT = ("she's where her retreat from the Lie Detector left her, and nothing watches her until the agent "
                "starts again")
# (the agent ending with the Lie Detector's alarm still up: the owner's answer 1 of 2026-11-24 to run G's audit) what
# its reply and page add: the alarm stays up, its next start halted on it till `clear-alarm`, watching nothing
# meanwhile (the audit of S1Y-ld-quit), and the park kept made only after that ...
STAYS = ("the Lie Detector's alarm stays up: the agent's next start halts on it, nothing sent and nothing watched (no "
         "guard, no page for her potions, her death or another Lie Detector), until `python -m gamelab clear-alarm` "
         "(once the Lie Detector has been off the screen 10 s)")
STAYS_KEPT = f"{STAYS}, and the park it wants is made only after that"
# ... and where she is with it, said: nothing watches her until the agent runs with that alarm cleared, not until it
# starts again (UNPARKED_UP: UNPARKED as the reply says it then)
UNWATCHED_UP = "nothing watches her until the agent runs with the Lie Detector's alarm cleared"
UNPARKED_UP = f"she's where she was, and {UNWATCHED_UP}"


def _quit_page(at: float, why: str, left: str = UNPARKED, stays: str = ""):
    """The page of a `ctl stop --quit` that leaves her not parked, as world.pages keeps it: [alerts] guard, as the
    agent's own pages go, not critical; where she is (`left`, as the reply says it: UNPARKED, PARK_LEFT,
    RETREAT_LEFT); with the Lie Detector's alarm still up as the agent ends, what becomes of it (`stays`: STAYS,
    STAYS_KEPT), nothing watching her until it runs with that alarm cleared."""
    where = left.split(", and nothing")[0]
    until = "runs with the Lie Detector's alarm cleared" if stays else "starts again"
    return (at, QUIT_TITLE, f"`ctl stop --quit`: {why}. The agent is ending: {where}, and nothing watches her until it "
                            f"{until}" + (f"; {stays}" if stays else ""), False, "guard")


IN_USE_S = (f"{IN_USE}: nothing is brought forward till {FRONT_QUIET_S:g} s after its last use")  # (the gate's)
NOT_TOLD = ("the game couldn't be brought to the front in 30 s (Windows tells nothing of the foreground's changes: the "
            "game isn't brought back)")  # (a quit's end with Windows not telling the foreground: no `_told`)


def _typed(world: World, at: float, until: float | None = None, every: float = 2.0) -> None:
    """Keys typed (the keyboard's: Windows' last input, `world.input_at`) at `at`, and every `every` s till `until`."""
    t = at
    while t <= (at if until is None else until) + 1e-9:
        world.at(t, lambda t=t: setattr(world, "input_at", t))
        t += every


def test_ctl_stop_quit_idle_brings_the_game_forward_itself_at_once_then_parks_her_and_ends(monkeypatch, states):
    """The owner's answer 3 of 2026-11-25 ("the game should be switched to the top immediately and execute park"):
    `ctl stop --quit` idle with the game behind (the console it's typed in in front, its typing the last input, a second
    before the quit is taken) no longer waits for nobody's keyboard or mouse input: the agent brings the game to the
    front itself at once as the quit is taken (its window port's `bring_forward`, through its gate with no quiet rule),
    said in its log, and she parks at the next tick, a look at the pass dialog since having it not up (PARK's terms,
    for `ctl stop`), then the agent ends: ok, nobody paged, none kept. Meanwhile a park is wanted, no feature ticks
    (the guard's park asked never made, her pet not tended), a hunt asked is refused (QUITTING), a `ctl park` asked
    waits with it, its reply the quit's; the gate asked by anything but the quit's own bring-forward holds the game back
    as before (the quiet rule; a plan's focus, QUIT_HOLDS: the agent brings it, not a plan); after it nothing more of
    the agent's own (`stopping`: its end next, which agent.main asks once the reply is in). It had waited for nobody's
    input for FRONT_QUIET_S (her park 10 s after Enter), and before that QUIT_WAIT_S (then 60 s) for the person's
    click."""
    from gamelab.behavior.hunter import STOP_WAIT_S
    assert (QUIT_WAIT_S, FRONT_QUIET_S, STOP_WAIT_S) == (30.0, 10.0, 60.0)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 3.0})
    feature = Feature(world, ask=1003.0)  # (the guard's park asked at its first tick from 1003: none comes)
    sup = _told(monkeypatch, world, _with(feature, _agent(world, features=[feature])))
    world.front = False  # (the console in front)
    _typed(world, 1001.0, 1002.0, every=0.5)  # (`ctl stop --quit` typed, Enter at 1002, taken a second on)
    gates, after, waits = [], [], []
    world.at(1003.1, lambda: gates.append((sup.front_refused(), sup.front_refused(plan=True))))
    world.at(1003.1, lambda: waits.append(sup.snapshot().quit))
    world.at(1050.0, lambda: after.append((sup.stopping(), sup.front_refused(), sup.submit(Park()).reply)))
    t = _run(sup, world, 1100.0, [(1003.0, Stop(quit=True)), (1003.1, Hunt(HuntPolicy(0, 1.0))), (1004.0, Park())])
    assert t[0].reply == Reply(True, WENT.said()) and t[2].reply == t[0].reply and world.pages == []
    assert t[1].reply == Reply(False, QUITTING) and not sup.sessions
    assert world.fronted == [1003.0] and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 3.0 == pytest.approx(1003.25, abs=0.01) and min(at for at, _ in world.sent) >= 1003.25
    assert gates == [(IN_USE_S, QUIT_HOLDS)] and world.cuts == [] and sup.last_outcome.by == "ctl stop"
    assert waits == [f"`ctl stop --quit`: {QUIT_PARKS}, within 30 s, then the agent ends"]
    assert not [tick for tick in feature.ticks if tick[0] >= 1003.0] and feature.ask == 1003.0
    assert [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: ")] == [
        "agent: `ctl stop --quit`: the game brought to the front by the agent at once: she parks"]
    ending = "the agent stopping (ctl stop --quit)"
    assert after == [(ending, ending, Reply(False, "the agent is stopping (ctl stop --quit)"))]
    assert sup.wanted_park is None and marker.read()["wanted"] is None
    # Minimized: restored and brought to the front the same way, at once, then her park.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.minimized, world.front = True, False
    _typed(world, 1001.0)  # (Enter: the quit taken a second on, as ctl starts)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said()) and world.pages == []
    assert went[0][0] - 2.0 == pytest.approx(1002.25, abs=0.01)
    assert ("agent: `ctl stop --quit`: the game restored and brought to the front by the agent at once: she parks"
            in sup.said)
    # The game in front all along (a script's quit, say, someone maybe playing at it: the owner's words don't reach
    # it): she parks once nobody has used the keyboard or mouse for 10 s, nothing brought forward; with nobody at it
    # (the last input long ago), at once.
    for typed, parked in ((1001.5, 1011.5), (None, 1002.0)):
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _told(monkeypatch, world, _agent(world))
        world.input_at = 900.0
        if typed is not None:
            _typed(world, typed)
        t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
        assert world.fronted == [] and t[0].reply == Reply(True, WENT.said()), typed
        assert went[0][0] - 2.0 == pytest.approx(parked, abs=0.3), (typed, went)
    # The game behind with nobody at it (the last input long ago: a script's quit, say): the same, and the park wanted
    # meanwhile says so; the review of S1Z-quit-now found "the keyboard or mouse in use" said after it, and in that
    # park's why.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.input_at, world.front = 900.0, False
    wanted = []
    world.at(1002.1, lambda: wanted.append(sup.wanted_park.why))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said())
    assert wanted == ["`ctl stop --quit` with no hunt running (the game brought to the front by the agent)"]
    assert [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: ")] == [
        "agent: `ctl stop --quit`: the game brought to the front by the agent at once: she parks"]


def test_ctl_stop_quit_idle_with_the_keyboard_or_mouse_in_use_all_through_says_so_pages_it_and_keeps_the_park(
        monkeypatch, states):
    """`ctl stop --quit` idle with the game in front as it's taken (a script's quit, a remote shell's, someone maybe
    playing at it: the owner's answer 3 of 2026-11-25 doesn't reach it, so the quiet rule of the owner's answer (b) of
    2026-11-24's third round holds her park) and keys typed at it every 2 s all through its QUIT_WAIT_S (30 s from its
    taking): nothing brought forward (nothing to bring) and no park, nothing sent; at its end its reply says so plainly
    with why (the keyboard or mouse in use all through it: KEPT_IN_USE; she's where she was, and nothing watches her
    until the agent starts again: no park of the guard's promised, the guard ends with the agent), not ok, and it's
    paged as the agent's own pages go ([alerts] guard), whoever typed it maybe gone; the park wanted kept in the crash
    marker with the game's process it's wanted on, and after the agent's clean end its next start (`run --restart`'s
    new agent among them) wants it as it was, the guard's by its mode, said. With the game behind as it's taken (the
    console the keys go into), the same keys hold nothing: the agent brings the game to the front at once and she
    parks, ok, as the owner's answer 3 has it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _typed(world, 1002.0, 1100.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = f"not parked: {KEPT_IN_USE}"
    assert KEPT_IN_USE == ("the keyboard or mouse was in use all through its 30 s (she parks only 10 s after its last "
                           "use)")
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and world.fronted == []
    assert "the guard's" not in t[0].reply.said and went == [] and world.sent == [] and world.cuts == []
    assert len(world.pages) == 1 and 1032.0 <= world.pages[0][0] <= 1032.5
    assert world.pages == [_quit_page(world.pages[0][0], why)]
    assert f"agent: `ctl stop --quit`: she doesn't park yet: {IN_USE}" in sup.said
    assert (f"agent: `ctl stop --quit`: the keyboard or mouse in use: she parks once nobody has used the keyboard or "
            "mouse for 10 s, within 30 s, then the agent ends") in sup.said
    want = sup.wanted_park
    assert (want.why, want.urgent, want.by) == ("`ctl stop --quit` with no hunt running (the keyboard or mouse in use)",
                                                False, "ctl stop")
    assert marker.read()["wanted"] == {**dataclasses.asdict(want), "game": list(GAME)}
    # The agent's clean end (agent.main's shutdown marks it), then its next start, on the same game: wanted as it was.
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park == want
    assert (f"agent: the park the agent before still wanted as it ended ({want.why}): a park wanted, the guard's once "
            "the game is in front") in nxt.said
    # The guard off: said so, wanted all the same (the guard turned on makes it).
    settings.save({"guard": {"mode": "off"}})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park == want
    assert (f"agent: the park the agent before still wanted as it ended ({want.why}): a park wanted, but the guard is "
            "off: nothing parks her then") in nxt.said
    # The game behind as it's taken, the same keys typed all through (into the console): brought forward at once,
    # parked.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False
    _typed(world, 1001.0, 1100.0)  # (the quit taken at 1002, a second after its Enter: between two keys)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said()) and world.pages == []
    assert [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(1002.25, abs=0.01) and marker.read()["wanted"] is None


def test_the_park_kept_through_a_clean_end_isnt_wanted_after_a_relaunch_of_the_game(monkeypatch, states):
    """The park the agent before still wanted as it ended cleanly is wanted again only on the game's same process (a
    pid and when Windows says it started) and the map it watched between hunts: with the game started again since
    (another process), or no game window at the start, she's at login or in town, so none is wanted, said; with
    another map (`run --map`, [hunt] map changed), she may be on another, so none either, said (the review of S1X-quit
    found it carried and her idle hunter built on the new map's model); after an end that wasn't clean, the crash's
    rule alone (marker.left_behind: an urgent park if it was hunting, parking or retreating), the kept one not read."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    world.front = False
    _run(_agent(world), world, 1100.0, [(1002.0, Stop(quit=True))])
    marker.update(clean=True, children={})
    previous = marker.read()
    assert previous["wanted"]["game"] == list(GAME) and previous["map"] == MAP
    for game, present, dropped in (((GAME[0], GAME[1] + 1), True, "the game was started again since: she's at login "
                                                                   "or in town"),
                                   ((9999, GAME[1]), True, "the game was started again since: she's at login or in "
                                                           "town"),
                                   (GAME, False, "no game window now: a game started again has her at login or in "
                                                 "town")):
        nxt = _agent(world := World(t=3000.0), previous=previous)
        world.game, world.present = game, present
        _run(nxt, world, 3005.0)
        assert nxt.wanted_park is None, game
        assert f"agent: the park the agent before still wanted as it ended isn't wanted now: {dropped}" in nxt.said
    nxt = _agent(world := World(t=3000.0), previous=previous)
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is not None  # (the same game: wanted)
    # Another map between hunts: none, said; her idle hunter built on it all the same, no park asked of it.
    nxt = _agent(world := World(t=3000.0), previous=previous, map_id=OTHER_MAP)
    went = _moves(monkeypatch, world)
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None and went == [] and nxt.built == [("idle", OTHER_MAP)]
    assert (f"agent: the park the agent before still wanted as it ended isn't wanted now: the agent before watched map "
            f"{MAP}, this one map {OTHER_MAP}: she may be on another") in nxt.said
    # Not clean: its `wanted` isn't read; idle, the crash's rule wants none.
    nxt = _agent(world := World(t=3000.0), previous={**previous, "clean": False, "pid": 4243})
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None and not [line for line in nxt.said if "still wanted as it ended" in line]
    # A marker that can't be read: none, said.
    assert marker.carried({**previous, "wanted": {"why": "x"}}, lambda: GAME, MAP)[0] is None
    assert marker.carried({**previous, "wanted": None}, lambda: pytest.fail("asked"), MAP) == (None, None)
    old = {**previous, "wanted": {**previous["wanted"], "game": [GAME[0], None]}}  # (its start not known then)
    assert marker.carried(old, lambda: (GAME[0], 7), MAP)[0] is not None and marker.wanted(None, GAME) is None
    assert marker.wanted(WantedPark("x", False, 1.0, "y"), None) is None
    assert marker.carried({**old, "map": None}, lambda: (GAME[0], 7), None)[0] is not None  # (no map: none either)


def test_a_pass_dialog_not_seen_gone_is_kept_apart_from_any_park_and_read_on_the_same_game_alone():
    """agent.marker's `dialog` (the audit of run J found the next start's hold on a Lie Detector's pass dialog not seen
    gone kept inside a kept park alone, `wanted`): kept apart from any park (marker.dialog: UNSEEN, with the game's
    process it may be up on; none with no game window), and read by the next start on that same process alone
    (marker.unseen: a game started again has none up), whatever map the agent before watched, its end clean or not, a
    park kept or not; its game's process not read, held all the same (fail closed), and so with the game's process not
    told now (no game window, or Windows not telling: the review of 45c46985 found the hold dropped for the whole run
    by a window not found at the loop's start alone; a look that has it not up lifts it)."""
    kept = marker.dialog(GAME)
    assert kept == {"seen": marker.UNSEEN, "game": list(GAME)} and marker.dialog(None) is None
    assert marker.wanted(WantedPark("x", False, 1.0, "y"), GAME) == {"why": "x", "urgent": False, "t": 1.0, "by": "y",
                                                                     "game": list(GAME)}  # (no `dialog` in it)
    record = {"pid": 1, "clean": False, "state": "halted", "map": MAP + 1, "wanted": None, "dialog": kept}
    assert marker.unseen(record, lambda: GAME) and marker.unseen({**record, "clean": True}, lambda: GAME)
    assert not marker.unseen(record, lambda: (GAME[0], GAME[1] + 1))  # (the game started again since)
    assert not marker.unseen(record, lambda: (9999, GAME[1]))
    assert marker.unseen(record, lambda: None)  # (the game's process not told now: held, fail closed)
    assert not marker.unseen({**record, "dialog": None}, lambda: pytest.fail("asked"))
    assert not marker.unseen(None, lambda: pytest.fail("asked"))
    assert not marker.unseen({**record, "dialog": {"seen": "x", "game": list(GAME)}}, lambda: pytest.fail("asked"))
    assert marker.unseen({**record, "dialog": {"seen": marker.UNSEEN}}, lambda: GAME)  # (its game not read: held)
    assert marker.unseen({**record, "dialog": {**kept, "game": [GAME[0], None]}}, lambda: (GAME[0], 7))  # (not known)


def test_ctl_stop_now_quit_keeps_no_park_for_the_next_start(monkeypatch, states):
    """`ctl stop --now --quit` (the hard stop, then the agent's end): no park wanted after it, so none is kept for its
    next start (owner question 73), whatever was wanted before it (here a `ctl stop`'s with the game minimized); nor
    after a hard stop asked as the agent ends, in either order within one tick: the agent's end first (`submit`'s
    ended branch: none wanted, `_unkeep`), or the hard stop first and the agent's end before the loop's next tick
    (`ctl stop --now` or the Keeper's lab/STOP, then Ctrl+C at once: its gate shut at the loop's end, `_end` keeps
    none, its gate opened again before the marker's last write; the review of 2a30a90b found no test of that order)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    t = _run(sup, world, 1020.0, [(1002.0, Stop()), (1005.0, Stop(now=True, by="ctl stop --now"))])
    assert t[0].reply.ok and "a park wanted" in t[0].reply.said and t[1].reply.ok
    assert sup.wanted_park is None and marker.read()["wanted"] is None
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None
    # A hard stop asked as the agent ends (after `shutdown`, before its loop's end), or before it in the same tick: no
    # park kept either, and the next start wants none.
    for hard_first in (False, True):
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world)
        world.minimized = True
        hard = []

        def both(sup=sup, hard=hard, hard_first=hard_first):
            if not hard_first:
                sup.shutdown("Ctrl+C")
            hard.append(sup.submit(HardStop("stop-player")))
            if hard_first:
                sup.shutdown("Ctrl+C")
        world.at(1010.0, both)
        t = _run(sup, world, 1020.0, [(1002.0, Stop())])
        assert "a park wanted" in t[0].reply.said and client.stopped() is None, hard_first
        assert hard[0].reply.ok if not hard_first else hard[0].answered, hard_first
        assert sup.wanted_park is None and marker.read()["wanted"] is None, hard_first
        marker.update(clean=True, children={})
        nxt = _agent(world := World(t=3000.0), previous=marker.read())
        _run(nxt, world, 3005.0)
        assert nxt.wanted_park is None, hard_first
    # One taken once its loop has ended (agent.main still serves the control pipe through its shutdown's stops of the
    # player and perceive: `stop-player` sent at a reply that said the park is kept): none kept then either (the review
    # of S1X-quit found the marker's park left for the next start).
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert t[0].reply.said.endswith(KEPT) and marker.read()["wanted"]["game"] == list(GAME)
    late = sup.submit(HardStop("stop-player"))
    assert late.reply == Reply(True, "every plan cut; the agent is stopping (the test's end)")
    assert client.stopped() is not None and sup.wanted_park is None and marker.read()["wanted"] is None
    client.resume_all()  # (another process's start: its gate open)
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None


@pytest.mark.parametrize("when", [None, "the agent's end first", "the hard stop first", "after its loop's end"])
def test_no_pass_dialog_not_seen_gone_is_kept_for_the_next_start_after_a_hard_stop(monkeypatch, states, when):
    """Owner question 73 for the crash marker's `dialog` (a Lie Detector's pass dialog not seen gone as the agent ends,
    kept apart from any park: the audit of run J): idle, the game behind, the Lie Detector 1010 to 1040 (no retreat of
    the agent's own), its pass dialog up from 1038 (its look not known with the game behind), the agent's end at 1100
    halted in that dialog's wait. With no hard stop, the dialog kept (marker.dialog, the game's process), no park
    wanted; with a hard stop asked as the agent ends, in either order within one tick (the agent's end first: `submit`'s
    ended branch, `_unkeep`; the hard stop first: its gate shut at the loop's end, `_end`, opened again before the
    marker's last write: `_hard_end`), or once its loop has ended (`_unkeep`), none, as no park is kept then."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.lie_detector(1010.0, 1040.0)
    world.pass_dialog(1038.0, True)
    hard = []

    def both():
        if when == "the agent's end first":
            sup.shutdown("Ctrl+C")
        hard.append(sup.submit(HardStop("stop-player")))
        if when == "the hard stop first":
            sup.shutdown("Ctrl+C")
    if when in ("the agent's end first", "the hard stop first"):
        world.at(1100.0, both)
    _run(sup, world, 1100.0 if when is None or when == "after its loop's end" else 1200.0)
    assert _seq(states)[-1] == "halted (lie detector)" and sup.wanted_park is None, _seq(states)
    if when == "after its loop's end":
        assert marker.read()["dialog"] == DIALOG_KEPT  # (its loop's end kept it, the hard stop not come yet)
        both()
    try:
        assert marker.read()["wanted"] is None
        assert marker.read()["dialog"] == (DIALOG_KEPT if when is None else None), when
        assert when is None or hard[0].answered
    finally:
        client.resume_all()  # (another process's start: its gate open)


def test_ctl_stop_quit_waiting_for_the_game_waits_for_it_to_come_back_to_the_front(monkeypatch, states):
    """`ctl stop --quit` while the agent waits for the game (minimized) with Windows telling nothing of the
    foreground's changes (no hook: the agent's gate brings nothing forward then, `_front_quiet`): the same wait,
    QUIT_WAIT_S at most; restored to the front by the person within it, her idle hunter there, she parks (nobody at
    the keyboard or mouse), then the agent's end; not restored, no park, said with why (the gate's words) and paged,
    the park kept for the next start. With no game window at all (the game isn't running: closed, then the agent
    stopped, or `run --restart`), there's nothing to park: said at once, ok, nobody paged (the review of S1X-quit found
    "she isn't parked" pushed at each such end), nothing kept (she's in no game); so too once the game window is gone
    in its wait."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    world.at(1020.0, lambda: setattr(world, "minimized", False))  # (restored, in front)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == [] and world.fronted == []
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1020.0 <= went[0][0] - 2.0 <= 1020.5
    assert ("agent: `ctl stop --quit`: the game is minimized: the agent brings the game to the front itself and parks "
            "her as soon as its gate lets it, within 30 s, then the agent ends") in sup.said
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = f"not parked: {NOT_TOLD}"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == [] and world.sent == []
    assert world.pages == [_quit_page(world.pages[0][0], why)] and 1032.0 <= world.pages[0][0] <= 1032.5
    assert sup.wanted_park.why == "`ctl stop --quit` with no hunt running (the game is minimized)"
    assert marker.read()["wanted"]["game"] == list(GAME)
    for gone in (1000.0, 1020.0):  # (no game window at the quit, or gone in its wait)
        _grinds(monkeypatch, world := World())
        sup = _agent(world)
        world.front = False
        world.at(gone, lambda world=world: setattr(world, "present", False))
        t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
        assert t[0].reply == Reply(True, "no game is running (no game window): nothing to park"), gone
        assert world.pages == [] and marker.read()["wanted"] is None
        assert "agent: `ctl stop --quit`: no game is running (no game window): nothing to park" in sup.said


def _console(world: World, sup: Supervisor, at: float) -> None:
    """The console brought to the front at `at` (to type a command there), Windows telling it (Supervisor.foreground,
    as the agent's desktop thread does): while she hunts, a loss of hers (FrontWatch), and her hunt's stop for a quit
    brings the game back only on such a word (`_front_quiet`)."""
    world.at(at, lambda: (setattr(world, "front", False), sup.foreground(False)))


def test_ctl_stop_quit_while_she_hunts_stops_it_then_brings_the_game_forward_itself_and_she_parks(monkeypatch,
                                                                                                    states):
    """The owner's answers (b) of 2026-11-24's third round ("a quit during a hunt: the hunt's stop, then the same")
    and 3 of 2026-11-25: `ctl stop --quit` while she hunts with the game behind (the console in front, its typing the
    last input): her hunt's stop asked and its plans cut; at its first look with nothing to act on, the agent brings
    the game to the front itself at once (`_quit_hunt`, through its gate: a segment's rule but for its quiet), and her
    hunt's stop parks her at its next look (PARK's terms): ok, nobody paged, none kept, then the agent's end. Keys
    typed all through hold nothing back now (it had waited till FRONT_QUIET_S after the last). The game sent behind
    again each time it's brought forward, before her next look: Windows telling it, the hunt taken over at the third
    loss, the console's switch the first (no retreat, no park, the quit's reply saying so); with [hunt] focus_losses 0
    (never taken over), her hunt's stop ends with no retreat once QUIT_WAIT_S from the quit is over (not STOP_WAIT_S
    on: `_quit_hunt`), the reply says why plainly (SENT_BEHIND; no park of the guard's promised), paged, the park kept
    for the next start, nothing of her hunt's sent after the stop. Windows not telling those send-behinds, nothing
    brings the game forward again after the first (the review of S1J-quit-now: its word alone counts the loss), and
    the reply says so (UNTOLD_LEFT)."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _console(world, sup, 1010.0)
    _typed(world, 1010.0, 1011.0, every=0.5)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert t[1].reply == Reply(True, WENT.said()) and world.pages == [] and world.cuts == [1011.0]
    assert world.fronted == [pytest.approx(1011.0, abs=0.6)] and sup.sessions[0].over is Over.STOPPED
    assert [w[1:] for w in went] == [("STOP ASKED", "park", "there")] and went[0][0] - 2.0 >= world.fronted[0]
    assert went[0][0] - 2.0 <= world.fronted[0] + 0.6
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] >= 1010.0] and marker.read()["wanted"] is None
    assert "agent: `ctl stop --quit`: the game brought to the front by the agent at once: she parks" in sup.said
    # The keyboard or mouse in use all through (into the console): the same, at once.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _console(world, sup, 1010.0)
    _typed(world, 1010.0, 1200.0)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert t[1].reply == Reply(True, WENT.said()) and world.pages == [] and world.cuts == [1011.0]
    assert world.fronted == [pytest.approx(1011.0, abs=0.6)] and [w[1:] for w in went] == [
        ("STOP ASKED", "park", "there")]
    # Sent behind again each time it's brought forward, before her next look: Windows telling it (a loss each time,
    # FrontWatch, said as brought back at once for the quit, QUIT_BACK: the review of 11bc6e1f found it said "once
    # nobody has used the keyboard or mouse for 10 s"), the hunt taken over at the third, the console's switch the
    # first (the owner's answer 2 of 2026-11-19: no retreat, no park, none wanted, the front held), the quit's reply
    # saying so; never taken over ([hunt] focus_losses 0), no retreat at the quit's 30 s (1041), said why
    # (SENT_BEHIND), the park kept; Windows not telling the send-behinds, the game brought forward once alone, its gate
    # waiting on Windows' word (UNTOLD_LEFT), said why at the quit's 30 s; nor, from the console's switch on, the
    # agent's own bring-forward either (the desktop thread's words held up: the review of S1J-restart-park found the
    # game brought forward at every look then, 60 times in the quit's 30 s, on the word from before it), the same.
    for case in ("told", "never taken over", "untold", "untold, its return too"):
        _grinds(monkeypatch, world := World(), stop_waits=True)
        went = _moves(monkeypatch, world)
        sup = _told(monkeypatch, world, _agent(world))
        _console(world, sup, 1010.0)
        _typed(world, 1010.0, 1200.0)
        if case == "untold, its return too":
            world.at(1010.5, world.told.clear)

        def bring(real=world.bring_forward, world=world, sup=sup, told=not case.startswith("untold")) -> bool:  # (then
            came = real()                                                                       # sent behind again)
            world.at(world.t + 0.1, lambda: (setattr(world, "front", False), told and sup.foreground(False)))
            return came
        sup.ports.window.bring_forward = bring
        after = []
        world.at(1150.0, lambda sup=sup, after=after: after.append(sup.stopping()))
        policy = HuntPolicy(0, 10.0, focus_losses=0 if case == "never taken over" else 3)
        t = _run(sup, world, 1200.0, [(1001.0, Hunt(policy)), (1011.0, Stop(quit=True))])
        assert went == [] and world.cuts[0] == 1011.0 and not [s for s in world.sent if s[0] >= 1010.0], case
        assert 1011.0 <= world.fronted[0] <= 1011.6 and after == ["the agent stopping (ctl stop --quit)"], case
        if case == "told":
            taken = "the game sent behind 3 times in 2 s while she hunted"
            why = f"not parked: {TAKEN_NO_PARK} ({taken})"
            assert t[1].reply == Reply(False, f"{why}; {UNPARKED}") and sup.sessions[0].over is Over.TAKEN_OVER
            assert len(world.fronted) == 2 and [p[1] for p in world.pages] == [TAKEN_TITLE, QUIT_TITLE]
            assert world.cuts == [1011.0, pytest.approx(world.fronted[-1] + 0.1)]  # (the takeover's, its third loss)
            assert world.pages[1] == _quit_page(world.pages[1][0], why) and marker.read()["wanted"] is None
            assert QUIT_BACK == ("brought back to the front by the agent at once for `ctl stop --quit`, and she parks "
                                 "then")
            assert [line for line in sup.said if "sent behind while she hunts" in line] == [
                "agent: the game sent behind while she hunts (1 within 60 s; 3 end the hunt): brought back once nobody "
                "has used the keyboard or mouse for 10 s",  # (the console's switch, before the quit)
                f"agent: the game sent behind while she hunts (2 within 60 s; 3 end the hunt): {QUIT_BACK}"]
            continue
        if case.startswith("untold"):
            why = f"not parked: no retreat (the game couldn't be brought to the front in 30 s ({UNTOLD_LEFT}))"
            assert t[1].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and len(world.fronted) == 1
            assert f"agent: `ctl stop --quit`: she doesn't park yet: {UNTOLD_LEFT}" in sup.said
        else:
            why = f"not parked: no retreat ({SENT_BEHIND})"
            assert SENT_BEHIND == ("the game was sent behind again each time the agent brought it to the front in its "
                                   "30 s")
            assert t[1].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and "the guard's" not in t[1].reply.said
            assert len(world.fronted) >= 50 and world.fronted[-1] < 1041.0
        assert sup.sessions[0].over is Over.STOPPED and world.cuts == [1011.0], case
        assert world.pages == [_quit_page(world.pages[0][0], why)] and 1041.0 <= world.pages[0][0] <= 1042.0
        assert marker.read()["wanted"]["game"] == list(GAME)
    # Windows telling nothing of the foreground's changes (no hook): nothing brought forward; the person's click within
    # its wait, and her hunt's stop parks her at its next look.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1010.0, lambda: setattr(world, "front", False))
    world.at(1030.0, lambda: setattr(world, "front", True))  # (the person clicks the game)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert t[1].reply == Reply(True, WENT.said()) and world.pages == [] and world.fronted == []
    assert [w[1:] for w in went] == [("STOP ASKED", "park", "there")] and 1030.0 <= went[0][0] - 2.0 <= 1030.5
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] >= 1010.0] and marker.read()["wanted"] is None
    # Asked behind a hunt the loop takes first (both waiting for it): that hunt's stop, its reply the quit's still; her
    # stop's park ran and fell short: she's where it left her, not where she was (the review of S1X-quit).
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1001.0, Stop(quit=True))])
    assert t[1].reply == Reply(False, f"not parked: too late; {PARK_LEFT}{KEPT}")
    assert world.pages == [_quit_page(world.pages[0][0], "not parked: too late", PARK_LEFT)]
    assert sup.sessions[0].over is Over.STOPPED


def test_a_hunt_that_fails_in_a_restarts_stop_parking_her_first_says_run_restart(monkeypatch, states):
    """The owner's answer 2 of 2026-11-25: her hunt failing in her perception while the stop of a `run --restart` taken
    as a quit (its new agent's guard off) waits for the game (behind, Windows telling nothing till 1022): its park after
    the failure blocked by the game behind is no second failure, said in the restart's words, the wait goes on, and
    once the gate lets it the agent brings the game forward at once and she parks, its reply saying why first."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world), 1022.0)
    world.at(1010.0, lambda: setattr(world, "front", False))
    _typed(world, 1011.0, 1015.0)
    world.at(1020.0, lambda: setattr(world, "failure", _perception_failure()))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1011.0, dataclasses.replace(RESTART, next_guard="off"))])
    assert t[1].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_OFF})") and sup.sessions[0].over is Over.ERROR
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and world.fronted == [pytest.approx(1022.0, abs=0.3)]
    assert ("agent: her park after the failure came out short with the game not in front: no halt, `run --restart` "
            "waits for the game again") in sup.said and "halted (error)" not in _seq(states)


def _heard_from(monkeypatch, world: World, sup: Supervisor, at: float | None) -> Supervisor:
    """`sup`'s gate as live but for Windows' word of the foreground's changes, told only from `at` (None: never): till
    then nothing of the agent's brings the game forward (`_front_quiet`: "Windows tells nothing ..."), so a quit's stop
    waits for the game though its own bring-forward goes at once once it may."""
    _held_player(monkeypatch)
    world.told.append(sup.foreground)
    if at is not None:
        world.at(at, lambda: sup.foreground(world.front))
    return sup


def test_a_hunt_that_fails_as_its_quits_stop_waits_parks_her_first_then_answers(monkeypatch, states):
    """A hunt that fails while its `ctl stop --quit`'s stop waits for the game (behind, Windows telling nothing of the
    foreground's changes till 1022: nothing of the agent's brings it forward meanwhile): the failure as any first
    (said, paged "she's parking", her park after it, urgent), then the quit's reply, how she came out. That park
    blocked by the game behind (the console the quit was typed in), the quit goes back into its wait, QUIT_WAIT_S from
    its taking (the review of 2a30a90b found it answered at once, not parked and paged, the rest of the wait never
    waited): once the gate lets it, the agent brings the game to the front itself at once (the owner's answer 3 of
    2026-11-25, keys typed or not) and she parks (urgent still: the failure's), ok, nobody paged but for the failure; a
    failure in her perception (or her navigator) the same, its park short for the game behind no second failure that
    halts the agent (the review of S1X-quit found that halt answering the quit at once, "She can't park" paged and the
    agent ended, the rest of the wait not waited); the gate shut all through, not parked once that wait is over, said
    and paged then, the urgent park kept for the next start."""
    for failure, perception in ((RuntimeError("the player's pipe broke"), False), (_perception_failure(), True)):
        states.clear()
        _grinds(monkeypatch, world := World(), stop_waits=True)
        went = _moves(monkeypatch, world)
        sup = _heard_from(monkeypatch, world, _agent(world), 1022.0)
        world.at(1010.0, lambda: setattr(world, "front", False))
        _typed(world, 1011.0, 1015.0)  # (the quit typed, then its reply read: her looks stand still meanwhile)
        world.at(1020.0, lambda failure=failure: setattr(world, "failure", failure))
        t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
        assert t[1].reply == Reply(True, WENT.said()) and sup.sessions[0].over is Over.ERROR, failure
        assert [page[1] for page in world.pages] == ["MapleStory: the hunt failed"]
        assert [w[1:] for w in went] == [("PARK", "park", "there")]
        assert world.fronted == [pytest.approx(1022.0, abs=0.3)]
        assert went[0][0] - 2.0 >= world.fronted[0] and not [s for s in world.sent if 1010.0 <= s[0] < 1022.0]
        assert sup.last_outcome.by == "ctl stop" and marker.read()["wanted"] is None and sup.wanted_park is None
        assert "halted (error)" not in _seq(states)
        assert [line for line in sup.said if re.fullmatch(
            r"agent: `ctl stop --quit`: her park came out short with the game not in front \(not parked: blocked: the "
            r"game isn't in front\): the agent brings the game to the front itself at once and parks her, within "
            r"2[01] s, then the agent ends", line)]
        assert ("agent: her park after the failure came out short with the game not in front: no halt, `ctl stop "
                "--quit` waits for the game again" in sup.said) is perception
    # The gate shut all through (Windows never telling): answered once the wait from the quit (1011) is over, not at
    # the failure's blocked park.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world), None)
    world.at(1010.0, lambda: setattr(world, "front", False))
    _typed(world, 1011.0, 1100.0)
    world.at(1020.0, lambda: setattr(world, "failure", RuntimeError("the player's pipe broke")))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    why = f"not parked: {NOT_TOLD}"
    assert t[1].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and sup.sessions[0].over is Over.ERROR
    assert [page[1] for page in world.pages] == ["MapleStory: the hunt failed", QUIT_TITLE] and went == []
    assert world.pages[1] == _quit_page(world.pages[1][0], why) and 1041.0 <= world.pages[1][0] <= 1041.5
    want = sup.wanted_park
    assert (want.urgent, want.by) == (True, "the hunt's failure") and marker.read()["wanted"]["urgent"] is True
    # Brought back, but the quit's park short of a safe place: not parked, the park it leaves wanted urgent still.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world, there=False)
    sup = _heard_from(monkeypatch, world, _agent(world), 1022.0)
    world.at(1010.0, lambda: setattr(world, "front", False))
    _typed(world, 1011.0, 1015.0)
    world.at(1020.0, lambda: setattr(world, "failure", RuntimeError("the player's pipe broke")))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("PARK", "park", "not there")]
    assert t[1].reply == Reply(False, f"not parked: too late; {PARK_LEFT}{KEPT}")
    want = sup.wanted_park
    assert (want.urgent, want.by) == (True, "ctl stop") and marker.read()["wanted"]["urgent"] is True


def test_a_hard_stop_or_the_agents_end_during_the_quits_wait_ends_it_with_no_park(monkeypatch, states):
    """During `ctl stop --quit`'s wait for the game: a hard stop halts the agent as ever (HALTED(STOPPED), every plan
    cut, nothing sent after it), the quit answered with no park, said and paged, and none kept for the next start (owner
    question 73); the Lie Detector's alarm come, the agent halts on it (no retreat of its own: the game behind) and the
    quit waits it out (the owner's answer 1 of 2026-11-24), so the agent's end with the alarm still up (Ctrl+C on its
    console, the console's close, Windows' session's end: here the test's) answers it with no park, nothing moving her,
    the park kept, held at the next start for a look at the Lie Detector's pass dialog (the agent ended halted on its
    cycle, the dialog maybe up after it: KEPT_WHEN, the marker's `dialog`; the review of 8b5753a1), and its reply and
    page say plainly that the alarm stays up, its next start halted on it till `clear-alarm` and the park made only
    after that; the agent's end with the alarm down, so too, with no word of it, nor of the dialog."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1010.0, Stop(now=True, by="ctl stop --now"))])
    why = "not parked: stopped by ctl stop --now: every plan cut"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}")
    assert t[1].reply == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is "
                                     "sent until `ctl resume`")
    assert _seq(states)[-1] == "halted (stopped)" and went == [] and world.sent == [] and world.cuts == [1010.0]
    assert world.pages == [_quit_page(world.pages[0][0], why)] and world.pages[0][0] <= 1011.0
    assert marker.read()["wanted"] is None and sup.wanted_park is None
    # The Lie Detector's alarm come while it waits: halted on it, nothing moves her, the quit waiting it out till the
    # agent's end (1100), which answers it with the alarm's words.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.lie_detector(1010.0, None)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = "not parked: the agent is stopping (the test's end)"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED_UP}{KEPT_HELD}; {STAYS_KEPT}")
    assert _seq(states)[-1] == "halted (lie detector)" and went == [] and world.sent == [] and world.cuts == []
    assert world.pages == [_quit_page(1100.0, why, stays=STAYS_KEPT)]
    assert marker.read()["wanted"]["why"] == "`ctl stop --quit` with no hunt running (the game isn't in front)"
    assert marker.read()["dialog"] == DIALOG_KEPT
    # Ctrl+C on the agent's console as it waits (its shutdown): answered so, paged. (A fresh start: the crash marker
    # before it is the scenario above's, whose dialog not seen gone that start would hold her parks for, its own world
    # with no Lie Detector.)
    _grinds(monkeypatch, world := World())
    sup = _agent(world, previous=None)
    world.front = False
    t = _run(sup, world, 1030.0, [(1002.0, Stop(quit=True))])
    why = "not parked: the agent is stopping (the test's end)"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}")
    assert world.pages == [_quit_page(1030.0, why)] and marker.read()["wanted"]["game"] == list(GAME)
    assert "dialog" not in marker.read()["wanted"] and marker.read()["dialog"] is None


def test_ctl_stop_quit_halted_or_parking_or_with_no_idle_hunter(monkeypatch, states):
    """`ctl stop --quit` halted (here by a hard stop): no wait, no park, said plainly, in words for an agent that's
    ending (no `ctl resume` advice: the review of 2a30a90b), and paged; parking (a `ctl park` running), her park isn't
    stopped (as a plain `ctl stop` stops it where she is) but goes on to its end, the quit answered by how it came out;
    idle with no idle hunter (no map: the guard blind), none can be made: said at once."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(now=True, by="ctl stop --now")), (1005.0, Stop(quit=True))])
    why = "not parked: stopped already by a hard stop: nothing is sent"
    assert t[1].reply == Reply(False, f"{why}; {UNPARKED}") and went == [] and world.sent == []
    assert world.pages == [_quit_page(world.pages[0][0], why)] and world.pages[0][0] <= 1006.0
    # Parking: her park goes on to its end (10 s here), then the reply.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0})
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1002.0, Park()), (1004.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] >= 1012.0
    assert t[0].reply == t[1].reply == Reply(True, WENT.said()) and world.cuts == [] and world.pages == []
    # A plain `ctl stop` as she parks stops her park where she is, as before.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0})
    sup = _agent(world)
    _run(sup, world, 1100.0, [(1002.0, Park()), (1004.0, Stop())])
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")]
    # Idle with no idle hunter (no map): none to be made.
    _grinds(monkeypatch, world := World())
    sup = _agent(world, map_id=None)
    monkeypatch.setattr(settings, "map_source", lambda features, lab=None: (None, "none"))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert t[0].reply == Reply(False, f"not parked: no idle hunter to drive her with; {UNPARKED}")


def test_ctl_stop_quit_waiting_on_what_the_game_in_front_doesnt_mend_says_that(monkeypatch, states):
    """`ctl stop --quit` while the agent waits on what the game brought to the front doesn't mend: her idle hunter's
    failed build (a client size her eyes aren't calibrated for, which the window fix, a feature, doesn't set right in
    the wait; the perception service not up yet), tried again every BUILD_AGAIN_S meanwhile, or the desktop locked.
    The same wait (QUIT_WAIT_S), its log saying what it waits for; built within it, the game in front and nobody at
    the keyboard or mouse, she parks; not, its reply and its page say why, not that the game wasn't brought to the
    front (the review of S1X-quit: with the game in front all along, whoever did what QUIT_ASKED said was told they
    didn't)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    tries = []

    def unfit(map_id):
        tries.append(round(world.t, 2))
        raise RuntimeError("the client is 1920x1080: no calibration for it")
    sup.build = unfit
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    failed = f"her idle hunter not built on map {MAP} (RuntimeError: the client is 1920x1080: no calibration for it)"
    why = f"not parked: {failed}"
    assert world.front is True and t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}")
    assert world.pages == [_quit_page(world.pages[0][0], why)] and 1032.0 <= world.pages[0][0] <= 1032.5
    assert went == [] and world.sent == [] and tries == [1000.0, 1030.0]
    assert (f"agent: `ctl stop --quit`: {failed}: she parks once that's over and nobody has used the keyboard or mouse "
            "for 10 s, within 30 s, then the agent ends") in sup.said  # (the game in front all along: the quiet rule)
    # Built at its next try (the perception service up by then): she parks, the game in front.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    real, tries = sup.build, []

    def late(map_id):
        tries.append(round(world.t, 2))
        if len(tries) == 1:
            raise RuntimeError("the perception service isn't up yet")
        return real(map_id)
    sup.build = late
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == [] and tries == [1000.0, 1030.0]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1030.0 <= went[0][0] - 2.0 <= 1030.5
    # So with a `ctl park` waiting with it (posted at 1010): her build tried again all the same, as one waiting with a
    # quit is never taken by the loop (Supervisor._queued_command: the window fix's gate alone sees it), and she parks.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    real, tries = sup.build, []
    sup.build = late
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1010.0, Park())])
    assert t[0].reply == t[1].reply == Reply(True, WENT.said()) and tries == [1000.0, 1030.0]
    assert [w[1:] for w in went] == [("PARK", "park", "there")]
    # The desktop locked all along: that's why.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.locked = True
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = "not parked: the desktop is locked"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and world.sent == []
    assert [p[1] for p in world.pages] == ["MapleStory: the desktop is locked", QUIT_TITLE]
    assert world.pages[1] == _quit_page(world.pages[1][0], why)


def test_ctl_stop_quit_as_she_retreats_from_the_lie_detector_lets_her_retreat_end(monkeypatch, states):
    """`ctl stop --quit` while she retreats from the Lie Detector, the agent's own retreat (idle, the game in front,
    nobody playing her) or her hunt's: her retreat isn't stopped where she is, as a plain `ctl stop` stops it, but goes
    on to its end within her window, nothing cut; the quit answered by how it came out (there: ok, nobody paged), and
    nothing of the agent's own after it: no park at the alarm's clear, no resume of the hunt, nothing sent, a `ctl
    park` told the agent is stopping (its end next, which agent.main asks)."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1010.0, 1040.0)
    after = []
    world.at(1060.0, lambda: after.append((sup.stopping(), sup.submit(Park()).reply)))
    t = _run(sup, world, 1100.0, [(1012.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and 1018.0 <= went[0][0] <= 1018.5
    assert t[0].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}") and world.pages == []
    assert world.cuts == [] and not [s for s in world.sent if s[0] > went[0][0]]
    assert after == [("the agent stopping (ctl stop --quit)", Reply(False, "the agent is stopping (ctl stop --quit)"))]
    assert _seq(states)[-2:] == ["retreating", "halted (lie detector)"] and sup.wanted_park is None
    # Her hunt's retreat: it goes on, then the hunt is over (Over.STOPPED), no resume though the alarm clears.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1045.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1033.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and 1039.0 <= went[0][0] <= 1040.0
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert t[1].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}") and world.pages == []
    assert world.cuts == [] and not [s for s in world.sent if s[0] > went[0][0]]
    assert sup.stopping() == "the agent stopping (the test's end)" and len(sup.sessions) == 1


def test_what_is_queued_behind_a_quit_as_the_loop_takes_it_waits_with_it_or_is_refused(monkeypatch, states):
    """A `ctl park`, a plain `ctl stop` and a `ctl hunt` posted in the tick `ctl stop --quit` was, after it, before the
    loop takes it (its queue): as the loop takes the quit, the park and the stop wait with it, its reply theirs, and
    the hunt is refused at once (QUITTING), as each posted after it is; none left in the queue, taken by nothing till
    the agent's end."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))  # (the person clicks the game)
    tickets, early = [], []
    for cmd in (Stop(quit=True), Park(), Stop(), Hunt(HuntPolicy(0, 1.0))):
        world.at(1002.0, lambda cmd=cmd: tickets.append(sup.submit(cmd)))
    world.at(1003.0, lambda: early.append([ticket.reply for ticket in tickets]))
    _run(sup, world, 1100.0)
    assert early == [[None, None, None, Reply(False, QUITTING)]]
    assert [ticket.reply for ticket in tickets[:3]] == [Reply(True, WENT.said())] * 3 and not sup.sessions
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1030.0 <= went[0][0] - 2.0 <= 1030.5


def test_a_hunt_asked_once_a_quit_is_taken_is_refused_and_cancels_nothing_it_lets_run(monkeypatch, states):
    """A `ctl hunt` posted once `ctl stop --quit` is taken is refused at once (QUITTING: the agent ends after it), and
    cancels nothing the quit lets run: here a `ctl park`'s park running as the quit came, which goes on to its end, the
    quit answered by how it came out, nothing paged. The review of S1X-quit found that park cancelled for the hunt
    (QUITTING was said only while the quit waited for the game), a hunt that could never start, and the quit answered
    "not parked: cancelled", the rest of its minute not waited."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0})
    sup = _agent(world)
    t, early = [], []
    for at, cmd in ((1002.0, Park()), (1003.0, Stop(quit=True)), (1004.0, Hunt(HuntPolicy(0, 1.0)))):
        world.at(at, lambda cmd=cmd: t.append(sup.submit(cmd)))
    world.at(1004.5, lambda: early.append(t[2].reply))
    _run(sup, world, 1100.0)
    assert early == [Reply(False, QUITTING)] and not sup.sessions and "parking" in _seq(states)
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] >= 1012.0
    assert t[0].reply == t[1].reply == Reply(True, WENT.said()) and world.pages == [] and world.cuts == []


class _Guard(Feature):
    """The care feature faked as the guard stands down (agent.care.GuardFeature.on_stood_down: its note done, the
    Supervisor's park wanted dropped)."""

    def on_stood_down(self, by: str) -> None:
        super().on_stood_down(by)
        self.sup.wanted_park = None


def test_a_plain_stop_stops_the_quits_park_or_a_retreat_in_its_wait_where_she_is(monkeypatch, states):
    """A plain `ctl stop` while `ctl stop --quit`'s park runs (the game brought to the front) stops that park where she
    is at her next look, its plans cut and the guard stood down (no park wanted after it), as it stops any park; so
    for her retreat from the Lie Detector come as the game came to the front in the quit's wait (nothing cut: the
    alarm is up). The review of S1X-quit found it held back with the quit, the park or retreat run whole, where `ctl
    stop` is sent with the game left in front (a script, a scheduled task, a shell with no window of its own). Each
    is answered with the quit's reply, the agent's end next: where its park left her; the one that stopped her retreat
    told, as the quit starts to wait out that Lie Detector (the owner's answer 1 of 2026-11-24), that it waits with it,
    the quit's reply, how its park after it came out (the person off her keys: as the guard's park wanted after it
    would have), coming only once it's over, minutes on maybe (the minor of run H's hand-off: the test below); a `ctl
    park` asked as the park ran still waits with the quit, and a plain `ctl stop` before its park begins too (see the
    test above)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    guard = _Guard(world)
    sup = _with(guard, _agent(world, features=[guard]))
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))  # (the person clicks the game: her park, 30 s)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1033.0, Park()), (1036.0, Stop())])
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")] and 1036.0 <= went[0][0] <= 1036.25
    assert world.cuts == [1036.0] and not [s for s in world.sent if s[0] > 1036.25]
    why = "not parked: cancelled"
    assert t[0].reply == t[1].reply == t[2].reply == Reply(False, f"{why}; {PARK_LEFT}")
    assert world.pages == [_quit_page(world.pages[0][0], why, PARK_LEFT)]
    assert [h[2] for h in guard.hooks if h[0] == "on_stood_down"] == ["ctl stop"] and marker.read()["wanted"] is None
    # Her retreat from the Lie Detector, come as the game came to the front in the wait.
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))
    world.lie_detector(1030.0, 1050.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1031.0, Stop())])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "cancelled"), ("PARK", "park", "there")]
    assert 1031.0 <= went[0][0] <= 1031.25 and 1052.0 <= went[1][0] - 2.0 <= 1052.5  # (its clear's settle over)
    assert world.cuts == [] and _seq(states)[-4:] == ["retreating", "halted (lie detector)", "idle", "parking"]
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == []
    assert t[1].reply == Reply(False, f"the Lie Detector: {QUIT_WAITS_OUT}; `ctl stop` {WITH_QUIT}")


def test_a_stop_or_park_asked_while_a_quit_waits_out_a_lie_detector_is_told_so_at_once(monkeypatch, states):
    """The minor of run H's hand-off: a plain `ctl stop` or a `ctl park` asked while `ctl stop --quit` waits out a Lie
    Detector (from a second console, say, the quit's own waiting in its) waits with the quit as before, a try of the
    window fix's ended for it (`command_waiting`), but its reply, the quit's, came only at the quit's end, minutes on,
    past its own wait (STOP_SAY_S + REPLY_S, within its console's agent.control.STOP_REPLY_S): that console said "no
    answer in 360 s (...): it stands", though the quit went on as asked. Now it's told at once, not ok (she isn't known
    to be parked), what the quit waits for and what comes of it (QUIT_WAITS_OUT) and that the quit's own reply says how
    she came out: one asked in the wait-out as it's posted (what its console prints: `post`'s answer, no wait), one
    waiting with the quit as the wait-out starts (asked in its minute) then. At the quit's end those words hold: the
    Lie Detector over, she parked once the game was in front, the quit's reply saying so, the agent's end next, theirs
    the words they were told. A second `ctl stop --quit` posted in the wait-out (1250) is told nothing at once (a reply
    would have agent.main ask the agent's end mid-Lie Detector, its alarm up): it waits with the first, its reply the
    first's at its end (the review of S1Z-minors: untested)."""
    asked = []
    real_wait = Ticket.wait
    monkeypatch.setattr(Ticket, "wait", lambda self, timeout=None: asked.append(timeout) or real_wait(self, 0.0))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False  # (the console the quit was typed in is in front: no retreat of the agent's own)
    world.lie_detector(1010.0, 1500.0)  # (up for minutes: answered late, say)
    world.at(1510.0, lambda: setattr(world, "front", True))  # (the person at the game: she parks)
    t, early, posted, waiting = [], [], [], []
    for when, cmd in ((1005.0, Stop(quit=True)), (1007.0, Stop())):
        world.at(when, lambda cmd=cmd: t.append(sup.submit(cmd)))
    world.at(1011.0, lambda: early.append(t[1].reply))

    def ask(cmd):  # (a second console's `post`: its reply as it's posted, and what its console prints)
        ticket = sup.submit(cmd)
        posted.append((ticket.reply, sup.answer(ticket)))
    world.at(1100.0, lambda: ask(Stop()))
    world.at(1150.0, lambda: ask(Park()))
    world.at(1200.0, lambda: waiting.append(sup.command_waiting()))
    second = []  # (a second `ctl stop --quit` in the wait-out: waits with the first, its reply the first's at its end)
    world.at(1250.0, lambda: second.append(sup.submit(Stop(quit=True))) or second.append(second[0].reply))
    _run(sup, world, 1600.0)
    told = f"the Lie Detector: {QUIT_WAITS_OUT}"
    stop, park = Reply(False, f"{told}; `ctl stop` {WITH_QUIT}"), Reply(False, f"{told}; `ctl park` {WITH_QUIT}")
    assert early == [stop] and posted == [(stop, stop), (park, park)] and asked == [STOP_SAY_S + REPLY_S] * 2
    assert second[1] is None and second[0].reply == Reply(True, WENT.said())  # (the minor of S1Z-minors' review)
    assert waiting == ["a `ctl stop` waits with `ctl stop --quit`"]  # (waiting with it all the same)
    # The quit's end: the alarm cleared (1500, its settle to 1502), the game in front at 1510, its pass dialog seen gone
    # by its looks since (1512: not known with the game behind), she parks, answered.
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1512.0 <= went[0][0] - 2.0 <= 1512.5
    assert t[0].reply == Reply(True, WENT.said()) and at == [went[0][0]] and world.pages == []
    assert t[1].reply == early[0] and sup.stopping() is not None and marker.read()["wanted"] is None


def test_a_stop_waiting_with_a_quit_past_its_own_wait_says_what_it_waits_with(monkeypatch, states):
    """The minor of run H's hand-off: a `ctl stop` or `ctl park` waiting with `ctl stop --quit` whose wait goes on past
    its own (STOP_SAY_S + REPLY_S: a stop asked during her hunt's stop, say, then the quit's wait for the game again)
    is told, past it, that it waits with the quit, not ok, and what the quit waits for (QUITTING), not "no answer in
    360 s (...): it stands"; one answered in time has the quit's reply, as before (here at once on a fake wait: its own
    wait over while the quit waits for the game); one waiting with nothing has "it stands" still."""
    asked = []
    real_wait = Ticket.wait
    monkeypatch.setattr(Ticket, "wait", lambda self, timeout=None: asked.append(timeout) or real_wait(self, 0.0))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))  # (the person clicks the game: she parks)
    t, past = [], []
    for when, cmd in ((1005.0, Stop(quit=True)), (1010.0, Stop()), (1010.0, Park())):
        world.at(when, lambda cmd=cmd: t.append(sup.submit(cmd)))
    world.at(1011.0, lambda: past.extend(sup.answer(ticket) for ticket in t[1:]))
    _run(sup, world, 1100.0)
    assert past == [Reply(False, f"{QUITTING}; `ctl stop` {WITH_QUIT}"),
                    Reply(False, f"{QUITTING}; `ctl park` {WITH_QUIT}")]
    assert asked == [STOP_SAY_S + REPLY_S] * 2 and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert t[0].reply == t[1].reply == t[2].reply == Reply(True, WENT.said())
    assert sup.answer(Ticket(Stop())).said.endswith(": it stands")


def test_a_stop_posted_beside_a_quit_as_she_hunts_past_its_own_wait_says_what_it_waits_with(monkeypatch, states):
    """The review of S1Z-minors: a plain `ctl stop` posted beside `ctl stop --quit` as she hunts (both waiting on her
    hunt's stop, the end tickets of her hunt's session: no quit's wait made till its end, `_quitting` None) was told,
    past its own wait (STOP_SAY_S + REPLY_S: her hunt's stop's park a long one, say), "no answer in 360 s (...): it
    stands", the quit's reply coming seconds on. Now it's told what it waits with, as one in the quit's own wait is;
    both answered by the quit's reply at the park's end. Its words, a hunt's refused then and `ctl status` say her
    hunt's stop's rule (QUITTING_HUNT, QUIT_HUNT_PARKS: she parks at its next look with the game in front, whoever is
    at it), not the quiet rule of an idle quit's (QUITTING, QUIT_PARKS: the review of S1J-quit-now)."""
    real_wait = Ticket.wait
    monkeypatch.setattr(Ticket, "wait", lambda self, timeout=None: real_wait(self, 0.0))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 300.0})
    sup = _agent(world)
    t, past, told = [], [], []
    world.at(1001.0, lambda: t.append(sup.submit(Hunt(HuntPolicy(0, 10.0)))))
    world.at(1002.0, lambda: t.extend((sup.submit(Stop(quit=True)), sup.submit(Stop()))))
    world.at(1002.0, lambda: told.extend((sup.submit(Hunt(HuntPolicy(0, 1.0))).reply, sup.snapshot().quit)))
    world.at(1100.0, lambda: past.append(sup.answer(t[2])))
    _run(sup, world, 1400.0)
    assert QUIT_HUNT_PARKS == ("her hunt's stop parks her at its next look with the game in front, the game brought to "
                               "the front by the agent at once where it's behind")
    assert QUITTING_HUNT == (f"the agent is stopping: `ctl stop --quit` parks her first ({QUIT_HUNT_PARKS}), then it "
                             "ends")
    assert told == [Reply(False, QUITTING_HUNT), f"`ctl stop --quit`: {QUIT_HUNT_PARKS}, within 30 s, then the agent "
                                                 "ends"]
    assert past == [Reply(False, f"{QUITTING_HUNT}; `ctl stop` {WITH_QUIT}")]
    assert [w[1:] for w in went] == [("STOP ASKED", "park", "there")]
    assert t[1].reply == t[2].reply == Reply(True, WENT.said())


@pytest.mark.parametrize("case", ["no key player up", "a takeover's front held", "Windows not telling",
                                  "Windows not bringing it"])
def test_a_quits_own_bring_forward_goes_only_by_the_agents_gate_and_its_why_is_said(monkeypatch, states, case):
    """The owner's answers (b) of 2026-11-24's third round and 3 of 2026-11-25: the agent brings the game to the front
    for a `ctl stop --quit` itself, at once with no quiet rule (the quit's Enter a moment before holds nothing), but
    only through its own gate otherwise as it was (Supervisor.front_refused, as window.bring_to_front asks it too):
    with no key player up (a Lie Detector on screen would raise no alarm), with a takeover's front held (until `ctl
    hunt`), or with Windows telling nothing of the foreground's changes (no hook), nothing is brought forward, the
    gate's own words said at once as the quit is taken (not the keyboard's or mouse's use first: it had waited 10 s for
    nobody's input before it asked the rest); not parked at its wait's end (30 s from its taking), the gate's words its
    why, said and paged, the park kept for the next start. The gate letting it and Windows not bringing it (its
    foreground lock), the same, tried at once and at each tick, its why so."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    if case == "Windows not telling":
        _held_player(monkeypatch)
        why = "Windows tells nothing of the foreground's changes: the game isn't brought back"
    else:
        _told(monkeypatch, world, sup)
    if case == "no key player up":
        world.up = False
        why = "no key player up: a Lie Detector on screen would raise no alarm"
    elif case == "a takeover's front held":
        sup.front.hold("the hunt taken over (x)")
        why = "the hunt taken over (x): nothing brings the game forward until `ctl hunt`"
    elif case == "Windows not bringing it":  # (its foreground lock: the gate let it, nothing done; untested, the
        world.brings = False                 # review of S1Z-quit-now)
        why = "Windows didn't bring it there"
    tried, real = [], sup.ports.window.bring_forward

    def bring() -> bool:
        tried.append(round(world.t, 2))
        return real()
    sup.ports.window.bring_forward = bring
    world.front = False
    _typed(world, 1002.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    said = f"not parked: the game couldn't be brought to the front in 30 s ({why})"
    assert t[0].reply == Reply(False, f"{said}; {UNPARKED}{KEPT}") and world.fronted == [] and went == []
    assert world.pages == [_quit_page(world.pages[0][0], said)] and 1032.0 <= world.pages[0][0] <= 1032.5
    notes = [line for line in sup.said if "she doesn't park yet" in line]
    assert notes == [f"agent: `ctl stop --quit`: she doesn't park yet: {why}"], notes  # (at once: no quiet rule first)
    assert tried[:1] == ([1002.0] if case == "Windows not bringing it" else []), tried
    assert marker.read()["wanted"]["game"] == list(GAME)


@pytest.mark.parametrize("case", ["waiting, the game minimized", "hunting", "unlocked in its wait"])
def test_a_quits_own_bring_forward_never_comes_with_the_desktop_locked(monkeypatch, states, case):
    """The review of S1Z-quit-now: `ctl stop --quit` from a script or a remote shell while the PC is locked and nobody
    has touched it for 10 s. `_quit_front` was held off by the lock only through the state's why, which names no lock
    with the game minimized ("the game is minimized": `_why_waiting` asks the window first) nor as she hunts (her hunt's
    own, "waiting for the game (...)"): the agent restored the game and brought it forward behind the lock, for whoever
    unlocks the PC. It asks the desktop port itself now: nothing brought forward, nothing of hers sent, and the quit
    ends not parked at its wait's end, the lock its why. "unlocked in its wait" (the unlock typed at 1010): the game
    restored and brought to the front at once (the owner's answer 3 of 2026-11-25: the unlock's keys a moment before
    hold nothing), and she parks, ok."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.input_at = 900.0  # (nobody at the PC)
    if case == "hunting":  # (the game behind the lock's screen: her looks find it not in front; the port says locked)
        world.at(1005.0, lambda: (setattr(world, "front", False), sup.foreground(False)))
        sup.ports.desktop.locked = lambda: world.t >= 1005.0
        posts = [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1010.0, Stop(quit=True))]
    else:
        world.minimized, world.front, world.locked = True, False, True
        posts = [(1002.0, Stop(quit=True))]
    if case == "unlocked in its wait":
        world.at(1010.0, lambda: (setattr(world, "locked", False), setattr(world, "input_at", 1010.0)))
    t = _run(sup, world, 1200.0, posts)
    if case == "unlocked in its wait":
        assert world.fronted == [pytest.approx(1010.0, abs=TICK_S)] and t[-1].reply == Reply(True, WENT.said())
        assert [w[1:] for w in went] == [("PARK", "park", "there")] and not [s for s in world.sent if s[0] < 1010.0]
        return
    assert world.fronted == [] and went == [] and not [s for s in world.sent if s[0] >= 1005.0], case
    assert t[-1].reply.ok is False and LOCKED in t[-1].reply.said, t[-1].reply


def test_a_quit_with_the_game_in_front_and_the_input_not_told_says_that_not_the_game_not_brought(monkeypatch, states):
    """The review of dae952ff: `ctl stop --quit` idle with the game in front all along and Windows' last input not told
    (the desktop's input age None: someone counts as at the keyboard or mouse, so she doesn't park, as the quiet rule
    has it): nothing brought forward (nothing needs it), and at its wait's end, 30 s from its taking, its reply and page
    say why as it is (UNTOLD_IN_FRONT), the park kept for the next start as any quit's. It had said "the game couldn't
    be brought to the front in 30 s (whether the keyboard or mouse is in use can't be told)"."""
    assert UNTOLD_IN_FRONT == ("whether the keyboard or mouse was in use couldn't be told in its 30 s, the game in "
                               "front (she parks only once nobody has used either for 10 s)")
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    sup.ports.desktop.input_age = lambda: None
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = f"not parked: {UNTOLD_IN_FRONT}"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == [] and world.fronted == []
    assert world.pages == [_quit_page(world.pages[0][0], why)] and 1032.0 <= world.pages[0][0] <= 1032.5
    assert ("agent: `ctl stop --quit`: she doesn't park yet: whether the keyboard or mouse is in use can't be told"
            in sup.said) and marker.read()["wanted"]["game"] == list(GAME)


def _slow_bring(world: World, sup: Supervisor, take: float, came: bool) -> list:
    """The agent's own bring-forward (its window port's `bring_forward`, a `ctl stop --quit`'s) slowed at its first call
    as Windows' foreground lock has it live (window.bring_to_front: ports.FRONT_WAIT_S, the switch's fallback 1.5 s on):
    `take` s of the world's clock, its wait ended early once the Lie Detector's alarm is up (window.front_refused at its
    every poll), then the game in front (`came`, World.bring_forward) or not; later calls World.bring_forward's own.
    When each began, kept."""
    calls = []

    def bring() -> bool:
        calls.append(round(world.t, 2))
        if len(calls) > 1:
            return world.bring_forward()
        start = world.t
        while world.t < start + take - 1e-9:
            if world.alarm is not None:
                return False
            world.sleep(0.05)
        return came and world.bring_forward()
    sup.ports.window.bring_forward = bring
    return calls


@pytest.mark.parametrize("case", ["the Lie Detector in its wait", "the game brought there past it"])
def test_a_quits_bring_forward_straddling_its_waits_end_never_answers_it_in_its_tick(monkeypatch, states, case):
    """The review of dae952ff: `ctl stop --quit` at 1002 with the game behind (the console), its gate shut till 1029.5
    or 1030 (Windows telling nothing of the foreground's changes till then): its own bring-forward, at once from then,
    meets Windows' foreground lock and waits past the quit's wait's end (1032). The Lie Detector sighted in that wait
    (1032.2): not answered with the alarm up, the agent's end not asked, but halted on it and waited out (the owner's
    answer 1 of 2026-11-24), the game brought forward at the clear's settle's end (1062) to look at its pass dialog (not
    known with the game behind), seen gone DIALOG_GONE_S on, then its wait again from then: she parks, ok. The game come
    to the front by the switch's fallback past the wait's end (1032.2): she parks at the next tick (1032.45), ok,
    nobody paged. It had answered in that tick, "not parked: the game couldn't be brought to the front ... (Windows
    didn't bring it there)" with the alarm up and the agent ended with it, or "not parked: the game wasn't brought to
    the front in 30 s" with the game just brought there, paged, no park made."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    lie = case == "the Lie Detector in its wait"
    sup = _heard_from(monkeypatch, world, _agent(world), 1029.5 if lie else 1030.0)
    at = _answered_at(sup, world)
    world.front = False
    seen = []
    if lie:
        calls = _slow_bring(world, sup, 3.0, came=False)
        world.lie_detector(1032.2, 1060.0, forms=("mini-game",))  # (a test seen first: no window, no retreat)
        world.at(1033.0, lambda: seen.append((sup.stopping(), sup.snapshot().state, sup.snapshot().halt)))
    else:
        calls = _slow_bring(world, sup, 2.2, came=True)
    t = _run(sup, world, 1200.0, [(1002.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert world.pages == [] and at == [went[0][0]] and marker.read()["wanted"] is None
    if lie:
        assert calls[0] == 1029.5 and seen == [(None, State.HALTED, Halt.LIE_DETECTOR)] and len(world.fronted) == 1
        assert 1062.0 <= world.fronted[0] <= 1062.5
        assert went[0][0] - 2.0 == pytest.approx(world.fronted[0] + DIALOG_GONE_S, abs=0.01)
        return
    assert calls == [1030.0] and world.fronted == [1032.2] and went[0][0] - 2.0 == pytest.approx(1032.45, abs=0.01)


class _FixTry:
    """The window fix's tick in a quit's wait faked (agent.care.WindowFeature.quit_tick, by its own gate): from `at`,
    one try of `took` s (its Alt+Enter, then its hold), its keys Windows' last input (the agent's own: `pressed_at`, as
    the real one keeps it), the game sent behind within it at `behind` by nobody's input (a window come up by itself)."""

    def __init__(self, world: World, at: float, took: float, behind: float):
        self.world, self.at, self.took, self.behind = world, at, took, behind
        self.pressed_at, self.tries = None, []

    def quit_tick(self, now: float) -> None:
        if self.tries or now < self.at:
            return
        self.tries.append(now)
        self.pressed_at = self.world.input_at = now
        self.world.at(self.behind, lambda: setattr(self.world, "front", False))
        self.world.sleep(self.took)


def test_no_bring_forward_begins_once_a_quits_wait_is_over_after_the_window_fixs_try(monkeypatch, states):
    """The review of dae952ff: `ctl stop --quit` at 1002 waiting on her idle hunter's failed build (a client at a size
    her eyes can't read), the game in front and nobody at the PC: the window fix's tick in its wait (`_quit_fix`) runs a
    try from 1030 (its build tried again then) past the wait's end (1032), 3 s, the game sent behind within it (1031)
    by nobody's input. Once that try is over the wait is over too: no bring-forward begins then (its gate would let it:
    the keys the fix's own), and the quit is answered at once, not parked, the failed build's words; nothing brought in
    front of whatever came up after the wait."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    fix = _FixTry(world, 1030.0, 3.0, 1031.0)
    sup = _told(monkeypatch, world, _agent(world, features=[fix]))
    sup.build = lambda map_id: (_ for _ in ()).throw(RuntimeError("not calibrated at 3840x2160 yet"))
    world.input_at = 900.0
    at = _answered_at(sup, world)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert fix.tries == [1030.0] and world.front is False and world.fronted == [] and went == []
    assert at == [1033.0] and t[0].reply.said.startswith(f"not parked: her idle hunter not built on map {MAP} "
                                                         "(RuntimeError: not calibrated at 3840x2160 yet)")


def test_a_features_tick_failing_in_a_restarts_wait_parking_her_first_says_run_restart(monkeypatch, states):
    """The window fix's tick in the wait of a `run --restart` taken as a quit (its new agent's guard off: the owner's
    answer 2 of 2026-11-25), WAITING on her idle build that failed at the client's size: one that fails is said once,
    in the restart's words, and stops nothing; at the wait's end, not parked, the build's why."""
    class Broken:
        def quit_tick(self, now: float) -> None:
            raise RuntimeError("its tick broke")
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, features=[Broken()]))
    sup.build = lambda map_id: (_ for _ in ()).throw(RuntimeError("not calibrated at 3840x2160 yet"))
    world.input_at = 900.0
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True, restart=True, by=RUN_RESTART, next_guard="off",
                                                next_map=MAP))])
    said = [line for line in sup.said if "a feature's tick in" in line]
    assert said == ["agent: a feature's tick in `run --restart`'s wait failed (RuntimeError: its tick broke)"]
    assert t[0].reply.said.startswith(f"not parked: her idle hunter not built on map {MAP} (RuntimeError: not "
                                      "calibrated at 3840x2160 yet)") and t[0].reply.said.endswith(f"({NEXT_OFF})")


# `run --restart`'s quit (Stop's `restart`, by RUN_RESTART as agent.main posts it: the owner's answer (a) of
# 2026-11-24's third round): the agent ends at once with no park of its own and no wait for the game, the park it wants
# passed to the new agent; its words where it made none
RESTART = Stop(quit=True, restart=True, by=RUN_RESTART, next_map=MAP, next_guard="on")
PASSED = ("the new agent wants her parked, on this game and map: its guard's once the game is in front and nobody "
          "plays her")
OTHER = 10002074  # (a map other than MAP: a hunt's `ctl hunt --map`, or the one a new agent will watch)


def _as_restart(said: str) -> str:
    """A `ctl stop --quit`'s words as a `run --restart` taken as a quit says them (Supervisor._said_as)."""
    return said.replace("`ctl stop --quit`", "`run --restart`")


def test_run_restart_idle_ends_the_agent_at_once_passing_its_park_to_the_new_agent(monkeypatch, states):
    """`run --restart` with the agent idle and the game behind the console it's typed in: no wait for the game and no
    park of the old agent's own (nothing sent, nothing brought forward): answered at once, the park a quit would have
    made wanted and kept in lab/session.json, said in its reply and lab/agent.log, nobody paged (the new agent takes her
    over: no "she isn't parked"); the agent's end next. The new agent, after the clean end, wants it as it was, its
    guard's once the game is in front. A park wanted already (a `ctl stop` with the game minimized) is passed on as it
    was; with no game window, nothing to park, none kept. It had waited a minute for the person's click, then paged "she
    isn't parked"."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    at = _answered_at(sup, world)
    world.front = False
    _typed(world, 1002.0)
    ending = []
    world.at(1050.0, lambda: ending.append(sup.stopping()))
    t = _run(sup, world, 1100.0, [(1002.0, RESTART)])
    said = f"not parked: {RESTARTS}; she's where she was, and {PASSED}"
    assert t[0].reply == Reply(False, said) and at == [1002.0] and ending == ["the agent stopping (run --restart)"]
    assert world.pages == [] and world.fronted == [] and went == [] and world.sent == [] and world.cuts == []
    assert f"agent: `run --restart`: {said} (nobody paged: the new agent takes her over)" in sup.said
    want = sup.wanted_park
    assert (want.why, want.urgent, want.by) == ("`run --restart` with no hunt running (idle)", False, "run --restart")
    assert marker.read()["wanted"] == {**dataclasses.asdict(want), "game": list(GAME)}
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park == want
    assert (f"agent: the park the agent before still wanted as it ended ({want.why}): a park wanted, the guard's once "
            "the game is in front") in nxt.said
    # A park wanted already (`ctl stop` with the game minimized): passed on as it was, at once.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.minimized = True
    t = _run(sup, world, 1100.0, [(1002.0, Stop()), (1010.0, RESTART)])
    assert t[1].reply == Reply(False, f"not parked: {RESTARTS}; she's where she was, and {PASSED}")
    assert marker.read()["wanted"]["why"] == "`ctl stop` with no hunt running (the game is minimized)"
    assert world.fronted == [] and world.pages == []
    # No game window: nothing to park, none kept.
    _grinds(monkeypatch, world := World())
    sup = _agent(world)
    world.present = False
    t = _run(sup, world, 1100.0, [(1002.0, RESTART)])
    assert t[0].reply == Reply(True, NOTHING_TO_PARK) and marker.read()["wanted"] is None and world.pages == []
    # The guard off by the file this agent reads (`ctl guard off`, say): the new agent's guard is the restart's to tell
    # (its request's `guard`: on here), so it's passed on, whose: the new agent's guard's.
    settings.save({"guard": {"mode": "off"}})
    _grinds(monkeypatch, world := World())
    sup = _agent(world)
    world.front = False
    t = _run(sup, world, 1100.0, [(1002.0, RESTART)])
    assert t[0].reply == Reply(False, f"not parked: {RESTARTS}; she's where she was, and {PASSED}")


def test_run_restart_while_she_hunts_stops_the_hunt_with_no_park_and_passes_it_on(monkeypatch, states):
    """`run --restart` while she hunts: her hunt stopped (its plans cut) with no park of the agent's own, at its next
    look whether the game is in front (a script's restart) or behind (the console: no wait for it, `_quit_hunt`), the
    session over (Over.STOPPED), said in its log as `run --restart`'s; the park its stop would have made wanted and
    passed to the new agent, said, nobody paged, nothing of her hunt's sent after it. Her hunt's own park at its end
    (its time up's) as it runs: let end, the quit answered by how it came out (parked: ok, none passed)."""
    for front in (True, False):
        _grinds(monkeypatch, world := World(), stop_waits=True)
        went = _moves(monkeypatch, world)
        sup = _told(monkeypatch, world, _agent(world))
        at = _answered_at(sup, world)
        if not front:
            world.at(1010.0, lambda world=world: setattr(world, "front", False))
        t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, RESTART)])
        said = f"not parked: her hunt stopped: {RESTARTS}; she's where she was, and {PASSED}"
        assert t[1].reply == Reply(False, said) and sup.sessions[0].over is Over.STOPPED, front
        assert len(at) == 1 and 1011.0 <= at[0] <= 1012.0 and world.cuts == [1011.0] and went == [], front
        assert world.pages == [] and world.fronted == [] and not [s for s in world.sent if s[0] > 1011.5], front
        assert ("STOP ASKED: `ctl stop`: `run --restart`: no park of the agent's own, a park wanted, the new agent's. "
                "The hunt ends: she stays where she is (a park wanted, passed to the new agent)") in sup.said, front
        assert marker.read()["wanted"]["game"] == list(GAME), front
    # Asked as her hunt's time up's park runs (10 s): that park let end, then answered, ok, none passed on.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0})
    sup = _told(monkeypatch, world, _agent(world))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 0.25))), (1018.0, RESTART)])
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] >= 1025.0
    assert t[1].reply == Reply(True, WENT.said()) and marker.read()["wanted"] is None and world.pages == []
    # Her hunt failing as the restart's stop of it is pending (the game behind): the failure said and paged, but no
    # park after it of the agent's own (a hunt's failure parks her otherwise), its urgent park passed on.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.at(1010.0, lambda: setattr(world, "front", False))
    world.at(1011.0, lambda: setattr(world, "failure", RuntimeError("the player's pipe broke")))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, RESTART)])
    assert sup.sessions[0].over is Over.ERROR and went == [] and world.fronted == []
    assert t[1].reply == Reply(False, "not parked: blocked: run --restart: no park of the agent's own; she's where she "
                                      f"was, and {PASSED}")
    assert world.pages[0][1:3] == ("MapleStory: the hunt failed", "the hunt failed: RuntimeError: the player's pipe "
                                   "broke; she stays where she is (run --restart: the park passed to the new agent)")
    assert len(world.pages) == 1 and marker.read()["wanted"]["urgent"] is True


def test_run_restart_lets_a_park_moving_her_end_and_waits_out_a_lie_detector_under_way(monkeypatch, states):
    """What `run --restart` lets finish first (the owner's answer (a) of 2026-11-24's third round): a park moving her as
    it comes (a `ctl park`'s, 10 s) goes on to its end, the restart answered by how it came out (parked: ok; short: the
    park wanted passed on), with no wait for the game after it; a Lie Detector under way (the alarm up from 1010, the
    game behind) is waited out as a quit waits one out (the agent and its key player up, HALTED's why saying so, its
    gate bringing nothing of the old agent's forward, RESTART_HOLDS), and at its clear's settle (1052) its pass dialog,
    not known with the game behind, is looked at, the game brought to the front by the agent for that alone (nobody at
    the keyboard or mouse: a quit's rule), and seen gone (1054) the agent ends at once, the park wanted after it passed
    on, no park of its own, nobody paged."""
    for there in (True, False):
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, took={"park": 10.0}, there=there)
        sup = _told(monkeypatch, world, _agent(world))
        t = _run(sup, world, 1100.0, [(1002.0, Park()), (1004.0, RESTART)])
        assert [w[1:] for w in went] == [("PARK", "park", "there" if there else "not there")], there
        assert went[0][0] >= 1012.0 and world.pages == [] and world.fronted == [], there
        if there:
            assert t[1].reply == t[0].reply == Reply(True, WENT.said()) and marker.read()["wanted"] is None
        else:
            assert t[1].reply == Reply(False, f"not parked: too late; she's where her park left her, and {PASSED}")
            assert marker.read()["wanted"]["why"] == "not parked: too late"
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    at = _answered_at(sup, world)
    world.front = False
    world.lie_detector(1010.0, 1050.0)
    seen = []
    world.at(1030.0, lambda: seen.append((sup.snapshot().why, sup.snapshot().quit, sup.front_refused(),
                                          sup.front_refused(plan=True))))
    t = _run(sup, world, 1100.0, [(1020.0, RESTART), (1025.0, Hunt(HuntPolicy(0, 1.0))), (1026.0, Stop())])
    said = f"not parked: the Lie Detector is over: {RESTARTS}; she's where she was, and {PASSED}"
    assert t[0].reply == Reply(False, said) and at == [1054.0] and world.pages == [] and went == []
    # (a hunt asked meanwhile refused in the restart's words, a stop told at once what it waits with: the review of
    # S1Z-quit-now found neither tested)
    assert t[1].reply == Reply(False, RESTARTING) and not sup.sessions
    assert t[2].reply == Reply(False, f"the Lie Detector: {RESTART_WAITS_OUT}; `ctl stop` {WITH_QUIT}")
    assert seen == [(f"{ALARM_UP}; {RESTART_WAITS_OUT}", "`run --restart` waits out the Lie Detector, then the agent "
                                                         "ends", RESTART_HOLDS, RESTART_HOLDS)]  # (nothing of its own)
    assert marker.read()["wanted"]["why"] == "after the Lie Detector" and world.fronted == [1052.0]
    looked = f"agent: `run --restart`: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}"
    assert world.sent == [] and looked in sup.said
    assert f"agent: the Lie Detector: {RESTART_WAITS_OUT} (its alarm, its recording, her retreat where one is made " \
           "and its pages go on as with no quit asked)" in sup.said
    # Her hunt's retreat from a Lie Detector as the restart comes (1033): her hunt's stop leaves her cancel alone (no
    # park of its own, not a held stop's cancel), so that retreat goes on to its end, nothing cut, then the restart
    # answered by how it came out, the hunt over with no resume though the alarm clears.
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1045.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1033.0, RESTART)])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and 1039.0 <= went[0][0] <= 1040.0
    assert sup.sessions[0].over is Over.STOPPED and sup.sessions[0].resumes == 0
    assert t[1].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}") and world.pages == []
    assert world.cuts == [] and world.fronted == [] and not [s for s in world.sent if s[0] > went[0][0]]


def test_run_restart_keeps_no_park_after_a_hard_stop_and_ends_a_quits_wait_at_once(monkeypatch, states):
    """A hard stop keeps its rule under `run --restart` (owner question 73): taken halted by one, or one come as it
    waits out a Lie Detector, no park kept for the new agent, said, nobody paged. A restart asked while a `ctl stop
    --quit` waits (its keys going on) makes that wait the restart's: the agent ends at once, both answered so, the park
    passed on, nobody paged."""
    _grinds(monkeypatch, world := World())
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(now=True, by="ctl stop --now")), (1005.0, RESTART)])
    assert t[1].reply == Reply(False, "not parked: stopped already by a hard stop: nothing is sent; she's where she "
                                      "was, and no park passes to the new agent (none after a hard stop)")
    assert world.pages == [] and marker.read()["wanted"] is None
    _grinds(monkeypatch, world := World())
    sup = _agent(world)
    world.front = False
    world.lie_detector(1010.0, None)
    t = _run(sup, world, 1100.0, [(1020.0, RESTART), (1030.0, Stop(now=True, by="ctl stop --now"))])
    assert t[0].reply == Reply(False, f"not parked: stopped by ctl stop --now: every plan cut; she's where she was, "
                                      f"and no park passes to the new agent (none after a hard stop); {STAYS}")
    assert world.pages == [] and marker.read()["wanted"] is None and _seq(states)[-1] == "halted (stopped)"
    # A quit's wait (the game in front, keys going on at it: the quiet rule holding her park), then `run --restart`
    # (1010): ended at once, the park passed on.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    at = _answered_at(sup, world)
    _typed(world, 1002.0, 1100.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1010.0, RESTART)])
    said = f"not parked: {RESTARTS}; she's where she was, and {PASSED}"
    assert t[0].reply == t[1].reply == Reply(False, said) and len(at) == 1 and 1010.0 <= at[0] <= 1010.5
    assert world.pages == [] and went == [] and marker.read()["wanted"]["game"] == list(GAME)


@pytest.mark.parametrize("case", ["no alarm", "the alarm up", "the alarm come in its tick"])
def test_run_restart_halted_on_an_error_or_as_an_alarm_comes_waits_a_lie_detector_under_way_out(monkeypatch, states,
                                                                                                case):
    """`run --restart` halted on an error (her hunt failing in her perception at 1010, her park after it short:
    HALTED(ERROR)): no halt lifted, nothing sent, the agent ended at once (1030), the failure's urgent park passed on,
    nobody paged for it. With the Lie Detector's alarm up then (1027 to 1050, a test seen first: no retreat), which an
    error's halt doesn't halt on: the Lie Detector under way waited out first (the owner's answer (a) of 2026-11-24's
    third round: ending mid-test cuts its recording and leaves the alarm up, the new agent starting halted on it), out
    of the error's halt onto the Lie Detector's (said), `ctl status` saying it waits it out, the agent's end not asked
    while it's up; at its clear's settle (1052), the end, the park passed on. So too with the alarm come within the tick
    that takes the restart (her idle build's second, 1000.5): not answered with it up, waited out, the park wanted after
    it passed on. The review of dae952ff found both answered at once with the alarm up, the agent ended with it."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world, took={"park": 2.0}, there=False)
    sup = _agent(world)
    at = _answered_at(sup, world)
    seen, went = [], []
    if case == "the alarm come in its tick":
        real = sup.build

        def slow(map_id):  # (her idle build at the agent's start: a second, the alarm come in it)
            world.sleep(1.0)
            return real(map_id)
        sup.build = slow
        world.lie_detector(1000.5, 1030.0, forms=("mini-game",))
        world.at(1010.0, lambda: seen.append((sup.stopping(), sup.snapshot().state, sup.snapshot().halt)))
        t = _run(sup, world, 1200.0, [(1000.2, RESTART)])
        said = f"not parked: the Lie Detector is over: {RESTARTS}; she's where she was, and {PASSED}"
        assert t[0].reply == Reply(False, said) and at == [1032.0] and world.sent == [] and world.pages == []
        assert seen == [(None, State.HALTED, Halt.LIE_DETECTOR)] and marker.read()["wanted"]["why"] == \
            "after the Lie Detector"
        assert not [line for line in sup.said if "`ctl stop --quit`" in line]  # (no quit's wait said: none is)
        return
    world.at(1010.0, lambda: setattr(world, "failure", _perception_failure()))
    if case == "the alarm up":
        world.lie_detector(1027.0, 1050.0, forms=("mini-game",))  # (a test seen first: no window, no retreat)
        world.at(1040.0, lambda: seen.append((sup.stopping(), sup.snapshot().state, sup.snapshot().halt,
                                              sup.snapshot().why, sup.snapshot().quit)))
    world.at(1028.0, lambda: went.append(_moves(monkeypatch, world)))  # (her moves from now: none)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1030.0, RESTART)])
    assert "halted (error)" in _seq(states) and went == [[]] and QUIT_TITLE not in [p[1] for p in world.pages]
    assert marker.read()["wanted"]["why"] == "not parked: too late" and marker.read()["wanted"]["urgent"] is True
    if case == "no alarm":
        assert t[1].reply == Reply(False, f"not parked: {RESTARTS}; she's where she was, and {PASSED}")
        assert at == [1030.0] and _seq(states)[-1] == "halted (error)"
        assert not [line for line in sup.said if "out of it" in line]
        return
    said = f"not parked: the Lie Detector is over: {RESTARTS}; she's where she was, and {PASSED}"
    assert t[1].reply == Reply(False, said) and at == [1052.0]
    assert seen == [(None, State.HALTED, Halt.LIE_DETECTOR, f"{ALARM_UP}; {RESTART_WAITS_OUT}",
                     "`run --restart` waits out the Lie Detector, then the agent ends")]
    assert ("agent: `run --restart` halted on an error (the hunt failed (perception) and she couldn't park: `ctl "
            "resume`) with the Lie Detector's alarm up: out of it onto the Lie Detector's halt, to wait that out "
            "first") in sup.said


@pytest.mark.parametrize("case", ["waiting for the game", "the loop's queue", "posted as its session is made",
                                  "a quit, the game back", "the loop's queue, parking her first",
                                  "posted as its session is made, parking her first"])
def test_no_hunt_asked_before_a_restart_starts_after_it_nor_parks_her(monkeypatch, states, case):
    """The review of dae952ff: a hunt asked while the game was minimized (1002: it starts once the game is back), then
    the game restored and `run --restart` posted in the same tick (1010): the hunt it would have started is withdrawn
    as the restart is taken (said in its reply), no session started, nothing sent or brought forward, no park of the old
    agent's own, the restart's park passed on. It had started the hunt, whose stop, the restart's taken as a plain one,
    parked her, the old agent's own park. A hunt and a restart posted at once (the loop takes the hunt first), or the
    restart posted as the hunt's session is made: the hunt refused (RESTARTING), none started. So too behind a restart
    whose new agent won't take her park over (its guard off here: the owner's answer 2 of 2026-11-25), taken as a quit,
    the hunt refused in its words (not a hunt started only to be stopped), and she parks first by the quit's rule (the
    game in front, nobody at it since 1000: at 1010, 10 s on). A `ctl stop --quit` in place of the restart: the hunt
    waiting for the game withdrawn the same way, and she parks by the quit's rule (nobody at the PC), no hunt's stop of
    hers."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    at = _answered_at(sup, world)
    if case.startswith(("the loop's queue", "posted as its session is made")):
        first = case.endswith("parking her first")
        restart = dataclasses.replace(RESTART, next_guard="off") if first else RESTART
        posts, late = [(1001.0, Hunt(HuntPolicy(0, 10.0)))], []
        if case.startswith("the loop's queue"):
            posts.append((1001.0, restart))
        else:
            made = sup.session_for

            def session_for(policy):  # (the restart posted as the hunt's session is made: a race of the lock's)
                late.append(sup.submit(restart))
                return made(policy)
            sup.session_for = session_for
        t = _run(sup, world, 1100.0, posts) + late
        assert t[0].reply == Reply(False, _as_restart(QUITTING) if first else RESTARTING), case
        assert not [s for s in sup.sessions if s.over is not None or s.segments]  # (none started)
        assert not sup.sessions or case.startswith("posted as its session is made")
        if first:
            assert t[1].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_OFF})") and world.pages == []
            assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] - 2.0 == pytest.approx(
                1010.0, abs=TICK_S + 0.01) and marker.read()["wanted"] is None
            return
        assert went == [] and world.sent == []
        assert t[1].reply == Reply(False, f"not parked: {RESTARTS}; she's where she was, and {PASSED}")
        assert at == [1001.25] and world.pages == [] and marker.read()["wanted"]["by"] == RUN_RESTART
        return
    world.minimized = True
    world.input_at = 900.0  # (nobody at the PC)
    late = []

    def both():  # (the game restored, and the restart or the quit posted, in one tick)
        world.minimized = False
        late.append(sup.submit(RESTART if case == "waiting for the game" else Stop(quit=True)))
    world.at(1010.0, both)
    t = _run(sup, world, 1100.0, [(1002.0, Hunt(HuntPolicy(0, 10.0)))])
    assert t[0].reply == Reply(True, "the hunt starts once the game is back (the game is minimized)", hunt=1)
    assert not sup.sessions and f"agent: {WITHDRAWN}" in sup.said and world.pages == []
    if case == "waiting for the game":
        assert late[0].reply == Reply(False, f"not parked: {RESTARTS}; {WITHDRAWN}; she's where she was, and "
                                             f"{PASSED}")
        assert went == [] and world.sent == [] and at == [1010.0] and marker.read()["wanted"]["by"] == RUN_RESTART
        return
    assert late[0].reply == Reply(True, f"{WENT.said()}; {WITHDRAWN}") and at == [went[0][0]]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] - 2.0 == pytest.approx(1010.0, abs=0.01)


def test_run_restart_as_she_hunts_lets_her_retreat_from_a_lie_detector_come_before_her_next_look_run(monkeypatch,
                                                                                                      states):
    """`run --restart` while she hunts asks her hunt's stop with no park of the agent's own and her session's cancel
    left alone (agent.session.Stop.ask's `cancel`): the Lie Detector come with it (1011.2), before her hunt's next look
    (1011.5), that look ends her hunt on the stop, and her retreat from the Lie Detector, which the alarm up makes the
    end's (`_after`), goes on to its end (4 s, there), as with no restart asked; the restart waits the Lie Detector out
    and is answered at its clear's settle (1032) by how her retreat came out, nothing cut, nobody paged. With the cancel
    set it would have stopped where she was at its first look."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1011.2, 1030.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.2, RESTART)])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and went[0][0] == 1015.5
    assert sup.sessions[0].over is Over.STOPPED and sup.sessions[0].resumes == 0 and sup.sessions[0].stop.parks is False
    assert t[1].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}") and at == [1032.0]
    assert world.cuts == [] and world.pages == [] and not [s for s in world.sent if s[0] > went[0][0]]


def test_run_restart_as_she_hunts_says_how_a_safety_stops_retreat_at_the_hunts_end_came_out(monkeypatch, states):
    """The reviews of S1Z-quit-now and of 126edf74 (a path untested): `run --restart` taken while she hunts (1020.0),
    her hunt's segment ended at its next look by a safety stop all the same (her hunter's own checks before its stop's:
    a run of touches, say), its retreat let run to its end (the restart's stop leaves the session's cancel alone:
    agent.session.Stop.ask), the alarm down: the restart's reply at the hunt's end says how that retreat came out
    (`_said_hunt_restart`: parked, ok, none passed on), not that her hunt stopped with no park of its own."""
    from gamelab.behavior import grind

    class Runner:  # (her hunt's segment: a step every 0.5 s, the safety stop at 1020 before her stop is looked at)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            while True:
                if world.t >= 1020.0:
                    raise SafetyStop(30.0, 5.0, 10, 100.0)
                if self.tour.h.stop_asked():
                    raise StopAsked()
                world.send("hunt")
                world.sleep(0.5)
    world = World()
    monkeypatch.setattr(grind, "Grind", Runner)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1020.0, RESTART)])
    assert sup.sessions[0].over is Over.SAFETY_STOP and [w[1:] for w in went] == [("SAFETY STOP", "stop", "there")]
    assert t[1].reply == Reply(True, WENT.said()) and marker.read()["wanted"] is None


def test_run_restart_as_she_hunts_tells_a_stop_beside_it_and_a_hunt_asked_that_it_restarts(monkeypatch, states):
    """The review of 126edf74 (paths untested): `run --restart` taken while she hunts (1020.05, between her hunt's
    looks: its stop asked, the restart's ticket waiting at the hunt's end, her next look at 1020.5), a plain `ctl stop`
    posted beside it (1020.1), its reply looked at
    past its own wait (1020.2, as `answer` does once its STOP_SAY_S and REPLY_S are over): told it waits with the
    restart, in the restart's words (`_with_quit` with no wait made yet: RESTARTING, not the quit's QUITTING_HUNT); and
    a `ctl hunt` posted then (1020.3) refused in the restart's words too (`_hunt_posted`: RESTARTING)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    mine, seen = [], []
    world.at(1020.1, lambda: mine.append(sup.submit(Stop())))
    world.at(1020.2, lambda: seen.append(sup.answer(mine[0], timeout=0.0)))
    world.at(1020.3, lambda: mine.append(sup.submit(Hunt(HuntPolicy(0, 10.0)))))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1020.05, RESTART)])
    assert seen == [Reply(False, f"{RESTARTING}; `ctl stop` {WITH_QUIT}")]
    assert mine[1].reply == Reply(False, RESTARTING) and sup.sessions[0].over is Over.STOPPED
    assert t[1].reply.said.startswith(f"not parked: her hunt stopped: {RESTARTS}") and mine[0].reply == t[1].reply


def test_her_pets_hold_on_a_pass_dialog_not_known_ends_at_a_look_and_comes_back_with_a_lie_detector(monkeypatch):
    """(Supervisor.dialog_unsure: her pet's tend waits for a look that has the pass dialog not up since the agent's
    start or a Lie Detector's last alarm, the review of S1Z-ld-dialog) Held at the start with the game behind (its look
    not known), DIALOG_UNSURE; a look that has it not up ends the hold; the Lie Detector's alarm read up after it (the
    loop's tick, a hunt's wait: `_alarm_read`), held again, a look made before that read saying nothing of it; ended
    by a look since that has it not up."""
    world = World()
    sup = _agent(world)
    world.front = False
    assert sup.dialog_unsure() == DIALOG_UNSURE
    world.front = True  # (a look at the game's own size: not up)
    assert sup.dialog_unsure() is None
    world.t += 1.0
    sup._alarm_read({"reason": "lie_detector"})
    assert sup.dialog_unsure() == DIALOG_UNSURE  # (its look as old as that read: before it, so nothing of it)
    world.t += 1.0
    assert sup.dialog_unsure() is None


def test_answer_gives_the_reply_of_a_ticket_answered_as_its_wait_ran_out(monkeypatch):
    """The review of 126edf74 (a path untested): a stop's ticket answered in the instant between its wait's timeout and
    `answer` taking the lock (`ticket.answered`): its reply is that one, not "no answer in ... s: it stands"."""
    world = World()
    sup = _agent(world)
    ticket = Ticket(Stop())
    real = ticket.wait

    def wait(timeout=None):  # (its wait over, nothing yet; its reply given right after)
        got = real(0.0)
        ticket.answer(Reply(True, WENT.said()))
        return got
    ticket.wait = wait
    assert sup.answer(ticket, timeout=0.0) == Reply(True, WENT.said())


def test_run_restart_posted_in_a_quits_park_cut_short_by_the_game_sent_behind_ends_it_at_once(monkeypatch, states):
    """`ctl stop --quit` idle with the game behind (1002): the agent brings the game forward itself at once (1002) and
    she parks (10 s); the console clicked (1004) and `run --restart` typed there (1005), which makes the quit's wait its
    own: her park refused with the game behind (1007) is answered at once by how it came out, where it left her, the
    park passed to the new agent, both tickets alike, nobody paged; no wait again for the game (a restart never waits
    for it: `_quit_again`), nor its log line."""
    _grinds(monkeypatch, world := World())
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    at = _answered_at(sup, world)
    world.front = False
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    _clicked(world, 1004.0, False)  # (the console clicked, to type the restart there)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1005.0, RESTART)])
    said = f"not parked: stopped: the player refused a plan; she's where her park left her, and {PASSED}"
    assert went == [(1007.0, "park", "refused")] and world.fronted == [1002.0] and at == [1007.0]
    assert t[0].reply == t[1].reply == Reply(False, said) and world.pages == []
    assert not [line for line in sup.said if "her park came out short" in line]
    assert marker.read()["wanted"]["why"] == "not parked: stopped: the player refused a plan"


@pytest.mark.parametrize("case", ["as the quit's park is chosen", "as her hunt's time up's park begins"])
def test_run_restart_posted_just_before_a_park_begins_has_no_park_of_the_old_agents_run(monkeypatch, states, case):
    """The review of S1Z-quit-now: a check-then-act gap in what "already moving her" means for `run --restart`, posted
    from another thread in between (live a matter of microseconds to milliseconds; here at the very step):
    - "as the quit's park is chosen": a `ctl stop --quit` with the game in front and nobody at it, the restart posted
      after `_quit_tick` read its wait's `restart` and before it took its park under the lock: the park ran whole;
    - "as her hunt's time up's park begins": a hunt's time up (15 s), the restart posted after `_segment` had looked
      at the session's stop for a park and before her park took its cancel (the restart's stop leaving the session's
      cancel alone, as it must for a retreat or park already moving her): that park ran whole too.
    Each sends nothing now: the restart's end at once (no park of its own), or that park begun with its cancel set."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.input_at = 900.0  # (nobody at it: she would park at once)
    posted = []
    restart = RESTART
    if case == "as the quit's park is chosen":
        real = sup._dialog_after_front

        def dialog_after_front():  # (its last read before the park's lock: the restart posted right then)
            if not posted:
                posted.append(sup.submit(restart))
            return real()
        sup._dialog_after_front = dialog_after_front
        posts = [(1002.0, Stop(quit=True))]
    else:
        real_park = Supervisor._park

        def park(self, activity, cancel=None):
            if not posted and self.session is not None:  # (her time up's park, still HUNTING)
                posted.append(self.submit(restart))
            return real_park(self, activity, cancel)
        monkeypatch.setattr(Supervisor, "_park", park)
        posts = [(1001.0, Hunt(HuntPolicy(0, 0.25)))]
    t = _run(sup, world, 1100.0, posts)
    assert posted and posted[0].reply is not None and not posted[0].reply.ok, case
    assert not [s for s in world.sent if s[1] == "park"] and all(w[3] != "there" for w in went), (case, went)
    assert RESTARTS in posted[0].reply.said or "run --restart" in posted[0].reply.said


@pytest.mark.parametrize("case", ["another map", "her hunt on another map", "the guard off", "the guard on alert only",
                                  "not told", "its map not told", "no map here", "the same map, the guard on"])
def test_run_restart_whose_new_agent_wont_take_her_park_over_parks_her_first_by_the_quits_rule(monkeypatch, states,
                                                                                                case):
    """The owner's answer 2 of 2026-11-25: `run --restart` whose new agent won't take over the park this agent would
    pass it, by what the restart's request tells of that agent (Stop's `next_map`, `next_guard`: agent.main's
    `_next_agent`), is taken as a `ctl stop --quit` (`_first_park`): she parks first by the quit's rule, then the agent
    ends. Typed in the console (the game behind, Windows telling the switch: 1010), its request taken at 1012:
    - "another map": idle on MAP, the new agent to watch OTHER ([hunt] map, `--map`): the agent brings the game to the
      front itself at once (1012) and she parks (PARK's terms), ok, "parked ...; parked before the agent ends, as the
      new agent won't take her park over (it will watch map OTHER, not map MAP, where she is)", nobody paged, none
      kept, said in lab/agent.log as it's taken; `ctl status` says so meanwhile, and a hunt asked is refused in its
      words;
    - "her hunt on another map": hunting on OTHER (`ctl hunt --map`), the new agent to watch MAP: her hunt's stop, the
      game brought forward at once at her next look, parks her (STOP ASKED's park);
    - "the guard off", "the guard on alert only" (`--guard`, `--no-controller` or lab/settings.toml as the new agent
      will read it): the same as the first, for that;
    - "not told" (an older `run --restart`'s request), "its map not told" (none resolved: no [hunt] map, no hunt
      recorded, none named): the same, fail closed;
    - "no map here" (this agent watches none, so no idle hunter): no park to make, so not parked, at once, said and
      paged, the new agent not parking her either (its start drops the park, the marker's map none);
    - "the same map, the guard on": the new agent takes it over: the agent ends at once, no park of its own, nothing
      brought forward, the park passed on (the owner's answer (a) of 2026-11-24's third round, as before).
    Run I's audit found the park passed on and dropped by a new agent on another map (marker.carried), or never made
    by one whose guard was off or on alert only, she left where her hunt stopped, nobody paged, the console having said
    the new agent would park her."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, map_id=None if case == "no map here" else MAP))
    hunting = case == "her hunt on another map"
    restart = {"another map": dataclasses.replace(RESTART, next_map=OTHER),
               "the guard off": dataclasses.replace(RESTART, next_guard="off"),
               "the guard on alert only": dataclasses.replace(RESTART, next_guard="alert"),
               "not told": Stop(quit=True, restart=True, by=RUN_RESTART),
               "its map not told": dataclasses.replace(RESTART, next_map=None)}.get(case, RESTART)
    why = {"another map": f"it will watch map {OTHER}, not map {MAP}, where she is",
           "her hunt on another map": f"it will watch map {MAP}, not map {OTHER}, where she is",
           "the guard off": NEXT_OFF, "the guard on alert only": NEXT_ALERT, "not told": NEXT_UNTOLD,
           "its map not told": NEXT_UNTOLD,
           "no map here": f"it will watch map {MAP}, and no map she's on is known here"}.get(case)
    assert (NEXT_OFF, NEXT_ALERT, NEXT_UNTOLD) == ("its guard will be off", "its guard will be on alert only",
                                                   "the map it will watch or its guard's mode isn't told")
    _console(world, sup, 1010.0)
    _typed(world, 1010.0, 1011.5, every=0.5)  # (`run --restart` typed there, its request taken half a second on)
    seen = []
    world.at(1012.1, lambda: seen.append((sup.snapshot().quit, sup.submit(Hunt(HuntPolicy(0, 1.0))).reply,
                                          sup.front_refused(plan=True))))
    posts = [(1001.0, Hunt(HuntPolicy(OTHER, 10.0)))] if hunting else []
    t = _run(sup, world, 1100.0, posts + [(1012.0, restart)])
    if case == "no map here":
        said = f"not parked: no idle hunter to drive her with; she's where she was, and {WONT_PARK} ({why})"
        assert t[-1].reply == Reply(False, said) and went == [] and world.fronted == []
        assert world.pages == [(1012.0, QUIT_TITLE, f"`run --restart`: not parked: no idle hunter to drive her with. "
                                f"The agent is ending: she's where she was, and {WONT_PARK} ({why})", False, "guard")]
        return
    if why is None:
        assert t[-1].reply == Reply(False, f"not parked: {RESTARTS}; she's where she was, and {PASSED}")
        assert world.fronted == [] and went == [] and world.pages == [] and marker.read()["wanted"]["by"] == RUN_RESTART
        assert not [line for line in sup.said if "won't take her park over" in line]
        return
    assert FIRST == "parked before the agent ends, as the new agent won't take her park over"
    assert t[-1].reply == Reply(True, f"{WENT.said()}; {FIRST} ({why})") and world.pages == [], case
    assert world.fronted == [pytest.approx(1012.0, abs=0.6)] and marker.read()["wanted"] is None, case
    assert [w[1:] for w in went] == [("STOP ASKED" if hunting else "PARK", "park", "there")], case
    assert went[0][0] - 2.0 <= world.fronted[0] + 0.6 and sup.last_outcome.by == ("`ctl stop`" if hunting else
                                                                                   RUN_RESTART)
    assert (f"agent: `run --restart`: the new agent won't take her park over ({why}): she parks first by `ctl stop "
            "--quit`'s rule, then the agent ends") in sup.said
    assert [line for line in sup.said if line.startswith("agent: `run --restart`: the game ")] == [
        "agent: `run --restart`: the game brought to the front by the agent at once: she parks"]
    assert not [line for line in sup.said if "`ctl stop --quit`:" in line], case
    if hunting:
        assert sup.sessions[0].over is Over.STOPPED and seen[0][1] == Reply(False, _as_restart(QUITTING_HUNT))
        return
    assert seen == [(f"`run --restart` (the new agent won't take her park over: {why}): {QUIT_PARKS}, within 30 s, "
                     "then the agent ends", Reply(False, _as_restart(QUITTING)), _as_restart(QUIT_HOLDS))]
    assert _as_restart(QUITTING) == (f"the agent is stopping: `run --restart` parks her first ({QUIT_PARKS}), then it "
                                     "ends")


def test_a_restart_parking_her_first_not_parked_in_its_30_s_says_so_plainly_and_pages(monkeypatch, states):
    """The owner's answer 2 of 2026-11-25: `run --restart` whose new agent's guard will be off, taken as a quit, with
    the game in front as it's taken (a script's restart, someone maybe playing at it) and keys typed at it all through:
    the quiet rule holds her park, nothing brought forward and nothing sent; at its QUIT_WAIT_S (1032) its reply says
    plainly she isn't parked, why, where she is and that the new agent won't park her and why (no park of the next
    start's promised: its guard off), in lab/agent.log too, paged ("MapleStory: she isn't parked", in its words), the
    park kept, the agent's end asked as `run --restart`'s; a `ctl stop` asked meanwhile waits with it, told past its
    own wait what it waits with in its words."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _typed(world, 1001.0, 1100.0)
    ending = []
    world.at(1050.0, lambda: ending.append(sup.stopping()))
    t = _run(sup, world, 1100.0, [(1002.0, dataclasses.replace(RESTART, next_guard="off"))])
    why = f"not parked: {KEPT_IN_USE}"
    left = f"she's where she was, and {WONT_PARK} ({NEXT_OFF})"
    assert WONT_PARK == "the new agent won't park her"
    assert t[0].reply == Reply(False, f"{why}; {left}") and went == [] and world.fronted == [] and world.sent == []
    assert len(world.pages) == 1 and 1032.0 <= world.pages[0][0] <= 1032.5
    assert world.pages == [(world.pages[0][0], QUIT_TITLE, f"`run --restart`: {why}. The agent is ending: {left}",
                            False, "guard")]
    assert f"agent: `run --restart`: {why}; {left}" in sup.said and ending == ["the agent stopping (run --restart)"]
    assert f"agent: `run --restart`: she doesn't park yet: {IN_USE}" in sup.said
    want = sup.wanted_park
    assert (want.why, want.by) == ("`run --restart` with no hunt running (the keyboard or mouse in use)", RUN_RESTART)
    assert [line for line in sup.said if "`ctl stop --quit`" in line] == [
        f"agent: `run --restart`: the new agent won't take her park over ({NEXT_OFF}): she parks first by `ctl stop "
        "--quit`'s rule, then the agent ends"]
    assert (f"agent: `run --restart`: the keyboard or mouse in use: {QUIT_QUIET}, within 30 s, then the agent ends"
            in sup.said)
    assert marker.read()["wanted"] == {**dataclasses.asdict(want), "game": list(GAME)}


def test_a_restart_parking_her_first_waits_out_a_lie_detector_then_parks_her_by_option_b(monkeypatch, states):
    """The owner's answers 2 of 2026-11-25 and 1 of 2026-11-24: `run --restart` whose new agent's guard will be on
    alert only, taken as a quit (1005, the game behind, its gate shut till 1012.5: Windows telling nothing of the
    foreground's changes till then), the Lie Detector come in its wait (1012 to 1050): waited out as a quit's, the
    agent and its key player up, HALTED's why in its words; at the clear's settle (1052) the game brought to the front
    to look at the pass dialog, seen gone 1054, its wait again, and she parks once nobody has used the keyboard or
    mouse for 10 s (the owner's option B of 2026-11-24's second round, nobody since 1005), ok, then the agent ends."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world), 1012.5)
    world.front = False
    _typed(world, 1004.5)
    world.lie_detector(1012.0, 1050.0)
    seen = []
    world.at(1040.0, lambda: seen.append((sup.stopping(), sup.snapshot().state, sup.snapshot().why,
                                          sup.command_waiting())))
    t = _run(sup, world, 1200.0, [(1005.0, dataclasses.replace(RESTART, next_guard="alert")), (1030.0, Stop())])
    waits = _as_restart(QUIT_WAITS_OUT)
    assert seen == [(None, State.HALTED, f"{ALARM_UP}; {waits}", "a `ctl stop` waits with `run --restart`")]
    assert t[1].reply == Reply(False, f"the Lie Detector: {waits}; `ctl stop` {WITH_QUIT}")
    assert (f"agent: the Lie Detector: {waits} (its alarm, its recording, her retreat where one is made and its pages "
            "go on as with no quit asked)") in sup.said
    assert _as_restart(LIE_OVER) in sup.said and f"agent: `run --restart`: {LOOK_FRONT}" in sup.said
    assert t[0].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_ALERT})") and world.pages == []
    assert world.fronted == [1052.0] and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 >= 1054.0 and marker.read()["wanted"] is None


def test_a_restart_as_her_hunts_stack_is_built_on_another_map_parks_her_first(monkeypatch, states):
    """The owner's answer 2 of 2026-11-25, fail closed: `run --restart` posted as her hunt's stack is built (`ctl hunt
    --map OTHER`, the agent's map between hunts MAP), its new agent to watch OTHER, the hunt's map. Ended at once with
    no park of its own, the restart's stop would cut that start short (its build's next step: agent.build's `stopped`),
    no stack built, so the map between hunts would stay MAP, the crash marker's, and the new agent, on OTHER, would
    drop the park promised it. Where the map she's kept on as the agent ends isn't known so, the restart is taken as a
    quit: her start goes on, and her hunt's stop parks her at its first look, then the agent ends, said."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    made, late = sup.session_for, []
    restart = dataclasses.replace(RESTART, next_map=OTHER)

    def session_for(policy):  # (the restart posted as its stack is built, which its stop then cuts short)
        session = made(policy)
        build = session.build

        def built(policy):
            late.append(sup.submit(restart))
            if session.stop.stopping() is not None:
                raise StopAsked()
            return build(policy)
        session.build = built
        return session
    sup.session_for = session_for
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(OTHER, 10.0)))]) + late
    why = f"her hunt on map {OTHER} has no stack built yet: the map she's kept on as this agent ends isn't known"
    assert t[1].reply == Reply(True, f"{WENT.said()}; {FIRST} ({why})") and world.pages == []
    assert [w[1:] for w in went] == [("STOP ASKED", "park", "there")] and sup.map_id == OTHER
    assert marker.read()["wanted"] is None and marker.read()["map"] == OTHER


@pytest.mark.parametrize("case", ["her park cut short", "halted on an error", "her hunt's stop, sent behind once"])
def test_a_restart_parking_her_first_says_run_restart_wherever_a_quit_says_its_own_name(monkeypatch, states, case):
    """The owner's answer 2 of 2026-11-25: a `run --restart` taken as a quit, its new agent not taking her park over
    (its guard off here), says `run --restart` in lab/agent.log wherever a `ctl stop --quit` says its own name, never
    "`ctl stop --quit`" but for the rule it parks her by (`_who`, `_said_as`):
    - "her park cut short": idle with the game behind (1002), brought to the front at once and her park begun, the
      console clicked (1004): her park refused with the game behind (1007), its wait again, said, the game brought back
      at once (1007.25), and she parks;
    - "halted on an error": her hunt failing in her perception, her park after it short (HALTED(ERROR)), the restart
      at 1030: out of that halt as `ctl park` takes her out of it, said, and she parks; a `ctl resume` after its reply
      told the agent is stopping for it;
    - "her hunt's stop, sent behind once": the game sent behind again, Windows telling it, once after the agent brought
      it forward for her hunt's stop: the loss said as brought back at once for `run --restart`, and she parks."""
    _grinds(monkeypatch, world := World(), stop_waits=case.startswith("her hunt's"))
    restart = dataclasses.replace(RESTART, next_guard="off")
    if case == "her park cut short":
        went = _parks_need_the_game_in_front(monkeypatch, world)
        sup = _told(monkeypatch, world, _agent(world))
        world.front = False
        _typed(world, 1001.5)
        _clicked(world, 1004.0, False)
        t = _run(sup, world, 1100.0, [(1002.0, restart)])
        assert went == [(1007.0, "park", "refused"), (1017.5, "park", "there")] and world.fronted == [1002.0, 1007.25]
        assert (f"agent: `run --restart`: her park came out short with the game not in front (not parked: stopped: the "
                f"player refused a plan): {QUIT_FRONTS}, within 25 s, then the agent ends") in sup.said
    elif case == "halted on an error":
        _moves(monkeypatch, world, took={"park": 2.0}, there=False)
        sup = _agent(world)
        world.at(1010.0, lambda: setattr(world, "failure", _perception_failure()))
        moved = []
        world.at(1028.0, lambda: moved.append(_moves(monkeypatch, world)))  # (there from now)
        t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1030.0, restart), (1040.0, Resume())])
        t = t[1:]
        assert "halted (error)" in _seq(states) and t[1].reply == Reply(False, "the agent is stopping (run --restart)")
        assert ("agent: `run --restart` halted on an error (the hunt failed (perception) and she couldn't park: `ctl "
                "resume`): out of it as `ctl park` takes her out of it, to park her") in sup.said
        assert [w[1:] for w in moved[0]] == [("PARK", "park", "there")]
    else:
        went = _moves(monkeypatch, world)
        sup = _told(monkeypatch, world, _agent(world))
        _console(world, sup, 1010.0)
        _typed(world, 1010.0, 1011.5, every=0.5)
        sent = []

        def bring(real=world.bring_forward) -> bool:  # (sent behind again once, Windows telling it)
            came = real()
            if not sent:
                sent.append(world.t)
                world.at(world.t + 0.1, lambda: (setattr(world, "front", False), sup.foreground(False)))
            return came
        sup.ports.window.bring_forward = bring
        t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1012.0, restart)])
        t = t[1:]
        assert len(world.fronted) == 2 and [w[1:] for w in went] == [("STOP ASKED", "park", "there")]
        assert (f"agent: the game sent behind while she hunts (2 within 60 s; 3 end the hunt): "
                f"{_as_restart(QUIT_BACK)}") in sup.said
        assert _as_restart(QUIT_BACK) == ("brought back to the front by the agent at once for `run --restart`, and "
                                          "she parks then")
    assert t[0].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_OFF})")
    assert QUIT_TITLE not in [page[1] for page in world.pages]
    quits = [line for line in sup.said if "`ctl stop --quit`" in line]
    assert quits == [f"agent: `run --restart`: the new agent won't take her park over ({NEXT_OFF}): she parks first "
                     "by `ctl stop --quit`'s rule, then the agent ends"], (case, quits)


WONT = dataclasses.replace(RESTART, next_guard="off")  # (a `run --restart --guard off`: its new agent won't take it)
UNDER_WAY = (f"agent: `run --restart`: the new agent won't take her park over ({NEXT_OFF}): she parks first by `ctl "
             "stop --quit`'s rule, then the agent ends (the `run --restart` under way, whose new agent would, taken as "
             "a quit with it)")


@pytest.mark.parametrize("case", ["parked", "not parked"])
def test_a_restart_taking_her_park_over_posted_in_one_parking_her_first_joins_it_as_a_quit(monkeypatch, states, case):
    """The review of S1J-restart-park, fail closed: `run --restart --guard off` (its new agent won't take her park
    over: taken as a quit, she parks first), the game in front and keys typed at it (the quiet rule holding her park),
    then a plain `run --restart` (its new agent would take it over) posted in its wait (1015). That had made the wait a
    restart's: the agent ended at once with no park of its own, both told the new agent wants her parked, its guard's,
    nobody paged, though both start a new agent once the agent ends and the one whose guard is off may be the one that
    runs. Now it joins the quit as a quit (its `restart` dropped, said): she parks first once nobody has used the
    keyboard or mouse for 10 s (keys till 1019: at 1029), each told in its own words (the first, its own why; the
    second, that another `run --restart`'s new agent won't take her park over); keys typed all through, not parked at
    the quit's 30 s, said plainly in each's words, paged once."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _typed(world, 1001.0, 1020.0 if case == "parked" else 1100.0)
    t = _run(sup, world, 1100.0, [(1002.0, WONT), (1015.0, RESTART)])
    assert world.fronted == [] and [line for line in sup.said if "its new agent would" in line] == [
        f"agent: `run --restart`: its new agent would take her park over, but another `run --restart`'s won't "
        f"({NEXT_OFF}): she parks first by `ctl stop --quit`'s rule, then the agent ends"]
    assert FIRST_OTHER == ("parked before the agent ends, as another `run --restart`'s new agent won't take her park "
                           "over")
    assert WONT_PARK_OTHER == "another `run --restart`'s new agent won't park her"
    if case == "parked":
        assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1029.0 <= went[0][0] - 2.0 <= 1029.5
        assert t[0].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_OFF})")
        assert t[1].reply == Reply(True, f"{WENT.said()}; {FIRST_OTHER} ({NEXT_OFF})")
        assert world.pages == [] and marker.read()["wanted"] is None
        return
    why = f"not parked: {KEPT_IN_USE}; she's where she was, and"
    assert went == [] and t[0].reply == Reply(False, f"{why} {WONT_PARK} ({NEXT_OFF})")
    assert t[1].reply == Reply(False, f"{why} {WONT_PARK_OTHER} ({NEXT_OFF})")
    assert [p[1] for p in world.pages] == [QUIT_TITLE] and marker.read()["wanted"] is not None


@pytest.mark.parametrize("case", ["posted together, idle", "a Lie Detector waited out", "her hunt's stop"])
def test_a_restart_parking_her_first_takes_one_under_way_that_would_take_her_park_over_as_a_quit(monkeypatch, states,
                                                                                                 case):
    """The review of S1J-restart-park, fail closed: a plain `run --restart` (its new agent would take her park over)
    under way, not answered yet, then `run --restart --guard off`: that one had joined the restart, lab/agent.log saying
    she parks first, and the agent ended with no park of its own, both told the park passes to the new agent, nobody
    paged, the `--guard off` console then saying the agent before parks her first, though the new agent that runs may
    be its own. Now the restart under way is taken as a quit with it (said), and she parks first by the quit's rule,
    each told in its own words:
    - "posted together, idle" (the game behind, the plain one first, both before the loop takes either): the game
      brought to the front at once and her park;
    - "a Lie Detector waited out" (1005 to 1050, the plain one taken at 1010, the other at 1020): at its clear's settle
      and its pass dialog seen gone, her park by option B (nobody at the keyboard or mouse since 900);
    - "her hunt's stop" (the game behind, the console's switch told; the plain one at 1011.1, the other at 1011.2,
      before her hunt's next look): her hunt's stop, asked as the restart's with no park of the agent's own
      (agent.session.Stop.parks: none asked after it parks her), ends at that look still, with no wait for the game
      (`_quit_hunt`), and she parks first from idle, the game brought to the front at once (`_quit_after`), said."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.input_at = 900.0
    posts = [(1002.0, RESTART), (1002.0, WONT)]
    if case == "posted together, idle":
        world.front = False
    elif case == "a Lie Detector waited out":
        world.lie_detector(1005.0, 1050.0)
        posts = [(1010.0, RESTART), (1020.0, WONT)]
    else:
        _console(world, sup, 1010.0)
        posts = [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.1, RESTART), (1011.2, WONT)]
    ends = []  # (what her hunt's stop's tickets are answered by at its end: a quit's words, both)
    world.at(1011.3, lambda: ends.append([said.__name__ for _, said in sup._end_tickets]))
    t = _run(sup, world, 1300.0, posts)[-2:]
    assert UNDER_WAY in sup.said and world.pages == [] and marker.read()["wanted"] is None, case
    assert t[0].reply == Reply(True, f"{WENT.said()}; {FIRST_OTHER} ({NEXT_OFF})"), case
    assert t[1].reply == Reply(True, f"{WENT.said()}; {FIRST} ({NEXT_OFF})"), case
    parks = [w for w in went if w[1] == "PARK"]
    assert [w[1:] for w in parks] == [("PARK", "park", "there")], (case, went)
    if case == "posted together, idle":
        assert world.fronted == [1002.0] and parks[0][0] - 2.0 == pytest.approx(1002.0, abs=TICK_S + 0.01)
    elif case == "a Lie Detector waited out":
        assert 1052.0 <= parks[0][0] - 2.0 <= 1052.5 and world.fronted == []
    else:  # (her hunt's stop at her look of 1011.5, no park; her park from idle, the game brought forward at once)
        assert ends == [["_said_hunt_quit", "_said_hunt_quit"]]
        assert sup.sessions[0].over is Over.STOPPED and sup.sessions[0].stop.parks is False
        assert 1011.5 <= world.fronted[0] <= 1012.0 and len(world.fronted) == 1
        assert parks[0][0] - 2.0 == pytest.approx(world.fronted[0], abs=TICK_S + 0.01)
        assert ("agent: `run --restart`: her hunt stopped with no park of its own (its stop asked as the `run "
                "--restart` under way's, before it was taken as a quit): she parks first by `ctl stop --quit`'s rule, "
                "within 30 s, then the agent ends") in sup.said


@pytest.mark.parametrize("case", ["a `ctl resume --map` taken before it", "her hunt on another map just over"])
def test_a_restart_whose_new_agent_wont_take_her_park_over_by_its_taking_parks_her_first(monkeypatch, states, case):
    """The review of S1J-restart-park: `run --restart` (its new agent to watch MAP, its guard on) posted while the agent
    is on MAP, its new agent taking her park over then, but the map she's on here moved before the loop took it:
    - "a `ctl resume --map` taken before it": halted by a hard stop (1040), `ctl resume --map OTHER` and the restart
      posted together (1060), the resume taken first;
    - "her hunt on another map just over": her hunt on OTHER (`ctl hunt --map`) at its time up, her park then falling
      short (too late), the restart posted as its session was over and its map not the agent's yet (`_session_over`).
    It had ended the agent at once, the park passed on with the crash marker's map OTHER, which the new agent, on MAP,
    drops, the reply promising it, nobody paged. Its new agent's taking her park over is read again as it's taken
    (`_takes_over`, at the end of her park, `_quit_after`, there): it won't now, so the restart is a quit from there
    (said), and she parks first by the quit's rule; her park at her hunt's end come out short with the game in front,
    no other is tried (as a quit's rule has it): not parked, said plainly, that the new agent won't park her and why,
    paged."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=case.startswith("a `ctl resume"))
    sup = _told(monkeypatch, world, _agent(world))
    world.input_at = 900.0
    if case.startswith("a `ctl resume"):
        t = _run(sup, world, 1100.0, [(1040.0, HardStop("lab/STOP")), (1060.0, Resume(OTHER)), (1060.0, RESTART)])[2]
    else:
        real, late = Supervisor._session_over, []

        def session_over(self, ticket, session, error):  # (the restart posted right then, from another thread)
            if not late:
                late.append(self.submit(RESTART))
            return real(self, ticket, session, error)
        monkeypatch.setattr(Supervisor, "_session_over", session_over)
        _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(OTHER, 0.25)))])
        t = late[0]
    why = f"it will watch map {MAP}, not map {OTHER}, where she is"
    assert (f"agent: `run --restart`: the new agent won't take her park over now ({why}): she parks first by `ctl stop "
            "--quit`'s rule, then the agent ends") in sup.said and marker.read()["map"] == OTHER
    if case.startswith("a `ctl resume"):
        assert t.reply == Reply(True, f"{WENT.said()}; {FIRST} ({why})")
        assert [w[1:] for w in went][-1] == ("PARK", "park", "there") and world.pages == []
        assert marker.read()["wanted"] is None
        return
    left = f"she's where she was, and {WONT_PARK} ({why})"  # (her park at her hunt's end made before its posting)
    assert t.reply == Reply(False, f"not parked: too late; {left}") and "the guard's" not in t.reply.said
    assert [w[1:] for w in went] == [("PARK", "park", "not there")] and [p[1] for p in world.pages] == [QUIT_TITLE]


def test_a_restart_taken_as_a_quit_as_its_reply_is_waited_for_waits_a_quits_bound():
    """The review of S1J-restart-park's fixes: `run --restart`'s reply is waited for RESTART_SAY_S at most (no wait for
    the game nor a park of its own), but one taken as a quit as it's waited for (another restart's new agent won't take
    her park over, or its own won't by its taking: `_as_quit`, `_takes_over`) parks her first, its wait a quit's: its
    reply is waited for QUIT_SAY_S in all, not answered "no answer" at RESTART_SAY_S (the agent's end asked then,
    agent.main, her park cut). One that stays a restart keeps its bound."""
    from gamelab.agent.supervisor import RESTART_SAY_S
    sup = _agent(World())

    class Late(Ticket):  # (its reply comes past RESTART_SAY_S, taken as a quit as the first wait runs: `convert`)
        def __init__(self, cmd, convert):
            super().__init__(cmd)
            self.waits, self.convert = [], convert

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if len(self.waits) == 1:
                if self.convert:
                    self.cmd = dataclasses.replace(self.cmd, restart=False)
                return None
            return Reply(True, "parked")
    late = Late(RESTART, True)
    assert sup.answer(late) == Reply(True, "parked") and late.waits == [RESTART_SAY_S, QUIT_SAY_S - RESTART_SAY_S]
    stays = Late(RESTART, False)
    assert sup.answer(stays).said.startswith(f"no answer in {RESTART_SAY_S:g} s") and stays.waits == [RESTART_SAY_S]


def test_no_park_is_kept_for_the_next_start_halted_on_the_truth_booth(monkeypatch, states):
    """Halted on the Truth Booth (the agent's own: her idle retreat fell short, then the Truth Booth seen in its cycle),
    no park is kept for the agent's next start, she maybe on another map (a session's Truth Booth drops its park, and
    `ctl resume --map M` names hers): a `ctl stop --quit` then says none is wanted after it, and the crash marker has
    none (the review of S1X-quit found the next start, the alarm cleared, wanting it with no `ctl resume --map M`). In
    this agent it's still wanted, the guard's after `ctl resume --map M`. The Truth Booth's halt doesn't clear by
    itself, so the quit isn't waited out: answered at once, its reply and page saying the alarm stays up."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1010.0, None, forms=("mini-game notice", "truth booth"))
    t = _run(sup, world, 1100.0, [(1050.0, Stop(quit=True))])
    why = "not parked: halted on the Truth Booth: nothing moves her"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED_UP}; {STAYS}") and _seq(states)[-1] == "halted (truth booth)"
    assert [p[1] for p in world.pages] == ["MapleStory: Truth Booth", QUIT_TITLE]
    assert world.pages[1] == _quit_page(1050.0, why, stays=STAYS)
    assert sup.wanted_park.by == "lie detector" and marker.read()["wanted"] is None
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None


def test_a_park_wanted_before_the_game_is_started_again_is_dropped_and_none_kept(monkeypatch, states):
    """A park wanted on one game process (`ctl stop` with the game minimized) is that process's alone: the game closed
    and started again since (another process: she's at login or in town), the agent drops it, said, and keeps none for
    its next start, which wants none on the new game (the review of S1X-quit found the crash marker stamping the
    game's process at each write, the park carried to the next start on the new game); kept while the game is the
    same."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    again = (9999, GAME[1] + 5)
    world.at(1010.0, lambda: setattr(world, "present", False))  # (the game closed)
    world.at(1020.0, lambda: (setattr(world, "present", True), setattr(world, "game", again)))  # (started again)
    seen = []
    world.at(1009.0, lambda: seen.append((sup.wanted_park is not None, sup._wanted_on)))  # (its game: the one then)
    t = _run(sup, world, 1050.0, [(1002.0, Stop())])
    assert "a park wanted" in t[0].reply.said and seen == [(True, GAME)]
    assert sup.wanted_park is None and marker.read()["wanted"] is None
    assert ("agent: the park wanted (`ctl stop` with no hunt running (the game is minimized)) dropped: the game was "
            "started again since: she's at login or in town") in sup.said
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    world.game = again
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None
    # Started again while the agent is halted (no idle tick to drop it: here on the Lie Detector, her retreat short),
    # then the agent's end: the marker keeps the game it was wanted on, so the next start, on the new game, wants none.
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1010.0, None)
    world.at(1030.0, lambda: setattr(world, "game", again))
    _run(sup, world, 1050.0)
    assert _seq(states)[-1] == "halted (lie detector)" and sup.wanted_park.by == "lie detector"
    assert marker.read()["wanted"]["game"] == list(GAME)
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    world.game = again
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None
    assert ("agent: the park the agent before still wanted as it ended isn't wanted now: the game was started again "
            "since: she's at login or in town") in nxt.said


def test_a_quits_park_that_fails_answers_it_and_nothing_of_the_agents_own_follows(monkeypatch, states):
    """`ctl stop --quit`'s park raising (a failure of the loop's own: halted on it and paged, as any): the quit answered
    all the same, not parked, why said and paged, and nothing of the agent's own after it, its end next: a `ctl hunt`
    asked then is told the agent is stopping (the review of S1X-quit found the quit left unanswered, the agent halted
    on the error taking that hunt, which ran its minute and its park, while whoever typed `ctl stop --quit` waited
    some 6 minutes for its reply)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))
    real = sup._park_now

    def failing(by, urgent=False):
        sup._park_now = real
        raise RuntimeError("the park's telemetry broke")
    sup._park_now = failing
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True)), (1045.0, Hunt(HuntPolicy(0, 1.0)))])
    why = "not parked: her park failed (RuntimeError: the park's telemetry broke)"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == [] and not sup.sessions
    assert t[1].reply == Reply(False, "the agent is stopping (ctl stop --quit)") and world.sent == []
    assert [p[1] for p in world.pages] == [QUIT_TITLE, "MapleStory: the agent failed"]
    assert world.pages[0] == _quit_page(world.pages[0][0], why) and 1030.0 <= world.pages[0][0] <= 1030.5


def _parks_need_the_game_in_front(monkeypatch, world: World, took: float = 10.0) -> list:
    """Her parks and retreats faked as the real ones fare with the game sent behind mid-way (behavior.retreat.away, as
    retreat_to_safety calls it): `took` s of the world's clock, a plan of hers every 0.25 s while the game is in front;
    with another window in front her looks fail for 3 s (localization.senses.LOST_S), then the player refuses her next
    plan ("game not in front": "stopped: the player refused a plan", where she is); its cancel asked before each (she
    stays). Each kept: (when it ended, its kind, how)."""
    went = []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        end, behind = world.t + took, None
        try:
            while world.t < end - 1e-9:
                if before_play is not None:
                    before_play()
                if world.front:
                    behind = None
                    world.send(why.kind)
                else:
                    behind = world.t if behind is None else behind
                    if world.t - behind >= 3.0:
                        raise client.PlayerError("game not in front (foreground: 'Windows PowerShell')")
                world.sleep(0.25)
        except retreat.Cancelled:
            went.append((round(world.t, 2), why.kind, "cancelled"))
            return Retreat(0.0, None, "cancelled")
        except client.PlayerError:
            went.append((round(world.t, 2), why.kind, "refused"))
            return Retreat(0.0, None, "stopped: the player refused a plan")
        went.append((round(world.t, 2), why.kind, "there"))
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    return went


def _clicked(world: World, at: float, front: bool) -> None:
    """The person's click at `at` (their input then): on the game (`front`), or on the console in front of it."""
    world.at(at, lambda: (setattr(world, "front", front), setattr(world, "input_at", at)))


def test_a_quits_park_cut_short_by_the_game_sent_behind_waits_again_and_the_game_is_brought_back(monkeypatch, states):
    """The owner's answers 2 of 2026-11-22, (b) of 2026-11-24's third round and 3 of 2026-11-25: a park or a retreat
    made or let run for a `ctl stop --quit` that comes out short for the game not in front (its plans refused, its looks
    lost, with the console it was typed in clicked) goes back into its wait, QUIT_WAIT_S counted from the quit's
    taking, and the agent brings the game to the front itself again at once (the gate asked by anything else holding it
    back as before: the quiet rule) and she parks: a park of the agent's own running as it came (a `ctl park` sent with
    the game in front: its reply its own, with no guard's park promised, the agent ending), the quit's own park once the
    person clicked back on the console to watch for its reply, and her hunt's stop's park. The review of 2a30a90b found
    each answered at once: not parked, paged, the agent ended, nothing parking her once the game was back; it had then
    waited for nobody's input for FRONT_QUIET_S before each bring-forward. The console clicked again each time she
    parks: not parked once the wait is over, where her park left her, said and paged then."""
    # A `ctl park` running, the console clicked (1004), `ctl stop --quit` typed (1005): her park refused (1007); the
    # game brought back at once (1007.25), her park (1007.5), within the wait from the quit (1035).
    _grinds(monkeypatch, world := World())
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _clicked(world, 1004.0, False)
    _typed(world, 1005.0)
    gates = []
    world.at(1007.1, lambda: gates.append(sup.front_refused()))
    t = _run(sup, world, 1100.0, [(1002.0, Park()), (1005.0, Stop(quit=True))])
    assert went == [(1007.0, "park", "refused"), (1017.5, "park", "there")] and gates == [IN_USE_S]
    assert world.fronted == [1007.25] and t[0].reply == Reply(False, "not parked: stopped: the player refused a plan")
    assert t[1].reply == Reply(True, WENT.said()) and world.pages == [] and marker.read()["wanted"] is None
    assert not [s for s in world.sent if 1004.0 <= s[0] < 1007.5]
    assert _seq(states) == ["waiting", "idle", "parking", "idle", "parking"]
    assert (f"agent: `ctl stop --quit`: her park came out short with the game not in front (not parked: stopped: the "
            f"player refused a plan): {QUIT_FRONTS}, within 28 s, then the agent ends") in sup.said
    # Idle: the game brought to the front by the agent at once (1002), her park begun, the console clicked again (1004)
    # to watch for the reply: her park refused (1007), the game brought back at once (1007.25).
    _grinds(monkeypatch, world := World())
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    _clicked(world, 1004.0, False)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert went == [(1007.0, "park", "refused"), (1017.5, "park", "there")] and world.fronted == [1002.0, 1007.25]
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == []
    # Her hunt's stop's park (the game in front as it was asked, from a script), the console clicked (1012): her stop's
    # park refused, the hunt over, then the game brought back at once.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    _clicked(world, 1012.0, False)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("park", "refused"), ("park", "there")] and 1015.0 <= went[0][0] <= 1015.5
    assert sup.sessions[0].over is Over.STOPPED and world.fronted == [went[0][0] + 0.25]
    assert went[1][0] == pytest.approx(world.fronted[0] + 10.25) and t[1].reply == Reply(True, WENT.said())
    assert world.pages == []
    # The console clicked again each time the game is brought forward (half a second on): each park refused, the game
    # brought back at once each time, and not parked at the wait's end from the quit (1032), where her park left her,
    # paged then.
    _grinds(monkeypatch, world := World())
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False
    _typed(world, 1001.5)

    def bring(real=world.bring_forward) -> bool:
        came = real()
        _clicked(world, world.t + 0.5, False)
        return came
    sup.ports.window.bring_forward = bring
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = f"not parked: {SENT_BEHIND}"  # (her last park refused just before it: no bring-forward begun then)
    assert len(went) >= 7 and {w[1:] for w in went} == {("park", "refused")} and len(world.fronted) == len(went)
    assert world.fronted[-1] < went[-1][0] < 1032.0 and t[0].reply == Reply(False, f"{why}; {PARK_LEFT}{KEPT}")
    assert world.pages == [_quit_page(world.pages[0][0], why, PARK_LEFT)] and world.pages[0][0] == 1032.0
    # A park that fell short with the game in front all along (here too late) isn't made again: answered at once.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 4.0}, there=False)
    sup = _told(monkeypatch, world, _agent(world))
    t = _run(sup, world, 1100.0, [(1002.0, Park()), (1003.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("PARK", "park", "not there")] and 1006.0 <= world.pages[0][0] <= 1006.5
    assert t[1].reply == Reply(False, f"not parked: too late; {PARK_LEFT}{KEPT}") and world.fronted == []


@pytest.mark.parametrize("case", ["brought back by the person", "Alt+Tab there and back between two looks",
                                  "another window up and gone between two looks",
                                  "seen behind by its own look, back unseen by Windows"])
def test_a_quits_park_at_once_holds_only_while_the_game_is_in_front_by_its_own_bring_forward(monkeypatch, states, case):
    """(the owner's answer 3 of 2026-11-25: with the game behind, the agent brings it to the front at once and parks
    her at once; with it in front already, someone maybe playing at it, the quiet rule of the owner's answer (b) of
    2026-11-24's third round, kept) Her park goes at once only while the game is in front by the agent's own
    bring-forward in the quit's wait: seen out of the front since, its return is someone's, and she parks by the quiet
    rule again. "brought back by the person": the agent brings the game forward at once (1002), her park begins, the
    console clicked (1004): her park refused (1007), Windows not bringing the game back from then (its foreground
    lock), then the person clicks the game (1009) and types at it till 1010: she parks once nobody has used the
    keyboard or mouse for 10 s (1020), not at once at their click. "Alt+Tab there and back between two looks" (1002.1,
    Windows telling both changes, the game in front at every look): she parks 10 s after it (1012.1), not at the next
    tick. The review of S1J-quit-now found both lapsed by their input alone, nothing testing the game seen out of the
    front by itself: "another window up and gone between two looks" (1002.1, a popup's, say, by nobody's input,
    Windows telling both: Supervisor.foreground's `_front_left`, `_brought`), and "seen behind by its own look, back
    unseen by Windows" (sent behind at 1002.1 by nobody's input, Windows' word of it not come, its look at 1002.25
    seeing it, its bring-forward refused from then: the wait's `brought_at` dropped, `_quit_front`; back in front at
    1003 by itself, unseen): she parks 10 s after the quit's Enter (1011.5), not at the next tick (1002.25), nor at its
    return (1003)."""
    _grinds(monkeypatch, world := World())
    person = case == "brought back by the person"
    went = _parks_need_the_game_in_front(monkeypatch, world) if person else _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False  # (the console the quit is typed in)
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    if person:
        _clicked(world, 1004.0, False)
        world.at(1004.0, lambda: setattr(world, "brings", False))
        _clicked(world, 1009.0, True)
        _typed(world, 1009.5, 1010.0, every=0.5)
        parked = 1020.0
    elif case == "Alt+Tab there and back between two looks":
        world.at(1002.1, lambda: (sup.foreground(False), setattr(world, "input_at", 1002.1), sup.foreground(True)))
        parked = 1012.1
    elif case == "another window up and gone between two looks":  # (nobody's input: Windows telling both)
        world.at(1002.1, lambda: (sup.foreground(False), sup.foreground(True)))
        parked = 1011.5
    else:  # (nobody's input, nor Windows' word: its look sees it behind, then back)
        world.at(1002.1, lambda: (setattr(world, "front", False), setattr(world, "brings", False)))
        world.at(1003.0, lambda: setattr(world, "front", True))
        parked = 1011.5
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said()) and world.pages == []
    kinds = ["park", "park"] if person else ["park"]
    assert [w[-2] for w in went] == kinds and went[-1][-1] == "there"
    began = went[-1][0] - (10.0 if person else 2.0)
    assert began == pytest.approx(parked, abs=TICK_S + 0.01)
    assert not [s for s in world.sent if parked - 9 < s[0] < began]  # (nothing of hers sent while she waited)


@pytest.mark.parametrize("case", ["clicked as its reads are made", "clicked 40 ms into it", "clicked 40 ms after it"])
def test_a_click_on_the_game_in_or_right_after_a_quits_bring_forward_holds_her_park_to_the_quiet_rule(monkeypatch,
                                                                                                     states, case):
    """The review of S1J-quit-now: a `ctl stop --quit`'s bring-forward (`_quit_front`) took its start only once it had
    read where the game was (and asked the desktop's lock, its gate and the alarm), counted input as in it only
    OWN_KEYS_SLACK_S past that start, and its at-once park lapsed only at input OWN_KEYS_SLACK_S past its end: a
    click of the person's on the game in that time was taken for the agent's own bring-forward, or for nobody's since,
    and she parked at once with them at the game. Windows tells its last input in GetTickCount's steps, so the slack
    now leans toward someone: from OWN_KEYS_SLACK_S before the start, taken before the reads, every input is someone's
    in it, and any after its end lapses her park at once (`_someone_since`). `ctl stop --quit` taken at 1002 (its Enter
    at 1001.5) with the game behind:
    - "clicked as its reads are made": the person clicks the game (1002.1) as the agent reads it behind (its reads,
      its lock's, its gate's and the alarm's checks 0.2 s here), so its bring-forward finds it in front by their click;
    - "clicked 40 ms into it": they click it 40 ms into the agent's bring-forward (Windows' foreground lock holding it
      50 ms);
    - "clicked 40 ms after it": they click it 40 ms after the agent's own bring-forward has it in front.
    Each: she parks once nobody has used the keyboard or mouse for 10 s, 10 s after their click (it had parked her at
    the next tick, 1002.25 or 1002.5)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False  # (the console the quit is typed in)
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    if case == "clicked as its reads are made":
        real, clicked = sup.ports.window.in_front, []

        def in_front():  # (read behind by the quit's own bring-forward, the person's click 0.1 s into its reads)
            front = real()
            if not clicked and front is False and sys._getframe(1).f_code.co_name == "_quit_front":
                world.sleep(0.1)
                clicked.append(round(world.t, 2))
                world.front, world.input_at = True, world.t
                world.sleep(0.1)
            return front
        sup.ports.window.in_front = in_front
        click, fronted, own = 1002.1, 1002.2, False
    elif case == "clicked 40 ms into it":
        _slow_bring(world, sup, 0.05, came=True)
        _clicked(world, 1002.04, True)
        click, fronted, own = 1002.04, 1002.05, False
    else:
        _clicked(world, 1002.04, True)  # (on the game, in front by the agent's own bring-forward)
        click, fronted, own = 1002.04, 1002.0, True
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    said = [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: the game ")]
    fronted_words = ("brought to the front by the agent at once: she parks" if own else
                     f"brought to the front at once, not taken for the agent's own ({INPUT_IN_IT}): {QUIT_QUIET}")
    assert said == [f"agent: `ctl stop --quit`: the game {fronted_words}"], said
    assert world.fronted == [pytest.approx(fronted, abs=0.01)] and t[0].reply == Reply(True, WENT.said())
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and world.pages == []
    assert went[0][0] - 2.0 == pytest.approx(click + 10.0, abs=TICK_S + 0.01), went
    assert not [s for s in world.sent if s[0] < click + 10.0]
    assert f"agent: `ctl stop --quit`: she doesn't park yet: {IN_USE}" in sup.said


@pytest.mark.parametrize("case", ["her idle build failing", "the pass dialog left up", "the desktop locked"])
def test_a_quits_park_at_once_lapses_once_someone_touches_the_game_it_brought_forward(monkeypatch, states, case):
    """The review of 11bc6e1f: the owner's answer 3 of 2026-11-25 has her park at once after the agent's own
    bring-forward, and the quiet rule of the owner's answer (b) of 2026-11-24's third round is kept where someone may
    be playing at the game. `ctl stop --quit` at 1002 with the game behind (the console): the agent brings it to the
    front at once (1002), but her park is held up after it, and someone comes to the game meanwhile: from their first
    input after the bring-forward her park goes by the quiet rule, as with the game in front already (it had gone the
    moment what held it ended, over their keys):
    - "her idle build failing" (the perception service not up yet: tried again at 1030, built then), someone keying at
      the game every 0.5 s from 1003 to 1035: no park, not parked at the wait's end (1032), the keyboard or mouse in use
      all through (it had parked her at 1030);
    - "the pass dialog left up" (seen up as the agent starts: WAITING on it), the person's click on its OK at 1005 (seen
      gone at 1007) and keys to 1020: she parks at 1030, 10 s after their last (it had parked her at 1007);
    - "the desktop locked" right after the bring-forward (Win+L at 1002.1), unlocked by the person (keys 1014 to 1018,
      the lock gone at 1015): she parks at 1028 (it had parked her at 1015, as they typed).
    With nobody at it after the bring-forward, she parks the moment what held it is over (test_a_quits_park_at_once_
    holds_only_while_...; test_ctl_stop_quit_idle_brings_the_game_forward_itself_at_once_...)."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False  # (the console the quit is typed in)
    sup.foreground(False)
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    if case == "her idle build failing":
        real = sup.build

        def build(map_id):  # (her idle hunter not built till its try at 1030)
            if world.t < 1030.0:
                raise RuntimeError("the perception service isn't up yet")
            return real(map_id)
        sup.build = build
        _typed(world, 1003.0, 1035.0, every=0.5)
    elif case == "the pass dialog left up":
        world.dialog, world.dialog_since = True, 990.0
        _ok_clicked(world, 1005.0, agent=False)
        _typed(world, 1005.5, 1020.0, every=0.5)
    else:
        world.at(1002.1, lambda: (setattr(world, "locked", True), setattr(world, "input_at", 1002.1)))  # (Win+L)
        _typed(world, 1014.0, 1018.0, every=0.5)
        world.at(1015.0, lambda: setattr(world, "locked", False))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    fronted = [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: the game ")]
    assert world.fronted == [1002.0] and len(fronted) == 1, (case, fronted)
    assert fronted[0].startswith("agent: `ctl stop --quit`: the game brought to the front by the agent at once: she "
                                 "parks" + (" once that's over (her idle hunter not built" if case ==
                                            "her idle build failing" else "")), case
    assert f"agent: `ctl stop --quit`: she doesn't park yet: {IN_USE}" in sup.said, case
    if case == "her idle build failing":
        why = f"not parked: {KEPT_IN_USE}"
        assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == [] and world.sent == []
        assert world.pages == [_quit_page(world.pages[0][0], why)] and 1032.0 <= world.pages[0][0] <= 1032.5
        return
    parked = 1030.0 if case == "the pass dialog left up" else 1028.0
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01), (case, went)
    assert not [s for s in world.sent if s[0] < parked]
    assert [p[1] for p in world.pages] == ([] if case == "the pass dialog left up" else
                                           ["MapleStory: the desktop is locked"])


@pytest.mark.parametrize("case", ["the person's click as Windows' lock holds it", "where the game was not told",
                                  "hunting, the person's click as Windows' lock holds it"])
def test_a_quits_bring_forward_is_its_own_only_from_behind_with_nobody_at_the_keyboard_or_mouse_in_it(monkeypatch,
                                                                                                       states, case):
    """The review of 11bc6e1f: every bring-forward of the quit's that came was taken for the agent's own, whoever
    brought the game there and wherever it was, and her park went at once. Now it's its own only where the game was
    seen out of the front as it began (`minimized` and `in_front` both told) and nobody's keyboard or mouse input came
    in it; else her park goes by the quiet rule, said:
    - "the person's click as Windows' lock holds it": `ctl stop --quit` at 1002 with the game behind, the agent's
      bring-forward held by Windows' foreground lock (2.2 s, to 1004.2), the person clicking the game themselves
      meanwhile (1003) and typing at it till 1004: she parks once nobody has used the keyboard or mouse for 10 s (1014;
      it had parked her at 1004.45, their return taken for the agent's own);
    - "where the game was not told": the game in front all along, someone typing at it every 0.5 s till the quit (1002:
      from a script beside them, say), one read of `minimized` not told as the quit's first tick asks it, its
      bring-forward finding the game in front already: she parks 10 s after their last key (1012; it had parked her at
      1002.25, the game taken for brought forward by the agent itself).
    The same with input going on after the bring-forward: test_a_quits_park_at_once_lapses_once_someone_touches_...
    Hunting ("hunting, the person's click as Windows' lock holds it": the console at 1010, the quit at 1011), her
    hunt's stop parks her at its next look with the game in front whoever brought it, as ever, and says so (no quiet
    rule's words of a park it doesn't hold)."""
    _held_player(monkeypatch)
    hunting = case.startswith("hunting")
    _grinds(monkeypatch, world := World(), stop_waits=hunting)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    if hunting:
        _console(world, sup, 1010.0)
        _typed(world, 1010.0, 1011.0, every=0.5)
        calls = _slow_bring(world, sup, 2.2, came=True)
        _clicked(world, 1012.0, True)
        _typed(world, 1012.5, 1013.0, every=0.5)
        t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
        assert t[1].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("STOP ASKED", "park", "there")]
        assert len(calls) == 1 and world.fronted == [pytest.approx(calls[0] + 2.2, abs=0.01)]
        assert went[0][0] - 2.0 <= world.fronted[0] + 0.6 and world.pages == []
        assert [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: the game ")] == [
            "agent: `ctl stop --quit`: the game brought to the front by the agent at once: she parks"]
        return
    if case == "the person's click as Windows' lock holds it":
        world.front = False
        sup.foreground(False)
        _typed(world, 1002.0)
        _slow_bring(world, sup, 2.2, came=True)
        _clicked(world, 1003.0, True)
        _typed(world, 1003.5, 1004.0, every=0.5)
        not_own, parked = INPUT_IN_IT, 1014.0
    else:
        _typed(world, 1001.0, 1002.0, every=0.5)
        real, untold = sup.ports.window.minimized, []

        def minimized():  # (not told once, as the quit's own bring-forward asks it)
            if not untold and sys._getframe(1).f_code.co_name == "_quit_front":
                untold.append(round(world.t, 2))
                return None
            return real()
        sup.ports.window.minimized = minimized
        not_own, parked = FRONT_NOT_KNOWN, 1012.0
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    said = [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: the game ")]
    assert said == [f"agent: `ctl stop --quit`: the game brought to the front at once, not taken for the agent's own "
                    f"({not_own}): {QUIT_QUIET}"], said
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01), went
    assert not [s for s in world.sent if s[0] < parked] and world.pages == []
    assert world.fronted == [pytest.approx(1002.0 if not_own == FRONT_NOT_KNOWN else 1004.2, abs=0.01)]


@pytest.mark.parametrize("keeps", [True, False])
@pytest.mark.parametrize("late", [0.45, 0.6, 0.9, 1.0, 1.2, 2.0])
def test_a_quits_hunt_stop_brings_the_game_back_only_once_windows_has_told_it_left(monkeypatch, states, late, keeps):
    """The reviews of S1J-quit-now and S1J-restart-park: her hunt's stop for a `ctl stop --quit` brings the game forward
    at once at her next look that reads it behind (`_quit_hunt`), but only Windows' word of that change counts the loss
    (the desktop thread: Supervisor.foreground, FrontWatch.told), and the third takes the hunt over. Windows' words told
    in order but `late` s on (its queue, the GIL), the person sending the game behind 0.1 s after each bring-forward
    (`keeps`; or only after the agent's first two, the third loss with the console's switch, then no more): her look
    read it behind before the third loss was told, and the agent brought the game forward over the person who had just
    taken the hunt over (0.45 s late), or, later still (1 s), she parked, that loss never counted (FrontWatch disarmed
    for her park), the quit answered "parked" with nobody paged. Then the gate waited for Windows' word of the game's
    leaving (UNTOLD_LEFT), but read it in FrontWatch's word from before the agent's own last bring-forward, still
    standing till Windows told that return: between and past her looks' 0.5 s (0.6, 0.9, 1.2, 2 s late) the game was
    brought forward after the third send-behind, and, the person stopping there, she parked, the hunt not taken over.
    Now the agent's own bring-forward that came has the game in front by FrontWatch's word (FrontWatch.came), so only a
    departure told after it lets the next through: the takeover comes first, nothing brings the game forward after the
    third send-behind, the hunt ends taken over (no retreat, no park, the front held), paged, and the quit says so."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    _held_player(monkeypatch)
    queue = []

    def deliver():
        sup.foreground(queue.pop(0))

    def tell(front):  # (Windows' word, in order, `late` s on)
        queue.append(front)
        world.at(world.t + late, deliver)
    sup.foreground(world.front)
    world.told.append(tell)
    world.at(1010.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", world.t), tell(False)))
    _typed(world, 1010.0, 1011.0, every=0.5)  # (the quit typed in the console)
    behind = []

    def bring(real=world.bring_forward) -> bool:  # (the person sends it behind again 0.1 s after each)
        came = real()
        if not keeps and len(behind) >= 2:
            return came

        def away():
            world.front, world.input_at = False, world.t
            behind.append(round(world.t, 2))
            tell(False)
        world.at(world.t + 0.1, away)
        return came
    sup.ports.window.bring_forward = bring
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert sup.sessions[0].over is Over.TAKEN_OVER and went == [] and len(behind) == 2, (late, behind, world.fronted)
    third = behind[1]  # (the losses: the console's switch at 1010, then each send-behind)
    assert not [f for f in world.fronted if f > third] and not [s for s in world.sent if s[0] > third], late
    assert len(world.fronted) == 2, (late, world.fronted)
    taken = f"the game sent behind 3 times in {third - 1010.0:.0f} s while she hunted"
    why = f"not parked: {TAKEN_NO_PARK} ({taken})"
    assert t[1].reply == Reply(False, f"{why}; {UNPARKED}") and [p[1] for p in world.pages] == [TAKEN_TITLE,
                                                                                                 QUIT_TITLE]
    assert f"agent: `ctl stop --quit`: she doesn't park yet: {UNTOLD_LEFT}" in sup.said


def test_a_send_behind_after_an_unreadable_foreground_in_a_quits_bring_forward_counts_toward_the_takeover(monkeypatch,
                                                                                                         states):
    """The audit of run J (FrontWatch.came): her hunt's stop for a `ctl stop --quit` brings the game forward at once
    with it behind (`_quit_hunt`); where Windows tells a foreground it can't read as that bring-forward runs (the
    agent's desktop thread: its window's title read failing), that word stands (not known: the gate fails closed on
    it), and the person's next send-behind, from not known to behind, counted nothing, so a third send-behind meant as
    a takeover went uncounted and the agent brought the game forward again over the person who had just taken the hunt
    over. Now the game counts as in front by that bring-forward: the console's switch (1010: the first loss), the person
    sending the game behind 0.1 s after each of the agent's two bring-forwards, the second's word not readable: the
    third send-behind takes the hunt over, nothing brought forward after it, paged, and the quit says so."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    _held_player(monkeypatch)
    brings, behind = [], []

    def tell(front):  # (Windows' word of each bring-forward: the second's foreground not readable)
        sup.foreground(None if front and len(brings) == 2 else front)
    sup.foreground(world.front)
    world.told.append(tell)
    world.at(1010.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", world.t),
                              sup.foreground(False)))
    _typed(world, 1010.0, 1011.0, every=0.5)  # (the quit typed in the console)

    def bring(real=world.bring_forward) -> bool:  # (the person sends it behind again 0.1 s after each)
        brings.append(round(world.t, 2))
        came = real()

        def away():
            world.front, world.input_at = False, world.t
            behind.append(round(world.t, 2))
            sup.foreground(False)
        world.at(world.t + 0.1, away)
        return came
    sup.ports.window.bring_forward = bring
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert sup.sessions[0].over is Over.TAKEN_OVER and went == [], (brings, behind)
    assert brings == world.fronted and len(brings) == len(behind) == 2, (brings, behind)  # (none after the third)
    assert not [s for s in world.sent if s[0] > behind[-1]]
    taken = f"the game sent behind 3 times in {behind[-1] - 1010.0:.0f} s while she hunted"
    why = f"not parked: {TAKEN_NO_PARK} ({taken})"
    assert t[1].reply == Reply(False, f"{why}; {UNPARKED}") and [p[1] for p in world.pages] == [TAKEN_TITLE,
                                                                                                 QUIT_TITLE]


@pytest.mark.parametrize("who", ["her hunt's stop", "her looks", "a hunt's resume's look"])
def test_a_takeover_counted_holds_every_bring_forward_before_the_front_is_held(monkeypatch, states, who):
    """The review of S1J-restart-park: FrontWatch.told counts the loss that takes the hunt over and takes its word (the
    game behind) in one hold of its lock, and tells the Supervisor (on_taken, `_front_taken`, which holds the front)
    only once it has let go of it. Asked in between, with a segment armed, her hunt's stop's own bring-forward for a
    `ctl stop --quit` (`_fronting`) had been let through, the game behind by that word and the hold not set yet; so had
    her looks' bring-back, nobody at the keyboard or mouse. The gate reads that word and the takeover in one
    (FrontWatch.word) and refuses from the count on, in the hold's words; and so for the agent's own look at the pass
    dialog in a hunt's resume's wait after a Lie Detector (`_looking`), whose losses count from its first bring-forward
    on (FrontWatch.count, no segment armed: the call stated to the owner with run J's hand-off, (ii))."""
    from gamelab.agent.session import TAKEN_BY
    from gamelab.agent.supervisor import FRONT_HELD
    _grinds(monkeypatch, world := World())
    sup = _told(monkeypatch, world, _agent(world))
    world.input_at = 900.0  # (nobody at the keyboard or mouse: her looks' quiet rule lets them through)
    front = sup.front
    front.start(3, 60.0)
    wait = who == "a hunt's resume's look"
    if wait:
        front.count(True)
    else:
        front.arm(True)
    seen, real = [], front.on_taken

    def on_taken(why):  # (asked as the desktop thread tells the Supervisor: the front not held yet)
        sup._fronting, sup._looking = who == "her hunt's stop", wait
        try:
            seen.append((front.held, sup.front_refused()))
        finally:
            sup._fronting = sup._looking = False
        real(why)
    front.on_taken = on_taken
    for _ in range(3):
        sup.foreground(True)
        assert sup.front_refused() is None  # (before the takeover: nothing stands in the way)
        sup.foreground(False)
    taken = ("the game sent behind 3 times in 0 s "
             + ("in the hunt's wait to resume after the Lie Detector" if wait else "while she hunted"))
    assert seen == [(None, f"{TAKEN_BY} ({taken}): {FRONT_HELD}")] and front.held == f"{TAKEN_BY} ({taken})"
    if wait:
        front.count(False)
    else:
        front.arm(False)


def test_a_quit_during_a_resumed_hunt_taken_over_says_so_whatever_her_retreat_before_came_out(monkeypatch, states):
    """The review of 11bc6e1f: a hunt taken over as its `ctl stop --quit`'s stop waits for the game (sent behind again
    each time the agent brings it forward, Windows telling it: the third loss) is answered by how the session ended,
    TAKEN_NO_PARK, whatever her last outcome: here her retreat from a Lie Detector earlier in that hunt (1031 to 1060,
    there), the hunt resumed after it (1062). That reply had gone by her last outcome alone: "parked", her retreat's
    place, though she had hunted on since and the person has her now."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1060.0)
    _console(world, sup, 1070.0)
    _typed(world, 1070.0, 1071.0, every=0.5)

    def bring(real=world.bring_forward) -> bool:  # (sent behind again each time, Windows telling it)
        came = real()
        world.at(world.t + 0.1, lambda: (setattr(world, "front", False), sup.foreground(False)))
        return came
    sup.ports.window.bring_forward = bring
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1071.0, Stop(quit=True))])
    session = sup.sessions[0]
    assert session.resumes == 1 and session.over is Over.TAKEN_OVER and len(world.fronted) == 2
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and sup.last_outcome.there
    why = f"not parked: {TAKEN_NO_PARK} (the game sent behind 3 times in 2 s while she hunted)"
    assert t[1].reply == Reply(False, f"{why}; {UNPARKED}")
    assert [p[1] for p in world.pages] == [TAKEN_TITLE, QUIT_TITLE] and world.pages[1] == _quit_page(world.pages[1][0],
                                                                                                     why)


def test_a_quits_wait_after_a_lie_detector_says_its_rule_in_ctl_status_and_after_a_park_cut_short(monkeypatch,
                                                                                                  states):
    """(the owner's option B of 2026-11-24's second round, kept by the owner's answer 3 of 2026-11-25) Once the Lie
    Detector a `ctl stop --quit` waited out is over (the alarm 1012 to 1050, answered by hand at the game: a click at
    1030, keys to 1049), its wait again is by the quiet rule whoever brings the game forward, and says so: `ctl status`
    (QUIT_PARKS_AFTER, not the first wait's QUIT_PARKS); she parks at 1059, 10 s after their last key, the console
    clicked as she parks (1061): her park refused (1064), the wait again said so (QUIT_PARKS_AFTER, not QUIT_FRONTS),
    the game brought back at once, and she parks 10 s after that click (1071), ok. The review of 11bc6e1f found both
    words untested; a hunt asked in that wait (1056) is refused, and a `ctl stop` asked then told past its own wait, by
    that rule too (QUITTING_AFTER, not QUITTING: the review of S1J-quit-now), that stop answered by the quit's reply."""
    real_wait = Ticket.wait
    monkeypatch.setattr(Ticket, "wait", lambda self, timeout=None: real_wait(self, 0.0))
    _grinds(monkeypatch, world := World())
    went = _parks_need_the_game_in_front(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world, by_hand=lambda: True), 1012.5)
    world.front = False
    _typed(world, 1005.0)
    world.lie_detector(1012.0, 1050.0)
    _clicked(world, 1030.0, True)
    _typed(world, 1031.0, 1049.0)
    _clicked(world, 1061.0, False)  # (the console, as she parks)
    status, told, stops = [], [], []
    for when in (1056.0, 1066.0):
        world.at(when, lambda: status.append(sup.snapshot().quit))

    def ask() -> None:
        told.append(sup.submit(Hunt(HuntPolicy(0, 1.0))).reply)
        stops.append(sup.submit(Stop()))
        told.append(sup.answer(stops[0]))
    world.at(1056.0, ask)
    t = _run(sup, world, 1200.0, [(1005.0, Stop(quit=True))])
    assert QUIT_PARKS_AFTER == ("she parks once nobody has used the keyboard or mouse for 10 s (the agent's own Lie "
                                "Detector clicks aside), the game brought to the front by the agent at once where it's "
                                "behind")
    assert [s.split(", within ")[0] for s in status] == [f"`ctl stop --quit`: {QUIT_PARKS_AFTER}"] * 2, status
    assert QUITTING_AFTER == (f"the agent is stopping: `ctl stop --quit` parks her first ({QUIT_PARKS_AFTER}), then "
                              "it ends")
    assert told == [Reply(False, QUITTING_AFTER), Reply(False, f"{QUITTING_AFTER}; `ctl stop` {WITH_QUIT}")]
    assert stops[0].reply == t[0].reply
    assert [w[1:] for w in went] == [("park", "refused"), ("park", "there")] and went[0][0] == pytest.approx(1064.0)
    assert world.fronted == [pytest.approx(1064.25, abs=0.01)] and t[0].reply == Reply(True, WENT.said())
    assert went[1][0] - 10.0 == pytest.approx(1071.0, abs=TICK_S + 0.01) and world.pages == []
    assert any(line.startswith("agent: `ctl stop --quit`: her park came out short with the game not in front (not "
                               f"parked: stopped: the player refused a plan): {QUIT_PARKS_AFTER}, within ")
               for line in sup.said)


def test_a_quits_reply_says_whose_park_its_next_start_wants_by_the_mode_that_start_reads(monkeypatch, states):
    """A `ctl stop --quit` that leaves her not parked keeps the park for the agent's next start, which wants it on this
    game and map alone (marker.carried: none on another map, nor after a relaunch), and its reply says so in `_wanted`'s
    words, by the guard's mode as that start reads it (lab/settings.toml's [guard] mode, not `run --guard`'s over it,
    which is this run's alone): with the guard off or on alert only, nothing parks her then. The review of 2a30a90b
    found "its next start wants her parked, on this game" said of a park another map's start drops, with the guard's
    mode not said."""
    from gamelab.agent import host
    head = (f"not parked: {NOT_TOLD}; she's where she was, and nothing watches her until the agent starts again (its "
            "next start wants her parked, on this game and map")
    for file_mode, over, tail in (
            ("on", None, ": its guard's once the game is in front)"),
            ("off", None, ", but the guard is off: nothing parks her then)"),
            ("alert", None, ", but the guard is on alert only: it pages, and nothing parks her then)"),
            ("off", "on", ", but the guard is off: nothing parks her then)"),  # (`run --guard on`: this run's)
            ("on", "off", ": its guard's once the game is in front)")):
        settings.save({"guard": {"mode": file_mode}})
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world, settings=host.guard_over(settings.current, over))
        world.front = False
        t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
        assert t[0].reply == Reply(False, head + tail), (file_mode, over)
        assert "the guard's" not in t[0].reply.said, (file_mode, over)


def test_a_quits_hunt_stop_for_later_says_what_it_waited_on(monkeypatch, states):
    """`ctl stop --quit` while she hunts with the desktop locked (typed in a remote shell, the game in front behind the
    lock): her hunt's stop waits QUIT_WAIT_S from the quit's taking (`_quit_hunt`), nothing brought forward (it mends
    nothing there), then ends with no retreat, and the reply says what it waited on, as the quit's wait says it idle or
    waiting (`_waiting_not_on_the_game`): the desktop locked, not that the game wasn't brought to the front (the review
    of 2a30a90b); minimized, with the agent's gate refusing to bring it forward (Windows telling nothing of the
    foreground's changes), the game not brought to the front and why."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.at(1010.0, lambda: setattr(world, "locked", True))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    why = "not parked: no retreat (the desktop is locked)"
    assert world.front is True and t[1].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == []
    assert [p[1] for p in world.pages] == ["MapleStory: the desktop is locked", QUIT_TITLE] and world.fronted == []
    assert world.pages[1] == _quit_page(world.pages[1][0], why) and 1041.0 <= world.pages[1][0] <= 1042.0
    # Minimized, nothing brought forward by the gate: the game not brought to the front, and why.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1010.0, lambda: setattr(world, "minimized", True))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert t[1].reply == Reply(False, f"not parked: no retreat ({NOT_TOLD}); {UNPARKED}{KEPT}")


def _answered_at(sup: Supervisor, world: World) -> list:
    """When each `ctl stop --quit` was answered (the world's time), in turn (Supervisor._quit_answer)."""
    at, real = [], sup._quit_answer

    def answer(tickets, reply, *a, **k):
        at.append(round(world.t, 2))
        return real(tickets, reply, *a, **k)
    sup._quit_answer = answer
    return at


def test_a_quit_with_the_lie_detector_up_or_settling_waits_it_out_and_is_answered_at_its_clear(monkeypatch, states):
    """The owner's answer 1 of 2026-11-24: `ctl stop --quit` taken halted on the Lie Detector, or halted on it in its
    wait, waits it out, the agent's end not asked till its clear: halted after her own retreat in that cycle got her
    there (no park wanted), taken as the alarm is up, or come in its wait as the game came to the front (nobody playing
    her: her retreat from it), it's answered parked, ok, where, nobody paged, once the alarm has cleared and the settle
    a resume would wait is over (RESUME_SETTLE_S), not before, and no park of the agent's own after it (the review of
    2a30a90b found "not parked", exit 1 and a page for her own retreat's safe platform; run G's audit, the agent ended
    with the alarm up). Taken in the settle after its clear, her retreat short (its window over), the settle waited out,
    then its wait for the game: she parks (the game in front), ok. A hunt's wait on the Lie Detector
    its quit stopped: her retreat there, parked, at the clear; cleared as it was asked, her retreat short, she parks
    once the settle is over."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    retreated = f"her retreat from the Lie Detector: {WENT.said()}"
    # Halted after her retreat got her there (1014), then the quit (1040): answered at the clear's settle's end.
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    seen = []
    world.at(1049.0, lambda: seen.append((sup.stopping(), sup.snapshot().why)))
    t = _run(sup, world, 1100.0, [(1040.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, retreated) and at == [1052.0] and world.pages == []
    assert seen == [(None, f"{ALARM_UP}; {QUIT_WAITS_OUT}")]
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and marker.read()["wanted"] is None
    assert not [s for s in world.sent if s[0] > went[0][0]] and _seq(states)[-1] == "halted (lie detector)"
    # The alarm come in the quit's wait as the game came to the front (1030): her retreat there, halted, answered at
    # its clear (1060) once its settle is over.
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))
    world.lie_detector(1030.0, 1060.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")]
    assert t[0].reply == Reply(True, retreated) and at == [1062.0] and world.pages == []
    # In the settle after its clear (1030), her retreat short (its window over at 1019): the settle, then she parks.
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 12.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1030.0)
    t = _run(sup, world, 1100.0, [(1031.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "stopped"), ("PARK", "park", "there")]
    assert 1032.0 <= went[1][0] - 2.0 <= 1032.5 and t[0].reply == Reply(True, WENT.said()) and world.pages == []
    assert "shortly" not in t[0].reply.said and at[0] == went[1][0]
    # A hunt's wait on the Lie Detector stopped by it (1040): her retreat there, parked, at the clear (1060).
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1031.0, 1060.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1040.0, Stop(quit=True))])
    assert t[1].reply == Reply(True, retreated) and at == [1062.0] and world.pages == []
    assert sup.sessions[0].over is Over.STOPPED and [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")]
    # Cleared (1045) as it was asked (1046), her retreat short: the session's settle, then she parks.
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 12.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1045.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1046.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "stopped"), ("PARK", "park", "there")]
    assert 1047.0 <= went[1][0] - 2.0 <= 1047.5 and t[1].reply == Reply(True, WENT.said())
    assert sup.sessions[0].over is Over.STOPPED and sup.sessions[0].resumes == 0


def test_a_lie_detector_in_the_quits_wait_is_waited_out_then_she_parks_and_the_agent_ends(monkeypatch, states):
    """The owner's answers 1 of 2026-11-24 to run G's audit, (b) of its third round and 3 of 2026-11-25: idle, `ctl
    stop --quit` with the game behind (1005, its typing the last input), its gate shut till 1012.5 (Windows telling
    nothing of the foreground's changes: nothing of the agent's brings the game forward), the Lie Detector's alarm come
    within its wait (1012; the game behind: no retreat of the agent's own). The quit isn't answered at the alarm, nor
    is the agent's end asked (its key player up: its alarm, its recording and its pages go on as with no quit asked),
    nothing sent, cut or brought forward; `ctl status` (HALTED's why) and lab/agent.log say it waits it out. Answered
    (cleared at 1050) and its settle over (1052), its pass dialog not known for the game behind: the agent brings the
    game to the front itself at once to look (not a move of hers), the dialog seen gone at 1054, the Lie Detector over
    for her moves; its wait starts again, QUIT_WAIT_S from then, said, and she parks once nobody has used the keyboard
    or mouse for 10 s (the owner's option B of 2026-11-24's second round: here nobody since 1005), PARK's terms, for
    `ctl stop`, ok, nobody paged, nothing kept; then the agent's end. With the agent's gate bringing nothing forward
    all through (Windows never telling) and the game not brought
    there: the dialog never seen, so not parked at its bound (1140), said plainly with why (the dialog's words, not the
    alarm's: it has cleared) and paged, the park after the Lie Detector kept for the next start. Run G's audit found
    the quit answered at the alarm, the agent ended with it up, its key player stopped mid-cycle and its next start
    halted on that alarm, nothing to clear it. What `ctl status` says meanwhile promises a park only where one is
    wanted after it (the review of ce2e65da: none after a hunt left unanswered or taken over, nor once her retreat in
    that cycle got her there)."""
    assert QUIT_WAITS_OUT == ("`ctl stop --quit` waits it out: answer the test at the game, close its pass dialog or "
                              "leave it for the agent's click (with the game behind, the agent brings it to the front "
                              "itself at once to see the dialog closed, but not at the wrong resolution, windowed at "
                              "1920x1080 or at another size Alt+Enter twice comes back to, nor at another size with "
                              "the window fix off or given up: set it to 1366x768 then), "
                              "then keep your hands off the keyboard and mouse for 10 s: where a park is wanted after "
                              "it, she parks "
                              "then, within 30 s of the dialog's close, then the agent ends")
    for told in (True, False):
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        if told:
            _heard_from(monkeypatch, world, sup, 1012.5)
        at = _answered_at(sup, world)
        world.front = False
        _typed(world, 1005.0)
        world.lie_detector(1012.0, 1050.0)
        quit_, seen = [], []
        world.at(1005.0, lambda sup=sup, quit_=quit_: quit_.append(sup.submit(Stop(quit=True))))
        for when in (1040.0, 1070.0):
            world.at(when, lambda sup=sup, quit_=quit_, seen=seen: seen.append(
                (quit_[0].answered, sup.stopping(), sup.snapshot().state, sup.snapshot().why)))
        _run(sup, world, 1200.0)
        assert seen[0] == (False, None, State.HALTED, f"{ALARM_UP}; {QUIT_WAITS_OUT}"), told
        assert world.cuts == [] and not [s for s in world.sent if s[0] < 1054.0]
        assert (f"agent: the Lie Detector: {QUIT_WAITS_OUT} (its alarm, its recording, her retreat where one is made "
                "and its pages go on as with no quit asked)") in sup.said
        if told:
            looked = f"agent: `ctl stop --quit`: {LOOK_FRONT}"
            assert LIE_OVER in sup.said and looked in sup.said
            assert quit_[0].reply == Reply(True, WENT.said()) and world.pages == [] and world.fronted == [1052.0]
            assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] - 2.0 >= 1054.0
            assert at == [went[0][0]] and sup.wanted_park is None and marker.read()["wanted"] is None
            continue
        assert seen[1] == (False, None, State.HALTED, f"{DIALOG_UNKNOWN}; {QUIT_WAITS_OUT}")
        assert LIE_OVER not in sup.said
        why = f"not parked: {DIALOG_UNKNOWN}"
        assert quit_[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT_HELD}") and went == [] and world.sent == []
        assert at == [1140.0] and world.fronted == []
        assert world.pages == [(1140.0, DIALOG_TITLE, DIALOG_PAGE_UNKNOWN, False, "guard"), _quit_page(1140.0, why)]
        assert marker.read()["wanted"]["why"] == "after the Lie Detector"


def test_a_lie_detector_in_the_quits_park_or_its_hunts_stop_is_waited_out(monkeypatch, states):
    """The owner's answer 1 of 2026-11-24: the Lie Detector come during the park `ctl stop --quit` makes (the game
    brought to the front at 1030, her park 10 s, the alarm at 1033): her park ended at her next look and her retreat
    from it made at once, as with no quit asked (none cancelled for the agent's end: the review of run G found it
    answered as the alarm ended her park, her retreat from it cancelled); halted on it, the quit waits it out, answered
    at its clear (1060) once its settle is over, parked where her retreat got her. During her hunt's stop's wait for the
    game under a quit (the game behind from 1010, the quit at 1011, the alarm at 1030: her retreat from it blocked, the
    game behind): the hunt over (Over.STOPPED), the alarm waited out (nothing answered before 1052), its pass dialog
    not known with the game behind (nothing brings it forward: Windows tells nothing here), the game clicked to the
    front at 1070, the dialog seen gone at 1072, then its wait for the game again from then: she parks, ok."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"park": 10.0, "lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))
    world.lie_detector(1033.0, 1060.0)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("PARK", "park", "stopped"), ("LIE DETECTOR", "lie_detector", "there")]
    assert t[0].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}") and at == [1062.0]
    assert world.pages == [] and world.cuts == [] and not [s for s in world.sent if s[0] > went[1][0]]
    # Her hunt's stop's wait under a quit.
    _grinds(monkeypatch, world := World(), stop_waits=True)
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.at(1010.0, lambda: setattr(world, "front", False))  # (the console brought to the front to type it)
    world.lie_detector(1030.0, 1050.0)
    world.at(1070.0, lambda: setattr(world, "front", True))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(quit=True))])
    assert sup.sessions[0].over is Over.STOPPED and t[1].reply == Reply(True, WENT.said()) and world.pages == []
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and 1072.0 <= went[0][0] - 2.0 <= 1072.5
    assert at == [went[0][0]] and not [s for s in world.sent if 1010.0 <= s[0] < 1072.0]


# --- the Lie Detector's pass dialog (the owner's answer 2 of 2026-11-24's second round: "you can not move her if the
# 'successfully passed' dialog is still up", and its option B for a quit's park after a Lie Detector it waited out) ---

LIE_OVER = (f"agent: `ctl stop --quit`: the Lie Detector is over, its pass dialog seen gone: {QUIT_PARKS_AFTER}, "
            "within 30 s, then the agent ends")


def _ok_clicked(world: World, at: float, agent: bool = True, last: bool = True, wrote: float = 0.0) -> None:
    """The pass dialog's OK clicked at `at`, the dialog not seen from then: by the Violetta watcher through the key
    player (`agent`: its click played as the key player plays one, control.client._lie_click_events, each of its
    injected inputs Windows' last input in turn: its pointer's trail of moves from CLICK_S before `at`, 0.4 s of them
    TRAIL_STEP_S apart as maplehelper.mouse_trail moves it, an event wherever the pixel changes at the mouse's 125 Hz,
    the button down LIE_CLICK_HOLD before it and up at `at`; then its log's line, `lie_clicks`, whole seconds, written
    as the click's plan ended, `wrote` s after its release, its last; not `last`, a line of the player's after it
    before the agent read it, its write not known), or by the person (their click Windows' last input alone). The
    review of S1Z-ld-dialog found the click taken as one input here, so a quit's quiet rule that told its trail's first
    move for someone's passed."""
    def line():
        world.lie_clicks.append((float(int(world.time())), world.time() if last else None))

    def click():
        world.input_at = world.t
        if agent and not wrote:
            line()
        world.dialog, world.dialog_since = False, world.t

    def moved():
        world.input_at = world.t
    if agent:
        for k in range(21):  # (its pointer's trail, 0.4 s of moves from the plan's start)
            world.at(at - CLICK_S + TRAIL_STEP_S * k, moved)
        world.at(at - client.LIE_CLICK_HOLD / 1000.0, moved)  # (the button down)
        if wrote:
            world.at(at + wrote, line)
    world.at(at, click)


TRAIL_STEP_S = 0.02  # (`_ok_clicked`) s between its trail's moves: Windows' last input never older while it moves,
assert TRAIL_STEP_S < TRAIL_GAP_S  # so the agent's watch takes them for one trail, as it does a live click's


def _looked_every(world: World, every: float = 0.5, phase: float = 0.45) -> None:
    """The pass dialog's looks as the live perception service makes them (localization.service.DIALOG_LOOK_S apart,
    at `phase` past each `every`), not at each of the agent's ticks as the world's own `look` has them: each verdict
    the world's, its look's time the service's last (its verdicts changed at those looks alone, by `pass_dialog`). Set
    before the agent's ports are made."""
    real = world.look

    def look():
        seen, since, at = real()
        return seen, since, (at - phase) // every * every + phase
    world.look = look


def test_after_a_lie_detector_the_agent_stays_halted_on_it_till_its_pass_dialog_is_seen_gone(monkeypatch, states):
    """The owner's answer 2 of 2026-11-24's second round: idle, the Lie Detector 1010 to 1050 (her retreat from it
    there), its pass dialog seen from 1045 till the Violetta watcher's OK click at 1105 (kept by the owner's answer 1 B
    of 2026-11-22: about a minute after it showed). Its clear's settle over (1052), the agent stays HALTED on the Lie
    Detector, its why saying the dialog is still up and that nothing moves her till it's closed (DIALOG_UP), said once
    in lab/agent.log: no feature ticks (no guard's pass, as in any halt), nothing sent or cut, the hard stop's gate
    open; `ctl park`, `ctl hunt`, `ctl stop` and `ctl resume` asked meanwhile are told so. Seen gone for DIALOG_GONE_S
    (1107), the Lie Detector is over for her moves, said; IDLE, and the park the guard asks for at its first tick then
    is made, not before. With no dialog seen at all, IDLE at the settle's end (1052), as before."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    for dialog in (True, False):
        states.clear()
        _grinds(monkeypatch, world := World())
        worlds.append(world)
        went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
        feature = Feature(world, ask=1051.0)
        sup = _with(feature, _agent(world, features=[feature]))
        world.lie_detector(1010.0, 1050.0)
        if dialog:
            world.pass_dialog(1045.0, True)
            _ok_clicked(world, 1105.0)
        seen = []
        world.at(1080.0, lambda: seen.append((sup.snapshot().state, sup.snapshot().why, client.stopped())))
        posts = [(1081.0, Park()), (1082.0, Hunt(HuntPolicy(0, 10.0))), (1083.0, Stop()), (1084.0, Resume())]
        t = _run(sup, world, 1200.0, posts if dialog else ())
        over = 1105.0 + DIALOG_GONE_S if dialog else 1052.0
        assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there"), ("PARK", "park", "there")]
        assert went[1][0] - 2.0 == pytest.approx(over, abs=TICK_S + 0.01), dialog
        assert not [s for s in world.sent if went[0][0] < s[0] < over] and world.cuts == [] and world.pages == []
        assert not [tick for tick in feature.ticks if 1010.0 <= tick[0] < over]
        assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle", "parking", "idle"]
        assert _spans(states, "halted (lie detector)", 1200.0)[0][1] == pytest.approx(over, abs=TICK_S + 0.01)
        if not dialog:
            assert seen[0][0] is State.IDLE and DIALOG_UP not in " ".join(sup.said)
            continue
        assert seen == [(State.HALTED, DIALOG_UP, None)]
        assert [ticket.reply for ticket in t] == [
            Reply(False, DIALOG_UP), Reply(False, DIALOG_UP), Reply(True, f"no hunt is running; {DIALOG_UP}"),
            Reply(False, f"{DIALOG_UP}; it goes on by itself once it's seen gone")]
        assert sup.said.count(f"agent: the Lie Detector isn't over for her moves yet: {DIALOG_UP}") == 1
        assert "agent: the Lie Detector's pass dialog seen gone: it's over for her moves" in sup.said


def test_after_a_lie_detector_the_pass_dialog_not_known_holds_her_moves_but_a_closed_game_has_none(monkeypatch,
                                                                                                    states):
    """After a Lie Detector's clear (1010 to 1050; someone playing her: no retreat of the agent's own), the pass dialog
    not known (no look at the game's own size from 1045: the game at another size, say; or the game sent behind at
    1045, its frames unfit, the agent's own look held by its gate, Windows telling nothing of the foreground's changes
    here: test_after_a_lie_detector_the_agent_brings_the_game_forward_itself_to_look_at_its_pass_dialog has it told)
    counts as up (fail closed): HALTED on it (DIALOG_UNKNOWN, its words naming the causes, with what the agent's own
    look does: here, Windows telling nothing of the foreground's changes for the whole halt, that it doesn't, why with
    it and what's the person's, `idle_yours`; the review of 370c3621 found IDLE_LOOK said there, a look promised that
    never came), nothing sent, paged once at 1140 (the same: `dialog_page_yours`), the wait going on; a look at the
    game's own size seeing it gone (1150: set right, or clicked back to the front) and the Lie Detector is over for her
    moves (1152). The game closed (no game window from 1060): a closed game has no dialog, so it's over then, the agent
    WAITING on the game, not halted for ever on a look that can't come."""
    assert DIALOG_UNKNOWN == ("whether the Lie Detector's pass dialog is still up isn't known (the game not seen in "
                              "front at its own 1366x768: behind, minimized or another size): nothing moves her until "
                              "it's seen gone, with the game in front at 1366x768")
    assert DIALOG_PAGE_UNKNOWN == ("whether the pass's dialog is still up isn't known (the game not seen in front at "
                                   "its own 1366x768: behind, minimized or another size): close it at the game if it "
                                   "is, and leave the game in front with its client at 1366x768; nothing moves her "
                                   "till it's seen gone")
    unheard = "Windows tells nothing of the foreground's changes"
    assert idle_yours(unheard) == ("the agent doesn't bring the game to the front itself to look (Windows tells "
                                   "nothing of the foreground's changes): with the game behind or minimized, bring it "
                                   "to the front yourself")
    assert dialog_page_yours(unheard) == (
        "whether the pass's dialog is still up isn't known (the game not seen in front at its own 1366x768: behind, "
        "minimized or another size), and the agent doesn't bring the game to the front itself to look (Windows tells "
        "nothing of the foreground's changes): bring it to the front yourself if it's behind or minimized, close the "
        "dialog at the game if it's up, and leave the game in front with its client at 1366x768; nothing moves her "
        "till it's seen gone")
    for case in ("another size", "behind", "closed"):
        states.clear()
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world, by_hand=lambda: True)
        world.lie_detector(1010.0, 1050.0)
        if case == "behind":
            world.at(1045.0, lambda: setattr(world, "front", False))
            world.at(1150.0, lambda: setattr(world, "front", True))
        else:
            world.pass_dialog(1045.0, None)
        if case == "closed":
            world.at(1060.0, lambda: setattr(world, "present", False))
        elif case == "another size":
            world.pass_dialog(1150.0, False)
        whys = []
        world.at(1100.0, lambda: whys.append(sup.snapshot().why))
        _run(sup, world, 1200.0)
        halted = _spans(states, "halted (lie detector)", 1200.0)[0]
        assert world.sent == [] and world.cuts == [] and world.fronted == []
        if case == "closed":
            assert halted[1] == pytest.approx(1060.0, abs=TICK_S + 0.01) and whys == [NO_WINDOW]
            assert world.pages == [] and _seq(states)[-1] == "waiting"
            continue
        assert whys == [f"{DIALOG_UNKNOWN}; {idle_yours(unheard)}"], case
        assert halted[1] == pytest.approx(1152.0, abs=TICK_S + 0.01), case
        assert world.pages == [(1140.0, DIALOG_TITLE, dialog_page_yours(unheard), False, "guard")]
        assert f"agent: the Lie Detector isn't over for her moves yet: {DIALOG_UNKNOWN}" in sup.said
        held = ("agent: the game not brought to the front to look at the Lie Detector's pass dialog (Windows tells "
                "nothing of the foreground's changes: the game isn't brought back)")
        assert sup.said.count(held) == (case == "behind"), case


def test_a_hunts_resume_and_its_start_built_again_wait_for_the_pass_dialog_to_be_seen_gone(monkeypatch, states):
    """The owner's answer 2 of 2026-11-24's second round, in a hunt: a `ctl hunt`'s segment the Lie Detector ends (1031
    to 1050), its pass dialog up from 1045 till the watcher's OK click at 1105: the session stays HALTED on it once its
    clear's settle is over, its why the hunt waiting to resume on the dialog (RESUME_WAITS: DIALOG_UP), said once,
    nothing sent, and resumes (its stack built afresh) only once the dialog is seen gone (1107), not at 1052. The Lie
    Detector at a hunt's start (1002 to 1040), its dialog up from 1038 till the watcher's click at 1098: her start built
    again from scratch only at 1100, not at 1042."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1031.0, 1050.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1105.0)
    whys = []
    world.at(1080.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    resumed = _spans(states, "hunting", 1200.0)[1][0]
    assert session.resumes == 1 and resumed == pytest.approx(1107.0, abs=TICK_S + 0.01)
    assert whys == [f"{RESUME_WAITS}: {DIALOG_UP}"]
    assert sup.said.count(f"session: its resume waits: {DIALOG_UP}") == 1
    assert not [s for s in world.sent if 1034.0 < s[0] < resumed] and world.pages == []  # (her retreat 1031 to 1033)
    assert ("session: her hunter, navigator and tour built afresh on its perception client and eyes: nothing she "
            "perceived before the Lie Detector is kept") in sup.said
    # A Lie Detector at the hunt's start: its start built again only once the dialog is seen gone.
    states.clear()
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    starts = _alarmed_starts(world, sup)
    world.lie_detector(1002.0, 1040.0)
    world.pass_dialog(1038.0, True)
    _ok_clicked(world, 1098.0)
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    assert [s[1] for s in starts] == ["alarmed", "built"]
    assert starts[-1][0] == pytest.approx(1100.0, abs=TICK_S + 0.01)
    assert not [s for s in world.sent if 1012.0 < s[0] < 1100.0]


@pytest.mark.parametrize("case", ["the watcher's click", "the person's click", "played on", "never closed",
                                  "not known", "closed at its bound", "the watcher's click mid-second",
                                  "touched right before the watcher's click",
                                  "touched within 10 s before the watcher's click",
                                  "touched right after the watcher's click",
                                  "touched in the watcher's click's own tick",
                                  "the watcher's click, a line of the player's after it",
                                  "touched between the watcher's click's trail and its press",
                                  "touched between the watcher's click's release and its line",
                                  "the watcher's click, its press seen",
                                  "touched right after the watcher's click's trail",
                                  "touched right after the watcher's click's release, by its line"])
def test_a_quits_park_after_a_lie_detector_comes_ten_quiet_seconds_after_its_pass_dialog_is_seen_gone(monkeypatch,
                                                                                                     states, case):
    """The owner's option B of 2026-11-24's second round, for a `ctl stop --quit` that waits out a Lie Detector, kept by
    the owner's answer 3 of 2026-11-25, which doesn't reach it: idle, the quit typed in a console in front of the game
    (1005), its gate shut till 1012.5 (Windows telling nothing of the foreground's changes: nothing of the agent's
    brings the game forward), the Lie Detector 1012 to 1050 (no retreat: the game behind), the person at the game from
    1025 to answer it (a click every 2 s to 1043), its pass dialog up from 1045. The quit's wait starts again only once
    the Lie Detector is over for her moves (the dialog seen gone), and she parks once nobody has used the keyboard or
    mouse for 10 s, whoever brought the game forward, the agent's own Lie Detector clicks not counted:
    - "the watcher's click": the Violetta watcher's OK click (1105, the key player's log saying it: Windows' last
      input), the dialog seen gone at 1107: she parks then, the game in front, nothing brought forward, ok;
    - "the person's click": the person's own OK click (1060), then the console clicked (1064): the dialog seen gone at
      1062, the wait from then (to 1092), the game brought back to the front by the agent at once (1064), and she
      parks once nobody has used the keyboard or mouse for 10 s (1074), ok;
    - "played on": the person's OK click (1060) and a click every 2 s after it: not parked once that wait is over
      (1092), the keyboard or mouse in use all through, paged, the park after the Lie Detector kept for the next start;
    - "never closed": the dialog up all along: paged once as the watcher's last look is over (PASS_DIALOG_S after the
      clear, 1140), and the quit answered then, not parked, the dialog's words its why, paged, the park kept;
    - "not known" (no look at the game's own size from 1050): no move, the same at 1140 in its own words;
    - "closed at its bound" (the watcher's click at 1139): its settle under way at the bound, nothing paged nor
      answered then, and she parks once it's over (1141);
    - "the watcher's click mid-second" (1105.6, its log's line stamped 1105): Windows' last input tells its own time,
      the line names the click, so it's the agent's own still: she parks once the dialog is seen gone (1107.6), not
      10 s after the click (the review of S1Z-ld-dialog: no test failed with its slack taken away);
    - "touched right before the watcher's click" (the person's click at 1103.6, its input not told whose yet as the
      click's trail comes from 1103.92: before the click's span, CLICK_S back from its release, so someone's) and
      "touched within 10 s before the watcher's click" (at 1100, told someone's then): someone was at it within 10 s of
      the click, whose next input Windows' one last input would hide, so the click counts as theirs, every input of it:
      she parks 10 s after its release (1115);
    - "touched right after the watcher's click" (the person's inputs at 1105.5, 1105.9 and 1106.3): each seen by the
      agent's watch on the keyboard and mouse, someone's (past the click's release): she parks 10 s after the last
      (1116.3).
      The review of S1Z-ld-dialog found every input up to KEY_SLACK_S past the click's stamp, and the person's before
      it, taken for the click: she parked at 1107;
    - "touched in the watcher's click's own tick" (its click at 1105.05, the person's at 1105.15, both before the
      agent's next look at Windows' last input, 1105.25, which sees the person's alone): past the click's line's write
      (the log's last write then), so someone's, not the click it hid: she parks 10 s after it (1115.15). The review of
      S1Z-ld-dialog's fixes found it taken for the click, within a second of its stamp: she parked at 1107.25;
    - "the watcher's click, a line of the player's after it" (before the agent read the log: its line's write not
      known): the click's inputs are someone's (fail closed), she parks 10 s after its release (1115);
    - "touched between the watcher's click's trail and its press" (its trail's moves 1103.92 to 1104.32, the person's
      touch at 1104.6, seen by the look at 1104.75 after one at 1104.5 that had the pointer still, its press at
      1104.92) and "touched between the watcher's click's release and its line" (its click at 1105.1, its release
      seen at 1105.25, the person's touch at 1105.3, its line written at 1105.4, the touch then taken for its release):
      inputs the click's own events don't fit, so the click can't be told from the person's touch, and every input of
      it is someone's (fail closed, `_Quiet._fits`): she parks 10 s after its last (1115.0, 1115.3), not once the
      dialog is seen gone. The review of 126edf74 found the touch taken for the click (anywhere in its span) and her
      park 2-3 s after it;
    - "the watcher's click, its press seen" (released at 1105.05, so the look at 1105.0 sees its press, HOLD_S before
      it, after one that had the pointer still: about a third of the clicks live): its own events, the agent's own, so
      she parks once the dialog is seen gone (1107.05; the review of 27904200 found no test with such a look);
    - "touched right after the watcher's click's trail" (its trail's moves 1103.92 to 1104.32, the person's touch at
      1104.45, its press at 1104.92) and "touched right after the watcher's click's release, by its line" (its click
      at 1105.1, its line written at 1105.13, the person's touch at 1105.14): halted on the Lie Detector with the quit's
      watch on, Windows' last input is looked at every QUIET_LOOK_S between the agent's ticks (Supervisor._nap), so a
      look sees the pointer still before the touch, and the press and the release apart from it: the click's own
      events don't fit, every input of it someone's (fail closed): she parks 10 s after its last (1115.0, 1115.14). The
      audit of run J found both taken for the click with the looks every TICK_S alone (none between the trail's end
      and the touch, nor between the release and the touch, which Windows' one last input hid): she parked at 1107.0
      and 1107.25, about DIALOG_GONE_S after the click.
    Each watcher's click is played as the key player plays one (`_ok_clicked`: its pointer's trail of moves, the button
    down and up, CLICK_S from its first move to its release): the review of S1Z-ld-dialog found each click taken as one
    input, its trail's first move told someone's as its next was seen, so she parked 10 s after the agent's own click.
    Nothing is sent before the dialog is seen gone in any."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world, by_hand=lambda: True), 1012.5)
    at = _answered_at(sup, world)
    world.front = False
    _typed(world, 1005.0)
    world.lie_detector(1012.0, 1050.0)
    _clicked(world, 1025.0, True)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    if case == "the watcher's click":
        _ok_clicked(world, 1105.0)
    elif case == "the watcher's click mid-second":
        _ok_clicked(world, 1105.6)
    elif case in ("touched right before the watcher's click", "touched within 10 s before the watcher's click"):
        _clicked(world, 1103.6 if case == "touched right before the watcher's click" else 1100.0, True)
        _ok_clicked(world, 1105.0)
    elif case == "touched right after the watcher's click":
        _ok_clicked(world, 1105.0)
        for when in (1105.5, 1105.9, 1106.3):
            _clicked(world, when, True)
    elif case == "touched in the watcher's click's own tick":
        _ok_clicked(world, 1105.05)
        _clicked(world, 1105.15, True)
    elif case == "the watcher's click, a line of the player's after it":
        _ok_clicked(world, 1105.0, last=False)
    elif case == "touched between the watcher's click's trail and its press":
        _ok_clicked(world, 1105.0)
        _clicked(world, 1104.6, True)
    elif case == "touched between the watcher's click's release and its line":
        _ok_clicked(world, 1105.1, wrote=0.3)
        _clicked(world, 1105.3, True)
    elif case == "the watcher's click, its press seen":
        _ok_clicked(world, 1105.05)
    elif case == "touched right after the watcher's click's trail":
        _ok_clicked(world, 1105.0)
        _clicked(world, 1104.45, True)
    elif case == "touched right after the watcher's click's release, by its line":
        _ok_clicked(world, 1105.1, wrote=0.03)
        _clicked(world, 1105.14, True)
    elif case == "closed at its bound":
        _ok_clicked(world, 1139.0)
    elif case in ("the person's click", "played on"):
        _ok_clicked(world, 1060.0, agent=False)
        if case == "the person's click":
            _clicked(world, 1064.0, False)
        else:
            _typed(world, 1062.0, 1200.0)
    elif case == "not known":
        world.pass_dialog(1050.0, None)
    whys = []
    world.at(1090.0, lambda: whys.append(sup.snapshot().why))
    t = _run(sup, world, 1300.0, [(1005.0, Stop(quit=True))])
    if case in ("never closed", "not known"):
        held = DIALOG_LEFT if case == "never closed" else DIALOG_UNKNOWN
        assert whys == [f"{DIALOG_UP if case == 'never closed' else DIALOG_UNKNOWN}; {QUIT_WAITS_OUT}"]
        why = f"not parked: {held}"
        assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT_HELD}") and at == [1140.0] and went == []
        page = (1140.0, DIALOG_TITLE, DIALOG_PAGE if case == "never closed" else DIALOG_PAGE_UNKNOWN, False, "guard")
        assert world.pages == [page, _quit_page(1140.0, why)] and world.sent == []
        assert marker.read()["wanted"]["why"] == "after the Lie Detector" and LIE_OVER not in sup.said
        assert marker.read()["dialog"] == DIALOG_KEPT  # (its next start holds every park of hers for a look)
        return
    agents = ("the watcher's click", "closed at its bound", "the watcher's click mid-second",
              "touched right before the watcher's click", "touched within 10 s before the watcher's click",
              "touched right after the watcher's click", "touched in the watcher's click's own tick",
              "the watcher's click, a line of the player's after it",
              "touched between the watcher's click's trail and its press",
              "touched between the watcher's click's release and its line", "the watcher's click, its press seen",
              "touched right after the watcher's click's trail",
              "touched right after the watcher's click's release, by its line")
    assert whys == ([f"{DIALOG_UP}; {QUIT_WAITS_OUT}"] if case in agents else [None])
    assert LIE_OVER in sup.said
    if case == "played on":
        why = f"not parked: {KEPT_IN_USE}"
        assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and at == [1092.0]
        assert went == [] and world.sent == [] and world.pages == [_quit_page(1092.0, why)]
        assert marker.read()["wanted"]["why"] == "after the Lie Detector"
        return
    parked = {"the watcher's click": 1107.0, "closed at its bound": 1141.0, "the watcher's click mid-second": 1107.6,
              "touched right before the watcher's click": 1115.0,
              "touched within 10 s before the watcher's click": 1115.0,
              "touched right after the watcher's click": 1116.3, "touched in the watcher's click's own tick": 1115.15,
              "the watcher's click, a line of the player's after it": 1115.0,
              "touched between the watcher's click's trail and its press": 1115.0,
              "touched between the watcher's click's release and its line": 1115.3,
              "the watcher's click, its press seen": 1107.05,
              "touched right after the watcher's click's trail": 1115.0,
              "touched right after the watcher's click's release, by its line": 1115.14}.get(case, 1074.0)
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01) and not [s for s in world.sent if s[0] < parked]
    assert at == [went[0][0]] and world.pages == [] and sup.wanted_park is None and marker.read()["wanted"] is None
    assert world.fronted == ([] if case in agents else [pytest.approx(1064.0, abs=TICK_S + 0.01)])


def _watched(events: list[float], looks: list[float], written: float) -> _Quiet:
    """A quit's watch on the keyboard and mouse (`_Quiet`, its wait begun at 0) told Windows' last input at each of
    `looks` (the newest of `events` by then), the key player's log having one Lie Detector click's line from `written`
    on (stamped that second, its write known: the log's last line); the monotonic and the wall clocks alike."""
    quiet = _Quiet(0.0)
    for now in looks:
        line = [(float(int(written)), written)] if now >= written else []
        quiet.observe(now, now, now - max(e for e in events if e <= now + 1e-9), lambda line=line: line)
    return quiet


def _click(release: float, trail: float = 0.4, press: float | None = None) -> list[float]:
    """The inputs of one of the agent's own Lie Detector clicks released at `release` as the key player plays it
    (control.client._lie_click_events): its pointer's trail of moves 8 ms apart (the mouse at 125 Hz) for `trail` s
    from CLICK_S before the release, the button down HOLD_S before it (`press`: where Windows' steps put it), then
    up."""
    start = release - CLICK_S
    moves = [round(start + 0.008 * k, 6) for k in range(int(round(trail / 0.008)) + 1)]
    return [*moves, round(release - HOLD_S, 6) if press is None else press, release]


# (test_a_quits_watch_takes_a_lie_detector_click_for_the_agents_own_only_where_its_inputs_fit_its_events) each case:
# the inputs (someone's at 1.0, FRONT_QUIET_S and more before, then a click's and a touch's), the looks at Windows' last
# input (every TICK_S from 29.0 + phase, or as listed), when the click's line was written, and someone's last input
# after them (1.0: the click taken for the agent's own)
WATCHED = {
    "its press seen": (_click(31.05), 0.0, 31.06, 1.0),
    "a touch in its hold": (sorted([*_click(31.048, trail=0.95), 30.99]), 0.0, 31.058, 31.048),
    "a touch after a gap in the looks": (sorted([*_click(31.08), 30.7]),
                                         [29.0, 29.25, 29.5, 29.75, 30.0, 30.25, 30.8, 31.05, 31.3, 31.55], 31.09,
                                         31.08),
    "a touch right before its press": (sorted([*_click(31.08), 30.96]), 0.23, 31.09, 31.08),
    "a touch right after its release, a look between": ([*_click(31.08), 31.138], 0.10, 31.12, 31.138),
    "a touch right after its release, its line read before it": ([*_click(31.08), 31.138], 0.10, 31.10, 31.138),
    "a touch 40 ms after its release, a look between": ([*_click(31.08), 31.12], 0.10, 31.14, 31.12),
    "its press put off by Windows' steps": (_click(31.05, press=30.95), 0.0, 31.06, 31.05),
    "a touch a step from its press": (sorted([*_click(31.08), 30.99]), 0.245, 31.09, 1.0),
    "a touch HOLD_S after its release, a look between": ([*_click(31.08), 31.165], 0.10, 31.12, 1.0),
}


@pytest.mark.parametrize("case", list(WATCHED))
def test_a_quits_watch_takes_a_lie_detector_click_for_the_agents_own_only_where_its_inputs_fit_its_events(case):
    """A `ctl stop --quit`'s watch on the keyboard and mouse (`_Quiet`: Windows' last input looked at every TICK_S),
    one of the agent's own Lie Detector clicks played (its pointer's trail, its press HOLD_S before its release, its
    release, its line in the key player's log just after), someone's last input 30 s before it: its inputs the agent's
    only where they fit the click's own events (`_fits`), else every input of it someone's (fail closed):
    - "its press seen" (a look between its press and its release, after one that had the pointer still: about a third
      of the clicks live): the agent's own (the review of 27904200 found no test with such a look);
    - "a touch in its hold" (a long trail, moving at the look before, the touch 22 ms after the press and seen before
      the release): it fits no event of the click, someone's;
    - "a touch after a gap in the looks" (none for 0.55 s, the trail over and a touch in it): the pointer may have
      been still in that gap, so the touch fits no move of its trail, someone's;
    - "a touch right before its press" (40 ms before it, seen after a look that had the pointer still) and "a touch
      right after its release, a look between" (58 ms after it, the release seen at a look between them, the line
      written after that look): taken for the press, and for the release with the true release for the press, while
      its slot was OWN_KEYS_SLACK_S wide (the review of 27904200); now one step of Windows', STEP_S, someone's;
    - "a touch right after its release, its line read before it" (the line read at the look that saw the release, the
      click told the agent's there): no second release of that click, someone's;
    - "a touch 40 ms after its release, a look between" (the release seen at it, the line written after it): read as
      that release while a new input had to be OWN_KEYS_SLACK_S past the newest seen (the review of 27904200's probe);
      now one step of Windows', STEP_S, as two reads of one input differ by less: someone's;
    - "its press put off by Windows' steps" (its press read 20 ms early): fails closed, someone's (the slot's cost);
    - "a touch a step from its press" (10 ms before it) and "a touch HOLD_S after its release, a look between" (85 ms
      after it, the line written after that look): taken for the click all the same, as said (STEP_S)."""
    assert HOLD_S == 0.08 and STEP_S == 0.016 and CLICK_S == 1.08
    events, looks, written, last = WATCHED[case]
    if not isinstance(looks, list):
        looks = [round(29.0 + looks + TICK_S * k, 6) for k in range(int(10.0 / TICK_S))]
    quiet = _watched([1.0, *events], looks, written)
    assert not quiet.pending and quiet.last() == pytest.approx(last, abs=1e-6), (case, quiet.pending, quiet.last())


def test_a_quit_taken_as_the_agent_waits_on_the_pass_dialog_says_so_and_parks_her_once_its_seen_gone(monkeypatch,
                                                                                                    states):
    """`ctl stop --quit` taken (1080) while the agent waits HALTED on the Lie Detector's pass dialog (the Lie Detector
    1012 to 1050, the dialog up from 1045 till the watcher's click at 1105): HALTED's why keeps the dialog's words, the
    quit's own after them (QUIT_WAITS_OUT), and `ctl status` says what the quit waits on, the dialog among it; she parks
    once it's seen gone (1107), the watcher's click the agent's own, ok."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1012.0, 1050.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1105.0)
    seen = []
    world.at(1090.0, lambda: seen.append((sup.snapshot().why, sup.snapshot().quit)))
    t = _run(sup, world, 1200.0, [(1080.0, Stop(quit=True))])
    assert seen == [(f"{DIALOG_UP}; {QUIT_WAITS_OUT}", f"`ctl stop --quit` waits out the Lie Detector ({DIALOG_UP}), "
                     f"then, where a park is wanted after it, {QUIT_PARKS_AFTER}, within 30 s, then the agent ends")]
    assert t[0].reply == Reply(True, WENT.said()) and went[-1][0] - 2.0 == pytest.approx(1107.0, abs=TICK_S + 0.01)


@pytest.mark.parametrize("case", ["taken in the alarm", "typed in the dialog's wait", "never closed",
                                  "a restart, never closed"])
def test_a_quit_with_no_park_after_a_lie_detector_waits_for_its_pass_dialog_so_the_agents_click_comes(monkeypatch,
                                                                                                    states, case):
    """The audit of ded92acf: idle, nobody playing her, the Lie Detector 1010 to 1050, her retreat from it there (a safe
    platform: no park wanted after it), its pass dialog up from 1045 and left for the Violetta watcher's OK click about
    a minute after it showed (1105: the owner's answer 1 B of 2026-11-22), as QUIT_ASKED, `ctl status` (QUIT_WAITS_OUT,
    DIALOG_UP) and the `--quit` help tell whoever is at the PC. A `ctl stop --quit` taken in the alarm (1040), or typed
    while the agent waits on the dialog (1061), was answered at the clear's settle (1052) or at once, the dialog up, and
    the agent ended with its key player and perception service: the watcher's click never came, the dialog left up for
    the next start. Now it waits on the dialog as `run --restart` does: answered once it's seen gone (1107), parked
    where her retreat got her, ok, nobody paged, said seen gone; never closed, at its bound (PASS_DIALOG_S after the
    clear: 1140), parked all the same, the dialog's words in its reply, the dialog paged once; and `run --restart` at
    its bound with her retreat there keeps the dialog's words in its parked reply too (the audit's minor: dropped)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    closed = "never closed" not in case
    if closed:
        _ok_clicked(world, 1105.0)
    seen = []
    world.at(1080.0, lambda: seen.append((sup.stopping(), sup.snapshot().why)))
    quit_ = RESTART if case.startswith("a restart") else Stop(quit=True)
    t = _run(sup, world, 1300.0, [(1061.0 if case == "typed in the dialog's wait" else 1040.0, quit_)])
    retreated = f"her retreat from the Lie Detector: {WENT.said()}"
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and world.sent == [
        s for s in world.sent if s[0] <= went[0][0]]  # (nothing of hers after her retreat)
    assert seen == [(None, f"{DIALOG_UP}; {RESTART_WAITS_OUT if quit_.restart else QUIT_WAITS_OUT}")], case
    if closed:
        assert t[0].reply == Reply(True, retreated) and at == [pytest.approx(1107.0, abs=TICK_S + 0.01)]
        assert world.pages == []
        assert "agent: the Lie Detector's pass dialog seen gone: it's over for her moves" in sup.said
        return
    assert t[0].reply == Reply(True, f"{retreated}; {DIALOG_LEFT}") and at == [pytest.approx(1140.0, abs=TICK_S + 0.01)]
    assert world.pages == [(pytest.approx(1140.0, abs=TICK_S + 0.01), DIALOG_TITLE, DIALOG_PAGE, False, "guard")]
    assert marker.read()["wanted"] is None


UNMOVED = ("agent: someone's keyboard or mouse input since the Lie Detector's pass dialog was last seen up, or since "
           "its test's end where it wasn't seen: she may not be where her retreat left her, so a park is wanted after "
           "it")
# (`test_a_quit_with_no_park_after_a_lie_detector_is_parked_from_her_retreat_only_with_nobodys_input_since`) each case:
# its pass dialog's looks ((from, seen), ...; None: up from 1045), when it was closed at the game (None: not there), by
# the Violetta watcher's click or the person's, their keys (from, to, every: s), and when she parks after it (None:
# parked from her retreat alone)
UNMOVED_CASES = {"played after its close": (None, (1070.0, "person"), (1070.5, 1090.0, 0.5), 1100.0),
                 "closed by hand, then left alone": (None, (1070.0, "person"), None, 1080.0),
                 "a key right after its close": (((1045.0, True), (1070.45, False)), None, (1070.0, 1070.2, 0.2),
                                                 1080.2),
                 "left for the watcher's click": (None, (1105.0, "watcher"), None, None),
                 "closed in its settle, then played": (None, (1051.0, "person"), (1052.5, 1060.0, 0.5), 1070.0),
                 "closed before the clear, then played": (None, (1046.0, "person"), (1046.5, 1049.5, 0.5), 1059.5),
                 "closed before the clear, played into its settle": (None, (1046.0, "person"), (1046.5, 1051.5, 0.5),
                                                                     1061.5),
                 "closed before the clear, then left alone": (None, (1046.0, "person"), None, 1056.0),
                 "not known between its sighting and its close": (((1045.0, True), (1046.0, None), (1060.0, False)),
                                                                  None, (1048.0, 1055.0, 0.5), 1065.0),
                 "never seen up, played after its test": (((1030.0, None), (1060.0, False)), None,
                                                          (1041.0, 1049.0, 0.5), 1062.0)}


@pytest.mark.parametrize("case", list(UNMOVED_CASES))
def test_a_quit_with_no_park_after_a_lie_detector_is_parked_from_her_retreat_only_with_nobodys_input_since(monkeypatch,
                                                                                                         states, case):
    """The review of 126edf74: idle, nobody playing her, the Lie Detector 1010 to 1050, her retreat from it there (a
    safe platform: no park wanted after it), `ctl stop --quit` taken in its alarm (1040), waiting it out:
    - "played after its close": its pass dialog up from 1045, closed by the person at the game at 1070, who plays her
      from 1070.5 till 1090 (a key every 0.5 s). It was answered "parked" from her retreat alone, she maybe moved
      since, nothing watching her and no park kept. Now she isn't taken as parked from it: a park wanted after it,
      said, the quit's wait again from the dialog seen gone (1072), and she parks once nobody has used the keyboard or
      mouse for 10 s (1100), ok, nobody paged;
    - "closed in its settle, then played": the dialog closed by the person at 1051, in the clear's settle, the person's
      keys from 1052.5 till 1060, the dialog seen gone at 1053: as the first, she parks at 1070.
    The review of cf1c4bfc: the alarm clears 10 s after the Lie Detector was last seen, so a person who answers it
    closes the dialog with the alarm up as a rule; the start was the clear's settle's end wherever the close fell
    before it (the dialog's sightings followed only after it), so input between the close and that end went
    uncounted, "parked" said from her retreat alone. Now it's counted from the dialog's last sighting wherever it
    falls, its look followed with the alarm up too:
    - "closed before the clear, then played": closed at 1046, keys from 1046.5 till 1049.5, all before the clear: a
      park wanted, she parks at 1059.5;
    - "closed before the clear, played into its settle": the same close, keys till 1051.5: she parks at 1061.5;
    - "not known between its sighting and its close": the dialog seen up from 1045, its look not known from 1046 (the
      client switched to another size, the game in front), the person's keys from 1048 till 1055, the client set back
      at 1060 with the dialog gone: counted from that sighting (fail closed): a park wanted at 1062, she parks at 1065;
    - "never seen up, played after its test": its look not known from 1030 (the client at another size) till 1060, the
      dialog gone then; the person's keys from 1041 till 1049, after its test's end (1040: the alarm clears 10 s after
      the Lie Detector was last seen) but before the clear's settle's end: counted from that test's end (fail closed),
      a park wanted at 1062, she parks then.
    The review of 27904200: counted from the first look without the dialog (up to 0.5 s after the close), a key right
    after the close went uncounted, "parked" said from her retreat alone. Now the close itself counts, a key right after
    it being one with it to Windows' one last input sampled every tick and the dialog looked at every 0.5 s (fail
    closed), only the agent's own click on it leaving her unmoved:
    - "a key right after its close": the close at 1070 (the person's click), a key of theirs at 1070.2, the perception
      service's looks every 0.5 s, its last with the dialog up at 1069.95 and its first without it at 1070.45 (both
      the close and the key between them): a park wanted, she parks 10 s after the key (1080.2);
    - "closed by hand, then left alone" (closed at 1070) and "closed before the clear, then left alone" (at 1046),
      nothing touched after it: she parks 10 s after the close (1080, 1056), not answered parked from her retreat
      alone;
    - "left for the watcher's click": the Violetta watcher's OK click at 1105 (its own, not counted), nothing touched:
      parked from her retreat once the dialog is seen gone (1107)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    if case == "a key right after its close":  # (the service's last look with it up at 1069.95, its next at 1070.45)
        _looked_every(world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    looks, closed, typed, parked = UNMOVED_CASES[case]
    for when, seen in looks or ((1045.0, True),):  # (not known: the client at another size, the game in front)
        world.pass_dialog(when, seen)
    if closed is not None:
        _ok_clicked(world, closed[0], agent=closed[1] == "watcher")  # (the watcher's, else the person's at the game)
    if typed is not None:
        _typed(world, typed[0], typed[1], every=typed[2])
    t = _run(sup, world, 1300.0, [(1040.0, Stop(quit=True))])
    retreated = ("LIE DETECTOR", "lie_detector", "there")
    if parked is None:
        seen_gone = max(closed[0] + DIALOG_GONE_S, 1052.0)  # (the clear's settle's end at the soonest)
        assert t[0].reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}"), case
        assert at == [seen_gone] and [w[1:] for w in went] == [retreated] and UNMOVED not in sup.said
        return
    assert [w[1:] for w in went] == [retreated, ("PARK", "park", "there")], case
    assert went[1][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01) and at == [went[1][0]]
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == [] and sup.said.count(UNMOVED) == 1
    assert sup.wanted_park is None and marker.read()["wanted"] is None


def test_an_unmoved_quit_counts_a_key_windows_reads_a_step_before_the_pass_dialogs_last_look(monkeypatch, states):
    """The review of 27904200 (an unmoved quit, `_unmoved_since`): Windows tells its last input in GetTickCount's
    steps, so a key right after the pass dialog's last look that had it up may read as up to a step before that look;
    it counts all the same (`_someone_since`'s slack, leaning toward someone: fail closed). Idle, the Lie Detector 1010
    to 1050, her retreat from it there, `ctl stop --quit` taken in its alarm (1040); the perception service's looks every
    0.5 s, its last with the dialog up at 1069.95, its first without it at 1070.45; the person's close and a key of
    theirs at 1069.97, each read 20 ms early (1069.95): a park wanted, she parks 10 s after it, not answered parked from
    her retreat."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    _looked_every(world)
    sup = _agent(world)
    sup.ports.desktop.input_age = lambda: world.t - world.input_at + 0.02  # (read a step early)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    world.pass_dialog(1070.45, False)
    _typed(world, 1069.97)
    t = _run(sup, world, 1300.0, [(1040.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there"), ("PARK", "park", "there")]
    assert went[1][0] - 2.0 == pytest.approx(1080.0, abs=TICK_S + 0.01) and at == [went[1][0]]
    assert t[0].reply == Reply(True, WENT.said()) and sup.said.count(UNMOVED) == 1


@pytest.mark.parametrize("case", ["seen in a hunt's wait, then the watcher's click",
                                  "closed by hand in a hunt's wait, then a quit from a phone",
                                  "an earlier Lie Detector's dialog seen, this one's not"])
def test_an_unmoved_quit_counts_from_this_lie_detectors_pass_dialog_wherever_its_seen(monkeypatch, states, case):
    """The review of cf1c4bfc (an unmoved quit, `_unmoved_since`): its pass dialog's last sighting is this Lie
    Detector's, followed in a hunt's wait on it too (its alarm up), and none of an earlier one's:
    - "seen in a hunt's wait, then the watcher's click": a hunt (1001), the Lie Detector 1031 to 1060, her retreat
      there, its pass dialog up from 1050 (seen in the hunt's wait), the person's keys at the game from 1050.5 to
      1052.5 with it up (nothing moves her then), its look not known from 1053.5 (the perception service's failing),
      `ctl stop --quit` at 1055 from a phone (no input), the Violetta watcher's OK click at 1064 (its own, not counted),
      the dialog seen gone then: the hunt over, the alarm waited out, answered parked from her retreat once it's seen
      gone (1066), counted from its last sighting in the hunt's wait (not followed there, the start would be its
      test's end, 1050, and those keys counted: she'd park again);
    - "closed by hand in a hunt's wait, then a quit from a phone": the dialog closed by the person at 1052, nothing
      touched after it, the quit at 1055 from a phone: the close counts (the review of 27904200: a key right after it
      is one with it to Windows' last input), so a park is wanted after it, and she parks 10 s after the close, at the
      clear's settle's end (1062);
    - "an earlier Lie Detector's dialog seen, this one's not": a Lie Detector 1010 to 1050 (her retreat there), its
      dialog seen 1045 to 1046, the person playing her till 1100; another 1200 to 1240 (her retreat there), answered at
      the game (a click a second from 1220 to 1229), its dialog's look not known from 1231 (another client size) till
      1260, gone then; `ctl stop --quit` at 1230 from a phone: answered parked from her retreat at 1262, counted from
      this one's test's end (1230: 10 s before its clear, fail closed), not from the earlier one's sighting."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    retreated = f"her retreat from the Lie Detector: {WENT.said()}"
    if "in a hunt's wait" in case:
        world.lie_detector(1031.0, 1060.0)
        world.pass_dialog(1050.0, True)
        by_hand = case.startswith("closed by hand")
        if by_hand:
            _ok_clicked(world, 1052.0, agent=False)
        else:
            _typed(world, 1050.5, 1052.5, every=0.5)
            world.pass_dialog(1053.5, None)
            _ok_clicked(world, 1064.0)
        t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1055.0, Stop(quit=True))])
        assert sup.sessions[0].over is Over.STOPPED, case
        lie = ("LIE DETECTOR", "lie_detector", "there")
        if by_hand:
            assert t[1].reply == Reply(True, WENT.said()) and sup.said.count(UNMOVED) == 1, t[1].reply
            assert [w[1:] for w in went] == [lie, ("PARK", "park", "there")] and at == [went[1][0]]
            assert went[1][0] - 2.0 == pytest.approx(1062.0, abs=TICK_S + 0.01)
            return
        assert t[1].reply == Reply(True, retreated) and UNMOVED not in sup.said, t[1].reply
        assert at == [pytest.approx(1066.0, abs=TICK_S + 0.01)] and [w[1:] for w in went] == [lie]
        return
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1046.0, agent=False)
    _typed(world, 1046.5, 1100.0, every=0.5)
    world.lie_detector(1200.0, 1240.0)
    _typed(world, 1220.0, 1229.0, every=1.0)
    world.pass_dialog(1231.0, None)
    world.pass_dialog(1260.0, False)
    t = _run(sup, world, 1400.0, [(1230.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, retreated) and at == [1262.0] and UNMOVED not in sup.said
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] * 2


@pytest.mark.parametrize("who", ["quit", "restart"])
@pytest.mark.parametrize("case", ["never seen up, keys after its test", "never seen up, nobody's input",
                                  "seen up, keys before its look was lost", "seen in a hunt's wait, its look lost"])
def test_an_unmoved_quit_at_its_pass_dialogs_bound_keeps_its_park_held_for_a_look_for_someones_input_since(
        monkeypatch, states, who, case):
    """The review of 27904200 and the audit of S1J: a `ctl stop --quit` (or `run --restart`) waiting out a Lie Detector
    whose retreat got her there (the Lie Detector 1010 to 1050 idle, the quit at 1040 from a phone; or a hunt's, 1031
    to 1060, the quit at 1055), its pass dialog not seen gone by its bound (its look not known: the client at 1920x1080
    windowed, which the window fix leaves and the perception service never looks at, or its look failing), is answered
    at that bound (1140; 1150). Someone's keyboard or mouse input since the dialog was last seen up (or since its
    test's end, it never seen up) wants a park after it: the review of 27904200 had found it kept for the next start or
    passed to the new agent, whose guard made it with the dialog not known, and had kept none (UNMOVED_UNKEPT), where
    with her retreat short the park was kept and made so all the same (the audit of S1J). Now one rule: the park is
    kept, or passed on, with its dialog not seen gone said (the crash marker's `dialog`, marker.UNSEEN), so
    that agent's guard holds it till a look has the dialog not up (test_agent_care's next start), the reply saying so
    (KEPT_WHEN) and where she is plainly (she may not be where her retreat left her: the review of 130aef25 found the
    reply saying she was, after its own words that the input may have moved her); with nobody's input since, parked
    from her retreat, the dialog's words after it:
    - "never seen up, keys after its test": keys at 1041 to 1043 (a quit typed in a console, say): not parked, the park
      kept or passed on, held for a look (the quit paged; the restart's new agent takes her over), nothing of hers
      sent;
    - "never seen up, nobody's input": parked from her retreat, the dialog's words after it, ok;
    - "seen up, keys before its look was lost": the dialog seen up from 1041 (the alarm up), the person's keys at the
      game till 1044 with it up (nothing moves her then), its look not known from 1046.5: counted from its last
      sighting (1046.25), followed with the alarm up, so parked from her retreat (not followed, its test's end, and
      those keys counted);
    - "seen in a hunt's wait, its look lost": the same in a hunt's wait on the Lie Detector (its dialog seen from 1051,
      keys till 1052.5, its look lost from 1053.5): followed there too, parked from her retreat at 1150."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    hunt = case.startswith("seen in a hunt's wait")
    quit_ = RESTART if who == "restart" else Stop(quit=True)
    if hunt:
        world.lie_detector(1031.0, 1060.0)
        world.pass_dialog(1051.0, True)
        _typed(world, 1051.0, 1052.5, every=0.5)
        world.pass_dialog(1053.5, None)
        posts, bound = [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1055.0, quit_)], 1150.0
    else:
        world.lie_detector(1010.0, 1050.0)
        if case.startswith("never seen up"):
            world.pass_dialog(1030.0, None)
        else:
            world.pass_dialog(1041.0, True)
            _typed(world, 1041.0, 1044.0, every=0.5)
            world.pass_dialog(1046.5, None)
        if case.endswith("keys after its test"):
            _typed(world, 1041.0, 1043.0, every=0.5)
        posts, bound = [(1040.0, quit_)], 1140.0
    t = _run(sup, world, 1300.0, posts)
    reply = t[-1].reply
    assert at == [bound] and [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")], (case, reply)
    assert not [s for s in world.sent if s[0] > went[0][0]]
    page = (bound, DIALOG_TITLE, DIALOG_PAGE_UNKNOWN, False, "guard")
    if not case.endswith("keys after its test"):
        assert reply == Reply(True, f"her retreat from the Lie Detector: {WENT.said()}; {DIALOG_UNKNOWN}"), case
        assert world.pages == [page] and not [line for line in sup.said if "may not be where her retreat" in line]
        # (no park kept, but its dialog not seen gone kept all the same, apart from it: the next start holds every park
        # of hers for a look, the audit of run J having found nothing kept here)
        assert marker.read()["wanted"] is None and marker.read()["dialog"] == DIALOG_KEPT
        return
    assert KEPT_WHEN == ("and a look has the Lie Detector's pass dialog not up (not seen gone as the agent ended; a "
                         "look made with the game in front at its own 1366x768 alone)")
    left = (f"she may not be where her retreat from the Lie Detector left her (someone's keyboard or mouse input since "
            "the Lie Detector's pass dialog was last seen up, or since its test's end where it wasn't seen)")
    if who == "restart":
        assert reply == Reply(False, f"not parked: {DIALOG_UNKNOWN}: {RESTARTS}; {left}, and the new agent wants her "
                                     "parked, on this game and map: its guard's once the game is in front and nobody "
                                     f"plays her, {KEPT_WHEN}")
        assert world.pages == [page]
    else:
        why = f"not parked: {DIALOG_UNKNOWN}"
        assert reply == Reply(False, f"{why}; {left}, and nothing watches her until the agent starts again (its next "
                                     "start wants her parked, on this game and map: its guard's once the game is in "
                                     f"front {KEPT_WHEN})")
        assert world.pages == [page, _quit_page(bound, why, left=f"{left}, and nothing watches her until the agent "
                                                                 "starts again")]
    kept = marker.read()["wanted"]
    assert (kept["why"], kept["by"]) == ("after the Lie Detector", "lie detector") and "dialog" not in kept
    assert marker.read()["dialog"] == DIALOG_KEPT and marker.unseen(marker.read(), lambda: GAME)
    assert marker.UNSEEN == "not seen gone"
    assert sup.said.count(UNMOVED) == 1


def test_an_unmoved_quit_played_through_its_wait_after_the_close_says_she_may_have_been_moved(monkeypatch, states):
    """The review of 130aef25: a `ctl stop --quit` waiting out a Lie Detector whose retreat got her there, someone's
    input since its pass dialog's last sighting (`_quit_lie_over`: she may not be where her retreat left her, a park
    wanted after it), ends not parked where that input goes on through its wait again; its reply and page said "she's
    where her retreat from the Lie Detector left her" (`_left`) right after its log's own words that she may not be.
    Idle, the Lie Detector 1010 to 1050, her retreat there, the quit at 1040 from a phone, the dialog up from 1045 and
    closed by the person at 1070 (seen gone 1072), who plays her every 0.5 s till 1110: not parked at 1102 (the keyboard
    or mouse in use all through its 30 s), where she is said as it is: she may not be where her retreat left her."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1070.0, agent=False)
    _typed(world, 1070.5, 1110.0, every=0.5)
    t = _run(sup, world, 1300.0, [(1040.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and sup.said.count(UNMOVED) == 1
    left = ("she may not be where her retreat from the Lie Detector left her (someone's keyboard or mouse input since "
            "the Lie Detector's pass dialog was last seen up, or since its test's end where it wasn't seen)")
    why = f"not parked: {KEPT_IN_USE}"
    assert t[0].reply == Reply(False, f"{why}; {left}, and nothing watches her until the agent starts again{KEPT}")
    assert at == [1102.0] and world.pages == [_quit_page(1102.0, why, left=left)], world.pages
    assert "she's where her retreat" not in t[0].reply.said


def test_a_quits_bring_forward_whose_input_cant_be_told_isnt_its_own(monkeypatch, states):
    """The review of S1J-quit-now: a `ctl stop --quit`'s bring-forward that came, with the desktop's input age not told
    as it's asked whether someone's input came in it (`_quit_front`'s INPUT_UNTOLD_IN_IT: someone's click may have
    brought the game), isn't taken for the agent's own, said so, and she parks by the quiet rule (10 s after the
    quit's Enter at 1001.5: 1011.5), not at once; that branch was untested. The game behind (the console) at 1002, its
    input age not told once, as that bring-forward asks it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.front = False
    _typed(world, 1001.5)  # (Enter: the quit taken half a second on, as ctl starts)
    real, untold = sup.ports.desktop.input_age, []

    def input_age():  # (not told once, as the quit's own bring-forward asks whether input came in it)
        if not untold and sys._getframe(2).f_code.co_name == "_quit_front":  # (through `_input_age`)
            untold.append(round(world.t, 2))
            return None
        return real()
    sup.ports.desktop.input_age = input_age
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    said = [line for line in sup.said if line.startswith("agent: `ctl stop --quit`: the game ")]
    assert said == [f"agent: `ctl stop --quit`: the game brought to the front at once, not taken for the agent's own "
                    f"({INPUT_UNTOLD_IN_IT}): {QUIT_QUIET}"], said
    assert INPUT_UNTOLD_IN_IT == "whether the keyboard or mouse was used as it did can't be told" and untold == [1002.0]
    assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said())
    assert went[0][0] - 2.0 == pytest.approx(1011.5, abs=TICK_S + 0.01), went
    assert not [s for s in world.sent if s[0] < 1011.5]


@pytest.mark.parametrize("then", ["a hard stop", "the agent's end", "the agent's end, its dialog not seen gone",
                                  "nobody's input since", "answered, its dialog left up",
                                  "not seen up, keys after its test's end", "not seen up, no keys after its test's end",
                                  "not seen up, its clear long before now"])
def test_a_quit_of_a_hunts_lie_detector_wait_answered_at_its_end_is_parked_only_unmoved(monkeypatch, states, then):
    """The review of 130aef25: a `ctl stop --quit` posted while a hunt waits on the Lie Detector, answered at the
    session's end where the quit doesn't wait it out (a hard stop, the agent's end: `_said_wait_quit`), said "parked"
    from her retreat there alone, though the person had closed its pass dialog and played her after it. Now it goes by
    the rule a quit waiting it out goes by (`_wait_unmoved_since`: since the dialog's last sighting, or its test's end):
    a hunt, the Lie Detector 1031 to 1060, her retreat there, the dialog up from 1050, closed by the person at 1052,
    their keys 1052.5 to 1054.7, the quit at 1054.8:
    - "a hard stop" at 1054.85: not parked, she may not be where her retreat left her, no park kept (owner question 73);
    - "the agent's end" (Ctrl+C) at 1054.85: not parked, the same, the park after it kept for the next start (its pass
      dialog seen gone 2 s after the close: not held for a look, `_park_unseen`);
    - "the agent's end, its dialog not seen gone" (the alarm cleared in the hunt's wait, 1052, its dialog left up and
      the game sent behind by the person at 1053, their keys 1053.5 to 1054.7 in their own window): not parked, the
      park after it kept with that dialog not seen gone said (the crash marker's `dialog` UNSEEN, KEPT_WHEN), held by
      the next start for a look (the review of 994b93f8 found that outcome untested);
    - "nobody's input since" (no keys, the dialog left up), a hard stop at 1054.85: parked from her retreat, as before;
    - "answered, its dialog left up" (the person's keys answering the test, 1046 to 1049.5, the dialog then left up for
      the watcher's click), a hard stop at 1054.85: parked from her retreat, counted from the dialog's last sighting in
      the hunt's wait (not from 10 s before now, its test's end were it not seen, which those keys are after).
    Each of those but the one cleared with the Lie Detector's alarm still up as the agent ends: its words after
    (ALARM_STAYS). With the dialog never seen up in the hunt's wait (the game sent behind by the person before it
    showed, its alarm cleared at 1060, the quit at 1064.8 and a hard stop at 1064.85), counted from its test's end,
    END_S before the session's clear (`_wait_unmoved_since`: the review of 8b5753a1 found that branch untested):
    - "not seen up, keys after its test's end" (behind at 1049, their keys 1052.5 to 1054.7): not parked;
    - "not seen up, no keys after its test's end" (behind at 1049, nothing after): parked from her retreat;
    - "not seen up, its clear long before now" (its alarm cleared at 1052, behind at 1041, their keys 1044 to 1050):
      not parked, counted from END_S before that clear (1042), not before now (1055: the keys before it)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    unseen, never = then.endswith("not seen gone"), then.startswith("not seen up")
    early = then.endswith("long before now")  # (its alarm cleared well before the quit: its clear, not now, counts)
    world.lie_detector(1031.0, 1052.0 if unseen or early else 1060.0)
    world.pass_dialog(1050.0, True)
    if never:  # (the game sent behind by the person before the dialog showed: never seen up in the hunt's wait)
        world.at(1041.0 if early else 1049.0, lambda: (setattr(world, "front", False),
                                                       setattr(world, "input_at", world.t)))
        if then.startswith("not seen up, keys"):
            _typed(world, 1052.5, 1054.7, every=0.2)  # (their keys in their own window, after its test's end)
        elif early:
            _typed(world, 1044.0, 1050.0, every=0.5)  # (after END_S before its clear, before END_S before now)
    elif then == "answered, its dialog left up":
        _typed(world, 1046.0, 1049.5, every=0.5)  # (the test answered at the game, before its dialog shows)
    elif unseen:  # (the game sent behind by the person, its dialog left up: not known from then; their keys after)
        world.at(1053.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", world.t)))
        _typed(world, 1053.5, 1054.7, every=0.2)
    elif then != "nobody's input since":
        _ok_clicked(world, 1052.0, agent=False)  # (closed by the person)
        _typed(world, 1052.5, 1054.7, every=0.2)  # (then the person plays her: her keys at the game)
    quit_at = 1064.8 if never else 1054.8  # (after its clear where it's never seen up: the session's clear counts)
    posts = [(1001.0, Hunt(HuntPolicy(0, 10.0))), (quit_at, Stop(quit=True))]
    until = 1200.0
    if then.startswith("the agent's end"):
        until = 1054.85  # (`_run` ends the agent there: its shutdown, as Ctrl+C)
    else:
        posts.append((quit_at + 0.05, Stop(now=True, by="ctl stop --now")))
    t = _run(sup, world, until, posts)
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] and sup.sessions[0].over is Over.STOPPED
    reply, head = t[1].reply, "the hunt is over (stopped while it waited on the Lie Detector)"
    if never:  # (no look had its dialog up in the hunt's wait: none set in that cycle)
        assert sup._dialog_up_at is None and world.alarm is None, then
    if then == "not seen up, no keys after its test's end":  # (its alarm down by then: no ALARM_STAYS)
        assert reply == Reply(True, f"{head}; her retreat from the Lie Detector: {WENT.said()}"), reply
        return
    if then in ("nobody's input since", "answered, its dialog left up"):
        assert reply == Reply(True, f"{head}; her retreat from the Lie Detector: {WENT.said()}; {STAYS}"), reply
        return
    assert not reply.ok and reply.said.startswith(f"not parked: {head}; she may not be where her retreat from the Lie "
                                                  f"Detector left her (someone's keyboard"), reply
    kept = (marker.read() or {}).get("wanted")
    if then == "a hard stop" or never:
        assert kept is None and sup.wanted_park is None, kept
        return
    assert (kept["why"], kept["by"]) == ("after the Lie Detector", "lie detector"), kept
    if unseen:  # (its dialog not seen gone as the agent ends: the next start holds it for a look)
        assert marker.read()["dialog"] == DIALOG_KEPT, marker.read()
        assert f"until the agent starts again{KEPT_HELD}" in reply.said and KEPT_WHEN in reply.said, reply
        return
    assert marker.read()["dialog"] is None  # (seen gone; its alarm up still, its next start's own cycle then)
    assert f"until the agent runs with the Lie Detector's alarm cleared{KEPT}; {STAYS_KEPT}" in reply.said, reply


@pytest.mark.parametrize("dialog", ["left up", "closed"])
def test_the_agents_end_in_a_hunts_wait_on_its_pass_dialog_keeps_that_dialog_for_the_next_start(monkeypatch, states,
                                                                                                dialog):
    """The audit of run J: the agent's plain end (Ctrl+C, its console's close) while a hunt waited to resume on a Lie
    Detector's pass dialog not seen gone kept nothing of that dialog where no park was wanted (her retreat from it
    there), so the next start's parks weren't held for a look at it. Now it's kept for the next start apart from any
    park (the crash marker's `dialog`: `_session_over`). A `ctl hunt`, the Lie Detector 1031 to 1050, her retreat from
    it there, its pass dialog up from 1045: "left up" (never closed), the agent's end at 1100 in that wait: no park
    kept, the dialog kept; "closed" (the watcher's click at 1080, seen gone at 1082, the hunt resumed), the agent's end
    at 1100 as she hunts: neither. The review of 45c46985 found it written at that clean end alone, none at the wait's
    own marks (an agent dead there, killed or its console closed past its threads' join, kept nothing of it): kept at
    them now (1079: `_kept_unseen`, a session waiting), and let go of with the resume (1090)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 4.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1050.0)
    world.pass_dialog(1045.0, True)
    if dialog == "closed":
        _ok_clicked(world, 1080.0)
    marks = {}
    for at in (1079.0, 1090.0):  # (the crash marker as the wait's own marks left it: a death there reads this)
        world.at(at, lambda at=at: marks.update({at: (marker.read() or {}).get("dialog")}))
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])  # (the agent's end at 1100: Ctrl+C, say)
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")], went
    assert sup.sessions[0].resumes == (dialog == "closed") and marker.read()["wanted"] is None
    assert marks == {1079.0: DIALOG_KEPT, 1090.0: DIALOG_KEPT if dialog == "left up" else None}, marks
    assert marker.read()["dialog"] == (DIALOG_KEPT if dialog == "left up" else None), marker.read()


@pytest.mark.parametrize("look", ["a look has it not up", "no look since"])
def test_a_pass_dialog_the_agent_before_ended_with_is_kept_again_only_while_no_look_has_it_not_up(monkeypatch, states,
                                                                                                 look):
    """(the crash marker's `dialog`: `_kept_unseen`) A Lie Detector's pass dialog the agent before ended with not seen
    gone holds every park of hers from the start (`park_unseen`, said: UNSEEN_START), and is kept for the next start
    again only while no look since has had it not up (`dialog_unsure`), a park asked meanwhile or not (`park_unseen`
    drops it at one): "a look has it not up" (the game in front, the dialog not seen): none kept at the agent's end
    (1010), though no park was asked; "no look since" (the game behind all through, its look not known): kept again.
    Its hold kept for want of a park asked had been written again at each transition, the dialog seen gone."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    previous = {"pid": 1, "clean": True, "state": "halted", "halt": "lie detector", "map": MAP, "wanted": None,
                "dialog": DIALOG_KEPT}
    sup = _agent(world, previous=previous)
    if look == "no look since":
        world.front = False
    _run(sup, world, 1010.0)
    assert f"agent: {UNSEEN_START}" in sup.said and sup.wanted_park is None
    assert marker.read()["dialog"] == (None if look == "a look has it not up" else DIALOG_KEPT), marker.read()


def test_run_restart_waits_a_lie_detector_out_till_its_pass_dialog_is_seen_gone_or_its_bound(monkeypatch, states):
    """The owner's answers (a) of 2026-11-24's third round and 2 of its second: `run --restart` asked (1020) with the
    Lie Detector under way (1012 to 1050, the game in front, someone at it: no retreat) waits it out till its pass
    dialog is seen gone (the watcher's OK click at 1105: 1107), then ends at once, no park of its own, the park wanted
    after it passed to the new agent, nobody paged; the dialog never closed, it ends at its bound (PASS_DIALOG_S after
    the clear, 1140), the dialog's words in its reply, the dialog paged once then, the park passed on all the same (the
    new agent's guard holds it while the dialog is up: test_agent_care). (The game behind: test_the_pass_dialog_not_
    known_for_the_game_behind_is_looked_at_by_a_quits_restarts_or_resumes_bring_forward.)"""
    for closed in (True, False):
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world, by_hand=lambda: True)
        at = _answered_at(sup, world)
        world.lie_detector(1012.0, 1050.0)
        world.pass_dialog(1045.0, True)
        if closed:
            _ok_clicked(world, 1105.0)
        t = _run(sup, world, 1300.0, [(1020.0, RESTART)])
        over = "the Lie Detector is over" if closed else DIALOG_LEFT
        new = ("the new agent wants her parked, on this game and map: its guard's once the game is in front and "
               "nobody plays her" + ("" if closed else f", {KEPT_WHEN}"))  # (its dialog not seen gone: held for a look)
        assert t[0].reply == Reply(False, f"not parked: {over}: {RESTARTS}; she's where she was, and {new}"), closed
        assert at == [1107.0 if closed else 1140.0] and world.sent == []
        assert world.pages == ([] if closed else [(1140.0, DIALOG_TITLE, DIALOG_PAGE, False, "guard")])
        assert marker.read()["wanted"]["why"] == "after the Lie Detector"
        assert marker.read()["dialog"] == (None if closed else DIALOG_KEPT)
    # The agent's end (Ctrl+C, 1080) in that dialog's wait, her retreat from the Lie Detector short (no one playing
    # her): the park her retreat left wanted passed on, held by the new agent for a look at the dialog, said so (the
    # agent ended halted on that cycle, the dialog not seen gone: `_kept_unseen`, the review of 8b5753a1).
    _grinds(monkeypatch, world := World())
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1012.0, 1050.0)
    world.pass_dialog(1045.0, True)
    t = _run(sup, world, 1080.0, [(1020.0, RESTART)])
    new = ("the new agent wants her parked, on this game and map: its guard's once the game is in front and nobody "
           f"plays her, {KEPT_WHEN}")
    assert t[0].reply == Reply(False, f"not parked: the agent is stopping (the test's end); she's where she was, and "
                                      f"{new}"), t[0].reply
    kept = marker.read()["wanted"]
    assert (kept["why"], kept["by"]) == ("not parked: too late", "lie detector") and marker.read()["dialog"] == (
        DIALOG_KEPT)


@pytest.mark.parametrize("who", ["quit", "restart", "resume"])
@pytest.mark.parametrize("case", ["closed, then Alt+Tab", "left to the watcher, then switched away"])
def test_the_pass_dialog_not_known_for_the_game_behind_is_looked_at_by_a_quits_restarts_or_resumes_bring_forward(
        monkeypatch, states, who, case):
    """The review of S1Z-ld-dialog: the pass dialog's look is not known while the game is behind (the live service's
    frames unfit then), so a person who answers the Lie Detector and goes back to another window held a quit's park, a
    restart's end and a hunt's resume till the dialog's bound (1140), or for good, nothing bringing the game forward
    to look. Now the agent brings the game to the front itself to look (not a move of hers: LOOK_FRONT), a quit's at
    once (the owner's answer 3 of 2026-11-25), a restart's and a resume's by their own rule on input (nobody at the
    keyboard or mouse for FRONT_QUIET_S: the owner's answers 2 of 2026-11-19 and (b) of 2026-11-24's third round), and
    the Lie Detector is over for her moves once a look since has the dialog gone for DIALOG_GONE_S. The Lie Detector
    1012 to 1050 (`ctl stop --quit` typed in a console at 1005, the game behind, its gate shut till 1012.5 by Windows
    telling nothing of the foreground's changes, so its wait lasts into the Lie Detector; or `run --restart` in the
    Lie Detector, at 1020; a hunt's 1031 to 1050, its retreat there), the person at the game from 1025 answering it (a
    click every 2 s to 1043), its pass dialog up from 1045:
    - "closed, then Alt+Tab": their OK click at 1060, then the console at 1060.9, within the dialog's settle: the
      quit's look at once (1061, the agent's next tick), seen gone 1063, its wait from then, she parks once nobody has
      touched anything for 10 s (1071: its option B); the restart's and the resume's look at 1071, seen gone 1073: the
      restart ends then, the hunt resumes then;
    - "left to the watcher, then switched away": the console at 1060.9, the dialog up: brought to the front (the
      quit's at 1061, the others' at 1071), seen up, the Violetta watcher's OK click at 1105 (its own, not counted as
      anyone's input), seen gone 1107: she parks then, the restart ends, the hunt resumes.
    Nothing of hers is sent before; the agent's bring-forward is the one. The window fix's hold after the game's return
    (agent.care.FixGate) doesn't count the quit's own look, nobody's input in it or since (Supervisor.own_return: the
    owner's answer 3 of 2026-11-25 has it at once), but counts the restart's and the resume's, by the quiet rule (the
    review of 11bc6e1f found both taken for the quit's own)."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    if who == "quit":
        _heard_from(monkeypatch, world, sup, 1012.5)
    else:
        _told(monkeypatch, world, sup)
    owns = []  # (0.1 s after each bring-forward of the agent's, the return as the guard's looks see it then)
    world.told.append(lambda front: world.at(world.t + 0.1, lambda: owns.append(sup.own_return(0.1))))
    at = _answered_at(sup, world)
    resume = who == "resume"
    alarm_at = 1031.0 if resume else 1012.0
    if not resume:
        world.front = False  # (the console the quit or restart was typed in)
        _typed(world, 1005.0)
        _clicked(world, 1025.0, True)
    world.lie_detector(alarm_at, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    if case == "closed, then Alt+Tab":
        _ok_clicked(world, 1060.0, agent=False)
    else:
        _ok_clicked(world, 1105.0)
    world.at(1060.9, lambda: (setattr(world, "front", False), setattr(world, "input_at", 1060.9),
                              sup.foreground(False)))  # (Alt+Tab to the console, just before the agent's tick)
    over = (1063.0 if who == "quit" else 1073.0) if case == "closed, then Alt+Tab" else 1107.0  # (seen gone then)
    posts = ([(1001.0, Hunt(HuntPolicy(0, 10.0)))] if resume else [(1005.0, Stop(quit=True))] if who == "quit" else
             [(1020.0, RESTART)])  # (the restart's in the Lie Detector)
    t = _run(sup, world, 1300.0, posts)
    assert world.fronted == [pytest.approx(1061.0 if who == "quit" else 1071.0, abs=TICK_S)], (who, case)
    assert owns == [who == "quit"], (who, case)
    words = (f"session: {LOOK_FRONT}" if resume else f"agent: `ctl stop --quit`: {LOOK_FRONT}" if who == "quit" else
             f"agent: `run --restart`: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}")
    assert words in sup.said and world.pages == []
    if resume:
        session = sup.sessions[0]
        resumed = _spans(states, "hunting", 1300.0)[1][0]
        assert session.resumes == 1 and resumed == pytest.approx(over, abs=TICK_S + 0.01), (case, resumed)
        assert not [s for s in world.sent if 1034.0 < s[0] < resumed]
        return
    assert not [s for s in world.sent if s[0] < over]
    if who == "restart":
        new = ("the new agent wants her parked, on this game and map: its guard's once the game is in front and "
               "nobody plays her")
        assert t[0].reply == Reply(False, f"not parked: the Lie Detector is over: {RESTARTS}; she's where she was, "
                                          f"and {new}") and at == [pytest.approx(over, abs=TICK_S + 0.01)]
        assert went == [] and world.sent == []
        return
    parked = 1071.0 if case == "closed, then Alt+Tab" else over  # (her park by its option B: 10 s from the Alt+Tab)
    assert not [s for s in world.sent if s[0] < parked]
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01) and at == [went[0][0]] and LIE_OVER in sup.said


@pytest.mark.parametrize("asked", ["ctl stop --quit", "ctl hunt"])
def test_the_pass_dialog_left_up_with_the_game_behind_moves_nothing_once_the_game_is_brought_forward(monkeypatch,
                                                                                                     states, asked):
    """The review of S1Z-ld-dialog: the pass dialog left up as the agent starts (its quit or restart before having
    ended at the dialog's bound, say) with the game behind, so its look isn't known (nothing held then), and the first
    look at the game in front comes a while after it's brought forward (here 0.4 s: live, up to DIALOG_LOOK_S and
    feed.NOT_VISIBLE_S). `ctl stop --quit` typed in a console (1004): the agent brings the game to the front itself
    at once (the owner's answer 3 of 2026-11-25), but her park waits for a look since (`_dialog_after_front`),
    which has the dialog up: WAITING on it, nothing sent, not parked at the quit's wait's end (1034), its words the
    dialog's (it had sent her park's plans at the next tick, 0.25 s after, on the look from before it). `ctl hunt` typed
    in a console: the hunt starts (not known), its looks bring the game forward once quiet, and its first look since
    has the dialog up: PassDialogUp, the hunt ends there, nothing of it sent (no retreat, none can be made with it up),
    WAITING on it after (its plans had gone into the dialog)."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.dialog, world.dialog_since, world.look_lag = True, 990.0, 0.4
    world.front = False  # (the console: the dialog's look not known)
    sup.foreground(False)
    _typed(world, 1004.0)
    if asked == "ctl hunt":
        fronted = _looks(world, sup)
        t = _run(sup, world, 1100.0, [(1004.0, Hunt(HuntPolicy(0, 10.0)))])
        session = sup.sessions[0]
        assert fronted and 1014.0 <= fronted[0][0] <= 1014.5 and [s for s in world.sent if s[1] == "hunt"] == []
        assert session.over is Over.STOP and went == [] and world.sent == [] and t[0].reply.ok
        assert sup.last_hunt["exit"] == 1 and any(line.startswith(f"PASS DIALOG: {DIALOG_LEFT}") for line in sup.said)
        # (paged in its own words once: the review of S1Z-ld-dialog's fixes found "close it at the game" said twice)
        assert [p[1:] for p in world.pages] == [("MapleStory: the hunt stopped", f"the hunt stopped: {DIALOG_LEFT}",
                                                 True, "hunt_stop")]
        senses = session.hunter.senses  # (its start's looks checked: the session's checks; taken off at its end)
        assert session.checks == [sup._dialog_check] and sup._dialog_check not in senses.checks + senses.glance_checks
        assert _seq(states)[-1] == "waiting" and sup.snapshot().why == DIALOG_LEFT
        return
    at = _answered_at(sup, world)
    t = _run(sup, world, 1100.0, [(1004.0, Stop(quit=True))])
    why = f"not parked: {DIALOG_LEFT}"
    assert world.fronted == [pytest.approx(1004.0, abs=TICK_S)] and went == [] and world.sent == []
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and at == [pytest.approx(1034.0, abs=TICK_S)]
    assert world.pages == [_quit_page(at[0], why)] and _seq(states)[-1] == "waiting"


def test_a_pass_dialog_seen_up_holds_her_moves_till_its_seen_gone_the_game_sent_behind_meanwhile(monkeypatch, states):
    """The review of S1Z-ld-dialog: WAITING on the pass dialog seen up (from 1000, no Lie Detector of this agent's), a
    `ctl hunt` asked (1005: it starts once the dialog is closed), the person switching to another window (1010: the
    dialog's look not known with the game behind) had the agent go IDLE and the hunt start, its looks bringing the game
    forward and her keys going to the dialog. Seen up, it's up till it's seen gone (DIALOG_GONE_S of looks not seeing
    it), not known meanwhile counting as up: WAITING on it all through, the game back in front with it up (1025), and
    the hunt starts only once it's seen gone (closed at 1040: 1042); a `ctl hunt` asked from a console meanwhile
    (1030, the game behind again from 1028) is queued behind the first (one at a time), not started."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    fronted = _looks(world, sup)
    world.dialog, world.dialog_since = True, 990.0
    world.at(1010.0, lambda: setattr(world, "front", False))
    world.at(1025.0, lambda: setattr(world, "front", True))
    world.at(1028.0, lambda: setattr(world, "front", False))
    world.at(1035.0, lambda: setattr(world, "front", True))
    world.pass_dialog(1040.0, False)
    whys = []
    for when in (1015.0, 1030.5):
        world.at(when, lambda: whys.append((sup.snapshot().state, sup.snapshot().why)))
    t = _run(sup, world, 1100.0, [(1005.0, Hunt(HuntPolicy(0, 1.0))), (1030.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply == Reply(True, f"the hunt starts once it's closed ({DIALOG_LEFT})", hunt=1)
    assert t[1].reply == Reply(False, ONE_HUNT) and whys == [(State.WAITING, DIALOG_LEFT)] * 2
    assert len(sup.sessions) == 1 and sup.sessions[0].started == pytest.approx(1042.0, abs=TICK_S + 0.01)
    assert not [s for s in world.sent if s[0] < 1042.0] and went == [] and fronted == []


def _watcher(world: World, start: float) -> list:
    """The Violetta watcher's OK click on the pass dialog as control.violetta_live makes it, from `start` (the alarm's
    sighting): the dialog looked for every OK_CHECK_S on the perception service's frames, which are fit to look at
    only with the game in view (none behind or minimized), while the alarm is up and AFTER_S after it went; seen
    OK_SEEN looks in a row with the alarm gone (the key player refuses the answering kinds while it's up: owner
    question 34), its OK clicked once, as the key player plays it (`_ok_clicked`: its pointer's trail, its press and
    release, its line), the dialog closed by it. When the click landed, kept."""
    from gamelab.control.violetta_live import AFTER_S, OK_CHECK_S, OK_SEEN
    clicks, seen, gone = [], [0], [None]

    def look():
        if world.alarm is not None:
            gone[0] = None
        elif gone[0] is None:
            gone[0] = world.t
        if gone[0] is not None and world.t - gone[0] > AFTER_S:
            return
        seen[0] = seen[0] + 1 if world.in_view() and world.dialog is True and world.alarm is None else 0
        if seen[0] >= OK_SEEN:
            clicks.append(round(world.t + CLICK_S, 2))
            _ok_clicked(world, world.t + CLICK_S)
            return
        world.at(world.t + OK_CHECK_S, look)
    world.at(start, look)
    return clicks


def _answered(world: World) -> None:
    """Idle, nothing waiting on it (no quit, restart or hunt's resume): the Lie Detector 1010 to 1050, answered at the
    game (a click every 2 s 1027 to 1043, nobody at the keyboard or mouse before), its pass dialog up from 1045."""
    world.input_at = 900.0
    world.lie_detector(1010.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)


IDLE_HELD = "agent: the game not brought to the front to look at the Lie Detector's pass dialog ({})"


@pytest.mark.parametrize("case", ["closed", "left to the watcher", "typing elsewhere", "minimized"])
def test_after_a_lie_detector_the_agent_brings_the_game_forward_itself_to_look_at_its_pass_dialog(monkeypatch, states,
                                                                                                    case):
    """The owner's answer 1 of 2026-11-25 to run I's hand-off ("once nobody has used the keyboard or mouse for 10 s, the
    agent brings the game to the front itself to look, as the quit does. Then it carries on, and its own OK click lands
    if the dialog is still up"): idle, nothing waiting on the Lie Detector (no quit, restart or hunt's resume), 1010 to
    1050, answered at the game (someone playing her: no retreat of the agent's own), its pass dialog up from 1045, the
    person switching to another window at 1047 (their Alt+Tab, Windows' word of it told), so its look isn't known after
    the clear's settle (1052). Run I's audit found the agent HALTED on it for as long as the game stayed behind: no
    guard's pass, no park after it, no pet food, and no OK click of the watcher's, which needs the game in front. Now,
    once nobody has used the keyboard or mouse for 10 s (1057; its gate's quiet rule said once meanwhile), the agent
    brings the game to the front itself to look (LOOK_FRONT: not a move of hers), and carries on as ever:
    - "closed": the person closed the dialog (1046): seen gone 2 s after the look (1059), IDLE, the features tick, and
      the park asked at the first tick (the guard's, as after the Lie Detector) is made then, nothing sent before;
    - "left to the watcher": the Violetta watcher sees it up once the game is in front (it looks only at the game in
      view) and its OK click lands then, the dialog seen gone 2 s after it, then the same;
    - "typing elsewhere": the person types in that other window till 1079: nothing brought forward till 10 s after
      their last key (1089), then the same;
    - "minimized": the game minimized at 1047: restored and brought to the front (as her hunt's looks restore it), then
      the same.
    `ctl status` says what the agent's own look does meanwhile (IDLE_LOOK). Nobody paged."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world, ask=1051.0)  # (the guard: a park asked at its first tick from 1051, as after the LD)
    sup = _told(monkeypatch, world, _with(feature, _agent(world, features=[feature], by_hand=lambda: True)))
    _answered(world)
    clicks = _watcher(world, 1010.0)
    if case != "left to the watcher":
        _ok_clicked(world, 1046.0, agent=False)  # (closed at the game by the person)
    _sent_behind(world, sup, 1047.0, None, minimized=case == "minimized")
    if case == "typing elsewhere":
        _typed(world, 1049.0, 1079.0)
    whys = []
    world.at(1054.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1200.0)
    look_at = 1089.0 if case == "typing elsewhere" else 1057.0
    assert world.fronted == [pytest.approx(look_at, abs=TICK_S)], case
    look = (LOOK_FRONT.replace("the game brought", "the game restored and brought") if case == "minimized" else
            LOOK_FRONT)
    assert f"agent: nobody has used the keyboard or mouse for 10 s: {look}: try 1 of {IDLE_LOOKS}" in sup.said
    assert sup.said.count(IDLE_HELD.format(IN_USE_S)) == 1 and whys == [f"{DIALOG_UNKNOWN}; {IDLE_LOOK}"]
    if case == "left to the watcher":  # (its click once the game is in front: OK_SEEN looks, 0.5 s apart, then it)
        assert len(clicks) == 1 and look_at < clicks[0] < look_at + 3.0 and len(world.lie_clicks) == 1
    else:
        assert clicks == []
    over = (clicks[0] if clicks else look_at) + DIALOG_GONE_S  # (seen gone)
    halted = _spans(states, "halted (lie detector)", 1200.0)
    assert len(halted) == 1 and halted[0][1] == pytest.approx(over, abs=TICK_S + 0.01), case
    assert "agent: the Lie Detector's pass dialog seen gone: it's over for her moves" in sup.said
    assert not [s for s in world.sent if s[0] < over] and world.pages == []
    first = [tick for tick in feature.ticks if tick[0] >= 1010.0][0]  # (none halted)
    assert first[0] == pytest.approx(over, abs=TICK_S + 0.01) and first[1] == "idle"
    assert [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(over, abs=TICK_S + 0.01)
    assert (world.front, world.minimized) == (True, False) and _seq(states)[-2:] == ["parking", "idle"]


@pytest.mark.parametrize("case", ["no key player up", "the desktop locked", "a takeover's front held", "a hard stop"])
def test_the_agents_own_look_at_a_pass_dialog_after_a_lie_detector_goes_only_through_its_gate(monkeypatch, states,
                                                                                               case):
    """The owner's answer 1 of 2026-11-25, through the agent's gate: the Lie Detector answered with nothing waiting on
    it (as test_after_a_lie_detector_the_agent_brings_the_game_forward_itself_to_look_at_its_pass_dialog), its pass
    dialog closed by the person at 1046 and the game sent behind at 1047. The agent's own look, due at 1057 (10 s of
    nobody's input), is asked of its gate (Supervisor.front_refused, `_looking`), which refuses it, said once in
    lab/agent.log, nothing brought forward and nothing sent, HALTED on the Lie Detector all the while:
    - "no key player up" (gone from 1048: a Lie Detector on screen would raise no alarm), till it's up again (1100):
      the look then;
    - "the desktop locked" (from 1048: its frames unfit, a bring-forward mends nothing), till it's unlocked (1100): the
      look then;
    - "a takeover's front held" (a hunt taken over before: nothing brings the game forward till `ctl hunt`, which is
      refused halted): none all through, `ctl status` saying it doesn't and why, the wait the person's (`idle_yours`),
      and paged so at the dialog's bound (1140: `dialog_page_yours`), not with the agent's own look promised (the
      review of 370c3621 found IDLE_LOOK and DIALOG_PAGE_IDLE said all through, nothing ever brought forward);
    - "a hard stop" (`ctl stop --now` typed at 1053: HALTED(STOPPED), its gate shut, nothing of the agent's till `ctl
      resume`, typed at 1100, back to the cycle): the look 10 s after that (1110).
    The look made, the dialog is seen gone 2 s on, and the agent goes on (IDLE)."""
    from gamelab.agent.session import TAKEN_BY
    from gamelab.agent.supervisor import FRONT_HELD
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _ok_clicked(world, 1046.0, agent=False)
    _sent_behind(world, sup, 1047.0, None)
    posts, why = [], None
    if case == "no key player up":
        world.at(1048.0, lambda: setattr(world, "up", False))
        world.at(1100.0, lambda: setattr(world, "up", True))
        why = "no key player up: a Lie Detector on screen would raise no alarm"
    elif case == "the desktop locked":
        world.at(1048.0, lambda: setattr(world, "locked", True))
        world.at(1100.0, lambda: setattr(world, "locked", False))
        why = LOCKED
    elif case == "a takeover's front held":
        held = f"{TAKEN_BY} (the game sent behind 3 times in 40 s while she hunted)"
        world.at(1000.5, lambda: sup.front.hold(held))
        why = f"{held}: {FRONT_HELD}"
    else:
        _typed(world, 1053.0)  # (`ctl stop --now` typed in the console, then `ctl resume`)
        _typed(world, 1100.0)
        posts = [(1053.0, Stop(now=True)), (1100.0, Resume())]
    t = _run(sup, world, 1200.0, posts)
    look_at = None if case == "a takeover's front held" else 1110.0 if case == "a hard stop" else 1100.0
    assert world.fronted == ([] if look_at is None else [pytest.approx(look_at, abs=TICK_S)]), case
    in_use = case in ("no key player up", "a hard stop")  # (from 1052 to 1057; the others refuse it first)
    assert world.sent == [] and sup.said.count(IDLE_HELD.format(IN_USE_S)) == in_use, case
    if why is not None:
        assert sup.said.count(IDLE_HELD.format(why)) == 1, case
    if look_at is None:
        assert world.pages == [(1140.0, DIALOG_TITLE, dialog_page_yours(why), False, "guard")]
        assert _seq(states)[-1] == "halted (lie detector)" and sup.snapshot().why == f"{DIALOG_UNKNOWN}; " \
                                                                                     f"{idle_yours(why)}"
        assert IDLE_LOOK not in " ".join(sup.said) and why == (
            "the hunt taken over (the game sent behind 3 times in 40 s while she hunted): nothing brings the game "
            "forward until `ctl hunt`")
        return
    if case == "a hard stop":
        assert t[1].reply == Reply(True, f"resumed: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_LOOK}")
        assert _seq(states)[-3:] == ["halted (stopped)", "halted (lie detector)", "idle"]
    assert world.pages == [] and _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(
        look_at + DIALOG_GONE_S, abs=TICK_S + 0.01)
    assert _seq(states)[-1] == "idle" and f"agent: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}: " \
                                          f"try 1 of {IDLE_LOOKS}" in sup.said


def test_the_agents_own_look_at_a_pass_dialog_never_goes_with_a_lie_detectors_alarm_up(monkeypatch, states):
    """The agent's own look at a Lie Detector's pass dialog (the owner's answer 1 of 2026-11-25) never goes with the
    Lie Detector's alarm up: the dialog closed by the person at 1046 and the game sent behind at 1047 (as
    test_after_a_lie_detector_the_agent_brings_the_game_forward_itself_to_look_at_its_pass_dialog), a new Lie
    Detector's alarm come up in the tick its look was due (1057), after that tick's first read of it (as the desktop's
    lock is read: a race of microseconds live, where window.front_refused's own look at the alarm file holds it too):
    nothing brought forward, said; HALTED on the new one from the next tick, and at its clear (1070) its own wait
    afresh (its own tries), the look at its settle's end (1072) and the dialog seen gone 2 s on."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _ok_clicked(world, 1046.0, agent=False)
    _sent_behind(world, sup, 1047.0, None)
    came, locked = [], sup.ports.desktop.locked

    def lock_read():  # (the new Lie Detector's alarm up as the lock is read: after the tick's first read of it)
        if world.t >= 1057.0 and not came:
            came.append(world.t)
            world.alarm_at = world.t
            world.alarm = {"reason": "lie_detector", "at": EPOCH + world.t, "form": "mini-game notice",
                           "seen_first": "mini-game notice", "retreat_s": 9.0,
                           "forms": ["mini-game notice", "mini-game"]}
        return locked()
    sup.ports.desktop.locked = lock_read
    world.at(1070.0, lambda: setattr(world, "alarm", None))
    _run(sup, world, 1200.0)
    assert came == [1057.0] and world.fronted == [pytest.approx(1072.0, abs=TICK_S)] and world.sent == []
    assert sup.said.count(IDLE_HELD.format("the Lie Detector's alarm is up")) == 1
    assert sup.said.count(f"agent: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}: try 1 of "
                          f"{IDLE_LOOKS}") == 1
    halted = _spans(states, "halted (lie detector)", 1200.0)
    assert halted[-1][1] == pytest.approx(1074.0, abs=TICK_S + 0.01) and _seq(states)[-1] == "idle"


@pytest.mark.parametrize("case", ["sent behind each time", "Windows never brings it"])
def test_the_agents_own_look_at_a_pass_dialog_after_a_lie_detector_is_bounded_then_left_to_the_person(monkeypatch,
                                                                                                       states, case):
    """The owner's answer 1 of 2026-11-25, bounded so it never keeps pulling the game over someone's work: the Lie
    Detector answered with nothing waiting on it (as test_after_a_lie_detector_the_agent_brings_the_game_forward_itself_
    to_look_at_its_pass_dialog), its pass dialog left up (no watcher here: its OK the person's), the game sent behind at
    1047. A try again only with the game behind or minimized, FRONT_QUIET_S after the last at the soonest (IDLE_AGAIN)
    and once nobody has used the keyboard or mouse for FRONT_QUIET_S, IDLE_LOOKS tries at most:
    - "sent behind each time": the person sends the game behind again a second after each time the agent brings it to
      the front (their Alt+Tab): brought there at 1057, 1068 and 1079, and sent behind again after the last (1080), no
      more: said and paged once as they run out (IDLE_RAN_OUT, DIALOG_PAGE_SPENT; none at the dialog's bound after
      it), `ctl status` saying so from then (IDLE_SPENT), and the wait the person's: nothing brought forward for the
      rest of it, the game behind with nobody at the keyboard or mouse; they bring it to the front themselves (1300),
      the dialog seen up, and close it (1305): seen gone (1307), IDLE;
    - "Windows never brings it" (its foreground lock): each try counted all the same, 10 s apart (1057, 1067, 1077),
      then the same, spent at the next tick (1077.25)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _sent_behind(world, sup, 1047.0, None)
    behind = case == "sent behind each time"
    if behind:
        def again(front):  # (a second after each bring-forward of the agent's, the person's Alt+Tab)
            world.at(world.t + 1.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", world.t),
                                             sup.foreground(False)))
        world.told.append(again)
    else:
        world.brings = False

    def back():  # (the person brings the game to the front themselves)
        world.front, world.input_at = True, world.t
        sup.foreground(True)
    world.at(1300.0, back)
    _ok_clicked(world, 1305.0, agent=False)
    whys = []
    world.at(1200.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1400.0)
    tries = [1057.0, 1068.0, 1079.0] if behind else [1057.0, 1067.0, 1077.0]
    spent = 1080.0 if behind else 1077.25
    assert world.fronted == ([pytest.approx(at, abs=TICK_S) for at in tries] if behind else [])
    for n in range(1, len(tries) + 1):
        line = (f"agent: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}: try {n} of {IDLE_LOOKS}"
                if behind else IDLE_HELD.format("Windows didn't bring it there") + f": try {n} of {IDLE_LOOKS}")
        assert sup.said.count(line) == 1, (case, n)
    assert f"agent: the game not brought to the front to look at the Lie Detector's pass dialog any more: " \
           f"{IDLE_RAN_OUT} (paged)" in sup.said
    assert IDLE_HELD.format(IDLE_AGAIN) in sup.said
    assert world.pages == [(pytest.approx(spent, abs=TICK_S), DIALOG_TITLE, DIALOG_PAGE_SPENT, False, "guard")]
    assert whys == [f"{DIALOG_UNKNOWN}; {IDLE_SPENT}"] and world.sent == []
    halted = _spans(states, "halted (lie detector)", 1400.0)
    assert halted[-1][1] == pytest.approx(1307.0, abs=TICK_S + 0.01) and _seq(states)[-1] == "idle"


@pytest.mark.parametrize("case", ["no bring-forward", "the keyboard's and mouse's use not told, then told",
                                  "the desktop locked, then unlocked"])
def test_where_the_agents_own_look_at_a_pass_dialog_cant_come_its_words_say_so_and_why(monkeypatch, states, case):
    """The review of 370c3621: after a Lie Detector with nothing waiting on it (as test_after_a_lie_detector_the_agent_
    brings_the_game_forward_itself_to_look_at_its_pass_dialog: the dialog closed by the person at 1046, the game sent
    behind at 1047), `ctl status` and the dialog's page promised the agent's own look (IDLE_LOOK, DIALOG_PAGE_IDLE)
    where its gate refused it for as long as the reason lasted, no try counted, so no other words ever came: the agent
    halted for as long as the game stayed behind, under words saying it's handled (test_the_agents_own_look_at_a_pass_
    dialog_after_a_lie_detector_goes_only_through_its_gate has a takeover's front held, and test_after_a_lie_detector_
    the_pass_dialog_not_known_holds_her_moves_but_a_closed_game_has_none no word of the foreground's changes). Where it
    can't come (`_idle_never`) they say it doesn't, why, and what's the person's (`idle_yours`, `dialog_page_yours`),
    re-worded once that changes:
    - "no bring-forward" (the window port can't bring the game forward): nothing brought forward all through, paged
      so at 1140, HALTED on it at the end;
    - "the keyboard's and mouse's use not told, then told" (the desktop's input age not told from 1047 till 1200, so
      the quiet rule can't be met): said so till then (the page at 1140 too), re-worded at 1200 (IDLE_LOOK) as it's
      told, the look then (nobody's input since 1047), the dialog seen gone 2 s on, IDLE;
    - "the desktop locked, then unlocked" (from 1047.5 till 1200: none tried there, and only the person unlocking it
      lifts that): the same, why the lock (LOCKED), paged so to the phone at 1140, the look once it's unlocked. The
      review of bfba7362 found IDLE_LOOK in `ctl status` and DIALOG_PAGE_IDLE paged all through the lock, nothing
      brought forward, the lock paged nowhere in that halt."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _ok_clicked(world, 1046.0, agent=False)
    _sent_behind(world, sup, 1047.0, None)
    told = case != "no bring-forward"
    if case == "the desktop locked, then unlocked":
        why = LOCKED
        world.at(1047.5, lambda: setattr(world, "locked", True))
        world.at(1200.0, lambda: setattr(world, "locked", False))
    elif told:
        why = "whether the keyboard or mouse is in use can't be told"
        sup.ports.desktop.input_age = lambda: None if 1047.0 <= world.t < 1200.0 else world.t - world.input_at
    else:
        why = "the window port can't bring it forward"
        del sup.ports.window.bring_forward
    whys = []
    world.at(1100.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1300.0)
    assert whys == [f"{DIALOG_UNKNOWN}; {idle_yours(why)}"] and IDLE_NEVER in whys[0], case
    assert world.pages == [(1140.0, DIALOG_TITLE, dialog_page_yours(why), False, "guard")] and world.sent == []
    if not told:
        assert world.fronted == [] and IDLE_LOOK not in " ".join(sup.said)
        assert sup.said.count(IDLE_HELD.format(why)) == 1 and _seq(states)[-1] == "halted (lie detector)"
        return
    assert world.fronted == [pytest.approx(1200.0, abs=TICK_S)]
    assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_LOOK}") == 1  # (at 1200)
    assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {idle_yours(why)}") == 1  # (at 1052)
    assert _spans(states, "halted (lie detector)", 1300.0)[-1][1] == pytest.approx(1202.0, abs=TICK_S + 0.01)
    assert _seq(states)[-1] == "idle"


def test_the_agents_own_looks_spent_words_hold_whatever_the_games_view_since(monkeypatch, states):
    """The review of 370c3621: the agent's own looks at a Lie Detector's pass dialog spent (Windows never bringing the
    game: tries at 1057, 1067 and 1077, as test_the_agents_own_look_at_a_pass_dialog_after_a_lie_detector_is_bounded_
    then_left_to_the_person), said and paged at 1077.25 that it's behind or minimized now (IDLE_RAN_OUT, true then),
    and the person brings the game to the front at 1300 at a size its dialog isn't looked at (full screen, say: its
    look not known even in view). `ctl status` went on saying "... and it's behind or minimized now: ..." with the
    game in front, `_cleared` re-wording HALTED's why only when the dialog's words change; what it adds from the tries'
    end (IDLE_SPENT) holds whatever the game's view, and so does a hard stop's `ctl resume` there (1360)."""
    assert IDLE_SPENT == ("the agent has brought the game to the front to look, or tried to, 3 times, and tries no more "
                          "for this Lie Detector: with the game behind or minimized, bring it to the front yourself")
    assert IDLE_RAN_OUT == ("the agent has brought the game to the front to look, or tried to, 3 times, and it's behind "
                            "or minimized now: it tries no more, so bring it to the front yourself")
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _sent_behind(world, sup, 1047.0, None)
    world.brings = False

    def back():  # (the person brings it to the front, at another size: its look not known even so)
        world.dialog, world.dialog_since = None, world.t
        world.front, world.input_at = True, world.t
        sup.foreground(True)
    world.at(1300.0, back)
    whys = []
    world.at(1350.0, lambda: whys.append((world.front, sup.snapshot().why)))
    t = _run(sup, world, 1400.0, [(1355.0, Stop(now=True)), (1360.0, Resume())])
    assert whys == [(True, f"{DIALOG_UNKNOWN}; {IDLE_SPENT}")] and "now" not in IDLE_SPENT
    assert t[1].reply == Reply(True, f"resumed: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_SPENT}")
    assert world.pages == [(pytest.approx(1077.25, abs=TICK_S), DIALOG_TITLE, DIALOG_PAGE_SPENT, False, "guard")]
    assert f"agent: the game not brought to the front to look at the Lie Detector's pass dialog any more: " \
           f"{IDLE_RAN_OUT} (paged)" in sup.said and world.fronted == [] and world.sent == []


@pytest.mark.parametrize("case", ["its look", "its tries spent too"])
def test_each_lie_detector_has_its_own_tries_of_the_agents_own_look_at_its_pass_dialog(monkeypatch, states, case):
    """The review of a4df5fc1: the bound on the agent's own looks at a Lie Detector's pass dialog (IDLE_LOOKS tries,
    then paged and left to the person) is each clear's own, which no test held. A first Lie Detector 1010 to 1050, its
    dialog left up and the game sent behind at 1047, Windows never bringing it: its 3 tries counted (1057, 1067, 1077),
    their end paged (1077.25); the person brings the game back (1300) and closes the dialog (1305): IDLE at 1307. A
    second, 1400 to 1440, answered at the game, its dialog closed by the person (1436) and the game sent behind (1437):
    its own wait afresh, `ctl status` at its settle's end saying what its own look does (IDLE_LOOK; never the first's
    IDLE_SPENT, not even at the tick it begins), and its own tries:
    - "its look": Windows brings the game this time: its look 10 s after the last input (1447), the dialog seen gone 2 s
      on (1449), IDLE; IDLE_SPENT said once in all, the first's;
    - "its tries spent too": Windows never brings it: 3 tries of its own (1447, 1457, 1467), IDLE_SPENT said again from
      its own last, their end paged as its own (1467.25), HALTED on it at the end.
    Carried over from the first (its tries, their end paged), the second had no look at all and `ctl status` said
    IDLE_SPENT at its clear: the agent halted for as long as the game stayed behind, run I's audit's finding again."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _sent_behind(world, sup, 1047.0, None)
    world.brings = False

    def back():  # (the person brings the game to the front themselves)
        world.front, world.input_at = True, world.t
        sup.foreground(True)
    world.at(1300.0, back)
    _ok_clicked(world, 1305.0, agent=False)
    looks = case == "its look"
    if looks:
        world.at(1390.0, lambda: setattr(world, "brings", True))
    world.lie_detector(1400.0, 1440.0)
    _typed(world, 1417.0, 1433.0)
    world.pass_dialog(1435.0, True)
    _ok_clicked(world, 1436.0, agent=False)
    _sent_behind(world, sup, 1437.0, None)
    whys = []
    world.at(1444.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1600.0)
    assert whys == [f"{DIALOG_UNKNOWN}; {IDLE_LOOK}"], case
    spent_page = (DIALOG_TITLE, DIALOG_PAGE_SPENT, False, "guard")
    tried = IDLE_HELD.format("Windows didn't bring it there") + ": try {} of " + str(IDLE_LOOKS)
    if looks:
        assert world.fronted == [pytest.approx(1447.0, abs=TICK_S)]
        assert sup.said.count(f"agent: nobody has used the keyboard or mouse for 10 s: {LOOK_FRONT}: try 1 of "
                              f"{IDLE_LOOKS}") == 1
        assert [sup.said.count(tried.format(n)) for n in (1, 2, 3)] == [1, 1, 1]
        assert world.pages == [(pytest.approx(1077.25, abs=TICK_S), *spent_page)]
        assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_SPENT}") == 1
        halted = _spans(states, "halted (lie detector)", 1600.0)
        assert halted[-1][1] == pytest.approx(1449.0, abs=TICK_S + 0.01) and _seq(states)[-1] == "idle"
    else:
        assert world.fronted == [] and [sup.said.count(tried.format(n)) for n in (1, 2, 3)] == [2, 2, 2]
        assert world.pages == [(pytest.approx(at, abs=TICK_S), *spent_page) for at in (1077.25, 1467.25)]
        assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_SPENT}") == 2
        assert _seq(states)[-1] == "halted (lie detector)" and sup.snapshot().why == f"{DIALOG_UNKNOWN}; {IDLE_SPENT}"
    assert world.sent == []


def test_the_agents_own_looks_all_made_say_so_at_once_whatever_the_games_view(monkeypatch, states):
    """The review of a4df5fc1: the agent's own looks at a Lie Detector's pass dialog all made, `ctl status` and the page
    at PASS_DIALOG_S went on promising the look (IDLE_LOOK, DIALOG_PAGE_IDLE) as long as the game stayed in front with
    its dialog's look not known (at a size it isn't looked at, or its look failing), their end said only once the game
    went behind again, the person maybe sending it there on that promise. Here the person sends the game behind a
    second after each of the first two (1057, 1068), and the third (1079) leaves it in front, its look not known even
    so: from that last try on `ctl status` says it tries no more (IDLE_SPENT, said once), the page at 1140 says so in
    terms true whatever the game's view (DIALOG_PAGE_TRIED, the clear's: no page more), and the game sent behind at 1200
    has nothing brought forward and nothing more paged."""
    assert DIALOG_PAGE_TRIED == (
        "whether the pass's dialog is still up isn't known (the game not seen in front at its own 1366x768: behind, "
        "minimized or another size): the agent has brought the game to the front to look, or tried to, 3 times, and "
        "tries no more for this Lie Detector: bring it to the front yourself if it's behind or minimized, close the "
        "dialog at the game if it's up, and leave the game in front with its client at 1366x768; nothing moves her "
        "till it's seen gone")
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _sent_behind(world, sup, 1047.0, None)
    world.at(1048.0, lambda: setattr(world, "dialog", None))  # (not known even in view: another size, say)

    def again(front):  # (the person sends it behind a second after each of the first two looks)
        if len(world.fronted) < IDLE_LOOKS:
            world.at(world.t + 1.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", world.t),
                                             sup.foreground(False)))
    world.told.append(again)
    _sent_behind(world, sup, 1200.0, None)
    whys = []
    for at in (1079.1, 1100.0, 1250.0):
        world.at(at, lambda: whys.append((world.front, sup.snapshot().why)))
    _run(sup, world, 1300.0)
    spent = f"{DIALOG_UNKNOWN}; {IDLE_SPENT}"
    assert world.fronted == [pytest.approx(at, abs=TICK_S) for at in (1057.0, 1068.0, 1079.0)]
    assert whys == [(True, spent), (True, spent), (False, spent)]
    assert world.pages == [(1140.0, DIALOG_TITLE, DIALOG_PAGE_TRIED, False, "guard")] and world.sent == []
    assert sup.said.count(f"agent: halted (lie detector): {spent}") == 1 and IDLE_RAN_OUT not in " ".join(sup.said)
    assert _seq(states)[-1] == "halted (lie detector)"


def test_a_lab_stop_by_hand_holds_the_agents_bring_forward_till_its_gone(monkeypatch, states):
    """The review of 370c3621: a lab/STOP the agent didn't write (touched by hand at 1048, or `stop-player`'s or `ctl
    stop --now`'s with the agent not answering: agent.ctl.stop_here) becomes the controller's hard stop only as the key
    player ends (agent.children.Keeper), which may take tens of seconds after a Lie Detector (its recording's write),
    its PLAYER_INFO and mutex held all the while; the agent's gate had nothing of it (client.stopped() None), so the
    agent's own look at the pass dialog, due at 1057 (as test_after_a_lie_detector_the_agent_brings_the_game_forward_
    itself_to_look_at_its_pass_dialog), brought the game forward then, as a quit's or a hunt's resume's would have. Its
    gate refuses every bring-forward with lab/STOP there (STOP_THERE: said once), a plan's focus aside (the player
    refuses one asking it with lab/STOP there before it focuses), till it's gone (lifted at 1100: `ctl resume`, the
    player started again), the look then, the dialog seen gone 2 s on."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    _answered(world)
    _ok_clicked(world, 1046.0, agent=False)
    _sent_behind(world, sup, 1047.0, None)
    world.at(1048.0, lambda: paths.STOP.touch())
    world.at(1100.0, lambda: paths.STOP.unlink())
    seen = []
    world.at(1060.0, lambda: seen.append((client.stopped(), sup.front_refused(), sup.front_refused(plan=True))))
    _run(sup, world, 1200.0)
    assert seen == [(None, STOP_THERE, None)] and STOP_THERE == "lab/STOP is there: the key player stops"
    assert world.fronted == [pytest.approx(1100.0, abs=TICK_S)] and world.sent == []
    assert sup.said.count(IDLE_HELD.format(STOP_THERE)) == 1
    assert _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(1102.0, abs=TICK_S + 0.01)


def test_a_lab_stop_that_cant_be_looked_at_counts_as_there(monkeypatch, tmp_path):
    """The review of a4df5fc1: the agent's gate (Supervisor.front_refused, STOP_THERE) looked at lab/STOP with
    Path.exists, which says False for any error (os.path.exists), so a lab/STOP whose presence couldn't be told (an
    access or I/O error on lab/; here a name Windows refuses, WinError 123, and a stat refused) let every bring-forward
    of the agent's through, where it was to fail closed. It counts as there; only its absence (no such file, no such
    folder on its path, a file where one is) as not there; a plan's focus is the player's to refuse, as ever."""
    from gamelab.agent.supervisor import _stop_there
    world = World()
    sup = _told(monkeypatch, world, _agent(world))
    assert _stop_there() is False and sup.front_refused() is None  # (conftest's lab/STOP: not there)
    paths.STOP.touch()
    assert _stop_there() is True and sup.front_refused() == STOP_THERE
    paths.STOP.unlink()
    (tmp_path / "file").write_text("a file where lab/ would be", encoding="utf-8")
    for gone in (tmp_path / "gone" / "STOP", tmp_path / "file" / "STOP"):
        monkeypatch.setattr(paths, "STOP", gone)
        assert _stop_there() is False and sup.front_refused() is None, gone
    monkeypatch.setattr(paths, "STOP", tmp_path / "bad<name>" / "STOP")  # (its presence can't be told)
    with pytest.raises(OSError) as raised:
        paths.STOP.stat()
    assert not isinstance(raised.value, FileNotFoundError) and paths.STOP.exists() is False
    assert _stop_there() is True and sup.front_refused() == STOP_THERE and sup.front_refused(plan=True) is None

    class Refused:  # (a stat refused: access denied on lab/, say; os.path.exists says False for it)
        def stat(self):
            raise PermissionError(13, "Access is denied", "lab/STOP")

        def exists(self):
            return False
    monkeypatch.setattr(paths, "STOP", Refused())
    assert _stop_there() is True and sup.front_refused() == STOP_THERE


def test_a_hard_stops_ctl_resume_in_a_lie_detectors_pass_dialog_wait_goes_back_to_it(monkeypatch, states):
    """The review of S1Z-ld-dialog: the Lie Detector 1010 to 1050 (the game behind, no retreat), its pass dialog not
    known (the game behind) after its clear's settle, the agent HALTED on it (DIALOG_UNKNOWN); a hard stop (1058) and
    `ctl resume` (1060) had the agent IDLE, the cycle forgotten, a `ctl hunt` (1062) taken and its plans sent once
    the game was back with the dialog up. `ctl resume` goes back to the cycle (HALTED on the Lie Detector, its words
    the dialog's), a hunt asked then is refused with them, and the cycle's over once its dialog is seen gone: the game
    clicked to the front (1070) with it up, the watcher's OK click (1105), seen gone at 1107, IDLE then, and the park
    after a Lie Detector wanted then, the guard's, as it would have been with no hard stop (owner question 74: her
    retreat made none, the game behind; the review of S1Z-ld-dialog's fixes found it said nowhere)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    world.at(1070.0, lambda: setattr(world, "front", True))
    _ok_clicked(world, 1105.0)
    t = _run(sup, world, 1200.0, [(1058.0, Stop(now=True)), (1060.0, Resume()), (1062.0, Hunt(HuntPolicy(0, 1.0)))])
    unheard = idle_yours("Windows tells nothing of the foreground's changes")  # (no hook here: no look of its own)
    assert t[1].reply == Reply(True, f"resumed: halted (lie detector): {DIALOG_UNKNOWN}; {unheard}")
    assert t[2].reply == Reply(False, DIALOG_UNKNOWN) and sup.sessions == [] and went == [] and world.sent == []
    assert _seq(states)[-4:] == ["halted (lie detector)", "halted (stopped)", "halted (lie detector)", "idle"]
    assert _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(1107.0, abs=TICK_S + 0.01)
    assert sup.wanted_park == WantedPark("after the Lie Detector", False, sup.wanted_park.t, "lie detector")
    assert sup.wanted_park.t == pytest.approx(EPOCH + 1107.0, abs=TICK_S + 0.01)


def test_a_hard_stops_ctl_resume_in_a_takeovers_lie_detector_keeps_its_no_park_after_it(monkeypatch, states):
    """The cycle a hard stop's `ctl resume` goes back to is the one it left, why no park comes after it among it: a hunt
    taken over (the game sent behind the third time within a minute, 1030, clicked to the front again by the person at
    1040) with the Lie Detector's alarm up (1029.9 to 1045), its pass dialog up from 1044 till the person's OK click
    (1070); a hard stop in its dialog's wait (1050) and `ctl resume` (1052): HALTED on it again (DIALOG_UP), and at its
    end (1072) no park wanted, she's the person's (TAKEN_NO_PARK), not the guard's park after a Lie Detector."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, 1040.0)
    world.lie_detector(1029.9, 1045.0)
    world.pass_dialog(1044.0, True)
    _ok_clicked(world, 1070.0, agent=False)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1050.0, Stop(now=True)), (1052.0, Resume())])
    assert sup.sessions[0].over is Over.TAKEN_OVER and went == []
    assert t[2].reply == Reply(True, f"resumed: halted (lie detector): {DIALOG_UP}")
    assert f"agent: no park wanted after it ({TAKEN_NO_PARK})" in sup.said and sup.wanted_park is None
    assert _seq(states)[-4:] == ["halted (lie detector)", "halted (stopped)", "halted (lie detector)", "idle"]
    assert _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(1072.0, abs=TICK_S + 0.01)


def test_a_hard_stops_ctl_resume_in_a_hunts_pass_dialog_wait_goes_back_to_it_and_tends_nothing(monkeypatch, states):
    """The review of S1Z-ld-dialog's fixes: a hunt waiting to resume on its Lie Detector's pass dialog (the Lie Detector
    1031 to 1050, answered at the game, the person switching away at 1040: the dialog, up from 1045, not known since),
    a hard stop in that wait (1058) and `ctl resume` (1060). The hard stop halted before the session's cycle was handed
    over, so `ctl resume` went IDLE, her pet tended at once (its care holds only on the dialog seen up) and a `ctl hunt`
    (1062) taken, its looks bringing the game forward with the dialog up. The cycle is kept now: `ctl resume` goes back
    to it (HALTED on the Lie Detector, DIALOG_UNKNOWN), the hunt is refused with those words, nothing of her pet's is
    tended (no feature ticks halted), and once the game is back with the dialog up (1070) and the watcher's OK click
    closes it (1105) it's over (1107): IDLE, her pet tended from then (its key player up past the ports' input, its
    mutex held: her pet's hold on a dialog not known lasts while it isn't, Supervisor._player_read)."""
    from gamelab.agent import care
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    said, sessions, tended = [], [], []

    def hunter():  # (a fake hunter with what her pet's care takes: agent.care.PetFeature.adopt, share_pet)
        return SimpleNamespace(log=said.append, clock=world, memory=object(), drops=object(), ledger=object(),
                               ocr_warm=None, _pet_key_trusted=lambda: True, _pet_doubted=lambda *a: None,
                               actions=SimpleNamespace(keys={}, before_play=None),
                               senses=SimpleNamespace(eyes=None, waits=[], listeners=[], checks=[], glance_checks=[]))

    def session_for(policy):
        def stack(policy):
            h = hunter()
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(made := HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                                            again=lambda policy, before: stack(policy)))
        return made
    sup = Supervisor(world.ports(), log=said.append, build=lambda map_id: hunter(), session_for=session_for,
                     by_hand=lambda: True, map_id=MAP)
    pet = care.PetFeature(sup, "MapleStory", log=said.append)
    pet.care.tend = lambda **kw: tended.append((round(world.t, 2), world.dialog, sup.state))
    sup.features = (pet,)
    world.lie_detector(1031.0, 1050.0)
    world.at(1040.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", 1040.0)))
    world.pass_dialog(1045.0, True)
    world.at(1070.0, lambda: setattr(world, "front", True))
    _ok_clicked(world, 1105.0)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1058.0, Stop(now=True)), (1060.0, Resume()),
                                  (1062.0, Hunt(HuntPolicy(0, 1.0)))])
    assert sessions[0].over is Over.STOPPED and len(sessions) == 1
    unheard = idle_yours("Windows tells nothing of the foreground's changes")  # (no hook here: no look of its own)
    assert t[2].reply == Reply(True, f"resumed: halted (lie detector): {DIALOG_UNKNOWN}; {unheard}")
    assert t[3].reply == Reply(False, DIALOG_UNKNOWN)
    assert _seq(states)[-4:] == ["halted (lie detector)", "halted (stopped)", "halted (lie detector)", "idle"]
    assert _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(1107.0, abs=TICK_S + 0.01)
    assert not [x for x in tended if 1001.0 <= x[0] < 1107.0]  # (tended idle before the hunt, and from 1107)
    assert [x[0] for x in tended if x[0] >= 1107.0][:1] == [pytest.approx(1107.0, abs=TICK_S + 0.01)]


def test_a_ctl_stop_in_a_hunts_pass_dialog_wait_says_the_dialog_holds_her_till_its_closed(monkeypatch, states):
    """The review of S1Z-ld-dialog's fixes: `ctl stop` while a hunt waits to resume on its Lie Detector's pass dialog
    (the Lie Detector 1031 to 1050, the dialog up from 1045 till the watcher's OK click at 1105; stopped at 1070) was
    told "...; the Lie Detector's alarm has cleared: nothing moves her until the agent goes on, shortly" (ALARM_CLEARED)
    while the agent stayed HALTED on the dialog till it was seen gone (1107). Its reply now says the dialog's words
    (DIALOG_UP), and so does the agent's HALTED on the cycle it takes over (`_take_cycle`)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1031.0, 1050.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1105.0)
    whys = []
    world.at(1080.0, lambda: whys.append(sup.snapshot().why))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1070.0, Stop())])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0
    assert t[1].reply == Reply(True, f"the hunt is over (stopped while it waited on the Lie Detector); {DIALOG_UP}")
    assert whys == [DIALOG_UP] and not [s for s in world.sent if 1034.0 < s[0] < 1107.0]
    assert _spans(states, "halted (lie detector)", 1200.0)[-1][1] == pytest.approx(1107.0, abs=TICK_S + 0.01)


def test_a_quit_at_its_dialogs_bound_waits_out_a_lie_detector_come_in_the_window_fixs_try(monkeypatch, states):
    """The review of 126edf74 (a path untested): `ctl stop --quit` (1040) waiting out a Lie Detector (1010 to 1050,
    someone at the game: no retreat), its pass dialog not known with the game in front (another client size: the
    window fix ticks in that wait, `_quit_fix`), till its bound (1140). A new Lie Detector's alarm come up in the
    window fix's try at that bound's tick (after that tick's first read of it): the quit isn't answered with it up (it
    had been, "not parked" with the dialog's words, the alarm left up as the agent ended), but at the next tick HALTED
    on it, waited out, and at its clear (1160) its own dialog's wait (seen not up from 1165: gone at 1167), then the
    quit's wait again and her park (the park after the Lie Detector, nobody's input since: at once), ok."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    at = _answered_at(sup, world)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, None)  # (not known at the game's size: the game in front at another one)
    came = []

    def fix(where):  # (the window fix's try in the dialog's wait, its gate shut all along: the new alarm come in it)
        if world.t >= 1140.0 and not came:
            came.append((world.t, where))
            world.alarm_at = world.t
            world.alarm = {"reason": "lie_detector", "at": EPOCH + world.t, "form": "mini-game notice",
                           "seen_first": "mini-game notice", "retreat_s": 9.0, "forms": ["mini-game notice"]}
            world.at(1160.0, lambda: setattr(world, "alarm", None))
            world.pass_dialog(1165.0, False)  # (its look known again, the dialog not up: the client set right)
    sup._quit_fix = fix
    t = _run(sup, world, 1300.0, [(1040.0, Stop(quit=True))])
    assert came == [(1140.0, "the Lie Detector's pass dialog's wait")]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] - 2.0 == pytest.approx(1167.0, abs=0.3)
    assert t[0].reply == Reply(True, WENT.said()) and at == [went[0][0]] and world.sent[0][0] >= 1167.0
    assert "halted (lie detector)" in _seq(states) and _spans(states, "halted (lie detector)", 1300.0)[-1][1] > 1160.0


@pytest.mark.parametrize("where", ["idle", "a quit", "a hunt's resume"])
def test_a_window_fix_tick_that_fails_in_a_pass_dialogs_wait_is_said_in_that_waits_words(monkeypatch, states, where):
    """The review of 126edf74: the window fix's tick in a Lie Detector's pass dialog's wait (its look not known with the
    game in front at another size: `_quit_fix`), failing, was said as one in "`ctl stop --quit`'s wait" with no quit
    taken. Now in the wait's own words, said once a kind, stopping nothing: the dialog's wait, a quit waiting on it
    (1040) or not, or a hunt's resume's wait on it (RESUME_DIALOG_WAIT: the review of 27904200 found those words
    untested); her idle build failed in a quit's wait (WAITING), that quit's."""
    class Broken:
        def tick(self, now):  # (between hunts: nothing)
            pass

        def quit_tick(self, now):
            raise RuntimeError("its viewer failed")
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True, features=[Broken()])
    resume = where == "a hunt's resume"
    world.lie_detector(1031.0 if resume else 1010.0, 1050.0)
    world.pass_dialog(1045.0, None)  # (not known at the game's size: the game in front at another one)
    world.pass_dialog(1100.0, False)
    posts = {"idle": [], "a quit": [(1040.0, Stop(quit=True))],
             "a hunt's resume": [(1001.0, Hunt(HuntPolicy(0, 10.0)))]}
    _run(sup, world, 1200.0, posts[where])
    failed = [line for line in sup.said if "a feature's tick" in line]
    wait = ("the hunt's resume's wait on the Lie Detector's pass dialog" if resume else
            "the Lie Detector's pass dialog's wait")
    assert failed == [f"agent: a feature's tick in {wait} failed (RuntimeError: its viewer failed)"], failed
    if resume:  # (its resume once the dialog is seen gone: nothing stopped by the failure)
        assert sup.sessions[0].resumes == 1 and _spans(states, "hunting", 1200.0)[1][0] == pytest.approx(
            1102.0, abs=TICK_S + 0.01)
        return
    # (her idle build failed, WAITING in a quit's wait: the quit's words)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, features=[Broken()])
    sup.build = lambda map_id: (_ for _ in ()).throw(RuntimeError("not calibrated at 3840x2160 yet"))
    _run(sup, world, 1050.0, [(1002.0, Stop(quit=True))])
    failed = [line for line in sup.said if "a feature's tick" in line]
    assert failed == ["agent: a feature's tick in `ctl stop --quit`'s wait failed (RuntimeError: its viewer failed)"]


@pytest.mark.parametrize("case", ["in the clear's own tick", "cleared as the wait ends", "cleared as its stop is told",
                                  "cleared as the wait ends, no dialog", "a hard stop, cleared as the wait ends"])
def test_a_hunt_stopped_as_its_lie_detectors_alarm_clears_still_waits_on_its_pass_dialog(monkeypatch, states, case):
    """The minor of run I's hand-off: a `ctl hunt`'s segment the Lie Detector ends (1031), its pass dialog up from 1045
    till the watcher's OK click at 1105, and a plain `ctl stop` that ends the hunt in its wait on it as its alarm
    clears: posted in the clear's own tick (1050: the wait's read has it gone, its stop seen there), or its alarm
    cleared in the instant between the wait's last read, up, and the agent's settle after the session (a race of
    microseconds live: here the stop at 1049.9, the clear as the session ends, or as the stop's reply is made at
    that end, `_ended`: the review of cf1c4bfc found the alarm read again at the session's end, the cycle dropped up
    there, then read gone at the settle, IDLE). Its cycle was handed to the agent only where the wait had seen the
    clear before that read, so it went IDLE at once, its pass dialog's wait skipped. Now it's the agent's either way,
    as cleared then (`_halted`'s `_handed`, the alarm read once at the settle, `_settle`): HALTED on it, its settle,
    then the dialog's wait, IDLE only once the dialog is seen gone (1107), nothing sent before; the stop's reply says
    the dialog holds her. The review of 27904200 found two of its paths untested:
    - "cleared as the wait ends, no dialog": cleared then, so its settle runs from that instant (`_own_cycle`): IDLE at
      1052, RESUME_SETTLE_S on, not at once;
    - "a hard stop, cleared as the wait ends" (`ctl stop --now` at 1049.9): the cycle kept through the hard stop as
      cleared then, wherever the hard stop's own read of the alarm has it gone (`_session_over`), so `ctl resume`
      (1060) goes back to it, HALTED on its pass dialog till it's seen gone (1107), not IDLE at once."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    dialog = not case.endswith("no dialog")
    if dialog:
        world.pass_dialog(1045.0, True)
        _ok_clicked(world, 1105.0)
    if case == "in the clear's own tick":
        world.lie_detector(1031.0, 1050.0)
        stop_at = 1050.0
    else:
        world.lie_detector(1031.0, None)
        name = "_ended" if case == "cleared as its stop is told" else "_session_over"
        stop_at, real = 1049.9, getattr(Supervisor, name)

        def cleared(self, *a, **k):  # (the alarm cleared after the wait's last read, before the agent's settle)
            world.alarm = None
            return real(self, *a, **k)
        monkeypatch.setattr(Supervisor, name, cleared)
    hard = case.startswith("a hard stop")
    stops = [(stop_at, Stop(now=True, by="ctl stop --now")), (1060.0, Resume())] if hard else [(stop_at, Stop())]
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), *stops])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0
    halted = _spans(states, "halted (lie detector)", 1200.0)
    over = 1107.0 if dialog else 1052.0  # (the dialog seen gone; with none, its clear's settle's end)
    assert _seq(states)[-1] == "idle" and not [s for s in world.sent if 1034.0 < s[0] < over], (case, states)
    assert halted[-1][1] == pytest.approx(over, abs=TICK_S + 0.01), (case, states)
    if hard:
        stopped = _spans(states, "halted (stopped)", 1200.0)
        assert stopped == [(pytest.approx(1050.0, abs=TICK_S + 0.01), pytest.approx(1060.0, abs=TICK_S + 0.01))]
        assert halted[-1][0] == pytest.approx(1060.0, abs=TICK_S + 0.01), states
        return
    assert halted[-1][0] == pytest.approx(1033.0, abs=0.3), (case, states)
    assert t[1].reply == Reply(True, "the hunt is over (stopped while it waited on the Lie Detector); "
                                     f"{DIALOG_UP if dialog else ALARM_CLEARED}"), t[1].reply


@pytest.mark.parametrize("case", ["not known, the person back at the console", "left up, closed after the quit",
                                  "a restart, not known"])
def test_a_quit_taken_past_the_pass_dialogs_bound_has_its_own_wait_to_have_it_seen_gone(monkeypatch, states, case):
    """The review of S1Z-ld-dialog's fixes: a `ctl stop --quit` (or `run --restart`) taken as the agent waits HALTED on
    a Lie Detector's pass dialog more than PASS_DIALOG_S (90 s) after its clear was answered at the next tick, not
    parked: its bound was the clear's, so nothing was brought forward to look and a dialog closed after it came too
    late. The Lie Detector 1012 to 1050, answered at the game (someone playing her: no retreat), its pass dialog up from
    1045; the agent HALTED on it after the clear's settle, paged once at 1140 (the watcher's last look over). A quit's
    bound is now the later of the clear's and QUIT_WAIT_S from its taking (`_dialog_bound`):
    - "not known, the person back at the console": the person's OK click at 1060, then Alt+Tab to the console (1061,
      within the dialog's settle: not seen gone, not known since), typing there all along (so the agent's own look,
      `_idle_front`, waits for its quiet rule; paged at 1140 as its own wait's, DIALOG_PAGE_IDLE), the quit typed there
      at 1150: the agent brings the game to the front itself to look at once (1150: the owner's answer 3 of
      2026-11-25), the dialog is seen gone at 1152, and she parks once nobody has used the keyboard or mouse for 10 s
      (1160: its option B, nobody since 1150), ok;
    - "left up, closed after the quit": the dialog up all along, the game in front (DIALOG_LEFT), the quit asked at
      1150 (from a phone, say: no input), the person's OK click at 1155: seen gone at 1157, she parks 10 s after that
      click (1165), ok;
    - "a restart, not known": `run --restart` typed in the console at 1150, as the first: its look once nobody has
      used the keyboard or mouse for 10 s (1160), and it ends once the dialog is seen gone (1162), the park after the
      Lie Detector passed to the new agent."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, by_hand=lambda: True))
    at = _answered_at(sup, world)
    world.lie_detector(1012.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    known = case == "left up, closed after the quit"
    if known:
        _ok_clicked(world, 1155.0, agent=False)
    else:
        _ok_clicked(world, 1060.0, agent=False)
        world.at(1061.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", 1061.0),
                                  sup.foreground(False)))  # (Alt+Tab to the console)
        _typed(world, 1063.0, 1149.0)  # (typing there all along: the agent's own look waits for 10 s of quiet)
        _typed(world, 1150.0)  # (the quit, or the restart, typed there)
    restart = case == "a restart, not known"
    t = _run(sup, world, 1300.0, [(1150.0, RESTART if restart else
                                   Stop(quit=True))])
    page = (1140.0, DIALOG_TITLE, DIALOG_PAGE if known else DIALOG_PAGE_IDLE, False, "guard")
    over = 1157.0 if known else 1162.0 if restart else 1152.0  # (the dialog seen gone)
    assert world.pages == [page] and not [s for s in world.sent if s[0] < over]  # (none of the quit's: answered ok)
    assert world.fronted == ([] if known else [pytest.approx(1160.0 if restart else 1150.0, abs=TICK_S)])
    if restart:
        new = ("the new agent wants her parked, on this game and map: its guard's once the game is in front and "
               "nobody plays her")
        assert t[0].reply == Reply(False, f"not parked: the Lie Detector is over: {RESTARTS}; she's where she was, "
                                          f"and {new}") and at == [pytest.approx(over, abs=TICK_S + 0.01)]
        assert went == [] and marker.read()["wanted"]["why"] == "after the Lie Detector"
        return
    parked = 1165.0 if known else 1160.0
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=TICK_S + 0.01) and at == [went[0][0]] and LIE_OVER in sup.said


@pytest.mark.parametrize("case", ["typed in its wait", "the desktop locked"])
def test_a_hunts_resume_brings_the_game_forward_to_look_by_the_quiet_rule_all_through_and_not_locked(monkeypatch,
                                                                                                    states, case):
    """The review of S1Z-ld-dialog's fixes, on a hunt's resume after a Lie Detector (1031 to 1050, its pass dialog up
    from 1045, closed by the person at 1060, who switched to another window at 1061: not known since), whose wait has
    the agent bring the game to the front itself to look at the dialog (`_resume_front`), here under Windows'
    foreground lock (its window port's bring_forward as the live one does it then: the gate asked at once, and again
    at every look of come_to_front's wait, its switch half way, 1.5 s, while the gate lets it):
    - "typed in its wait": the person types 0.5 s into its first wait (1071.5). The gate held it to no rule in the
      session's wait, so the game was switched in front of them at 1072.5. Now it refuses from then (IN_USE), nothing
      is switched, and the game is brought forward once nobody has typed for 10 s again (1081.5: in front at 1083), the
      hunt resuming once a look since has the dialog gone (1085);
    - "the desktop locked" (1061 to 1100, its unlock typed at 1100): each try waited out its wait for nothing (none
      comes on the secure desktop), the session's looks at the alarm and at a stop held up as long. Now none is tried
      while it's locked (said once), and the game is brought forward once it's unlocked and nobody has typed for 10 s
      (1110: in front at 1111.5), the hunt resuming at 1113.5."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    _ok_clicked(world, 1060.0, agent=False)
    world.at(1061.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", 1061.0),
                              sup.foreground(False)))  # (Alt+Tab to another window, or Win+L)
    locked = case == "the desktop locked"
    if locked:
        world.at(1061.0, lambda: setattr(world, "locked", True))
        world.at(1100.0, lambda: (setattr(world, "locked", False), setattr(world, "input_at", 1100.0)))
    tries, gate, real = [], [], sup.ports.window.bring_forward

    def bring() -> bool:  # (ports' _GameWindow.bring_forward under Windows' foreground lock: window.come_to_front)
        tries.append(round(world.t, 2))
        if sup.front_refused() is not None:  # (window.bring_to_front asks the gate first)
            return False
        start = world.t
        while world.t - start < 3.0 - 1e-9:  # (ports.FRONT_WAIT_S)
            if not locked and len(tries) == 1 and world.t - start >= 0.5 - 1e-9 and world.input_at < start:
                world.input_at = world.t  # (the person types in their window, in its first wait)
            if (why := sup.front_refused()) is not None:  # (asked at every look of its wait)
                gate.append((round(world.t, 2), why))
                return False
            if world.t - start >= 1.5 - 1e-9 and not world.locked:  # (its SwitchToThisWindow, half way)
                return real()
            world.sleep(0.1)
        return False
    sup.ports.window.bring_forward = bring
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    resumed = _spans(states, "hunting", 1300.0)[1][0]
    if locked:
        assert [x for x in tries if x < 1100.0] == [] and gate == []
        assert world.fronted == [pytest.approx(1111.5, abs=TICK_S + 0.01)]
        assert sup.said.count("session: the game not brought to the front to look at the Lie Detector's pass dialog "
                              f"({LOCKED})") == 1
    else:
        assert gate and gate[0][0] == pytest.approx(1071.5, abs=TICK_S) and gate[0][1].startswith(IN_USE)
        assert world.fronted == [pytest.approx(1083.0, abs=TICK_S + 0.01)]
    assert session.resumes == 1 and resumed == pytest.approx(world.fronted[0] + DIALOG_GONE_S, abs=TICK_S + 0.01)


def test_a_hunts_look_is_checked_for_the_pass_dialog_on_its_own_frame_first(monkeypatch):
    """The review of S1Z-ld-dialog's fixes: the agent's check on a hunt's looks (`_dialog_check`) went by its own
    perception client's newest state alone for a look, whose Scene carried no pass dialog. The first fit state after
    her own bring-forward has it (the service looks at once on that frame) while the agent's client, fed on another of
    the service's threads, may still hold the look before (not known): the look's plan went into the dialog. A look's
    Scene now carries its own frame's (localization.worldstate.to_scene: Scene.pass_dialog), checked first."""
    from gamelab.agent.session import PassDialogUp
    from gamelab.localization.worldstate import WorldState, to_scene
    world = World()
    sup = _agent(world)
    world.front = False  # (the agent's own client: not known, as one a frame behind the hunter's)
    sup.state, sup.session = State.HUNTING, object()
    up = to_scene(WorldState(1, 1.0, True, pass_dialog=True), None, (100, 100), mobs=False)
    assert up.pass_dialog is True
    with pytest.raises(PassDialogUp):
        sup._dialog_check(up)
    for seen in (False, None):  # (not seen, not known: the agent's own client's word goes, not known holding nothing)
        sup._dialog_check(to_scene(WorldState(2, 2.0, True, pass_dialog=seen), None, (100, 100), mobs=False))


def test_the_pass_dialog_seen_up_at_any_time_holds_every_move_of_hers_the_agent_waiting_on_it(monkeypatch, states):
    """The owner's fact holds for every move of hers: idle with the pass dialog seen up (1010 to 1030, no Lie Detector
    of this agent's: one left up as it started, say) the agent WAITS on it (DIALOG_LEFT) till it's seen gone
    (DIALOG_GONE_S of looks not seeing it: 1032), her idle hunter kept, nothing sent: `ctl stop` and `ctl park` leave a
    park wanted once it's closed, `ctl hunt` waits for its close (then starts); a hunt's start meeting it come up since
    the tick's look refused; its perception client let go of at the loop's end. `ctl stop --quit` with it up all along
    from 1010: not parked at its wait's end (1050, from 1020), its words the dialog's. Not known (another size, say)
    holds nothing then: she parks."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.pass_dialog(1010.0, True)
    world.pass_dialog(1030.0, False)
    t = _run(sup, world, 1100.0, [(1012.0, Stop()), (1013.0, Park()), (1014.0, Hunt(HuntPolicy(0, 1.0)))])
    wanted = "a park wanted, the guard's once it's closed"
    assert [ticket.reply for ticket in t] == [
        Reply(True, f"no hunt is running; {DIALOG_LEFT}: {wanted}"),
        Reply(False, f"{DIALOG_LEFT}: nothing sent; {wanted}"),
        Reply(True, f"the hunt starts once it's closed ({DIALOG_LEFT})", hunt=1)]
    assert _seq(states)[:5] == ["waiting", "idle", "waiting", "idle", "hunting"]
    waited = _spans(states, "waiting", 1100.0)[1]
    assert waited == (pytest.approx(1010.0, abs=TICK_S), pytest.approx(1032.0, abs=TICK_S))
    assert not [s for s in world.sent if 1010.0 <= s[0] < 1032.0] and sup.sessions[0].started >= 1032.0
    assert went == [] or went[0][0] > 1032.0
    assert world.dialog_closed == [1100.0]  # (its perception client let go of at the loop's end)
    # A hunt's start meeting the dialog come up since the tick's look (IDLE yet): refused, no session made.
    world.dialog = True
    ticket, made = Ticket(Hunt(HuntPolicy(0, 1.0))), len(sup.sessions)
    sup._start_hunt(ticket)
    assert ticket.reply == Reply(False, DIALOG_LEFT) and len(sup.sessions) == made
    # `ctl stop --quit` in it, the dialog up till its wait is over.
    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.pass_dialog(1010.0, True)
    t = _run(sup, world, 1100.0, [(1020.0, Stop(quit=True))])
    why = f"not parked: {DIALOG_LEFT}"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and went == [] and world.sent == []
    assert world.pages == [_quit_page(1050.0, why)]
    # Not known holds nothing at any time: `ctl park` parks her.
    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.pass_dialog(1010.0, None)
    t = _run(sup, world, 1100.0, [(1012.0, Park())])
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]


def test_the_watchers_late_ok_click_is_played_while_the_agent_waits_on_the_pass_dialog(monkeypatch, tmp_path,
                                                                                         states):
    """The owner's answer 1 B of 2026-11-22 kept: while the agent waits HALTED on the pass dialog after the Lie
    Detector's clear, the Violetta watcher's late OK click (control.client.click_lie_ok, as violetta_live plays it) goes
    through: the hard stop's gate open (nothing of the agent's wait shuts it, cuts a plan or holds the key player), the
    plan handed to the key player's inbox, and a key player with the alarm gone takes alarm.LIE_OK whatever the agent's
    state (control.player.Player.run: the button down and up, nothing else); the dialog closed by it, the agent goes on
    once it's seen gone."""
    from gamelab.control import player as player_mod
    from test_alarm import _Game, _keys
    game = _Game(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod, "alarm_up", lambda: False)
    monkeypatch.setattr(player_mod.window, "move_cursor", lambda x, y, wait, played: True)
    monkeypatch.setattr(player_mod.window, "pointer_on", lambda hwnd: True)
    keys = _keys()
    key_player = player_mod.Player(player_mod.allowed_keys(keys), "Game", threading.Event(), keys=keys,
                                   log=lambda m: None)

    def played(plan_id, timeout=None):  # (the key player takes the plan off its inbox and plays it)
        plan = json.loads(next(client.INBOX.glob(f"{plan_id}*.json")).read_text(encoding="utf-8"))
        return key_player.run(dict(plan, id=plan_id))
    monkeypatch.setattr(client, "wait", played)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1045.0, True)
    clicks = []

    def watcher():
        clicks.append((sup.snapshot().state, sup.snapshot().why, client.stopped(), client.click_lie_ok(784, 430)))
        world.input_at, world.dialog, world.dialog_since = world.t, False, world.t
    world.at(1105.0, watcher)
    _run(sup, world, 1150.0)
    assert clicks == [(State.HALTED, DIALOG_UP, None, True)]
    assert game.sent == [("lbutton", True), ("lbutton", False)] and game.fronted == [] and world.cuts == []
    assert _spans(states, "halted (lie detector)", 1150.0)[-1][1] == pytest.approx(1107.0, abs=TICK_S + 0.01)


def test_a_quit_ends_not_parked_where_its_lie_detector_wont_clear_by_itself_saying_the_alarm_stays_up(monkeypatch,
                                                                                                    states):
    """The owner's answer 1 of 2026-11-24: where the Lie Detector's halt won't clear by itself, `ctl stop --quit` ends
    with her not parked, as before, and its reply and page say plainly that the alarm stays up (the agent ends with it:
    its key player stopped with it, nothing clears it then), its next start halted on it till `clear-alarm` (once the
    Lie Detector has been off the screen 10 s), a park kept made only after that: the Truth Booth seen in its cycle as
    the quit waits it out (answered then); its alarm still up QUIT_LIE_S (the longest cycle the game makes) after its
    sighting (RAN_ON: the park kept held for a look at its pass dialog too, the agent ending halted on its cycle, the
    review of 8b5753a1); no key player up to clear it (NO_CLEARER: answered at once), and so with no game running too
    (no game window: nothing to park, ok, nobody paged, the alarm's words in its reply and its log line all the same:
    the review of ce2e65da found them untested). A session the Lie Detector left unanswered ([hunt]
    lie_detector_wait_s, here 30 s): halted on it, the quit taken then waits it out, and at its clear no park after it
    (she may not be where she was), said, none made."""
    # The Truth Booth seen (1040) as it waits it out (the quit at 1020).
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.lie_detector(1010.0, None, forms=("mini-game notice", "truth booth"), shown=30.0)
    t = _run(sup, world, 1100.0, [(1020.0, Stop(quit=True))])
    why = "not parked: halted on the Truth Booth: nothing moves her"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED_UP}; {STAYS}") and at == [1040.0]
    assert world.pages[-1] == _quit_page(1040.0, why, stays=STAYS) and marker.read()["wanted"] is None
    # Its alarm come in the quit's own park (the game in front at 1030, the alarm at 1031) naming the Truth Booth
    # already: nothing to wait out (`_lie_holds`), answered at once with how her park came out.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0})
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))
    world.lie_detector(1031.0, None, forms=("mini-game", "truth booth"))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert [w[1:] for w in went] == [("PARK", "park", "stopped")] and at == [went[0][0]] and world.sent[-1][0] < 1032.0
    assert t[0].reply.said.startswith("not parked: stopped: ") and t[0].reply.said.endswith(f"; {STAYS_KEPT}")
    # Still up past the longest cycle: QUIT_LIE_S from its sighting (1010).
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.lie_detector(1010.0, None)
    t = _run(sup, world, 1700.0, [(1005.0, Stop(quit=True))])
    assert RAN_ON == ("the Lie Detector's alarm is still up 600 s after it came, past the longest cycle the game "
                      "makes: nothing moves her with it up")
    assert t[0].reply == Reply(False, f"not parked: {RAN_ON}; {UNPARKED_UP}{KEPT_HELD}; {STAYS_KEPT}")
    assert at == [1610.0]
    assert world.pages == [_quit_page(1610.0, f"not parked: {RAN_ON}", stays=STAYS_KEPT)] and world.sent == []
    assert marker.read()["dialog"] == DIALOG_KEPT
    # No key player up to clear it (its alarm left up by a player stopped since): answered at once.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.lie_detector(1010.0, None)
    world.at(1015.0, lambda: setattr(world, "up", False))
    t = _run(sup, world, 1100.0, [(1020.0, Stop(quit=True))])
    assert t[0].reply == Reply(False, f"not parked: {NO_CLEARER}; {UNPARKED_UP}; {STAYS}") and at == [1020.0]
    # So with no game running (no game window all through): nothing to park, ok, nobody paged; the alarm stays up.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.present = False
    world.lie_detector(1010.0, None)
    world.at(1015.0, lambda: setattr(world, "up", False))
    t = _run(sup, world, 1100.0, [(1020.0, Stop(quit=True))])
    assert t[0].reply == Reply(True, f"{NOTHING_TO_PARK}; {STAYS}") and at == [1020.0] and world.pages == []
    assert f"agent: `ctl stop --quit`: {NOTHING_TO_PARK}; {STAYS}" in sup.said and world.sent == []
    # A session left unanswered (1031 to 1061): halted on it; the quit (1070) waits it out to its clear (1100).
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.lie_detector(1031.0, 1100.0)
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0, alarm_wait_s=30.0))), (1070.0, Stop(quit=True))])
    why = "not parked: no park after the Lie Detector (she may not be where she was)"
    assert sup.sessions[0].over is Over.UNANSWERED and at == [1102.0] and not [w for w in went if w[2] == "park"]
    assert t[1].reply.ok is False and t[1].reply.said.startswith(f"{why}; ") and "stays up" not in t[1].reply.said
    assert "agent: no park wanted after it (she may not be where she was)" in sup.said


def test_a_hard_stop_as_a_quit_waits_out_the_lie_detector_ends_it_with_no_park_and_the_alarms_words(monkeypatch,
                                                                                                  states):
    """`ctl stop --now` as `ctl stop --quit` waits out the Lie Detector (the game behind, the alarm at 1010, the quit at
    1005): HALTED(STOPPED) as ever (owner question 73), every plan cut with the alarm up too, nothing sent after it, no
    park wanted or kept; the quit answered with no park, its reply and page saying the alarm stays up and its next
    start halts on it till `clear-alarm` (no park kept to make after it)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    world.lie_detector(1010.0, None)
    t = _run(sup, world, 1100.0, [(1005.0, Stop(quit=True)), (1030.0, Stop(now=True, by="ctl stop --now"))])
    why = "not parked: stopped by ctl stop --now: every plan cut"
    assert t[0].reply == Reply(False, f"{why}; {UNPARKED_UP}; {STAYS}")
    assert t[1].reply == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is "
                                     "sent until `ctl resume`")
    assert _seq(states)[-1] == "halted (stopped)" and went == [] and world.sent == [] and world.cuts == [1030.0]
    assert world.pages == [_quit_page(world.pages[0][0], why, stays=STAYS)] and world.pages[0][0] <= 1030.25
    assert marker.read()["wanted"] is None and sup.wanted_park is None


@pytest.mark.parametrize("case", ["nobody at it", "answered by hand", "kept in use"])
def test_after_the_lie_detector_a_quits_park_goes_by_the_same_quiet_rule_from_its_clears_settle(monkeypatch, states,
                                                                                               case):
    """The owner's answer (b) of 2026-11-24's third round ("After a Lie Detector this is the same 10 s rule"), kept by
    the owner's answer 3 of 2026-11-25, which doesn't reach it: once the Lie Detector a `ctl stop --quit` waited out is
    over (the alarm 1012 to 1050, its settle over at 1052), its wait starts again, QUIT_WAIT_S from then, and she parks
    once nobody has used the keyboard or mouse for FRONT_QUIET_S, whoever brought the game forward and whoever the
    guard's check says plays her (`by_hand`: not asked). The quit typed at 1005 with the game behind, its gate shut till
    1012.5 (Windows telling nothing of the foreground's changes), so its wait lasts into the Lie Detector. Nobody at it
    (the game behind all through): the agent brings the game to the front itself at once at the settle's end to look at
    its pass dialog (not known with the game behind), seen gone DIALOG_GONE_S on (1054), and she parks then, nobody at
    it since 1005. Answered by hand
    (the person clicks the game at 1030 and answers it till 1049): the game in front, she parks 10 s after their last
    click (1059), nothing brought forward. Keys going on all through: no park, not parked once that wait is over (1082),
    its why the keyboard or mouse in use. (No pass dialog seen here: with one, the wait starts from its close, the
    agent's own clicks on it not counted: test_a_quits_park_after_a_lie_detector_comes_ten_quiet_seconds_after_...)"""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _heard_from(monkeypatch, world, _agent(world, by_hand=lambda: True), 1012.5)
    at = _answered_at(sup, world)
    world.front = False
    _typed(world, 1005.0)
    world.lie_detector(1012.0, 1050.0)
    if case != "nobody at it":
        _clicked(world, 1030.0, True)
        _typed(world, 1031.0, 1049.0 if case == "answered by hand" else 1200.0)
    t = _run(sup, world, 1200.0, [(1005.0, Stop(quit=True))])
    if case == "kept in use":
        why = f"not parked: {KEPT_IN_USE}"
        assert t[0].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}") and at == [1082.0]
        assert went == [] and world.sent == [] and world.pages == [_quit_page(1082.0, why)] and world.fronted == []
        return
    parked = 1054.0 if case == "nobody at it" else 1059.0
    assert t[0].reply == Reply(True, WENT.said()) and [w[1:] for w in went] == [("PARK", "park", "there")]
    assert went[0][0] - 2.0 == pytest.approx(parked, abs=0.3) and not [s for s in world.sent if s[0] < parked]
    assert at == [went[0][0]] and world.pages == [] and sup.wanted_park is None
    assert world.fronted == ([1052.0] if case == "nobody at it" else [])


def test_a_quit_waiting_out_a_lie_detector_says_so_when_its_alarm_comes_back_in_its_clears_settle(monkeypatch,
                                                                                                  states):
    """`ctl stop --quit` waiting out a Lie Detector (the alarm 1010 to 1030, the game behind) whose alarm is up again
    within its clear's settle (1031, to 1050): `ctl status` (HALTED's why) says the alarm is up and that the quit waits
    it out, as it said through the first (the review of ce2e65da found the words dropped till the next clear, and that
    untested); then, the second's settle over (1052), its pass dialog not known with the game behind and the game not
    brought there to look (no hook: the agent's gate brings nothing forward), not parked at the dialog's bound (1140,
    PASS_DIALOG_S from the second's clear), its words its why."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.front = False
    world.lie_detector(1010.0, 1030.0)
    world.lie_detector(1031.0, 1050.0)
    seen = []
    for when in (1020.0, 1030.5, 1031.5, 1040.0):
        world.at(when, lambda: seen.append(sup.snapshot().why))
    t = _run(sup, world, 1200.0, [(1005.0, Stop(quit=True))])
    up, cleared = f"{ALARM_UP}; {QUIT_WAITS_OUT}", f"{ALARM_CLEARED}; {QUIT_WAITS_OUT}"
    assert seen == [up, cleared, up, up] and at == [1140.0]
    assert t[0].reply == Reply(False, f"not parked: {DIALOG_UNKNOWN}; {UNPARKED}{KEPT_HELD}")


def _cleared_after_read(monkeypatch, world: World, when, then=None) -> list:
    """The Lie Detector's alarm cleared right after Supervisor._lie_holds reads it up, the first time `when(sup)` holds
    then (a race of microseconds live: its clear between that read and the agent's settle after it), and `then()` with
    it; when, kept."""
    flipped, real = [], Supervisor._lie_holds

    def lie_holds(self):
        held = real(self)
        if held and not flipped and when(self):
            flipped.append(round(world.t, 2))
            world.alarm = None
            if then is not None:
                then()
        return held
    monkeypatch.setattr(Supervisor, "_lie_holds", lie_holds)
    return flipped


@pytest.mark.parametrize("then", ["someone plays her", "the game behind"])
def test_a_lie_detector_cleared_before_the_agent_halts_on_it_is_still_waited_out_as_at_a_clear(monkeypatch, states,
                                                                                                then):
    """The review of ce2e65da: the Lie Detector come in a `ctl stop --quit`'s own park (the game in front at 1030, the
    alarm at 1031), its alarm cleared between the read that has the quit wait it out and the agent's settle after it.
    As at a clear of the agent's own: halted on it, cleared, its settle and a test never seen in its cycle waited
    (owner question 36: its record not read, the longest warning's lead and UNSEEN_TEST_S from then: 1071), then its
    wait again, by the same rule as its first: the game still in front and nobody at the keyboard or mouse, whoever the
    guard's check says plays her, she parks again then, not before, ok; the game behind (no hook: the agent's gate
    brings nothing forward, so its pass dialog's look, not known, isn't had), not parked, said at the dialog's bound
    (PASS_DIALOG_S from the clear). It had parked her again at once, whoever was at the game, or left the quit's wait
    with no end, answered only as the agent ended."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)  # (someone at the game all through)
    at = _answered_at(sup, world)
    world.front = False
    world.at(1030.0, lambda: setattr(world, "front", True))  # (the person clicks the game: the quit's park)
    world.lie_detector(1031.0, None)
    flipped = _cleared_after_read(monkeypatch, world, lambda s: s._quitting is not None and s._quitting.parking,
                                  None if then == "someone plays her" else lambda: setattr(world, "front", False))
    t = _run(sup, world, 1300.0, [(1002.0, Stop(quit=True))])
    assert flipped == [1031.0] and "agent: the Lie Detector's alarm cleared" in sup.said
    if then == "someone plays her":  # (her park again once the settle and the unseen test's time are over: 1071)
        assert [w[1:] for w in went] == [("PARK", "park", "stopped"), ("PARK", "park", "there")]
        assert 1071.0 <= went[1][0] - 2.0 <= 1071.5 and not [s for s in world.sent if 1032.0 <= s[0] < 1071.0]
        assert t[0].reply == Reply(True, WENT.said()) and at == [went[1][0]]
        return
    assert [w[1:] for w in went] == [("PARK", "park", "stopped")]  # (no park again)
    assert _seq(states)[-3:] == ["retreating", "idle", "halted (lie detector)"] and at == [1121.25]
    assert t[0].reply == Reply(False, f"not parked: {DIALOG_UNKNOWN}; {RETREAT_LEFT}{KEPT_HELD}")


def test_a_lie_detector_in_a_quits_park_after_a_takeover_is_her_parks_not_the_takeovers(monkeypatch, states):
    """The review of ce2e65da: a hunt taken over at 1030 with no alarm up (no park after an alarm's clear then: she's
    the person's), later `ctl stop --quit` (1045) with the game in front (clicked at 1040): its park once nobody has
    used the keyboard or mouse for FRONT_QUIET_S (1050), the Lie Detector come in it (1051) and its alarm cleared before
    the agent halts on it. That cycle is her park's, no hunt's, so the takeover's reason isn't its, as the agent's own
    halt on it has it (`_alarm_came`): its wait again, the game in front, she parks, ok."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, 1040.0)  # (the third: taken over; the person clicks the game again at 1040)
    world.lie_detector(1051.0, None)
    flipped = _cleared_after_read(monkeypatch, world, lambda s: s._quitting is not None and s._quitting.parking)
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1045.0, Stop(quit=True))])
    assert sup.sessions[0].over is Over.TAKEN_OVER and flipped == [1051.0]
    assert [w[1:] for w in went] == [("PARK", "park", "stopped"), ("PARK", "park", "there")]
    assert t[1].reply == Reply(True, WENT.said()) and f"agent: no park wanted after it ({TAKEN_NO_PARK})" not in sup.said


def test_a_takeover_with_a_quit_whose_alarm_clears_before_the_agent_halts_has_no_park_after_it(monkeypatch, states):
    """The review of ce2e65da: a hunt taken over (the game sent behind the third time within a minute at 1030) with the
    Lie Detector's alarm up (1029.9) and `ctl stop --quit` asked as it ends: its alarm cleared between the read that
    has the quit wait it out and the agent's settle after the hunt. As at a clear of the agent's own, the takeover's
    reason honoured: no park after it (she's the person's), the quit answered not parked, said; it had waited a minute
    for the game, as if a park were wanted. Its pass dialog not known with the game behind and nothing bringing it
    forward to look (the takeover's front held), the quit waits on it to its bound (PASS_DIALOG_S from the clear), as a
    restart does, the dialog's words in its reply: the audit of ded92acf found a quit with no park after the Lie
    Detector answered at the clear's settle, the agent ending before the watcher's OK click."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    at = _answered_at(sup, world)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, None)
    world.lie_detector(1029.9, 1045.0)
    posted = []
    world.at(1030.0, lambda: posted.append(sup.submit(Stop(quit=True))))  # (as the third loss takes it over)
    flipped = _cleared_after_read(monkeypatch, world, lambda s: s.state is State.HUNTING)
    _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert flipped and sup.sessions[0].over is Over.TAKEN_OVER and went == []
    assert _seq(states)[-2:] == ["idle", "halted (lie detector)"] and len(at) == 1
    assert at[0] == pytest.approx(flipped[0] + PASS_DIALOG_S, abs=TICK_S + 0.01)
    assert posted[0].reply == Reply(False, f"not parked: no park after the Lie Detector ({TAKEN_NO_PARK}); "
                                           f"{DIALOG_UNKNOWN}; {UNPARKED}")
    assert f"agent: no park wanted after it ({TAKEN_NO_PARK})" in sup.said


def test_a_quit_taken_halted_on_an_error_parks_her_as_ctl_park_does_from_one(monkeypatch, states):
    """A minor of run G's audit: `ctl stop --quit` taken halted on an error (her hunt failing in her perception, her
    park after it short: HALTED(ERROR)) parks her as `ctl park` parks her from that halt, with the quit's wait: the game
    in front, she parks (out of the halt first, as `ctl park`'s park takes her out of it), then the agent's end,
    answered as any quit; the game behind and not brought there in QUIT_WAIT_S (no hook: the agent's gate brings nothing
    forward), not parked, said and paged, the park kept as any quit's. It had been answered at once, "not parked: halted
    on an error". With the Lie Detector's alarm up as it's taken (an error's halt doesn't halt on it), no park (as `ctl
    park` from that halt is refused): out of the error's halt onto the Lie Detector's, waited out as any quit waits one
    out (a `ctl resume` asked meanwhile told at once the agent is stopping, the quit waiting the Lie Detector out, not
    QUITTING's rule of a park that isn't what it waits for then: the review of 8b5753a1), then she parks."""
    for front, ld in ((True, False), (False, False), (True, True)):
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world, took={"park": 2.0}, there=False)
        sup = _agent(world)
        world.at(1010.0, lambda world=world: setattr(world, "failure", _perception_failure()))
        if not front:
            world.at(1025.0, lambda world=world: setattr(world, "front", False))
        if ld:
            world.lie_detector(1027.0, 1050.0, forms=("mini-game",))  # (a test seen first: no retreat)
        went = []
        world.at(1028.0, lambda world=world, went=went: went.append(_moves(monkeypatch, world)))  # (there from now)
        t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1030.0, Stop(quit=True)),
                                      (1040.0, Resume())])
        resumed = (f"the agent is stopping: the Lie Detector: {QUIT_WAITS_OUT}" if ld else QUITTING if not front else
                   "the agent is stopping (ctl stop --quit)")
        assert "halted (error)" in _seq(states) and t[2].reply == Reply(False, resumed), (front, ld)
        assert ("agent: `ctl stop --quit` halted on an error (the hunt failed (perception) and she couldn't park: "
                "`ctl resume`): out of it as `ctl park` takes her out of it, to park her") in sup.said, front
        if front:
            assert t[1].reply == Reply(True, WENT.said()) and world.pages[-1][1] != QUIT_TITLE
            assert [w[1:] for w in went[0]] == [("PARK", "park", "there")]
            assert went[0][0][0] - 2.0 >= (1052.0 if ld else 1030.0), (front, ld)
            continue
        why = f"not parked: {NOT_TOLD}"
        assert t[1].reply == Reply(False, f"{why}; {UNPARKED}{KEPT}")  # (her park before the quit: where she was)
        assert world.pages[-1] == _quit_page(world.pages[-1][0], why) and 1060.0 <= world.pages[-1][0] <= 1060.5
        assert marker.read()["wanted"]["game"] == list(GAME)


LEFT_UP = {"reason": "lie_detector", "at": EPOCH + 2990.0, "form": "mini-game notice", "seen_first": "mini-game notice",
           "retreat_s": 9.0, "forms": ["mini-game", "mini-game notice"]}  # (an alarm the agent before ended with)


def test_the_next_start_with_the_alarm_left_up_says_only_clear_alarm_clears_it(monkeypatch, states):
    """An agent that ended with the Lie Detector's alarm still up (a hard stop, the Truth Booth, Ctrl+C) leaves it up
    for the next start, whose key player won't start with it and is held by the Keeper while it's up: nothing clears it
    but `clear-alarm`. That start says so (HALTED's why, lab/agent.log: ALARM_LEFT, nothing moving or watching her
    till then, and that the park it wants, kept from the agent before, is made only after that), `ctl resume` too; a
    `ctl stop --quit` then (its key player down: no clearer) is answered at once, not parked, the alarm's words with it
    (nothing watching her until the agent runs with that alarm cleared); once `clear-alarm` has cleared it, the halt
    goes on by itself as after any clear (the park wanted the guard's)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    world.front = False
    _run(_agent(world), world, 1100.0, [(1002.0, Stop(quit=True))])  # (a park kept: the game not brought to the front)
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    world.alarm, world.alarm_at = dict(LEFT_UP), 2990.0  # (left up by the agent before)
    world.up = False  # (its player held while it's up)
    world.at(3050.0, lambda: setattr(world, "alarm", None))  # (`clear-alarm`)
    seen = []
    world.at(3010.0, lambda: seen.append(nxt.snapshot().why))
    t = _run(nxt, world, 3100.0, [(3020.0, Resume())])
    assert seen == [ALARM_LEFT] and t[0].reply == Reply(False, f"{ALARM_LEFT}; it goes on by itself once it's cleared")
    assert f"agent: halted (lie detector): {ALARM_LEFT}" in nxt.said
    assert ("agent: the park wanted (`ctl stop --quit` with no hunt running (the game isn't in front)) is made only "
            "once the Lie Detector's alarm is cleared (`python -m gamelab clear-alarm`)") in nxt.said
    assert ALARM_LEFT == ("the Lie Detector's alarm was up as the agent started: nothing clears it but `python -m "
                          "gamelab clear-alarm` (once the Lie Detector has been off the screen 10 s), and nothing "
                          "moves or watches her till then (no guard, no page for her potions, her death or another "
                          "Lie Detector)")
    assert _seq(states)[-2:] == ["halted (lie detector)", "idle"] and nxt.wanted_park is not None
    # A quit then: no key player up to clear it, so answered at once.
    nxt = _agent(world := World(t=3000.0), previous=marker.read())
    world.alarm, world.alarm_at = dict(LEFT_UP), 2990.0
    world.up = False
    t = _run(nxt, world, 3100.0, [(3020.0, Stop(quit=True))])
    assert t[0].reply.said.startswith(f"not parked: {NO_CLEARER}; {UNPARKED_UP} (its next start wants her parked")
    assert t[0].reply.said.endswith(f"; {STAYS_KEPT}") and "until the agent starts again" not in t[0].reply.said


@pytest.mark.parametrize("left", ["the Truth Booth's", "cleared in a hard stop", "up through a hard stop"])
def test_ctl_resume_names_the_alarm_left_up_alone_not_a_lie_detector_come_later_in_the_run(monkeypatch, states, left):
    """`ctl resume` on the Lie Detector says that only `clear-alarm` clears it (ALARM_LEFT) while the alarm up is the
    one up as the agent started, the agent before's, which no key player of this agent's clears; of a Lie Detector come
    later in its run (here at 3200, its key player up to clear it itself) it says it goes on by itself once cleared. The
    review of ce2e65da found ALARM_LEFT told of a later one after the left-up alarm, a Truth Booth's, was cleared and
    `ctl resume --map M` lifted that halt, or after a hard stop in which it was cleared and the `ctl resume` out of it.
    The left-up alarm still up at that `ctl resume`: halted on it again, ALARM_LEFT still, in HALTED's why (`ctl
    status`, the resume's own reply) as in the next `ctl resume`'s (the minor of run H's hand-off found HALTED's why
    saying ALARM_UP there, the next `ctl resume` ALARM_LEFT). Cleared by `clear-alarm` in the hard stop: IDLE at that
    `ctl resume`, no park wanted (How the keys get to the game), its cycle's clear not seen by the agent (one seen,
    in its settle or its pass dialog's wait, is gone back to:
    test_a_hard_stops_ctl_resume_in_a_lie_detectors_pass_dialog_wait_goes_back_to_it)."""
    _grinds(monkeypatch, world := World(t=3000.0))
    _moves(monkeypatch, world)
    nxt = _agent(world)
    whys = []
    world.at(3042.0, lambda: whys.append(nxt.snapshot().why))
    tb = left == "the Truth Booth's"
    world.alarm, world.alarm_at = dict(LEFT_UP, forms=[*LEFT_UP["forms"], "truth booth"] if tb else LEFT_UP["forms"]), \
        2990.0
    world.up = False  # (its player held while it's up)
    world.front = False  # (no retreat of the agent's own from the one at 3200)
    cleared = 3050.0 if left == "up through a hard stop" else 3030.0  # (`clear-alarm`)
    world.at(cleared, lambda: setattr(world, "alarm", None))
    world.at(cleared + 5.0, lambda: setattr(world, "up", True))  # (its player started again)
    world.lie_detector(3200.0, None)
    posts = [(3220.0, Resume())]
    if tb:
        posts.insert(0, (3060.0, Resume(MAP)))
    else:  # (a hard stop at 3010, `ctl resume` out of it at 3040, again at 3045)
        posts[:0] = [(3010.0, Stop(now=True)), (3040.0, Resume()), (3045.0, Resume())]
    t = _run(nxt, world, 3300.0, posts)
    later = Reply(False, "the Lie Detector alarm is up: it goes on by itself once it's cleared")
    assert t[-1].reply == later and _seq(states)[-1] == "halted (lie detector)", t[-1].reply
    if tb:
        assert t[0].reply == Reply(True, "resumed: idle")
    elif left == "cleared in a hard stop":
        assert t[1].reply == Reply(True, "resumed: idle")
    else:
        assert whys == [ALARM_LEFT] and t[1].reply == Reply(True, f"resumed: halted (lie detector): {ALARM_LEFT}")
        assert t[2].reply == Reply(False, f"{ALARM_LEFT}; it goes on by itself once it's cleared")
        assert nxt.said.count(f"agent: halted (lie detector): {ALARM_LEFT}") == 2  # (as it started, and resumed)


def test_ctl_stop_while_idle_with_the_alarm_up_moves_nothing(monkeypatch, states):
    """`ctl stop` with no hunt running and the Lie Detector's alarm up (HALTED on it, no retreat of the agent's own:
    played by hand): nothing moves her, nothing is sent or cut, and no park is wanted for it; its reply says so, ok
    (test_guard's test_stop_with_the_alarm_up_moves_nothing)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    world.lie_detector(1005.0, None)
    t = _run(sup, world, 1030.0, [(1010.0, Stop())])
    assert t[0].reply == Reply(True, "no hunt is running, and with the Lie Detector alarm up nothing moves her")
    assert went == [] and world.sent == [] and world.cuts == [] and world.pages == []
    assert sup.wanted_park is None and sup.last_outcome is None
    assert _seq(states) == ["waiting", "idle", "halted (lie detector)"]


# `ctl park` in place of `nav --park` (deleted in C30), what its test with a hunt running proved, by [GVP] 10.1's name
# (its others are test_agent_care's: the game not in front, the map between hunts, a hunt asked as the guard parks her)

def test_ctl_park_while_hunting_sends_nothing(monkeypatch, states):
    """`ctl park` while she hunts (test_guard's test_nav_park_with_a_hunt_running_sends_nothing: `nav --park` sent
    nothing with a hunt running, and said which): refused at once, not ok, its reply saying she hunts and that `ctl
    stop` ends a hunt and parks her; no park of hers sent for it and nothing cut, nobody paged, the hunt going on to its
    time up and its own park then."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    asked = []

    def park() -> None:
        ticket = sup.submit(Park())
        asked.append((ticket.answered, ticket.reply))  # (as `submit` returns: the loop not back yet)
    world.at(1011.0, park)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 1.0)))])
    assert asked == [(True, Reply(False, "hunting: `ctl stop` ends a hunt and parks her"))]
    assert t[0].reply.ok
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and went[0][0] > 1061.0  # (its time up's, alone)
    assert world.cuts == [] and world.pages == [] and sup.wanted_park is None
    assert min(s[0] for s in world.sent if s[1] == "park") >= 1061.0  # (nothing of a park's before its time up)
    assert max(s[0] for s in world.sent if s[1] == "hunt") > 1060.0  # (the hunt went on)
    assert sup.sessions[0].over is Over.TIME_UP and sup.last_outcome.by == "the hunt's time up"
    assert _seq(states) == ["waiting", "idle", "hunting", "parking", "idle"]


def test_a_stop_or_a_park_withdraws_a_hunt_asked_for_while_the_game_was_away(monkeypatch, states):
    """A hunt asked for while the game is away waits for it ("the hunt starts once the game is back"); a `ctl stop` or
    a `ctl park` since withdraws it, said in its reply and the log, so none starts once the game is back and nothing is
    sent. A Lie Detector come meanwhile drops it as it halts the agent (said: any halt does), so the stop after it has
    none to withdraw and its clear starts none."""
    for cmd, said in ((Stop(), "no hunt is running; the game is minimized: a park wanted, the guard's once it's back"),
                      (Park(), "the game is minimized: nothing sent; a park wanted, the guard's once it's back")):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.minimized = True
        world.at(1020.0, lambda: setattr(world, "minimized", False))
        t = _run(sup, world, 1100.0, [(1002.0, Hunt(HuntPolicy(0, 1.0))), (1005.0, cmd)])
        assert t[0].reply == Reply(True, "the hunt starts once the game is back (the game is minimized)")
        assert t[1].reply.said == f"{said}; the hunt asked for while the game was away withdrawn"
        assert not sup.sessions and world.sent == [] and went == [] and world.cuts == []
        assert _seq(states) == ["waiting", "idle"] and sup.wanted_park.by == cmd.by
        assert "agent: the hunt asked for while the game was away withdrawn" in sup.said

    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    world.present = False
    world.lie_detector(1005.0, 1020.0)
    world.at(1008.0, lambda: setattr(world, "present", True))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 1.0))), (1010.0, Stop())])
    assert t[1].reply == Reply(True, "no hunt is running, and with the Lie Detector alarm up nothing moves her")
    assert not sup.sessions and world.sent == [] and went == []
    assert _seq(states) == ["waiting", "halted (lie detector)", "idle"]
    assert "agent: the hunt asked for while the game was away dropped: halted since" in sup.said


def test_a_halt_drops_a_hunt_asked_for_while_the_game_was_away(monkeypatch, states):
    """A hunt asked for while the game is away starts once it's back with nothing in between: a halt drops it, said,
    so it never starts on its own after one. The Truth Booth (its page: the hunt is over, the map to confirm), cleared
    and `ctl resume --map M`: no hunt, none on the map it named while she's on M; a Lie Detector answered by the person
    at the keyboard (no park of the agent's own after one, change 1): no hunt after its clear either; and an error of
    the loop's own: none after `ctl resume`."""
    def broke_once(sup, world):  # (its read of the alarm failing once, at 1005)
        read, failed = sup.ports.alarm.info, []

        def info():
            if world.t >= 1005.0 and not failed:
                failed.append(world.t)
                raise RuntimeError("no alarm file")
            return read()
        sup.ports.alarm.info = info

    for case, forms, posts, built in (
            ("truth booth", ("mini-game notice", "truth booth"), [(1070.0, Resume(10002074))], [("idle", 10002074)]),
            ("lie detector", ("mini-game notice", "mini-game"), [], [("idle", MAP)]),
            ("error", None, [(1070.0, Resume())], [("idle", MAP)])):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.minimized = True
        if forms is None:
            broke_once(sup, world)
        else:
            world.lie_detector(1010.0, 1060.0, forms=forms)
        world.at(1012.0, lambda world=world: setattr(world, "minimized", False))
        t = _run(sup, world, 1150.0, [(1002.0, Hunt(HuntPolicy(MAP, 10.0)))] + posts)
        assert t[0].reply == Reply(True, "the hunt starts once the game is back (the game is minimized)"), case
        assert not sup.sessions and world.sent == [] and went == [], case
        assert "agent: the hunt asked for while the game was away dropped: halted since" in sup.said, case
        assert _seq(states)[-1] == "idle" and sup.built == built, (case, sup.built)
        if posts:
            assert t[1].reply == Reply(True, "resumed: idle"), case


def test_the_game_minimized_while_hunting_keeps_the_segment_and_gone_for_a_minute_ends_it(monkeypatch, states):
    """Owner question 44: the game minimized while she hunts, her hunt stands still in its segment (Senses.regain):
    nothing sent, still HUNTING, its status "waiting for the game" (a hunt asked for meanwhile told so), and on again
    once it's back. With no game window for GAME_GONE_S the segment ends (GameGone from her looks: the session's
    GameWatch) and the session with it (Over.GAME_GONE): no park, no page and no park wanted (after a relaunch she's at
    login or in town), then WAITING, nothing sent after it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    snaps = []
    world.at(1010.0, lambda: setattr(world, "minimized", True))
    world.at(1015.0, lambda: snaps.append(sup.snapshot()))
    world.at(1020.0, lambda: setattr(world, "minimized", False))
    world.at(1025.0, lambda: snaps.append(sup.snapshot()))
    world.at(1030.0, lambda: setattr(world, "present", False))
    t = _run(sup, world, 1150.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1016.0, Hunt(HuntPolicy(0, 10.0)))])
    assert t[0].reply == Reply(True, f"hunting on map {MAP} for 10 min")
    assert t[1].reply == Reply(False, "hunting: waiting for the game (the game is minimized): `ctl stop` first")
    assert (snaps[0].state, snaps[0].why) == (State.HUNTING, "waiting for the game (the game is minimized)")
    assert (snaps[1].state, snaps[1].why) == (State.HUNTING, None)
    assert not [s for s in world.sent if 1010.0 <= s[0] < 1020.0] and [s for s in world.sent if 1020.0 <= s[0] < 1030.0]
    session = sup.sessions[0]
    assert session.over is Over.GAME_GONE and len(session.segments) == 1
    assert went == [] and world.pages == [] and sup.wanted_park is None and sup.last_outcome is None
    assert _seq(states) == ["waiting", "idle", "hunting", "waiting"]
    gone = states[-1][0]
    assert 1030.0 + GAME_GONE_S <= gone <= 1030.0 + GAME_GONE_S + 1.0 and sup.why == "no game window"
    assert "agent: the game window gone for a minute: the hunt is over, no park" in sup.said
    assert not [s for s in world.sent if s[0] >= 1030.0]


def test_an_answered_lie_detector_resumes_the_session_with_its_stack_built_afresh_after_two_seconds(monkeypatch,
                                                                                                    states):
    """Decision 2 in the agent: a hunt halted on the Lie Detector (her retreat, then HALTED on it inside the session)
    resumes RESUME_SETTLE_S after the alarm clears, its test seen in the cycle, with its stack built afresh (the owner's
    answer 5: a second build), until its time up; nothing ticks between hunts meanwhile; the hunter built afresh is her
    idle hunter after it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    world.lie_detector(1031.0, 1060.0)
    _run(sup, world, 1250.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    session = sup.sessions[0]
    assert session.resumes == 1 and len(session.segments) == 2 and session.over is Over.TIME_UP
    assert _seq(states) == ["waiting", "idle", "hunting", "retreating", "halted (lie detector)", "hunting",
                            "parking", "idle"]
    resumed = [at for at, s in states if s == "hunting"][1]
    assert 1060.0 + RESUME_SETTLE_S <= resumed <= 1060.0 + RESUME_SETTLE_S + TICK_S
    assert sup.built == [("idle", MAP), ("session", MAP), ("session", MAP)] and sup.hunter is session.hunter
    assert [w[1:3] for w in went] == [("LIE DETECTOR", "lie_detector"), ("PARK", "park")]
    hunted = (states[2][0], states[-1][0])
    assert not [tick for tick in feature.ticks if hunted[0] <= tick[0] < hunted[1]]


def test_no_resume_under_the_shortest_segment_or_with_resume_off(monkeypatch, states):
    """Cleared, a session that can't resume (under the shortest segment left; resume off) is over with no park of the
    agent's own: IDLE RESUME_SETTLE_S after the clear (its test seen in the cycle), as a resume would have waited; her
    retreat got her there, so no park is wanted."""
    for policy, over in ((HuntPolicy(0, 1.2), Over.TIME_UP), (HuntPolicy(0, 10.0, resume=False), Over.LIE_DETECTOR)):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.lie_detector(1031.0, 1050.0)
        _run(sup, world, 1150.0, [(1001.0, Hunt(policy))])
        assert sup.sessions[0].over is over and sup.sessions[0].resumes == 0
        assert [w[2] for w in went] == ["lie_detector"] and sup.wanted_park is None
        assert _seq(states)[-3:] == ["retreating", "halted (lie detector)", "idle"]
        assert 1050.0 + RESUME_SETTLE_S <= states[-1][0] <= 1050.0 + RESUME_SETTLE_S + TICK_S


def test_a_session_that_cannot_resume_waits_out_an_unseen_test_before_idle(monkeypatch, states):
    """Owner question 36 at a session's end: its Lie Detector cleared with the session not resumable (resume off; its
    time run out in the halt), a cycle whose test was never seen (its notice alone: a test the spotter doesn't know
    may still be on screen) is the agent's, HALTED on it until RESUME_SETTLE_S after the clear and its warning's lead
    and UNSEEN_TEST_S more from its sighting: no feature ticks, and so no park the guard asks for, before then."""
    for policy, over in ((HuntPolicy(0, 10.0, resume=False), Over.LIE_DETECTOR), (HuntPolicy(0, 1.0), Over.TIME_UP)):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, there=False)
        feature = Feature(world, ask=1043.0)
        sup = _with(feature, _agent(world, features=[feature]))
        world.lie_detector(1031.0, 1043.0, forms=("mini-game notice",))
        unseen = 1031.0 + alarm.WARNING_LEAD_S["mini-game notice"] + UNSEEN_TEST_S
        _run(sup, world, 1100.0, [(1001.0, Hunt(policy))])
        assert sup.sessions[0].over is over and sup.sessions[0].resumes == 0
        assert _seq(states)[-5:] == ["retreating", "halted (lie detector)", "idle", "parking", "idle"]
        idle = states[-3][0]
        assert unseen <= idle <= unseen + TICK_S, (policy, states)
        assert not [k for k in feature.ticks if 1031.0 < k[0] < unseen]
        assert [w[2] for w in went] == ["lie_detector", "park"] and went[1][0] >= unseen
        assert ("agent: no park of its own after the Lie Detector: a park wanted, the guard's (by hand or not)"
                in sup.said)


def test_the_budget_is_wall_clock_and_counts_the_wait(monkeypatch):
    """A session's minutes are wall clock: the time halted on the Lie Detector counts, the resumed segment has what's
    left, and the session is over at its deadline."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1031.0, 1091.0)
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 4.0)))])
    session = sup.sessions[0]
    first, second = session.segments
    assert session.deadline == pytest.approx(session.started + 240.0)
    assert second.started >= 1091.0 + RESUME_SETTLE_S
    assert second.minutes == pytest.approx((session.deadline - second.started) / 60.0)
    assert second.ended == pytest.approx(session.deadline, abs=0.5) and session.over is Over.TIME_UP


def test_stop_during_the_alarm_wait_ends_the_session(monkeypatch, states):
    """`ctl stop` while the hunt waits on the Lie Detector ends the session there (Over.STOPPED, no resume), nothing cut
    with the alarm up; HALTED on it with no session until it clears, then a park wanted for the guard (her retreat
    didn't get her there), no park of the agent's own."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1031.0, 1100.0)
    t = _run(sup, world, 1150.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1045.0, Stop())])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert t[1].reply == Reply(True, "the hunt is over (stopped while it waited on the Lie Detector): nothing moves "
                                     "her with its alarm up")
    assert world.cuts == [] and [w[2] for w in went] == ["lie_detector"]
    assert _seq(states)[-3:] == ["retreating", "halted (lie detector)", "idle"]
    assert sup.wanted_park == WantedPark("after the Lie Detector", False, sup.wanted_park.t, "lie detector")


def test_a_truth_booth_ends_the_session_and_needs_resume_with_a_map(monkeypatch, states):
    """The Truth Booth in the cycle ends the session (paged once, by it: the map to confirm): HALTED(TRUTH_BOOTH), a
    hunt refused, `ctl resume` refused while its alarm is up; cleared, `ctl resume --map M` takes M (she may be on
    another map: her idle hunter built for it), then IDLE."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1031.0, 1100.0, forms=("mini-game notice", "mini-game", "truth booth"))
    t = _run(sup, world, 1150.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1050.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1060.0, Resume(10002074)), (1110.0, Resume(10002074))])
    assert sup.sessions[0].over is Over.TRUTH_BOOTH and len(sup.sessions) == 1
    assert [p[1:] for p in world.pages] == [("MapleStory: Truth Booth", "Truth Booth: the hunt is over; clear the "
                                             "alarm and confirm the map", True, "truth_booth")]
    assert t[1].reply == Reply(False, "the Truth Booth: clear the alarm, then `ctl resume --map M`")
    assert t[2].reply == Reply(False, "the Truth Booth's alarm is still up: clear it first (`python -m gamelab "
                                      "clear-alarm`)")
    assert t[3].reply == Reply(True, "resumed: idle")
    assert sup.map_id == 10002074 and sup.built[-1] == ("idle", 10002074) and sup.hunter_map == 10002074
    assert _seq(states)[-3:] == ["halted (lie detector)", "halted (truth booth)", "idle"]


def test_six_hundred_seconds_unanswered_ends_the_session_with_a_page(monkeypatch, states):
    """The Lie Detector left unanswered for the policy's alarm_wait_s ends the session (Over.UNANSWERED), paged once;
    the agent stays HALTED on it until it clears, then IDLE with no park wanted (she may not be where she was), though
    her retreat left her short."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.lie_detector(1031.0, 1700.0)
    _run(sup, world, 1720.0, [(1001.0, Hunt(HuntPolicy(0, 30.0)))])
    assert sup.sessions[0].over is Over.UNANSWERED
    assert [p[1:] for p in world.pages] == [("MapleStory: the Lie Detector unanswered", "The Lie Detector wasn't "
                                             "answered in 10 minutes: the hunt is over", True, "lie_detector")]
    assert 1031.0 + 600.0 <= world.pages[0][0] <= 1031.0 + 600.0 + 3.0
    assert _seq(states)[-2:] == ["halted (lie detector)", "idle"] and sup.wanted_park is None
    assert "agent: no park wanted after it (she may not be where she was)" in sup.said


def test_an_error_pages_and_parks_urgently_and_a_second_failure_halts(monkeypatch, states):
    """A hunt that fails (Over.ERROR) is said with its traceback, paged ("she's parking"), and she parks at once for
    it. Her park there: IDLE. A second failure, the park not getting her there after a failure in her perception or
    her navigator: HALTED(ERROR), paged ("She can't park"), a park wanted urgently; `ctl resume` leaves it. A failure
    elsewhere with the park short: IDLE, the park wanted urgently."""
    import test_session
    for where, there, halted in (("gamelab.localization.senses", True, False),
                                 ("gamelab.localization.senses", False, True),
                                 ("gamelab.behavior.hunt", False, False)):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, there=there)
        sup = _agent(world)
        world.at(1011.0, lambda where=where: setattr(world, "failure", test_session._raised_in(
            where, ValueError("no dot"))))
        t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1050.0, Resume())])
        assert sup.sessions[0].over is Over.ERROR, where
        assert world.pages[0][1:] == ("MapleStory: the hunt failed", "the hunt failed: ValueError: no dot; she's "
                                      "parking", True, "hunt_stop")
        assert [w[1:3] for w in went] == [("PARK", "park")] and sup.last_outcome.by == "the hunt's failure"
        assert any(line.startswith("agent: the hunt failed (") and "Traceback" in line for line in sup.said)
        if halted:
            assert world.pages[1][1:] == ("MapleStory: she can't park", "She can't park: not parked: too late", True,
                                          "park")
            assert _seq(states)[-3:] == ["parking", "halted (error)", "idle"] and t[1].reply.ok
            assert sup.wanted_park.urgent and sup.wanted_park.by == "the hunt's failure"
        else:
            assert len(world.pages) == 1 and _seq(states)[-2:] == ["parking", "idle"]
            assert t[1].reply == Reply(True, "nothing to resume (idle)")
            assert (sup.wanted_park is None) == there and (there or sup.wanted_park.urgent)


@pytest.mark.parametrize("when", ["while she hunts", "in the hunt's wait on the Lie Detector"])
def test_a_resume_posted_while_a_hunt_runs_is_answered_at_once_and_lifts_no_halt_after_it(monkeypatch, states, when):
    """The audit of S1: `ctl resume` posted while a hunt session runs (the loop, inside it, takes no command) waited in
    the queue, its reply past REPLY_S "it stands", and was taken after the session: the error's halt that session
    came to (her perception failing, her park after it not there: HALTED(ERROR), "She can't park") lifted 0.25 s
    later, "resumed from error", with nobody having asked, and her care ticking again. It's answered at once now,
    nothing to resume (`_resume_posted`: its reply as `_on_resume` gives one outside a halt; not ok in the hunt's wait
    on the Lie Detector, which goes on by itself), never queued: the halt holds, no feature ticks, until a `ctl
    resume` posted halted."""
    import test_session
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)  # (her park after the failure not there: the error's halt)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=(feature,)))
    fail_at = 1090.0
    posted, queued = 1010.0, []
    if when != "while she hunts":
        world.lie_detector(1020.0, 1040.0)
        posted, fail_at = 1025.0, 1110.0
    world.at(posted + 0.1, lambda: queued.append(len(sup._queue)))
    world.at(fail_at, lambda: setattr(world, "failure", test_session._raised_in("gamelab.localization.senses",
                                                                                ValueError("no dot"))))
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (posted, Resume()), (1250.0, Resume())])
    said = ("nothing to resume (hunting)" if when == "while she hunts" else
            "nothing to resume (halted (lie detector): the hunt waits on the Lie Detector)")
    assert t[1].reply == Reply(when == "while she hunts", said) and queued == [0]
    assert sup.sessions[0].over is Over.ERROR and [w[1:4] for w in went][-1] == ("PARK", "park", "not there")
    (began, end), = _spans(states, "halted (error)", 1300.0)
    assert fail_at < began < fail_at + 5.0 and 1250.0 <= end <= 1250.25 and t[2].reply == Reply(True, "resumed: idle")
    assert not [tick for tick in feature.ticks if began < tick[0] < end]
    assert [line for line in sup.said if line.startswith("agent: resumed from")] == ["agent: resumed from error"]


def test_a_resume_queued_behind_a_hunt_taken_from_an_errors_halt_is_answered_as_it_starts(monkeypatch, states):
    """`ctl resume` posted halted on an error is the loop's (`_resume_posted`); queued behind a `ctl hunt` the loop
    takes first (an error's halt takes a hunt), it's answered as that hunt starts (RESUME_HUNTED, `_start_hunt`), never
    kept for a halt after it: that hunt failing as the first did halts the agent again, and it holds."""
    import test_session
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=(feature,)))
    for at in (1011.0, 1111.0):
        world.at(at, lambda: setattr(world, "failure", test_session._raised_in("gamelab.localization.senses",
                                                                               ValueError("no dot"))))
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1100.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1100.0, Resume())])
    assert [s.over for s in sup.sessions] == [Over.ERROR, Over.ERROR] and t[1].reply.ok
    assert t[2].reply == Reply(True, RESUME_HUNTED)
    assert states[-3:] == [(1100.0, "hunting"), (1111.0, "parking"), (1113.0, "halted (error)")]  # (and holds)
    assert _seq(states)[:-3] == ["waiting", "idle", "hunting", "parking", "halted (error)"]
    assert not [line for line in sup.said if line.startswith("agent: resumed from")]
    assert [w[1:4] for w in went] == [("PARK", "park", "not there")] * 2


def test_a_stop_of_the_park_after_a_failed_hunt_stands_it_down_with_no_halt(monkeypatch, states):
    """Change 2 for the park after a hunt that failed in her perception: `ctl stop` while it runs stops it where she is
    (its reply says so) and stands it down as any park stopped by hand: no second failure, so no HALTED(ERROR) and no
    "She can't park", IDLE. A hunt asked for meanwhile stops it the same way, and starts."""
    import test_session
    for cmd in (Stop(), Hunt(HuntPolicy(0, 1.0))):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, took={"park": 30.0})
        sup = _agent(world)
        world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.localization.senses",
                                                                                   ValueError("no dot"))))
        t = _run(sup, world, 1150.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1015.0, cmd)])
        assert sup.sessions[0].over is Over.ERROR
        assert went[0][1:] == ("PARK", "park", "cancelled") and 1015.0 <= went[0][0] <= 1015.25
        assert [p[1] for p in world.pages] == ["MapleStory: the hunt failed"] and "halted (error)" not in _seq(states)
        assert f"agent: her park after the failure stopped by hand ({'ctl stop' if cmd == Stop() else 'ctl hunt'}): " \
               "no halt" in sup.said
        if cmd == Stop():
            assert t[1].reply == Reply(False, "the park was stopped where she is: not parked: cancelled")
            assert _seq(states)[-2:] == ["parking", "idle"] and len(sup.sessions) == 1
        else:
            assert t[1].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 2
            assert _seq(states)[-5:] == ["parking", "idle", "hunting", "parking", "idle"]


def test_a_hunt_or_a_park_from_an_errors_halt_is_refused_with_the_alarm_up(monkeypatch, states):
    """[SUP] 4.2 refuses a hunt with the Lie Detector's alarm up: from HALTED(ERROR) too, which takes a hunt and a park
    but doesn't halt on the alarm, a hunt asked for with it up is refused (no session: its first look would end on it
    and make the session's retreat from it, with no check that nobody plays her, and resume it after the clear), and so
    is a park (nothing sent); once it's cleared, a park is taken again."""
    import test_session
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.control.navigator",
                                                                               ValueError("no move"))))
    world.lie_detector(1040.0, 1060.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1045.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1046.0, Park()), (1070.0, Park())])
    assert "halted (error)" in _seq(states) and t[1].reply == Reply(False, ALARM_UP)
    assert t[2].reply == Reply(False, ALARM_UP) and len(sup.sessions) == 1
    assert not [s for s in world.sent if 1040.0 <= s[0] < 1070.0]
    assert f"agent: the hunt not started: {ALARM_UP}" in sup.said
    assert [w[1:3] for w in went] == [("PARK", "park")] * 2 and went[1][0] >= 1070.0


def test_a_park_from_an_errors_halt_waits_on_the_pass_dialog_a_park_was_kept_with(monkeypatch, states):
    """The review of 994b93f8: every park of hers waits on a Lie Detector's pass dialog the agent before kept a park
    with not seen gone, till a look since this start has it not up (Supervisor.park_unseen), a `ctl park` from an
    error's halt (which takes her out of it by parking her) among them: nothing sent, said, the halt kept, no park of
    the guard's promised in it (no pass is made halted: `ctl resume` lifts it). The next start on such a park, the
    dialog's look not known even with the game in front (1920x1080 windowed, say), a hunt that fails (1011: its park
    after the failure, short, then HALTED(ERROR)), and a `ctl park` (1046)."""
    import test_session
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    previous = {"pid": 1, "clean": True, "state": "halted", "halt": "lie detector", "map": MAP,
                "wanted": marker.wanted(WantedPark("after the Lie Detector", False, EPOCH + 900.0, "lie detector"),
                                        GAME), "dialog": marker.dialog(GAME)}
    sup = _agent(world, previous=previous)
    world.dialog = None  # (its look not known even in view)
    world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.control.navigator",
                                                                               ValueError("no move"))))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1046.0, Park())])
    assert _seq(states)[-1] == "halted (error)", states
    assert t[1].reply == Reply(False, f"{KEPT_UNSEEN}: nothing sent; halted on an error: nothing moves her (`ctl "
                                      "resume` first)"), t[1].reply
    assert len(went) == 1 and not [s for s in world.sent if s[0] >= 1046.0], went  # (her park after the failure alone)
    assert f"agent: `ctl park`: no park now: {KEPT_UNSEEN}" in sup.said


def test_a_failure_of_the_loops_own_halts_it_each_time_and_lifts_no_halt(monkeypatch, states):
    """What fails in the loop's own machinery (here its read of the alarm, once at each time given) halts the agent,
    HALTED(ERROR), paged, its traceback said once a kind: after a `ctl resume` out of it the same failure halts it
    again, paged again, and nothing ticks or parks for the guard meanwhile. Halted already, its halt is kept, paged once
    in it: the hard stop's (HALTED(STOPPED): a hunt and a park still refused till `ctl resume`, which HALTED(ERROR)
    would take), the Lie Detector's (HALTED on it till it clears, then IDLE)."""
    def flaky(world, read, at):
        def info():
            if at and world.t >= at[0]:
                raise RuntimeError(f"the alarm file couldn't be read ({at.pop(0):g})")
            return read()
        return info

    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world, ask=1022.0)
    sup = _with(feature, _agent(world, features=[feature]))
    sup.ports.alarm.info = flaky(world, sup.ports.alarm.info, [1005.0, 1020.0])
    t = _run(sup, world, 1050.0, [(1010.0, Resume()), (1030.0, Resume())])
    assert _seq(states) == ["waiting", "idle", "halted (error)", "idle", "halted (error)", "idle", "parking", "idle"]

    def paged(at):  # (the page of the alarm's read failing at `at`, with where it left the agent)
        failed = f"RuntimeError: the alarm file couldn't be read ({at:g})"
        return ("MapleStory: the agent failed",
                f"the agent's loop failed: {failed}; halted (error): its loop failed ({failed}): `ctl resume`")
    assert [p[1:3] for p in world.pages] == [paged(1005.0), paged(1020.0)]
    assert sum(line.startswith("agent: its loop failed: Traceback") for line in sup.said) == 1
    assert t[0].reply == t[1].reply == Reply(True, "resumed: idle")
    (begin, end), = [span for span in _spans(states, "halted (error)", 1050.0) if span[0] >= 1020.0]
    assert not [k for k in feature.ticks if begin <= k[0] < end] and went[0][0] > 1030.0  # (the guard's park after)

    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    sup.ports.alarm.info = flaky(world, sup.ports.alarm.info, [1010.0, 1012.0])
    t = _run(sup, world, 1060.0, [(1002.0, HardStop("lab/STOP")), (1015.0, Park()), (1020.0, Hunt(HuntPolicy(0, 1.0))),
                                  (1030.0, Resume())])
    assert _seq(states) == ["waiting", "idle", "halted (stopped)", "idle"]
    assert t[1].reply == t[2].reply == Reply(False, BY_HAND) and t[3].reply == Reply(True, "resumed: idle")
    assert went == [] and not sup.sessions and world.sent == []
    assert [p[2] for p in world.pages] == ["the agent's loop failed: RuntimeError: the alarm file couldn't be read "
                                           "(1010); halted (stopped): stopped by lab/STOP: nothing is sent until "
                                           "`ctl resume`"]

    states.clear()
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    world.lie_detector(1005.0, 1030.0)
    sup.ports.alarm.info = flaky(world, sup.ports.alarm.info, [1010.0])
    _run(sup, world, 1050.0)
    assert _seq(states) == ["waiting", "idle", "halted (lie detector)", "idle"] and len(world.pages) == 1
    assert 1030.0 + RESUME_SETTLE_S <= states[-1][0] <= 1030.0 + RESUME_SETTLE_S + TICK_S


def test_start_hunt_cancels_a_park(monkeypatch, states):
    """A hunt asked for while she parks: her park's cancel set at once, the park ends at its next look where she is
    (its reply says so), then the hunt starts."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world)
    t = _run(sup, world, 1100.0, [(1001.0, Park()), (1005.0, Hunt(HuntPolicy(0, 1.0)))])
    assert went[0][1:] == ("PARK", "park", "cancelled") and 1005.0 <= went[0][0] <= 1005.25
    assert t[0].reply == Reply(False, "not parked: cancelled")
    assert t[1].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 1
    assert _seq(states)[1:5] == ["idle", "parking", "idle", "hunting"]


def test_a_hunt_asked_as_a_session_parks_at_its_end_is_refused_and_that_park_goes_on(monkeypatch):
    """The second review of C29 (`tour --loop`'s forward reaches it): a hunt asked for while a session parks her at its
    end is refused at once (SESSION_ENDING), that park going on to its end, never cancelled for it: its time up's park
    (it had been cancelled and the hunt asked queued, so `tour --loop` took the session ending for its own), and a
    safety stop's retreat (decision 4: a page, the nearest safe place, then the session stops; it had ended where she
    was, "cancelled", and the hunt asked started at once, her HP still low). Asked once it's over, it starts. A park of
    the agent's own still gives way to a hunt (test_start_hunt_cancels_a_park)."""
    refused = Reply(False, f"parking: {SESSION_ENDING}")
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 3.0})  # (its time up about 1007: parking till about 1010)
    sup = _agent(world)
    t = _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 0.1))), (1008.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1030.0, Hunt(HuntPolicy(0, 0.1)))])
    assert [w[1:] for w in went][:1] == [("PARK", "park", "there")] and 1009.5 <= went[0][0] <= 1010.5
    assert t[1].reply == refused and t[1].reply.hunt is None and sup.sessions[0].over is Over.TIME_UP
    assert t[2].reply.ok and len(sup.sessions) == 2 and sup.sessions[1].policy.minutes == 0.1

    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)  # (her retreat 2 s from the stop at about 1010)
    sup = _agent(world)
    world.at(1010.0, lambda: setattr(world, "failure", SafetyStop(30.0, 5.0, 10, 100.0)))
    t = _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1010.6, Hunt(HuntPolicy(0, 10.0)))])
    assert sup.sessions[0].over is Over.SAFETY_STOP and len(sup.sessions) == 1
    assert [w[1:] for w in went] == [("SAFETY STOP", "stop", "there")] and t[1].reply == refused
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] > 1010.5]


def test_a_hunts_reply_carries_its_sessions_number_and_one_not_taken_in_time_is_withdrawn(monkeypatch):
    """The second review of C29: a hunt's reply that leaves it standing carries its session's number (Reply.hunt: the
    snapshot's last_hunt `n` at its end, which `ctl hunt --wait` and `tour --loop` follow): its reply once her stack is
    built; the one that says it starts once the game is back (the number it gets then); and the one past the reply's
    time for a hunt whose stack is still being built (live: `_fit_start` waits up to 180 s for a client set right),
    not ok then but standing ("it stands", with no number, had been read as a refusal: the hunt started later, held by
    nothing). A refusal carries none. A hunt not known as running by its reply's time (not taken by the loop yet, or
    taken but its session not made yet) is withdrawn, said: its reply has no number, and it never starts."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 0.1))), (1020.0, Hunt(HuntPolicy(0, 0.1))),
                                  (1022.0, Hunt(HuntPolicy(0, 0.1)))])
    assert [(x.reply.ok, x.reply.hunt) for x in t] == [(True, 1), (True, 2), (False, None)]
    assert t[2].reply.said == "hunting: `ctl stop` first" and sup.last_hunt["n"] == 2

    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    world.at(1010.0, lambda: setattr(world, "minimized", False))
    [ticket] = _run(sup, world, 1060.0, [(1002.0, Hunt(HuntPolicy(0, 0.1)))])
    assert ticket.reply == Reply(True, "the hunt starts once the game is back (the game is minimized)")
    assert ticket.reply.hunt == 1 and sup.last_hunt["n"] == 1

    # Her stack built in 2 s of real time, its reply waited for 0.2 s: it stands, numbered; then it hunts.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    made, replies, threads = sup.session_for, [], []

    def slow_for(policy):
        session = made(policy)
        build = session.build
        session.build = lambda policy: time.sleep(2.0) or build(policy)
        return session
    sup.session_for = slow_for

    def ask():  # (`ctl hunt` from the pipe's thread: its reply waited for there)
        ticket = sup.submit(Hunt(HuntPolicy(0, 0.1)))
        thread = threading.Thread(target=lambda: replies.append(sup.answer(ticket, 0.2)), daemon=True)
        threads.append(thread)
        thread.start()
    world.at(1001.0, ask)
    try:
        _run(sup, world, 1060.0)
    finally:
        for thread in threads:
            thread.join(5.0)
    [reply] = replies
    assert (reply.ok, reply.hunt) == (False, 1)
    assert reply.said == "no answer in 0.2 s (hunting): her stack still being built, the hunt stands"
    assert len(sup.sessions) == 1 and sup.sessions[0].over is Over.TIME_UP and sup.last_hunt["n"] == 1

    # Not taken by the loop by its reply's time, or taken but its session not made yet: withdrawn, never started.
    for case in ("queued", "being made"):
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world)
        replies, tickets = [], []
        if case == "queued":  # (its reply's time over before the loop's next tick)
            world.at(1001.0, lambda sup=sup: replies.append(sup.answer(sup.submit(Hunt(HuntPolicy(0, 1.0))), 0.01)))
        else:
            made = sup.session_for

            def making(policy, made=made, sup=sup, replies=replies, tickets=tickets):
                replies.append(sup.answer(tickets[0], 0.01))
                return made(policy)
            sup.session_for = making
            world.at(1001.0, lambda sup=sup, tickets=tickets: tickets.append(sup.submit(Hunt(HuntPolicy(0, 1.0)))))
        _run(sup, world, 1030.0)
        [reply] = replies
        assert (reply.ok, reply.hunt) == (False, None), case
        assert reply.said.startswith("no answer in 0.01 s (") and reply.said.endswith(
            "): the hunt not started, withdrawn (`ctl hunt` again)"), (case, reply.said)
        assert not [s for s in world.sent if s[1] == "hunt"] and ("session", MAP) not in sup.built, case
        assert sup.last_hunt is None and sup.session is None, case
        assert any("a hunt not started in 0.01 s withdrawn" in line for line in sup.said), case


def test_ctl_park_drives_her_by_the_parks_own_goes_to_a_safe_place(monkeypatch):
    """`ctl park` drives her (behavior.retreat's own `_away`, only its navigator and the place chosen faked): a go to
    the place chosen, then she's there, nothing but its Cancel ending it. (The review of C28: a dead command's
    lab/hunt.json, left by one killed or ended by an error or Ctrl+C, had the park's check for a hunt taking over end
    every park of the agent's at its first go, "a hunt took over", nothing sent; both went in S1.)"""
    world = World()
    look = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=5), x=0.0, y=0.0), confidence=0.99,
                           t=0.0, monsters=[], mode="ground")

    def go(*a, **k):
        world.send("park: a go")
        world.sleep(1.0)
        look.where.platform.id = 27  # (she's on it)
        return SimpleNamespace(result="arrived", short="")
    nav = SimpleNamespace(mover=SimpleNamespace(locate=lambda **kw: look, off_rope=lambda s: look),
                          model=SimpleNamespace(ropes=[]), go=go, _onto_platform=lambda s: s)
    places = [Place(9, 5.0, "a safe platform", 3.0), Place(27, 0.0, "here: a safe platform", 0.0)]
    monkeypatch.setattr(retreat, "Navigator", lambda *a, **k: nav)
    monkeypatch.setattr(retreat, "sure_look", lambda nav: look)
    monkeypatch.setattr(retreat, "park_place", lambda h, nav, s, hang=True: places.pop(0))
    monkeypatch.setattr(retreat.telemetry, "emit", lambda *a, **k: None)
    said = []

    def idle(map_id):
        actions = SimpleNamespace(moves_only=lambda: SimpleNamespace(hold_back=lambda events: None, before_play=None))
        return SimpleNamespace(log=said.append, clock=world, memory=None, drops=object(), ledger=object(),
                               ocr_warm=None, model=None, danger=None, actions=actions,
                               senses=SimpleNamespace(waits=[], listeners=[], checks=[], glance_checks=[]))
    sup = Supervisor(world.ports(), log=said.append, build=idle, map_id=MAP)
    [ticket] = _run(sup, world, 1030.0, [(1001.0, Park())])
    assert sup.last_outcome.outcome == "arrived" and sup.last_outcome.there and ticket.reply.ok
    assert "park: a go" in [what for _, what in world.sent] and sup.wanted_park is None


def test_one_hunt_at_a_time_none_starts_after_the_first_is_over(monkeypatch, states):
    """One hunt at a time: a `ctl hunt` asked for while another hasn't started yet (two in one tick; asked again while
    her idle hunter is built, the loop busy in it, or while the first ends her park; waiting for the game) is refused
    at once (ONE_HUNT), and one that got in the loop's queue as the first was being made is dropped as it starts, so
    none starts after the first is over, whatever ended it: `ctl stop` (the person's last word) or a safety stop
    (decision 4: no resume)."""
    def slow_build(sup, world):  # (hunter_for's start, live: her keys, the perception client, her eyes: seconds)
        made = sup.build
        sup.build = lambda map_id: world.sleep(6.0) or made(map_id)

    def asked_again(sup, world):  # (as the first is made: from the pipe's thread, the session not known yet)
        made = sup.session_for

        def session_for(policy):
            seconds.append(sup.submit(Hunt(HuntPolicy(0, 10.0))))
            return made(policy)
        sup.session_for = session_for

    hunt = Hunt(HuntPolicy(0, 10.0))
    cases = {  # (what's posted, when its hunt ends: a stop, or the safety stop's; the park's s; set up)
        "twice in a tick": ([(1000.8, hunt), (1000.9, hunt), (1020.0, Stop())], 1020.0, 2.0, None),
        "a safety stop": ([(1000.8, hunt), (1000.9, hunt)], 1015.0, 2.0, None),
        "while she parks": ([(1001.0, Park()), (1005.0, hunt), (1005.1, hunt), (1030.0, Stop())], 1030.0, 30.0, None),
        "while her idle hunter is built": ([(1001.0, hunt), (1004.0, hunt), (1030.0, Stop())], 1030.0, 2.0,
                                           slow_build),
        "as it's made": ([(1001.0, hunt), (1030.0, Stop())], 1030.0, 2.0, asked_again)}
    for case, (posts, ends, park_s, setup) in cases.items():
        states.clear()
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world, took={"park": park_s})
        sup = _agent(world)
        seconds = []
        if setup is not None:
            setup(sup, world)
        if case == "a safety stop":
            world.at(ends, lambda world=world: setattr(world, "failure", SafetyStop(30.0, 5.0, 10, 100.0)))
        t = _run(sup, world, 1100.0, posts)
        hunts = [x for x in t + seconds if isinstance(x.cmd, Hunt)]
        assert [x.reply.ok for x in hunts] == [True, False] and hunts[1].reply.said == ONE_HUNT, (case, t)
        assert len(sup.sessions) == 1, case
        over = sup.sessions[0].over
        assert over is (Over.SAFETY_STOP if case == "a safety stop" else Over.STOPPED), (case, over)
        assert not [s for s in world.sent if s[1] == "hunt" and s[0] > ends + 0.5], case

    # Waiting for the game: one asked for already, the second refused; once the game is back, one hunt.
    states.clear()
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.minimized = True
    world.at(1010.0, lambda: setattr(world, "minimized", False))
    t = _run(sup, world, 1100.0, [(1002.0, Hunt(HuntPolicy(0, 1.0))), (1003.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply.ok and t[1].reply == Reply(False, ONE_HUNT) and len(sup.sessions) == 1


def test_nothing_is_sent_while_halted(monkeypatch, states):
    """Invariant 1: halted (on the Lie Detector with no hunt, the Truth Booth, an error, stopped by hand), nothing sends
    input: no plan, no retreat or park, no feature's tick; a park or a hunt asked for is refused, a stop answered, a
    park asked by the guard dropped (said)."""
    import test_session
    cases = {
        "halted (lie detector)": lambda world, sup: world.lie_detector(1003.0, None),
        "halted (truth booth)": lambda world, sup: world.lie_detector(1003.0, None,
                                                                     forms=("mini-game notice", "truth booth")),
        "halted (stopped)": lambda world, sup: world.at(1003.0, lambda: sup.submit(HardStop("lab/STOP"))),
        "halted (error)": lambda world, sup: (
            world.at(1003.0, lambda: sup.submit(Hunt(HuntPolicy(0, 10.0)))),
            world.at(1010.0, lambda: setattr(world, "failure", test_session._raised_in(
                "gamelab.control.navigator", ValueError("no move"))))),
    }
    for entry, make in cases.items():
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, there=False)
        feature = Feature(world)
        sup = _with(feature, _agent(world, features=[feature], by_hand=lambda: True))
        make(world, sup)
        for at in (1040.0, 1045.0):
            world.at(at, lambda: sup.request_park("the guard"))
        posts = [(1041.0, Stop())] + ([] if entry == "halted (error)" else [(1042.0, Hunt(HuntPolicy(0, 1.0))),
                                                                            (1043.0, Park())])
        t = _run(sup, world, 1060.0, posts)
        (begin, end), = _spans(states, entry, 1060.0)
        assert begin < 1040.0 and end == 1060.0, (entry, states)
        assert not [s for s in world.sent if begin < s[0] <= end], (entry, world.sent)
        assert not [w for w in went if begin < w[0] <= end] and not [k for k in feature.ticks if begin < k[0] <= end]
        assert all(ticket.answered and ticket.reply.ok for ticket in t[:1]), entry
        assert all(ticket.answered and not ticket.reply.ok for ticket in t[1:]), entry
        assert any(line.startswith("agent: the park the guard asked for not made (halted") for line in sup.said), entry


def test_features_tick_only_idle_or_waiting_without_alarm_or_hold(monkeypatch, states):
    """Invariant 5: the features tick IDLE or WAITING alone, never while a hunt or a park of the agent's own runs,
    never with the alarm up or halted, never held by a hard stop; one whose tick fails is said once and the others
    still tick."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    feature = Feature(world)

    class Broken:
        def tick(self, now):
            raise RuntimeError("no state")
    sup = _with(feature, _agent(world, features=[Broken(), feature], by_hand=lambda: True))
    world.present = False
    world.at(1003.0, lambda: setattr(world, "present", True))
    world.lie_detector(1080.0, 1090.0)
    _run(sup, world, 1150.0, [(1005.0, Hunt(HuntPolicy(0, 1.0))), (1100.0, Park()), (1110.0, HardStop("lab/STOP")),
                              (1120.0, Resume())])
    assert {state for _, state, _ in feature.ticks} == {"waiting", "idle"}
    assert not [tick for tick in feature.ticks if tick[2]]  # (never with the alarm up)
    for entry in ("hunting", "parking", "halted (lie detector)", "halted (stopped)"):
        spans = _spans(states, entry, 1150.0)
        assert spans, entry
        for begin, end in spans:
            assert not [tick for tick in feature.ticks if begin <= tick[0] < end], entry
    assert [tick for tick in feature.ticks if tick[0] < 1003.0] and [tick for tick in feature.ticks if tick[0] > 1125.0]
    assert sum(line.startswith("agent: a feature's tick failed (RuntimeError: no state)") for line in sup.said) == 1


def test_a_lie_detector_warning_while_idle_retreats_unless_played_by_hand(monkeypatch, states):
    """The Lie Detector seen with no hunt running: her retreat within her window (the alarm file's; RETREATING, through
    the one end handler) with her idle hunter, the game in front and nobody playing her; then HALTED on it, and at its
    clear IDLE again, no park wanted (she got there). Played by hand, the game behind, whether she's played not known,
    or no idle hunter: she stays, nothing sent, said why."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1010.0, 1030.0)
    _run(sup, world, 1050.0)
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")]
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle"]
    assert sup.last_outcome.by == "the Lie Detector" and sup.wanted_park is None
    assert "LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first" in sup.said
    for kw, front, why in (({"by_hand": lambda: True}, True, "someone's playing her"),
                           ({"by_hand": None}, True, "whether someone's playing her isn't known"),
                           ({"by_hand": lambda: None}, True, NOT_KNOWN),
                           ({"build": False}, True, "no idle hunter to drive her with"),
                           ({}, False, "the game isn't in front")):
        _grinds(monkeypatch, world := World())
        worlds.append(world)
        went = _moves(monkeypatch, world)
        sup = _agent(world, **kw)
        world.front = front
        world.lie_detector(1010.0, 1030.0)
        _run(sup, world, 1050.0)
        assert went == [] and world.sent == [], why
        assert f"agent: the Lie Detector, no hunt running: she stays where she is, nothing sent ({why})" in sup.said


def test_in_its_settle_after_the_clear_the_agent_says_the_alarm_has_cleared(monkeypatch, states):
    """The Lie Detector's alarm cleared with no session: the agent stays halted on it till RESUME_SETTLE_S (and a test
    never seen in its cycle) are waited out, nothing moving her, and what it says meanwhile is that the alarm has
    cleared, not that it's up: its status's why, a hunt or a park asked for (refused), `ctl stop` and `ctl resume`.
    Up again in the settle, it says so again. With the alarm up, the alarm's words. (They had said the alarm was up
    all through the settle.)"""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1010.0, 1030.0)
    world.lie_detector(1031.6, 1040.0, shown=0.0)  # (up again before the settle's end, 1032.0; its test seen)
    whys = []
    for at in (1020.0, 1030.6, 1031.8):
        world.at(at, lambda: whys.append(sup.snapshot().why))
    t = _run(sup, world, 1050.0, [(1020.1, Hunt(HuntPolicy(0, 10.0))), (1030.6, Hunt(HuntPolicy(0, 10.0))),
                                  (1030.61, Park()), (1030.62, Stop()), (1030.63, Resume())])
    assert whys == [ALARM_UP, ALARM_CLEARED, ALARM_UP]
    assert [ticket.reply for ticket in t] == [
        Reply(False, ALARM_UP), Reply(False, ALARM_CLEARED), Reply(False, ALARM_CLEARED),
        Reply(True, f"no hunt is running; {ALARM_CLEARED}"),
        Reply(False, "the Lie Detector's alarm has cleared: it goes on by itself, shortly")]
    assert not sup.sessions and _seq(states)[-2:] == ["halted (lie detector)", "idle"]


def test_a_session_over_in_its_wait_once_the_alarm_cleared_says_so_till_idle(monkeypatch, states):
    """The settle after a clear once a session's wait on the Lie Detector ended it (resume off; under the shortest
    segment left; `ctl stop` in the session's own settle): HALTED on the cycle the agent took from it (`_take_cycle`)
    till RESUME_SETTLE_S from the clear, and what it says all that time is that the alarm has cleared, not that it's
    up: its status's why, a hunt asked for (refused), and the `ctl stop` that ended it, answered at its end; then IDLE.
    (Its why said the alarm was up, and so did that stop's reply: "nothing moves her with its alarm up".)"""
    for policy, stop, over in ((HuntPolicy(0, 10.0, resume=False), [], Over.LIE_DETECTOR),
                               (HuntPolicy(0, 1.2), [], Over.TIME_UP),
                               (HuntPolicy(0, 10.0), [(1050.6, Stop())], Over.STOPPED)):
        states.clear()
        _grinds(monkeypatch, world := World())
        _moves(monkeypatch, world)
        sup = _agent(world)
        world.lie_detector(1031.0, 1050.0)
        seen = []
        for at in (1051.0, 1051.5, 1051.9, 1052.6):
            world.at(at, lambda: seen.append((sup.state.value, sup.snapshot().why)))
        t = _run(sup, world, 1060.0, [(1001.0, Hunt(policy)), *stop, (1051.2, Hunt(HuntPolicy(0, 10.0)))])
        assert len(sup.sessions) == 1 and sup.sessions[0].over is over and sup.sessions[0].resumes == 0
        assert seen == [("halted", ALARM_CLEARED)] * 3 + [("idle", None)], (policy, seen)
        assert t[-1].reply == Reply(False, ALARM_CLEARED), policy
        if stop:
            assert t[1].reply == Reply(True, "the hunt is over (stopped while it waited on the Lie Detector); "
                                             + ALARM_CLEARED)
        assert _seq(states)[-3:] == ["retreating", "halted (lie detector)", "idle"], policy


def test_the_lie_detector_while_she_parks_is_followed_by_her_retreat_from_it(monkeypatch, states):
    """[SUP]'s PARKING row: the Lie Detector's alarm come up while she parks ends her park at its next plan (the player
    takes a park's plans all through the alarm's window, as her retreat's: without that, the park went on for its own
    place, however far, till the window's end cut it, and her retreat from the Lie Detector came too late), and her
    retreat from it follows at once, with what's left of her window (RETREATING, through the one end handler), with no
    check that nobody plays her (she was being driven), then HALTED on it: after a park of the agent's own (`ctl
    park`), a session's last (its time up), the retreat of a hunt's `ctl stop`, and the urgent park after a hunt that
    failed (the alarm first: no HALTED(ERROR), no "She can't park"); the session's records both. Come up as her park
    ended (in its pages' flush, past its last look at the alarm): her retreat from it all the same. Come up before a
    park moved her (blocked: nothing sent), and after a park stopped by hand (`ctl stop`): none without the checks of
    the agent's idle retreat (played by hand here): HALTED on it, nothing sent."""
    import test_session
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    stop = (1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())
    for posts, failed_at, alarm_at, seq, label in (
            ([(1001.0, Park())], None, 1005.0, ["parking"], "PARK"),
            ([(1001.0, Hunt(HuntPolicy(0, 1.0)))], None, 1065.0, ["hunting", "parking"], "PARK"),
            (stop, None, 1013.0, ["hunting", "parking"], "STOP ASKED"),
            ([(1001.0, Hunt(HuntPolicy(0, 10.0)))], 1011.0, 1015.0, ["hunting", "parking"], "PARK")):
        states.clear()
        _grinds(monkeypatch, world := World())
        worlds.append(world)
        went = _moves(monkeypatch, world, took={"park": 30.0})
        sup = _agent(world, by_hand=lambda: True)  # (played by hand or not: not asked)
        if failed_at is not None:
            world.at(failed_at, lambda world=world: setattr(world, "failure", test_session._raised_in(
                "gamelab.localization.senses", ValueError("no dot"))))
        world.lie_detector(alarm_at, alarm_at + 25.0)
        t = _run(sup, world, alarm_at + 45.0, posts)
        assert [w[1:] for w in went] == [(label, "park", "stopped"), ("LIE DETECTOR", "lie_detector", "there")]
        assert alarm_at <= went[0][0] <= alarm_at + 0.25, went  # (her park ended at its next plan ...)
        assert not [s for s in world.sent if s[1] == "park" and s[0] > alarm_at]
        assert world.began[-1][0] == "lie_detector" and world.began[-1][1] <= 0.5  # (... hers with 8.5 s of her 9)
        assert _seq(states) == ["waiting", "idle", *seq, "retreating", "halted (lie detector)", "idle"]
        assert "LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first" in sup.said
        assert sup.last_outcome.by == "the Lie Detector" and sup.wanted_park is None
        assert [p[1] for p in world.pages] == ([] if failed_at is None else ["MapleStory: the hunt failed"])
        said = ("not parked: stopped: the Lie Detector alarm is up; then her retreat from the Lie Detector: "
                + WENT.said())
        if isinstance(posts[0][1], Park):
            assert t[0].reply == Reply(False, said)
        if posts is stop:
            assert t[1].reply == Reply(False, said)
            assert [r["for"] for r in sup.sessions[0].retreats] == ["`ctl stop`", "the Lie Detector"]

    def alarm_now(world):  # (the alarm up at this very moment, for 20 s, once)
        if world.alarm_at is None:
            world.lie_detector(world.t, world.t + 20.0)
            world.sleep(0.0)

    # Come up as her park ended (in its pages' flush, past its last look at the alarm): `_alarm_came`, as from PARKING.
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    sup.ports.notifier.flush = lambda timeout=None, world=world: alarm_now(world) or True
    t = _run(sup, world, 1050.0, [(1001.0, Park())])
    assert [w[1:] for w in went] == [("PARK", "park", "there"), ("LIE DETECTOR", "lie_detector", "there")]
    assert t[0].reply == Reply(True, WENT.said())
    assert _seq(states) == ["waiting", "idle", "parking", "retreating", "halted (lie detector)", "idle"]
    assert "agent: the Lie Detector's alarm came while she parked: her retreat from it" in sup.said

    # Come up before the urgent park after a failure moved her (with its page): blocked, nothing sent, so the idle
    # retreat's checks (played by hand: none); HALTED on it, no HALTED(ERROR).
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world, by_hand=lambda: True)
    world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.localization.senses",
                                                                               ValueError("no dot"))))
    sup.ports.notifier.page = lambda *a, world=world, page=sup.ports.notifier.page: (page(*a), alarm_now(world))
    _run(sup, world, 1050.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert went == [] and not [s for s in world.sent if s[0] >= 1011.0]
    assert sup.last_outcome.outcome == "blocked: the Lie Detector alarm is up: nothing moves her"
    assert _seq(states) == ["waiting", "idle", "hunting", "parking", "halted (lie detector)", "idle"]
    assert "agent: the Lie Detector, no hunt running: she stays where she is, nothing sent (someone's playing her)" \
           in sup.said

    # Her park stopped by hand (`ctl stop`) as the alarm comes: no retreat of the agent's own after it.
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world)
    world.lie_detector(1005.0, 1030.0)
    t = _run(sup, world, 1050.0, [(1001.0, Park()), (1004.9, Stop())])
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")] and not [s for s in world.sent if s[0] >= 1005.0]
    assert _seq(states) == ["waiting", "idle", "parking", "halted (lie detector)", "idle"]


def test_idle_and_played_by_hand_a_cleared_lie_detector_sends_nothing(monkeypatch, states):
    """Change 1: idle, played by hand, the Lie Detector comes and goes: no retreat, nothing sent at all, HALTED on it,
    and at its clear (RESUME_SETTLE_S on) no park of the agent's own but a park wanted for the guard (WantedPark "after
    the Lie Detector", by "lie detector"), which decides by its mode and its by-hand check; the features tick with it
    from then on."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature], by_hand=lambda: True))
    seen = []
    tick = feature.tick
    feature.tick = lambda now: (tick(now), seen.append((now, sup.wanted_park)))
    world.lie_detector(1010.0, 1030.0)
    _run(sup, world, 1050.0)
    assert went == [] and world.sent == [] and world.cuts == [] and world.pages == []
    assert _seq(states) == ["waiting", "idle", "halted (lie detector)", "idle"]
    idle_again = states[-1][0]
    assert 1030.0 + RESUME_SETTLE_S <= idle_again <= 1030.0 + RESUME_SETTLE_S + TICK_S
    want = WantedPark("after the Lie Detector", False, EPOCH + idle_again, "lie detector")
    assert sup.wanted_park == want
    after = [w for now, w in seen if now >= idle_again]
    assert after and all(w == want for w in after)


def test_a_session_that_cannot_resume_leaves_the_guard_a_wanted_park_not_a_park(monkeypatch, states):
    """Change 1 at a session's end: resume off, its Lie Detector cleared, the session over (Over.LIE_DETECTOR) with no
    park of the agent's own: her retreat short of a safe place, a park wanted for the guard (by "lie detector") and
    nothing more sent; IDLE, the features ticking with it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    world.lie_detector(1031.0, 1050.0)
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0, resume=False)))])
    assert sup.sessions[0].over is Over.LIE_DETECTOR
    assert [w[2] for w in went] == ["lie_detector"]  # (no park after it)
    want = sup.wanted_park
    assert (want.why, want.urgent, want.by) == ("after the Lie Detector", False, "lie detector")
    assert not [s for s in world.sent if s[0] > went[0][0]]
    assert _seq(states)[-1] == "idle" and [tick for tick in feature.ticks if tick[0] > 1050.0]


def test_stop_while_parking_cancels_the_park_at_its_next_look_and_stands_the_guard_down(monkeypatch, states):
    """Change 2: `ctl stop` while she parks (the guard's park here): the park's cancel set and its plans cut at once,
    the park ends at its next look where she is, the guard stood down once it's over (on_stood_down: the guard's
    episode not pending, so it starts no park again), IDLE; the reply says so, not ok."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    feature = Feature(world, ask=1002.0)
    sup = _with(feature, _agent(world, features=[feature]))
    t = _run(sup, world, 1050.0, [(1006.0, Stop())])
    assert world.cuts == [1006.0] and len(went) == 1
    assert went[0][1:] == ("PARK", "park", "cancelled") and 1006.0 <= went[0][0] <= 1006.25
    assert t[0].reply == Reply(False, "the park was stopped where she is: not parked: cancelled")
    stood = [h for h in feature.hooks if h[0] == "on_stood_down"]
    assert len(stood) == 1 and stood[0][2] == "ctl stop" and stood[0][1] >= went[0][0]
    assert _seq(states) == ["waiting", "idle", "parking", "idle"] and sup.last_outcome.by == "the guard"


def test_stop_while_retreating_ends_the_retreat_and_halts_with_no_resume(monkeypatch, states):
    """Change 2: `ctl stop` while she retreats from the Lie Detector: the retreat's cancel set (nothing cut: the alarm
    is up), the retreat ends at her next look where she is, and a session is over (Over.STOPPED), no resume though its
    alarm clears; HALTED on it until then, a park wanted after it. With no hunt running, the same."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1045.0)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1033.0, Stop())])
    assert went[0][1:] == ("LIE DETECTOR", "lie_detector", "cancelled") and 1033.0 <= went[0][0] <= 1033.25
    assert world.cuts == [] and len(went) == 1
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert t[1].reply == Reply(False, "her retreat from the Lie Detector was stopped where she is: not parked: "
                                      "cancelled")
    assert _seq(states)[-4:] == ["hunting", "retreating", "halted (lie detector)", "idle"]
    assert sup.wanted_park.by == "lie detector"

    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1010.0, 1030.0)
    t = _run(sup, world, 1050.0, [(1012.0, Stop())])
    assert went[0][1:] == ("LIE DETECTOR", "lie_detector", "cancelled") and world.cuts == []
    assert t[0].reply.said.startswith("her retreat from the Lie Detector was stopped where she is")
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle"]


def test_a_hard_stop_cuts_everything_ends_the_session_and_sends_nothing_until_resume(monkeypatch, states):
    """Change 3: the hard stop (`ctl stop --now`; the agent process's HardStop) in any state: every plan cut at once,
    the alarm up too; the running hunt's session over (Over.STOPPED: no park, no resume, none wanted), her retreat or
    park cancelled at her next look; HALTED(STOPPED), where nothing is sent, the features don't tick, a hunt and a
    park are refused and a park asked by the guard dropped, the alarm's clear changing nothing, until `ctl resume`."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    world.at(1025.0, lambda: sup.request_park("the guard"))
    t = _run(sup, world, 1080.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop(now=True, by="ctl stop --now")),
                                  (1020.0, Hunt(HuntPolicy(0, 1.0))), (1021.0, Park()), (1030.0, Resume()),
                                  (1035.0, Hunt(HuntPolicy(0, 0.5)))])
    assert world.cuts == [1011.0] and world.pages == []
    first = sup.sessions[0]
    assert first.over is Over.STOPPED and first.stop.now and first.resumes == 0
    assert t[1].reply == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is "
                                     "sent until `ctl resume`")
    assert t[2].reply == Reply(False, BY_HAND) and t[3].reply == Reply(False, BY_HAND)
    (begin, end), = _spans(states, "halted (stopped)", 1080.0)
    assert 1011.0 <= begin <= 1011.5 and 1030.0 <= end <= 1030.5
    assert not [w for w in went if w[0] < 1035.0]
    assert not [s for s in world.sent if 1011.5 <= s[0] < end] and not [k for k in feature.ticks if begin <= k[0] < end]
    assert t[4].reply == Reply(True, "resumed: idle") and t[5].reply.ok and len(sup.sessions) == 2
    assert any(line.startswith("agent: the park the guard asked for not made (halted (stopped): stopped by ctl stop "
                               "--now") for line in sup.said)

    # The alarm up, her retreat running: cut all the same, the retreat cancelled, HALTED(STOPPED), not on the alarm.
    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    sup = _agent(world)
    world.lie_detector(1031.0, 1045.0)
    _run(sup, world, 1080.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1033.0, HardStop("lab/STOP"))])
    assert world.cuts == [1033.0] and went[0][1:] == ("LIE DETECTOR", "lie_detector", "cancelled")
    assert sup.sessions[0].over is Over.STOPPED and _seq(states)[-1] == "halted (stopped)"

    # A park of the agent's own: cancelled, HALTED(STOPPED).
    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world)
    _run(sup, world, 1060.0, [(1001.0, Park()), (1005.0, Stop(now=True))])
    assert world.cuts == [1005.0] and went[0][1:] == ("PARK", "park", "cancelled")
    assert _seq(states) == ["waiting", "idle", "parking", "halted (stopped)"]


def test_a_hard_stop_overtakes_every_command_posted_before_it(monkeypatch, states):
    """A hard stop answers what was posted before it and still waits for the loop as overtaken (not ok), and drops it:
    a `ctl resume` posted while she hunted (the loop busy with the session) doesn't undo it (answered at once, nothing
    to resume: the audit of S1, `_resume_posted`; it had waited in the queue), so HALTED(STOPPED) holds, nothing sent
    and no park made though the guard asks for one, until a `ctl resume` posted after it; a hunt asked for as she
    parked is dropped with it; and the agent process's HardStop a moment after a `ctl resume` not taken yet (posted
    halted: queued) keeps her held."""
    overtaken = "overtaken by the hard stop ({}): nothing is sent until `ctl resume`"
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world, ask=1040.0)
    sup = _with(feature, _agent(world, features=[feature]))
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1010.0, Resume()),
                                  (1020.0, Stop(now=True, by="ctl stop --now")), (1070.0, Resume())])
    assert t[1].reply == Reply(True, "nothing to resume (hunting)")
    (begin, end), = _spans(states, "halted (stopped)", 1100.0)
    assert 1020.0 <= begin <= 1020.25 and 1070.0 <= end <= 1070.25
    assert not [w for w in went if w[0] < end] and not [s for s in world.sent if begin < s[0] < end]
    assert t[3].reply == Reply(True, "resumed: idle") and [w[1:] for w in went] == [("PARK", "park", "there")]

    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world)
    t = _run(sup, world, 1040.0, [(1001.0, Park()), (1003.0, Hunt(HuntPolicy(0, 1.0))), (1003.1, HardStop("lab/STOP")),
                                  (1010.05, Resume()), (1010.1, HardStop("lab/STOP"))])
    assert t[1].reply == Reply(False, overtaken.format("lab/STOP")) and not sup.sessions
    assert t[3].reply == Reply(False, overtaken.format("lab/STOP"))
    assert _seq(states) == ["waiting", "idle", "parking", "idle", "halted (stopped)"]
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")] and not [s for s in world.sent if s[0] >= 1003.0]


@pytest.mark.parametrize("quit_", ["ctl stop --quit", "run --restart", "run --restart taken as a quit"])
def test_a_quit_a_hard_stop_overtakes_is_taken_no_more_by_the_supervisor(monkeypatch, states, quit_):
    """The minor of run I's hand-off: `ctl stop --quit` (or `run --restart`, its own or taken as a quit: its new agent
    on another map) posted idle (1002.1, queued for the loop) and a hard stop posted before the loop took it (1002.2):
    the quit answered as overtaken, dropped. It left the quit taken all the same (`_quit_at`, `_restarting`, `_first`),
    so after `ctl resume` (1010: idle) the Supervisor refused every `ctl hunt` as for a quit under way. Now the quit is
    taken no more (`_quit_dropped`): the hunt asked at 1020 starts, nothing of a quit said of it. (The live agent ends
    all the same, as the quit asked: agent.main asks for its end once the quit's reply is in, OVERTAKEN among it, and
    refuses every command but a hard stop from then, "the agent is stopping": the review of cf1c4bfc.)"""
    cmd = {"ctl stop --quit": Stop(quit=True), "run --restart": RESTART,
           "run --restart taken as a quit": dataclasses.replace(RESTART, next_map=OTHER)}[quit_]
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    seen = []
    world.at(1015.0, lambda: seen.append((sup.snapshot().quit, sup.stopping(), sup._restarting, sup._first)))
    t = _run(sup, world, 1100.0, [(1002.1, cmd), (1002.2, Stop(now=True, by="ctl stop --now")), (1010.0, Resume()),
                                  (1020.0, Hunt(HuntPolicy(0, 1.0)))])
    assert t[0].reply == Reply(False, f"{OVERTAKEN} (ctl stop --now): nothing is sent until `ctl resume`"), quit_
    assert t[2].reply == Reply(True, "resumed: idle")
    assert t[3].reply.ok and len(sup.sessions) == 1 and "hunting" in _seq(states), (quit_, t[3].reply)
    assert seen == [(None, None, False, None)]


def test_a_hard_stop_overtaking_a_quit_queued_behind_one_waiting_leaves_that_ones_words(monkeypatch, states):
    """The review of cf1c4bfc (`_quit_dropped`'s return while another quit waits, a path untested): `run --restart`
    taken as a quit (its new agent on another map: she parks first, then the agent ends) waiting for the game (1002:
    behind, Windows telling nothing of the foreground's changes, so nothing brings it forward), a `ctl stop --quit`
    queued for the loop behind it (1003: a race live, one posted as a park's end hands a quit its wait again,
    `_quit_after`, before the loop takes it), and a hard stop (1004) overtaking that one: the one waiting is the hard
    stop's to answer (`_halt_stopped`), in its words: not parked, and that the new agent won't park her and why
    (WONT_PARK), as it's taken still, not "nothing watches her until the agent starts again", the words of a quit taken
    no more."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.front = False
    queued = []

    def race():  # (a quit queued behind the one waiting, as `_quit_after` hands that one its wait again)
        with sup._lock:
            assert sup._quitting is not None and not sup._queue
            queued.append(Ticket(Stop(quit=True)))
            sup._queue.append(queued[-1])
    world.at(1003.0, race)
    t = _run(sup, world, 1100.0, [(1002.0, dataclasses.replace(RESTART, next_map=OTHER)),
                                  (1004.0, Stop(now=True, by="ctl stop --now"))])
    assert queued[0].reply == Reply(False, f"{OVERTAKEN} (ctl stop --now): nothing is sent until `ctl resume`")
    said = t[0].reply.said
    assert not t[0].reply.ok and said.startswith("not parked: stopped by ctl stop --now: every plan cut"), said
    assert f"{WONT_PARK} (" in said and "nothing watches her" not in said, said


def test_a_hard_stop_overtaking_a_quit_queued_behind_one_at_a_hunts_end_leaves_that_ones_words(monkeypatch, states):
    """The review of 27904200 (`_quit_dropped`'s return while another quit waits at an activity's end, `_end_tickets`, a
    path untested): `run --restart` taken as a quit (its new agent on another map: she parks first) posted as she
    hunts (1011), her hunt's stop for it waiting at her look for the game (minimized from 1010, nothing brings it
    forward: Windows tells nothing of the foreground's changes), its ticket at that hunt's end; a `ctl stop --quit`
    queued for the loop behind it (1015: a race live) and a hard stop (1016) overtaking that one: the one at the hunt's
    end is answered there in its own words, not parked, and that the new agent won't park her and why (WONT_PARK), as
    it's taken still, not "nothing watches her until the agent starts again", the words of a quit taken no more."""
    _grinds(monkeypatch, world := World(), stop_waits=True)
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1010.0, lambda: setattr(world, "minimized", True))
    queued = []

    def race():  # (a quit queued for the loop as one waits at the hunt's end)
        with sup._lock:
            assert any(getattr(ticket.cmd, "quit", False) for ticket, _ in sup._end_tickets) and not sup._queue
            queued.append(Ticket(Stop(quit=True)))
            sup._queue.append(queued[-1])
    world.at(1015.0, race)
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))),
                                  (1011.0, dataclasses.replace(RESTART, next_map=OTHER)),
                                  (1016.0, Stop(now=True, by="ctl stop --now"))])
    assert queued[0].reply == Reply(False, f"{OVERTAKEN} (ctl stop --now): nothing is sent until `ctl resume`")
    said = t[1].reply.said
    assert not t[1].reply.ok and f"{WONT_PARK} (it will watch map {OTHER}, not map {MAP}, where she is)" in said, said
    assert "nothing watches her" not in said and sup.sessions[0].over is Over.STOPPED, said


@pytest.mark.parametrize("second", ["ctl stop --quit", "run --restart"])
def test_a_hard_stop_as_the_loop_takes_a_quit_drops_none_of_it(monkeypatch, states, second):
    """The review of 130aef25 (`_quit_dropped`, the minor of run I's hand-off's fix): `_on_quit` takes a quit in two
    holds of the lock, its taking (`_took_quit`), then its wait's making (`_quitting`); a hard stop landing between them
    (another thread's), a second quit queued behind the first (`ctl stop --quit`, or `run --restart`), overtook that one
    and found no quit waiting, so it dropped the quit being taken (`_quit_at` None): its wait's making raised
    TypeError, the agent HALTED(ERROR) and paged "the agent failed" as critical, and that quit was never answered. Now
    a quit being taken is one waiting (`_taking_quit`): nothing of it dropped, its wait made, the hard stop answering it
    as any quit waiting (`_halt_stopped`: not parked, stopped). Both posted idle at 1002.1, the hard stop submitted
    right as the loop's `_took_quit` for the first returns (its hold an RLock: the state as after it's let go)."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    real, fired = Supervisor._took_quit, []

    def took(self, restart=False):
        real(self, restart)
        if not fired and sys._getframe(1).f_code.co_name == "_on_quit":  # (the loop's taking of the first)
            fired.append(self.submit(Stop(now=True, by="ctl stop --now")))
    monkeypatch.setattr(Supervisor, "_took_quit", took)
    cmd = RESTART if second == "run --restart" else Stop(quit=True)
    t = _run(sup, world, 1100.0, [(1002.1, Stop(quit=True)), (1002.1, cmd)])
    assert len(fired) == 1 and fired[0].reply is not None and fired[0].reply.ok, fired
    assert t[1].reply == Reply(False, f"{OVERTAKEN} (ctl stop --now): nothing is sent until `ctl resume`")
    said = t[0].reply.said if t[0].reply is not None else None
    assert said is not None and said.startswith("not parked: stopped by ctl stop --now: every plan cut"), said
    assert "halted (error)" not in _seq(states) and _seq(states)[-1] == "halted (stopped)", states
    assert not [p for p in world.pages if p[1] == "MapleStory: the agent failed"]


def test_a_hard_stop_while_a_hunt_is_built_runs_no_segment(monkeypatch, states):
    """A hard stop asked while a hunt's stack is being built (agent.build.hunter_for's start: seconds, live): the
    session over (Over.STOPPED) with no segment run, `ctl hunt` told it ended before it started (not that it hunts),
    HALTED(STOPPED), nothing sent after the cut, no park wanted after it (owner question 73: a hard stop ends with no
    park; the review of C22 found one left, "not parked: stopped now", for the guard to make at `ctl resume`). Asked
    before its build, the session known (as the PC is kept awake for it): none is built (its start's keys, live: the
    size fix's Alt+Enter, the chat box's, the stat window's), the same."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    made = sup.session_for

    def session_for(policy):
        session = made(policy)
        build = session.build

        def slow(policy):  # (its start's reads and keys: 2 s)
            world.sleep(2.0)
            return build(policy)
        session.build = slow
        return session
    sup.session_for = session_for
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1001.6, Stop(now=True))])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.segments == [] and world.sent == [] and went == []
    assert t[0].reply == Reply(False, "the hunt ended before it started (stopped)")
    assert world.cuts == [1001.6] and _seq(states)[-1] == "halted (stopped)"
    assert sup.wanted_park is None
    assert "session: stopped now (ctl stop --now) before its first segment: no park, no resume" in sup.said

    states.clear()
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    made, keep = sup.session_for, sup.ports.desktop.keep_awake

    def keys_first(policy):  # (hunter_for's start, live: its keys before her stack is there)
        session = made(policy)
        build = session.build
        session.build = lambda policy: world.send("the stat window's key") or build(policy)
        return session
    sup.session_for = keys_first

    def keep_awake(on):  # (the session known, its build next: the hard stop asked now)
        if on:
            sup.submit(Stop(now=True))
        return keep(on)
    sup.ports.desktop.keep_awake = keep_awake
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    assert session.over is Over.STOPPED and session.hunter is None and sup.built == [("idle", MAP)]
    assert world.sent == [] and went == [] and world.cuts == [1001.0] and _seq(states)[-1] == "halted (stopped)"
    assert t[0].reply == Reply(False, "the hunt ended before it started (stopped)")


def test_a_hard_stop_as_the_agent_ends_still_cuts_every_plan(monkeypatch, states):
    """The agent's end asked (shutdown: Ctrl+C, Windows' session ending) while her retreat from the Lie Detector runs,
    then `ctl stop --now` (stop-player, the Keeper's HardStop): answered at once as the agent ends, but the process's
    gate shut and every plan cut first, the alarm up too (the agent's end cuts nothing with it up); any other command
    answered so, nothing more; the gate open again once the agent's loop is over."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 8.0})
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    sup = _agent(world)
    world.lie_detector(1010.0, None)
    tickets, gate = [], []
    world.at(1011.0, lambda: (sup.shutdown("Ctrl+C"), tickets.extend(sup.submit(c) for c in (Stop(now=True), Park())),
                              gate.append(client.stopped())))
    sup.loop()
    assert went[0][1:] == ("LIE DETECTOR", "lie_detector", "cancelled") and world.cuts == [1011.0]
    assert tickets[0].reply == Reply(True, "every plan cut; the agent is stopping (Ctrl+C)")
    assert tickets[1].reply == Reply(False, "the agent is stopping (Ctrl+C)")
    assert gate == ["a hard stop (ctl stop --now)"] and client.stopped() is None


def test_a_stop_as_a_hunt_starts_is_the_hunts(monkeypatch, states):
    """`ctl stop` posted as a hunt starts, its session known and HUNTING not said yet (from the pipe's thread it sees
    both or neither, the lock taken for both; here from inside): it stops the hunt as one, its plans cut, StopAsked at
    its first look and she parks, the reply once her park is over; not as a hunt waiting on the Lie Detector (nothing
    cut, "nothing moves her")."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    real, posted = Supervisor._to, []

    def to(self, state, halt=None, why=None, **kw):
        if state is State.HUNTING and self.state is not State.HUNTING and self.session is not None and not posted:
            posted.append(self.submit(Stop()))
        return real(self, state, halt, why, **kw)
    monkeypatch.setattr(Supervisor, "_to", to)
    t = _run(sup, world, 1050.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert posted[0].reply == Reply(True, WENT.said()) and world.cuts == [1001.0] and t[0].reply.ok
    assert sup.sessions[0].over is Over.STOPPED and [w[1:] for w in went] == [("STOP ASKED", "park", "there")]
    assert not [s for s in world.sent if s[1] == "hunt"]


def test_a_hard_stop_while_the_features_tick_stops_the_rest_of_them(monkeypatch, states):
    """A hard stop asked while the features tick (from the pipe's thread, while one's pass runs): those after it in
    that tick don't tick, and the park asked for in it isn't made: nothing goes after its cut."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)

    class Pass:  # (a guard's pass that asks a park, `ctl stop --now` come while it runs)
        posted = False

        def tick(self, now):
            if now >= 1010.0 and not self.posted:
                self.posted = True
                sup.request_park("the guard")
                sup.submit(Stop(now=True))

    class Pet:  # (her pet's food: a plan, when due)
        def tick(self, now):
            if now >= 1010.0:
                world.send("pet food")
    sup = _agent(world, features=[Pass(), Pet()])
    _run(sup, world, 1030.0)
    assert world.cuts == [1010.0] and world.sent == [] and went == []
    assert _seq(states) == ["waiting", "idle", "halted (stopped)"]


def test_the_hard_stops_gate_refuses_every_plan_of_the_process_until_ctl_resume(monkeypatch, states):
    """The hard stop shuts the process's gate before its cut (control.client.stop_all): from then every send, submit
    and splice of the process is refused (HardStopped), whatever sends it (a hunt's start reads, a retreat, a park, her
    pet's food: the reviews of C22-C24 had a build's stat window keys, a key check's retreat and a pet's food go after
    the cut), the Lie Detector's cursor and OK too (owner question 73: every plan cut, the alarm up too), nothing
    written for the player; open again only at `ctl resume` out of HALTED(STOPPED) (one posted idle just before a hard
    stop is answered at once, nothing to resume, and never kept for it: it stays shut) and at the agent's end."""
    client.stop_all("ctl stop --now")
    assert client.stopped() == "a hard stop (ctl stop --now)"
    keys = [[0, "left", "down"], [40, "left", "up"]]
    for name, send in (("send", lambda: client.send(keys, name="walk")),
                       ("submit", lambda: client.submit(keys, name="walk", timeout=0.1)),
                       ("her retreat's", lambda: client.send(keys, name="flow", kind=alarm.RETREAT)),
                       ("splice", lambda: client.splice("080000_flow_0", keys, 0, name="flow")),
                       ("the cursor", lambda: client.move_lie_cursor(400, 300, lambda: True)),
                       ("the OK", lambda: client.click_lie_ok(780, 430)),
                       ("an answer", lambda: client.click_lie_answer(500, 500, lambda: True))):
        with pytest.raises(client.HardStopped, match=r"a hard stop \(ctl stop --now\): nothing is sent until"):
            send()
        assert not any(client.INBOX.iterdir()), name
    client.resume_all()
    assert client.stopped() is None and (client.INBOX / f"{client.send(keys, name='walk')}.json").exists()

    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    seen = []
    for t in (1004.0, 1006.0, 1012.0, 1025.0):
        world.at(t, lambda t=t: seen.append((t, client.stopped())))
    tickets = _run(sup, world, 1030.0, [(1005.0, Stop(now=True)), (1010.0, Resume()), (1020.1, Resume()),
                                        (1020.1, HardStop("lab/STOP"))])
    assert seen == [(1004.0, None), (1006.0, "a hard stop (ctl stop --now)"), (1012.0, None),
                    (1025.0, "a hard stop (lab/STOP)")]
    assert tickets[1].reply == Reply(True, "resumed: idle")
    assert tickets[2].reply == Reply(True, "nothing to resume (idle)")  # (posted idle: never kept for the hard stop)
    assert client.stopped() is None  # (the agent's end)


def test_a_plan_handed_over_as_the_hard_stop_comes_is_cut_or_refused_never_left_to_play(monkeypatch):
    """The review of C24: a care feature's gate (Supervisor.stopping) passed, then its plan written into the player's
    inbox; a hard stop from the pipe's thread in between, its cut listing an inbox without that plan, left it uncut,
    and the player played it after `ctl stop --now` (a pet food's tap, the double-click on her, Esc). Now a plan's
    check and its write are one under the gate's lock, which the hard stop takes to shut it before its cut
    (control.client.stop_all): a plan being written as it comes is in the inbox before the cut, and cut (its .cancel);
    one handed over after (its feature's own gate passed before it: here at send's check of the alarm) is refused,
    nothing written. The real client and cut (the test's inbox), the hard stop's submit from another thread."""
    keys = [[0, "f6", "down"], [80, "f6", "up"]]
    sup = _agent(World())
    sup.ports.input.cut_running = client.cut_running  # (the real cut: the test's inbox)
    real_stamp, threads = client._stamp, []

    def stamp(*a, **k):  # (inside its handing over, its gate passed: the pipe thread's hard stop now)
        thread = threading.Thread(target=lambda: sup.submit(Stop(now=True)), name="test-hard-stop", daemon=True)
        threads.append(thread)
        thread.start()
        thread.join(0.5)  # (done unless it waits for this plan's write)
        return real_stamp(*a, **k)
    monkeypatch.setattr(client, "_stamp", stamp)
    try:
        plan_id = client.send(keys, name="pet_food")
    finally:
        for thread in threads:
            thread.join(10.0)
        monkeypatch.setattr(client, "_stamp", real_stamp)
    assert not threads[0].is_alive() and client.stopped() == "a hard stop (ctl stop --now)"
    assert sorted(p.name for p in client.INBOX.iterdir()) == [f"{plan_id}.cancel", f"{plan_id}.json"]

    client.resume_all()
    sup = _agent(World())
    sup.ports.input.cut_running = client.cut_running
    monkeypatch.setattr(client, "check_alarm", lambda: sup.submit(Stop(now=True)))  # (before its gate: the hard stop)
    with pytest.raises(client.HardStopped):
        client.send(keys, name="pet_food")
    assert sorted(p.name for p in client.INBOX.iterdir()) == [f"{plan_id}.cancel", f"{plan_id}.json"]  # (no new one)


def test_a_hard_stop_leaves_the_guard_no_park_to_make(monkeypatch, states):
    """Owner question 73 (C23: a hard stop ends with no park and no resume): once it's handled (HALTED(STOPPED)) no park
    is wanted, whatever left one before it (a crash's urgent one, a park of hers it cut, her retreat in a session's
    wait on the Lie Detector short of a safe place), so after `ctl resume` the guard has none to make on it (the review
    of C22: a session's segment it ended left "not parked: stopped now", its wait on the Lie Detector none)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    for case, posts in (("a crash's", [(1005.0, HardStop("lab/STOP")), (1010.0, Resume())]),
                        ("a park it cut", [(1001.0, Park()), (1005.0, Stop(now=True)), (1010.0, Resume())]),
                        ("the wait's", [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1045.0, Stop(now=True)),
                                        (1050.0, Resume())])):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, took={"park": 30.0}, there=False)
        feature = Feature(world)
        sup = _with(feature, _agent(world, features=[feature], previous=None))
        if case == "a crash's":
            sup.wanted_park = WantedPark("the agent ended while she was hunting (tour)", True, EPOCH, "crash")
        if case == "the wait's":
            world.lie_detector(1031.0, 1047.0)  # (cleared before `ctl resume`: IDLE then, the features ticking)
        wanted = []
        world.at(posts[-2][0] - 0.1, lambda: wanted.append(sup.wanted_park))
        tick = feature.tick
        feature.tick = lambda now: (tick(now), wanted.append(sup.wanted_park) if now > posts[-1][0] else None)
        _run(sup, world, posts[-1][0] + 5.0, posts)
        assert "halted (stopped)" in _seq(states), case
        assert (wanted[0] is not None) == (case != "a park it cut"), (case, wanted)  # (one wanted before it ...)
        assert wanted[1:] and all(w is None for w in wanted[1:]), (case, wanted)  # (... none after it, resumed)
        if case == "the wait's":
            assert [w[2] for w in went] == ["lie_detector"] and sup.sessions[0].over is Over.STOPPED


def test_a_stop_or_a_park_posted_as_a_park_has_just_ended_is_the_loops_to_answer(monkeypatch, states):
    """The review of C23: `ctl stop` and `ctl park` were taken as a running park's by the state alone (PARKING), which
    stays so after the park's end (`_ended`: its cancel let go of, its tickets answered) till the loop's next `_to`:
    one posted in that gap waited for some later activity's end and was answered by it ("the park was stopped where she
    is: ..." for a park nobody stopped, the guard stood down at it), or for STOP_SAY_S. A park runs while its cancel is
    held: posted then, each is the loop's, answered at once by the state it moves to (IDLE: she parks now), and the
    guard isn't stood down."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    real, posted, answered = Supervisor._go_on, [], []

    def go_on(self):  # (the park over, its cancel let go of, the state PARKING still)
        if not posted:
            posted.extend(self.submit(cmd) for cmd in (Stop(), Park()))
        return real(self)
    monkeypatch.setattr(Supervisor, "_go_on", go_on)
    world.at(1040.0, lambda: answered.extend(ticket.reply for ticket in posted))
    t = _run(sup, world, 1100.0, [(1001.0, Park()), (1050.0, Park())])
    assert answered == [Reply(True, WENT.said()), Reply(True, WENT.said())]
    assert not [h for h in feature.hooks if h[0] == "on_stood_down"]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] * 4  # (hers, the stop's and the park's, 1050's)
    assert t[1].reply == Reply(True, WENT.said()) and _seq(states)[-1] == "idle"


def test_a_stop_or_a_hunt_posted_as_a_retreat_or_a_failures_park_has_just_ended_is_the_loops(monkeypatch, states):
    """The review of S1S-stop: a retreat runs while its cancel is held too. `ctl stop` posted as the loop's own retreat
    from the Lie Detector has just ended (`_ended`: its cancel let go of, RETREATING still) is the loop's, answered at
    once by the state it moves to (HALTED on the alarm: nothing moves her), not left for some later activity's end to
    answer as a retreat it stopped (here none: unanswered till the agent's end). A `ctl hunt` posted as the urgent
    park after a hunt that failed has just ended is the loop's too, its park not stopped by hand: short of a safe place
    after a failure in her perception, the agent halts all the same ("She can't park"), where it had been taken as
    stood down by the hunt (no halt, no page)."""
    import test_session
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    real_ended, posted, replies = Supervisor._ended, [], []

    def ended(self):
        real_ended(self)
        if self.state is State.RETREATING and not posted:  # (her retreat over, its cancel let go of)
            posted.append(self.submit(Stop()))
    monkeypatch.setattr(Supervisor, "_ended", ended)
    world.lie_detector(1010.0, 1030.0)
    world.at(1013.0, lambda: replies.append(posted[0].reply))
    _run(sup, world, 1050.0)
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")]
    assert replies == [Reply(True, "no hunt is running, and with the Lie Detector alarm up nothing moves her")]
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle"]

    monkeypatch.setattr(Supervisor, "_ended", real_ended)
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    real_park, asked = Supervisor._park_now, []

    def park_now(self, by, urgent=False):
        out = real_park(self, by, urgent)
        if by == "the hunt's failure" and not asked:  # (her park over, its cancel let go of, PARKING still)
            asked.append(self.submit(Hunt(HuntPolicy(0, 10.0))))
        return out
    monkeypatch.setattr(Supervisor, "_park_now", park_now)
    world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.localization.senses",
                                                                               ValueError("no dot"))))
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert sup.sessions[0].over is Over.ERROR and asked
    assert [p[1] for p in world.pages] == ["MapleStory: the hunt failed", "MapleStory: she can't park"]
    assert "halted (error)" in _seq(states)
    assert not [line for line in sup.said if "stopped by hand" in line]


def test_no_retreat_of_the_loops_own_once_its_cycle_has_a_test_seen(monkeypatch, states):
    """[SUP] 4.2, the review of C23: a test on screen means nothing is sent, the agent halted on it. The loop's own
    retreat from the Lie Detector (her idle hunter's: come while she idles, or as a park of hers ended) went by her
    window's file alone, which a test's showing doesn't change (the player's watchdog adds its form to the record's
    `forms`), so it was started with the board seen already, the player refusing its plans. Now a test seen in the
    cycle starts none of the loop's own: said, nothing sent, HALTED on it; with the notice alone seen yet (its board 10
    s on, as live), her retreat as before."""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    for shown, made in ((0.0, []), (None, ["lie_detector"])):
        states.clear()
        _grinds(monkeypatch, world := World())
        worlds.append(world)
        went = _moves(monkeypatch, world)
        sup = _agent(world)
        world.lie_detector(1010.0, 1030.0, shown=shown)
        _run(sup, world, 1050.0)
        assert [w[2] for w in went] == made, shown
        assert _seq(states) == ["waiting", "idle", *(["retreating"] if made else []), "halted (lie detector)", "idle"]
        if not made:
            assert world.sent == [] and ("agent: the Lie Detector, no hunt running: she stays where she is, nothing "
                                         "sent (the mini-game seen in its cycle already)") in sup.said

    # As a park of hers ends (in its pages' flush, past its last look at the alarm), the board seen: none either.
    states.clear()
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)

    def alarm_now():
        if world.alarm_at is None:
            world.lie_detector(world.t, world.t + 20.0, shown=0.0)
            world.sleep(0.0)
        return True
    sup.ports.notifier.flush = lambda timeout=None: alarm_now()
    _run(sup, world, 1050.0, [(1001.0, Park())])
    assert [w[2] for w in went] == ["park"] and not [s for s in world.sent if s[0] > went[0][0]]
    assert _seq(states) == ["waiting", "idle", "parking", "halted (lie detector)", "idle"]


def test_no_retreat_of_the_agents_starts_once_its_cycle_has_a_test_seen(monkeypatch, states):
    """The review of S1S-stop: the loop's own checked the record's forms, but the agent's other retreats from the Lie
    Detector didn't: her retreat right after a park or a stop's retreat the alarm ended (`_lie_detector_next`), and a
    session's from a segment ended on it, went by her window's file (or the refusal's), which a test's showing doesn't
    change, and handed the player plans with the board seen. With the record's forms holding the test after its notice,
    none starts: said, nothing of hers sent from the sighting on, HALTED on it. (A `ctl park` the alarm ends: PARK
    "stopped", then LIE DETECTOR "there" with eight plans after the sighting.)"""
    worlds = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    for posts, alarm_at, label, seq in (([(1001.0, Park())], 1005.0, "PARK", ["parking"]),
                                         ([(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())], 1013.0,
                                          "STOP ASKED", ["hunting", "parking"]),
                                         ([(1001.0, Hunt(HuntPolicy(0, 10.0)))], 1031.0, None, ["hunting"])):
        states.clear()
        _grinds(monkeypatch, world := World())
        worlds.append(world)
        went = _moves(monkeypatch, world, took={"park": 30.0})
        sup = _agent(world)
        world.lie_detector(alarm_at, alarm_at + 25.0, shown=0.0)  # (its board on screen at once after its notice)
        _run(sup, world, alarm_at + 45.0, posts)
        assert [w[1:] for w in went] == ([] if label is None else [(label, "park", "stopped")]), went
        assert not [s for s in world.sent if alarm_at + 0.25 < s[0] < alarm_at + 25.0], world.sent  # (till its clear)
        assert "LIE DETECTOR: nothing sent: the mini-game seen in its cycle already" in sup.said, label
        assert _seq(states)[:len(seq) + 3] == ["waiting", "idle", *seq, "halted (lie detector)"], label
        assert sup.last_outcome.outcome == "blocked: the mini-game seen in its cycle already"


def test_a_hunt_asked_as_she_parks_leaves_her_her_retreat_from_the_lie_detector_come_then(monkeypatch, states):
    """The review of C23: `ctl hunt` posted while she parks cancels her park (the hunt goes next); the Lie Detector's
    alarm come up just before her park's next check let the cancel win there ("cancelled", not stopped by the alarm),
    and the park was taken as one stopped by hand: no retreat from it followed, the hunt then refused with the alarm
    up, she left where her park stopped, her window open. A hunt's cancel isn't a stop by hand: her retreat follows,
    as from PARKING (no check of her played by hand: she was being driven), then HALTED, the hunt refused."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world, by_hand=lambda: True)
    world.lie_detector(1005.05, 1030.0)
    t = _run(sup, world, 1060.0, [(1001.0, Park()), (1005.1, Hunt(HuntPolicy(0, 10.0)))])
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled"), ("LIE DETECTOR", "lie_detector", "there")]
    assert world.began[-1][0] == "lie_detector" and world.began[-1][1] <= 0.5  # (with what's left of her window)
    assert t[1].reply == Reply(False, ALARM_UP) and not sup.sessions
    assert _seq(states) == ["waiting", "idle", "parking", "retreating", "halted (lie detector)", "idle"]


def test_a_stops_retreat_the_alarm_blocks_between_two_reads_is_followed_by_hers_from_it(monkeypatch, states):
    """The review of C21 (closed by C23's follow-up of a park or a stop's retreat the alarm ended): the end handler
    reads the alarm once, chooses the stop's terms, and the parker reads it again before it sends anything; the alarm
    come up between the two had the stop's retreat blocked ("the Lie Detector alarm is up") and no retreat from it at
    all. With a cancel (the agent's), her retreat from it follows at once, for the Lie Detector."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    real = Supervisor._to

    def to(self, state, halt=None, why=None, **kw):  # (the stop's retreat chosen: the alarm up now)
        real(self, state, halt, why, **kw)
        if state is State.PARKING and world.alarm_at is None and self.session is not None:
            world.lie_detector(world.t, world.t + 20.0)
            world.sleep(0.0)
    monkeypatch.setattr(Supervisor, "_to", to)
    _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1011.0, Stop())])
    assert [w[2] for w in went] == ["lie_detector"]
    assert [(r["for"], r["result"]) for r in sup.sessions[0].retreats][-1] == ("the Lie Detector", "arrived")
    assert sup.last_outcome.by == "the Lie Detector"


def test_the_alarm_is_read_first_at_every_tick_and_after_every_activity(monkeypatch):
    """Invariant 2: the first port each tick asks is the alarm's, and the first after each retreat or park (the loop's
    own, a session's) too, whatever it does next."""
    firsts, worlds = [], []
    real = Supervisor._tick

    def tick(self):
        asked = worlds[-1].asked
        n = len(asked)
        real(self)
        firsts.append(asked[n] if len(asked) > n else None)
    monkeypatch.setattr(Supervisor, "_tick", tick)
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1003.0, 1010.0, shown=5.0)  # (its board seen before its clear, 5 s on)
    world.lie_detector(1051.0, 1070.0)
    _run(sup, world, 1200.0, [(1020.0, Park()), (1030.0, Hunt(HuntPolicy(0, 2.0)))])
    assert len(firsts) > 200 and set(firsts) == {"alarm"}
    overs = [i for i, port in enumerate(world.asked) if port == "activity over"]
    assert len(overs) == 4  # (her idle retreat, the park, the hunt's retreat, its time-up park)
    assert all(world.asked[i + 1] == "alarm" for i in overs), [world.asked[i:i + 3] for i in overs]


def test_every_activity_ends_through_the_one_end_handler(monkeypatch):
    """Invariant 3: every activity's end goes through `_after` (the loop's parks and its idle retreat as a hunt's
    segments do), and every outcome kept through `_came_out` right after: as many of each as her retreats and parks."""
    calls, worlds = [], []
    real_after, real_came_out = Supervisor._after, Supervisor._came_out

    def after(self, end, activity, cancel=None):
        calls.append(("after", getattr(activity, "name", None), type(end).__name__))
        return real_after(self, end, activity, cancel)

    def came_out(self, outcome, by, urgent=False):
        calls.append(("came out", by))
        return real_came_out(self, outcome, by, urgent)
    monkeypatch.setattr(Supervisor, "_after", after)
    monkeypatch.setattr(Supervisor, "_came_out", came_out)
    monkeypatch.setattr(client, "alarm_retreat", lambda: (worlds[-1].t - worlds[-1].alarm_at, 9.0, "mini-game notice"))
    _grinds(monkeypatch, world := World())
    worlds.append(world)
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1003.0, 1010.0, shown=5.0)  # (its board seen before its clear, 5 s on)
    world.lie_detector(1051.0, 1070.0)
    _run(sup, world, 1200.0, [(1020.0, Park()), (1030.0, Hunt(HuntPolicy(0, 2.0)))])
    assert calls == [("after", "retreat", "LieDetectorAlarm"), ("came out", "the Lie Detector"),
                     ("after", "nav-park", "TimeUp"), ("came out", "ctl park"),
                     ("after", "tour", "LieDetectorAlarm"), ("came out", "the Lie Detector"),
                     ("after", "tour", "TimeUp"), ("came out", "the hunt's time up")]
    assert len(went) == 4


def test_a_session_ends_once_with_one_reason(monkeypatch):
    """Invariant 4: whatever ends a session, it has one reason, given once (HuntSession.end), and the agent's own
    handling after it gives none: a hard stop while it waits on the Lie Detector keeps STOPPED; a failure keeps
    ERROR."""
    import test_session
    ended = []
    real = HuntSession.end

    def end(self, over):
        took = real(self, over)
        ended.append((over, took))
        return took
    monkeypatch.setattr(HuntSession, "end", end)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.lie_detector(1031.0, 1060.0)
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1045.0, Stop(now=True))])
    assert [o for o, took in ended if took] == [Over.STOPPED] and sup.sessions[0].over is Over.STOPPED
    ended.clear()
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    world.at(1011.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.behavior.hunt",
                                                                               ValueError("no dot"))))
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert [o for o, took in ended if took] == [Over.ERROR] and sup.sessions[0].over is Over.ERROR


def test_the_snapshot_says_how_each_hunt_ended_as_tour_loop_exited(monkeypatch):
    """`ctl hunt --wait` follows the snapshot: each session the loop ran counted, and how the last one ended
    (`last_hunt`: why it's over, and the exit code `tour --loop` had for that end, hunt_exit): 0 its time up, a stop's
    own (`ctl stop` 9, the safety stop 4: also when a hard stop cut its retreat, as `tour --loop` raised the stop again
    after its retreat whatever came of it), the hard stop 9, a failure 1, a Lie Detector left unanswered 3; known as
    the session is no longer running. `hunt_asked` while a hunt asked for waits for the game."""
    import test_session
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    seen = {}

    def look(name):
        snap = sup.snapshot()
        seen[name] = (snap.last_hunt, snap.session is not None, snap.hunt_asked)
    for t, name in ((1005.0, "hunting"), (1040.0, "time up"), (1080.0, "stop"), (1130.0, "safety stop"),
                    (1140.0, "safety stop cut"), (1180.0, "hard stop"), (1230.0, "failure"), (1251.0, "asked"),
                    (1900.0, "unanswered")):
        world.at(t, lambda name=name: look(name))
    world.at(1110.0, lambda: setattr(world, "failure", SafetyStop(30.0, 5.0, 10, 100.0)))
    world.at(1136.0, lambda: setattr(world, "failure", SafetyStop(30.0, 5.0, 10, 100.0)))  # (its retreat: 1136-1138)
    world.at(1210.0, lambda: setattr(world, "failure", test_session._raised_in("gamelab.behavior.hunt",
                                                                               ValueError("no dot"))))
    world.at(1250.0, lambda: setattr(world, "present", False))
    world.at(1255.0, lambda: setattr(world, "present", True))
    world.lie_detector(1270.0, None)
    ten = HuntPolicy(0, 10.0)
    _run(sup, world, 1950.0, [(1001.0, Hunt(HuntPolicy(0, 0.5))), (1050.0, Hunt(ten)), (1060.0, Stop()),
                              (1100.0, Hunt(ten)), (1132.0, Hunt(ten)), (1137.0, Stop(now=True)), (1142.0, Resume()),
                              (1150.0, Hunt(ten)), (1160.0, Stop(now=True)), (1170.0, Resume()), (1200.0, Hunt(ten)),
                              (1250.5, Hunt(ten))])
    assert seen["hunting"] == (None, True, False)
    assert seen["time up"] == ({"n": 1, "over": "time up", "exit": 0}, False, False)
    assert seen["stop"] == ({"n": 2, "over": "stopped", "exit": StopAsked.exit_code}, False, False)
    assert seen["safety stop"] == ({"n": 3, "over": "safety stop", "exit": SafetyStop.exit_code}, False, False)
    # A safety stop whose retreat a hard stop cut: the session's over on the safety stop (its first reason), its 4.
    assert [w[1:] for w in went if 1136.0 <= w[0] < 1140.0] == [("SAFETY STOP", "stop", "cancelled")]
    assert sup.sessions[3].over is Over.SAFETY_STOP and sup.sessions[3].stop.now
    assert seen["safety stop cut"] == ({"n": 4, "over": "safety stop", "exit": SafetyStop.exit_code}, False, False)
    assert seen["hard stop"] == ({"n": 5, "over": "stopped", "exit": 9}, False, False)
    assert seen["failure"] == ({"n": 6, "over": "error", "exit": 1}, False, False)
    assert seen["asked"] == ({"n": 6, "over": "error", "exit": 1}, False, True)
    assert seen["unanswered"] == ({"n": 7, "over": "unanswered", "exit": 3}, False, False)
    assert sup.snapshot().as_dict()["last_hunt"] == {"n": 7, "over": "unanswered", "exit": 3}


def test_a_hunt_asked_for_while_the_game_was_away_is_asked_until_its_session_runs(monkeypatch):
    """`ctl hunt --wait` follows a hunt asked for while the game was away by the snapshot, and takes a look that shows
    neither it asked (`hunt_asked`) nor a session running for one that never ran: so the hunt stays asked as it starts
    once the game is back (its session made) until its session is known as running, both in one hold of the lock,
    the features told then (`hunt_began`: nothing of theirs reset for a hunt that doesn't start); one refused as it
    starts (its session not made) is asked no more, and isn't tried again."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    looks = []

    class Look:  # (a care feature: its hook told as the hunt starts, between the ticket's take and its session's run)
        def tick(self, now):
            pass

        def hunt_began(self):
            looks.append(("hunt_began", _shown(sup.snapshot())))

    def _shown(snap):
        return snap.session is not None, snap.hunt_asked
    sup = _agent(world, features=[Look()])
    made = sup.session_for

    def session_for(policy):  # (its session made, not known as running yet)
        looks.append(("session_for", _shown(sup.snapshot())))
        return made(policy)
    sup.session_for = session_for
    world.minimized = True
    world.at(1010.0, lambda: setattr(world, "minimized", False))
    world.at(1020.0, lambda: looks.append(("hunting", _shown(sup.snapshot()))))
    t = _run(sup, world, 1040.0, [(1002.0, Hunt(HuntPolicy(0, 10.0))), (1030.0, Stop())])
    assert t[0].reply == Reply(True, "the hunt starts once the game is back (the game is minimized)")
    assert looks == [("session_for", (False, True)), ("hunt_began", (True, False)), ("hunting", (True, False))]
    assert len(sup.sessions) == 1 and sup.snapshot().hunt_asked is False

    # Refused as it starts (its session not made): asked no more, and not tried again at the next tick.
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup, tried = _agent(world), []

    def broken(policy):
        tried.append(world.t)
        raise RuntimeError("no stack")
    sup.session_for = broken
    world.minimized = True
    world.at(1010.0, lambda: setattr(world, "minimized", False))
    world.at(1015.0, lambda: looks.append(("refused", _shown(sup.snapshot()))))
    _run(sup, world, 1020.0, [(1002.0, Hunt(HuntPolicy(0, 10.0)))])
    assert len(tried) == 1 and looks[-1] == ("refused", (False, False)) and sup.state is State.IDLE


def test_a_hunt_withdrawn_as_its_session_is_made_resets_nothing_of_the_agents(monkeypatch):
    """The review of C29: a hunt `_hunt_unanswered` withdraws as its session is made (its reply's time over then)
    never starts, and `_start_hunt` changes nothing before it knows the hunt starts: the park wanted (here a Lie
    Detector's: the guard's to make) and her last outcome stay, and no feature is told a hunt began (the guard isn't
    begun afresh). It had reset both and told `hunt_began` before that check, dropping the guard's park for a hunt that
    never ran."""
    from gamelab.behavior.retreat import Outcome
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    began = []
    sup = _agent(world, features=[SimpleNamespace(tick=lambda now: None, hunt_began=lambda: began.append(world.t))])
    wanted = WantedPark("after the Lie Detector", False, EPOCH + 1000.5, "lie detector")
    out = Outcome(False, None, "blocked: the game isn't in front", 0.0, t=EPOCH + 1000.5, by="ctl park")
    tickets, replies, made = [], [], sup.session_for

    def making(policy):  # (its reply's time over as its session is made)
        replies.append(sup.answer(tickets[0], 0.01))
        return made(policy)
    sup.session_for = making

    def before():
        sup.wanted_park, sup.last_outcome = wanted, out
    world.at(1000.9, before)
    world.at(1001.0, lambda: tickets.append(sup.submit(Hunt(HuntPolicy(0, 1.0)))))
    _run(sup, world, 1030.0)
    assert replies[0].said.endswith("the hunt not started, withdrawn (`ctl hunt` again)")
    assert sup.last_hunt is None and [s for s in world.sent if s[1] == "hunt"] == []
    assert len(sup.sessions) == 1 and sup.sessions[0].started is None  # (made, never started)
    assert sup.wanted_park is wanted and sup.last_outcome is out and began == []


def test_a_game_minimized_as_her_idle_hunter_is_built_is_a_wait_on_it_not_a_failed_build(monkeypatch, states):
    """The review of C28: her idle hunter's build that finds the game minimized (GameAway: agent.host.unminimized, and
    its eyes' own look) is a wait on the game, as the loop's own look at it is: WAITING on "the game is minimized", and
    tried again at the first tick that finds the game back, not BUILD_AGAIN_S (30 s) later on a stale reason (a game
    minimized as it was built and restored at once had left her unbuilt for 30 s: a park the guard asked for then was
    paged "She can't park ... the game is minimized", and a Lie Detector found no idle hunter to drive her with). A
    build that fails otherwise is tried again BUILD_AGAIN_S later, as before."""
    from gamelab.agent.supervisor import BUILD_AGAIN_S, GameAway
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    real, builds, whys = sup.build, [], []

    def build(map_id):
        builds.append(round(world.t, 2))
        if len(builds) == 1:  # (minimized as it's built; the person restores it a second later)
            world.minimized = True
            raise GameAway("the game is minimized")
        if len(builds) == 2:
            raise RuntimeError("not calibrated at 3840x2160 yet")
        return real(map_id)
    sup.build = build
    world.at(1001.0, lambda: setattr(world, "minimized", False))
    for t in (1000.5, 1001.5):
        world.at(t, lambda: whys.append(sup.why))
    _run(sup, world, 1040.0)
    assert builds == [1000.0, 1001.0, 1001.0 + BUILD_AGAIN_S]
    assert whys == ["the game is minimized",
                    f"her idle hunter not built on map {MAP} (RuntimeError: not calibrated at 3840x2160 yet)"]
    assert _seq(states) == ["waiting", "idle"] and sup.hunter is not None
    assert f"agent: her idle hunter not built on map {MAP}: the game is minimized; built once it's back" in sup.said


OTHER_MAP = 10002074  # (a map `ctl resume --map M` names: her idle hunter built for it)


def _fails_first(sup: Supervisor, world: World) -> list:
    """`sup`'s idle build failing its first time (the perception service not up yet), building her after it: each
    build kept, (map, when)."""
    real, builds = sup.build, []

    def build(map_id):
        builds.append((map_id, round(world.t, 2)))
        if len(builds) == 1:
            raise RuntimeError("the perception service isn't up yet")
        return real(map_id)
    sup.build = build
    return builds


@pytest.mark.parametrize("cmd", [Park, Stop], ids=["ctl park", "ctl stop"])
@pytest.mark.parametrize("since", [True, False], ids=["built since", "never built"])
def test_a_stop_or_park_posted_with_a_resume_is_taken_once_her_idle_hunter_is_built_and_parks_her(monkeypatch, states,
                                                                                                   cmd, since):
    """The review of S1U-agent: her failed idle build isn't tried again while a `ctl stop` or `ctl park` waits, but
    only while the agent waits on that very failure (WAITING on it: the window fix's last settle, the review of U3). A
    failure she had been built since (its words never cleared), or one standing as an error of the loop's own halted
    the agent, had kept a `ctl resume --map M` posted with a `ctl park` or `ctl stop` WAITING on the old failure's
    words, no build on M tried ("resumed: waiting: her idle hunter not built on map 10002073 (...)"), and the command
    taken in WAITING ("a park wanted, the guard's once it's back": none at all with the guard off). A resume builds her
    at once, as before: "resumed: idle", and the command, taken IDLE, parks her. Her first build fails (1000); the
    second builds her (1030: `built since`) or the agent halts first; an error of the loop's own at 1040 (or 1010); the
    resume and the command posted together 30 s on."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    builds = _fails_first(sup, world)
    read, failed, broke = sup.ports.alarm.info, [], 1040.0 if since else 1010.0

    def info():  # (an error of the loop's own, once: HALTED(ERROR))
        if world.t >= broke and not failed:
            failed.append(world.t)
            raise RuntimeError("the alarm file couldn't be read")
        return read()
    sup.ports.alarm.info = info
    at = broke + 30.0
    t = _run(sup, world, at + 10.0, [(at, Resume(OTHER_MAP)), (at, cmd())])
    assert builds == [(MAP, 1000.0), *([(MAP, 1030.0)] if since else []), (OTHER_MAP, at)], builds
    assert t[0].reply == Reply(True, "resumed: idle"), t[0].reply
    assert t[1].reply == Reply(True, "parked on platform 27 (a safe platform), 4.0 s on"), t[1].reply
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and sup.wanted_park is None
    assert _seq(states) == ["waiting", *(["idle"] if since else []), "halted (error)", "idle", "parking", "idle"]


def test_her_idle_hunter_is_tried_again_at_once_only_for_a_failure_that_stands(monkeypatch, states):
    """Supervisor.build_soon (a care feature's, once what failed her idle build is put right) does nothing and says
    nothing while she's built or none failed since one last built her: a failure she has been built since stands no
    more (the review of S1U-agent: its words were kept, and read as standing). Her first build fails (1000), the second
    builds her (1030); a hard stop (1040); the game minimized (1050); `ctl resume --map M` (1060: her idle hunter
    dropped, the agent WAITING on the game); build_soon (1061): nothing; the game restored (1070): built on M."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    builds = _fails_first(sup, world)
    world.at(1050.0, lambda: setattr(world, "minimized", True))
    world.at(1061.0, lambda: sup.build_soon("the game's client set right with Alt+Enter"))
    world.at(1070.0, lambda: setattr(world, "minimized", False))
    _run(sup, world, 1080.0, [(1040.0, HardStop("lab/STOP")), (1060.0, Resume(OTHER_MAP))])
    assert builds == [(MAP, 1000.0), (MAP, 1030.0), (OTHER_MAP, 1070.0)], builds
    assert not [line for line in sup.said if "tried again at once" in line], sup.said
    assert _seq(states) == ["waiting", "idle", "halted (stopped)", "waiting", "idle"]


def test_ctl_resume_with_a_map_outside_a_halt_takes_none_and_says_whose_map_it_is(monkeypatch, states):
    """`ctl resume --map M` outside a halt: nothing to resume, M not taken, and its reply says where the map between
    hunts comes from, as `ctl status` shows it: the one the agent took at its start (here `run --map`'s, no [hunt] map
    read: Supervisor._start), then each hunt's that ran or a halt's `ctl resume --map` (the review of C33-fix: it said
    [hunt] map is read at the agent's start, which `run --map` skips, and [hunt] map 0 is the last live hunt's)."""
    _grinds(monkeypatch, world := World())
    sup = _agent(world)
    t = _run(sup, world, 1010.0, [(1005.0, Resume(OTHER_MAP)), (1006.0, Resume())])
    assert t[0].reply == Reply(False, "nothing to resume (idle): `--map` not taken (the map between hunts is the "
                                      "agent's, as `ctl status` says: the one it took at its start, then each hunt's "
                                      "that ran or a halt's `ctl resume --map`)"), t[0].reply
    assert t[1].reply == Reply(True, "nothing to resume (idle)")
    assert sup.map_id == MAP and sup.built == [("idle", MAP)] and _seq(states) == ["waiting", "idle"]


def test_a_held_stop_ends_its_running_hunt_with_no_park_and_its_park_at_its_end_where_she_is(monkeypatch):
    """S1T-agent: the held stop (Stop's `held`: `tour --loop`'s end, naming the hunt it asked) ends that hunt as `ctl
    stop` does but with nothing of the agent's own sent for it, whoever ended the command maybe at the game: running,
    its plan cut and no park (StopAsked's `held`), a park wanted, the guard's, its reply saying so; at its time up's
    park, that park stopped where she is and left wanted (the guard not stood down, as for a `ctl stop` by hand). A held
    stop that names another hunt ends none."""
    from gamelab.behavior.safety import StopAsked
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 1.0), held="a")), (1005.0, Stop(held="b")),
                                  (1010.0, Stop(held="a"))])
    assert t[1].reply == Reply(True, "its hunt isn't running (`tour --loop`'s end): over, or not come yet (it doesn't "
                                     "start if it comes)")
    hunted = [s[0] for s in world.sent if s[1] == "hunt"]
    assert [s for s in hunted if 1005.0 < s < 1010.0] and not [s for s in hunted if s >= 1010.0]
    assert went == [] and world.cuts == [1010.0] and sup.sessions[0].over is Over.STOPPED
    assert sup.wanted_park is not None and sup.wanted_park.by == str(StopAsked(held=True))
    assert t[2].reply == Reply(False, "not parked: no retreat; a park wanted, the guard's")
    # (its hunter her idle hunter now, with nothing of the hunt's stop: its `stopping` too, which would end a retreat of
    # hers and refuse her eyes' whole frames for as long as she's idle; the review of S1T-ld)
    assert sup.hunter is sup.sessions[0].hunter and sup.sessions[0].stop.stopping() is not None
    assert sup.hunter.stopping() is None and not sup.hunter.stop_asked() and not sup.hunter.stoppable

    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 5.0})
    hooks = []
    sup = _agent(world, features=[SimpleNamespace(tick=lambda now: None, on_stood_down=hooks.append)])
    t = _run(sup, world, 1040.0, [(1001.0, Hunt(HuntPolicy(0, 0.1), held="c")), (1010.0, Stop(held="c"))])
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")] and 1010.0 <= went[0][0] <= 1010.25
    assert [s for s in world.sent if s[0] > 1010.25] == [] and hooks == []
    assert sup.last_hunt["over"] == "time up" and sup.wanted_park.by == "the hunt's time up"
    assert t[1].reply == Reply(False, "the park was stopped where she is: not parked: cancelled; a park wanted, the "
                                      "guard's")

    # Asked as its segment's time runs out, before a look reads it (the segment over by its time): no time up's park.
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 0.1), held="d")), (1006.8, Stop(held="d"))])
    end = sup.sessions[0].segments[0].end
    assert type(end).__name__ == "Stopped" and end.stop.held and went == []
    assert sup.last_hunt["over"] == "stopped" and sup.wanted_park.by == str(StopAsked(held=True))


@pytest.mark.parametrize("ended", ["time up", "a stop"])
def test_a_held_stop_as_her_parks_turn_comes_still_hunting_has_no_park_begin(monkeypatch, ended):
    """The review of S1T-agent: whether a session's end parks her was read once (`_segment`, the session's Stop's
    `parks`) and her park took PARKING, and its cancel, only later (`_park`'s, `_after`'s for a stop's retreat). A held
    stop posted between the two (here inside `session.end`, the line after the read) was HUNTING's: its session's stop
    asked with no park, but nothing reached the park that followed, which was driven to its end after `tour --loop`'s
    (the review forced it: park plans for 5 s after the stop). The held stop sets the session's cancel with it
    (agent.session.Stop.ask with no park, as a hard stop does), so the time up's park, or a stop's retreat (a plain `ctl
    stop` asked first: its park), never begins: nothing sent, the park left wanted, the guard's."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 5.0})
    sup = _agent(world)
    made, tickets = sup.session_for, []

    def session_for(policy):
        session = made(policy)
        real_end = session.end

        def end(over):  # (the pipe's thread as the loop's has read `parks`)
            if over in (Over.TIME_UP, Over.STOPPED) and not tickets:
                tickets.append((world.t, sup.state, sup.submit(Stop(held="h"))))
            return real_end(over)
        session.end = end
        return session
    sup.session_for = session_for
    posts = [(1001.0, Hunt(HuntPolicy(0, 0.1 if ended == "time up" else 1.0), held="h"))]
    if ended == "a stop":
        posts.append((1004.0, Stop()))
    t = _run(sup, world, 1040.0, posts)
    (at, state, held), = tickets
    session = sup.sessions[0]
    assert state is State.HUNTING and session.cancel.is_set() and not session.stop.parks
    assert went == [] and not [s for s in world.sent if s[0] >= at]  # (no park: not one plan of it)
    assert session.over is (Over.TIME_UP if ended == "time up" else Over.STOPPED)
    assert sup.last_outcome.said() == "not parked: blocked: cancelled" and sup.wanted_park is not None
    assert sup.wanted_park.by == ("the hunt's time up" if ended == "time up" else str(StopAsked()))
    assert held.reply == Reply(False, "not parked: blocked: cancelled; a park wanted, the guard's")
    if ended == "a stop":
        assert t[1].reply == held.reply


def test_a_held_stop_before_its_hunts_stack_is_built_has_none_built(monkeypatch, states):
    """The review of S1T-agent: `tour --loop` Ctrl+C'd as its hunt's reply is awaited (her stack being built: about 6
    s, up to 180 s in `_fit_start`'s wait) asks its held stop of a session known as running; run_session built its
    stack all the same (it built unless the stop was a hard one), and what the build sends live went out after the stop
    (a minimized game brought back, the size fix's Alt+Enter, her chat box's and stat window's keys and clicks). Asked
    before its build (here as the features are told a hunt began): none is built, nothing sent, the session over
    (Over.STOPPED, exit 9) with no segment, `ctl hunt` told it ended before it started (not that it hunts), and a park
    wanted, the guard's, as the held stop's end in a segment has it."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    tickets = []
    sup = _agent(world, features=[SimpleNamespace(tick=lambda now: None,
                                                  hunt_began=lambda: tickets.append(sup.submit(Stop(held="h"))))])
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 1.0), held="h"))])
    session = sup.sessions[0]
    assert sup.built == [("idle", MAP)] and session.hunter is None  # (her stack never built)
    assert world.sent == [] and went == [] and world.cuts == [1001.0]
    assert session.over is Over.STOPPED and session.segments == [] and sup.last_hunt == {"n": 1, "over": "stopped",
                                                                                         "exit": 9}
    assert t[0].reply == Reply(False, "the hunt ended before it started (stopped)")
    held = StopAsked(held=True)
    assert sup.wanted_park is not None and sup.wanted_park.by == str(held)
    assert tickets[0].reply == Reply(False, "not parked: no retreat; a park wanted, the guard's")
    assert f"STOP ASKED: {held}. The hunt ends: {held.ends} (before its first segment)" in sup.said
    assert _seq(states)[-1] == "idle"


@pytest.mark.parametrize("at", ["perception", "fit_start", "eyes", "max HP", "chat", "stats"])
def test_a_held_stop_as_its_hunts_stack_is_built_cuts_its_start_short(monkeypatch, at):
    """The review of S1T-agent, its stack's build the real agent.build.hunt_stack (test_agent_build's fake parts and
    Hunter): `tour --loop`'s held stop asked as the build goes (`at` one of its steps, as it's taken) has none of the
    steps after it taken (agent.session.Stop.stopping: the build's `stopped`), the build's perception client closed, the
    session over (Over.STOPPED: not a build that failed, nothing raised) with no segment, `ctl hunt` told it ended
    before it started, a park wanted, the guard's. It had gone on: the size fix's start, her eyes (a minimized game
    brought back), her chat box's and stat window's plans, then "hunting on map ...", only the first segment's look
    ending it. The parts that send are given the session's stop to ask as they go (`fit_start`, `eyes`), and her
    hunter takes it through its start's steps (agent.build.stoppable_start)."""
    from gamelab.agent import build
    from gamelab.behavior import hunt, hunter as hunter_mod, tour
    from gamelab.motion import route
    from test_agent_build import Parts as BuildParts, _fakes
    monkeypatch.setattr(route, "ROUTES", route.ROUTES)  # (put back after: hunt_stack sets them for the process)
    monkeypatch.setattr(hunt, "GROUND_TIE", hunt.GROUND_TIE)
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: SimpleNamespace(h=hunter, nav=nav, worth=None))
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    made, closed, tickets, during, fixes = [], [], [], [], []
    _fakes(monkeypatch, made)
    steps = ["perception", "fit_start", "eyes", "max HP", "chat", "stats"]

    def ask(step):  # (the stop asked from the pipe's thread as `step` is taken)
        if step == at and not tickets:
            tickets.append(sup.submit(Stop(held="h")))

    class Parts(BuildParts):
        def perception(self, model, title, name, acts, throws=False, **kw):
            super().perception(model, title, name, acts, throws, **kw)
            ask("perception")
            return SimpleNamespace(name=name, close=lambda: closed.append(name))

        def size_fix(self, title, perception):  # (control.window_size.SizeFix's: its tries ask `stopped`)
            fixes.append(SimpleNamespace(stopped=None))
            return fixes[-1]

        def fit_start(self, title, fix, stopped=None):
            self.calls.append(("fit_start", stopped is not None))
            ask("fit_start")

        def eyes(self, model, title, perception, restore, stopped=None):
            self.calls.append(("eyes", stopped is not None))
            ask("eyes")
            return SimpleNamespace(geo=SimpleNamespace(client=(1366, 768)))
    parts, fake = Parts(), hunter_mod.Hunter

    def hunter(*args, **kw):  # (the fake Hunter, each of its start's steps asking the stop as it's taken)
        h = fake(*args, **kw)
        h.senses = SimpleNamespace(window_fix=None, waits=[], listeners=[], checks=[], glance_checks=[])
        for name, step in (("wait_max_hp", "max HP"), ("collapse_chat", "chat"), ("read_stats", "stats")):
            def taken(*a, real=getattr(h, name), step=step, **k):
                during.append((step, h.stoppable, h.stop_asked()))
                out = real(*a, **k)
                ask(step)
                return out
            setattr(h, name, taken)
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", hunter)

    def session_for(policy):  # (as agent.host builds a session's stack: its start asks the session's stop)
        session = HuntSession(policy, None, clock=world, log=sup.said.append, freeze=False)
        session.build = lambda p: build.hunt_stack(p, parts, stopped=session.stop.stopping)
        sup.sessions.append(session)
        return session
    sup.session_for = session_for
    t = _run(sup, world, 1030.0, [(1001.0, Hunt(HuntPolicy(0, 1.0), held="h"))])
    upto = steps[:steps.index(at) + 1]
    assert [c[0] for c in parts.calls if isinstance(c, tuple) and c[0] in ("fit_start", "eyes")] == [
        s for s in ("fit_start", "eyes") if s in upto]
    assert all(c[1] for c in parts.calls if isinstance(c, tuple) and c[0] in ("fit_start", "eyes"))  # (given it)
    assert [s for s, *_ in during] == [s for s in ("max HP", "chat", "stats") if s in upto]
    assert all(stoppable and not stopped for _, stoppable, stopped in during)  # (stoppable on it as each was taken)
    session, built = sup.sessions[0], at == "stats"  # (asked as its last step was taken: built, never told it hunts)
    assert closed == ([] if built else ["tour"]) and (session.hunter is not None) is built
    assert [fix.stopped for fix in fixes] == [session.stop.stopping]
    assert world.sent == [] and went == [] and session.over is Over.STOPPED and session.segments == []
    assert t[0].reply == Reply(False, "the hunt ended before it started (stopped)") and sup.last_hunt["exit"] == 9
    assert sup.wanted_park is not None and sup.wanted_park.by == str(StopAsked(held=True))
    assert any(line.startswith("session: its start cut short, stopped (`tour --loop`'s end)")
               for line in sup.said) is not built


def test_a_held_stop_withdraws_its_hunt_not_started_and_one_that_comes_after_it_never_starts(monkeypatch):
    """S1T-agent (the review of C29: `tour --loop`'s end's stop that reached the agent before its hunt, on a connection
    of its own, left that hunt running, held by nothing): a held stop's hunt never starts after it, wherever it waits
    or comes from: in the loop's queue, withdrawn at once (HELD_GONE, before the loop's next tick: no session made for
    it, and another `ctl hunt` not refused for it, ONE_HUNT); asked after the stop, refused at once; taken by the loop
    as the stop comes, its session made but refused in the hold of the lock that would make it known as running,
    nothing of the agent's reset and no feature told; waiting for the game, withdrawn, none started at its return; taken
    by the loop as the stop comes while it waits for the game (the stop past the queue, before the loop's WAITING
    holds the lock), refused (HELD_GONE), not asked (it had been told it starts once the game is back, and shown asked
    till then). Nothing is sent for any, nor a park wanted for a hunt that never moved her. Each hunt by its minutes:
    the sessions made are told apart (the review of S1T-agent found the queue's withdrawal and the WAITING refusal
    untested: without them the test passed on its backstops)."""
    from gamelab.agent.supervisor import HELD_GONE
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    began = []
    sup = _agent(world, features=[SimpleNamespace(tick=lambda now: None, hunt_began=lambda: began.append(world.t))])
    made, late, minutes = sup.session_for, [], []

    def making(policy):  # (its held stop as the loop takes it: its session being made)
        minutes.append(policy.minutes)
        late.append(sup.submit(Stop(held="c")))
        return made(policy)
    sup.session_for = making
    wanted = WantedPark("after the Lie Detector", False, EPOCH + 1005.0, "lie detector")
    world.at(1005.5, lambda: setattr(sup, "wanted_park", wanted))
    world.at(1010.0, lambda: setattr(world, "minimized", True))
    world.at(1015.0, lambda: setattr(world, "minimized", False))
    first = []

    def a_then_its_stop():  # (both from the pipe's threads between two ticks, a's reply looked at right after)
        first.extend((sup.submit(Hunt(HuntPolicy(0, 1.0), held="a")), sup.submit(Stop(held="a"))))
        first.append(first[0].reply)
        first.append(sup.submit(Hunt(HuntPolicy(0, 1.5), held="z")).answered)  # (not ONE_HUNT for a's)
        first.append(sup.submit(Stop(held="z")).reply)
    world.at(1001.0, a_then_its_stop)
    t = _run(sup, world, 1030.0, [(1003.0, Stop(held="b")), (1004.0, Hunt(HuntPolicy(0, 2.0), held="b")),
                                  (1006.0, Hunt(HuntPolicy(0, 3.0), held="c")),
                                  (1011.0, Hunt(HuntPolicy(0, 4.0), held="d")), (1012.0, Stop(held="d"))])
    assert first[2] == Reply(False, HELD_GONE) and first[1].reply == Reply(
        True, "the hunt asked for withdrawn before it started (`tour --loop`'s end): nothing sent for it, no park "
              "wanted for it")
    assert first[3] is False and first[4] == first[1].reply  # (z queued behind none, then withdrawn the same)
    assert t[1].reply == Reply(False, HELD_GONE)
    assert t[2].reply == Reply(False, HELD_GONE) and late[0].reply.said.startswith("its hunt isn't running")
    assert t[3].reply == Reply(True, "the hunt starts once the game is back (the game is minimized)")
    assert t[4].reply == Reply(True, "the hunt asked for while the game was away withdrawn (`tour --loop`'s end): "
                                     "nothing sent for it, no park wanted for it")
    assert world.sent == [] and went == [] and sup.last_hunt is None and sup.snapshot().hunt_asked is False
    assert minutes == [3.0]  # (c's alone: made, refused before it started)
    assert len(sup.sessions) == 1 and sup.sessions[0].started is None
    assert sup.wanted_park is wanted and began == []

    # Its stop past the queue as the loop takes it while the game is away (before WAITING's hold of the lock).
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup, real, asked = _agent(world), Supervisor._on_hunt, []

    def on_hunt(self, ticket):  # (the ticket off the queue: the pipe's thread's stop now)
        if getattr(ticket.cmd, "held", None) == "e" and not asked:
            asked.append(self.submit(Stop(held="e")))
        real(self, ticket)
        asked.append(self.snapshot().hunt_asked)
    monkeypatch.setattr(Supervisor, "_on_hunt", on_hunt)
    world.minimized = True
    world.at(1010.0, lambda: setattr(world, "minimized", False))
    t = _run(sup, world, 1030.0, [(1002.0, Hunt(HuntPolicy(0, 1.0), held="e"))])
    assert t[0].reply == Reply(False, HELD_GONE) and asked[1] is False
    assert asked[0].reply.said.startswith("its hunt isn't running") and sup.sessions == [] and world.sent == []


def _perception_failure() -> BaseException:
    """A failure in her perception (raised in gamelab.localization.senses: `_failed`'s second failure counts it)."""
    import test_session
    return test_session._raised_in("gamelab.localization.senses", ValueError("the perception service's pipe broke"))


def test_a_held_hunt_that_fails_after_its_stop_has_no_park_of_the_agents_own(monkeypatch, states):
    """The review of S1T-agent: `tour --loop`'s held stop asked as its hunt runs, then a look of the hunt's failing
    before one reads the stop (its perception service's pipe broken: Failed, not the held stop's end) had the hunt's
    failure end it as any (`_failed`): "the hunt failed ...; she's parking", her urgent park driven after the command
    whose end promised none of the agent's own, and with her perception at fault and that park short of a safe place,
    HALTED(ERROR) ("She can't park"). Now the failure is said and paged with where she is, no park made, an urgent park
    wanted, the guard's, no halt: the session over on its failure (Over.ERROR, exit 1)."""
    from gamelab.agent.supervisor import FAILURE_BY
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    made, asked = sup.session_for, []

    def session_for(policy):  # (her look at 1005: the held stop from the pipe's thread, then the look failing)
        session = made(policy)
        real = session.build

        def build(p):
            h, nav, tour = real(p)

            def look(scene):
                if world.t >= 1005.0 and not asked:
                    asked.append((world.t, sup.submit(Stop(held="h"))))
                    raise _perception_failure()
            h.senses.listeners.append(look)
            return h, nav, tour
        session.build = build
        return session
    sup.session_for = session_for
    _run(sup, world, 1040.0, [(1001.0, Hunt(HuntPolicy(0, 10.0), held="h"))])
    (at, held), = asked
    session = sup.sessions[0]
    assert not session.stop.parks and session.over is Over.ERROR and sup.last_hunt["exit"] == 1
    assert went == [] and not [s for s in world.sent if s[0] >= at]  # (no park: not one plan after the stop)
    assert world.pages == [(at, "MapleStory: the hunt failed", "the hunt failed: ValueError: the perception service's "
                            "pipe broke; she stays where she is (`tour --loop`'s end: a park wanted, the guard's)",
                            True, "hunt_stop")]
    assert sup.wanted_park is not None and sup.wanted_park.urgent and sup.wanted_park.by == FAILURE_BY
    assert sup.last_outcome.said() == "not parked: blocked: `tour --loop`'s end: no park of the agent's own"
    assert "agent: no park after the failure (`tour --loop`'s end): she stays where she is" in sup.said
    assert "halted (error)" not in _seq(states) and _seq(states)[-1] == "idle"


@pytest.mark.parametrize("when", ["as it runs", "as it's to begin"])
def test_a_held_stop_after_its_hunt_failed_stops_the_agents_park_after_it(monkeypatch, when):
    """The review of S1T-agent: a held hunt that failed (its perception failing) has the agent's urgent park after it
    (`_failed`), outside the session: `tour --loop` Ctrl+C'd as that park runs (within the 2 s it takes to see the hunt
    over) asked its held stop, which found no session of that name ("its hunt isn't running"), stopped nothing, and the
    park was driven to its end (a plain `ctl stop`, what `tour --loop`'s end had asked before, stopped it). The hunt's
    name is kept through what the agent does after its session (`_ended_held`): that park, running, is stopped where
    she is (no stand-down, the park left wanted, urgent, the guard's; its reply saying so), or, the stop come as it was
    to begin (after `_failed`'s look at it), never begun (`_to`: its cancel set as it's taken), nothing sent after the
    stop either way, and no halt for a park that wasn't made to its end. Once that's over, nothing of it holds: a `ctl
    park` later drives her park."""
    from gamelab.agent.supervisor import FAILURE_BY
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"park": 10.0}, there=False)
    hooks, asked, seen = [], [], {}
    sup = _agent(world, features=[SimpleNamespace(tick=lambda now: None, on_stood_down=hooks.append)])
    world.at(1005.0, lambda: setattr(world, "failure", _perception_failure()))
    if when == "as it runs":
        world.at(1006.5, lambda: asked.append((world.t, sup.submit(Stop(held="h")))))
    else:
        real_park = Supervisor._park_now

        def park_now(self, by, urgent=False):  # (the pipe's thread's stop as `_failed` has paged and parks next)
            if by == FAILURE_BY and not asked:
                asked.append((world.t, self.submit(Stop(held="h"))))
            return real_park(self, by, urgent)
        monkeypatch.setattr(Supervisor, "_park_now", park_now)
    world.at(1029.0, lambda: seen.update(want=sup.wanted_park, out=sup.last_outcome, at=(sup.state, sup.halt),
                                         sent=list(world.sent), went=list(went)))
    _run(sup, world, 1045.0, [(1001.0, Hunt(HuntPolicy(0, 10.0), held="h")), (1030.0, Park())])
    (at, held), = asked
    assert sup.sessions[0].over is Over.ERROR and hooks == []
    assert not [s for s in seen["sent"] if s[0] > at + 0.25]
    assert seen["want"] is not None and seen["want"].urgent and seen["want"].by == FAILURE_BY
    assert [p[1] for p in world.pages] == ["MapleStory: the hunt failed"]  # (no "She can't park": no halt)
    assert seen["at"] == (State.IDLE, None)
    if when == "as it runs":
        assert [w[1:] for w in seen["went"]] == [("PARK", "park", "cancelled")] and at <= went[0][0] <= at + 0.25
        assert held.reply == Reply(False, "the park was stopped where she is: not parked: cancelled; a park wanted, "
                                          "the guard's")
        assert "agent: her park after the failure stopped by hand (`tour --loop`'s end): no halt" in sup.said
    else:
        assert seen["went"] == [] and seen["out"].said() == "not parked: blocked: cancelled"
        assert held.reply == Reply(True, "its hunt is over (`tour --loop`'s end): nothing more of the agent's own "
                                         "begins for it")
        assert "agent: her park after the failure never begun (`tour --loop`'s end): no halt" in sup.said
    assert [w[1:] for w in went[len(seen["went"]):]] == [("PARK", "park", "not there")]  # (`ctl park`'s, driven)
    assert 1040.0 <= went[-1][0] <= 1040.5 and [s for s in world.sent if s[0] >= 1030.0]


def test_a_held_stop_as_the_lie_detector_follows_its_hunts_last_park_stops_her_retreat_from_it(monkeypatch):
    """The review of S1T-agent, with the failure's park: what the agent does after a held hunt's session is still that
    hunt's for its stop. The Lie Detector's alarm up as its time up's park ended (past that park's own last look at it)
    has her retreat from it follow at once, the agent's own (`_alarm_came`, `parked`: no check that nobody plays her,
    she was being driven); `tour --loop` Ctrl+C'd then (within the 2 s it takes to see its hunt over) stops that
    retreat where she is, as `ctl stop` does, with no park (it had found no session of that name and stopped nothing:
    the retreat ran to its end)."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took={"lie_detector": 5.0})
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    sup = _agent(world)
    real_over = Supervisor._session_over

    def session_over(self, ticket, session, error):  # (the alarm up as its park ended: the agent's to follow)
        world.alarm, world.alarm_at = {"reason": "lie_detector", "at": EPOCH + world.t, "form": "mini-game notice",
                                       "seen_first": "mini-game notice", "retreat_s": 9.0,
                                       "forms": ["mini-game notice"]}, world.t
        return real_over(self, ticket, session, error)
    monkeypatch.setattr(Supervisor, "_session_over", session_over)
    t = _run(sup, world, 1040.0, [(1001.0, Hunt(HuntPolicy(0, 0.1), held="h")), (1011.0, Stop(held="h"))])
    assert [w[1:] for w in went] == [("PARK", "park", "there"), ("LIE DETECTOR", "lie_detector", "cancelled")]
    assert 1011.0 <= went[1][0] <= 1011.25 and not [s for s in world.sent if s[0] > 1011.25]
    assert "agent: the Lie Detector's alarm came while she parked: her retreat from it" in sup.said
    assert t[1].reply.said.startswith("her retreat from the Lie Detector was stopped where she is: ")
    assert (sup.state, sup.halt.value) == (State.HALTED, "lie detector")


def test_the_crash_marker_of_a_dead_agent_is_an_urgent_wanted_park(monkeypatch):
    """The crash marker (lab/session.json, agent.marker): an agent that died hunting, parking or retreating (its
    process gone, its end not clean) leaves an urgent park wanted at the next start (by "crash"), and the features are
    told of the marker (on_start). The loop writes its own at each transition (its pid, state, what runs and who
    asked, the map); run_once and run_session never write one. Not left behind: an agent idle, one whose end was clean,
    one still running (its pid and its start the same), unless its pid was given to a later process."""
    marker.update(pid=4242, created=7, started=EPOCH, state="hunting", activity="tour", command="ctl hunt", map=MAP,
                  t=EPOCH + 5.0)
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    previous = marker.read()
    _run(sup, world, 1005.0)
    assert sup.wanted_park == WantedPark("the agent ended while she was hunting (tour)", True, EPOCH + 1000.0, "crash")
    assert feature.hooks[0] == ("on_start", 1000.0, previous)
    record = marker.read()
    assert (record["pid"], record["state"], record["halt"], record["map"]) == (os.getpid(), "idle", None, MAP)
    assert record["started"] == EPOCH + 1000.0 and record["t"] >= EPOCH + 1000.0

    # What the marker says as the loop runs: a park's state, what runs and who asked.
    marks = []
    real = marker.update
    monkeypatch.setattr(marker, "update", lambda **f: marks.append(dict(f)) or real(**f))
    _moves(monkeypatch, world := World(), took={"park": 10.0})
    sup = _agent(world)
    _run(sup, world, 1030.0, [(1001.0, Park())])
    assert [(m["state"], m["activity"], m["command"]) for m in marks][:4] == [
        ("waiting", None, None), ("idle", None, None), ("parking", "nav-park", "ctl park"), ("idle", None, None)]

    for record in ({"pid": 4242, "state": "idle"}, {"pid": 4242, "state": "parking", "clean": True}):
        assert marker.left_behind(record) is None
    monkeypatch.setattr(client, "_alive", lambda pid: True)
    monkeypatch.setattr(client, "started", lambda pid: 7)
    assert marker.left_behind({"pid": 4242, "created": 7, "state": "retreating"}) is None
    monkeypatch.setattr(client, "started", lambda pid: 8)  # (its pid given to a later process)
    left = marker.left_behind({"pid": 4242, "created": 7, "state": "retreating"}, now=5.0)
    assert left == WantedPark("the agent ended while she was retreating", True, 5.0, "crash")

    paths.SESSION.unlink()
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)

    def stack(policy):
        h = _hunter(world, [])
        return h, SimpleNamespace(), SimpleNamespace(h=h)
    session = HuntSession(HuntPolicy(MAP, 1.0), stack, clock=world, log=lambda line: None, freeze=False)
    assert Supervisor(world.ports(), log=lambda line: None).run_session(session) is Over.TIME_UP
    assert len(session.segments) == 1 and session.retreats and not paths.SESSION.exists()
    monkeypatch.setattr(retreat, "away", lambda *a, **k: WENT)
    with pytest.raises(StopAsked):
        Supervisor(Ports()).run_once(FnActivity("tour", SimpleNamespace(log=lambda line: None),
                                                _raises(StopAsked())))
    assert not paths.SESSION.exists()


def test_a_crash_marker_with_its_pid_given_again_is_still_a_dead_agent(monkeypatch):
    """The crash marker (lab/session.json, in place of a dev command's lab/hunt.json: test_guard's
    test_a_pid_given_again_isnt_the_hunt) names the agent's process by its pid and by when Windows says it started
    (`created`), so a pid Windows has given to a later process since isn't that agent: it died, and with its marker
    saying she was hunting, the next loop's start wants her parked at once (urgent, for a crash), said, and its features
    told of it (on_start). The same pid and the same start: that agent still runs, nothing left behind."""
    marker.update(pid=4242, created=111, started=EPOCH, state="hunting", activity="tour", command="ctl hunt", map=MAP,
                  t=EPOCH + 5.0)
    record = marker.read()
    monkeypatch.setattr(client, "_alive", lambda pid: pid == 4242)
    monkeypatch.setattr(client, "started", lambda pid: 111 if pid == 4242 else None)
    assert marker.alive(record) and not marker.died(record) and marker.left_behind(record) is None
    monkeypatch.setattr(client, "started", lambda pid: 222 if pid == 4242 else None)  # (its pid given again since)
    assert not marker.alive(record) and marker.died(record)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    feature = Feature(world)
    sup = _with(feature, _agent(world, features=[feature]))
    _run(sup, world, 1005.0)
    assert sup.wanted_park == WantedPark("the agent ended while she was hunting (tour)", True, EPOCH + 1000.0, "crash")
    assert feature.hooks[0] == ("on_start", 1000.0, record)
    assert "agent: the agent ended while she was hunting (tour): an urgent park wanted, the guard's" in sup.said


def test_each_activity_of_the_agent_records_its_own_telemetry(monkeypatch):
    """Each idle stretch (`pet`) and park of the agent's own (`nav-park`) starts its own telemetry file, a session's
    segments theirs (`tour`, the session's), each on the agent's map; telemetry_activity starts a file as
    gamelab.__main__._record did for a command (its session record: the map, the command, live, her physics)."""
    recorded = []
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, telemetry=lambda name, map_id: recorded.append((round(world.t, 2), name, map_id)))
    made = sup.session_for

    def session_for(policy):
        session = made(policy)
        session.telemetry = lambda name, map_id: recorded.append((round(world.t, 2), name, map_id))
        return session
    sup.session_for = session_for
    _run(sup, world, 1100.0, [(1001.0, Park()), (1010.0, Hunt(HuntPolicy(0, 1.0)))])
    assert [(name, map_id) for _, name, map_id in recorded] == [("pet", MAP), ("nav-park", MAP), ("pet", MAP),
                                                                 ("tour", MAP), ("pet", MAP)]

    said = []
    path = telemetry_activity("nav-park", MAP, log=said.append)
    try:
        telemetry.flush()
        first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    finally:
        telemetry.stop()
    assert path.parent == telemetry.FOLDER and path.name.endswith("-nav-park.jsonl")
    assert (first["topic"], first["command"], first["map"], first["mode"]) == ("session", "nav-park", MAP, "live")
    assert "physics" in first and said == [f"telemetry: {path} (watch it with `python -m gamelab minimap`)"]


def test_a_session_keeps_the_pc_awake_and_a_locked_desktop_is_waited_out_and_paged_once(monkeypatch, states):
    """The PC kept awake while a session runs, let sleep again at its end. The desktop locked (nothing of the game
    seen): between hunts, WAITING until it's unlocked, paged once a lock (the guard can't see her); in a hunt, her
    looks having nothing to act on, paged once a lock (her hunt stands still: its status says so till a look passes),
    the session going on."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    for at, locked in ((1003.0, True), (1006.0, False), (1008.0, True), (1009.0, False), (1020.0, True),
                       (1040.0, False)):
        world.at(at, lambda locked=locked: setattr(world, "locked", locked))
    snaps = []
    for at in (1030.0, 1045.0):
        world.at(at, lambda: snaps.append((sup.state, sup.why)))
    _run(sup, world, 1100.0, [(1015.0, Hunt(HuntPolicy(0, 1.0)))])
    assert snaps == [(State.HUNTING, "waiting for the game (the desktop is locked)"), (State.HUNTING, None)]
    assert [p[1:] for p in world.pages] == [
        ("MapleStory: the desktop is locked", "the desktop is locked: the guard can't see her until it's unlocked",
         False, "guard")] * 2 + [
        ("MapleStory: the desktop is locked", "the desktop is locked: her hunt stands still until it's unlocked",
         False, "hunt_stop")]
    assert _seq(states)[:5] == ["waiting", "idle", "waiting", "idle", "waiting"]
    assert [on for _, on in world.awake] == [True, False] and sup.sessions[0].over is Over.TIME_UP
    assert not [s for s in world.sent if 1020.0 < s[0] < 1040.0]


def test_guard_and_status_answer_at_once_and_post_waits_for_a_reply(monkeypatch):
    """`ctl guard MODE` writes lab/settings.toml's [guard] mode at once and says it (a mode it doesn't know refused,
    nothing written); `ctl guard` says it; `ctl status` answers at once with the agent's snapshot. `post` waits for a
    reply and, past its time, says what's going on (the command stands)."""
    world = World()
    sup = _agent(world)
    assert sup.submit(Guard("off")).reply == Reply(True, "the guard is off (lab/settings.toml [guard] mode)")
    assert settings.current().guard.mode == "off" and sup.submit(Guard()).reply == Reply(True, "the guard is off")
    refused = sup.submit(Guard("sideways")).reply
    assert not refused.ok and "[guard] mode must be one of" in refused.said and settings.current().guard.mode == "off"
    reply = sup.submit(Status()).reply
    assert reply.ok and reply.said == "waiting"
    assert reply.status["state"] == "waiting" and reply.status["guard_mode"] == "off" and reply.status["map"] == MAP
    reply = sup.post(Park(), timeout=0.01)
    assert reply == Reply(False, "no answer in 0.01 s (waiting): it stands")


def test_a_resume_that_cannot_build_its_stack_ends_the_hunt_paged_and_moves_her_nowhere(monkeypatch, states):
    """A resume whose stack can't be built (HuntSession.rebuild raising: her touches' file not read, say) ends the hunt,
    Over.BUILD_FAILED (`ctl hunt --wait`'s exit 1), paged once, critical ("the hunt didn't resume", alert hunt_stop),
    with nothing sent after the clear and no park of the agent's own: she stays where her retreat left her (the park
    it left wanted is the guard's, by its rules), the agent IDLE, the hunter before her idle hunter."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    made = sup.session_for

    def session_for(policy):
        session = made(policy)

        def broken(policy, before):
            raise OSError("her touches' file not read")
        session.again = broken
        return session
    sup.session_for = session_for
    world.lie_detector(1031.0, 1060.0)
    _run(sup, world, 1120.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    session = sup.sessions[0]
    assert session.over is Over.BUILD_FAILED and sup.last_hunt["exit"] == 1 and len(session.segments) == 1
    assert [p[1:] for p in world.pages] == [("MapleStory: the hunt didn't resume", "the hunt didn't resume after the "
                                             "Lie Detector: OSError: her touches' file not read", True, "hunt_stop")]
    assert "agent: the hunt didn't resume after the Lie Detector (OSError: her touches' file not read)" in sup.said
    assert [w[1:3] for w in went] == [("LIE DETECTOR", "lie_detector")]
    assert not [s for s in world.sent if s[0] >= 1060.0]
    assert _seq(states)[-1] == "idle" and sup.hunter is session.hunter


# --- a Lie Detector as a hunt's start is built (the owner's answer 3 of 2026-11-22) ---------------------------------

class _Client:
    """A perception client faked, for a start's hunter: its closes counted (`closed`)."""

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def _alarmed_starts(world: World, sup: Supervisor, took: float = 3.0, sizing: bool = False, where: bool = True,
                    raises=None, first: bool = False, gates: list | None = None) -> list:
    """Her stack's build at a session's start as agent.build.hunter_for has it, faked over `_agent`'s: its steps (her
    HP's wait, her chat box's check, her stat window's read) take `took` s of the world's clock, a look every 0.25 s;
    the Lie Detector's alarm up at one raises client.LieDetectorAlarm with where it was (agent.build.AtStart: the
    hunter those steps drove her with handed over, its perception client open and a Vitals of its own, as
    agent.build._hunter_on gives it before them, and the player's payload; `sizing`, none, in the size fix's wait once
    it found the client at a size her eyes can't read, `_fit_start`, the alarm file's word alone: SIZING; `first`,
    none and no why, at the size fix's first look, before any read; `where` False, nothing said of it); `raises()`
    (None: nothing) is what its first look raises otherwise (a safety stop, say); else the stack is built. A start
    again from scratch (HuntSession.start_again) the same. Each start kept in turn: (when it began, how it ended, the
    hunter handed over or None); `gates` (a list): at each look, the agent's gate as a bring-forward and a plan's focus
    ask it (window.front_refused, and with `plan`), (when, which start, both)."""
    from gamelab.agent.build import SIZING, AtStart
    made, starts = sup.session_for, []

    def session_for(policy):
        session = made(policy)
        build = session.build

        def start(policy):
            began, end, n = round(world.t, 2), world.t + took, len(starts)
            h = _hunter(world, sup.said)
            h.senses.feed, h.vitals = _Client(), object()  # (its own Vitals: the agent's page, kind "vitals")
            while world.t < end - 1e-9:
                if gates is not None:
                    gates.append((round(world.t, 2), n, window.front_refused(), window.front_refused(plan=True)))
                if (error := None if raises is None else raises()) is not None:
                    starts.append((began, type(error).__name__, None))
                    raise error
                if world.alarm is not None:
                    none = sizing or first
                    alarmed = client.LieDetectorAlarm("Lie Detector on screen: all input stopped", alarm=None if none
                                                      else {"age": world.t - world.alarm_at, "retreat_s": 9.0,
                                                            "seen_first": "mini-game notice", "closed": False})
                    if where:
                        alarmed.at_start = AtStart(None, SIZING if sizing else None) if none else AtStart(h)
                    handed = None if none or not where else h
                    starts.append((began, "alarmed", handed))
                    raise alarmed
                world.sleep(0.25)
            starts.append((began, "built", None))
            return build(policy)
        session.build = start
        return session
    sup.session_for = session_for
    return starts


def test_a_lie_detector_at_a_hunts_start_is_one_in_the_hunt_she_retreats_and_her_start_is_built_again(monkeypatch,
                                                                                                    states):
    """The owner's answer 3 of 2026-11-22 (the audit of S1 found a Lie Detector as a `ctl hunt`'s stack was built, at
    her chat box's check, her stat window's read or her HP's wait, ending it as a failed start, Over.BUILD_FAILED: no
    retreat, no resume, `ctl hunt --wait`'s exit 1, the agent IDLE at the clear): it's one during the hunt. The hunt's
    reply at once, not past its reply's time: it stands, its number with it, and starts once the Lie Detector is
    answered. Her retreat within her window, driven by the hunter her start's steps drove her with (handed over with
    the alarm, its perception client closed after it; no Vitals of its own as it drives her, the features' one alone,
    as every hunter the loop drives: no potions or death pushed twice, the review of S1X-start-ld), as one that was
    being driven (whether someone plays her not asked: here the guard's check says someone does); HALTED on it;
    cleared, RESUME_SETTLE_S on, her whole start built again from scratch (nothing she perceived before kept), the
    policy it was asked with, its minutes counted from its first start (the time halted counted, as at a resume); then
    the hunt to its time up, her park, exit 0. Nothing is sent from her retreat's end to her start again. A Lie
    Detector at that start again is the same once more."""
    from gamelab.agent.supervisor import START_ALARMED
    for again in (False, True):
        states.clear()
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        drove, faked = [], retreat.away

        def away(h, *args, **kw):  # (who drove each of her retreats and her park, in turn, and its own Vitals then)
            drove.append((h, getattr(h, "vitals", "none set")))
            return faked(h, *args, **kw)
        monkeypatch.setattr(retreat, "away", away)
        sup = _agent(world, by_hand=lambda: True)
        starts = _alarmed_starts(world, sup)
        world.lie_detector(1002.0, 1040.0)
        if again:  # (at its start again's build, 1042.0-1045.0: answered, the hunt starts at 1082.0)
            world.lie_detector(1043.0, 1080.0)
        tickets, seen = [], {}
        world.at(1001.0, lambda: tickets.append(sup.submit(Hunt(HuntPolicy(0, 3.0)))))
        world.at(1002.5, lambda: seen.update(reply=tickets[0].reply))
        _run(sup, world, 1300.0)
        session = sup.sessions[0]
        restarted = 1082.0 if again else 1042.0
        said = f"{START_ALARMED}: the hunt starts once it's answered, from scratch, as a hunt resumes after one (her " \
               "time halted counted)"
        assert seen["reply"] == Reply(True, said, hunt=1) and tickets[0].reply == seen["reply"]
        assert session.over is Over.TIME_UP and len(session.segments) == 1, again
        assert (session.resumes, session.lie_detectors) == ((2, 2) if again else (1, 1))
        assert [s[1] for s in starts] == (["alarmed", "alarmed", "built"] if again else ["alarmed", "built"])
        assert restarted <= starts[-1][0] <= restarted + TICK_S
        assert all(h.senses.feed.closed == 1 for _, how, h in starts if how == "alarmed")  # (each let go of once)
        handed = [h for _, how, h in starts if how == "alarmed"]
        assert len(drove) == len(handed) + 1  # (her retreats', each driven by the hunter handed over, then her park)
        assert all(d is h for (d, _), h in zip(drove, handed))
        assert [own for _, own in drove[:len(handed)]] == [None] * len(handed)  # (no Vitals of its own as it drove her)
        lie = [w for w in went if w[2] == "lie_detector"]
        assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there")] * len(lie) + [("PARK", "park",
                                                                                                    "there")]
        assert lie[0][0] <= 1002.0 + 9.0 and len(lie) == (2 if again else 1)
        assert _seq(states) == ["waiting", "idle"] + ["hunting", "retreating", "halted (lie detector)"] * len(lie) + [
            "hunting", "parking", "idle"]
        assert session.started < 1002.0 and session.deadline == pytest.approx(session.started + 180.0)
        assert session.segments[0].ended == pytest.approx(session.deadline, abs=0.5)
        assert not [s for s in world.sent if lie[-1][0] + 0.01 < s[0] < starts[-1][0] + 3.0]
        assert sup.last_hunt == {"n": 1, "over": "time up", "exit": 0}
        assert sup.built == [("idle", MAP), ("session", MAP)] and sup.hunter is session.hunter
        assert ("session: the Lie Detector at its start (LieDetectorAlarm: Lie Detector on screen: all input "
                "stopped): its start stops there and the hunt waits on it, as on one in the hunt") in sup.said
        assert sup.said.count("session: its start built again from scratch after the Lie Detector at its start (the "
                              "owner's answer 3 of 2026-11-22): nothing perceived before it kept") == len(lie)
        assert "the hunt didn't start" not in " ".join(sup.said)


@pytest.mark.parametrize("where", ["sizing", "first look", "unsaid", "idle hunter on another map", "no idle hunter"])
def test_a_lie_detector_in_a_hunts_start_before_its_eyes_has_her_idle_hunter_drive_her_retreat_where_it_can(
        monkeypatch, states, where):
    """The owner's answer 3 of 2026-11-22, before her start has made a hunter of its own. In her start's size fix's
    wait once it had found the game's client at a size her eyes can't read (`_fit_start`'s `sizing`: SIZING), no
    retreat (her idle hunter's eyes can't read it either): nothing sent, the log says why, how it came out kept
    (blocked). Before that (the alarm at the size fix's first look, before any read: AtStart with no why), or with no
    hunter of her start's said at all, her idle hunter drives her retreat, as after a park, on the hunt's map alone
    (kept: its perception client not closed); with it on another map, or none, no retreat, said why. HALTED on it all
    the same, and cleared, her start built again from scratch and the hunt to its time up. The review of S1X-start-ld
    found every alarm out of `_fit_start` taken for SIZING, its first look's too, and her idle hunter never asked."""
    from gamelab.agent.build import SIZING
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    drove, faked = [], retreat.away

    def away(h, *args, **kw):  # (who drove each of her retreats and parks, in turn with `went`)
        drove.append(h)
        return faked(h, *args, **kw)
    monkeypatch.setattr(retreat, "away", away)
    monkeypatch.setattr(client, "alarm_retreat", lambda: None if world.alarm is None else (  # (the alarm file's: an
        world.t - world.alarm_at, 9.0, "mini-game notice"))                                # alarm with no payload)
    sup = _agent(world, build=where != "no idle hunter")
    idles, made = [], sup.build
    if made is not None:
        def idle(map_id):  # (her idle hunter, a perception client of its own)
            h = made(map_id)
            h.senses.feed = _Client()
            idles.append(h)
            return h
        sup.build = idle
    starts = _alarmed_starts(world, sup, sizing=where == "sizing", first=where != "sizing",
                             where=where != "unsaid")
    world.lie_detector(1002.0, 1040.0)
    seen = {}  # (as the session waits on the Lie Detector: her idle hunter's client closes as hers is the hunt's after)
    world.at(1030.0, lambda: seen.update(out=sup.last_outcome, want=sup.wanted_park, idle=sup.hunter,
                                         closed=[h.senses.feed.closed for h in idles]))
    hunted = MAP + 1 if where == "idle hunter on another map" else 0
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(hunted, 3.0)))])
    session = sup.sessions[0]
    assert [s[1] for s in starts] == ["alarmed", "built"] and starts[0][2] is None
    assert session.over is Over.TIME_UP and session.resumes == 1 and sup.last_hunt["exit"] == 0
    lie = [(h, w) for h, w in zip(drove, went) if w[2] == "lie_detector"]
    if where in ("first look", "unsaid"):
        assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "there"), ("PARK", "park", "there")]
        assert [h for h, _ in lie] == idles[:1] and seen["idle"] is idles[0] and seen["closed"] == [0]
        assert ("session: no hunter of her start's made yet: her idle hunter drives her retreat (on the hunt's map "
                f"{MAP})") in sup.said
        assert [r["for"] for r in session.retreats] == ["the Lie Detector", "the hunt's time up"]
        assert _seq(states) == ["waiting", "idle", "hunting", "retreating", "halted (lie detector)", "hunting",
                                "parking", "idle"]
        assert not [s for s in world.sent if lie[0][1][0] + 0.01 < s[0] < starts[-1][0] + 3.0]
        return
    why = {"sizing": SIZING, "no idle hunter": "no hunter of her start's made yet, and no idle hunter to drive her "
                                               "with",
           "idle hunter on another map": f"no hunter of her start's made yet, and her idle hunter is on map {MAP}, "
                                         f"not the hunt's {MAP + 1}"}[where]
    assert f"LIE DETECTOR: nothing sent: {why}" in sup.said and lie == []
    assert seen["out"].said() == f"not parked: blocked: {why}" and seen["want"].by == "lie detector"
    assert _seq(states) == ["waiting", "idle", "hunting", "halted (lie detector)", "hunting", "parking", "idle"]
    assert [w[1:] for w in went] == [("PARK", "park", "there")]
    assert not [s for s in world.sent if 1002.0 <= s[0] < starts[-1][0] + 3.0]
    assert seen["closed"] == ([] if where == "no idle hunter" else [0])  # (her idle hunter's never let go of here)


WAIT_ENDS = ["resume off", "too little time", "unanswered", "truth booth", "a hard stop", "ctl stop", "safety stop"]


@pytest.mark.parametrize("case", WAIT_ENDS)
def test_a_lie_detector_at_a_hunts_start_ends_it_as_one_in_the_hunt_would(monkeypatch, states, case):
    """The owner's answer 3 of 2026-11-22: the wait on a Lie Detector at a hunt's start ends it by the rules a resume
    has. Resume off (`--no-resume`, [hunt] resume_after_lie_detector): its reply says none follows, and at the clear
    it's over (Over.LIE_DETECTOR, exit 3), no park of the agent's own, the guard's wanted (her retreat short); under
    [hunt] min_segment_s left at the clear, over (Over.TIME_UP, exit 0); left unanswered [hunt] lie_detector_wait_s,
    over and paged (Over.UNANSWERED, exit 3), no park wanted after it; the Truth Booth in its cycle, over and paged,
    HALTED on it (exit 3); a hard stop meanwhile, over (Over.STOPPED, exit 9), HALTED(STOPPED), nothing sent after it;
    a `ctl stop`, over (exit 9). None builds her start again. A safety stop at her start's look stays a failed start
    ([SUP]'s: Over.BUILD_FAILED, exit 1, no retreat), as before."""
    from gamelab.agent.supervisor import START_ALARMED, UNANSWERED_NO_PARK
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _agent(world)
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    starts = _alarmed_starts(world, sup, raises=(lambda: stop) if case == "safety stop" else None)
    policy = {"resume off": HuntPolicy(0, 10.0, resume=False), "too little time": HuntPolicy(0, 1.2),
              "unanswered": HuntPolicy(0, 30.0, alarm_wait_s=60.0)}.get(case, HuntPolicy(0, 10.0))
    forms = ("mini-game notice", "mini-game", "truth booth") if case == "truth booth" else ("mini-game notice",
                                                                                            "mini-game")
    if case != "safety stop":
        world.lie_detector(1002.0, 1200.0 if case == "unanswered" else 1040.0, forms=forms)
    posts = [(1001.0, Hunt(policy))]
    if case == "a hard stop":
        posts.append((1020.0, Stop(now=True)))
    if case == "ctl stop":
        posts.append((1020.0, Stop()))
    t = _run(sup, world, 1300.0, posts)
    session = sup.sessions[0]
    over, code = {"resume off": (Over.LIE_DETECTOR, 3), "too little time": (Over.TIME_UP, 0),
                  "unanswered": (Over.UNANSWERED, 3), "truth booth": (Over.TRUTH_BOOTH, 3),
                  "a hard stop": (Over.STOPPED, 9), "ctl stop": (Over.STOPPED, 9),
                  "safety stop": (Over.BUILD_FAILED, 1)}[case]
    assert session.over is over and sup.last_hunt == {"n": 1, "over": over.value, "exit": code}, case
    assert len(starts) == 1 and session.segments == [] and session.resumes == 0
    if case == "safety stop":
        assert t[0].reply == Reply(False, f"the hunt didn't start (SafetyStop: {stop})") and went == []
        assert session.lie_detectors == 0 and _seq(states)[-2:] == ["hunting", "idle"]
        return
    assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "not there")] and session.lie_detectors == 1
    assert t[0].reply.hunt == 1 and t[0].reply.said.startswith(START_ALARMED)
    if case == "resume off":
        assert t[0].reply == Reply(False, f"{START_ALARMED}: no resume after it (resume off): the hunt is over once "
                                          "it's answered", hunt=1)
    pages = [p[1] for p in world.pages]
    if case in ("resume off", "too little time", "ctl stop"):
        assert _seq(states)[-3:] == ["retreating", "halted (lie detector)", "idle"] and pages == []
        assert sup.wanted_park == WantedPark("after the Lie Detector", False, sup.wanted_park.t, "lie detector")
    elif case == "unanswered":
        assert pages == ["MapleStory: the Lie Detector unanswered"] and 1062.0 <= world.pages[0][0] <= 1066.0
        assert _seq(states)[-2:] == ["halted (lie detector)", "idle"] and sup.wanted_park is None
        assert f"agent: no park wanted after it ({UNANSWERED_NO_PARK})" in sup.said
    elif case == "truth booth":
        assert pages == ["MapleStory: Truth Booth"] and _seq(states)[-1] == "halted (truth booth)"
    else:
        assert _seq(states)[-1] == "halted (stopped)" and pages == [] and world.cuts == [1020.0]
        assert not [s for s in world.sent if s[0] >= 1020.0] and sup.wanted_park is None
        assert t[1].reply == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is "
                                         "sent until `ctl resume`")
    if case == "ctl stop":
        assert t[1].reply == Reply(True, "the hunt is over (stopped while it waited on the Lie Detector): nothing "
                                         "moves her with its alarm up")


def test_a_start_again_after_a_lie_detector_at_its_start_that_fails_is_paged_as_a_resumes_build(monkeypatch, states):
    """The owner's answer 3 of 2026-11-22: her start built again from scratch after a Lie Detector that stopped it, and
    failing then (the client still at a size her eyes aren't calibrated for, say), ends the hunt as a resume's build
    that fails does (Over.BUILD_FAILED, exit 1, paged critical "the hunt didn't resume", said with the part it failed
    in), nothing sent after the clear and no park of the agent's own: she stays where her retreat left her."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    error = RuntimeError("the game's client is still 3840x2160 after 180 s")
    starts = _alarmed_starts(world, sup, raises=lambda: error if starts else None)
    world.lie_detector(1002.0, 1040.0)
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    assert [s[1] for s in starts] == ["alarmed", "RuntimeError"] and session.resumes == 1
    assert session.over is Over.BUILD_FAILED and sup.last_hunt == {"n": 1, "over": "build failed", "exit": 1}
    assert [p[1:] for p in world.pages] == [("MapleStory: the hunt didn't resume", "the hunt didn't resume after the "
                                             f"Lie Detector: RuntimeError: {error}", True, "hunt_stop")]
    assert f"session: an error in its start again after the Lie Detector (RuntimeError: {error})" in sup.said
    assert [w[1:3] for w in went] == [("LIE DETECTOR", "lie_detector")] and not [s for s in world.sent if s[0] >= 1040]
    assert _seq(states)[-1] == "idle" and sup.hunter is not None and session.hunter is None


def test_a_resume_posted_as_a_hard_stop_halts_the_agent_is_queued_and_lifts_that_halt(monkeypatch, states):
    """The review of S1W-audit: `_halt_stopped` let go of the hard stop in one hold of the lock and went HALTED(STOPPED)
    in the next, so a `ctl resume` from another thread landing between them found no hard stop asked and the agent not
    halted: answered at once, "nothing to resume (hunting)", its key player unheld (Agent._resume) while the agent
    ended HALTED(STOPPED), half lifted. Both are in one hold now: posted then, it waits for the lock, finds the halt,
    is queued and lifts it at the loop's next tick ("resumed: idle"). (Forced: posted from a thread of its own as the
    halt's transition is asked, waited for 0.5 s at most before it goes on.)"""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    probe, real_to, real_halt = {}, Supervisor._to, Supervisor._halt_stopped

    def to(self, state, halt=None, why=None, **kw):
        if halt is Halt.STOPPED and "thread" not in probe:  # (the hard stop let go of: `_hard` None now)
            done = threading.Event()

            def post():
                probe["ticket"] = self.submit(Resume())
                done.set()
            probe["thread"] = threading.Thread(target=post, name="agent-ctl-1", daemon=True)
            probe["thread"].start()
            probe["answered first"] = done.wait(0.5)  # (with the lock free: answered at once, before the halt)
        real_to(self, state, halt, why, **kw)

    def halt_stopped(self, by=None):
        try:
            real_halt(self, by)
        finally:
            if "thread" in probe:  # (its post done before the loop's next tick: it takes the lock as this lets go)
                probe["thread"].join(5.0)
    monkeypatch.setattr(Supervisor, "_to", to)
    monkeypatch.setattr(Supervisor, "_halt_stopped", halt_stopped)
    t = _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1010.0, Stop(now=True))])
    assert not probe["thread"].is_alive() and probe["answered first"] is False
    assert probe["ticket"].reply == Reply(True, "resumed: idle")
    assert t[1].reply.said.startswith("stopped (ctl stop --now)") and sup.sessions[0].over is Over.STOPPED
    assert (sup.state, sup.halt) == (State.IDLE, None)


@pytest.mark.parametrize("stop", ["a hard stop", "a held stop"])
def test_the_hunter_a_start_hands_over_with_the_lie_detector_is_let_go_of_when_a_stop_came_first(monkeypatch, states,
                                                                                                 stop):
    """The review of S1X-start-ld: a hard stop (`ctl stop --now`) or a held one (`tour --loop`'s end) asked just before
    her start's next look, which finds the Lie Detector's alarm up (Hunter.look reads the alarm before her stop), has
    her start raise the alarm with the hunter its steps drove her with handed over (agent.build.AtStart: its perception
    client left open for her retreat from it). The stop's way (`_build_start`: Over.STOPPED, no retreat) dropped that
    hunter with its client open: an acting client for the agent's whole life, its map held at the perception service.
    It's let go of there: its client closed once, no retreat, nothing sent after the stop."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    starts = _alarmed_starts(world, sup)
    world.lie_detector(1002.0, 1040.0)
    held = "h1" if stop == "a held stop" else None
    t = _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 3.0), held=held)),
                                  (1001.9, Stop(now=True) if held is None else Stop(held=held))])
    session = sup.sessions[0]
    assert [s[1] for s in starts] == ["alarmed"] and starts[0][2] is not None
    assert starts[0][2].senses.feed.closed == 1  # (let go of once: not left open)
    assert session.over is Over.STOPPED and session.lie_detectors == 0 and went == [] and session.retreats == []
    assert not [s for s in world.sent if s[0] >= 1001.9]
    assert ("session: its start cut short by a hard stop" if held is None else
            "session: its start cut short, stopped (") in " ".join(sup.said)
    assert t[1].reply.said.startswith("stopped (ctl stop --now)" if held is None else "not parked: no retreat")


def test_a_start_built_again_after_a_lie_detector_at_its_start_is_held_to_a_segments_gate(monkeypatch, states):
    """The review of S1X-start-ld: her start built again from scratch after a Lie Detector at its start
    (HuntSession.start_again) went with a first start's gate alone, nobody's keyboard or mouse asked: its restore, her
    looks' bring-forward, a whole frame's read and the size fix's Alt+Enter (twice at once, its tries its own) let
    through, and each of its plans asking for focus, where the same input holds a resumed segment's back (the owner's
    answer 2 of 2026-11-19). Its whole build is held to a segment's gate now (Supervisor.front_refused, `_again`): the
    person's keys every 0.25 s from as they answer to 1050, the start again built from 1042, nothing brought forward
    (window.front_refused: the keyboard or mouse used within 10 s) till 10 s after the last, and no plan's focus all
    through it (her looks bring the game back, not her plans). The first start's build, the person asking for the hunt,
    is as before: neither asked of it. The segment after it is held as any."""
    from gamelab.agent.supervisor import FRONT_QUIET_S
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))  # (Windows' word as the agent's desktop hook is set)
    gates = []
    starts = _alarmed_starts(world, sup, took=20.0, gates=gates)
    world.lie_detector(1002.0, 1040.0)
    _keys(world, 1000.5, 1001.5, every=0.25)  # (as the hunt is asked for, and its start built)
    _keys(world, 1035.0, 1050.0, every=0.25)  # (as the person answers, and on)
    segment = []
    world.at(1070.0, lambda: segment.append((window.front_refused(), window.front_refused(plan=True))))
    world.at(1080.0, lambda: segment.append((window.front_refused(), window.front_refused(plan=True))))
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    session = sup.sessions[0]
    assert [s[1] for s in starts] == ["alarmed", "built"] and session.over is Over.TIME_UP and session.resumes == 1
    first, again = [g for g in gates if g[1] == 0], [g for g in gates if g[1] == 1]
    assert first and all(g[2:] == (None, None) for g in first) and first[0][0] < 1001.5  # (keys then: as before)
    quiet = (f"the keyboard or mouse was used within {FRONT_QUIET_S:g} s: nothing is brought forward till "
             f"{FRONT_QUIET_S:g} s after its last use")
    plans = "a hunt's start is built again after the Lie Detector: its looks bring the game back, not its plans"
    assert again[0][0] == pytest.approx(1042.0, abs=TICK_S) and again[-1][0] >= 1061.0
    assert [g[2] for g in again if g[0] < 1050.0 + FRONT_QUIET_S] == [quiet] * len(
        [g for g in again if g[0] < 1050.0 + FRONT_QUIET_S]) and len(again) > 50
    assert all(g[2] is None for g in again if g[0] >= 1050.0 + FRONT_QUIET_S)  # (10 s of quiet: brought forward)
    assert {g[3] for g in again} == {plans}  # (no plan's focus all through it)
    held = "a hunt's segment runs: its looks bring the game back, not its plans"
    assert segment == [(None, held), (None, held)] and sup._again is False


@pytest.mark.parametrize("hold", ["the hunt's start", "its resume", "a hard stop's halt"])
def test_a_state_changed_in_a_hold_of_the_lock_is_said_once_the_hold_is_let_go(monkeypatch, states, hold):
    """The review of S1X-start-ld: `_halt_stopped` went HALTED(STOPPED) in its hold of the lock with its line said
    there (`run --foreground` prints it in the console), its telemetry event and crash marker written there too, as
    `_start_hunt`'s HUNTING and `_halted`'s resume to HUNTING were: a console that stalled then (a QuickEdit selection,
    Ctrl+S) held up all that waits on the lock, every `submit` (a hard stop's, `ctl status`'s snapshot) and
    `shutdown`. Said once the hold is let go (`_holding`): a `ctl status` posted from another thread as that line is
    said is answered at once, the state it says the new one. (Forced: the line's print waits for that answer, 5 s at
    most.)"""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    line, nth = {"the hunt's start": ("agent: hunting", 1), "its resume": ("agent: hunting", 2),
                 "a hard stop's halt": ("agent: halted (stopped): stopped by ctl stop --now: nothing is sent until "
                                        "`ctl resume`", 1)}[hold]
    real, probe, seen = sup.log, {}, []

    def log(text):  # (the console's print of the agent's line: it waits for a `ctl status` from another thread)
        real(text)
        if text == line:
            seen.append(text)
        if len(seen) == nth and "thread" not in probe:
            done = threading.Event()

            def status():
                probe["reply"] = sup.submit(Status()).reply
                done.set()
            probe["thread"] = threading.Thread(target=status, name="agent-ctl-1", daemon=True)
            probe["thread"].start()
            probe["answered"] = done.wait(5.0)
    sup.log = log
    if hold == "its resume":
        world.lie_detector(1020.0, 1040.0)
    posts = [(1001.0, Hunt(HuntPolicy(0, 3.0)))] + ([(1030.0, Stop(now=True))] if hold == "a hard stop's halt" else [])
    try:
        _run(sup, world, 1300.0, posts)
    finally:
        if "thread" in probe:
            probe["thread"].join(10.0)
    assert probe["answered"] is True and not probe["thread"].is_alive()
    assert probe["reply"].ok and probe["reply"].said == line.removeprefix("agent: ")

# --- the game sent behind while she hunts (the owner's answer 2 of 2026-11-19) ----------------------------------------

def _held_player(monkeypatch) -> None:
    """The key player up as the agent's gate asks it past the ports' input (Supervisor._player_held: its mutex held,
    control.player.running; conftest's mutex is the test's own name, which nobody holds)."""
    from gamelab.control import player
    monkeypatch.setattr(player, "running", lambda name=None: True)


def _looks(world: World, sup: Supervisor, built=None) -> list:
    """Her looks' feed on each hunter a session of `sup`'s builds (at its start and afresh at a resume): the perception
    client's bring_forward as the agent's hunt has it (localization.service.ServiceClient: a game behind, or minimized
    with `restores`, which `_segment` sets while a segment runs), through the gate window.bring_to_front asks first
    (window.front_refused: the loop's own, Supervisor.front_refused); the game it brought forward in front again and
    Windows' word of it told (Supervisor.foreground). Each bring-forward kept: (when, its fault's kind). `built(n)`,
    called as the n-th stack is built (1: the start's)."""
    fronted, n = [], [0]

    class Looks:
        restores = False

        def bring_forward(self, problem):
            kinds = ("window", "minimized") if self.restores else ("window",)
            if problem.kind not in kinds or window.front_refused() is not None:
                return
            fronted.append((round(world.t, 2), problem.kind))
            world.front, world.minimized = True, False
            sup.foreground(True)
    made = sup.session_for

    def session_for(policy):
        session = made(policy)
        build = session.build

        def stack(policy):
            out = build(policy)
            out[0].senses.feed = Looks()
            n[0] += 1
            if built is not None:
                built(n[0])
            return out
        session.build = stack
        session.again = lambda policy, before: stack(policy)  # (a resume's: the fake's build, which sends nothing)
        return session
    sup.session_for = session_for
    return fronted


def _sent_behind(world: World, sup: Supervisor, at: float, back: float | None, *, minimized: bool = False,
                 told: bool = True) -> None:
    """The game sent behind at `at` by the person's click (their input then; `minimized`: minimized) and, with `back`,
    clicked to the front again then (their input too); Windows' word of each told (`told`; else not: no hook)."""
    def away():
        world.front, world.input_at = False, at
        world.minimized = minimized
        if told:
            sup.foreground(False)

    def again():
        world.front, world.minimized, world.input_at = True, False, back
        if told:
            sup.foreground(True)
    world.at(at, away)
    if back is not None:
        world.at(back, again)


def _keys(world: World, start: float, end: float, every: float = 0.5) -> None:
    """The person's keys every `every` s from `start` to `end` (Windows' last input: the World's `input_at`)."""
    t = start
    while t <= end + 1e-9:
        world.at(t, lambda t=t: setattr(world, "input_at", t))
        t += every


def test_the_game_sent_behind_three_times_in_a_minute_ends_the_hunt_and_nothing_brings_it_forward_till_ctl_hunt(
        monkeypatch, states):
    """The owner's answer 2 of 2026-11-19: while she hunts the game is brought back to the front by her looks once
    nobody has used the keyboard or mouse for FRONT_QUIET_S (the agent's gate, window.front_refused, while its loop
    runs), and sent behind the third time within a minute the hunt is over, taken over (Over.TAKEN_OVER): its stop
    asked and its plans cut at that loss, no plan after it, no retreat and no park, a page, the agent IDLE saying the
    game is the person's (`ctl hunt --wait`'s exit 9, a stop by hand), the front held until the next `ctl hunt`,
    which hunts again; the gate dropped as the loop ends."""
    from gamelab.agent.session import TAKEN_BY
    from gamelab.agent.supervisor import TAKEN_TITLE
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))  # (Windows' word as the agent's desktop hook is set)
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, None)  # (the third: the person keeps it)
    world.at(1100.4, lambda: (setattr(world, "front", True), sup.foreground(True)))  # (the next hunt's first look)
    gate, snaps = {}, []

    def ask(at):
        world.at(at, lambda: gate.update({at: (window.front_refused(), window.front_refused(plan=True))}))
    for at in (1000.5, 1010.2, 1021.0, 1035.0, 1050.0):
        ask(at)
    world.at(1020.45, lambda: setattr(world, "input_at", 1009.5))  # (nobody since 1009.5: its clicks not counted)
    world.at(1050.0, lambda: snaps.append(sup.snapshot()))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1100.0, Hunt(HuntPolicy(0, 1.0)))])
    first, second = sup.sessions
    held = "the hunt taken over (the game sent behind 3 times in 20 s while she hunted)"
    quiet = "the keyboard or mouse was used within 10 s: nothing is brought forward till 10 s after its last use"
    plans = "a hunt's segment runs: its looks bring the game back, not its plans"
    assert t[0].reply.ok and first.over is Over.TAKEN_OVER and len(first.segments) == 1
    assert first.stop.by == TAKEN_BY and world.cuts == [1030.0] and [w for w in went if w[0] < 1100.0] == []
    assert not [s for s in world.sent if 1030.0 <= s[0] < 1100.4]
    assert not [s for s in world.sent if 1010.0 <= s[0] < 1010.4 or 1020.0 <= s[0] < 1020.4]  # (behind: none)
    assert [(p[1], p[3], p[4]) for p in world.pages] == [(TAKEN_TITLE, False, "hunt_stop")]
    assert gate == {
        1000.5: (None, None),  # (between hunts)
        1010.2: (quiet, plans),
        1021.0: (None, plans),  # (in front, nobody since 1009.5)
        1035.0: (f"{held}: nothing brings the game forward until `ctl hunt`",) * 2,
        1050.0: (f"{held}: nothing brings the game forward until `ctl hunt`",) * 2}
    assert (snaps[0].state, snaps[0].why) == (State.IDLE, f"{held}: nothing brings the game forward until `ctl hunt`")
    assert snaps[0].last_hunt == {"n": 1, "over": "taken over", "exit": 9}
    assert t[1].reply.ok and second.over is Over.TIME_UP and sup.front_held() is None
    assert [s for s in world.sent if s[0] >= 1100.4 and s[1] == "hunt"]
    assert _seq(states) == ["waiting", "idle", "hunting", "idle", "hunting", "parking", "idle"]
    assert ("agent: the game sent behind while she hunts (2 within 60 s; 3 end the hunt): brought back once nobody "
            "has used the keyboard or mouse for 10 s") in sup.said
    assert f"agent: a hunt asked for: the game may be brought to the front again (it wasn't since {held})" in sup.said
    sup.front.hold("after its loop")
    assert sup.front_refused() is not None and window.front_refused() is None  # (the loop over: its gate dropped)


def test_after_a_takeover_only_ctl_hunt_lifts_the_fronts_hold(monkeypatch, states):
    """The owner's answer 2 of 2026-11-19: after a hunt taken over nothing brings the game forward until a new `ctl
    hunt`. The audit of S1 found that held by the hunt's two lifts alone (`_on_hunt`, `_start_hunt`) and tested
    through hunts alone: `ctl resume` (nothing to resume), `ctl park`, `ctl stop`, a hard stop and the `ctl resume` out
    of it, each between the takeover and the next hunt, leave the hold: the agent's gate refuses a bring-forward and a
    plan's focus (her pet's tend asks for one: it would bring the game forward), a plan sent then asks none; the next
    `ctl hunt` lifts it."""
    import json
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, None)  # (the third: the person keeps it)
    world.at(1100.4, lambda: (setattr(world, "front", True), sup.foreground(True)))  # (the next hunt's first look)
    seen = {}

    def look(tag: str) -> None:
        focus = None
        if client.stopped() is None:  # (a plan sent now, as her pet's tend's: whether it asks for the game's focus)
            plan = client.send([[0, "left", "down"]], name="look")
            focus = json.loads((client.INBOX / f"{plan}.json").read_text(encoding="utf-8"))["focus"]
            assert client.cancel(plan)
        seen[tag] = (sup.front_held(), window.front_refused(), window.front_refused(plan=True), focus)
    for tag, at in (("taken over", 1035.0), ("ctl resume", 1041.0), ("ctl park", 1056.0), ("ctl stop", 1066.0),
                    ("the hard stop", 1075.0), ("ctl resume out of it", 1085.0), ("ctl hunt", 1100.6)):
        world.at(at, lambda tag=tag: look(tag))
    t = _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1040.0, Resume()), (1050.0, Park()),
                                  (1060.0, Stop()), (1070.0, Stop(now=True)), (1080.0, Resume()),
                                  (1100.0, Hunt(HuntPolicy(0, 1.0)))])
    held = "the hunt taken over (the game sent behind 3 times in 20 s while she hunted)"
    gate = f"{held}: nothing brings the game forward until `ctl hunt`"
    assert sup.sessions[0].over is Over.TAKEN_OVER and t[1].reply.said.startswith("nothing to resume (idle: ")
    blocked = Reply(False, "not parked: blocked: the game isn't in front; a park wanted, the guard's")
    assert t[2].reply == t[3].reply == blocked  # (`ctl park`'s and `ctl stop`'s park: the game not brought forward)
    assert [w for w in went if w[0] < 1100.0] == []
    assert t[5].reply == Reply(True, f"resumed: idle: {gate}")
    for tag in ("taken over", "ctl resume", "ctl park", "ctl stop", "ctl resume out of it"):
        assert seen[tag] == (held, gate, gate, False), tag
    assert seen["the hard stop"] == (held, gate, gate, None)
    assert seen["ctl hunt"][:3] == (None, None, "a hunt's segment runs: its looks bring the game back, not its plans")
    assert sup.sessions[1].over is Over.TIME_UP


def test_a_takeover_with_the_alarm_up_leaves_no_park_wanted_at_its_clear(monkeypatch, states):
    """Taken over with the Lie Detector's alarm up as the session ends: no retreat of the agent's own from it (the
    person is at the PC), nothing cut (the alarm up), HALTED on it, and no park wanted once it clears and its pass
    dialog is seen gone (the game clicked back to the front at 1048: its look not known before), owner question 74's
    park after the Lie Detector isn't the guard's to make after a takeover (she's the person's), said for that reason,
    not an unanswered test's (the review of U4); then IDLE, held."""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1010.0, 1010.4)
    _sent_behind(world, sup, 1020.0, 1020.4)
    _sent_behind(world, sup, 1030.0, 1048.0)
    world.lie_detector(1029.9, 1045.0)  # (up just before the third loss, after the hunt's last look)
    seen = {}
    world.at(1044.0, lambda: seen.update(at_1044=(sup.state, sup.halt, sup.wanted_park)))
    _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert sup.sessions[0].over is Over.TAKEN_OVER and went == [] and world.cuts == []  # (no cut with the alarm up)
    assert seen["at_1044"] == (State.HALTED, Halt.LIE_DETECTOR, None)
    assert sup.wanted_park is None and "agent: no park wanted after it (she may not be where she was)" not in sup.said
    assert "agent: no park wanted after it (the hunt was taken over: she's the person's)" in sup.said
    assert _seq(states)[-2:] == ["halted (lie detector)", "idle"] and sup.front_held() is not None


RESUMES = ["in front", "behind", "minimized", "not heard", "mutex free", "stopped", "behind once resumed",
           "seen again"]


@pytest.mark.parametrize("case", RESUMES)
def test_a_resume_waits_for_the_game_in_front_or_ten_quiet_seconds_and_sends_nothing_meanwhile(monkeypatch, states,
                                                                                               case):
    """(the owner's answers 2 and 5 of 2026-11-19) After an answered Lie Detector the hunt resumes RESUME_SETTLE_S after
    the clear with the game in front, as before; with the game sent behind (or minimized) by the person's click as
    they answered it, and their keys going on: HALTED, its why the resume's wait (the same words at every tick: said
    once), nothing sent and nothing brought forward till FRONT_QUIET_S after their last key (1076), then, its pass
    dialog not known with the game behind (as the live look has it: its frames unfit), the game brought to the front by
    the agent itself to look at it (restored too; not a move of hers), and HUNTING once a look since has it gone for
    DIALOG_GONE_S (1078: the review of S1Z-ld-dialog found the resume held for good, nothing bringing the game forward
    to look); with Windows telling nothing of the foreground's changes, only once the game is clicked to the front
    (1090, its dialog seen gone 1092), and so with no key player up (PLAYER_INFO's pid alive, but no player holding its
    mutex); a `ctl stop` meanwhile ends it (Over.STOPPED: no resume, no park). Resumed with
    the game in front, then sent behind at once with keys for 8 s: not brought back till 10 s after the last one, one
    loss, the hunt going on. The Lie Detector seen again in a wait gone on past alarm_wait_s since the halt: halted on
    it, Over.UNANSWERED only alarm_wait_s after that sighting."""
    from gamelab.agent.supervisor import RESUME_WAITS
    if case != "mutex free":
        _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    fronted = _looks(world, sup)
    if case != "not heard":
        world.at(1000.2, lambda: sup.foreground(True))
    world.lie_detector(1031.0, 1060.0)
    waits, posts = None, [(1001.0, Hunt(HuntPolicy(0, 3.0, alarm_wait_s=60.0)))]
    if case in ("behind", "minimized", "not heard", "mutex free", "stopped"):
        _sent_behind(world, sup, 1058.0, None, minimized=case == "minimized", told=case != "not heard")
        _keys(world, 1058.5, 1066.0)  # (keys till 6 s after the clear)
        noun = "the game isn't in front"
        waits = {"not heard": f"{noun} and Windows tells nothing of the foreground's changes: the hunt resumes once "
                              "the game is in front",
                 "mutex free": f"{noun} and no key player is up: the hunt resumes once the game is in front"}.get(
            case, f"{noun} and the keyboard or mouse is in use: the hunt resumes once it's in front, or 10 s after the "
                  "last input, brought back then")
    if case in ("not heard", "mutex free"):
        world.at(1090.0, lambda: (setattr(world, "front", True), setattr(world, "input_at", 1090.0)))  # (a click)
    if case == "stopped":
        posts.append((1070.0, Stop()))
    if case == "behind once resumed":
        _sent_behind(world, sup, 1062.3, None)  # (as its first look is taken)
        _keys(world, 1062.5, 1070.0)  # (her last key at 1070.0: 10 s quiet at 1080.0)
    if case == "seen again":  # (the person keeps typing past alarm_wait_s since the halt, then the test comes again)
        _sent_behind(world, sup, 1058.0, None)
        _keys(world, 1058.5, 1110.0)
        world.lie_detector(1100.0, None)
    whys = []
    world.at(1070.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1250.0, posts)
    session = sup.sessions[0]
    hunting = [at for at, s in states if s == "hunting"]
    resumed = hunting[1] if len(hunting) > 1 else None
    plans = [s[0] for s in world.sent if s[1] == "hunt" and s[0] >= 1060.0]
    if case == "in front":
        assert 1062.0 <= resumed <= 1062.0 + TICK_S and fronted == [] and session.resumes == 1
        assert session.over is Over.TIME_UP and plans[0] < 1063.0
        return
    if case == "stopped":
        assert session.over is Over.STOPPED and session.resumes == 0 and resumed is None and fronted == []
        assert [w[2] for w in went] == ["lie_detector"] and plans == []
        assert sup.said.count(f"session: its resume waits: {waits}") == 1 and whys == [f"{RESUME_WAITS}: {waits}"]
        return
    if case == "seen again":
        assert session.over is Over.UNANSWERED and session.resumes == 0 and plans == [] and fronted == []
        unanswered = [p for p in world.pages if p[1] == "MapleStory: the Lie Detector unanswered"]
        assert len(unanswered) == 1 and 1160.0 <= unanswered[0][0] <= 1160.0 + TICK_S, world.pages
        return
    if case == "behind once resumed":
        assert 1062.0 <= resumed <= 1062.0 + TICK_S and session.over is Over.TIME_UP
        assert fronted and 1080.0 <= fronted[0][0] <= 1080.5 and len(sup.front.lost) == 1, fronted
        assert not [t for t in plans if 1062.3 <= t < fronted[0][0]] and [t for t in plans if t > fronted[0][0]]
        return
    quiet_at = 1090.0 if case in ("not heard", "mutex free") else 1076.0
    resumes_at = quiet_at + DIALOG_GONE_S  # (its pass dialog seen gone by looks since the game came to the front)
    assert resumes_at <= resumed <= resumes_at + TICK_S and session.resumes == 1 and session.over is Over.TIME_UP
    assert not [t for t in plans if t < resumed] and whys == [f"{RESUME_WAITS}: {waits}"]
    assert sup.said.count(f"session: its resume waits: {waits}") == 1 and fronted == []  # (in front as it resumed)
    if case in ("not heard", "mutex free"):
        assert world.fronted == []  # (clicked to the front: nothing brought forward)
        return
    assert world.fronted == [pytest.approx(quiet_at, abs=TICK_S)] and f"session: {LOOK_FRONT}" in sup.said
    assert len(sup.front.lost) == 0  # (sent behind while halted: no loss; brought back: none either)


def _taken_page(why: str) -> str:
    """A takeover's page in a hunt's resume's wait that left its Lie Detector's pass dialog not seen gone
    (Supervisor._taken_waiting: TAKEN_PAGE, then TAKEN_DIALOG, the review of 43363950)."""
    from gamelab.agent.supervisor import TAKEN_DIALOG, TAKEN_PAGE
    return f"{TAKEN_PAGE.format(why=why)} {TAKEN_DIALOG[0].upper()}{TAKEN_DIALOG[1:]}."


RESUME_LOSS = ("agent: the game sent behind in the hunt's wait to resume after the Lie Detector ({n} within 60 s; 3 end "
               "the hunt): brought back by the agent to look at the Lie Detector's pass dialog once nobody has used the "
               "keyboard or mouse for 10 s")
RESUME_BOUNDS = ["taken over", "taken over, her retreat short", "two, then a quiet minute",
                 "the agent's own bring-forward"]


@pytest.mark.parametrize("case", RESUME_BOUNDS)
def test_the_game_sent_behind_after_a_resumes_own_bring_forward_is_a_loss_three_in_a_minute_taking_the_hunt_over(
        monkeypatch, states, case):
    """The call stated to the owner with run J's hand-off, (ii): a hunt's resume after a Lie Detector waits for its pass
    dialog seen gone, and with the game behind the agent brings it to the front itself to look once nobody has used
    the keyboard or mouse for 10 s (Supervisor._resume_front). That wait had no bound: run J's probe had the game
    pulled forward 26 times in 5 minutes, the person sending it behind each time, the dialog left up, no loss counted.
    Now each time the game is sent behind from the agent's own first bring-forward in that wait on is a loss, as while
    she hunts (FrontWatch.count), and 3 within 60 s end the hunt taken over, as in a segment. A hunt from 1001, the Lie
    Detector 1031 to 1050 answered at the game, its pass dialog up from 1045 and left up, the person back at their own
    window at 1061 (no bring-forward of the agent's own yet: no loss), the agent's look bringing the game forward 10 s
    after their last input each time (1071, 1084, 1097):
    - "taken over": the person sends it behind 3 s after each (1074, 1087, 1100): the third ends the hunt
      (Over.TAKEN_OVER, `ctl hunt --wait`'s 9) with its plans cut, no park of the agent's own and none wanted, paged,
      the front held, nothing brought forward after it (the person quiet from then), `ctl status` having said the rule
      from the first bring-forward on (RESUME_LOSSES) and WAITING on the dialog after it, its last look having had it
      up, every park of hers held till a look has that dialog not up (TAKEN_UNSEEN: the agent isn't halted on it);
    - "taken over, her retreat short": the same with her retreat from the Lie Detector stopping short of a safe place,
      a park wanted after it ("not parked: too late"): dropped at the takeover, none made or kept for the next start
      (the review of ac3c5f24 found no test failing without that drop, her retreat having got her there);
    - "two, then a quiet minute": sent behind after the first two (1074, 1087), then left in front past a minute with
      the dialog up, then sent behind once more (1150): one loss within 60 s, no takeover; brought forward again
      (1160), the dialog closed by the Violetta watcher's click (1170): the hunt resumes;
    - "the agent's own bring-forward": sent behind after the first two, three departures within 26 s with the one
      before the agent's first bring-forward, then left in front after the third (1097), the dialog closed by the
      Violetta watcher's click (1105): two losses, no takeover (neither that first departure nor a bring-forward of the
      agent's own is one), the hunt resumes once the dialog is seen gone (1107), to its time (1181: 3 minutes); sent
      behind three times between hunts after it (1190, 1195, 1200): no loss, its wait's count over with it."""
    from gamelab.agent.session import TAKEN_BY
    from gamelab.agent.supervisor import RESUME_LOSSES, TAKEN_DIALOG, TAKEN_UNSEEN
    _grinds(monkeypatch, world := World())
    short = case == "taken over, her retreat short"
    went = _moves(monkeypatch, world, there=not short)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)  # (the test answered at the game)
    world.pass_dialog(1045.0, True)
    taken_over = case.startswith("taken over")
    sent_behind, again = [], 3 if taken_over else 2

    def away():  # (the person back at their own window: Alt+Tab, their input, Windows telling it)
        if not world.front:
            return
        world.front, world.input_at = False, world.t
        sent_behind.append(round(world.t, 2))
        sup.foreground(False)
    world.at(1061.0, away)
    world.told.append(lambda front: world.at(world.t + 3.0, away) if front and len(world.fronted) <= again else None)
    if case == "two, then a quiet minute":
        world.at(1150.0, away)
        _ok_clicked(world, 1170.0)
    elif case == "the agent's own bring-forward":
        _ok_clicked(world, 1105.0)
        for at in (1190.0, 1195.0, 1200.0):  # (between hunts)
            _sent_behind(world, sup, at, at + 2.0)
    whys, wanted = {}, {}
    for at in (1060.0, 1080.0, 1200.0):
        world.at(at, lambda at=at: whys.update({at: (sup.snapshot().state, sup.snapshot().why)}))
    world.at(1099.0, lambda: wanted.update(before=sup.wanted_park))  # (before the third)
    minutes = 3.0 if case == "the agent's own bring-forward" else 10.0
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, minutes)))])
    session = sup.sessions[0]
    near = [pytest.approx(t, abs=TICK_S + 0.01) for t in (1071.0, 1084.0, 1097.0)]
    rule = RESUME_LOSSES.format(losses=3, window=60.0)
    assert [w for w in went if w[0] > 1040.0 and w[2] != "lie_detector" and w[0] < 1100.5] == []  # (no park of hers)
    assert whys[1060.0] == (State.HALTED, f"{RESUME_WAITS}: {DIALOG_UP}"), whys  # (before its first bring-forward)
    assert whys[1080.0] == (State.HALTED, f"{RESUME_WAITS}: the game isn't in front and the keyboard or mouse is in "
                                          "use: the hunt resumes once it's in front, or 10 s after the last input, "
                                          f"brought back then; {rule}"), whys
    assert sup.said.count(RESUME_LOSS.format(n=1)) == (2 if case == "two, then a quiet minute" else 1), sup.said
    assert RESUME_LOSS.format(n=2) in sup.said and RESUME_LOSS.format(n=3) not in sup.said
    if taken_over:
        assert sent_behind == [1061.0, *(pytest.approx(t + 3.0, abs=TICK_S + 0.01) for t in (1071.0, 1084.0, 1097.0))]
        assert world.fronted == near, world.fronted  # (nothing brought forward after the third)
        taken = (f"the game sent behind 3 times in {sent_behind[3] - sent_behind[1]:.0f} s in the hunt's wait to "
                 "resume after the Lie Detector")
        assert [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "not there" if short else "there")]
        before = wanted["before"]  # (the park her retreat left wanted, before the takeover)
        assert (before is None if not short else (before.why, before.by) == ("not parked: too late", "lie detector"))
        assert session.over is Over.TAKEN_OVER and session.resumes == 0 and sup.wanted_park is None, sup.wanted_park
        assert sup.last_hunt == {"n": 1, "over": "taken over", "exit": 9} and world.cuts == [sent_behind[3]]
        assert [p[1:] for p in world.pages] == [(TAKEN_TITLE, _taken_page(taken), False, "hunt_stop")]
        assert sup.front_held() == f"{TAKEN_BY} ({taken})" and f"session: taken over ({taken}): no retreat, no park, " \
                                                               "no resume" in sup.said
        assert f"session: {TAKEN_DIALOG}" in sup.said  # (the dialog's wait has no bound after it: said, and paged)
        assert whys[1200.0] == (State.WAITING, DIALOG_LEFT) and went == [w for w in went if w[0] < 1040.0], whys
        assert not [s for s in world.sent if s[0] > 1050.0] and sup.front_refused() is not None
        assert marker.read()["wanted"] is None  # (no park of hers kept for the next start either)
        assert sup.park_unseen() == TAKEN_UNSEEN  # (every park of hers held till a look has the dialog not up)
        return
    assert session.over is not Over.TAKEN_OVER and sup.front.taken is None and session.resumes == 1
    assert [p for p in world.pages if p[1] == TAKEN_TITLE] == [] and sup.front_held() is None
    resumed = _spans(states, "hunting", 1300.0)[1][0]
    if case == "two, then a quiet minute":
        assert sent_behind == [1061.0, pytest.approx(1074.0, abs=TICK_S + 0.01),
                               pytest.approx(1087.0, abs=TICK_S + 0.01), 1150.0], sent_behind
        assert world.fronted == [*near, pytest.approx(1160.0, abs=TICK_S + 0.01)], world.fronted
        assert list(sup.front.lost) == [1150.0] and resumed == pytest.approx(1172.0, abs=TICK_S + 0.01)
        return
    assert sent_behind == [1061.0, pytest.approx(1074.0, abs=TICK_S + 0.01), pytest.approx(1087.0, abs=TICK_S + 0.01)]
    assert world.fronted == near and list(sup.front.lost) == sent_behind[1:], (world.fronted, sup.front.lost)
    assert resumed == pytest.approx(1107.0, abs=TICK_S + 0.01) and session.over is Over.TIME_UP, resumed


def test_a_resumes_look_that_windows_doesnt_bring_forward_starts_no_loss_count(monkeypatch, states):
    """The call stated to the owner with run J's hand-off, (ii), counts each send-behind of the game after the agent's
    own bring-forward in a hunt's resume's wait (FrontWatch.count, set as its look's bring-forward begins). One that
    doesn't come (Windows' foreground lock: nothing done, `brings` off till 1090) starts none: the person clicking the
    game to the front themselves (1075) and away again (1078) is no loss; the look that comes (1090) starts the count,
    and the dialog closed by the Violetta watcher's click with the game in front (1100) has the hunt resume, no loss
    counted."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    world.brings = False
    world.at(1090.0, lambda: setattr(world, "brings", True))
    _sent_behind(world, sup, 1061.0, None)  # (back to their own window)
    _sent_behind(world, sup, 1075.0, 1076.0)  # (the game clicked to the front by them at 1076 ...)
    world.at(1078.0, lambda: (setattr(world, "front", False), setattr(world, "input_at", 1078.0),
                              sup.foreground(False)))  # (... and away again)
    _ok_clicked(world, 1100.0)
    _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    assert world.fronted == [pytest.approx(1090.0, abs=TICK_S + 0.01)] and session.resumes == 1, world.fronted
    assert len(sup.front.lost) == 0 and not [line for line in sup.said if "the game sent behind" in line], sup.said
    assert ("session: the game not brought to the front to look at the Lie Detector's pass dialog (Windows didn't "
            "bring it there)") in sup.said


def _resume_losses(world: World, sup: Supervisor, losses: int, third=None, *, first: float = 1061.0) -> list:
    """The person back at their own window at `first` (Alt+Tab: their input, Windows telling it), then sending the game
    behind 3 s after each of the agent's own bring-forwards in a hunt's resume's wait, `losses` times, the last of them
    by `third` where given (it's handed the send-behind, `away`, to tell when it will) and none after: when each went,
    in turn."""
    went = []

    def away():
        if not world.front:
            return
        world.front, world.input_at = False, world.t
        went.append(round(world.t, 2))
        sup.foreground(False)

    def told(front):
        n = len(world.fronted)
        if not front or n > losses:
            return
        if n == losses and third is not None:
            world.at(world.t + 3.0, lambda: third(away))
        else:
            world.at(world.t + 3.0, away)
    world.at(first, away)
    world.told.append(told)
    return went


class _Record(dict):
    """The Lie Detector's record as a hunt's resume's wait keeps it (its `info`, from the last look that had the alarm
    up), whose `forms` read (the wait's Truth Booth check) runs `fire`'s entries first, once each: a change of the
    foreground told on the agent's desktop thread as the wait goes from its read of the takeover to its read of a
    stop."""

    def __init__(self, record: dict, fire: list):
        super().__init__(record)
        self.fire = fire

    def get(self, key, default=None):
        while key == "forms" and self.fire:
            self.fire.pop(0)()
        return super().get(key, default)


def test_a_takeover_told_as_the_resumes_wait_reads_a_stop_is_the_takeover_all_the_same(monkeypatch, states):
    """The review of ac3c5f24: a hunt's resume's wait read the takeover (FrontWatch.taken) at each of its looks, then
    the session's stop; the third loss told on the agent's desktop thread in between (FrontWatch.told sets the takeover,
    then asks the session's stop, TAKEN_BY: Supervisor._front_taken) was taken for a plain stop: Over.STOPPED
    ("stopped while halted (the hunt taken over): no resume"), no takeover page, the park her retreat had left wanted
    kept (short of a safe place here: "not parked: too late"), the cycle handed over and the agent halted on it, `ctl
    hunt` refused there, the dialog's page its only one. It's the takeover's end now, whatever else that look reads, a
    hard stop aside, as a segment's takeover is whatever ended the segment. Forced: the third send-behind (after the
    agent's look at 1097) told inside that look's Truth Booth check, between the two reads."""
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    fire = []
    world.at(1049.0, lambda: setattr(world, "alarm", _Record(world.alarm, fire)))  # (the cycle's last record up)
    sent_behind = _resume_losses(world, sup, 3, third=fire.append)
    whys = {}
    world.at(1200.0, lambda: whys.update({1200.0: (sup.snapshot().state, sup.snapshot().why)}))
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    assert len(sent_behind) == 4 and sent_behind[3] == pytest.approx(1100.0, abs=TICK_S + 0.01), sent_behind
    taken = (f"the game sent behind 3 times in {sent_behind[3] - sent_behind[1]:.0f} s in the hunt's wait to resume "
             "after the Lie Detector")
    assert session.over is Over.TAKEN_OVER and sup.last_hunt == {"n": 1, "over": "taken over", "exit": 9}
    assert [p[1:] for p in world.pages] == [(TAKEN_TITLE, _taken_page(taken), False, "hunt_stop")]
    assert sup.wanted_park is None and [w[1:] for w in went] == [("LIE DETECTOR", "lie_detector", "not there")]
    assert f"session: taken over ({taken}): no retreat, no park, no resume" in sup.said
    assert not [line for line in sup.said if line.startswith("session: stopped while halted")], sup.said
    assert whys[1200.0] == (State.WAITING, DIALOG_LEFT), whys  # (not halted on its cycle: `ctl hunt` takes the hold)


@pytest.mark.parametrize("when", ["as it decides to resume", "as it resumes"])
def test_a_takeover_counted_as_a_resume_is_decided_builds_nothing_again_and_one_told_after_it_is_no_loss(
        monkeypatch, states, when):
    """The review of ac3c5f24: a hunt's resume's wait counted the game's send-behinds till its end, after the resume was
    decided too (`resumed`, read before HUNTING was told and said, its line, telemetry event and crash marker written:
    time for the desktop's thread to run). A third told then had the session resume with the takeover counted, its
    plain stop asked (TAKEN_BY: agent.session.Stop.stopping says nothing of it), and a start the Lie Detector stopped
    (here at 1002, its start built from 1001) built again from scratch, its HP's wait, chat box and stat window let
    through. The wait's count is over before a resume is decided now (FrontWatch.count), and it resumes only with none
    counted. The person answers at the game, its pass dialog up from 1037 and left up, the clear at 1040; back at their
    own window at 1050, the agent's look brings the game forward at 1060 and 1073, the person sending it behind 3 s
    after each; its look at 1086, the dialog closed by the Violetta watcher's click at 1088, the resume due at 1090:
    - "as it decides to resume": the third send-behind told as it reads the game in front for it (Supervisor
      ._resume_waits), the Supervisor told of the takeover a moment later (FrontWatch.on_taken, after its lock, as on
      the desktop's thread): taken over then (Over.TAKEN_OVER, paged), her start not built again, nothing sent;
    - "as it resumes": told as it goes to HUNTING, past its count: no loss (as between segments), no takeover, her
      start built again, the person bringing the game back at 1100, the hunt to its time."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    starts = _alarmed_starts(world, sup)
    world.lie_detector(1002.0, 1040.0)
    _typed(world, 1010.0, 1036.0)  # (the test answered at the game)
    world.pass_dialog(1037.0, True)
    _ok_clicked(world, 1088.0)
    fire = []
    sent_behind = _resume_losses(world, sup, 3, third=fire.append, first=1050.0)
    if when == "as it decides to resume":
        real, told = Supervisor._resume_waits, sup.front.on_taken

        def resume_waits(self):
            why = real(self)
            while why is None and fire:  # (it says the hunt may resume: the game in front)
                fire.pop(0)()
            return why
        monkeypatch.setattr(Supervisor, "_resume_waits", resume_waits)
        sup.front.on_taken = lambda why: world.at(world.t + 0.05, lambda: told(why))  # (after FrontWatch's lock)
    else:
        real_to = sup._to

        def to(state, halt=None, why=None, **kw):
            while state is State.HUNTING and world.t > 1080.0 and fire:  # (the resume's HUNTING, told)
                fire.pop(0)()
            return real_to(state, halt, why, **kw)
        sup._to = to
        world.at(1100.0, lambda: (setattr(world, "front", True), setattr(world, "input_at", 1100.0),
                                  sup.foreground(True)))  # (the person clicks the game back)
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    session = sup.sessions[0]
    near = [pytest.approx(t, abs=TICK_S + 0.01) for t in (1060.0, 1073.0, 1086.0)]
    assert world.fronted == near and len(sent_behind) == 4, (world.fronted, sent_behind)
    assert sent_behind[3] == pytest.approx(1090.0, abs=TICK_S + 0.01), sent_behind  # (the third, as it resumed)
    if when == "as it decides to resume":
        taken = (f"the game sent behind 3 times in {sent_behind[3] - sent_behind[1]:.0f} s in the hunt's wait to "
                 "resume after the Lie Detector")
        assert session.over is Over.TAKEN_OVER and session.resumes == 0 and [s[1] for s in starts] == ["alarmed"]
        assert [p[1:] for p in world.pages] == [(TAKEN_TITLE, _taken_page(taken), False, "hunt_stop")]
        assert not [s for s in world.sent if s[0] > 1040.0] and sup.wanted_park is None, world.sent
        assert sup.last_hunt == {"n": 1, "over": "taken over", "exit": 9}
        return
    assert sup.front.taken is None and list(sup.front.lost) == pytest.approx(sent_behind[1:3]), sup.front.lost
    assert session.over is Over.TIME_UP and session.resumes == 1 and [s[1] for s in starts] == ["alarmed", "built"]
    assert [p for p in world.pages if p[1] == TAKEN_TITLE] == [] and sup.front_held() is None
    assert [s for s in world.sent if s[1] == "hunt" and s[0] >= 1100.0], world.sent  # (the hunt went on)


def test_a_lie_detector_seen_again_in_a_resumes_wait_counts_no_loss_till_the_agents_next_look(monkeypatch, states):
    """The review of ac3c5f24: from the agent's own bring-forward to look at the pass dialog in a hunt's resume's wait
    (1071 here), the count of the game's send-behinds went on while the Lie Detector's alarm was read up again in that
    wait (a new sighting, or the cycle seen again after its clear: 1080 to 1120), where the person answers it at the
    game and nothing of the agent's brings it forward, as none counts through a Lie Detector in a segment: their
    Alt+Tabs to look something up meanwhile (1090, 1098, 1106, the game clicked back each time) took the hunt over, its
    alarm up, each said as brought back by the agent's look, and `ctl status` saying only that the hunt waited on it.
    None counts while its alarm is up now, nor after its clear till the agent's next bring-forward (none here: the
    person leaves the game in front from 1110), `ctl status` saying no rule meanwhile; the dialog closed by the
    Violetta watcher's click (1125), the hunt resumes."""
    from gamelab.agent.supervisor import HALTED_WHY
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    world.lie_detector(1080.0, 1120.0)  # (seen again: the person answers it at the game)
    _sent_behind(world, sup, 1061.0, None)  # (back to their own window: the agent's look at 1071)
    for at, back in ((1090.0, 1094.0), (1098.0, 1102.0), (1106.0, 1110.0)):  # (Alt+Tab, the game clicked back)
        _sent_behind(world, sup, at, back)
    _ok_clicked(world, 1125.0)
    whys = {}
    for at in (1095.0, 1123.0):
        world.at(at, lambda at=at: whys.update({at: (sup.snapshot().state, sup.snapshot().why)}))
    _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    session = sup.sessions[0]
    assert world.fronted == [pytest.approx(1071.0, abs=TICK_S + 0.01)], world.fronted
    assert session.over is not Over.TAKEN_OVER and sup.front.taken is None and session.resumes == 1
    assert len(sup.front.lost) == 0 and not [line for line in sup.said if "the game sent behind" in line], sup.said
    assert [p for p in world.pages if p[1] == TAKEN_TITLE] == []
    assert whys == {1095.0: (State.HALTED, HALTED_WHY), 1123.0: (State.HALTED, f"{RESUME_WAITS}: {DIALOG_UP}")}, whys
    assert _spans(states, "hunting", 1300.0)[1][0] == pytest.approx(1127.0, abs=TICK_S + 0.01)


@pytest.mark.parametrize("then", ["a quit", "the dialog closed at the game"])
def test_a_hunt_taken_over_in_its_resumes_wait_holds_her_parks_till_a_look_has_its_pass_dialog_not_up(
        monkeypatch, states, then):
    """The review of ac3c5f24: a hunt taken over in its resume's wait (Supervisor._taken_waiting) ends the session with
    its pass dialog not seen gone (the only time its losses count there) and its cycle not handed over, so the agent
    isn't halted on it after (WAITING on the dialog last seen up, or IDLE), and nothing held a park of hers for a look
    at it but a look that had seen it up: a `ctl stop --quit` typed at a console after it (1150, the front held, the
    game behind) kept its park for the next start with nothing said of the dialog (the crash marker's `dialog`), that
    start's guard holding it for no look, where the same quit asked in that wait kept it held (the cycle waited out,
    marker.UNSEEN). Every park of hers is held now till a look has the dialog not up (`park_unseen`: TAKEN_UNSEEN in
    this run, the dialog kept with marker.UNSEEN for the next start, KEPT_WHEN its reply's words); "the dialog closed at
    the game": the person brings the game back (1150) and closes it (1155), a look having it not up: the hold dropped,
    said."""
    from gamelab.agent.supervisor import TAKEN_UNSEEN
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    sent_behind = _resume_losses(world, sup, 3)
    held = {}
    for at in (1140.0, 1160.0):
        world.at(at, lambda at=at: held.update({at: sup.park_unseen()}))
    posts = [(1001.0, Hunt(HuntPolicy(0, 10.0)))]
    if then == "a quit":
        posts.append((1150.0, Stop(quit=True)))
    else:
        world.at(1150.0, lambda: (setattr(world, "front", True), setattr(world, "input_at", 1150.0),
                                  sup.foreground(True)))
        world.at(1155.0, lambda: (setattr(world, "dialog", False), setattr(world, "dialog_since", 1155.0),
                                  setattr(world, "input_at", 1155.0)))  # (their click on its OK)
    t = _run(sup, world, 1300.0, posts)
    assert len(sent_behind) == 4 and sup.sessions[0].over is Over.TAKEN_OVER
    assert held[1140.0] == TAKEN_UNSEEN and went == [w for w in went if w[0] < 1040.0], held
    lifted = ("agent: a look has had the Lie Detector's pass dialog not up since the agent's start: her parks aren't "
              "held for it any more")
    if then == "a quit":
        kept = marker.read()["wanted"]
        assert kept["by"] == "ctl stop" and marker.read()["dialog"] == DIALOG_KEPT, kept
        assert not t[1].reply.ok and KEPT_WHEN in t[1].reply.said, t[1].reply
        assert lifted not in sup.said
        return
    assert held[1160.0] is None and lifted in sup.said and sup.park_unseen() is None
    assert sup.wanted_park is None and marker.read()["wanted"] is None and marker.read()["dialog"] is None


def test_a_hard_stop_read_at_the_look_that_takes_a_resumes_wait_over_keeps_no_park_after_it(monkeypatch, states):
    """The review of 43363950: a hard stop asked in a hunt's resume's wait (1099.9), the third loss counted before the
    wait's next look (the person sending the game behind at 1100, 3 s after the agent's look at 1097): the hard stop's
    end wins, as in a segment (Over.STOPPED, its cycle handed over and kept for `ctl resume`: `_own_cycle`), but that
    cycle wanted the park after it as one never taken over does, so after `ctl resume` (1130) and the dialog closed at
    the game (1165) the agent wanted a park of its own after a counted takeover (her retreat from the Lie Detector
    short: "not parked: too late"), the front still held. None now (TAKEN_NO_PARK: the takeover's rule). (The hard
    stop's end over the takeover's, no takeover page, its cycle kept: `_halted`'s hard-stop aside, which no test had
    shown.)"""
    from gamelab.agent.supervisor import TAKEN_NO_PARK
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, there=False)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    sent_behind = _resume_losses(world, sup, 3)
    world.at(1160.0, lambda: (setattr(world, "front", True), setattr(world, "input_at", 1160.0),
                              sup.foreground(True)))  # (the person brings the game back ...)
    world.at(1165.0, lambda: (setattr(world, "dialog", False), setattr(world, "dialog_since", 1165.0),
                              setattr(world, "input_at", 1165.0)))  # (... and closes the dialog: their click on its OK)
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1099.9, Stop(now=True)), (1130.0, Resume())])
    assert len(sent_behind) == 4 and sup.sessions[0].over is Over.STOPPED and t[2].reply.ok, (sent_behind, t[2].reply)
    assert [w[1:4] for w in went] == [("LIE DETECTOR", "lie_detector", "not there")], went
    assert sup.front.taken is not None and sup.front_held() is not None  # (the takeover counted: the front held)
    assert [p for p in world.pages if p[1] == TAKEN_TITLE] == []  # (the hard stop's end: no takeover's page)
    assert f"agent: no park wanted after it ({TAKEN_NO_PARK})" in sup.said, [x for x in sup.said if "park" in x][-6:]
    assert sup.wanted_park is None and _seq(states)[-1] == "idle", (sup.wanted_park, _seq(states))
    assert all(at <= 1100.0 for at in world.fronted) and not [x for x in world.sent if x[0] > 1050.0], world.fronted


@pytest.mark.parametrize("stop", ["ctl stop", "ctl stop --quit"])
def test_a_stop_read_at_the_look_that_takes_a_resumes_wait_over_is_answered_in_the_takeovers_words(monkeypatch, states,
                                                                                                   stop):
    """The review of 43363950: a stop posted in a hunt's resume's wait (1099.9), read at the same look as the third loss
    that takes it over (the person sending the game behind at 1100, 3 s after the agent's look at 1097): the takeover
    wins (Over.TAKEN_OVER, no park wanted, the front held, the agent waiting on the pass dialog left up), but a plain
    `ctl stop` was answered ok in ALARM_CLEARED's words ("nothing moves her until the agent goes on, shortly"): it isn't
    ok now, in the takeover's words, the front's hold and the dialog's with them. A `ctl stop --quit` waits out the
    pass dialog, then says no park comes after the takeover; its reply at the session's end where it isn't waited out
    (the agent's end asked, `_said_wait_quit`) had a park wanted after it for the next start, her retreat's place not
    sure with the person's input since: not parked in the takeover's words now (as her hunt's stop's is,
    `_said_hunt_stopped`), none wanted."""
    from gamelab.agent.supervisor import TAKEN_DIALOG, TAKEN_NO_PARK
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    sent_behind = _resume_losses(world, sup, 3)
    quit = stop.endswith("--quit")
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1099.9, Stop(quit=True) if quit else Stop())])
    assert len(sent_behind) == 4 and sent_behind[3] == pytest.approx(1100.0, abs=TICK_S + 0.01), sent_behind
    taken = (f"the game sent behind 3 times in {sent_behind[3] - sent_behind[1]:.0f} s in the hunt's wait to resume "
             "after the Lie Detector")
    assert sup.sessions[0].over is Over.TAKEN_OVER and sup.wanted_park is None and marker.read()["wanted"] is None
    reply = t[1].reply
    if quit:
        assert not reply.ok and reply.said.startswith(f"not parked: no park after the Lie Detector ({TAKEN_NO_PARK}); "
                                                      ), reply
        sup._quit = "Ctrl+C"  # (its reply where the agent's end has come: not waited out)
        assert sup._said_wait_quit() == Reply(False, f"not parked: {TAKEN_NO_PARK} ({taken})")
        assert sup.wanted_park is None  # (none wanted after a takeover, the agent's end or not)
        return
    assert reply == Reply(False, f"the hunt is over: {TAKEN_NO_PARK} ({taken}), and nothing brings the game forward "
                                 f"until `ctl hunt`; {TAKEN_DIALOG}"), reply
    assert sup.snapshot().state is State.WAITING and sup.snapshot().why == DIALOG_LEFT


@pytest.mark.parametrize("stop", ["ctl stop", "ctl stop --quit"])
def test_a_stop_in_a_resumes_wait_ends_its_loss_count_with_it(monkeypatch, states, stop):
    """The review of 43363950: a hunt's resume's wait counts the game's send-behinds from the agent's own bring-forward
    in it on (FrontWatch.count), and only its end stops that count where it ends otherwise than by a resume
    (Supervisor._halted's `finally`), as no test had shown: the person back at their own window at 1061, the agent's
    look bringing the game forward at 1071 (counted from then), a `ctl stop` or `ctl stop --quit` at 1073 ending the
    wait (Over.STOPPED); then, between hunts, the game sent behind and clicked back three times (1100, 1110, 1120; the
    quit's own bring-forward too, waiting its pass dialog out): no loss, the count over, no takeover, nothing held."""
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world))
    world.lie_detector(1031.0, 1050.0)
    _typed(world, 1027.0, 1043.0)
    world.pass_dialog(1045.0, True)
    _sent_behind(world, sup, 1061.0, None)  # (back to their own window: the agent's look at 1071 counts from then)
    counting = {}
    world.at(1072.0, lambda: counting.update({1072.0: sup.front.counting}))
    for at in (1100.0, 1110.0, 1120.0):  # (between hunts: sent behind and clicked back)
        _sent_behind(world, sup, at, at + 2.0)
    world.at(1125.0, lambda: counting.update({1125.0: sup.front.counting}))
    cmd = Stop(quit=True) if stop.endswith("--quit") else Stop()
    _run(sup, world, 1200.0, [(1001.0, Hunt(HuntPolicy(0, 10.0))), (1073.0, cmd)])
    assert world.fronted[0] == pytest.approx(1071.0, abs=TICK_S + 0.01), world.fronted  # (the quit's own after it)
    assert sup.sessions[0].over is Over.STOPPED and counting == {1072.0: True, 1125.0: False}, counting
    assert list(sup.front.lost) == [] and sup.front.taken is None and sup.front_held() is None, sup.front.lost
    assert [p for p in world.pages if p[1] == TAKEN_TITLE] == [], world.pages


def test_a_loss_in_a_segments_first_settle_stands_her_still_till_ten_quiet_seconds_and_the_hunt_goes_on(monkeypatch,
                                                                                                       states):
    """The game sent behind by the person's click right as the segment starts, their keys going on till a second after:
    her looks don't bring it back till 10 s after their last key (no "at once" in a segment's first settle: the person
    took the front back during her start), then do, one loss counted, the hunt going on to its time (Over.TIME_UP).
    (Hunt.run's own first settle standing still is test_window_size's: this fake Grind has no first settle.)"""
    _held_player(monkeypatch)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    fronted = _looks(world, sup)
    world.at(1000.2, lambda: sup.foreground(True))
    _sent_behind(world, sup, 1001.6, None)
    _keys(world, 1002.1, 1002.6)
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 1.0)))])
    session = sup.sessions[0]
    assert session.over is Over.TIME_UP and len(sup.front.lost) == 1
    assert fronted and 1012.6 <= fronted[0][0] <= 1013.2, fronted
    assert not [s for s in world.sent if s[1] == "hunt" and 1001.6 <= s[0] < fronted[0][0]]
    assert [s for s in world.sent if s[1] == "hunt" and s[0] > fronted[0][0]]
