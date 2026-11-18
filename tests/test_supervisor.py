"""The agent's Supervisor (gamelab.agent.supervisor): one activity and its end (`run_once`), handled in place of
behavior.retreat's on_alarm by the user's decisions of 2026-11-16: on a stop the same lines, whoever is at the PC paged
first, then her retreat by the stop's terms (behavior.retreat.retreat_to_safety: the ports asked first), the recording
kept after it; on the Lie Detector, or with its alarm up whatever else ended the activity, her retreat within the
player's window, from the refusal's payload before the alarm file is there; how it came out kept (`last_outcome`, and
`wanted_park` when she isn't there) and told to `on_outcome`, no file written; then the alarm or the stop raised
again. Its live ports (gamelab.agent.ports.LivePorts): the game's window, the alarm and the player as asked, and the
pages on a thread of their own. In the simulator, end to end: every scenario a hunt's Lie Detector or stop ends runs by
it (tests/test_sim.py), its golden trace (`python -m gamelab.sim.golden check`)."""

import json
import random
import threading
import time
from types import SimpleNamespace

import pytest

from gamelab import paths, telemetry, window
from gamelab.agent.ports import LivePorts, Notifier
from gamelab.agent.supervisor import FLUSH_S, Done, FnActivity, Supervisor, WantedPark
from gamelab.behavior import darts, retreat
from gamelab.behavior.darts import OUT_OF_MP_EXIT, OutOfDarts, OutOfMp
from gamelab.behavior.retreat import Place, Retreat
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import alarm, client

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
    isn't there. No file is written or taken away: no lab/parked.json, no note for the guard, `gamelab stop`'s request
    left. An `on_outcome` is told it; gamelab.__main__'s dev commands tell lab/parked.json through it, as before."""
    order, said, emitted = [], [], []
    monkeypatch.setattr(retreat, "away", _away(order))
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept: lab/recent/x")
    monkeypatch.setattr(telemetry, "emit", lambda record, **kw: emitted.append((record, kw)))
    paths.STOP_HUNT.write_text("{}")
    ports = Ports(order)
    sup = Supervisor(ports)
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

    # No file written or taken away by any of it.
    assert not paths.PARKED.exists() and not paths.PARK_NOTE.exists() and paths.STOP_HUNT.exists()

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
    assert outcomes[-1][0] is sup.last_outcome and not paths.PARKED.exists()

    # gamelab.__main__'s dev commands tell it as before (behavior.retreat.told), for the pet host's guard and `gamelab
    # stop`: lab/parked.json, the note gone when she's there, the request over.
    from gamelab import __main__ as cli
    paths.PARK_NOTE.write_text("{}")
    sup = Supervisor(ports, on_outcome=cli._told)
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    parked = json.loads(paths.PARKED.read_text())
    assert (parked["by"], parked["there"], parked["said"]) == (str(stop), True, WENT.said())
    assert not paths.PARK_NOTE.exists() and not paths.STOP_HUNT.exists()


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
    # No window known (no payload, the file not read in half a second): she stays, nothing sent, said.
    monkeypatch.setattr(retreat, "lie_detector_window", lambda alarm=None, poll_s=0.5: None)
    del order[:], said[:]
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(SafetyStop(300.0, 2.0, 5, 378.0))))
    assert order == [("page", "MapleStory: her HP stayed low"), ("flush", FLUSH_S)]
    assert said[-1] == "LIE DETECTOR: the Lie Detector's window isn't known: she stays where she is"
    assert not sup.last_outcome.there and sup.wanted_park.why == "not parked: its window not known"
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
    """LivePorts' notifier: a page goes on a thread of its own (to the PC, control.alarm.page, for now: its beeps take
    more than a second), so `page` returns at once and her moves aren't held up; `flush` waits for the pages so far and
    says whether they all went in its time; a page that fails is said, and the next goes."""
    release, sent, logged = threading.Event(), [], []

    def page(title, text):
        release.wait(5.0)
        if title == "broken":
            raise OSError("no toast")
        sent.append((title, text, threading.current_thread().name))
    monkeypatch.setattr(alarm, "page", page)
    notifier = LivePorts("MapleStory", log=logged.append).notifier
    t = time.monotonic()
    notifier.page("MapleStory: out of darts", "gamelab stopped the hunt", True, "hunt_stop")
    notifier.page("broken", "x")
    notifier.page("MapleStory: her HP stayed low", "gamelab stopped the hunt", True, "safety_stop")
    assert time.monotonic() - t < 0.5 and sent == []
    assert notifier.flush(0.05) is False  # (all three still to go)
    release.set()
    assert notifier.flush(5.0) is True
    assert sent == [("MapleStory: out of darts", "gamelab stopped the hunt", "gamelab-notifier"),
                    ("MapleStory: her HP stayed low", "gamelab stopped the hunt", "gamelab-notifier")]
    assert logged == ["page: not sent (OSError: no toast): broken"]
    assert notifier.flush(0.0) is True  # (none waiting)
    notifier.page("MapleStory: the hunt stopped", "again")  # (a thread again for a page after the last went)
    assert notifier.flush(5.0) is True and sent[-1][0] == "MapleStory: the hunt stopped"


def test_the_live_ports_ask_the_game_window_the_alarm_and_the_player(monkeypatch):
    """LivePorts' window, alarm and player, as the parker asks them (behavior.retreat.retreat_to_safety): the game
    window by its title at each question (gone: not there, and whether it's minimized isn't known), the one in front by
    its title, the alarm's record (control.alarm.alarm_info) and the player's (control.client.player_up)."""
    shown = {"hwnd": 7, "iconic": False, "front": "MapleStory"}

    def find_game(title):
        assert title == "MapleStory"
        if shown["hwnd"] is None:
            raise RuntimeError(f"no window titled {title!r}; is the game running?")
        return shown["hwnd"]
    monkeypatch.setattr(window, "find_game", find_game)
    monkeypatch.setattr(window, "minimized", lambda hwnd: shown["iconic"])
    monkeypatch.setattr(window, "foreground_title", lambda: shown["front"])
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(alarm, "alarm_info", lambda: {"reason": "lie_detector"})
    ports = LivePorts("MapleStory")
    assert (ports.window.present(), ports.window.minimized(), ports.window.in_front()) == (True, False, True)
    assert ports.alarm.info() == {"reason": "lie_detector"} and ports.input.up() is True and ports.clock is time
    shown.update(iconic=True, front="Claude")
    assert (ports.window.present(), ports.window.minimized(), ports.window.in_front()) == (True, True, False)
    shown["hwnd"] = None
    assert (ports.window.present(), ports.window.minimized()) == (False, None)
