"""The agent's Supervisor (gamelab.agent.supervisor): one activity and its end (`run_once`), handled as
behavior.retreat's on_alarm handled a hunting command's, which it replaces: the same retreat, the same lines, the same
files and page, in the same order, then the alarm or the stop raised again. Its live ports (gamelab.agent.ports.
LivePorts): the game's window, the alarm and the player as asked, and the pages on a thread of their own. In the
simulator, end to end: every scenario a hunt's Lie Detector or stop ends runs by it (tests/test_sim.py), its golden
trace unchanged by it (`python -m gamelab.sim.golden check`)."""

import json
import random
import threading
import time
from types import SimpleNamespace

import pytest

from gamelab import paths, telemetry, window
from gamelab.agent.ports import LivePorts
from gamelab.agent.supervisor import FLUSH_S, Done, FnActivity, Supervisor
from gamelab.behavior import darts, retreat
from gamelab.behavior.darts import OutOfDarts
from gamelab.behavior.retreat import Outcome, Place, Retreat
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import alarm, client


class _Ports:
    """Ports as the Supervisor sees them (agent.ports.Ports), all well: its pages and flushes put in `order`, a page
    with whether lab/parked.json was there by then (told before it)."""

    def __init__(self, order: list):
        self.order, self.pages = order, []
        self.window = SimpleNamespace(present=lambda: True, minimized=lambda: False, in_front=lambda: True)
        self.alarm = SimpleNamespace(info=lambda: None)
        self.input = SimpleNamespace(up=lambda: True)
        self.clock = time
        self.notifier = SimpleNamespace(page=self._page, flush=self._flush)

    def _page(self, title, text, critical=True, kind="hunt_stop"):
        self.pages.append((title, text, critical, kind))
        self.order.append(("page", title, paths.PARKED.exists()))

    def _flush(self, timeout=None):
        self.order.append(("flush", timeout))
        return True


def _raises(error: BaseException):
    """An activity's body that ends by raising `error`."""
    def fn():
        raise error
    return fn


def test_run_once_reraises_and_logs_only_what_on_alarm_logged(monkeypatch):
    """Supervisor.run_once in place of on_alarm: an activity that ends by itself returns what it returned, nothing said,
    sent, paged or written. On the Lie Detector alarm, her retreat (from the refusal's payload) and how it came out told
    (lab/parked.json), nothing said, nothing paged, the same alarm raised again. On a stop: "<label>: <stop>. The hunt
    ends: <ends>", its telemetry event, her retreat from it by its terms, told, then the page (after her retreat, its
    title and line, critical, its kind of alert), then the recording kept and said, the pages flushed, and the same
    stop raised again; a retreat that fails is said and hides nothing; a stop for later sends no retreat and pages
    nobody. Anything else goes on untouched. What came of it is `done`, set before it's raised again. An `on_outcome`
    takes the telling's place: no file."""
    order, said, emitted = [], [], []
    went = Retreat(0.0, Place(27, None, "a safe platform", 3.0), "arrived", 4.0, (27, 80.0))

    def away(h, seen, why, log=None, rng=None):
        order.append(("retreat", why.label, why.kind, log, rng))
        return went

    def lie_detector_retreat(h, log=None, rng=None, alarm=None):
        order.append(("lie detector retreat", alarm, log, rng))
        return went
    monkeypatch.setattr(retreat, "away", away)
    monkeypatch.setattr(retreat, "retreat", lie_detector_retreat)
    monkeypatch.setattr(alarm, "keep_recent", lambda s, name: order.append(("kept", s, name)) or "kept: lab/recent/x")
    monkeypatch.setattr(telemetry, "emit", lambda record, **kw: emitted.append((record, kw)))
    ports = _Ports(order)
    sup = Supervisor(ports)
    h, rng = SimpleNamespace(log=said.append), random.Random(3)

    # By itself: what it returned, and nothing more.
    done = sup.run_once(FnActivity("tour", h, lambda: "report", rng=rng))
    assert done is sup.done and done == Done(None, None, "report") and h.stoppable
    assert said == [] and emitted == [] and order == [] and not paths.PARKED.exists()

    # The Lie Detector: her retreat, told; nothing said.
    payload = {"age": 0.3, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False}
    seen = client.LieDetectorAlarm("Lie Detector on screen: all input stopped", alarm=payload)
    with pytest.raises(client.LieDetectorAlarm) as e:
        sup.run_once(FnActivity("tour", h, _raises(seen), rng=rng))
    assert e.value is seen and sup.done == Done(went, None, seen)
    assert order == [("lie detector retreat", payload, None, rng), ("flush", FLUSH_S)]
    assert said == [] and emitted == [] and ports.pages == []
    parked = json.loads(paths.PARKED.read_text())
    assert parked["by"] == "the Lie Detector" and parked["there"] and parked["said"] == went.said()

    # A stop that keeps the recording (out of darts).
    order.clear()
    paths.PARKED.unlink()
    stop = OutOfDarts(32, 28.4, 0.35, said="")
    with pytest.raises(OutOfDarts) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(went, "kept: lab/recent/x", stop)
    assert said == [f"OUT OF DARTS: {stop}. The hunt ends: {stop.ends}", "OUT OF DARTS: kept: lab/recent/x"]
    assert emitted == [("event", {"kind": "out_of_darts", "text": str(stop)})]
    assert order == [("retreat", "OUT OF DARTS", "stop", None, rng), ("page", "MapleStory: out of darts", True),
                     ("kept", darts.KEEP_S, "out-of-darts"), ("flush", FLUSH_S)]
    assert ports.pages == [(*stop.page(), True, "hunt_stop")]
    assert json.loads(paths.PARKED.read_text())["by"] == str(stop)

    # A retreat that fails: said, and the page and the stop all the same (the safety stop: no recording kept).
    def broken(*a, **k):
        raise RuntimeError("no dot")
    monkeypatch.setattr(retreat, "away", broken)
    del said[:], emitted[:], order[:]
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    with pytest.raises(SafetyStop) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(None, None, stop)
    assert said == [f"SAFETY STOP: {stop}. The hunt ends: {stop.ends}", "retreat: failed (RuntimeError: no dot)"]
    assert order == [("page", "MapleStory: her HP stayed low", True), ("flush", FLUSH_S)]
    assert ports.pages[-1] == (*stop.page(), True, "safety_stop")
    assert not json.loads(paths.PARKED.read_text())["there"] and paths.PARK_NOTE.exists()

    # A stop for later (the game away): no retreat, nobody paged, told.
    del said[:], order[:]
    stop = StopAsked(later=True)
    with pytest.raises(StopAsked) as e:
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    assert e.value is stop and sup.done == Done(None, None, stop)
    assert said == [f"STOP ASKED: {stop}. The hunt ends: {stop.ends}"] and order == [("flush", FLUSH_S)]
    assert json.loads(paths.PARKED.read_text())["by"] == str(stop)

    # Anything else: untouched, nothing done.
    del said[:], emitted[:], order[:]
    paths.PARKED.unlink()
    for error in (client.PlayerError("game not in front"), ValueError("no dot")):
        with pytest.raises(type(error)) as e:
            sup.run_once(FnActivity("tour", h, _raises(error), rng=rng))
        assert e.value is error and sup.done is None
    assert said == [] and emitted == [] and order == [] and not paths.PARKED.exists()

    # An on_outcome in place of the telling: how it came out, and for whom; no file.
    monkeypatch.setattr(retreat, "away", away)
    outcomes = []
    sup = Supervisor(ports, on_outcome=lambda outcome, by: outcomes.append((outcome, by)))
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(stop), rng=rng))
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(seen), rng=rng))
    assert outcomes == [(Outcome(True, went.place, "arrived", 4.0, went), str(stop)),
                        (Outcome(True, went.place, "arrived", 4.0, went), "the Lie Detector")]
    assert not paths.PARKED.exists()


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
