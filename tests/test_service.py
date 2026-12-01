"""The perception service (localization.service): one process looking at the game all the time, any number of
commands attached to it as clients. In-process: what it does with what its clients say (asks merged, her throws known
while a command tells them, one pace and schedule whoever is attached, a client's queue dropping its oldest); and the
real thing on a test pipe, the drawn frames of test_feed for a screen: two clients attached and detached, one that never
reads leaving the frame loop at its rate, the service killed and started again under a client, a client killed. And
what it lets in (the plan's S1, gamelab.winsec): a mutex whose access is denied is another service's, `ensure` starts
none while the agent runs, every message a client sends loads and one that carries a class drops its client, a client
told whose perceive it's for refuses another server, `heard`, and the agent's stop event."""

import ctypes
import json
import multiprocessing
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gamelab import paths, winsec
from gamelab.localization import service, worldstate
from gamelab.localization.feed import to_ask
from gamelab.localization.service import HUNTING, SCHEDULE, Hello, Service, ServiceClient, Writer
from gamelab.localization.worldstate import Asks, WorldState, WorldStep
from gamelab.localization.senses import Senses
from gamelab.perception.frames import ListFrames
from gamelab.screen import STRETCHED

from test_feed import _Look, drawn_runner
from test_worldstate import Drawn, small_map

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the service's pipe is a Windows named pipe")


# --- what it does with what its clients say ---------------------------------------------------------------------

def _svc(**kw) -> Service:
    return Service(lambda map_id, geo: drawn_runner(), 1, lambda: (STRETCHED, None), address="unused",
                   log=lambda m: None, **kw)


def _attach(svc: Service, **hello) -> service._Client:
    c = service._Client(len(svc.clients) + 1, SimpleNamespace(send_bytes=lambda b: None, close=lambda: None))
    c.hello = Hello(**hello)
    svc.clients[c.id] = c
    return c


def test_asks_from_every_client_are_merged_and_mesos_only_if_each_asked_only_for_mesos():
    svc = _svc()
    a, b = _attach(svc, name="hunt", acts=True), _attach(svc, name="watch")
    merged = svc._take(a, ("ask", Asks(10.2, band=True, loot=True, mesos_only=True)), None)
    merged = svc._take(b, ("ask", Asks(10.1, loot=True)), merged)
    assert (merged.after, merged.band, merged.loot, merged.mesos_only) == (10.1, True, True, False)
    first = svc._take(a, ("ask", Asks(10.2, loot=True, mesos_only=True)), None)
    both = svc._take(b, ("ask", Asks(10.3, loot=True, mesos_only=True)), first)
    assert both.mesos_only  # (to_scene filters what each wants of a frame searched for all)
    # A full ask is a frame asked for at its time, its searches what the others asked
    asked = svc._take(a, ("full", 7, 10.5), merged)
    assert asked.after == 10.1 and asked.band and svc._fulls == [(a, 7, 10.5, False)]
    svc._take(a, ("full", 8, 10.6, True), asked)  # (one that takes the client at any size: ServiceClient.full_frame)
    assert svc._fulls[-1] == (a, 8, 10.6, True)


def test_her_throw_is_taken_in_each_form_a_client_sends_and_a_client_sends_the_short_ones_without_an_aim():
    # (the final review of 2026-11-02: a service and its clients of either version together) ('throw', t, side) from a
    # client of before her attack's id, (..., attack) from one of before her aim, (..., attack, aim) now; the service
    # hands the step what it has, None for the rest. A client sends the shortest form that says what it knows, so a
    # service of before her aim reads msg[1..3] as ever (it ignores a fifth item).
    svc = _svc()
    hunt = _attach(svc, name="tour", acts=True, throws=True)
    told = []
    svc.runner = SimpleNamespace(step=SimpleNamespace(throw=lambda *a: told.append(a)))
    aim = (5, "horny-mushroom", 10.0, 3)
    for msg in (("throw", 1.0, "left"), ("throw", 2.0, "right", "lucky_seven"), ("throw", 3.0, "left", None, aim)):
        assert svc._take(hunt, msg, None) is None
    assert told == [(1.0, "left", None, None), (2.0, "right", "lucky_seven", None), (3.0, "left", None, aim)]
    c = ServiceClient("tour", acts=True, throws=True, map_id=2, start=False, ensure=None)
    sent = []
    c._send = lambda *msg: sent.append(msg) or True
    c.throw(1.0, "left")
    c.throw(2.0, "right", "lucky_seven")
    c.throw(3.0, "left", None, list(aim))
    assert sent == [("throw", 1.0, "left"), ("throw", 2.0, "right", "lucky_seven"), ("throw", 3.0, "left", None, aim)]
    quiet = ServiceClient("watch", map_id=2, start=False, ensure=None)  # (one that doesn't tell her throws: none)
    quiet._send = lambda *msg: sent.append(msg) or True
    quiet.throw(4.0, "left")
    assert len(sent) == 3


def test_one_pace_and_searches_whoever_is_attached_the_drops_asked_for_by_a_hunt_and_her_throws_follow_it():
    # The user, 2026-10-26: "Run the perception at the same rate between hunt and idle. The idea is perception is
    # running as a constant thing and hunt is only a consumer of it." Until then a command that hunts had the frames at
    # 30 a second and the hunt's schedule while it was attached, and 10 a second with watch's slower searches otherwise.
    # The drops are searched on schedule only while no command hunts: a hunt asks for those it wants on its frames.
    svc = _svc()
    svc.runner = drawn_runner()
    try:
        for name, kw in (("watch", {}), ("pet", {"acts": True}), ("tour", {"acts": True, "throws": True, "fast": True})):
            _attach(svc, name=name, **kw)
            svc._tune()
            assert svc.rate() == service.HZ == 15.0
            assert svc.runner.step.schedule is (HUNTING if name == "tour" else SCHEDULE)
            assert svc.runner.step.tracker.throws_known == (name == "tour")  # (the one that tells her throws)
        del svc.clients[max(svc.clients)]
        svc._tune()
        assert svc.rate() == 15.0 and svc.runner.step.schedule is SCHEDULE and not svc.runner.step.tracker.throws_known
        assert svc.status()["hz"] == 15.0
    finally:
        svc.runner.step.close()
    # The whole screen in every frame's pass either way (since 2026-10-30), and the drops' rotation; a hunt's drops
    # asked for on its frames besides
    assert SCHEDULE == HUNTING == worldstate.Schedule() and SCHEDULE.drops_strips == worldstate.DROPS_STRIPS
    assert not hasattr(service, "IDLE_HZ") and not hasattr(service, "ACTIVE")


def test_a_command_that_hunts_attaching_changes_nothing_of_the_frame_loops_pace():
    """Its frames come at the one pace: its hello wakes nothing (until 2026-10-26 it brought the next frame forward to
    the hunt's pace); `fast` only holds the map (test_a_second_command_that_hunts_on_another_map_is_refused...)."""
    svc = _svc()
    svc.map_id = 5
    said = []
    svc._hello(_joining(svc, 1, said), Hello(name="map", map=5))
    svc._hello(_joining(svc, 2, said), Hello(name="tour", acts=True, throws=True, fast=True, map=5))
    assert [m[1] for m in said] == ["welcome", "welcome"]


def test_a_clients_queue_keeps_its_newest_drops_the_oldest_and_says_a_gap():
    sent, gate = [], threading.Event()

    class Stuck:
        def send_bytes(self, data):
            gate.wait(5.0)  # a client that doesn't read: the pipe's buffer full
            sent.append(pickle.loads(data))
    w = Writer(Stuck(), keep=4)
    for k in range(10):
        w.put(pickle.dumps(("state", k)))
    time.sleep(0.05)
    assert w.dropped >= 5 and len(w.q) <= 4  # (the writer may have one on its way to the stuck pipe)
    gate.set()
    deadline = time.monotonic() + 2.0
    while (not sent or sent[-1] != ("state", 9)) and time.monotonic() < deadline:
        time.sleep(0.01)
    w.close()
    states = [m[1] for m in sent if m[0] == "state"]
    assert sum(m[1] for m in sent if m[0] == "gap") == w.dropped  # every drop said
    assert states[-3:] == [7, 8, 9] and len(states) == 10 - w.dropped and states == sorted(states)


def _joining(svc: Service, cid: int, said: list) -> service._Client:
    c = service._Client(cid, SimpleNamespace(send_bytes=lambda b: None, close=lambda: None))
    svc.clients[cid] = c
    c.send = lambda *msg: said.append((cid, *msg))
    return c


def test_a_second_command_that_hunts_on_another_map_is_refused_and_one_alone_moves_the_service():
    svc = _svc()
    svc.map_id = 5
    hunt = _attach(svc, name="tour", acts=True, throws=True, fast=True, map=5)
    said = []
    other = _joining(svc, 9, said)
    svc._hello(other, Hello(name="nav", acts=True, throws=True, fast=True, map=6))
    assert said[0][1] == "refused" and "map 5 for tour" in said[0][2] and svc._rebuild is None
    viewer = _joining(svc, 10, said)
    svc._hello(viewer, Hello(name="map", map=6))  # a viewer on another map: welcomed, the hunt keeps its map
    assert said[-1][1] == "welcome" and svc._rebuild is None
    del svc.clients[hunt.id], svc.clients[9]
    svc._hello(other, Hello(name="nav", acts=True, throws=True, fast=True, map=6))  # alone now: its map next
    assert said[-1][1] == "welcome" and svc._rebuild == 6


def test_the_agents_idle_client_holds_no_map_and_a_hunt_on_another_moves_the_service():
    # The agent's idle hunter (its client "agent", between hunts) sends keys but doesn't hunt: it holds no map, as
    # `pet --every 1`, the babysitter's, held none. A hunt on another map attaching while it runs moves the service to
    # its map (before, it was refused and ended at its start: the babysitter stopped the pet only once it saw a hunt);
    # the idle client is never refused, and once no command that hunts is left, the service follows the map of the
    # newest client that acts.
    svc = _svc()
    svc.map_id = 5
    said = []
    idle = _joining(svc, 1, said)
    svc._hello(idle, Hello(name="agent", acts=True, map=5))
    hunt = _joining(svc, 2, said)
    svc._hello(hunt, Hello(name="tour", acts=True, throws=True, fast=True, map=6))
    assert [m[1] for m in said] == ["welcome", "welcome"] and svc._rebuild == 6
    svc.map_id, svc._rebuild = 6, None  # (the run on 6 made)
    late = _joining(svc, 3, said)
    svc._hello(late, Hello(name="agent", acts=True, map=5))  # one on 5 while the hunt holds 6: welcomed, nothing moves
    assert said[-1][1] == "welcome" and svc._rebuild is None
    svc._drop(hunt)  # the hunt over: the newest client that acts names the map
    assert svc._rebuild == 5
    svc.map_id, svc._rebuild = 5, None  # (the run on 5 made)
    svc._drop(late)
    svc._drop(idle)  # (with none left the map stays)
    assert svc._rebuild is None and svc.map_id == 5


def test_a_command_that_acts_is_handed_only_states_of_its_maps_run():
    # A reconnect welcomes a command to whatever run the service is on (one the babysitter started on another map, say):
    # its looks get none of that run's states until its own map's run is welcomed, and none of a run before the one it's
    # welcomed to (they can come after the new run's welcome, which is sent first). A viewer takes whatever it looks at.
    from gamelab.localization.worldstate import WorldState
    hunt = ServiceClient("tour", acts=True, throws=True, map_id=2, start=False, ensure=None)
    viewer = ServiceClient("watch", map_id=2, start=False, ensure=None)
    now = time.monotonic()
    for c in (hunt, viewer):
        c._take(("welcome", {"epoch": 4, "pid": 7, "map": 1, "next": 2, "ring": None}))
        c._take(("state", _state(10, now + 0.01, epoch=4)))
        c._take(("state", _state(11, now + 0.02, epoch=3)))  # (the run before's)
    assert [st.seq for st in hunt.states] == [10] and hunt.stale == 1
    assert hunt.latest(Asks(now), timeout=0.05) is None and "waiting for its run on 2" in hunt.problem().why
    assert viewer.latest(Asks(now), timeout=0.05).seq == 10
    hunt._take(("epoch", {"epoch": 5, "pid": 7, "map": 2, "next": 2, "ring": None}))
    hunt._take(("state", _state(12, now + 0.03, epoch=4)))  # (queued before the new run's welcome went)
    hunt._take(("state", _state(1, now + 0.04, epoch=5)))
    assert hunt.latest(Asks(now), timeout=0.05).seq == 1 and hunt.stale == 2 and hunt.problem() is None


# --- the real thing on a test pipe ------------------------------------------------------------------------------

def full_runner():
    """drawn_runner with frames of the 1920x1080 window's size (a `full` ask's frame is the screen's)."""
    model = small_map()
    eyes = Drawn(model)
    senses = Senses(eyes, model, band=(100, 100))
    step = WorldStep(senses)
    frames = [np.full((1080, 1920, 3), k, np.uint8) for k in (10, 20, 30)]
    from test_feed import feed
    return feed.Runner(ListFrames(frames), _Look(eyes), step)


class Hanging:
    """Frames that stop coming after `n` (the screen's capture hung): the frame loop waits on the next for ever."""

    def __init__(self, frames, n: int):
        self.frames, self.n = frames, n

    def next(self, after: float):
        self.n -= 1
        if self.n < 0:
            time.sleep(3600)
        return self.frames.next(after)


def serve(address: str, info: str, seconds: float, hz: float, full: bool = False,
          slow: float = 0.0, hang_after: int | None = None, stuck_s: float | None = None) -> None:
    """A service in a process of its own, on the drawn frames (their whole screens `slow` s each; none after
    `hang_after` frames), with a watchdog of `stuck_s` (None: none)."""
    def make(map_id, geo):
        runner = full_runner() if full else drawn_runner(0, slow)
        if hang_after is not None:
            runner.frames = Hanging(runner.frames, hang_after)
        return runner
    service.settle()
    svc = Service(make, 1, lambda: (STRETCHED, None), address=address, info=Path(info), log=lambda m: None,
                  hz=hz, stuck_s=stuck_s)
    svc.serve(until=time.monotonic() + seconds)


class Running:
    """A service process on a pipe of the test's own."""

    def __init__(self, tmp_path: Path, name: str, seconds: float = 30.0, hz: float = 30.0, full: bool = False,
                 at: "Running | None" = None, slow: float = 0.0, hang_after: int | None = None,
                 stuck_s: float | None = None):
        """`at`: where another one ran (started again there, as the babysitter starts it at the same address)."""
        pipe = rf"\\.\pipe\gamelab-perceive-test-{os.getpid()}-{name}-{time.monotonic_ns()}"
        self.address, self.info = (at.address, at.info) if at else (pipe, tmp_path / f"{name}.json")
        ctx = multiprocessing.get_context("spawn")
        self.proc = ctx.Process(target=serve, args=(self.address, str(self.info), seconds, hz, full, slow, hang_after,
                                                    stuck_s), daemon=True)
        self.proc.start()

    def client(self, name: str, **kw) -> ServiceClient:
        return ServiceClient(name, address=self.address, info=self.info, ensure=None, log=lambda m: None, **kw)

    def stop(self) -> None:
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join(5.0)


def _rate(client: ServiceClient, seconds: float) -> float:
    first = max(st.seq for st in client.states)
    t0 = time.monotonic()
    time.sleep(seconds)
    return (max(st.seq for st in client.states) - first) / (time.monotonic() - t0)


def test_two_commands_attach_are_both_served_and_detach(tmp_path):
    svc = Running(tmp_path, "two")
    hunt = svc.client("tour", acts=True, throws=True)
    viewer = svc.client("watch")
    try:
        assert hunt.ready(30.0) and viewer.ready(5.0), (hunt.why, viewer.why)
        assert viewer.wait_frame(5.0)
        first = viewer.states[0]
        after = time.monotonic()
        st = hunt.latest(Asks(after, band=True), timeout=5.0)
        assert st is not None and st.t >= after and st.placed and [m.kind for m in st.monsters] == ["pig"]
        assert hunt.frame_of(st).shape == (540, 960, 3) and hunt.frame_of(st).any()
        seen = viewer.latest(Asks(after), timeout=5.0)
        assert seen is not None and seen.seq >= st.seq - 2 and seen.epoch == st.epoch == hunt.epoch
        status = viewer.status()
        assert sorted(c["name"] for c in status["clients"]) == ["tour", "watch"] and status["hz"] == 30.0
        assert _rate(viewer, 1.0) > 20  # one pace, the tour attached ...
        hunt.close()
        time.sleep(0.3)
        status = viewer.status()
        assert [c["name"] for c in status["clients"]] == ["watch"] and status["hz"] == 30.0
        assert _rate(viewer, 1.0) > 20  # ... or not (until 2026-10-26, 10 a second without it)
        assert all(e.t >= first.t for e in viewer.drain_events())  # its own events, from when it attached
    finally:
        hunt.close()
        viewer.close()
        svc.stop()


def test_a_client_that_never_reads_leaves_the_frame_loop_at_its_rate(tmp_path):
    import multiprocessing.connection
    svc = Running(tmp_path, "stuck")
    reader = svc.client("watch")
    try:
        assert reader.ready(30.0), reader.why
        info = service.read_info(svc.info)
        stuck = multiprocessing.connection.Client(svc.address, family="AF_PIPE", authkey=bytes.fromhex(info["authkey"]))
        stuck.send(("hello", Hello("stuck", 1).__dict__))  # attached, and never reads a thing
        time.sleep(1.0)
        assert _rate(reader, 3.0) > 25  # its pipe full after a few states, the frames go on at 30 a second
        status = reader.status()
        assert {c["name"]: c["dropped"] for c in status["clients"]}["stuck"] > 0  # its oldest dropped
        stuck.close()
    finally:
        reader.close()
        svc.stop()


def test_a_command_stands_still_while_the_service_is_gone_and_goes_on_with_the_new_one(tmp_path):
    svc = Running(tmp_path, "killed")
    hunt = svc.client("tour", acts=True, throws=True)
    again = None
    try:
        assert hunt.ready(30.0), hunt.why
        assert hunt.latest(Asks(time.monotonic()), timeout=5.0) is not None
        first = hunt.run
        svc.stop()  # killed mid-run
        deadline = time.monotonic() + 5.0
        while hunt.alive and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not hunt.alive and ("ended" in hunt.why or "can't be reached" in hunt.why), hunt.why
        assert hunt.latest(Asks(time.monotonic()), timeout=0.3) is None  # nothing to act on
        assert hunt.problem().kind == "perception"
        again = Running(tmp_path, "killed", at=svc)  # started again (the babysitter, or the client's `ensure`)
        assert hunt.ready(30.0), hunt.why
        st = hunt.latest(Asks(time.monotonic(), band=True), timeout=5.0)
        assert st is not None and hunt.run != first and hunt.frame_of(st).any() and hunt.connects == 2
    finally:
        hunt.close()
        svc.stop()
        if again is not None:
            again.stop()


def test_a_service_whose_frame_loop_hangs_ends_itself_and_the_hunt_goes_on_with_the_next(tmp_path):
    # Its capture hung (the frames stop coming), the process and its pipe up: its watchdog ends it (EXIT_STUCK), the
    # command stands still meanwhile, and goes on with the one started next (the babysitter's or ensure's). Before,
    # nothing noticed: every look found nothing to act on, and a hunt stood still to its end.
    svc = Running(tmp_path, "hung", hang_after=30, stuck_s=2.0)
    hunt = svc.client("tour", acts=True, throws=True)
    again = None
    try:
        assert hunt.ready(30.0), hunt.why
        assert hunt.latest(Asks(time.monotonic()), timeout=5.0) is not None
        svc.proc.join(30.0)
        assert svc.proc.exitcode == service.EXIT_STUCK
        assert hunt.latest(Asks(time.monotonic()), timeout=0.3) is None and hunt.problem().kind == "perception"
        again = Running(tmp_path, "hung", at=svc)
        assert hunt.ready(30.0), hunt.why
        assert hunt.latest(Asks(time.monotonic()), timeout=5.0) is not None and hunt.connects == 2
    finally:
        hunt.close()
        svc.stop()
        if again is not None:
            again.stop()


def test_a_client_that_hears_nothing_from_the_service_reconnects(tmp_path, monkeypatch):
    # The service's frame loop hung with no watchdog (its pipe still up): the client drops its connection after
    # SILENT_S without a word, says why, and connects again; nothing is handed out to act on meanwhile.
    monkeypatch.setattr(service, "SILENT_S", 1.0)
    svc = Running(tmp_path, "silent", hang_after=30)
    said = []
    hunt = ServiceClient("tour", acts=True, throws=True, address=svc.address, info=svc.info, ensure=None,
                         log=said.append)
    try:
        assert hunt.ready(30.0), hunt.why
        assert hunt.latest(Asks(time.monotonic()), timeout=5.0) is not None
        deadline = time.monotonic() + 15.0
        while hunt.connects < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert hunt.connects >= 2 and any("nothing from the perception service for 1 s" in m for m in said), said
        assert hunt.latest(Asks(time.monotonic()), timeout=0.3) is None
    finally:
        hunt.close()
        svc.stop()


def _violetta(name: str) -> np.ndarray:
    """A frame of the 2026-11-03 Violetta game (tests/fixtures/violetta, the game's own 1366x768 client, RGB)."""
    from PIL import Image
    return np.asarray(Image.open(Path(__file__).parent / "fixtures" / "violetta" / f"2026-11-03_013920_{name}.png")
                      .convert("RGB"))


def test_the_service_looks_for_the_pass_dialog_on_its_own_frames_and_hands_it_on_with_each_state(monkeypatch):
    """The owner's answer 2 of 2026-11-24's second round: the perception service looks for the Lie Detector's pass
    dialog ("You have successfully passed the Lie Detector Test": perception.violetta.OkDialog, as it is) on its own
    frames every DIALOG_LOOK_S, whatever the alarm, and at once on the first frame fit to look at after none was (the
    game come back into view: its first state saying what's there), and every state it sends its clients carries what
    the last look saw, since when and when that look was (WorldState.pass_dialog, pass_dialog_since, pass_dialog_at):
    seen on a frame with it at the game's own 1366x768, not seen on one without, not known on a frame at another size,
    one not wholly on screen, with no frame at all (no game window: a state saying why) or a look that fails (said
    once); between looks, the last one's. It never clicks, presses nor brings anything forward."""
    from gamelab import window as window_mod
    from gamelab.control import client as client_mod
    from gamelab.perception import violetta
    touched = []
    for obj, name in ((client_mod, "send"), (client_mod, "submit"), (client_mod, "click_lie_ok"),
                      (client_mod, "click_lie_answer"), (window_mod, "bring_to_front")):
        monkeypatch.setattr(obj, name, lambda *a, _n=name, **k: touched.append(_n))
    svc = _svc()
    got = []
    c = service._Client.__new__(service._Client)  # (a client attached, its writer what it's handed: no thread)
    c.id, c.conn, c.hello, c.since = 1, None, Hello("agent-dialog", 1), 0.0
    c.writer = SimpleNamespace(put=lambda data, keep=False: got.append(pickle.loads(data)[1]), close=lambda: None,
                               dropped=0)
    svc.clients[c.id] = c
    looks = []
    real = violetta.OkDialog()  # (as it is: its template at its place)
    svc.ok_dialog = lambda full: looks.append(full.shape) or real(full)
    passed, standing = _violetta("passed"), _violetta("standing")
    other = np.zeros((1080, 1920, 3), np.uint8)

    def emit(t, full, visible=True):
        svc._emit(WorldState(len(got) + 1, t, visible), SimpleNamespace(full=full, t=t, visible=visible))
        return got[-1].pass_dialog, got[-1].pass_dialog_since, got[-1].pass_dialog_at
    assert emit(10.0, passed) == (True, 10.0, 10.0)
    assert emit(10.2, standing) == (True, 10.0, 10.0)  # (no look within DIALOG_LOOK_S: the last one's)
    assert emit(10.5, standing) == (False, 10.5, 10.5)
    assert emit(11.0, standing) == (False, 10.5, 11.0)
    assert emit(11.5, other) == (None, 11.5, 11.5)  # (another size: not known)
    assert emit(12.0, passed, visible=False) == (None, 11.5, 12.0)  # (not wholly on screen)
    assert emit(12.1, passed) == (True, 12.1, 12.1)  # (back in view: looked at at once, not DIALOG_LOOK_S on)
    assert emit(12.3, standing) == (True, 12.1, 12.1)  # (then every DIALOG_LOOK_S again)
    assert looks == [(768, 1366, 3)] * 4  # (10.0, 10.5, 11.0, 12.1: never on a frame of another size or not shown)
    svc._why = None
    svc._not_visible()  # (no game window: a state saying why, the dialog not known)
    assert (got[-1].visible, got[-1].pass_dialog) == (False, None)
    said = []
    svc.log = said.append
    svc.ok_dialog = lambda full: 1 / 0  # (a look that fails: not known, said once)
    assert emit(got[-1].t + 1.0, passed)[0] is None and emit(got[-1].t + 1.0, passed)[0] is None
    assert len([line for line in said if "the pass dialog's look failed" in line]) == 1
    assert touched == [] and service.DIALOG_LOOK_S == 0.5
    # A service that makes its own finder: the real one (perception.violetta.OkDialog, its template), made at its first
    # look, the frame loop's: seen on the frame with it.
    svc = _svc()
    svc._emit(WorldState(1, 1.0, True), SimpleNamespace(full=passed, t=1.0, visible=True))
    assert isinstance(svc.ok_dialog, violetta.OkDialog) and svc._dialog == (True, 1.0, 1.0)


def test_a_client_closed_between_its_poll_and_its_read_ends_quietly(monkeypatch):
    # `close` closes the connection from another thread: between the reader's poll and its read the handle is gone
    # (multiprocessing raises TypeError then: ReadFile on None). Closing, that's the end; otherwise it's a bug, raised.
    client = ServiceClient("tour", acts=True, start=False, ensure=None, log=lambda m: None)
    bug = []

    class Conn:
        def send(self, msg):
            pass

        def poll(self, timeout):
            return True

        def recv(self):
            if bug:
                raise TypeError("a bug")
            client._closing = True  # (`close` on another thread, as the read began)
            raise TypeError("ReadFile() argument 1 must be int, not None")

        def close(self):
            pass
    monkeypatch.setattr(client, "_connect", lambda: Conn())
    client._run()  # (returns)
    assert not client.alive and client.why == "closed"
    client._closing = False
    bug.append(True)
    with pytest.raises(TypeError):
        client._run()


def test_the_watchdog_says_a_loop_that_hasnt_gone_round():
    """A pass hung (the whole screen's search too: in the pass since 2026-10-30, where a search out on its thread was
    watched apart) holds the frame loop, which doesn't go round."""
    svc = _svc(stuck_s=10.0)
    now = time.monotonic()
    svc._went_round()
    assert svc.stuck(now + 5.0) is None and "hasn't gone round for 11" in svc.stuck(now + 11.0)
    svc._went_round(service.BUILD_STUCK_S)  # making a run (the map's templates loaded): longer
    assert svc.stuck(now + 30.0) is None


def test_perceive_on_saved_frames_has_a_pipe_mutex_and_info_file_of_its_own(tmp_path, monkeypatch):
    # `perceive --frames` (offline) never takes the live service's mutex, pipe or info file: the live one starts and
    # is reached beside it. A command reaches it with GAMELAB_PERCEIVE=saved, and starts none.
    from PIL import Image

    from gamelab import __main__ as cli
    Image.fromarray(np.zeros((768, 1366, 3), np.uint8)).save(tmp_path / "a.png")
    held, made = [], []
    monkeypatch.setattr(service, "only_one", lambda name=service.MUTEX, sddl=None: held.append(name) or 1)
    monkeypatch.setattr(service, "settle", lambda: None)

    class Made:
        def __init__(self, make, map_id, where, **kw):
            made.append(kw)

        def serve(self, until=None):
            pass

        def status(self):
            return {}
    monkeypatch.setattr(service, "Service", Made)
    assert cli.main(["perceive", "--frames", str(tmp_path), "--minutes", "0.01"]) == 0
    assert held == [service.SAVED_MUTEX] and made[0]["address"] == service.SAVED_ADDRESS
    assert made[0]["info"].name == "perceive-saved.json" and made[0]["stuck_s"] == service.STUCK_S
    assert service.SAVED_MUTEX != service.MUTEX and service.SAVED_ADDRESS != service.ADDRESS
    monkeypatch.setenv(service.WHICH, "saved")
    c = ServiceClient("watch", start=False)
    assert (c.address, c.info.name) == (service.SAVED_ADDRESS, "perceive-saved.json")
    monkeypatch.setattr(service, "_start_detached", lambda *a: pytest.fail("started a service"))
    monkeypatch.setattr(service, "_ENSURED", [-1e18])
    assert service.ensure(1, log=lambda m: None) is False
    monkeypatch.delenv(service.WHICH)
    c = ServiceClient("watch", start=False)
    assert (c.address, c.info.name) == (service.ADDRESS, "perceive.json")


def test_perceive_looks_at_the_one_rate_and_has_no_other_pace(tmp_path, monkeypatch):
    # (`perceive --wide-every S` until 2026-10-30: the whole screen is in every frame's pass now, at localization.rate.HZ)
    from PIL import Image

    from gamelab import __main__ as cli
    Image.fromarray(np.zeros((768, 1366, 3), np.uint8)).save(tmp_path / "a.png")
    monkeypatch.setattr(service, "only_one", lambda name=service.MUTEX, sddl=None: 1)
    monkeypatch.setattr(service, "settle", lambda: None)
    seen = []

    class Made:
        def __init__(self, make, map_id, where, **kw):
            seen.append(kw.get("hz", service.HZ))

        def serve(self, until=None):
            pass

        def status(self):
            return {}
    monkeypatch.setattr(service, "Service", Made)
    assert cli.main(["perceive", "--frames", str(tmp_path), "--minutes", "0.01"]) == 0
    assert seen == [service.HZ] and not hasattr(service, "pace")
    with pytest.raises(SystemExit):
        cli.main(["perceive", "--frames", str(tmp_path), "--wide-every", "0.2"])


def test_a_looks_frame_gone_from_the_ring_comes_out_black_and_is_counted():
    """A look's frame is copied out of the service's ring as its state is taken: one overwritten since (by the frame
    RING_SLOTS later) comes out black, counted (`lost`, said as the command ends); her heading never learns from it
    (test_heading). The ring holds 16 since the native hot paths made 30 frames a second: 533 ms then, as 8 did at
    15; 1.07 s at the 15 since 2026-10-30."""
    from gamelab.localization.feed import Ring
    from gamelab.localization.worldstate import WorldState
    assert service.RING_SLOTS * 1000 / service.HZ >= 500  # (at the frames a second the service asks)
    w, h = STRETCHED.frame_size
    ring = Ring(slots=2, shape=(h, w, 3))
    c = ServiceClient("tour", start=False, ensure=None)
    try:
        c.ring, c.epoch = ring, 1
        states = [WorldState(k, float(k), True, geo=STRETCHED, epoch=1,
                             slot=ring.put(k, float(k), np.full((h, w, 3), k + 1, np.uint8))) for k in range(3)]
        assert (c.frame_of(states[2]) == 3).all() and (c.frame_of(states[1]) == 2).all() and c.lost == 0
        gone = c.frame_of(states[0])  # (frame 2 went into its slot)
        assert gone.shape == (h, w, 3) and not gone.any() and c.lost == 1
    finally:
        c.ring = None
        ring.close(unlink=True)


def test_the_service_says_whether_gamelabs_c_is_in_use():
    """A DLL that couldn't be built leaves perception to Python and OpenCV, slower: the service's console says which
    as each run starts (and the session record has it), and every 10 s line while the C isn't all in use (native.c's,
    the masked match on AVX2, and the monster search's step 1, search.c's); and those lines say if the search's noise
    bound was ever broken (MobDetector.noise_over)."""
    from gamelab import native
    said = []
    pub = service.Publisher((100, 100), log=said.append)
    runner = drawn_runner()
    pub.started(runner, 1)
    assert said == [f"perception: gamelab's C pieces {native.state()}; the monster search's step 1 "
                    f"{native.search_state()}; 15 frames a second, the whole screen in every frame's pass, 1 "
                    f"strip(s) of drops every 0.2 s by rotation; {runner.step.finder_line()}"]
    assert "the exact finder off: " in said[0]  # (a drawn runner has none: said, not silently the decisions alone)
    assert ("C pieces" in pub.status(0.0)) == pub.slow
    assert pub.slow == (native.lib() is None or not native.masked_in_c() or native.search_lib() is None)
    assert "noise bound" not in pub.status(0.0)
    runner.step.eyes.detector.noise_over = 2  # (a reworked shape's peak outside mobs.NOISE_K's bound: said)
    assert "the monster search's noise bound broken 2 times" in pub.status(0.0)
    runner.step.close()


def test_the_service_says_and_publishes_her_touches(tmp_path):
    """Her touches (worldstate's 'touch' events, perception.touches): each said in the service's log, MISS or the
    damage's number and how late it was told, published as a telemetry event 'touch' with its fields; a MISS told again
    as damage ('touch_fix') and one with another player on her (`crowded`) said so; and the 10 s line counts them, the
    MISSes and those her HP bar alone told."""
    from gamelab import telemetry
    from gamelab.localization.tracking import Event
    from gamelab.localization.worldstate import WorldState
    from gamelab.perception.touches import DAMAGE, HP, MISS, Touch
    said = []
    pub = service.Publisher((100, 100), log=said.append)
    runner = drawn_runner()
    telemetry.record_to("perceive", tmp_path)
    pub.started(runner, 1)
    try:
        events = [Event("touch", 5.0, data=Touch(5.0, MISS, MISS).data()),
                  Event("touch", 6.6, data=Touch(6.5, DAMAGE, "54", late=0.07).data()),
                  Event("touch", 8.2, data=Touch(8.2, DAMAGE, how=HP).data()),
                  Event("touch", 10.0, data={**Touch(10.0, MISS, MISS).data(), "crowded": True}),
                  Event("touch_fix", 10.2, data={**Touch(10.0, DAMAGE).data(), "was": MISS})]
        for e in events:
            pub.state(WorldState(1, e.t, True, hp=0.9, geo=STRETCHED, events=[e]))
    finally:
        telemetry.stop()
    assert said[-5:] == ["  touched: MISS, HP 90%", "  touched: damage 54 (0.07 s after its popup), HP 90%",
                         "  touched: damage (her HP bar alone: no popup of hers), HP 90%",
                         "  touched: MISS (another player on her: maybe theirs), HP 90%",
                         "  touched: damage after all (its popup read MISS: her HP dropped), HP 90%"]
    (path,) = tmp_path.glob("*-perceive.jsonl")
    got = [r for r in telemetry.read(path) if r["topic"] == "event" and r["kind"] in ("touch", "touch_fix")]
    assert [(r["kind"], r["touch"], r["number"], r["how"], r["at"]) for r in got] == [
        ("touch", MISS, "MISS", "popup", 5.0), ("touch", DAMAGE, "54", "popup", 6.5), ("touch", DAMAGE, None, HP, 8.2),
        ("touch", MISS, "MISS", "popup", 10.0), ("touch_fix", DAMAGE, None, "popup", 10.0)]
    runner.step.counts.update({"touches": 3, "misses": 1, "touches by HP": 1})
    assert "; touches 3 (1 MISS, 1 by her HP bar alone)" in pub.status(0.0)
    runner.step.close()


def test_the_service_says_its_passes_time_and_publishes_it():
    """The console's 10 s line says the frame loop's time since the line before (Perf, perf_line): nothing at a run's
    first line, nor across runs (a new step); and each time a 'perf' record of the same window (test_perf)."""
    from gamelab import telemetry
    from gamelab.localization.worldstate import WorldState
    pub = service.Publisher((100, 100), log=lambda m: None)
    runner = drawn_runner()
    pub.started(runner, 1)
    records = []
    sink, telemetry._sink = telemetry._sink, records.append
    try:
        assert "a pass" not in pub.status(100.0)  # (the first line: nothing to count from)
        for k in range(150):
            pub.perf.state(WorldState(k, 100 + k / 15, True, work={"s": 0.012, "look s": 0.008, "wide s": 0.007,
                                                                   "detections": 3, "strips": 2}), 100 + k / 15 + 0.013)
        line = pub.status(110.0, 15.0)
        assert "; a pass 12 ms (p90 12, p99 12, max 12): her look 8 and the whole screen 7 at once" in line
        assert "; 3.0 monsters found and 0.0 followed a frame, 2.0 strips of drops; a state 13 ms old" in line
        perf = [r for r in records if r["topic"] == "perf"]
        assert len(perf) == 1 and perf[0]["s"] == 10.0 and perf[0]["fps"] == 15.0
        assert perf[0]["pass_hist"] == {"12": 150}  # (its passes by the ms)
        other = drawn_runner()
        pub.started(other, 1)  # (a new run: its step counts from 0)
        assert "a pass" not in pub.status(120.0) and [r for r in records if r["topic"] == "perf"] == perf
    finally:
        telemetry._sink = sink
    runner.step.close()
    other.step.close()


def test_perf():
    """service.Perf, the 10 s line's and the 'perf' record's numbers: each frame's pass (median, p90, p99, the most; and
    from 2026-11-17 the passes counted by the ms nearest each, `pass_hist`), her look's and the whole screen's in it,
    the detections, the monsters followed and the strips of drops a frame, each state's age as it goes out (a frame not
    on screen not counted), the tracks made and flickers a minute; the window begun again at each record. (Until
    2026-10-30 the searches' thread's: each whole screen there, its result's age, her band's own searches, the thread's
    busy share.)"""
    from gamelab.localization.tracking import Track
    from gamelab.localization.worldstate import WorldState
    from gamelab.perception.mobs import Mob
    mob = Mob("pig", 0, 0, 1, 1, 0.9)
    live = [Track(1, "pig", None, 0.0, 0.0, mob, 0.0, 0.0), Track(2, "pig", None, 0.0, 0.0, mob, 0.0, 0.0, state="dead")]
    perf = service.Perf(100.0)
    perf.begin(100.0, {"tracks": 5, "flickers": 1})
    for k in range(150):  # 10 s at 15 frames a second
        t = 100 + k / 15
        perf.state(WorldState(k, t, True, tracks=live, work={
            "s": 0.030 if k % 5 == 0 else 0.012, "look s": 0.008, "wide s": 0.006 + 0.001 * (k % 5),
            "detections": 4, "strips": 2 if k % 2 else 3}), t + (0.020 if k % 5 == 0 else 0.012))
    perf.state(WorldState(999, 105.0, False), 106.0)  # (not on screen: not counted)
    r = perf.record(110.0, {"tracks": 65, "flickers": 11}, fps=15.0)
    assert (r["s"], r["fps"]) == (10.0, 15.0)
    assert r["pass_ms"] == [12.0, 30.0, 30.0, 30.0] and r["look_ms"] == [8.0, 8.0] and r["wide_ms"] == [8.0, 10.0, 10.0]
    assert r["pass_hist"] == {"12": 120, "30": 30} and list(r).index("pass_hist") == list(r).index("pass_ms") + 1
    assert (r["detections_a_frame"], r["tracks_a_frame"], r["strips_a_frame"]) == (4.0, 1.0, 2.5)
    assert r["age_ms"] == [12.0, 20.0] and (r["tracks_a_min"], r["flickers_a_min"]) == (360.0, 60.0)
    said = service.perf_line(r)
    assert said.startswith("; a pass 12 ms (p90 30, p99 30, max 30): her look 8 and the whole screen 8 at once (p90 8, "
                           "10); 4.0 monsters found and 1.0 followed a frame, 2.5 strips of drops; a state 12 ms old as "
                           "it goes out (p90 20); ")
    assert "exact" not in said  # (where it doesn't run)
    perf.state(WorldState(1000, 110.5, True, work={"s": 0.01, "exact s": 0.004, "exact": 3, "bars shared": 1}), 111.0)
    r2 = perf.record(120.0, {"tracks": 65, "flickers": 11}, fps=15.0)
    assert r2["exact_ms"] == [4.0, 4.0, 4.0] and r2["exact_finds_a_min"] == 18.0 and r2["bars_shared_a_min"] == 6.0
    assert r2["pass_hist"] == {"10": 1}  # (the window's own)
    assert "the exact finder 4.0 ms (p90 4.0, max 4.0), 18 added a minute" in service.perf_line(r2)
    empty = perf.record(120.0, {"tracks": 65, "flickers": 11})  # (a window with no frame: none said)
    assert empty["pass_ms"] == [None, None, None, None] and empty["pass_hist"] == {} and empty["tracks_a_min"] == 0
    assert service.perf_line(empty).startswith("; 0.0 monsters found and 0.0 followed a frame, 0.0 strips of drops; ")


def _client_process(address: str, info: str) -> None:
    c = ServiceClient("doomed", address=address, info=Path(info), ensure=None, log=lambda m: None)
    c.ready(30.0)
    time.sleep(60)


def test_a_client_killed_is_dropped(tmp_path):
    svc = Running(tmp_path, "client")
    viewer = svc.client("watch")
    ctx = multiprocessing.get_context("spawn")
    doomed = ctx.Process(target=_client_process, args=(svc.address, str(svc.info)), daemon=True)
    try:
        assert viewer.ready(30.0), viewer.why
        doomed.start()
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and "doomed" not in [c["name"] for c in (viewer.status() or {}).get(
                "clients", [])]:
            time.sleep(0.1)
        assert "doomed" in [c["name"] for c in viewer.status()["clients"]]
        doomed.terminate()
        doomed.join(5.0)
        time.sleep(0.5)
        assert [c["name"] for c in viewer.status()["clients"]] == ["watch"]
        assert viewer.latest(Asks(time.monotonic()), timeout=2.0) is not None  # the service goes on
    finally:
        viewer.close()
        if doomed.is_alive():
            doomed.terminate()
        svc.stop()


def test_a_full_frame_is_the_screens_next_frame_at_full_size(tmp_path):
    svc = Running(tmp_path, "full", full=True)
    pet = svc.client("pet", acts=True)
    try:
        assert pet.ready(30.0), pet.why
        after = time.monotonic()
        full = pet.full_frame(after)
        assert full.shape == (1080, 1920, 3) and int(full[0, 0, 0]) in (10, 20, 30)
    finally:
        pet.close()
        svc.stop()


def test_a_slow_whole_screen_holds_the_frames_to_what_it_takes(tmp_path):
    # Each whole screen taking 0.15 s: in every frame's pass since 2026-10-30, so the frames come no faster than it
    # (until then it ran on a thread of its own, the frames at 30 a second beside it); a look waits for a frame's pass.
    svc = Running(tmp_path, "slow", slow=0.15)
    hunt = svc.client("tour", acts=True, throws=True)
    try:
        assert hunt.ready(30.0), hunt.why
        assert hunt.latest(Asks(time.monotonic(), band=True), timeout=5.0) is not None
        t0 = time.monotonic()
        asked = hunt.latest(Asks(t0, band=True), timeout=2.0)
        waited = time.monotonic() - t0
        assert asked is not None and asked.band_at == asked.t >= t0 and 0.15 <= waited < 0.6
        assert 3 < _rate(hunt, 1.0) < 8  # (15 a second asked for)
    finally:
        hunt.close()
        svc.stop()


def test_the_commands_side_asks_and_waits_and_gives_up(monkeypatch):
    from gamelab.localization.worldstate import WorldState
    from gamelab.perception.framecheck import Problem
    client = ServiceClient("tour", acts=True, start=False, ensure=None)
    client.alive = True
    sent = []
    monkeypatch.setattr(client, "_send", lambda *msg: sent.append(msg) or True)
    now = time.monotonic()
    client.states.append(_state(1, now - 1.0))
    assert client.latest(Asks(now, band=True, loot=True), timeout=0.05) is None
    assert len(sent) == 1 and sent[0][0] == "ask" and sent[0][1].loot and not sent[0][1].band  # (a frame and its drops)
    client.states.append(_state(2, now + 0.01, loot=[]))
    assert client.latest(Asks(now, band=True, loot=True), timeout=0.05).seq == 2
    assert client.latest(Asks(now + 0.02), timeout=0.05, ask=False) is None and len(sent) == 1  # (a glance asks none)
    client.states.append(WorldState(3, now + 0.02, False, why="the game isn't in front",
                                    bad=Problem("window", "the game isn't in front")))
    t0 = time.monotonic()
    assert client.latest(Asks(now + 0.015), timeout=1.0) is None and time.monotonic() - t0 < 0.5  # at once
    assert client.problem().kind == "window"
    client.alive = False
    assert client.latest(Asks(0.0), timeout=0.1) is None and client.problem().kind == "perception"


def _state(seq, t, **kw):
    from gamelab.localization.worldstate import WorldState
    kw.setdefault("tag", (480, 308))
    kw.setdefault("where", (1000.0, 500.0, 0, (0.0, 0.0)))
    return WorldState(seq, t, True, **kw)


def test_the_service_publishes_what_it_sees_as_watch_did(tmp_path, monkeypatch):
    # watch's records, now the service's (Publisher): a session, a scene 10 times a second (every monster, the drops
    # last searched and where), the tracks twice a second, her EXP gains; it sends no key and brings nothing forward.
    from maplehelper import win32

    from gamelab import telemetry, window
    from gamelab.control import client as player_client
    from gamelab.localization import worldstate
    from gamelab.perception.exp_number import ExpReading
    from test_feed import feed
    touched = []
    for obj, name in ((win32, "send_key"), (window, "bring_to_front"), (window, "move_cursor"),
                      (player_client, "send"), (player_client, "submit"), (player_client, "cancel")):
        monkeypatch.setattr(obj, name, lambda *a, _n=name, **k: touched.append(_n))
    model = small_map()
    model.mob_exp["Pig"] = 13  # (as on Thicket Around the Beach II: a pig's kill)
    eyes = Drawn(model)

    class Gaining(_Look):  # the number drawn as data: 421 EXP, then a pig's 13 more 0.5 s in
        def look_at(self, full, t, ropes):
            obs = super().look_at(full, t, ropes)
            eyes.exp = 10 if t - self.t0 >= 0.5 else 0
            obs.exp, obs.exp_box = eyes.frame(t, ropes).exp, np.full((1, 1), eyes.exp, np.uint8)
            return obs
    monkeypatch.setattr(worldstate.exp_number, "read",
                        lambda box: ExpReading(421 + (13 if box[0, 0] else 0), 2.5, (19,)))

    def make(map_id, geo):
        step = WorldStep(Senses(eyes, model, band=(100, 100)), throws=False, schedule=SCHEDULE)
        return feed.Runner(ListFrames([np.zeros((4, 4, 3), np.uint8)]), Gaining(eyes), step)
    assert SCHEDULE == worldstate.WATCH  # (the drops' rotation, published)
    telemetry.record_to("perceive", tmp_path)
    address = rf"\\.\pipe\gamelab-perceive-test-pub-{os.getpid()}-{time.monotonic_ns()}"
    svc = Service(make, 1, lambda: (STRETCHED, None), address=address, log=lambda m: None,
                  publish=service.Publisher((100, 100), log=lambda m: None))
    svc.serve(until=time.monotonic() + 1.8)
    assert touched == []
    (path,) = tmp_path.glob("*-perceive.jsonl")
    records = telemetry.read(path)
    topics = {r["topic"] for r in records}
    assert {"session", "scene", "tracks", "exp"} <= topics and records[0]["command"] == "perceive"
    scenes = [r for r in records if r["topic"] == "scene"]
    assert 8 <= len(scenes) <= 25 and scenes[-1]["monsters"][0]["kind"] == "pig"  # 10 a second for ~1.8 s
    # Where the drops were last searched (every strip in view by rotation: WorldState.drops), her platform among them.
    assert scenes[-1]["her"]["platform"] in {lk[0] for lk in scenes[-1]["looked"]}
    assert [t["kind"] for t in [r for r in records if r["topic"] == "tracks"][-1]["list"]] == ["pig"]
    exp = [r for r in records if r["topic"] == "exp"]
    assert [(r["exp"], r["level"], r["gain"], r["kinds"], r["total"]) for r in exp] == [(434, 19, 13, ["pig"], 13)]


def test_the_commands_attach_as_what_they_are_and_none_has_a_feed_or_sweep_flag(monkeypatch):
    # The hunting commands send keys and tell her throws (the hunt's pace); a hunter built not to throw (the agent's
    # idle one) sends keys but doesn't hunt; `hunt look` is a viewer. No command looks for itself any more:
    # --feed/--no-feed and --sweep are gone.
    from gamelab import __main__ as cli
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.localization import mapdata
    for cmd in (["hunt", "clear", "--no-feed"], ["tour", "--loop", "--sweep"], ["nav", "35", "--feed"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(cmd)
    made = []

    class Client:
        def __init__(self, name, **kw):
            made.append((name, kw))
            self.welcome, self.why = {"pid": 1, "epoch": 1, "map": kw["map_id"]}, ""

        def ready(self, timeout):
            return True

        def full_frame(self, after):
            raise AssertionError("no frame wanted here")
    monkeypatch.setattr(service, "ServiceClient", Client)
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore: SimpleNamespace(log=print,
                                                                                               geo=STRETCHED))
    fits = []  # (the commands that hunt set a client of the wrong size right as they start: test_window_size)
    monkeypatch.setattr(cli, "_fit_start", lambda title, fix: fits.append(type(fix).__name__))
    monkeypatch.setattr(mapdata, "load", lambda map_id: small_map())
    monkeypatch.setattr(hunter_mod, "Hunter", lambda eyes, keys, model, log, feed, **kw: SimpleNamespace(feed=feed))
    for argv, viewer, throws, want in ((["tour", "--loop"], False, True, (True, True)),
                                       (["tour"], False, False, (True, False)),
                                       (["hunt", "look"], True, True, (False, False))):
        args = cli.build_parser().parse_args(argv)
        cli._hunter(args, viewer=viewer, throws=throws)
        name, kw = made[-1]
        assert (kw["acts"], kw["throws"]) == want, argv
    assert fits == ["SizeFix"]  # the hunt's alone: one built not to throw and `hunt look` send no Alt+Enter at start
    cli._PERCEPTION.clear()


def test_watch_counts_the_frames_of_a_new_run_numbered_from_1_again(monkeypatch):
    # A run's frames are numbered from 1 (the map changed, or the service started again): watch goes on counting them
    # and saying what they show. Before, it waited for the new numbers to pass the old (0 frames a second meanwhile).
    from collections import deque

    from gamelab import __main__ as cli
    from gamelab.localization.worldstate import WorldState
    from gamelab.perception.framecheck import Problem
    logged = []
    monkeypatch.setattr(cli, "_log", logged.append)
    script = [((1, 1), WorldState(k, 0.0, True, tag=(480, 308), where=(1000.0, 500.0, 0, (0.0, 0.0))))
              for k in range(1, 40)]
    script += [((2, 1), WorldState(k, 0.0, False, why="the game is minimized",
                                   bad=Problem("minimized", "the game is minimized"))) for k in range(1, 5)]

    class Perception:  # the service's client: a state at each wait, then the service started again
        def __init__(self):
            self.states, self.run = deque(maxlen=8), None

        def wait_frame(self, timeout):
            time.sleep(0.002)
            if script:
                run, st = script.pop(0)
                if run != self.run:
                    self.run = run
                    self.states.clear()
                self.states.append(st)
            return True

        def status(self):
            return {}
    monkeypatch.setattr(cli, "_perception", lambda model, title, name, acts: Perception())
    assert cli.main(["watch", "--minutes", "0.01", "--map", "10002073"]) == 0
    assert logged[:2] == ["the game is on screen: watching", "not watching: the game is minimized"]


def test_a_command_on_another_map_waits_for_the_services_run_on_it(tmp_path):
    # The service starts on map 1; a command that acts on map 2 attaches: it's welcomed, and ready() returns only once
    # the service's run on map 2 has begun (a new run: its rings and epoch), so no state of map 1's run reaches it.
    svc = Running(tmp_path, "maps")
    hunt = svc.client("tour", acts=True, throws=True, map_id=2)
    try:
        assert hunt.ready(30.0), hunt.why
        assert hunt.welcome["map"] == 2 and hunt.epoch == 2 and all(st.epoch == 2 for st in hunt.states)
        assert hunt.latest(Asks(time.monotonic()), timeout=5.0) is not None
    finally:
        hunt.close()
        svc.stop()


# --- what it lets in (the plan's S1, gamelab.winsec) -------------------------------------------------------------

def test_only_one_and_running_take_access_denied_as_another_service(monkeypatch):
    """An elevated service's mutex asked about from a process that isn't (Windows denies it) is another service
    running: `only_one` gives None (it raised before, every ENSURE_EVERY_S, in a service `ensure` had started beside
    the elevated one) and `running` True (it said none ran). The real ones as ever, perceive's SDDL on its mutex."""
    name = f"Local\\gamelab-perceive-test-{os.getpid()}-{time.monotonic_ns()}"
    lock = service.only_one(name, winsec.for_user())
    try:
        assert lock is not None and service.running(name) and service.only_one(name) is None
    finally:
        winsec.close_handle(lock)
    assert not service.running(name)

    class Denied:  # kernel32 refusing the mutex (ERROR_ACCESS_DENIED)
        def CreateMutexW(self, sa, owned, name):
            ctypes.set_last_error(winsec.ERROR_ACCESS_DENIED)
            return None

        def OpenMutexW(self, access, inherit, name):
            ctypes.set_last_error(winsec.ERROR_ACCESS_DENIED)
            return None
    monkeypatch.setattr(winsec, "_k32", Denied)
    assert service.only_one(service.MUTEX) is None and service.running(service.MUTEX)


def test_ensure_starts_nothing_while_the_agent_runs(monkeypatch):
    """While the agent runs (its mutex held: `python -m gamelab run`) a command's `ensure` starts no service beside its
    perceive (the agent's child, restarted by it), and says so once; nor does one of the agent's children (its pid in
    GAMELAB_AGENT_CHILD, which the agent's crash marker names). Otherwise one is started as ever."""
    started, said = [], []
    monkeypatch.setattr(service, "_start_detached", lambda command, folder: started.append(command))
    monkeypatch.setattr(service, "running", lambda *a: False)
    monkeypatch.setattr(service, "saved", lambda *a: False)
    monkeypatch.setattr(service, "_ENSURED", [-1e18])
    monkeypatch.setattr(service, "_AGENT_SAID", [False])
    agent, _ = winsec.create_mutex(winsec.AGENT_MUTEX, winsec.for_user())  # (the test's own name: conftest)
    try:
        assert service.ensure(10002073, log=said.append) is False and service.ensure(10002073, log=said.append) is False
    finally:
        winsec.close_handle(agent)
    assert started == []
    assert said == ["perception: the agent runs perception (python -m gamelab run): none is started here"]
    paths.SESSION.write_text(json.dumps({"pid": 4242, "state": "idle"}), encoding="utf-8")  # (the test's own: conftest)
    monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "4242")
    assert service.ensure(10002073, log=said.append) is False and started == [] and len(said) == 1
    monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "4243")  # (a child of an agent gone: the marker names another)
    assert service.ensure(10002073, log=said.append) is True and len(started) == 1
    assert "perceive --map 10002073" in started[0] and said[-1].startswith("perception: started the service")


def _dropped(conn, timeout: float = 10.0) -> bool:
    """Whether the service closed `conn`'s pipe within `timeout` s, nothing said on it first."""
    try:
        if not conn.poll(timeout):
            return False
        conn.recv_bytes()
    except (EOFError, OSError):
        return True
    return False


def test_the_service_loads_every_message_a_client_sends_and_drops_one_that_carries_a_class(tmp_path, monkeypatch):
    """Every message a command sends loads through `inbound` as it was sent; one that carries a class (not Asks) or is
    too long drops its client, nothing of it run, the service serving on; and a Service made with an SDDL (perceive's,
    winsec.for_user) has it on its pipe (winsec.SecureListener's instances) and on both its rings (the looks' and the
    full frames' sections, as a command opens them)."""
    from gamelab.perception.framecheck import BadLook

    from test_winsec import _for_user_only, section_security
    # What a command sends, as its ServiceClient sends it (multiprocessing's pickles, down a pipe pair here): its hello,
    # an ask, her throws (with her aim, and without), full asks (at any size, and not), status, bye. Each loads through
    # `inbound` as it was sent.
    ours, theirs = multiprocessing.Pipe()
    c = ServiceClient("tour", acts=True, throws=True, map_id=2, start=False, ensure=None, log=lambda m: None)
    c._conn, c.alive, c.welcome = ours, True, {"map": 2, "next": 2}
    c._send_on(ours, ("hello", c.hello.__dict__))  # (as `_run` says hello)
    assert c.latest(Asks(5.5, loot=True, mesos_only=True), timeout=0.05) is None
    c.throw(6.0, "left", None, (5, "horny-mushroom", 10.0, 3))
    c.throw(6.5, "right")
    for any_size in (True, False):
        with pytest.raises(BadLook):
            c.full_frame(7.0, timeout=0.01, any_size=any_size)
    assert c.status(timeout=0.01) is None
    sent = [service.inbound(theirs.recv_bytes(service.MAX_INBOUND)) for _ in range(7)]
    c.close()  # (its bye)
    sent.append(service.inbound(theirs.recv_bytes(service.MAX_INBOUND)))
    hello = {"name": "tour", "pid": os.getpid(), "acts": True, "throws": True, "fast": True, "map": 2}
    assert sent == [("hello", hello), ("ask", to_ask(Asks(5.5, loot=True, mesos_only=True))),
                    ("throw", 6.0, "left", None, (5, "horny-mushroom", 10.0, 3)), ("throw", 6.5, "right"),
                    ("full", 1, 7.0, True), ("full", 2, 7.0), ("status",), ("bye",)]
    theirs.close()
    for data in (pickle.dumps(["hello"]), pickle.dumps(()), pickle.dumps((1, 2)), b"\x80\x05N.", b"not a pickle"):
        with pytest.raises(pickle.UnpicklingError):  # (a request that isn't one, or doesn't load)
            service.inbound(data)
    # A pickle of a class that isn't Asks: its client dropped, nothing of it run, the service up and its other client
    # served; and one longer than MAX_INBOUND.
    ran = []
    monkeypatch.setattr(os, "system", lambda command: ran.append(command) or 0)
    evil = b"cos\nsystem\n(S'echo pwned'\ntR."  # (GLOBAL os system, called with a string: os.system('echo pwned'))
    with pytest.raises(pickle.UnpicklingError, match="takes no os.system"):
        service.inbound(evil)
    address = rf"\\.\pipe\gamelab-perceive-test-{os.getpid()}-inbound-{time.monotonic_ns()}"
    info = tmp_path / "perceive.json"
    svc = Service(lambda map_id, geo: drawn_runner(), 1, lambda: (STRETCHED, None), address=address, info=info,
                  log=lambda m: None, hz=30.0, sddl=winsec.for_user())
    serving = threading.Thread(target=svc.serve, daemon=True)
    serving.start()
    watch = ServiceClient("watch", address=address, info=info, ensure=None, log=lambda m: None)
    key = None
    try:
        assert watch.ready(30.0), watch.why
        key = bytes.fromhex(service.read_info(info)["authkey"])
        for data in (evil, b"\x80\x05" + b"N" * service.MAX_INBOUND + b"."):
            bad = multiprocessing.connection.Client(address, family="AF_PIPE", authkey=key)
            try:
                bad.send_bytes(data)
            except OSError:  # (too long: dropped while it was being written)
                pass
            assert _dropped(bad)
            bad.close()
        assert ran == [] and serving.is_alive() and watch.alive and watch.wait_frame(5.0)
        assert [h.name for h in svc.attached()] == ["watch"] and svc.counts["connected"] == 3
        _for_user_only(winsec.security_of(svc._listener._listener._handle_queue[0]))  # (its pipe's next instance)
        for ring in (svc.ring, svc.full_ring):
            _for_user_only(section_security(ring.name))
    finally:
        watch.close()
        svc.stop()
        serving.join(10.0)
        try:  # (the accepting thread let go of: it waits for one more client)
            if key is not None:
                multiprocessing.connection.Client(address, family="AF_PIPE", authkey=key).close()
        except (OSError, EOFError, multiprocessing.AuthenticationError):
            pass
    assert not serving.is_alive()


def test_a_client_refuses_a_server_that_isnt_the_expected_pid(tmp_path, monkeypatch):
    """The agent's client (`server_pid`: its perceive child's pid) asks Windows who made the pipe as it connects,
    before a thing is unpickled: a pipe of another process's (lab/perceive.json written by it too) is refused, its
    connection closed, why said once; one the agent has no perceive for too. Its own perceive's is taken, as a dev
    command's client (no server_pid) takes any."""
    address = rf"\\.\pipe\gamelab-perceive-test-{os.getpid()}-pid-{time.monotonic_ns()}"
    key = os.urandom(32)
    info = tmp_path / "perceive.json"
    service.write_info(info, {"pid": 1, "address": address, "authkey": key.hex()})
    listener = multiprocessing.connection.Listener(address, family="AF_PIPE", authkey=key)
    accepted = []

    def accept() -> None:
        for _ in range(5):
            try:
                accepted.append(listener.accept())
            except (EOFError, OSError, multiprocessing.AuthenticationError):  # (a client gone as it was accepted)
                pass
    t = threading.Thread(target=accept, daemon=True)
    t.start()
    made, real, connect = [], winsec.pipe_server_pid, multiprocessing.connection.Client
    monkeypatch.setattr(multiprocessing.connection, "Client", lambda *a, **k: made.append(connect(*a, **k)) or made[-1])
    try:
        said = []

        def client(expected):
            return ServiceClient("tour", acts=True, throws=True, map_id=2, address=address, info=info, ensure=None,
                                 start=False, log=said.append, server_pid=expected)
        theirs = client(lambda: 4242)
        monkeypatch.setattr(winsec, "pipe_server_pid", lambda handle: 5150)  # (another process made the pipe)
        assert theirs._connect() is None and theirs._connect() is None and theirs.connects == 0
        assert theirs.why == "the pipe's server (pid 5150) isn't the agent's perceive (pid 4242)"
        assert said == [f"perception: {theirs.why}: not attached"]  # (once)
        assert [conn.closed for conn in made] == [True, True]  # (each closed as it was made: nothing read off it)
        monkeypatch.setattr(winsec, "pipe_server_pid", real)
        none = client(lambda: None)  # (the agent has no perceive running)
        assert none._connect() is None and none.why.endswith("isn't the agent's perceive (it has none running)")
        assert made[-1].closed
        for ok in (client(os.getpid), ServiceClient("watch", address=address, info=info, ensure=None, start=False)):
            conn = ok._connect()  # (this process made the pipe: Windows says so)
            assert conn is made[-1] and not conn.closed and ok.connects == 1
            conn.close()
    finally:
        t.join(10.0)
        for conn in accepted:
            conn.close()
        listener.close()


def test_a_server_pid_that_fails_once_is_tried_again_and_the_client_attaches(tmp_path):
    """The agent's client asks `server_pid` (its Keeper's perceive) as it connects: one that raises (no perceive in
    the Keeper's table for a moment) counts as not its server, said, the connection closed, and its thread goes on,
    trying again every RECONNECT_S: its next try attaches. (The thread ended on it for good: no reconnect, `alive`
    never true.) Pipes and events the test's own; the client closed and its thread joined whatever it finds."""
    address = rf"\\.\pipe\gamelab-perceive-test-{os.getpid()}-pid-fails-{time.monotonic_ns()}"
    key = os.urandom(32)
    info = tmp_path / "perceive.json"
    service.write_info(info, {"pid": os.getpid(), "address": address, "authkey": key.hex()})
    listener = multiprocessing.connection.Listener(address, family="AF_PIPE", authkey=key)
    accepted, asked, said = [], [], []

    def accept() -> None:
        for _ in range(3):
            try:
                accepted.append(listener.accept())
            except (EOFError, OSError, multiprocessing.AuthenticationError):
                pass
    serving = threading.Thread(target=accept, daemon=True)
    serving.start()

    def server_pid():
        asked.append(time.monotonic())
        if len(asked) == 1:
            raise KeyError("perceive")
        return os.getpid()
    c = ServiceClient("tour", acts=True, throws=True, map_id=2, address=address, info=info, ensure=None,
                      log=said.append, server_pid=server_pid)
    try:
        deadline = time.monotonic() + 10 * service.RECONNECT_S
        while c.connects == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert c.connects == 1 and c._thread.is_alive() and len(asked) == 2
        assert asked[1] - asked[0] >= service.RECONNECT_S * 0.9
        assert said == ["perception: the pipe's server can't be checked (KeyError: 'perceive'): not attached"]
    finally:
        c.close()
        c._thread.join(10.0)
        try:  # (the accepting thread let go of: it waits for one more client)
            multiprocessing.connection.Client(address, family="AF_PIPE", authkey=key).close()
        except (OSError, EOFError, multiprocessing.AuthenticationError):
            pass
        serving.join(10.0)
        for conn in accepted:
            conn.close()
        listener.close()
    assert not c._thread.is_alive()


def test_a_clients_heard_moves_with_every_message():
    """`heard`: when the client last heard from the service (time.monotonic), at each message whatever it is (the
    agent kills a perceive it hasn't heard from in 90 s); None until the first."""
    c = ServiceClient("tour", acts=True, map_id=2, start=False, ensure=None)
    assert c.heard is None
    before = time.monotonic()
    c._take(("gap", 2))
    first = c.heard
    assert first is not None and first >= before and c.gaps == 2
    time.sleep(0.02)
    c._take(("state", WorldState(1, 0.0, False, epoch=7)))  # (of a run it wasn't welcomed to: left out, but heard)
    assert c.heard > first and c.stale == 1


def test_the_stop_event_ends_serve_through_close():
    """The agent's stop for its perceive (GAMELAB_STOP_EVENT: an event only the two of them have): once it's set, the
    frame loop ends and `serve` closes the service as Ctrl+C does (its recording's queued saves written, the Lie
    Detector's tracking stopped, its rings let go of). A threading.Event stands in for the handle, then a real event is
    waited for as perceive waits for it; a handle that can't be waited on is said, and the service runs on."""
    for real in (False, True):
        closed = []
        recording = SimpleNamespace(start=lambda hunting: None, saw=lambda st, frame, epoch: None, line=lambda: "",
                                    close=lambda: closed.append("recording"))
        svc = Service(lambda map_id, geo: drawn_runner(), 1, lambda: (STRETCHED, None), address="unused",
                      log=lambda m: None, hz=30.0, recording=recording)
        svc._listener = SimpleNamespace(close=lambda: closed.append("pipe"))  # (no pipe: nobody attaches here)
        k32 = None
        if real:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateEventW.restype = ctypes.c_void_p
            k32.CreateEventW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p)
            k32.SetEvent.argtypes = k32.CloseHandle.argtypes = (ctypes.c_void_p,)
            event = k32.CreateEventW(None, True, False, None)  # (manual reset, unnamed: as the agent makes it)
            waiter = service.stop_on_event(svc, event)
        else:
            event = threading.Event()
            waiter = service.stop_on_event(svc, event, wait=lambda e: e.wait())
        serving = threading.Thread(target=svc.serve, daemon=True)
        serving.start()
        deadline = time.monotonic() + 10.0
        while svc.ring is None and time.monotonic() < deadline:  # (its run made: the frame loop going)
            time.sleep(0.01)
        assert svc.ring is not None and serving.is_alive() and waiter.name == "perceive-stop" and waiter.daemon
        k32.SetEvent(event) if real else event.set()
        serving.join(10.0)
        waiter.join(5.0)
        assert not serving.is_alive() and not waiter.is_alive() and svc._stop
        assert closed == ["recording", "pipe"] and svc.ring is None and svc.full_ring is None
        if real:
            k32.CloseHandle(event)
    said = []
    svc = _svc()
    service.stop_on_event(svc, 0, log=said.append).join(5.0)  # (no event: it can't be waited on)
    assert not svc._stop and said == [f"perception: {service.STOP_EVENT_ENV} (0) can't be waited on: it stops only as "
                                      f"it would without it"]


def test_perceive_hands_its_sddl_to_its_mutex_and_service_and_stops_on_the_agents_event(tmp_path, monkeypatch):
    """`perceive` asks for its mutex, pipe and rings for this user, SYSTEM and the administrators alone at a Medium
    label (winsec.for_user, the plan's S1): it hands that SDDL to only_one and to its Service (a fake here: that a
    Service given it secures its pipe and rings is the real Service's test above,
    test_the_service_loads_every_message_a_client_sends_and_drops_one_that_carries_a_class); with GAMELAB_STOP_EVENT
    (the agent's), it stops once that event is set (service.stop_on_event, started before it serves); without it,
    nothing waits for one, and with one that isn't a handle, it's said."""
    from PIL import Image

    from gamelab import __main__ as cli
    Image.fromarray(np.zeros((768, 1366, 3), np.uint8)).save(tmp_path / "a.png")
    held, made, stops, said = [], [], [], []
    monkeypatch.setattr(service, "only_one", lambda name=service.MUTEX, sddl=None: held.append((name, sddl)) or 1)
    monkeypatch.setattr(service, "settle", lambda: None)
    monkeypatch.setattr(service, "stop_on_event", lambda svc, handle: stops.append((svc, handle)))
    monkeypatch.setattr(cli, "_log", said.append)

    class Made:
        def __init__(self, make, map_id, where, **kw):
            made.append(kw)

        def serve(self, until=None):
            pass

        def status(self):
            return {}
    monkeypatch.setattr(service, "Service", Made)
    monkeypatch.delenv(service.STOP_EVENT_ENV, raising=False)
    argv = ["perceive", "--frames", str(tmp_path), "--minutes", "0.01"]
    assert cli.main(argv) == 0
    assert held == [(service.SAVED_MUTEX, winsec.for_user())] and made[0]["sddl"] == winsec.for_user() and stops == []
    monkeypatch.setenv(service.STOP_EVENT_ENV, "1234")
    assert cli.main(argv) == 0 and [handle for _, handle in stops] == [1234]
    monkeypatch.setenv(service.STOP_EVENT_ENV, "a handle")
    assert cli.main(argv) == 0 and len(stops) == 1
    assert (f"perception: {service.STOP_EVENT_ENV}='a handle' isn't a handle: it stops only as it would without it"
            in said)


def test_a_hunter_built_with_the_agents_perception_options_starts_none_and_takes_only_its_perceive(monkeypatch):
    """_hunter's `perception` (the agent's: hunter_for's perception_kw) reaches its client through _MainParts and
    _perception: `ensure` None (it starts no service: the agent's perceive is its child) and `server_pid` (that
    perceive's pid, checked as it connects). A dev command's client has service.ensure and takes any, as before."""
    from gamelab import __main__ as cli
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.localization import mapdata
    made = []

    class Client:
        def __init__(self, name, **kw):
            made.append(kw)
            self.welcome, self.why = {"pid": 1, "epoch": 1, "map": kw["map_id"]}, ""

        def ready(self, timeout):
            return True
    monkeypatch.setattr(service, "ServiceClient", Client)
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore: SimpleNamespace(log=print,
                                                                                               geo=STRETCHED))
    monkeypatch.setattr(mapdata, "load", lambda map_id: small_map())
    monkeypatch.setattr(hunter_mod, "Hunter", lambda eyes, keys, model, log, feed, **kw: SimpleNamespace(feed=feed))
    args = cli.build_parser().parse_args(["hunt", "look"])
    try:
        cli._hunter(args, viewer=True, perception={"ensure": None, "server_pid": os.getpid})
        cli._hunter(args, viewer=True)
    finally:
        cli._PERCEPTION.clear()
    assert [(kw["ensure"], kw["server_pid"]) for kw in made] == [(None, os.getpid), (service.ensure, None)]
    from gamelab.control import client
    assert all(kw["while_open"] is client.while_open for kw in made)  # (the hard stop's gate: no game brought forward)


def test_a_whole_frame_read_brings_nothing_forward_while_the_hard_stop_holds(monkeypatch, tmp_path):
    """The review of S1S-stop: the agent's hard stop gates every way its process brings the game forward (Senses.look
    with hands off, the window fix, __main__._game_geometry), but a read of a whole frame (ServiceClient.full_frame:
    her pet's panel, a hunt's start reads, a key check's, through the eyes' full_frames) brought it forward itself
    when the game wasn't in front, after the cut too, pulling it in front of the console `ctl stop --now` was typed in.
    With the gate shut (`while_open`: control.client.while_open, which __main__._perception hands every command's
    client) it doesn't, and the read is asked again as ever; with it open, the game is brought forward as before."""
    from gamelab import window
    from gamelab.control import client
    from gamelab.perception.framecheck import BadLook, Problem
    fronted, asked = [], []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append((title, client.stopped())))
    c = ServiceClient("tour", acts=True, throws=True, map_id=1, title="MapleStory", ensure=None, start=False,
                      address=r"\\.\pipe\gamelab-test-no-service", info=tmp_path / "perceive.json",
                      while_open=client.while_open)

    def full(after, timeout, any_size=False):  # (the game behind the console at each read's first ask)
        asked.append(after)
        if len(asked) % 2:
            raise BadLook(Problem("window", "the game isn't in front (foreground: 'Windows PowerShell')"))
        return np.zeros((768, 1366, 3), np.uint8)
    monkeypatch.setattr(c, "_full", full)
    client.stop_all("ctl stop --now")
    assert c.full_frame(time.monotonic()).shape == (768, 1366, 3) and len(asked) == 2
    c.bring_forward(Problem("window", "the game isn't in front"))  # (Senses.look's, with its hands on: none either)
    assert fronted == []
    client.resume_all()
    c.full_frame(time.monotonic())
    assert fronted == [("MapleStory", None)] and len(asked) == 4


def test_no_bring_forward_comes_after_the_hard_stop_has_shut_its_gate(monkeypatch, tmp_path):
    """The review of S1S-ld: the client asked the hard stop's gate, then brought the game forward (window.bring_to_front:
    FindWindowW, AttachThreadInput, BringWindowToTop, SetForegroundWindow, each letting other threads run), so `ctl
    stop --now` shutting the gate on the control pipe's thread between the two still had the game pulled in front of
    its console after `stop_all` had returned. The check and the bring-forward are one step (`while_open`:
    control.client.while_open, begun only with the gate open, and waited for by the hard stop): a hard stop come while
    the game is brought forward waits for it, so its focus change comes before `stop_all` returns, never after; and
    none goes once it has. `stop_all` lets go of the gate's lock while it waits and is told of the act's end, so it
    returns None as soon as the act is done, well within client.ACT_WAIT_S (the review of S1U-io's fixes: one that
    wasn't told waited the whole ACT_WAIT_S, and one that held the gate's lock through its wait also said a 50 ms act
    was a window not answering). Real threads: a read's bring-forward under way (its focus change 50 ms on) as the gate
    is shut from another."""
    from gamelab import window
    from gamelab.control import client
    from gamelab.perception.framecheck import Problem
    began, returned, changes = threading.Event(), threading.Event(), []

    def bring_to_front(title, wait=0.0):  # (its ctypes calls, the GIL let go, then its focus change)
        began.set()
        time.sleep(0.05)
        changes.append(returned.is_set())  # (whether `stop_all` had returned by then)
        return True
    monkeypatch.setattr(window, "bring_to_front", bring_to_front)
    c = ServiceClient("tour", acts=True, throws=True, map_id=1, title="MapleStory", ensure=None, start=False,
                      address=r"\\.\pipe\gamelab-test-no-service", info=tmp_path / "perceive.json",
                      while_open=client.while_open)
    reader = threading.Thread(target=c.bring_forward, args=(Problem("window", "the game isn't in front"),),
                              daemon=True)
    try:
        reader.start()
        assert began.wait(5)
        t0 = time.monotonic()
        said = client.stop_all("ctl stop --now")  # (the control pipe's thread, the read's bring-forward under way)
        took = time.monotonic() - t0
        returned.set()
    finally:
        reader.join(5)
    assert changes == [False], changes  # (its focus change before `stop_all` returned)
    assert said is None and took < client.ACT_WAIT_S / 2, (said, took)  # (as the act was done: about its 50 ms)
    c._fronted = -1e18
    c.bring_forward(Problem("window", "the game isn't in front"))
    assert changes == [False] and not reader.is_alive()  # (none once the gate is shut)


def test_a_bring_forward_stuck_on_a_window_not_answering_holds_up_no_hard_stop_cut_or_status(monkeypatch, tmp_path):
    """The review of S1T-ld: `while_open` held the gate's lock through its act, the game brought forward
    (window.bring_to_front: BringWindowToTop, SetForegroundWindow and ShowWindow wait for the window's thread), so with
    the game or the window in front not answering, the agent's hard stop (Supervisor.submit: client.stop_all under its
    own lock) waited for it: the gate open, no plan cut, `ctl status` waiting, as long as the window took. The act is
    done outside the lock, waited for client.ACT_WAIT_S at most: the hard stop shuts the gate at once, and a plan or a
    bring-forward asked while `stop_all` still waits is refused at once, the gate's lock let go through the wait (the
    review of S1U-io's fixes: a plan asked only after `stop_all` had returned proved nothing of it); its cut and the
    status come within that, and the agent's log says a bring-forward still under way may yet bring the game forward.
    Real threads: a read's bring-forward stuck till the test lets it go."""
    from gamelab import window
    from gamelab.agent.supervisor import HardStop, Supervisor
    from gamelab.control import client
    from gamelab.perception.framecheck import Problem

    from test_supervisor import Ports
    cuts, said, done = [], [], {}
    real_stop_all, stop_all_returned = client.stop_all, []

    def stop_all(by):  # (the real one, its return's time kept: whether what's asked meanwhile came before it)
        words = real_stop_all(by)
        stop_all_returned.append(time.monotonic())
        return words
    monkeypatch.setattr(client, "stop_all", stop_all)
    ports = Ports()
    ports.input = SimpleNamespace(up=lambda: True, cut_running=lambda: cuts.append(time.monotonic()))
    sup = Supervisor(ports, log=said.append)
    hung, began = threading.Event(), threading.Event()

    def bring_to_front(title, wait=0.0):  # (a window not answering: its call waits till it does)
        began.set()
        hung.wait(10)
        return True
    monkeypatch.setattr(window, "bring_to_front", bring_to_front)
    c = ServiceClient("tour", acts=True, throws=True, map_id=1, title="MapleStory", ensure=None, start=False,
                      address=r"\\.\pipe\gamelab-test-no-service", info=tmp_path / "perceive.json",
                      while_open=client.while_open)
    reader = threading.Thread(target=c.bring_forward, args=(Problem("window", "the game isn't in front"),),
                              daemon=True)

    def hard_stop():  # (the control pipe's thread: `ctl stop --now`)
        sup.submit(HardStop("ctl stop --now"))
        done["stop"] = time.monotonic()

    def status():  # (`ctl status`)
        sup.snapshot()
        done["status"] = time.monotonic()
    meanwhile, acted = {}, []

    def ask_meanwhile():  # (a plan, then a bring-forward, asked as soon as the gate is shut: `stop_all` waiting)
        until = time.monotonic() + 5
        while client.stopped() is None and time.monotonic() < until:
            time.sleep(0.001)
        t = time.monotonic()
        try:
            client.send([[0, "left", "down"], [40, "left", "up"]], name="walk")
        except client.HardStopped as e:
            meanwhile["plan"] = (str(e), time.monotonic() - t)
        t = time.monotonic()
        meanwhile["act"] = (client.while_open(lambda: acted.append("brought forward")), time.monotonic() - t)
        meanwhile["while_waiting"] = not stop_all_returned
    piper = threading.Thread(target=hard_stop, daemon=True)
    asker = threading.Thread(target=status, daemon=True)
    planner = threading.Thread(target=ask_meanwhile, daemon=True)
    refused = None
    try:
        reader.start()
        assert began.wait(5)
        asked = time.monotonic()
        planner.start()
        piper.start()
        asker.start()
        piper.join(client.ACT_WAIT_S + 2.0)
        asker.join(client.ACT_WAIT_S + 2.0)
        planner.join(client.ACT_WAIT_S + 2.0)
        held = (sorted(done), bool(cuts), client.stopped(), reader.is_alive())
        if "stop" in done:  # (a plan asked while the bring-forward is still stuck: refused at once)
            with pytest.raises(client.HardStopped) as refused:
                client.send([[0, "right", "down"], [40, "right", "up"]], name="walk")
    finally:
        hung.set()
        reader.join(5)
        piper.join(5)
        asker.join(5)
        planner.join(5)
    assert held == (["status", "stop"], True, "a hard stop (ctl stop --now)", True), held
    assert done["stop"] - asked < client.ACT_WAIT_S + 1.5 and refused is not None
    (why, plan_s), (brought, act_s) = meanwhile["plan"], meanwhile["act"]  # (asked while `stop_all` still waited)
    assert why == "a hard stop (ctl stop --now): nothing is sent until `ctl resume`" and brought is False
    assert plan_s < client.ACT_WAIT_S / 2 and act_s < client.ACT_WAIT_S / 2 and acted == [], meanwhile
    assert meanwhile["while_waiting"] and len(stop_all_returned) == 1, meanwhile
    assert (f"agent: the hard stop (ctl stop --now) went on with 1 bring-forward of the game under way since before "
            f"it, not done in {client.ACT_WAIT_S:g} s (a window not answering?): the game may yet come to the front"
            ) in said
    assert not (reader.is_alive() or piper.is_alive() or asker.is_alive())


def test_a_command_lets_go_of_the_perception_clients_closed_before_each_new_one(monkeypatch):
    """_perception keeps a command's clients to close at its end (_PERCEPTION), but not those closed already: the
    agent's (`run`, building hunters for days: each hunter it lets go of has its client closed, agent.supervisor's
    `_let_go`) are let go of as each new one is made, so it doesn't keep every client it ever made, each with its last
    states and the events it took. One whose start raises (another command holds the service on another map) is closed
    then: nothing else holds it, and an agent's would take every state, open, for its whole life."""
    from gamelab import __main__ as cli
    made = []

    class Client:
        def __init__(self, name, **kw):
            made.append(self)
            self.welcome, self.why, self.closes = {"pid": 1, "epoch": 1, "map": kw["map_id"]}, "", 0

        def ready(self, timeout):
            if len(made) == 4:
                raise RuntimeError("the perception service looks at map 10000012 for `tour`")
            return True

        @property
        def closed(self) -> bool:
            return self.closes > 0

        def close(self):
            self.closes += 1
    monkeypatch.setattr(service, "ServiceClient", Client)
    model = SimpleNamespace(id=10002073)
    try:
        first, second = (cli._perception(model, "MapleStory", "agent", acts=True) for _ in range(2))
        assert cli._PERCEPTION == [first, second]
        first.close()  # (her idle hunter let go of: replaced by a session's)
        third = cli._perception(model, "MapleStory", "tour", acts=True, throws=True)
        assert cli._PERCEPTION == [second, third] and first.closes == 1
        with pytest.raises(RuntimeError, match="for `tour`"):
            cli._perception(model, "MapleStory", "agent", acts=True)
        assert made[3].closes == 1 and cli._PERCEPTION == [second, third, made[3]]
        fifth = cli._perception(model, "MapleStory", "agent", acts=True)
        assert cli._PERCEPTION == [second, third, fifth] and [c.closes for c in made] == [1, 0, 0, 1, 0]
    finally:
        cli._PERCEPTION.clear()


def test_live_perceive_builds_its_run_at_the_games_native_size_alone(monkeypatch):
    """The owner's answer of 2026-12-01: the game's one live client size is its native 1366x768 (window.CLIENT_SIZES),
    1920x1080 the wrong resolution. A run is made at the geometry its first build reads and kept for the service's life
    (Service._build), and live perceive took 1920x1080 too (service.window_geometry): started with the client windowed
    there (or full screen on a 1920x1080 desktop), its run was built at that size, and once the client was set to
    1366x768 (as the agent's warning asks, or its window fix's Alt+Enter does) every frame was unfit, "the game's
    client is 1366x768, not 1920x1080", till the agent was started again (the audit of run K: the pass dialog never
    looked at, the guard blind, a hunt standing still). Now none is built at another size: the states say why ("size"),
    and the run is built at 1366x768 once the client is set to it."""
    from gamelab import window
    area = {"left": 100, "top": 50, "width": 1920, "height": 1080}
    monkeypatch.setattr(window, "find_game", lambda title: 1)
    monkeypatch.setattr(window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(window, "client_rect", lambda hwnd: dict(area))
    geo, problem = service.window_geometry("MapleStory")
    assert geo is None and problem.kind == "size", problem
    assert problem.why == ("the game's client is 1920x1080, not 1366x768: waiting for it to be set back (it isn't "
                           "resized here)")
    monkeypatch.setattr(service.gcstats, "freeze", lambda: (0, 0.0))  # (the test's process left as it is)
    made = []

    def make(map_id, g):
        made.append((map_id, g.client))
        return drawn_runner()
    svc = Service(make, 1, lambda: service.window_geometry("MapleStory"), address="unused", log=lambda m: None)
    try:
        assert not svc._build() and svc.geo is None and made == [] and svc._why.kind == "size"
        area.update(width=1366, height=768)  # (set right: in the game's options, or by the agent's Alt+Enter twice)
        assert svc._build() and svc.geo.client == (1366, 768) and made == [(1, (1366, 768))]
        assert svc.ring is not None and svc.epoch == 1
    finally:
        svc.close()
    assert service.window_geometry("MapleStory")[0].client == (1366, 768)
