"""A plan that takes over from the running one (a splice: control.client.splice, control.player's Player.run): the
navigator's chains replanned while one runs (control.navigator.REPLAN) are handed over with no key let go between. And
every plan the player played recorded as its result is read (telemetry's `plan`, from 2026-11-17: control.client.wait),
from its send to the player taking it and to its first key, on time.perf_counter, one clock for every process."""

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from gamelab import telemetry, window
from gamelab.control import client
from gamelab.control import player as player_mod
from gamelab.control.alarm import LIE_CURSOR, LIE_DETECTOR_ERROR, LIE_OK
from gamelab.control.player import Alarm, Player, allowed_keys

# The pointer's own trail (the offline fixture puts a guard in its place for each test; a test that plays one with fakes
# under it puts it back)
_MOVE_CURSOR = window.move_cursor
# How soon every key held is let go after her window's end or the test's showing, whatever the key thread is doing
# (Player.run's releaser): "within about 20 ms", the review of C18's fix
RELEASE_S = 0.02
# ... and after what the releaser looks for every wait step (player.WAIT_STEP_S): lab/STOP, a cancel, the game out of
# the foreground. A step is 15 ms with the 1 ms timer serve asks for, up to two ticks of 15.6 ms in a test's process
# (Event.wait's), with a margin: the key thread had let go 0.37-0.65 s after them, busy with a splice (the review of
# S1S-player)
POLL_S = 0.06


def _player(monkeypatch, tmp_path, flag=None, keys=None):
    """A Player whose keys go to `sent` (name, down) and whose inbox and outbox are tmp_path's, the game in front."""
    from maplehelper.keys import parse
    sent = []
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    for mod in (player_mod, client):
        monkeypatch.setattr(mod, "INBOX", inbox)
        monkeypatch.setattr(mod, "OUTBOX", outbox)
    monkeypatch.setattr(player_mod, "ALARM", tmp_path / "ALARM.json")
    monkeypatch.setattr(client, "ALARM", tmp_path / "ALARM.json")
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect",
                        lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down)))
    allowed = allowed_keys(keys) if keys is not None else {k: parse(k) for k in ("right", "left", "alt", "z", "f")}
    return Player(allowed, "Game", flag, keys=keys, log=lambda m: None), sent, inbox, outbox


def _splice_later(inbox, running: str, delay: float, plan: dict) -> threading.Timer:
    """Write a splice into plan `running` after `delay` s, as client.splice does (its tmp file, then in place)."""
    def put():
        tmp = inbox / f"{running}.splice.tmp"
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        tmp.replace(inbox / f"{running}.splice")
    timer = threading.Timer(delay, put)
    timer.start()
    return timer


class _Watch:
    """The Lie Detector's watch as the served player's loop asks it (control.player._serve): it has looked at the game,
    records nothing, and runs until the test lets the loop end (`cleared`)."""
    recording = test_ended = None

    def __init__(self):
        self.looked, self.cleared, self.stopped = threading.Event(), threading.Event(), threading.Event()
        self.looked.set()

    def is_alive(self):
        return True

    def join(self, timeout=None):
        pass


@contextlib.contextmanager
def _serving(monkeypatch, tmp_path, p):
    """Player `p` served by its loop (control.player._serve: its inbox looked at every 10 ms, each plan claimed, played
    and answered) on a thread of its own until the block ends."""
    monkeypatch.setattr(player_mod, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(player_mod, "PLAYER_LOG", tmp_path / "player.log")
    monkeypatch.setattr(player_mod.win32, "precise_timers", contextlib.nullcontext)
    watch = _Watch()
    thread = threading.Thread(target=player_mod._serve, args=(p, watch, time.monotonic()), name="served-player",
                              daemon=True)
    thread.start()
    try:
        yield
    finally:
        watch.cleared.set()
        thread.join(10)


def _claim(inbox, plan_id: str) -> dict:
    """Plan `plan_id` taken from the inbox as the served player takes it (control.player._serve): its file renamed
    .running and read, with its id and when it was taken."""
    running = inbox / f"{plan_id}.running"
    (inbox / f"{plan_id}.json").replace(running)
    taken = time.perf_counter()
    return dict(json.loads(running.read_text(encoding="utf-8")), id=plan_id, taken=taken)


def _plans(records) -> list[dict]:
    return [r for r in records if r["topic"] == "plan"]


class _FakeMSS:
    """mss.MSS for a plan that records: a black frame of the region asked for, never the screen."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def grab(self, region):
        return np.zeros((region["height"], region["width"], 4), np.uint8)


def test_a_plan_cancelled_before_its_first_key_presses_nothing_and_is_answered(monkeypatch, tmp_path):
    """`gamelab stop` (client.cut_running) on a plan the player has yet to take: its sender gets its answer, at once and
    with nothing pressed, not a wait of 120 s for a plan withdrawn."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], lead_ms=0, focus=False, name="throw")
    client.cut_running()
    plan = json.loads((inbox / f"{plan_id}.json").read_text())
    (inbox / f"{plan_id}.json").replace(inbox / f"{plan_id}.running")  # (taken: control.player's serve)
    result = p.run(dict(plan, id=plan_id))
    assert sent == [] and result["problems"] == ["cancelled"] and not (inbox / f"{plan_id}.cancel").exists()


@pytest.mark.parametrize("cut", ["its cancel file", "lab/STOP", "none"])
@pytest.mark.parametrize("acts", ["focus", "focus and a resize"])
def test_a_plan_cut_before_it_starts_is_answered_with_nothing_done_to_the_game(monkeypatch, tmp_path, cut, acts):
    """The reviews of S1S-ld: Player.run resized the game's window and brought the game to the front for a plan before
    anything looked at its cancel file or lab/STOP (its key thread's first wait: `cut`), so a plan claimed as the hard
    stop cut it (client.cut_running's cancel files, then the Keeper's lab/STOP) pulled the game in front of the console
    `ctl stop --now` was typed in, and stopped there with no key sent. Cut already (its cancel file) or the player
    stopping (lab/STOP), a plan to be brought forward for (`focus`, client.send's default: the agent's plans, `window
    <size>`, the one sender of a resize, refused while it runs), or resized for too, is answered so at once
    ("cancelled", STOPPED), nothing done to the game: neither resized nor brought forward, no key; said in the player's
    log; its cancel file and a splice come for it gone, as at a plan's end. One not cut is resized for and brought
    forward as before (and refused, the game still behind). The review of S1T-ld: the focus alone wasn't tried, so a
    check of the resize alone passed it."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    done, logged = [], []
    p.log = logged.append
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Windows PowerShell")  # (the console in front)
    monkeypatch.setattr(player_mod.window, "bring_to_front", lambda title, wait=0.0: done.append(("fronted", title)))
    monkeypatch.setattr(player_mod.window, "resize_client", lambda hwnd, w, h: done.append(("resized", w, h)))
    sized = acts == "focus and a resize"
    plan_id = client.send([[0, "right", "down"], [500, "right", "up"]], lead_ms=0, name="walk",
                          window_client=(1366, 768) if sized else None)  # (focus: a plan's by default)
    plan = _claim(inbox, plan_id)  # (taken: control.player's serve)
    assert plan["focus"] is True and ("window_client" in plan) == sized
    client.splice(plan_id, [[0, "left", "down"], [40, "left", "up"]], 100, [], name="flow")
    if cut == "lab/STOP":
        player_mod.STOP.touch()  # (`stop-player`, the Keeper's hold of the player)
    elif cut == "its cancel file":
        client.cut_running()  # (the hard stop's cut)
    result = p.run(plan)
    if cut == "none":
        assert done == [("resized", 1366, 768)] * sized + [("fronted", "Game")] and sent == [], (done, sent)
        assert result == {"error": "game not in front (foreground: 'Windows PowerShell')"}
        return
    early = "cancelled" if cut == "its cancel file" else player_mod.STOPPED
    assert done == [] and sent == [], (done, sent)
    assert result["sent"] == [] and result["problems"] == [early]
    assert result["clock"]["taken"] == plan["taken"] and result["clock"]["first_key"] is None
    assert logged == [f"{plan_id}: cut before it began ({early}): nothing done, the game not brought forward"]
    assert not (inbox / f"{plan_id}.cancel").exists() and not (inbox / f"{plan_id}.splice").exists()


def test_a_splice_takes_over_at_its_time_with_the_arrow_held_kept_down(monkeypatch, tmp_path):
    """Mid-plan, a splice into it takes over at its at_ms of the running plan's clock: the running plan's keys after it
    don't go, the arrow both hold isn't let go (no 'up' for it, no second 'down'), a key the running plan holds that the
    new one doesn't is let go, and the new plan's events play from then on (its clock's start the splice's time). The
    running plan is answered at once with SPLICED (the new id, its at_ms, how late), the new one as any (the last plan's
    result, its id for serve), each with its own .running while it plays."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [100, "z", "down"], [400, "z", "up"], [900, "right", "up"]],
           "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 250, "held": ["right"], "events": [[0, "right", "down"], [100, "alt", "down"],
                                                                     [140, "alt", "up"], [300, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.12, new)
    started = time.perf_counter()
    result = p.run(old)
    took = time.perf_counter() - started
    assert result["id"] == "new" and result["problems"] == []
    assert [e[1:] for e in result["sent"]] == [["right", "down"], ["alt", "down"], ["alt", "up"], ["right", "up"]]
    assert sent == [("right", True), ("z", True), ("z", False), ("alt", True), ("alt", False), ("right", False)]
    assert 0.5 <= took < 0.8  # (250 ms into the old plan, then the new one's 300)
    answered = json.loads((outbox / "old.json").read_text())
    assert answered["problems"] == [client.SPLICED] and answered["spliced"]["to"] == "new"
    assert answered["spliced"]["at_ms"] == 250 and answered["spliced"]["late_ms"] < 20
    assert [e[1:] for e in answered["sent"]] == [["right", "down"], ["z", "down"]]
    assert not (inbox / "old.running").exists() and (inbox / "new.running").exists()  # (serve answers the new one)
    assert not (inbox / "old.splice").exists()


def test_a_splice_at_a_plans_end_carries_it_on_with_no_key_let_go_between(monkeypatch, tmp_path):
    """A splice whose time is the running plan's end (or past it): taken as its continuation, the keys held until it, so
    the arrow held through the end isn't let go (the end_ms queue let go of every key between two plans)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"]], "end_ms": 200, "capture": {"lead_ms": 0}}
    new = {"id": "next", "at_ms": 260, "held": ["right"], "events": [[100, "right", "up"]], "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.05, new)
    started = time.perf_counter()
    result = p.run(old)
    assert result["id"] == "next" and 0.33 <= time.perf_counter() - started < 0.6
    assert sent == [("right", True), ("right", False)]  # (down once, up once: nothing let go at the old plan's end)
    assert json.loads((outbox / "old.json").read_text())["spliced"]["to"] == "next"


def test_a_splice_seen_late_takes_over_at_once_and_says_how_late(monkeypatch, tmp_path):
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [600, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "late", "at_ms": 50, "held": ["right"], "events": [[0, "right", "down"], [50, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.2, new)
    p.run(old)
    late = json.loads((outbox / "old.json").read_text())["spliced"]["late_ms"]
    assert 120 <= late < 260, late
    assert sent == [("right", True), ("right", False)]


def test_a_malformed_or_disallowed_splice_is_refused_and_the_running_plan_plays_on(monkeypatch, tmp_path):
    """A splice is checked as any plan (player.validate: its keys allowed, its times sorted): refused, it's answered with
    the error under its own id and dropped, and the running plan plays on to its end as it was."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [300, "right", "up"]], "capture": {"lead_ms": 0}}
    bad = {"id": "bad", "at_ms": 100, "held": [], "events": [[0, "ctrl", "down"], [40, "ctrl", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.03, bad)
    result = p.run(old)
    assert "id" not in result and result["problems"] == []
    assert sent == [("right", True), ("right", False)]
    assert "not allowed" in json.loads((outbox / "bad.json").read_text())["error"]


def test_the_alarm_stops_a_spliced_plan_and_with_it_up_no_splice_but_its_kinds_is_taken(monkeypatch, tmp_path):
    """The Lie Detector's alarm halts a spliced plan as any (every key let go), and a splice that comes with the alarm up
    is refused unless it's of a kind that goes then (alarm.PLAN_KINDS: alarm_refusal), so nothing else is pressed."""
    flag = Alarm()
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, flag)
    old = {"id": "old", "events": [[0, "right", "down"], [2000, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 100, "held": ["right"], "events": [[0, "right", "down"], [1500, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.03, new)
    threading.Timer(0.3, flag.set).start()
    result = p.run(old)
    assert result["id"] == "new" and result["error"] == LIE_DETECTOR_ERROR
    assert sent == [("right", True), ("right", False)]  # (let go at the alarm, nothing after)
    # With the alarm up already: a splice of no kind is refused, nothing pressed
    p2, sent2, inbox2, outbox2 = _player(monkeypatch, tmp_path / "two")
    p2.alarm.set()
    refused = p2._splice_refusal({"id": "x", "events": [[0, "right", "down"], [40, "right", "up"]],
                                  "capture": {"lead_ms": 0}}, during=True)
    assert refused == LIE_DETECTOR_ERROR and sent2 == []


def test_with_the_alarm_up_a_splice_holds_only_keys_its_kind_presses_and_lets_go(monkeypatch, tmp_path):
    """With the Lie Detector alarm up, the keys a splice holds as it takes over (`held`: kept down or pressed then) are
    among its own presses: her retreat's are her moves, let go by its end, or the splice is refused (answered with why
    under its id) and nothing of it is pressed. A retreat's splice holding her attack key had pressed it with the alarm
    up, its `sent` saying nothing of it (the review of C17, 2026-11-17)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = Alarm()
    flag.set()
    flag.open("mini-game notice", 9.0)  # (seen just now: her retreat's window open)
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    right, left, attack = keys.right.name, keys.left.name, keys.attack.name
    old = {"id": "old", "kind": RETREAT, "events": [[0, right, "down"], [600, right, "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "kind": RETREAT, "at_ms": 100, "held": [attack],
           "events": [[0, right, "down"], [300, right, "up"]], "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.03, new)
    result = p.run(old)
    assert "id" not in result and result["problems"] == []
    assert sent == [(right, True), (right, False)]  # (the running retreat's keys alone)
    assert "isn't one of her moves' keys" in json.loads((outbox / "new.json").read_text())["error"]
    assert p._splice_refusal(dict(new, held=[right]), during=True, windowed=True) is None  # (her arrow, let go)
    assert "held at its end" in p._splice_refusal(dict(new, held=[left]), during=True, windowed=True)


def test_with_the_alarm_up_her_retreat_is_spliced_only_into_her_retreat(monkeypatch, tmp_path):
    """Her retreat's window (alarm.retreat_window_s, by the form seen first) stops the plan `run` took first, her
    retreat let through with the alarm up, and every splice taken into it. A splice of her retreat into another plan let
    through then (the Lie Detector cursor's) is refused (player.RETREAT_SPLICE), nothing of it pressed: it takes over
    only from a retreat of hers. Into her pet's food, let through until 2026-11-16, it had played 1.3 s past her window
    (the review of C17, 2026-11-17)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = Alarm()
    flag.set()
    flag.at = time.monotonic() - 1.0
    flag.open("mini-game notice", 9.0)  # (her window open)
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    mouse = []
    monkeypatch.setattr(player_mod.window, "move_cursor",  # (its trail 150 ms: the splice is seen meanwhile)
                        lambda x, y, wait, played: mouse.append((x, y)) or wait(time.perf_counter() + 0.15))
    right = keys.right.name
    cursor = {"id": "cursor", "kind": LIE_CURSOR, "events": [[0, "mouse", 309, 182]], "focus": False,
              "capture": {"lead_ms": 0}}
    away = {"id": "away", "kind": RETREAT, "at_ms": 100, "held": [], "events": [[0, right, "down"], [1500, right, "up"]],
            "capture": {"lead_ms": 0}}
    (inbox / "cursor.running").write_text("")
    (inbox / "cursor.splice").write_text(json.dumps(away), encoding="utf-8")  # (there as it starts)
    result = p.run(cursor)
    assert "id" not in result and "error" not in result and sent == [] and mouse == [(309, 182)]
    assert player_mod.RETREAT_SPLICE in json.loads((outbox / "away.json").read_text())["error"]
    assert p._splice_refusal(away, during=True, windowed=True) is None  # (into her retreat, held to its window)
    assert player_mod.RETREAT_SPLICE in p._splice_refusal(away, during=True)  # (not said: refused)


def test_with_only_the_alarm_file_up_her_retreat_is_spliced_only_into_her_retreat(monkeypatch, tmp_path):
    """The alarm file up (raised by another program: `watch --lie-detector`, the window fix), this player not having
    seen the Lie Detector: a plan of no kind of the alarm's plays on (the file isn't held against it), and her retreat
    spliced into it is refused (player.RETREAT_SPLICE), nothing of it pressed, as with this player's own alarm: no window
    of hers would stop it, nor the player's alarm. It had played past her window, its arrow let go 13.45 s after the
    file's sighting (the review of C17, 2026-11-17; older than C17)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, keys=keys)
    right = keys.right.name
    (tmp_path / "ALARM.json").write_text(json.dumps({"reason": "lie_detector", "at": round(time.time() - 1.0, 3)}))
    walk = {"id": "walk", "events": [[0, right, "down"], [200, right, "up"]], "end_ms": 400, "capture": {"lead_ms": 0}}
    away = {"id": "away", "kind": RETREAT, "at_ms": 250, "held": [], "events": [[0, right, "down"], [1500, right, "up"]],
            "capture": {"lead_ms": 0}}
    (inbox / "walk.running").write_text("")
    (inbox / "walk.splice").write_text(json.dumps(away), encoding="utf-8")  # (there as it starts)
    result = p.run(walk)
    assert not p.alarm.is_set() and "id" not in result and result["problems"] == []
    assert sent == [(right, True), (right, False)]  # (the walk's keys alone)
    assert player_mod.RETREAT_SPLICE in json.loads((outbox / "away.json").read_text())["error"]
    assert player_mod.RETREAT_SPLICE in p._splice_refusal(away, during=False)
    (tmp_path / "ALARM.json").unlink()
    assert p._splice_refusal(away, during=False) is None  # (no alarm: a plan as any)


def test_with_the_alarm_up_a_splice_of_the_lie_detectors_cursor_or_ok_holds_no_key(monkeypatch, tmp_path):
    """The Lie Detector cursor's and OK's plans (alarm.LIE_CURSOR, LIE_OK) are a mouse move or a click alone, and their
    own checks (lie_cursor_refusal, lie_ok_refusal) look at their events: with the alarm up, a splice of theirs holding a
    key as it takes over (`held`, which `switch` presses) is refused (player.LIE_SPLICE), nothing of it pressed and the
    pointer not moved; holding none, it's taken as before. Taken, the cursor's had pressed her attack key and the OK's
    her jump with the Lie Detector on screen (the review of C17, 2026-11-17; older than C17)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    right, attack, jump = keys.right.name, keys.attack.name, keys.jump.name
    cursor = {"id": "cursor", "kind": LIE_CURSOR, "at_ms": 60, "held": [attack], "events": [[0, "mouse", 309, 182]],
              "capture": {"lead_ms": 0}}
    ok = {"id": "ok", "kind": LIE_OK, "at_ms": 60, "held": [jump],
          "events": [[0, "mouse", 784, 430], [1000, "lbutton", "down"], [1080, "lbutton", "up"]],
          "capture": {"lead_ms": 0}}
    for splice in (cursor, ok):
        flag = Alarm()
        flag.set()
        flag.at = time.monotonic() - 1.0
        flag.open("mini-game notice", 9.0)  # (her window open)
        p, sent, inbox, outbox = _player(monkeypatch, tmp_path / splice["id"], flag, keys=keys)
        mouse = []
        monkeypatch.setattr(player_mod.window, "move_cursor",
                            lambda x, y, wait, played: mouse.append(("move", x, y)) or True)
        monkeypatch.setattr(player_mod.window, "pointer_on", lambda hwnd: True)
        monkeypatch.setattr(player_mod.win32, "send_mouse_button", lambda name, down: mouse.append((name, down)))
        away = {"id": "away", "kind": RETREAT, "events": [[0, right, "down"], [300, right, "up"]],
                "capture": {"lead_ms": 0}}
        (inbox / "away.running").write_text("")
        (inbox / "away.splice").write_text(json.dumps(splice), encoding="utf-8")  # (there as it starts)
        result = p.run(away)
        assert "id" not in result and result["problems"] == []
        assert sent == [(right, True), (right, False)] and mouse == []  # (her retreat's keys alone)
        error = json.loads((outbox / f"{splice['id']}.json").read_text())["error"]
        assert error.startswith(LIE_DETECTOR_ERROR) and player_mod.LIE_SPLICE in error
        assert p._splice_refusal(dict(splice, held=[]), during=True, windowed=True) is None


def test_a_splice_presses_no_key_it_holds_with_the_game_behind(monkeypatch, tmp_path):
    """The keys a splice holds (`held`) that aren't down yet go down as it takes over only as any plan's keys do, with
    the game in front: another window brought forward after the running plan's first key, the splice taking over lets
    go of what it doesn't hold, presses nothing, and the running plan stops with why (as at its own next key); the
    splice is answered as one never reached. Its held arrow had gone down in the other window, let go only at its first
    key, 300 ms later (the review of C17, 2026-11-17; older than C17)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    front, keys = {"title": "Game"}, []

    def press(key, down):  # (the person brings another window forward once the first key is down)
        keys.append((key.name, down, front["title"]))
        front["title"] = "Notepad"
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: front["title"])
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    walk = {"id": "walk", "events": [[0, "right", "down"], [600, "right", "up"]], "capture": {"lead_ms": 0}}
    flow = {"id": "flow", "at_ms": 150, "held": ["left"], "events": [[300, "left", "up"]], "capture": {"lead_ms": 0}}
    (inbox / "walk.running").write_text("")
    (inbox / "walk.splice").write_text(json.dumps(flow), encoding="utf-8")  # (there as it starts)
    result = p.run(walk)
    assert keys == [("right", True, "Game"), ("right", False, "Notepad")]  # (once it's behind, a release alone)
    assert "id" not in result and result["problems"] == ["game left the foreground; stopped pressing keys"]
    answered = json.loads((outbox / "flow.json").read_text())
    assert answered["sent"] == [] and answered["problems"] == ["cancelled"]
    assert not (outbox / "walk.json").exists()  # (not answered SPLICED: its result is run's, for serve)


def test_the_client_hands_a_splice_over_and_withdraws_one_not_taken(monkeypatch, tmp_path):
    """client.splice writes `{running}.splice` (no *.json: never a plan of its own), refused with the alarm up as `send`
    is; cancelling a splice the player hasn't taken withdraws it and cuts the plan it was to take over from short;
    `taken` reads that plan's result: SPLICED to it, taken; over without it, never (the splice withdrawn)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(client, "check_alarm", lambda: None)
    (inbox / "a.running").write_text("")
    sid = client.splice("a", [[0, "right", "down"]], 120, ["right"], end_ms=300, name="flow")
    assert (inbox / "a.splice").exists() and not list(inbox.glob("*.json"))
    plan = json.loads((inbox / "a.splice").read_text())
    assert plan["id"] == sid and plan["at_ms"] == 120 and plan["held"] == ["right"] and plan["end_ms"] == 300
    assert client.taken(sid) is None  # (its plan still runs)
    assert client.cancel(sid) is True  # withdrawn: no result will come for it ...
    assert not (inbox / "a.splice").exists() and (inbox / "a.cancel").exists()  # ... and the plan it was for cut
    (outbox / "a.json").write_text(json.dumps({"sent": [], "problems": ["cancelled"]}))
    assert client.taken(sid) is False
    # Taken: the plan it was for answered SPLICED to it
    (inbox / "b.running").write_text("")
    sid2 = client.splice("b", [], 0, [], name="flow")
    (inbox / "b.splice").unlink()  # (the player claimed it)
    (outbox / "b.json").write_text(json.dumps({"sent": [], "problems": [client.SPLICED], "spliced": {"to": sid2}}))
    assert client.taken(sid2) is True
    # Over first, never taken: the splice withdrawn
    (inbox / "c.running").write_text("")
    sid3 = client.splice("c", [], 0, [], name="flow")
    (outbox / "c.json").write_text(json.dumps({"sent": [], "problems": []}))
    assert client.taken(sid3) is False and not (inbox / "c.splice").exists()
    monkeypatch.setattr(client, "check_alarm", lambda: (_ for _ in ()).throw(client.LieDetectorAlarm("up")))
    with pytest.raises(client.LieDetectorAlarm):
        client.splice("c", [], 0, [])


def test_can_splice_follows_the_players_info_file(monkeypatch, tmp_path):
    """client.can_splice: a player that takes splices says so in paths.PLAYER_INFO as it starts (its pid, alive); none,
    a dead pid, or one that doesn't say splice: no (the navigator cuts and sends at once)."""
    info = tmp_path / "player.json"
    monkeypatch.setattr(client, "PLAYER_INFO", info)
    monkeypatch.setattr(client, "_INFO", {"stamp": None, "can": False})
    assert client.can_splice() is False
    info.write_text(json.dumps({"splice": 1, "pid": os.getpid(), "started": time.time()}))
    assert client.can_splice() is True
    time.sleep(0.02)
    info.write_text(json.dumps({"splice": 1, "pid": 2 ** 30, "started": time.time(), "x": 1}))  # (no such process)
    assert client.can_splice() is False
    info.unlink()
    assert client.can_splice() is False


def test_a_splice_during_a_mouse_trail_takes_over_before_the_next_event(monkeypatch, tmp_path):
    """A trail waits through the plan's own wait: a splice due during it takes over before the old plan's next key."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "mouse", 100, 100], [0, "f", "down"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 0, "held": [], "events": [[0, "alt", "down"], [40, "alt", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    (inbox / "old.splice").write_text(json.dumps(new))
    monkeypatch.setattr(player_mod.window, "move_cursor", lambda x, y, wait: wait(time.perf_counter()))

    result = p.run(old)

    assert result["id"] == "new" and result["problems"] == []
    assert sent == [("alt", True), ("alt", False)]  # the old plan's f never goes after its interrupted mouse move
    answered = json.loads((outbox / "old.json").read_text())
    assert answered["sent"] == [] and answered["problems"] == [client.SPLICED]


@pytest.mark.parametrize("how", ["its first key", "the splice's held key", "the splice's switch"])
def test_a_slow_splice_check_lets_no_key_go_past_her_window_s_end(monkeypatch, tmp_path, how):
    """Her window's end is looked at again right before any key goes down: a splice's check in the key thread (its
    file read, the line her retreat's plan let through is logged with) or its switch (the plan it takes over from
    answered, its line) may take past it. With the player's log slow (0.6 s a line: a busy disk) and 0.4 s of her
    window left, her retreat's own next key had gone down 0.31 s past its end after the splice's check, and the
    splice's held arrow 0.32 s past it, held there till 0.92 s past (the second review of C18). Here 0.6 s of it left,
    a line of 0.8 s, the splice there as the plan starts: no key goes down at or past her window's end, what's held
    is let go at its end (the releaser: the splice's arrow, pressed as it took over, before switch's line), and the
    plan playing there stops with RETREAT_OVER."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.player import RETREAT_OVER
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = Alarm()
    flag.set()
    flag.at = time.monotonic() - 8.4  # (0.6 s of the notice's 9 s left)
    flag.open("mini-game notice", 9.0)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    right, left = keys.right.name, keys.left.name
    slow = "spliced flow ->" if how == "the splice's switch" else "flow2"  # (the switch's line, or the check's)
    p.log = lambda line: time.sleep(0.8) if slow in line else None
    plan = {"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0},
            "events": [[0, left, "down"], [50, left, "up"], [2000, right, "down"], [2050, right, "up"]]}
    splice = {"id": "flow2", "kind": RETREAT, "capture": {"lead_ms": 0}, "at_ms": 3000, "held": [],
              "events": [[0, left, "down"], [50, left, "up"]]}
    if how != "its first key":  # (it holds her right arrow as it takes over, due before her window's end)
        splice.update(at_ms=200, held=[right], events=[[100, right, "up"]])
    (inbox / "flow.running").write_text("")
    (inbox / "flow.splice").write_text(json.dumps(splice), encoding="utf-8")  # (there as it starts: taken at once)
    result = p.run(plan)
    assert all(t < flag.until for t, _, down in sent if down), sent  # (none down at or past her window's end ...)
    assert all(t < flag.until + RELEASE_S for t, _, _ in sent), sent  # (... nor held past it)
    assert result["problems"] == [RETREAT_OVER] and "error" not in result
    if how == "the splice's switch":  # (it took over before her window's end, its arrow let go at it, mid-line)
        assert [(name, down) for _, name, down in sent] == [(left, True), (left, False), (right, True), (right, False)]
        assert sent[2][0] < flag.until - 0.2 and flag.until - 0.002 <= sent[3][0]
        assert result["id"] == "flow2" and result["sent"] == []
        assert json.loads((outbox / "flow.json").read_text())["problems"] == [client.SPLICED]
    else:  # (its check past her window's end: nothing more pressed, the splice answered as never reached)
        assert sent == [] and "id" not in result
        assert json.loads((outbox / "flow2.json").read_text())["problems"] == ["cancelled"]


def _windowed(left_s: float) -> Alarm:
    """The Lie Detector's alarm up, her window the notice's 9 s, `left_s` of it left."""
    flag = Alarm()
    flag.set()
    flag.at = time.monotonic() - (9.0 - left_s)
    flag.open("mini-game notice", 9.0)
    return flag


def _after(delay: float, fn) -> threading.Thread:
    """`fn` called on a thread of its own `delay` s on (started; the test joins it)."""
    thread = threading.Thread(target=lambda: time.sleep(delay) or fn(), daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize("end", ["her window's end", "the test shown"])
@pytest.mark.parametrize("how", ["the splice's read", "its check's line", "switch's line"])
def test_every_key_held_is_let_go_at_her_window_s_end_or_the_test_whatever_the_key_thread_is_doing(monkeypatch,
                                                                                                   tmp_path, how, end):
    """Decision 1: at the countdown's end every input stops, and when the test shows. A plan let through with the alarm
    up has a releaser of its own (Player.run's `release`): every key it holds is let go within RELEASE_S of her window's
    end (Alarm.until) or of the test's showing (Alarm.close), whatever the key thread is doing then: a splice's read
    held up by another program (0.5 s, the player's READ_RETRY_S), the line its check logs her retreat let through with
    (0.8 s: a busy disk), or switch's answer and its line, her arrow kept held by the splice across them. The key
    thread let go of them only once it was back in `wait`: 0.32-0.4 s past her window's end, 0.38 s after the test
    showed (the reviews of C18). Nothing goes down after it, and the plan stops as the key thread then finds it
    (RETREAT_OVER at her window's end, RETREAT_CLOSED at the test)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.player import RETREAT_CLOSED, RETREAT_OVER
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = _windowed(0.4 if end == "her window's end" else 8.0)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    right = keys.right.name
    slow = {"the splice's read": None, "its check's line": "her retreat's plan flow2",
            "switch's line": "spliced flow ->"}[how]
    p.log = lambda line: time.sleep(0.8) if slow is not None and slow in line else None
    if how == "the splice's read":
        real_read = player_mod._read_plan
        monkeypatch.setattr(player_mod, "_read_plan", lambda path: time.sleep(0.5) or real_read(path))
    plan = {"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0},
            "events": [[0, right, "down"], [3000, right, "up"]]}
    splice = {"id": "flow2", "kind": RETREAT, "capture": {"lead_ms": 0}, "held": [right],
              "events": [[100, right, "up"]],
              "at_ms": 200 if how == "switch's line" else 2500}  # (switch's: it takes over 0.2 s in, her arrow kept)
    (inbox / "flow.running").write_text("")
    closed = []

    def close():  # (the watchdog's look that sees the test: Alarm.close)
        closed.append(time.monotonic())
        flag.close("the mini-game is on screen: nothing goes")
    threads = [_splice_later(inbox, "flow", 0.1, splice)]
    if end == "the test shown":
        threads.append(_after(0.35 if how == "switch's line" else 0.25, close))
    try:
        result = p.run(plan)
    finally:
        for thread in threads:
            thread.join(10)
    at = flag.until if end == "her window's end" else closed[0]
    assert [(name, down) for _, name, down in sent] == [(right, True), (right, False)]  # (nothing down after)
    assert sent[0][0] < at - 0.2 and at - 0.002 <= sent[1][0] <= at + RELEASE_S, (sent, at)
    if end == "her window's end":
        assert result["problems"] == [RETREAT_OVER] and "error" not in result
    else:
        assert result["problems"] == [RETREAT_CLOSED] and result["error"] == RETREAT_CLOSED
    assert ("id" in result) == (how == "switch's line")  # (taken over there, before the end; refused or never reached)


def test_no_key_goes_down_once_the_releaser_has_let_go(monkeypatch, tmp_path):
    """The key thread past its last look at her window (`wait`, then the game in front looked at) when the test shows:
    the releaser lets go of what's held, and the key due then isn't pressed (its mark, under the keys' lock: `press`),
    the plan stopping with RETREAT_CLOSED. Without the mark it went down after the test showed."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.player import RETREAT_CLOSED
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = _windowed(8.0)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    sent, closed = [], []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    right, left = keys.right.name, keys.left.name

    def front():  # (the look right before her left arrow, nothing held: the test shows then, the key thread slow on)
        if not closed and sent and sent[-1][1:] == (right, False):
            closed.append(time.monotonic())
            flag.close("the mini-game is on screen: nothing goes")
            time.sleep(0.05)
        return "Game"
    monkeypatch.setattr(player_mod.win32, "foreground_title", front)
    result = p.run({"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0},
                    "events": [[0, right, "down"], [50, right, "up"], [300, left, "down"], [600, left, "up"]]})
    assert [(name, down) for _, name, down in sent] == [(right, True), (right, False)] and sent[1][0] < closed[0]
    assert result["problems"] == [RETREAT_CLOSED] and result["error"] == RETREAT_CLOSED


def test_no_key_a_splice_holds_goes_down_once_the_releaser_has_let_go(monkeypatch, tmp_path):
    """switch's counterpart: the test shows while switch looks at the game in front for the keys a splice holds
    (`blocked`, past its looks at the plan's halt and her window): the releaser lets go of what's held, and the
    splice's key new to it (her left, the plan's right let go) isn't pressed (its mark, under the keys' lock: `switch`),
    the plan stopping with RETREAT_CLOSED and the splice answered as never reached. Without the mark her left went down
    51 ms after the test showed (the review of S1S-player)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.player import RETREAT_CLOSED
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = _windowed(8.0)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    sent, closed = [], []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    right, left = keys.right.name, keys.left.name

    def front():  # (switch's look at the game in front: the test shows then, the key thread slow on)
        if not closed and sys._getframe(1).f_code.co_name == "blocked":
            closed.append(time.monotonic())
            flag.close("the mini-game is on screen: nothing goes")
            time.sleep(0.05)
        return "Game"
    monkeypatch.setattr(player_mod.win32, "foreground_title", front)
    splice = {"id": "flow2", "kind": RETREAT, "capture": {"lead_ms": 0}, "held": [left], "events": [[100, left, "up"]],
              "at_ms": 200}
    (inbox / "flow.running").write_text("")
    (inbox / "flow.splice").write_text(json.dumps(splice), encoding="utf-8")  # (there as it starts)
    result = p.run({"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0},
                    "events": [[0, right, "down"], [3000, right, "up"]]})
    assert closed and not [s for s in sent if s[2] and s[0] >= closed[0]], (sent, closed)  # (nothing down after)
    assert [(name, down) for _, name, down in sent] == [(right, True), (right, False)]
    assert closed[0] <= sent[1][0] <= closed[0] + RELEASE_S  # (her right let go as the test showed)
    assert result["problems"] == [RETREAT_CLOSED] and result["error"] == RETREAT_CLOSED and "id" not in result
    assert json.loads((outbox / "flow2.json").read_text())["problems"] == ["cancelled"]  # (never reached)


def test_a_plan_let_through_under_one_cycle_stops_at_the_next_ones_sighting(monkeypatch, tmp_path):
    """A plan let through with the alarm up under one cycle stops at another's sighting, as every plan does at a
    sighting: nothing goes down after it, what it holds is let go within RELEASE_S, and its error is the Lie Detector's
    (as the simulator's: sim.fakes.FakePlayer._cutoff). Its halt had been the window's closing alone, which a warning's
    sighting doesn't set: after the first cycle was answered and cleared (Watchdog._resume), 12 keys of the retreat went
    in the 1.1 s after the next sighting (the review of C18). The clear alone stops nothing (nor does the simulator's).
    The alarm's halts: one added after the closing, or for a cycle over, is set at once; one let through by the alarm
    file (no cycle of this player's) at the closing alone; one dropped at its plan's end, never."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = Alarm()
    flag.set()
    flag.open("quiz warning", 27.0)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    right, left = keys.right.name, keys.left.name
    events = [[i * 100, left if i % 2 == 0 else right, "down" if (i // 2) % 2 == 0 else "up"] for i in range(16)]
    times = {}

    def answered():  # (the first cycle over, answered: Watchdog._resume)
        times["cleared"] = time.monotonic()
        flag.clear()

    def sighted():  # (the next cycle's warning, not timed: no window of its own)
        times["seen"] = time.monotonic()
        flag.set()
        flag.open("quiz warning", 0.0)
    threads = [_after(0.25, answered), _after(0.55, sighted)]
    try:
        result = p.run({"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0}, "events": events})
    finally:
        for thread in threads:
            thread.join(10)
    after = [(t - times["seen"], name, down) for t, name, down in sent if t >= times["seen"]]
    assert sorted((name, down) for _, name, down in after) == [(left, False), (right, False)], after  # (held: let go)
    assert all(t <= RELEASE_S for t, _, _ in after), after
    assert any(down for t, _, down in sent if times["cleared"] < t < times["seen"])  # (it played on past the clear)
    assert result["problems"] == [LIE_DETECTOR_ERROR] and result["error"] == LIE_DETECTOR_ERROR
    assert not flag._halts  # (its halt dropped at its end)
    # The halts themselves
    late, stale, filed, dropped = (threading.Event() for _ in range(4))
    flag.add_halt(stale, flag.at - 1.0)  # (a cycle over: set at once)
    flag.add_halt(filed, None)
    flag.add_halt(dropped, flag.at)
    flag.drop_halt(dropped)
    assert stale.is_set() and not filed.is_set()
    flag.clear()
    flag.set()  # (another cycle: not one let through by the file)
    assert not filed.is_set()
    flag.close("the quiz is on screen: nothing goes")
    flag.add_halt(late, flag.at)  # (after the closing: set at once)
    assert filed.is_set() and late.is_set() and not dropped.is_set()
    # A plan sent with the alarm down: its releaser's wake, set at the next sighting whatever its cycle, at once with
    # the alarm up (player.SIGHTING)
    early, up = threading.Event(), threading.Event()
    flag.clear()
    flag.add_halt(early, player_mod.SIGHTING)
    flag.close("the quiz is on screen: nothing goes")  # (no sighting: that closing is a plan's let through alone)
    assert not early.is_set()
    flag.set()
    flag.add_halt(up, player_mod.SIGHTING)
    assert early.is_set() and up.is_set()


def test_a_plan_let_through_whose_cycle_clears_as_it_starts_plays_on(monkeypatch, tmp_path):
    """A plan let through with the alarm up whose cycle is answered and cleared (Watchdog._resume) between `run`'s
    let-through check and its threads' start (here as the game's window is looked up) plays on, as one whose halt was
    added before the clear: a clear is no other cycle's sighting (Alarm.add_halt), its halt set at the next one's. Its
    halt had been set as it was added (the cycle it was let through under no longer the alarm's), and the plan stopped
    before its first key, "her window closed", no test shown (the review of S1S-player)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    flag = _windowed(8.0)
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, flag, keys=keys)
    right = keys.right.name

    def find_game(title):  # (the cycle over, answered, as the plan starts)
        flag.clear()
        return 1
    monkeypatch.setattr(player_mod.window, "find_game", find_game)
    result = p.run({"id": "flow", "kind": RETREAT, "capture": {"lead_ms": 0},
                    "events": [[0, right, "down"], [100, right, "up"]]})
    assert sent == [(right, True), (right, False)], result
    assert result["problems"] == [] and "error" not in result and not flag._halts
    # The halt itself: added for a cycle cleared since, none seen after it, it's set at the next one's sighting alone
    halt = threading.Event()
    flag.set()
    cycle = flag.at
    flag.clear()
    flag.add_halt(halt, cycle)
    assert not halt.is_set()
    flag.set()
    assert halt.is_set()


def _down_at(sent, at: float) -> dict:
    """The keys down at `at` (time.monotonic) by `sent` ((t, name, down), in order), each with how long after `at` it
    went up (None: never)."""
    down = set()
    for t, name, is_down in sent:
        if t < at:
            (down.add if is_down else down.discard)(name)
    ups = {}
    for t, name, is_down in sent:
        if t >= at and not is_down and name in down:
            ups.setdefault(name, t - at)
    return {name: ups.get(name) for name in down}


STALL_TRIES = 3  # a scenario's timing run at most this many times while the test's process stands still over its hold


class _Stalls:
    """Whether the test's own process stood still over a span (a garbage collection over the worker's heap of the tests
    before, the PC busy elsewhere: every thread of it held up, its keys' times with them): a thread of its own notes
    the time about every millisecond while the block runs, and `longest(t0, t1)` is the longest gap between its notes
    over t0-t1 (time.monotonic). A key let go late while the notes go on (the releaser held up by its key thread: a
    lock, a wait, a busy loop, which take turns with it on the interpreter's lock) is the player's, and fails."""

    def __init__(self):
        self.beats: list[float] = []
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="stalls", daemon=True)

    def _beat(self) -> None:
        while not self._done.is_set():
            self.beats.append(time.monotonic())
            time.sleep(0.001)

    def __enter__(self) -> "_Stalls":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._done.set()
        self._thread.join(5)

    def longest(self, t0: float, t1: float) -> float:
        span = ([b for b in self.beats if b <= t0][-1:] + [b for b in self.beats if t0 < b < t1]
                + [b for b in self.beats if b >= t1][:1])
        return max((b - a for a, b in zip(span, span[1:])), default=t1 - t0)


# What every plan's releaser lets go at (Player.run's `release`), whatever the key thread is doing: a plan sent with the
# alarm down, at the five stops; her retreat let through with it up, at the three that aren't the Lie Detector's (it
# stops at the test, her window's end and another cycle's sighting: the tests above)
_STOPS = ["a test seen first", "a warning seen", "lab/STOP", "a cancel", "another window"]
_SENT_AS = ([("with the alarm down", stop) for stop in _STOPS]
            + [("her retreat let through", stop) for stop in _STOPS[2:]])


@pytest.mark.parametrize("sent_as,stop", _SENT_AS)
@pytest.mark.parametrize("how", ["the splice's read", "switch's line, her arrow kept", "switch's line, turning round"])
def test_every_plan_lets_go_of_every_key_at_once_at_any_stop_whatever_its_key_thread_is_doing(monkeypatch, tmp_path,
                                                                                            how, sent_as, stop):
    """Decision 1 (every input stops as the Lie Detector is seen, and when the test shows) and the hard stop
    (`stop-player`, `ctl stop --now`: lab/STOP), a cancel (`gamelab stop`, the guard, the navigator's cut:
    client.cut_running, client.cancel) and the game out of the foreground let go of every key a plan holds at once,
    whatever its key thread is doing then: a splice's read held up by another program (0.5 s, the player's
    READ_RETRY_S), or switch's answer and its line (0.6 s: a busy disk), the arrow the splice keeps held, or a new one
    it pressed as it took over (before the answer and its line, so a replan isn't late by them). Every plan has a
    releaser of its own (Player.run's `release`): a plan sent with the alarm down (the hunt's, the navigator's) is let
    go of at the sighting within RELEASE_S (its releaser woken by the alarm: player.SIGHTING), at the others within
    POLL_S (looked at every wait step), and so is her retreat let through with the alarm up. Only the latter had one,
    woken by her window's end and the test alone: the plan sent with the alarm down held her arrow 0.37 s after a test
    seen first, and every plan 0.38-0.65 s after the stop or a cancel, a new arrow switch pressed among them (the review
    of S1S-player). Nothing goes down after, and the plan stops as its key thread then finds it, its releaser's mark
    among the rest. Its timing is run again (STALL_TRIES at most) only where the test's own process stood still over the
    hold it measured (_Stalls): the review of S1S-care saw a hold of 2.33 s once in a loaded full run, the stop come
    2.3 s after the instant taken for it and the key let go at once after it (the releaser was found never to wait on the
    key thread: its lock held across SendInput alone)."""
    from gamelab.control.alarm import RETREAT
    from gamelab.control.timeline import SIM_KEYS_PET as keys
    retreat = sent_as == "her retreat let through"
    right, left = keys.right.name, keys.left.name
    kind = {"kind": RETREAT} if retreat else {}
    name = "flow" if retreat else "walk"
    holds = left if how.endswith("turning round") else right
    alarm = stop in ("a test seen first", "a warning seen")
    bound = RELEASE_S if alarm else POLL_S
    real_read = player_mod._read_plan

    def run(folder):
        """The scenario, in `folder`: (the alarm, the plan's result, the keys sent, when the stop came)."""
        flag = _windowed(8.0) if retreat else Alarm()
        p, _, inbox, outbox = _player(monkeypatch, folder, flag, keys=keys)
        sent, front = [], {"title": "Game"}
        monkeypatch.setattr(player_mod.win32, "send_key",
                            lambda key, down: sent.append((time.monotonic(), key.name, down)))
        monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: front["title"])
        if how == "the splice's read":
            monkeypatch.setattr(player_mod, "_read_plan", lambda path: time.sleep(0.5) or real_read(path))
        else:
            p.log = lambda line: time.sleep(0.6) if line.startswith(f"spliced {name} ->") else None
        splice = dict(kind, id=f"{name}2", capture={"lead_ms": 0}, held=[holds], events=[[300, holds, "up"]],
                      at_ms=2500 if how == "the splice's read" else 200)  # (switch's: it takes over 0.2 s in)
        (inbox / f"{name}.running").write_text("")
        player_mod.STOP.unlink(missing_ok=True)  # (a run before's lab/STOP)
        times = {}

        def happen():
            times["at"] = time.monotonic()
            if stop == "a test seen first":  # (Watchdog.tick: the alarm, its window opened with none, closed on that
                flag.set()                   # frame)
                flag.open("mini-game", 0.0)
                flag.close("the mini-game is on screen: nothing goes")
            elif stop == "a warning seen":  # (the notice: her window opened, 9 s)
                flag.set()
                flag.open("mini-game notice", 9.0)
            elif stop == "lab/STOP":
                player_mod.STOP.touch()
            elif stop == "a cancel":
                client.cut_running()
            else:
                front["title"] = "Notepad"
        threads = [_splice_later(inbox, name, 0.1, splice),
                   _after(0.25 if how == "the splice's read" else 0.35, happen)]
        try:
            result = p.run(dict(kind, id=name, capture={"lead_ms": 0},
                                events=[[0, right, "down"], [3000, right, "up"]]))
        finally:
            for thread in threads:
                thread.join(10)
        return flag, result, sent, times["at"]

    for attempt in range(STALL_TRIES):
        with _Stalls() as stalls:
            flag, result, sent, at = run(tmp_path / f"run{attempt}")
        up = _down_at(sent, at).get(holds)
        if up is None or up <= bound or stalls.longest(at, at + up) <= bound:  # (judged below: not the process's)
            break
    assert not [s for s in sent if s[2] and s[0] >= at], (sent, at)  # (nothing down at or after it)
    held = _down_at(sent, at)
    assert set(held) == {holds} and held[holds] is not None, held  # (the arrow down then: let go ...)
    assert 0 <= held[holds] <= bound, held  # (... at once)
    turned = [(right, True), (right, False), (left, True), (left, False)]
    assert [(n, d) for _, n, d in sent] == (turned if how.endswith("turning round") else turned[:2])
    why = {"lab/STOP": player_mod.STOPPED, "a cancel": "cancelled", "another window": player_mod.BEHIND}
    assert result["problems"] == [why.get(stop, LIE_DETECTOR_ERROR)]
    assert result.get("error") == (LIE_DETECTOR_ERROR if alarm else None)
    assert ("id" in result) == (how != "the splice's read")  # (taken over before it; or never reached, or refused)
    assert not flag._halts and flag.is_set() == (retreat or alarm)  # (its halt or wake dropped; the alarm never set)


def test_the_releaser_of_a_plan_sent_with_the_alarm_down_wakes_at_the_sighting_and_at_the_plans_end(monkeypatch,
                                                                                                    tmp_path):
    """The releaser of a plan sent with the alarm down is woken by the alarm's sighting itself (its wake, set by the
    alarm: Alarm.add_halt's SIGHTING), not at its next look: with its looks a second apart, her arrow is let go within
    RELEASE_S of the sighting while the key thread is in switch's slow line. The plan's end wakes it at once too (its
    wake is its own Event, never the alarm): a plan played to its end isn't held up by its releaser's look."""
    monkeypatch.setattr(player_mod, "WAIT_STEP_S", 1.0)  # (its looks: lab/STOP, the cancel files, the game in front)
    flag = Alarm()
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, flag)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((time.monotonic(), key.name, down)))
    started = time.monotonic()
    result = p.run({"id": "tap", "capture": {"lead_ms": 0}, "events": [[0, "z", "down"], [40, "z", "up"]]})
    assert time.monotonic() - started < 0.4 and result["problems"] == [] and not flag.is_set()
    assert not flag._halts  # (its wake dropped at its end)
    p.log = lambda line: time.sleep(0.6) if line.startswith("spliced walk ->") else None
    (inbox / "walk.running").write_text("")
    (inbox / "walk.splice").write_text(json.dumps({"id": "walk2", "capture": {"lead_ms": 0}, "held": ["left"],
                                                   "events": [[300, "left", "up"]], "at_ms": 200}), encoding="utf-8")
    sent.clear()
    seen = []

    def sighted():  # (the notice: her window opened, 9 s)
        seen.append(time.monotonic())
        flag.set()
        flag.open("mini-game notice", 9.0)
    thread = _after(0.35, sighted)
    try:
        result = p.run({"id": "walk", "capture": {"lead_ms": 0},
                        "events": [[0, "right", "down"], [3000, "right", "up"]]})
    finally:
        thread.join(10)
    assert [(name, down) for _, name, down in sent] == [("right", True), ("right", False), ("left", True),
                                                        ("left", False)]
    assert sent[2][0] < seen[0] <= sent[3][0] <= seen[0] + RELEASE_S  # (her left, pressed as it took over: let go)
    assert result["id"] == "walk2" and result["error"] == LIE_DETECTOR_ERROR


def test_a_plan_stops_at_its_key_threads_next_look_once_its_releaser_has_let_go(monkeypatch, tmp_path):
    """The releaser's mark stops the plan at its key thread's next look (`stopping`), with why it let go: here another
    window brought forward that the releaser sees first, with her arrow held (the key thread's looks find nothing held
    then). The plan had waited on to its next key, 1.5 s on, to stop there."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    keys, front = [], {"title": "Game"}
    monkeypatch.setattr(player_mod.win32, "foreground_title",  # (the releaser's look alone sees the other window)
                        lambda: front["title"] if sys._getframe(1).f_code.co_name == "stop_seen" else "Game")

    def press(key, down):  # (another window brought forward as her arrow goes down)
        keys.append((key.name, down, time.perf_counter()))
        if (key.name, down) == ("right", True):
            front["title"] = "Notepad"
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    started = time.perf_counter()
    result = p.run({"id": "walk", "events": [[0, "right", "down"], [1500, "right", "up"]], "capture": {"lead_ms": 0}})
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]
    assert keys[1][2] - keys[0][2] < POLL_S and time.perf_counter() - started < 0.5
    assert result["problems"] == [player_mod.BEHIND]


def test_a_key_the_releaser_cant_let_go_of_is_said_after_why_the_plan_stopped(monkeypatch, tmp_path):
    """The releaser lets go of every key as the plan stops, here at the stop (lab/STOP) while its key thread reads a
    splice held up by another program: a key whose release SendInput refuses is logged and said among the plan's
    problems at its end, after why it stopped (as the key thread says it once it finds the stop), the order the key
    thread's own letting go has; the rest are let go all the same."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    said, keys = [], []
    p.log = said.append

    def press(key, down):  # (alt's release refused)
        keys.append((key.name, down, time.monotonic()))
        if (key.name, down) == ("alt", False):
            raise OSError(5, "Access is denied")
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    real_read = player_mod._read_plan
    stopped = []

    def read(path):  # (`stop-player` as the player reads the splice, held up 0.3 s)
        stopped.append(time.monotonic())
        player_mod.STOP.touch()
        time.sleep(0.3)
        return real_read(path)
    monkeypatch.setattr(player_mod, "_read_plan", read)
    (inbox / "two.running").write_text("")
    later = {"id": "later", "at_ms": 600, "held": [], "events": [[0, "f", "down"], [40, "f", "up"]],
             "capture": {"lead_ms": 0}}
    timer = _splice_later(inbox, "two", 0.05, later)
    try:
        result = p.run({"id": "two", "capture": {"lead_ms": 0},
                        "events": [[0, "alt", "down"], [0, "right", "down"], [900, "right", "up"], [900, "alt", "up"]]})
    finally:
        timer.join(10)
    assert [(name, down) for name, down, _ in keys] == [("alt", True), ("right", True), ("alt", False),
                                                        ("right", False)]
    assert keys[3][2] - stopped[0] <= POLL_S  # (let go by the releaser, mid-read)
    refused = f"couldn't let go of alt (OSError: {OSError(5, 'Access is denied')})"
    assert result["problems"] == [player_mod.STOPPED, refused]
    assert any(line.startswith("couldn't let go of alt (two): OSError") for line in said)
    assert player_mod.STOPPED in json.loads((outbox / "later.json").read_text())["error"]  # (refused, after the stop)


@pytest.mark.parametrize("when", ["after the drop", "as it's read"])
def test_a_claimed_splice_dropped_unanswered_ends_the_chain_and_the_navigators_cut_is_never_lost(monkeypatch,
                                                                                                 tmp_path, when):
    """A splice the player claims and can't read (Windows refusing its file for the player's READ_RETRY_S: another
    program has it open, as a plan's file was on 2026-10-29) is dropped unanswered and said, and the plan it was for
    stops there, its arrow let go at once (player.SPLICE_DROPPED), so the chain ends where the client sees it
    (client.taken: False). The navigator's cut of the splice (`if not client.cancel(pid): client.wait(pid)`) is never
    lost: after the drop, the splice is withdrawn (True: no result to wait for); as the player reads it, its cancel file
    and the plan it was for's are made and the claim followed to its drop (True, the splice's cancel file taken away,
    the plan's with it). The plan it was for had played on to its end, its keys 0.6-1.2 s after the cut, the cut said
    withdrawn or waited 120 s for a result that never came (the review of C18S's fix)."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    keys, said, got = [], [], {}
    monkeypatch.setattr(player_mod.win32, "send_key",
                        lambda key, down: keys.append((key.name, down, time.perf_counter())))
    p.log = said.append
    real_read_text = type(inbox).read_text

    def read_text(path, *args, **kwargs):  # (another program holds the claimed splice's file)
        if path.name.endswith(".spliced"):
            raise PermissionError(13, "The process cannot access the file", str(path))
        return real_read_text(path, *args, **kwargs)
    monkeypatch.setattr(type(inbox), "read_text", read_text)
    (inbox / "P.running").write_text("")
    walk = {"id": "P", "capture": {"lead_ms": 0},
            "events": [[0, "right", "down"], [1200, "f", "down"], [1240, "f", "up"], [1800, "right", "up"]]}

    def navigator():  # (its replan handed over 0.05 s in, and its cut)
        time.sleep(0.05)
        sid = got["sid"] = client.splice("P", [[0, "f", "down"], [40, "f", "up"]], 900, ["right"], name="flow")
        deadline = time.monotonic() + 5
        while not (inbox / "P.spliced").exists() and time.monotonic() < deadline:  # (claimed)
            time.sleep(0.001)
        while when == "after the drop" and (inbox / "P.spliced").exists() and time.monotonic() < deadline:
            time.sleep(0.001)
        got["at"] = time.perf_counter()
        got["cancel"] = client.cancel(sid)
    thread = threading.Thread(target=navigator, daemon=True)
    thread.start()
    try:
        result = p.run(walk)
    finally:
        thread.join(10)
    player_mod._answer(inbox / "P.running", result)  # (as serve answers it)
    assert got["cancel"] is True  # (withdrawn: nothing to wait for)
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]  # (f never)
    assert keys[1][2] - got["at"] < player_mod.READ_RETRY_S + 0.15  # (let go at the drop, not at the walk's end)
    assert result["problems"] == [player_mod.SPLICE_DROPPED] and "id" not in result
    assert any(line.startswith("couldn't read the splice into P (PermissionError") for line in said)
    assert client.taken(got["sid"]) is False and not list(inbox.glob("*.cancel")) and not list(outbox.iterdir())


# --- the player stops as asked inside a plan too (the safety re-review of C17, 2026-11-17) ------------------------------

def test_stop_player_stops_the_plan_playing_and_no_splice_is_taken_after_it(monkeypatch, tmp_path):
    """`python -m gamelab stop-player` (lab/STOP) is read inside a plan too, between its keys and its splices, not only
    between plans (control.player._serve): the plan playing stops within a wait step, every key it holds let go
    (player.STOPPED among its problems), and a splice the player claims after it is refused (answered with STOPPED
    under its own id), nothing more pressed, so client.taken says False and the chain ends with the plan that was
    playing. Each splice taking over had kept the plan's play going: two handed over 0.05 and 0.45 s after the stop
    played their keys 0.5-1 s after it."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    stop = player_mod.STOP
    assert stop == tmp_path / "STOP"  # (the test's own: tests/conftest.py)

    def press(key, down):  # (stop-player once her arrow is down)
        sent.append((key.name, down, time.perf_counter()))
        stop.touch()
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    walk = {"id": "walk", "events": [[0, "right", "down"], [1500, "right", "up"]], "capture": {"lead_ms": 0}}
    result = p.run(walk)
    assert [(name, down) for name, down, _ in sent] == [("right", True), ("right", False)]
    assert sent[1][2] - sent[0][2] < 0.5  # (let go within a step or so, not at the walk's end, 1.5 s on)
    assert result["problems"] == [player_mod.STOPPED]
    # The stop come as the player claims a splice (its file read, before the plan's first key): refused, nothing pressed
    stop.unlink()
    sent.clear()
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down)))
    (inbox / "old.running").write_text("")
    sid = client.splice("old", [[0, "f", "down"], [40, "f", "up"]], 0, [], name="flow")
    real_read = player_mod._read_plan
    monkeypatch.setattr(player_mod, "_read_plan", lambda path: stop.touch() or real_read(path))
    old = {"id": "old", "events": [[0, "right", "down"], [900, "right", "up"]], "capture": {"lead_ms": 0}}
    result = p.run(old)
    player_mod._answer(inbox / "old.running", result)  # (as serve answers it)
    assert sent == [] and result["problems"] == [player_mod.STOPPED] and "id" not in result
    with pytest.raises(client.PlayerError, match=re.escape(player_mod.STOPPED)):
        client.wait(sid, timeout=5)
    assert client.taken(sid) is False


def test_a_cancel_come_as_a_splice_takes_over_is_acted_on_never_deleted_unread(monkeypatch, tmp_path):
    """A cancel that comes as a splice takes over (client.cut_running: `gamelab stop`, the guard; client.cancel) is
    acted on, never deleted unread: made as the player claims a splice already due (the splice's own .running not
    written yet, so the plan playing's cancel file alone is made), it stops the plan playing before anything of the
    splice is pressed, the splice answered as never reached; made as the plan left is answered SPLICED (the keys the
    splice holds down by then: they go down before the answer), it cuts the plan taking over there, its keys let go at
    once, before switch's line however slow, and none of its own pressed. switch() deleted the plan left's cancel file,
    and the splice played whole."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [900, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 0, "held": ["left"], "capture": {"lead_ms": 0},
           "events": [[0, "f", "down"], [60, "f", "up"], [100, "left", "up"]]}
    (inbox / "old.running").write_text("")
    real_read = player_mod._read_plan
    monkeypatch.setattr(player_mod, "_read_plan", lambda path: client.cut_running() or real_read(path))

    def press(key, down):  # (the splice handed over once her arrow is down)
        sent.append((key.name, down))
        if (key.name, down) == ("right", True):
            (inbox / "old.splice.tmp").write_text(json.dumps(new), encoding="utf-8")
            (inbox / "old.splice.tmp").replace(inbox / "old.splice")
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(old)
    assert sent == [("right", True), ("right", False)] and result["problems"] == ["cancelled"] and "id" not in result
    assert json.loads((outbox / "new.json").read_text())["problems"] == ["cancelled"]  # (never reached)
    # The plan left cancelled as it's answered SPLICED (its .running still there): the plan taking over is cut
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path / "two")
    monkeypatch.setattr(player_mod, "_read_plan", real_read)
    new = dict(new, at_ms=300, held=["right", "left"])
    (inbox / "old.running").write_text("")
    (inbox / "old.splice").write_text(json.dumps(new), encoding="utf-8")  # (there as it starts)
    real_answer, said = player_mod._answer, []

    def answer(path, result):
        if path.name == "old.running" and client.SPLICED in result.get("problems", ()):
            said.append(client.cancel("old"))
        return real_answer(path, result)
    monkeypatch.setattr(player_mod, "_answer", answer)
    result = p.run(old)
    assert said == [False]  # (left down as it took over, before the answer: let go at the cut, and f never down)
    assert sent == [("right", True), ("left", True), ("left", False), ("right", False)]
    assert result["id"] == "new" and result["sent"] == [] and result["problems"] == ["cancelled"]
    assert json.loads((outbox / "old.json").read_text())["problems"] == [client.SPLICED]
    assert not (inbox / "old.cancel").exists()
    # ... its cancel file made as the answer is written (client.cancel saw the .running just before), and switch's line
    # slow (a busy disk: 0.6 s): every key is let go as switch takes the file, not after the line. The releaser looks
    # at the cancel files of the plan playing and of the splice taken, and can't see one switch has taken: both arrows
    # had stayed down the whole line (the review of S1S-player: let go 0.602 s after the cancel)
    p, _, inbox, outbox = _player(monkeypatch, tmp_path / "three")
    timed = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: timed.append((time.monotonic(), key.name,
                                                                                      down)))
    p.log = lambda line: time.sleep(0.6) if line.startswith("spliced old ->") else None
    (inbox / "old.running").write_text("")
    (inbox / "old.splice").write_text(json.dumps(new), encoding="utf-8")  # (there as it starts)
    cancelled = []

    def answered_then_cancelled(path, result):
        real_answer(path, result)
        if path.name == "old.running" and client.SPLICED in result.get("problems", ()):
            (inbox / "old.cancel").touch()
            cancelled.append(time.monotonic())
    monkeypatch.setattr(player_mod, "_answer", answered_then_cancelled)
    result = p.run(old)
    assert [(name, down) for _, name, down in timed] == [("right", True), ("left", True), ("left", False),
                                                         ("right", False)]
    assert all(0 <= t - cancelled[0] <= POLL_S for t, _, down in timed[2:]), (timed, cancelled)
    assert result["id"] == "new" and result["sent"] == [] and result["problems"] == ["cancelled"]
    assert not (inbox / "old.cancel").exists()


@pytest.mark.parametrize("when", ["read", "checked", "refused"])
def test_cancelling_a_splice_the_player_has_claimed_cuts_it(monkeypatch, tmp_path, when):
    """client.cancel of a splice the player has claimed but not taken yet (being read, or checked once read: no .splice
    left to withdraw, no .running of its own yet, its claim there till then) makes its cancel file all the same, and
    the plan it was for's, and follows the claim to what comes of it: taken here, so its False (wait for its result)
    is true: the player reads the cancel as the splice taken's (or the plan playing's), the plan playing stops before
    anything of the splice is pressed, and the splice is answered 'cancelled'. It had made none: the navigator's cut
    waited while the replanned chain played whole, the plan it took over from not cut either. Refused (a key not
    allowed), its answer is the refusal (False: the navigator's wait raises it), and the plan it was for is cut all the
    same, by its own cancel file: it had played on to its end. (The navigator's cut comes from its own thread, while
    the player has the claim.)"""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [900, "right", "up"]], "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    key = "ctrl" if when == "refused" else "f"  # (ctrl: not one of the player's keys)
    sid = client.splice("old", [[0, key, "down"], [60, key, "up"]], 300, [], name="flow")
    real_read, real_check, said, cutters = player_mod._read_plan, p._splice_refusal, [], []

    def cut_now():  # (the navigator's cut as the player has the claim: client.cancel of its current plan, the splice)
        cutters.append(threading.Thread(target=lambda: said.append(client.cancel(sid)), daemon=True))
        cutters[0].start()
        deadline = time.monotonic() + 5
        while not (inbox / "old.cancel").exists() and time.monotonic() < deadline:  # (the claim seen: both made)
            time.sleep(0.002)

    def read(path):  # (... as the player reads it)
        cut_now()
        return real_read(path)

    def check(new, *args, **kwargs):  # (... or as it checks it, read)
        cut_now()
        return real_check(new, *args, **kwargs)
    if when == "read":
        monkeypatch.setattr(player_mod, "_read_plan", read)
    else:
        monkeypatch.setattr(p, "_splice_refusal", check)
    try:
        result = p.run(old)
    finally:
        for cutter in cutters:
            cutter.join(10)
    player_mod._answer(inbox / "old.running", result)  # (as serve answers it)
    assert said == [False] and sent == [] and result["problems"] == ["cancelled"] and "id" not in result
    if when == "refused":
        with pytest.raises(client.PlayerError, match="'ctrl' is not allowed"):
            client.wait(sid, timeout=5)
    else:
        assert client.wait(sid, timeout=5)["problems"] == ["cancelled"]
    assert client.taken(sid) is False and not list(inbox.glob("*.cancel"))


def test_a_key_held_is_let_go_once_the_game_leaves_the_foreground(monkeypatch, tmp_path):
    """A key a plan holds is let go within a wait step of another window coming to the front, the plan stopping with
    why, as press_keys stops before its next key: a walk's arrow had stayed down 1.4 s in the other window, until the
    walk's next key. A plan holding none waits on as before, its next key pressed if the game is in front again."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    keys, behind = [], {}  # (behind: from when to when another window is in front)
    monkeypatch.setattr(player_mod.win32, "foreground_title",
                        lambda: "Notepad" if behind and behind["at"] <= time.monotonic() < behind["until"] else "Game")

    def press(key, down):  # (another window brought forward as `when` goes, for `away` s)
        keys.append((key.name, down, time.monotonic()))
        if not behind and (key.name, down) == when:
            behind.update(at=time.monotonic(), until=time.monotonic() + away)
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    when, away = ("right", True), 60.0
    result = p.run({"id": "walk", "events": [[0, "right", "down"], [1500, "right", "up"]], "capture": {"lead_ms": 0}})
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]
    assert keys[1][2] - keys[0][2] < 0.5  # (within a step or so, not at the walk's next key, 1.5 s on)
    assert result["problems"] == ["game left the foreground; stopped pressing keys"]
    # Nothing held: another window in front for 0.15 s after a tap, the game again by the next tap: it plays on
    keys.clear()
    behind.clear()
    when, away = ("z", False), 0.15
    result = p.run({"id": "taps", "events": [[0, "z", "down"], [20, "z", "up"], [600, "z", "down"], [620, "z", "up"]],
                    "capture": {"lead_ms": 0}})
    assert [(name, down) for name, down, _ in keys] == [("z", True), ("z", False)] * 2 and result["problems"] == []


def test_a_splice_takes_over_within_a_plans_length_of_the_plan_playing(monkeypatch, tmp_path):
    """A splice's at_ms (when it takes over, on the plan playing's clock) is a number within 0-MAX_PLAN_MS, as a plan's
    event times are (player.validate): else it's refused, answered with why under its own id, and the plan playing
    plays on as it was. One far off had been taken and waited for, the plan playing's keys held all the while, and one
    not a number stopped the key thread."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    splice = {"id": "far", "held": ["right"], "events": [[0, "right", "up"]], "capture": {"lead_ms": 0}}
    for at_ms in (player_mod.MAX_PLAN_MS + 1, 10 ** 9, -5, "soon", None, float("nan")):
        assert "within 0-20000 ms" in p._splice_refusal(dict(splice, at_ms=at_ms), during=False), at_ms
    for at_ms in (0, 250, 250.5, player_mod.MAX_PLAN_MS):
        assert p._splice_refusal(dict(splice, at_ms=at_ms), during=False) is None, at_ms
    assert p._splice_refusal(dict(splice), during=False) is None  # (none said: at once)
    walk = {"id": "walk", "events": [[0, "right", "down"], [300, "right", "up"]], "capture": {"lead_ms": 0}}
    (inbox / "walk.running").write_text("")
    (inbox / "walk.splice").write_text(json.dumps(dict(splice, at_ms="soon")), encoding="utf-8")  # (there as it starts)
    result = p.run(walk)
    assert sent == [("right", True), ("right", False)] and "id" not in result and result["problems"] == []
    assert "within 0-20000 ms" in json.loads((outbox / "far.json").read_text())["error"]
    assert not (inbox / "far.running").exists()


# --- ... a plan that records, a hand-over, a key that won't let go, the pointer (the review of C18S, 2026-11-18) ------

@pytest.mark.parametrize("how", ["stop-player", "cancel"])
def test_the_stop_or_a_cancel_come_as_the_plan_left_is_answered_stops_the_splice_before_its_first_key(monkeypatch,
                                                                                                      tmp_path, how):
    """The stop (lab/STOP) or a cancel of the plan taking over (client.cancel) that comes as the plan it takes over from
    is answered SPLICED, after `wait`'s last look, stops it at its first step (`cut`): the keys it holds, down as it
    took over (before the answer and its line, so a replan's new arrow isn't late by them: the review of C18), are let
    go at once (with the answer or its line slow too, by the plan's releaser: test_every_plan_lets_go_of_every_key_...),
    and nothing of its own is pressed (its f). Without that look the splice's events went on; no test had looked (the
    review of C18S, 2026-11-18)."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down,
                                                                                    time.perf_counter())))
    old = {"id": "old", "events": [[0, "right", "down"], [900, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 300, "held": ["right", "left"], "capture": {"lead_ms": 0},
           "events": [[0, "f", "down"], [60, "f", "up"], [100, "left", "up"], [120, "right", "up"]]}
    (inbox / "old.running").write_text("")
    (inbox / "old.splice").write_text(json.dumps(new), encoding="utf-8")  # (there as it starts)
    real_answer, said, asked = player_mod._answer, [], []

    def answer(path, result):
        if path.name == "old.running" and client.SPLICED in result.get("problems", ()):
            asked.append(time.perf_counter())
            if how == "stop-player":
                player_mod.STOP.touch()
            else:
                said.append(client.cancel("new"))  # (its own .running there: its cancel file made)
        return real_answer(path, result)
    monkeypatch.setattr(player_mod, "_answer", answer)
    result = p.run(old)
    assert [(name, down) for name, down, _ in sent] == [("right", True), ("left", True), ("left", False),
                                                        ("right", False)]  # (the splice's f never down)
    assert sent[1][2] <= asked[0] <= sent[2][2] <= asked[0] + 0.1  # (its left down before the answer, let go at once)
    assert result["id"] == "new" and result["sent"] == []
    assert result["problems"] == ([player_mod.STOPPED] if how == "stop-player" else ["cancelled"])
    assert said == ([] if how == "stop-player" else [False])
    assert json.loads((outbox / "old.json").read_text())["problems"] == [client.SPLICED]


def _recording(events, duration_ms=1000) -> dict:
    """A plan that records (as `gamelab act` sends its every plan, act --record, record, the stat and key binding
    windows: client.submit's fps and duration_ms), 10 frames a second, no lead."""
    return {"id": "rec", "events": events,
            "capture": {"fps": 10, "duration_ms": duration_ms, "lead_ms": 0, "crop": [0, 0, 8, 8]}}


@pytest.mark.parametrize("held_on", [False, True], ids=["walk", "held past its last event"])
@pytest.mark.parametrize("stop", ["stop-player", "cancel", "another window"])
def test_a_plan_that_records_lets_go_of_its_keys_at_a_stop_not_at_its_recordings_end(monkeypatch, tmp_path, stop,
                                                                                      held_on):
    """A plan that records lets go of the keys it holds within a wait step of a stop (lab/STOP, a cancel, another
    window brought forward), as one that doesn't: its key thread lets go of them, and its recording goes on to its end.
    They had been let go only once the recording was over (Player.run's end), 1 s on here and up to 20 s: the stop's,
    a regression of C18S, whose key thread ends at it before the key's own up, and the others' older (the review of
    C18S, 2026-11-18). Keys it holds past its last event (`gamelab act right+ 1500`) stay down while it records, as
    ever, but not past a stop."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.mss, "MSS", _FakeMSS)
    front, keys = {"title": "Game"}, []
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: front["title"])
    stops = {"stop-player": player_mod.STOP.touch, "cancel": (inbox / "rec.cancel").touch,
             "another window": lambda: front.update(title="Notepad")}

    def press(key, down):  # (the stop as her arrow goes down)
        keys.append((key.name, down, time.perf_counter()))
        if (key.name, down) == ("right", True):
            stops[stop]()
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(_recording([[0, "right", "down"]] + ([] if held_on else [[1500, "right", "up"]])))
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]
    assert keys[1][2] - keys[0][2] < 0.5  # (within a step or so, not at the recording's end, 1 s on)
    why = {"stop-player": player_mod.STOPPED, "cancel": "cancelled",
           "another window": "game left the foreground; stopped pressing keys"}[stop]
    assert result["problems"] == [why] and result["frames"] == 10  # (its recording went on to its end)


def test_a_plan_that_records_holds_a_key_past_its_last_event_until_its_recording_ends(monkeypatch, tmp_path):
    """`gamelab act right+ 1500`: her arrow pressed and not let go by the plan stays down while it records, let go as
    its recording ends (Player.run's end), as ever."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.mss, "MSS", _FakeMSS)
    keys = []
    monkeypatch.setattr(player_mod.win32, "send_key",
                        lambda key, down: keys.append((key.name, down, time.perf_counter())))
    result = p.run(_recording([[0, "right", "down"]]))
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]
    assert keys[1][2] - keys[0][2] >= 0.85 and result["problems"] == [] and result["frames"] == 10


def test_a_plan_that_records_says_why_its_releaser_let_go_of_what_it_holds_past_its_last_event(monkeypatch, tmp_path):
    """A plan that records holding a key past its last event (`gamelab act right+ 1500`) has it let go at a stop by its
    releaser too (Player.run's `release`), here another window brought forward that the releaser sees before the key
    thread looks again (`hold_on`'s next step, its looks 0.2 s apart: a starved PC): the plan stops with why, its
    recording going on to its end, not as one played to its end with nothing said."""

    class SlowLooks(Alarm):  # (the key thread's waits on the alarm: its looks between)
        def wait(self, timeout=None):
            time.sleep(0.2)
            return self.is_set()
    p, _, inbox, outbox = _player(monkeypatch, tmp_path, SlowLooks())
    monkeypatch.setattr(player_mod.mss, "MSS", _FakeMSS)
    keys, front = [], {"title": "Game"}
    monkeypatch.setattr(player_mod.win32, "foreground_title",  # (the releaser's look alone sees the other window)
                        lambda: front["title"] if sys._getframe(1).f_code.co_name == "stop_seen" else "Game")

    def press(key, down):  # (another window brought forward as her arrow goes down)
        keys.append((key.name, down, time.perf_counter()))
        if (key.name, down) == ("right", True):
            front["title"] = "Notepad"
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(_recording([[0, "right", "down"]]))
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("right", False)]
    assert keys[1][2] - keys[0][2] < POLL_S  # (let go by the releaser, not at the recording's end, 1 s on)
    assert result["problems"] == [player_mod.BEHIND] and result["frames"] == 10


def test_cut_running_cuts_a_plan_taken_between_its_listings(monkeypatch, tmp_path):
    """`gamelab stop` (client.cut_running) lists the plans waiting before those playing: a plan the player takes between
    the two listings (its .json, then its .running) is cut all the same. Listed the other way round, it had been in
    neither, and played whole (the review of C18S, 2026-11-18)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    pid = client.send([[0, "right", "down"], [300, "right", "up"]], lead_ms=0, focus=False, name="flow")
    claimed = {}

    class Inbox(type(inbox)):
        def glob(self, pattern, *args, **kwargs):
            got = list(super().glob(pattern, *args, **kwargs))
            if not claimed:  # (the player takes it right after the first listing: _serve's rename to .running)
                claimed["plan"] = _claim(inbox, pid)
            return iter(got)
    monkeypatch.setattr(client, "INBOX", Inbox(inbox))
    client.cut_running()
    result = p.run(claimed["plan"])
    assert sent == [] and result["problems"] == ["cancelled"]


def test_cut_running_cuts_a_splice_that_took_over_as_it_cut(monkeypatch, tmp_path):
    """`gamelab stop` (client.cut_running) lists the inbox again once its cancel files are made, until it shows no plan
    not cut yet: a splice the player took over with between its listing and its cancel files (due at once, a late
    replan: the plan it took over from answered SPLICED, that one's cancel file made too late to be read) is cut too,
    before its first key. It had played whole (the review of C18S, 2026-11-18)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [900, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 0, "held": ["right"], "capture": {"lead_ms": 0},
           "events": [[300, "f", "down"], [360, "f", "up"], [600, "right", "up"]]}
    (inbox / "old.running").write_text("")
    switched, listed = threading.Event(), []

    class Inbox(type(inbox)):
        def glob(self, pattern, *args, **kwargs):
            got = list(super().glob(pattern, *args, **kwargs))
            listed.append((pattern, sorted(path.name for path in got)))
            if pattern == "*.running" and not switched.is_set():  # (its first look at the plans playing: the splice
                (inbox / "old.splice.tmp").write_text(json.dumps(new), encoding="utf-8")  # handed over now, and
                (inbox / "old.splice.tmp").replace(inbox / "old.splice")  # `stop`'s process descheduled till it's
                switched.wait(5)                                            # taken over)
            return iter(got)
    monkeypatch.setattr(client, "INBOX", Inbox(inbox))
    p.log = lambda line: switched.set() if line.startswith("spliced old -> new") else None
    cutter = []

    def press(key, down):  # (`gamelab stop` as her arrow goes down)
        sent.append((key.name, down))
        if (key.name, down) == ("right", True) and not cutter:
            cutter.append(threading.Thread(target=client.cut_running))
            cutter[0].start()
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(old)
    cutter[0].join(5)
    assert listed[:2] == [("*.json", []), ("*.running", ["old.running"])]
    assert sent == [("right", True), ("right", False)]  # (the splice's f never down)
    assert result["id"] == "new" and result["sent"] == [] and result["problems"] == ["cancelled"]
    assert json.loads((outbox / "old.json").read_text())["problems"] == [client.SPLICED]


def test_a_splice_whose_id_a_plan_here_has_is_dropped_and_the_plan_playing_stops_there(monkeypatch, tmp_path):
    """A splice whose id is the plan playing's, or a plan's with a file in the inbox or an answer in the outbox, is
    dropped unanswered (player.SPLICE_ID_TAKEN), logged: its answer or its own .running would have been that plan's.
    The client's ids had 16 random bits, so the navigator's chain and its splice, both "flow", came alike once in 65,536
    in the same second: taken, nothing could cut the chain; refused, the plan playing lost its .running and its answer
    was the refusal (the review of C18S, 2026-11-18). Its ids have 32 now, and a splice's comes out again if it's the
    id of the plan it takes over from. The plan playing stops there (player.SPLICE_DROPPED), every key let go, so the
    chain ends where the client sees it (its result not SPLICED: client.taken False): it had played on to its end, the
    replan dropped unknown to the navigator."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    said, cut = [], []

    def log(line):  # (the navigator's cut once the splice is dropped: the plan playing's cancel file)
        said.append(line)
        if player_mod.SPLICE_ID_TAKEN in line:
            cut.append(client.cancel(pid))
    p.log = log
    pid = "120000_flow_ab12cd34"
    (inbox / f"{pid}.running").write_text("")
    splice = {"id": pid, "at_ms": 0, "held": ["right"], "capture": {"lead_ms": 0},
              "events": [[100, "f", "down"], [160, "f", "up"], [300, "right", "up"]]}

    def press(key, down):  # (the splice handed over as her arrow goes down, due at once)
        sent.append((key.name, down))
        if (key.name, down) == ("right", True):
            (inbox / f"{pid}.splice").write_text(json.dumps(splice), encoding="utf-8")
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run({"id": pid, "events": [[0, "right", "down"], [600, "right", "up"]], "capture": {"lead_ms": 0}})
    assert said == [f"refused the splice {pid} into {pid}: {player_mod.SPLICE_ID_TAKEN}"] and cut == [False]
    assert sent == [("right", True), ("right", False)] and "id" not in result
    assert result["problems"] == [player_mod.SPLICE_DROPPED]
    assert (inbox / f"{pid}.running").exists() and not list(outbox.iterdir())  # (its own, for serve to answer)
    assert not list(inbox.glob("*.splice*")) and not list(inbox.glob("*.cancel"))
    # One whose id has an answer waiting in the outbox (a plan left earlier in the chain): dropped, the answer kept, and
    # the plan playing stopped before its first key
    p.log = said.append
    (outbox / "left.json").write_text('{"sent": [], "problems": ["spliced"]}', encoding="utf-8")
    (inbox / "walk.running").write_text("")
    (inbox / "walk.splice").write_text(json.dumps(dict(splice, id="left")), encoding="utf-8")  # (there as it starts)
    sent.clear()
    result = p.run({"id": "walk", "events": [[0, "z", "down"], [40, "z", "up"]], "capture": {"lead_ms": 0}})
    assert sent == [] and "id" not in result and result["problems"] == [player_mod.SPLICE_DROPPED]
    assert json.loads((outbox / "left.json").read_text())["problems"] == ["spliced"]
    assert said[-1] == f"refused the splice left into walk: {player_mod.SPLICE_ID_TAKEN}"
    # The client: 32 random bits, the whole tail kept within 64 characters, and never the running plan's id for a splice
    assert re.fullmatch(r"\d{6}_flow_[0-9a-f]{8}", client._plan_id("flow"))
    long = client._plan_id("x" * 80)
    assert len(long) == 64 and re.fullmatch(r"\d{6}_x{48}_[0-9a-f]{8}", long)
    ids = iter(["120000_flow_00000001", "120000_flow_00000001", "120000_flow_00000002"])
    monkeypatch.setattr(client, "_plan_id", lambda name: next(ids))
    running = client.send([[0, "right", "down"]], lead_ms=0, focus=False, name="flow")
    assert client.splice(running, [], 0, [], name="flow") == "120000_flow_00000002"


def test_cancelling_a_splice_never_taken_withdraws_it(monkeypatch, tmp_path):
    """client.cancel of a splice the player never took (the plan it was for over first, its splice file deleted then:
    Player.run) withdraws it (True: no result will come), with no cancel file, as `taken` withdraws one: a splice
    claimed is told from it by its claim (`{plan}.spliced`, kept until its own .running is written or it's answered).
    Its cancel file had been made all the same, never read, and its False had the navigator's cut wait 120 s for a
    result that never came (the review of C18S, 2026-11-18)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    pid = client.send([[0, "z", "down"]], lead_ms=0, focus=False, name="flow")  # (z held to its end: let go by run)
    plan, got = _claim(inbox, pid), {}

    def press(key, down):  # (the navigator's replan as run lets go of z, the plan over: too late to be taken)
        sent.append((key.name, down))
        if (key.name, down) == ("z", False):
            got["sid"] = client.splice(pid, [[0, "f", "down"], [40, "f", "up"]], 300, [], name="flow")
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(plan)
    sid = got["sid"]
    assert not (inbox / f"{pid}.splice").exists() and (inbox / f"{pid}.running").exists()  # (deleted; serve answers)
    assert client.cancel(sid) is True and sid not in client._SENT  # (withdrawn: no result, no record)
    assert not list(inbox.glob("*.cancel")) and sent == [("z", True), ("z", False)]
    player_mod._answer(inbox / f"{pid}.running", result)  # (as serve answers the plan)
    assert client.taken(sid) is False and client.cancel(sid) is True  # (the plan's result read there)


def test_a_key_the_player_cant_let_go_of_leaves_none_of_the_rest_down(monkeypatch, tmp_path):
    """Every key held is let go on its own: one whose release SendInput refuses (win32.send_key raises) is logged and
    said among the plan's problems, the rest let go all the same, and the rest of the plan's end done (the splice taken
    answered as one never reached), a file Windows won't delete now among it. One refused had left every later one
    down and the rest undone, the plan's run failing with it (the review of C18S, 2026-11-18)."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    said, keys = [], []
    p.log = said.append

    def press(key, down):  # (`stop-player` once both are down; alt's release refused)
        keys.append((key.name, down))
        if (key.name, down) == ("alt", False):
            raise OSError(5, "Access is denied")
        if (key.name, down) == ("right", True):
            player_mod.STOP.touch()
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    real_unlink = type(inbox).unlink

    def unlink(path, missing_ok=False):  # (the plan's cancel file held open by another program)
        if path.name == "two.cancel":
            raise PermissionError(13, "The process cannot access the file", str(path))
        return real_unlink(path, missing_ok=missing_ok)
    monkeypatch.setattr(type(inbox), "unlink", unlink)
    (inbox / "two.running").write_text("")
    later = {"id": "later", "at_ms": 600, "held": [], "events": [[0, "f", "down"], [40, "f", "up"]],
             "capture": {"lead_ms": 0}}
    (inbox / "two.splice").write_text(json.dumps(later), encoding="utf-8")  # (there as it starts: taken, for 600 ms on)
    result = p.run({"id": "two", "capture": {"lead_ms": 0},
                    "events": [[0, "alt", "down"], [0, "right", "down"], [900, "right", "up"], [900, "alt", "up"]]})
    assert keys == [("alt", True), ("right", True), ("alt", False), ("right", False)]
    refused = f"couldn't let go of alt (OSError: {OSError(5, 'Access is denied')})"
    assert result["problems"] == [player_mod.STOPPED, refused]
    assert any(line.startswith("couldn't let go of alt (two): OSError") for line in said)
    assert json.loads((outbox / "later.json").read_text())["problems"] == ["cancelled"]  # (never reached)
    assert not list(inbox.glob("*.splice")) and not (inbox / "later.running").exists()


def test_a_key_that_cant_be_sent_stops_the_plan_its_keys_let_go_and_said(monkeypatch, tmp_path):
    """A key SendInput refuses mid-plan (win32.send_key raises) stops the plan there, the keys it holds let go at once
    and why said among its problems, its recording going on: the key thread had died with it unsaid, its keys held till
    the recording's end (the review of C18S, 2026-11-18)."""
    p, _, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.mss, "MSS", _FakeMSS)
    keys = []

    def press(key, down):
        keys.append((key.name, down, time.perf_counter()))
        if (key.name, down) == ("f", True):
            raise OSError(5, "Access is denied")
    monkeypatch.setattr(player_mod.win32, "send_key", press)
    result = p.run(_recording([[0, "right", "down"], [100, "f", "down"], [140, "f", "up"], [900, "right", "up"]]))
    assert [(name, down) for name, down, _ in keys] == [("right", True), ("f", True), ("right", False)]
    assert keys[2][2] - keys[1][2] < 0.2  # (at once, not at the recording's end)
    assert result["problems"] == [f"key sending failed (OSError: {OSError(5, 'Access is denied')}); stopped pressing "
                                  "keys"] and result["frames"] == 10


@pytest.mark.parametrize("away", [False, True], ids=["in front throughout", "another window brought forward"])
def test_a_pointer_trail_goes_no_further_once_the_game_leaves_the_foreground(monkeypatch, tmp_path, away):
    """The game in front is looked at every step of the pointer's trail (window.move_cursor waits through the plan's
    `wait`), as it is every step a key is held: another window brought forward mid-trail, the pointer goes no further
    (no event more, no landing), and the plan stops with why. The trail had gone on over the other window to its end,
    its landing too (the review of C18S, 2026-11-18). The game in front throughout, it goes all the way."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(window, "move_cursor", _MOVE_CURSOR)
    front, moves = {"title": "Game"}, []

    class _User32:  # (the pointer at 100, 100; its landing kept)
        @staticmethod
        def GetCursorPos(ref):
            ref._obj.x, ref._obj.y = 100, 100
            return 1

        @staticmethod
        def SetCursorPos(x, y):
            moves.append(("land", front["title"]))
            return 1

    def move(x, y, tag=None):  # (another window comes forward after the trail's first event, if `away`)
        moves.append(("move", front["title"]))
        if away:
            front["title"] = "Notepad"
    monkeypatch.setattr(window, "user32", _User32)
    monkeypatch.setattr(window, "send_mouse_move", move)
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: front["title"])
    result = p.run({"id": "point", "events": [[0, "mouse", 800, 500]], "capture": {"lead_ms": 0}})
    if away:
        assert moves == [("move", "Game")]
        assert result["problems"] == ["game left the foreground; stopped pressing keys"] and result["sent"] == []
    else:
        assert len(moves) > 5 and moves[-1] == ("land", "Game") and {title for _, title in moves} == {"Game"}
        assert result["problems"] == [] and [e[1:] for e in result["sent"]] == [["mouse", 800, 500]]
    assert sent == []


# --- plan to first key: a `plan` record for each plan played (control.client.wait, from 2026-11-17) ---------------------

def test_a_played_plan_is_recorded_from_its_send_to_its_first_key(monkeypatch, tmp_path):
    """client.send writes when the plan was asked for into it (time.perf_counter), the served player hands that back
    with when it took the plan, started its clock and sent its first key (its result's `clock`), and client.wait records
    it as the result is read: one `plan` record, with the hand-off, the player's setup, the first key and that less the
    plan's own wait (its lead_ms and its first event's ms) in ms."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    seen, play = [], p.run
    monkeypatch.setattr(p, "run", lambda plan: seen.append(dict(plan)) or play(plan))
    with telemetry.captured() as records, _serving(monkeypatch, tmp_path, p):
        plan_id = client.send([[30, "z", "down"], [70, "z", "up"]], lead_ms=20, focus=False, name="throw")
        result = client.wait(plan_id, timeout=10)
    assert sent == [("z", True), ("z", False)] and plan_id not in client._SENT
    clock = result["clock"]
    assert seen[0]["asked"] == clock["asked"] and seen[0]["taken"] == clock["taken"]  # (serve's: its file claimed)
    assert clock["asked"] < clock["taken"] < clock["t0"] - 0.02 <= clock["first_key"] - 0.05
    [record] = _plans(records)
    assert {k: record[k] for k in ("id", "name", "kind", "n", "at_ms", "lead_ms", "spliced", "problems")} == {
        "id": plan_id, "name": "throw", "kind": None, "n": 2, "at_ms": 30, "lead_ms": 20, "spliced": False,
        "problems": []}
    assert 0 <= record["handoff_ms"] <= record["first_key_ms"] and record["setup_ms"] >= 0
    assert record["key_overhead_ms"] == pytest.approx(record["first_key_ms"] - 20 - 30, abs=1e-6)
    # (it's the hand-off and the setup, and the key's lateness: ms, never another clock's hours)
    assert record["handoff_ms"] + record["setup_ms"] - 0.01 <= record["key_overhead_ms"] < 2000


def test_a_splice_is_recorded_from_its_own_send_and_the_plan_it_took_over_from_as_cut(monkeypatch, tmp_path):
    """A splice (client.splice) is recorded as any plan from its own send, `spliced` in its record (its clock starts at
    its at_ms of the running plan's); the plan it took over from is recorded as its result is read (client.taken), its
    first key there and SPLICED among its problems."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records, _serving(monkeypatch, tmp_path, p):
        old = client.send([[0, "right", "down"], [3000, "right", "up"]], lead_ms=0, focus=False, name="flow")
        deadline = time.monotonic() + 10
        while not (inbox / f"{old}.running").exists() and time.monotonic() < deadline:  # (taken: playing)
            time.sleep(0.002)
        asking = time.perf_counter()
        new = client.splice(old, [[0, "right", "down"], [50, "right", "up"]], 100, ["right"], name="flow")
        result = client.wait(new, timeout=10)
        assert client.taken(new) is True
    assert sent == [("right", True), ("right", False)]
    by_id = {r["id"]: r for r in _plans(records)}
    assert set(by_id) == {old, new}
    cut, then = by_id[old], by_id[new]
    assert cut["spliced"] is False and cut["problems"] == [client.SPLICED] and cut["first_key_ms"] is not None
    assert then["spliced"] is True and then["problems"] == [] and then["n"] == 2 and then["lead_ms"] == 0
    clock = result["clock"]
    assert clock["asked"] >= asking - 1e-5  # its own send's, not the running plan's
    assert then["handoff_ms"] == pytest.approx((clock["taken"] - clock["asked"]) * 1000, abs=0.01)
    assert 0 <= then["handoff_ms"] <= then["first_key_ms"]


def test_a_splice_taken_but_cut_before_its_time_is_recorded_with_no_first_key(monkeypatch, tmp_path):
    """A splice the player has taken, cut short before it takes over (client.cancel: the plan it was for with it), is
    answered with nothing pressed and its times all the same: its record has its hand-off and no first key."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        old = client.send([[0, "right", "down"], [3000, "right", "up"]], lead_ms=0, focus=False, name="flow")
        plan = _claim(inbox, old)
        new = client.splice(old, [[0, "alt", "down"], [40, "alt", "up"]], 2000, ["right"], name="flow")
        refused = []

        def cut():  # once the player has taken it (to take over 2 s in)
            deadline = time.monotonic() + 10
            while not (inbox / f"{new}.running").exists() and time.monotonic() < deadline:
                time.sleep(0.002)
            refused.append(client.cancel(new))
        cutter = threading.Thread(target=cut)
        cutter.start()
        result = p.run(plan)
        cutter.join()
        player_mod._answer(inbox / f"{old}.running", result)
        assert client.wait(new, timeout=5)["problems"] == ["cancelled"]
        client.wait(old, timeout=5)
    assert refused == [False] and sent == [("right", True), ("right", False)]  # (taken: cut, not withdrawn)
    by_id = {r["id"]: r for r in _plans(records)}
    assert by_id[new]["spliced"] is True and by_id[new]["handoff_ms"] >= 0
    assert by_id[new]["first_key_ms"] is None and by_id[new]["key_overhead_ms"] is None
    assert by_id[old]["problems"] == ["cancelled"] and by_id[old]["first_key_ms"] is not None


def test_a_plan_cut_short_before_its_first_key_is_recorded_with_no_first_key(monkeypatch, tmp_path):
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], lead_ms=0, focus=False, name="throw")
        client.cut_running()  # (`gamelab stop`: its cancel file, read before its first key)
        player_mod._answer(inbox / f"{plan_id}.running", p.run(_claim(inbox, plan_id)))
        client.wait(plan_id, timeout=5)
    [record] = _plans(records)
    assert sent == [] and record["problems"] == ["cancelled"] and record["handoff_ms"] >= 0
    assert record["first_key_ms"] is None and record["key_overhead_ms"] is None


def test_the_lie_detectors_plans_go_as_they_were_with_no_record(monkeypatch, tmp_path):
    """The Lie Detector's cursor and OK plans (alarm.LIE_CURSOR, LIE_OK) aren't stamped (their plans as before:
    tests/test_alarm.py, tests/test_violetta.py) and get no `plan` record, though the player hands its times back for
    every plan it plays."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.window, "move_cursor", lambda x, y, wait, played: True)
    with telemetry.captured() as records:
        cursor = client.send([[0, "mouse", 309, 182]], focus=False, lead_ms=0, name="lie_cursor", kind=LIE_CURSOR)
        plan = _claim(inbox, cursor)
        assert "asked" not in plan and cursor not in client._SENT
        player_mod._answer(inbox / f"{cursor}.running", p.run(plan))
        result = client.wait(cursor, timeout=5)
        assert [e[1:] for e in result["sent"]] == [["mouse", 309, 182]]
        assert result["clock"]["asked"] is None and result["clock"]["first_key"] is not None
        ok = client.send([[0, "mouse", 784, 430], [1000, "lbutton", "down"], [1080, "lbutton", "up"]], focus=False,
                         lead_ms=0, name="lie_ok", kind=LIE_OK)
        assert "asked" not in json.loads((inbox / f"{ok}.json").read_text(encoding="utf-8")) and ok not in client._SENT
        clock = {"asked": None, "taken": 1.0, "t0": 1.0, "first_key": 1.5}  # (played, its times handed back)
        (outbox / f"{ok}.json").write_text(json.dumps({"sent": [], "problems": [], "clock": clock}), encoding="utf-8")
        client.wait(ok, timeout=5)
    assert _plans(records) == [] and sent == []


def test_plans_withdrawn_or_never_answered_leave_nothing_behind(monkeypatch, tmp_path):
    """What a plan's record needs is dropped wherever no result will come: a plan withdrawn before the player took it
    (client.cancel), a splice withdrawn, replaced by another or never taken (client.taken), a wait with no result."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], name="throw")
        assert plan_id in client._SENT and client.cancel(plan_id) is True and plan_id not in client._SENT
        (inbox / "a.running").write_text("")
        withdrawn = client.splice("a", [[0, "right", "down"]], 0, [], name="flow")
        assert client.cancel(withdrawn) is True and withdrawn not in client._SENT
        (inbox / "b.running").write_text("")
        replaced = client.splice("b", [], 0, [], name="flow")
        never = client.splice("b", [], 0, [], name="flow")
        assert replaced not in client._SENT and never in client._SENT
        (outbox / "b.json").write_text(json.dumps({"sent": [], "problems": []}))  # (over first: never taken)
        assert client.taken(never) is False and never not in client._SENT
        unanswered = client.send([], name="x")
        with pytest.raises(client.PlayerError, match="no result"):
            client.wait(unanswered, timeout=0.05)
        assert unanswered not in client._SENT
    assert _plans(records) == []


def test_perf_counter_is_the_pcs_clock_not_a_processs_own():
    """A plan's record subtracts the client's time.perf_counter from the player's, another process's
    (control.client._record): it's the PC's clock (QueryPerformanceCounter's on Windows), with no origin of a
    process's own, so a child's reading falls between this process's readings before and after it."""
    before = time.perf_counter()
    out = subprocess.run([sys.executable, "-I", "-c", "import time; print(repr(time.perf_counter()))"],
                         capture_output=True, text=True, check=True, timeout=60)
    after = time.perf_counter()
    assert before <= float(out.stdout) <= after
