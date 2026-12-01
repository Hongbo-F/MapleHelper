"""A client of the wrong size (or the game drawing off it) set right as the user does it, with Alt+Enter twice: full
screen and back (control.window_size). A fake game window that switches when an Alt+Enter is played, on a fake clock,
and does nothing with one that comes too soon after a switch (2026-10-25 23:41); Senses handing its looks to the fix;
the commands' start; the perception service's frames through the switch. No key, window or capture of the real game."""

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gamelab import __main__ as cli
from gamelab import telemetry, window
from gamelab.control import client, player, window_size
from gamelab.control.window_size import ALT_ENTER, FULL_HOLD_S, SETTLE_S, SizeFix, refit
from gamelab.localization import senses as senses_module
from gamelab.perception.framecheck import BadLook, LookLost, Problem, size_problem
from gamelab.screen import NATIVE

from test_framecheck import FIXTURES, GOOD, Desktop, FakeTime, GameWindow, frame, tree_model, tree_picture

MONITOR = {"left": 0, "top": 0, "width": 3840, "height": 2160}
BACK = {"left": 2454, "top": 107, "width": 1366, "height": 768}  # where an Alt+Enter from full screen put it (23:41)
WRONG = size_problem((1350, 700), NATIVE)
DRAWN = Problem("drawn", "the game draws its picture (-18, -85) px off its client area")


def NO_LD() -> bool:  # noqa: N802 (the Lie Detector looked for, never there)
    return False


class Clock:
    """time.monotonic and time.sleep, a fake's (the hour's tries are counted on it: window_size.WindowFixer); time.time
    moves with it (`wall`: a change of the PC's clock steps it alone)."""

    def __init__(self):
        self.now, self.wall = 1000.0, time.time()

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.wall + self.now - 1000.0

    def sleep(self, s: float) -> None:
        self.now += s

    def strftime(self, fmt: str) -> str:
        return "00:00:00"


class Game:
    """The game's window as Windows tells it: its client area (full screen: the monitor's), whether it's in front. An
    Alt+Enter the player plays switches it `lag` s later, windowed to full screen and full screen to BACK (or to each
    of `then` in turn), unless it's `deaf`, or comes within `busy_for` s of the last switch landing (the game still
    setting itself up: at 23:41 one 3.5 s after the first wasn't taken). `after_plan` runs after each plan."""

    def __init__(self, clock: Clock, size=(1350, 700), full=False):
        self.clock = clock
        self.area = dict(MONITOR) if full else {"left": 100, "top": 50, "width": size[0], "height": size[1]}
        self.lag, self.deaf, self.busy_for, self.front, self.then = 1.2, False, 0.0, True, None
        self.plans: list[dict] = []
        self.landing: tuple[float, dict] | None = None
        self.landed = -1e18
        self.after_plan = None
        self.refuse: str | None = None  # the player's error for a plan
        self.taken = 0

    def install(self, monkeypatch) -> "Game":
        monkeypatch.setattr(window_size, "time", self.clock)
        monkeypatch.setattr(window, "find_game", lambda title: 1)
        monkeypatch.setattr(window, "minimized", lambda hwnd: False)
        monkeypatch.setattr(window, "client_rect", self.client_rect)
        monkeypatch.setattr(window, "full_screen", lambda hwnd, area: area == MONITOR)
        monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: self.front)
        monkeypatch.setattr(window, "come_to_front", lambda title, wait, through=None: self.front)  # (its wait after)
        monkeypatch.setattr(window, "foreground_title", lambda: "MapleStory" if self.front else "Claude")
        monkeypatch.setattr(window, "dpi_awareness", lambda: 2)
        monkeypatch.setattr(client, "submit", self.submit)
        return self

    def submit(self, events=(), **kw) -> dict:
        if self.refuse:
            raise client.PlayerError(self.refuse)
        self.client_rect(1)  # (a switch due lands first)
        self.plans.append({"t": self.clock.now, "events": [list(e) for e in events], **kw})
        if not self.deaf and self.landing is None and self.clock.now - self.landed >= self.busy_for:
            to = self.then.pop(0) if self.then else dict(BACK) if self.area == MONITOR else dict(MONITOR)
            self.landing = (self.clock.now + self.lag, to)
            self.taken += 1
        if self.after_plan:
            self.after_plan()
        return {"sent": [[e[0], *e[1:]] for e in events], "problems": []}

    def client_rect(self, hwnd) -> dict:
        if self.landing is not None and self.clock.now >= self.landing[0]:
            self.area, self.landed, self.landing = self.landing[1], self.landing[0], None
        return dict(self.area)


@pytest.fixture
def lab(tmp_path):
    """The alarm file and the hour's tries (window_size.FIXER) are the test's own (tests/conftest.py)."""
    return tmp_path


def spotter(seen=False):
    looks = []

    def spot():
        looks.append(1)
        return seen
    spot.looks = looks
    return spot


# --- the plan --------------------------------------------------------------------------------------------------------

def test_alt_enter_is_alt_held_round_a_tap_of_enter_and_the_player_takes_it():
    events = [list(e) for e in ALT_ENTER]
    assert events == [[0, "alt", "down"], [50, "enter", "down"], [90, "enter", "up"], [140, "alt", "up"]]
    assert cli.parse_steps(["alt+", "50", "enter", "50", "alt-"]) == (events, 140)  # as the explore steps say it
    player.validate({"events": events}, player.allowed_keys())


# --- one try ---------------------------------------------------------------------------------------------------------

def test_a_client_of_another_size_is_set_right_by_alt_enter_twice_the_second_held_for_full_screen(monkeypatch, lab):
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    said, spot = [], spotter()
    with telemetry.captured() as records:
        out = refit("MapleStory", log=said.append, spot=spot)
    assert out.ok and out.before == (1350, 700) and out.after == (1366, 768) and not out.full and out.pressed == 2
    assert [p["events"] for p in game.plans] == [[list(e) for e in ALT_ENTER]] * 2
    assert all(p["focus"] and p["name"] == "alt_enter" for p in game.plans)
    # The second not before FULL_HOLD_S after the first (full screen came at 1.2 s and stayed SETTLE_S: 2.7 s), and
    # the size read once it had settled too; the window's settle said, and when.
    assert game.plans[1]["t"] - game.plans[0]["t"] == pytest.approx(FULL_HOLD_S, abs=0.11)
    assert clock.now - game.plans[1]["t"] == pytest.approx(game.lag + SETTLE_S, abs=0.11)
    assert out.took == pytest.approx([1.2, 1.2], abs=0.11) and len(spot.looks) == 2
    assert out.settled == pytest.approx(clock.now, abs=0.11)
    assert said[0] == "  the client is 1350x700, not 1366x768: Alt+Enter twice"
    assert said[1].startswith("  the client is 1366x768 again (Alt+Enter 2 times; the window settled 1.2, 1.")
    assert [r["text"] for r in records if r["topic"] == "event" and r["kind"] == "window"] == [s[2:] for s in said]


def test_the_23_41_timing_a_second_alt_enter_too_soon_after_full_screen_isnt_taken(monkeypatch, lab):
    """2026-10-25 23:41: the first Alt+Enter put the game full screen; a second 3.5 s after it wasn't taken; one about
    8 s after it was. As built on work/window-recover, the second went once full screen had stood SETTLE_S (2.7 s in):
    not taken, and the try ended with the game left full screen. Now it waits FULL_HOLD_S, and one still not taken is
    pressed again (BACK_PRESSES at most)."""
    clock = Clock()
    game = Game(clock, size=(1366, 768)).install(monkeypatch)
    game.busy_for = 4.0  # (taken again 5.2 s after the first)
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.ok and out.pressed == 2 and game.taken == 2
    game2 = Game(Clock(), size=(1366, 768)).install(monkeypatch)
    game2.busy_for = 9.0  # still busy at 8 s: that one isn't taken, the next CHANGE_S on is
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert out.ok and out.pressed == 3 and game2.taken == 2
    assert game2.plans[2]["t"] - game2.plans[1]["t"] == pytest.approx(window_size.CHANGE_S, abs=0.11)
    game3 = Game(Clock(), size=(1366, 768)).install(monkeypatch)
    game3.busy_for = 1e9  # never takes another: left full screen, said
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert not out.ok and out.full and out.pressed == 1 + window_size.BACK_PRESSES
    assert said[-1].startswith("  the client is 3840x2160 (full screen), not 1366x768 (Alt+Enter 4 times")
    assert said[-1].endswith(": the window didn't change within 8 s of Alt+Enter")


def test_a_game_full_screen_already_gets_only_the_way_back(monkeypatch, lab):
    game = Game(Clock(), full=True).install(monkeypatch)
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert out.ok and out.pressed == 1 and len(game.plans) == 1
    assert said[0] == "  the client is 3840x2160, full screen: Alt+Enter to set it back"


def test_a_window_set_right_by_the_first_alt_enter_gets_no_second(monkeypatch, lab):
    game = Game(Clock()).install(monkeypatch)
    game.then = [dict(BACK)]
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.ok and out.pressed == 1 and len(game.plans) == 1


def test_an_alt_enter_that_changes_nothing_gets_no_second(monkeypatch, lab):
    """A second would put a game that ignored the first full screen, and leave it so."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    game.deaf = True
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert not out.ok and out.pressed == 1 and len(game.plans) == 1 and out.after == (1350, 700) and not out.back
    assert clock.now - game.plans[0]["t"] == pytest.approx(window_size.CHANGE_S, abs=0.11)
    assert said[-1] == ("  the client is 1350x700, not 1366x768 (Alt+Enter 1 time): the window didn't change within "
                        "8 s of Alt+Enter")


def test_a_first_alt_enter_that_leaves_it_windowed_at_another_size_gets_no_second(monkeypatch, lab):
    """A game full screen that wasn't told so, say: a second would put it full screen, and leave it so."""
    game = Game(Clock()).install(monkeypatch)
    game.then = [dict(BACK, width=1300, height=650), dict(MONITOR)]
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert not out.ok and out.pressed == 1 and len(game.plans) == 1 and out.after == (1300, 650) and not out.full
    assert said[-1].endswith(": the first Alt+Enter didn't put it full screen (a second would)") and not out.back


def test_a_window_back_at_another_size_is_said(monkeypatch, lab):
    """... and its way back taken (`back`: the game's own size after it, WindowFixer.found's)."""
    game = Game(Clock()).install(monkeypatch)
    game.then = [dict(MONITOR), dict(BACK, width=1350, height=700)]
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert not out.ok and out.pressed == 2 and out.after == (1350, 700) and out.back and not out.full
    assert said[-1].startswith("  the client is 1350x700, not 1366x768 (Alt+Enter 2 times; the window settled")


@pytest.fixture
def paged(monkeypatch):
    """The alarm's pages (control.alarm.page), kept instead of sounded."""
    from gamelab.control import alarm
    pages = []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append(title))
    return pages


def test_no_alt_enter_with_the_lie_detector_alarm_up_or_the_lie_detector_on_screen(monkeypatch, lab, paged):
    """The Lie Detector seen by the try's own look raises the alarm, as the player's watchdog does (which didn't see it
    at another size): every command refuses from there, a hunt retreats, and whoever is at the PC is paged."""
    import json
    game = Game(Clock()).install(monkeypatch)
    client.ALARM.write_text('{"time": "19:55:00"}', encoding="utf-8")
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)  # (not raised: the command goes on as the alarm has it)
    assert game.plans == [] and out.held and out.why == "the Lie Detector alarm is up" and paged == []
    client.ALARM.unlink()
    said = []
    out = refit("MapleStory", log=said.append, spot=spotter(seen=True))
    assert game.plans == [] and out.pressed == 0 and not out.counted and not out.held
    assert out.why == "the Lie Detector is on screen: the alarm raised" and len(paged) == 1 and client.alarm_up()
    assert "the Lie Detector alarm raised (the player's watchdog may not see it at this size)" in said[1]
    client.ALARM.unlink()
    picture = frame(FIXTURES / "lie_detector" / "2026-10-25_002828_quiz.jpg")
    out = refit("MapleStory", log=lambda text: None, spot=lambda: window_size.lie_detector_sighting(picture))
    info = json.loads(client.ALARM.read_text(encoding="utf-8"))
    assert game.plans == [] and out.why == "the Lie Detector is on screen (quiz): the alarm raised"
    assert info["form"] == "quiz" and info["reason"] == "lie_detector" and len(paged) == 2
    assert Path(info["screenshot"]).exists()  # (the picture looked at, as the watchdog's)


def test_the_alarm_up_while_its_full_screen_stops_the_second(monkeypatch, lab):
    game = Game(Clock()).install(monkeypatch)
    game.after_plan = lambda: client.ALARM.write_text('{"time": "19:55:01"}', encoding="utf-8")
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert len(game.plans) == 1 and out.full and not out.ok
    assert said[-1].endswith(": the Lie Detector alarm is up (the game may be left full screen)")


def test_the_lie_detector_on_screen_while_its_full_screen_stops_the_second_too(monkeypatch, lab, paged):
    """No alarm yet (the player's watchdog didn't see it at another size): the look before the second sees it, and
    raises it."""
    game = Game(Clock()).install(monkeypatch)
    looks = iter([False, True])
    said = []
    out = refit("MapleStory", log=said.append, spot=lambda: next(looks))
    assert len(game.plans) == 1 and out.pressed == 1 and out.full and not out.ok and out.counted
    assert said[-1].endswith("): the Lie Detector is on screen: the alarm raised") and client.alarm_up()


def test_no_first_alt_enter_if_the_screen_cant_be_looked_at_for_the_lie_detector(monkeypatch, lab):
    game = Game(Clock()).install(monkeypatch)

    def blind():
        raise BadLook(Problem("perception", "the perception service isn't reached"))
    out = refit("MapleStory", log=lambda text: None, spot=blind)
    assert game.plans == [] and out.why == ("the screen couldn't be looked at for the Lie Detector (the perception "
                                            "service isn't reached)")
    out = refit("MapleStory", log=lambda text: None)  # (nothing to look with)
    assert game.plans == [] and "couldn't be looked at" in out.why
    assert not out.held and not out.counted  # (the game brought forward: not held, nor a try)


def test_after_a_first_alt_enter_the_look_is_asked_again_and_none_means_no_more(monkeypatch, lab):
    """Full screen by the first, the look before the way back has no picture (the duplication made afresh, the
    service reading the new size): asked again every LOOK_EVERY_S, the second goes out once there is one; with none for
    LOOK_FOR_S, no more Alt+Enter: the game is left full screen (the next try, or the user, sets it right; an Enter
    typed into the Lie Detector isn't undone). Before, the way back went out unlooked: three of them over 24 s with a
    game that didn't take them."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    looks = []

    def blind_a_while(fails: int):
        def spot():
            looks.append(clock.now)
            if 2 <= len(looks) < 2 + fails:
                raise BadLook(Problem("perception", "no frame from the perception service within 1.0 s"))
            return False
        return spot
    out = refit("MapleStory", log=lambda text: None, spot=blind_a_while(3))
    assert out.ok and out.pressed == 2 and len(looks) == 5
    assert looks[4] - looks[1] == pytest.approx(3 * window_size.LOOK_EVERY_S, abs=0.01)
    game, looks[:] = Game(clock).install(monkeypatch), []
    said = []
    out = refit("MapleStory", log=said.append, spot=blind_a_while(10 ** 6))
    assert len(game.plans) == 1 and out.pressed == 1 and out.full and not out.ok
    assert looks[-1] - looks[1] <= window_size.LOOK_FOR_S + 1e-6
    assert said[-1].endswith("the screen couldn't be looked at for the Lie Detector (no frame from the perception "
                             "service within 1.0 s) in 8 s: no Alt+Enter without that look")


def test_no_alt_enter_while_a_plan_is_queued_or_played(monkeypatch, lab):
    """A plan waiting for the player or being played holds a try off, nothing sent; gone, the try goes. (No other
    process's try is looked for: the agent's come one after another on its controller thread, and `window --recover`
    is refused while it runs: test_window_recover_says_the_size_before_and_after.)"""
    game = Game(Clock()).install(monkeypatch)
    client.INBOX.mkdir(parents=True)
    plan = client.INBOX / "195500_chain_ab12.running"
    plan.touch()
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.held and out.pressed == 0 and game.plans == [] and "a plan is waiting" in out.why
    plan.unlink()
    assert refit("MapleStory", log=lambda text: None, spot=NO_LD).ok and len(game.plans) == 2


def test_no_alt_enter_unless_the_game_is_in_front_or_if_the_player_didnt_press_it(monkeypatch, lab):
    game = Game(Clock()).install(monkeypatch)
    game.front = False
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert game.plans == [] and out.why == "the game didn't come to the front ('Claude' is in front)"
    game.front, game.refuse = True, "game not in front (foreground: 'Claude')"  # the player's own check, before a key
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.pressed == 0 and out.why == "the player didn't play Alt+Enter: game not in front (foreground: 'Claude')"
    game.refuse = None
    monkeypatch.setattr(client, "submit", lambda events=(), **kw: {"sent": [[0, "alt", "down"]], "problems": [
        "game left the foreground; stopped pressing keys"]})
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.pressed == 0 and out.why == ("the player didn't press Enter (game left the foreground; stopped pressing "
                                            "keys)")


def test_no_alt_enter_nor_the_game_brought_forward_while_the_agents_hard_stop_holds(monkeypatch, lab):
    """The agent's hard stop shuts the process's gate (control.client.stop_all), which would refuse the Alt+Enter: a
    try (a hunt's window fix at its looks or at its start, her pet's PetWait) asks it before it brings the game forward
    and before each Alt+Enter, so the game isn't brought forward for a key that wouldn't go, said; shut between the
    two, the way back isn't pressed (the game maybe left full screen)."""
    game = Game(Clock()).install(monkeypatch)
    fronted = []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    client.stop_all("ctl stop --now")
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert game.plans == [] and fronted == [] and out.held and out.why == "a hard stop (ctl stop --now)"
    client.resume_all()
    game.after_plan = lambda: client.stop_all("lab/STOP")  # (as the first is played)
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert len(game.plans) == len(fronted) == 1 and out.pressed == 1 and out.why == "a hard stop (lab/STOP)"


def test_a_hard_stop_come_after_a_press_asked_it_brings_nothing_forward(monkeypatch, lab):
    """The review of S1T-ld: a press asked the hard stop's gate, then brought the game forward with its 3 s wait
    (window.bring_to_front), so `ctl stop --now` shut between the two (the control pipe's thread, while this one's
    ctypes calls let it run) had the game pulled in front of its console after `stop_all` had returned. The check and
    the bring-forward are one step (client.while_open): the hard stop come right after the press's last look at the
    gates (here as the agent's gate is asked, open) brings nothing forward, and the press is held, the hard stop
    said."""
    game = Game(Clock()).install(monkeypatch)
    fronted = []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    asked = []

    def gate(plan, own=None):  # (open; the hard stop shut on another thread right after it answers)
        asked.append(own)
        if len(asked) == 2:  # (refit's before the try, then the press's before the bring-forward)
            client.stop_all("ctl stop --now")
        return None
    window.set_front_gate(gate)
    try:
        out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    finally:
        window.set_front_gate(None)
    assert len(asked) == 2 and fronted == [] and game.plans == []
    assert out.held and out.pressed == 0 and out.why == "a hard stop (ctl stop --now)"


def test_a_hard_stop_come_while_a_press_brings_the_game_forward_waits_for_it_and_no_switch_follows(monkeypatch, lab):
    """The review of S1T-ld: the hard stop come while a press brings the game forward (its focus change under way:
    real threads) waits for it (client.stop_all, client.ACT_WAIT_S at most), so the focus change comes before
    `stop_all` returns, never after; the wait for the game to come is outside that step, and its Alt+Tab-like switch
    half way, made through the gate's step again (window.come_to_front's `through`), is refused: nothing goes after the
    hard stop, the press ends there, its why the hard stop's. The press's own bring_to_front with its FRONT_WAIT_S
    asked the gate, then acted: its focus change, and its switch 1.5 s on, could come after `stop_all` had returned.
    `stop_all` returns None as soon as the focus change is done, not at ACT_WAIT_S (the review of S1U-io's fixes: its
    wait, the gate's lock let go, is told of the act's end)."""
    game = Game(Clock()).install(monkeypatch)
    began, returned, changes, waits, switched = threading.Event(), threading.Event(), [], [], []
    ended = []

    def bring_to_front(title, wait=0.0):  # (its ctypes calls, the GIL let go: the hard stop shut meanwhile)
        began.set()
        deadline = time.monotonic() + 5
        while client.stopped() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        changes.append((returned.wait(0.2), wait))  # (its focus change: whether `stop_all` had returned by then)
        ended.append(time.monotonic())
        return False  # (not in front at once)

    def come_to_front(title, wait, through=None):  # (the wait, its switch half way made through `through`)
        waits.append((wait, through))
        if through is None:
            switched.append(title)
        else:
            through(lambda: switched.append(title))
        return False
    monkeypatch.setattr(window, "bring_to_front", bring_to_front)
    monkeypatch.setattr(window, "come_to_front", come_to_front)
    out = {}
    presser = threading.Thread(target=lambda: out.update(refit=refit("MapleStory", log=lambda text: None,
                                                                    spot=NO_LD)), daemon=True)
    try:
        presser.start()
        assert began.wait(5)
        said = client.stop_all("ctl stop --now")  # (the control pipe's thread, the press's bring-forward under way)
        stopped_at = time.monotonic()
        returned.set()
    finally:
        returned.set()
        presser.join(10)
    assert not presser.is_alive()
    assert changes == [(False, 0.0)], changes  # (its focus change before `stop_all` returned, with no wait in it)
    assert said is None and stopped_at - ended[0] < client.ACT_WAIT_S / 4, (said, stopped_at - ended[0])
    assert waits == [(window_size.FRONT_WAIT_S, client.while_open)] and switched == []
    assert game.plans == [] and out["refit"].pressed == 0 and out["refit"].why == "a hard stop (ctl stop --now)"


def test_no_alt_enter_nor_the_game_brought_forward_while_the_agents_gate_refuses(monkeypatch, lab):
    """The agent's gate (window.front_refused: a hunt taken over, its segment with someone at the keyboard or mouse, no
    key player up; the owner's answer 2 of 2026-11-19), asked before a try, before the game is brought forward for an
    Alt+Enter and again right before its keys: refusing from the start, nothing done and nothing said of a try (held,
    its why for the caller to say); come while the game was brought forward (the hold set as the third loss lands
    mid-wait), no Alt+Enter goes. A SizeFix whose looks keep failing while the gate refuses says its why once, reads no
    picture for the game in play and says nothing of a try."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    fronted, said = [], []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    held = "the hunt taken over: nothing brings the game forward until `ctl hunt`"
    window.set_front_gate(lambda plan: held)
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert game.plans == [] and fronted == [] and out.held and out.why == held and said == []
    reads = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD, in_play=lambda: reads.append(clock.now) or 1.0)
    for _ in range(10):  # (a look every second, past STEADY_S)
        assert fix(WRONG) is False
        clock.sleep(1.0)
    assert said == [f"  no Alt+Enter: {held}"] and reads == [] and game.plans == [] and fixed_none(fix)
    window.set_front_gate(None)

    def comes(title, wait=0.0):  # (brought forward, and the hold set meanwhile)
        fronted.append(title)
        window.set_front_gate(lambda plan: "the hunt taken over")
        return True
    monkeypatch.setattr(window, "bring_to_front", comes)
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert game.plans == [] and fronted == ["MapleStory"] and out.pressed == 0 and out.why == "the hunt taken over"
    window.set_front_gate(None)
    fronted.clear()
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    asked = []  # (the way back asks with its first's age: `own`)
    game.after_plan = lambda: window.set_front_gate(lambda plan, own=None: asked.append(own) or "the hunt taken over")
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)  # (the way back: not even brought forward for it)
    assert len(game.plans) == len(fronted) == 1 and out.pressed == 1 and out.why == "the hunt taken over"
    assert asked == [pytest.approx(FULL_HOLD_S, abs=0.11)]


def _armed_gate(monkeypatch, clock: Clock, game: Game, inputs: list[float]):
    """The agent's gate as a hunt's segment has it (Supervisor.front_refused, armed: Windows telling the foreground,
    the game in front as `game` says, a key player up, its mutex held), Windows' last input the newest of `inputs` (the
    clock's times) up to now; set as this process's (window.set_front_gate) by the caller."""
    from gamelab.agent.supervisor import Supervisor
    monkeypatch.setattr(player, "running", lambda name=None: True)
    ports = SimpleNamespace(clock=clock, input=SimpleNamespace(up=lambda: True),
                            desktop=SimpleNamespace(input_age=lambda: clock.now - max(t for t in inputs
                                                                                     if t <= clock.now)),
                            window=SimpleNamespace(in_front=lambda: game.front, present=lambda: True,
                                                   minimized=lambda: False),
                            alarm=SimpleNamespace(info=lambda: None),
                            notifier=SimpleNamespace(page=lambda *a, **k: None, flush=lambda timeout=None: True))
    sup = Supervisor(ports, log=lambda line: None)
    sup.foreground(True)  # (Windows told: the game in front)
    sup.front.arm(True)   # (a hunt's segment runs)
    return sup


@pytest.mark.parametrize("then", ["nobody at the pc", "someone types in the hold", "the way back not taken at first"])
def test_in_a_hunts_segment_a_tries_own_alt_enter_doesnt_hold_its_way_back(monkeypatch, lab, then):
    """The agent's gate armed as a hunt's segment has it (Supervisor.front_refused), Windows' last input moved by each
    Alt+Enter the player plays (injected keys move it: behavior.guard) and by someone's keys, nobody at the PC for a
    minute before the try. Nobody since: both Alt+Enters go, the way back FULL_HOLD_S after the first, the client set
    right (the first's own keys aren't someone's: `_press` asks the gate with `own`); a way back not taken is pressed
    again CHANGE_S on, by its own keys alike. Someone's keys 3 s into the hold: the way back held by the quiet rule
    (the game in front or not, its Alt+Enter would go into what they type), said, the game left full screen (the next
    try, or the user, sets it right). The review of U4: the way back was held by the first's own keys (8 s against
    FRONT_QUIET_S) with nobody at the PC, the game left full screen: a hunt's fix spent a try and waited AGAIN_S, and
    in a segment's first settle its LookLost ended the hunt as a failure."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    inputs = [clock.now - 60.0]
    played = game.submit

    def submit(events=(), **kw):  # (the player plays it: its keys Windows' last input then)
        answer = played(events, **kw)
        inputs.append(clock.now)
        if then == "someone types in the hold" and len(game.plans) == 1:
            inputs.append(clock.now + 3.0)
        return answer
    monkeypatch.setattr(client, "submit", submit)
    if then == "the way back not taken at first":
        game.busy_for = 9.0  # (still busy at 8 s: the way back isn't taken, the next CHANGE_S on is)
    window.set_front_gate(_armed_gate(monkeypatch, clock, game, inputs).front_refused)
    said = []
    try:
        out = refit("MapleStory", log=said.append, spot=NO_LD)
    finally:
        window.set_front_gate(None)
    at = [p["t"] - game.plans[0]["t"] for p in game.plans]
    if then == "someone types in the hold":
        quiet = "the keyboard or mouse was used within 10 s: nothing is brought forward till 10 s after its last use"
        assert at == [0.0] and out.pressed == 1 and out.full and not out.ok and out.why == quiet
        assert said[-1].startswith("  the client is 3840x2160 (full screen), not 1366x768 (Alt+Enter 1 time")
        assert said[-1].endswith(f": {quiet}")
        return
    assert out.ok and not out.full and out.after == (1366, 768) and out.why == ""
    if then == "nobody at the pc":
        assert out.pressed == 2 and at == pytest.approx([0.0, FULL_HOLD_S], abs=0.11)
    else:
        assert out.pressed == 3 and game.taken == 2
        assert at == pytest.approx([0.0, FULL_HOLD_S, FULL_HOLD_S + window_size.CHANGE_S], abs=0.21)


def fixed_none(fix: SizeFix) -> bool:
    """No try of `fix`'s counted, none given up."""
    return fix.tries == 0 and fix.unpressed == 0 and fix.gave_up is None


def test_a_game_gone_in_the_middle_of_a_try_is_said_not_raised(monkeypatch, lab):
    game = Game(Clock()).install(monkeypatch)

    def gone(title):
        raise RuntimeError("no window titled 'MapleStory'; is the game running?")
    game.after_plan = lambda: monkeypatch.setattr(window, "find_game", gone)
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert not out.ok and out.pressed == 1 and out.after is None and len(game.plans) == 1
    assert said[-1] == ("  the game window is gone (Alt+Enter 1 time): the window didn't settle within 20 s of "
                        "Alt+Enter")


def test_the_way_back_is_held_from_when_the_first_was_played_not_from_before_it_was_made_ready(monkeypatch, lab):
    """FULL_HOLD_S from the player's answer to the first Alt+Enter: counted from before its bring_to_front, a first that
    waited 2.5 s for the game to come forward had the way back 5.5 s after it (the review's fake)."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    fronts = []

    def front(title, wait=0.0):
        fronts.append(clock.now)
        if len(fronts) == 1:
            clock.sleep(2.5)  # (the game behind a terminal: FRONT_WAIT_S is 3 s)
        return True
    monkeypatch.setattr(window, "bring_to_front", front)
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.ok and out.pressed == 2
    assert game.plans[1]["t"] - game.plans[0]["t"] == pytest.approx(FULL_HOLD_S, abs=0.11)


def test_a_plan_of_another_process_in_the_full_screen_hold_is_waited_for_before_the_way_back(monkeypatch, lab):
    """The pet's food (say) landing while the game is full screen: the way back waits for it (BUSY_WAIT_S at most),
    where the try ended there with the game left full screen."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    busy_until = []
    game.after_plan = lambda: busy_until.append(clock.now + 12.0) if not busy_until else None
    monkeypatch.setattr(client, "busy", lambda: bool(busy_until) and clock.now < busy_until[0])
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)
    assert out.ok and out.pressed == 2 and game.plans[1]["t"] >= busy_until[0]
    game = Game(clock).install(monkeypatch)
    busy_until[:] = []
    game.after_plan = lambda: busy_until.append(1e18) if not busy_until else None  # (one that never ends)
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert len(game.plans) == 1 and out.full and not out.ok
    assert said[-1].endswith(": a plan is waiting for the player or being played (waited for 10 s)")


def test_a_game_minimized_in_the_middle_of_a_try_isnt_brought_back(monkeypatch, lab):
    """The user switched away from the game full screen (it minimizes): no second Alt+Enter, and the game isn't
    restored over what they're doing (bring_to_front restores a minimized game and takes the focus)."""
    game = Game(Clock()).install(monkeypatch)
    state = {"minimized": False}
    fronts = []
    monkeypatch.setattr(window, "minimized", lambda hwnd: state["minimized"])
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronts.append(1) or True)
    game.after_plan = lambda: state.update(minimized=True)
    said = []
    out = refit("MapleStory", log=said.append, spot=NO_LD)
    assert len(game.plans) == 1 and len(fronts) == 1 and out.counted and not out.held
    assert said[-1].endswith(": the game was minimized meanwhile: it isn't brought back over what's in front")


def test_a_try_is_counted_as_its_first_alt_enter_goes_to_the_player(monkeypatch, lab):
    """Counted when it ended, a try cut short (the process killed in its hold: the babysitter stopped the pet as a hunt
    started) was counted nowhere, and the next could come at once. Counted as its first Alt+Enter goes, a try that
    something ends in its hold (an error raised through it) is one, of the hour's too (window_size.FIXER)."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)

    class Killed(BaseException):
        pass

    def kill():
        raise Killed
    game.after_plan = kill
    fix = SizeFix("MapleStory", log=lambda text: None, spot=NO_LD)
    with pytest.raises(Killed):
        fix(WRONG, wait=False)
    assert len(game.plans) == 1 and fix.tries == 1
    assert window_size.FIXER.recent(clock.monotonic()) == [clock.monotonic()]


# --- the Lie Detector looked for at another size ---------------------------------------------------------------------

@pytest.mark.parametrize("png, size, seen", [
    ("lie_detector/2026-10-21_012504_mini_game_notice.png", (1396, 1952), True),  # (Chrome Remote Desktop's, once)
    ("lie_detector/2026-10-24_235129_mini_game.png", (3840, 2160), True),  # (full screen on the 4K monitor)
    ("lie_detector/2026-10-24_235129_mini_game.png", (1280, 720), True),
    ("lie_detector/2026-10-25_002828_quiz.jpg", (2560, 1440), True),
    ("lie_detector/2026-10-25_002758_quiz_warning.jpg", (1350, 700), True),
    ("lie_detector/2026-10-18_204759_truth_booth.png", (1600, 900), True),
    ("lie_detector/2026-10-19_004720_countdown.png", (3840, 2160), True),
    ("lie_detector/2026-10-19_004720_countdown.png", (1350, 700), False),  # not yet: its letters resampled too far
    ("game_scene.png", (1350, 700), False),  # (daffodils and other yellow scenery)
    ("capture/tree_135315.png", (3840, 2160), False),
])
def test_the_lie_detector_is_looked_for_on_the_services_picture_of_a_client_of_another_size(monkeypatch, png, size,
                                                                                               seen):
    """The game's own view stretched to a client of `size`, as perception.frames.glimpse hands it (1920x1080, the
    spotter's templates' size): seen there, where a 1366x768 picture of it didn't see the countdown at any size."""
    from gamelab.analysis import bench
    from gamelab.perception import frames
    view = frame(FIXTURES / png)
    if view.shape[1] != 1366:
        view = cv2.resize(view, (1366, 768), interpolation=cv2.INTER_AREA)
    shown = cv2.resize(view, size, interpolation=cv2.INTER_LINEAR)
    screen = bench.SavedScreen()
    screen.bgra = cv2.cvtColor(shown, cv2.COLOR_RGB2BGRA)
    monkeypatch.setattr(frames.window, "find_game", lambda title: 1)
    monkeypatch.setattr(frames.window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(frames.window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": size[0],
                                                                    "height": size[1]})
    picture = frames.glimpse("MapleStory", screen)
    assert picture.shape == (1080, 1920, 3) and window_size.lie_detector_seen(picture) == seen


# --- when a look has nothing to act on for it ------------------------------------------------------------------------

class Tries:
    """refit's stand-in for SizeFix: the times it was asked, each answered from `results` (True: set right; "held":
    held off before anything was done; "unpressed": the game brought forward, no Alt+Enter sent, no picture)."""

    def __init__(self, game: Game, results=()):
        self.game, self.results, self.at = game, list(results), []

    def __call__(self, title, want, log, spot, on_try=None):
        self.at.append(self.game.clock.now)
        ok = self.results.pop(0) if self.results else False
        if ok == "held":
            return window_size.Refit(before=(1350, 700), why="a plan is waiting for the player or being played",
                                     held=True)
        if ok == "unpressed":
            return window_size.Refit(before=(1350, 700), after=(1350, 700), why=(
                "the screen couldn't be looked at for the Lie Detector (no frame from the perception service within "
                "1.0 s)"))
        if on_try is not None:
            on_try()  # (as its first Alt+Enter goes)
        if ok:
            self.game.area = dict(BACK)
        return window_size.Refit(before=(1350, 700), after=window_size.size_of(self.game.area), ok=ok, pressed=2,
                                 counted=True, settled=self.game.clock.now)


def test_a_fault_is_tried_once_it_has_stood_then_once_more_then_the_user_is_waited_for(monkeypatch, lab):
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game)
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)

    def at(t, problem=WRONG):
        clock.now = t
        return fix(problem)

    assert not at(1000.0) and not at(1004.9) and tries.at == []  # the same fault not yet STEADY_S
    assert not at(1005.0, Problem("window", "the game isn't in front")) and tries.at == []  # (not one it mends)
    assert not at(1005.0) and tries.at == [1005.0]
    assert not at(1034.0) and tries.at == [1005.0]  # AGAIN_S after
    assert not at(1035.0) and tries.at == [1005.0, 1035.0]
    assert said == ["  Alt+Enter didn't set it right in 2 tries: waiting for the user to set the client back to "
                    "1366x768"]
    assert not at(1100.0) and not at(2000.0) and len(tries.at) == 2 and len(said) == 1  # said once, never a loop
    fix.passed()  # the user set it back; later it goes wrong again
    tries.results = [True]
    game.area = dict(game.area, width=1340, height=690)
    assert not at(2100.0)
    game.area = dict(game.area, width=1350, height=700)  # still being dragged: the wait starts again
    assert not at(2103.0) and not at(2107.9) and len(tries.at) == 2
    assert at(2108.0) and tries.at[-1] == 2108.0 and fix.settled == 2108.0


def test_the_game_drawing_off_its_client_is_tried_though_the_size_is_right_and_never_in_a_loop(monkeypatch, lab):
    """2026-10-25 23:40: the client 1366x768, the game's picture drawn 18 px left and 85 up. Alt+Enter twice set it
    right then; a try that set the size right with the looks after still drawn off is followed by one more AGAIN_S
    later, then the user is waited for: a passed look alone starts it afresh."""
    clock = Clock()
    game = Game(clock, size=(1366, 768)).install(monkeypatch)
    tries = Tries(game, results=[True, True])
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    assert not fix(DRAWN) and tries.at == []
    clock.now += window_size.STEADY_S
    assert fix(DRAWN) and len(tries.at) == 1  # set right, by its size: the looks after say if it's drawn right
    clock.now += 1.0
    assert not fix(DRAWN) and len(tries.at) == 1  # still drawn off: not before AGAIN_S
    clock.now += window_size.AGAIN_S
    assert fix(DRAWN) and len(tries.at) == 2
    clock.now += window_size.AGAIN_S
    assert not fix(DRAWN) and len(tries.at) == 2 and said[-1].startswith("  Alt+Enter didn't set it right in 2 tries")
    clock.now += window_size.HOUR_S
    assert not fix(DRAWN) and len(tries.at) == 2  # given up until a look passes
    fix.passed()
    clock.now += 1.0
    assert not fix(DRAWN)
    clock.now += window_size.STEADY_S
    assert fix(DRAWN) is False and len(tries.at) == 3  # (afresh; this one didn't, `results` spent)


def test_tries_an_hour_are_bounded_across_the_agents_hunt_and_pet_tries_and_a_try_held_off_isnt_one(monkeypatch, lab):
    """HOURLY an hour in the process's count (window_size.FIXER), which every SizeFix and her pet's PetWait book into:
    the agent's hunts' tries and her pet's together."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game, results=["held", "held"])
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    assert fix.fixer is window_size.FIXER
    fix(WRONG, wait=False)
    fix(WRONG, wait=False)
    assert len(tries.at) == 2 and fix.tries == 0 and window_size.FIXER.recent(clock.monotonic()) == []
    for t in (1000.0, 1100.0, 1200.0):  # three of the agent's other tries in the hour (an earlier hunt's, her pet's)
        window_size.FIXER.book(t)
    clock.now = 1200.0
    fix(WRONG, wait=False)  # the fourth
    assert len(tries.at) == 3 and len(window_size.FIXER.recent(clock.monotonic())) == 4
    fix.passed()
    clock.now = 1300.0
    assert not fix(WRONG, wait=False) and len(tries.at) == 3
    assert said[-1] == ("  Alt+Enter was tried 4 times in the last hour (4 at most): waiting for the user to set the "
                        "client back to 1366x768")
    fix.passed()
    clock.now = 1000.0 + window_size.HOUR_S + 1  # the first of them an hour old
    tries.results = [True]
    assert fix(WRONG, wait=False) and len(tries.at) == 4


@pytest.mark.parametrize("step", [-600.0, window_size.HOUR_S])
def test_a_change_of_the_pcs_clock_forgets_none_of_the_hours_tries(monkeypatch, lab, step):
    """The review of C32: the hour's tries (window_size.FIXER, HOURLY at most: a hunt's SizeFix's and her pet's
    PetWait's) were counted on time.time, so the wall clock stepped back (a time sync: this PC is a VM) left out the
    tries "after" now and dropped them at the next booking, and stepped forward aged them out at once: HOURLY more
    went out in the same real hour. Counted on time.monotonic, which no change of the clock steps, the hour holds
    either way: HOURLY tries made (each booked as it goes), no more after the step (said), the hour's four still kept;
    an hour on by that clock, the next goes."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game)  # (none sets it right)
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    for _ in range(window_size.HOURLY):  # (each a try of the hour's, AGAIN_S apart)
        fix.passed()
        fix(WRONG, wait=False)
        clock.now += window_size.AGAIN_S
    fix.passed()
    assert not fix(WRONG, wait=False) and len(tries.at) == window_size.HOURLY
    assert said[-1].startswith("  Alt+Enter was tried 4 times in the last hour (4 at most)")
    clock.wall += step  # (the wall clock stepped: back 10 minutes, or on an hour)
    fix.passed()
    clock.now += window_size.AGAIN_S
    assert not fix(WRONG, wait=False) and len(tries.at) == window_size.HOURLY, said
    assert len(window_size.FIXER.recent(clock.monotonic())) == window_size.HOURLY
    fix.passed()
    clock.now += window_size.HOUR_S  # (the hour over by the clock no change steps)
    fix(WRONG, wait=False)
    assert len(tries.at) == window_size.HOURLY + 1


def test_why_a_try_isnt_made_is_said_once_each_time_it_goes_wrong(monkeypatch, lab):
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game, results=["held"] * 3)
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    for _ in range(3):  # (a look every 0.2 s)
        assert not fix(WRONG, wait=False)
    assert len(tries.at) == 3 and said == ["  no Alt+Enter: a plan is waiting for the player or being played"]
    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    assert not fix(WRONG, wait=False) and not fix(WRONG, wait=False)
    assert said[1:] == ["  no Alt+Enter: the game is minimized"]
    monkeypatch.setattr(window, "minimized", lambda hwnd: False)
    client.ALARM.write_text('{"time": "23:59:00"}', encoding="utf-8")  # (none with the alarm up: said, not raised)
    assert not fix(WRONG, wait=False) and len(tries.at) == 3
    assert said[2:] == ["  no Alt+Enter: the Lie Detector alarm is up"]
    fix.passed()  # set back; later it goes wrong again: said again
    assert not fix(WRONG, wait=False) and said[3:] == ["  no Alt+Enter: the Lie Detector alarm is up"]


def test_a_first_try_is_pending_from_the_fault_until_it_is_made_or_held_off_too_long(monkeypatch, lab):
    """What a command that stops on looks failing waits for before it stops (Senses._failed's hold)."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game, results=["held", "held", False])
    monkeypatch.setattr(window_size, "refit", tries)
    fix = SizeFix("MapleStory", log=lambda text: None, spot=NO_LD)
    assert not fix.pending()  # (no fault seen yet)
    fix(WRONG)
    assert fix.pending() and tries.at == []
    clock.now = 1000.0 + window_size.STEADY_S
    fix(WRONG)
    fix(WRONG)  # held off twice: still to come
    assert fix.pending() and len(tries.at) == 2
    clock.now = 1000.0 + window_size.STEADY_S + window_size.HOLD_S - 0.1
    assert fix.pending()
    fix(WRONG)  # made, and it didn't set it right
    assert len(tries.at) == 3 and fix.tries == 1 and not fix.pending()
    fix.passed()
    fix(WRONG)
    assert fix.pending()
    clock.now += window_size.STEADY_S + window_size.HOLD_S
    assert not fix.pending()  # held off (or still being dragged) that long: the command stops


def test_a_game_minimized_gone_or_the_size_already_right_isnt_tried(monkeypatch, lab):
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game)
    monkeypatch.setattr(window_size, "refit", tries)
    fix = SizeFix("MapleStory", log=lambda text: None, spot=NO_LD)
    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    assert not fix(WRONG, wait=False)
    monkeypatch.setattr(window, "minimized", lambda hwnd: False)
    game.area = dict(BACK)
    assert not fix(WRONG, wait=False)  # (a size fault, the size right meanwhile)

    def gone(title):
        raise RuntimeError("no window titled 'MapleStory'; is the game running?")
    monkeypatch.setattr(window, "find_game", gone)
    assert not fix(WRONG, wait=False) and tries.at == []


def test_no_try_is_made_at_the_wrong_resolution_its_words_said_once(monkeypatch, lab):
    """The review of 87ef7301: SizeFix (a command's Senses' window fix: `hunt`, `tour`, `nav` run by hand, and a hunt's
    in the agent) tried a client windowed at any size not its `want` once the fault had stood STEADY_S, twice AGAIN_S
    apart, though at the wrong resolution (1920x1080, set in the game's options: the owner's answer of 2026-12-01)
    Alt+Enter twice comes back to it, and a command run by hand has no gate of hands or quiet: its Alt+Enters went into
    a game the person had just set so (the agent alone held its hunts' fix there: agent.supervisor's `_hunt_wrong`).
    Now it makes none there, at any time, its words said once (window.wrong_resolution), none pending (a command that
    stops on looks failing doesn't wait for a try that can't come: Senses._fixing); full screen it tries as before."""
    clock = Clock()
    game = Game(clock, size=(1920, 1080)).install(monkeypatch)
    tries = Tries(game)
    monkeypatch.setattr(window_size, "refit", tries)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    wrong = size_problem((1920, 1080), NATIVE)
    for t in (1000.0, 1005.0, 1040.0, 1100.0, 2000.0):
        clock.now = t
        assert not fix(wrong) and not fix.pending()
    assert not fix(wrong, wait=False)
    assert tries.at == [] and said == [f"  no Alt+Enter: {window.wrong_resolution((1920, 1080))}"]
    game.area = dict(MONITOR)  # (full screen: tried as before)
    full = size_problem((3840, 2160), NATIVE)
    clock.now = 3000.0
    assert not fix(full) and fix.pending()
    clock.now = 3005.0
    assert not fix(full) and tries.at == [3005.0]


def test_a_try_whose_way_back_is_windowed_at_another_size_finds_the_games_own_resolution(monkeypatch, lab):
    """The review of 87ef7301: a client windowed at another size than 1366x768, not 1920x1080, may be the game's window
    resized by something else (Chrome Remote Desktop's desktop; 2026-10-24's, cause unknown), which Alt+Enter twice
    sets right (the owner's rule of 2026-11-19), or the game's own resolution set in its options, which Alt+Enter twice
    comes back to. A try's way back from full screen (`Refit.back`) leaving it windowed at another size than `want`
    tells: that size is the game's own (WindowFixer.found: the process's FIXER, the agent's hunts', window fix's and
    pet's tries alike), the wrong resolution, so no try more at it, AGAIN_S on or later, its words said once; a look
    that has the client right lets it go (SizeFix.passed), and at that size again it's tried afresh (resized this time:
    set right)."""
    clock = Clock()
    game = Game(clock, size=(1600, 900)).install(monkeypatch)
    odd = dict(game.area)
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD)
    wrong = size_problem((1600, 900), NATIVE)
    words = window.wrong_resolution((1600, 900))
    assert window_size.wrong_resolution((1600, 900), False) is None  # (not known so before a try)
    game.then = [dict(MONITOR), dict(odd)]  # (its way back windowed at 1600x900 again)
    assert not fix(wrong, wait=False)
    assert game.taken == 2 and game.area == odd and window_size.FIXER.resolution == (1600, 900), said
    assert window_size.wrong_resolution((1600, 900), False) == words
    assert window_size.wrong_resolution((1600, 900), True) is None  # (full screen: never the wrong resolution)
    plans = len(game.plans)
    for dt in (window_size.AGAIN_S, window_size.AGAIN_S, window_size.HOUR_S):
        clock.now += dt
        assert not fix(wrong)
    assert len(game.plans) == plans and said.count(f"  no Alt+Enter: {words}") == 1, said
    fix.passed()  # (a look had the client right: let go of)
    assert window_size.FIXER.resolution is None
    game.then = None  # (windowed at 1600x900 again, resized by something else this time: full screen, then 1366x768)
    clock.now += window_size.AGAIN_S
    assert not fix(wrong)
    clock.now += window_size.STEADY_S
    assert fix(wrong) and game.area == BACK and window_size.FIXER.resolution is None


def test_a_try_that_sent_no_alt_enter_isnt_one_of_the_tries_nor_of_the_hours(monkeypatch, lab):
    """With no picture to look for the Lie Detector on (the service with no run dropped full asks: 23:01-23:22 on
    2026-10-25), a try from full screen sent nothing, yet was counted and booked, and the fix gave up after two as if
    they had failed. Now such a try is neither: the next comes AGAIN_S on, UNPRESSED of them at most."""
    clock = Clock()
    game = Game(clock, full=True).install(monkeypatch)

    def blind():
        raise BadLook(Problem("perception", "no frame from the perception service within 1.0 s"))
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=blind)
    full = size_problem((3840, 2160), NATIVE)
    fix(full, wait=False)
    clock.sleep(window_size.AGAIN_S - 1)
    fix(full, wait=False)  # (not yet: AGAIN_S after the one before)
    clock.sleep(2)
    fix(full, wait=False)
    assert game.plans == [] and fix.tries == 0 and fix.unpressed == 2 and fix.gave_up is None
    assert window_size.FIXER.recent(clock.monotonic()) == []
    assert sum("no Alt+Enter: the screen couldn't be looked at for the Lie Detector" in t for t in said) == 1
    for _ in range(window_size.UNPRESSED):
        clock.sleep(window_size.AGAIN_S)
        fix(full, wait=False)
    assert fix.unpressed == window_size.UNPRESSED and fix.gave_up.startswith("no Alt+Enter could be sent in 4 tries")
    fix.passed()
    fix.spot = NO_LD  # (the picture back)
    clock.sleep(window_size.AGAIN_S)
    assert fix(full, wait=False) and fix.tries == 1 and len(game.plans) == 1


def test_no_try_unless_the_game_is_seen_in_play(monkeypatch, lab):
    """A command that hunts started (or standing still) on the game's login or character screen at another size: no
    Alt+Enter (Enter types into a field there, or picks), the picture looked at again AGAIN_S on."""
    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game, results=[True])
    monkeypatch.setattr(window_size, "refit", tries)
    scores, looked = [0.3], []

    def in_play():
        looked.append(clock.now)
        if scores[0] is None:
            raise BadLook(Problem("perception", "the perception service isn't reached"))
        return scores[0]
    said = []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD, in_play=in_play)
    assert not fix(WRONG, wait=False) and tries.at == []
    assert said == ["  no Alt+Enter: the game isn't seen in play (its HUD's buttons match 0.30, 0.7 needed: its login "
                    "or character screen?)"]
    clock.sleep(window_size.AGAIN_S - 1)
    assert not fix(WRONG, wait=False) and len(looked) == 1  # (not a picture down the pipe at every look)
    scores[0] = None
    clock.sleep(1)
    assert not fix(WRONG, wait=False) and tries.at == [] and "no picture of the client" in said[-1]
    scores[0] = 0.9
    clock.sleep(window_size.AGAIN_S)
    assert fix(WRONG, wait=False) and len(tries.at) == 1 and fix.tries == 1


def test_a_try_in_front_only_never_brings_the_game_forward_and_a_size_fix_counts_steady_s_afresh(monkeypatch, lab):
    """The agent's own tries between hunts (agent.care: the window fix, her pet's; the owner's answer 4 of 2026-11-19):
    `in_front_only` never brings the game forward. With the game behind, the try is held at its first Alt+Enter
    (NOT_IN_FRONT: nothing done to the game, not counted); in front, its Alt+Enter goes with no focus (the player
    refuses one the game has left the front for since). Without it, as a hunt's try: brought forward, focus on. A
    SizeFix hands refit `stopped` and `in_front_only` only when given them (a hunt's asks refit as before), and its
    `restart_steady` counts the fault's STEADY_S afresh from its next call."""
    game = Game(Clock(), full=True).install(monkeypatch)
    brought = []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: brought.append(title) or game.front)
    game.front = False
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD, in_front_only=True)
    assert out.held and out.why == window_size.NOT_IN_FRONT and not out.counted and out.pressed == 0
    assert game.plans == [] and brought == []
    game.front = True
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD, in_front_only=True)
    assert out.ok and out.pressed == 1 and [p["focus"] for p in game.plans] == [False] and brought == []
    out = refit("MapleStory", log=lambda text: None, spot=NO_LD)  # (windowed at 1366x768: twice, as today)
    assert out.pressed == 2 and [p["focus"] for p in game.plans] == [False, True, True]
    assert brought == ["MapleStory"] * 2

    asked, clock = [], Clock()
    monkeypatch.setattr(window_size, "time", clock)
    monkeypatch.setattr(window_size, "refit", lambda *a, **kw: asked.append(kw) or window_size.Refit(
        before=(3840, 2160), after=(1366, 768), ok=True, pressed=1, counted=True))
    game.area = dict(MONITOR)
    full = Problem("size", "the game is full screen (3840x2160)")

    def stopped():
        return None
    fix = SizeFix("MapleStory", log=lambda text: None, spot=NO_LD, stopped=stopped, in_front_only=True)
    assert not fix(full)  # (its fault seen: STEADY_S from now)
    clock.now += 4.0
    fix.restart_steady()  # (no try may be made now, its caller's reasons)
    assert not fix(full)  # (STEADY_S afresh from here: not at 1005)
    clock.now += 4.0
    assert not fix(full) and asked == []
    clock.now += 1.0
    assert fix(full) and asked[-1]["stopped"] is stopped and asked[-1]["in_front_only"] is True
    plain = SizeFix("MapleStory", log=lambda text: None, spot=NO_LD)
    assert not plain(full)
    clock.now += window_size.STEADY_S
    assert plain(full) and "stopped" not in asked[-1] and "in_front_only" not in asked[-1]


# --- Senses: the looks handed to the fix -----------------------------------------------------------------------------

class WallTime(FakeTime):
    def time(self) -> float:
        return self.now


class Resized:
    """A game window resized to 1350x700 (GameWindow on a Desktop, test_framecheck's), with the size fix a command that
    acts gives its Senses, on a fake clock: its tries (`refit`'s stand-in) set the client right if `mends`, and are
    held off by a plan until `busy_until`."""

    def __init__(self, monkeypatch, mends: bool = True, busy_until: float = 0.0):
        self.mends, self.busy_until = mends, busy_until
        self.clock = WallTime()
        monkeypatch.setattr(senses_module, "time", self.clock)
        monkeypatch.setattr(window_size, "time", self.clock)
        self.desk = Desktop(GOOD)
        self.eyes = eyes = GameWindow(self.desk, tree_picture())
        eyes.client = (1350, 700)
        monkeypatch.setattr(window, "find_game", lambda title: 1)
        monkeypatch.setattr(window, "minimized", lambda hwnd: False)
        monkeypatch.setattr(window, "client_rect", lambda hwnd: {"left": 100, "top": 50, "width": eyes.client[0],
                                                                 "height": eyes.client[1]})
        monkeypatch.setattr(window, "full_screen", lambda hwnd, area: False)
        self.tried: list[float] = []
        monkeypatch.setattr(window_size, "refit", self.refit)
        self.fix = window_size.SizeFix("MapleStory", log=eyes.said.append)
        self.senses = senses_module.Senses(eyes, tree_model(), band=(100, 100))
        self.senses.window_fix = self.fix
        self.said: list[str] = []
        self.senses.log = self.said.append

    def refit(self, title, want, log, spot, on_try=None):
        if self.clock.now < self.busy_until:
            return window_size.Refit(before=self.eyes.client, why="a plan is waiting for the player or being played",
                                     held=True)
        self.tried.append(self.clock.now)
        if on_try is not None:
            on_try()
        if self.mends:
            self.eyes.client = want
        return window_size.Refit(before=(1350, 700), after=self.eyes.client, ok=self.mends, pressed=2, counted=True,
                                 settled=self.clock.now)


def test_a_resized_window_is_set_right_with_alt_enter_once_it_has_stood_and_a_hunt_goes_on(monkeypatch):
    """The hunt loop (`regains`: Hunt.run) stands still as before (LookLost at LOST_S); while it stands still (regain),
    once the same wrong size has stood STEADY_S, Alt+Enter twice (a stand-in that sets it right here), and the next
    look passes. Only that look captures."""
    game = Resized(monkeypatch)
    clock, desk, senses, tried = game.clock, game.desk, game.senses, game.tried
    senses.regains = True
    with pytest.raises(LookLost) as e:
        senses.look(mobs=False)
    assert tried == [] and clock.now - 1000.0 < window_size.STEADY_S
    s = senses.regain(e.value, until=clock.now + 60)
    assert s is not None and s.where.platform.id == 23
    assert len(tried) == 1 and tried[0] - 1000.0 >= window_size.STEADY_S and clock.now - tried[0] < 1.0
    assert desk.shots == 1 and game.fix.tries == 0  # (a passed look: afresh)
    assert senses.settled == tried[0] and game.said[-1].startswith("  the game looks as expected again")


def test_a_command_whose_client_goes_to_the_wrong_resolution_sends_no_alt_enter(monkeypatch):
    """The review of 87ef7301: a command that acts, run by hand (`hunt`, `tour`, `nav`: no agent, so no gate of hands
    or quiet), whose client went windowed at 1920x1080 mid-run (its resolution set so in the game's options) had its
    SizeFix make its two tries there, Alt+Enter twice each, into the game just set so, though Alt+Enter twice comes
    back to it. Now the hunt loop stands still there with no try (the wrong resolution said once in its log), and a
    command that stops on looks failing stops at LOST_S, waiting for no try (none pending)."""
    game = Resized(monkeypatch)
    game.eyes.client = (1920, 1080)
    clock, senses, tried = game.clock, game.senses, game.tried
    senses.regains = True
    with pytest.raises(LookLost) as e:
        senses.look(mobs=False)
    assert senses.regain(e.value, until=clock.now + 60) is None and tried == []
    assert game.eyes.said.count(f"  no Alt+Enter: {window.wrong_resolution((1920, 1080))}") == 1, game.eyes.said
    other = Resized(monkeypatch)
    other.eyes.client = (1920, 1080)
    start = other.clock.now
    with pytest.raises(LookLost):
        while True:
            other.senses.look(mobs=False)
    assert other.tried == [] and other.clock.now - start < window_size.STEADY_S


def test_a_command_that_stops_on_looks_failing_waits_for_the_fix_and_goes_on(monkeypatch):
    """LookLost (LOST_S, 3 s) comes before the fix's STEADY_S (5 s): a command that doesn't stand still on it (all but
    the hunt loop) would stop untried. Its looks wait for the first try instead, and the looks after a try that set it
    right have LOST_S afresh (here one refused as the window moved while it was captured)."""
    game = Resized(monkeypatch)
    clock, eyes, senses, tried = game.clock, game.eyes, game.senses, game.tried
    real, moved = eyes.look, []

    def look():
        if tried and not moved:
            moved.append(clock.now)
            raise BadLook(Problem("moved", "the game window moved while it was captured"))
        return real()

    eyes.look = look
    s = senses.look(mobs=False)
    assert s.where.platform.id == 23 and senses.failed["lost"] == 0
    assert len(tried) == 1 and tried[0] - 1000.0 >= window_size.STEADY_S
    assert moved and moved[0] - 1000.0 > senses_module.LOST_S  # (it stopped there before)
    assert game.said[0].startswith("  a look failed its checks: the game's client is 1350x700, not 1366x768")
    assert game.said[1] == "  ... then: the game window moved while it was captured"
    assert game.said[-1].startswith("  the game looks as expected again")


def test_a_command_that_stops_on_looks_failing_stops_after_a_try_that_didnt_set_it_right(monkeypatch):
    game = Resized(monkeypatch, mends=False)
    with pytest.raises(LookLost) as e:
        game.senses.look(mobs=False)
    assert e.value.kind == "size" and len(game.tried) == 1 and game.clock.now - game.tried[0] < 1.0
    with pytest.raises(LookLost):  # at once, while it lasts: the second try is AGAIN_S on (a hunt standing still's)
        game.senses.look(mobs=False)
    assert len(game.tried) == 1


def test_a_command_that_stops_on_looks_failing_waits_a_while_for_a_plan_holding_the_try_off(monkeypatch):
    game = Resized(monkeypatch, busy_until=1008.0)  # a chain's plan playing on 8 s
    assert game.senses.look(mobs=False).where.platform.id == 23
    assert len(game.tried) == 1 and 1008.0 <= game.tried[0] < 1008.5
    assert game.eyes.said[0] == "  no Alt+Enter: a plan is waiting for the player or being played"
    game = Resized(monkeypatch, busy_until=1e9)  # one that never ends
    with pytest.raises(LookLost):
        game.senses.look(mobs=False)
    assert game.tried == [] and game.clock.now - 1000.0 == pytest.approx(window_size.STEADY_S + window_size.HOLD_S,
                                                                         abs=0.5)
    assert game.eyes.said == ["  no Alt+Enter: a plan is waiting for the player or being played"]  # (said once)


def _hunt_on(senses):
    """Hunt.run's own on a stand-in hunt whose first look (mover.settle) is `senses`'s and whose loop stops at once;
    its pauses (`_paused`) and lost looks (`_lost_for`) kept, in s (`paused`, `lost`)."""
    looter = SimpleNamespace(yield_to=None, unseen=None)
    h = SimpleNamespace(report=None, ledger=SimpleNamespace(kills=[]), drops=SimpleNamespace(gone_tried=0),
                        looter=looter, meter=SimpleNamespace(total=0, since=None), senses=senses)
    nav = SimpleNamespace(escort=None, mover=SimpleNamespace(settle=lambda: senses.look(mobs=False)))
    tour = SimpleNamespace(safe=[], hunting_grounds=lambda v: [], stand_by=lambda mode: None)
    paused, lost = [], []
    return SimpleNamespace(h=h, nav=nav, tour=tour, kinds=None, _visit_s=60, _end=0, _yields=None, _unseen=None,
                           _next_ground=lambda s: None, _pass=lambda: "stop", _leave_ground=lambda: None,
                           report=SimpleNamespace(seconds=0.0, stop=None, exp_read=None), _log_memory=lambda: None,
                           _book_after=lambda: [], _summary=lambda meter, read: None, paused=paused, lost=lost,
                           _paused=paused.append, _lost_for=lost.append)


def test_a_hunt_loop_started_on_a_client_the_fix_mends_waits_for_its_first_try(monkeypatch):
    """`tour --loop` and `--grind` (Hunt.run): with `regains` set before her first look, LookLost (LOST_S) came before
    the fix's STEADY_S and the hunt ended untried. Her first look waits for the first try as any command's does; one
    that didn't set it right ends the hunt as before."""
    from gamelab.behavior import hunt as hunt_mod
    game = Resized(monkeypatch)
    report = hunt_mod.Hunt.run(_hunt_on(game.senses), minutes=10)
    assert report.stop == "time up"  # (her loop stopped at once here: the hunt went on past her first look)
    assert len(game.tried) == 1 and game.tried[0] - 1000.0 >= window_size.STEADY_S
    assert game.senses.regains is False  # (as it was before the hunt)
    game = Resized(monkeypatch, mends=False)
    with pytest.raises(LookLost):
        hunt_mod.Hunt.run(_hunt_on(game.senses), minutes=10)
    assert len(game.tried) == 1


@pytest.mark.parametrize("away", ["window", "minimized"])
def test_a_hunt_loops_first_look_stands_still_while_the_game_is_behind_and_goes_on_once_it_is_back(monkeypatch, away):
    """Hunt.run's first look (the mover's settle, before its loop) with the game behind or minimized for 6 s: she stands
    still (Senses.regain) as her loop does, its pause counted as the loop's, and goes on once a look passes, the hunt
    not ended (the owner's answer 2 of 2026-11-19: the agent's looks bring the game back only once nobody has used the
    keyboard or mouse for 10 s, and one such loss there had ended the hunt at LOST_S); `regains` as it was after."""
    from gamelab.behavior import hunt as hunt_mod
    game = Resized(monkeypatch)
    eyes, clock = game.eyes, game.clock
    eyes.client = (1366, 768)  # (the size right: only the game away)
    back_at = clock.now + 6.0
    real = eyes._window_problem

    def problem(area):
        if clock.now < back_at:
            return (Problem("window", "the game isn't in front") if away == "window" else
                    Problem("minimized", "the game is minimized: waiting for it to be restored"))
        return real(area)
    eyes._window_problem = problem
    monkeypatch.setattr(hunt_mod, "time", clock)  # (the hunt's own clock the looks' fake one)
    stand_in = _hunt_on(game.senses)
    report = hunt_mod.Hunt.run(stand_in, minutes=10)
    assert report.stop == "time up" and clock.now >= back_at and game.tried == []
    words = "the game isn't in front" if away == "window" else "the game is minimized"
    assert any(line.startswith(f"  standing still: {words}") for line in game.said), game.said
    # (LookLost at LOST_S, then stood still till the look at 6 s passed: its pause the loop's, as her loop counts it)
    assert stand_in.paused == stand_in.lost and stand_in.paused[0] == pytest.approx(6.0 - senses_module.LOST_S, abs=0.6)
    assert game.senses.regains is False  # (as it was before the hunt)


def test_no_look_or_glance_after_the_fix_is_of_a_frame_shown_before_the_window_settled(monkeypatch):
    """The perception service's states of frames from before the switch (or from its middle) are never acted on: a
    look's and a glance's frames are shown after the window settled at the soonest (Senses.settled)."""
    from gamelab.localization.feed import Feed
    clock = WallTime()
    monkeypatch.setattr(senses_module, "time", clock)
    asked = {"look": [], "glance": []}
    fixed = []

    class Service(Feed):  # (a feed with nothing to act on: the client the wrong size, then the frames gone)
        def look(self, senses, mobs, wide, loot, mesos_only, after=None):
            asked["look"].append((clock.now, after))

        def glance(self, after, timeout=0.25):
            asked["glance"].append(after)

        def problem(self):
            return WRONG if not fixed else Problem("perception", "no state from perception in time")

    class Fix:
        settled = None

        def __call__(self, problem):
            if clock.now < 1006.0:
                return False
            fixed.append(clock.now)
            self.settled = clock.now - 0.5  # (the window settled a moment before the try ended)
            return True

        def pending(self):
            return not fixed

        def passed(self):
            pass
    senses = senses_module.Senses(GameWindow(Desktop(GOOD)), tree_model(), band=(100, 100), feed=Service())
    senses.log, senses.window_fix = (lambda text: None), Fix()
    with pytest.raises(LookLost):
        senses.look(mobs=False)
    after_fix = [a for t, a in asked["look"] if t >= fixed[0]]
    assert fixed and all(a >= senses.window_fix.settled for a in after_fix) and len(after_fix) > 3
    assert any(a < senses.window_fix.settled for t, a in asked["look"] if t < fixed[0])  # (before it: MAX_AGE_S's)
    assert clock.now - fixed[0] >= senses_module.LOST_S  # (LOST_S afresh from the try)
    senses._usable = clock.now
    assert senses.glance() == (None, 1.0) and asked["glance"][-1] >= senses.window_fix.settled
    asked["look"].clear()
    with pytest.raises(LookLost):  # (an explicit `after`, Navigator.recover's, is floored the same)
        senses.look(mobs=False, after=1.0)
    assert asked["look"][0][1] == senses.settled


def test_a_hunter_built_afresh_at_a_resume_tells_the_window_fix_of_its_first_look_that_passes(monkeypatch):
    """The review of U2: the window fix (SizeFix) carried onto the hunter built afresh at a resume (agent.build.
    hunter_again) kept what it knew of a fault from before the Lie Detector: the Senses tells it only of a look that
    passes after its own failing looks (Senses._passed), and the new one has none. The client set right by the resume,
    the same fault come back later was tried at its first look, no STEADY_S (an Alt+Enter over a person's drag or a
    passing glitch). Now the new Senses' first look that passes tells it (agent.build.FixPassed): the fault come back
    waits STEADY_S, as on the Senses before. Here wrong 3 s (under STEADY_S) before it, right at the resume, wrong again
    at the same rect 300 s on."""
    from gamelab.agent import build
    from gamelab.agent.session import HuntPolicy
    from maplehelper.config import GameKeys
    game = Resized(monkeypatch)
    clock, eyes, fix = game.clock, game.eyes, game.fix
    game.senses.regains = True  # (the hunt loop's: LookLost at LOST_S, no wait for a try)
    with pytest.raises(LookLost):
        game.senses.look(mobs=False)
    assert game.tried == [] and clock.now - 1000.0 < window_size.STEADY_S  # (its fault held, untried)
    eyes.client = (1366, 768)  # (set right as the person answered the Lie Detector)
    before = SimpleNamespace(senses=game.senses, actions=SimpleNamespace(keys=GameKeys.__new__(GameKeys)),
                             model=game.senses.model, stats=None, config_keys=None, keys_read_at=None,
                             attacks=SimpleNamespace(watch=SimpleNamespace(off=None)),
                             looter=SimpleNamespace(push=None))
    h = build.hunter_again(before, build.BuildArgs.hunt(HuntPolicy(game.senses.model.id)),
                           SimpleNamespace(log=game.said.append), low_hp=None, potion_hp=0.45, attack="choice")
    assert h.senses is not game.senses and h.senses.window_fix is fix
    h.senses.regains = True
    h.senses.look(mobs=False)  # (her first look past the resume: it passes)
    clock.now += 300.0
    back = clock.now
    eyes.client = (1350, 700)  # (the same fault at the same rect, minutes on)
    with pytest.raises(LookLost) as e:
        h.senses.look(mobs=False)
    assert game.tried == []  # (not at its first look, nor before LOST_S)
    assert h.senses.regain(e.value, until=clock.now + 60) is not None  # (tried once it stood, the client set right)
    assert len(game.tried) == 1 and game.tried[0] - back >= window_size.STEADY_S


# --- the commands ----------------------------------------------------------------------------------------------------

class Viewer:
    """The perception service's client for `window --recover`: its picture of the client, its newest problem."""

    def __init__(self, name, title="", log=None, problem=None):
        self.problem_ = problem

    def ready(self, timeout):
        return True

    def problem(self):
        return self.problem_

    def full_frame(self, after, timeout=1.0, any_size=False):
        assert any_size
        return np.zeros((768, 1366, 3), np.uint8)

    alive, why, served, refused, connects, gaps = True, "", 0, 0, 1, 0

    def close(self):
        pass


def test_window_recover_says_the_size_before_and_after(monkeypatch, lab, capsys):
    from gamelab.localization import service
    game = Game(Clock()).install(monkeypatch)
    monkeypatch.setattr(service, "ServiceClient", Viewer)
    monkeypatch.setattr(cli, "_game_title", lambda: "MapleStory")
    assert cli.main(["window", "--recover"]) == 0 and len(game.plans) == 2
    out = capsys.readouterr().out
    assert "the game's client: 1350x700 at (100, 50) (desktop px); DPI awareness 2" in out
    assert "the client is 1350x700, not 1366x768: Alt+Enter twice" in out
    assert "the game's client now: 1366x768 at (2454, 107)" in out
    assert not window_size.FIXER.tries  # (by hand: not one of the hunts' tries an hour)
    assert cli.main(["window", "--recover"]) == 0 and len(game.plans) == 2  # 1366x768 already
    assert "it's 1366x768 already, drawn where it is: nothing to do" in capsys.readouterr().out
    assert cli.main(["window", "--recover", "--force"]) == 0 and len(game.plans) == 4
    monkeypatch.setattr(service, "ServiceClient", lambda name, **kw: Viewer(name, problem=DRAWN))
    assert cli.main(["window", "--recover"]) == 0 and len(game.plans) == 6  # drawn off: tried at 1366x768 too
    assert "the perception service says: the game draws its picture (-18, -85)" in capsys.readouterr().out
    monkeypatch.setattr(service, "ServiceClient", Viewer)
    game.deaf = True
    game.area = dict(game.area, width=1350, height=700)
    assert cli.main(["window", "--recover"]) == 1 and len(game.plans) == 7
    client.INBOX.mkdir(parents=True)
    (client.INBOX / "195500_pet_food_ab12.json").touch()  # another process's plan waiting for the player
    capsys.readouterr()
    assert cli.main(["window", "--recover"]) == 1 and len(game.plans) == 7
    assert "no Alt+Enter: a plan is waiting for the player or being played" in capsys.readouterr().out
    assert cli.main(["window"]) == 1 and "give the size" in capsys.readouterr().out
    # While the agent runs (owner question 55): refused, by `main` (a command that drives the game: the agent alone
    # sends plans) and by _window_recover itself (the agent sets her client right itself), nothing sent.
    from gamelab import winsec
    held, _ = winsec.create_mutex(winsec.AGENT_MUTEX)  # (conftest's name: the test's agent, not the live one's)
    try:
        assert cli.main(["window", "--recover", "--force"]) == 1
        assert "refused: the agent runs and alone sends plans" in capsys.readouterr().out
        assert cli._window_recover(True) == 1
        assert ("refused: the agent runs and sets her client right itself (its Alt+Enter tries counted; at the wrong "
                "resolution, windowed at 1920x1080 or at another size Alt+Enter twice comes back to, set it to "
                "1366x768 in the game's options): `ctl stop --quit` first to try it by hand"
                ) in capsys.readouterr().out  # (the review of f4c8b0b8: it promised the agent's own fix at the
        # wrong resolution, where it sends nothing; the review of 87ef7301, none at another size windowed, where it does)
    finally:
        winsec.close_handle(held)
    assert len(game.plans) == 7


@pytest.mark.parametrize("case", ["the wrong resolution", "--force", "--force, resized", "1600x900"])
def test_window_recover_at_the_wrong_resolution_says_so_and_sends_no_alt_enter(monkeypatch, lab, capsys, case):
    """The audit of run K: `window --recover` with the game windowed at 1920x1080 (the wrong resolution, set in the
    game's options: the owner's answer of 2026-12-01) sent Alt+Enter twice, the game going full screen and back to
    1920x1080, and said only the sizes, exit 1: nothing of the game's options, where the commands that act, which its
    help named, end at once there with no Alt+Enter (`_fit_start`). Now none either, the wrong resolution's words said,
    exit 1; "--force" tries it all the same (a window resized to that size by something else, "--force, resized", is set
    right by it, exit 0), the words said after a way back that comes back windowed at it; "1600x900" (a size not known
    so: tried, as the owner's rule of 2026-11-19 has it), its way back windowed at 1600x900 again, the words said of
    it (the game's own resolution)."""
    from gamelab.localization import service
    size = (1600, 900) if case == "1600x900" else (1920, 1080)
    game = Game(Clock(), size=size).install(monkeypatch)
    windowed = {"left": 100, "top": 50, "width": size[0], "height": size[1]}
    game.then = [dict(MONITOR), dict(BACK) if case.endswith("resized") else dict(windowed)]
    monkeypatch.setattr(service, "ServiceClient", Viewer)
    monkeypatch.setattr(cli, "_game_title", lambda: "MapleStory")
    argv = ["window", "--recover", "--force"] if case.startswith("--force") else ["window", "--recover"]
    code = cli.main(argv)
    out = capsys.readouterr().out
    words = window.wrong_resolution(size)
    if case == "the wrong resolution":
        assert code == 1 and game.plans == [], out
        assert (f"no Alt+Enter: {words} (Alt+Enter twice comes back to it; --force tries it all the same, for a window "
                "resized to it by something else)") in out, out
        return
    assert len(game.plans) == 2, out  # (full screen and back)
    if case.endswith("resized"):
        assert code == 0 and "the game's client now: 1366x768 at (2454, 107)" in out and words not in out, out
        return
    lines = out.splitlines()
    now = lines.index(f"the game's client now: {size[0]}x{size[1]} at (100, 50)")
    assert code == 1 and lines[now + 1] == words, out  # (its way back windowed at it: the game's own resolution)


def test_a_command_that_acts_started_on_a_full_screen_client_sets_it_right_and_goes_on(monkeypatch, lab, capsys):
    """23:21 on 2026-10-25: full screen at 3840x2160, and a command that acts stopped with "not calibrated at
    3840x2160 yet". Now it tries at once, and waits (said once) while that doesn't do it, START_WAIT_S at most; it goes
    on once the client is a size the eyes are for."""
    from gamelab.screen import geometry
    clock = Clock()
    game = Game(clock, full=True).install(monkeypatch)
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_game_geometry", lambda title, restore=False: geometry(*window_size.size_of(game.area)))
    monkeypatch.setattr(cli, "_calibrated", lambda size: size in ((1366, 768), (1920, 1080)))
    fix = SizeFix("MapleStory", log=cli._log, spot=NO_LD)
    cli._fit_start("MapleStory", fix)
    assert len(game.plans) == 1 and window_size.size_of(game.area) == (1366, 768)
    game.area, game.deaf = dict(MONITOR), True  # full screen again, and the game deaf to Alt+Enter
    fix.passed()
    sleeps = []
    real = clock.sleep

    back_at = [clock.now + cli.START_WAIT_S - 10]

    def sleep(s):  # the user sets it back by hand a while on
        sleeps.append(s)
        real(s)
        if clock.now >= back_at[0]:
            game.area = dict(BACK)
    clock.sleep = sleep
    capsys.readouterr()
    cli._fit_start("MapleStory", fix)  # (no exit: it waits)
    out = capsys.readouterr().out
    assert clock.now >= back_at[0] and len(game.plans) == 1 + 2 * window_size.BACK_PRESSES  # its two tries, then waits
    assert out.count("a size the eyes aren't calibrated for: waiting 180 s at most for it to be set back") == 1
    assert "going on" in out.splitlines()[-1]
    # Never set back: it ends START_WAIT_S on, as it ended at once before (with the command waiting for ever, the
    # babysitter kept the pet stopped, unfed; ended, it starts the pet again).
    game.area, back_at[0] = dict(MONITOR), 1e18
    fix.passed()
    start = clock.now
    with pytest.raises(RuntimeError, match="still 3840x2160 after 180 s"):
        cli._fit_start("MapleStory", fix)
    assert clock.now - start == pytest.approx(cli.START_WAIT_S, abs=1.5)
    game.area = dict(MONITOR)
    client.ALARM.write_text('{"time": "23:59:00"}', encoding="utf-8")
    with pytest.raises(client.LieDetectorAlarm):  # the alarm stops it, as at any such command's start
        cli._fit_start("MapleStory", fix)


@pytest.mark.parametrize("case", ["1920x1080", "1600x900, resized", "1600x900, its resolution"])
def test_a_command_that_acts_started_windowed_at_the_wrong_resolution_ends_with_no_alt_enter_more(monkeypatch, lab,
                                                                                                    case):
    """The review of f4c8b0b8: the game's native 1366x768 is the one size her eyes work at (window.CLIENT_SIZES, the
    owner's answer of 2026-12-01), and a client windowed at 1920x1080 (calibrated till then) is the wrong resolution,
    set in the game's options, which Alt+Enter twice comes back to. A command that acts started there (`hunt`, `tour`,
    `nav`, and a hunt the agent starts: agent.build.hunter_for) took it for a size Alt+Enter sets right: its two tries
    made, then its end 180 s on, "a size the eyes aren't calibrated for". Now it ends at once in the wrong resolution's
    words (window.wrong_resolution), nothing sent. Windowed at another size (1600x900 here) it's tried at once, as full
    screen is (the review of 87ef7301 found every windowed size ended at once, told to be set in the game's options,
    where Alt+Enter twice sets a window resized by something else right: the owner's rule of 2026-11-19): "resized",
    Alt+Enter twice sets it right and it goes on; "its resolution" (the try's way back windowed at it again: the game's
    own, control.window_size.FIXER's `resolution`), it ends then in its words, no try more, and at its next start at
    once. Full screen it's set right as before, one try at once; windowed after it at the wrong resolution (the game's
    kept), it ends then, in those words, no try more. The Lie Detector's alarm still stops it first."""
    from gamelab.screen import geometry
    clock = Clock()
    size = (1920, 1080) if case == "1920x1080" else (1600, 900)
    windowed = {"left": 100, "top": 50, "width": size[0], "height": size[1]}
    game = Game(clock, size=size).install(monkeypatch)
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_game_geometry", lambda title, restore=False, **kw: geometry(*window_size.size_of(
        game.client_rect(1))))
    monkeypatch.setattr(cli, "_calibrated", lambda client_size: client_size in window.CLIENT_SIZES)
    fix = SizeFix("MapleStory", log=cli._log, spot=NO_LD)
    words = window.wrong_resolution(size)
    assert words == (f"the game's resolution is {size[0]}x{size[1]}, not its native 1366x768: set it to 1366x768 in "
                     "the game's options")
    if case == "1600x900, resized":  # (Alt+Enter twice: full screen, then back at the game's own 1366x768)
        cli._fit_start("MapleStory", fix)
        assert game.taken == 2 and game.area == BACK and window_size.FIXER.resolution is None, game.plans
        return
    if case == "1600x900, its resolution":
        game.then = [dict(MONITOR), dict(windowed)]  # (the try's way back windowed at it again)
    with pytest.raises(RuntimeError) as ended:
        cli._fit_start("MapleStory", fix)
    assert str(ended.value) == words, ended.value
    if case == "1920x1080":
        assert clock.now == 1000.0 and game.plans == [] and window_size.FIXER.resolution is None
    else:  # (one try, its way back at it: the wrong resolution, no second try AGAIN_S on, no 180 s wait)
        assert game.taken == 2 and game.area == windowed and window_size.FIXER.resolution == size, game.plans
        assert clock.now - 1000.0 < window_size.AGAIN_S
        plans = len(game.plans)
        with pytest.raises(RuntimeError) as ended:  # (its next start: at once, nothing sent)
            cli._fit_start("MapleStory", SizeFix("MapleStory", log=cli._log, spot=NO_LD))
        assert str(ended.value) == words and len(game.plans) == plans
    fix, start, taken = SizeFix("MapleStory", log=cli._log, spot=NO_LD), clock.now, game.taken
    game.area, game.then = dict(MONITOR), [dict(windowed)]  # (full screen: tried at once, windowed at it after)
    with pytest.raises(RuntimeError) as ended:
        cli._fit_start("MapleStory", fix)
    assert str(ended.value) == words and game.taken == taken + 1 and game.area == windowed, game.plans
    assert clock.now - start < window_size.AGAIN_S  # (at once once it's windowed: no second try, no 180 s wait)
    tried = len(game.plans)
    client.ALARM.write_text('{"time": "23:59:00"}', encoding="utf-8")
    with pytest.raises(client.LieDetectorAlarm) as alarmed:  # (the alarm first, as at any such command's start)
        cli._fit_start("MapleStory", fix)
    assert alarmed.value.sizing is None and len(game.plans) == tried


def test_the_lie_detector_that_stops_a_starts_wait_for_its_client_says_what_size_it_had_found(monkeypatch, lab):
    """The review of S1X-start-ld: `_fit_start` looks at the alarm first at each of its passes, before it reads the
    client's size, and its alarm was taken for one come in its wait for a client set right whatever it had found
    (agent.build.SIZING: no retreat, as at a size her eyes can't read). It says what it had found (its `sizing`): None
    at its first look, before any read (the client of a size the eyes are for, here); the client's size once a look
    found it at one the eyes aren't calibrated for; None again once the fix has set it right."""
    from gamelab.screen import geometry
    clock = Clock()
    area = {"now": dict(BACK)}
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_game_geometry", lambda title, restore=False: geometry(*window_size.size_of(area["now"])))
    monkeypatch.setattr(cli, "_calibrated", lambda size: size in ((1366, 768), (1920, 1080)))
    monkeypatch.setattr(window, "find_game", lambda title: 1)  # (the window read for full screen: MONITOR is)
    monkeypatch.setattr(window, "client_rect", lambda hwnd: dict(area["now"]))
    monkeypatch.setattr(window, "full_screen", lambda hwnd, rect: rect == MONITOR)
    tries = []

    def fix(problem, wait=True):  # (a fix that sets nothing right: the game deaf to it; then one that does)
        tries.append(clock.now)
        if area.get("fixes"):
            area["now"] = dict(BACK)
            client.ALARM.write_text('{"time": "23:59:02"}', encoding="utf-8")
            return True
        return False
    client.ALARM.write_text('{"time": "23:59:00"}', encoding="utf-8")
    with pytest.raises(client.LieDetectorAlarm) as first:
        cli._fit_start("MapleStory", fix)
    assert first.value.sizing is None and tries == []
    client.ALARM.unlink()
    area["now"] = dict(MONITOR)
    real = clock.sleep

    def sleep(s):  # (the alarm up as it waits for the client set right)
        real(s)
        client.ALARM.write_text('{"time": "23:59:01"}', encoding="utf-8")
    clock.sleep = sleep
    with pytest.raises(client.LieDetectorAlarm) as found:
        cli._fit_start("MapleStory", fix)
    assert found.value.sizing == (3840, 2160) and len(tries) == 1
    client.ALARM.unlink()
    clock.sleep, area["fixes"] = real, True
    with pytest.raises(client.LieDetectorAlarm) as fixed:  # (up as the fix set it right: its next look first)
        cli._fit_start("MapleStory", fix)
    assert fixed.value.sizing is None and len(tries) == 2 and area["now"] == BACK


def test_a_starts_wait_for_its_client_and_its_restore_end_at_once_while_the_agents_hard_stop_holds(monkeypatch, lab):
    """A hunt's start (agent.build.hunter_for: _fit_start, its eyes' _game_geometry with `restore`) while the agent's
    hard stop holds every input (control.client.stop_all: the review of C23 had a build's keys go after its cut): its
    wait for a client the eyes can read ends at once (HardStopped), not after START_WAIT_S of tries refused, and a
    minimized game isn't brought back."""
    clock = Clock()
    game = Game(clock, full=True).install(monkeypatch)
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_calibrated", lambda size: size in ((1366, 768), (1920, 1080)))
    fix = SizeFix("MapleStory", log=cli._log, spot=NO_LD)
    client.stop_all("ctl stop --now")
    with pytest.raises(client.HardStopped, match=r"a hard stop \(ctl stop --now\)"):
        cli._fit_start("MapleStory", fix)
    assert clock.now == 1000.0 and game.plans == []
    fronted = []
    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    with pytest.raises(client.HardStopped):
        cli._game_geometry("MapleStory", restore=True)
    assert fronted == []


def test_a_hard_stop_come_while_a_starts_restore_brings_the_game_forward_waits_for_it_and_no_switch_follows(
        monkeypatch, lab):
    """The review of S1V-fixes: a hunt's start's restore of a minimized game (_game_geometry with `restore`:
    _fit_start's and her eyes') was asked (client.refuse_stopped), then brought the game forward with its wait
    (window.bring_to_front, FRONT_WAIT_S) outside client.while_open: `ctl stop --now` come after bring_to_front's
    own look at the gate (window.front_refused: in the agent's process the Supervisor's, which refuses it before any
    Windows call once the hard stop has come, so one come before that look was refused there), as its focus change
    was under way, or before its switch half way through the wait (asked, then made), wasn't waited for by
    `stop_all`, and the game could be restored and brought in front of the console it was typed in after `stop_all`
    had returned. As a press's (control.window_size._brought): the focus change one step with the gate
    (client.while_open: bring_to_front with no wait), which the hard stop waits for, so it comes before `stop_all`
    returns, never after; the wait outside that step (window.come_to_front), its switch through the gate's step
    again, refused once the gate is shut; and a gate shut between the start's check and that step (False from
    while_open) is the hard stop's (HardStopped), nothing brought forward. Real threads, as the press's test has
    them."""
    began, returned, changes, waits, switched = threading.Event(), threading.Event(), [], [], []
    shown = {"minimized": True}
    monkeypatch.setattr(window, "find_game", lambda title: 1)
    monkeypatch.setattr(window, "minimized", lambda hwnd: shown["minimized"])
    monkeypatch.setattr(window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})

    def bring_to_front(title, wait=0.0):  # (its ctypes calls, the GIL let go: the hard stop shut meanwhile)
        began.set()
        deadline = time.monotonic() + 5
        while client.stopped() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        changes.append((returned.wait(0.2), wait))  # (its focus change: whether `stop_all` had returned by then)
        shown["minimized"] = False  # (ShowWindow's restore)
        return False  # (not in front at once)

    def come_to_front(title, wait, through=None):  # (the wait, its switch half way made through `through`)
        waits.append((wait, through))
        if through is None:
            switched.append(title)
        else:
            through(lambda: switched.append(title))
        return False
    monkeypatch.setattr(window, "bring_to_front", bring_to_front)
    monkeypatch.setattr(window, "come_to_front", come_to_front)
    out = {}
    starter = threading.Thread(target=lambda: out.update(geo=cli._game_geometry("MapleStory", restore=True)),
                               daemon=True)
    try:
        starter.start()
        assert began.wait(5)
        said = client.stop_all("ctl stop --now")  # (the control pipe's thread, the restore's focus change under way)
        returned.set()
    finally:
        returned.set()
        starter.join(10)
    assert not starter.is_alive()
    assert changes == [(False, 0.0)], changes  # (its focus change before `stop_all` returned, with no wait in it)
    assert said is None
    assert waits == [(cli.FRONT_WAIT_S, client.while_open)] and switched == []  # (the wait's switch refused)
    assert out["geo"] == NATIVE  # (restored before the hard stop, its size read)
    shown["minimized"] = True
    with pytest.raises(client.HardStopped, match=r"a hard stop \(ctl stop --now\)"):  # (none once the gate is shut)
        cli._game_geometry("MapleStory", restore=True)
    client.resume_all()

    def shut():  # (the hard stop shut after the start's check, as its session's stop is asked, before the step)
        assert client.stop_all("ctl stop --now") is None
        return None
    with pytest.raises(client.HardStopped, match=r"a hard stop \(ctl stop --now\): nothing is sent until `ctl resume`"):
        cli._game_geometry("MapleStory", restore=True, stopped=shut)
    assert len(changes) == 1 and len(waits) == 1 and shown["minimized"]  # (nothing brought forward)


def test_a_starts_wait_its_restore_and_its_fix_end_at_its_sessions_held_stop(monkeypatch, lab):
    """The review of S1T-agent: a hunt's start (agent.build.hunter_for: _fit_start, its eyes' _game_geometry with
    `restore`, the size fix's tries) went on after `tour --loop`'s held stop, which shuts no gate (it's the hunt's
    alone): a minimized game brought back, Alt+Enter pressed. Given the session's stop (`stopped`: agent.session.Stop.
    stopping), the wait ends at its next look once it says why (StopAsked), nothing more pressed; a minimized game isn't
    brought back; the fix makes no try (its why said once) and hands refit its `stopped` for a try under way. A plain
    `ctl stop` (her park at the hunt's end the agent's own) stops none of it, nor does none given."""
    from gamelab.agent.session import Stop
    from gamelab.behavior.safety import StopAsked
    clock = Clock()
    game = Game(clock, full=True).install(monkeypatch)
    game.deaf = True  # (its Alt+Enters change nothing: the wait goes on)
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_calibrated", lambda size: size in ((1366, 768), (1920, 1080)))
    stop, said, looks = Stop(clock), [], []
    fix = SizeFix("MapleStory", log=said.append, spot=NO_LD, in_play=lambda: looks.append(clock.now) or 1.0,
                  stopped=stop.stopping)
    real_sleep, plans = clock.sleep, []

    def sleep(s):  # (the held stop asked once its first try is over, as the start waits)
        real_sleep(s)
        if game.plans and not stop.asked():
            plans.append((len(game.plans), len(looks)))
            stop.ask("`tour --loop`'s end", park=False)
    clock.sleep = sleep
    with pytest.raises(StopAsked):
        cli._fit_start("MapleStory", fix, stopped=stop.stopping)
    assert plans and (len(game.plans), len(looks)) == plans[0]  # (nothing pressed nor looked at after it)
    fix.passed()
    clock.now += 100.0
    assert fix(WRONG, wait=False) is False and (len(game.plans), len(looks)) == plans[0]  # (its picture not asked)
    assert said[-1].endswith("no Alt+Enter: stopped (`tour --loop`'s end): nothing more of the agent's own sent for it")
    tried = []
    monkeypatch.setattr(window_size, "refit", lambda *a, **kw: tried.append(kw) or window_size.Refit(
        before=(3840, 2160), why="stopped", held=True))
    stop.clear()
    fix.passed()
    clock.now += 100.0
    fix(WRONG, wait=False)
    assert tried and tried[-1]["stopped"] == stop.stopping  # (a try under way asks it before each Alt+Enter)
    fronted = []
    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    stop.ask("`tour --loop`'s end", park=False)
    with pytest.raises(StopAsked):
        cli._game_geometry("MapleStory", restore=True, stopped=stop.stopping)
    assert fronted == []
    stop.clear()
    stop.ask("ctl stop")  # (a plain `ctl stop`: her park's the agent's own, its start goes on for it)
    assert stop.stopping() is None
    monkeypatch.setattr(window, "minimized", lambda hwnd: not fronted)
    cli._game_geometry("MapleStory", restore=True, stopped=stop.stopping)
    assert fronted == ["MapleStory"]


@pytest.mark.parametrize("step", ["_fit_start", "her eyes"])
def test_a_held_stop_come_as_a_starts_restore_finds_the_window_brings_no_minimized_game_forward(monkeypatch, lab,
                                                                                               step):
    """The review of S1T-agent: a hunt's start hands its session's stop to _game_geometry from both places it calls it,
    _fit_start's wait (`stopped`, as its `**held`) and her eyes (_eyes, through _MainParts.eyes), whose `restore` brings
    a minimized game back. Each asks the stop just before, so one come inside the call, here as the window is found
    (`tour --loop` ended meanwhile), is the hand-off's alone to catch: the start ends there (StopAsked), the minimized
    game never brought forward (without it, brought forward, then RuntimeError: it didn't come back)."""
    from gamelab.agent.session import Stop
    from gamelab.behavior.safety import StopAsked
    clock = Clock()
    Game(clock, full=True).install(monkeypatch)
    monkeypatch.setattr(cli, "time", clock)
    monkeypatch.setattr(cli, "_calibrated", lambda size: size in ((1366, 768), (1920, 1080)))
    stop, fronted = Stop(clock), []

    def find_game(title):  # (the held stop come as _game_geometry looks for the window)
        if not stop.asked():
            stop.ask("`tour --loop`'s end", park=False)
        return 1
    monkeypatch.setattr(window, "find_game", find_game)
    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    with pytest.raises(StopAsked):
        if step == "_fit_start":
            cli._fit_start("MapleStory", SizeFix("MapleStory", log=cli._log, spot=NO_LD, stopped=stop.stopping),
                           stopped=stop.stopping)
        else:
            cli._MainParts().eyes(SimpleNamespace(id=1), "MapleStory", None, True, stopped=stop.stopping)
    assert fronted == [] and stop.stopping() is not None


@pytest.mark.parametrize("argv", [["hunt", "kill"], ["hunt", "clear"], ["nav", "23"], ["tour"]])
def test_the_commands_that_act_record_their_telemetry_before_their_hunter_sets_the_size_right(monkeypatch, lab, argv):
    calls = []
    monkeypatch.setattr(cli, "_record", lambda command, map_id: calls.append("record"))

    def hunter(args, **kw):
        calls.append("hunter")
        raise RuntimeError("stopped here")
    monkeypatch.setattr(cli, "_hunter", hunter)
    assert cli.main(argv) == 1 and calls == ["record", "hunter"]
    calls.clear()
    assert cli.main(["hunt", "look"]) == 1 and calls == ["hunter"]  # (sends no keys, records nothing)


# --- the perception service through the switch -----------------------------------------------------------------------

def test_the_services_frames_go_through_a_full_screen_switch_and_say_the_game_drawn_off(monkeypatch):
    """The service's frames (perception.frames.ScreenFrames) while the client goes 1366x768 -> full screen 3840x2160 ->
    1366x768, the capture failing outright once as it comes back (mss refused mid-switch: it ended the frame loop, the
    service with it): each frame says what it is, nothing is raised, and the frames after are read as before. And a
    frame the game drew at its window's corner (the frame of 23:40) is "drawn", with the window's frame known."""
    from gamelab.analysis import bench
    from gamelab.perception.frames import ScreenFrames
    state = {"area": dict(BACK), "fail": False, "picture": GOOD}
    monkeypatch.setattr(window, "find_game", lambda title: 1)
    monkeypatch.setattr(window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(window, "client_rect", lambda hwnd: dict(state["area"]))
    monkeypatch.setattr(window, "on_screen", lambda area: True)
    monkeypatch.setattr(window, "foreground_title", lambda: "MapleStory")
    monkeypatch.setattr(window, "shows", lambda hwnd, area, grid=None: True)
    monkeypatch.setattr(window, "inset", lambda hwnd, area: (18, 85))  # the window's frame at 300%

    class Screen(bench.SavedScreen):
        def shot(self, area, after=None, at=None):
            if state["fail"]:
                state["fail"] = False
                raise OSError("gdi32.GetDIBits() failed")
            desk = np.zeros((2160, 3840, 4), np.uint8)
            x, y = state["area"]["left"], state["area"]["top"]
            desk[y:y + 768, x:x + 1366] = cv2.cvtColor(state["picture"], cv2.COLOR_RGB2BGRA)
            return bench.SavedShot(desk, area)
    frames = ScreenFrames("MapleStory", grabber=Screen(), geo=NATIVE, log=lambda text: None)
    assert frames.next(time.monotonic()).visible
    state["area"] = dict(MONITOR)
    f = frames.next(time.monotonic())
    assert not f.visible and f.problem.kind == "size" and "3840x2160" in f.why
    state["area"], state["fail"] = dict(BACK), True
    f = frames.next(time.monotonic())
    assert not f.visible and f.problem.kind == "capture" and "GetDIBits" in f.why
    assert frames.next(time.monotonic()).visible  # (and the window where it was: no move said)
    state["picture"] = frame(FIXTURES / "capture" / "tree_234040_drawn.png")
    f = frames.next(time.monotonic())
    assert not f.visible and f.problem.kind == "drawn" and "(-18, -85)" in f.why


def test_a_full_ask_for_any_size_is_answered_with_the_clients_picture_while_its_size_is_wrong(monkeypatch):
    """The size fix's look for the Lie Detector and the pet's for the HUD (ServiceClient.full_frame with any_size): while
    the frames aren't fit to read for a fault Alt+Enter mends, the service answers with the client's picture as it is
    (perception.frames.glimpse), down the pipe; a plain full ask, or another fault, with why there's none."""
    from gamelab.localization import service
    from gamelab.localization.worldstate import WorldState
    from test_service import _joining, _svc
    picture = np.full((1080, 1920, 3), 7, np.uint8)
    glimpses = []
    svc = _svc(glimpse=lambda: glimpses.append(1) or picture)
    said = []
    c = _joining(svc, 1, said)
    asks = svc._take(c, ("full", 1, 10.0, True), None)
    svc._take(c, ("full", 2, 10.0), asks)
    wrong = WorldState(5, 10.2, False, why=WRONG.why, bad=WRONG)
    svc._answer_fulls(None, wrong)
    answers = {m[2]: m[3] for m in said if m[1] == "full"}
    assert answers[1]["frame"] is picture and answers[1]["bad"] is None and glimpses == [1]
    assert answers[2]["bad"] == WRONG and "frame" not in answers[2]
    said.clear()
    svc._take(c, ("full", 3, 10.0, True), None)
    hidden = Problem("window", "the game isn't in front")
    svc._answer_fulls(None, WorldState(6, 10.3, False, why=hidden.why, bad=hidden))
    assert said[0][3]["bad"] == hidden and "frame" not in said[0][3] and glimpses == [1]
    # The command's side: the picture handed over as it came.
    me = service.ServiceClient("tour", acts=False, start=False, ensure=None)

    class Pipe:
        def send(self, msg):
            assert msg[0] == "full" and msg[3] is True
            me._take(("full", msg[1], {"seq": None, "slot": None, "t": 10.4, "epoch": 0, "bad": None,
                                       "frame": picture}))
    me._conn, me.alive = Pipe(), True
    assert me.full_frame(10.0, any_size=True) is picture


@pytest.mark.skipif(sys.platform != "win32", reason="the service's pipe is a Windows named pipe")
def test_the_service_answers_a_full_ask_for_any_size_with_no_run_yet(tmp_path):
    """The service with the game full screen has no run (3840x2160 has no calibration: 23:01-23:22 on 2026-10-25, run
    0), and dropped every full ask then: the size fix's look for the Lie Detector got none ("no frame from the
    perception service within 1.0 s", three of three), and no Alt+Enter could go out from full screen. A real service
    on a pipe of the test's own, and a real client: a full ask for any size gets the client's picture, a plain one why
    there's none, at once."""
    import threading

    from gamelab.localization import service
    picture = np.full((1080, 1920, 3), 7, np.uint8)
    glimpses = []
    address = rf"\\.\pipe\gamelab-perceive-test-{os.getpid()}-norun-{time.monotonic_ns()}"
    svc = service.Service(lambda map_id, geo: None, 1, lambda: (None, size_problem((3840, 2160), NATIVE)),
                          address=address, info=tmp_path / "norun.json", log=lambda m: None,
                          glimpse=lambda: glimpses.append(1) or picture)
    serving = threading.Thread(target=svc.serve, args=(time.monotonic() + 30,), daemon=True)
    serving.start()
    me = service.ServiceClient("tour", acts=False, address=address, info=tmp_path / "norun.json", ensure=None,
                               log=lambda m: None)
    try:
        assert me.ready(10.0), me.why
        for _ in range(3):
            started = time.monotonic()
            got = me.full_frame(time.monotonic(), any_size=True)
            assert got.shape == (1080, 1920, 3) and int(got[0, 0, 0]) == 7
            assert time.monotonic() - started < 0.9
        with pytest.raises(BadLook) as e:
            me.full_frame(time.monotonic())
        assert e.value.kind == "size" and "3840x2160" in e.value.why
        assert len(glimpses) == 3
    finally:
        me.close()
        svc.stop()
        serving.join(5.0)


def test_the_pet_and_hunt_look_get_no_size_fix_and_a_command_at_1920x1080_none_on_its_looks(monkeypatch):
    """Alt+Enter sets the game's own 1366x768: the eyes of the stretched 1920x1080 window keep theirs as they are."""
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.localization import mapdata, service
    from gamelab.screen import STRETCHED
    from test_worldstate import small_map

    class Client:
        def __init__(self, name, **kw):
            self.welcome, self.why = {"pid": 1, "epoch": 1, "map": kw["map_id"]}, ""

        def ready(self, timeout):
            return True
    geo = {"geo": NATIVE}
    monkeypatch.setattr(service, "ServiceClient", Client)
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore: SimpleNamespace(log=print,
                                                                                               geo=geo["geo"]))
    monkeypatch.setattr(cli, "_fit_start", lambda title, fix: None)
    monkeypatch.setattr(mapdata, "load", lambda map_id: small_map())
    monkeypatch.setattr(hunter_mod, "Hunter", lambda eyes, keys, model, log, feed, **kw: SimpleNamespace(
        senses=SimpleNamespace(window_fix=None)))
    args = cli.build_parser().parse_args(["tour", "--loop"])
    assert isinstance(cli._hunter(args).senses.window_fix, SizeFix)
    assert cli._hunter(args, throws=False).senses.window_fix is None  # (the pet: PetWait, behavior.pet)
    assert cli._hunter(args, viewer=True).senses.window_fix is None
    geo["geo"] = STRETCHED
    assert cli._hunter(args).senses.window_fix is None
    cli._PERCEPTION.clear()


# --- whether it's full screen ----------------------------------------------------------------------------------------

def test_full_screen_is_a_client_that_is_the_whole_of_its_monitor(monkeypatch):
    import importlib.util

    from ctypes import wintypes

    from gamelab import paths
    spec = importlib.util.spec_from_file_location("window_copy", paths.REPO / "gamelab" / "window.py")
    win = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(win)  # a copy of its own: the tests' window module refuses every call

    class User32:
        def __init__(self, monitor, rect=(0, 0, 0, 0)):
            self.monitor, self.rect = monitor, rect

        def MonitorFromWindow(self, hwnd, flags):  # noqa: N802 (Windows' names)
            return 7

        def GetMonitorInfoW(self, monitor, info):  # noqa: N802
            info._obj.rcMonitor = wintypes.RECT(*self.monitor)
            return 1

        def GetWindowRect(self, hwnd, rect):  # noqa: N802
            rect._obj.left, rect._obj.top, rect._obj.right, rect._obj.bottom = self.rect
            return 1
    monkeypatch.setattr(win, "user32", User32((0, 0, 3840, 2160), rect=(2436, 22, 3838, 893)))
    assert win.full_screen(1, dict(MONITOR)) and not win.full_screen(1, dict(BACK))
    assert win.inset(1, dict(BACK)) == (18, 85)  # (23:40's: the window's frame at 300%)
    monkeypatch.setattr(win, "user32", User32((-1366, 0, 0, 768)))  # the game's own mode on a monitor to the left
    assert win.full_screen(1, {"left": -1366, "top": 0, "width": 1366, "height": 768})
