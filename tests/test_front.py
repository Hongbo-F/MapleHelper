"""Bringing the game to the front, and what holds it back (the owner's answer 2 of 2026-11-19): window.bring_to_front
does nothing while window.front_refused says why (the Lie Detector alarm's file up, whoever raised it; the agent's gate:
a hunt taken over, the hard stop, no key player up, a hunt's segment with someone at the keyboard or mouse), asked again
through its wait; window.come_to_front, the wait a lock round the focus change mustn't hold, makes its switch through
that lock; a plan the gate holds back asks the key player for no focus, and its refusal with the game behind stands her
hunt still (client.GameBehind: a LookLost) instead of ending it."""

import importlib.util
import json

import pytest

from gamelab import paths, window
from gamelab.control import client
from gamelab.perception.framecheck import LookLost


class Clock:
    """A copy of window.py's `time`: monotonic and sleep on a clock of its own, what's due run as it sleeps."""

    def __init__(self):
        self.t, self.due = 0.0, []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s
        for at, fn in [d for d in self.due if d[0] <= self.t]:
            self.due.remove((at, fn))
            fn()


def _window(monkeypatch, front: dict):
    """A copy of gamelab/window.py of its own (the tests' window module refuses every call), its user32 and kernel32
    calls kept by name with their time and nothing done, the foreground's title `front["title"]`, the game window found
    (7), its clock its own."""
    spec = importlib.util.spec_from_file_location("window_copy", paths.REPO / "gamelab" / "window.py")
    win = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(win)
    calls, clock = [], Clock()

    class User32:
        def __getattr__(self, name):
            return lambda *a: calls.append((round(clock.t, 2), name)) or 0
    monkeypatch.setattr(win, "user32", User32())
    monkeypatch.setattr(win, "kernel32", User32())
    monkeypatch.setattr(win, "find_game", lambda title: 7)
    monkeypatch.setattr(win, "foreground_title", lambda: front["title"])
    monkeypatch.setattr(win, "time", clock)
    return win, calls, clock


def test_bring_to_front_does_nothing_while_the_gate_refuses_or_the_alarm_is_up(monkeypatch):
    """Refused by this process's gate (asked with `plan` False: the agent's, Supervisor.front_refused), a gate that
    raises, or the Lie Detector alarm's file up (whoever raised it): nothing done to any window, and it says whether the
    game is in front already; neither, the game brought forward as before. Asked with `own` (a size fix's press after
    one it played: the s since its keys), the gate is told it; without, it's asked as before, `gate(plan)`."""
    front = {"title": "Notepad"}
    win, calls, _ = _window(monkeypatch, front)
    asked = []
    win.set_front_gate(lambda plan, own=None: asked.append((plan, own)) or "the hunt taken over")
    assert win.front_refused(own=8.0) == "the hunt taken over" and asked == [(False, 8.0)]
    asked.clear()
    win.set_front_gate(lambda plan: asked.append(plan) or "the hunt taken over: nothing brings the game forward")
    assert win.front_refused() == "the hunt taken over: nothing brings the game forward" and asked == [False]
    assert win.bring_to_front("game") is False and win.bring_to_front("game", wait=1.0) is False and calls == []
    front["title"] = "game"
    assert win.bring_to_front("game") is True and calls == []  # (in front already: said so, nothing done)
    win.set_front_gate(lambda plan: 1 / 0)  # (a gate that fails refuses)
    assert win.front_refused().startswith("the agent's gate failed (ZeroDivisionError")
    front["title"] = "Notepad"
    assert win.bring_to_front("game") is False and calls == []
    win.set_front_gate(None)
    paths.ALARM.write_text("{}", encoding="utf-8")  # (the Lie Detector's alarm up: the test's own file, conftest)
    assert win.front_refused() == "the Lie Detector's alarm is up" and win.bring_to_front("game") is False
    assert calls == []
    paths.ALARM.unlink()
    assert win.front_refused() is None and win.bring_to_front("game") is False
    assert {"BringWindowToTop", "SetForegroundWindow"} <= {name for _, name in calls}


@pytest.mark.parametrize("comes", ["the gate", "the alarm"])
def test_a_refusal_come_in_the_wait_ends_it_with_no_switch(monkeypatch, comes):
    """bring_to_front with a wait (window_size's 3 s, a start's restore, the agent's looks' 0.5 s): the agent's gate
    refusing from 0.2 s on (a hunt taken over), or the Lie Detector's alarm come then, ends the wait at its next look,
    False, and Windows' Alt+Tab-like switch (due at half the wait, 1.5 s) never goes; nothing refusing, it goes."""
    front = {"title": "Notepad"}
    win, calls, clock = _window(monkeypatch, front)
    if comes == "the gate":
        clock.due.append((0.2, lambda: win.set_front_gate(lambda plan: "the hunt taken over")))
    else:
        clock.due.append((0.2, lambda: paths.ALARM.write_text("{}", encoding="utf-8")))
    assert win.bring_to_front("game", wait=3.0) is False
    assert "SwitchToThisWindow" not in [name for _, name in calls] and clock.t < 0.3
    win.set_front_gate(None)
    paths.ALARM.unlink(missing_ok=True)
    calls.clear()
    clock.t = 0.0
    assert win.bring_to_front("game", wait=3.0) is False
    assert [(t, name) for t, name in calls if name == "SwitchToThisWindow"] == [(1.5, "SwitchToThisWindow")]


def test_the_wait_after_a_bring_forward_switches_through_the_hard_stops_gate_and_ends_where_it_refuses(monkeypatch):
    """come_to_front (the perception client's wait after its focus change, outside the hard stop's lock: a hard stop
    never waits on it): Windows' switch at half the wait, made through `through` (control.client.while_open: the hard
    stop's check and the switch one step); `through` refusing (the hard stop shut meanwhile), no switch, the wait over
    at once; the gate refusing in the wait, no switch either; the game come meanwhile, True with no switch."""
    front = {"title": "Notepad"}
    win, calls, clock = _window(monkeypatch, front)
    through = []

    def open_(act):
        through.append(round(clock.t, 2))
        act()
        return True
    assert win.come_to_front("game", 0.5, through=open_) is False and clock.t >= 0.5
    switched = [(t, name) for t, name in calls if name == "SwitchToThisWindow"]
    assert through == [0.25] and switched == [(0.25, "SwitchToThisWindow")]
    calls.clear()
    clock.t = 0.0
    assert win.come_to_front("game", 0.5, through=lambda act: False) is False  # (the hard stop's gate shut)
    assert calls == [] and clock.t == pytest.approx(0.25)
    clock.t = 0.0
    clock.due.append((0.1, lambda: win.set_front_gate(lambda plan: "the hunt taken over")))
    assert win.come_to_front("game", 0.5, through=open_) is False and calls == [] and clock.t < 0.2
    win.set_front_gate(None)
    clock.t = 0.0
    clock.due.append((0.1, lambda: front.update(title="game")))
    assert win.come_to_front("game", 0.5, through=open_) is True and calls == []


def test_a_plan_the_gate_holds_back_asks_no_focus_and_its_refusal_with_the_game_behind_stands_her_still(tmp_path,
                                                                                                       monkeypatch):
    """client.send asks the gate for a plan's `focus` (window.front_refused(plan=True)): held back, the plan asks the
    player for none, and the player's refusal of it with another window in front ("game not in front", nothing sent)
    is GameBehind, a LookLost (her hunt stands still: Hunt.run, Navigator.go) as well as a PlayerError; asked for and
    not held back, the same refusal is a PlayerError alone, as before. Her retreat's plans ask for none either way, and
    the gate isn't asked for a plan that asks no focus (the Lie Detector's kinds: rule 3's plans go as they did)."""
    monkeypatch.setattr(client, "INBOX", tmp_path / "inbox")
    monkeypatch.setattr(client, "OUTBOX", tmp_path / "outbox")
    client.OUTBOX.mkdir(parents=True)
    refusal = {"error": "game not in front (foreground: 'Notepad')"}

    def refused(pid):
        (client.OUTBOX / f"{pid}.json").write_text(json.dumps(refusal), encoding="utf-8")
        return client.wait(pid, timeout=1.0)
    asked = []
    window.set_front_gate(lambda plan: asked.append(plan) or ("a hunt's segment runs" if plan else None))
    pid = client.send([[0, "left", "down"]], name="flow")
    assert json.loads((client.INBOX / f"{pid}.json").read_text())["focus"] is False and asked == [True]
    with pytest.raises(LookLost) as lost:
        refused(pid)
    assert isinstance(lost.value, client.GameBehind) and isinstance(lost.value, client.PlayerError)
    assert lost.value.problem.kind == "window" and lost.value.why == refusal["error"] and not client._HELD_BACK
    pid = client.send([[0, "left", "down"]], name="flow", focus=False)  # (no focus asked: the gate isn't asked)
    assert asked == [True]
    with pytest.raises(client.PlayerError) as failed:
        refused(pid)
    assert not isinstance(failed.value, LookLost)
    window.set_front_gate(None)
    pid = client.send([[0, "left", "down"]], name="flow")
    assert json.loads((client.INBOX / f"{pid}.json").read_text())["focus"] is True
    with pytest.raises(client.PlayerError) as failed:
        refused(pid)
    assert not isinstance(failed.value, LookLost)
    pid = client.send([[0, "left", "down"]], name="retreat", kind=client.RETREAT)
    assert json.loads((client.INBOX / f"{pid}.json").read_text())["focus"] is False
    window.set_front_gate(lambda plan: "held")
    pid = client.send([[0, "left", "down"]], name="flow")
    assert pid in client._HELD_BACK and client.cancel(pid) and pid not in client._HELD_BACK  # (withdrawn: let go)
