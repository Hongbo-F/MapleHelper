"""A stop that parks and a guard between hunts (behavior.guard; behavior.retreat.park_place; behavior.safety.StopAsked),
her potions and her death on the phone (behavior.vitals). The user, 2026-11-05: "you should build both, but the platform
picking should be dynamically chosen based on the current map"."""

import json
import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from gamelab.agent.ports import LivePorts
from gamelab.agent.supervisor import FnActivity, Supervisor
from gamelab.attack import danger
from gamelab.behavior import guard as g
from gamelab.behavior import retreat, vitals as v
from gamelab.behavior.guard import (ALERT, BACK_S, BLIND_S, EPISODE_S, HAND_S, OFF, ON, PARK_AGAIN_S, PARK_MOST, Guard, Pass,
                                    Seen)
from gamelab.behavior.retreat import Place, Retreat, park_place
from gamelab.behavior.safety import HuntStop, StopAsked
from gamelab.behavior.vitals import AGAIN_S, DEAD_S, MP_OUT_S, Vitals
from gamelab.control import client
from gamelab.localization import mapdata
from gamelab.motion.route import Planner
from gamelab.sim import fakes, scenarios

from gamelab.control.actions import Actions
from gamelab.control.timeline import SIM_KEYS_PET

from test_sim import tree

TREE = scenarios.TREE
NO_INPUT_S = 1e6  # s since Windows' last input when nobody's touched the PC for days (window.last_input_age's None is
                  # "it can't be told")


def tree_keys():
    return SIM_KEYS_PET


class Now:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _guard(t=1000.0, note_done=None):
    """A Guard on a clock of the test's (`now`), its pushes and parks kept; `note_done` its note's end (the agent's
    drops its park wanted: GuardFeature._note_done)."""
    now, pushes, parks = Now(t), [], []
    return Guard(lambda title, text, critical: pushes.append((title, text, critical)), lambda: parks.append(now.t),
                 log=lambda m: None, clock=now, note_done=note_done), now, pushes, parks


# --- the guard's decisions ---------------------------------------------------------------------------------------------

def test_touched_with_the_game_in_front_and_the_player_up_she_parks_once_and_a_critical_alert_says_so():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, hp="HP 900 of 1244")) == "park" and parks == [1000.0]
    assert [(t, c) for t, _, c in pushes] == [("Parking her", True)] and "HP 900 of 1244" in pushes[0][1]
    now.t += 1
    assert gd.act(Seen()) is None and parks == [1000.0]  # nothing new: nothing


def test_nothing_setting_it_off_nothing_happens():
    gd, _, pushes, parks = _guard()
    assert gd.act(Seen()) is None and not pushes and not parks and gd.state == {}


def test_her_hp_under_the_stop_rule_sets_it_off_untouched_too():
    gd, _, pushes, parks = _guard()
    assert gd.act(Seen(low=True)) == "park" and "stop rule" in pushes[0][1]


def test_dead_nothing_is_sent_and_alive_it_is_set_off_afresh():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, dead=True)) is None and not parks and not pushes
    now.t += 500
    assert gd.act(Seen(touched=True)) == "park"


def test_the_lie_detector_up_no_moves_nothing_lost():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, alarm=True)) is None and not parks and not pushes
    assert gd.state["pending"]  # (it may be wanted once the alarm's over)
    now.t += 1
    assert gd.act(Seen()) == "park"


def test_played_by_hand_she_is_left_alone_and_only_the_stop_rule_is_told_once():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, by_hand=True)) is None and not pushes and not parks
    assert gd.act(Seen(low=True, by_hand=True)) is None and not parks
    assert [t for t, _, _ in pushes] == ["HP low"] and "no moves" in pushes[0][1]
    now.t += 1
    assert gd.act(Seen(low=True, by_hand=True)) is None and len(pushes) == 1
    now.t += 1
    assert gd.act(Seen(by_hand=True)) is None and not parks


def test_game_not_in_front_one_alert_and_she_parks_at_its_return():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, front=False)) is None and not parks
    assert [t for t, _, _ in pushes] == ["She can't park yet"] and "isn't in front" in pushes[0][1]
    now.t += 30
    assert gd.act(Seen(touched=True, front=False)) is None and len(pushes) == 1
    now.t += 30
    assert gd.act(Seen(front=True)) == "park" and parks


def test_the_lie_detectors_pass_dialog_up_one_alert_and_she_parks_once_its_closed():
    """The owner's answer 2 of 2026-11-24's second round ("you can not move her if the 'successfully passed' dialog is
    still up"): with the Lie Detector's pass dialog up (the agent's: Pass's `dialog`), no park, the episode kept, one
    "She can't park yet" saying so, as with the game not in front; once it's closed, she parks."""
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, dialog=True)) is None and not parks and gd.state["pending"]
    assert [t for t, _, _ in pushes] == ["She can't park yet"] and "pass dialog is up" in pushes[0][1]
    now.t += 30
    assert gd.act(Seen(touched=True, dialog=True)) is None and len(pushes) == 1 and not parks
    assert gd.act(Seen()) == "park" and parks


def test_a_pass_holds_her_park_while_the_agent_says_the_pass_dialog_is_up(monkeypatch):
    """A pass's `dialog()` (the agent's: Supervisor.pass_dialog_up, the perception service's look) asked once something
    has set it off: up, no park; down, she parks. A Pass given none never holds for it."""
    gd, now, pushes, parks = _guard()
    monkeypatch.setattr(client, "alarm_up", lambda: False)
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(g, "running_hunt", lambda: None)
    monkeypatch.setattr(g.window, "foreground_title", lambda: "game")
    monkeypatch.setattr(g.window, "last_input_age", lambda: NO_INPUT_S)
    up = [True]
    p = Pass(gd, lambda: _state(hp=0.1), lambda st: True, "game", Vitals(), dialog=lambda: up[0])
    assert p.tick() is None and p.tick() is None and not parks  # (low twice: set off, held)
    assert [t for t, _, _ in pushes] == ["She can't park yet"]
    up[0] = False
    assert p.tick() == "park"
    gd, now, pushes, parks = _guard()
    p = Pass(gd, lambda: _state(hp=0.1), lambda st: True, "game", Vitals())
    assert p.tick() is None and p.tick() == "park"


def test_the_agents_own_lie_detector_clicks_are_its_log_s_played_lie_plans(tmp_path):
    """behavior.guard.player_lie_clicks: the key player's played Lie Detector clicks of the agent's own (a lie_ok,
    lie_answer or lie_cursor plan's 'ran <id>: ok' line, control.client's ids naming them), oldest first, each by its
    whole-second stamp dated across midnight, with when its line was written where that's known (None here: a line
    after it); one refused (its error said) or any other plan isn't one; none, or no log: []."""
    import os
    log = tmp_path / "player.log"
    log.write_text("23:59:50 ran 235950_lie_answer_0a1b2c3d: ok\n"
                   "23:59:58 ran 235958_lie_ok_0a1b2c3e: Lie Detector on screen: no input goes any more\n"
                   "23:59:59 ran 235959_flow_f4070a0b: ok\n00:00:01 player waiting\n", encoding="utf-8")
    at = datetime(2026, 11, 6, 0, 0, 5).timestamp()
    os.utime(log, (at - 4.0, at - 4.0))  # (its last line written then)
    assert g.player_lie_clicks(at, log) == [(datetime(2026, 11, 5, 23, 59, 50).timestamp(), None)]
    with log.open("a", encoding="utf-8") as f:
        f.write("00:00:03 ran 000003_lie_ok_0a1b2c3f: ok\n00:00:04 ran 000004_lie_cursor_0a1b2c40: ok\n")
    os.utime(log, (at - 0.6, at - 0.6))  # (00:00:04.4)
    assert g.player_lie_clicks(at, log) == [(datetime(2026, 11, 5, 23, 59, 50).timestamp(), None),
                                            (datetime(2026, 11, 6, 0, 0, 3).timestamp(), None),
                                            (datetime(2026, 11, 6, 0, 0, 4).timestamp(), at - 0.6)]
    assert g.player_last_key(at, log) == datetime(2026, 11, 6, 0, 0, 4).timestamp()
    log.write_text("00:00:03 ran 000003_flow_lie_okay: ok\n", encoding="utf-8")
    assert g.player_lie_clicks(at, log) == [] and g.player_lie_clicks(at, tmp_path / "none") == []


def test_a_lie_detector_click_s_line_is_timed_by_the_log_s_last_write_only_as_its_last_line(tmp_path):
    """(the review of S1Z-ld-dialog's fixes) A `ctl stop --quit`'s quiet rule took any input within a second of a click
    line's whole-second stamp for the click, so a touch of the person's right after the Violetta watcher's OK click, in
    the tick it was played in, hid the click and was taken for it. Each click now carries when its line was written,
    to the fraction, where that's known: the log's last line's is the file's last write (the plan over, the click a
    moment before it); one with a line after it, or the log's last write not in its line's second (the file touched
    since), or past `now` (another clock's: a test's), None (not known: an input then is someone's)."""
    import os
    log = tmp_path / "player.log"
    now = datetime(2026, 11, 6, 12, 0, 10).timestamp()
    log.write_text("12:00:05 ran 120005_lie_ok_0a1b2c3d: ok\n", encoding="utf-8")
    written = datetime(2026, 11, 6, 12, 0, 5, 50000).timestamp()
    os.utime(log, (written, written))
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 6, 12, 0, 5).timestamp(), written)]
    touched = written + 3.0  # (the file's time well past its last line's second)
    os.utime(log, (touched, touched))
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 6, 12, 0, 5).timestamp(), None)]
    os.utime(log, (now + 60.0, now + 60.0))  # (another clock's)
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 6, 12, 0, 5).timestamp(), None)]
    with log.open("a", encoding="utf-8") as f:
        f.write("12:00:06 Lie Detector recording over\n")
    os.utime(log, (written + 1.0, written + 1.0))
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 6, 12, 0, 5).timestamp(), None)]


def test_a_lie_detector_click_of_a_day_before_is_dated_so_by_the_log_s_last_write(tmp_path):
    """(the review of S1Z-ld-dialog) The player's log's stamps are time-only: a lie_ok line of a day before still in its
    tail (an idle player writes little), its time of day 4 s before now's, was read as 4 s ago, and a person's input
    then taken for the agent's own click. Its lines are dated by the log's last write (its file's modification time),
    each before the one after it: the day-old line, the log's last, is a day old; one followed by today's lines (a
    player started again since, say) is too; a thread's line stamped a second before the one before it is of the same
    day (DAY_RACE_S)."""
    import os
    log = tmp_path / "player.log"
    now = datetime(2026, 11, 6, 12, 0, 10).timestamp()
    log.write_text("12:00:06 ran 120006_lie_ok_0a1b2c3d: ok\n", encoding="utf-8")
    yesterday = datetime(2026, 11, 5, 12, 0, 6, 300000).timestamp()
    os.utime(log, (yesterday, yesterday))  # (written then, nothing since)
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 5, 12, 0, 6).timestamp(), yesterday)]
    with log.open("a", encoding="utf-8") as f:
        f.write("09:00:00 player started\n11:59:59 ran 115959_lie_ok_0a1b2c3e: ok\n11:59:58 ran 115958_flow_0a: ok\n")
    os.utime(log, (now - 5.0, now - 5.0))
    assert g.player_lie_clicks(now, log) == [(datetime(2026, 11, 5, 12, 0, 6).timestamp(), None),
                                             (datetime(2026, 11, 6, 11, 59, 59).timestamp(), None)]


def test_the_player_down_one_alert_it_is_never_started_and_she_parks_once_it_is_up():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, player=False)) is None and not parks
    assert "player isn't running" in pushes[0][1]
    now.t += 5
    assert gd.act(Seen(player=False)) is None and len(pushes) == 1
    assert gd.act(Seen(player=True)) == "park"


def test_a_park_that_fails_waits_its_cool_down_and_gives_up_with_one_alert():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True)) == "park"
    now.t += PARK_AGAIN_S - 1
    assert gd.act(Seen(touched=True)) is None
    for _ in range(PARK_MOST - 1):
        now.t += PARK_AGAIN_S
        assert gd.act(Seen(touched=True)) == "park"
    now.t += PARK_AGAIN_S
    assert gd.act(Seen(touched=True)) is None and len(parks) == PARK_MOST
    assert pushes[-1][0] == "She can't park"
    now.t += PARK_AGAIN_S
    assert gd.act(Seen(touched=True)) is None and len(parks) == PARK_MOST and len(pushes) == 2


def test_nothing_false_a_second_after_the_last_park_starts():
    gd, now, pushes, parks = _guard()
    for _ in range(PARK_MOST):
        assert gd.act(Seen(touched=True)) == "park"
        now.t += PARK_AGAIN_S
    now.t -= PARK_AGAIN_S - 1
    assert gd.act(Seen(touched=True)) is None and [t for t, _, _ in pushes] == ["Parking her"]


def test_a_park_still_wanted_outlasts_the_episode_however_long_the_game_is_away():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, front=False)) is None
    now.t += EPISODE_S * 10
    assert gd.act(Seen(front=False)) is None and gd.state["pending"] and len(pushes) == 1
    now.t += 1
    assert gd.act(Seen()) == "park"


def test_she_waits_while_the_game_is_only_just_back():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True, held=True)) is None and not parks and gd.state["pending"]
    now.t += 1
    assert gd.act(Seen()) == "park"


def test_a_stops_note_alone_is_told_as_a_regular_push_a_hunt_that_died_as_a_critical_one():
    gd, _, pushes, _ = _guard()
    gd.act(Seen(note="`stop`", front=False))
    assert pushes[-1][0] == "She can't park yet" and not pushes[-1][2]
    gd, _, pushes, _ = _guard()
    gd.state = {}
    gd.act(Seen(note="`tour` ended without parking her", urgent=True, front=False))
    assert pushes[-1][2] and "`tour` ended" in pushes[-1][1]


def test_dead_a_note_is_over():
    done = []
    gd, _, _, parks = _guard(note_done=lambda: done.append("over"))
    assert gd.act(Seen(note="`stop`", dead=True)) is None and done == ["over"] and not parks


def test_an_episode_ends_and_the_next_is_told_afresh():
    gd, now, pushes, parks = _guard()
    gd.act(Seen(touched=True))
    now.t += EPISODE_S
    assert gd.act(Seen()) is None and gd.state.get("episode") is None
    now.t += 1
    assert gd.act(Seen(touched=True)) == "park" and len(pushes) == 2


def test_off_nothing_and_alert_only_the_push_and_no_moves():
    gd, now, pushes, parks = _guard()
    assert gd.act(Seen(touched=True), OFF) is None and not pushes and gd.state == {}
    assert gd.act(Seen(touched=True), ALERT) == "alert" and not parks
    assert "alert only" in pushes[0][1]
    now.t += 1
    assert gd.act(Seen(touched=True), ALERT) is None and len(pushes) == 1


def test_a_stops_note_parks_her_even_untouched_and_played_by_hand_it_is_over():
    done = []
    gd, now, pushes, parks = _guard(note_done=lambda: done.append("over"))
    assert gd.act(Seen(note="`stop`")) == "park" and not pushes[-1][2] and not done  # (the user asked: a regular push)
    now.t += PARK_AGAIN_S
    assert gd.act(Seen(note="`stop`", by_hand=True)) is None and done == ["over"] and len(parks) == 1


# --- played by hand: Windows' last input, against the player's own keys ------------------------------------------------

class Hands:
    """A pass of the guard with a clock, the game's window and Windows' last input in the test's hands; its note
    (`note`: the agent's park wanted, {} for none, over when the guard says so) and how her last park came out
    (`parked`: (its wall time, there, in words); None: none), as the agent's GuardFeature hands them to its Pass."""

    def __init__(self, monkeypatch, tmp_path, state=None):
        self.note, self.parked = {}, None
        self.gd, self.now, self.pushes, self.parks = _guard(100000.0, note_done=lambda: setattr(self, "note", {}))
        self.foreground, self.input_at, self.state = "game", self.now.t - 1000.0, state or _state()
        self.log = tmp_path / "player.log"
        self.log.write_text("", encoding="utf-8")
        monkeypatch.setattr(client, "alarm_up", lambda: False)
        monkeypatch.setattr(client, "player_up", lambda: True)
        monkeypatch.setattr(g.window, "foreground_title", lambda: self.foreground)
        monkeypatch.setattr(g.window, "last_input_age", lambda: self.now.t - self.input_at)
        monkeypatch.setattr(g.paths, "PLAYER_LOG", self.log)
        self.p = Pass(self.gd, lambda: self.state, lambda st: st.hp < 0.2, "game", Vitals(), note=lambda: self.note,
                      parked=self._parked)

    def _parked(self, since):
        """How her last park came out since wall time `since`, as the agent's last outcome tells it."""
        if self.parked is None or self.parked[0] < since:
            return None
        return self.parked[1:]

    def player_key(self):
        """A key of the player's, now: Windows' last input moves, and its log has the plan (whole seconds)."""
        self.input_at = self.now.t
        self.log.write_text(time.strftime("%H:%M:%S", time.localtime(self.now.t)) + " ran 1_pet_food_ab: ok\n", encoding="utf-8")

    def run(self, seconds):
        """A pass a second; the first 'park' or None."""
        for _ in range(int(seconds)):
            self.now.t += 1.0
            if self.p.tick() == "park":
                return "park"
        return None

    def touch(self):
        self.now.t += 1.0
        self.state = _state(told=self.now.t)
        return self.p.tick()

    def touched_twice(self):
        self.state = _state(told=1.0)
        self.p.tick()
        self.touch()
        return self.touch()


def test_a_key_played_by_hand_counts_for_its_time_and_the_players_own_keys_dont(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path)
    h.run(1)
    h.player_key()
    h.run(1)
    assert h.touched_twice() == "park"  # (the player's key: nobody's playing)
    h = Hands(monkeypatch, tmp_path)
    h.run(1)
    h.input_at = h.now.t
    h.run(1)
    assert h.touched_twice() is None and not h.parks  # (a hand)
    h.run(HAND_S + 1)
    assert not h.parks and h.p.played_at
    assert h.touched_twice() == "park"  # (over HAND_S ago)


def test_the_pets_food_tap_after_a_key_doesnt_hide_it(monkeypatch, tmp_path):
    # (review, 2026-11-05: a key 8 s ago, a tap 3 s ago, and two touches parked her against whoever was playing)
    h = Hands(monkeypatch, tmp_path)
    h.run(1)
    h.input_at = h.now.t
    h.run(5)
    h.player_key()
    h.run(3)
    assert h.touched_twice() is None and not h.parks


def test_her_input_not_told_is_not_known_and_its_park_waits_for_it(monkeypatch, tmp_path):
    """Windows not telling her last input (window.last_input_age None: GetLastInputInfo failing) tells nothing of who
    plays her: Pass.hands is None, not known (not False: nobody), and its park waits at each pass (held: no move while
    it can't tell), the episode kept, nothing pushed; told again, she parks. Input of theirs within HAND_S seen before
    it stays known. (It counted as nobody playing her: the park went at once.)"""
    h = Hands(monkeypatch, tmp_path)
    told = SimpleNamespace(on=False)
    monkeypatch.setattr(g.window, "last_input_age", lambda: h.now.t - h.input_at if told.on else None)
    h.run(1)
    assert h.p.hands(h.now.t) is None
    assert h.touched_twice() is None and h.run(5) is None and not h.parks and not h.pushes
    assert h.gd.state.get("pending")
    told.on = True
    assert h.run(1) == "park"
    h = Hands(monkeypatch, tmp_path)
    monkeypatch.setattr(g.window, "last_input_age", lambda: h.now.t - h.input_at if told.on else None)
    h.run(1)
    h.input_at = h.now.t
    h.run(1)
    told.on = False
    assert h.p.hands(h.now.t) is True


def test_input_with_the_game_behind_isnt_playing_her(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path)
    h.foreground = "work"
    h.run(1)
    for _ in range(5):
        h.input_at = h.now.t
        h.run(1)
    assert h.p.played_at == 0.0


def test_the_click_that_brings_the_game_back_isnt_playing_her_and_a_stops_note_parks_her(monkeypatch, tmp_path):
    # (both reviews, 2026-11-05: the game only comes back by a person's click, which read as playing: the note was dropped)
    h = Hands(monkeypatch, tmp_path)
    h.foreground = "work"
    h.note = {"why": "`stop`"}
    assert h.run(120) is None and [t for t, _, _ in h.pushes] == ["She can't park yet"]
    h.foreground = "game"
    h.input_at = h.now.t + 1.0  # (the click)
    back = h.now.t
    assert h.run(2 * BACK_S - 1) is None and not h.parks and h.note  # (held, for whoever's come to play)
    assert h.run(2) == "park" and h.now.t - back <= 2 * BACK_S + 1


def test_touched_while_away_she_parks_at_the_games_return_after_the_click(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path)
    h.touched_twice()  # (the park's first: the game in front)
    h.parks.clear()
    h.foreground = "work"
    h.now.t += PARK_AGAIN_S
    h.touch()
    h.touch()
    assert h.run(EPISODE_S * 2) is None and not h.parks and h.gd.state["pending"]
    h.foreground = "game"
    h.input_at = h.now.t + 1.0
    assert h.run(2 * BACK_S + 1) == "park"


def test_back_and_playing_she_is_left_alone_and_the_note_is_over(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path)
    h.foreground = "work"
    h.note = {"why": "`stop`"}
    h.run(30)
    h.foreground = "game"
    for _ in range(int(3 * BACK_S)):  # (a key a second from the click on)
        h.input_at = h.now.t + 1.0
        assert h.run(1) is None
    assert not h.parks and not h.note


def test_known_parked_her_hp_low_alone_parks_her_no_more(monkeypatch, tmp_path):
    # (both reviews: after a safety stop with her potions out, three no-op parks and a false "She can't park")
    h = Hands(monkeypatch, tmp_path, _state(hp=0.1))
    h.parked = (h.now.t, True, "parked on a rope")
    assert h.run(PARK_AGAIN_S * 2) is None and not h.parks and not h.pushes
    h.state = _state(hp=0.1, told=1.0)
    h.p.tick()
    assert h.touch() is None
    assert h.touch() == "park"  # (touched there: it's no safe place after all)


def test_not_known_parked_her_hp_low_parks_her_and_a_park_that_failed_counts_for_nothing(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path, _state(hp=0.1))
    h.parked = (h.now.t, False, "not parked")
    assert h.run(3) == "park"
    h = Hands(monkeypatch, tmp_path, _state(hp=0.1))
    h.parked = (h.now.t, True, "parked")
    h.run(1)
    h.input_at = h.now.t  # (played since: no longer known)
    assert h.run(HAND_S) is None and [t for t, _, _ in h.pushes] == ["HP low"]
    assert h.run(3) == "park"


# --- no state ---------------------------------------------------------------------------------------------------------

def test_no_usable_state_for_minutes_one_regular_push_unless_shes_known_parked(monkeypatch, tmp_path):
    h = Hands(monkeypatch, tmp_path)
    h.state, h.foreground = None, "work"
    assert h.run(BLIND_S - 2) is None and not h.pushes
    h.run(4 + 600)
    assert [(t, c) for t, _, c in h.pushes] == [("The guard can't see her", False)] and "isn't in front" in h.pushes[0][1]
    h.state = _state()
    h.run(1)
    h.state = None
    h.run(BLIND_S + 2)
    assert len(h.pushes) == 2  # (back, and blind again)
    h = Hands(monkeypatch, tmp_path)
    h.state, h.foreground = None, "work"
    h.parked = (h.now.t, True, "parked")
    h.run(BLIND_S + 60)
    assert not h.pushes


def test_the_players_last_key_is_its_logs_last_plan_time_only_stamps_across_midnight(tmp_path):
    log = tmp_path / "player.log"
    log.write_text("23:59:58 ran 235958_flow_0520: ok\n23:59:59 spliced 235959_flow_f407 -> x at 784 ms\n"
                   "00:00:01 player waiting\n", encoding="utf-8")
    at = datetime(2026, 11, 6, 0, 0, 5).timestamp()
    assert g.player_last_key(at, log) == datetime(2026, 11, 5, 23, 59, 59).timestamp()
    assert g.player_last_key(datetime(2026, 11, 5, 23, 59, 59).timestamp() + 2, log) == datetime(2026, 11, 5, 23, 59, 59).timestamp()
    log.write_text("no plan\n", encoding="utf-8")
    assert g.player_last_key(at, log) is None
    assert g.player_last_key(at, tmp_path / "none") is None


# --- a pass: perception's newest state alone ---------------------------------------------------------------------------

def _state(hp=0.9, mp=0.5, hp_of=None, told=None, crowded=False):
    touch = None if told is None else {"told": told, "crowded": crowded}
    return SimpleNamespace(hp=hp, mp=mp, hp_of=hp_of, touch=touch)


def test_a_pass_tells_a_new_touch_from_an_old_one_and_not_one_crowded(monkeypatch):
    gd, now, pushes, parks = _guard()
    monkeypatch.setattr(client, "alarm_up", lambda: False)
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(g, "running_hunt", lambda: None)
    monkeypatch.setattr(g.window, "foreground_title", lambda: "game")
    monkeypatch.setattr(g.window, "last_input_age", lambda: NO_INPUT_S)
    states = [_state(told=5.0), _state(told=5.0), _state(told=6.0, crowded=True), _state(told=7.0), _state(told=47.0),
              _state(told=50.0)]
    p = Pass(gd, lambda: states.pop(0), lambda st: False, "game", Vitals())
    assert p.tick() is None and p.tick() is None and p.tick() is None and not parks  # (from before it; the same; crowded)
    assert p.tick() is None and p.tick() is None and not parks  # (lone popups: over 30 s apart)
    assert p.tick() == "park"


def test_a_pass_needs_her_hp_low_twice_and_with_no_state_it_says_nothing(monkeypatch):
    gd, now, pushes, parks = _guard()
    monkeypatch.setattr(client, "alarm_up", lambda: False)
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(g, "running_hunt", lambda: None)
    monkeypatch.setattr(g.window, "foreground_title", lambda: "game")
    monkeypatch.setattr(g.window, "last_input_age", lambda: NO_INPUT_S)
    states = [None, _state(hp=0.1), _state(hp=0.9), _state(hp=0.1), _state(hp=0.1)]
    p = Pass(gd, lambda: states.pop(0), lambda st: st.hp < 0.2, "game", Vitals())
    assert [p.tick() for _ in range(4)] == [None, None, None, None] and not parks
    assert p.tick() == "park"


def test_a_pass_reads_the_switch_each_time_and_a_hunt_running_holds_it(monkeypatch):
    gd, now, pushes, parks = _guard()
    monkeypatch.setattr(client, "alarm_up", lambda: False)
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(g.window, "foreground_title", lambda: "game")
    monkeypatch.setattr(g.window, "last_input_age", lambda: NO_INPUT_S)
    p = Pass(gd, lambda: _state(hp=0.1), lambda st: True, "game", Vitals())
    monkeypatch.setattr(g, "MODE_OF", lambda: "off")
    assert g.read_mode() == OFF and p.tick() is None and p.lows == 0
    monkeypatch.setattr(g, "MODE_OF", lambda: "alert")
    assert g.read_mode() == ALERT
    monkeypatch.setattr(g, "MODE_OF", None)
    assert g.read_mode() == ON
    monkeypatch.setattr(g, "running_hunt", lambda: {"pid": 1, "command": "tour"})
    assert p.tick() is None and p.tick() is None and not parks
    monkeypatch.setattr(g, "running_hunt", lambda: None)
    assert p.tick() == "park"


# --- a stop asked (`stop` is `ctl stop`'s alias: its own tests are test_supervisor's and test_agent_control's) ---------

def test_a_stop_asked_goes_to_the_parks_place_pages_nobody_and_says_how_it_came_out(monkeypatch):
    """A stop asked of a hunt (its hunter's stop_asked: a session's Stop, `ctl stop`'s; StopAsked at its next look,
    Hunter._stop_asked, the hunter stoppable as run_once makes it; gamelab.agent's Supervisor, its ports all well): her
    retreat to a park's place, nobody paged, how it came out kept (its last_outcome, no park wanted) and handed to
    whoever is told (on_outcome, as the guard's `parked` has it: the row it goes by, in place of lab/parked.json), for
    the stop."""
    from gamelab.agent.session import Stop
    from gamelab.behavior.hunter import Hunter
    from test_supervisor import Ports
    said, went, told, looked = [], [], [], []
    h, stop = Hunter.__new__(Hunter), Stop()  # (her hunter's own stop read, a session's Stop its stop_asked)
    h.log, h.retreating, h.stop_asked = said.append, False, stop.asked

    def away(hunter, seen, why, log=None, rng=None, *, before_play=None):
        went.append(why)
        out = Retreat(0.0, Place(27, None, "a safe platform", 3.0), "arrived", 4.0, (27, 80.0))
        return out
    monkeypatch.setattr(retreat, "away", away)

    def asked():  # (her hunt: a look with none asked, then `ctl stop` asked and her next look)
        h._stop_asked()
        looked.append("none asked")
        stop.ask("ctl stop")
        h._stop_asked()
        raise AssertionError("her hunter's look raised no stop")
    ports = Ports()
    sup = Supervisor(ports, on_outcome=lambda outcome, by: told.append((outcome, by)))
    with pytest.raises(StopAsked):  # (a hunting command's end: gamelab.agent's)
        sup.run_once(FnActivity("tour", h, asked))
    assert looked == ["none asked"]  # (raised by the stop asked, not before it)
    assert went[0].park and went[0].seconds == retreat.PARK_S and went[0].event == "Stop asked" and not ports.pages
    assert sup.last_outcome.said() == "parked on platform 27 (a safe platform), 4.0 s on" and sup.wanted_park is None
    [(row, by)] = told
    assert row is sup.last_outcome and row.there and by == "`ctl stop`"
    assert row.said() == "parked on platform 27 (a safe platform), 4.0 s on"


def _raises(error: BaseException):
    """An activity's body that ends by raising `error`."""
    def fn():
        raise error
    return fn


def test_a_stop_asked_with_the_game_away_ends_with_a_note_and_no_retreat(monkeypatch):
    """A stop for later (the game away): no retreat, a park wanted (the Supervisor's: the guard's note, in place of
    lab/park_note.json), and the row handed to whoever is told (on_outcome) not there."""
    went, told = [], []
    monkeypatch.setattr(retreat, "away", lambda *a, **k: went.append(a))
    sup = Supervisor(LivePorts("MapleStory"), on_outcome=lambda outcome, by: told.append(outcome))
    with pytest.raises(StopAsked):
        sup.run_once(FnActivity("tour", SimpleNamespace(log=lambda m: None), _raises(StopAsked(later=True))))
    assert not went and [o.there for o in told] == [False] and told[0] is sup.last_outcome
    assert sup.wanted_park is not None and not sup.wanted_park.urgent and not sup.last_outcome.there


def test_a_stops_look_reads_the_request_and_a_look_with_nothing_to_act_on_waits_then_ends(monkeypatch):
    from gamelab.behavior.hunter import Hunter
    h = Hunter.__new__(Hunter)
    h.stoppable, h.retreating, h.asked, h._stop_wait = True, False, False, 0.0
    h._stop_now(None)  # (none asked: a hunter's stop_asked by default)
    h.stop_asked = lambda: True  # (a session's Stop asked: `ctl stop`)
    with pytest.raises(StopAsked):
        h._stop_now(None)
    h.retreating = True
    h._stop_now(None)  # (her retreat isn't cut by it)
    h.retreating, h.stoppable = False, False
    h._stop_now(None)  # (a hunter that doesn't hunt, the agent's idle one: it's for no command that doesn't hunt)
    h.stoppable = True
    now = [100.0]
    monkeypatch.setattr("gamelab.behavior.hunter.time.monotonic", lambda: now[0])
    h._stop_waiting(None)
    now[0] += 59.0
    h._stop_waiting(None)
    now[0] += 2.0
    with pytest.raises(StopAsked) as e:
        h._stop_waiting(None)
    assert e.value.later


def test_her_retreats_plans_never_bring_the_game_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "INBOX", tmp_path)
    pid = client.send([[0, "left", "down"]], name="flow", kind=client.RETREAT)
    assert json.loads((tmp_path / f"{pid}.json").read_text())["focus"] is False
    monkeypatch.setattr(client, "check_alarm", lambda: None)
    pid = client.send([[0, "left", "down"]], name="flow")
    assert json.loads((tmp_path / f"{pid}.json").read_text())["focus"] is True


def test_a_stop_cuts_what_the_player_is_playing_and_what_waits_withdrawing_nothing(tmp_path, monkeypatch):
    # (a plan withdrawn from another process: its sender's `wait` had no result for 120 s, then a PlayerError no retreat
    # follows: the review of 2026-11-05)
    monkeypatch.setattr(client, "INBOX", tmp_path)
    (tmp_path / "a_flow.running").write_text("")
    (tmp_path / "b_throw.json").write_text("{}")
    client.cut_running()
    assert (tmp_path / "a_flow.cancel").exists() and (tmp_path / "b_throw.cancel").exists()
    assert (tmp_path / "b_throw.json").exists()


def test_a_plan_sent_after_the_stop_isnt_sent(monkeypatch):
    # (`cut_running` can't catch it: 145 ms after the request, a Lucky Seven in the simulator)
    actions = Actions(tree_keys())
    sent = []
    monkeypatch.setattr(client, "submit", lambda *a, **k: sent.append(a) or {})
    actions.before_play = lambda: (_ for _ in ()).throw(StopAsked())
    with pytest.raises(StopAsked):
        actions.play([[0, "shift", "down"], [40, "shift", "up"]], "throw")
    assert not sent
    away = actions.moves_only()
    assert away.before_play is None  # (her retreat's moves go on)
    away.play([[0, "left", "down"], [40, "left", "up"]], "flow")
    assert sent


def test_a_senses_look_with_hands_off_doesnt_bring_the_game_forward():
    from gamelab.localization.senses import Senses
    from gamelab.perception.framecheck import LookLost, Problem
    brought = []
    s = Senses.__new__(Senses)
    s._feed = SimpleNamespace(look=lambda *a: None, problem=lambda: Problem("window", "the game isn't in front"),
                              bring_forward=brought.append)
    s.shows, s.keyed = lambda: -1e18, lambda: -1e18
    s._looked, s.settled, s.shape = 0.0, 0.0, SimpleNamespace(shows_wait_s=0.0)
    s.waits, s.window_fix, s.log, s.failed, s._failing, s._set_right, s.regains = [], None, lambda m: None, {"looks": 0, "lost": 0}, None, -1e18, False
    s.hands_off = lambda: True
    s._failing = (time.monotonic() - 100.0, "the game isn't in front")
    with pytest.raises(LookLost):
        s.look()
    assert not brought
    s.hands_off = lambda: False
    with pytest.raises(LookLost):
        s.look()
    assert brought


def test_a_senses_look_with_hands_off_waits_for_no_first_try_of_the_window_fix(monkeypatch):
    """The review of S1S-stop: with hands off (her retreat, a stop asked, the hard stop) the window fix makes no try,
    so a look with nothing to act on for a fault it mends, in a command that stops on LookLost, no longer waits past
    LOST_S for its first try (Senses._fixing): LookLost comes at LOST_S of failing looks, nothing brought forward nor
    handed to the fix. The fault seen with hands on first, its first try due STEADY_S on (SizeFix.pending), the look had
    been held till STEADY_S + HOLD_S. (A client windowed at 1350x700, a size the fix tries: at 1920x1080, the wrong
    resolution since the owner's answer of 2026-12-01, none is pending at all: control.window_size.wrong_resolution.)"""
    from gamelab import window
    from gamelab.control import window_size
    from gamelab.localization import senses as senses_mod
    from gamelab.localization.senses import Senses
    from gamelab.perception.framecheck import LookLost, Problem
    monkeypatch.setattr(senses_mod, "LOST_S", 0.3)
    monkeypatch.setattr(window_size, "STEADY_S", 1.5)
    monkeypatch.setattr(window_size, "HOLD_S", 1.5)
    for name, fake in (("find_game", lambda title: 1), ("minimized", lambda hwnd: False),
                       ("client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1350, "height": 700}),
                       ("full_screen", lambda hwnd, area=None: False)):
        monkeypatch.setattr(window, name, fake)
    size = Problem("size", "the client is 1350x700, not 1366x768")
    brought, tried = [], []
    s = Senses.__new__(Senses)
    s._feed = SimpleNamespace(look=lambda *a: None, problem=lambda: size, bring_forward=brought.append)
    s.shows, s.keyed = lambda: -1e18, lambda: -1e18
    s._looked, s.settled, s.shape = 0.0, 0.0, SimpleNamespace(shows_wait_s=0.0)
    s.waits, s.log, s.failed, s._failing, s._set_right = [], lambda m: None, {"looks": 0, "lost": 0}, None, -1e18
    s.regains, s.listeners, s.checks = False, [], []
    fix = window_size.SizeFix("MapleStory", log=lambda m: None, spot=lambda: None)
    assert fix(size) is False and fix.pending()  # (the fault seen with hands on: its first try STEADY_S on)
    s.window_fix = lambda problem: tried.append(problem) or fix(problem)
    s.window_fix.pending = fix.pending
    s.hands_off = lambda: True  # (her retreat sets off)
    started = time.monotonic()
    with pytest.raises(LookLost):
        s.look()
    took = time.monotonic() - started
    assert took < 1.0 and fix.pending(), took  # (its try still due: not waited for)
    assert brought == [] and tried == [] and fix.tries == 0


# --- the place ---------------------------------------------------------------------------------------------------------

def _tree():
    m = scenarios.real_map(TREE)
    if m is None:
        pytest.skip("needs Tree Dungeon's game data")
    return m


def _place(m, pid, x, monsters=(), her=danger.Her(1244, 35, 117)):
    h = SimpleNamespace(danger=danger.of_map(m, her))
    nav = SimpleNamespace(model=m, planner=Planner(m))
    return park_place(h, nav, SimpleNamespace(where=SimpleNamespace(platform=m.platform(pid), x=x), monsters=list(monsters)))


def test_the_place_is_from_the_scene_a_safe_platform_or_a_safe_rope_however_far():
    m = _tree()
    for pid, x in ((11, -38.5), (19, 309.5), (33, 0.0), (9, 100.0), (23, 200.0)):
        p = _place(m, pid, x)
        assert p.why in ("a safe platform", "a safe rope") and p.seconds > 0 and p.danger == 0.0
    assert _place(m, 26, 150.0).why == "here: a safe platform"


def test_a_map_nothing_can_touch_her_on_she_stays_and_it_says_so():
    t = tree()
    t.pop("life")
    m = mapdata.parse(1, t, "A town", {}, {}, {})
    assert not m.spawn_platforms
    p = _place(m, m.places[0].id, 100.0, her=danger.Her(642, 19))
    assert (p.seconds, p.why) == (0.0, "here: nothing on this map can touch her")


def test_a_map_with_no_safe_place_she_stays_and_it_says_so(monkeypatch):
    m = _tree()
    monkeypatch.setattr(retreat, "wholly_safe", lambda model, pid: False)
    monkeypatch.setattr(danger.Danger, "on_rope", lambda self, rope, y, seen=None: 0.5)
    monkeypatch.setattr(danger.Danger, "at", lambda self, pid, x, seen=None: 0.5)
    p = _place(m, 33, 0.0)
    assert (p.platform, p.x, p.seconds, p.why) == (33, 0.0, 0.0, "here: no safe place on this map")


def test_no_map_id_nor_platform_of_a_map_in_the_place_picking():
    import inspect

    from gamelab.behavior import walk
    assert not hasattr(walk, "PARK")
    for source in (inspect.getsource(park_place), inspect.getsource(retreat.choose), inspect.getsource(retreat.park),
                   inspect.getsource(retreat.nearest_safe_place)):
        assert "10002073" not in source and "TREE" not in source


class _Look:
    """A mover's looks, in turn."""

    def __init__(self, *looks):
        self.looks = list(looks)

    def locate(self, **kw):
        return self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]


def _at(x, pid=19, conf=0.99):
    return SimpleNamespace(where=SimpleNamespace(x=x, platform=SimpleNamespace(id=pid)), confidence=conf)


def test_a_park_sets_off_only_from_a_sure_place(monkeypatch):
    # (2026-11-05 11:18:45: 'carried', 0.32, as she fell past her name tag's reach)
    monkeypatch.setattr(retreat.time, "sleep", lambda s: None)
    nav = SimpleNamespace(mover=_Look(_at(309.5, conf=0.32), _at(250.0), _at(200.0), _at(198.0)))
    assert retreat.sure_look(nav).where.x == 198.0
    now = [0.0]

    def tick():
        now[0] += 1.0
        return now[0]
    monkeypatch.setattr(retreat.time, "monotonic", tick)
    assert retreat.sure_look(SimpleNamespace(mover=_Look(_at(1.0, conf=0.3)))) is None


# --- a retreat's go by go ----------------------------------------------------------------------------------------------

class _Mover:
    """Looks in turn; a rope's way off."""

    def __init__(self, *looks):
        self.looks = list(looks)

    def locate(self, **kw):
        return self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]

    def off_rope(self, s):
        return self.locate()


def _hunted(monkeypatch, *looks, why=None, there=()):
    """`_away` with its navigator faked: `there`, the places chosen go by go."""
    places = list(there)
    nav = SimpleNamespace(mover=_Mover(*looks), model=SimpleNamespace(ropes=[SimpleNamespace(x=-80.0, top=-1469.0, bottom=-1277.0)]),
                          go=lambda *a, **k: SimpleNamespace(result="arrived", short=""),
                          _onto_platform=lambda s: s)
    monkeypatch.setattr(retreat, "Navigator", lambda *a, **k: nav)
    monkeypatch.setattr(retreat, "park_place", lambda h, nav, s, hang=True: places.pop(0))
    monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: places.pop(0))
    monkeypatch.setattr(retreat.time, "sleep", lambda s: None)
    monkeypatch.setattr(retreat.telemetry, "emit", lambda *a, **k: None)
    h = SimpleNamespace(actions=SimpleNamespace(moves_only=lambda: None), senses=None, model=None, log=lambda m: None,
                        danger=None, memory=None)
    return retreat._away(h, time.monotonic(), why or retreat.PARK)


def _on(pid, x=0.0, t=0.0):
    return SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=pid), x=x, y=0.0), confidence=0.99, t=t, monsters=[], mode="ground")


def _off(x, y, mode, dot=(1.0, 1.0)):
    return SimpleNamespace(where=SimpleNamespace(platform=None, x=x, y=y, dot=dot), confidence=0.99, t=0.0, monsters=[], mode=mode)


def test_knocked_onto_another_safe_place_she_ended_there_and_its_said(monkeypatch):
    # (the review: first go to a rope, knocked onto wholly safe 27, and `stop` said "not parked")
    out = _hunted(monkeypatch, _on(5), _on(5), _on(27), _on(27), there=[
        Place(9, 5.0, "a safe platform", 3.0), Place(27, 0.0, "here: a safe platform", 0.0)])
    assert out.place.platform == 27 and out.there() and out.said().startswith("parked on platform 27")


def test_a_look_not_sure_is_another_go_not_the_end_of_the_park(monkeypatch):
    # (the review: it raised, and one failed look ended the park on 2.7% of the real states)
    looks = [None, _on(27)]
    monkeypatch.setattr(retreat, "sure_look", lambda nav: looks.pop(0))
    out = _hunted(monkeypatch, _on(27), there=[Place(27, 0.0, "here: a safe platform", 0.0)])
    assert out.there() and len(looks) == 0


def test_a_mid_jump_isnt_hanging_and_isnt_there(monkeypatch):
    # (live 2026-11-05 18:14:51: "she stays on the rope at x -80" on looks reading 'air' at x -96..-99, y -1279..-1310; she
    # landed on 11 at x -100, and took MISSes there)
    nav = SimpleNamespace(mover=_Look(_off(-96.0, -1300.0, "air")), model=SimpleNamespace(ropes=[SimpleNamespace(x=-80.0, top=-1469.0, bottom=-1277.0)]))
    assert retreat.hanging(nav, _off(-96.0, -1300.0, "air")) is None
    assert retreat.hanging(nav, _off(-80.0, -1300.0, "rope")) is None  # (a look on 'rope', then one on 'air')
    monkeypatch.setattr(retreat.time, "sleep", lambda s: None)
    nav.mover = _Look(_off(-80.0, -1329.0, "rope"))
    still, rope = retreat.hanging(nav, _off(-80.0, -1329.0, "rope"))
    assert rope.x == -80.0
    out = Retreat(0.0, Place(None, -80.0, "here: a safe rope", 0.0))
    retreat._end(out, 0.0, lambda m: None, None, _off(-96.0, -1300.0, "air"))
    assert out.air and not out.there()
    retreat._end(out, 0.0, lambda m: None, None, _off(-80.0, -1329.0, "rope"))
    assert not out.air and out.there()


def test_ropes_off_she_doesnt_stay_on_one_nor_is_sent_to_one(monkeypatch):
    # (`ROPES` False if her pet's food doesn't work on a rope: a safety stop with nobody there would hang for hours)
    import dataclasses
    went = []
    monkeypatch.setattr(retreat, "hanging", lambda nav, s: (s, SimpleNamespace(x=-80.0)))
    monkeypatch.setattr(retreat, "safe_rope", lambda h, rope, y, seen: Place(None, rope.x, "here: a safe rope", 0.0))
    monkeypatch.setattr(retreat, "rope_risk", lambda *a: 0.0)
    out = _hunted(monkeypatch, _off(-80.0, -1329.0, "rope"), why=retreat.LIE_DETECTOR)
    assert out.result == "stayed"
    monkeypatch.setattr(retreat, "hanging", lambda nav, s: (s, SimpleNamespace(x=-80.0)) if not went else None)
    off = dataclasses.replace(retreat.LIE_DETECTOR, ropes=False)
    out = _hunted(monkeypatch, _off(-80.0, -1329.0, "rope"), _on(11), why=off, there=[Place(11, 0.0, "here: the safest within reach", 0.0)])
    assert out.place.why != "here: a safe rope"
    assert all(w.ropes is retreat.ROPES for w in (retreat.LIE_DETECTOR, retreat.PARK, retreat.SAFETY, retreat.why_of(StopAsked())))


def test_the_players_words_about_another_window_stay_off_the_phone(monkeypatch):
    def refused(*a, **k):
        raise client.PlayerError("game not in front (foreground: 'My secret document')")
    logged = []
    nav = SimpleNamespace(mover=_Mover(_on(5)), model=SimpleNamespace(ropes=[]), go=refused, _onto_platform=lambda s: s)
    monkeypatch.setattr(retreat, "Navigator", lambda *a, **k: nav)
    monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: Place(9, 5.0, "a safe platform", 3.0))
    monkeypatch.setattr(retreat.telemetry, "emit", lambda *a, **k: None)
    h = SimpleNamespace(actions=SimpleNamespace(moves_only=lambda: None), senses=None, model=None, log=logged.append,
                        danger=None, memory=None)
    out = retreat._away(h, time.monotonic(), retreat.LIE_DETECTOR)
    assert "secret" not in out.said() and "secret" not in out.result and any("secret" in m for m in logged)


def test_any_stops_retreat_and_the_lie_detectors_are_told(monkeypatch):
    """How any stop's retreat and the Lie Detector's came out: the Supervisor's last_outcome, and a park wanted when she
    isn't there (none made: the guard, once it's over), each handed to whoever is told (on_outcome: the rows the guard
    goes by, in place of lab/parked.json and its note), for whom."""
    from test_supervisor import Ports
    monkeypatch.setattr(retreat, "away", lambda *a, **k: Retreat(0.0, Place(27, None, "a safe platform", 3.0), "arrived", 4.0, (27, 80.0)))
    monkeypatch.setattr(retreat, "lie_detector_window", lambda alarm=None, poll_s=0.5: None)  # (no window known)
    from gamelab.behavior.safety import SafetyStop
    h, told = SimpleNamespace(log=lambda m: None), []
    # (a hunting command's end: gamelab.agent's)
    sup = Supervisor(Ports(), on_outcome=lambda outcome, by: told.append((outcome.there, by)))
    stop = SafetyStop(300.0, 2.0, 5, 378.0)
    with pytest.raises(SafetyStop):
        sup.run_once(FnActivity("tour", h, _raises(stop)))
    assert told == [(True, str(stop))]
    assert sup.last_outcome.there and sup.wanted_park is None
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("seen"))))
    assert told[-1] == (False, "the Lie Detector") and sup.wanted_park is not None  # (none went: the guard's, after)
    assert not sup.last_outcome.there and sup.last_outcome.by == "the Lie Detector"
    assert sup.wanted_park.by == "lie detector"  # (as the park wanted after its clear: one spelling)


def test_a_parking_height_keeps_clear_of_the_models_edge():
    # (the review, 2026-11-05: the rope at 146, the most-picked, aimed at y 62 with the model's zero from 45, and she ends up
    # within 15 of her aim: live at 47 and 51)
    m = _tree()
    d = danger.every_kind(danger.of_map(m, danger.Her(1244, 35, 117)))
    from gamelab.attack import ropes
    of = lambda pid, *margin: next(r for r in ropes.refuges(m, d, pid, None, *margin) if r.rope.x == 146)
    assert of(30, retreat.ROPE_MARGIN).y - 45.0 >= retreat.ROPE_MARGIN and of(30, retreat.ROPE_MARGIN).danger == 0.0
    assert of(32, retreat.ROPE_MARGIN).y == 62.0 and of(32, retreat.ROPE_MARGIN).danger == 0.0  # (from under, her grab's limit)
    assert of(30).y == 62.0 and of(32).y == 62.0  # (a hunt's, as ever)


# --- in the simulator --------------------------------------------------------------------------------------------------

def _stop_in_a_grind(run_after: float, frames=None):
    """A stop `run_after` s into a grind on Tree Dungeon (its hunter's stop_asked from then on, as a session's Stop has
    it once `ctl stop` asks: the fake player cuts no plan for it, the agent's client.cut_running left out): how it
    stopped, her keys from then on, and the run's lab files of the end's (none)."""
    def fn(sim):
        from gamelab.behavior.grind import Grind
        tour = sim.tour_stack()
        asked = sim.clock.now + run_after
        if frames is not None:
            sim.fail_frames(sim.clock.elapsed + run_after - 2.0, sim.clock.elapsed + 900.0, frames)
        stop = []
        tour.h.stop_asked = lambda: bool(stop)
        sim.world.call_at(asked, lambda w: stop.append(w))
        out = {}
        sup = Supervisor(fakes.SimPorts(sim.player))  # (the grind as `tour --loop` ran it, run_once: gamelab.agent's)
        try:
            sup.run_once(FnActivity("tour", tour.h, lambda: Grind(tour, log=sim.log).run(minutes=5)))
        except StopAsked as e:
            out.update(later=e.later, after=sim.clock.now - asked,
                       retreat=sup.done.retreat and sup.done.retreat.record())
        out["outcome"] = sup.last_outcome and {"there": sup.last_outcome.there, "said": sup.last_outcome.said()}
        out["wanted"] = sup.wanted_park is not None
        ends = {q.id: q.end for q in sim.player.plans.values()}
        k = sim.keys
        moves = {k.left.name, k.right.name, k.up.name, k.down.name, k.jump.name}
        out["keys"] = sorted((round(t - asked, 3), kind, *ev) for pid, (kind, events) in sim.player.played.items()
                             for t, *ev in events if asked <= t < ends.get(pid, 1e18))
        out["moves"] = sorted(moves)
        out["safe"] = scenarios.safe_there(sim)
        return out
    import dataclasses
    base = scenarios.SCENARIOS["loop_tree_lie_detector_grind"]
    tr = scenarios.run_scenario(dataclasses.replace(base, fn=fn, limit=300, seed=1))
    out = tr["result"]
    if isinstance(out, dict):  # (none: the Supervisor's end writes no lab file, lab/parked.json and the note gone)
        out["files"] = [f for f in tr["files"] if f.endswith(("parked.json", "park_note.json", "stop_hunt.json"))]
    return out


def test_in_the_simulator_a_stop_in_a_grind_her_moves_alone_and_she_parks_and_it_says_so():
    _tree()
    out = _stop_in_a_grind(37.0)
    assert out["later"] is False and out["safe"] and out["retreat"]["why"] in ("a safe platform", "a safe rope")
    assert out["outcome"]["there"] and out["outcome"]["said"].startswith("parked on") and not out["wanted"]
    assert not out["files"]  # (no file of the end's)
    assert all(e[2] in out["moves"] and e[1] == "retreat" for e in out["keys"] if e[0] > 1.0)  # (the plan playing then, a moment)


def test_in_the_simulator_a_stop_with_the_game_away_ends_the_hunt_in_a_minute_with_a_note_and_no_keys():
    from gamelab.perception.framecheck import Problem
    _tree()
    out = _stop_in_a_grind(37.0, Problem("window", "the game isn't in front"))
    assert out["later"] is True and 55.0 <= out["after"] <= 70.0
    assert out["wanted"] and not out["outcome"]["there"] and out["retreat"] is None and not out["files"]
    assert not [e for e in out["keys"] if e[0] > 1.5]


# --- her potions and her death -----------------------------------------------------------------------------------------

def _vitals():
    pushes = []
    return Vitals(lambda title, text, critical: pushes.append((title, critical))), pushes


def _hp(w, *steps):
    """Her HP number over time, a state 0.5 s before each change too."""
    last = None
    for t, cur in steps:
        if last is not None:
            w.see(last / 1244, 0.5, (last, 1244), t=t - 0.5)
        w.see(cur / 1244, 0.5, (cur, 1244), t=t)
        last = cur


def test_hp_potions_out_two_touches_under_her_pets_threshold_with_no_potion_a_regular_push_once():
    w, pushes = _vitals()
    # a working pet: 739 of 1244, 899 0.13 s on
    _hp(w, (0.0, 949), (9.0, 855), (20.0, 739), (20.13, 899), (40.0, 739), (40.13, 899))
    assert not pushes
    # 2026-11-05 11:26: 744, 754 (regenerating back over her pet's 60%), 644, 538
    _hp(w, (60.0, 899), (62.0, 744), (75.0, 754), (79.0, 644))
    assert not pushes
    _hp(w, (79.0, 644), (83.0, 538))
    assert pushes == [("HP potions not working", False)]
    _hp(w, (83.0, 538), (90.0, 440))
    assert len(pushes) == 1


def test_a_potion_working_again_rearms_it_after_its_time():
    w, pushes = _vitals()
    _hp(w, (0.0, 800), (3.0, 700), (6.0, 600))
    assert len(pushes) == 1
    _hp(w, (10.0, 500), (13.0, 400))  # (it goes on: no more)
    assert len(pushes) == 1
    w.see(600 / 1244, 0.5, (600, 1244), t=13.2)  # (a potion: it works)
    assert w.state["hp"] is None and w.state["told_hp"] == 6.0
    _hp(w, (20.0, 600), (23.0, 500), (26.0, 400))  # (out again at once: not within AGAIN_S)
    assert len(pushes) == 1
    w.see(600 / 1244, 0.5, (600, 1244), t=26.2)
    _hp(w, (AGAIN_S + 10.0, 600), (AGAIN_S + 13.0, 500), (AGAIN_S + 16.0, 400))
    assert len(pushes) == 2


def test_mp_potions_out_under_its_floor_for_a_minute_with_no_potion():
    w, pushes = _vitals()
    # working: the bar reads 0 for a frame before each potion (2026-11-05 07:48: 0.0, then 0.19)
    for t, mp in ((0.0, 0.08), (1.0, 0.0), (1.1, 0.19), (30.0, 0.07), (30.5, 0.0), (30.6, 0.19)):
        w.see(0.9, mp, t=t)
    assert not pushes
    t = 100.0
    while t < 100.0 + MP_OUT_S + 1:
        w.see(0.9, 0.02, t=t)
        t += 1.0
    assert pushes == [("MP potions not working", False)]


def test_a_cast_regained_and_spent_keeps_it_under_and_the_mp_rising_slowly_is_no_potion():
    w, pushes = _vitals()
    for i in range(70):
        w.see(0.9, 0.01 + 0.02 * (i % 3) / 2, t=float(i))
    assert pushes


def test_dead_once_critical_and_alive_again_it_rearms():
    w, pushes = _vitals()
    w.see(0.5, 0.5, (600, 1244), t=0.0)
    w.see(0.0, 0.5, (0, 1244), t=1.0)
    assert w.zero and not pushes  # (a look's misread 0 lasts a frame: told once it's lasted)
    w.see(0.5, 0.5, (600, 1244), t=1.2)
    assert not w.zero and not pushes
    for t in (2.0, 3.0, 2.0 + DEAD_S, 10.0, 3000.0):
        w.see(0.0, 0.5, (0, 1244), t=t)
    assert pushes == [("She died", True)]
    w.see(0.3, 0.5, (400, 1244), t=3100.0)
    for t in (3200.0, 3200.0 + DEAD_S):
        w.see(0.0, 0.5, (0, 1244), t=t)
    assert pushes == [("She died", True), ("She died", True)]


def test_nothing_goes_without_a_push_and_a_state_of_no_bars_says_nothing():
    w = Vitals()
    w.see(None, None, t=1.0)
    assert w.state == {} and not w.zero
    for t in (0.0, DEAD_S):
        w.see(0.0, 0.0, t=t)
    assert w.state["dead"] == DEAD_S


def test_the_pushes_go_as_the_lab_has_them(monkeypatch):
    from gamelab.control import notify
    sent = []
    monkeypatch.setattr(notify, "load_bark", lambda: {"server": "x", "key": "k", "ring": False})
    monkeypatch.setattr(notify, "bark", lambda cfg, title, text, level, log=None, sound=None: sent.append((level, sound)))
    notify.phone("t", "x", True)
    notify.phone("t", "x")
    assert sent == [("critical", notify.BARK_SOUND), ("active", None)]


def test_the_stop_itself_is_a_stop_the_command_line_knows():
    assert issubclass(StopAsked, HuntStop) and StopAsked().exit_code == 9 and StopAsked().page() is None
    # (`tour --loop`'s end's, a held stop's: no retreat of the agent's own, `later` too; a park wanted, the guard's)
    held = StopAsked(held=True)
    assert held.later and held.held and not StopAsked().held and not StopAsked(later=True).held
    assert str(held) == "`ctl stop`: `tour --loop` ended: no park of the agent's own, a park wanted"
    assert held.ends == "she stays where she is (a park wanted, the guard's)" and StopAsked().ends == "she parks"
