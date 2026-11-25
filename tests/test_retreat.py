"""On the Lie Detector, away to a safe place within her window (behavior.retreat; the user, 2026-10-24, and decision 1
of 2026-11-16: while the countdown runs, by the form seen first): where she goes (`choose`, `nearest_safe_place`), that
the hunt stops and the retreat runs there (gamelab.agent's Supervisor.run_once), with her moves alone
(Actions.moves_only), the parker the agent runs (`retreat_to_safety`: nothing sent when blocked, ended by its cancel),
and in the simulator the player seeing it (sim.fakes.FakePlayer.lie_detector: its cycles, which clear once answered)
and the retreat on Tree Dungeon. The real-map tests are skipped without the game data."""

import dataclasses
import json
import math
import random
import time
from types import SimpleNamespace

import pytest

from gamelab.agent.supervisor import FnActivity, Supervisor
from gamelab.attack import danger
from gamelab.behavior import retreat
from gamelab.behavior.retreat import Place, choose, trip_s
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import alarm, client
from gamelab.control.actions import Actions
from gamelab.control.alarm import LIE_CURSOR, RETREAT, retreat_window_s
from gamelab.control.lie_recorder import END_S
from gamelab.control.timeline import SIM_KEYS_PET
from gamelab.localization import mapdata
from gamelab.motion.route import Planner
from gamelab.sim import fakes, scenarios
from gamelab.sim.world import World

from test_sim import plat, still, tree

TREE = scenarios.TREE


def tree_map() -> mapdata.MapModel:
    m = scenarios.real_map(TREE)
    if m is None:
        pytest.skip("needs Tree Dungeon, Forest Up North II's game data (gamedata/data)")
    return m


def _choose(m, pid, x, left=9.5, monsters=(), her=danger.Her(752, 24), hang=True):
    """`choose` from (platform pid, x), with a look that saw `monsters`, `left` s to get there."""
    h = SimpleNamespace(danger=danger.of_map(m, her))
    nav = SimpleNamespace(model=m, planner=Planner(m))
    s = SimpleNamespace(where=SimpleNamespace(platform=m.platform(pid), x=x), monsters=list(monsters))
    return choose(h, nav, s, left, hang)


# --- where she goes ---------------------------------------------------------------------------------------------

def test_on_a_safe_platform_she_stays_and_a_place_merely_safe_enough_keeps_her_only_with_nothing_safe_in_time():
    """The user, 2026-11-05: a safe platform or a rope. 'Safe enough' is what's left when neither is in time."""
    m = tree_map()
    assert _choose(m, 26, 150.0) == Place(26, 150.0, "here: a safe platform", 0.0)
    # 25 is MapModel.safe, but 24's Green Mushroom reaches her head over its right part (retreat.OVERHEAD): not wholly safe
    assert m.safe(25) and not retreat.wholly_safe(m, 25) and retreat.wholly_safe(m, 26)
    p = _choose(m, 25, 150.0)
    assert p.seconds > 0 and (retreat.wholly_safe(m, p.platform) or p.rope is not None)
    assert not m.safe(28)  # 28 isn't MapModel.safe; no monster reaches it by the danger model, and there's better in time
    p = _choose(m, 28, 207.0)
    assert p.seconds > 0 and (retreat.wholly_safe(m, p.platform) or p.rope is not None)
    # no time for those: there as before
    assert _choose(m, 25, 150.0, left=0.1) == Place(25, 150.0, "here: safe enough", 0.0, 0.0)
    assert _choose(m, 28, 207.0, left=0.1).why == "here: safe enough"


def test_she_goes_to_the_quickest_of_the_safe_platforms_and_the_ropes_she_is_safe_on():
    m = tree_map()
    p = _choose(m, 24, 231.0)  # shooting 23 from 24, as live: 26 is a drop away
    assert (p.platform, p.x, p.why) == (26, None, "a safe platform")
    p = _choose(m, 33, 0.0)  # Tree Dungeon's floor: the rope at 146 from 32, at its safest height
    assert p.rope is not None and (p.platform, p.rope.x) == (32, 146) and p.danger == 0.0 and p.why == "a safe rope"
    times = Planner(m).times(33, 0.0)
    assert all(trip_s(p.seconds) <= trip_s(times[q.id]) for q in m.places if retreat.wholly_safe(m, q.id) and q.id in times)


def test_a_key_check_keeps_to_platforms():
    """behavior.keycheck.unquiet: its window opens only with her on a platform."""
    p = _choose(tree_map(), 33, 0.0, hang=False)
    assert p.rope is None and p.platform is not None
    assert retreat.KEY_CHECK.ropes is False and retreat.LIE_DETECTOR.ropes is True


def test_every_kind_counts_for_a_retreat_and_hunting_s_measure_stays():
    """2026-11-05 11:15-11:18, level 35: a Green Mushroom's touch 3.8% of her 1244 HP, under DANGER_MIN. She read 'here: safe
    enough' on platform 11 with one on her; the measure her hunts go by is untouched."""
    from gamelab.localization.monsters import Monster
    m = tree_map()
    her = danger.Her(1244, 35, 117)
    hunting, every = danger.of_map(m, her), danger.every_kind(danger.of_map(m, her))
    green = Monster(SimpleNamespace(kind="green-mushroom"), -41.0, m.platform(11).y_at(-41.0), 11)
    assert hunting.share("green-mushroom") == 0.0 and every.share("green-mushroom") > 0.03
    assert hunting.at(11, -38.5, [green]) == 0.0 and every.at(11, -38.5, [green]) > 0.03
    p = _choose(m, 11, -38.5, monsters=[green], her=her)
    assert p.seconds > 0 and p.why == "a safe rope" and p.danger == 0.0
    # with no time for it, not "safe enough" where one stands on her
    assert _choose(m, 11, -38.5, left=0.1, monsters=[green], her=her).why == "here: the safest within reach"


def test_a_rope_qualifies_by_the_danger_model_alone(monkeypatch):
    """Nothing here takes ropes for safe: on a map where a monster's body reaches every height, none qualifies."""
    m = tree_map()
    monkeypatch.setattr(danger.Danger, "on_rope", lambda self, rope, y, seen=None: 0.001)
    p = _choose(m, 33, 0.0)
    assert p.rope is None and p.why != "a safe rope"


def test_with_no_safe_place_in_time_she_goes_to_the_safest_she_gets_to_or_stays():
    m = tree_map()
    p = _choose(m, 33, 0.0, left=2.0)  # nothing safe gets her there in 2 s
    assert p.why.endswith("the safest within reach") and trip_s(p.seconds) <= 2.0 or p.seconds == 0
    here = danger.every_kind(danger.of_map(m, danger.Her(752, 24)))
    assert p.danger <= max(here.at(33, 0.0, None), here.at(33, 0.0, []))
    assert _choose(m, 33, 0.0, left=0.1).seconds == 0  # no time for anything: she stays


def test_the_look_s_monsters_count_a_place_is_safe_enough_only_if_they_and_every_spawn_point_leave_it_so():
    from gamelab.localization.monsters import Monster
    m = tree_map()
    assert _choose(m, 28, 207.0, left=0.1).why == "here: safe enough"
    horny = Monster(SimpleNamespace(kind="horny-mushroom"), 207.0, m.platform(28).y_at(207.0), 28)  # seen on 28
    assert _choose(m, 28, 207.0, left=0.1, monsters=[horny]).why != "here: safe enough"


def test_on_a_map_where_no_kind_s_touch_is_known_only_a_safe_platform_is_a_safe_place():
    m = mapdata.parse(1, tree(), "Test Map", {}, {"2": "Snail", "8": "Pig"}, {"2": 2})
    assert not danger.every_kind(danger.of_map(m, danger.Her(642, 19))).any
    c = plat(m, 500, 400)
    safe = [p.id for p in m.places if m.safe(p.id)]
    p = _choose(m, c.id, 400.0, her=danger.Her(642, 19))
    if m.safe(c.id):
        assert p.seconds == 0
    else:
        assert p.platform in safe or (p.seconds == 0 and p.why == "here: the safest within reach")
        assert _choose(m, c.id, 400.0, left=0.1, her=danger.Her(642, 19)).seconds == 0


def test_small_kinds_count_for_a_retreat_too():
    """On the first map no kind's touch passes DANGER_MIN (attack.danger): by hunting's measure every place reads safe."""
    m = mapdata.parse(1, tree(), "Test Map", {}, {"2": "Snail", "8": "Pig"}, {"2": 2}, mob_damage={"2": 3, "8": 11})
    d = danger.of_map(m, danger.Her(642, 19))
    assert not d.any and danger.every_kind(d).any
    c = next(p for p in m.places if not m.safe(p.id))
    x = (c.left + c.right) / 2
    assert d.at(c.id, x, None) == 0.0 and danger.every_kind(d).at(c.id, x, None) > 0.0


def test_nearest_safe_place_is_pure_and_matches_choose_and_park_place(monkeypatch):
    """retreat.nearest_safe_place, the parker's choice: `choose`'s body and `park_place`'s filter, from the map, her
    danger model, the route planner and a look alone (no hunter, no navigator: nothing there sends a key or takes a
    look), the same place for the same inputs, its inputs left as they were; `choose` and `park_place` hand it theirs.
    A park takes only a safe place (Place.safe), else she stays and it says so."""
    from gamelab.localization.monsters import Monster
    m = tree_map()

    def refuse(*a, **k):
        raise AssertionError("a key sent while choosing a place")
    monkeypatch.setattr(client, "send", refuse)
    monkeypatch.setattr(client, "submit", refuse)
    planner = Planner(m)
    h, nav = SimpleNamespace(danger=danger.of_map(m, danger.Her(752, 24))), SimpleNamespace(model=m, planner=planner)
    horny = Monster(SimpleNamespace(kind="horny-mushroom"), 207.0, m.platform(28).y_at(207.0), 28)
    for pid, x, monsters in ((26, 150.0, ()), (24, 231.0, ()), (33, 0.0, ()), (28, 207.0, (horny,))):
        s = SimpleNamespace(where=SimpleNamespace(platform=m.platform(pid), x=x), monsters=list(monsters))
        for hang in (True, False):
            for left in (2.0, 9.5):
                assert retreat.nearest_safe_place(m, h.danger, planner, s, hang, left) == choose(h, nav, s, left, hang)
            parked = retreat.nearest_safe_place(m, h.danger, planner, s, hang, math.inf, park=True)
            assert parked == retreat.park_place(h, nav, s, hang) and parked.safe
        assert s.monsters == list(monsters) and (s.where.platform.id, s.where.x) == (pid, x)  # (as they were)
    s = SimpleNamespace(where=SimpleNamespace(platform=m.platform(33), x=0.0), monsters=[])
    assert retreat.nearest_safe_place(m, h.danger, planner, s, True, 2.0).why.endswith("the safest within reach")
    assert retreat.nearest_safe_place(m, h.danger, planner, s, True, 9.5).why == "a safe rope"
    assert retreat.nearest_safe_place(m, h.danger, planner, s, False, 9.5).rope is None
    with pytest.MonkeyPatch.context() as mp:  # a map with no safe place (test_guard's): a park stays, and says so
        mp.setattr(retreat, "wholly_safe", lambda model, pid: False)
        mp.setattr(danger.Danger, "on_rope", lambda self, rope, y, seen=None: 0.5)
        mp.setattr(danger.Danger, "at", lambda self, pid, x, seen=None: 0.5)
        p = retreat.nearest_safe_place(m, h.danger, planner, s, True, math.inf)
        assert p.why.endswith("the safest within reach") and not p.safe
        assert retreat.nearest_safe_place(m, h.danger, planner, s, True, math.inf, park=True) == \
            Place(33, 0.0, "here: no safe place on this map", 0.0, p.danger) == retreat.park_place(h, nav, s)
    # what a park takes, by a place's why and its danger
    safe = [Place(26, 150.0, "here: a safe platform", 0.0), Place(26, None, "a safe platform", 3.0),
            Place(32, 146.0, "a safe rope", 4.0), Place(None, 146.0, "here: a safe rope", 0.0),
            Place(28, 207.0, "safe enough", 2.0, 0.0), Place(28, 207.0, "here: safe enough", 0.0, 0.0),
            Place(1, 100.0, "here: nothing on this map can touch her", 0.0)]
    unsafe = [Place(28, 207.0, "safe enough", 2.0, 0.004), Place(25, 150.0, "here: safe enough", 0.0, 0.01),
              Place(33, 0.0, "the safest within reach", 1.0, 0.2),
              Place(33, 0.0, "here: the safest within reach", 0.0, 0.0),
              Place(33, 0.0, "here: no safe place on this map", 0.0, 0.0)]
    assert all(p.safe for p in safe) and not any(p.safe for p in unsafe)


# --- the hunt stops, and the retreat runs there --------------------------------------------------------------------

def _raises(error: BaseException):
    """An activity's body that ends by raising `error`."""
    def fn():
        raise error
    return fn


def test_on_the_alarm_the_retreat_runs_and_the_alarm_goes_on(monkeypatch):
    """A hunting command's end (gamelab.agent's Supervisor.run_once, its ports all well): on the Lie Detector alarm her
    retreat runs (retreat_to_safety, the Lie Detector's terms: her window from the refusal's payload if it carried one,
    else the alarm file's), then the alarm goes on; anything else, no retreat; no lab file written."""
    from test_supervisor import Ports
    ran, said = [], []
    h = SimpleNamespace(log=said.append)
    went = retreat.Retreat(0.0)

    def away(hunter, seen, why, log=None, rng=None, *, before_play=None):
        ran.append((hunter, round(time.monotonic() - seen, 1), why.seconds, why.form, why.kind))
        return went
    monkeypatch.setattr(retreat, "away", away)
    monkeypatch.setattr(client, "alarm_retreat", lambda: (2.0, 14.0, "countdown box"))  # (the alarm file's)
    sup = Supervisor(Ports())
    sup.run_once(FnActivity("tour", h, lambda: None))  # no alarm: nothing
    assert ran == [] and sup.done.retreat is None
    with pytest.raises(client.LieDetectorAlarm):
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("Lie Detector seen at 21:02:00"))))
    assert ran == [(h, 2.0, 14.0, "countdown box", "lie_detector")] and sup.done.retreat is went
    window = {"age": 0.3, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False}
    with pytest.raises(client.LieDetectorAlarm):  # (a refusal's: her window, the player's, handed to her retreat)
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("Lie Detector on screen: all input stopped",
                                                                           alarm=window))))
    assert ran[-1] == (h, 0.3, 9.0, "mini-game notice", "lie_detector")
    with pytest.raises(client.PlayerError):  # any other error: no retreat
        sup.run_once(FnActivity("tour", h, _raises(client.PlayerError("game not in front"))))
    assert len(ran) == 2

    def broken(*a, **k):
        raise ValueError("rope out of reach")
    monkeypatch.setattr(retreat, "away", broken)
    del said[:]
    with pytest.raises(client.LieDetectorAlarm):  # what goes wrong in the retreat doesn't hide the alarm
        sup.run_once(FnActivity("tour", h, _raises(client.LieDetectorAlarm("x"))))
    assert said[-1] == "retreat: failed (ValueError: rope out of reach)"


def test_too_late_for_a_retreat_she_stays_and_nothing_is_sent(monkeypatch):
    """Past her window (the alarm file's: the notice's 9 s, seen 10 s ago), or with none (a test seen first; her window
    closed by a test on screen, the refusal's `closed`): she stays, nothing sent, the log naming the form seen first,
    or the test on screen (not the notice's time not known: the review of C18)."""
    closed = {"age": 3.0, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": True}
    for got, payload, words in (
            ((10.0, 9.0, "mini-game notice"), None, "past the 9 s a retreat has after the mini-game notice"),
            ((0.1, 0.0, "mini-game"), None, "the mini-game was seen first: no retreat"),
            ((3.0, 9.0, "mini-game notice"), closed,
             "seen 3.0 s ago, the Lie Detector's test is on screen: no retreat")):
        said = []
        monkeypatch.setattr(client, "alarm_retreat", lambda got=got: got)
        out = retreat.retreat(SimpleNamespace(log=said.append, actions=None), alarm=payload)
        assert out.result == "too late" and out.place is None, said
        assert any(words in m and m.endswith("she stays where she is") for m in said), said
        assert not any("when it was seen isn't known" in m for m in said), said


def test_the_lie_detector_s_terms_go_by_its_window():
    """LIE_DETECTOR keeps the notice's 9 s for whoever calls it so; her retreat from a sighting takes the player's
    window by the form seen first (lie_detector_terms: its time to get there and its trips' cut both). The key check
    keeps its 10 s and 12 s (KEY_CHECK_S, KEY_CHECK_WINDOW_S: Why's defaults, owner question 41)."""
    ld = retreat.LIE_DETECTOR
    assert (ld.seconds, ld.window, ld.kind, ld.label, ld.form) == (9.0, 9.0, "lie_detector", "LIE DETECTOR", None)
    terms = retreat.lie_detector_terms(14.0, "countdown box")
    assert (terms.seconds, terms.window, terms.form, terms.kind, terms.label, terms.after) == (
        14.0, 14.0, "countdown box", "lie_detector", "LIE DETECTOR", "after it was seen")
    assert not terms.closed and not ld.closed
    shut = retreat.lie_detector_terms(9.0, "mini-game notice", closed=True)  # (her window closed: none at all)
    assert (shut.seconds, shut.window, shut.form, shut.closed) == (0.0, 0.0, "mini-game notice", True)
    assert (retreat.KEY_CHECK.seconds, retreat.KEY_CHECK.window) == (retreat.KEY_CHECK_S, retreat.KEY_CHECK_WINDOW_S)
    assert (retreat.KEY_CHECK_S, retreat.KEY_CHECK_WINDOW_S) == (10.0, 12.0)


def test_the_retreat_takes_its_window_from_the_refusal_when_the_file_isnt_written_yet(monkeypatch):
    """The player sets the alarm and refuses her hunt's next plan a few ms before it writes the alarm file: her retreat
    takes its window from the refusal (client.LieDetectorAlarm.alarm: the player's clock, `age` s since the sighting),
    with `window - age` left, never a 0 s window from a file that isn't there yet; a test on screen (`closed`) gives
    none. With no window in the refusal, the file's (client.alarm_retreat)."""
    went, said = [], []

    def away(h, seen, why, log=None, rng=None):
        went.append((time.monotonic() - seen, why))
        return retreat.Retreat(0.0)
    monkeypatch.setattr(retreat, "away", away)
    monkeypatch.setattr(client, "alarm_retreat", lambda: None)  # (no file yet)
    h = SimpleNamespace(log=said.append)
    retreat.retreat(h, alarm={"age": 0.4, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False})
    (began, why), = went
    assert began == pytest.approx(0.4, abs=0.05) and (why.seconds, why.window, why.form) == (9.0, 9.0,
                                                                                               "mini-game notice")
    assert why.seconds - began == pytest.approx(8.6, abs=0.05) and why.kind == "lie_detector" and not why.closed
    assert said == ["LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first"]
    retreat.retreat(h, alarm={"age": 2.0, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": True})
    assert went[-1][1].seconds == 0.0 and went[-1][1].closed  # (a test on screen: none; away says "too late", why)
    monkeypatch.setattr(client, "alarm_retreat", lambda: (1.5, 14.0, "countdown box"))  # (the file's)
    for payload in (None, {"reason": "not a window"}):
        retreat.retreat(h, alarm=payload)
        assert went[-1][0] == pytest.approx(1.5, abs=0.05)
        assert (went[-1][1].seconds, went[-1][1].form, went[-1][1].closed) == (14.0, "countdown box", False)


def test_with_no_window_known_after_half_a_second_she_stays(monkeypatch):
    """No window in the refusal and no alarm file for half a second (looked for every 0.05 s, on a fake clock): she
    stays where she is, nothing sent, the log saying so (fail closed: a countdown whose start isn't known has no known
    end). A file written within that half second is taken."""
    clock = {"t": 100.0}
    monkeypatch.setattr(retreat, "time", SimpleNamespace(monotonic=lambda: clock["t"],
                                                         sleep=lambda s: clock.update(t=clock["t"] + s)))
    asked = []
    monkeypatch.setattr(client, "alarm_retreat", lambda: asked.append(clock["t"]) or None)

    def refuse(*a, **k):
        raise AssertionError("a key sent")
    for name in ("send", "submit"):
        monkeypatch.setattr(client, name, refuse)
    monkeypatch.setattr(retreat, "away", refuse)
    said = []
    out = retreat.retreat(SimpleNamespace(log=said.append))
    assert out.result == "its window not known" and out.place is None and not out.there()
    assert said == ["LIE DETECTOR: the Lie Detector's window isn't known: she stays where she is"]
    assert asked[0] == 100.0 and asked[-1] >= 100.5 - 1e-9 and 10 <= len(asked) <= 12  # (0.5 s, every 0.05 s)
    files = iter([None, None, (0.2, 9.0, "mini-game notice")])  # (written 0.1 s in)
    monkeypatch.setattr(client, "alarm_retreat", lambda: next(files))
    went = []
    monkeypatch.setattr(retreat, "away", lambda h, seen, why, log=None, rng=None: went.append((seen, why))
                        or retreat.Retreat(0.0))
    start = clock["t"]
    retreat.retreat(SimpleNamespace(log=said.append))
    (seen, why), = went
    assert clock["t"] == pytest.approx(start + 0.1) and seen == pytest.approx(start + 0.1 - 0.2)
    assert why.seconds == 9.0

def test_her_retreat_s_actions_are_her_moves_alone_with_no_mouse_and_her_locks_kept(monkeypatch):
    sent = []
    monkeypatch.setattr(client, "submit", lambda events, **kw: sent.append((kw["name"], kw.get("kind"), events)))
    a = Actions(SIM_KEYS_PET)
    a.lock_until, a.arrow_until, a.facing = 123.0, 124.0, "left"
    moves = a.moves_only()
    assert moves.kind == RETREAT and (moves.lock_until, moves.arrow_until, moves.facing) == (123.0, 124.0, "left")
    k = moves.keys
    assert (k.pick_up, k.pet_food, k.lucky_seven, k.chair) == (None, None, None, None)
    assert (k.left, k.right, k.jump, k.up, k.down) == (SIM_KEYS_PET.left, SIM_KEYS_PET.right, SIM_KEYS_PET.jump,
                                                       SIM_KEYS_PET.up, SIM_KEYS_PET.down)
    assert moves.pickups(1000) == []  # (her walks press none)
    moves.nudge_mouse()  # whoever is at the PC may be answering the Lie Detector with the mouse
    moves.play([[0, "left", "down"], [40, "left", "up"]], "walk")
    a.nudge_mouse()
    assert [(name, kind) for name, kind, _ in sent] == [("walk", RETREAT), ("mouse", None)]


def test_her_retreats_keys_are_her_last_key_to_her_looks_too(monkeypatch):
    # The retreat's actions start from her last key and tell the actions they're made from of each key of theirs: her
    # looks wait for what came of her last key by those (the hunter's: Senses.keyed, Senses.fresh_after), so the
    # retreat's looks see what its keys did. Before, its keys went unseen there: on loop_tree_lie_detector's seed 1
    # (sighted at 40 s), 4 of its 13 looks were of frames shown less than KEY_EFFECT_S after its last key, two before it.
    from gamelab.control import actions as actions_mod
    from gamelab.localization.senses import KEY_EFFECT_S, Senses
    now = [50.0]
    monkeypatch.setattr(actions_mod, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))
    monkeypatch.setattr(client, "submit", lambda *a, **k: now.__setitem__(0, now[0] + 0.4))
    monkeypatch.setattr(Actions, "hold_back", lambda self, events: None)
    a = Actions(SIM_KEYS_PET)
    senses = Senses.__new__(Senses)
    senses.keyed = lambda: a.last_key  # (as the hunter has it)
    a.play([[0, "left", "down"], [400, "left", "up"]], "walk")
    moves = a.moves_only()
    assert moves.last_key == a.last_key == 50.4
    moves.play([[0, "right", "down"], [400, "right", "up"]], "walk")  # the retreat's walk
    assert moves.last_key == a.last_key == senses.keyed() == 50.8
    now[0] = 52.0
    moves.ended(0.3)  # a navigator chain's end, its last key 0.3 s before it (Navigator._ended)
    assert a.last_key == pytest.approx(51.7) and senses.keyed() + KEY_EFFECT_S > 51.7
    a.ended(0.5)  # (none later than her last)
    assert a.last_key == pytest.approx(51.7)


def test_a_hunt_that_only_looks_stops_at_the_alarm_and_its_pet_care_with_it(monkeypatch):
    from gamelab.behavior.hunter import Hunter

    def up():
        raise client.LieDetectorAlarm("Lie Detector seen at 21:02:00")
    monkeypatch.setattr(client, "check_alarm", up)
    h = Hunter.__new__(Hunter)  # (no eyes: neither gets as far as a look)
    with pytest.raises(client.LieDetectorAlarm):
        h.look()
    with pytest.raises(client.LieDetectorAlarm):
        h.feed_pet_if_due()


# --- the player seeing it in the simulator -------------------------------------------------------------------------

def test_in_the_simulator_the_player_stops_the_plan_running_at_the_sighting_then_takes_only_her_retreat():
    tree_map()

    def run(sim):
        keys, out = sim.keys, {}
        seen = sim.clock.now + 0.2  # (the throw's arrow before, its attack key after)
        sim.player.lie_detector(seen, "mini-game notice")
        throw = [[0, keys.right.name, "down"], [400, keys.attack.name, "down"], [440, keys.attack.name, "up"],
                 [900, keys.right.name, "up"]]
        try:
            client.submit(throw, lead_ms=0, name="throw")
        except client.LieDetectorAlarm as e:
            out["throw"] = str(e)
        try:
            client.submit(throw, lead_ms=0, name="throw2")
        except client.LieDetectorAlarm as e:
            out["throw2"] = str(e)
        tap = [[0, keys.pet_food.name, "down"], [40, keys.pet_food.name, "up"]]
        try:  # (her pet's food: no kind since 2026-11-16, refused as any plan; its old kind is none)
            client.submit(tap, lead_ms=0, name="pet_food")
        except client.LieDetectorAlarm as e:
            out["food"] = str(e)
        try:
            client.submit(tap, lead_ms=0, name="pet_food", kind="pet_food")
        except ValueError as e:
            out["food_kind"] = str(e)
        try:
            client.submit([[0, keys.left.name, "down"], [100, keys.attack.name, "down"], [140, keys.attack.name, "up"],
                           [300, keys.left.name, "up"]], lead_ms=0, name="flow", kind=RETREAT)
        except client.LieDetectorAlarm as e:
            out["retreat_attack"] = str(e)
        out["retreat"] = "error" not in client.submit([[0, keys.left.name, "down"], [300, keys.left.name, "up"]],
                                                      lead_ms=0, name="flow", kind=RETREAT)
        out["played"] = sorted([round(t - seen, 3), kind, *e] for kind, events in sim.player.played.values()
                               for t, *e in events)
        out["age"], out["up"] = round(client.alarm_age(), 3), client.alarm_up()
        return out

    out = scenarios.run_scenario(scenarios.Scenario("ld", run, (25, 150.0), map_id=TREE))["result"]
    assert out["throw"] == "Lie Detector on screen: all input stopped"  # cut at the sighting
    assert out["throw2"].startswith("Lie Detector seen at")  # refused as it was sent (client.send's check)
    assert out["food"].startswith("Lie Detector seen at") and "no plan kind 'pet_food'" in out["food_kind"]
    assert "isn't one of her moves' keys" in out["retreat_attack"]
    assert out["retreat"] and out["up"] and out["age"] > 0
    after = [e for e in out["played"] if e[0] >= 0]
    assert [e[1:] for e in after] == [[RETREAT, "left", "down"], [RETREAT, "left", "up"]]
    assert all(e[2] == "right" for e in out["played"] if e[0] < 0)  # the throw's arrow went down; its attack never


# (the Lie Detector's cycles in the simulator, sim.fakes.Sighting: on test_sim's map, no game data needed)

WALK = [[0, SIM_KEYS_PET.right.name, "down"], [1500, SIM_KEYS_PET.right.name, "up"]]


def _test_map() -> mapdata.MapModel:
    return mapdata.parse(1, tree(), "Test Map", {}, {"2": "Snail"}, {"2": 2})


def _cycles(m: mapdata.MapModel | None = None, x: float = 100.0, **kw):
    """The test map (test_sim's), a fake clock, a world with her on its floor at `x`, and the fake player on it."""
    m = m or _test_map()
    clock = fakes.Clock()
    kw.setdefault("monsters", None)
    w = World(m, SIM_KEYS_PET, (plat(m, 500, 400).id, x), origin=clock.now, **kw)
    return clock, w, fakes.FakePlayer(w, clock, fakes.Trace(clock.now), SIM_KEYS_PET)


def test_in_the_simulator_a_second_lie_detector_after_a_clear_cuts_the_plan_running_again():
    """The fake player's Lie Detector cycles (FakePlayer.lie_detector): the first, its notice's board answered, clears
    END_S after the board went, and plans play again; the next cuts the plan running at its sighting as the first did,
    and refuses what's sent after it. A cycle can't begin while another's alarm is up (it would be part of that one),
    and `alarm_at` is read only."""
    clock, w, player = _cycles()
    first = player.lie_detector(clock.now + 1.0, "mini-game notice", answered_s=5.0)
    assert (first.test_at - first.at, first.gone_at - first.at, first.clear_at - first.at) == (10.0, 15.0, 15.0 + END_S)
    second = player.lie_detector(first.clear_at + 4.0)  # (its form not known: it never clears)
    with pytest.raises(ValueError, match="is up"):
        player.lie_detector(first.clear_at - 1.0)
    with pytest.raises(ValueError, match="is up"):
        player.lie_detector(second.at + 600.0)
    assert fakes.FakePlayer.alarm_at.fset is None and fakes.FakePlayer.alarm_form.fset is None  # (read only)
    for sighting in (first, second):
        clock.advance_to(sighting.at - 0.5)
        assert not player.alarm_up() and player.alarm_at is None and player.alarm_age() is None
        walk = player.send(WALK, lead_ms=0, name="walk")  # (running when it's seen: cut there)
        with pytest.raises(client.LieDetectorAlarm, match="all input stopped"):
            player.wait(walk)
        played = player.played[walk][1]
        assert played and all(t < sighting.at for t, *_ in played)
        assert sighting.at == player.alarm_at and player.alarm_age() > 0
        with pytest.raises(client.LieDetectorAlarm, match=f"seen at {player.trace.at(sighting.at):.3f} s"):
            player.send(WALK, lead_ms=0, name="refused")  # (client.send's check)
    w.advance(clock.now)
    assert w.held == {}


def test_in_the_simulator_a_lie_detector_cycle_s_alarm_info_names_its_forms(tmp_path):
    """control.alarm.alarm_info in a simulated run is the fake player's (fakes.patched): while a cycle's alarm is up,
    its record as raise_alarm writes it, with the forms seen in the cycle so far, by the spotter's names: its first, its
    test's once that has shown, the Truth Booth's once she's there; None once it has cleared. The countdown's box and
    its window are both "countdown" to the spotter. A cycle that sends her to the Truth Booth never clears."""
    clock, w, player = _cycles()
    quiz = player.lie_detector(clock.now + 2.0, "quiz warning", answered_s=4.0)
    box = player.lie_detector(quiz.clear_at + 20.0, "countdown box", answered_s=5.0)
    booth = player.lie_detector(box.clear_at + 60.0, "mini-game notice", answered_s=8.0, booth=True)
    assert quiz.test_at == quiz.at + 30.0 and box.test_at == box.at + 15.0 and booth.clear_at is None

    def info(t):
        clock.advance_to(t)
        return player.alarm_info()
    assert info(quiz.at - 0.1) is None
    first = info(quiz.at + 1.0)
    assert first == {"reason": "lie_detector", "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(first["at"])),
                     "at": round(fakes.EPOCH + 2.0, 3), "form": "quiz warning", "seen_first": "quiz warning",
                     "retreat_s": 27.0, "forms": ["quiz warning"]}
    real = alarm.alarm_info
    with fakes.patched(clock, player, tmp_path):
        assert alarm.alarm_info() == first
    assert alarm.alarm_info is real
    assert info(quiz.test_at)["forms"] == info(quiz.clear_at - 0.01)["forms"] == ["quiz", "quiz warning"]
    assert info(quiz.clear_at) is None
    assert info(box.at)["form"] == "countdown" and player.alarm_form == "countdown box"
    assert (info(box.at)["seen_first"], info(box.at)["retreat_s"]) == ("countdown box", 14.0)
    assert info(box.at)["forms"] == info(box.test_at)["forms"] == ["countdown"] and info(box.clear_at) is None
    assert info(booth.gone_at - 0.01)["forms"] == ["mini-game", "mini-game notice"]
    assert info(booth.gone_at)["forms"] == info(booth.gone_at + 3600.0)["forms"] == ["mini-game", "mini-game notice",
                                                                                      "truth booth"]
    assert player.alarm_form == "mini-game notice" and booth.at == player.alarm_at


def test_in_the_simulator_a_plan_after_a_lie_detector_s_clear_plays():
    """Once a cycle has cleared (its board seen first and answered), a plan plays whole, as before it; while its alarm
    is up, one is refused as it's sent."""
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.5, "mini-game", answered_s=3.0)  # (its board seen first: its test at once)
    assert s.test_at == s.at and s.clear_at == s.at + 3.0 + END_S
    clock.advance_to(s.clear_at - 0.01)
    with pytest.raises(client.LieDetectorAlarm):
        player.send(WALK, lead_ms=0, name="refused")
    clock.advance_to(s.clear_at)
    assert not player.alarm_up() and player.alarm_info() is None and player.alarm_age() is None
    walk = player.send(WALK, lead_ms=0, name="walk")
    assert player.wait(walk)["problems"] == []
    assert [e[1:] for e in player.played[walk][1]] == [e[1:] for e in WALK]


@pytest.mark.parametrize("form, window", [("mini-game notice", 9.0), ("countdown box", 14.0), ("quiz warning", 27.0),
                                          ("mini-game", 0.0), ("truth booth", 0.0), (None, 0.0)])
def test_in_the_simulator_her_retreat_is_cut_at_her_window_by_the_form_seen_first(form, window):
    """The fake player holds her retreat to the real player's window by the form seen first (Sighting.window_s,
    alarm.retreat_window_s: the notice's 9 s, the countdown's box's 14, the quiz's warning's 27): one let through 0.2 s
    before its end is cut there (nothing of it played after, every key let go), the next refused ("are over"). A test
    seen first (the board, the Truth Booth), or no form known, gives none: refused at once, nothing played. The client's
    alarm_retreat and alarm_info say her window (`seen_first`, `retreat_s`), as the player's alarm file does."""
    R = SIM_KEYS_PET.right.name
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.5, form)
    assert s.window_s == window
    clock.advance_to(s.at + max(0.0, window - 0.2) + 0.001)
    age, got, first = player.alarm_retreat()
    assert (got, first) == (window, form) and age == pytest.approx(clock.now - s.at)
    info = player.alarm_info()
    assert (info.get("seen_first"), info.get("retreat_s")) == ((form, window) if form else (None, None))
    if window:
        away = player.send([[0, R, "down"], [1500, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
        assert player.wait(away)["problems"] == []  # (cut at her window's end: her retreat's own end, no error)
        played = player.played[away][1]
        assert played[0][1:] == [R, "down"] and all(t < s.at + window for t, *_ in played)
    late = player.send([[0, R, "down"], [40, R, "up"]], lead_ms=0, name="late", kind=RETREAT)
    with pytest.raises(client.LieDetectorAlarm, match="are over" if window else "no retreat|is on screen"):
        player.wait(late)
    assert late not in player.played or player.played[late][1] == []
    w.advance(clock.now + 1.0)
    assert w.held == {}


def test_in_the_simulator_a_test_showing_within_her_window_cuts_her_retreat_there():
    """A test that shows before her window's end (here 6 s after the notice's sighting, as when a warning is seen late)
    closes her window, as the player's watchdog does (Alarm.close: Sighting.closed_at): her retreat running then is cut
    there, answered with the closed error (player.RETREAT_CLOSED: client.wait raises at once), the next refused. A test
    the spotter doesn't know (`unseen`) closes nothing: her window's end alone cuts her."""
    from gamelab.control.player import RETREAT_CLOSED
    R = SIM_KEYS_PET.right.name
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.5, "mini-game notice", test_s=6.0)
    assert s.closed_at == s.at + 6.0 < s.at + s.window_s
    clock.advance_to(s.at + 5.0)
    away = player.send([[0, R, "down"], [3000, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
    with pytest.raises(client.LieDetectorAlarm) as got:
        player.wait(away)
    assert str(got.value) == RETREAT_CLOSED and all(t < s.at + 6.0 for t, *_ in player.played[away][1])
    with pytest.raises(client.LieDetectorAlarm, match="the mini-game is on screen: nothing goes"):
        player.wait(player.send([[0, R, "down"], [40, R, "up"]], lead_ms=0, name="late", kind=RETREAT))
    w.advance(clock.now + 1.0)
    assert w.held == {}
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.5, "quiz warning", test_s=6.0, unseen=True)
    assert s.closed_at is None
    clock.advance_to(s.at + 5.0)
    away = player.send([[0, R, "down"], [3000, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
    assert player.wait(away)["problems"] == [] and player.played[away][1][-1][1:] == [R, "up"]  # (played whole)

def test_in_the_simulator_a_lie_detector_test_hides_what_its_window_covers_and_the_truth_booth_every_look():
    """sim.fakes.FakeEyes over the player's cycles (as sim.scenarios.Sim hands them over): while a test is on screen,
    what lies under its window (fakes.lie_window) isn't seen, her name tag, monsters, drops and ropes; her minimap dot
    and the HUD are. The quiz's box covers the Snail above her and leaves her, her mesos and the rope at the right; the
    board covers all four. Once the test is off the screen all is seen again, and in the Truth Booth every look fails
    as another map."""
    m = _test_map()
    clock, w, player = _cycles(m, 300.0, monsters=[("Snail", plat(m, 360, 300).id, 300.0)],
                               drops=[("mesos", plat(m, 500, 400).id, 330.0)])
    still(w)
    eyes = fakes.FakeEyes(w, clock, m, cycles=lambda: player.sightings)
    eyes.want_ropes = True
    quiz = player.lie_detector(clock.now + 1.0, "quiz warning", answered_s=3.0)
    board = player.lie_detector(quiz.clear_at + 5.0, "mini-game notice", answered_s=2.0, booth=True)

    def look(t):
        clock.advance_to(t)
        return eyes.observe()

    def seen(o):
        return {"tag": o.located.how == "tag", "snail": bool(o.frame.screen.mobs), "mesos": bool(o.frame.screen.items),
                "rope": bool(o.ropes), "dot": o.dot is not None,
                "hud": all(box is not None for box in (o.hp_box, o.lv_box, o.exp_box)), "bad": o.bad}
    every = {"tag": True, "snail": True, "mesos": True, "rope": True, "dot": True, "hud": True, "bad": None}
    assert seen(look(quiz.at + 1.0)) == every  # (its warning: nothing over the play area)
    assert seen(look(quiz.test_at + 1.0)) == dict(every, snail=False)
    assert seen(look(quiz.gone_at)) == every
    assert eyes.frame_counts["tag hidden"] == 0
    assert seen(look(board.test_at + 1.0)) == dict(every, tag=False, snail=False, mesos=False, rope=False)
    assert eyes.frame_counts["tag hidden"] == 1
    o = look(board.gone_at)
    assert o.bad == fakes.IN_THE_BOOTH and o.bad.kind == "picture"
    assert o.tag is None and o.dot is None and o.others == [] and o.ropes == []


def test_a_simulated_run_hands_the_player_s_cycles_to_its_eyes_and_its_alarm():
    """sim.scenarios.Sim: both its eyes (the stack's and the feed's) see the fake player's cycles as it has them at each
    look, one added after they were made too, and control.client's and control.alarm's alarm calls are the player's."""
    m = _test_map()
    sc = scenarios.Scenario("ld_cycles", lambda sim: None, (plat(m, 500, 400).id, 100.0), limit=50)
    with scenarios.Sim(m, sc) as sim:
        assert sim.eyes.sightings == sim.frames.sightings == sim.player.sightings == ()
        s = sim.player.lie_detector(sim.clock.now + 0.5, "mini-game")
        assert sim.eyes.sightings == sim.frames.sightings == sim.player.sightings == (s,)
        assert not client.alarm_up() and alarm.alarm_info() is None
        sim.clock.sleep(1.0)
        assert client.alarm_up() and alarm.alarm_info()["forms"] == ["mini-game"]


def test_in_the_simulator_a_lie_detector_that_cant_be_is_refused_and_its_cycles_stay_as_they_were_made():
    """FakePlayer.lie_detector refuses a cycle that can't be (Sighting): its time not one on the clock, an answer or a
    test's lead under 0 or not finite, a lead for a test seen first, a test unseen that was its first form or sent her to
    the Truth Booth (a negative answer had cleared the alarm before its sighting: never up, a walk through it played
    whole); one seen before now, or while a plan handed over already plays, whose cut was decided without it. A cycle
    can't be changed once added, nor the player's list of them (its `sightings`, a tuple: one put in out of order had
    let a plan play through the earlier)."""
    clock, w, player = _cycles()
    for bad in (dict(at=math.nan), dict(at=math.inf), dict(at=clock.now - 1.0),
                dict(at=clock.now + 1.0, form="mini-game notice", answered_s=-25.0),
                dict(at=clock.now + 1.0, form="mini-game notice", answered_s=math.inf),
                dict(at=clock.now + 1.0, form="mini-game notice", test_s=-1.0),
                dict(at=clock.now + 1.0, form="mini-game", test_s=3.0),
                dict(at=clock.now + 1.0, test_s=3.0),
                dict(at=clock.now + 1.0, form="mini-game", unseen=True),
                dict(at=clock.now + 1.0, form="quiz warning", unseen=True, answered_s=5.0, booth=True),
                dict(at=clock.now + 1.0, form="the quiz")):
        with pytest.raises(ValueError):
            player.lie_detector(**bad)
    assert player.sightings == ()
    walk = player.send(WALK, lead_ms=0, name="walk")
    with pytest.raises(ValueError, match="decided already"):
        player.lie_detector(clock.now + 0.5)  # (while the walk handed over plays)
    s = player.lie_detector(player.plans[walk].end)  # (from its end on: fine)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.answered_s = 3.0
    with pytest.raises(AttributeError):
        player.sightings = []
    assert player.sightings == (s,) and isinstance(player.sightings, tuple)


def test_in_the_simulator_a_test_the_spotter_doesnt_know_lets_the_alarm_clear_while_it_is_on_screen():
    """A cycle whose test the spotter doesn't know (`unseen`: the 2026-11-05 "Click all bats" quiz, after a warning seen
    late) shows nothing to the watchdog once the warning went: its alarm clears END_S after that, its forms the
    warning's alone, while the test is still on screen over the play area. A plan sent then plays whole, what a
    session's resume must hold back (owner question 36: not before the warning's lead and 10 s more, unless a test was
    among the forms). Its test seen, the same cycle never clears unanswered."""
    m = _test_map()
    clock, w, player = _cycles(m)
    eyes = fakes.FakeEyes(w, clock, m, cycles=lambda: player.sightings)
    s = player.lie_detector(clock.now + 1.0, "quiz warning", test_s=28.5, unseen=True)
    assert (s.test_at - s.at, s.gone_at, s.clear_at - s.test_at) == (28.5, None, END_S)
    assert fakes.Sighting(s.at, "quiz warning", test_s=28.5).clear_at is None
    clock.advance_to(s.test_at + 1.0)
    assert player.alarm_info()["forms"] == ["quiz warning"] and eyes._cover(clock.now) == fakes.lie_window("quiz")
    clock.advance_to(s.clear_at)
    assert not player.alarm_up() and player.alarm_info() is None and player.alarm_age() is None
    assert s.shown(clock.now) == "quiz" and eyes._cover(clock.now) == fakes.lie_window("quiz")  # (still up)
    walk = player.send(WALK, lead_ms=0, name="walk")
    assert player.wait(walk)["problems"] == []
    assert [e[1:] for e in player.played[walk][1]] == [e[1:] for e in WALK]


def test_in_the_simulator_a_splice_the_player_never_reaches_before_a_sighting_is_never_taken_and_nothing_stays_held():
    """A splice (client.splice: the navigator's, `held` the arrow her new start holds) handed over before a Lie
    Detector's sighting, its time after it: the real player halts the running plan at the sighting, lets go of every key
    and answers the splice it took 'cancelled', nothing pressed. So the fake player never takes it (`taken` False): the
    running plan is answered with the alarm and nothing is held after the sighting, nor pressed, an arrow the running
    plan would have pressed only past it neither (the review of C17: the arrow was held for good, `played` showing
    nothing). One taken over before the sighting answers the plan it took over from SPLICED, and is cut at it."""
    R, L = SIM_KEYS_PET.right.name, SIM_KEYS_PET.left.name
    for events, at_ms in (([[0, R, "down"], [3000, R, "up"]], 800),
                          ([[0, L, "down"], [300, L, "up"], [600, R, "down"], [3000, R, "up"]], 900)):
        clock, w, player = _cycles()
        s = player.lie_detector(clock.now + 0.5)
        walk = player.send(events, lead_ms=0, name="walk")
        clock.advance_to(s.at - 0.1)  # (the client's check passes: not up yet)
        flow = player.splice(walk, [[0, R, "down"], [800, R, "up"]], at_ms=at_ms, held=[R], name="flow")
        assert player.taken(flow) is False and player.trace.splices[-1][4] is False
        with pytest.raises(client.LieDetectorAlarm, match="all input stopped"):
            player.wait(walk)
        clock.advance_to(s.at + 30.0)
        w.advance(clock.now)
        assert w.held == {}
        assert all(t < s.at for _, played in player.played.values() for t, *_ in played)
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.5)
    walk = player.send([[0, R, "down"], [3000, R, "up"]], lead_ms=0, name="walk")
    clock.advance_to(s.at - 0.3)
    flow = player.splice(walk, [[0, R, "down"], [800, R, "up"]], held=[R], name="flow")  # (at once)
    assert player.wait(walk)["problems"] == [client.SPLICED]
    with pytest.raises(client.LieDetectorAlarm, match="all input stopped"):
        player.wait(flow)
    clock.advance_to(s.at + 30.0)
    w.advance(clock.now)
    assert player.taken(flow) is True and w.held == {}


def test_in_the_simulator_her_retreat_spliced_past_its_window_is_never_taken_and_nothing_stays_held():
    """Her retreat (kind `retreat`, let through with the alarm up) spliced by the navigator near her window's end
    (the notice's 9 s: alarm.retreat_window_s), the splice's time past it: the real player stops the running retreat
    there and lets go of every key, so the fake never takes the splice and nothing is held past the window (it was, 48 s
    on). One taken within the window is stopped at its end, as the retreat it took over from would have been."""
    WINDOW = retreat_window_s("mini-game notice")
    R, L = SIM_KEYS_PET.right.name, SIM_KEYS_PET.left.name
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.1, "mini-game notice")
    clock.advance_to(s.at + WINDOW - 1.0)
    away = player.send([[0, R, "down"], [3000, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
    clock.advance_to(s.at + WINDOW - 0.2)
    flow = player.splice(away, [[0, R, "down"], [500, R, "up"]], at_ms=1100, held=[R], name="flow", kind=RETREAT)
    assert player.taken(flow) is False
    clock.advance_to(s.at + 60.0)
    w.advance(clock.now)
    assert w.held == {}
    assert all(t < s.at + WINDOW for _, played in player.played.values() for t, *_ in played)
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.1, "mini-game notice")
    clock.advance_to(s.at + 2.0)
    away = player.send([[0, R, "down"], [3000, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
    clock.advance_to(s.at + 2.5)
    flow = player.splice(away, [[0, R, "down"], [3000, R, "up"], [3100, L, "down"], [9000, L, "up"]], at_ms=1000,
                         held=[R], name="flow", kind=RETREAT)
    clock.advance_to(s.at + 60.0)
    w.advance(clock.now)
    assert player.taken(flow) is True and w.held == {}
    played = player.played[flow][1]
    assert [e[1:] for e in played] == [[R, "up"], [L, "down"]] and all(t < s.at + WINDOW for t, *_ in played)


def test_in_the_simulator_with_the_alarm_up_a_splice_holds_only_what_its_kind_presses():
    """As the real player has it (control.player's Player._splice_refusal): with the alarm up, the keys a splice holds as
    it takes over are among its presses, so her retreat's are her moves, let go by its end, or it's never taken and
    nothing of it is pressed; the Lie Detector cursor's and OK's hold none (player.LIE_SPLICE: a move or a click alone);
    and her retreat isn't taken over from a plan but hers (player.RETREAT_SPLICE): the Lie Detector cursor's, a
    Violetta answer click its own check lets through, which plays on past the splice's time. The cursor plan C18 put
    here was one its own check refuses (two moves), over at its start: the splice went untaken for that alone, the
    rule never asked (the review of C18)."""
    from gamelab.control.alarm import LIE_OK
    from gamelab.control.player import RETREAT_SPLICE
    R, L, J = SIM_KEYS_PET.right.name, SIM_KEYS_PET.left.name, SIM_KEYS_PET.jump.name
    attack = SIM_KEYS_PET.attack.name
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.1, "mini-game notice")
    clock.advance_to(s.at + 1.0)
    away = player.send([[0, R, "down"], [600, R, "up"]], lead_ms=0, name="flow", kind=RETREAT)
    for held in ([attack], [L]):  # (not one of her moves; her arrow, its events never letting go of it)
        flow = player.splice(away, [[0, R, "down"], [300, R, "up"]], at_ms=100, held=held, name="flow", kind=RETREAT)
        assert player.taken(flow) is False
    for kind, events, held in ((LIE_CURSOR, [[0, "mouse", 309, 182]], [attack]),
                               (LIE_OK, [[0, "mouse", 784, 430], [1000, "lbutton", "down"], [1080, "lbutton", "up"]],
                                [J])):  # (each a form its kind's own check lets through)
        flow = player.splice(away, events, at_ms=100, held=held, name=kind, kind=kind)
        assert player.taken(flow) is False
        assert player._refused_at(player.plans[flow], s.at + 1.1).endswith(f"{held[0]} held)")
    flow = player.splice(away, [[0, R, "down"], [300, R, "up"]], at_ms=100, held=[R], name="flow", kind=RETREAT)
    clock.advance_to(s.at + 30.0)
    w.advance(clock.now)
    assert player.taken(flow) is True and w.held == {}
    assert {k for _, played in player.played.values() for t, k, *_ in played if t >= s.at} == {R}
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.1, "mini-game notice")
    clock.advance_to(s.at + 1.0)
    answer = [[0, "mouse", 527, 505], [1000, "lbutton", "down"], [1080, "lbutton", "up"]]  # (on its first button)
    cursor = player.send(answer, lead_ms=0, name="lie_cursor", kind=LIE_CURSOR)
    flow = player.splice(cursor, [[0, R, "down"], [1500, R, "up"]], at_ms=20, name="flow", kind=RETREAT)
    assert player.taken(flow) is False
    assert RETREAT_SPLICE in player._refused_at(player.plans[flow], s.at + 1.05)
    clock.advance_to(s.at + 30.0)
    w.advance(clock.now)
    assert w.held == {} and flow not in player.played
    assert [e[1:] for e in player.played[cursor][1]] == [e[1:] for e in answer]  # (played whole, the splice untaken)


def test_in_the_simulator_a_splice_refused_only_as_it_is_scheduled_lets_go_of_the_keys_it_held():
    """The fake player's backstop (FakePlayer._schedule): a plan refused for the Lie Detector as it's scheduled with keys
    held as it takes over (a splice's, which `splice` refuses before that) lets go of them there."""
    R, attack = SIM_KEYS_PET.right.name, SIM_KEYS_PET.attack.name
    clock, w, player = _cycles()
    s = player.lie_detector(clock.now + 0.1, "mini-game notice")
    clock.advance_to(s.at + 1.0)
    p = player.plans[player.send([[0, attack, "down"], [40, attack, "up"]], lead_ms=0, name="flow", kind=RETREAT)]
    w.key(clock.now + 0.05, R, True, "before")
    player._schedule(p, clock.now + 0.05, held={R})
    assert p.end == p.start and p.alarm.startswith(alarm.LIE_DETECTOR_ERROR)
    assert "isn't one of her moves' keys" in p.alarm
    clock.advance_to(s.at + 5.0)
    w.advance(clock.now)
    assert w.held == {}


def _hanging_at(y: float) -> dict:
    """Her retreat (retreat.retreat) as she hangs on Tree Dungeon's rope at 146 (between 30 above and 32 below), her feet
    at map y, the Lie Detector (its notice) seen as it starts: how it went, what played from the sighting on, where she
    is at her window's end, 9 s after it (`then`), and the log."""
    def run(sim):
        tour = sim.tour_stack()
        seen = sim.clock.now
        sim.player.lie_detector(seen, "mini-game notice")
        window = retreat_window_s("mini-game notice")
        then = {}
        sim.world.call_at(seen + window, lambda w: then.update(mode=w.mode, x=round(w.x), y=round(w.y),
                                                               safe=scenarios.safe_there(sim)))
        out = retreat.retreat(tour.h, log=sim.log)
        sim.clock.sleep(max(0.0, seen + window + 0.1 - sim.clock.now))
        sim.world.advance(sim.clock.now)
        played = sorted(e for kind, events in sim.player.played.values() for e in events)
        return {"retreat": out.record(), "played": played, "then": then}
    tr = scenarios.run_scenario(scenarios.Scenario("ld_rope", run, (32, 146.0), hanging=y, map_id=TREE))
    return dict(tr["result"], log="\n".join(tr["log"]))


def test_hanging_on_a_rope_as_safe_as_a_safe_place_she_stays_on_it():
    """Review, 2026-10-24: the retreat always got her off a rope first, the one the hunt waits on too (its rule 9); in the
    simulator, off the rope at -8 (its danger 0) and across the map, 9.2 s after the sighting. At y 62 on the rope at
    146 no monster reaches her (attack.danger, every spawn point's monster at its point): she stays, nothing pressed."""
    tree_map()
    out = _hanging_at(62.0)
    assert out["retreat"]["why"] == "here: a safe rope" and out["retreat"]["result"] == "stayed", out["log"]
    assert out["retreat"]["to"] == "the rope at x 146" and out["retreat"]["took"] < 1.5
    assert out["played"] == [] and "getting off" not in out["log"]
    assert out["then"]["mode"] == "rope" and out["then"]["safe"]


def test_hanging_on_a_rope_within_a_monsters_reach_she_gets_off_it_for_a_safe_place():
    """At y 22 on the same rope the Horny Mushrooms of 30, just above, reach her (danger 0.058 at her 774 HP of level 25,
    config.Character; 0.059 at 752): not a safe place. Off it
    at once, once her dot has shown her hanging (the navigator's look until she stands still, 2 s on a rope, skipped),
    onto a safe place by her window's end (9 s)."""
    m = tree_map()
    d = danger.of_map(m, danger.Her(752, 24))
    assert d.on_rope(next(r for r in m.ropes if r.x == 146), 22.0, None) > retreat.SAFE_DANGER
    out = _hanging_at(22.0)
    assert out["retreat"]["why"] != "here: a safe rope", out["log"]
    assert "on the rope at x 146 (danger 0.058 there): getting off" in out["log"]
    getting_off = next(line for line in out["log"].splitlines() if "getting off" in line)
    assert float(getting_off.split()[0]) < 1.0
    assert out["played"] and out["then"]["safe"], out["log"]


def test_a_test_seen_first_moves_her_nowhere():
    """The board seen first (no notice before it: the test itself): no window, so her retreat goes nowhere ("too
    late", nothing chosen), nothing of hers plays from the sighting on, and a retreat's plan is refused, the board on
    screen."""
    tree_map()
    base = scenarios.SCENARIOS["loop_tree_lie_detector"]
    tr = scenarios.run_scenario(dataclasses.replace(base, fn=scenarios.lie_detector(2.0, form="mini-game")))
    r, log = tr["result"], "\n".join(tr["log"])
    assert r["stopped"].startswith("Lie Detector") and (r["form"], r["window"]) == ("mini-game", 0.0), log
    assert r["retreat"]["result"] == "too late" and r["retreat"]["to"] is None, log
    assert r["after"] == [] and "the mini-game is on screen: nothing goes" in r["late_retreat"], r
    assert "the mini-game was seen first: no retreat: she stays where she is" in log


# --- the parker the agent runs: retreat_to_safety ----------------------------------------------------------------------

class _Ports:
    """What retreat_to_safety asks before it sends anything (gamelab.agent's ports, the simulator's): all well but what's
    given. `alarm`: the Lie Detector alarm's record (None: not up)."""

    def __init__(self, alarm=None, present=True, minimized=False, front=True, player=True):
        self.alarm = SimpleNamespace(info=lambda: alarm)
        self.window = SimpleNamespace(present=lambda: present, minimized=lambda: minimized, in_front=lambda: front)
        self.input = SimpleNamespace(up=lambda: player)


def test_retreat_to_safety_sends_nothing_when_blocked(monkeypatch):
    """The parker (retreat.retreat_to_safety): with the Lie Detector alarm up (but for its own retreat), the game
    minimized, behind another window or gone, the player down, its cancel set already, or the Lie Detector's terms with
    no time of the sighting (`since`: from now, its window would never be over; the review of C16 had her moved 11 s
    after it so), nothing is chosen or sent and the log says why; else `away` runs, from `since`, its Retreat the
    Outcome's, with the cancel's one check at her looks and glances and before her plans while it runs. It writes no
    file. The alarm goes by what the terms are (Why.kind), not by which preset: the Lie Detector's with numbers of its
    own goes too. A port that answers neither True nor False (None: it couldn't tell) blocks as well, saying so: the
    review of C16 had an unknown minimized() let a park go, the game in front (a minimized game can still be)."""
    went, said = [], []
    done = retreat.Retreat(1.0, Place(26, None, "a safe platform", 2.0), "arrived", 3.5, (26, 120.0))
    h = SimpleNamespace(senses=SimpleNamespace(checks=[], glance_checks=[]), log=said.append)

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        went.append((seen, why, log, rng))
        hooked.append(before_play is not None and before_play in h.senses.checks
                      and before_play in h.senses.glance_checks)
        return done
    hooked = []
    monkeypatch.setattr(retreat, "away", away)

    def refuse(*a, **k):
        raise AssertionError("a key sent")
    monkeypatch.setattr(client, "send", refuse)
    monkeypatch.setattr(client, "submit", refuse)
    rng = random.Random(1)

    def session(**ports):
        return SimpleNamespace(hunter=h, log=said.append, rng=rng, ports=_Ports(**ports))
    up, cancelled = {"reason": "Lie Detector", "time": "21:02:00"}, retreat.Cancel()
    cancelled.set()
    up_why, unseen = "the Lie Detector alarm is up: nothing moves her", "when the Lie Detector was seen isn't known"
    ld = dataclasses.replace(retreat.LIE_DETECTOR, seconds=9.0, window=9.0)  # (the Lie Detector's, its own numbers)
    for terms, ports, cancel, since, why in [(retreat.PARK, dict(alarm=up), None, None, up_why),
                                             (retreat.SAFETY, dict(alarm=up), None, None, up_why),
                                             (retreat.KEY_CHECK, dict(alarm=up), None, None, up_why),
                                             (retreat.PARK, dict(minimized=True), None, None, "the game is minimized"),
                                             (retreat.LIE_DETECTOR, dict(front=False), None, 3.0,
                                              "the game isn't in front"),
                                             (retreat.SAFETY, dict(present=False), None, None, "no game window"),
                                             (retreat.LIE_DETECTOR, dict(player=False), None, 3.0,
                                              "the player isn't running"),
                                             (retreat.PARK, {}, cancelled, None, "cancelled"),
                                             (retreat.LIE_DETECTOR, dict(alarm=up), None, None, unseen),
                                             (ld, dict(alarm=up), retreat.Cancel(), None, unseen),
                                             (retreat.PARK, dict(minimized=None), retreat.Cancel(), None,
                                              "whether the game is minimized isn't known"),
                                             (retreat.SAFETY, dict(present=None), None, None,
                                              "whether the game window is there isn't known"),
                                             (retreat.PARK, dict(front=None), None, None,
                                              "whether the game is in front isn't known"),
                                             (retreat.LIE_DETECTOR, dict(player=None), None, 3.0,
                                              "whether the player is running isn't known")]:
        out = retreat.retreat_to_safety(session(**ports), terms, cancel, since=since)
        assert out == retreat.Outcome(False, None, f"blocked: {why}", 0.0), (terms.label, out)
        assert out.said() == f"not parked: blocked: {why}" and said[-1] == f"{terms.label}: nothing sent: {why}"
    assert went == [] and h.senses.checks == [] and h.senses.glance_checks == []
    assert [w.kind for w in (retreat.LIE_DETECTOR, retreat.KEY_CHECK, retreat.SAFETY, retreat.PARK)] == \
        ["lie_detector", "key_check", "stop", "park"]
    assert (retreat.why_of(StopAsked()).kind, retreat.why_of(SafetyStop(300.0, 2.0, 5, 378.0)).kind) == ("park", "stop")
    out = retreat.retreat_to_safety(session(alarm=up), ld, retreat.Cancel(), since=12.5)
    assert went == [(12.5, ld, said.append, rng)] and hooked == [True]  # (its cancel's check at looks, glances, plans)
    assert h.senses.checks == [] and h.senses.glance_checks == []  # (... gone with it)
    assert out == retreat.Outcome(True, done.place, "arrived", 3.5, done) and out.said() == done.said()
    out = retreat.retreat_to_safety(session(), retreat.PARK)
    assert went[-1][1] is retreat.PARK and out.there and hooked[-1] is False  # (no cancel: nothing asked)


def test_retreat_to_safety_sends_nothing_with_the_lie_detectors_pass_dialog_seen_up(monkeypatch):
    """The owner's answer 2 of 2026-11-24's second round ("you can not move her if the 'successfully passed' dialog is
    still up", for every move of hers): ports with the pass dialog (the agent's: `dialog.look()`, the perception
    service's last look) seen up block every retreat and park, her retreat from a new Lie Detector's among them
    (retreat.DIALOG_UP: keys sent then would go to the dialog, not her), nothing chosen or sent; not seen, not known
    (another size, the look failing: the agent holds her moves on that itself after a Lie Detector) or a look that
    raises hold nothing here, nor do ports without it (the simulator's)."""
    went, said = [], []
    done = retreat.Retreat(1.0, Place(26, None, "a safe platform", 2.0), "arrived", 3.5, (26, 120.0))
    h = SimpleNamespace(senses=SimpleNamespace(checks=[], glance_checks=[]), log=said.append)
    monkeypatch.setattr(retreat, "away", lambda h, seen, why, log=None, rng=None, *, before_play=None:
                        went.append(why.kind) or done)

    def broken():
        raise OSError("no look")

    def session(look):
        ports = _Ports()
        if look is not None:
            ports.dialog = SimpleNamespace(look=look)
        return SimpleNamespace(hunter=h, log=said.append, rng=None, ports=ports)
    ld = dataclasses.replace(retreat.LIE_DETECTOR, seconds=9.0, window=9.0)
    for terms in (retreat.PARK, retreat.SAFETY, retreat.KEY_CHECK, ld):
        out = retreat.retreat_to_safety(session(lambda: (True, 12.0)), terms, since=time.monotonic() - 1.0)
        assert out == retreat.Outcome(False, None, f"blocked: {retreat.DIALOG_UP}", 0.0), terms.label
        assert said[-1] == f"{terms.label}: nothing sent: {retreat.DIALOG_UP}"
    assert went == []
    for look in (lambda: (False, 12.0), lambda: (None, None), broken, None):
        assert retreat.retreat_to_safety(session(look), retreat.PARK).there
    assert went == ["park"] * 4


def test_a_park_ends_at_her_next_look_glance_or_plan_once_the_pass_dialog_is_seen_up():
    """The review of S1Z-ld-dialog: a park begun on a look from before the game came to the front (the pass dialog not
    known then, so not blocked: the agent's own bring-forward, its first look a moment on) sent its plans on with the
    dialog seen up. With ports that have a pass dialog (the agent's), retreat_to_safety's one check, at a look, a
    glance and before a plan, ends it at the first that finds it seen up: DialogUp, "stopped: <it>", nothing sent from
    that look on, her last look saying where she is, its hooks taken off after it. In the simulator: a park from Tree
    Dungeon's floor, the dialog seen up 1.5 s in; with it not known all through, she gets there."""
    tree_map()

    def run(sim, seen_at=1.5):
        tour = sim.tour_stack()
        senses, looks, at, up = tour.h.senses, [], {}, [None]
        checks, start = list(senses.checks), len(sim.trace.plans)
        senses.listeners.append(lambda s: looks.append(len(sim.trace.plans)))  # (the plans sent by each look)

        def show(w):
            at.update(look=len(looks), sent=len(sim.trace.plans))  # (the look after this one raises)
            up[0] = True
        if seen_at is not None:
            sim.world.call_at(sim.clock.now + seen_at, show)
        ports = _Ports()
        ports.dialog = SimpleNamespace(look=lambda: (up[0], None, None))
        session = SimpleNamespace(hunter=tour.h, log=sim.log, rng=random.Random(1), ports=ports)
        out = retreat.retreat_to_safety(session, retreat.PARK, retreat.Cancel(), alarm_ends=True)
        return {"outcome": out.outcome, "there": out.there, "where": out.retreat.where, "looks": looks, "at": at,
                "start": start, "sent": len(sim.trace.plans), "checks": senses.checks == checks}

    tr = scenarios.run_scenario(scenarios.Scenario("park_dialog_up", run, (33, 0.0), map_id=TREE))
    out, log = tr["result"], "\n".join(tr["log"])
    assert isinstance(out, dict), (out, log)
    assert out["at"] and out["at"]["sent"] > out["start"], log  # (she was on her way when it showed)
    cut = out["at"]["look"]
    assert out["outcome"] == f"stopped: {retreat.DIALOG_UP}" and not out["there"] and out["where"] is not None, log
    assert out["sent"] == out["looks"][cut] and out["checks"], log  # (nothing sent from that look on)
    tr = scenarios.run_scenario(scenarios.Scenario("park_dialog_unknown", lambda sim: run(sim, None), (33, 0.0),
                                                   map_id=TREE))
    assert tr["result"]["there"], "\n".join(tr["log"])


def test_a_cancel_ends_a_park_at_its_next_look():
    """The agent's park (retreat.retreat_to_safety) ends where she is once its Cancel is set, from any thread (a hunt
    asked for while she parks, a stop): the look after it raises Cancelled (a Senses.checks entry, gone with the park;
    a glance or a plan before it would have: the tests below), nothing is sent from that look on, and the park says
    "cancelled", her last look saying where she is. In the simulator: a park from Tree Dungeon's floor, its Cancel set
    1.5 s in, on her way (her walk to the rope's foot, no glance in it); no lab file written."""
    tree_map()

    def run(sim):
        tour = sim.tour_stack()
        senses, cancel, looks, at = tour.h.senses, retreat.Cancel(), [], {}
        checks, start = list(senses.checks), len(sim.trace.plans)
        senses.listeners.append(lambda s: looks.append(len(sim.trace.plans)))  # (the plans sent by each look)

        def stop(w):
            at.update(look=len(looks), sent=len(sim.trace.plans))  # (the look after this one raises)
            cancel.set()
        sim.world.call_at(sim.clock.now + 1.5, stop)
        session = SimpleNamespace(hunter=tour.h, log=sim.log, rng=random.Random(1), ports=_Ports())
        out = retreat.retreat_to_safety(session, retreat.PARK, cancel)
        return {"outcome": out.outcome, "there": out.there, "said": out.said(), "where": out.retreat.where,
                "looks": looks, "at": at, "start": start, "sent": len(sim.trace.plans),
                "checks": senses.checks == checks}

    tr = scenarios.run_scenario(scenarios.Scenario("park_cancelled", run, (33, 0.0), map_id=TREE))
    out, log = tr["result"], "\n".join(tr["log"])
    assert isinstance(out, dict), (out, log)
    assert out["at"] and out["at"]["sent"] > out["start"], log  # (she was on her way when it was set)
    cut = out["at"]["look"]  # the look after it was set
    assert out["outcome"] == "cancelled" and not out["there"] and out["where"] is not None, log
    assert out["said"].startswith("not parked: cancelled"), out["said"]
    assert cut < len(out["looks"]) <= cut + 2, log  # that look, and the last one, which says where she is
    assert out["sent"] == out["looks"][cut], log  # nothing sent from that look on
    assert out["checks"] and not [f for f in tr["files"] if f.endswith(("parked.json", "park_note.json"))]


@pytest.mark.parametrize("first", ["look", "glance", "plan", "a chain or watched move", "her last look",
                                   "her last look, after a failed go"])
def test_a_cancel_is_taken_at_her_next_look_glance_or_plan_and_her_last_look_still_says_where_she_is(monkeypatch,
                                                                                                    first):
    """retreat_to_safety's cancel is one check, raised once, at a look (Senses.checks), at a glance (Senses.
    glance_checks: a chain's watch, a hang on a rope) and before a plan, once her lock is waited out (her retreat's
    Actions.hold_back: a plan she plays, a navigator's chain, Navigator.follow, and a watched move, Mover._watched,
    each go to the player as it returns): the first of them to find it set ends the retreat "cancelled" with nothing
    sent, and her last look (`_end`'s) goes through and says where she is. Set after the last look of the retreat's go
    (it arrived, or failed: the loop over), that last look is the first: it says "cancelled" and is taken again (the
    review of C16: its Cancelled was taken as no look, `where` None and `there` False with her on the place). Her
    looks, her navigator and its go faked: one go, the cancel set in it. The hunter's own actions ask nothing."""
    sent, said = [], []
    monkeypatch.setattr(client, "send", lambda events, **kw: sent.append(kw.get("name")))
    monkeypatch.setattr(client, "submit", lambda events, **kw: sent.append(kw.get("name")))
    senses, cancel, made = SimpleNamespace(checks=[], glance_checks=[]), retreat.Cancel(), {}

    def look(**kw):  # her look (on 26 at x 120), its checks after it
        s = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=26), x=120.0), monsters=[],
                            t=time.monotonic(), mode="ground", confidence=0.99)
        for check in senses.checks:
            check(s)
        return s

    def go(*a, **kw):  # her go: the cancel set on her way, then her next look, glance or plan; or none, and it's over
        cancel.set()
        if first == "look":
            look()
        elif first == "glance":
            for check in senses.glance_checks:
                check(SimpleNamespace(dot=(1.0, 1.0), hp=1.0))
        elif first == "plan":
            made["actions"].play([[0, "left", "down"], [40, "left", "up"]], "walk")
        elif first == "a chain or watched move":  # (as Navigator.follow and Mover._watched hand theirs over)
            made["actions"].hold_back([[0, "left", "down"], [40, "left", "up"]])
            client.send([[0, "left", "down"], [40, "left", "up"]], name="flow")
        elif first.endswith("failed go"):
            raise RuntimeError("a move the mover can't make from where she is")
        return SimpleNamespace(result="arrived", short="")
    nav = SimpleNamespace(mover=SimpleNamespace(locate=look), model=SimpleNamespace(ropes=[]), go=go,
                          _onto_platform=lambda s: s)

    def navigator(senses_, actions, model, **kw):
        made["actions"] = actions  # (her retreat's: Actions.moves_only)
        return nav
    monkeypatch.setattr(retreat, "Navigator", navigator)
    monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: Place(26, None, "a safe platform", 2.0))
    h = SimpleNamespace(actions=Actions(SIM_KEYS_PET), senses=senses, model=None, log=said.append, danger=None,
                        memory=None)
    terms = dataclasses.replace(retreat.SAFETY, tries=1)  # (one go: after it, her last look)
    session = SimpleNamespace(hunter=h, log=said.append, rng=random.Random(1), ports=_Ports())
    out = retreat.retreat_to_safety(session, terms, cancel)
    assert out.outcome == "cancelled" and out.retreat.where == (26, 120.0) and out.there, (first, out, said)
    assert out.said().startswith("parked on platform 26 (a safe platform)") and sent == [], (out.said(), sent)
    assert said[-1].startswith("SAFETY STOP: retreat over (cancelled): on platform 26 at x 120"), said
    assert senses.checks == [] and senses.glance_checks == [] and h.actions.before_play is None
    assert "hold_back" not in vars(h.actions) and "hold_back" in vars(made["actions"])  # (her retreat's alone)


@pytest.mark.parametrize("first", ["look", "glance", "plan", "a chain or watched move", "her last look"])
def test_alarm_ends_a_park_or_a_stops_retreat_at_her_next_look_glance_or_plan_once_the_alarm_is_up(monkeypatch,
                                                                                                     first):
    """retreat_to_safety's `alarm_ends` (the agent's parks and stops' retreats: gamelab.agent's Supervisor, which makes
    her retreat from the Lie Detector next): the player takes their plans (kind RETREAT) all through the alarm's
    window, so the Lie Detector's alarm come up while one runs is asked by the cancel's one check, after the cancel, at
    her looks and glances and before her plans: the first of them that finds it up ends it, "stopped: the Lie Detector
    alarm is up", nothing sent from it, her last look going through and saying where she is; first at that last look
    (her go over before it came), how it went stands. Without it (run_once's), and for the Lie Detector's own terms, the
    alarm stops nothing here, as before. Her looks, her navigator and its go faked as the cancel's test has them."""
    sent, said = [], []
    monkeypatch.setattr(client, "send", lambda events, **kw: sent.append(kw.get("name")))
    monkeypatch.setattr(client, "submit", lambda events, **kw: sent.append(kw.get("name")))
    senses, made, up = SimpleNamespace(checks=[], glance_checks=[]), {}, {}

    def look(**kw):  # her look (on 26 at x 120), its checks after it
        s = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=26), x=120.0), monsters=[],
                            t=time.monotonic(), mode="ground", confidence=0.99)
        for check in senses.checks:
            check(s)
        return s

    def go(*a, **kw):  # her go: the alarm up on her way, then her next look, glance or plan; or none, and it's over
        up["alarm"] = {"reason": "lie_detector", "retreat_s": 9.0}
        if first == "look":
            look()
        elif first == "glance":
            for check in senses.glance_checks:
                check(SimpleNamespace(dot=(1.0, 1.0), hp=1.0))
        elif first == "plan":
            made["actions"].play([[0, "left", "down"], [40, "left", "up"]], "walk")
        elif first == "a chain or watched move":  # (as Navigator.follow and Mover._watched hand theirs over)
            made["actions"].hold_back([[0, "left", "down"], [40, "left", "up"]])
            client.send([[0, "left", "down"], [40, "left", "up"]], name="flow")
        return SimpleNamespace(result="arrived", short="")
    nav = SimpleNamespace(mover=SimpleNamespace(locate=look), model=SimpleNamespace(ropes=[]), go=go,
                          _onto_platform=lambda s: s)

    def navigator(senses_, actions, model, **kw):
        made["actions"] = actions  # (her retreat's: Actions.moves_only)
        return nav
    monkeypatch.setattr(retreat, "Navigator", navigator)
    monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: Place(26, None, "a safe platform", 2.0))
    h = SimpleNamespace(actions=Actions(SIM_KEYS_PET), senses=senses, model=None, log=said.append, danger=None,
                        memory=None)
    ports = _Ports()
    ports.alarm = SimpleNamespace(info=lambda: up.get("alarm"))
    session = SimpleNamespace(hunter=h, log=said.append, rng=random.Random(1), ports=ports)
    terms = dataclasses.replace(retreat.SAFETY, tries=1)  # (one go: after it, her last look)
    out = retreat.retreat_to_safety(session, terms, retreat.Cancel(), alarm_ends=True)
    result = "arrived" if first == "her last look" else "stopped: the Lie Detector alarm is up"
    assert out.outcome == result and out.retreat.where == (26, 120.0) and out.there, (first, out, said)
    assert sent == [] and said[-1].startswith(f"SAFETY STOP: retreat over ({result}): on platform 26 at x 120"), said
    assert senses.checks == [] and senses.glance_checks == [] and h.actions.before_play is None

    if first == "look":  # (without it, or for the Lie Detector's own: its go goes on as before)
        for terms, ends in ((terms, False), (dataclasses.replace(retreat.LIE_DETECTOR, tries=1), True)):
            up.clear()
            out = retreat.retreat_to_safety(session, terms, retreat.Cancel(), since=time.monotonic(),
                                            alarm_ends=ends)
            assert out.outcome == "arrived", (terms.label, out)


@pytest.mark.parametrize("ends", ["the alarm", "her hunt's stop"])
@pytest.mark.parametrize("first", ["plan", "a chain or watched move"])
def test_a_retreat_the_hunt_makes_for_itself_ends_before_her_next_plan_with_no_look_or_glance_between(monkeypatch,
                                                                                                      first, ends):
    """away_till_alarm (a key check's retreat: behavior.keycheck._retreat) is asked before each plan her retreat's
    actions hand the player, once her attack lock is waited out (before_play: Actions.play's, and Actions.hold_back's,
    after which a navigator's chain, Navigator.follow, and a watched move, Mover._watched, hand theirs over), not only
    at her looks and glances: the Lie Detector's alarm come up with no look or glance before her next plan (her lock's
    wait after a throw is up to 0.9 s) ends it there, the plan not handed over, "stopped: the Lie Detector alarm is up"
    (the review of S1S-ld: no test failed without it); so does her hunt's stop that has nothing more of the agent's own
    sent (Hunter.stopping: a held or a hard stop), "cancelled" (the review of S1T-agent). Her last look goes through
    and says where she is. Her looks, her navigator and its go faked as the cancel's test has them."""
    sent, said, up = [], [], {}
    monkeypatch.setattr(client, "send", lambda events, **kw: sent.append(kw.get("name")))
    monkeypatch.setattr(client, "submit", lambda events, **kw: sent.append(kw.get("name")))
    monkeypatch.setattr(client, "alarm_up", lambda: "alarm" in up)
    senses, made = SimpleNamespace(checks=[], glance_checks=[], waits=[]), {}

    def look(**kw):  # her look (on 26 at x 120), its checks after it
        s = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=26), x=120.0), monsters=[],
                            t=time.monotonic(), mode="ground", confidence=0.99)
        for check in senses.checks:
            check(s)
        return s

    def go(*a, **kw):  # her go: the alarm up (or her hunt's stop asked) in her lock's wait, then her next plan alone
        up["alarm" if ends == "the alarm" else "stop"] = True
        if first == "plan":
            made["actions"].play([[0, "left", "down"], [40, "left", "up"]], "walk")
        else:  # (as Navigator.follow and Mover._watched hand theirs over)
            made["actions"].hold_back([[0, "left", "down"], [40, "left", "up"]])
            client.send([[0, "left", "down"], [40, "left", "up"]], name="flow")
        return SimpleNamespace(result="arrived", short="")
    nav = SimpleNamespace(mover=SimpleNamespace(locate=look), model=SimpleNamespace(ropes=[]), go=go,
                          _onto_platform=lambda s: s)

    def navigator(senses_, actions, model, **kw):
        made["actions"] = actions  # (her retreat's: Actions.moves_only)
        return nav
    monkeypatch.setattr(retreat, "Navigator", navigator)
    monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: Place(26, None, "a safe platform", 2.0))
    h = SimpleNamespace(actions=Actions(SIM_KEYS_PET), senses=senses, model=None, log=said.append, danger=None,
                        memory=None, stopping=lambda: "stopped (`tour --loop`'s end)" if "stop" in up else None)
    out = retreat.away_till_alarm(h, dataclasses.replace(retreat.KEY_CHECK, tries=1), said.append)
    result = "stopped: the Lie Detector alarm is up" if ends == "the alarm" else "cancelled"
    assert out.result == result and out.where == (26, 120.0) and sent == [], (out, sent, said)
    assert said[-1].startswith(f"KEY CHECK: retreat over ({result}): on platform 26 at x 120"), said
    assert senses.checks == [] and senses.glance_checks == [] and senses.waits == [] and h.actions.before_play is None


def test_a_cancel_set_while_her_looks_fail_ends_it_there_and_no_window_fix_goes(monkeypatch):
    """The review of C16: the cancel was asked at a look that passed (Senses.checks), a glance and a plan, not while her
    looks fail their checks (Senses.look takes them again for LOST_S, 3 s, longer while the window fix's first try is
    due), where the window fix (control.window_size.SizeFix: the game brought forward, Alt+Enter twice) ran unasked:
    a cancel set 0.1 s into a size fault had the game brought forward and Alt+Enter handed to the player after it, the
    park ending "stopped: LookLost" 3 s on. Now the cancel is asked at each failing look too (a Senses.waits entry),
    and no window fix goes while her hands are off (Senses.hands_off: her retreat), its last look's neither: it ends
    "cancelled" at the failing look after it, nothing brought forward or sent, her last look (where she is) given up
    at LOST_S as before. The real Senses.look loop and SizeFix (its STEADY_S 0.3 s), the window and the player faked,
    every look failing."""
    from gamelab import window
    from gamelab.control import window_size
    from gamelab.localization.senses import Senses
    from gamelab.perception.framecheck import Problem
    events, cancel, t0 = [], retreat.Cancel(), time.monotonic()

    def at(what):
        events.append((round(time.monotonic() - t0, 3), what, cancel.is_set()))

    class Feed:  # (no state to act on: the client another size, a fault the window fix mends)
        def look(self, senses, mobs, wide, loot, mesos_only, at_):
            if not cancel.is_set() and time.monotonic() - t0 >= 0.1:
                cancel.set()  # (the stop, 0.1 s into the fault)
                at("cancel set")
            return None

        def problem(self):
            return Problem("size", "the client is 1920x1080, not 1366x768")

        def bring_forward(self, problem):
            at("bring_forward")

    s = object.__new__(Senses)  # (the real Senses.look loop, its feed faked)
    s._feed, s.waits, s.hands_off = Feed(), [], lambda: h.retreating
    s._set_right = s.settled = s._looked = -1e18
    s.failed, s._failing, s.log, s.regains = {"looks": 0, "lost": 0}, None, lambda m: at("senses: " + m), False
    s.keyed = s.shows = (lambda: -1e18)
    s.checks, s.glance_checks, s.listeners = [], [], []
    monkeypatch.setattr(window_size, "STEADY_S", 0.3)
    monkeypatch.setattr(window, "find_game", lambda title: 1)
    monkeypatch.setattr(window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1920, "height": 1080})
    monkeypatch.setattr(window, "full_screen", lambda hwnd, area=None: False)
    monkeypatch.setattr(window, "foreground_title", lambda: "Chrome")
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: at("window.bring_to_front") or True)

    def submit(events_, **kw):
        at(f"client.submit {kw.get('name')}")
        raise client.PlayerError("not played")
    monkeypatch.setattr(client, "submit", submit)
    monkeypatch.setattr(client, "send", lambda *a, **k: at("client.send") or "x")
    s.window_fix = window_size.SizeFix("MapleStory", log=lambda m: at("fix: " + m), spot=lambda: None)
    nav = SimpleNamespace(mover=SimpleNamespace(locate=lambda **kw: s.look(mobs=kw.get("mobs", False),
                                                                           wide=kw.get("wide", False))),
                          model=SimpleNamespace(ropes=[]), _onto_platform=lambda sc: sc)
    monkeypatch.setattr(retreat, "Navigator", lambda *a, **k: nav)
    h = SimpleNamespace(actions=Actions(SIM_KEYS_PET), senses=s, model=None, log=lambda m: at("h: " + m),
                        danger=None, memory=None, retreating=False)
    session = SimpleNamespace(hunter=h, log=lambda m: at("log: " + m), rng=random.Random(1), ports=_Ports())
    out = retreat.retreat_to_safety(session, retreat.SAFETY, cancel)
    took = time.monotonic() - t0
    sent = [e for e in events if e[1].startswith(("window.bring_to_front", "client.", "bring_forward"))]
    assert sent == [], events  # (nothing brought forward or sent: hands off all along, after the cancel too)
    assert out.outcome == "cancelled" and not out.there and out.retreat.where is None, (out, events)
    assert took < 3.5, events  # (her last look given up at LOST_S, from the first that failed)
    assert s.waits == [] and s.checks == [] and s.glance_checks == []  # (the cancel's check gone with it)


def test_a_sighting_time_to_come_or_of_another_clock_sends_nothing(monkeypatch):
    """The review of C16: retreat_to_safety refused the Lie Detector's terms with no sighting time (`since`), but one to
    come, or a wall clock's (time.time() where time.monotonic is meant: an alarm record's `at` unconverted) passed:
    `away`'s "too late" never came (its start negative) and her trips' deadline was the window past it, so nothing but
    the player's cutoff bounded her moves. Now a `since` that isn't a time this clock has come to blocks any terms,
    nothing chosen or sent (fail closed, as for none); one of the past goes as before."""
    went, said = [], []
    monkeypatch.setattr(retreat, "away", lambda h, seen, why, log=None, rng=None, *, before_play=None: (
        went.append((seen, why.kind)) or retreat.Retreat(0.0, None, "too late")))
    h = SimpleNamespace(senses=SimpleNamespace(checks=[], glance_checks=[], waits=[]), log=said.append)
    session = SimpleNamespace(hunter=h, log=said.append, rng=random.Random(1), ports=_Ports())
    ld = retreat.lie_detector_terms(9.0, "mini-game notice")
    for since in (time.monotonic() + 10.0, time.time(), math.inf, math.nan, "12.5"):
        for terms, why in ((ld, "when the Lie Detector was seen isn't known"),
                           (retreat.SAFETY, "when it began isn't known")):
            out = retreat.retreat_to_safety(session, terms, retreat.Cancel(), since=since)
            assert out == retreat.Outcome(False, None, f"blocked: {why}", 0.0), (since, terms.kind, out)
            assert said[-1] == f"{terms.label}: nothing sent: {why}"
    assert went == []
    seen = time.monotonic() - 1.0
    retreat.retreat_to_safety(session, ld, retreat.Cancel(), since=seen)
    assert went == [(seen, "lie_detector")]  # (a time of the past: as before)


def test_a_cancel_ends_a_park_hanging_on_a_rope_at_her_next_glance(monkeypatch):
    """The review of C16: while her park hangs under a rope's top for the way up to clear (control.navigator's
    ROPE_HANG: up to HANG_S on glances alone, then the climb, `hang_up`), no look comes, so a cancel taken at looks
    alone let the climb go out up to 1.75 s after the stop. The agent's stop (gamelab.agent, C23: the park's Cancel set
    and every plan in flight cut, client.cut_running) is taken at her next glance (a Senses.glance_checks entry):
    nothing is sent from it on, the climb never goes, and the park ends "cancelled" a glance or two later, her last look
    having her on the rope. In the simulator: a park from Tree Dungeon's 19 (world seed 3, every monster), which hangs
    on the rope at 111 for a Green Mushroom on 18 by its top; the stop 0.3 s into the hang."""
    tree_map()
    from gamelab.control import navigator

    def run(sim):
        tour = sim.tour_stack()
        cancel, at, hangs, hang = retreat.Cancel(), {}, [], navigator.Navigator._hang

        def stop(w):  # (the agent's: the Cancel, then client.cut_running)
            at.update(t=sim.clock.now, sent=len(sim.trace.plans))
            cancel.set()
            for p in list(sim.player.order):
                if p.state not in ("withdrawn", "untaken", "cut") and sim.clock.now < p.end:
                    sim.player.cancel(p.id)

        def hanging(self, rope, y, why):
            hangs.append(round(rope.x))
            if len(hangs) == 1:
                sim.world.call_at(sim.clock.now + 0.3, stop)
            return hang(self, rope, y, why)
        monkeypatch.setattr(navigator.Navigator, "_hang", hanging)
        session = SimpleNamespace(hunter=tour.h, log=sim.log, rng=random.Random(3), ports=_Ports())
        out = retreat.retreat_to_safety(session, retreat.PARK, cancel)
        return {"outcome": out.outcome, "where": out.retreat.where, "hangs": hangs, "stopped": bool(at),
                "after": [p[1] for p in sim.trace.plans[at["sent"]:]] if at else None,
                "ended_s": sim.clock.now - at["t"] if at else None}

    tr = scenarios.run_scenario(scenarios.Scenario("park_cancelled_hanging", run, (19, 135.8), map_id=TREE, seed=3,
                                                   monsters="all"))
    out, log = tr["result"], "\n".join(tr["log"])
    assert isinstance(out, dict) and out["hangs"] and out["stopped"], (out, log)  # (it hung, the stop came in it)
    assert out["after"] == [] and "hang_up" not in [p[1] for p in tr["plans"]], (out, log)  # nothing sent from the stop
    assert out["outcome"] == "cancelled" and out["ended_s"] < 0.5, (out, log)  # (at her next glance, not seconds on)
    assert out["where"] is not None and out["where"][0] is None, (out, log)  # (her last look: on the rope)


@pytest.mark.parametrize("terms", ["SAFETY", "PARK"])
@pytest.mark.parametrize("start, first", [((33, 0.0), "flow"), ((7, -48.8), "drop")])
def test_a_cancel_while_her_first_plan_waits_out_her_attack_lock_lets_nothing_go(monkeypatch, start, first, terms):
    """The review of C16: a retreat or a park begun right after a throw (a stop's; the agent's park at a hunt's end)
    waits out her attack lock (Actions.hold_back; Actions.moves_only copies her locks) before her first plan goes, and
    a navigator's chain (Navigator.follow) or a watched move (Mover._watched) went to the player as that wait ended,
    unasked, so a stop in it (the Cancel set and every plan in flight cut, as C23's will be) was followed by her first
    chain or move, its keys in the world (from the floor: the chain handed over at 0.8 s, 'right' down 10 ms on). Asked
    as the wait ends (retreat._asked_before_plans), the cancel ends it there, "cancelled": nothing is sent from the
    stop on, and her last look has her where she was. In the simulator: from Tree Dungeon's floor (her first plan a
    chain) and from 7 (a drop, watched), her locks 0.8 s on, the stop 0.5 s in."""
    tree_map()
    from gamelab.control import actions as actions_mod
    from gamelab.control import mover, navigator
    hold, follow, watched = actions_mod.Actions.hold_back, navigator.Navigator.follow, mover.Mover._watched

    def run(sim):
        tour = sim.tour_stack()
        a, now, cancel, at, waits, went = tour.h.actions, sim.clock.now, retreat.Cancel(), {}, [], []
        a.lock_until = a.arrow_until = now + 0.8  # (her last throw just before: her attack and arrow locks)

        def waiting(self, events):  # (her plans' waits for her locks: from when to when)
            t = sim.clock.now
            hold(self, events)
            waits.append((t, sim.clock.now))

        def following(self, *args, **kw):  # (a chain on its way to the player)
            went.append("flow")
            return follow(self, *args, **kw)

        def watching(self, events, name):  # (a watched move on its way)
            went.append(name)
            return watched(self, events, name)

        def stop(w):  # (the agent's: the Cancel, then client.cut_running)
            at.update(t=sim.clock.now, sent=len(sim.trace.plans))
            cancel.set()
            for p in list(sim.player.order):
                if p.state not in ("withdrawn", "untaken", "cut") and sim.clock.now < p.end:
                    sim.player.cancel(p.id)
        monkeypatch.setattr(actions_mod.Actions, "hold_back", waiting)
        monkeypatch.setattr(navigator.Navigator, "follow", following)
        monkeypatch.setattr(mover.Mover, "_watched", watching)
        sim.world.call_at(now + 0.5, stop)
        session = SimpleNamespace(hunter=tour.h, log=sim.log, rng=random.Random(1), ports=_Ports())
        out = retreat.retreat_to_safety(session, getattr(retreat, terms), cancel)
        return {"outcome": out.outcome, "where": out.retreat.where, "went": went, "stopped": bool(at),
                "in_wait": bool(at) and any(t0 < at["t"] < t1 for t0, t1 in waits),
                "after": [p[1] for p in sim.trace.plans[at["sent"]:]] if at else None}

    tr = scenarios.run_scenario(scenarios.Scenario("cancelled_in_her_lock", run, start, map_id=TREE))
    out, log = tr["result"], "\n".join(tr["log"])
    assert isinstance(out, dict) and out["stopped"] and out["in_wait"], (out, log)  # (the stop came in her wait ...)
    assert out["went"] == [first], (out, log)  # (... her first plan's: a chain's, or a watched move's)
    assert out["after"] == [] and out["outcome"] == "cancelled", (out, log)  # nothing sent from the stop on
    assert out["where"] is not None and out["where"][0] == start[0], (out, log)  # (her last look: where she was)


# --- `park`: a dev command's park at its activity's end (`nav --walk`'s), on the agent's parks' terms --------------

PARK_AT, SAFE_AT = 27, 26  # (the walk's end park's place, far; her retreat's from the Lie Detector, 2 s away)
# The alarm file at the mini-game notice's sighting (its `at` added as it's written): her window 9 s
NOTICE_UP = {"reason": "lie_detector", "time": "21:02:00", "form": "mini-game notice", "seen_first": "mini-game notice",
             "retreat_s": 9.0, "forms": ["mini-game notice"]}


class _WalkWorld:
    """`python -m gamelab nav --walk` with its end park (behavior.retreat.park) and her retreat from the Lie Detector
    after it run as they are (retreat_to_safety, `_away`, gamelab.agent's Supervisor.run_once and its end handler, the
    dev commands' live ports: gamelab.agent.ports.LivePorts, the game's window and the player faked there, in front
    and up, the alarm file the test's own), on a fake world: her place a platform (`at`), each look of her navigator
    taking the checks her retreat's looks take (Senses.checks), each of its trips first the wait her plans take
    (Actions.hold_back, retreat_to_safety's check after it), then handed to the player and kept (`sent`: where to, and
    whether the Lie Detector's alarm was up). A trip to a place in `reach` gets her there; the walk's end park's place
    isn't in it to begin with (knocked back on the way, 30 s of it: she's where she was). The player takes
    `window_goes` trips with the alarm up (her window), then refuses the next (client.LieDetectorAlarm), as at her
    window's end; `refusal`, when set, is its answer to the next trip instead (`on_refusal` run as it's raised: the
    player's alarm file, written a few ms after its refusal). The walk itself is faked (`after_walk` runs at its
    end)."""

    def __init__(self, monkeypatch, said: list, window_goes: int = 3):
        from gamelab import __main__ as cli
        from gamelab import window
        from gamelab.behavior import walk
        from gamelab.control import rolling
        self.at, self.sent, self.reach, self.window_goes = 5, [], {SAFE_AT}, window_goes
        self.refusal = self.on_refusal = self.on_go = self.after_walk = None
        self.front = "MapleStory"
        self.senses = SimpleNamespace(checks=[], glance_checks=[], waits=[])
        self.hunter = SimpleNamespace(senses=self.senses, actions=SimpleNamespace(moves_only=self._moves_only),
                                      model=None, log=said.append, danger=None, memory=None, ocr_warm=None,
                                      navigator=lambda **kw: SimpleNamespace())
        monkeypatch.setattr(retreat, "Navigator", self._navigator)
        monkeypatch.setattr(retreat, "sure_look", lambda nav: nav.mover.locate(tries=retreat.LOCATE_TRIES))
        monkeypatch.setattr(retreat, "park_place", lambda h, nav, s, hang=True: Place(
            PARK_AT, None, "a safe platform", 0.0 if s.where.platform.id == PARK_AT else 30.0))
        monkeypatch.setattr(retreat, "choose", lambda h, nav, s, left, hang=True: Place(
            SAFE_AT, None, "a safe platform", 0.0 if s.where.platform.id == SAFE_AT else 2.0))
        monkeypatch.setattr(window, "find_game", lambda title: 4242)
        monkeypatch.setattr(window, "minimized", lambda hwnd: False)
        monkeypatch.setattr(window, "foreground_title", lambda: self.front)
        monkeypatch.setattr(client, "player_up", lambda: True)
        monkeypatch.setattr(cli, "_record", lambda command, map_id: None)
        monkeypatch.setattr(cli, "_to_game", lambda: True)
        monkeypatch.setattr(cli, "_freeze", lambda what, hunter=None: None)
        monkeypatch.setattr(cli, "_game_title", lambda: "MapleStory")
        monkeypatch.setattr(cli, "_hunter", lambda args, **kw: self.hunter)
        monkeypatch.setattr(cli, "_log", said.append)
        monkeypatch.setattr(walk, "walk", self._walk)
        monkeypatch.setattr(rolling, "ask", lambda seconds, name: {"folder": name})

    def nav_walk(self) -> int:
        """`python -m gamelab nav --walk 1`'s exit code."""
        from gamelab import __main__ as cli
        return cli.main(["nav", "--walk", "1"])

    @staticmethod
    def alarm(ago: float = 0.5) -> None:
        """The Lie Detector's alarm raised (its file), its mini-game notice seen `ago` s ago: her window 9 s."""
        client.ALARM.write_text(json.dumps(dict(NOTICE_UP, at=round(time.time() - ago, 3))), encoding="utf-8")

    def _walk(self, nav, model, rng, minutes=None, log=None, save=None):
        if self.after_walk is not None:
            self.after_walk()
        return []

    @staticmethod
    def _moves_only():
        return SimpleNamespace(hold_back=lambda events: None)

    def _look(self, **kw):
        s = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=self.at), x=0.0, y=0.0), monsters=[],
                            confidence=0.99, t=time.monotonic(), mode="ground")
        for check in list(self.senses.checks):  # (her look's checks: retreat_to_safety's among them)
            check(s)
        return s

    def _navigator(self, senses, actions, model, **kw):
        def go(platform, **kw):
            actions.hold_back([])  # (her trip's first plan waits for her locks: retreat_to_safety's check after it)
            up = client.alarm_up()
            if self.refusal is not None:
                refusal, self.refusal = self.refusal, None
                if self.on_refusal is not None:
                    self.on_refusal()
                raise refusal
            if up and sum(1 for _, was in self.sent if was) >= self.window_goes:
                raise client.LieDetectorAlarm(f"{alarm.LIE_DETECTOR_ERROR}: her retreat's window is over")
            self.sent.append((platform, up))
            if self.on_go is not None:
                self.on_go(platform)
            if platform in self.reach:
                self.at = platform
                return SimpleNamespace(result="arrived", short="")
            return SimpleNamespace(result="timeout", short="")
        return SimpleNamespace(mover=SimpleNamespace(locate=self._look), go=go, _onto_platform=lambda s: s)


def test_nav_walks_end_park_with_the_lie_detector_alarm_up_sends_nothing_and_her_retreat_from_it_follows(
        monkeypatch, capsys):
    """The review of C30: `nav --walk`'s end park (behavior.retreat.park, its one caller) asked nothing, so with the
    Lie Detector's alarm up (its notice seen as the walk's time ran out) its moves (kind RETREAT, which the player takes
    all through her window) went on for its own place, however far, the player's refusal at her window's end was
    swallowed (retreat._away), and her retreat from the Lie Detector was never made: "walk done", exit 0. Now it's the
    agent's park (retreat_to_safety, its ports asked first: the Supervisor's): with the alarm up nothing of it is sent,
    and the alarm raised from it ends the walk's activity as at any of its trips: her retreat from it within what's left
    of her window (the end handler: gamelab.agent's Supervisor.run_once), then the command stops on it, exit 3."""
    said = []
    world = _WalkWorld(monkeypatch, said)
    world.after_walk = world.alarm
    assert world.nav_walk() == 3
    out = capsys.readouterr().out
    assert world.sent == [(SAFE_AT, True)], said  # (nothing of the park: her retreat from the Lie Detector alone)
    assert "PARK: nothing sent: the Lie Detector alarm is up: nothing moves her" in said
    assert "LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first" in said
    assert any(line.startswith(f"LIE DETECTOR: retreat over (arrived): on platform {SAFE_AT}") for line in said), said
    assert "LIE DETECTOR: the Lie Detector at her park (not parked: blocked: the Lie Detector alarm is up: nothing " \
           "moves her)" in out and "walk done" not in out
    assert world.senses.checks == [] and world.senses.glance_checks == [] and world.senses.waits == []


def test_the_lie_detector_come_while_the_walks_end_park_goes_ends_it_at_her_next_look_and_her_retreat_follows(
        monkeypatch, capsys):
    """The review of C30: the notice seen as `nav --walk`'s end park sets off (its alarm file written as her first trip
    goes) ended nothing, her trips for the park's place going on under the alarm until the player refused one at her
    window's end, swallowed: "walk done", exit 0, her retreat from it never made. Now her next look ends the park there
    (retreat_to_safety's `alarm_ends`: "stopped: the Lie Detector alarm is up"), and her retreat from the Lie Detector
    follows at once, with what's left of her window; the command stops on it, exit 3."""
    said = []
    world = _WalkWorld(monkeypatch, said)
    world.on_go = lambda platform: world.alarm(0.1) if platform == PARK_AT else None
    assert world.nav_walk() == 3
    out = capsys.readouterr().out
    assert world.sent == [(PARK_AT, False), (SAFE_AT, True)], said  # (the park's first trip, then her retreat alone)
    assert any(line.startswith("PARK: retreat over (stopped: the Lie Detector alarm is up): on platform 5")
               for line in said), said
    assert any(line.startswith(f"LIE DETECTOR: retreat over (arrived): on platform {SAFE_AT}") for line in said), said
    assert "LIE DETECTOR: the Lie Detector at her park (not parked: stopped: the Lie Detector alarm is up, on the way " \
           f"to platform {PARK_AT})" in out and "walk done" not in out


@pytest.mark.parametrize("seen", ["a test seen first", "the notice seen"])
def test_the_players_refusal_of_the_walks_end_park_before_its_alarm_file_is_written_stops_the_walk_on_it(
        monkeypatch, capsys, seen):
    """The player sets its alarm and refuses (or cuts) the plan it's handed a few ms before it writes the alarm file:
    the park's refusal (client.LieDetectorAlarm) was swallowed in retreat._away, and with no alarm file to look at
    after it the walk went on to "walk done", exit 0 (the review of C30: `_away` swallows it). Now the park keeps it
    (Retreat.alarmed) and raises the alarm all the same, with her window as the refusal carried it (Retreat.alarm: the
    player's clock): the walk's end handler takes it, and the command stops on it, exit 3. A test seen first: no
    window, its test on screen (retreat.CLOSED), nothing sent; the notice seen: her retreat within its 9 s, the file
    not written yet. (Raised with no window, the handler polled the file for half a second and found none: "the Lie
    Detector's window isn't known", nothing sent in either.)"""
    said = []
    world = _WalkWorld(monkeypatch, said)
    form, window_s = ("mini-game", 0.0) if seen == "a test seen first" else ("mini-game notice", 9.0)

    def refused() -> None:  # (as the park sets off)
        world.refusal = client.LieDetectorAlarm(alarm.LIE_DETECTOR_ERROR, alarm={
            "age": 0.05, "retreat_s": window_s, "seen_first": form, "closed": window_s == 0.0})
    world.after_walk = refused
    assert world.nav_walk() == 3
    out = capsys.readouterr().out
    unknown = "LIE DETECTOR: the Lie Detector's window isn't known: she stays where she is"
    assert not client.ALARM.exists() and unknown not in said, said
    assert any(line.startswith(f"PARK: retreat over (stopped: {alarm.LIE_DETECTOR_ERROR}): on platform 5")
               for line in said), said
    if window_s:
        assert world.sent == [(SAFE_AT, False)], said  # (her retreat from it alone: none of the park's)
        assert "LIE DETECTOR: her window is 9 s from the sighting, the mini-game notice seen first" in said
        assert any(line.startswith(f"LIE DETECTOR: retreat over (arrived): on platform {SAFE_AT}") for line in said)
    else:
        assert world.sent == [], said
        assert any(line.startswith("LIE DETECTOR: seen ") and line.endswith(f"{retreat.CLOSED}: she stays where she is")
                   for line in said), said
    assert f"LIE DETECTOR: the Lie Detector at her park (not parked: stopped: {alarm.LIE_DETECTOR_ERROR}, on the way " \
           f"to platform {PARK_AT})" in out and "walk done" not in out


def test_the_players_closed_window_at_the_walks_end_park_wins_over_its_files_warning_alone(monkeypatch, capsys):
    """The review of C30: the park raised the Lie Detector's alarm afresh with no window (`park`), so the walk's end
    handler read hers from the alarm file alone. The player closes her window as a test shows within a glance of the
    warning's sighting, a few ms before it writes the test's form into the file (control.player's watchdog: its window
    closed first, then the file), so in that gap the file's warning (the notice, 9 s) won over the refusal's closed
    window: her retreat from it was handed to the player with the test on screen (its gate refusing it). Now the park
    raises it with the refusal's window (Retreat.alarm): closed, nothing sent; the command stops on it, exit 3."""
    said = []
    world = _WalkWorld(monkeypatch, said)

    def refused() -> None:  # (the notice seen 0.5 s before, the test on screen now: its window closed)
        world.refusal = client.LieDetectorAlarm(alarm.LIE_DETECTOR_ERROR, alarm={
            "age": 0.5, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": True})
        world.on_refusal = lambda: world.alarm(0.5)  # (its file as the player has it then: the notice alone)
    world.after_walk = refused
    assert world.nav_walk() == 3
    out = capsys.readouterr().out
    assert world.sent == [] and client.ALARM.exists(), said  # (nothing: neither the park's nor a retreat from it)
    assert any(line.startswith("LIE DETECTOR: seen ") and line.endswith(f"{retreat.CLOSED}: she stays where she is")
               for line in said), said
    assert f"LIE DETECTOR: the Lie Detector at her park (not parked: stopped: {alarm.LIE_DETECTOR_ERROR}, on the way " \
           f"to platform {PARK_AT})" in out and "walk done" not in out


def test_the_walks_end_park_asks_the_ports_first_as_the_agents_parks_do(monkeypatch, capsys):
    """`nav --walk`'s end park on the agent's parks' terms (retreat_to_safety: the Supervisor's live ports asked
    first): with all well it goes to its place and the walk is done (exit 0); with the game behind another window it
    sends nothing (nothing here brings the game forward), says so, and the walk is done all the same, exit 0, no Lie
    Detector up. Its ports' checks are taken off her looks after it either way."""
    said = []
    world = _WalkWorld(monkeypatch, said)
    world.reach = {SAFE_AT, PARK_AT}
    assert world.nav_walk() == 0
    assert world.sent == [(PARK_AT, False)] and "walk done" in capsys.readouterr().out
    assert any(line.startswith(f"walk: parked on platform {PARK_AT} (a safe platform), ") for line in said), said
    world.at, world.sent, world.front = 5, [], "Claude"
    del said[:]
    assert world.nav_walk() == 0
    assert world.sent == [] and "walk done" in capsys.readouterr().out
    assert "PARK: nothing sent: the game isn't in front" in said
    assert "walk: not parked: blocked: the game isn't in front" in said
    assert world.senses.checks == [] and world.senses.glance_checks == [] and world.senses.waits == []


# (loop_tree_lie_detector, _28 and _23 are checked with every scenario: test_sim's
# test_real_map_scenarios_show_what_they_are_there_for.)

# The sweep's hunt loop from 28 at x 247 on its monsters' own clock, as loop_tree_lie_detector had it until 2026-10-31
# (since, it starts on the floor and the sighting comes 2 s in: its docstring)
SWEEP_FROM = {"loop_tree_lie_detector": dict(start=(28, 247.0), realism=scenarios._CLOCK)}


def _sweep(name: str, seeds, times, only=None) -> list[dict]:
    """The scenario `name` over `seeds` and sighting `times` (her looks perception's, as `tour --loop` takes them); each
    run's result (the runs that fell out of the map before the sighting, a simulator effect on Tree Dungeon without
    group 0's walls, left out)."""
    base, out = dataclasses.replace(scenarios.SCENARIOS[name], **SWEEP_FROM.get(name, {})), []
    for seed in seeds:
        for after in times:
            def fn(sim, a=after):
                run = scenarios.lie_detector(a)
                return (scenarios.harness._only(run, only) if only else run)(sim)
            tr = scenarios.run_scenario(dataclasses.replace(base, seed=seed, fn=fn, limit=600))
            if isinstance(tr["result"], dict):
                out.append(dict(tr["result"], unmet=scenarios.unmet(tr, base), seed=seed, after=after))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name,only,share,seeds", [
    ("loop_tree_lie_detector", None, 0.7, range(1, 5)),
    ("loop_tree_lie_detector", None, 0.7, range(5, 9)),
    ("loop_tree_lie_detector_23", (23,), 0.9, range(1, 9))])
def test_on_most_seeds_she_is_on_a_safe_place_at_her_window_s_end(name, only, share, seeds):
    """The hunt loop on Tree Dungeon, the Lie Detector (its mini-game notice: her window 9 s, decision 1 of 2026-11-16;
    10 s until then, as the numbers below were counted) seen at 40, 75, 110 or 150 s, seeds 1-8: from the floor's crowd
    (the whole map hunted) 27 of 32 on a safe place 10 s after the sighting at master's head (2026-10-24: 70% asked, for
    room), the rest knocked back by the Green Mushrooms on 32 and 30 on the way; with her looks from the feed, as
    `tour --loop` takes them by default since then (each half of the seeds a test of its own: a run with the feed takes
    about 9 s), 24 of 29 (14 of 16 on seeds 1-4, 10 of 13 on 5-8, where three of seed 8's fell out of the map before the
    sighting); shooting 23 from 24, as live, 31 of 32 (47 of 48 over seeds 1-12). Since her jumps' attacks are weighed
    (2026-10-25): with the feed 28 of 32 (14 of 16 on each half), without it 26 of 32, shooting 23 from 24 32 of 32;
    with the review's fixes, 28 of 29 with the feed (16 of 16, 12 of 13), 24 of 31 without, 32 of 32 shooting 23 from
    24; with the ground's reach above 60 on again (reach.UP_BY_SEARCH), 28 of 29, 25 of 32 and 30 of 32. With every
    look perception's after her keys' effect (the perception service, 2026-10-25: no looks without it), 27 of 31 (15
    of 16, 12 of 15), and 32 of 32 shooting 23 from 24. On every run nothing but her moves after it (no attack,
    pick-up, pet food or mouse), and her retreat's moves refused past the player's window."""
    tree_map()
    runs = _sweep(name, seeds, (40.0, 75.0, 110.0, 150.0), only)
    # (the runs that fell out of the map before the sighting are left out, three of seed 8's with the feed: up to a
    # quarter of them and two more)
    assert len(runs) >= 3 * len(seeds) - 2, [(r["seed"], r["after"]) for r in runs]
    safe = sum(bool(r["then"].get("safe")) for r in runs)
    assert safe >= math.ceil(share * len(runs)), [(r["seed"], r["after"], r["retreat"]) for r in runs
                                                   if not r["then"].get("safe")]
    alone = "her moves alone after the sighting, no attack and no mouse"
    assert not [r for r in runs if alone in r["unmet"]]
    assert all("are over" in r["late_retreat"] for r in runs)
