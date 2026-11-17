"""On the Lie Detector, away to a safe place within 10 s (behavior.retreat; the user, 2026-10-24): where she goes
(`choose`, `nearest_safe_place`), that the hunt stops and the retreat runs there (`on_alarm`), with her moves alone
(Actions.moves_only), the parker the agent runs (`retreat_to_safety`: nothing sent when blocked, ended by its cancel),
and in the simulator the player seeing it (sim.fakes.FakePlayer.alarm_at) and the retreat on Tree Dungeon. The real-map
tests are skipped without the game data."""

import dataclasses
import math
import random
import time
from types import SimpleNamespace

import pytest

from gamelab import paths
from gamelab.attack import danger
from gamelab.behavior import retreat
from gamelab.behavior.retreat import Place, choose, on_alarm, trip_s
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import client
from gamelab.control.actions import Actions
from gamelab.control.alarm import PET_FOOD, RETREAT, RETREAT_S
from gamelab.control.timeline import SIM_KEYS_PET
from gamelab.localization import mapdata
from gamelab.motion.route import Planner
from gamelab.sim import scenarios

from test_sim import plat, tree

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

def test_on_the_alarm_the_retreat_runs_and_the_alarm_goes_on(monkeypatch):
    ran, said = [], []
    h = SimpleNamespace(log=said.append)
    went = retreat.Retreat(0.0)
    monkeypatch.setattr(retreat, "retreat", lambda hunter, log=None, rng=None: ran.append(hunter) or went)
    with on_alarm(h) as watch:
        pass  # no alarm: nothing
    assert ran == [] and watch.retreat is None
    with pytest.raises(client.LieDetectorAlarm):
        with on_alarm(h) as watch:
            raise client.LieDetectorAlarm("Lie Detector seen at 21:02:00")
    assert ran == [h] and watch.retreat is went
    with pytest.raises(client.PlayerError):  # any other error: no retreat
        with on_alarm(h):
            raise client.PlayerError("game not in front")
    assert ran == [h]

    def broken(hunter, log=None, rng=None):
        raise ValueError("rope out of reach")
    monkeypatch.setattr(retreat, "retreat", broken)
    with pytest.raises(client.LieDetectorAlarm):  # what goes wrong in the retreat doesn't hide the alarm
        with on_alarm(h):
            raise client.LieDetectorAlarm("x")
    assert said == ["retreat: failed (ValueError: rope out of reach)"]


def test_too_late_for_a_retreat_she_stays_and_nothing_is_sent(monkeypatch):
    said = []
    monkeypatch.setattr(client, "alarm_age", lambda: RETREAT_S + 1)
    out = retreat.retreat(SimpleNamespace(log=said.append, actions=None))
    assert out.result == "too late" and out.place is None and "she stays where she is" in said[0]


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

def test_in_the_simulator_the_player_stops_the_plan_running_at_the_sighting_then_takes_only_her_food_and_retreat():
    tree_map()

    def run(sim):
        keys, out = sim.keys, {}
        seen = sim.player.alarm_at = sim.clock.now + 0.2  # (the throw's arrow before, its attack key after)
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
        out["food"] = "error" not in client.submit(tap, lead_ms=0, name="pet_food", kind=PET_FOOD)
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
    assert "isn't one of her moves' keys" in out["retreat_attack"]
    assert out["food"] and out["retreat"] and out["up"] and out["age"] > 0
    after = [e for e in out["played"] if e[0] >= 0]
    assert [e[1:] for e in after] == [[PET_FOOD, "u", "down"], [PET_FOOD, "u", "up"],
                                      [RETREAT, "left", "down"], [RETREAT, "left", "up"]]
    assert all(e[2] == "right" for e in out["played"] if e[0] < 0)  # the throw's arrow went down; its attack never


def _hanging_at(y: float) -> dict:
    """Her retreat (retreat.retreat) as she hangs on Tree Dungeon's rope at 146 (between 30 above and 32 below), her feet
    at map y, the Lie Detector seen as it starts: how it went, what played from the sighting on, where she is 10 s after
    it (`then`), and the log."""
    def run(sim):
        tour = sim.tour_stack()
        seen = sim.player.alarm_at = sim.clock.now
        then = {}
        sim.world.call_at(seen + RETREAT_S, lambda w: then.update(mode=w.mode, x=round(w.x), y=round(w.y),
                                                                  safe=scenarios.safe_there(sim)))
        out = retreat.retreat(tour.h, log=sim.log)
        sim.clock.sleep(max(0.0, seen + RETREAT_S + 0.1 - sim.clock.now))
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
    onto 28 by 10 s."""
    m = tree_map()
    d = danger.of_map(m, danger.Her(752, 24))
    assert d.on_rope(next(r for r in m.ropes if r.x == 146), 22.0, None) > retreat.SAFE_DANGER
    out = _hanging_at(22.0)
    assert out["retreat"]["why"] != "here: a safe rope", out["log"]
    assert "on the rope at x 146 (danger 0.058 there): getting off" in out["log"]
    getting_off = next(line for line in out["log"].splitlines() if "getting off" in line)
    assert float(getting_off.split()[0]) < 1.0
    assert out["played"] and out["then"]["safe"], out["log"]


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
    assert not any(p.exists() for p in (paths.PARKED, paths.PARK_NOTE, paths.STOP_HUNT))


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
def test_on_most_seeds_she_is_on_a_safe_place_10_s_after_the_sighting(name, only, share, seeds):
    """The hunt loop on Tree Dungeon, the Lie Detector seen at 40, 75, 110 or 150 s, seeds 1-8: from the floor's crowd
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
    pick-up, pet food or mouse), and her retreat's moves refused past the player's 12 s."""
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
