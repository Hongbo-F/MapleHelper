"""The agent's care features (gamelab.agent.care), on test_supervisor's fake world: one Vitals fed every state of her
map (VitalsTap: queued on the perception client's thread, drained on the controller's, halted too and while a hunt
waits on the Lie Detector), the guard in the agent (GuardFeature: a pass every half second on her idle hunter, its
inputs the Supervisor's in memory, its park the Supervisor's in-process, its pushes; no pass with no game window; her
input looked at every tick, halted too and in any mode, for its check that someone plays her, not known when it
wasn't looked at lately), one PetCare for every hunter (PetFeature, share_pet; its wait asked right before each tend;
a hard stop or the agent's end stopping what it sends), what moved out of gamelab.__main__ (follow_keys, client_fit;
`resized` gone for the window fix's `misfit`), the map between hunts (gamelab.settings.resolve_map; none: no idle
hunter, the guard blind), the idle body's gc freeze and its perception clients closed as hunters are let go of, one
window fixer's count in memory (control.window_size.WindowFixer), and the window fix between hunts with the one gate of
the agent's own Alt+Enter (WindowFeature, FixGate: her pet's try goes by it too), on test_window_size's fake game, the
wrong resolution (a client windowed at another size than 1366x768) said and paged there, with no map and in a hunt."""

import dataclasses
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from gamelab import paths, settings
from gamelab.agent import care, ctl, marker
from gamelab.agent.session import HuntPolicy, HuntSession, Over
from gamelab.agent.states import State, WantedPark
from gamelab.agent.control import QUIT_WAIT_S
from gamelab.agent.supervisor import (BUILD_AGAIN_S, CLICK_S, DIALOG_LEFT, DIALOG_SIZE, DIALOG_UNKNOWN, KEPT_IN_USE,
                                      NO_MAP, NO_MAP_TO_HUNT, NOT_KNOWN, QUIT_TITLE, RESUME_WAITS, HardStop,
                                      Hunt, Park, Reply, Resume, Status, Stop, Supervisor, idle_yours)
from gamelab.agent.supervisor import DIALOG_TITLE, IDLE_LOOK, LOOK_FRONT, dialog_page_yours
from gamelab.agent.supervisor import DIALOG_UNSURE, KEPT_UNSEEN, KEPT_WHEN, QUIT_SIZE, QUIT_SIZE_END, UNSEEN_START
from gamelab.agent.supervisor import FRONT_UNSEEN, IN_USE, KEPT_ONCE
from gamelab.agent.supervisor import QUIT_SIZE_WAITS, QUIT_WAITS_OUT, RESTARTING
from gamelab.behavior import guard as g
from gamelab.behavior import pet as pet_module
from gamelab.behavior import retreat
from gamelab.behavior.guard import BLIND_S
from gamelab.behavior.retreat import Place, Retreat
from gamelab.behavior.safety import SafetyStop
from gamelab.behavior.vitals import DEAD_S, Vitals
from gamelab.control import client, player, window_size
from gamelab.localization.service import ServiceClient
from gamelab.localization.worldstate import WorldState
from gamelab.perception.framecheck import Problem

from test_pet import _Actions, _Eyes, _Game, _in_play
from test_pet import state, waiting  # noqa: F401 (fixtures: her pet's file, a PetWait on a fake window)
from test_supervisor import EPOCH, GAME, MAP, WENT, World, _grinds, _run, _seq, _spans, states  # noqa: F401 (states)
from test_supervisor import IDLE_HELD, LIE_OVER, OTHER_MAP
from test_window_size import BACK, MONITOR, Game

TITLE = "MapleStory"
UNHEARD = "Windows tells nothing of the foreground's changes"  # (the Supervisor here isn't told them: `_idle_never`)


NO_INPUT_S = 1e6  # s since Windows' last input when nobody's touched the PC for days (window.last_input_age's None is
                  # "it can't be told")


@pytest.fixture
def desk(monkeypatch, tmp_path):
    """What the guard reads of Windows and the lab, the test's: the window in front (`front`), the last input
    (`input_at`, the world's wall time; None: none for days, NO_INPUT_S), the player's log (none of its keys), the
    player up (its mutex held too: control.player.running, which the agent's gate asks, Supervisor.front_refused); her
    pet's file the test's own, its fullness 90 as of now; the agent's window fixer afresh. `world`: the fake world
    now."""
    d = SimpleNamespace(front=TITLE, input_at=None, world=None)
    monkeypatch.setattr(g.window, "foreground_title", lambda: d.front)
    monkeypatch.setattr(g.window, "last_input_age",
                        lambda: NO_INPUT_S if d.input_at is None else d.world.time() - d.input_at)
    monkeypatch.setattr(paths, "PLAYER_LOG", tmp_path / "player.log")
    monkeypatch.setattr(client, "player_up", lambda: True)
    monkeypatch.setattr(player, "running", lambda name=None: True)
    monkeypatch.setattr(paths, "PET", tmp_path / "pet.json")
    paths.PET.write_text(json.dumps({"level": 90.0, "at": time.time()}), encoding="utf-8")
    monkeypatch.setattr(window_size, "FIXER", window_size.WindowFixer())
    return d


class Feed:
    """Her idle hunter's perception service client as the guard reads it (`latest`): the newest state as the test
    sets it, her HP bar's share (`hp`) and her last touch (`touch`: when it was told); none with no game window or the
    game minimized. Its reads counted (`asked`). A VitalsTap takes its states (`on_state`), all of her map."""

    def __init__(self, world: World):
        self.world, self.hp, self.touch, self.asked = world, 0.9, None, 0
        self.on_state = None

    def latest(self, want, timeout=0.0, ask=True):
        self.asked += 1
        if not self.world.present or self.world.minimized:
            return None
        touch = None if self.touch is None else {"told": self.touch, "crowded": False}
        return SimpleNamespace(hp=self.hp, mp=0.5, hp_of=None, touch=touch)

    def touched(self) -> None:
        self.touch = self.world.t

    @staticmethod
    def on_map() -> bool:
        return True


def _hunter(world: World, said: list, feed: Feed) -> SimpleNamespace:
    """A fake hunter as the agent's care sees it: its log, its senses (the client `feed`, her eyes at 1366x768, a
    session's and her retreats' hooks), her actions (a pet food key; each food kept in `fed`), her HP's watch (the stop
    rule: under 20% of her bar), her pet food key trusted, what a session carries, and a Vitals of its own (the agent
    takes it away)."""
    fed = []
    return SimpleNamespace(
        log=said.append, clock=world, memory=object(), drops=object(), ledger=object(), ocr_warm=None, fed=fed,
        senses=SimpleNamespace(waits=[], listeners=[], checks=[], glance_checks=[], feed=feed,
                               eyes=SimpleNamespace(geo=SimpleNamespace(client=(1366, 768)))),
        actions=SimpleNamespace(keys=SimpleNamespace(pet_food=SimpleNamespace(name="u")),
                                feed_pet=lambda: fed.append(round(world.t, 2)) or True),
        _pet_key_trusted=lambda: True, _pet_doubted=lambda text: None,
        max_hp=None, hp_watch=SimpleNamespace(threshold=lambda most: 0.2 if most is None else 0.2 * most),
        vitals=Vitals())


def _agent(world: World, feed: Feed, *, map_id: int | None = MAP, calibrated=None, viewer=None, **kw) -> Supervisor:
    """The agent on `world` with its care features (care.install: `sup.tap`, `sup.guard`, `sup.pet`, `sup.window`; their
    `calibrated`, the window fix's `viewer`): her idle hunters and its sessions' hunters fakes reading `feed`, each kept
    in `sup.hunters` as it's built; its lines in `sup.said`. Its desktop's input age Windows' last input as the guard
    reads it (the desk's: window.last_input_age, as the live ports read it)."""
    said, hunters, sessions = [], [], []

    def idle(map_id):
        hunters.append(h := _hunter(world, said, feed))
        return h

    def session_for(policy):
        def stack(policy):
            hunters.append(h := _hunter(world, said, feed))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        session = HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                              again=lambda policy, before: stack(policy))  # (a fake's builds send nothing)
        sessions.append(session)
        return session
    sup = Supervisor(world.ports(), log=said.append, build=idle, session_for=session_for, map_id=map_id, **kw)
    sup.ports.desktop.input_age = lambda: g.window.last_input_age()  # (the desk's, looked up as it's asked)
    # (the key player's Lie Detector clicks as the live ports read them: its log's lines, the desk's player.log)
    sup.ports.input.lie_clicks = lambda: g.player_lie_clicks(world.time())
    sup.said, sup.hunters, sup.sessions = said, hunters, sessions
    sup.tap, sup.guard, sup.pet, sup.window = care.install(sup, TITLE, calibrated=calibrated, viewer=viewer)
    return sup


def _heard(world: World, sup: Supervisor, desk, game=None, since: float | None = None) -> Supervisor:
    """Windows telling the foreground's changes, as the agent's desktop thread tells them from its start
    (Supervisor.foreground: the gate on the agent's own bring-forward, a `ctl stop --quit`'s), or from `since` (till
    then nothing of the agent's brings the game forward: a quit's wait lasts though its own bring-forward goes at once
    once it may, the owner's answer 3 of 2026-11-25), and the game it brings to the front itself (World.bring_forward)
    in front for the guard's looks too: the desk's window, and `game`'s (a window fix's fake game) where given."""
    if since is None:
        sup.foreground(world.front)
    else:
        world.at(since, lambda: sup.foreground(world.front))
    world.told.append(sup.foreground)
    world.told.append(lambda front: setattr(desk, "front", TITLE))
    if game is not None:
        world.told.append(lambda front: setattr(game, "front", True))
    return sup


def _trips(monkeypatch, world: World, there=("park", "stop"), took: dict | None = None) -> list:
    """Her retreats and parks faked (behavior.retreat.away, as retreat_to_safety calls it): a plan of hers every
    0.25 s of the world's clock for its kind's time (`took`, 2 s by default), the one check before each (its cancel:
    "cancelled", she stays); there at its end for the kinds `there` names, else "too late". Each kept: (when it
    began, when it ended, its kind, how, its hunter)."""
    took, went = took or {}, []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        began, end = round(world.t, 2), world.t + took.get(why.kind, 2.0)
        try:
            while world.t < end - 1e-9:
                if before_play is not None:
                    before_play()
                world.send(why.kind)
                world.sleep(0.25)
        except retreat.Cancelled:
            went.append((began, round(world.t, 2), why.kind, "cancelled", h))
            return Retreat(0.0, None, "cancelled")
        ok = why.kind in there
        went.append((began, round(world.t, 2), why.kind, "there" if ok else "not there", h))
        return WENT if ok else Retreat(0.0, None, "too late")
    monkeypatch.setattr(retreat, "away", away)
    return went


def _guard_pages(world: World) -> list:
    """The guard's pages and how its parks came out: (title, critical, kind)."""
    return [(title, critical, kind) for _, title, _, critical, kind in world.pages if kind in ("guard", "park")]


# --- one Vitals ------------------------------------------------------------------------------------------------------

def test_the_vitals_tap_feeds_every_usable_state_of_her_map_in_order_and_nothing_on_the_clients_thread():
    """VitalsTap: the perception service client's receiver thread only queues each state it's handed (its on_state,
    under its lock), and only those usable and of its map, as `latest` hands them out; the controller thread drains
    them in order into the one Vitals, each at its wall time (WorldState.t is time.monotonic's). A hunter adopted: its
    client's states taken from then on, none of the one before's, drained at each of its looks. No file kept."""
    from gamelab.localization.service import ServiceClient
    seen = []

    class Seen(Vitals):
        def see(self, hp, mp, number=None, t=None):
            seen.append((threading.get_ident(), hp, mp, number, t))
            super().see(hp, mp, number, t)
    tap = care.VitalsTap(Seen())

    def client_of(name):
        feed = ServiceClient(name, acts=True, map_id=MAP, start=False, ensure=None, log=lambda line: None)
        feed._take(("welcome", {"pid": 1, "epoch": 1, "map": MAP}))
        return feed
    feed = client_of("pet")
    tap.attach(feed)
    now = time.monotonic()
    states_in = [WorldState(1, now - 0.3, True, hp=0.9, mp=0.5, hp_of=(1120, 1244), epoch=1),
                 WorldState(2, now - 0.2, False, why="the game is minimized", epoch=1),
                 WorldState(3, now - 0.1, True, bad=Problem("size", "the client is 1350x700"), epoch=1),
                 WorldState(4, now, True, hp=0.8, mp=0.4, epoch=1)]
    receiver = threading.Thread(target=lambda: [feed._take(("state", st)) for st in states_in])
    receiver.start()
    receiver.join()
    assert seen == []  # (nothing but its queue on the client's thread)
    shift = time.time() - time.monotonic()
    assert tap.drain() == 2 and tap.drain() == 0
    assert [(hp, mp, number) for _, hp, mp, number, _ in seen] == [(0.9, 0.5, (1120, 1244)), (0.8, 0.4, None)]
    assert {thread for thread, *_ in seen} == {threading.get_ident()}
    assert [t for *_, t in seen] == pytest.approx([states_in[0].t + shift, states_in[3].t + shift], abs=0.05)

    # The service moving to another map (another command's): its states aren't hers.
    feed._take(("welcome", {"pid": 1, "epoch": 1, "map": MAP, "next": 10000012}))
    feed._take(("state", WorldState(5, now, True, hp=0.1, mp=0.1, epoch=1)))
    assert tap.drain() == 0

    # A hunter adopted (a session's, say): its client's states from then on, drained at its looks.
    other = client_of("tour")
    hunter = SimpleNamespace(senses=SimpleNamespace(feed=other, listeners=[]))
    tap.adopt(hunter)
    tap.adopt(hunter)
    assert feed.on_state is None and other.on_state is not None and len(hunter.senses.listeners) == 1
    feed._take(("state", WorldState(6, now, True, hp=0.2, mp=0.2, epoch=1)))  # (not taken: the client before's)
    other._take(("state", WorldState(7, now, True, hp=0.7, mp=0.3, epoch=1)))
    hunter.senses.listeners[0](SimpleNamespace())  # (a look)
    assert [(hp, mp) for _, hp, mp, _, _ in seen[2:]] == [(0.7, 0.3)] and tap.status()["queued"] == 0


def test_vitals_are_fed_halted_too_and_while_a_hunt_waits_on_the_lie_detector(monkeypatch, desk, states):
    """Conflict 16: halted, no guard's pass and no pet's tend (nothing that sends input), but the one Vitals still fed:
    her death told while the agent is halted on the Lie Detector with no hunt, and while a hunt waits on it
    (run_session's `between`), as alert "vitals"."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    for posts, alarm_at in (((), 1010.0), (((1001.0, Hunt(HuntPolicy(0, 10.0))),), 1031.0)):
        states.clear()
        world = desk.world = World()
        _grinds(monkeypatch, world)
        _trips(monkeypatch, world)
        feed = Feed(world)
        sup = _agent(world, feed)
        world.lie_detector(alarm_at, alarm_at + 30.0)
        asked, tended = [], []
        real = sup.pet.care.tend
        sup.pet.care.tend = lambda **kw: tended.append(world.t) or real(**kw)
        for k, at in enumerate((alarm_at + 10.0, alarm_at + 10.0 + DEAD_S)):
            st = WorldState(k, 500.0 + 2 * k * DEAD_S, True, hp=0.0, mp=0.5, hp_of=(0, 1244))
            world.at(at, lambda st=st: (asked.append(feed.asked), feed.on_state(st)))
        _run(sup, world, alarm_at + 25.0, posts)
        (begin, end), = _spans(states, "halted (lie detector)", alarm_at + 25.0)
        died = [p for p in world.pages if p[1] == "She died"]
        assert len(died) == 1 and begin < died[0][0] < end and died[0][3:] == (True, "vitals"), posts
        assert asked[0] == asked[1] == feed.asked and not [t for t in tended if begin <= t < end], posts


def test_one_vitals_fed_by_every_state_tells_once_across_idle_and_hunting(monkeypatch, desk, states):
    """One Vitals, the agent's (the VitalsTap's, in memory), across its idle stretches and its hunts (test_guard's
    test_what_was_told_survives_a_new_process: lab/vitals.json kept what was told across the pet feeder's restarts
    around every hunt, each command with a Vitals of its own): her death told once while she idles, and not again while
    she hunts nor once the hunt is over, she dead in every state of hers it's fed (no hunter the agent builds keeps a
    Vitals of its own: a hunt's looks drain the one); alive again, it's re-armed, and her next death is told."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)
    feed = Feed(world)
    sup = _agent(world, feed)
    t = [500.0]

    # (a state of hers on the perception client's thread, twice DEAD_S after the one before: each is drained by itself,
    # at its wall time as that drain's clocks give it, VitalsTap.drain's shift, which moves by some microseconds from
    # one drain to the next: a pair exactly DEAD_S apart could come out just under it, her death not told at its second)
    def handed(hp):
        def hand():
            t[0] += 2 * DEAD_S
            feed.on_state(WorldState(int(t[0]), t[0], True, hp=hp, mp=0.5, hp_of=(round(hp * 1244), 1244)))
        return hand
    for at, hp in ((1003.0, 0.0), (1004.0, 0.0), (1030.0, 0.0), (1031.0, 0.0), (1090.0, 0.0), (1091.0, 0.0),
                   (1100.0, 0.5), (1101.0, 0.0), (1102.0, 0.0)):
        world.at(at, handed(hp))
    _run(sup, world, 1110.0, [(1010.0, Hunt(HuntPolicy(0, 1.0)))])
    (hunt_from, hunt_to), = _spans(states, "hunting", 1110.0)
    died = [p for p in world.pages if p[1] == "She died"]
    assert [p[3:] for p in died] == [(True, "vitals")] * 2, world.pages
    assert 1004.0 <= died[0][0] < hunt_from and died[1][0] >= 1102.0  # (told once, then again once she's lived)
    assert hunt_from < 1031.0 < hunt_to < 1090.0 and sup.sessions[0].over is Over.TIME_UP
    assert len(sup.hunters) == 2 and all(h.vitals is None for h in sup.hunters)  # (her idle hunter, the hunt's)
    assert sup.tap.status()["told"]["dead"] is not None and sup.tap.status()["zero"]


# --- the guard in the agent --------------------------------------------------------------------------------------------

def test_low_hp_parks_her_within_two_half_second_passes(monkeypatch, desk, states):
    """Her HP under the stop rule on two passes in a row, guard.GUARD_S apart: a second at most after it went under (the
    pet host's 1 s passes took up to 2), she parks: the guard's page first ("Parking her", critical, alert "guard"),
    its park the Supervisor's, in-process, on her idle hunter, then how it came out ("She's parked", alert "park");
    known parked then, her HP low alone parks her no more, past PARK_AGAIN_S too (her HP still under the rule)."""
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    world.at(1010.0, lambda: setattr(feed, "hp", 0.1))
    _run(sup, world, 1011.0 + g.PARK_AGAIN_S + 20.0)
    assert [(w[2], w[3]) for w in went] == [("park", "there")] and 1010.0 < went[0][0] <= 1011.0
    assert went[0][4] is sup.hunters[0] and len(sup.hunters) == 1  # (her idle hunter: none built for the park)
    assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")]
    assert "her HP is under the stop rule" in world.pages[0][2] and world.pages[1][2] == WENT.said()
    assert _seq(states) == ["waiting", "idle", "parking", "idle"]


def test_the_idle_tick_passes_every_half_second_and_a_pass_that_fails_stops_nothing(monkeypatch, desk, states):
    """The guard's passes between hunts go every guard.GUARD_S, half a second, on the Supervisor's ticks (the pet host's
    `_guarded` made one a second between its follows); a pass that fails (no state to take, say) is said once a kind
    and stops nothing: neither the passes after it nor her pet's tends, one in the very tick it failed in, as
    `_guarded` had it for the pet's care."""
    assert g.GUARD_S == 0.5
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    passes, tended = [], []
    real = sup.guard.pass_.tick

    def tick():
        passes.append(world.t)
        if world.t in (1000.5, 1060.0):
            raise ValueError("no state")
        return real()
    sup.guard.pass_.tick = tick
    sup.pet.care.tend = lambda **kw: tended.append(world.t)
    _run(sup, world, 1125.0)
    assert passes == [1000.0 + 0.5 * k for k in range(250)]  # (to 1124.5: the loop's last tick is 1124.75)
    assert [line for line in sup.said if "tick failed" in line] == [
        "agent: a feature's tick failed (ValueError: no state); it goes on"]
    assert tended == [1000.0, 1060.0, 1120.0] and world.pages == [] and _seq(states) == ["waiting", "idle"]


def test_the_agents_guard_reads_her_hp_against_the_stop_rule_as_the_hunters_reserve_has_it(desk):
    """GuardFeature's `latest` and `low` (the pet host's guard's, `_guard_pass`, moved), on the hunter the Supervisor
    holds between hunts: the perception service's newest state to act on through its client (no older than
    STATE_AGE_S, none waited for nor asked); her HP against the stop rule as the hunter's reserve has it (its
    hp_watch's threshold: in HP by her HP number, else her bar's share of her max HP); its pushes through the
    Supervisor's notifier, as alert "guard". With no hunter built yet: no state, and nothing under the rule."""
    world = desk.world = World()
    asked = []

    def latest(want, timeout, ask):
        asked.append((time.monotonic() - want.after, timeout, ask))
    hunter = SimpleNamespace(max_hp=1000, hp_watch=SimpleNamespace(threshold=lambda most: 378.0 if most else 0.5),
                             senses=SimpleNamespace(feed=SimpleNamespace(latest=latest)))
    sup = Supervisor(world.ports(), log=lambda line: None, map_id=MAP)
    p = care.GuardFeature(sup, TITLE, Vitals()).pass_
    assert p.latest() is None and not p.low(SimpleNamespace(hp=0.1, hp_of=(30, 1244))) and asked == []
    sup.hunter = hunter
    assert p.latest() is None and len(asked) == 1
    age, timeout, ask = asked[0]
    assert age == pytest.approx(g.STATE_AGE_S, abs=0.5) and timeout == 0.0 and ask is False
    assert p.low(SimpleNamespace(hp=0.9, hp_of=(300, 1244))) and not p.low(SimpleNamespace(hp=0.2, hp_of=(400, 1244)))
    assert p.low(SimpleNamespace(hp=0.3, hp_of=None)) and not p.low(SimpleNamespace(hp=0.4, hp_of=None))  # (of 1000)
    p.guard.push("t", "x", True)
    assert world.pages == [(1000.0, "t", "x", True, "guard")]


def test_waiting_with_no_game_window_the_guard_makes_no_pass_and_pushes_nothing(monkeypatch, desk, states):
    """Owner question 60: no game window, no pass at all (a closed game can't touch her): nothing pushed however long
    (a pet host already running pushed "The guard can't see her" 5 minutes on), a park wanted kept, and made once the
    game is back. Minimized, the passes go on: nothing to see, so after BLIND_S its one regular push, as before."""
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    passes, real = [], sup.guard.pass_.tick
    sup.guard.pass_.tick = lambda: passes.append(world.t) or real()
    world.present = False
    sup.wanted_park = WantedPark("`ctl stop` with no hunt running (no game window)", False, EPOCH + 1000.0, "ctl stop")
    back = 1000.0 + BLIND_S + 60.0
    world.at(back, lambda: setattr(world, "present", True))
    _run(sup, world, back + 30.0)
    assert not [t for t in passes if t < back] and not [p for p in world.pages if p[0] < back]
    assert [w[2] for w in went] == ["park"] and back <= went[0][0] <= back + 1.0
    assert _guard_pages(world) == [("Parking her", False, "guard"), ("She's parked", False, "park")]  # (a stop's note)

    world = desk.world = World()
    feed = Feed(world)
    sup = _agent(world, feed)
    world.minimized, desk.front = True, "Claude"
    _run(sup, world, 1000.0 + BLIND_S + 30.0)
    assert sup.guard.skipped is None and sup.state.value == "waiting"
    assert [(p[1], p[3], p[4]) for p in world.pages] == [("The guard can't see her", False, "guard")]
    assert world.pages[0][0] >= 1000.0 + BLIND_S and "the game isn't in front" in world.pages[0][2]


def test_waiting_on_a_minimized_game_a_wanted_park_is_told_and_nothing_brings_it_back(monkeypatch, desk, states):
    """The game minimized (WAITING: no idle hunter built on it), the guard's passes go on and nothing brings the game
    back: with no park wanted, nothing is pushed; a park wanted (an agent that died hunting: its crash marker, urgent)
    is told at once and once, critical, "She can't park yet" (the game isn't in front), where the pet host said it
    itself as it started on a minimized game (`_said_minimized`). Restored and in front, her idle hunter built, she
    parks, the game's return waited out (BACK_S twice over)."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("she never steals the focus"))
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    world.minimized, world.front, desk.front = True, False, "Claude"
    sup = _agent(world, Feed(world))
    _run(sup, world, 1060.0)
    assert world.pages == [] and went == [] and world.sent == [] and sup.hunters == []
    assert sup.guard.skipped is None and _seq(states) == ["waiting"]

    states.clear()
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    world.minimized, world.front, desk.front = True, False, "Claude"
    sup = _agent(world, Feed(world))
    sup.guard.on_start({"pid": 4242, "state": "hunting", "activity": "tour"})
    assert (sup.wanted_park.urgent, sup.wanted_park.by) == (True, "crash")
    back = 1100.0

    def restored():
        world.minimized, world.front, desk.front = False, True, TITLE
    world.at(back, restored)
    _run(sup, world, back + 60.0)
    assert _guard_pages(world) == [("She can't park yet", True, "guard"), ("Parking her", True, "guard"),
                                   ("She's parked", False, "park")]
    assert world.pages[0][0] == 1000.0 and "the game isn't in front: she parks once it's put right" in world.pages[0][2]
    assert [(w[0], w[2], w[3]) for w in went] == [(back + 2 * g.BACK_S, "park", "there")]
    assert world.sent and all(t >= back + 2 * g.BACK_S for t, _ in world.sent)
    assert _seq(states) == ["waiting", "idle", "parking", "idle"]


def test_the_guards_park_runs_in_process_on_her_idle_hunter_and_says_how_it_came_out(monkeypatch, desk, states):
    """Touched twice within TOUCH_WITHIN_S: the guard's page ("Parking her", critical), its park made by the Supervisor
    on her idle hunter in the agent's own process (nothing started detached: the conftest refuses it), then how it
    came out pushed as `nav --park --tell` did: "She's parked" (regular) there, "She can't park" (critical, how it came
    out) not; one park, its cool-down after."""
    for there, title, critical, said in ((("park",), "She's parked", False, WENT.said()),
                                         ((), "She can't park", True, "not parked: too late")):
        states.clear()
        world = desk.world = World()
        feed = Feed(world)
        went = _trips(monkeypatch, world, there=there)
        sup = _agent(world, feed)
        world.at(1010.0, feed.touched)
        world.at(1012.0, feed.touched)
        _run(sup, world, 1040.0)
        assert [(w[2], w[4]) for w in went] == [("park", sup.hunters[0])] and len(sup.hunters) == 1
        assert 1012.0 <= went[0][0] <= 1012.5
        assert _guard_pages(world) == [("Parking her", True, "guard"), (title, critical, "park")]
        assert "she's being touched" in world.pages[0][2] and world.pages[1][2] == said
        assert sup.last_outcome.by == "the guard" and (sup.wanted_park is None) == bool(there)
        assert _seq(states) == ["waiting", "idle", "parking", "idle"]


def test_the_guards_episode_outlasts_its_own_park_and_a_hunts_start_begins_afresh(monkeypatch, desk, states):
    """The guard's episode is in memory across its own park (IDLE, PARKING, IDLE: test_guard's
    test_its_state_survives_the_pet_feeder_being_stopped_for_the_park, whose lab/guard.json kept it across the pet
    feeder the babysitter stopped and started for the park): touched again right after it, within PARK_AGAIN_S, no
    second park and nothing pushed again (its cool-down, its alert told). A hunt's start begins it afresh
    (hunt_began: a new Guard, no episode, no cool-down, nothing told), so touched again after the hunt, still within
    PARK_AGAIN_S of its first park, she parks at once and the guard's page goes again."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    for at in (1010.0, 1012.0, 1020.0, 1022.0, 1104.0, 1106.0):
        world.at(at, feed.touched)
    kept = []
    world.at(1030.0, lambda: kept.append((sup.guard.guard, dict(sup.guard.guard.state))))
    _run(sup, world, 1130.0, [(1040.0, Hunt(HuntPolicy(0, 1.0)))])
    assert 1106.0 - 1012.0 < g.PARK_AGAIN_S  # (the cool-down of the guard before the hunt would have held it)
    [(before, episode)] = kept
    assert episode["parks"] == 1 and episode["told"] == ["parking"] and episode["pending"]  # (touched again: held)
    assert [(round(w[0]), w[2], w[3]) for w in went] == [  # (the guard's, the hunt's at its time up, the guard's)
        (1012, "park", "there"), (1100, "park", "there"), (1106, "park", "there")]
    assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")] * 2
    assert sup.guard.guard is not before and sup.guard.guard.state["parks"] == 1
    assert _seq(states) == ["waiting", "idle", "parking", "idle", "hunting", "parking", "idle", "parking", "idle"]


def test_a_hunts_start_clears_the_guards_note_parked_row_and_episode(monkeypatch, desk, states):
    """A hunt's start (`ctl hunt`) begins the guard afresh, as a dev command's claim of lab/hunt.json did (test_guard's
    test_a_hunt_claims_its_entry_a_live_ones_stays_a_parks_goes_and_only_an_old_request_is_cleared: the guard's note,
    lab/parked.json and lab/guard.json gone): the park wanted (its note), how her last park came out (whether she's
    known parked) and its episode (its cool-down, its parks, the alerts told) all over at once, before the hunt's
    stack is built: the Supervisor's wanted_park and last_outcome reset, then GuardFeature.hunt_began's new Guard and
    Pass. The note isn't made after the hunt either, nor anything pushed of the hunt's own park."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    wanted = WantedPark("not parked: blocked: the game isn't in front", False, EPOCH + 1020.0, "ctl park")
    world.at(1020.0, lambda: setattr(sup, "wanted_park", wanted))  # (a park wanted: the guard's note)
    seen, real = [], sup.guard.hunt_began
    world.at(1029.0, lambda: seen.append((sup.wanted_park, sup.last_outcome, sup.guard.guard, sup.guard.pass_,
                                          dict(sup.guard.guard.state))))

    def hunt_began():
        real()
        seen.append((sup.wanted_park, sup.last_outcome, sup.guard.guard, sup.guard.pass_, dict(sup.guard.guard.state)))
    sup.guard.hunt_began = hunt_began
    _run(sup, world, 1120.0, [(1030.0, Hunt(HuntPolicy(0, 1.0)))])
    (note, out, guard, pass_, episode), (note_after, out_after, guard_after, pass_after, episode_after) = seen
    assert note is wanted and out.by == "the guard" and out.there  # (known parked, a park wanted all the same)
    assert episode["parks"] == 1 and episode["told"] == ["parking"] and episode["pending"]
    assert note_after is None and out_after is None and episode_after == {}
    assert guard_after is not guard and pass_after is not pass_ and pass_after.guard is guard_after
    assert [(round(w[0]), w[2]) for w in went] == [(1012, "park"), (1090, "park")]  # (the guard's; the hunt's)
    assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")]
    assert sup.wanted_park is None and sup.last_outcome.by == "the hunt's time up"


def test_only_hunting_parking_and_retreating_hold_the_guard(desk):
    """What hunts now as the guard's passes see it (Pass.busy: GuardFeature's, by the Supervisor's state, in place of a
    dev command's claim of lab/hunt.json, which only a command that hunts made: test_guard's
    test_only_a_hunting_command_claims_the_entry): hunting, parking or retreating hold it (what runs, by its telemetry
    name, and the state), so a pass that something sets off starts no park and pushes nothing; IDLE and WAITING don't,
    and the same pass parks her. (Halted, no pass is made at all: conflict 16,
    test_vitals_are_fed_halted_too_and_while_a_hunt_waits_on_the_lie_detector.)"""
    world = desk.world = World()
    feed = Feed(world)
    sup = Supervisor(world.ports(), log=lambda line: None, map_id=MAP)
    sup.hunter = _hunter(world, [], feed)
    feature = care.GuardFeature(sup, TITLE, Vitals())
    held = {}
    for state, activity in ((State.WAITING, None), (State.IDLE, None), (State.HUNTING, "tour"),
                            (State.PARKING, "nav-park"), (State.RETREATING, "tour")):
        sup.state, sup.activity = state, activity
        held[state] = feature.pass_.busy()
    assert held == {State.WAITING: None, State.IDLE: None, State.HUNTING: {"command": "tour", "state": "hunting"},
                    State.PARKING: {"command": "nav-park", "state": "parking"},
                    State.RETREATING: {"command": "tour", "state": "retreating"}}
    parks = []
    feature.guard.start_park = lambda: parks.append(world.t)
    feed.hp = 0.1  # (under the stop rule: it sets the passes off)
    for state, activity in ((State.HUNTING, "tour"), (State.PARKING, "nav-park"), (State.RETREATING, "tour")):
        sup.state, sup.activity = state, activity
        assert [feature.pass_.tick() for _ in range(3)] == [None] * 3, state
    assert parks == [] and world.pages == []
    sup.state, sup.activity = State.IDLE, None
    assert feature.pass_.tick() == "park" and parks == [world.t]
    assert [(p[1], p[3], p[4]) for p in world.pages] == [("Parking her", True, "guard")]


def test_a_safety_stops_retreat_that_got_her_there_leaves_her_known_parked_against_low_hp_alone(monkeypatch, desk,
                                                                                                 states):
    """Decision 4 and the guard: a safety stop's retreat that got her to a safe place (the session over, IDLE) leaves
    her known parked (the Supervisor's last outcome, in place of lab/parked.json): her HP low alone parks her no more,
    nothing of the guard's pushed; a touch there does (it's no safe place after all). The guard is afresh from the
    hunt's start (hunt_began)."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    before = sup.guard.guard
    world.at(1011.0, lambda: (setattr(feed, "hp", 0.1), setattr(world, "failure", SafetyStop(300.0, 2.0, 5, 378.0))))
    world.at(1100.0, feed.touched)
    world.at(1110.0, feed.touched)
    _run(sup, world, 1130.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
    assert sup.sessions[0].over is Over.SAFETY_STOP and sup.guard.guard is not before
    assert [w[2] for w in went] == ["stop", "park"] and 1110.0 <= went[1][0] <= 1110.5
    assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")]
    assert world.pages[0][1] == "MapleStory: her HP stayed low"  # (the stop's own page, first)


def test_after_a_lie_detector_the_guards_note_parks_her_once_unless_shes_played_by_hand(monkeypatch, desk, states):
    """C23's change 1 in the guard: the Lie Detector cleared with no hunt to resume leaves a park wanted (by "lie
    detector"), the guard's note like any other. Played by hand (the person answering the test at the keyboard): no
    retreat of the agent's own (by_hand is the guard's check), and at the clear the guard leaves her where she is, the
    note over, nothing sent. Nobody playing (her retreat from it short of a safe place): the guard parks her, once."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    for t in range(1001, 1060):  # (a key of theirs every second, the game in front)
        world.at(float(t), lambda: setattr(desk, "input_at", world.time()))
    notes = []
    world.at(1033.0, lambda: notes.append(sup.wanted_park))
    world.lie_detector(1010.0, 1030.0)
    _run(sup, world, 1060.0)
    assert notes == [None] and sup.wanted_park is None  # (the note made at the clear, and over at the next pass)
    assert went == [] and world.sent == [] and _guard_pages(world) == []
    assert "agent: no park of its own after the Lie Detector: a park wanted, the guard's (by hand or not)" in sup.said
    assert _seq(states) == ["waiting", "idle", "halted (lie detector)", "idle"]

    states.clear()
    desk.input_at = None
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world, there=("park",))
    sup = _agent(world, feed)
    world.lie_detector(1010.0, 1030.0)
    _run(sup, world, 1100.0)
    assert [(w[2], w[3]) for w in went] == [("lie_detector", "not there"), ("park", "there")]
    assert 1030.0 + 2.0 <= went[1][0] <= 1030.0 + 3.0
    assert _guard_pages(world) == [("Parking her", False, "guard"), ("She's parked", False, "park")]
    assert world.pages[0][2] == "after the Lie Detector (HP 90%), no hunt running; she's going to a safe place"
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle", "parking", "idle"]


def test_come_from_another_window_to_answer_the_lie_detector_by_hand_no_park_after_it(monkeypatch, desk, states):
    """C23's change 1 with the person not at the game when it came: busy in another window as the Lie Detector comes
    (no retreat: the game behind), they come to the game at 1015 and answer it by hand, clicks to 1028, then read.
    Her input looked at every tick, halted too (GuardFeature.drain): the game come to the front at 1015, their clicks
    from BACK_S after it theirs, so at the clear the guard's note after the Lie Detector is left (by hand): no park
    within HAND_S of their last click, nor after, nothing pushed. (A look only at its passes, none halted, took the game
    as come at the first pass after the clear and their clicks as what brought it: parked at 1042.)"""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world, there=("park",))
    sup = _agent(world, feed)
    desk.front, world.front = "Chrome", False
    for t in range(1001, 1010):  # (typing in their own window)
        world.at(float(t), lambda: setattr(desk, "input_at", world.time()))

    def to_the_game():
        desk.front, world.front = TITLE, True
    world.at(1015.0, to_the_game)
    for t in range(1016, 1029, 2):  # (its answer, clicked)
        world.at(float(t), lambda: setattr(desk, "input_at", world.time()))
    notes = []
    world.at(1033.0, lambda: notes.append(sup.wanted_park))
    world.lie_detector(1010.0, 1030.0)
    _run(sup, world, 1028.0 + g.HAND_S + 30.0)
    assert went == [] and world.sent == [] and _guard_pages(world) == []
    assert "agent: the Lie Detector, no hunt running: she stays where she is, nothing sent (the game isn't in front)" \
        in sup.said
    assert "agent: no park of its own after the Lie Detector: a park wanted, the guard's (by hand or not)" in sup.said
    assert notes == [None] and sup.wanted_park is None  # (the note made at the clear, left at the pass after it)
    assert _seq(states) == ["waiting", "idle", "halted (lie detector)", "idle"]


def _ran(world: World, what: str) -> None:
    """A line of the key player's log as it writes one for each plan it takes, played or refused ("HH:MM:SS ran <plan>:
    <its error or ok>", control.player._serve), at the world's wall time now, its file's last write then (as the live
    log's: behavior.guard.player_lie_clicks times its last line by it)."""
    stamp = time.strftime("%H:%M:%S", time.localtime(world.time()))
    with paths.PLAYER_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{stamp} ran {what}\n")
    os.utime(paths.PLAYER_LOG, (world.time(), world.time()))


@pytest.mark.parametrize("scene", ["its OK left to the watcher", "the person at the game throughout"])
def test_a_quit_waiting_out_a_lie_detector_answered_by_hand_parks_her_ten_quiet_seconds_after_its_pass_dialog(
        monkeypatch, desk, states, scene):
    """The owner's answers 1 of 2026-11-24, (b) of its third round and option B of its second round's answer 2 (kept by
    the owner's answer 3 of 2026-11-25, which doesn't reach it), with the real guard, Windows' last input and the key
    player's log as the live ports read them (the desk's). Idle, `ctl stop --quit` typed in a console in front of the
    game (1005), its gate shut till 1012.5 (Windows telling nothing of the foreground's changes), the Lie Detector's
    alarm 1012 to 1070 (within its wait; the game behind: no retreat of the agent's own), the person come to the game at
    1025 to answer it by
    hand (a click every 2 s to 1059), its pass dialog up from 1060. "its OK left to the watcher": the Violetta watcher's
    tries at its OK in the player's log as the key player writes them, three refused while the alarm is up and the
    next, 60 s after its first, played (1121: the click the owner kept, 2026-11-22), the dialog closed by it, nothing
    touched after 1059: the agent HALTED on the Lie Detector till the dialog is seen gone (1123), the quit's wait from
    then, and she parks at once with the game in front (PARK's terms, for `ctl stop`), the watcher's click (played as
    the key player plays one: its pointer's trail, the button down and up, each Windows' last input in turn, then its
    line) the agent's own, not anyone's: ok, nothing sent before it, nobody paged, nothing kept, whoever the
    guard's check says plays her (not asked). "the person at the game throughout": a click every 2 s till 1200, its
    pass dialog's OK among them (1063, seen gone before the alarm's clear's settle is over, 1072): no park in the 30 s
    from then, not parked at 1102 with why (the keyboard or mouse in use all through), paged, the park kept for the
    next start (the owner's option B)."""
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    desk.front, world.front = "Windows PowerShell", False  # (the console the quit was typed in)
    sup = _heard(world, _agent(world, Feed(world)), desk, since=1012.5)
    world.at(1005.0, lambda: setattr(desk, "input_at", world.time()))  # (the quit typed: Enter)
    world.lie_detector(1012.0, 1070.0)
    world.pass_dialog(1060.0, True)

    def to_the_game():
        desk.front, world.front = TITLE, True
    world.at(1025.0, to_the_game)

    def click():
        desk.input_at = world.time()
    for t in range(1031, 1060 if scene == "its OK left to the watcher" else 1201, 2):
        world.at(float(t), click)
    if scene == "its OK left to the watcher":
        for t in (1061.0, 1064.0, 1067.0):  # (control.violetta_live: OK_TRIES tries OK_RETRY_S apart, refused)
            world.at(t, lambda: _ran(world, "105959_lie_ok_0a1b2c3d: Lie Detector on screen: no input goes any more"))

        def moved():  # (each injected input of its click Windows' last input in turn)
            desk.input_at = world.time()
        for k in range(21):  # (its next, out of its 60 s, played as the key player plays it: its pointer's trail of
            world.at(1121.0 - CLICK_S + 0.02 * k, moved)  # moves from the plan's start, the button down, then up)
        world.at(1121.0 - client.LIE_CLICK_HOLD / 1000.0, moved)

        def played():  # (its release, then its line as the plan ends, the dialog closed by it)
            desk.input_at = world.time()
            _ran(world, "110001_lie_ok_4e5f6a7b: ok")
            world.dialog, world.dialog_since = False, world.t
        world.at(1121.0, played)
    else:
        world.at(1063.0, lambda: (setattr(world, "dialog", False), setattr(world, "dialog_since", 1063.0)))
    t = _run(sup, world, 1200.0, [(1005.0, Stop(quit=True))])
    assert LIE_OVER in sup.said
    over = 1123.0 if scene == "its OK left to the watcher" else 1072.0
    assert world.fronted == [] and not [s for s in world.sent if s[0] < over]
    if scene == "the person at the game throughout":
        assert went == [] and t[0].reply.said.startswith(f"not parked: {KEPT_IN_USE}; she's where she was")
        assert [page[0] for page in world.pages if page[1] == QUIT_TITLE] == [pytest.approx(1102.0, abs=0.3)]
        assert marker.read()["wanted"]["why"] == "after the Lie Detector"
        return
    (began, _, kind, how, _), = went
    assert 1123.0 <= began <= 1123.5 and (kind, how) == ("park", "there"), (scene, t[0].reply)
    assert t[0].reply == Reply(True, WENT.said()) and world.pages == []
    assert sup.wanted_park is None and marker.read()["wanted"] is None


def test_after_a_lie_detector_the_guards_park_waits_for_its_pass_dialog_to_be_seen_gone(monkeypatch, desk, states):
    """The owner's answer 2 of 2026-11-24's second round, with the real guard: idle, nobody playing her, the Lie
    Detector 1010 to 1030, her retreat from it short of a safe place, its pass dialog up from 1028 till the Violetta
    watcher's OK click at 1090 (the key player's log saying it, its injected click Windows' last input). No pass of the
    guard's is made while the agent waits HALTED on the dialog (as in any halt): no "Parking her" and nothing sent till
    it's seen gone (1092); then the park wanted after the Lie Detector is the guard's, made at its first pass (the
    watcher's click the player's own keys to it, not someone playing her: behavior.guard.player_last_key)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    went = _trips(monkeypatch, world, there=("park",))
    sup = _agent(world, Feed(world))
    world.lie_detector(1010.0, 1030.0)
    world.pass_dialog(1028.0, True)

    def clicked():
        _ran(world, "110001_lie_ok_4e5f6a7b: ok")
        desk.input_at = world.time()
        world.dialog, world.dialog_since = False, world.t
    world.at(1090.0, clicked)
    _run(sup, world, 1200.0)
    assert [(w[2], w[3]) for w in went] == [("lie_detector", "not there"), ("park", "there")]
    assert went[1][0] == pytest.approx(1092.0, abs=0.6)
    assert not [p for p in world.pages if p[0] < 1092.0] and not [s for s in world.sent if 1020.0 < s[0] < 1092.0]
    assert _guard_pages(world) == [("Parking her", False, "guard"), ("She's parked", False, "park")]
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle", "parking", "idle"]
    assert _spans(states, "halted (lie detector)", 1200.0)[0][1] == pytest.approx(1092.0, abs=0.3)


def test_after_a_lie_detector_the_agent_looks_at_its_pass_dialog_itself_then_the_guard_parks_her(monkeypatch, desk,
                                                                                                states):
    """The owner's answer 1 of 2026-11-25, with the real guard, Windows' last input and the key player's log as the live
    ports read them (the desk's): idle, nobody playing her, the Lie Detector 1010 to 1030 (her retreat from it short of
    a safe place), its pass dialog up from 1028 till the Violetta watcher's OK click at 1031 (its line in the player's
    log, its injected click Windows' last input), another window taking the foreground at 1031.5 (a program's, with
    nobody's input) before the dialog is seen gone: its look not known after the clear's settle (1032). Run I's audit
    found the agent HALTED on it for good then, no guard's pass and no park after it. The agent brings the game to the
    front itself to look once nobody has used the keyboard or mouse for 10 s (1041: the watcher's click Windows' last
    input), not a move of hers; the dialog is seen gone (1043), IDLE, and the park wanted after the Lie Detector is the
    guard's, by its rules: the game just back (by the agent's look, not a quit's own: Supervisor.own_return), it waits
    twice BACK_S from its return, then parks her (1051), nobody playing her."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    went = _trips(monkeypatch, world, there=("park",))
    sup = _heard(world, _agent(world, Feed(world)), desk)
    world.lie_detector(1010.0, 1030.0)
    world.pass_dialog(1028.0, True)

    def clicked():  # (the watcher's OK click, as the key player plays it and logs it)
        _ran(world, "110001_lie_ok_4e5f6a7b: ok")
        desk.input_at = world.time()
        world.dialog, world.dialog_since = False, world.t
    world.at(1031.0, clicked)

    def taken():  # (another window takes the foreground: nobody's input)
        desk.front, world.front = "Notepad", False
        sup.foreground(False)
    world.at(1031.5, taken)
    _run(sup, world, 1200.0)
    assert world.fronted == [pytest.approx(1041.0, abs=0.3)] and desk.front == TITLE
    assert ("agent: nobody has used the keyboard or mouse for 10 s: the game brought to the front by the agent to look "
            "at the Lie Detector's pass dialog (not a move of hers): try 1 of 3") in sup.said
    assert _spans(states, "halted (lie detector)", 1200.0)[0][1] == pytest.approx(1043.0, abs=0.3)
    assert [(w[2], w[3]) for w in went] == [("lie_detector", "not there"), ("park", "there")]
    assert went[1][0] == pytest.approx(1041.0 + 2 * g.BACK_S, abs=0.6)
    assert not [s for s in world.sent if 1020.0 < s[0] < went[1][0]]
    assert _guard_pages(world) == [("Parking her", False, "guard"), ("She's parked", False, "park")]
    assert _seq(states) == ["waiting", "idle", "retreating", "halted (lie detector)", "idle", "parking", "idle"]


def test_a_new_start_with_the_pass_dialog_up_parks_her_only_once_its_gone(monkeypatch, desk, states):
    """The owner's fact for every move of hers, a new agent's start among them: the park a `run --restart` passed on
    (the crash marker's `wanted`, on game process GAME) with the Lie Detector's pass dialog still up as the new agent
    starts (its restart's bound over, say) and nobody at the game: the agent WAITS on the dialog (her idle hunter not
    built), the guard's episode for that park told once, "She can't park yet", the dialog its why, no park, nothing
    sent; the dialog not seen from 1060, so seen gone at 1062 (DIALOG_GONE_S: no input of anyone's seen then, the
    guard's own rule on input is test_after_a_lie_detector_the_guards_note_parks_her_once_unless_shes_played_by_hand's),
    the agent IDLE, her idle hunter built, and the guard parks her at its next pass."""
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    kept = {"why": "`run --restart` with no hunt running (idle)", "urgent": False, "t": EPOCH + 900.0,
            "by": "run --restart", "game": list(GAME)}
    previous = {"pid": 4242, "created": 1, "clean": True, "state": "idle", "map": MAP, "wanted": kept}
    world.dialog, world.dialog_since = True, 990.0
    sup = _agent(world, feed, previous=previous)
    seen = {}
    world.at(1030.0, lambda: seen.update(at=(sup.snapshot().state, sup.snapshot().why, list(sup.hunters))))
    world.pass_dialog(1060.0, False)
    _run(sup, world, 1200.0)
    state, why, hunters = seen["at"]
    assert (state, why, hunters) == (State.WAITING, DIALOG_LEFT, [])
    assert [p[1] for p in world.pages if p[0] < 1060.0] == ["She can't park yet"]
    assert "the Lie Detector's pass dialog is up (nothing moves her with it up)" in world.pages[0][2]
    assert not [s for s in world.sent if s[0] < 1062.0]
    (began, _, kind, how, _), = went
    assert (kind, how) == ("park", "there") and 1062.0 <= began <= 1063.0


def _lie_detector_while_played(monkeypatch, desk, mode: str, scene: str) -> tuple:
    """The guard's `mode`, someone playing her by hand as the Lie Detector comes with no hunt running: `scene` "back"
    (busy in another window as a first comes at 1010, nothing sent then; back to the game at 1040, a key every second;
    a second at 1100), "food" (a key every second from the start to 1095; at 1097 a plan of the player's, her pet's
    food, say: Windows' last input its key; the Lie Detector at 1099, 4 s after their last key), or "nobody" (no key of
    anyone's; the Lie Detector at 1099). (her retreats and parks, the agent)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    settings.save({"guard": {"mode": mode}})
    desk.input_at, desk.front = None, TITLE
    paths.PLAYER_LOG.unlink(missing_ok=True)
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    sup = _agent(world, Feed(world))

    def key():
        desk.input_at = world.time()
    if scene == "back":
        desk.front, world.front = "Chrome", False

        def back():
            desk.front, world.front = TITLE, True
        world.at(1040.0, back)
        for t in range(1041, 1130):
            world.at(float(t), key)
        world.lie_detector(1010.0, 1030.0)
        world.lie_detector(1100.0, 1120.0)
    else:
        for t in range(1001, 1096 if scene == "food" else 1001):
            world.at(float(t), key)

        def player_plays():  # (its log's 'ran' line, as the player writes it, and its key Windows' last input)
            stamp = time.strftime("%H:%M:%S", time.localtime(world.time()))
            paths.PLAYER_LOG.write_text(f"{stamp} ran pet_food\n", encoding="utf-8")
            key()
        if scene == "food":
            world.at(1097.0, player_plays)
        world.lie_detector(1099.0, 1119.0)
    _run(sup, world, 1135.0)
    return [(w[0], w[2]) for w in went], sup


def test_the_guards_check_by_hand_goes_by_her_input_looked_at_all_along_in_any_mode(monkeypatch, desk, states):
    """The Supervisor's `by_hand` before a retreat of its own from the Lie Detector is the guard's check in every mode,
    off too (`ctl guard off` is what the person sets to play by hand), on her input looked at every tick (drain), not
    by the passes alone (none with the guard off, none halted): the game come back after a Lie Detector seen with it
    behind, or a plan of the player's 2 s before the alarm hiding the person's keys before it, she's played by hand:
    no retreat, nothing sent. With nobody playing, the guard off, her retreat goes as ever."""
    for mode in ("off", "on"):
        for scene in ("back", "food"):
            went, sup = _lie_detector_while_played(monkeypatch, desk, mode, scene)
            assert went == [], (mode, scene)
            assert ("agent: the Lie Detector, no hunt running: she stays where she is, nothing sent (someone's playing "
                    "her)") in sup.said, (mode, scene)
    went, sup = _lie_detector_while_played(monkeypatch, desk, "off", "nobody")
    assert went == [(1099.0, "lie_detector")]


def test_the_guards_check_by_hand_is_not_known_till_her_input_is_looked_at_all_along_again(monkeypatch, desk):
    """Fail closed: from the agent's start, the guard's check that someone plays her can't say nobody does till her
    input has been looked at all along for HANDS_KNOWN_S (one look can't tell when the game came to the front); after
    a gap over HANDS_FRESH_S in the looks (an activity ran meanwhile: a park, a hunt; no tick looks at it then), till
    it has been so for HIDDEN_S (the person's keys may hide among its plans' up to its end, HAND_S on from there): None,
    and the Supervisor's retreat of its own from the Lie Detector isn't made (not known), neither the look as it's
    asked nor the ticks' right after the gap counting as looked at all along. Then it's known; someone's input within
    HAND_S, it's known either way. (One look, the one as it was asked, made it known; then HANDS_KNOWN_S of looks after
    a gap did.)"""
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    _run(sup, world, 1000.0 + care.HANDS_KNOWN_S + 1.0)  # (looked at every tick from the start)
    assert sup.by_hand() is False
    world.sleep(care.HANDS_FRESH_S + 1.0)
    assert sup._why_no_retreat() == NOT_KNOWN
    assert sup.by_hand() is None  # (looked at just now: one look)
    for _ in range(round(care.HIDDEN_S / 0.25) - 1):  # (looked at again every tick: not all along that long yet)
        world.sleep(0.25)
        sup.guard.drain()
        assert sup.by_hand() is None
    world.sleep(0.25)
    assert sup.by_hand() is False
    world.sleep(care.HANDS_FRESH_S + 1.0)
    desk.input_at = world.time() - 1.0  # (a key of theirs a second ago, the game in front)
    assert sup.by_hand() is True


def _a_park_then_the_lie_detector(monkeypatch, desk, after: float, hands: bool, pushed: bool = False) -> tuple:
    """The guard parks her (two touches): 30 s of the player's plans, each its 'ran' line and its key Windows' last
    input, with `hands` the person at the keyboard meanwhile, a key every second 0.1 s past (hidden: no tick looks at
    her input during an activity, and the player's keys come after theirs), none after it. The Lie Detector up `after`
    s after the park ended, with `pushed` the player's lines at its sighting more than the tail of its log the guard
    reads (guard.LOG_TAIL: the park's 'ran' lines out of it). (her retreats and parks: (when, kind); the agent)."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    desk.input_at = None
    paths.PLAYER_LOG.unlink(missing_ok=True)
    world = desk.world = World()
    feed = Feed(world)
    went = []

    def player_key():  # (a plan of the player's: its log line, its key Windows' last input)
        stamp = time.strftime("%H:%M:%S", time.localtime(world.time()))
        paths.PLAYER_LOG.write_text(f"{stamp} ran park\n", encoding="utf-8")
        desk.input_at = world.time()

    def sighted():  # (the watchdog's lines as it sees the Lie Detector, after the park's last 'ran' line)
        with paths.PLAYER_LOG.open("a", encoding="utf-8") as f:
            f.write("LIE DETECTOR seen (mini-game notice): input stopped\n" * (g.LOG_TAIL // 40))

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        began, end = round(world.t, 2), world.t + (30.0 if why.kind == "park" else 2.0)
        while world.t < end - 1e-9:
            if before_play is not None:
                before_play()
            world.send(why.kind)
            player_key()
            world.sleep(0.25)
        went.append((began, why.kind))
        if why.kind == "park":
            world.lie_detector(world.t + after, world.t + after + 20.0)
            if pushed:
                world.at(world.t + after, sighted)
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    sup = _agent(world, feed)
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    if hands:
        for t in range(1020, 1041):
            world.at(t + 0.1, lambda: setattr(desk, "input_at", world.time()))
    _run(sup, world, 1042.5 + after + 25.0)
    return went, sup


def test_her_input_unseen_through_an_activity_is_not_known_for_hand_s_after_it(monkeypatch, desk, states):
    """The person at the keyboard all through a park of the guard's (their keys hidden by the player's), none after it,
    the Lie Detector up 0.1 s after the park ended (at the loop's next tick) or HANDS_KNOWN_S + 1 s after: whether
    someone plays her isn't known (her input not looked at all along since the park, the tick's own look right before
    it not counting; and their keys hidden in it may be within HAND_S, up to its end), so no retreat of the agent's
    own, nothing sent, whether the player's log still tells its plans then (its 'ran' lines within HIDDEN_S) or its
    lines for the sighting have pushed them out of what the guard reads of it (the gap in the looks: HIDDEN_S from
    it). (The tick's drain counted as looked at all along: her retreat went at 1042.25 on one look; then it went
    HANDS_KNOWN_S after the park, 7.9 s after their last key: the review of S1S-care.) Nobody at the keyboard and the
    alarm more than HIDDEN_S after the park, it's known: her retreat goes."""
    for after, pushed in ((0.1, False), (care.HANDS_KNOWN_S + 1.0, False), (care.HANDS_KNOWN_S + 1.0, True)):
        went, sup = _a_park_then_the_lie_detector(monkeypatch, desk, after, hands=True, pushed=pushed)
        assert [kind for _, kind in went] == ["park"], (after, pushed)
        assert (f"agent: the Lie Detector, no hunt running: she stays where she is, nothing sent ({NOT_KNOWN})"
                in sup.said), (after, pushed)
    went, sup = _a_park_then_the_lie_detector(monkeypatch, desk, care.HIDDEN_S + 1.0, hands=False)
    assert [kind for _, kind in went] == ["park", "lie_detector"]
    assert went[1][0] - went[0][0] >= 30.0 + care.HIDDEN_S


def _a_hunt_then_the_lie_detector(monkeypatch, desk, after: float, hands: bool, pushed: bool) -> tuple:
    """A hunt of the agent's (`ctl hunt`, half a minute: its segment's run faked as a plan of the player's every half
    second, each its 'ran' line and its key Windows' last input) and its time-up park (2 s of the same), with `hands`
    the person at the keyboard all through the hunt, a key every second 0.1 s past (hidden: no tick looks at her
    input during the hunt, the guard afresh from its start, and the player's keys come after theirs), none after it.
    The Lie Detector up `after` s after the park ended, with `pushed` the player's lines at its sighting more than the
    tail of its log the guard reads (guard.LOG_TAIL: the hunt's and the park's 'ran' lines out of it). (her retreats
    and parks: (when, kind); the agent)."""
    from gamelab.behavior import grind
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    desk.input_at = None
    paths.PLAYER_LOG.unlink(missing_ok=True)
    world = desk.world = World()
    went = []

    def player_key():  # (a plan of the player's: its log line, its key Windows' last input)
        stamp = time.strftime("%H:%M:%S", time.localtime(world.time()))
        paths.PLAYER_LOG.write_text(f"{stamp} ran flow\n", encoding="utf-8")
        desk.input_at = world.time()

    def sighted():  # (the watchdog's lines as it sees the Lie Detector, after the last 'ran' line)
        with paths.PLAYER_LOG.open("a", encoding="utf-8") as f:
            f.write("LIE DETECTOR seen (mini-game notice): input stopped\n" * (g.LOG_TAIL // 40))

    class Hunting:  # (a segment's Grind: a plan every half second of the world's clock for its minutes)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.patrol = patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            end = world.t + 60.0 * minutes
            while world.t < end - 1e-9:
                world.send("hunt")
                player_key()
                world.sleep(0.5)
            return "report"
    monkeypatch.setattr(grind, "Grind", Hunting)

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        began, end = round(world.t, 2), world.t + 2.0
        while world.t < end - 1e-9:
            if before_play is not None:
                before_play()
            world.send(why.kind)
            player_key()
            world.sleep(0.25)
        went.append((began, why.kind))
        if why.kind == "park":  # (the hunt's time-up park)
            world.lie_detector(world.t + after, world.t + after + 20.0)
            if pushed:
                world.at(world.t + after, sighted)
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    sup = _agent(world, Feed(world))
    if hands:
        for t in range(1002, 1031):
            world.at(t + 0.1, lambda: setattr(desk, "input_at", world.time()))
    # (its alarm still up at the end: the guard's park wanted after it isn't this test's)
    _run(sup, world, 1034.0 + after + 10.0, [(1001.0, Hunt(HuntPolicy(0, 0.5)))])
    return went, sup


def test_her_input_unseen_through_a_hunt_is_not_known_for_hand_s_after_it(monkeypatch, desk, states):
    """The review of S1S-ld: a hunt's start begins the guard afresh with its check that someone plays her not known
    for HIDDEN_S of looks after the hunt (GuardFeature.hunt_began: `_fresh` as an activity starts), not HANDS_KNOWN_S
    as at the agent's start: no tick looks at her input through the hunt (with no Lie Detector wait in it, nothing
    drains it), and its first look after it has no gap before it to tell it by (the guard afresh), so the person's
    keys hidden among the hunt's plans, within HAND_S of its end, would have been taken for nobody's once the player's
    log no longer told its plans (its tail pushed out by the sighting's lines): her retreat of the agent's own from a
    Lie Detector HANDS_KNOWN_S + 1 s after the hunt's park, over the person's hands. Not known, nothing sent; nobody at
    the keyboard and the alarm more than HIDDEN_S after it, it's known: her retreat goes."""
    for pushed in (False, True):
        went, sup = _a_hunt_then_the_lie_detector(monkeypatch, desk, care.HANDS_KNOWN_S + 1.0, hands=True,
                                                  pushed=pushed)
        assert [kind for _, kind in went] == ["park"], pushed  # (the hunt's time-up park alone)
        assert (f"agent: the Lie Detector, no hunt running: she stays where she is, nothing sent ({NOT_KNOWN})"
                in sup.said), pushed
        assert sup.sessions[0].over is Over.TIME_UP
    went, sup = _a_hunt_then_the_lie_detector(monkeypatch, desk, care.HIDDEN_S + 1.0, hands=False, pushed=True)
    assert [kind for _, kind in went] == ["park", "lie_detector"]
    assert went[1][0] - went[0][0] >= 2.0 + care.HIDDEN_S


def test_a_key_hidden_by_a_food_played_between_two_looks_is_not_known_for_hand_s(monkeypatch, desk, states):
    """Her input looked at all along (no gap: nothing the loop runs takes a tick), a key of the person's, then a plan
    of the player's (her pet's food: its 'ran' line, its key Windows' last input) before the next look at it: their key
    is never seen (Windows' last input the food's, within KEY_SLACK_S of its stamp: the player's), so for HIDDEN_S
    after that plan (its log: guard.player_last_key) whether someone plays her isn't known, and the agent's own
    retreat from a Lie Detector come 6 s on isn't made. It said nobody did once HANDS_KNOWN_S of looks had passed.
    HIDDEN_S on, it's known: her retreat goes."""
    def run(after: float) -> tuple:
        monkeypatch.setattr(client, "alarm_retreat",
                            lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
        desk.input_at, desk.front = None, TITLE
        paths.PLAYER_LOG.unlink(missing_ok=True)
        world = desk.world = World()
        went = _trips(monkeypatch, world)
        sup = _agent(world, Feed(world))

        def key():
            desk.input_at = world.time()

        def food():  # (its log's 'ran' line, as the player writes it, and its key Windows' last input)
            stamp = time.strftime("%H:%M:%S", time.localtime(world.time()))
            paths.PLAYER_LOG.write_text(f"{stamp} ran pet_food\n", encoding="utf-8")
            key()
        world.at(1050.05, key)  # (between the ticks' looks at 1050.0 and 1050.25)
        world.at(1050.1, food)
        world.lie_detector(1050.1 + after, 1050.1 + after + 20.0)
        _run(sup, world, 1050.1 + after + 10.0)  # (its alarm up still: the guard's park after it isn't this test's)
        return [w[2] for w in went], sup
    went, sup = run(6.0)
    assert went == [] and f"nothing sent ({NOT_KNOWN})" in "\n".join(sup.said), sup.said
    went, sup = run(care.HIDDEN_S + 1.0)
    assert went == ["lie_detector"]


def test_her_last_input_not_told_is_not_known_and_holds_the_guards_park(monkeypatch, desk, states):
    """Windows not telling her last input (window.last_input_age None: GetLastInputInfo failing) tells nothing of who
    plays her: the guard's check isn't known, so the agent's own retreat from an idle Lie Detector isn't made (fail
    closed, nothing sent), and the guard's own park on the park wanted after it waits at its passes (held), its
    episode kept: once Windows tells it again, she parks. (It counted as nobody playing her: her retreat went at 1030,
    and the guard's park at 1052.)"""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    told = SimpleNamespace(on=False)
    monkeypatch.setattr(g.window, "last_input_age", lambda: NO_INPUT_S if told.on else None)
    sup = _agent(world, Feed(world))
    world.lie_detector(1030.0, 1050.0)
    world.at(1070.0, lambda: setattr(told, "on", True))
    _run(sup, world, 1080.0)
    assert f"agent: the Lie Detector, no hunt running: she stays where she is, nothing sent ({NOT_KNOWN})" in sup.said
    assert [w[2] for w in went] == ["park"] and 1070.0 <= went[0][0] <= 1070.5
    assert _guard_pages(world)[0] == ("Parking her", False, "guard") and world.pages[0][0] >= 1070.0


def test_a_guards_park_the_lie_detector_ends_pushes_nothing_of_how_it_came_out(monkeypatch, desk, states):
    """The Lie Detector's alarm come up while the guard parks her ends her park at its next plan (AlarmUp: "stopped:
    the Lie Detector alarm is up") and her retreat from it follows: the guard's "Parking her" went before, and nothing
    of how its park came out is pushed (her retreat from it is next, the player's alarm is up; `nav --park --tell`
    pushed nothing then either), said in the log. (A critical "She can't park" went in the middle of the Lie
    Detector.)"""
    from test_supervisor import _moves
    monkeypatch.setattr(client, "alarm_retreat", lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
    world = desk.world = World()
    feed = Feed(world)
    went = _moves(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world, feed)
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    world.lie_detector(1020.0, 1040.0)
    _run(sup, world, 1060.0)
    assert [(w[2], w[3]) for w in went] == [("park", "stopped"), ("lie_detector", "there")]
    assert _guard_pages(world) == [("Parking her", True, "guard")]
    assert ("guard: its park came out with the Lie Detector's alarm up, nothing pushed: not parked: stopped: the Lie "
            "Detector alarm is up") in sup.said


def test_waiting_with_no_idle_hunter_a_park_the_guard_asks_for_is_told_blocked_at_once(monkeypatch, desk, states):
    """WAITING with the game in front and no idle hunter (her build failing: the perception service not reached, the
    map's data missing), the guard's pass on a park wanted asks for one the Supervisor makes only IDLE: it's told as
    one blocked by what the agent waits for, as with no idle hunter IDLE, so its "Parking her" is followed at once by
    "She can't park" (critical, why); nothing sent. (It was dropped and said in the log alone: nothing pushed until its
    parks were spent, six minutes on.) The park wanted stays the one it was asked on, as it was: a crash's urgent park
    (the agent before died hunting: its "Parking her" critical) is still urgent, and still the crash's. (It was made
    the guard's, not urgent.)"""
    for wanted, critical in ((WantedPark("after the Lie Detector", False, EPOCH + 1000.0, "lie detector"), False),
                             (WantedPark("the agent ended while she was hunting (tour)", True, EPOCH, "crash"), True)):
        states.clear()
        world = desk.world = World()
        went = _trips(monkeypatch, world)
        sup = _agent(world, Feed(world))

        def build(map_id):
            raise RuntimeError("the perception service isn't reached")
        sup.build = build
        sup.wanted_park = wanted
        _run(sup, world, 1010.0)
        assert went == [] and world.sent == [] and _seq(states) == ["waiting"]
        assert _guard_pages(world) == [("Parking her", critical, "guard"), ("She can't park", True, "park")]
        assert world.pages[0][0] == world.pages[1][0] == 1000.0
        assert world.pages[1][2] == ("not parked: blocked: waiting: her idle hunter not built on map 10002073 "
                                     "(RuntimeError: the perception service isn't reached)")
        assert sup.last_outcome.by == "the guard" and not sup.last_outcome.there and sup.wanted_park == wanted
        assert any(line.startswith("agent: the park the guard asked for not made (waiting: her idle hunter not built")
                   for line in sup.said)


def test_idle_a_guards_park_blocked_at_its_first_check_leaves_the_park_wanted_it_was_asked_on(monkeypatch, desk,
                                                                                               states):
    """IDLE, the guard's park on a crash's urgent park wanted (the agent before died hunting), blocked at its first
    check (the key player not running, as the agent's ports tell it; the guard's own check has it up): nothing sent,
    its "Parking her" (critical) followed by "She can't park" (critical, why), and the park wanted stays the one it
    was asked on, as it was: still urgent, still the crash's. (It was made the guard's, not urgent.) Once the player is
    up and the guard's parks' cool-down (PARK_AGAIN_S) is over, its next park on it gets her there."""
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    world.up = False
    world.at(1030.0, lambda: setattr(world, "up", True))
    sup = _agent(world, Feed(world))
    crash = WantedPark("the agent ended while she was hunting (tour)", True, EPOCH, "crash")
    sup.wanted_park = crash
    notes = []
    world.at(1010.0, lambda: notes.append((sup.last_outcome, sup.wanted_park)))
    _run(sup, world, 1000.0 + g.PARK_AGAIN_S + 30.0)
    [(blocked, wanted)] = notes  # (after its blocked park, before the next)
    assert blocked.by == "the guard" and blocked.said() == "not parked: blocked: the player isn't running"
    assert wanted == crash
    assert [(w[2], w[3]) for w in went] == [("park", "there")] and went[0][0] >= 1000.0 + g.PARK_AGAIN_S
    assert _guard_pages(world) == [("Parking her", True, "guard"), ("She can't park", True, "park"),
                                   ("She's parked", False, "park")]
    assert world.pages[1][0] < 1010.0 and world.pages[1][2] == "not parked: blocked: the player isn't running"
    assert sup.wanted_park is None
    assert _seq(states) == ["waiting", "idle", "parking", "idle", "parking", "idle"]


def test_ctl_stop_while_the_guard_parks_her_stands_it_down_and_its_next_pass_starts_no_park(monkeypatch, desk,
                                                                                             states):
    """C23's change 2 in the guard: `ctl stop` while the guard's park runs ends it where she is (its cancel), and the
    guard stands down (on_stood_down: its episode not pending, the park wanted dropped, as input by hand has it): its
    next passes start no park on what set this one off, past its parks' cool-down too (PARK_AGAIN_S from the park's
    start: within it no pass would park her anyway), and nothing is pushed of how it came out (stopped by hand)."""
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world, took={"park": 30.0})
    sup = _agent(world, feed)
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    t = _run(sup, world, 1012.0 + g.PARK_AGAIN_S + 30.0, [(1015.0, Stop())])
    assert [(w[2], w[3]) for w in went] == [("park", "cancelled")] and 1015.0 <= went[0][1] <= 1015.25
    assert t[0].reply == Reply(False, "the park was stopped where she is: not parked: cancelled")
    assert sup.guard.status()["pending"] is False and sup.wanted_park is None
    assert _guard_pages(world) == [("Parking her", True, "guard")]
    assert "guard: stood down (ctl stop): no park until something sets it off again" in sup.said
    assert _seq(states) == ["waiting", "idle", "parking", "idle"]


def _stopped_before_it_sent(monkeypatch, desk, window: str) -> tuple:
    """The guard's park on a crash's urgent park wanted, and the person's `ctl stop` (the pipe thread's, here from
    inside) landed before it sent anything: `window` "began" (the state PARKING, its cancel held, before its first
    check), or "flush" (a park blocked at its first check, the key player not running as the agent's ports tell it,
    whose end waits for its pages: `_run`'s flush, its cancel held still; the player up at 1030). Run past the guard's
    parks' cool-down (PARK_AGAIN_S). (her parks, the stop's ticket, the agent)."""
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    sup = _agent(world, Feed(world))
    sup.wanted_park = WantedPark("the agent ended while she was hunting (tour)", True, EPOCH, "crash")
    posted = []

    def stop_now() -> None:
        if not posted:
            posted.append(sup.submit(Stop()))
    if window == "began":
        real_to = sup._to

        def to(state, halt=None, why=None, **kw):  # (`_to` has let go of the lock: her park's first check is next)
            real_to(state, halt, why, **kw)
            if state is State.PARKING and kw.get("cancel") is not None:
                stop_now()
        sup._to = to
    else:
        world.up = False
        world.at(1030.0, lambda: setattr(world, "up", True))
        real_flush = sup.ports.notifier.flush

        def flush(timeout=None):
            if sup.state is State.PARKING and sup._cancel is not None:
                stop_now()
            return real_flush(timeout)
        sup.ports.notifier.flush = flush
    _run(sup, world, 1000.0 + g.PARK_AGAIN_S + 30.0)
    return went, posted, sup


def test_ctl_stop_landed_before_the_guards_park_sent_anything_stands_it_down_for_good(monkeypatch, desk, states):
    """C23's change 2 where the guard's park sends nothing (`_stopped_before_it_sent`): `ctl stop` landed as it began
    ("blocked: cancelled"), or as the end of one blocked by the key player not running waited for its pages. The guard
    stands down as for any park stopped by hand: the park wanted it was asked on (a crash's, urgent) dropped and kept
    so, not put back as for a park nobody stopped that sent nothing, and its next passes start no park on it, past its
    parks' cool-down too, the player up by then; nothing more pushed. (It was put back, and the guard parked her at
    1120, against the stop.)"""
    for window, said, pages in (("began", "blocked: cancelled", [("Parking her", True, "guard")]),
                                ("flush", "blocked: the player isn't running",
                                 [("Parking her", True, "guard"), ("She can't park", True, "park")])):
        states.clear()
        went, posted, sup = _stopped_before_it_sent(monkeypatch, desk, window)
        assert posted[0].reply == Reply(False, f"the park was stopped where she is: not parked: {said}"), window
        assert "guard: stood down (ctl stop): no park until something sets it off again" in sup.said
        assert went == [] and desk.world.sent == [], (window, went)
        assert sup.wanted_park is None and sup.guard.status()["pending"] is False, window
        assert _guard_pages(desk.world) == pages, window
        assert _seq(states) == ["waiting", "idle", "parking", "idle"], window


@pytest.mark.parametrize("hard", ["ctl stop --now", "lab/STOP"])
@pytest.mark.parametrize("wanted", ["a crash's", "`ctl stop`'s while waiting"])
def test_a_hard_stop_ends_the_guards_episode_left_pending_so_ctl_resume_leaves_it_none_to_make(
        monkeypatch, desk, states, wanted, hard):
    """Owner question 73's default with the real guard (care.install's GuardFeature, behavior.guard's Guard and Pass):
    a park wanted (an agent that died hunting, its crash marker; `ctl stop` while WAITING) that the guard took as an
    episode of its own while it couldn't park yet (the game minimized at the start: "She can't park yet"), then a hard
    stop (`ctl stop --now`, a lab/STOP the agent didn't write), `ctl resume`, the game restored and left alone: no park
    and no page after it, the episode ended with the park wanted (`_halt_stopped`: on_stood_down, said), and touches
    after it set the guard off as ever, with its own words. The audit of S1 found the episode kept pending through the
    hard stop and her parked at the game's return on it alone, paged "she's being touched" though nothing touched
    her."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("nothing brings the game forward"))
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before's process gone)
    if wanted == "a crash's":
        marker.update(pid=4242, created=7, started=EPOCH, state="hunting", activity="tour", map=MAP, t=EPOCH + 5.0)
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    world.minimized, world.front, desk.front = True, False, "Claude"  # (the game minimized at the agent's start)
    sup = _agent(world, feed)
    seen = {}
    world.at(1004.9, lambda: seen.update(before=(sup.wanted_park, sup.guard.status())))
    world.at(1009.9, lambda: seen.update(halted=(sup.state, sup.wanted_park, sup.guard.status())))

    def back() -> None:  # (the game restored and in front, nobody at it)
        world.minimized, world.front, desk.front = False, True, TITLE
    world.at(1100.0, back)
    world.at(1130.0, feed.touched)
    world.at(1132.0, feed.touched)
    posts = [(1002.0, Stop())] if wanted != "a crash's" else []
    posts += [(1005.0, Stop(now=True) if hard == "ctl stop --now" else HardStop("lab/STOP")), (1010.0, Resume())]
    t = _run(sup, world, 1150.0, posts)
    want, guard = seen["before"]
    assert want is not None and guard["pending"] and guard["told"] == ["wait"]  # ("She can't park yet")
    state, want, guard = seen["halted"]
    assert state is State.HALTED and want is None and guard["pending"] is False and guard["note"] is None
    assert t[-1].reply.ok and t[-1].reply.said.startswith("resumed: ")
    assert f"guard: stood down ({hard}): no park until something sets it off again" in sup.said
    assert not [s for s in world.sent if 1005.0 <= s[0] < 1130.0] and [w for w in went if w[0] < 1130.0] == []
    assert not [p for p in world.pages if 1005.0 <= p[0] < 1130.0]
    (began, _, kind, how, _), = went  # (the touches after it: the guard's park, by its own words)
    assert 1132.0 <= began <= 1133.0 and (kind, how) == ("park", "there")
    page = next(p for p in world.pages if p[1] == "Parking her")
    assert page[0] >= 1132.0 and page[2].startswith("she's being touched (HP 90%)")


def test_a_park_carried_to_a_new_start_then_dropped_at_a_relaunch_leaves_the_guard_none_to_make(monkeypatch, desk,
                                                                                                  states):
    """With the real guard (care.install's GuardFeature): the park the agent before still wanted as it ended cleanly
    (`ctl stop --quit` with the console in front: the crash marker's `wanted`, on game process GAME), wanted at the next
    start (`run --restart`'s new agent) on that same game, is taken by the guard as an episode of its own while it
    can't park yet (the console still in front: "She can't park yet"); the game closed and started again before it's
    brought to the front (another process: she's at login or in town), the agent drops that park and stands the guard
    down with it (`_drop_relaunched`: on_stood_down, said), so the new game in front and left alone gets no park and no
    "Parking her" push. The review of 2a30a90b found the episode kept pending with no cause left, its next pass paging
    "she's being touched" as critical and parking her on the relaunched game. Touches after it set the guard off as
    ever, with its own words."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("nothing brings the game forward"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Windows PowerShell"  # (the console in front, as after `run --restart`)
    kept = {"why": "`ctl stop --quit` with no hunt running (the game isn't in front)", "urgent": False,
            "t": EPOCH + 900.0, "by": "ctl stop", "game": list(GAME)}
    previous = {"pid": 4242, "created": 1, "clean": True, "state": "idle", "map": MAP, "wanted": kept}
    sup = _agent(world, feed, previous=previous)
    seen = {}
    world.at(1005.0, lambda: seen.update(before=(sup.wanted_park, sup.guard.status())))
    world.at(1025.0, lambda: seen.update(after=(sup.wanted_park, sup.guard.status())))
    world.at(1010.0, lambda: setattr(world, "present", False))  # (the game closed ...)
    world.at(1020.0, lambda: (setattr(world, "present", True), setattr(world, "game", (9999, 222))))  # (... again)

    def front() -> None:  # (the new game brought to the front, nobody at it)
        world.front, desk.front = True, TITLE
    world.at(1030.0, front)
    world.at(1080.0, feed.touched)
    world.at(1082.0, feed.touched)
    _run(sup, world, 1100.0)
    want, guard = seen["before"]
    assert want is not None and want.why == kept["why"] and guard["pending"] and guard["told"] == ["wait"]
    want, guard = seen["after"]
    assert want is None and guard["pending"] is False
    assert ("agent: the park wanted (`ctl stop --quit` with no hunt running (the game isn't in front)) dropped: the "
            "game was started again since: she's at login or in town") in sup.said
    # (once: the guard's own look at the relaunch, GuardFeature._relaunched, finds its episode stood down already)
    assert sup.said.count("guard: stood down (the game started again): no park until something sets it off again") == 1
    assert [w for w in went if w[0] < 1080.0] == [] and not [s for s in world.sent if s[0] < 1080.0]
    assert [p[1] for p in world.pages if p[0] < 1080.0] == ["She can't park yet"]
    (began, _, kind, how, _), = went  # (the touches after it: the guard's park, by its own words)
    assert 1082.0 <= began <= 1083.0 and (kind, how) == ("park", "there")
    page = next(p for p in world.pages if p[1] == "Parking her")
    assert page[0] >= 1082.0 and page[2].startswith("she's being touched (HP 90%)")


@pytest.mark.parametrize("set_off", ["touches", "her HP"])
def test_an_episode_pending_through_a_relaunch_with_no_park_wanted_is_stood_down(monkeypatch, desk, states, set_off):
    """With the real guard (care.install's GuardFeature): an episode set off by touches (or her HP under the stop rule),
    no park wanted, that can't park yet (the console in front: "She can't park yet"); the game closed and started again
    before it's brought to the front (another process: she's at login or in town), the guard stands that episode down
    at its first pass on the new game (`_relaunched`, said as the Supervisor's `_drop_relaunched` says it), so the new
    game in front and left alone gets no park and no "Parking her" push. Run G found it kept pending through the
    relaunch (only a park wanted dropped stood the guard down), parking her at the new game's return on the touches of
    the game before. Touches after it set the guard off as ever, with its own words."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("nothing brings the game forward"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Windows PowerShell"  # (the console in front)
    sup = _agent(world, feed)
    seen = {}
    if set_off == "touches":
        world.at(1003.0, feed.touched)
        world.at(1005.0, feed.touched)
    else:
        world.at(1003.0, lambda: setattr(feed, "hp", 0.1))  # (under the stop rule: 20% of her bar)
    world.at(1008.0, lambda: seen.update(before=(sup.wanted_park, sup.guard.status())))
    world.at(1010.0, lambda: (setattr(world, "present", False), setattr(feed, "hp", 0.9)))  # (the game closed ...)
    world.at(1020.0, lambda: (setattr(world, "present", True), setattr(world, "game", (9999, 222))))  # (... again)
    world.at(1025.0, lambda: seen.update(after=(sup.wanted_park, sup.guard.status())))

    def front() -> None:  # (the new game brought to the front, nobody at it)
        world.front, desk.front = True, TITLE
    world.at(1030.0, front)
    world.at(1080.0, feed.touched)
    world.at(1082.0, feed.touched)
    _run(sup, world, 1100.0)
    want, guard = seen["before"]
    assert want is None and guard["pending"] and guard["told"] == ["wait"]
    want, guard = seen["after"]
    assert want is None and guard["pending"] is False
    assert sup.said.count("guard: stood down (the game started again): no park until something sets it off again") == 1
    assert [w for w in went if w[0] < 1080.0] == [] and not [s for s in world.sent if s[0] < 1080.0]
    assert [p[1] for p in world.pages if p[0] < 1080.0] == ["She can't park yet"]
    (began, _, kind, how, _), = went  # (the touches after it: the guard's park, by its own words)
    assert 1082.0 <= began <= 1083.0 and (kind, how) == ("park", "there")
    page = next(p for p in world.pages if p[1] == "Parking her")
    assert page[0] >= 1082.0 and page[2].startswith("she's being touched (HP 90%)")


def test_an_episode_a_hard_stop_ended_keeps_no_game_for_one_set_off_after_ctl_resume(monkeypatch, desk, states):
    """With the real guard (care.install's GuardFeature): her HP under the stop rule with the console in front (an
    episode pending on game process GAME: "She can't park yet"), `ctl stop --now` at 1006 (stood down, said), the game
    closed and started again while halted (another process), `ctl resume` at 1030, the new game brought to the front at
    1032: the episode her HP sets off again after the resume is on the new game, so no pass after it stands it down as
    "the game started again", and she parks as she would have (twice BACK_S after the game's return). The review of
    89a66f76 found the game of the episode the hard stop ended kept through the halt (`on_stood_down` left
    `_episode_on` as it was), that false line said at the pass after the resume's."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("nothing brings the game forward"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Windows PowerShell"  # (the console in front)
    sup = _agent(world, feed)
    world.at(1003.0, lambda: setattr(feed, "hp", 0.1))  # (under the stop rule: 20% of her bar)
    seen = {}
    world.at(1005.5, lambda: seen.update(before=(sup.guard._episode_on, sup.guard.status())))
    world.at(1010.0, lambda: setattr(world, "present", False))  # (the game closed ...)
    world.at(1020.0, lambda: (setattr(world, "present", True), setattr(world, "game", (9999, 222))))  # (... again)
    world.at(1029.0, lambda: seen.update(halted=sup.guard._episode_on))

    def front() -> None:  # (the new game brought to the front, nobody at it)
        world.front, desk.front = True, TITLE
    world.at(1032.0, front)
    t = _run(sup, world, 1100.0, [(1006.0, Stop(now=True)), (1030.0, Resume())])
    on, guard = seen["before"]
    assert on == GAME and guard["pending"] and guard["told"] == ["wait"] and seen["halted"] is None
    assert t[1].reply.ok and "guard: stood down (ctl stop --now): no park until something sets it off again" in sup.said
    assert [s for s in sup.said if "(the game started again)" in s] == [] and sup.guard._episode_on is None
    (began, _, kind, how, _), = went
    assert 1042.0 <= began <= 1043.0 and (kind, how) == ("park", "there")
    page = next(p for p in world.pages if p[1] == "Parking her")
    assert page[0] >= 1042.0 and page[2].startswith("her HP is under the stop rule")


def test_a_park_wanted_on_no_game_known_is_kept_as_a_relaunch_stands_the_guards_episode_down(monkeypatch, desk,
                                                                                              states):
    """With the real guard (care.install's GuardFeature): an episode set off by touches on the game before (the console
    in front: "She can't park yet"), the game closed at 1010, `ctl stop` while it's gone (WAITING, no game window: a park
    wanted, on no game process known), the game started again at 1020 (another process): the guard stands its episode
    down at its first pass on the new game, said once (`_relaunched`), but the park wanted is kept, the Supervisor's to
    drop were it wanted on the game before (`_drop_relaunched`), so one wanted on none known stays wanted (owner
    question 60), and the guard makes it, by its own words, once the new game is in front (twice BACK_S after its
    return). The review of 89a66f76 found that kept park held by no test."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("nothing brings the game forward"))
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Windows PowerShell"  # (the console in front)
    sup = _agent(world, feed)
    world.at(1003.0, feed.touched)
    world.at(1005.0, feed.touched)
    seen = {}
    world.at(1008.0, lambda: seen.update(before=(sup.wanted_park, sup.guard.status(), sup.guard._episode_on)))
    world.at(1010.0, lambda: setattr(world, "present", False))  # (the game closed ...)
    world.at(1015.0, lambda: seen.update(gone=(sup.wanted_park, sup._wanted_on)))
    world.at(1020.0, lambda: (setattr(world, "present", True), setattr(world, "game", (9999, 222))))  # (... again)
    world.at(1025.0, lambda: seen.update(after=(sup.wanted_park, sup.guard.status())))

    def front() -> None:  # (the new game brought to the front, nobody at it)
        world.front, desk.front = True, TITLE
    world.at(1030.0, front)
    t = _run(sup, world, 1100.0, [(1012.0, Stop())])
    want, guard, on = seen["before"]
    assert want is None and guard["pending"] and guard["told"] == ["wait"] and on == GAME
    want, on = seen["gone"]
    assert t[0].reply.ok and want is not None and want.why == "`ctl stop` with no hunt running (no game window)"
    assert on is None
    assert sup.said.count("guard: stood down (the game started again): no park until something sets it off again") == 1
    assert "dropped: the game was started again since" not in "\n".join(sup.said)  # (the Supervisor's: none to drop)
    want, guard = seen["after"]
    assert want is not None and want.why == "`ctl stop` with no hunt running (no game window)"
    (began, _, kind, how, _), = went
    assert 1040.0 <= began <= 1041.0 and (kind, how) == ("park", "there") and sup.wanted_park is None
    page = next(p for p in world.pages if p[1] == "Parking her")
    assert page[0] >= 1040.0 and page[2].startswith("`ctl stop` with no hunt running (no game window)")


def test_the_guards_start_line_names_run_guard_when_its_mode_holds_over_the_file(monkeypatch, desk, states):
    """The guard's line at the agent's start says where its mode comes from: `run --guard`'s for this run (the
    agent's host.GuardOver over lab/settings.toml, until `ctl guard MODE`), a hand edit of the file's not followed
    meanwhile, else the file's [guard] mode (the audit of S1: it named the file for a mode the file didn't hold)."""
    from gamelab.agent import host
    held = ("guard: alert (`run --guard`, this run: a hand edit of lab/settings.toml's [guard] mode isn't followed "
            "until `ctl guard MODE`)")
    for over, line in ((None, "guard: on (lab/settings.toml [guard] mode)"), ("alert", held)):
        world = desk.world = World()
        sup = _agent(world, Feed(world), settings=host.guard_over(settings.current, over))
        world.at(1002.0, lambda: settings.save({"guard": {"mode": "on"}}))  # (a hand edit's: on, as it was)
        _run(sup, world, 1005.0)
        assert [s for s in sup.said if s.startswith("guard: ") and "mode" in s] == [line], over
        assert sup.guard.status()["mode"] == (over or "on"), over


@pytest.mark.parametrize("value", ["1" + "0" * 309, "1" * 5000, "[" * 600],
                         ids=["past a float's range", "past 4,300 digits", "nested too deep"])
def test_a_hand_edit_whose_reading_raised_leaves_the_guard_off(monkeypatch, desk, states, value):
    """The guard switched off, by lab/settings.toml's [guard] mode or by `run --guard off` over a file that says on
    (agent.host.GuardOver), stays off through a hand edit of the file whose reading raised past settings.load, not as
    a SettingsError (a stuck key or a pasted number as [hunt] minutes). The review of S1X-audit found the guard's mode
    read on then (GuardFeature._mode: on when its read raises), her touches parking her with "Parking her" pushed,
    against the person's word. It's a SettingsError now, the settings read before kept (settings.current): her touches
    at 1010 and 1012 park nothing and push nothing."""
    from gamelab.agent import host
    for mode, over in (("off", None), ("on", "off")):
        good = settings.template().replace('mode = "on"', f'mode = "{mode}"', 1)
        paths.SETTINGS.write_text(good, encoding="utf-8")
        world = desk.world = World()
        feed = Feed(world)
        went = _trips(monkeypatch, world)
        sup = _agent(world, feed, settings=host.guard_over(lambda: settings.current(log=lambda line: None), over))
        bad = good.replace("minutes = 0", f"minutes = {value}", 1)
        world.at(1005.0, lambda bad=bad: paths.SETTINGS.write_text(bad, encoding="utf-8"))  # (the hand edit)
        world.at(1010.0, feed.touched)
        world.at(1012.0, feed.touched)
        _run(sup, world, 1030.0)
        assert went == [] and _guard_pages(world) == [], (mode, over)
        assert sup.guard.status()["mode"] == "off" and settings.current().guard.mode == mode, (mode, over)


def test_the_guard_reads_the_settings_mode_its_check_by_hand_and_a_dead_agents_marker(monkeypatch, desk, states):
    """The guard's mode is lab/settings.toml's [guard] mode as it is at each pass (off: nothing; alert: the page and no
    moves); its check that someone plays her is the Supervisor's `by_hand`; an agent that died hunting (its crash
    marker) wants her parked at once, urgently (critical); `ctl status` says the guard's, her pet's (the hour's Alt+Enter
    tries among them, counted on time.monotonic as they're booked: the review of C32) and her vitals'."""
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    settings.save({"guard": {"mode": "alert"}})
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    _run(sup, world, 1030.0)
    assert went == [] and _guard_pages(world) == [("She needs you", True, "guard")]
    settings.save({"guard": {"mode": "off"}})
    world = desk.world = World()
    feed = Feed(world)
    sup = _agent(world, feed)
    world.at(1010.0, feed.touched)
    world.at(1012.0, feed.touched)
    _run(sup, world, 1030.0)
    assert world.pages == [] and sup.guard.status()["mode"] == "off"

    settings.save({"guard": {"mode": "on"}})
    assert sup.by_hand == sup.guard.by_hand and not sup.by_hand()
    desk.input_at = world.time()
    assert sup.by_hand()

    desk.input_at = None
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    world = desk.world = World()
    feed = Feed(world)
    went = _trips(monkeypatch, world)
    sup = _agent(world, feed)
    sup.guard.on_start({"pid": 4242, "state": "hunting", "activity": "tour"})
    assert (sup.wanted_park.urgent, sup.wanted_park.by) == (True, "crash")
    _run(sup, world, 1010.0)
    assert [w[2] for w in went] == ["park"] and _guard_pages(world)[0] == ("Parking her", True, "guard")
    for _ in range(2):  # (two Alt+Enter tries this hour, the hunts' or her pet's: on the clock no change steps)
        window_size.FIXER.book(time.monotonic())
    status = sup.submit(Status()).reply.status["care"]
    assert status["guard"]["mode"] == "on" and status["guard"]["parks"] == 1 and status["guard"]["note"] is None
    assert status["pet"]["fullness"] == pytest.approx(90.0, abs=1.0) and not status["pet"]["due"]
    assert status["pet"]["window_tries"] == 2
    assert status["vitals"] == {"told": {}, "queued": 0, "zero": False}


def test_a_crash_marker_saying_she_hunted_is_an_urgent_park_at_start_and_a_clean_end_leaves_none(monkeypatch, desk,
                                                                                                    states):
    """The crash marker (lab/session.json, in place of a dev command's lab/hunt.json: test_guard's
    test_a_hunt_killed_or_crashed_is_a_note_at_once_and_its_clean_end_isnt): an agent that died hunting, parking or
    retreating (its process gone, its end not clean) left her where it had her, so the next agent's start wants her
    parked at once, urgently (for a crash), and its guard parks her at its first pass, its page critical and saying
    why, then "She's parked". An agent that died idle, one whose end was clean, or no marker: no park wanted, nothing
    sent nor pushed. The loop's own marker as it ends says idle: none left behind for the start after it."""
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before's process gone)
    for record, parks in (({"state": "hunting", "activity": "tour"}, True),
                          ({"state": "parking", "activity": "nav-park"}, True),
                          ({"state": "idle"}, False), ({"state": "hunting", "activity": "tour", "clean": True}, False),
                          (None, False)):
        states.clear()
        paths.SESSION.unlink(missing_ok=True)
        if record is not None:
            marker.update(pid=4242, created=7, started=EPOCH, map=MAP, t=EPOCH + 5.0, **record)
        world = desk.world = World()
        went = _trips(monkeypatch, world)
        sup = _agent(world, Feed(world))
        _run(sup, world, 1030.0)
        if parks:
            why = f"the agent ended while she was {record['state']} ({record['activity']})"
            assert [(w[2], w[3]) for w in went] == [("park", "there")] and went[0][0] <= 1001.0, record
            assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")], record
            assert world.pages[0][2].startswith(why) and world.pages[0][2].endswith(
                "no hunt running; she's going to a safe place"), world.pages[0][2]
            assert sup.wanted_park is None and sup.last_outcome.by == "the guard" and sup.last_outcome.there
            assert _seq(states) == ["waiting", "idle", "parking", "idle"], record
        else:
            assert went == [] and world.sent == [] and world.pages == [] and sup.wanted_park is None, record
            assert _seq(states) == ["waiting", "idle"], record
        mine = marker.read()
        assert mine["state"] == "idle" and marker.left_behind(mine) is None, record  # (the loop's own, at its end)


def test_a_crash_marker_with_the_game_behind_is_told_at_once_with_no_state_to_go_by(monkeypatch, desk, states):
    """An agent that died hunting (its crash marker), the game behind another window at the next agent's start and no
    state of hers to go by (test_guard's
    test_a_hunt_killed_with_the_game_behind_is_told_at_once_with_no_state_to_go_by): the park it wants is told at the
    guard's first pass, critical, "She can't park yet" (the game isn't in front), and once; nothing sent and the game
    never brought forward. No touch, HP or look is needed to tell it."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("she never steals the focus"))
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    marker.update(pid=4242, created=7, started=EPOCH, state="hunting", activity="tour", map=MAP, t=EPOCH + 5.0)
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Claude"
    feed = Feed(world)
    feed.latest = lambda want, timeout=0.0, ask=True: None  # (no state of hers from the perception service)
    sup = _agent(world, feed)
    _run(sup, world, 1060.0)
    assert _guard_pages(world) == [("She can't park yet", True, "guard")] and world.pages[0][0] == 1000.0
    assert world.pages[0][2] == ("the agent ended while she was hunting (tour), no hunt running; the game isn't in "
                                 "front: she parks once it's put right")
    assert went == [] and world.sent == [] and (sup.wanted_park.urgent, sup.wanted_park.by) == (True, "crash")
    assert _seq(states) == ["waiting", "idle"]


# `ctl park` and the guard's park in place of `nav --park` (deleted in C30), what test_guard's `nav --park` tests
# proved, by [GVP] 10.1's names (the map it parked her on: test_the_idle_map_is_the_setting_else_the_last_live_tours,
# below; with a hunt running: test_supervisor's test_ctl_park_while_hunting_sends_nothing)

def test_a_park_with_the_game_not_in_front_sends_nothing_and_leaves_the_guard_a_note(monkeypatch, desk, states):
    """`ctl park` with the game behind another window (test_guard's test_nav_park_with_the_game_not_in_front_sends_
    nothing_and_leaves_the_note: `nav --park` sent nothing then and left the guard its note): IDLE, nothing sent and
    the game never brought forward (her park blocked at its first check), its reply saying why and that the park is
    wanted, the guard's (not ok); that park wanted is the guard's note: "She can't park yet" (regular: a note alone)
    while the game is behind, and once it's back in front, its return waited out (BACK_S twice over), the guard parks
    her ("Parking her", regular, then "She's parked"), the note over."""
    monkeypatch.setattr(g.window, "bring_to_front", lambda *a, **k: pytest.fail("she never steals the focus"))
    world = desk.world = World()
    went = _trips(monkeypatch, world)
    world.front, desk.front = False, "Claude"
    sup = _agent(world, Feed(world))
    back, notes = 1030.0, []

    def returned():
        notes.append(sup.wanted_park)
        world.front, desk.front = True, TITLE
    world.at(back, returned)
    [ticket] = _run(sup, world, back + 30.0, [(1002.0, Park())])
    assert ticket.reply == Reply(False, "not parked: blocked: the game isn't in front; a park wanted, the guard's")
    [note] = notes
    assert (note.why, note.urgent, note.by) == ("not parked: blocked: the game isn't in front", False, "ctl park")
    assert [(w[2], w[3]) for w in went] == [("park", "there")] and went[0][0] >= back + 2 * g.BACK_S
    assert world.sent and all(t >= back + 2 * g.BACK_S for t, _ in world.sent) and world.cuts == []
    assert _guard_pages(world) == [("She can't park yet", False, "guard"), ("Parking her", False, "guard"),
                                   ("She's parked", False, "park")]
    assert world.pages[0][0] < back and world.pages[0][2].endswith("the game isn't in front: she parks once it's put "
                                                                   "right")
    assert sup.wanted_park is None and sup.last_outcome.by == "the guard" and sup.last_outcome.there
    assert _seq(states) == ["waiting", "idle", "parking", "idle", "parking", "idle"]


def test_start_hunt_cancels_the_guards_park_and_nothing_is_pushed(monkeypatch, desk, states):
    """A hunt asked for while the guard parks her (test_guard's test_a_hunt_taking_over_ends_a_park: a hunt begun in
    another command ended a park at its next go, "a hunt took over", nothing more sent, and an entry of the park's own
    took nothing over): her park's cancel set at once, it ends at its next plan where she is ("cancelled"), nothing
    pushed of how it came out (the guard's "Parking her" alone), nothing more of it sent, then the hunt starts, the
    guard afresh (hunt_began: no park wanted, no episode, so no park after it on the touches before it). With no hunt
    asked, the same park goes on to its end and she's there ("She's parked")."""
    for hunt in (True, False):
        states.clear()
        world = desk.world = World()
        _grinds(monkeypatch, world)
        feed = Feed(world)
        went = _trips(monkeypatch, world, took={"park": 30.0})
        sup = _agent(world, feed)
        world.at(1010.0, feed.touched)
        world.at(1012.0, feed.touched)
        t = _run(sup, world, 1120.0, [(1015.0, Hunt(HuntPolicy(0, 1.0)))] if hunt else [])
        guards = [w for w in went if w[0] < 1015.0]
        assert [w[2] for w in guards] == ["park"] and 1012.0 <= guards[0][0] <= 1012.5, hunt
        if not hunt:
            assert [(w[2], w[3]) for w in went] == [("park", "there")] and guards[0][1] >= 1042.0
            assert _guard_pages(world) == [("Parking her", True, "guard"), ("She's parked", False, "park")]
            assert sup.last_outcome.by == "the guard" and _seq(states) == ["waiting", "idle", "parking", "idle"]
            continue
        assert guards[0][3] == "cancelled" and 1015.0 <= guards[0][1] <= 1015.25
        assert t[0].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 1
        assert [(w[2], w[3]) for w in went] == [("park", "cancelled"), ("park", "there")]  # (then the hunt's own)
        assert [(p[1], p[3], p[4]) for p in world.pages] == [("Parking her", True, "guard")]
        hunted = [s[0] for s in world.sent if s[1] == "hunt"]
        assert hunted and min(hunted) >= guards[0][1]
        assert not [s for s in world.sent if s[1] == "park" and guards[0][1] < s[0] < went[1][0]]
        assert sup.sessions[0].over is Over.TIME_UP and sup.last_outcome.by == "the hunt's time up"
        assert sup.wanted_park is None and sup.guard.status()["episode"] is None
        assert _seq(states) == ["waiting", "idle", "parking", "idle", "hunting", "parking", "idle"]


@pytest.mark.parametrize("plays", [True, False])
def test_a_hunt_its_command_ended_leaves_her_park_to_the_guard_and_its_check_that_nobody_plays_her(monkeypatch, desk,
                                                                                                 states, plays):
    """S1T-agent (the review of C29: Ctrl+C on `tour --loop` parked her as whoever pressed it came to the game): the
    held stop of `tour --loop`'s end ends its hunt where she is, nothing sent after it, and the park wanted is the
    guard's, by its rules: "She can't park yet" (regular) while the game is behind (the console Ctrl+C was pressed in
    in front); back in the game and playing her (`plays`), it leaves her alone, the note over, nothing sent; back and
    not playing, it parks her once the game's return is waited out (BACK_S twice over), "Parking her" (regular: a
    stop's note) then "She's parked"."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    feed = Feed(world)
    went = _trips(monkeypatch, world, there=("park",))
    sup = _agent(world, feed)

    def to(front: bool):
        world.front, desk.front = front, TITLE if front else "Console"
    world.at(1010.0, lambda: to(False))  # (Ctrl+C in `tour --loop`'s console)
    world.at(1015.0, lambda: to(True))   # (back in the game)
    if plays:
        for t in range(1016, 1100):
            world.at(float(t), lambda: setattr(desk, "input_at", world.time()))
    _run(sup, world, 1100.0, [(1001.0, Hunt(HuntPolicy(0, 5.0), held="h")), (1010.0, Stop(held="h"))])
    assert sup.sessions[0].over is Over.STOPPED and not [s for s in world.sent if s[1] == "hunt" and s[0] >= 1010.0]
    if plays:
        assert went == [] and [s for s in world.sent if s[0] >= 1010.0] == [] and sup.wanted_park is None
        assert _guard_pages(world) == [("She can't park yet", False, "guard")]
        assert _seq(states) == ["waiting", "idle", "hunting", "idle"]
        return
    assert [(w[2], w[3]) for w in went] == [("park", "there")] and went[0][0] >= 1015.0 + 2 * g.BACK_S
    assert _guard_pages(world) == [("She can't park yet", False, "guard"), ("Parking her", False, "guard"),
                                   ("She's parked", False, "park")]
    assert sup.wanted_park is None and sup.last_outcome.by == "the guard" and sup.last_outcome.there
    assert _seq(states) == ["waiting", "idle", "hunting", "idle", "parking", "idle"]


# `ctl stop --quit` (and `run --restart`'s) while the guard knows she's parked (the owner's answer 1 of 2026-11-24's
# second round: run G's audit found every quit making a park of its own, so one typed in a console with the game
# behind answered "not parked" a minute on, exit 1, paged "she isn't parked" and kept a park, which the next start's
# guard made with its "Parking her" push: two false alerts for a character on her safe platform all along)

PARKED_ALREADY = "parked: where her last park left her, on platform 27 (a safe platform), nobody playing her since"
CONSOLE = "Windows PowerShell"  # (the window in front once the game is sent behind)


def _keyed_parks(monkeypatch, desk, world: World) -> list:
    """Her retreats and parks faked (behavior.retreat.away, as retreat_to_safety calls it) as the key player plays
    them: a plan every 0.25 s of the world's clock for 2 s, each its 'ran' line in the player's log and its key Windows'
    last input (`_ran`), the one check before each (its cancel: "cancelled", she stays); there at its end (WENT). Each
    kept: (when it began, its kind, how)."""
    went = []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        began, end = round(world.t, 2), world.t + 2.0
        try:
            while world.t < end - 1e-9:
                if before_play is not None:
                    before_play()
                world.send(why.kind)
                _ran(world, why.kind)
                desk.input_at = world.time()
                world.sleep(0.25)
        except retreat.Cancelled:
            went.append((began, why.kind, "cancelled"))
            return Retreat(0.0, None, "cancelled")
        went.append((began, why.kind, "there"))
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    return went


def _parked_then_quit(monkeypatch, desk, scene: str = "ctl park", then=None, posts=(), behind: float = 1040.0,
                      quit_at: float = 1045.0, until: float = 1150.0, restart: Stop | None = None) -> tuple:
    """Her park (`scene`: "ctl park" at 1002 with the game in front, else a half-minute `ctl hunt` from 1001 and its
    time up's park), the game sent behind a console at `behind` by nothing of anyone's at the game (no input: a
    script's console, a scheduled task's, say), what `then(world, sup)` sets up, `posts` (t, command), and `ctl stop
    --quit` at `quit_at` (`restart`: that Stop in its place, `run --restart`'s). (the world, the agent, her parks and
    retreats, the quit's ticket, what the agent's `stopping` said 0.3 s after it: answered at once, its end next)."""
    paths.PLAYER_LOG.unlink(missing_ok=True)
    desk.input_at, desk.front = None, TITLE
    world = desk.world = World()
    went = _keyed_parks(monkeypatch, desk, world)
    if scene != "ctl park":
        _grinds(monkeypatch, world)
    sup = _heard(world, _agent(world, Feed(world)), desk)

    def sent_behind():
        desk.front, world.front = CONSOLE, False
    world.at(behind, sent_behind)
    if then is not None:
        then(world, sup)
    ending = []
    world.at(quit_at + 0.3, lambda: ending.append(sup.stopping()))
    first = (1002.0, Park()) if scene == "ctl park" else (1001.0, Hunt(HuntPolicy(0, 0.5)))
    t = _run(sup, world, until, [first, *posts, (quit_at, Stop(quit=True) if restart is None else restart)])
    return world, sup, went, t[-1], ending[0]


def _as_any(world: World, went: list, ticket, ending: str | None, quit_at: float) -> None:
    """A quit as any, the guard not knowing she's parked: not answered at once (nor the agent's end next); once nobody
    has used the keyboard or mouse for FRONT_QUIET_S, the agent brings the game (left behind a console) to the front
    itself and she parks, its own park (the owner's answer (b) of 2026-11-24's third round), then the agent's end: ok,
    nobody paged, no park kept. (Before it: its minute waited for the person's click, then "not parked", "she isn't
    parked" paged and a park kept, which the next start's guard made.)"""
    assert ending is None and ticket.reply == Reply(True, WENT.said()), (ending, ticket.reply)
    assert len(world.fronted) == 1 and quit_at <= world.fronted[0] <= quit_at + QUIT_WAIT_S, world.fronted
    assert [w[1:] for w in went if w[0] >= world.fronted[0]] == [("park", "there")], went
    assert not [page for page in world.pages if page[1] == QUIT_TITLE] and marker.read()["wanted"] is None


@pytest.mark.parametrize("mode", ["on", "alert"])
@pytest.mark.parametrize("scene", ["ctl park", "the hunt's time up"])
def test_a_quit_while_the_guard_knows_shes_parked_is_answered_at_once_with_no_park_of_its_own(monkeypatch, desk,
                                                                                             states, scene, mode):
    """The owner's answer 1 of 2026-11-24's second round ("1. A"): idle, her last park got her onto her safe platform
    (a `ctl park`, or her hunt's time up's park), the guard on (or on alert only: its rule tracked all the same),
    nobody playing her since (the park's own keys the player's, by its log), the game sent behind a console with
    nothing of anyone's at the game: `ctl stop --quit` is answered at once, "parked: where her last park left her, on
    platform 27 (a safe platform), nobody playing her since", ok (`ctl` exits 0), with no park of its own (nothing sent
    after hers), nobody paged, no park wanted, so none kept in lab/session.json and none wanted by the next start;
    lab/agent.log says why no park was made; then the agent's end (`stopping`). Before it, the quit waited its minute
    for the game, answered "not parked", exit 1, paged "she isn't parked" and kept a park, which the next start's guard
    made with its "Parking her" push."""
    settings.save({"guard": {"mode": mode}})
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, scene)
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (ctl stop --quit)", ending
    assert ctl._said(ticket.reply) == 0
    assert [w[1:] for w in went] == [("park", "there")] and not [s for s in world.sent if s[0] > went[0][0] + 2.0]
    assert world.pages == [] and sup.wanted_park is None and marker.read()["wanted"] is None
    by = "ctl park" if scene == "ctl park" else "the hunt's time up"
    assert (f"agent: `ctl stop --quit`: no park of its own: the guard knows she's parked ({WENT.said()}, for {by}; "
            "nobody playing her since): the agent ends") in sup.said
    # The agent's clean end (agent.main's shutdown marks it), then its next start on the same game: no park wanted.
    marker.update(clean=True, children={})
    nxt = _agent(world := World(t=3000.0), Feed(world), previous=marker.read())
    desk.world, desk.input_at = world, None
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None and not [line for line in nxt.said if "still wanted" in line]


def test_a_restart_parking_her_first_where_the_guard_knows_shes_parked_parks_nothing(monkeypatch, desk, states):
    """The owner's answers 2 of 2026-11-25 and 1 of 2026-11-24's second round: `run --restart` whose new agent won't
    take her park over (its guard off) is a `ctl stop --quit` (Supervisor._first_park), so with the guard knowing she's
    parked (her `ctl park` onto her safe platform, nobody playing her since) it's answered at once as one is: parked
    where her last park left her, no park of its own, nobody paged, none kept, said in lab/agent.log in its own words
    (and nothing of a park first in its reply: none was made), then the agent's end as `run --restart`'s."""
    restart = Stop(quit=True, restart=True, by="run --restart", next_map=MAP, next_guard="off")
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, restart=restart)
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (run --restart)", ending
    assert [w[1:] for w in went] == [("park", "there")] and not [s for s in world.sent if s[0] > went[0][0] + 2.0]
    assert world.pages == [] and sup.wanted_park is None and marker.read()["wanted"] is None
    assert (f"agent: `run --restart`: no park of its own: the guard knows she's parked ({WENT.said()}, for ctl park; "
            "nobody playing her since): the agent ends") in sup.said


def test_keys_typed_in_a_console_come_up_over_the_game_by_itself_leave_her_known_parked(monkeypatch, desk, states):
    """Input that never reached the game isn't touching it: her park, the game sent behind a console at 1040 by nothing
    of anyone's (a scheduled task's console, say), then keys typed in that console from 1041, the game behind at every
    look since (none in front at a look nor at the one before): the quit is answered at once, as with nothing typed."""
    def then(world, sup):
        for i in range(12):
            world.at(1041.0 + 0.25 * i, lambda: setattr(desk, "input_at", world.time()))
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then)
    assert desk.input_at >= EPOCH + 1043.0
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (ctl stop --quit)", ending


def test_the_pcs_clock_drifting_or_read_late_leaves_her_known_parked(monkeypatch, desk, states):
    """Only the PC's clock set back drops her park (care.CLOCK_SLACK_S): its slow drift against the monotonic clock
    (here 4 ms a second slow, 0.16 s over her 41 s parked, far past that slack, the least followed down), or a look
    whose wall time is read late (0.2 s, a thread held between its two reads: it only adds to their difference), with
    nothing at the game since her park: the quit is answered at once."""
    late = []

    def then(world, sup):
        def wall():
            drift = 0.004 * max(0.0, world.t - 1004.0)
            if world.t >= 1030.0 and (not late or late[0] == world.t):  # (each read at the first look from 1030)
                late[:1] = [world.t]
                return world.time() - drift + 0.2
            return world.time() - drift
        sup.guard.clock = sup.guard.guard.clock = wall
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then)
    assert late and late[0] < 1031.0, late
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (ctl stop --quit)", ending


class _Busy:
    """A feature whose tick takes 2 s of the world's clock once, at `at` or after (an activity of the agent's own: no
    tick looks at her input meanwhile), nothing sent."""

    def __init__(self, world: World, at: float):
        self.world, self.at, self.done = world, at, False

    def tick(self, now: float) -> None:
        if not self.done and self.world.t >= self.at:
            self.done = True
            self.world.sleep(2.0)


class _Between:
    """A feature after the guard's (its tick follows the tick's look at her input and the guard's pass): at its first
    tick at `at` or after, each (dt, fn) of `then` due dt s on, before the next tick's look (0.25 s) where dt is under
    that."""

    def __init__(self, world: World, at: float, then):
        self.world, self.at, self.then, self.done = world, at, then, False

    def tick(self, now: float) -> None:
        if not self.done and self.world.t >= self.at:
            self.done = True
            for dt, fn in self.then:
                self.world.at(self.world.t + dt, fn)


NOT_SAFE = Retreat(0.0, Place(23, 510.0, "the safest within reach", 1.5, 0.12), "arrived", 2.0, (23, 510.0))
SWITCHER = "Task Switching"  # (the window in front while Alt+Tab's Alt is held)


def _not_known(case: str, monkeypatch, desk):
    """What keeps the guard from knowing she's parked (`case`), as `_parked_then_quit`'s `then`, `posts` and the rest
    of its arguments: (then, posts, {scene, behind, quit_at, until} where not its own)."""
    kw, posts = {}, []

    def key():  # (a key of someone's, the game in front)
        desk.input_at = desk.world.time()

    def to_console():  # (a click on the console: the game behind it)
        desk.front, desk.world.front = CONSOLE, False
        key()

    def then(world, sup):
        if case == "someone played her since":
            world.at(1020.0, key)
        elif case == "a lone click on the console":  # (the console clicked as the game is sent behind: no key at it)
            world.at(1040.0, key)
        elif case == "touched since her park, the guard on alert only":  # ("She needs you", its episode not pending)
            settings.save({"guard": {"mode": "alert"}})
            world.at(1030.0, lambda: sup.hunter.senses.feed.touched())
            world.at(1032.0, lambda: sup.hunter.senses.feed.touched())
        elif case == "she died since her park":  # (her HP 0 told for DEAD_S: "She died", the note done)
            tap = [600.0]

            def zero():
                tap[0] += 2 * DEAD_S
                sup.hunter.senses.feed.on_state(WorldState(int(tap[0]), tap[0], True, hp=0.0, mp=0.5, hp_of=(0, 1244)))
            for at in (1020.0, 1021.0, 1022.0):
                world.at(at, zero)
        elif case == "Windows didn't tell her input once":
            told = SimpleNamespace(on=True)
            monkeypatch.setattr(g.window, "last_input_age", lambda: None if not told.on else NO_INPUT_S if
                                desk.input_at is None else world.time() - desk.input_at)
            world.at(1020.0, lambda: setattr(told, "on", False))
            world.at(1020.6, lambda: setattr(told, "on", True))
        elif case == "no game window a while since":  # (the guard's passes not made then; back on the same process)
            def gone():
                desk.front, world.present = CONSOLE, False

            def back():
                desk.front, world.present = TITLE, True
            world.at(1020.0, gone)
            world.at(1025.0, back)
        elif case == "the guard off":
            settings.save({"guard": {"mode": "off"}})
        elif case == "the guard off a while since":
            world.at(1020.0, lambda: settings.save({"guard": {"mode": "off"}}))
            world.at(1025.0, lambda: settings.save({"guard": {"mode": "on"}}))
        elif case == "the guard turned off as it's taken":  # (`ctl guard off` just before: no pass of it made since)
            world.at(1044.95, lambda: settings.save({"guard": {"mode": "off"}}))
        elif case == "a park wanted":  # (a plain `ctl stop` with the game minimized, then restored behind a console)
            def minimized():
                desk.front, world.minimized = CONSOLE, True
            world.at(1020.0, minimized)
            posts.append((1022.0, Stop()))
            world.at(1030.0, lambda: setattr(world, "minimized", False))
            world.at(1030.0, lambda: setattr(world, "front", False))
        elif case in ("a park wanted, the guard on alert only", "a park wanted in the tick before the quit's"):
            # (a plain `ctl stop` with the game minimized: no episode of the guard's pending as the quit is taken, its
            # pass on alert only ending it at once, or none made between that stop's tick and the quit's)
            def minimized():
                desk.front, world.minimized = CONSOLE, True
            world.at(1041.0, minimized)
            if case == "a park wanted, the guard on alert only":
                settings.save({"guard": {"mode": "alert"}})
                posts.append((1042.0, Stop()))
            else:
                posts.append((1044.9, Stop()))
        elif case == "the guard's own park pending":  # (touched twice with the game behind: "She can't park yet")
            world.at(1041.0, lambda: sup.hunter.senses.feed.touched())
            world.at(1043.0, lambda: sup.hunter.senses.feed.touched())
        elif case == "a plan of the player's since":  # (her pet's food: its 'ran' line, its key Windows' last input,
            def food():                               # the game sent behind before the next look saw it in front)
                _ran(world, "pet_food")
                to_console()
            world.at(1039.9, food)
        elif case == "a gap in the looks":
            sup.features = (*sup.features, _Busy(world, 1020.0))
        elif case == "a pass of the guard's failing since":  # (once: said, the passes after it made)
            real, failed = sup.guard.pass_.tick, []

            def tick():
                if not failed and world.t >= 1020.0:
                    failed.append(world.t)
                    raise RuntimeError("a fault of the pass's own")
                return real()
            sup.guard.pass_.tick = tick
        elif case == "keys at the game right after her park":  # (her park over at 1004: within guard.KEY_SLACK_S of
            for t in (1004.1, 1004.2, 1004.3, 1004.4):        # its last plan's whole-second stamp, 1003)
                world.at(t, key)
            world.at(1004.45, to_console)
        elif case == "keys at the game just back in front":  # (the game behind from 1010; a click brings it to the
            def forward():                                   # front at 1030, 3 s of keys, within guard.BACK_S of it)
                desk.front, world.front = TITLE, True
                key()
            world.at(1030.0, forward)
            for i in range(1, 13):
                world.at(1030.0 + 0.25 * i, key)
            world.at(1033.1, to_console)
        elif case == "a key at the game seen by a pass of the guard's alone":  # (the game behind from 1010, back in
            # front at 1030 by nothing of anyone's; a key at it within guard.BACK_S of that, between a tick's look at
            # her input and the guard's pass in that tick, the game sent behind before the next look)
            def back():
                desk.front, world.front = TITLE, True
            world.at(1030.0, back)

            class Key:  # (a feature ahead of the guard's: its tick between the tick's look and the guard's pass)
                done = False

                def tick(self, now):
                    if not self.done and world.t >= 1031.0 and now >= sup.guard._next:
                        self.done = True
                        key()
                        world.at(world.t + 0.1, to_console)
            sup.features = (Key(), *sup.features)
        elif case == "keys at the game while her park's pages went":  # (its end's flush of its pages, 2.5 s: a PC
            flushed = []                                              # page's beeps; no look meanwhile)

            def flush(timeout=None):
                out = sup.last_outcome
                if not flushed and out is not None and out.there:
                    flushed.append(world.t)
                    for _ in range(8):
                        world.sleep(0.25)
                        key()
                    to_console()
                    world.sleep(0.5)
                return True
            sup.ports.notifier.flush = flush
        elif case == "keys at the game while her park's pages went, half a second":
            # (her hunt's time up's park, its end's flush of its pages under HANDS_FRESH_S: no gap in the looks; keys
            # at the game in front, then the console clicked before the first look since her park)
            flushed = []

            def flush(timeout=None):
                out = sup.last_outcome
                if not flushed and out is not None and out.there:
                    flushed.append(world.t)
                    world.sleep(0.15)
                    key()
                    world.sleep(0.15)
                    to_console()
                    world.sleep(0.2)
                return True
            sup.ports.notifier.flush = flush
        elif case == "a key at the game, the console clicked before the next look":
            # (both between two looks: the one before saw the game in front, the next sees the console)
            sup.features = (*sup.features, _Between(world, 1020.0, [(0.05, key), (0.15, to_console)]))
        elif case == "a key at the game, the console clicked, before the guard's pass":
            # (a feature ahead of the guard's, its tick between the tick's look at her input and the guard's pass in
            # it: the look saw the game in front, the pass sees the console, and the next look the console too)
            class Both:
                done = False

                def tick(self, now):
                    if not self.done and world.t >= 1031.0 and now >= sup.guard._next:
                        self.done = True
                        key()
                        to_console()
            sup.features = (Both(), *sup.features)
        elif case == "Alt+Tab from the game":
            # (Alt, her jump key, down at the game in front; the task switcher in front at Tab, at the next look; the
            # console once Alt is let go)
            def tab():
                desk.front, world.front = SWITCHER, False
                key()

            def console():
                desk.front = CONSOLE
                key()
            sup.features = (*sup.features, _Between(world, 1020.0, [(0.08, key), (0.18, tab), (0.40, console)]))
        elif case == "the PC's clock set back since her park":
            # (10 s at 1006, w32time's or the VM's time sync's step, her park over at 1004; Windows' last input as its
            # tick count has it, not set back; then 2 s of keys at the game, in front)
            back = SimpleNamespace(s=0.0)

            def wall():
                return world.time() - back.s
            sup.guard.clock = sup.guard.guard.clock = wall
            world.at(1006.0, lambda: setattr(back, "s", 10.0))
            for i in range(9):
                world.at(1008.0 + 0.25 * i, key)
        elif case == "her last a stop's retreat to a place that isn't safe":  # (the safety stop's, at 1010: there,
            keyed = retreat.away                                           # on the safest within reach)

            def away(h, seen, why, log=None, rng=None, *, before_play=None):
                out = keyed(h, seen, why, log, rng, before_play=before_play)
                return NOT_SAFE if why.kind == "stop" and out.there() else out
            monkeypatch.setattr(retreat, "away", away)
            world.at(1010.0, lambda: setattr(world, "failure", SafetyStop(0.15, 3.0, 6, 0.2)))
        elif case == "the game started again":
            world.at(1042.0, lambda: setattr(world, "game", (GAME[0] + 1, GAME[1] + 7)))
        elif case == "a hard stop since":
            posts.extend([(1020.0, Stop(now=True, by="ctl stop --now")), (1022.0, Resume())])
        elif case == "her retreat from the Lie Detector her last":  # (nobody playing, the game in front: hers made)
            monkeypatch.setattr(client, "alarm_retreat",
                                lambda: (desk.world.t - desk.world.alarm_at, 9.0, "mini-game notice"))
            world.lie_detector(1070.0, 1090.0)
    if case == "her retreat from the Lie Detector her last":  # (the game in front till after her retreat's clear)
        kw = {"behind": 1095.0, "quit_at": 1105.0, "until": 1200.0}
    elif case in ("keys at the game just back in front", "a key at the game seen by a pass of the guard's alone"):
        kw = {"behind": 1010.0}
    elif case == "her last a stop's retreat to a place that isn't safe":
        kw = {"scene": "a hunt"}
    elif case == "keys at the game while her park's pages went, half a second":  # (her hunt's time up's park: no look
        kw = {"scene": "the hunt's time up"}  # since its start, its guard afresh, so none told the game in front before)
    return then, posts, kw


@pytest.mark.parametrize("case", ["someone played her since", "a lone click on the console",
                                  "touched since her park, the guard on alert only", "she died since her park",
                                  "Windows didn't tell her input once",
                                  "no game window a while since", "the guard off", "the guard off a while since",
                                  "the guard turned off as it's taken", "a park wanted",
                                  "a park wanted, the guard on alert only",
                                  "a park wanted in the tick before the quit's", "the guard's own park pending",
                                  "a plan of the player's since", "a gap in the looks",
                                  "a pass of the guard's failing since", "keys at the game right after her park",
                                  "keys at the game just back in front",
                                  "a key at the game seen by a pass of the guard's alone",
                                  "keys at the game while her park's pages went",
                                  "keys at the game while her park's pages went, half a second",
                                  "a key at the game, the console clicked before the next look",
                                  "a key at the game, the console clicked, before the guard's pass",
                                  "Alt+Tab from the game", "the PC's clock set back since her park",
                                  "her last a stop's retreat to a place that isn't safe", "the game started again",
                                  "a hard stop since", "her retreat from the Lie Detector her last"])
def test_a_quit_works_as_any_wherever_the_guard_doesnt_know_shes_parked(monkeypatch, desk, states, case):
    """Fail closed: wherever it isn't known that nobody played her since her park onto a safe place, or a park is
    wanted, the quit works as any (`_as_any`: the agent brings the game to the front itself once nobody has used the
    keyboard or mouse for FRONT_QUIET_S and she parks, its own park): a key of someone's with the game in front since
    (the guard's rule); a lone click on the console with the game in front at the look before (the switch to the
    console by hand: the strict rule the review of 802d4690 asked, kept, and its trade-off put to the owner by the
    review of 4b0a388d); a touch of hers counted by a pass since (the guard on alert only, its "She needs you" ending
    its episode at once: a hit may have knocked her off her platform), or her HP 0 since ("She died": her death ends its
    note), the review of 4b0a388d; any input seen at a look with the game in front since, which the guard's rule lets
    pass (keys within
    guard.KEY_SLACK_S of her park's last plan's whole-second stamp, taken as the player's; keys within guard.BACK_S of
    the game's return, taken as the click that brought it: the person back at the console before the minute is out),
    a pass's own look among them (a key come between a tick's look at her input and the guard's pass in it); input
    seen at a look with the game behind but in front at the look before (a key at the game, then the console clicked,
    both between two looks, or between a tick's look and the guard's pass in it; Alt+Tab from the game, its Alt down
    at it, the task switcher in front at the next look),
    or at the first look since her park (keys at the game while her hunt's time up's park flushed its pages for half a
    second, the console clicked before that look: the game taken for in front before it, which no look since her
    hunt's start told); her input not told by Windows at a
    look since, or not looked at all along since (a gap in the looks: an activity of the agent's own; the first look
    after her park more than a second after it: her park's end waiting on its pages, keys at the game meanwhile and
    the game sent behind before it was over), or hidden by a plan of the player's since (her pet's food, its key not
    seen at a look with the game in front: its 'ran' line in the player's log), or by the PC's clock set back since her
    park (keys at the game after it, older than her park by that clock); a pass of the guard's not made since (no game
    window a while, back on the same game) or failing; the guard off now, or at a pass since (its rule isn't tracked
    then); a park wanted (a plain `ctl stop` with the game minimized: the guard's episode pending on it, or none, on
    alert only or as the stop is taken in the tick before the quit's), or the guard's own (its episode pending:
    touched with the game behind); her last outcome a stop's retreat onto a place that isn't safe (the safety stop's,
    to the safest within reach: "parked: where her last park left her" would say so of it, and no park would be made);
    the game started again since (she's at login or in town); a hard stop since, `ctl resume` after it (she was
    theirs); her retreat from the Lie Detector her last (the person answers the test at the game: after one she isn't
    known parked, and the agent was halted on it)."""
    then, posts, kw = _not_known(case, monkeypatch, desk)
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then, posts=posts, **kw)
    _as_any(world, went, ticket, ending, kw.get("quit_at", 1045.0))
    assert not [line for line in sup.said if "the guard knows she's parked" in line]
    if case == "her retreat from the Lie Detector her last":
        assert [w[1:] for w in went][:2] == [("park", "there"), ("lie_detector", "there")]
        assert "halted (lie detector)" in _seq(states)
    elif case == "touched since her park, the guard on alert only":
        assert _guard_pages(world)[0] == ("She needs you", True, "guard") and not sup.guard.guard.state.get("pending")
    elif case == "she died since her park":
        assert [page[1] for page in world.pages][:1] == ["She died"] and sup.wanted_park is None
    elif case == "a pass of the guard's failing since":
        assert ("agent: a feature's tick failed (RuntimeError: a fault of the pass's own); it goes on") in sup.said
    elif case == "her last a stop's retreat to a place that isn't safe":
        assert [w[1] for w in went][:1] == ["stop"] and not NOT_SAFE.place.safe
    elif case.startswith("a park wanted"):  # (her park the quit's, urgent if that was: none kept after it)
        assert sup.last_outcome.by == "ctl stop" and sup.wanted_park is None


@pytest.mark.parametrize("resumed", [False, True])
def test_after_an_errors_halt_the_guard_doesnt_know_shes_parked_and_the_quit_parks_her_as_before(monkeypatch, desk,
                                                                                                 states, resumed):
    """HALTED(ERROR) (a failure of the loop's own while she idles on her safe platform): no pass of the guard's is
    made halted, so it doesn't know she's parked, then or after: a quit taken in that halt takes her out of it as `ctl
    park` does and parks her as any quit (the minor of run G's audit), and one taken after `ctl resume` from it so too
    (her input looked at with the agent halted since her park)."""
    failed = []

    def then(world, sup):
        real = sup._ready_tick

        def ready():
            if not failed and world.t >= 1020.0:
                failed.append(world.t)
                raise RuntimeError("a fault of the loop's own")
            real()
        sup._ready_tick = ready
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then,
                                                         posts=[(1030.0, Resume())] if resumed else [])
    assert failed and "halted (error)" in _seq(states)
    _as_any(world, went, ticket, ending, 1045.0)
    lifted = ("agent: `ctl stop --quit` halted on an error (its loop failed (RuntimeError: a fault of the loop's own): "
              "`ctl resume`): out of it as `ctl park` takes her out of it, to park her")
    assert (lifted in sup.said) is not resumed


def test_a_quit_while_shes_known_parked_waits_out_a_lie_detector_up_as_its_taken(monkeypatch, desk, states):
    """The Lie Detector's rules come first: she's known parked (as `test_a_quit_while_the_guard_knows_shes_parked_...`)
    till its alarm comes, the game behind (no retreat of the agent's own), and the quit taken with it up is waited out
    as ever (the owner's answer 1 of 2026-11-24), never answered parked at once: at its clear (and the settle, 1062), a
    park wanted after it (the person answered the test at the game), its wait again by the same rule (the owner's
    answer (b) of its third round): nobody at the keyboard or mouse, the agent brings the game to the front itself and
    she parks, the quit's own park, ok, none kept."""
    def then(world, sup):
        world.lie_detector(1042.0, 1060.0)
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then, until=1200.0)
    assert ending is None and ticket.reply == Reply(True, WENT.said()), ticket.reply
    assert [w[1:] for w in went] == [("park", "there"), ("park", "there")] and world.fronted == [1062.0]
    assert not [page for page in world.pages if page[1] == QUIT_TITLE] and marker.read()["wanted"] is None
    assert LIE_OVER in sup.said
    assert "halted (lie detector)" in _seq(states)
    assert not [line for line in sup.said if "the guard knows she's parked" in line]


def test_she_isnt_known_parked_as_a_quit_is_taken_with_the_alarm_up_or_not_read(monkeypatch, desk, states):
    """The Lie Detector's rules come first even before the agent has halted on its alarm (up between its tick's look at
    it and the quit's taking): the Supervisor's `_known_parked` answers None with the alarm up, or with it not read
    (fail closed), she known parked all the same by the guard; with it down, her last outcome, and the quit taken
    next is answered at once."""
    seen = []

    def then(world, sup):
        def look():
            seen.append(sup._known_parked() is sup.last_outcome)
            world.alarm = {"reason": "lie_detector", "at": world.time(), "form": "mini-game notice",
                           "seen_first": "mini-game notice", "retreat_s": 9.0, "forms": ["mini-game notice"]}
            seen.append(sup._known_parked())
            world.alarm = None
            info = sup.ports.alarm.info

            def unread():
                raise OSError("the alarm file can't be read")
            sup.ports.alarm.info = unread
            seen.append(sup._known_parked())
            sup.ports.alarm.info = info
            seen.append(sup.guard.known_parked() is sup.last_outcome)
        world.at(1044.0, look)
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then)
    assert seen == [True, None, None, True]
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (ctl stop --quit)"


def test_run_restart_passes_its_park_to_the_new_agent_whose_guard_makes_it_by_its_own_rules(monkeypatch, desk,
                                                                                               states):
    """The owner's answer (a) of 2026-11-24's third round, end to end with the real guard: idle on her safe platform
    after a `ctl park`, the console clicked by hand (1040: the switch to it touches the game by the guard's looks, so it
    doesn't know she's parked), then `run --restart` (1045): the old agent ends at once, with no park of its own and
    nothing brought forward, the park a quit would have made passed on in lab/session.json, said, nobody paged. The new
    agent (after the clean end, on the same game) wants it and its guard makes it by its own rules, never bringing the
    game forward: with the game behind, "She can't park yet" (regular: a note), then, once the person has brought the
    game to the front (3010) and left it twice guard.BACK_S, "Parking her" and her park, "She's parked"."""
    restart = Stop(quit=True, restart=True, by="run --restart", next_map=MAP, next_guard="on")
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=lambda world, sup: world.at(
        1040.0, lambda: setattr(desk, "input_at", world.time())), posts=[], until=1100.0, restart=restart)
    assert ending == "the agent stopping (run --restart)" and ticket.reply.ok is False
    assert ticket.reply.said == ("not parked: `run --restart` ends the agent at once, with no park of its own; she's "
                                 "where she was, and the new agent wants her parked, on this game and map: its guard's "
                                 "once the game is in front and nobody plays her")
    assert [w[1:] for w in went] == [("park", "there")] and world.fronted == [] and world.pages == []
    assert marker.read()["wanted"]["why"] == "`run --restart` with no hunt running (idle)"
    # The new agent: the park the agent before wanted, its guard's; the game behind, then brought to the front.
    marker.update(clean=True, children={})
    desk.input_at, desk.front = None, CONSOLE
    world = desk.world = World(t=3000.0)
    world.front = False
    went = _keyed_parks(monkeypatch, desk, world)
    nxt = _heard(world, _agent(world, Feed(world), previous=marker.read()), desk)

    def forward():
        desk.front, world.front = TITLE, True
        desk.input_at = world.time()
    world.at(3010.0, forward)
    _run(nxt, world, 3060.0)
    assert ("agent: the park the agent before still wanted as it ended (`run --restart` with no hunt running (idle)): "
            "a park wanted, the guard's once the game is in front") in nxt.said
    assert _guard_pages(world) == [("She can't park yet", False, "guard"), ("Parking her", False, "guard"),
                                   ("She's parked", False, "park")]
    assert [w[1:] for w in went] == [("park", "there")] and went[0][0] >= 3010.0 + 2 * g.BACK_S
    assert world.fronted == [] and nxt.wanted_park is None


def test_each_layer_of_whether_shes_known_parked_fails_closed_on_its_own(monkeypatch, desk, states):
    """Each rule of the Supervisor's `_known_parked`, with a feature that always says she's parked (its known_parked:
    her last outcome) in place of the agent's own (the guard's rules, which catch most of the same, out of the way): her
    last outcome while nothing stands in the way; None with the agent neither IDLE nor WAITING (halted: no pass of the
    guard's is made then), a park wanted, a hard stop asked and not handled yet (`_hard`), its gate shut
    (client.stopped: lab/STOP, say, the agent not halted on it yet), a feature's known_parked failing (said once), or
    one answering another outcome than her last. And the guard's own (GuardFeature.known_parked, asked alone) None with
    a park wanted, whatever the Supervisor checks. All of them put back, the quit next is answered at once. (The
    review of S1Z-parked-quit found the Supervisor's state and hard-stop rules and both layers' park-wanted rule failing
    no test when taken out.)"""
    seen = {}

    def then(world, sup):
        def look():
            out, features = sup.last_outcome, sup.features
            sup.features = (SimpleNamespace(known_parked=lambda: sup.last_outcome),)
            seen["nothing in the way"] = sup._known_parked() is out
            for state in (State.HALTED, State.PARKING, State.HUNTING):
                was, sup.state = sup.state, state
                seen[state.value] = sup._known_parked()
                sup.state = was
            sup.wanted_park = WantedPark("`ctl stop` with no hunt running (the game is minimized)", False, world.time(),
                                         "ctl stop")
            seen["a park wanted"] = sup._known_parked()
            seen["a park wanted, the guard's own"] = sup.guard.known_parked()
            sup.wanted_park = None
            sup._hard = "ctl stop --now"
            seen["a hard stop asked"] = sup._known_parked()
            sup._hard = None
            with monkeypatch.context() as m:
                m.setattr(client, "stopped", lambda: "lab/STOP")
                seen["its gate shut"] = sup._known_parked()

            def fails():
                raise RuntimeError("its fault")
            sup.features = (SimpleNamespace(known_parked=fails),)
            seen["a feature failing"] = sup._known_parked()
            sup.features = (SimpleNamespace(known_parked=lambda: dataclasses.replace(out)),)
            seen["another outcome"] = sup._known_parked()
            sup.features = features
            seen["the guard's, nothing in the way"] = sup.guard.known_parked() is out
        world.at(1044.0, look)
    world, sup, went, ticket, ending = _parked_then_quit(monkeypatch, desk, then=then)
    assert seen == {"nothing in the way": True, "halted": None, "parking": None, "hunting": None,
                    "a park wanted": None, "a park wanted, the guard's own": None, "a hard stop asked": None,
                    "its gate shut": None, "a feature failing": None, "another outcome": None,
                    "the guard's, nothing in the way": True}, seen
    assert "agent: whether she's known parked not told (RuntimeError: its fault): she isn't" in sup.said
    assert ticket.reply == Reply(True, PARKED_ALREADY) and ending == "the agent stopping (ctl stop --quit)"


# --- one PetCare --------------------------------------------------------------------------------------------------------

def test_one_pet_care_is_shared_by_the_idle_tick_and_every_hunter_and_no_hunter_keeps_a_vitals(monkeypatch, desk,
                                                                                                states):
    """One PetCare (share_pet): her idle hunter's and the session's hunter's pet is the agent's one, its keys, eyes and
    log the hunter's (as the simulator shares its own), tended every PET_EVERY_S between hunts and never while she
    hunts or parks (her hunt's looks feed it then: Hunter.feed_pet_if_due), its fullness followed in pet.json; no
    hunter the agent builds keeps a Vitals of its own (the VitalsTap's is the one)."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)
    feed = Feed(world)
    sup = _agent(world, feed)
    one, tended = sup.pet.care, []
    real = one.tend
    one.tend = lambda **kw: tended.append((round(world.t, 2), kw)) or real(**kw)
    _run(sup, world, 1300.0, [(1100.0, Hunt(HuntPolicy(0, 1.0)))])
    idle, hunting = sup.hunters
    assert idle.pet is one and hunting.pet is one and sup.hunter is hunting
    assert one.actions is hunting.actions and one.eyes is hunting.senses.eyes and one.trusted is hunting._pet_key_trusted
    assert idle.vitals is None and hunting.vitals is None
    (hunt_from, _), = _spans(states, "hunting", 1300.0)
    (_, park_to), = [s for s in _spans(states, "parking", 1300.0) if s[0] > hunt_from]
    times = [t for t, _ in tended]
    assert times[:2] == [1000.0, 1060.0] and not [t for t in times if hunt_from <= t < park_to]
    assert park_to <= times[2] <= park_to + 0.5 and [b - a for a, b in zip(times[2:], times[3:])] == [60.0, 60.0]
    assert all(kw == {"present": True, "read_ok": True} for _, kw in tended)
    assert json.loads(paths.PET.read_text())["level"] == pytest.approx(90.0, abs=1.0) and idle.fed == hunting.fed == []


def test_the_pets_tick_follows_the_settings_the_game_away_and_a_food_refused(monkeypatch, desk):
    """Her pet's tick as [pet] has it: `care` off, no tend; `only_when_in_front`, none with another window in front;
    `read_fullness` off, no read. The game's window gone, the time isn't the pet's (tend not present) and, once it's
    back, PetCare.away; minimized, not present. A food the player refuses is said and tried at the next tick."""
    world = desk.world = World()
    feed = Feed(world)
    sup = _agent(world, feed)
    one, tended, away = sup.pet.care, [], []
    one.tend = lambda **kw: tended.append((round(world.t, 2), kw))
    one.away = lambda: away.append(round(world.t, 2))
    world.at(1070.0, lambda: setattr(world, "present", False))
    world.at(1130.0, lambda: setattr(world, "present", True))
    world.at(1190.0, lambda: setattr(world, "minimized", True))
    _run(sup, world, 1250.0)
    present = [(t, kw["present"]) for t, kw in tended]
    assert [p for _, p in present] == [True, True, False, True, False] and away == [1130.0]
    settings.save({"pet": {"care": False}})
    tended.clear()
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    sup.pet.care.tend = lambda **kw: tended.append(kw)
    _run(sup, world, 1100.0)
    assert tended == []
    settings.save({"pet": {"care": True, "only_when_in_front": True, "read_fullness": False}})
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    sup.pet.care.tend = lambda **kw: tended.append((round(world.t, 2), kw))
    world.at(1001.0, lambda: setattr(world, "front", False))  # (another window in front after the first tend)
    world.at(1090.0, lambda: setattr(world, "front", True))
    _run(sup, world, 1150.0)
    # (1000 and 1120: 1060 had another window in front, the pass dialog known not up since 1000: the agent's start's
    # look, so its tend isn't held for it, Supervisor.dialog_unsure)
    assert tended == [(1000.0, {"present": True, "read_ok": False}), (1120.0, {"present": True, "read_ok": False})]
    tended.clear()

    world = desk.world = World()
    sup = _agent(world, Feed(world))
    errors = [client.LieDetectorAlarm("Lie Detector on screen: all input stopped")]

    def tend(**kw):
        if errors:
            raise errors.pop(0)
        tended.append(kw)
    sup.pet.care.tend = tend
    tended.clear()
    _run(sup, world, 1100.0)
    assert "pet: no food given (LieDetectorAlarm: Lie Detector on screen: all input stopped); tried again at the next " \
           "tick" in sup.said and len(tended) == 1


def test_the_one_pet_cares_settings_and_pages_reach_her_hunts_looks_too(monkeypatch, desk):
    """The one PetCare (PetFeature's) goes by [pet] as the agent reads it at each tend (PetCare.switches) and pages its
    pet food doubt through the agent's notifier (PetCare.page: [alerts] pet_food), so a hunt's hunter that shares it
    (share_pet: every hunter the agent builds) tends it by them at her looks too (Hunter.feed_pet_if_due), as between
    hunts: [pet] care off, nothing read or fed there; read_fullness off, no read; on, read and fed; its doubt paged by
    the notifier as alert pet_food, never at the PC from her own thread (tests/conftest.py refuses
    control.alarm.page)."""
    import types
    from gamelab.behavior.hunter import Hunter
    from test_pet import _DeadKey
    monkeypatch.setattr(pet_module, "SETTLE_S", 0)
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    one = sup.pet.care
    assert one.switches() == settings.DEFAULT.pet
    game = _Game(40)
    hunter = SimpleNamespace(actions=_DeadKey(game), senses=SimpleNamespace(eyes=_Eyes()), log=lambda m: None,
                             _pet_key_trusted=lambda: True, _pet_doubted=lambda text: None)
    care.share_pet(hunter, one)
    one._ocr = game
    paths.PET.unlink()  # (never read)
    feed = types.MethodType(Hunter.feed_pet_if_due, hunter)
    settings.save({"pet": {"care": False}})
    assert feed(None) is False and game.plans == [] and not paths.PET.exists()
    settings.save({"pet": {"care": True, "read_fullness": False}})
    assert feed(None) is False and game.plans == []
    settings.save({"pet": {"read_fullness": True}})
    assert feed(None) is True and game.plans == ["pet_info", "pet_food", "pet_food", "pet_close"]
    assert [(title, critical, kind) for _, title, _, critical, kind in world.pages] == [
        ("MapleStory: her pet food", False, "pet_food")]


def test_the_idle_pet_tick_goes_on_when_a_food_is_refused_or_not_answered(monkeypatch, desk, states):
    """Her pet's tick between hunts goes on: a food the player refuses (the alarm's limits: LieDetectorAlarm) or
    doesn't answer (it has stopped: PlayerError) is said, and tried again at the next tick, PET_EVERY_S on (it ended
    `pet --every`, then the pet host's follow said it and went on); the agent idle all along, nothing of it taken for
    a feature's tick that failed."""
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    errors = [client.LieDetectorAlarm("Lie Detector on screen: all input stopped"),
              client.PlayerError("no result after 120s; is the player running?")]
    tended = []

    def tend(**kw):
        tended.append(world.t)
        if errors:
            raise errors.pop(0)
        return 80.0
    sup.pet.care.tend = tend
    _run(sup, world, 1130.0)
    assert tended == [1000.0, 1060.0, 1120.0] and sup.pet.level == 80.0
    assert ("pet: no food given (LieDetectorAlarm: Lie Detector on screen: all input stopped); tried again at the next "
            "tick") in sup.said
    assert ("pet: no food given (PlayerError: no result after 120s; is the player running?); tried again at the next "
            "tick") in sup.said
    assert not [line for line in sup.said if "tick failed" in line] and _seq(states) == ["waiting", "idle"]


def test_waiting_for_the_game_tends_with_time_not_counted(monkeypatch, desk, states):
    """The agent started with no game running waits for its window (WAITING, said once; no idle hunter, nothing sent
    and no tend: nothing to feed her pet by), where `pet --every 1` ended and its babysitter started it again every
    5 s (babysit.log: "no window titled 'MapleStory'"). The game there: the time waited for it isn't the pet's
    (PetCare.away), her idle hunter built and her pet tended, its fullness followed from where it was. Its window
    closed again: her pet's tends go on every PET_EVERY_S with the time not counted (present False), and `away` at
    its return: half an hour away, the fullness followed lost only the minutes the game was there, and no food given
    (counted, that half hour would have had it under FOLLOW_FEED_BELOW, and fed)."""
    world = desk.world = World()
    world.present = False
    paths.PET.write_text(json.dumps({"level": 90.0, "at": world.time()}), encoding="utf-8")
    sup = _agent(world, Feed(world))
    one, tended, away = sup.pet.care, [], []
    one.clock = world.time  # (its time the world's)
    real_tend, real_away = one.tend, one.away
    one.tend = lambda **kw: tended.append((world.t, kw["present"])) or real_tend(**kw)
    one.away = lambda: away.append(world.t) or real_away()
    world.at(1100.0, lambda: setattr(world, "present", True))
    world.at(1190.0, lambda: setattr(world, "present", False))
    world.at(3000.0, lambda: setattr(world, "present", True))
    _run(sup, world, 3030.0)
    assert sup.said.count("agent: waiting: no game window") == 2  # (once each time it's gone)
    assert away == [1100.0, 3000.0] and len(sup.hunters) == 1
    assert tended == [(1100.0, True), (1160.0, True), *[(1220.0 + 60.0 * k, False) for k in range(30)], (3020.0, True)]
    assert json.loads(paths.PET.read_text())["level"] == pytest.approx(90.0 - 80.0 / pet_module.TICK_S)
    assert sup.hunters[0].fed == [] and world.sent == [] and world.pages == []
    assert _seq(states) == ["waiting", "idle", "waiting", "idle"]


def test_her_idle_hunter_is_dropped_as_the_client_leaves_her_eyes_size_and_built_again_once_its_right(monkeypatch,
                                                                                                        desk, states):
    """The owner's answer of 2026-12-01 and the call stated with it (i): her idle hunter dropped as the client leaves
    the size her eyes are made for (WindowFeature.misfit, Supervisor._refit, read off the window alone), full screen
    or windowed at another size: her build refused there (as gamelab.__main__._eyes refuses it), so no tend, no guard's
    pass and no PetWait (whose own try at full screen had been all the agent did there: the audit of S1J found the agent
    IDLE at full screen, the window fix never ticking); set right, built again and tended as before, at once as the
    client is back (WindowFeature.fit_again: the review of 87ef7301 found her failed build tried again BUILD_AGAIN_S
    on only, where no episode of the window fix's had been opened, none here with no viewer). The game windowed at
    1920x1080 is the wrong resolution, its build refused in its words. Before, at full screen her PetWait waited, and
    at 1920x1080 (then calibrated) her eyes were made again for it."""
    world = desk.world = World()
    feed = Feed(world)
    feed.problem = lambda: None
    feed.full_frame = lambda after, timeout=1.0, any_size=False: pytest.fail("no Alt+Enter try: no PetWait")
    sup, win, built, said, tended, passes = _sized_agent(monkeypatch, world, feed,
                                                         {"left": 2454, "top": 107, "width": 1366, "height": 768})
    world.at(1030.0, win.full)
    world.at(1100.0, win.back)
    world.at(1200.0, lambda: setattr(win, "area", {"left": 0, "top": 0, "width": 1920, "height": 1080}))
    _run(sup, world, 1280.0)
    assert ("agent: her idle hunter to be built again: the game's client is full screen (3840x2160) now, not her eyes' "
            "1366x768") in said
    assert ("agent: her idle hunter to be built again: the game's client is 1920x1080 now, not her eyes' 1366x768"
            ) in said
    assert built == [(1000.0, (1366, 768)), (1100.0, (1366, 768))], built  # (in the tick the client is back: not
    # BUILD_AGAIN_S after its failure at 1030.25, 1120.25, where no window fix here opened an episode)
    assert any(line.startswith("agent: her idle hunter not built on map 10002073 (RuntimeError: not calibrated at "
                               "3840x2160 yet") for line in said)
    assert (f"agent: her idle hunter not built on map 10002073 (RuntimeError: {WRONG_1920}); tried again in 30 s"
            in said)
    assert tended == [1000.0, 1100.0, 1160.0], tended  # (none while she isn't built: 1030 to 1100, and from 1200)
    assert not [t for t in passes if 1030.25 <= t < 1100.0 or t >= 1200.25], passes  # (blind with none built)
    assert not [line for line in said if line.startswith("pet: waiting")] and world.sent == [], said
    assert _seq(states) == ["waiting", "idle", "waiting", "idle", "waiting"]


CALIBRATED = ((1366, 768),)  # (the one size her eyes have a calibration for live: the game's native, CLIENT_SIZES)
# (WindowFeature.kept_size's and `resolution`'s words for a client windowed at 1920x1080: the wrong resolution)
WRONG_1920 = care.window.wrong_resolution((1920, 1080))


def _refused(size: tuple[int, int], full: bool) -> str | None:
    """Why her idle hunter's eyes aren't made for a client of `size` (`full`: full screen), as gamelab.__main__._eyes
    refuses any other size than CALIBRATED's: at the wrong resolution (window_size.wrong_resolution: windowed at
    1920x1080, or at a size a try's way back left it windowed at, its FIXER's `resolution`), in its words; windowed at
    another size, in _eyes's own; full screen, in calibration.load's words, a stand-in (_eyes refuses full screen in
    its own words, before any calibration is loaded: these tests read that her build failed there, not those words);
    None: made."""
    if size in CALIBRATED:
        return None
    shown = f"{size[0]}x{size[1]}"
    if not full:
        return window_size.wrong_resolution(size, False) or (
            f"the game's client is {shown}: her eyes read it windowed at its native 1366x768 alone")
    return f"not calibrated at {shown} yet: run `python -m gamelab calibrate` with the game at {shown}"


def _sized_agent(monkeypatch, world: World, feed: Feed, area: dict) -> tuple:
    """The agent with its care features looking at the client (`calibrated`: CALIBRATED), on test_pet's fake window
    (its client `area`): her idle hunter's eyes made for the client's size as it's built, refused at any other size, as
    gamelab.__main__._eyes refuses them (`_refused`); each build's size kept. (the agent, the window, the builds, its
    lines, her pet's tends, the guard's passes)."""
    from test_pet import _Window
    win = _Window(area).install(monkeypatch)
    said, built, tended, passes = [], [], [], []

    def build(map_id):
        size = (win.area["width"], win.area["height"])
        if (why := _refused(size, win.area["width"] == 3840)) is not None:
            raise RuntimeError(why)
        h = _hunter(world, said, feed)
        h.senses.eyes.geo.client = size
        built.append((round(world.t, 2), size))
        return h
    sup = Supervisor(world.ports(), log=said.append, build=build, map_id=MAP)
    sup.tap, sup.guard, sup.pet, sup.window = care.install(sup, TITLE, calibrated=lambda size: size in CALIBRATED)
    sup.pet.care.tend = lambda **kw: tended.append(round(world.t, 2))
    real = sup.guard.pass_.tick
    sup.guard.pass_.tick = lambda: passes.append(world.t) or real()
    return sup, win, built, said, tended, passes


def test_the_idle_pet_at_full_screen_waits_instead_of_ending_and_goes_on_when_its_right(monkeypatch, desk, states):
    """23:21 on 2026-10-25: `pet --every 1` (the babysitter's) ended at once, "not calibrated at 3840x2160 yet", and was
    started again every 5 s. The agent started with the client full screen goes on: her idle hunter isn't built while
    no calibration is for the client's size (tried again every BUILD_AGAIN_S, said), nothing sent, no tend; built once
    the client is the size again, her pet tended; full screen again later, her idle hunter dropped as the client leaves
    her eyes' size (WindowFeature.misfit: the owner's answer of 2026-12-01 and its call (i), where its PetWait had
    waited), so no food and no guard's pass till it's right and she's built again, as often as it goes, at once as it's
    right after a drop (WindowFeature.fit_again: the review of 87ef7301). (With no idle hunter there's no PetWait, so
    no Alt+Enter try for her pet: the agent's care's docstring.)"""
    world = desk.world = World()
    feed = Feed(world)
    feed.problem = lambda: None
    feed.full_frame = lambda after, timeout=1.0, any_size=False: pytest.fail("no Alt+Enter try: no food due")
    sup, win, built, said, tended, passes = _sized_agent(monkeypatch, world, feed,
                                                         {"left": 0, "top": 0, "width": 3840, "height": 2160})
    world.at(1070.0, win.back)  # (the user set it back)
    world.at(1120.0, win.full)  # (full screen again, her hunter built: dropped)
    world.at(1200.0, win.back)
    world.at(1230.0, win.full)
    world.at(1300.0, win.back)
    _run(sup, world, 1310.0)
    failed = [line for line in said if line.startswith("agent: her idle hunter not built on map 10002073 "
                                                       "(RuntimeError: not calibrated at 3840x2160 yet")]
    # (1000, 1030 and 1060; BUILD_AGAIN_S on, 1090: no drop before it, so not at once at 1070; dropped at 1120, failing
    # then and at 1150 and 1180; built at 1200, at once; dropped at 1230, failing then and at 1260 and 1290; built at
    # 1300, at once)
    assert len(failed) == 9 and built == [(1090.0, (1366, 768)), (1200.0, (1366, 768)), (1300.0, (1366, 768))], (
        failed, built)
    assert said.count("agent: her idle hunter to be built again: the game's client is full screen (3840x2160) now, "
                      "not her eyes' 1366x768") == 2
    assert tended == [1090.0, 1200.0, 1300.0]  # (never a food while full screen)
    assert not [line for line in said if line.startswith("pet: waiting")]
    assert not [t for t in passes if t < 1070.0 or 1120.0 <= t < 1200.0 or 1230.0 <= t < 1300.0]
    assert [t for t in passes if 1210.0 <= t < 1230.0] and world.sent == [] and world.pages == []
    assert _seq(states) == ["waiting", "idle", "waiting", "idle", "waiting", "idle"]


def test_the_idle_pet_waits_while_the_game_draws_its_picture_off_its_client(monkeypatch, desk, states):
    """2026-10-25 23:40 (and again 2026-10-26 00:29): the client 1366x768, the game drawing its picture 18 px left and
    85 up. The perception service's newest state says so ("drawn"): her pet's tick waits as at full screen (client_fit:
    said once, no tend, the guard's passes held too), and follows on once it's drawn right. Its one bounded try finds
    the game in play on that picture (the HUD's buttons at the shift)."""
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from gamelab.perception import framecheck
    from test_pet import NATIVE
    drawn = np.asarray(Image.open(Path(__file__).parent / "fixtures" / "capture" / "tree_234040_drawn.png")
                       .convert("RGB"))
    problem = framecheck.drawn_problem(drawn, NATIVE, (18, 85))
    assert problem is not None and problem.kind == "drawn"
    world = desk.world = World()
    feed = Feed(world)
    now = {"problem": None}
    feed.problem = lambda: now["problem"]
    feed.full_frame = lambda after, timeout=1.0, any_size=False: drawn
    sup, win, built, said, tended, passes = _sized_agent(monkeypatch, world, feed,
                                                         {"left": 2454, "top": 107, "width": 1366, "height": 768})
    world.at(1030.0, lambda: now.update(problem=problem))
    world.at(1100.0, lambda: now.update(problem=None))
    _run(sup, world, 1170.0)
    assert sum("pet: waiting: the game draws its picture (-18, -85) px off its client area" in line
               for line in said) == 1
    assert sum(line.startswith("pet: the game looks right again") for line in said) == 1
    assert tended == [1000.0, 1100.0, 1160.0]  # (none while it lasts: 1060 waited)
    assert not [t for t in passes if 1030.0 <= t < 1100.0] and [t for t in passes if t >= 1100.0]
    assert built == [(1000.0, (1366, 768))] and world.sent == [] and world.pages == []
    seen, at = framecheck.hud_seen(drawn)  # (what its try looks for: the game in play)
    assert seen >= framecheck.HUD_SEEN and at == (-18, -85)


def test_the_wrong_resolution_is_paged_once_a_size_and_nothing_that_needs_her_eyes_runs_at_it(monkeypatch, desk,
                                                                                                states):
    """The owner's answer of 2026-12-01: "the 1920x1080 window size should never happen, should throw a warning
    complaining about the wrong resolution, since the game's native resolution is 1366x768". Calibrated till then, the
    client windowed at 1920x1080 had her idle hunter built, the agent idle there, her pet tended and her parks made, the
    pass dialog never looked at. Now, as the agent starts with it so: the wrong resolution. Her idle build refused in
    its words (as gamelab.__main__._eyes refuses it), the agent WAITING on that, `ctl status` saying it; the window fix
    says it once in lab/agent.log and pages it (alert "resolution", not critical: the PC's beeps and toast and the
    phone), with no Alt+Enter, no viewer made and nothing sent (nothing of the agent's own sets it right: it's set in
    the game's options), no park, hunt, tend or look; a hunt asked meanwhile is told it, its why the same. Set to
    1366x768 at the game (1100): built in that very tick (WindowFeature.fit_again), her pet tended, the episode over.
    Wrong again (1200: her idle hunter dropped as the client leaves her eyes' size): paged again; another resolution in
    that wait (1260, 1600x900: windowed at another size, so the window fix's Alt+Enter twice first, by its gate, as for
    a window resized by something else, its way back windowed at 1600x900 again, the game's own: the review of
    87ef7301): the wrong resolution too, paged once more, no try more."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1920, 1080))
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    tended = []
    sup.pet.care.tend = lambda **kw: tended.append(round(world.t, 2))
    seen = []
    world.at(1050.0, lambda: seen.append((sup.snapshot(), sup.window.status(), sup.build_help)))
    world.at(1100.0, lambda: setattr(game, "area", dict(BACK)))  # (set to 1366x768 in the game's options)
    world.at(1200.0, lambda: setattr(game, "area", {"left": 100, "top": 50, "width": 1920, "height": 1080}))
    odd = {"left": 100, "top": 50, "width": 1600, "height": 900}
    world.at(1260.0, lambda: (setattr(game, "area", dict(odd)), setattr(game, "then", [dict(MONITOR), dict(odd)])))
    t = _run(sup, world, 1300.0, [(1010.0, Hunt(HuntPolicy(0, 10.0)))])
    assert WRONG_1920 == ("the game's resolution is 1920x1080, not its native 1366x768: set it to 1366x768 in the "
                          "game's options")
    wrong_1600 = WRONG_1920.replace("1920x1080", "1600x900")
    failed = f"her idle hunter not built on map {MAP} (RuntimeError: {WRONG_1920})"
    snap, status, helps = seen[0]
    assert snap.state is State.WAITING and snap.why == failed, snap
    assert ctl._state_line(snap.as_dict()) == f"it's waiting: {failed} (map {MAP})"  # (`ctl status`)
    assert status == {"unfit": WRONG_1920, "why_not": WRONG_1920, "tries": 0, "gave_up": None}, status
    assert helps == care.RESOLUTION_HELP.format(words=WRONG_1920)
    assert t[0].reply.said == f"the hunt starts once the game is back ({failed}): {helps}", t[0].reply
    said = f"window: {WRONG_1920}: her idle hunter isn't built at it, and no Alt+Enter of the agent's own sets it right"
    assert sup.said.count(said) == 2 and sup.said.count(said.replace("1920x1080", "1600x900")) == 1, _windows(sup)
    pages = [(round(p[0]), p[1:]) for p in world.pages]

    def paged(words):
        return care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=words), False, "resolution"
    tried = [round(p["t"], 2) for p in game.plans]  # (1600x900's one try: 1265, its way back FULL_HOLD_S on)
    assert pages[:2] == [(1000, paged(WRONG_1920)), (1200, paged(WRONG_1920))], pages
    assert pages[2:] == [(round(pages[2][0]), paged(wrong_1600))] and tried[1] < pages[2][0] < 1300.0, pages
    assert care.RESOLUTION_PAGE.format(words="x") == ("x. Till then nothing that needs her eyes runs: no guard's pass "
                                                     "or park, no hunt, no pet food, no look at the Lie Detector's "
                                                     "pass dialog")
    assert "window: the client is fit again: her idle hunter is built at once" in sup.said
    assert ("agent: her idle hunter to be built again: the game's client is 1920x1080 now, not her eyes' 1366x768"
            in sup.said)
    assert len(tried) == 2 and 1260.0 < tried[0] < tried[1] < 1290.0, _windows(sup)  # (none at 1920x1080)
    assert game.area == odd and window_size.FIXER.resolution == (1600, 900), _windows(sup)
    assert [v[0] for v in sup.views] == ["made", "closed"] and sup.fronted == [] and world.fronted == [], sup.views
    assert went == [] and world.sent == [] and tended == [1100.25, 1160.25], tended  # (built as set right: `fit_again`)
    assert states[1] == (1100.0, "idle"), states
    assert _seq(states) == ["waiting", "idle", "waiting"]


def test_the_wrong_resolution_back_after_full_screen_isnt_paged_again_till_its_set_right(monkeypatch, desk, states):
    """The review of f4c8b0b8: its page once a size (WindowFeature._wrong_paged) had no test (paging it every time
    passed them all). The client windowed at 1920x1080 at the agent's start, the wrong resolution: said and paged
    (1000). Set full screen at the game (1030: the person's Alt+Enter), the window fix sets it right by its own gate
    once nobody plays her, its one Alt+Enter landing windowed at 1920x1080 again (the game's resolution kept): said
    again, the size having changed, but not paged again (nothing set it right in between, one episode). Set to
    1366x768 at the game (1150), her idle hunter built; wrong again (1200): paged again."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1920, 1080))
    windowed = dict(game.area)
    _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)

    def full():  # (Alt+Enter at the game, the person's: full screen, its way back to the size it was)
        game.area, game.then = dict(MONITOR), [dict(windowed)]
        desk.input_at = world.time()
    world.at(1030.0, full)

    def set_right():  # (in the game's options)
        game.area = dict(BACK)
        desk.input_at = world.time()
    world.at(1150.0, set_right)
    world.at(1200.0, lambda: setattr(game, "area", dict(windowed)))
    _run(sup, world, 1260.0)
    assert [round(p["t"], 2) for p in game.plans] == [1100.0] and game.area == windowed, _windows(sup)  # (the fix's)
    said = f"window: {WRONG_1920}: her idle hunter isn't built at it, and no Alt+Enter of the agent's own sets it right"
    assert sup.said.count(said) == 3, _windows(sup)  # (1000, after the fix's Alt+Enter, 1200)
    assert any(line.startswith("window: the client is full screen (3840x2160): her idle hunter can't be built at this "
                               "size") for line in sup.said), _windows(sup)
    page = (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=WRONG_1920), False, "resolution")
    assert [(round(p[0]), p[1:]) for p in world.pages] == [(1000, page), (1200, page)], world.pages


def test_with_no_map_the_wrong_resolution_is_said_paged_and_in_its_status_all_the_same(monkeypatch, desk, states):
    """The review of f4c8b0b8: with no map between hunts (no idle hunter wanted: owner questions 62-63) the window fix
    never looked at the client, so the wrong resolution was neither said nor paged, `ctl status` saying "no map" alone,
    a `ctl hunt --map M` the first to meet it. Now it's said and paged as where her idle build fails at it (what it
    holds up: any hunt's start), and IDLE's why (NO_MAP) carries its words. Set to 1366x768 at the game (1100): the
    episode over, said, IDLE's why NO_MAP alone; wrong again (1200): paged again. Nothing sent, no viewer made."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1920, 1080))
    sup = _fit_agent(monkeypatch, world, game)
    sup.map_id = None  # (none given, and lab/settings.toml names none: resolved at the loop's start)
    snaps = []
    world.at(1050.0, lambda: snaps.append(sup.submit(Status()).reply))
    world.at(1100.0, lambda: setattr(game, "area", dict(BACK)))  # (set in the game's options)
    world.at(1150.0, lambda: snaps.append(sup.submit(Status()).reply))
    world.at(1200.0, lambda: setattr(game, "area", {"left": 100, "top": 50, "width": 1920, "height": 1080}))
    _run(sup, world, 1250.0)
    assert sup.map_id is None and _seq(states) == ["waiting", "idle"], states
    assert snaps[0].status["why"] == f"{NO_MAP}; {WRONG_1920}" and snaps[1].status["why"] == NO_MAP, snaps
    assert ctl._state_line(snaps[0].status) == f"it's idle: {NO_MAP}; {WRONG_1920}"  # (`ctl status`)
    said = f"window: {WRONG_1920}: no hunt starts at it, and no Alt+Enter of the agent's own sets it right"
    assert sup.said.count(said) == 2 and sup.said.count("window: the client is fit again") == 1, _windows(sup)
    page = (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=WRONG_1920), False, "resolution")
    assert [(round(p[0]), p[1:]) for p in world.pages if p[4] == "resolution"] == [(1000, page), (1200, page)]
    assert game.plans == [] and sup.views == [] and world.sent == []


def test_a_hunt_meeting_the_wrong_resolution_says_and_pages_it_and_sends_no_alt_enter(monkeypatch, desk, states):
    """The review of f4c8b0b8: a hunt whose client went windowed at another size than 1366x768 (its resolution set so
    in the game's options) stood still as at any other size, "waiting for the game (the game's client is another
    size)", its own window fix's Alt+Enter tries made, and nothing said or paged till the hunt ended. Now its looks find
    the wrong resolution (Supervisor._hunt_wrong): HUNTING's why in its words, said and paged once a size as between
    hunts (WindowFeature.hunting), and her hunt's own fix held, no Alt+Enter (nothing of the agent's own sets it
    right; the fix itself makes none there either, its words said once in her hunt's log: control.window_size.SizeFix,
    the review of 87ef7301). A hunt from 1001 (2 min), the client windowed at 1920x1080 at 1030: said, paged; set to
    1366x768 at 1060,
    her looks passing again (the game minimized a moment at 1075: its size not known, the words of before not kept);
    wrong again at 1090: said and paged again; the hunt's time up (1121) with it still so: her idle hunter (the hunt's)
    dropped, her build failing there, said, but not paged a third time."""
    from gamelab.behavior import grind
    from gamelab.behavior.safety import StopAsked
    from gamelab.control.window_size import SizeFix
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    wrong = {"left": 100, "top": 50, "width": 1920, "height": 1080}
    _trips(monkeypatch, world)
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: None)
    said = []

    def session_for(policy):
        def stack(policy):  # (her hunter with its own window fix, as agent.build.hunter_for gives a hunt's)
            h = _hunter(world, said, Feed(world))
            h.senses.window_fix = SizeFix(TITLE, log=said.append, spot=lambda: None)
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        return HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                           again=lambda policy, before: stack(policy))
    sup = _heard(world, _fit_agent(monkeypatch, world, game, session_for=session_for), desk, game)  # (Windows telling
    # the foreground's changes: the agent's gate would let her fix's Alt+Enter through)

    class Runner:  # (Grind, as agent.session.Segment makes it: her looks every 0.5 s; one with nothing to act on for
        # the client's size handed to Senses.waits, then to her window fix, as Senses.look does)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            h, end = self.tour.h, world.t + 60.0 * minutes
            while world.t < end - 1e-9:
                if h.stop_asked():
                    raise StopAsked(later=False)
                area = game.client_rect(1)
                if (area["width"], area["height"]) != (1366, 768):
                    problem = Problem("size", f"the client is {area['width']}x{area['height']}, not 1366x768")
                    for wait in list(h.senses.waits):
                        wait(problem)
                    h.senses.window_fix(problem)
                else:
                    for passed in list(h.senses.listeners):
                        passed(SimpleNamespace(t=world.t))
                    world.send("hunt")
                world.sleep(0.5)
            return "report"
    monkeypatch.setattr(grind, "Grind", Runner)
    world.at(1030.0, lambda: setattr(game, "area", dict(wrong)))
    world.at(1060.0, lambda: setattr(game, "area", dict(BACK)))
    world.at(1090.0, lambda: setattr(game, "area", dict(wrong)))
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    whys, kept = [], []
    world.at(1045.0, lambda: whys.append(sup.snapshot().why))
    world.at(1075.0, lambda: whys.append(sup.snapshot().why))

    def minimized_read():  # (the game minimized for a moment, its size asked: the words of before not kept)
        world.minimized = True
        kept.append(sup._wrong_resolution())
        world.minimized = False
    world.at(1075.0, minimized_read)
    _run(sup, world, 1160.0, [(1001.0, Hunt(HuntPolicy(0, 2.0)))])
    assert whys == [f"waiting for the game ({WRONG_1920})", None], whys  # (`ctl status`; none once her looks pass)
    assert kept == [None], kept  # (set right since, her looks passing: not known while it's minimized)
    stands = f"window: {WRONG_1920}: her hunt stands still, and no Alt+Enter of the agent's own sets it right"
    unbuilt = stands.replace("her hunt stands still", "her idle hunter isn't built at it")
    assert sup.said.count(stands) == 2 and sup.said.count(unbuilt) == 1, _windows(sup)
    page = (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=WRONG_1920), False, "resolution")
    assert [(round(p[0]), p[1:]) for p in world.pages] == [(1030, page), (1090, page)], world.pages
    assert game.plans == [] and [line for line in said if "Alt+Enter" in line] == [  # (her fix held, and its own
        f"  no Alt+Enter: {WRONG_1920}"], game.plans                              # words once, no try)
    assert states[2] == (1001.0, "hunting") and _seq(states)[-1] == "waiting", states


def _hunt_at(monkeypatch, desk, world: World, game: Game, said: list, behind: bool = False) -> Supervisor:
    """The agent with its care features (`_fit_agent`, Windows telling the foreground's changes) whose hunts' hunters
    have their own window fix (a SizeFix, as agent.build.hunter_for gives a hunt's), its lines in `said`, and her hunt
    a Grind as agent.session.Segment makes it: her looks every 0.5 s, one with nothing to act on for a minimized game
    (the World's `minimized`: perception.framecheck.window_problem says it before the client's size), with `behind`
    for the game behind (the World's `front` False: kind "window", before the client's size too, as a frame checked
    as it went behind says it, its client set to another size before the service's next check, NOT_VISIBLE_S on;
    window_problem asks the size first) or for the client's size handed to Senses.waits, then to her window fix, as
    Senses.look does (her hunt standing still: a stop
    asked waits there, behavior.hunter.Hunter._stop_waiting, but for what Senses.waits raises), one that passes to
    Senses.listeners, then her stop asked taken (Hunter._stop_now: StopAsked, her park after it)."""
    from gamelab.behavior import grind
    from gamelab.behavior.safety import StopAsked
    from gamelab.control.window_size import SizeFix
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: None)

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, said, Feed(world))
            h.senses.window_fix = SizeFix(TITLE, log=said.append, spot=lambda: None)
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        return HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                           again=lambda policy, before: stack(policy))
    sup = _heard(world, _fit_agent(monkeypatch, world, game, session_for=session_for), desk, game)

    class Runner:
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            h, end = self.tour.h, world.t + 60.0 * minutes
            while world.t < end - 1e-9:
                area = game.client_rect(1)
                problem = None
                if world.minimized:
                    problem = Problem("minimized", "the game is minimized: waiting for it to be restored")
                elif behind and not world.front:
                    problem = Problem("window", "the game isn't in front")
                elif (area["width"], area["height"]) != (1366, 768):
                    problem = Problem("size", f"the client is {area['width']}x{area['height']}, not 1366x768")
                if problem is not None:
                    for wait in list(h.senses.waits):
                        wait(problem)
                    h.senses.window_fix(problem)
                else:
                    for passed in list(h.senses.listeners):
                        passed(SimpleNamespace(t=world.t))
                    if h.stop_asked():
                        raise StopAsked(later=False)
                    world.send("hunt")
                world.sleep(0.5)
            return "report"
    monkeypatch.setattr(grind, "Grind", Runner)
    return sup


@pytest.mark.parametrize("who", ["ctl stop --quit", "run --restart", "ctl stop --quit, the game minimized",
                                 "ctl stop --quit, the game behind"])
def test_a_quit_or_restart_in_a_hunt_at_the_wrong_resolution_is_answered_at_its_next_look_in_its_words(
        monkeypatch, desk, states, who):
    """The review of 87ef7301: a hunt from 1001 standing still at the wrong resolution (the client windowed at
    1920x1080 from 1030: Supervisor._hunt_wrong, her looks every 0.5 s, nothing of the agent's own setting it right),
    a `ctl stop --quit` at 1045 waited QUIT_WAIT_S for a look that can't pass there, answered at 1075, though its words
    at once (agent.ctl.QUIT_ASKED) and its help say it ends at once, not parked, there (the owner's answer of
    2026-12-01, as between hunts: Supervisor._quit_wrong). Now her hunt's stop ends at its next look (`_quit_hunt`),
    answered then, not parked, the wrong resolution's words what it waited on, the park kept for the next start, paged
    as a quit not parked is, nothing sent. A `run --restart` there was answered at once, but without those words, which
    its own between hunts have (`_restart_ends`) and its words at once promise (agent.ctl.RESTART_ASKED): now they
    follow its reply (`_said_hunt_restart`), the park passed to the new agent, nobody paged. "ctl stop --quit, the game
    minimized": the person minimizes the game at 1040 (her looks have it minimized from then: perception.framecheck
    says a minimized game before its size) and types the quit in a console: the review of a5cf61a7 found the game
    restored and brought over the console at once for it (her hunt's stop brought it forward for a minimized look, the
    wrong resolution looked for at a look of the size alone), "she parks" said, then answered not parked at the next
    look. The wrong resolution known (that window's last read before the minimize, as between hunts) ends it at its
    first look now, in its words, nothing restored. "ctl stop --quit, the game behind": so for a look of the game
    behind, the person at a console from 1040 (kind "window", `_hunt_at`'s `behind`), the wrong resolution read off
    its window: nothing brought over the console for it (the review of ac3c5f24 found that look untested)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    _trips(monkeypatch, world)
    said = []
    sup = _hunt_at(monkeypatch, desk, world, game, said, behind=who.endswith("behind"))
    world.at(1030.0, lambda: setattr(game, "area", {"left": 100, "top": 50, "width": 1920, "height": 1080}))
    if who.endswith(("minimized", "behind")):
        minimized = who.endswith("minimized")
        if minimized:
            monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)

        def away():  # (the person minimizes the game, or clicks a console, and types there)
            world.minimized, world.front, game.front = minimized, False, False
            desk.front, desk.input_at = CONSOLE, world.time()
            sup.foreground(False)
        world.at(1040.0, away)
        world.at(1044.5, lambda: setattr(desk, "input_at", world.time()))  # (the quit typed: Enter)
    restart = who == "run --restart"
    cmd = (Stop(quit=True, restart=True, by="run --restart", next_map=MAP, next_guard="on") if restart else
           Stop(quit=True))
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1160.0, [(1001.0, Hunt(HuntPolicy(0, 2.0))), (1045.0, cmd)])
    assert len(answered) == 1 and 1045.0 <= answered[0][0] <= 1046.0, answered  # (at her next look: not 1075)
    assert world.fronted == [], world.fronted  # (nothing restored or brought forward for it)
    reply = t[1].reply
    assert not reply.ok and WRONG_1920 in reply.said, reply
    kept = marker.read()["wanted"]
    assert kept is not None and world.sent == [h for h in world.sent if h[1] == "hunt"] and game.plans == []
    if restart:
        assert reply.said.startswith(f"not parked: her hunt stopped: `run --restart` ends the agent at once, with no "
                                     f"park of its own; {WRONG_1920}; "), reply
        assert [p for p in world.pages if p[4] not in ("resolution",)] == [], world.pages  # (the new agent takes her)
        return
    assert reply.said.startswith(f"not parked: no retreat ({WRONG_1920}); "), reply
    assert [p[1] for p in world.pages if p[4] == "guard"] == [QUIT_TITLE], world.pages


class _LookFeed(Feed):
    """Her hunt's perception client as Senses.look reads it: no state to act on while the game is minimized or its
    client isn't 1366x768 (perception.framecheck.window_problem's order: minimized before the size), and the real
    ServiceClient.bring_forward (a minimized game restored with `restores`, which the agent's segment sets:
    Supervisor._segment), through window.bring_to_front."""
    bring_forward = ServiceClient.bring_forward

    def __init__(self, world: World, game: Game):
        super().__init__(world)
        self.game, self.hello, self.restores, self.title = game, SimpleNamespace(acts=True), False, TITLE
        self._fronted, self._while_open = -1e18, None

    def look(self, senses, mobs, wide, loot, mesos_only, at):
        return None

    def problem(self):
        if self.world.minimized:
            return Problem("minimized", "the game is minimized: waiting for it to be restored")
        area = self.game.client_rect(1)
        return Problem("size", f"the game's client is {area['width']}x{area['height']}, not 1366x768: waiting for it "
                               "to be set back (it isn't resized here)")


def _real_senses(feed: _LookFeed, said: list, h):
    """A real Senses (its look, `_failed`, `_mend`, `_fixing`: what a look with nothing to act on runs, as test_retreat
    makes one), made without a map: `feed` its feed, her hunt's own window fix (a SizeFix, as agent.build.hunter_for
    gives a hunt's), standing still as her hunt loop does (`regains`), her hands off as behavior.hunter.Hunter has
    them."""
    from gamelab.control.window_size import SizeFix
    from gamelab.localization.senses import Senses
    s = object.__new__(Senses)
    s._feed = feed
    s.waits, s.listeners, s.checks, s.glance_checks, s.touch_listeners = [], [], [], [], []
    s.window_fix = SizeFix(TITLE, log=said.append, spot=lambda: None)
    s.settled = s._set_right = s._looked = s._usable = -1e18
    s.regains, s._hp, s.log = True, 1.0, said.append
    s.failed, s._failing = {"looks": 0, "lost": 0}, None
    s.keyed = s.shows = (lambda: -1e18)
    s.shape = SimpleNamespace(shows_wait_s=0.45)
    s.counts = {"looks": 0, "glances": 0, "glances without a state": 0}
    s.eyes = SimpleNamespace(geo=SimpleNamespace(client=(1366, 768)))
    s.hands_off = lambda: (getattr(h, "retreating", False) or (getattr(h, "stoppable", False) and h.stop_asked())
                           or client.stopped() is not None)
    return s


@pytest.mark.parametrize("size", ["the wrong resolution", "1366x768"])
def test_her_hunts_looks_dont_restore_a_game_minimized_at_the_wrong_resolution(monkeypatch, desk, states, size):
    """The audit of run K: a hunt standing still at the wrong resolution (the client windowed at 1920x1080 from 1030:
    said and paged, Supervisor._hunt_wrong), the person then minimizing the game (1040) and leaving the PC (no input
    after 1041). Her looks have it minimized from then (perception.framecheck says a minimized game before its size),
    and the wrong resolution was looked for at a look of the size alone, so the real Senses.look went on to its feed's
    bring_forward (localization.service.ServiceClient: a minimized game restored, `restores` set by the segment), whose
    gate (window.front_refused, then Supervisor.front_refused) asked the quiet rule alone: the game restored over the
    person's window 10 s after their last input (1051), for nothing (nothing of the agent's own sets the resolution
    right, and her hunt can't go on there), and again each time they minimized it, the takeover's bound never reached
    with 25 s or more between. Now a look of the game minimized where its window was last read at the wrong resolution
    stands still in its words (`_hunt_waits`, HUNTING's why), and the gate holds her looks' bring-back there
    (HUNT_WRONG_HELD): nothing restored, nothing more paged. "1366x768": the same minimize at the game's own size is
    restored at 1051, the owner's rule of 2026-11-19, and the hunt goes on."""
    from gamelab import window as win
    from gamelab.agent.supervisor import HUNT_WRONG_HELD
    from gamelab.behavior import grind
    from gamelab.behavior.safety import StopAsked
    from gamelab.localization import senses as senses_module
    from gamelab.localization import service as service_module
    from gamelab.localization.senses import LookLost
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    _trips(monkeypatch, world)
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: None)
    clock = _WorldClock(world)
    monkeypatch.setattr(senses_module, "time", clock)
    monkeypatch.setattr(service_module, "time", clock)
    said, sessions = [], []

    def session_for(policy):
        def stack(policy):
            feed = _LookFeed(world, game)
            h = _hunter(world, said, feed)
            h.senses = _real_senses(feed, said, h)
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(HuntSession(policy, stack, clock=world, log=said.append, freeze=False,
                                    again=lambda policy, before: stack(policy)))
        return sessions[-1]
    sup = _heard(world, _fit_agent(monkeypatch, world, game, session_for=session_for), desk, game)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    restored, refused = [], []

    def bring_to_front(title, wait=0.0):  # (window.bring_to_front: its gate first, the real one; its switch faked)
        if (why := win.front_refused()) is not None:
            refused.append(why)
            return False
        restored.append(round(world.t, 2))
        world.minimized, world.front, game.front, desk.front = False, True, True, TITLE
        for tell in world.told:
            tell(True)
        return True
    monkeypatch.setattr(win, "bring_to_front", bring_to_front)

    class Runner:  # (Grind, as agent.session.Segment makes it: a look every 0.5 s, one with nothing to act on taken by
        # the real Senses.look, her hunt standing still while it raises LookLost, as Hunt.run and Senses.regain have it)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol if patrol is not None else SimpleNamespace(belief=object())

        def run(self, minutes):
            h, end = self.tour.h, world.t + 60.0 * minutes
            while world.t < end - 1e-9:
                area = game.client_rect(1)
                if not world.minimized and (area["width"], area["height"]) == (1366, 768):
                    for passed in list(h.senses.listeners):
                        passed(SimpleNamespace(t=world.t))
                    if h.stop_asked():
                        raise StopAsked(later=False)
                    world.send("hunt")
                    world.sleep(0.5)
                    continue
                try:
                    h.senses.look(mobs=False)
                except LookLost:
                    world.sleep(0.5)
            return "report"
    monkeypatch.setattr(grind, "Grind", Runner)
    wrong = size == "the wrong resolution"
    if wrong:
        world.at(1030.0, lambda: setattr(game, "area", {"left": 100, "top": 50, "width": 1920, "height": 1080}))

    def away():  # (the person minimizes the game, then leaves the PC)
        world.minimized, world.front, game.front = True, False, False
        desk.front, desk.input_at = CONSOLE, world.time()
        sup.foreground(False)
    world.at(1040.0, away)
    world.at(1041.0, lambda: setattr(desk, "input_at", world.time()))
    whys = []
    world.at(1060.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1160.0, [(1001.0, Hunt(HuntPolicy(0, 2.0)))])
    assert sessions[0].over is Over.TIME_UP and sup.front.taken is None, (sessions[0].over, sup.front.taken)
    assert len(sup.front.lost) == 1, sup.front.lost  # (the one minimize)
    if not wrong:
        assert restored == [1051.0] and world.pages == [], (restored, world.pages)
        assert [s for s in world.sent if s[1] == "hunt" and s[0] > 1051.0], world.sent  # (the hunt went on)
        return
    assert restored == [], restored  # (nothing restored over the person's window)
    assert refused and set(refused) == {f"{WRONG_1920}: {HUNT_WRONG_HELD}"}, set(refused)
    assert whys == [f"waiting for the game ({WRONG_1920})"], whys
    page = (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=WRONG_1920), False, "resolution")
    assert [(round(p[0]), p[1:]) for p in world.pages if p[4] == "resolution"] == [(1030, page)], world.pages  # (once)
    assert not [s for s in world.sent if s[1] == "hunt" and s[0] > 1030.0] and game.plans == [], world.sent


def test_her_idle_hunter_dropped_for_a_moment_of_full_screen_is_built_again_as_soon_as_its_back(monkeypatch, desk,
                                                                                                  states):
    """The review of 87ef7301: her idle hunter is dropped the moment the client leaves 1366x768
    (WindowFeature.misfit), and only an episode of the window fix's had her built again at once once it was right
    (`fit_again`, `_fit`: Supervisor.build_soon), which its tick opens every WAIT_POLL_S alone; a moment of full screen
    shorter than that (1031 to 1033 here, the window fix's ticks at 1030 and 1035) left her unbuilt till her failed
    build was tried again BUILD_AGAIN_S on (1061), the guard blind, her pet untended, `ctl status` saying why with
    words stale since 1033. Now a drop for the client's size has her built again as soon as the client is back
    (WindowFeature._dropped), in that very tick, once: nothing sent, no Alt+Enter, no episode."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    sup = _fit_agent(monkeypatch, world, game)
    built, made = [], sup.build

    def build(map_id):
        hunter = made(map_id)
        built.append(round(world.t, 2))
        return hunter
    sup.build = build
    world.at(1031.0, lambda: setattr(game, "area", dict(MONITOR)))
    world.at(1033.0, lambda: setattr(game, "area", dict(BACK)))
    _run(sup, world, 1070.0)
    assert ("agent: her idle hunter to be built again: the game's client is full screen (3840x2160) now, not her eyes' "
            "1366x768") in sup.said, _windows(sup)
    assert any(line.startswith(f"agent: her idle hunter not built on map {MAP} (RuntimeError: not calibrated at "
                               "3840x2160 yet") for line in sup.said), _windows(sup)
    assert built == [1000.0, 1033.0], (built, _windows(sup))  # (not 1061: BUILD_AGAIN_S after its failure)
    assert ("agent: her idle hunter tried again at once: the game's client is a size her eyes are calibrated for "
            "again") in sup.said, _windows(sup)
    assert _seq(states) == ["waiting", "idle", "waiting", "idle"] and states[-1][0] == 1033.0, states
    assert game.plans == [] and sup.views == [] and world.sent == [] and world.pages == []
    assert not [line for line in sup.said if line.startswith("window:")], _windows(sup)  # (no episode)


def test_the_pets_wait_is_asked_right_before_each_tend(monkeypatch, desk):
    """`pet --every` asked its PetWait right before each tend; the agent's asks it every WAIT_POLL_S, and once more
    right before a tend that its last look said may go (the client may have gone full screen since, or to its login
    screen, where a key types into a field): here 4.8 s before (live, each tick's own time drifts off the 5 s grid),
    full screen since, no tend; waiting, looked at every WAIT_POLL_S alone, and right again, the tend then."""
    world = desk.world = World()
    win = SimpleNamespace(full=False)
    sup = SimpleNamespace(hunter=None, ports=world.ports(), settings=None, rebuild=lambda why: None,
                          stopping=lambda: None)
    pet = care.PetFeature(sup, TITLE, calibrated=lambda size: True)
    sup.hunter = _hunter(world, [], Feed(world))
    pet.adopt(sup.hunter)
    asked, tended = [], []
    pet.wait = lambda: asked.append(world.t) or win.full
    pet.care.tend = lambda **kw: tended.append(world.t)
    for t, full in ((0.0, False), (55.2, False), (60.0, True), (60.25, True), (63.0, True), (65.2, False)):
        world.t, win.full = t, full
        pet.tick(t)
    assert asked == [0.0, 55.2, 60.0, 65.2] and tended == [0.0, 65.2] and not pet.waiting


class _Plays(_Actions):
    """test_pet's fake actions (its fake game: her Character Info opened by the double-click, closed by Esc, her pet fed
    30 a food) as control.actions.Actions plays them: each plan asks `before_play` first, which may raise (then nothing
    is sent), then goes to the world (`world.sent`: when, its name)."""

    def __init__(self, world: World, game: _Game):
        super().__init__(game)
        self.world, self.before_play = world, None

    def _send(self, name: str) -> None:
        if self.before_play is not None:
            self.before_play()
        self.world.send(name)

    def play(self, events, name, kind=None):
        self._send(name)
        super().play(events, name)

    def feed_pet(self):
        self._send("pet_food")
        return super().feed_pet()


STOPS = (("ctl stop --now", lambda sup: sup.submit(Stop(now=True)), "a hard stop (ctl stop --now)"),
         ("lab/STOP", lambda sup: sup.submit(HardStop("lab/STOP")), "a hard stop (lab/STOP)"),
         ("the agent's end", lambda sup: sup.shutdown("ctl stop --quit"), "the agent stopping (ctl stop --quit)"))


def test_a_hard_stop_or_the_agents_end_in_her_pets_check_sends_nothing_more(monkeypatch, desk, states):
    """Her pet never read, its first tend between hunts is a check (PetCare.check: the double-click on her, the
    window's settle, a food at a time with a settle each, Esc), seconds of plans on the controller thread. A hard stop
    (`ctl stop --now`, the agent process's HardStop) or the agent's end asked in its first settle: every plan cut at
    once, and none of its later plans sent (each asks the Supervisor's `stopping` first, its gate on her actions'
    plays), the window left open; then HALTED(STOPPED), or the loop over."""
    for name, stop, why in STOPS:
        states.clear()
        world = desk.world = World()
        game = _Game(9)
        monkeypatch.setattr(pet_module, "time", SimpleNamespace(sleep=world.sleep, time=time.time,
                                                                monotonic=time.monotonic))
        paths.PET.write_text("{}", encoding="utf-8")  # (never read)
        sup = _agent(world, Feed(world))

        def build(map_id, world=world, game=game, sup=sup):
            h = _hunter(world, sup.said, Feed(world))
            h.actions, h.senses.eyes = _Plays(world, game), _Eyes()
            sup.hunters.append(h)
            return h
        sup.build = build
        sup.pet.care._ocr = game  # (its panel read by test_pet's fake OCR)
        world.at(1000.3, lambda stop=stop, sup=sup: stop(sup))
        _run(sup, world, 1010.0)
        assert world.sent == [(1000.0, "pet_info")], name
        assert world.cuts == ([] if name == "the agent's end" else [1000.3]), name  # (the end's cut is the agent's)
        assert f"pet: its care cut short, nothing more sent: {why}" in sup.said and game.open, name
        assert sup.hunters[0].actions.before_play is None, name  # (the gate on her plays only while it tends)
        if name != "the agent's end":
            assert _seq(states) == ["waiting", "idle", "halted (stopped)"], name


class _Handed(_Plays):
    """_Plays whose plans are handed over as the player's are (control.client.send: the test's inbox) once their gate
    (before_play) has passed."""

    def _send(self, name: str) -> None:
        if self.before_play is not None:
            self.before_play()
        client.send([[0, "f6", "down"], [80, "f6", "up"]], name=name)


def test_a_hard_stop_come_between_her_pets_gate_and_its_plan_has_that_plan_refused(monkeypatch, desk, states):
    """The review of C24: her pet's gate (the Supervisor's `stopping`, asked before each plan of its tend) passed, then
    the plan handed over; a hard stop from the pipe's thread in between found the inbox without it (its cut), so the
    plan went after `ctl stop --now`, uncut, and played. The plan's handing over asks the process's gate, which the hard
    stop shuts before its cut (control.client.stop_all), under one lock with its write: refused (HardStopped), nothing
    written, her care cut short there and said so (not "tried again at the next tick"); then HALTED(STOPPED). Her
    pet's first tend (a check: the double-click on her first), the hard stop asked at its plan's look at the alarm."""
    world = desk.world = World()
    game = _Game(9)
    monkeypatch.setattr(pet_module, "time", SimpleNamespace(sleep=world.sleep, time=time.time,
                                                            monotonic=time.monotonic))
    paths.PET.write_text("{}", encoding="utf-8")  # (never read)
    sup = _agent(world, Feed(world))

    def build(map_id):
        h = _hunter(world, sup.said, Feed(world))
        h.actions, h.senses.eyes = _Handed(world, game), _Eyes()
        sup.hunters.append(h)
        return h
    sup.build = build
    sup.pet.care._ocr = game
    asked = []

    def check_alarm():  # (send's, its pet's gate passed: the pipe thread's hard stop now, once)
        if not asked:
            asked.append(world.t)
            sup.submit(Stop(now=True))
    monkeypatch.setattr(client, "check_alarm", check_alarm)
    _run(sup, world, 1010.0)
    assert asked == [1000.0] and world.cuts == [1000.0]
    assert not client.INBOX.exists() or not any(client.INBOX.iterdir())  # (nothing handed over for the player)
    assert ("pet: its care cut short, nothing more sent: a hard stop (ctl stop --now): nothing is sent until "
            "`ctl resume`") in sup.said
    assert _seq(states) == ["waiting", "idle", "halted (stopped)"]


def test_a_hard_stop_or_the_agents_end_in_her_pets_alt_enter_try_sends_nothing_more(monkeypatch, desk, states):
    """Her pet due a food while the game draws its picture off its client: its PetWait's one bounded try, Alt+Enter
    twice with a hold between (control.window_size.refit, on test_window_size's fake game and clock; at another client
    size than her eyes' she's dropped instead, WindowFeature.misfit, and no PetWait comes). A hard stop or the agent's
    end
    asked as its first Alt+Enter goes: no second (asked before each, through the hold too: the PetWait's `stopped`, the
    Supervisor's `stopping`), the game left full screen, said; then HALTED(STOPPED), or the loop over."""
    from test_window_size import Clock, Game
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: None)  # (the Lie Detector looked for: none)
    for name, stop, why in STOPS:
        states.clear()
        world = desk.world = World()
        game = Game(Clock(), size=(1366, 768)).install(monkeypatch)  # (her eyes' size: the game drawn off it)
        feed = Feed(world)
        feed.problem = lambda: DRAWN
        feed.full_frame = lambda after, timeout=1.0, any_size=False: _in_play()  # (the game in play)
        sup = _agent(world, feed, calibrated=lambda size: size in CALIBRATED)
        monkeypatch.setattr(window_size, "FIXER", window_size.WindowFixer())
        paths.PET.write_text(json.dumps({"level": 30.0, "at": world.time()}), encoding="utf-8")  # (a food due)
        game.after_plan = lambda stop=stop, sup=sup: stop(sup) if len(game.plans) == 1 else None
        _run(sup, world, 1015.0)
        # (its gate shut at its first look, the agent just started: whether someone plays her not known yet; open from
        # its second, STEADY_S counted from there as the window fix's)
        tried = 1000.0 + 2 * window_size.STEADY_S
        assert [p["events"] for p in game.plans] == [[list(e) for e in window_size.ALT_ENTER]], name
        assert world.cuts == ([] if name == "the agent's end" else [tried]) and world.sent == [], name
        assert game.area["width"] == 3840 and window_size.FIXER.pet_try_at == EPOCH + tried, name  # (one try, counted)
        assert any(line.startswith("  the client is 3840x2160 (full screen), not 1366x768 (Alt+Enter 1 time")
                   and line.endswith(f": {why}") for line in sup.said), name
        if name != "the agent's end":
            assert _seq(states) == ["waiting", "idle", "halted (stopped)"], name


# --- what moved out of gamelab.__main__ ---------------------------------------------------------------------------------

def test_client_fit_is_the_pet_hosts_and_misfit_reads_her_eyes_against_the_client(monkeypatch):
    """client_fit (the pet host's, moved out of gamelab.__main__): the cases of `pet --every`'s tests (full screen, a
    size the eyes have no calibration for, drawn off its client), with `calibrated` given in place of
    gamelab.__main__._calibrated; the agent's (its _MainParts' `calibrated`, which agent.host hands care.install) is
    __main__'s, as it is when it's called, and the game's native 1366x768 is the one size it takes (window.CLIENT_SIZES:
    the owner's answer of 2026-12-01; 1920x1080 had been calibrated, its calibration file there or not). In place of
    the pet host's `resized` (her eyes made again at another calibrated size), the window fix's `misfit` (read off the
    window alone): her idle hunter's eyes against the client, full screen or windowed at another size not fitting them
    (she's dropped then: Supervisor._refit); nothing minimized, with no game window, no idle hunter or no
    `calibrated`."""
    import gamelab.__main__ as m
    from gamelab import window
    from test_pet import _Window
    calibrated = lambda size: size in CALIBRATED  # noqa: E731
    win = _Window({"left": 0, "top": 0, "width": 3840, "height": 2160}).install(monkeypatch)
    problem = care.client_fit(TITLE, None, calibrated=calibrated)
    assert (problem.kind, problem.why) == ("size", "the game is full screen (3840x2160)")
    win.back()
    assert care.client_fit(TITLE, None, calibrated=calibrated) is None
    assert care.client_fit(TITLE, None, (1366, 768), calibrated=calibrated) is None
    for size in ((1600, 900), (1920, 1080)):  # (windowed at another size: no calibration there)
        win.area = {"left": 0, "top": 0, "width": size[0], "height": size[1]}
        assert care.client_fit(TITLE, None, calibrated=calibrated).kind == "size"
        assert care.client_fit(TITLE, None, (1366, 768), calibrated=calibrated).kind == "size"
    win.back()
    drawn = Problem("drawn", "the game draws its picture (-18, -85) px off its client area")
    perception = SimpleNamespace(problem=lambda: drawn)
    assert care.client_fit(TITLE, perception, (1366, 768), calibrated=calibrated) is drawn
    perception.problem = lambda: Problem("window", "the game isn't in front")
    assert care.client_fit(TITLE, perception, (1366, 768), calibrated=calibrated) is None

    parts = m._MainParts()
    assert window.CLIENT_SIZES == ((1366, 768),) and not parts.calibrated((1920, 1080))
    monkeypatch.setattr(m, "_calibrated", lambda size: False)
    assert care.client_fit(TITLE, None, calibrated=parts.calibrated).kind == "size"
    monkeypatch.setattr(m, "_calibrated", calibrated)
    assert care.client_fit(TITLE, None, calibrated=parts.calibrated) is None

    hunter = SimpleNamespace(senses=SimpleNamespace(eyes=SimpleNamespace(geo=SimpleNamespace(client=(1366, 768)))))
    sup = SimpleNamespace(hunter=hunter)
    fit = care.WindowFeature(sup, TITLE, SimpleNamespace(stopped=lambda: None), calibrated=calibrated)
    assert fit.misfit() is None  # (1366x768: her eyes')
    win.full()
    assert fit.misfit() == "the game's client is full screen (3840x2160) now, not her eyes' 1366x768"
    win.area = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    assert fit.misfit() == "the game's client is 1920x1080 now, not her eyes' 1366x768"
    assert care.WindowFeature(sup, TITLE, SimpleNamespace(stopped=lambda: None)).misfit() is None  # (no fix)
    sup.hunter = None
    assert fit.misfit() is None
    sup.hunter = hunter

    monkeypatch.setattr(window, "minimized", lambda hwnd: True)
    assert care.client_fit(TITLE, perception, calibrated=calibrated) is None and fit.misfit() is None

    def gone(title):
        raise RuntimeError("no window titled 'MapleStory'; is the game running?")
    monkeypatch.setattr(window, "find_game", gone)
    assert care.client_fit(TITLE, perception, calibrated=calibrated) is None and fit.misfit() is None


def test_follow_keys_follows_her_keys_as_the_remembered_binding_has_them(monkeypatch):
    """follow_keys (the pet host's, moved out of gamelab.__main__): her keys as the binding last read off the game's
    window has them now, followed if they changed (said), and published for the player with why; nothing if they
    didn't, nor for a hunter that sends no keys."""
    from gamelab.control import keymap
    published, said = [], []
    config = SimpleNamespace(name="config")
    hunter = SimpleNamespace(actions=SimpleNamespace(keys="old"), config_keys=config, followed=[])
    hunter.follow = hunter.followed.append
    monkeypatch.setattr(keymap, "at_start", lambda keys: SimpleNamespace(keys="new", source="the window's"))
    monkeypatch.setattr(keymap, "changes", lambda a, b: [] if a == b else [("pet_food", "u", "y")])
    monkeypatch.setattr(keymap, "changes_text", lambda diff: "pet food u -> y")
    monkeypatch.setattr(keymap, "publish", lambda keys, why="": published.append((keys, why)) or True)
    care.follow_keys(hunter, log=said.append)
    assert hunter.followed == ["new"] and said == ["pet: her keys changed since it started (pet food u -> y): the "
                                                   "window's"]
    assert published == [("new", "her care between hunts: the remembered key bindings changed")]
    hunter.actions.keys = "new"
    care.follow_keys(hunter, log=said.append)
    care.follow_keys(SimpleNamespace(actions=None), log=said.append)
    assert len(hunter.followed) == 1 and len(said) == 1


# --- the map between hunts, the idle body --------------------------------------------------------------------------------

def test_the_map_between_hunts_is_the_settings_and_with_none_she_has_no_idle_hunter_and_the_guard_is_blind(
        monkeypatch, desk, states):
    """The map between hunts, given none: lab/settings.toml's as gamelab.settings.resolve_map finds it at the loop's
    start ([hunt] map, else the last live hunt's, else the perception service's), said. None (owner questions 62-63):
    no idle hunter, IDLE all the same with its status saying so, and the guard blind: after BLIND_S its one push; a
    hunt that names no map refused. Its words say to set [hunt] map and restart the agent (owner question 56: it's
    read at the agent's start alone; the audit of S1 found "set [hunt] map" alone, which changed nothing)."""
    world = desk.world = World()
    feed = Feed(world)
    settings.save({"hunt": {"map": 10002073}})
    sup = _agent(world, feed, map_id=None)
    _run(sup, world, 1005.0)
    assert sup.map_id == 10002073 and len(sup.hunters) == 1 and _seq(states) == ["waiting", "idle"]
    assert "agent: the map between hunts: 10002073, [hunt] map" in sup.said

    paths.SETTINGS.unlink()
    states.clear()
    world = desk.world = World()
    sup = _agent(world, feed, map_id=None)
    snaps = []
    world.at(1010.0, lambda: snaps.append(sup.submit(Status()).reply))
    t = _run(sup, world, 1000.0 + BLIND_S + 30.0, [(1020.0, Hunt(HuntPolicy(0, 1.0)))])
    assert sup.map_id is None and sup.hunters == [] and _seq(states) == ["waiting", "idle"]
    assert snaps[0].said == f"idle: {NO_MAP}" and snaps[0].status["why"] == NO_MAP
    assert t[0].reply == Reply(False, NO_MAP_TO_HUNT) and not sup.sessions
    assert "set [hunt] map and restart the agent" in NO_MAP and "set [hunt] map and restart the agent" in NO_MAP_TO_HUNT
    assert any(line.startswith("agent: no map between hunts (none: [hunt] map is 0") for line in sup.said)
    assert [(p[1], p[3], p[4]) for p in world.pages] == [("The guard can't see her", False, "guard")]
    assert "no usable state from the perception service" in world.pages[0][2]


def test_the_idle_map_is_the_setting_else_the_last_live_tours(monkeypatch, desk, states):
    """The map her idle hunter and the guard watch between hunts, given none (test_guard's test_nav_parks_map_is_the_
    perception_services_not_a_map_default: `nav --park` parked her on the perception service's map, never on a --map
    default), as the loop's start finds it (gamelab.settings.map_source): lab/settings.toml's [hunt] map; else the last
    live tour's (the newest live hunt's session record in lab/telemetry), over the perception service's; else the
    perception service's (lab/perceive.json), its start map named; never that service's own default (a `perceive`
    with no --map: 10000012), and with none no idle hunter. Her idle hunter is built on it, and it's said where it came
    from."""
    lab = paths.SETTINGS.parent

    def started() -> tuple:
        states.clear()
        world = desk.world = World()
        sup = _agent(world, Feed(world), map_id=None)
        _run(sup, world, 1005.0)
        return sup.map_id, sup.hunter_map, len(sup.hunters), [line for line in sup.said if "between hunts" in line]

    (lab / "perceive.json").write_text(json.dumps({"pid": 1, "map": 10000012, "map_named": False}), encoding="utf-8")
    assert started() == (None, None, 0, ["agent: no map between hunts (none: [hunt] map is 0, no hunt is recorded and "
                                         "no perception service names one (set [hunt] map, then restart the agent)): "
                                         "no idle hunter, so the guard is blind"])
    (lab / "perceive.json").write_text(json.dumps({"pid": 1, "map": 10002073, "map_named": True}), encoding="utf-8")
    assert started() == (10002073, 10002073, 1, ["agent: the map between hunts: 10002073, the perception service's "
                                                 "(lab/perceive.json)"])
    tele = lab / "telemetry"
    tele.mkdir(exist_ok=True)
    for name, record in (("20261105-191441-tour.jsonl", {"map": 10002002, "command": "tour", "mode": "live"}),
                         ("20261106-080000-tour.jsonl", {"map": 10002003, "command": "tour", "mode": "sim"}),
                         ("20261106-090000-pet.jsonl", {"map": 10002004, "command": "pet", "mode": "live"})):
        (tele / name).write_text(json.dumps({"t": 1.0, "topic": "session", **record}) + "\n", encoding="utf-8")
    # (the live tour's: not the newer simulated one's, nor an idle stretch's)
    assert started() == (10002002, 10002002, 1, ["agent: the map between hunts: 10002002, the last hunt's "
                                                 "(lab/telemetry/20261105-191441-tour.jsonl)"])
    settings.save({"hunt": {"map": 100000000}})
    assert started() == (100000000, 100000000, 1, ["agent: the map between hunts: 100000000, [hunt] map"])
    assert _seq(states) == ["waiting", "idle"]


def test_a_hunter_the_agent_drops_or_replaces_has_its_perception_client_closed(monkeypatch, desk, states):
    """Each hunter the agent builds has a perception service client of its own, which nothing else closes before the
    process ends (gamelab.__main__ closes those still open as it ends): one let go of is closed, or it'd take every
    state for the agent's whole life. Her idle hunter built again for another calibrated size (rebuild), dropped for
    another map (`ctl resume --map`), or replaced by a session's after it: its client closed, once; the session's, hers
    now, not."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)

    class Client(Feed):
        def __init__(self, world):
            super().__init__(world)
            self.closed = 0

        def close(self):
            self.closed += 1
    shared = Client(world)  # (the sessions' hunters')
    sup = _agent(world, shared)
    clients = []

    def build(map_id):
        clients.append(c := Client(world))
        sup.hunters.append(h := _hunter(world, sup.said, c))
        return h
    sup.build = build
    world.at(1010.0, lambda: sup.rebuild("her eyes for another size"))
    _run(sup, world, 1080.0, [(1020.0, Stop(now=True)), (1021.0, Resume(map_id=10000012)),
                              (1030.0, Hunt(HuntPolicy(0, 0.5)))])
    assert len(clients) == 3 and [c.closed for c in clients] == [1, 1, 1] and shared.closed == 0
    assert sup.hunter is sup.sessions[0].hunter and sup.hunter_map == 10000012


def test_the_agents_idle_body_is_frozen_for_the_garbage_collector_once_after_its_build(monkeypatch, desk):
    """gcstats.freeze once her first idle hunter is built, in the agent's own process (`agent`): not again when it's
    built again, and never in a test's or a dev command's Supervisor."""
    frozen = []
    monkeypatch.setattr("gamelab.gcstats.freeze", lambda: frozen.append(desk.world.t) or (123456, 0.05))
    for agent, want in ((True, [1000.0]), (False, [])):
        frozen.clear()
        world = desk.world = World()
        sup = _agent(world, Feed(world), agent=agent)
        world.at(1010.0, lambda sup=sup: sup.rebuild("her eyes for another size"))
        _run(sup, world, 1020.0)
        assert len(sup.hunters) == 2 and frozen == want, agent
    assert "agent: her idle hunter to be built again: her eyes for another size" in sup.said


# --- one window fixer ---------------------------------------------------------------------------------------------------

def test_one_window_fixer_counts_the_agents_tries_in_memory(monkeypatch):
    """control.window_size.WindowFixer, the agent's FIXER, in place of lab/window_tries.json and pet.json's window_try:
    the tries within the hour before a time, each booked with the hour's before it; a SizeFix given one counts its
    tries there and is bounded by it (HOURLY an hour); without one, in the process's FIXER (a dev command's too)."""
    from test_window_size import NO_LD, WRONG, Clock, Game, Tries
    fixer = window_size.WindowFixer()
    assert fixer.recent(1e9) == [] and fixer.pet_try_at == -1e18
    assert isinstance(window_size.FIXER, window_size.WindowFixer)
    for t in (1000.0, 2000.0, 3000.0, 4000.0):
        fixer.book(t)
    assert fixer.recent(4000.0) == [1000.0, 2000.0, 3000.0, 4000.0] and fixer.recent(4700.0) == [2000.0, 3000.0, 4000.0]
    fixer.book(4700.0)
    assert list(fixer.tries) == [2000.0, 3000.0, 4000.0, 4700.0] and fixer.recent(2500.0) == [2000.0]

    clock = Clock()
    game = Game(clock).install(monkeypatch)
    tries = Tries(game)
    monkeypatch.setattr(window_size, "refit", tries)
    said, fixer = [], window_size.WindowFixer()
    fix = window_size.SizeFix(TITLE, log=said.append, spot=NO_LD, fixer=fixer)
    fix(WRONG, wait=False)
    assert len(tries.at) == 1 and fix.tries == 1 and fixer.recent(clock.monotonic()) == [clock.monotonic()]
    assert not window_size.FIXER.tries  # (the one given, not the process's)
    for _ in range(3):  # (three more of the agent's in the hour: a hunt's, the pet's)
        clock.now += 10.0
        fixer.book(clock.monotonic())
    fix.passed()
    clock.now += window_size.AGAIN_S
    assert not fix(WRONG, wait=False) and len(tries.at) == 1
    assert said[-1] == ("  Alt+Enter was tried 4 times in the last hour (4 at most): waiting for the user to set the "
                        "client back to 1366x768")
    fix = window_size.SizeFix(TITLE, log=said.append, spot=NO_LD)  # (none given: the process's FIXER)
    clock.now += window_size.AGAIN_S
    fix(WRONG, wait=False)
    assert fix.fixer is window_size.FIXER and window_size.FIXER.recent(clock.monotonic()) == [clock.monotonic()]
    assert len(fixer.recent(clock.monotonic())) == 4  # (the one given keeps its own four)


def test_the_pets_wait_given_the_fixer_keeps_its_last_try_and_the_hours_there(waiting, monkeypatch):
    """PetWait given a WindowFixer: its one bounded try kept as the fixer's `pet_try_at` and booked in its hour, not in
    pet.json (PetCare its one writer) nor the process's FIXER; the fixer's hour bounds it (HOURLY), the hunts' tries
    among them."""
    from gamelab.behavior import pet
    w = waiting
    w.wait.fixer = fixer = window_size.WindowFixer()
    w.state.write_text(json.dumps({"level": 59.0, "at": w.now[0]}))
    w.win.full()
    assert w.wait() and w.tries == []  # (the fault only now)
    w.now[0] += window_size.STEADY_S
    assert w.wait() and w.tries == [w.now[0]]
    assert fixer.pet_try_at == w.now[0] and len(fixer.recent(time.monotonic())) == 1
    assert "window_try" not in json.loads(w.state.read_text())
    assert window_size.FIXER.pet_try_at == -1e18 and not window_size.FIXER.tries  # (the one given, not the process's)
    assert not w.wait()  # (set right)
    for _ in range(window_size.HOURLY - 1):  # (the hunts' tries this hour)
        fixer.book(time.monotonic())
    w.win.full()
    w.now[0] += pet.TRY_EVERY_S
    assert w.wait()
    w.now[0] += window_size.STEADY_S
    assert w.wait() and len(w.tries) == 1 and w.said[-1] == "pet: no Alt+Enter: Alt+Enter was tried 4 times in the last hour"


def test_at_a_resume_the_features_take_the_hunter_built_afresh_and_its_client_stays_open(monkeypatch, desk, states):
    """A session's stack built afresh at a resume after a Lie Detector (on the same perception client as live:
    agent.build.hunter_again) is the features' as its start's was (Supervisor._hunt_built): the one PetCare its pet's,
    its keys and eyes the new hunter's, no Vitals of its own, the VitalsTap draining at its looks on the client it had
    (not attached again); the client isn't closed (the hunter built afresh reads it), and the hunter built afresh is
    her idle hunter after the session."""
    world = desk.world = World()
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)

    class Client(Feed):
        closed = 0

        def close(self):
            self.closed += 1
    feed = Client(world)
    sup = _agent(world, feed)
    world.lie_detector(1031.0, 1060.0)
    seen = {}

    def hunting():  # (in the resumed segment, 38 s past its build)
        h = sup.sessions[0].hunter
        seen.update(hunter=h, pet=sup.pet.hunter is h and h.pet is sup.pet.care and sup.pet.care.actions is h.actions,
                    vitals=h.vitals, looks=[sup.tap._look in h.senses.listeners, sup._hunt_saw in h.senses.listeners,
                                            sup._hunt_waits in h.senses.waits])
    world.at(1100.0, hunting)
    _run(sup, world, 1250.0, [(1001.0, Hunt(HuntPolicy(0, 3.0)))])
    idle, first, second = sup.hunters
    assert sup.sessions[0].resumes == 1 and seen["hunter"] is second and seen["pet"] and seen["vitals"] is None
    assert seen["looks"] == [True, True, True] and first.vitals is None
    assert sup.tap.client is feed and feed.on_state is not None and feed.closed == 0 and sup.hunter is second


# --- the window fix between hunts (the owner's answer 4 of 2026-11-19) -----------------------------------------------

ALT = [[list(e) for e in window_size.ALT_ENTER]]  # (one Alt+Enter's plan, as the fake game keeps it)


class _WorldClock:
    """test_window_size's Clock on the world's time: refit's waits and SizeFix's STEADY_S and AGAIN_S on the agent's
    clock, as they are live (time.monotonic both), the world's due events run as they sleep."""

    def __init__(self, world: World):
        self.world = world

    @property
    def now(self) -> float:
        return self.world.t

    def monotonic(self) -> float:
        return self.world.t

    def time(self) -> float:
        return self.world.time()

    def sleep(self, s: float) -> None:
        self.world.sleep(s)

    def strftime(self, fmt: str) -> str:
        return "00:00:00"


def _game(monkeypatch, world: World, **kw) -> Game:
    """test_window_size's fake game window on the world's clock, installed after `desk` (its window in front, the
    guard's too: `game.front`)."""
    return Game(_WorldClock(world), **kw).install(monkeypatch)


def _fit_agent(monkeypatch, world: World, game: Game, **kw) -> Supervisor:
    """The agent on `world` whose idle build fails while the fake game's client is full screen or windowed at another
    size than the game's native 1366x768 (as gamelab.__main__._eyes refuses it: `_refused`), its care features
    installed with `calibrated` (CALIBRATED) and a window fix's viewer: a fake whose picture shows the game in play,
    each one made and closed kept
    (`sup.views`). The Lie Detector looked for (`sup.looks`: when), never there; the game brought forward counted
    (`sup.fronted`). Its lines in `sup.said`; `kw`, the Supervisor's."""
    said, views, looks, fronted = [], [], [], []
    feed = Feed(world)
    feed.problem = lambda: None

    def idle(map_id):
        area = game.client_rect(1)
        if (why := _refused((area["width"], area["height"]), area == MONITOR)) is not None:
            raise RuntimeError(why)
        return _hunter(world, said, feed)

    def viewer():
        views.append(("made", round(world.t, 2)))
        return SimpleNamespace(full_frame=lambda after, timeout=1.0, any_size=False: _in_play(),
                               close=lambda: views.append(("closed", round(world.t, 2))))
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: looks.append(round(world.t, 2)))
    front = window_size.window.bring_to_front
    monkeypatch.setattr(window_size.window, "bring_to_front",
                        lambda title, wait=0.0: fronted.append(round(world.t, 2)) or front(title, wait))
    sup = Supervisor(world.ports(), log=said.append, build=idle, map_id=MAP, **kw)
    sup.ports.desktop.input_age = lambda: g.window.last_input_age()  # (the desk's, as `_agent`'s)
    sup.said, sup.views, sup.looks, sup.fronted = said, views, looks, fronted
    sup.tap, sup.guard, sup.pet, sup.window = care.install(sup, TITLE, calibrated=lambda size: size in CALIBRATED,
                                                            viewer=viewer)
    return sup


def _plays(world: World, desk, start: float, end: float, every: float = 0.5) -> None:
    """The person's keys in the game every `every` s from `start` to `end` (Windows' last input)."""
    t = start
    while t <= end + 1e-9:
        world.at(t, lambda: setattr(desk, "input_at", world.time()))
        t += every


def _front(world: World, game: Game, desk, at: float, front: bool) -> None:
    """The game brought to the front (a click: input then) or sent behind at `at`."""
    def go():
        world.front = game.front = front
        desk.input_at = world.time()
    world.at(at, go)


def _windows(sup) -> list:
    """What the window fix and its tries said."""
    return [line for line in sup.said if line.startswith(("window:", "  ", "agent: her idle"))]


@pytest.mark.parametrize("start", ["full screen", "full screen, its resolution 1600x900"])
def test_her_idle_hunter_not_built_at_a_size_with_no_calibration_is_built_once_alt_enter_sets_the_client_right(
        monkeypatch, desk, states, start):
    """At the agent's start with the client at a size no calibration is for (full screen at 3840x2160 on 2026-10-25),
    her idle build fails, and with no idle hunter there's no guard's pass, no tend, no PetWait and no park: the agent
    sets the client right itself (WindowFeature), the game in front and nobody at the PC. Its gate opens once her input
    has been looked at HANDS_KNOWN_S (1005.0): its viewer made then; its try STEADY_S on (1010.0), one Alt+Enter from
    full screen, with no focus, the game never brought forward, the Lie Detector looked for before it, the try booked
    in window_size.FIXER; her idle hunter built at the next tick, its viewer closed. Its words give the size alone.
    Windowed after it at another size than the game's native 1366x768 (its resolution set so in its options, which
    Alt+Enter keeps: 1600x900 here): the wrong resolution (the owner's answer of 2026-12-01), no Alt+Enter more (nothing
    of the agent's own sets it right; windowed it had been Alt+Enter twice, full screen and back), her idle hunter not
    built, its words said and paged."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    wrong = start != "full screen"
    if wrong:
        game.then = [{"left": 100, "top": 50, "width": 1600, "height": 900}]
    sup = _fit_agent(monkeypatch, world, game)
    _run(sup, world, 1060.0)
    assert [p["events"] for p in game.plans] == ALT, _windows(sup)
    assert all(p["focus"] is False for p in game.plans) and sup.fronted == []
    assert len(window_size.FIXER.recent(world.monotonic())) == 1 and len(sup.looks) == 1
    assert game.plans[0]["t"] == pytest.approx(1010.0, abs=0.01)
    assert sup.said.count("window: the client is full screen (3840x2160): her idle hunter can't be built at this size; "
                          "the agent sets it back with Alt+Enter twice once the game is in front and nobody plays her: "
                          "bring the game to the front and leave it alone, or set its client back to 1366x768 "
                          "yourself") == 1
    if wrong:  # (no more Alt+Enter: the wrong resolution, said and paged once)
        words = care.window.wrong_resolution((1600, 900))
        assert game.area["width"] == 1600 and _seq(states) == ["waiting"], _windows(sup)
        assert sup.said.count(f"window: {words}: her idle hunter isn't built at it, and no Alt+Enter of the agent's "
                              "own sets it right") == 1, _windows(sup)
        assert [(p[1], p[2], p[4]) for p in world.pages] == [
            (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=words), "resolution")], world.pages
        assert sup.window.status()["why_not"] == words and sup.build_help == care.RESOLUTION_HELP.format(words=words)
        assert sup.views[-1][0] == "closed" and world.sent == []
        return
    assert game.area == BACK
    assert _seq(states) == ["waiting", "idle"] and sup.said.count(f"agent: her idle hunter built on map {MAP}") == 1
    assert states[-1][0] < 1000.0 + BUILD_AGAIN_S  # (built at once, not when its failed build is tried again)
    assert sup.views == [("made", 1005.0), ("closed", sup.views[1][1])]
    assert "agent: her idle hunter tried again at once: the game's client set right with Alt+Enter" in sup.said
    assert sup.window.status() == {"unfit": None, "why_not": None, "tries": 0, "gave_up": None}
    assert sup.build_help is None and world.sent == [] and world.pages == []


@pytest.mark.parametrize("its", ["resized", "its resolution"])
def test_her_idle_hunter_not_built_windowed_at_another_size_is_built_once_alt_enter_twice_sets_it_right(
        monkeypatch, desk, states, its):
    """The review of 87ef7301: a client windowed at another size than 1366x768 was taken for the wrong resolution
    whatever the size, nothing of the agent's own setting it right and the person told to set it in the game's options,
    where the owner's rule of 2026-11-19 has the agent set a wrong window size right itself with Alt+Enter twice (on
    2026-10-24 the client was another size, cause unknown, and Alt+Enter twice set it right; once before, Chrome Remote
    Desktop's desktop had left it 1396x1952). The agent started with it windowed at 1350x700, the game in front and
    nobody at the PC: the window fix's episode, said as for full screen, its try STEADY_S after its gate opened (1010),
    Alt+Enter twice, full screen and back FULL_HOLD_S on, with no focus, the game never brought forward, the Lie
    Detector looked for before each: "resized", back at the game's own 1366x768, her idle hunter built at once, nothing
    paged; "its resolution" (its way back windowed at 1350x700 again: the game's own, set in its options), the wrong
    resolution, said and paged once, no try more (AGAIN_S on neither: window_size.FIXER's `resolution`), her idle
    hunter not built."""
    world = desk.world = World()
    game = _game(monkeypatch, world)  # (test_window_size's Game: windowed at 1350x700)
    if its == "its resolution":
        game.then = [dict(MONITOR), {"left": 100, "top": 50, "width": 1350, "height": 700}]
    sup = _fit_agent(monkeypatch, world, game)
    _run(sup, world, 1100.0)
    assert [p["events"] for p in game.plans] == ALT * 2, _windows(sup)
    assert all(p["focus"] is False for p in game.plans) and sup.fronted == [] and len(sup.looks) == 2
    assert game.plans[0]["t"] == pytest.approx(1010.0, abs=0.01)
    assert sup.said.count("window: the client is 1350x700: her idle hunter can't be built at this size; the agent sets "
                          "it back with Alt+Enter twice once the game is in front and nobody plays her: bring the game "
                          "to the front and leave it alone, or set its client back to 1366x768 yourself") == 1
    assert (f"agent: her idle hunter not built on map {MAP} (RuntimeError: the game's client is 1350x700: her eyes "
            "read it windowed at its native 1366x768 alone); tried again in 30 s") in sup.said, _windows(sup)
    if its == "resized":
        assert game.area == BACK and _seq(states) == ["waiting", "idle"], _windows(sup)
        assert "agent: her idle hunter tried again at once: the game's client set right with Alt+Enter" in sup.said
        assert world.pages == [] and window_size.FIXER.resolution is None and world.sent == []
        return
    words = care.window.wrong_resolution((1350, 700))
    assert game.area["width"] == 1350 and window_size.FIXER.resolution == (1350, 700), _windows(sup)
    assert sup.said.count(f"window: {words}: her idle hunter isn't built at it, and no Alt+Enter of the agent's own "
                          "sets it right") == 1, _windows(sup)
    assert [(p[1], p[2], p[4]) for p in world.pages] == [
        (care.RESOLUTION_TITLE, care.RESOLUTION_PAGE.format(words=words), "resolution")], world.pages
    assert sup.window.status()["why_not"] == words and _seq(states) == ["waiting"] and world.sent == []


def test_the_wrong_resolution_found_by_the_window_fixs_last_try_is_said_and_paged_in_its_tick_and_no_give_up(
        monkeypatch, desk, states):
    """The review of a5cf61a7: a try of the window fix's that finds the game's own resolution (its way back windowed at
    another size than 1366x768 again: window_size.FIXER's `resolution`) is said and paged as the wrong resolution in
    that very tick (WindowFeature.tick's look after its try), where it's the fix's last try too: no give-up page ("The
    game's window is the wrong size ... set the client back to 1366x768", a false lead where it's set in the game's
    options), as no test had shown. The agent started with the client windowed at 1350x700, the game in front and
    nobody at the PC: its first try (1010) not taken (the game deaf till 1030: one Alt+Enter, nothing changed), its
    second AGAIN_S on, full screen and back windowed at 1350x700: said and paged then, once, no try more."""
    world = desk.world = World()
    game = _game(monkeypatch, world)  # (test_window_size's Game: windowed at 1350x700)
    game.deaf = True
    world.at(1030.0, lambda: setattr(game, "deaf", False))
    game.then = [dict(MONITOR), {"left": 100, "top": 50, "width": 1350, "height": 700}]
    sup = _fit_agent(monkeypatch, world, game)
    _run(sup, world, 1100.0)
    words = care.window.wrong_resolution((1350, 700))
    assert [p["events"] for p in game.plans] == ALT * 3, _windows(sup)  # (one not taken, then full screen and back)
    assert window_size.FIXER.resolution == (1350, 700) and sup.window.fix.gave_up is not None, _windows(sup)
    assert [(p[1], p[4]) for p in world.pages] == [(care.RESOLUTION_TITLE, "resolution")], world.pages
    settled = game.plans[-1]["t"] + game.lag + window_size.SETTLE_S  # (its try over: the page in that tick)
    assert world.pages[0][0] <= settled + 0.5, (world.pages, game.plans[-1]["t"])
    assert sup.said.count(f"window: {words}: her idle hunter isn't built at it, and no Alt+Enter of the agent's own "
                          "sets it right") == 1, _windows(sup)
    assert sup.window.status()["why_not"] == words and _seq(states) == ["waiting"] and world.sent == []


@pytest.mark.parametrize("person", ["nobody at it", "sent behind and left alone",
                                    "touched right after it", "touched 40 ms after it",
                                    "touched 10 ms after it, read a step early",
                                    "sent behind and back by itself", "its return seen late", "playing"])
def test_the_window_fix_sets_a_wrong_size_right_in_a_quits_wait_so_she_parks_within_it(monkeypatch, desk, states,
                                                                                          person):
    """A minor of run G's audit, by the owner's decision of 2026-11-19 (the agent sets a wrong window size right
    itself), with the owner's answer 3 of 2026-11-25: `ctl stop --quit` typed at 1001.5, taken at 1002, with the client
    full screen (her idle build failing: no calibration for 3840x2160) and the game behind (the console it was typed
    in): the agent brings the game to the front itself at once (1002), and the window fix ticks in the quit's wait by
    its own rules and gate (WindowFeature.quit_tick, the one feature that does: the guard makes no pass, her pet isn't
    tended; at its WAIT_POLL_S ticks, STEADY_S, never bringing the game forward itself). Its hold of twice BACK_S after
    the game's return is for whoever brought it, so for the agent's own bring-forward with nobody's input since
    (Supervisor.own_return) it's BACK_S alone (OWN_BACK: the guard's looks can't tell a touch from what brought the game
    back till then, so a try begun sooner would go on through one; the review of S1J-quit-now): nobody at it, its one
    Alt+Enter (1015), her idle hunter built at once, and she parks within the quit's 30 s (from 1018, 16 s after the
    quit), its keys Windows' last input but the agent's own (the quit's quiet rule doesn't take them for someone's:
    `_Quiet`), ok, nobody paged. Counted whole from the agent's own return, that hold had left no room: the try at
    1020, two Alt+Enters FULL_HOLD_S apart then done past 1030 (before it, with the bring-forward at 10 s, the try came
    at 1030, "not parked: the game's client was set right too late"). So too with the game sent behind once (the console
    clicked at 1005.9) and left alone: brought back to the front at once (1006), a return of the agent's own again,
    its try at 1020. The mouse moved right after the agent's bring-forward (1002.5: within BACK_S of its return, so not
    someone playing her by the guard's check): someone may be at it, so the hold counts that return as theirs, twice
    BACK_S from it, its try at 1020, and she still parks within the 30 s; so too touched 40 ms after it (1002.04: the
    review of S1J-quit-now found an input up to OWN_KEYS_SLACK_S past the agent's own bring-forward let through
    `own_return`, its try at 1015), and touched 10 ms after it with Windows' last input read a step early (1002.01 read
    as 1001.994, GetTickCount's 15.6 ms: the review of f839fead found it read as before the bring-forward, the try at
    1015, `own_return` with no slack; it leans toward someone now, as `_someone_since` does). So too where the return
    the guard's looks see isn't known for the agent's own (the
    review of 11bc6e1f found these fail-closed checks of `own_return` untested): "sent behind and back by itself"
    (another window up at 1002.1 and gone at 1002.15, by nobody's input, Windows telling both, between the guard's
    looks: the game in front at them all the same, but not by the agent's own return since), and "its return seen
    late" (the guard's looks seeing the game in front only from 1003.5, past OWN_RETURN_S from the agent's own
    bring-forward). Someone playing her (the game clicked at 1008, already in front, keys at it from then): no
    Alt+Enter (the guard's check that someone plays her, kept), and once the wait is over the reply says why, naming
    the client's size."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    late = person == "its return seen late"
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, None if late else game)
    if late:  # (the game in front by the agent's own at 1002, its guard's looks seeing that only from 1003.5)
        world.told.append(lambda front: world.at(world.t + 1.5, lambda: setattr(game, "front", True)))
    world.front = game.front = False  # (the console in front)
    world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the quit typed: Enter, taken half a second on)
    game.after_plan = lambda: (setattr(desk, "input_at", world.time()),  # (the player's keys: Windows' last input,
                               _ran(world, "103000_alt_enter_0a1b2c3d: ok"))  # and its log's line, as it writes one)
    if person == "sent behind and left alone":
        _front(world, game, desk, 1005.9, False)  # (the console clicked, just before the agent's tick)
    elif person == "touched right after it":
        world.at(1002.5, lambda: setattr(desk, "input_at", world.time()))  # (the mouse moved)
    elif person == "touched 40 ms after it":
        world.at(1002.04, lambda: setattr(desk, "input_at", world.time()))  # (the mouse moved)
    elif person == "touched 10 ms after it, read a step early":
        world.at(1002.01, lambda: setattr(desk, "input_at", world.time()))  # (the mouse moved)
        monkeypatch.setattr(g.window, "last_input_age",  # (Windows' steps: read up to one early)
                            lambda: NO_INPUT_S if desk.input_at is None else world.time() - desk.input_at + 0.0156)
    elif person == "sent behind and back by itself":  # (a window come up and gone by itself, Windows telling both)
        world.at(1002.1, lambda: (setattr(world, "front", False), setattr(game, "front", False),
                                  sup.foreground(False)))
        world.at(1002.15, lambda: (setattr(world, "front", True), setattr(game, "front", True), sup.foreground(True)))
    elif person == "playing":
        _front(world, game, desk, 1008.0, True)  # (the person clicks the game)
        _plays(world, desk, 1008.2, 1100.0)
    gates = []  # (past HANDS_KNOWN_S from the agent's start: the guard's check knows nobody plays her)
    world.at(1005.1, lambda: gates.append((sup.guard.just_back() is not None, sup.window.gate.why_not())))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    behind = person == "sent behind and left alone"
    assert world.fronted == ([1002.0, 1006.0] if behind else [1002.0]) and sup.fronted == [], _windows(sup)
    # (just back: by the agent's own bring-forward, nobody's input since, held BACK_S alone; with input since, a return
    # since that isn't its own, or one its looks see late, held as ever, twice that)
    held = {"touched right after it": 3, "touched 40 ms after it": 3, "touched 10 ms after it, read a step early": 3,
            "sent behind and back by itself": 3, "its return seen late": 2}.get(person)
    assert gates == [(True, care.OWN_BACK.format(back=3.0) if held is None else
                      f"the game came to the front {held} s ago: whoever brought it may be about to play her (none "
                      "till 10 s after)")]
    assert care.OWN_BACK.format(back=3.0) == ("the game came to the front 3 s ago, by the agent's own bring-forward: "
                                              "none till 5 s after (till then its looks can't tell a touch of "
                                              "someone's from what brought it)")
    presses = [round(p["t"], 2) for p in game.plans]
    if person == "playing":
        assert presses == [] and went == [] and world.sent == []
        assert "window: no Alt+Enter: someone's playing her" in sup.said
        assert t[0].reply.said.startswith(f"not parked: her idle hunter not built on map {MAP} (RuntimeError: not "
                                          "calibrated at 3840x2160 yet")
        return
    touched = held is not None
    assert presses[0] == (1020.0 if touched or behind else 1015.0), _windows(sup)
    assert len(presses) == 1, _windows(sup)
    assert all(p["focus"] is False for p in game.plans) and game.area == BACK and sup.fronted == []
    assert t[0].reply == Reply(True, WENT.said()) and [w[2:4] for w in went] == [("park", "there")]
    assert went[0][0] < 1032.0 and world.pages == [] and sup._own_keys_at == pytest.approx(presses[-1], abs=0.5)
    if person == "nobody at it":  # (16 s after the quit)
        assert went[0][0] == pytest.approx(1017.95, abs=0.3), went
    assert "agent: her idle hunter tried again at once: the game's client set right with Alt+Enter" in sup.said
    # (its hold said: twice BACK_S for whoever brought it, BACK_S alone for the agent's own return)
    assert bool([line for line in sup.said if "whoever brought it may be about to play her" in line]) is touched
    assert bool([line for line in sup.said if "by the agent's own bring-forward" in line]) is not touched


def test_a_touch_within_back_s_of_a_quits_own_return_isnt_hidden_by_the_window_fixs_try(monkeypatch, desk, states):
    """The review of S1J-quit-now: the window fix's hold of twice BACK_S after the game's return didn't hold a `ctl stop
    --quit`'s own bring-forward with nobody's input in it or since at all (Supervisor.own_return), so its try could
    begin right after that return; but the guard's looks don't count input within BACK_S of a return as someone
    playing her (behavior.guard.Pass._hands: it may be the click that brought the game back), so a touch then went
    unseen through the try (FixGate.stopped's `played_now`), and the quit took the whole try for its Alt+Enter's own
    keys (`_Quiet`'s `keys`): her park at once over that touch. `ctl stop --quit` taken at 1002 (its Enter at 1001.5)
    with the client full screen and the game behind: brought to the front at once (1002), the window fix's STEADY_S
    from its tick at 1005; the console clicked at 1008.9 to read the reply, the game brought back at once (1009), a
    return of the agent's own; the person touches the game at 1012.5, within BACK_S of it. The try had begun at 1010
    (windowed then, its second Alt+Enter at 1018 through the touch), and she had parked at once after it. Now that
    return is held BACK_S (OWN_BACK: no try at 1010), and from then the touch counts (`own_return`: input since the
    agent's own bring-forward), held twice BACK_S as for the person's return: no Alt+Enter before 1020, her park by the
    quiet rule, none before 1022.5: its one Alt+Enter at 1025, her idle hunter built after it, and she parks then,
    within the quit's 30 s (its keys the agent's own: `_Quiet`)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    world.front = game.front = False  # (the console in front)
    world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the quit typed: Enter, taken half a second on)
    game.after_plan = lambda: (setattr(desk, "input_at", world.time()),  # (the player's keys: Windows' last input,
                               _ran(world, "103000_alt_enter_0a1b2c3d: ok"))  # and its log's line, as it writes one)
    _front(world, game, desk, 1008.9, False)  # (the console clicked, to read the reply)
    world.at(1008.9, lambda: sup.foreground(False))  # (Windows telling it)
    world.at(1012.5, lambda: setattr(desk, "input_at", world.time()))  # (a touch at the game)
    gates = []
    world.at(1010.1, lambda: gates.append(sup.window.gate.why_not()))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    presses = [round(p["t"], 2) for p in game.plans]
    assert not [w for w in went if w[0] < 1022.5], (went, presses)  # (no park at once over the touch: quiet from it)
    assert presses == [1025.0], _windows(sup)  # (none before twice BACK_S from that return)
    assert world.fronted == [1002.0, 1009.0] and sup.fronted == [], _windows(sup)
    assert gates == [care.OWN_BACK.format(back=0.85)], gates  # (its return seen at 1009.25)
    assert t[0].reply == Reply(True, WENT.said()) and [w[2:4] for w in went] == [("park", "there")], t[0].reply
    assert went[0][0] < 1032.0 and world.pages == [], went


def _dialog_at_its_own_size(world: World, game: Game, sup: Supervisor) -> None:
    """The pass dialog's look as the perception service makes it (localization.service: on the game's own 1366x768
    frames alone): not known while the fake game's client is another size, and from the first look at its own size on,
    the world's verdict since then at the soonest."""
    real, fit = sup.ports.dialog.look, []

    def look():
        seen, since, at = real()
        area = game.client_rect(1)
        if (area["width"], area["height"]) != (1366, 768):
            fit.clear()
            return None, since, at
        fit[:] = fit or [world.t]
        return seen, None if since is None else max(since, fit[0]), at
    sup.ports.dialog.look = look


def test_the_window_fix_sets_the_client_right_for_a_pass_dialog_not_known_at_another_size(monkeypatch, desk, states):
    """The audit of ded92acf, by the owner's decision of 2026-11-19 (the agent sets a wrong window size right itself):
    idle, the client full screen (no calibration for 3840x2160: her idle build failing, WAITING on it), the person
    playing her that way to 1045 (a key every 0.5 s), the Lie Detector 1010 to 1040 answered at the game (no idle
    hunter: no retreat of the agent's own). Its pass dialog is looked for at the game's own 1366x768 alone, so after the
    clear's settle (1042) its look isn't known: HALTED on it (DIALOG_UNKNOWN, with what the agent's own look does for
    the game behind: here, Windows telling nothing of the foreground's changes, that it doesn't, `idle_yours`; it's in
    front here), where no feature ticked, so the agent stayed halted for good, no
    guard's pass and no park after the Lie Detector, paged once at 1130 "close it at the game if it is". Now the
    window fix ticks in that wait by its own rules and gate (the game in front, nobody playing her:
    HAND_S after their last key, then STEADY_S): its one Alt+Enter, never bringing the game forward, the client set
    right, the dialog's look known (not seen) and seen gone DIALOG_GONE_S on, the Lie Detector over for her moves; her
    idle hunter built at once, IDLE, and the park wanted after the Lie Detector the guard's, made then. Nothing sent
    before, nothing paged for the dialog."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    _dialog_at_its_own_size(world, game, sup)
    _plays(world, desk, 1000.5, 1045.0)
    world.lie_detector(1010.0, 1040.0)
    whys = []
    world.at(1100.0, lambda: whys.append((sup.snapshot().state, sup.snapshot().why)))
    _run(sup, world, 1300.0)
    assert whys == [(State.HALTED, f"{DIALOG_UNKNOWN}; {idle_yours(UNHEARD)}")]
    (press,) = [round(p["t"], 2) for p in game.plans]
    assert 1105.0 <= press <= 1125.0 and game.area == BACK and sup.fronted == [], _windows(sup)
    assert all(p["focus"] is False for p in game.plans) and not [s for s in world.sent if s[0] < press]
    halted = _spans(states, "halted (lie detector)", 1300.0)
    assert len(halted) == 1 and press < halted[0][1] <= press + 8.0 and _seq(states)[-3:] == ["idle", "parking", "idle"]
    assert [(w[2], w[3]) for w in went] == [("park", "there")] and went[0][0] >= halted[0][1]
    assert "agent: no park of its own after the Lie Detector: a park wanted, the guard's (by hand or not)" in sup.said
    assert [p for p in world.pages if p[1] == "MapleStory: the pass's dialog is still up"] == []


@pytest.mark.parametrize("case", ["a hunt's resume", "waiting on it seen up"])
def test_the_window_fix_sets_the_client_right_for_a_hunts_resume_or_a_dialog_seen_up_not_known_since(monkeypatch, desk,
                                                                                                    states, case):
    """The audit of ded92acf, as above, where else the agent waits on the pass dialog's look with the game in front:
    - "a hunt's resume": a `ctl hunt` until stopped at 1366x768, the Lie Detector 1031 to 1050 answered at the game
      (keys to 1045), the client put full screen at 1045 inside the cycle: its resume waited on the dialog's look,
      not known at that size (RESUME_WAITS: DIALOG_UNKNOWN), for good, no resume. Now the window fix ticks in that
      wait by its own gate, its line naming the dialog: its one Alt+Enter, the client set right, the dialog seen gone,
      and the hunt resumes (its stack built afresh);
    - "waiting on it seen up": the pass dialog seen up as the agent starts (WAITING on it, DIALOG_LEFT, her idle hunter
      not built), the client put full screen at 1005 (its look not known since: up still, as seen up and not seen
      gone): WAITING on it for good. Now the window fix sets the client right, the dialog seen up again, and once it's
      closed (1200) and seen gone the agent goes IDLE, her idle hunter built."""
    world = desk.world = World()
    hunt = case == "a hunt's resume"
    game = _game(monkeypatch, world, size=(1366, 768))
    _trips(monkeypatch, world)
    sessions = []

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(made := HuntSession(policy, stack, clock=world, log=lambda line: None, freeze=False,
                                            again=lambda policy, before: stack(policy)))
        return made
    sup = _fit_agent(monkeypatch, world, game, session_for=session_for)
    _dialog_at_its_own_size(world, game, sup)
    if hunt:
        _grinds(monkeypatch, world)
        world.lie_detector(1031.0, 1050.0)
        _plays(world, desk, 1031.5, 1045.0)
        world.at(1045.0, lambda: setattr(game, "area", dict(MONITOR)))
        posts = [(1001.0, Hunt(HuntPolicy(0, None)))]
    else:
        world.dialog, world.dialog_since = True, 990.0
        world.at(1005.0, lambda: (setattr(game, "area", dict(MONITOR)), setattr(desk, "input_at", world.time())))
        world.pass_dialog(1200.0, False)
        posts = []
    whys = []
    world.at(1100.0, lambda: whys.append((sup.snapshot().state, sup.snapshot().why, sup.hunter is None)))
    _run(sup, world, 1300.0, posts)
    (press,) = [round(p["t"], 2) for p in game.plans]
    assert game.area == BACK and sup.fronted == [] and all(p["focus"] is False for p in game.plans), _windows(sup)
    assert f"window: the client is full screen (3840x2160): {DIALOG_SIZE}; the agent sets it back with Alt+Enter " \
           "twice once the game is in front and nobody plays her: bring the game to the front and leave it alone, or " \
           "set its client back to 1366x768 yourself" in sup.said, _windows(sup)
    if hunt:
        assert whys == [(State.HALTED, f"{RESUME_WAITS}: {DIALOG_UNKNOWN}", False)]
        assert 1105.0 <= press <= 1125.0 and sessions[0].resumes == 1
        assert press < _spans(states, "hunting", 1300.0)[1][0] <= press + 8.0
        return
    assert whys == [(State.WAITING, DIALOG_LEFT, True)] and 1005.0 < press < 1100.0
    assert _spans(states, "waiting", 1300.0)[-1][1] == pytest.approx(1202.0, abs=0.3) and _seq(states)[-1] == "idle"


def test_a_ctl_stop_in_the_window_fixs_try_in_a_hunts_resume_wait_ends_it_before_its_next_alt_enter(monkeypatch, desk,
                                                                                                   states):
    """The review of 126edf74: a `ctl hunt` until stopped at 1366x768, the Lie Detector 1031 to 1050 answered at the
    game (keys to 1045), the client put full screen at 1045 (the game deaf to the first Alt+Enter: pressed again
    CHANGE_S on): its resume waits on the pass dialog's look, not known at that size, and the window fix ticks in that
    wait, its first Alt+Enter at about 1112. A plain `ctl stop` posted a second after it, before the second (HALTED, the
    session's stop asked: it ends, no resume), didn't end the try (its gate saw no command waiting: the session's stop
    isn't one), so the second Alt+Enter went after the stop, the stop's reply waiting for it (windowed at 1600x900 then,
    two Alt+Enters FULL_HOLD_S apart, 7 s after it). Now the session's stop asked ends the
    try at its next check and holds any other (Supervisor.command_waiting): its first Alt+Enter alone, none after the
    stop; the session over, stopped, no resume, the stop told the pass dialog's words. (The agent's own wait on that
    dialog after it, HALTED on the cycle the session hands over, has the window fix try again by its own schedule:
    AGAIN_S on.)"""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    _trips(monkeypatch, world)
    sessions = []

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(made := HuntSession(policy, stack, clock=world, log=lambda line: None, freeze=False,
                                            again=lambda policy, before: stack(policy)))
        return made
    sup = _fit_agent(monkeypatch, world, game, session_for=session_for)
    _dialog_at_its_own_size(world, game, sup)
    _grinds(monkeypatch, world)
    world.lie_detector(1031.0, 1050.0)
    _plays(world, desk, 1031.5, 1045.0)
    world.at(1045.0, lambda: (setattr(game, "area", dict(MONITOR)), setattr(game, "deaf", True)))
    posted = []

    def after_plan():  # (a `ctl stop` posted a second after the first Alt+Enter, before the second)
        if not posted:
            posted.append(round(world.t, 2))
            world.at(world.t + 1.0, lambda: posted.append((round(world.t, 2), sup.submit(Stop()), sup.state)))
    game.after_plan = after_plan
    t = _run(sup, world, 1300.0, [(1001.0, Hunt(HuntPolicy(0, None)))])
    (first, (stopped, stop, state)), = [posted]
    assert 1105.0 <= first <= 1125.0 and state is State.HALTED and stopped == pytest.approx(first + 1.0, abs=0.01)
    assert [round(p["t"], 2) for p in game.plans if p["t"] < first + window_size.AGAIN_S] == [first], _windows(sup)
    assert sessions[0].over is Over.STOPPED and sessions[0].resumes == 0 and t[0].reply.ok
    assert stop.reply == Reply(True, f"the hunt is over (stopped while it waited on the Lie Detector); {DIALOG_UNKNOWN}")
    assert "hunting" not in _seq(states)[3:]


def test_the_window_fix_says_the_size_where_the_pass_dialog_isnt_looked_at_and_nothing_of_its_own_sets_it_right(
        monkeypatch):
    """(agent.care.WindowFeature.kept_size and `resolution`, the review of a4df5fc1, the audit of S1J and the owner's
    answer of 2026-12-01: a bring-forward of the agent's own that a look at a Lie Detector's pass dialog must follow,
    Supervisor._kept_size; a quit or a restart answered at once, Supervisor._wrong_resolution) Read off the window
    alone, no capture: at the wrong resolution, windowed at 1920x1080, or at another size than the game's native
    1366x768 a try's way back left it windowed at (1600x900 once found: window_size.FIXER's `resolution`), its words,
    for both (nothing of the agent's own sets it right: it's set in the game's options; at 1920x1080 they had said it
    was a size the window fix leaves, calibrated then); the game's own 1366x768, none; full screen, or windowed at
    another size not found so (1600x900 before a try: resized by something else, say), none where the fix sets it
    right once the game is in front (a look is useful there; the review of 87ef7301 found every windowed size taken for
    the wrong resolution), but its words where it won't (the review of a4df5fc1's fixes found the tries made there):
    [checks] window_size_fix off or lab/settings.toml not taken (its gate's `_switch`), or the fix given up, with how
    to set it back at the game (from full screen one Alt+Enter, windowed two, or its resolution in the game's options:
    `python -m gamelab window 1366x768` is refused then, the audit of S1J); `resolution` none there whatever. The game
    minimized, the words last read off that same window, else not known (none read yet, another window's read, no game
    window since); no `calibrated` (no fix), none."""
    game = _game(monkeypatch, World(), size=(1920, 1080))
    switch = [None]
    gate = SimpleNamespace(stopped=lambda: None, why_not=lambda: None, _switch=lambda: switch[0])
    fit = care.WindowFeature(SimpleNamespace(), TITLE, gate, calibrated=lambda size: size in CALIBRATED,
                             viewer=lambda: None)
    shown, hwnd = SimpleNamespace(minimized=True), [1]

    def find_game(title):
        if hwnd[0] is None:
            raise RuntimeError(f"no window titled {title!r}; is the game running?")
        return hwnd[0]
    monkeypatch.setattr(care.window, "find_game", find_game)
    monkeypatch.setattr(care.window, "minimized", lambda h: shown.minimized)
    assert (fit.kept_size(), fit.resolution()) == (None, None)  # (minimized, none read yet: not known)
    shown.minimized = False
    assert (fit.kept_size(), fit.resolution()) == (WRONG_1920, WRONG_1920)
    shown.minimized = True
    assert (fit.kept_size(), fit.resolution()) == (WRONG_1920, WRONG_1920)  # (the words last read off that window)
    hwnd[0] = 2
    assert (fit.kept_size(), fit.resolution()) == (None, None)  # (another window: the game started again, say)
    hwnd[0] = 1
    assert fit.resolution() == WRONG_1920
    hwnd[0] = None
    assert (fit.kept_size(), fit.resolution()) == (None, None)
    hwnd[0] = 1
    assert (fit.kept_size(), fit.resolution()) == (None, None)  # (no game window since its read: forgotten)
    shown.minimized = False
    windowed = {"left": 9, "top": 9, "width": 1920, "height": 1080}
    odd = {"left": 0, "top": 0, "width": 1600, "height": 900}
    wrong_1600 = care.window.wrong_resolution((1600, 900))
    for found in (None, (1600, 900)):  # (1600x900 before a try, and once a try's way back found it the game's own)
        window_size.FIXER.resolution = found
        odd_wrong = None if found is None else wrong_1600
        sizes = ((dict(BACK), None, None), (dict(MONITOR), None, None), (odd, odd_wrong, odd_wrong),
                 (windowed, WRONG_1920, WRONG_1920))  # (1366x768; full screen, 1600x900 not found: the fix's)
        for area, kept, wrong in sizes:
            game.area = dict(area)
            assert (fit.kept_size(), fit.resolution()) == (kept, wrong), (found, area)
        for why, given_up in (("[checks] window_size_fix is off", False), ("it has given up", True)):
            switch[0] = None if given_up else why
            fit.fix.gave_up = "2 tries haven't set it right: waiting for the user" if given_up else None
            full = care.KEPT_WONT.format(size="full screen (3840x2160)", why=why, keys=care.FROM_FULL)
            other = care.KEPT_WONT.format(size="1600x900", why=why, keys=care.FROM_WINDOWED)
            sizes = ((dict(BACK), None, None), (dict(MONITOR), full, None),
                     (odd, other, None) if found is None else (odd, wrong_1600, wrong_1600),
                     (windowed, WRONG_1920, WRONG_1920))  # (the fix won't set another size right now)
            for area, kept, wrong in sizes:
                game.area = dict(area)
                assert (fit.kept_size(), fit.resolution()) == (kept, wrong), (found, why, area)
        switch[0], fit.fix.gave_up = None, None
    window_size.FIXER.resolution = None
    assert care.KEPT_WONT.format(size="full screen (3840x2160)", why="it has given up", keys=care.FROM_FULL) == (
        "its client is full screen (3840x2160), a size the pass dialog isn't looked at, which the window fix won't set "
        "right (it has given up): set it back to 1366x768 at the game (Alt+Enter, windowed at its own size: `python -m "
        "gamelab window` is refused while the agent runs)")
    assert care.KEPT_WONT.format(size="1600x900", why="it has given up", keys=care.FROM_WINDOWED) == (
        "its client is 1600x900, a size the pass dialog isn't looked at, which the window fix won't set right (it has "
        "given up): set it back to 1366x768 at the game (Alt+Enter twice, full screen then windowed at its own size, "
        "or its resolution in the game's options: `python -m gamelab window` is refused while the agent runs)")
    game.area = dict(BACK)
    assert fit.kept_size() is None
    shown.minimized = True
    assert (fit.kept_size(), fit.resolution()) == (None, None)  # (read last at 1366x768)
    shown.minimized = False
    game.area = dict(windowed)
    unfixed = care.WindowFeature(SimpleNamespace(), TITLE, gate, viewer=lambda: None)
    assert (unfixed.kept_size(), unfixed.resolution()) == (None, None)  # (no fix)


@pytest.mark.parametrize("case", ["behind", "minimized", "minimized before a read"])
def test_the_agents_own_look_at_a_pass_dialog_isnt_made_at_the_wrong_resolution(monkeypatch, desk, states, case):
    """The review of a4df5fc1: after a Lie Detector with nothing waiting on it, its pass dialog not known for the game
    behind or minimized, the agent brings the game to the front itself to look (Supervisor._idle_front); with its
    client at 1920x1080 windowed (calibrated then, which the window fix left; the wrong resolution since the owner's
    answer of 2026-12-01: her idle build refused there, the agent WAITING on it, nothing of its own setting it right),
    where the perception service looks for the dialog at the game's own 1366x768 alone, as the Violetta watcher does,
    each of its 3 tries brought the game over the person's window for nothing, the look not known in view after it. Its
    client read off the window alone (agent.care.WindowFeature.kept_size), no try is made there: said once in
    lab/agent.log, `ctl status` saying it doesn't, and why, the wrong resolution's words (`idle_yours`), and so does the
    page at 90 s (`dialog_page_yours`). The person playing till their answer is over, the Lie Detector 1010 to 1040, its
    pass dialog up from 1038 and closed at the game (1039), the game in front at 1920x1080 (its size read as the agent
    waits on her idle build) but where it's minimized from the start:
    - "behind": the game sent behind at 1047: nothing brought forward; its client set to 1366x768 at the game and the
      game sent behind again (1200: its client's area set here, as the words say, in the game's options), the look 10 s
      after (1210), the dialog seen gone 2 s on, her idle hunter built, IDLE;
    - "minimized": minimized at 1047 instead: the size last read kept for it, nothing brought forward; restored by the
      person at 1366x768 (1200): the dialog seen gone 2 s on, IDLE;
    - "minimized before a read" (minimized from the agent's start: its size never read, her idle build not tried, a wait
      on the game): one try, restoring it (1049: nobody's input for 10 s from the dialog's close), its size read then
      and the words re-worded,
      and none more once the person minimizes it again (1053); restored by them at 1366x768 (1200): the dialog seen gone
      2 s on, IDLE."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1920, 1080))
    _trips(monkeypatch, world)
    minimized, unread = case != "behind", case == "minimized before a read"
    if unread:
        world.front = game.front = False
        world.minimized = True
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    _plays(world, desk, 1000.5, 1037.0)
    world.lie_detector(1010.0, 1040.0)
    world.pass_dialog(1038.0, True)

    def closed():  # (the person closes it at the game: their click)
        desk.input_at = world.time()
        world.dialog, world.dialog_since = False, world.t
    world.at(1039.0, closed)

    def away():  # (the person sends the game behind, or minimizes it: their click)
        world.front = game.front = False
        world.minimized = minimized
        desk.input_at = world.time()
        sup.foreground(False)
    world.at(1053.0 if unread else 1047.0, away)

    def set_back():  # (its client set to 1366x768 at the game, the game behind again after; or restored by the
        game.area = dict(BACK)  # person at that size)
        desk.input_at = world.time()
        if minimized:
            world.minimized, world.front = False, True
            game.front = True
            sup.foreground(True)
    world.at(1200.0, set_back)
    whys = []
    world.at(1100.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1300.0)
    size = WRONG_1920
    assert whys == [f"{DIALOG_UNKNOWN}; {idle_yours(size)}"], case
    fronted = {"behind": [1210.0], "minimized": [], "minimized before a read": [1049.0]}[case]
    assert world.fronted == [pytest.approx(at, abs=0.3) for at in fronted], case
    assert sup.said.count(IDLE_HELD.format(size)) == 1, case
    assert [p for p in world.pages if p[1] == DIALOG_TITLE] == [(1130.0, DIALOG_TITLE, dialog_page_yours(size), False,
                                                                 "guard")]
    over = 1212.0 if case == "behind" else 1202.0
    assert _spans(states, "halted (lie detector)", 1300.0)[-1][1] == pytest.approx(over, abs=0.3), case
    assert not [s for s in world.sent if 1010.0 < s[0] < over] and _seq(states)[-1] in ("idle", "parking")
    if unread:
        restored = LOOK_FRONT.replace("the game brought", "the game restored and brought")
        assert f"agent: nobody has used the keyboard or mouse for 10 s: {restored}: try 1 of 3" in sup.said
        assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {IDLE_LOOK}") == 1  # (1042)
        assert sup.said.count(f"agent: halted (lie detector): {DIALOG_UNKNOWN}; {idle_yours(size)}") == 1  # (1049)




def _sized_quit(monkeypatch, desk, size: tuple[int, int], **kw):
    """The agent with its care features (`_fit_agent`) on a fake game windowed at `size` behind the console a quit is
    typed in (Windows telling it, from the agent's start), her idle hunter's eyes made at the client's size as
    gamelab.__main__'s are, and the pass dialog's look as the perception service makes it, at the game's own 1366x768
    alone (`_dialog_at_its_own_size`): (world, game, sup, her trips)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=size)
    if size == (1366, 768):
        game.area = dict(BACK)
    went = _trips(monkeypatch, world)
    world.front = game.front = False
    desk.front = CONSOLE
    sup = _heard(world, _fit_agent(monkeypatch, world, game, **kw), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    made = sup.build

    def build(map_id):
        hunter = made(map_id)
        area = game.client_rect(1)
        hunter.senses.eyes.geo.client = (area["width"], area["height"])
        return hunter
    sup.build = build
    return world, game, sup, went


def _clicked_in(world: World, game: Game, desk, sup, at: float) -> None:
    """The person brings the game to the front themselves at `at` (their click: input then; Windows telling it)."""
    def go():
        world.front = game.front = True
        desk.front, desk.input_at = TITLE, world.time()
        sup.foreground(True)
    world.at(at, go)


QUIT_CASES = ("behind", "in front", "minimized", "minimized before a read", "windowed at 1600x900, found so",
              "run --restart", "run --restart --guard off", "at 1366x768", "with no map")


@pytest.mark.parametrize("case", QUIT_CASES)
def test_a_quit_or_restart_at_the_wrong_resolution_is_answered_at_once_not_parked(monkeypatch, desk, states, case):
    """The owner's answer of 2026-12-01 ("the 1920x1080 window size should never happen, should throw a warning
    complaining about the wrong resolution"): the client windowed at 1920x1080, the wrong resolution, where nothing that
    needs her eyes runs (her idle build refused there: WAITING on it) and nothing of the agent's own sets it right (it's
    set in the game's options). A `ctl stop --quit` there is answered at once (Supervisor._quit_wrong), not parked, its
    why the wrong resolution's words, nothing brought forward or sent, paged as a quit not parked is, the park it would
    have made kept for the next start, said in lab/agent.log. Its client calibrated then, her idle hunter built there,
    the quit brought nothing forward of its own (the pass dialog not looked at there) and waited its 30 s for the person
    to bring the game forward, her park by the quiet rule after it, or ended not parked. `ctl stop --quit` at 1002 with
    the game behind the console it's typed in:
    - "behind": answered at once (1002);
    - "in front" (a phone's quit): the same;
    - "minimized" (at 1000.6, its size read before): the same, nothing restored (its size last read off that window);
    - "minimized before a read" (minimized from the agent's start: a wait on the game, its size never read): restored
      once (1002), its size read then, answered at the next tick;
    - "windowed at 1600x900, found so": the same as behind, in its words (another size a try's Alt+Enter twice came
      back to, the game's own: window_size.FIXER's `resolution`; not found so, the window fix's to set right);
    - "run --restart" (its new agent taking her park over: answered at once anyway, `_restart_ends`): its reply says the
      wrong resolution too, the park passed on, nobody paged;
    - "run --restart --guard off" (taken as a quit: its new agent won't take her park over): as behind, in its words;
    - "at 1366x768": brought to the front at once, she parks at the next tick (the rule as it is);
    - "with no map" (none between hunts: no idle hunter, the guard blind): answered so too, but with no park kept, as a
      quit makes none there (the review of a5cf61a7 found one kept with map None, its reply and page promising the
      next start a park it couldn't make)."""
    size = {"at 1366x768": (1366, 768), "windowed at 1600x900, found so": (1600, 900)}.get(case, (1920, 1080))
    world, game, sup, went = _sized_quit(monkeypatch, desk, size)
    if size == (1600, 900):
        window_size.FIXER.resolution = size  # (found so by a try before: the game's own resolution)
    if case == "in front":
        world.front = game.front = True
        desk.front = TITLE
    elif case == "minimized":  # (in front at the agent's start, then minimized: the person's click)
        world.front = game.front = True
        desk.front = TITLE

        def away():
            world.front = game.front = False
            world.minimized, desk.front, desk.input_at = True, CONSOLE, world.time()
            sup.foreground(False)
        world.at(1000.6, away)
    elif case == "minimized before a read":
        world.minimized = True
    elif case == "with no map":
        sup.map_id = None
    world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
    restart = case.startswith("run --restart")
    cmd = (Stop(quit=True, restart=True, by="run --restart", next_map=MAP,
                next_guard="off" if case.endswith("--guard off") else "on") if restart else Stop(quit=True))
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1100.0, [(1002.0, cmd)])
    if case == "at 1366x768":
        assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said()), t[0].reply
        assert [(w[0], w[2], w[3]) for w in went] == [(1002.25, "park", "there")] and world.pages == []
        return
    wrong = care.window.wrong_resolution(size)
    unread = case == "minimized before a read"
    assert answered == [(1002.25 if unread else 1002.0, False)], answered  # (at once: its first tick, or the next)
    assert world.fronted == ([1002.0] if unread else []) and went == [] and world.sent == [], (case, world.fronted)
    assert game.plans == [] and _seq(states)[-1] == ("idle" if case == "with no map" else "waiting"), _seq(states)
    kept = marker.read()["wanted"]
    if case == "run --restart":  # (answered at once, as ever: the park passed to the new agent, nobody paged)
        assert t[0].reply == Reply(False, "not parked: `run --restart` ends the agent at once, with no park of its "
                                          f"own; {wrong}; she's where she was, and the new agent wants her parked, on "
                                          "this game and map: its guard's once the game is in front and nobody plays "
                                          "her"), t[0].reply
        assert [p for p in world.pages if p[4] != "resolution"] == [] and kept is not None, world.pages
        return
    who = "run --restart" if restart else "ctl stop --quit"
    nomap = case == "with no map"
    left = ("she's where she was, and the new agent won't park her (its guard will be off)" if restart else
            "she's where she was, and nothing watches her until the agent starts again" + ("" if nomap else
                                                                                           " (its next start wants "
            "her parked, on this game and map: its guard's once the game is in front)"))
    assert t[0].reply == Reply(False, f"not parked: {wrong}; {left}"), t[0].reply
    assert f"agent: `{who}`: {wrong}: nothing of the agent's own sets it right, so no park comes" in sup.said
    assert [p[1] for p in world.pages if p[4] == "guard"] == [QUIT_TITLE], world.pages
    if nomap:  # (none a quit would make there: none kept)
        assert kept is None and sup.wanted_park is None, kept
        return
    why = "the game brought to the front by the agent" if unread else wrong  # (wanted as it was restored, then)
    assert kept["why"] == f"`{who}` with no hunt running ({why})" and kept["by"] == cmd.by, kept


@pytest.mark.parametrize("came", ["the alarm in her idle build", "the alarm as its resolution is read",
                                  "ctl stop --now in her idle build"])
def test_a_quit_at_the_wrong_resolution_waits_out_an_alarm_or_takes_a_hard_stop_come_in_its_tick(monkeypatch, desk,
                                                                                                  states, came):
    """The review of f4c8b0b8: a `ctl stop --quit` at the wrong resolution is answered at once, not parked
    (Supervisor._quit_wrong), but that answer read neither the Lie Detector's alarm nor a hard stop again after the
    tick's first read of the alarm, as every other answer in that wait does, so it ended the agent with the alarm up
    (its key player stopped, its recording cut: the owner's answer 1 of 2026-11-24 has the quit wait the Lie Detector
    out), and answered a hard stop in its own words. The client windowed at 1920x1080, `ctl stop --quit` at 1002 with
    the game behind the console:
    - "the alarm in her idle build": the game minimized from the agent's start (its size never read): the quit restores
      it once (1002), and the next tick's idle build takes 2 s (live: its perception client, the map), the Lie Detector
      come at 1003 in it: waited out, answered with the alarm down, once the dialog's bound is over (no look at the
      dialog at that size): not parked, the dialog's words with the size's;
    - "the alarm as its resolution is read": the game behind, its size read at the agent's start: the alarm written
      between the tick's first read and the quit's (here as the window fix reads the client): the same;
    - "ctl stop --now in her idle build": the hard stop's own answer, "stopped by", at the next tick,
      HALTED(STOPPED)."""
    world, game, sup, went = _sized_quit(monkeypatch, desk, (1920, 1080))
    world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
    in_build = came.endswith("in her idle build")
    if in_build:
        world.minimized = True  # (from the agent's start)
        built = sup.build

        def slow(map_id):
            world.sleep(2.0)
            return built(map_id)
        sup.build = slow
    hard = []
    if came == "the alarm in her idle build":
        world.lie_detector(1003.0, 1100.0)
    elif came == "ctl stop --now in her idle build":
        world.at(1003.0, lambda: hard.append(sup.submit(Stop(now=True))))
    else:
        real, raised = care.WindowFeature.resolution, []

        def resolution(self):  # (the key player's watchdog writes it as this tick reads the client)
            if world.t >= 1002.0 and not raised:
                raised.append(world.t)
                world.lie_detector(world.t, 1100.0)
                world.sleep(0.0)  # (its due event now: the alarm file written)
            return real(self)
        monkeypatch.setattr(care.WindowFeature, "resolution", resolution)
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1300.0, [(1002.0, Stop(quit=True))])
    if hard:  # (the next tick's: the hard stop's own answer)
        assert answered == [(1004.5, False)] and hard[0].reply.ok, (answered, hard[0].reply)
        assert t[0].reply == Reply(False, "not parked: stopped by ctl stop --now: every plan cut; she's where she "
                                          "was, and nothing watches her until the agent starts again"), t[0].reply
        assert _seq(states) == ["waiting", "halted (stopped)"], states
        return
    halted = _spans(states, "halted (lie detector)", 1300.0)
    assert halted[0][0] == (1004.5 if in_build else 1002.25), states  # (the next tick's: halted on it, waited out)
    assert answered == [(1190.0, False)], answered  # (the alarm down: at the dialog's bound, PASS_DIALOG_S on)
    assert t[0].reply.said.startswith(f"not parked: {DIALOG_UNKNOWN}: {WRONG_1920}; she's where she was, and nothing "
                                      "watches her until the agent starts again"), t[0].reply
    assert not t[0].reply.ok and went == [] and world.sent == [] and game.plans == []


@pytest.mark.parametrize("size", [(1920, 1080), (1600, 900)])
def test_a_quit_after_the_wrong_resolution_was_set_right_restores_the_minimized_game_and_parks_her(monkeypatch, desk,
                                                                                                    states, size):
    """The review of f4c8b0b8: the window fix's last read of the client is kept for a minimized game (its client then
    not its own: WindowFeature._read), and nothing let go of it once the client was set right (the episode ended by a
    read of its own, `fit_again`, her idle hunter built in that very tick, and nothing reads the client while she's
    built), so the wrong resolution's words outlived it: a `ctl stop --quit` with the game minimized was answered at
    once, not parked, in them, nothing restored, the person told to set a resolution that was right already (the owner's
    answer 3 of 2026-11-25 has the game brought to the front at once and her parked). Now the episode's end and her idle
    hunter built let that read go (WindowFeature._over). The client windowed at `size` at the agent's start (1600x900
    found the game's own by a try before, window_size.FIXER's `resolution`, which a look that has the client right lets
    go of too: SizeFix.passed), the game in front, set to 1366x768 at the game (1010): she's built at once; the game
    minimized (1020: Win+D, say); `ctl stop --quit` at 1030: the game restored at once, its size read then, and she
    parks at the next tick, ok."""
    world, game, sup, went = _sized_quit(monkeypatch, desk, size)
    if size == (1600, 900):
        window_size.FIXER.resolution = size
    world.front = game.front = True
    desk.front = TITLE

    def set_right():  # (in the game's options)
        game.area = dict(BACK)
        desk.input_at = world.time()
    world.at(1010.0, set_right)

    def minimize():
        world.front = game.front = False
        world.minimized, desk.front, desk.input_at = True, CONSOLE, world.time()
        sup.foreground(False)
    world.at(1020.0, minimize)
    built = []
    world.at(1015.0, lambda: built.append((sup.hunter is not None, sup.state)))
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1100.0, [(1030.0, Stop(quit=True))])
    wrong = care.window.wrong_resolution(size)
    said = f"window: {wrong}: her idle hunter isn't built at it, and no Alt+Enter of the agent's own sets it right"
    assert built == [(True, State.IDLE)] and said in sup.said, _windows(sup)  # (wrong at the start, then built)
    assert window_size.FIXER.resolution is None and game.plans == []  # (let go of once it's right; no try made)
    assert world.fronted == [1030.0] and t[0].reply == Reply(True, WENT.said()), (world.fronted, t[0].reply)
    assert [(w[0], w[2], w[3]) for w in went] == [(1030.25, "park", "there")] and answered == [(1032.25, False)], went
    assert not [line for line in sup.said if line.startswith("agent: `ctl stop --quit`") and wrong in line]


@pytest.mark.parametrize("who", ["quit", "restart", "quit, minimized before a read",
                                 "restart, minimized before a read"])
def test_a_quits_look_at_the_pass_dialog_isnt_made_at_a_size_its_not_looked_at(monkeypatch, desk, states, who):
    """The audit of S1J: a `ctl stop --quit` (or `run --restart`) waiting out a Lie Detector, its pass dialog not known
    for the game behind, has the agent bring the game to the front itself to look (a quit's at once, a restart's by
    the quiet rule); with the client windowed at 1920x1080 (calibrated then; the wrong resolution since the owner's
    answer of 2026-12-01, her idle build refused there, the agent waiting on it) no look comes there, and the quit
    pulled the game over the person's window again and again till the dialog's bound (81 times, 161 of their keys
    landing in the game). The Lie Detector 1010 to 1050 answered at the game (keys to 1037: no idle hunter, so no
    retreat), its dialog closed at 1039, the person back at their window from 1041 typing every 0.5 s; the quit at 1040
    from a phone, waiting it out (its alarm up: nothing of the wrong resolution answers it at once then): nothing
    brought forward to look, HALTED's why saying so with the wrong resolution's words (`_lie_why`: `idle_yours`), and at
    the bound (1140) answered not parked, the dialog's words with them, the park after it kept, or passed on, held for a
    look (KEPT_WHEN). "minimized before a read": the game minimized from the agent's start instead, its size never read
    (a minimized client isn't its own: a wait on the game), and minimized again each time it comes (every 3 s from
    1055; the quit's person typing in their own window, the restart's with their hands off for its quiet rule): the look
    restores it once (1052, the clear's settle over), its size read then, said, and none after (the review of 994b93f8
    found a quit's and a restart's look restoring it again each time, till the bound: 30 times, 145 of the person's
    keys landing in the game); HALTED's why says it from then. A `ctl
    hunt` refused in that wait (1100) is told what it waits for, the Lie Detector (QUIT_WAITS_OUT, the size beside it),
    not QUITTING_SIZE's "brought there, she parks", which no park follows there (the review of 8b5753a1); a restart's,
    RESTARTING, as before."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    world, game, sup, went = _sized_quit(monkeypatch, desk, (1920, 1080))
    minimized = who.endswith("minimized before a read")
    if minimized:  # (from the agent's start)
        world.minimized = True
    else:
        world.front = game.front = True  # (in front through the Lie Detector: answered at the game)
        desk.front = TITLE
    _plays(world, desk, 1000.5, 1037.0)
    world.lie_detector(1010.0, 1050.0)
    world.pass_dialog(1038.0, True)

    def closed():  # (closed at the game, the person's click)
        desk.input_at = world.time()
        world.dialog, world.dialog_since = False, world.t
    world.at(1039.0, closed)

    def away():  # (back to their window: the game sent behind, or minimized, each time it's back in front)
        if world.minimized or (minimized and not world.front):
            return
        world.front = game.front = False
        world.minimized = minimized
        desk.front, desk.input_at = CONSOLE, world.time()
        sup.foreground(False)
    for at in [1055.0 + 3.0 * k for k in range(30)] if minimized else [1041.0]:
        world.at(at, away)
    if not who.startswith("restart, minimized"):
        _plays(world, desk, 1041.5, 1139.0)
    whys = []
    world.at(1100.0, lambda: whys.append(sup.snapshot().why))
    cmd = Stop(quit=True, restart=True, by="run --restart", next_map=MAP, next_guard="on") if who.startswith(
        "restart") else Stop(quit=True)
    t = _run(sup, world, 1300.0, [(1040.0, cmd)] + ([] if minimized else [(1100.0, Hunt(HuntPolicy(0, 10.0)))]))
    assert world.fronted == ([pytest.approx(1052.0, abs=0.3)] if minimized else []), world.fronted
    if minimized:
        assert world.minimized, who  # (minimized again at 1055, and left so)
        assert any(line.endswith(f"; restored, its client's size not known while it was minimized: no look at the pass "
                                 f"dialog follows there, so none more ({WRONG_1920})") for line in sup.said), sup.said
    who = who.split(",")[0]
    if not minimized:  # (a `ctl hunt` refused at 1100 in that wait: what it waits for, not QUITTING_SIZE's rule)
        refused = (RESTARTING if who != "quit" else
                   f"the agent is stopping: the Lie Detector: {QUIT_WAITS_OUT}; {idle_yours(WRONG_1920)}")
        assert t[1].reply == Reply(False, refused), t[1].reply
    waits = (f"`ctl stop --quit` waits it out" if who == "quit" else "`run --restart` waits it out")
    assert len(whys) == 1 and whys[0].startswith(f"{DIALOG_UNKNOWN}; {waits}") and whys[0].endswith(
        f"; {idle_yours(WRONG_1920)}"), whys
    held = f"{DIALOG_UNKNOWN}: {WRONG_1920}"
    reply = t[0].reply
    if who == "quit":
        assert reply.said.startswith(f"not parked: {held}; she's where she was, and nothing watches her until the "
                                     "agent starts again (its next start wants her parked, on this game and map: its "
                                     "guard's once the game is in front and a look has the Lie Detector's pass dialog "
                                     "not up"), reply
    else:
        assert reply.said.startswith(f"not parked: {held}: `run --restart` ends the agent at once, with no park of "
                                     "its own; she's where she was, and the new agent wants her parked, on this game "
                                     "and map: its guard's once the game is in front and nobody plays her, and a look "
                                     "has the Lie Detector's pass dialog not up"), reply
    assert not reply.ok and marker.read()["dialog"] == marker.dialog(GAME) and world.sent == []
    assert len([line for line in sup.said if WRONG_1920 in line and "doesn't park yet" in line or
                f"the game not brought to the front to look at the pass dialog: {WRONG_1920}" in line]) == 1


@pytest.mark.parametrize("fix", ["switched off", "given up"])
def test_no_look_of_the_agents_own_at_full_screen_where_the_window_fix_wont_set_it_right(monkeypatch, desk, states,
                                                                                        fix):
    """The review of a4df5fc1's fixes (agent.care.WindowFeature.kept_size): a full screen client, or one at a size
    with no calibration, was taken for one the window fix sets right once the game is in front, so the agent's own
    3 looks after an idle Lie Detector were made where it never did ([checks] window_size_fix off, lab/settings.toml
    not taken, or the fix given up), each pulling the game over the person's window, its dialog's look never known
    there, `ctl status` and the page at 90 s promising them. Now the window fix's words say the size and why it won't
    set it right, and how to set it back at the game (one Alt+Enter from full screen), so none is made: said in
    HALTED's why (`idle_yours`) and the page (`dialog_page_yours`). Idle, the client full screen (3840x2160: her idle
    build failing, so WAITING), the Lie Detector 1010 to 1040 answered at the game, the game sent behind at 1047 and
    nobody at it after: nothing brought forward."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    _trips(monkeypatch, world)
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    if fix == "switched off":
        paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n", encoding="utf-8")
        why = "[checks] window_size_fix is off"
    else:
        sup.window.fix.gave_up = "2 tries haven't set it right: waiting for the user to set the client back to 1366x768"
        why = "it has given up"
    _plays(world, desk, 1000.5, 1037.0)
    world.lie_detector(1010.0, 1040.0)

    def away():
        world.front = game.front = False
        desk.front, desk.input_at = CONSOLE, world.time()
        sup.foreground(False)
    world.at(1047.0, away)
    whys = []
    world.at(1100.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1200.0)
    words = care.KEPT_WONT.format(size="full screen (3840x2160)", why=why, keys=care.FROM_FULL)
    assert world.fronted == [] and game.plans == [], (fix, world.fronted)
    assert whys == [f"{DIALOG_UNKNOWN}; {idle_yours(words)}"], whys
    assert [p for p in world.pages if p[1] == DIALOG_TITLE] == [(1130.0, DIALOG_TITLE, dialog_page_yours(words), False,
                                                                 "guard")]


def test_a_quits_rule_where_her_idle_hunter_cant_be_built_at_its_size_waits_for_that_too(monkeypatch, desk, states):
    """The review of 8b5753a1: at a client size the window fix won't set right (full screen with the fix switched off
    or given up: agent.care.WindowFeature.kept_size's KEPT_WONT) a `ctl stop --quit` brings nothing forward of its
    own, no look following its bring-forward there, and her idle hunter can't be built there either (WAITING on its
    failed build), so no park comes whoever brings the game forward: `ctl status` said
    QUIT_SIZE's "brought there, she parks once nobody has used the keyboard or mouse for 10 s", and, the game brought in
    by the person with nothing else of the quit's in the way, the at-once rule (QUIT_PARKS). Now its rule says she parks
    once what the agent waits on is over too (QUIT_SIZE_WAITS: her idle build's failure, which setting the client back
    mends), all through. Full screen at 3840x2160, [checks] window_size_fix off, the quit typed at 1001.5 with the game
    behind, the person bringing it to the front at 1008 and leaving it: not parked at 1032, her idle build's words its
    why, paged."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    world.front = game.front = False
    desk.front = CONSOLE
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n", encoding="utf-8")
    world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
    _clicked_in(world, game, desk, sup, 1008.0)
    statuses = []
    for at in (1005.0, 1015.0, 1025.0):
        world.at(at, lambda: statuses.append((sup.snapshot().state, sup.snapshot().why, sup.snapshot().quit)))
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    size = care.KEPT_WONT.format(size="full screen (3840x2160)", why="[checks] window_size_fix is off",
                                 keys=care.FROM_FULL)
    waiting = statuses[0][1]
    assert waiting.startswith(f"her idle hunter not built on map {MAP} (RuntimeError: not calibrated at 3840x2160"), \
        waiting
    rule = QUIT_SIZE_WAITS.format(size=size, waiting=waiting)
    assert QUIT_SIZE_WAITS.format(size="x", waiting="y") == (
        "the agent doesn't bring the game to the front itself (x): brought there, she parks once that's over and "
        "nobody has used the keyboard or mouse for 10 s (y)")
    assert statuses == [(State.WAITING, waiting, f"`ctl stop --quit`: {rule}, within 27 s, then the agent ends"),
                        (State.WAITING, waiting, f"`ctl stop --quit`: {rule}, within 17 s, then the agent ends (not "
                                                 f"yet: {IN_USE})"),
                        (State.WAITING, waiting, f"`ctl stop --quit`: {rule}, within 7 s, then the agent ends")], \
        statuses
    assert world.fronted == [] and went == [] and world.sent == [] and game.plans == []
    assert t[0].reply.said.startswith(f"not parked: {waiting}; she's where she was"), t[0].reply
    assert [p[1] for p in world.pages] == [QUIT_TITLE]


@pytest.mark.parametrize("case", ["minimized", "minimized before a read"])
def test_a_quit_with_the_game_minimized_where_the_window_fix_wont_set_it_right_brings_nothing_forward_again(
        monkeypatch, desk, states, case):
    """The audit of S1J and the review of 994b93f8 (at 1920x1080 then: the wrong resolution now, a quit answered at
    once there): at a client size the pass dialog isn't looked at and nothing of the agent's own sets right (full
    screen with [checks] window_size_fix off: WindowFeature.kept_size's KEPT_WONT), no look follows a bring-forward of
    the agent's own, so a `ctl stop --quit` makes none, and one made for a minimized game whose size wasn't known holds
    her park for good. `ctl stop --quit` typed in a console at 1009.5, taken at 1010, nobody at the game:
    - "minimized" (by the person at 1006, its size read before, as the agent waited on her idle build at it): nothing
      restored; `ctl status` says the rule there (QUIT_SIZE: set back and brought there, she parks by the quiet rule),
      and its end (1040) that the game wasn't brought to the front and the agent doesn't bring it there itself
      (QUIT_SIZE_END), paged;
    - "minimized before a read" (from the agent's start: a wait on the game, its size never read): restored once
      (1010), its size read then, said, and none more; `ctl status` says her park waits for a look that doesn't come at
      that size (FRONT_UNSEEN), and its end her idle build's failure, paged."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    unread = case == "minimized before a read"
    world.front = game.front = not unread
    world.minimized = unread
    desk.front = CONSOLE if unread else TITLE
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n", encoding="utf-8")
    if not unread:
        def away():  # (the person minimizes it and goes to the console: their click)
            world.front = game.front = False
            world.minimized, desk.front, desk.input_at = True, CONSOLE, world.time()
            sup.foreground(False)
        world.at(1006.0, away)
    world.at(1009.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
    statuses = []
    world.at(1015.0, lambda: statuses.append(sup.snapshot().quit))
    t = _run(sup, world, 1100.0, [(1010.0, Stop(quit=True))])
    size = care.KEPT_WONT.format(size="full screen (3840x2160)", why="[checks] window_size_fix is off",
                                 keys=care.FROM_FULL)
    assert QUIT_SIZE.format(size="x") == ("the agent doesn't bring the game to the front itself (x): set back and "
                                          "brought there, she parks once nobody has used the keyboard or mouse for "
                                          "10 s")
    assert QUIT_SIZE_END.format(size="x") == ("the game wasn't set back and brought to the front in its 30 s, and the "
                                              "agent doesn't bring it there itself (x)")
    assert went == [] and world.sent == [] and game.plans == [], went
    assert [p[1] for p in world.pages if p[4] == "guard"] == [QUIT_TITLE], world.pages
    if not unread:
        assert world.fronted == [] and world.minimized, world.fronted
        assert statuses == [f"`ctl stop --quit`: {QUIT_SIZE.format(size=size)}, within 25 s, then the agent ends"], \
            statuses
        assert t[0].reply.said.startswith(f"not parked: {QUIT_SIZE_END.format(size=size)}; she's where she was"), \
            t[0].reply
        return
    held = FRONT_UNSEEN.format(size=size)
    assert world.fronted == [1010.0] and not world.minimized, world.fronted
    assert any(line.endswith(f"its client's size not known while it was minimized: no look at the pass dialog follows "
                             f"there, so none more ({size})") for line in sup.said), _windows(sup)
    assert statuses == [f"`ctl stop --quit`: {held}, within 25 s, then the agent ends"], statuses
    assert t[0].reply.said.startswith(f"not parked: her idle hunter not built on map {MAP} (RuntimeError: not "
                                      "calibrated at 3840x2160 yet"), t[0].reply


@pytest.mark.parametrize("case", ["behind", "minimized before a read", "at 1366x768"])
def test_a_hunts_resume_look_at_the_pass_dialog_isnt_made_at_a_size_its_not_looked_at(monkeypatch, desk, states, case):
    """The review of 8b5753a1: a hunt's resume after a Lie Detector waits for its pass dialog seen gone, and with the
    game behind or minimized (its look not known: its frames unfit) the agent brings the game to the front itself to
    look once nobody has used the keyboard or mouse for 10 s (Supervisor._resume_front). With the client windowed at
    1920x1080 (calibrated then, which the window fix left; the wrong resolution since the owner's answer of 2026-12-01,
    where nothing of the agent's own sets it right), where the perception service looks for the dialog at the game's
    own 1366x768 alone, no look comes: the person back at their own window, sending the game behind again 3 s after
    each, had it pulled over their window 26 times from 1062 to 1387, no loss counted in that wait and no bound on its
    tries, the hunt never resuming. Now, as a quit's look and the agent's own make none there (`_kept_size`), none is
    made: said once in the session's log, and HALTED's why says it with the wrong resolution's words (`idle_yours`). A
    `ctl hunt` until stopped, at 1366x768 (none starts at the wrong resolution: her idle build refused there), its
    client set to 1920x1080 windowed as she hunts (1020), the Lie Detector 1031 to 1050 answered at the game (keys to
    1045), the person back at their window at 1052:
    - "behind": nothing brought forward, no resume;
    - "minimized before a read" (minimized at 1052 instead, its client's size never read: a minimized client isn't its
      own): restored once (1062: 10 s of quiet), its size read then, none after (the person minimizing it again 3 s
      on);
    - "at 1366x768": brought forward once (1062), the dialog seen gone there, the hunt resumes (the rule as it is)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    if case != "at 1366x768":  # (set so in the game's options as she hunts)
        world.at(1020.0, lambda: setattr(game, "area", {"left": 100, "top": 50, "width": 1920, "height": 1080}))
    _trips(monkeypatch, world)
    sessions, logged = [], []

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(made := HuntSession(policy, stack, clock=world, log=logged.append, freeze=False,
                                            again=lambda policy, before: stack(policy)))
        return made
    sup = _heard(world, _fit_agent(monkeypatch, world, game, session_for=session_for), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    monkeypatch.setattr(care.window, "minimized", lambda hwnd: world.minimized)
    _grinds(monkeypatch, world)
    world.lie_detector(1031.0, 1050.0)
    _plays(world, desk, 1031.5, 1045.0)  # (the test answered at the game)
    minimized, sent_behind = case == "minimized before a read", []

    def away():  # (the person back at their own window: Alt+Tab or a minimize, their input, Windows telling it)
        if not world.front:
            return
        world.front = game.front = False
        world.minimized = minimized
        desk.front, desk.input_at = CONSOLE, world.time()
        sent_behind.append(round(world.t, 2))
        sup.foreground(False)
    world.at(1052.0, away)
    world.told.append(lambda front: world.at(world.t + 3.0, away) if front else None)  # (again, 3 s after each)
    whys = []
    world.at(1100.0, lambda: whys.append(sup.snapshot().why))
    _run(sup, world, 1400.0, [(1001.0, Hunt(HuntPolicy(0, None)))])
    if case == "at 1366x768":
        assert world.fronted == [1062.0] and sessions[0].resumes == 1, world.fronted
        return
    assert whys == [f"{RESUME_WAITS}: {DIALOG_UNKNOWN}; {idle_yours(WRONG_1920)}"], whys
    assert world.fronted == ([pytest.approx(1062.0, abs=0.3)] if minimized else []), world.fronted
    assert sent_behind == ([1052.0, pytest.approx(1065.0, abs=0.3)] if minimized else [1052.0]), sent_behind
    assert sessions[0].resumes == 0 and _seq(states)[-1] == "halted (lie detector)", _seq(states)
    refused = [line for line in logged if line.startswith("session: the game not brought to the front to look")]
    assert refused == [f"session: the game not brought to the front to look at the Lie Detector's pass dialog "
                       f"({WRONG_1920})"], refused
    assert not [s for s in world.sent if s[0] > 1050.0], world.sent
    if not minimized:  # (its size known all through: no word of the game brought back after the keyboard's quiet)
        assert not [line for line in logged if "brought back then" in line], logged


# (Supervisor.park_unseen: the hold on her parks lifted, a look since the agent's start having the dialog not up)
LOOKED_NOT_UP = ("agent: a look has had the Lie Detector's pass dialog not up since the agent's start: her "
                 "parks aren't held for it any more")



@pytest.mark.parametrize("case", ["at 1366x768", "at the wrong resolution", "seen up"])
def test_a_park_kept_with_its_pass_dialog_not_seen_gone_waits_at_the_next_start_for_a_look(monkeypatch, desk, states,
                                                                                         case):
    """The audit of S1J: a quit's or a restart's Lie Detector pass dialog's bound keeps the park after it for the next
    start (or the new agent) with that dialog not seen gone said (the crash marker's `dialog`, marker.UNSEEN):
    one rule wherever her retreat got her, where it had been made at the next start blind to the dialog where her
    retreat fell short, and none kept where it got her there with someone's input since. The next start's guard holds
    it till a look since that start has the dialog not up (Supervisor.park_unseen: one made with the game in front at
    its own 1366x768 alone), its "She can't park yet" saying why (KEPT_UNSEEN), then parks her by its own rules:
    - "at 1366x768": the game in front, the dialog's look not up from 1003: parked then;
    - "at the wrong resolution" (windowed at 1920x1080: the owner's answer of 2026-12-01): no look comes, nor her idle
      hunter (no guard's pass: no park, and no "She can't park yet"): held, the words naming the wrong resolution,
      whatever park is wanted since, or none (the dialog's hold, not that park's: the review of 994b93f8 found it
      dropped with the park it was kept on); set to 1366x768 at the game (1200), she's built, the look has the dialog
      not up, and she's parked then;
    - "seen up": the dialog seen up as the agent starts, closed at 1100: held by it, then parked."""
    world = desk.world = World()
    size = (1920, 1080) if case == "at the wrong resolution" else (1366, 768)
    game = _game(monkeypatch, world, size=size)
    if size == (1366, 768):
        game.area = dict(BACK)
    went = _trips(monkeypatch, world)
    previous = {"pid": 1, "clean": True, "state": "waiting", "map": MAP,
                "wanted": marker.wanted(WantedPark("after the Lie Detector", False, EPOCH + 900.0, "lie detector"),
                                        GAME), "dialog": marker.dialog(GAME)}
    assert previous["dialog"]["seen"] == marker.UNSEEN and marker.unseen(previous, lambda: GAME)
    sup = _fit_agent(monkeypatch, world, game, previous=previous)
    _dialog_at_its_own_size(world, game, sup)
    made = sup.build

    def build(map_id):
        hunter = made(map_id)
        area = game.client_rect(1)
        hunter.senses.eyes.geo.client = (area["width"], area["height"])
        return hunter
    sup.build = build
    if case == "seen up":
        world.dialog, world.dialog_since = True, 990.0
        world.pass_dialog(1100.0, False)
    else:
        world.dialog, world.dialog_since = None, None
        if size == (1366, 768):
            world.pass_dialog(1003.0, False)
        else:  # (set to 1366x768 in the game's options)
            world.at(1200.0, lambda: setattr(game, "area", dict(BACK)))
            world.pass_dialog(1200.0, False)
    held = []
    world.at(1100.0, lambda: held.append((sup.snapshot().state, sup.wanted_park is not None, sup.park_unseen())))
    _run(sup, world, 1300.0)
    starts = [line for line in sup.said if line.startswith("agent: the park the agent before still wanted")]
    assert starts == [f"agent: the park the agent before still wanted as it ended (after the Lie Detector): a park "
                      f"wanted, the guard's once the game is in front {KEPT_WHEN}"], starts
    waits = [p[2] for p in world.pages if p[1] == "She can't park yet"]
    if case == "at the wrong resolution":
        assert held == [(State.WAITING, True, f"{KEPT_UNSEEN}: {WRONG_1920}")], held
        assert not [w for w in went if w[0] < 1200.0] and not [s for s in world.sent if s[0] < 1200.0], went
        assert [p[1] for p in world.pages if p[4] == "resolution"] == [care.RESOLUTION_TITLE], world.pages
        assert [w[2:4] for w in went] == [("park", "there")] and LOOKED_NOT_UP in sup.said, went
        assert waits == [] and _seq(states) == ["waiting", "idle", "parking", "idle"], (waits, _seq(states))
        return
    assert len(waits) == 1, (case, waits)  # (once an episode)
    assert [w[2:4] for w in went] == [("park", "there")], (case, went)
    assert went[0][0] >= (1100.0 if case == "seen up" else 1003.0), went
    if case == "at 1366x768":
        assert waits[0].endswith(f"; {KEPT_UNSEEN}: she parks once it's put right"), waits
        assert LOOKED_NOT_UP in sup.said
    else:
        assert "the Lie Detector's pass dialog is up (nothing moves her with it up)" in waits[0], waits


@pytest.mark.parametrize("end", ["in its pass dialog's wait", "with its alarm up"])
def test_a_park_kept_as_the_agent_ends_halted_on_a_lie_detector_waits_at_the_next_start_for_a_look(monkeypatch, desk,
                                                                                                   states, end):
    """The review of 8b5753a1: a park kept for the next start was held there for a look at the Lie Detector's pass
    dialog (marker.UNSEEN: Supervisor.park_unseen) only where it was kept at a quit's or a restart's bound, or at the
    agent's end in a hunt's wait on it. The agent's plain end (Ctrl+C, its console's close) while halted on an idle Lie
    Detector whose cycle wasn't over kept the park her short retreat left wanted with nothing said of that dialog: at
    1920x1080 windowed (calibrated then: no look came there, nor the Violetta watcher's OK click) the next start's
    guard made it at once into the dialog still up, 8 plans sent ("Parking her", "She's parked"). Now any park kept
    while the agent is halted on a Lie Detector's cycle is kept so (`_kept_unseen`), and the next start holds every
    park of hers for a look, as after a quit's bound. Idle at 1366x768, the Lie Detector 1010 to 1040 answered at the
    game, her retreat from it short, its pass dialog up from 1038, never closed (nobody clicking its OK here):
    - "in its pass dialog's wait": the agent's end at 1100, halted on it;
    - "with its alarm up": the agent's end at 1030, its alarm up (cleared by `clear-alarm` before the next start).
    The next start (its end clean, the same game and map), the dialog up still, its look not known (the perception
    service's look failing, say): nothing sent, the guard's "She can't park yet" with KEPT_UNSEEN, the park still
    wanted."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    world, game, sup, went = _sized_quit(monkeypatch, desk, (1366, 768))
    world.front = game.front = True  # (in front through the Lie Detector: answered at the game)
    desk.front = TITLE
    _plays(world, desk, 1012.0, 1037.0)
    world.lie_detector(1010.0, 1040.0)
    world.pass_dialog(1038.0, True)  # (up in truth, never closed)
    _run(sup, world, 1100.0 if end == "in its pass dialog's wait" else 1030.0)  # (the agent's end then: Ctrl+C)
    assert [(w[2], w[3]) for w in went] == [("lie_detector", "not there")], went
    assert _seq(states)[-1] == "halted (lie detector)", _seq(states)
    kept = marker.read()
    assert (kept["wanted"]["why"], kept["wanted"]["by"]) == ("not parked: too late", "lie detector"), kept["wanted"]
    assert kept["dialog"] == marker.dialog(GAME) and marker.unseen(kept, lambda: GAME), kept
    previous = dict(kept, clean=True)  # (agent.main writes `clean` at its end)
    world, game, nxt, went = _sized_quit(monkeypatch, desk, (1366, 768), previous=previous)
    world.front = game.front = True
    desk.front, desk.input_at = TITLE, None  # (nobody at the PC)
    world.dialog, world.dialog_since = None, None  # (up in truth still, its look not known)
    _run(nxt, world, 1060.0)
    starts = [line for line in nxt.said if line.startswith("agent: the park the agent before still wanted")]
    assert starts == ["agent: the park the agent before still wanted as it ended (not parked: too late): a park "
                      f"wanted, the guard's once the game is in front {KEPT_WHEN}"], starts
    assert went == [] and world.sent == [] and nxt.wanted_park is not None, went
    waits = [p[2] for p in world.pages if p[1] == "She can't park yet"]
    assert len(waits) == 1 and f"; {KEPT_UNSEEN}: she parks once it's put right" in waits[0], waits
    assert nxt.park_unseen() == KEPT_UNSEEN


@pytest.mark.parametrize("case", ["her retreat there", "her retreat there, another map next",
                                  "her retreat short, another map next", "a hard stop before its end"])
def test_a_pass_dialog_not_seen_gone_as_the_agent_ends_holds_the_next_starts_parks_whatever_park_is_kept(
        monkeypatch, desk, states, case):
    """The audit of run J: the next start's hold on a Lie Detector's pass dialog the agent before ended with not seen
    gone (Supervisor.park_unseen, KEPT_UNSEEN) was kept inside a kept park alone (the crash marker's `wanted`), so it
    was lost where no park was wanted (the agent's plain end in an idle Lie Detector's pass dialog's wait, her retreat
    from it there) and where the next start watched another map (marker.carried dropping the park, the hold with it).
    Now the dialog is kept apart from any park (the marker's `dialog`, marker.UNSEEN, with the game's process), and the
    next start on that same process reads it whatever its map and whether a park is kept (marker.unseen). Idle at
    1366x768, the game in front, the Lie Detector 1010 to 1040 answered at the game, its pass dialog up from 1038 and
    never closed (nobody clicking its OK here), the agent's end at 1100 (Ctrl+C), halted in that dialog's wait:
    - "her retreat there" (a safe platform: no park wanted after it): no park kept, the dialog kept;
    - "her retreat there, another map next": the same, the next start watching another map;
    - "her retreat short, another map next": the park her short retreat left wanted kept, dropped by the next start on
      another map (she may be on another), the dialog's hold kept all the same;
    - "a hard stop before its end" (`ctl stop --now` at 1090): none kept (owner question 73).
    The next start (its end clean, the same game), the dialog up still, its look not known till 1020 (the perception
    service's look failing, say), then not up, nobody at the PC: a `ctl park` (1002) is told why, nothing sent, a park
    wanted, the guard's once a look has had that dialog not up (KEPT_ONCE); a `ctl stop --quit` (1005), the game in
    front, has her park held till that look (1020), then made, ok. After the hard stop, the `ctl park` parks her at
    once."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
    world, game, sup, _ = _sized_quit(monkeypatch, desk, (1366, 768))
    there = case.startswith("her retreat there")
    went = _trips(monkeypatch, world, there=("park", "stop", "lie_detector") if there else ("park", "stop"))
    world.front = game.front = True  # (in front through the Lie Detector: answered at the game)
    desk.front = TITLE
    _plays(world, desk, 1012.0, 1037.0)
    world.lie_detector(1010.0, 1040.0)
    world.pass_dialog(1038.0, True)  # (up in truth, never closed)
    hard = case == "a hard stop before its end"
    _run(sup, world, 1100.0, [(1090.0, Stop(now=True))] if hard else [])  # (the agent's end then: Ctrl+C)
    assert [(w[2], w[3]) for w in went] == [("lie_detector", "there" if there else "not there")], went
    kept = marker.read()
    if hard:
        assert _seq(states)[-1] == "halted (stopped)" and kept["wanted"] is None and kept["dialog"] is None, kept
    else:
        assert _seq(states)[-1] == "halted (lie detector)", _seq(states)
        assert kept["dialog"] == marker.dialog(GAME), kept  # (apart from any park: none if her retreat got her there)
        assert (kept["wanted"] is None) == there and "dialog" not in (kept["wanted"] or {}), kept["wanted"]
    previous = dict(kept, clean=True)  # (agent.main writes `clean` at its end)
    world, game, nxt, went = _sized_quit(monkeypatch, desk, (1366, 768), previous=previous)
    if case.endswith("another map next"):
        nxt.map_id = OTHER_MAP
    world.front = game.front = True
    desk.front, desk.input_at = TITLE, None  # (nobody at the PC)
    world.dialog, world.dialog_since = None, None  # (up in truth still, its look not known)
    world.pass_dialog(1020.0, False)  # (closed meanwhile, its look made then)
    posts = [(1002.0, Park())] + ([] if hard else [(1005.0, Stop(quit=True))])
    t = _run(nxt, world, 1060.0, posts)
    if hard:
        assert t[0].reply.ok and [(w[2], w[3]) for w in went] == [("park", "there")], (t[0].reply, went)
        assert went[0][0] < 1002.5 and f"agent: {UNSEEN_START}" not in nxt.said, went
        return
    assert UNSEEN_START == ("the Lie Detector's pass dialog wasn't seen gone as the agent before ended: every park of "
                            "hers waits till a look has it not up (a look made with the game in front at its own "
                            "1366x768 alone)")
    assert f"agent: {UNSEEN_START}" in nxt.said
    held = f"{KEPT_UNSEEN}: nothing sent; a park wanted, the guard's {KEPT_ONCE}"
    assert t[0].reply == Reply(False, held), t[0].reply
    assert t[1].reply == Reply(True, WENT.said()) and [(w[2], w[3]) for w in went] == [("park", "there")], went
    assert 1020.0 <= went[0][0] <= 1020.5, went  # (held till the look at 1020, then made at once)
    assert not [s for s in world.sent if s[0] < 1020.0] and LOOKED_NOT_UP in nxt.said
    if case == "her retreat short, another map next":  # (the park kept dropped for another map, the hold not)
        assert any(line.startswith("agent: the park the agent before still wanted as it ended isn't wanted now: the "
                                   f"agent before watched map {MAP}, this one map {OTHER_MAP}") for line in nxt.said)


def _kept_unseen() -> dict:
    """The crash marker of an agent that ended cleanly keeping its park after a Lie Detector with that Lie Detector's
    pass dialog not seen gone (a quit's or a restart's bound: its `dialog`, marker.UNSEEN), on this game and map."""
    wanted = marker.wanted(WantedPark("after the Lie Detector", False, EPOCH + 900.0, "lie detector"), GAME)
    return {"pid": 1, "clean": True, "state": "halted", "halt": "lie detector", "map": MAP, "wanted": wanted,
            "dialog": marker.dialog(GAME)}


@pytest.mark.parametrize("case", ["at the wrong resolution, behind",
                                  "at the wrong resolution, in front (a phone's quit)", "at 1366x768"])
def test_a_next_starts_quit_waits_on_the_pass_dialog_its_kept_park_was_kept_with(monkeypatch, desk, states, case):
    """The review of 994b93f8: a park the agent before kept with its Lie Detector's pass dialog not seen gone (the
    audit of S1J) held the next start's guard alone (Supervisor.park_unseen): that start's `ctl stop --quit` made the
    same park into the dialog, at 1920x1080 windowed (calibrated then) where no look comes. Typed in the console with
    the game behind, nothing of the agent's own brought it forward, the person brought it in as told (1008), and she
    parked 10 s on; with the game in front already (a phone's quit), at once. Now every park of hers waits on that
    dialog (`_park_held`); and at the wrong resolution (1920x1080 windowed: the owner's answer of 2026-12-01) the quit
    is answered at once, not parked, in its words, nothing brought forward or sent (her idle build refused there), the
    park kept for the next start with that dialog not seen gone still (KEPT_WHEN, marker.UNSEEN), the dialog up in
    truth all through. At 1366x768 (the game behind: brought to the front at once, the look follows, the dialog not up)
    she parks, the hold lifted, said."""
    size = (1366, 768) if case == "at 1366x768" else (1920, 1080)
    world, game, sup, went = _sized_quit(monkeypatch, desk, size, previous=_kept_unseen())
    if case.endswith("in front (a phone's quit)"):
        world.front = game.front = True
        desk.front = TITLE
    else:
        world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
    if size == (1920, 1080):
        world.dialog, world.dialog_since = True, 990.0  # (up in truth all through: left up, never closed)
        _clicked_in(world, game, desk, sup, 1008.0)  # (no matter: answered by then)
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    if case == "at 1366x768":
        assert world.fronted == [1002.0] and t[0].reply == Reply(True, WENT.said()), t[0].reply
        assert [(w[0], w[2], w[3]) for w in went] == [(1002.25, "park", "there")]
        assert LOOKED_NOT_UP in sup.said
        return
    assert answered == [(1002.0, False)] and world.fronted == [] and went == [] and world.sent == [], world.fronted
    assert t[0].reply == Reply(False, f"not parked: {WRONG_1920}; she's where she was, and nothing watches her until "
                                      "the agent starts again (its next start wants her parked, on this game and map: "
                                      f"its guard's once the game is in front {KEPT_WHEN})"), t[0].reply
    assert marker.read()["dialog"] == marker.dialog(GAME) and sup.park_unseen() == f"{KEPT_UNSEEN}: {WRONG_1920}"


@pytest.mark.parametrize("case", ["ctl park", "ctl stop", "played by hand, then ctl park", "a park asked"])
def test_every_park_of_hers_waits_on_the_pass_dialog_a_park_was_kept_with_whatever_is_wanted_since(monkeypatch, desk,
                                                                                                states, case):
    """The review of 994b93f8: the next start's hold on a park the agent before kept with its Lie Detector's pass
    dialog not seen gone (Supervisor.park_unseen) held the guard's park alone, and was dropped as soon as the park
    wanted changed (the `wanted_park` setter): a `ctl park` from a phone at 1920x1080 windowed (calibrated then, no
    look coming there) parked her into the dialog, and its outcome (short: the dialog up) dropped the hold, the guard's
    own three parks following into it ("Parking her", "She can't park"), 32 plans in all; someone playing her by hand
    had the guard's note done drop it too. Now the hold is the dialog's, kept through any park wanted, a park's outcome
    and the guard's note done, and every park of hers asks it: the game in front at 1366x768, its look not known all
    through (the perception service's look failing, say), nobody at the PC but as said, the dialog up in truth all
    through, no park of hers getting her there: a `ctl park` (1002) or a `ctl stop` (1002) is told why with nothing
    sent, a park wanted, the guard's once a look has had that dialog not up (KEPT_ONCE; `ctl stop` ok, no hunt being
    run); played by hand at the game (1003 to 1006: the guard's note done, no park wanted since), still held, and a
    `ctl park` (1020) told so; a park asked of the loop (1002: Supervisor.request_park, as the guard's start_park asks
    one, here not the guard's), none made, blocked so, the park wanted kept as it was. No park plan sent all through,
    the guard's "She can't park yet" once."""
    world, game, sup, went = _sized_quit(monkeypatch, desk, (1366, 768), previous=_kept_unseen())
    world.front = game.front = True
    desk.front = TITLE
    world.dialog, world.dialog_since = None, None  # (up in truth all through, its look not known)
    by_hand = case.startswith("played")
    if by_hand:
        _plays(world, desk, 1003.0, 1006.0)
    flags = []
    world.at(1015.0, lambda: flags.append((sup.wanted_park, sup.park_unseen())))
    asked = case == "a park asked"
    if asked:
        world.at(1002.0, lambda: sup.request_park("a test"))
    posts = [] if asked else [(1020.0 if by_hand else 1002.0, Stop() if case == "ctl stop" else Park())]
    t = _run(sup, world, 1300.0, posts)
    held = KEPT_UNSEEN
    wanted = f"a park wanted, the guard's {KEPT_ONCE}"
    assert KEPT_ONCE == "once a look has had that dialog not up"
    if asked:  # (none made: blocked so, the park wanted it was asked on kept as it was)
        assert went == [] and world.sent == [], went
        assert sup.last_outcome.outcome == f"blocked: {held}" and sup.last_outcome.by == "a test"
        assert f"agent: the park a test asked for not made ({held})" in sup.said
        assert sup.wanted_park.why == "after the Lie Detector" and sup.park_unseen() == held
        return
    assert t[0].reply == (Reply(True, f"no hunt is running; {held}: nothing sent; {wanted}") if case == "ctl stop" else
                          Reply(False, f"{held}: nothing sent; {wanted}")), t[0].reply
    assert went == [] and world.sent == [], went  # (no park of hers at all: the guard's after it among them)
    assert sup.park_unseen() == held
    assert [p[1] for p in world.pages if p[4] in ("guard", "park")] == ["She can't park yet"], world.pages
    if by_hand:  # (the guard's note done for her played by hand: no park wanted then, the hold kept all the same; the
        assert flags == [(None, held)], flags  # `ctl park`'s park wanted done so again, played within HAND_S)
        assert sup.wanted_park is None
    else:
        assert sup.wanted_park.why == "after the Lie Detector"  # (the one kept, as it was)


@pytest.mark.parametrize("when", ["between hunts", "as the quit brings the game forward"])
def test_full_screen_after_her_idle_hunter_was_built_drops_it_so_the_window_fix_sets_it_right_and_she_parks(
        monkeypatch, desk, states, when):
    """The call stated with the owner's answer of 2026-12-01 (i): her idle hunter built at 1366x768, the client then
    full screen (the window fix on). Her idle hunter had stayed built for 1366x768 (PetFeature's `resized` rebuilt it
    only at another calibrated size windowed), the agent IDLE, so the window fix never ticked (it does for her failed
    idle build alone), and a quit with the game behind brought it to the front again and again and never parked her:
    the look at the Lie Detector's pass dialog its park waits for after the agent's own bring-forward never comes at
    full screen (the audit of S1J's last review, care.py:1269). Now she's dropped as the client leaves her eyes' size
    (WindowFeature.misfit, Supervisor._refit: each tick, IDLE or WAITING, a quit's wait among it), her build fails
    there, the agent waits on it and the window fix sets it right by its own gate (one Alt+Enter from full screen),
    she's built again, and the look and her park follow:
    - "between hunts": the client full screen at 1005 by nobody's input, the game left in front: dropped then, its one
      Alt+Enter (1010: STEADY_S from the fix's tick at 1005), built again; a phone's `ctl stop --quit` at 1030, she
      parks at once (nobody's input for 10 s: the Alt+Enter's keys the agent's own), ok;
    - "as the quit brings the game forward": `ctl stop --quit` typed in a console at 1001.5, taken at 1002, the game
      behind, which comes back full screen as the agent brings it to the front (as an exclusive full screen game does):
      dropped in the quit's wait, the fix's one Alt+Enter by its gate (1015: the quit's own return held BACK_S alone,
      then STEADY_S), built again, the look since the bring-forward has no pass dialog up, and she parks within the
      quit's 30 s, ok."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    game.area = dict(BACK)
    went = _trips(monkeypatch, world)
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    _dialog_at_its_own_size(world, game, sup)
    world.dialog, world.dialog_since = False, 990.0  # (no pass dialog up: seen so at its own size)
    game.after_plan = lambda: (setattr(desk, "input_at", world.time()),  # (the player's keys: Windows' last input,
                               _ran(world, "103000_alt_enter_0a1b2c3d: ok"))  # and its log's line, as it writes one)
    between = when == "between hunts"
    if between:
        world.at(1005.0, lambda: setattr(game, "area", dict(MONITOR)))
        posts = [(1030.0, Stop(quit=True))]
    else:
        world.front = game.front = False  # (the console the quit is typed in)
        desk.front = CONSOLE
        world.at(1001.5, lambda: setattr(desk, "input_at", world.time()))  # (the command typed: Enter)
        world.told.append(lambda front: setattr(game, "area", dict(MONITOR)) if front and not game.plans else None)
        posts = [(1002.0, Stop(quit=True))]
    t = _run(sup, world, 1100.0, posts)
    taken = posts[0][0]
    drop = ("agent: her idle hunter to be built again: the game's client is full screen (3840x2160) now, not her "
            "eyes' 1366x768")
    built = f"agent: her idle hunter built on map {MAP}"
    assert sup.said.count(drop) == 1 and sup.said.count(built) == 2, _windows(sup)
    presses = [round(p["t"], 2) for p in game.plans]
    assert presses == [1010.0 if between else 1015.0] and game.area == BACK, _windows(sup)
    assert all(p["focus"] is False for p in game.plans) and sup.fronted == []
    assert t[0].reply == Reply(True, WENT.said()) and [w[2:4] for w in went] == [("park", "there")], t[0].reply
    assert presses[0] < went[0][0] < taken + QUIT_WAIT_S and world.pages == [], (went, world.pages)
    if between:
        assert went[0][0] == pytest.approx(taken, abs=0.3) and world.fronted == [], went
    else:
        assert world.fronted == [1002.0], world.fronted


@pytest.mark.parametrize("then", ["left in front", "then sent behind"])
def test_a_quits_park_after_the_window_fixs_alt_enter_takes_its_keys_for_the_agents_own(monkeypatch, desk, states,
                                                                                          then):
    """`ctl stop --quit` from a script (1002) with the client full screen (her idle build failing), the game in front
    and nobody at the PC for days: her park goes by the quiet rule (the game in front already, not by the agent's own
    bring-forward: the owner's answer (b) of 2026-11-24's third round, which answer 3 of 2026-11-25 doesn't reach). The
    window fix's one Alt+Enter (1010, by its own gate: in front, nobody playing her), Windows' last input since, sets
    the client right and her idle hunter is built at once; the quiet rule takes those keys for the agent's own, not
    someone's (`_Quiet`'s `keys`, the window fix's `pressed_at`), and she parks at once after the build, ok, nobody
    paged, not 10 s after them. "then sent behind": the game sent behind with nobody's input as she's built (a window
    come up by itself as the client left full screen): the agent brings it back to the front itself at once, and she
    parks, ok (it had waited first for 10 s of nobody's input, those keys among it unless taken for the agent's own: the
    review of dae952ff found it past the wait's end, not parked)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    sup = _heard(world, _fit_agent(monkeypatch, world, game), desk, game)
    game.after_plan = lambda: (setattr(desk, "input_at", world.time()),  # (the player's keys: Windows' last input,
                               _ran(world, "103000_alt_enter_0a1b2c3d: ok"))  # and its log's line, as it writes one)
    real, behind = sup.build, []

    def build(map_id):  # (her idle hunter built: then, "then sent behind", the game sent behind by nobody's input)
        hunter = real(map_id)
        behind.append(round(world.t, 2))
        if then == "then sent behind":
            world.front = game.front = False
            desk.front = CONSOLE
            sup.foreground(False)
        return hunter
    sup.build = build
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    assert [round(p["t"], 2) for p in game.plans] == [1010.0] and len(behind) == 1 and behind[0] < 1013.0, _windows(sup)
    assert sup._own_keys_at == pytest.approx(1010.0, abs=0.5) and sup.fronted == []
    assert t[0].reply == Reply(True, WENT.said()) and [w[2:4] for w in went] == [("park", "there")]
    assert went[0][0] - behind[0] <= 0.5 and world.pages == []  # (at once after the build: not 10 s after the keys)
    if then == "then sent behind":
        assert len(world.fronted) == 1 and 0.0 <= world.fronted[0] - behind[0] <= 0.5 and world.fronted[0] <= went[0][0]
        return
    assert world.fronted == []


def _quit_answers(monkeypatch, world: World) -> list:
    """When each `ctl stop --quit` was answered, and whether the Lie Detector's alarm was up then: (t, up)."""
    answered, real = [], Supervisor._quit_answer

    def answer(self, tickets, reply, *a, **k):
        answered.append((round(world.t, 2), world.alarm is not None))
        return real(self, tickets, reply, *a, **k)
    monkeypatch.setattr(Supervisor, "_quit_answer", answer)
    return answered


@pytest.mark.parametrize("came", ["the Lie Detector", "ctl stop --now"])
def test_what_comes_in_the_window_fixs_try_across_a_quits_minute_is_the_next_ticks(monkeypatch, desk, states, came):
    """The review of ce2e65da: full screen, the game deaf to its first Alt+Enter (pressed again CHANGE_S on; windowed
    then, Alt+Enter twice FULL_HOLD_S apart), `ctl stop --quit` at 1002 with the game behind (Windows telling nothing of
    the foreground's changes: nothing of the agent's brings it forward), the game brought to the front at 1013 by the
    person and left alone: the window fix's try begins within the quit's wait (1030) and runs past its end (1032). The
    Lie Detector's alarm come in it (1032.5: the key player's watchdog): the try ends at its gate's next check (no
    second Alt+Enter), and the quit isn't answered with
    the alarm up: halted on it and waited out (the owner's answer 1 of 2026-11-24), nothing sent meanwhile; from its
    clear (1200) and settle, its wait again, and with the client set back to 1366x768 by hand meanwhile, she parks, ok.
    It had been answered "not parked" with the alarm up, the agent ended with it. A hard stop then (`ctl stop --now`):
    the quit answered by it, stopped, not by its wait's end."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    game.deaf = True  # (till set right by hand)
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    world.front = game.front = False  # (the console the quit is typed in)
    _front(world, game, desk, 1013.0, True)  # (the person clicks the game, then leaves it alone)
    hard = []

    def after():
        if len(game.plans) == 1:  # (2.5 s into its wait for the window to change after the first Alt+Enter)
            if came == "the Lie Detector":
                world.lie_detector(world.t + 2.5, 1200.0)
            else:
                world.at(world.t + 2.5, lambda: hard.append(sup.submit(Stop(now=True))))
    game.after_plan = after
    world.at(1150.0, lambda: setattr(game, "area", dict(BACK)))  # (set right by hand while it's up)
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1400.0, [(1002.0, Stop(quit=True))])
    assert [round(p["t"], 2) for p in game.plans] == [1030.0], _windows(sup)
    if came == "ctl stop --now":
        assert t[0].reply == Reply(False, "not parked: stopped by ctl stop --now: every plan cut; she's where she was, "
                                          "and nothing watches her until the agent starts again")
        assert _seq(states) == ["waiting", "halted (stopped)"] and went == [] and world.sent == []
        assert len(answered) == 1 and 1032.5 <= answered[0][0] <= 1039.0 and hard[0].reply.ok  # (its try's end)
        return
    assert _seq(states)[:2] == ["waiting", "halted (lie detector)"] and world.alarm is None
    assert len(answered) == 1 and answered[0][0] > 1200.0 and not answered[0][1]
    assert t[0].reply == Reply(True, WENT.said()) and [w[2:4] for w in went] == [("park", "there")]
    assert not [s for s in world.sent if s[0] < 1200.0]


def test_no_window_fix_try_begins_once_a_quits_minute_is_over(monkeypatch, desk, states):
    """The review of ce2e65da: `ctl stop --quit` at 1005 with the game behind (nothing of the agent's bringing it
    forward: Windows telling nothing of the foreground's changes), the game brought to the front by the person at 1018
    and left alone: the window fix's gate would let its try begin at 1035, the quit's wait's end. None begins once that
    wait is over: no Alt+Enter at or after it, the quit answered then, not parked, her failed build's words, the agent's
    end next. Its Alt+Enter had gone at that end, with no park after it."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    world.front = game.front = False
    _front(world, game, desk, 1018.0, True)
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1200.0, [(1005.0, Stop(quit=True))])
    assert game.plans == [] and went == [] and world.sent == [] and answered == [(1035.0, False)], _windows(sup)
    assert t[0].reply.said.startswith(f"not parked: her idle hunter not built on map {MAP} (RuntimeError: not "
                                      "calibrated at")


@pytest.mark.parametrize("cmd", ["ctl stop", "ctl park"])
def test_a_stop_or_park_posted_in_the_window_fixs_try_in_a_quits_wait_ends_it_as_between_hunts(monkeypatch, desk,
                                                                                                 states, cmd):
    """The review of ce2e65da: full screen, the game deaf to the first Alt+Enter (pressed again CHANGE_S on; windowed
    then, Alt+Enter twice), `ctl stop --quit` at 1002 with the game behind (nothing of the agent's bringing it forward:
    Windows telling nothing of the foreground's changes), the game brought to the front at 1003 by the person and left
    alone: the window fix's try in the quit's wait, its first Alt+Enter at 1020. A plain
    `ctl stop` or `ctl park` posted as it's played (a script, the game left in front), which waits with the quit and is
    answered with it, ends the try at its gate's next check as it does between hunts (Supervisor.command_waiting: no
    second Alt+Enter, the try's line ending with why; test_a_stop_a_command_posted_the_alarm_the_game_behind_or_her_
    input_ends_the_window_fixs_try), and none begins after it in that wait (the loop never takes it): the client left
    full screen, never brought forward, no park, nothing sent, the quit and it answered not parked at the wait's end
    (1032). Its second Alt+Enter had gone, and the quit parked her."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    game.deaf = True
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    world.front = game.front = False
    _front(world, game, desk, 1003.0, True)
    posted = []

    def after():
        if len(game.plans) == 1 and not posted:
            posted.append(sup.submit(Park() if cmd == "ctl park" else Stop()))
    game.after_plan = after
    answered = _quit_answers(monkeypatch, world)
    t = _run(sup, world, 1100.0, [(1002.0, Stop(quit=True))])
    why = f"a `{cmd}` waits with `ctl stop --quit`"
    assert [p["events"] for p in game.plans] == ALT and game.plans[0]["t"] == pytest.approx(1020.0), _windows(sup)
    assert game.area == MONITOR and sup.fronted == [] and went == [] and world.sent == []
    assert any(line.startswith("  the client is 3840x2160 (full screen), not 1366x768 (Alt+Enter 1 time")
               and line.endswith(f": {why}") for line in sup.said), _windows(sup)
    assert f"window: no Alt+Enter: {why}" in sup.said and len(answered) == 1 and 1032.0 <= answered[0][0] <= 1032.5
    assert posted[0].reply == t[0].reply and t[0].reply.said.startswith(f"not parked: her idle hunter not built on map "
                                                                         f"{MAP} (RuntimeError: not calibrated at "
                                                                         "3840x2160 yet")


NO_TRY = {"behind": care.NOT_IN_FRONT,
          "played": "someone's playing her",
          "not known": NOT_KNOWN,
          "switch off": "[checks] window_size_fix is off",
          "player down": "the player isn't running"}


@pytest.mark.parametrize("case", [*NO_TRY, "switch unreadable"])
def test_no_alt_enter_between_hunts_but_with_the_game_in_front_and_nobody_playing_her(monkeypatch, desk, states,
                                                                                         case):
    """The window fix's gate (FixGate.why_not), before a try: another window in front (nothing brings the game forward
    between hunts); her keys every 2 s; Windows not telling her input; [checks] window_size_fix off, or off in a
    lab/settings.toml with a TOML error (gamelab.settings.current keeps the last good, its default on: read fail
    closed); the player down. In each: no plan, the game never brought forward, no viewer made, its why said once (and
    in `ctl status`'s `care.window`), the agent waiting."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    if case == "behind":
        world.front = game.front = False
    elif case == "played":
        for t in [999.5, *range(1001, 1060, 2)]:
            world.at(float(t), lambda: setattr(desk, "input_at", world.time()))
    elif case == "not known":
        monkeypatch.setattr(g.window, "last_input_age", lambda: None)
    elif case == "switch off":
        paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n", encoding="utf-8")
    elif case == "switch unreadable":  # (settings.current keeps its defaults: the switch would read on)
        paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\nloot = = true\n", encoding="utf-8")
    elif case == "player down":
        world.up = None
    sup = _fit_agent(monkeypatch, world, game)
    _run(sup, world, 1060.0)
    assert game.plans == [] and sup.fronted == [] and sup.views == [], (case, _windows(sup))
    said = [line for line in sup.said if line.startswith("window: no Alt+Enter: ")]
    if case == "switch unreadable":
        assert len(said) == 1 and said[0].startswith("window: no Alt+Enter: lab/settings.toml can't be taken (")
        assert said[0].endswith("): [checks] window_size_fix taken as off")
    else:
        assert said.count(f"window: no Alt+Enter: {NO_TRY[case]}") == 1, (case, said)
        assert sup.window.status()["why_not"] == NO_TRY[case]
    assert _seq(states) == ["waiting"] and world.sent == []


COME_BACK = ["back and playing", "a glance then back and playing", "restored and playing", "unlocked and playing",
             "back and left alone", "a glance then back and left alone", "restored and left alone"]


@pytest.mark.parametrize("case", COME_BACK)
def test_no_alt_enter_on_a_person_come_back_to_the_game_till_the_guards_hold_and_steady_s_after(monkeypatch, desk,
                                                                                                  states, case):
    """The person's keys within BACK_S of the game's return aren't told from the click or Alt+Tab that brought it (the
    guard's check says nobody plays her then): no try till twice BACK_S after it (the guard's own hold of a park), and
    STEADY_S afresh after anything that held it off. The game behind from the start; sent behind at 1007, the fix's
    STEADY_S begun at 1005; minimized from 1007; or the desktop locked from 1007; back at 1100 (a click). Back and
    playing (keys every 0.5 s from 1100.2): no Alt+Enter at all. Back and left alone: one Alt+Enter at 1115.0 (the
    hold till 1110, then STEADY_S afresh: none at 1105, on the person, nor at 1110, STEADY_S carried from 1005)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    sup = _fit_agent(monkeypatch, world, game)
    if case.startswith("back and"):
        world.front = game.front = False
        _front(world, game, desk, 1100.0, True)
    elif case.startswith("a glance"):
        _front(world, game, desk, 1007.0, False)
        _front(world, game, desk, 1100.0, True)
    elif case.startswith("restored"):
        monkeypatch.setattr(window_size.window, "minimized", lambda hwnd: world.minimized)
        world.at(1007.0, lambda: (setattr(world, "minimized", True), setattr(game, "front", False),
                                  setattr(world, "front", False)))
        world.at(1100.0, lambda: (setattr(world, "minimized", False), setattr(game, "front", True),
                                  setattr(world, "front", True), setattr(desk, "input_at", world.time())))
    else:  # (unlocked)
        world.at(1007.0, lambda: (setattr(world, "locked", True), setattr(game, "front", False),
                                  setattr(world, "front", False)))
        world.at(1100.0, lambda: (setattr(world, "locked", False), setattr(game, "front", True),
                                  setattr(world, "front", True), setattr(desk, "input_at", world.time())))
    if case.endswith("playing"):
        _plays(world, desk, 1100.2, 1160.0)
    _run(sup, world, 1160.0)
    assert sup.fronted == [], case
    if case.endswith("left alone"):
        assert [round(p["t"], 2) for p in game.plans] == [1115.0], (case, _windows(sup))
        assert ("window: no Alt+Enter: the game came to the front 0 s ago: whoever brought it may be about to play "
                "her (none till 10 s after)") in sup.said
        assert _seq(states)[-1] == "idle" and game.area == BACK
    else:
        assert game.plans == [], (case, _windows(sup))
        assert "window: no Alt+Enter: someone's playing her" in sup.said, (case, _windows(sup))
        assert _seq(states)[-1] == "waiting"


def test_no_alt_enter_without_a_picture_and_its_client_let_go_while_the_game_is_minimized(monkeypatch, desk, states):
    """Its viewer gives no picture (the perception service not reached): no Alt+Enter (no look for the game in play,
    nor for the Lie Detector), said once, the picture asked again AGAIN_S on, not every look. The game minimized at
    1040-1050: its viewer closed, another made once a try may come again."""
    from gamelab.perception.framecheck import BadLook
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    sup = _fit_agent(monkeypatch, world, game)
    pictures, made = [], sup.window.viewer

    def no_picture(after, timeout=1.0, any_size=False):
        pictures.append(round(world.t, 2))
        raise BadLook(Problem("perception", "the perception service isn't reached"))

    def viewer():
        v = made()
        v.full_frame = no_picture
        return v
    sup.window.viewer = viewer
    monkeypatch.setattr(window_size.window, "minimized", lambda hwnd: world.minimized)
    world.at(1040.0, lambda: setattr(world, "minimized", True))
    world.at(1050.0, lambda: setattr(world, "minimized", False))
    _run(sup, world, 1100.0)
    assert game.plans == [] and sup.fronted == [] and sup.looks == []
    assert [line for line in sup.said if "picture" in line] == [
        "  no Alt+Enter: no picture of the client to look for the game in play on (the perception service isn't "
        "reached)"]
    assert pictures[0] == 1010.0 and all(b - a >= window_size.AGAIN_S for a, b in zip(pictures, pictures[1:]))
    assert sup.views[:3] == [("made", 1005.0), ("closed", 1040.0), ("made", 1050.0)]
    assert _seq(states) == ["waiting"]


def test_the_window_fix_gives_up_after_its_tries_pages_once_and_starts_afresh_once_set_right(monkeypatch, desk,
                                                                                              states):
    """An Alt+Enter that changes nothing (`deaf`): its two tries AGAIN_S apart at least (the second later on the
    branch: each try's settle is a gap in her input's looks, so `by_hand` isn't known for HIDDEN_S after it), then one
    page (alert "guard", regular, the client's size and why it gave up), no third try. Given up, its viewer is closed
    and not made again (the review of U3: made again whenever its gate opened, it took every state for as long as the
    person took), why no try may come is the give-up, and a hunt asked meanwhile is told so (`build_help`). Set right
    by hand: said, her idle hunter built at once, and the episode over."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    game.deaf = True  # (an Alt+Enter changes nothing)
    sup = _fit_agent(monkeypatch, world, game)
    world.at(1200.0, lambda: setattr(game, "area", dict(BACK)))  # (set right by hand)
    seen = {}
    world.at(1199.0, lambda: seen.update(status=sup.window.status(), help=sup.build_help))
    _run(sup, world, 1260.0)
    tries = [round(p["t"], 2) for p in game.plans]
    assert tries[0] == pytest.approx(1010.0) and len(tries) == 2 * window_size.BACK_PRESSES, _windows(sup)
    second = tries[window_size.BACK_PRESSES]  # (its first Alt+Enter)
    assert second - tries[-1 - window_size.BACK_PRESSES] >= window_size.AGAIN_S and second < 1200.0
    pages = [p for p in world.pages if p[4] == "guard"]
    assert [(p[1], p[3]) for p in pages] == [("The game's window is the wrong size", False)]
    assert pages[0][2] == ("the client is full screen (3840x2160); Alt+Enter didn't set it right in 2 tries: waiting "
                           "for the user to set the client back to 1366x768. Till then her idle hunter isn't built: "
                           "the guard can't see her, her pet isn't fed and no hunt starts")
    gave_up = pages[0][0]
    assert ("closed", gave_up) in sup.views and [v for v in sup.views if v[1] > gave_up] == [], sup.views
    why = "Alt+Enter didn't set it right in 2 tries: waiting for the user to set the client back to 1366x768"
    assert seen["status"] == {"unfit": "full screen (3840x2160)", "why_not": why, "tries": 2, "gave_up": why}
    assert seen["help"] == f"no Alt+Enter of the agent's own will come: {why}"
    assert "window: the client is fit again: her idle hunter is built at once" in sup.said
    assert ("agent: her idle hunter tried again at once: the game's client is a size her eyes are calibrated for "
            "again") in sup.said
    assert _seq(states) == ["waiting", "idle"] and sup.window.status()["unfit"] is None and sup.build_help is None


FIX_STOPS = (
    ("ctl stop --now", lambda sup, game, desk: sup.submit(Stop(now=True)), "a hard stop (ctl stop --now)"),
    ("lab/STOP", lambda sup, game, desk: sup.submit(HardStop("lab/STOP")), "a hard stop (lab/STOP)"),
    ("the agent's end", lambda sup, game, desk: sup.shutdown("ctl stop --quit"),
     "the agent stopping (ctl stop --quit)"),
    ("ctl stop", lambda sup, game, desk: sup.tickets.append(sup.submit(Stop())), "a `ctl stop` waits for the agent"),
    ("ctl park", lambda sup, game, desk: sup.tickets.append(sup.submit(Park())), "a `ctl park` waits for the agent"),
    ("sent behind", lambda sup, game, desk: (setattr(game, "front", False), setattr(sup.ports.clock, "front", False)),
     "the game isn't in front any more: nothing brings it forward between hunts"),
    ("the alarm", lambda sup, game, desk: sup.ports.clock.lie_detector(sup.ports.clock.t + 2.0, None),
     "the Lie Detector's alarm is up"),
    ("her input", lambda sup, game, desk: sup.ports.clock.at(sup.ports.clock.t + 3.0, lambda: setattr(
        desk, "input_at", sup.ports.clock.time())), "someone's playing her"),
    ("her input not told", lambda sup, game, desk: setattr(desk, "untold", True),
     "whether someone's playing her isn't known (Windows won't tell her input)"))


@pytest.mark.parametrize("name,stop,why", FIX_STOPS, ids=[name for name, _, _ in FIX_STOPS])
def test_a_stop_a_command_posted_the_alarm_the_game_behind_or_her_input_ends_the_window_fixs_try(
        monkeypatch, desk, states, name, stop, why):
    """Full screen, the game deaf to the first Alt+Enter (pressed again CHANGE_S on; windowed at 1600x900 then,
    Alt+Enter twice FULL_HOLD_S apart): as the first is played, a hard stop, the agent's end, a `ctl stop` or `ctl
    park` posted, the game sent behind, the Lie Detector's alarm (2 s on), her input (3 s on, before the second) or
    Windows not telling it. No second Alt+Enter (the gate's checks before each and through the hold,
    FixGate.stopped), the game left full screen and never brought forward, the try's line ending with why. Hard stops:
    halted. The alarm: halted on it, no retreat (no idle hunter). `ctl stop` and `ctl park`: taken in WAITING, the
    state they were posted in (a park wanted, the guard's), not from IDLE once the try had built her idle hunter (a park
    at once, with no check of someone at the game). The rest: waiting."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    game.deaf = True
    desk.untold = False
    monkeypatch.setattr(g.window, "last_input_age", lambda: None if desk.untold else (
        1e6 if desk.input_at is None else world.time() - desk.input_at))
    sup = _fit_agent(monkeypatch, world, game)
    sup.tickets = []
    game.after_plan = lambda: stop(sup, game, desk) if len(game.plans) == 1 else None
    _run(sup, world, 1035.0)
    assert [p["events"] for p in game.plans] == ALT, (name, _windows(sup))  # (no second)
    assert game.area == MONITOR and sup.fronted == [], name  # (left full screen, never brought forward)
    assert any(line.startswith("  the client is 3840x2160 (full screen), not 1366x768 (Alt+Enter 1 time")
               and line.endswith(f": {why}") for line in sup.said), (name, _windows(sup))
    seq = _seq(states)
    if name in ("ctl stop --now", "lab/STOP"):
        assert seq[-1] == "halted (stopped)", name
    elif name == "the alarm":
        assert seq == ["waiting", "halted (lie detector)"] and world.sent == [], name
        assert any(line.endswith("nothing sent (no idle hunter to drive her with)") for line in sup.said)
    elif name in ("ctl stop", "ctl park"):
        [ticket] = sup.tickets
        assert ticket.reply is not None and "a park wanted, the guard's once it's back" in ticket.reply.said, name
        assert seq == ["waiting"] and sup.wanted_park is not None and world.sent == [], name
    elif name != "the agent's end":
        assert seq == ["waiting"], name


@pytest.mark.parametrize("cmd", ["ctl stop", "ctl park"])
def test_a_stop_or_park_posted_in_the_window_fixs_last_settle_is_taken_in_waiting(monkeypatch, desk, states, cmd):
    """The review of U3: a `ctl stop` or `ctl park` posted once the window fix's last Alt+Enter was played (its settle:
    no check of the try's left; here sent from elsewhere, someone at the game from then on) was taken IDLE, not WAITING
    as posted: the try set the client right, its `build_soon` had her idle hunter built at the next tick before the
    loop read its queue, and she was parked at once, with no check of whoever was at the game. Her failed idle build
    isn't tried again while one waits (Supervisor._idle_hunter): taken in WAITING, a park wanted, the guard's, which
    makes none while someone plays her (she's theirs: its park wanted dropped); nothing sent for it; her idle hunter
    built at the tick after."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    went = _trips(monkeypatch, world)
    sup = _fit_agent(monkeypatch, world, game)
    tickets = []

    def post():
        if len(game.plans) == 1:  # (the way back's Alt+Enter played: its settle next, then the try's end)
            tickets.append(sup.submit(Stop() if cmd == "ctl stop" else Park()))
            _plays(world, desk, world.t + 0.5, 1060.0)
    game.after_plan = post
    _run(sup, world, 1060.0)
    assert [p["events"] for p in game.plans] == ALT and game.area == BACK, _windows(sup)  # (its try whole)
    [ticket] = tickets
    assert ticket.reply is not None and "a park wanted, the guard's once it's back" in ticket.reply.said, ticket.reply
    assert _seq(states) == ["waiting", "idle"] and went == [] and world.sent == [], (_seq(states), went)
    assert sup.hunter is not None and sup.said.count(f"agent: her idle hunter built on map {MAP}") == 1


def test_the_lie_detector_seen_on_the_window_fixs_picture_raises_the_alarm_and_she_stays(monkeypatch, desk, states):
    """The Lie Detector seen on the window fix's picture before its Alt+Enter (window_size.lie_detector_sighting: the
    guard at another size): no Alt+Enter, the alarm raised as the player's watchdog raises it (its file, the page),
    said; then the agent halted on it, no retreat (no idle hunter to drive her with), nothing sent."""
    from gamelab.control import alarm
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    sup = _fit_agent(monkeypatch, world, game)
    paged = []
    monkeypatch.setattr(alarm, "page", lambda title, text: paged.append(title))
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: window_size.Sighting("mini-game notice",
                                                                                                   frame))
    sup.ports.alarm = SimpleNamespace(info=lambda: json.loads(client.ALARM.read_text(encoding="utf-8"))
                                      if client.ALARM.exists() else None)
    _run(sup, world, 1040.0)
    assert game.plans == [] and sup.fronted == [] and client.alarm_up() and len(paged) == 1
    assert "  no Alt+Enter: the Lie Detector is on screen (mini-game notice): the alarm raised" in sup.said
    assert _seq(states) == ["waiting", "halted (lie detector)"] and world.sent == []
    assert any(line.endswith("nothing sent (no idle hunter to drive her with)") for line in sup.said)


def test_a_hunt_asked_while_her_idle_hunter_cant_be_built_says_what_to_do_and_starts_once_the_client_is_set_right(
        monkeypatch, desk, states):
    """A `ctl hunt` asked while her idle hunter can't be built at the client's size is queued (it starts from IDLE):
    its reply says why and what the person may do (the window fix's `build_help`). The window fix's try, the build, the
    hunt: waiting, idle, hunting."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)
    sessions = []

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(session := HuntSession(policy, stack, clock=world, log=lambda line: None, freeze=False))
        return session
    sup = _fit_agent(monkeypatch, world, game, session_for=session_for)
    [ticket] = _run(sup, world, 1030.0, posts=[(1001.0, Hunt(HuntPolicy(MAP, 0.1)))])
    assert ticket.reply.ok and ticket.reply.said.startswith("the hunt starts once the game is back (her idle hunter "
                                                            "not built on map 10002073 (RuntimeError: not calibrated "
                                                            "at 3840x2160 yet")
    assert ticket.reply.said.endswith("): the agent sets it back with Alt+Enter twice once the game is in front and "
                                      "nobody plays her: bring the game to the front and leave it alone, or set its "
                                      "client back to 1366x768 yourself")
    assert [round(p["t"], 2) for p in game.plans] == [1010.0] and sup.fronted == []
    assert sessions and _seq(states)[:3] == ["waiting", "idle", "hunting"], _seq(states)


@pytest.mark.parametrize("case", ["switch off", "unreadable"])
def test_a_hunt_asked_while_no_alt_enter_of_the_agents_will_come_is_told_to_set_the_client_back(monkeypatch, desk,
                                                                                                states, case):
    """The review of U3: a `ctl hunt` queued on her idle build failed at the client's size was told the agent would set
    it back with Alt+Enter once the game was in front and nobody played her, with [checks] window_size_fix off too (or
    read as off: lab/settings.toml unreadable), where none comes and the hunt waits for the person. Its reply says so
    then (the window fix's `build_help`, by what will come; its give-up's words: the test before), nothing is sent, and
    once the person sets the client back the hunt starts. The episode's first line says the same (the review of
    S1U-agent: it had promised the agent's Alt+Enter whatever the switch)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)
    bad = "loot = = true\n" if case == "unreadable" else ""  # (a TOML error: the switch read as off)
    paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n" + bad, encoding="utf-8")
    sessions = []

    def session_for(policy):
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(session := HuntSession(policy, stack, clock=world, log=lambda line: None, freeze=False))
        return session
    sup = _fit_agent(monkeypatch, world, game, session_for=session_for)
    world.at(1100.0, lambda: setattr(game, "area", dict(BACK)))  # (set right by hand)
    [ticket] = _run(sup, world, 1130.0, posts=[(1001.0, Hunt(HuntPolicy(MAP, 0.1)))])
    said = ticket.reply.said
    assert ticket.reply.ok and "bring the game to the front and leave it alone" not in said, said
    off = ("[checks] window_size_fix is off" if case == "switch off" else
           "lab/settings.toml can't be taken (")
    assert f"): no Alt+Enter of the agent's own will come ({off}" in said, said
    assert said.endswith("): set its client back to 1366x768 yourself"), said
    [opened] = [line for line in sup.said if line.startswith("window: the client is ") and "can't be built" in line]
    assert opened.startswith("window: the client is full screen (3840x2160): her idle hunter can't be built at this "
                             f"size; no Alt+Enter of the agent's own will come ({off}"), opened
    assert opened.endswith("): set its client back to 1366x768 yourself") and "Alt+Enter twice" not in opened, opened
    assert game.plans == [] and sup.fronted == [] and sessions and "hunting" in _seq(states), _seq(states)


PET_CASES = {"played": "someone's playing her", "behind": care.NOT_IN_FRONT,
             "care off": "her pet's care is off ([pet] care)", "switch off": "[checks] window_size_fix is off",
             "left alone": None}
DRAWN = Problem("drawn", "the game draws its picture (-18, -85) px off its client area")  # (2026-10-25 23:40)


@pytest.mark.parametrize("case", PET_CASES)
def test_her_pets_try_goes_by_the_window_fixs_gate_never_bringing_the_game_forward(monkeypatch, desk, states, case):
    """Her idle hunter built at 1366x768, the game drawing its picture off its client from 1030 (the person playing on,
    or not; at another client size than her eyes' she's dropped instead, WindowFeature.misfit, and no PetWait comes),
    her pet due a food: its PetWait's one bounded try goes only as the window fix's would (FixGate: nobody playing her,
    the game in front already, [checks] window_size_fix on; and [pet] care on), its Alt+Enter twice with no focus, the
    game never brought forward (with another window in front, no try at all); each why said once."""
    world = desk.world = World()
    game = _game(monkeypatch, world, size=(1366, 768))
    paths.PET.write_text(json.dumps({"level": 50.0, "at": world.time()}), encoding="utf-8")  # (due: under 60)
    feed = Feed(world)
    feed.problem = lambda: None
    feed.full_frame = lambda after, timeout=1.0, any_size=False: _in_play()
    said, fronted = [], []
    sup = Supervisor(world.ports(), log=said.append, build=lambda map_id: _hunter(world, said, feed), map_id=MAP)
    tap, guard, pet, fit = care.install(sup, TITLE, calibrated=lambda size: size in CALIBRATED,
                                        viewer=lambda: pytest.fail("no window fix: her idle hunter is built"))
    pet.care.tend = lambda **kw: None
    monkeypatch.setattr(window_size, "lie_detector_sighting", lambda frame: None)
    front = window_size.window.bring_to_front
    monkeypatch.setattr(window_size.window, "bring_to_front",
                        lambda title, wait=0.0: fronted.append(round(world.t, 2)) or front(title, wait))
    world.at(1030.0, lambda: setattr(feed, "problem", lambda: None if game.plans else DRAWN))
    if case == "played":
        world.at(1030.0, lambda: setattr(desk, "input_at", world.time()))
        _plays(world, desk, 1030.5, 1120.0)
    elif case == "behind":
        world.at(1030.0, lambda: (setattr(game, "front", False), setattr(world, "front", False)))
    elif case == "care off":
        paths.SETTINGS.write_text("[pet]\ncare = false\n", encoding="utf-8")
    elif case == "switch off":
        paths.SETTINGS.write_text("[checks]\nwindow_size_fix = false\n", encoding="utf-8")
    _run(sup, world, 1120.0)
    assert fronted == [], case
    if PET_CASES[case] is None:
        assert [p["events"] for p in game.plans] == ALT * 2 and game.plans[0]["focus"] is False
        assert game.area == BACK and window_size.FIXER.pet_try_at == pytest.approx(EPOCH + 1035.0)
    else:
        assert game.plans == [], (case, [line for line in said if "pet" in line])
        assert said.count(f"pet: no Alt+Enter: {PET_CASES[case]}") == 1, (case, [s for s in said if "pet" in s])
    assert _seq(states) == ["waiting", "idle"] and world.sent == []


# --- after a hunt taken over (the owner's answer 2 of 2026-11-19) -----------------------------------------------------

TAKEN = "the hunt taken over (the game sent behind 3 times in 20 s while she hunted)"  # (the hold's words)


def test_with_the_front_held_her_pet_is_not_tended_nor_its_client_tried(monkeypatch, desk):
    """After a hunt taken over (Supervisor.front_held, until `ctl hunt`) someone is using the PC: nothing of her pet's
    care (no tend, the game in front or not) and no PetWait try (its Alt+Enter twice), said once; released, as before
    (decision 7: the game behind or not)."""
    world = desk.world = World()
    held = {"why": TAKEN}
    said = []
    sup = SimpleNamespace(hunter=None, ports=world.ports(), settings=None, rebuild=lambda why: None,
                          stopping=lambda: None, front_held=lambda: held["why"])
    pet = care.PetFeature(sup, TITLE, calibrated=lambda size: True, log=said.append)
    sup.hunter = _hunter(world, [], Feed(world))
    pet.adopt(sup.hunter)
    asked, tended = [], []
    pet.wait = lambda: asked.append(world.t) or False
    pet.care.tend = lambda **kw: tended.append(world.t)
    for t, front in ((0.0, True), (5.0, False), (60.0, True), (65.0, True)):
        world.t, world.front = t, front
        pet.tick(t)
    assert asked == [] and tended == []
    assert said == [f"pet: nothing tended ({TAKEN}: someone is using the PC)"]
    held["why"] = None
    world.front = False
    for t in (70.0, 75.0):
        world.t = t
        pet.tick(t)
    assert asked == [70.0, 75.0] and tended == [70.0]


def test_with_the_pass_dialog_up_her_pet_is_not_tended_nor_its_client_tried(monkeypatch, desk):
    """The review of S1Z-ld-dialog: WAITING on the Lie Detector's pass dialog seen up (or not seen gone since:
    Supervisor.pass_dialog_up), her pet was tended every PET_EVERY_S all the same, a food's key or a fullness read's
    double-click and Esc going to the dialog. Nothing of her pet's care then: no tend, no look at its client, so no
    PetWait try either, said once; closed, as before."""
    world = desk.world = World()
    up = {"why": DIALOG_LEFT}
    said = []
    sup = SimpleNamespace(hunter=None, ports=world.ports(), settings=None, rebuild=lambda why: None,
                          stopping=lambda: None, front_held=lambda: None, pass_dialog_up=lambda: up["why"])
    pet = care.PetFeature(sup, TITLE, calibrated=lambda size: True, log=said.append)
    sup.hunter = _hunter(world, [], Feed(world))
    pet.adopt(sup.hunter)
    asked, tended = [], []
    pet.wait = lambda: asked.append(world.t) or False
    pet.care.tend = lambda **kw: tended.append(world.t)
    for t in (0.0, 60.0, 120.0):
        world.t = t
        pet.tick(t)
    assert asked == [] and tended == [] and said == [f"pet: nothing tended ({DIALOG_LEFT})"]
    up["why"] = None
    for t in (130.0, 135.0):
        world.t = t
        pet.tick(t)
    assert asked == [130.0, 135.0] and tended == [130.0]


@pytest.mark.parametrize("case", ["a start", "a Lie Detector in an error's halt", "a Lie Detector in a hard stop",
                                  "a hard stop's hold the ports don't tell", "no key player up",
                                  "its key player's mutex not held", "a hunt's Lie Detector, its wait failing"])
def test_her_pet_isnt_tended_while_the_pass_dialog_isnt_known_at_a_start_or_after_a_lie_detector(monkeypatch, desk,
                                                                                                 states, case):
    """The review of S1Z-ld-dialog: her pet's care was held only while the Lie Detector's pass dialog was seen up
    (Supervisor.pass_dialog_up), so where it may be up but its look isn't known, its tend went on, bringing the game
    forward for its plan, a food's key (or a fullness read's double-click and Esc) going into the dialog. Now it waits
    for a look that has the dialog not up since the agent's start and since the Lie Detector's alarm was last up
    (Supervisor.dialog_unsure: DIALOG_UNSURE, said once):
    - "a start": the agent started with the game behind (its look not known: a dialog left up by the agent before,
      say), her pet due at once: no tend till the game is clicked to the front at 1030 with no dialog, tended then;
    - "a Lie Detector in an error's halt": tended at the start (1000, the game in front), the agent halted on an error
      at 1005 (HALTED(ERROR) follows no Lie Detector's clear through its dialog), the Lie Detector 1010 to 1030, the
      game sent behind at 1028, `ctl resume` at 1035 (IDLE): her pet due again at 1060, not tended while the dialog
      isn't known, till the game is back in front at 1090 with no dialog: tended then.
    The review of cf1c4bfc: with no key player up a Lie Detector raises no alarm (the perception service records it
    for its clips alone), so a dialog it left up went unseen by that rule. Tended at the start (1000); its pass dialog
    up from 1030 (no alarm), the game behind from then (1032 in a hard stop's halt, where nothing looks), closed when
    the game is back in front at 1090: her pet, due again at 1060, waits till then, since the key player was down or
    held (Supervisor._player_read) at each of these:
    - "a Lie Detector in a hard stop": `ctl stop --now` at 1005, its key player held down (1006 to 1035), `ctl resume`
      at 1035, typed in a console;
    - "a hard stop's hold the ports don't tell": the same, the ports' input saying a key player is up all through;
    - "no key player up": none from 1006 to 1035 (a crash's backoff, say), no hard stop;
    - "its key player's mutex not held": its pid's process alive (the ports' input), its mutex not held from 1006 to
      1035 (a killed player's pid given again);
    - "a hunt's Lie Detector, its wait failing": a hunt (1001), the Lie Detector 1031 to 1050 (its alarm read up in
      the hunt's wait alone), the game sent behind at 1040, its dialog up from 1045, the wait failing at its settle's
      end (the hunt over on an error, her park after it), so the agent follows no clear through its dialog."""
    world = desk.world = World()
    sup = _agent(world, Feed(world))
    tended = []
    sup.pet.care.tend = lambda **kw: tended.append(round(world.t, 2))
    posts, due = [], [1000.0, 1090.0]
    if case == "a start":
        world.front = False
        world.at(1030.0, lambda: setattr(world, "front", True))
        due = [1030.0, 1090.0]
    elif case == "a Lie Detector in an error's halt":
        failed, read = [1005.0], sup.ports.alarm.info

        def info():  # (the alarm's read failing once: the loop's own failure, HALTED(ERROR))
            if failed and world.t >= failed[0]:
                raise RuntimeError(f"the alarm file couldn't be read ({failed.pop(0):g})")
            return read()
        sup.ports.alarm.info = info
        world.lie_detector(1010.0, 1030.0)
        world.at(1028.0, lambda: setattr(world, "front", False))
        world.at(1090.0, lambda: setattr(world, "front", True))
        posts = [(1035.0, Resume())]
    elif case == "a hunt's Lie Detector, its wait failing":
        monkeypatch.setattr(client, "alarm_retreat", lambda: (world.t - world.alarm_at, 9.0, "mini-game notice"))
        _grinds(monkeypatch, world)
        _trips(monkeypatch, world)
        failing, real = [], Supervisor._resume_waits

        def resume_waits(self):  # (its first ask, at the wait's settle's end, failing: the hunt over on an error)
            if not failing:
                failing.append(round(world.t, 2))
                raise RuntimeError("its resume's wait failed")
            return real(self)
        monkeypatch.setattr(Supervisor, "_resume_waits", resume_waits)
        world.lie_detector(1031.0, 1050.0)
        world.at(1040.0, lambda: setattr(world, "front", False))
        world.pass_dialog(1045.0, True)
        world.pass_dialog(1089.0, False)
        world.at(1090.0, lambda: setattr(world, "front", True))
        posts = [(1001.0, Hunt(HuntPolicy(0, 10.0)))]
    else:  # (its dialog up from 1030 with no alarm, unseen: the game behind)
        world.pass_dialog(1030.0, True)
        world.pass_dialog(1089.0, False)
        world.at(1090.0, lambda: setattr(world, "front", True))
        if "hard stop" in case:
            world.at(1032.0, lambda: setattr(world, "front", False))  # (nothing looks halted: seen up there or not)
            posts = [(1005.0, Stop(now=True)), (1035.0, Resume())]
        else:
            world.at(1030.0, lambda: setattr(world, "front", False))  # (as it shows: unseen)
        if case in ("a Lie Detector in a hard stop", "no key player up"):
            world.at(1006.0, lambda: setattr(world, "up", False))
            world.at(1035.0, lambda: setattr(world, "up", True))
        if case == "its key player's mutex not held":
            monkeypatch.setattr(player, "running", lambda name=None: not 1006.0 <= world.t < 1035.0)
    t = _run(sup, world, 1100.0, posts)
    assert tended == due, (case, _seq(states))
    assert sup.said.count(f"pet: nothing tended ({DIALOG_UNSURE})") == 1, (case, sup.said)
    if case == "a hunt's Lie Detector, its wait failing":
        assert failing == [1052.0] and sup.sessions[0].over is Over.ERROR, (failing, _seq(states))
        assert "hunting" in _seq(states) and not [s for s in world.sent if s[0] >= 1060.0]
        return
    assert world.sent == []
    if case == "a Lie Detector in an error's halt":
        assert t[0].reply == Reply(True, "resumed: idle") and "halted (error)" in _seq(states)
    if "hard stop" in case:
        assert t[1].reply == Reply(True, "resumed: idle") and "halted (stopped)" in _seq(states)


@pytest.mark.parametrize("then", ["queued", "withdrawn", "held", "dropped", "refused"])
def test_with_the_front_held_the_window_fix_tries_nothing_and_a_hunt_queued_lifts_it(monkeypatch, desk, states, then):
    """The front held as a takeover holds it (Supervisor.front_held), her idle build failing at full screen, the game in
    front and nobody at the PC: the window fix tries nothing, its viewer not even made (FixGate's hold, first), said
    once. A `ctl hunt` posted then (WAITING: queued) lifts the hold, said, so the window fix's try comes STEADY_S after
    its gate opens, her idle hunter is built and the hunt starts. A `ctl stop` posted after it withdraws that hunt and
    puts the hold back (said), and so does a halt that drops it (the Lie Detector's alarm come): the window fix tries
    nothing then; and so does its start refused once her idle hunter is built (its session not made), and a held hunt
    (`tour --loop`'s) withdrawn by its own stop (its command's end)."""
    world = desk.world = World()
    game = _game(monkeypatch, world, full=True)
    _grinds(monkeypatch, world)
    _trips(monkeypatch, world)
    sessions = []

    def session_for(policy):
        if then == "refused":
            raise RuntimeError("its stack can't be made")
        def stack(policy):
            h = _hunter(world, [], Feed(world))
            return h, SimpleNamespace(), SimpleNamespace(h=h)
        sessions.append(session := HuntSession(policy, stack, clock=world, log=lambda line: None, freeze=False))
        return session
    sup = _fit_agent(monkeypatch, world, game, session_for=session_for)
    sup.front.hold(TAKEN)
    posts = [(1030.0, Hunt(HuntPolicy(MAP, 0.1), held="h" if then == "held" else None))]
    if then == "withdrawn":
        posts.append((1031.0, Stop()))
    if then == "held":
        posts.append((1031.0, Stop(held="h")))
    if then == "dropped":
        world.lie_detector(1031.0, 1045.0)
    [ticket, *_] = _run(sup, world, 1080.0, posts=posts)
    held = f"window: no Alt+Enter: {TAKEN}: no Alt+Enter of the agent's own until `ctl hunt`"
    assert sup.said.count(held) == 1, _windows(sup)
    assert [v for v in sup.views if v[1] < 1030.0] == [] and sup.fronted == []
    assert ticket.reply.ok and ticket.reply.said.startswith("the hunt starts once the game is back")
    assert f"agent: a hunt asked for: the game may be brought to the front again (it wasn't since {TAKEN})" in sup.said
    if then == "queued":
        [try_at] = [p["t"] for p in game.plans]  # (the gate open as the loop took the hunt: STEADY_S on)
        assert 1030.0 + window_size.STEADY_S <= try_at <= 1030.0 + window_size.STEADY_S + 0.5
        assert sessions and _seq(states)[:3] == ["waiting", "idle", "hunting"] and sup.front_held() is None
        return
    assert sessions == [] and sup.front_held() == TAKEN
    put_back = "agent: the hunt asked for didn't start: nothing brings the game forward until `ctl hunt`"
    assert sup.said.count(put_back) == 1
    if then == "refused":  # (its try made, the client set right, her idle hunter built; then its start refused)
        assert len(game.plans) == 1 and _seq(states)[:2] == ["waiting", "idle"] and "hunting" not in _seq(states)
        return
    assert game.plans == []
    assert [v for v in sup.views if v[0] == "made" and v[1] > 1032.0] == []  # (no try after the hold came back)
