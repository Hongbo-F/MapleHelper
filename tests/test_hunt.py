"""The hunt loop's rules (behavior.hunt), its loot sweep's among them, on stand-ins: no map, no simulator (but where a
hunter and its Hunt take their map's worth, on Tree Dungeon's from the game data). The loop itself runs end to end in
the simulator's loop_* scenarios."""

import random
import sys
import time
from types import SimpleNamespace

import pytest

from gamedata.paths import COPY
from gamelab.attack.spots import Spot
from gamelab.behavior import hunt, sweep
from gamelab.behavior.fight import FightState
from gamelab.behavior.hunt import Hunt, Objective, Visit
from gamelab.behavior.ledger import DROP_LANDS, EXPIRE_PASS_S, EXPIRE_S, Pile
from gamelab.localization import mapdata

from test_sim import KEYS, tree


class Remembers:
    """Hunter.memory's stand-in: the monsters it has (`seen`), as `there` gives them."""

    def __init__(self, seen=()):
        self.seen = list(seen)

    def there(self, t, platform=None, kinds=None, min_p=0.5):
        return [m for m in self.seen if (platform is None or m.platform == platform)
                and (kinds is None or m.kind in kinds)]


def _hunt(piles, kills=(), travel=5.0):
    """A Hunt with only what the pile rules read: the drop store, the looter, route times, the visit (and no
    monster she has hurt, none remembered)."""
    h = object.__new__(Hunt)
    h.h = SimpleNamespace(drops=SimpleNamespace(known=list(piles)), looter=SimpleNamespace(inventory_full=False),
                          wounds=SimpleNamespace(seen_within=lambda now, seconds, hurt_by=None: []),
                          danger=None, memory=Remembers())  # (the map's danger: none here)
    h.fs = FightState()
    h.nav = SimpleNamespace(planner=SimpleNamespace(travel=lambda src, x, dst: travel,
                                                    arrive=lambda src, x, dst, dst_x=None, keep_off=(): travel))
    h.visit = Visit(1, Spot(1, 0.0, 1.0, True), kills=list(kills))
    h._exit_reason, h.obj, h.stack = None, None, []
    h._seen = None  # no look yet (so no other player by any pile)
    return h


def _scene():
    return SimpleNamespace(platform=SimpleNamespace(id=1), where=SimpleNamespace(x=0.0))


def _pile(age, platform=2, hers=True, **kw):
    return Pile(100.0, 0.0, platform, time.monotonic() - age, hers, **kw)










def test_an_objective_s_clock_runs_while_it_is_suspended():
    o = Objective("spot", 1, 0.0)
    o.started -= hunt.OBJECTIVE_S
    assert o.age() >= hunt.OBJECTIVE_S


def test_a_visit_s_length_is_blended_with_a_prior_so_an_empty_ground_doesnt_look_best():
    h = _hunt([])
    h.tour = SimpleNamespace(stats={"36": {"visits": 3, "exp": 40.0, "timed": 1, "seconds": 0.6}})
    assert h._visit_s(36) == (hunt.PRIOR * hunt.VISIT_S + 0.6) / (hunt.PRIOR + 1)  # 40 s, not 0.6 s
    assert h._visit_s(17) == hunt.VISIT_S  # never timed


def test_grounds_about_as_good_go_to_the_one_she_was_at_longest_ago(monkeypatch):
    """_next_ground: the best EXP a second, travel included; with GROUND_TIE, of the grounds within it of the best, the
    one she left longest ago, a ground she never got to first. 1, 4 and 2 as from the basin by the spawn data (16.8,
    16.5 and 16.2 EXP a visit, 20 s away; no random 0.75-1.25 here)."""
    from gamelab.behavior.hunt import HuntReport
    values = {1: 16.8, 4: 16.5, 2: 16.2}
    h = object.__new__(Hunt)
    h.tour = SimpleNamespace(ground_values=lambda: values, hunting_grounds=lambda visit_s=None: list(values), stats={})
    h.nav = SimpleNamespace(planner=SimpleNamespace(travel=lambda src, x, dst: 20.0))
    h.model, h.kinds, h.rng, h.log = None, None, SimpleNamespace(uniform=lambda a, b: 1.0), lambda text: None
    h._skip, h._left, h.visit, h.stack, h.obj, h.report = {}, {}, None, [], None, HuntReport()
    h.h = SimpleNamespace(danger=None)  # (the map's danger: none here)
    monkeypatch.setattr(hunt.spots, "best_spot", lambda model, g, kinds, danger=None: Spot(g, 0.0, 1.0, True))
    monkeypatch.setattr(hunt.spots, "spot", lambda model, g, where, travel, kinds, danger=None: Spot(g, 0.0, 1.0, True))
    s = SimpleNamespace(where=SimpleNamespace(platform=SimpleNamespace(id=36), x=300.0), players=[])  # nobody else

    def nxt(left: dict) -> int:
        h._left, h.visit = dict(left), None
        h._next_ground(s)
        return h.visit.ground
    assert nxt({}) == 1 and nxt({1: 50.0}) == 1  # GROUND_TIE 0: the best
    monkeypatch.setattr(hunt, "GROUND_TIE", 0.05)
    assert nxt({}) == 1                              # none visited: the best of them
    assert nxt({1: 50.0}) == 4 and nxt({1: 50.0, 4: 60.0}) == 2 and nxt({1: 70.0, 4: 60.0, 2: 80.0}) == 4
    monkeypatch.setattr(hunt, "GROUND_TIE", 0.02)    # 2 is 3.6% under 1: not as good
    assert nxt({1: 50.0, 4: 60.0}) == 1
    from gamelab import __main__ as cli  # `tour --loop --ground-tie F` sets it for a run (the in-game check)
    assert cli.build_parser().parse_args(["tour", "--loop", "--ground-tie", "0.1"]).ground_tie == 0.1
    assert cli.build_parser().parse_args(["tour", "--loop"]).ground_tie is None


def test_the_hunt_loop_grinds_by_default_and_camps_with_camp(monkeypatch):
    # Since 2026-10-27 `tour --loop` grinds (behavior.grind); `--camp` hunts one ground at a time (Hunt); `--grind` is
    # still taken, and not with `--camp`. Since C29 the hunt loop is the agent's: `tour --loop` asks it (`ctl hunt`,
    # camp with `--camp` alone, for its 20 minutes), and the agent's session runs each segment as a Grind, or a Hunt
    # with grind off.
    from gamelab import __main__ as cli, settings, winsec
    p = cli.build_parser()
    assert p.parse_args(["tour", "--loop"]).grind and p.parse_args(["tour", "--loop", "--grind"]).grind
    assert not p.parse_args(["tour", "--loop", "--camp"]).grind
    with pytest.raises(SystemExit):
        p.parse_args(["tour", "--loop", "--grind", "--camp"])
    from gamelab.agent import ctl
    from gamelab.agent.control import HuntAsk, encode_request, parse_request
    from gamelab.agent.session import HuntSession
    from gamelab.behavior import grind
    asked = []
    monkeypatch.setattr(winsec, "agent_running", lambda: True)  # (an agent runs: asked of it, its pipe below)
    monkeypatch.setattr(ctl, "hunt_held", lambda args, character=None: asked.append(ctl.hunt_args(args)) or 0)
    for argv in (["tour", "--loop"], ["tour", "--loop", "--grind"], ["tour", "--loop", "--camp"]):
        assert cli.cmd_tour(p.parse_args(argv)) == 0
    assert asked == [{"minutes": 20.0}, {"minutes": 20.0}, {"minutes": 20.0, "camp": True}]
    asks = [parse_request(encode_request("hunt", args))[0] for args in asked]  # (as the agent takes them)
    assert asks == [HuntAsk(20.0), HuntAsk(20.0), HuntAsk(20.0, camp=True)]
    ran = []

    class Ran:
        def __init__(self, tour, log, patrol=None):
            self.name, self.patrol = type(self).__name__, patrol

        def run(self, minutes):
            ran.append(self.name)
            return "ok"
    monkeypatch.setattr(grind, "Grind", type("Grind", (Ran,), {}))
    monkeypatch.setattr(hunt, "Hunt", type("Hunt", (Ran,), {}))
    for ask in asks[1:]:  # (its policy as the agent makes it: HuntAsk.policy, over lab/settings.toml's [hunt])
        h = SimpleNamespace(senses=SimpleNamespace(waits=[], listeners=[]))
        session = HuntSession(ask.policy(settings.DEFAULT), lambda policy: (h, None, object()), log=lambda text: None,
                              freeze=False)
        session.start()
        assert session.segment().run().report == "ok"
    assert ran == ["Grind", "Hunt"]


def _hunts_nothing_here(monkeypatch):
    """`tour --loop`'s own hunt gone (C29): what it built, sent and brought forward, refused."""
    from gamelab import __main__ as cli
    for name in ("_record", "_hunter", "_to_game", "_freeze", "_ways"):
        monkeypatch.setattr(cli, name, lambda *a, name=name, **k: pytest.fail(f"`tour --loop` hunts here ({name})"))


def test_tour_loop_with_no_agent_says_to_start_run_and_exits_2(monkeypatch, capsys):
    """`tour --loop` with no agent running: its hunt is the agent's (`ctl hunt`), so nothing is hunted, recorded or
    brought forward here and nothing is asked over a pipe; it says to start the agent (`python -m gamelab run`) and
    exits 2 (4 is a safety stop's code, and `ctl`'s with no agent: neither is taken for the other). It reads no
    Lie Detector alarm of its own (the agent's hunt is refused with it up, by the agent): 2 with the alarm up too."""
    from gamelab import __main__ as cli, winsec
    from gamelab.agent import ctl
    from gamelab.control import client
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "request", lambda *a, **k: pytest.fail("nothing is asked with no agent"))
    assert not winsec.agent_running()
    assert cli.main(["tour", "--loop", "--minutes", "30"]) == cli.TOUR_LOOP_NO_AGENT == 2
    out = capsys.readouterr().out
    assert "no agent runs" in out and "`python -m gamelab run`" in out
    client.ALARM.write_text('{"time": "23:59:00"}', encoding="utf-8")  # (conftest's: the test's own alarm file)
    assert cli.main(["tour", "--loop"]) == 2 and "LIE DETECTOR" not in capsys.readouterr().out
    assert cli.main(["tour", "--stops", "1"]) == cli.LIE_DETECTOR_EXIT  # (the stops, a dev command: refused on it)


class _Console:
    """kernel32 as agent.ctl.console_ends asks it, a console there: the handlers it sets (`handlers`, each its own
    ctypes callback, called by the test in Windows' place), none of them set on the worker's console."""

    def __init__(self):
        self.handlers = []
        self.GetConsoleWindow = lambda: 1
        self.SetConsoleCtrlHandler = lambda handler, add: self._set(handler, add)

    def _set(self, handler, add) -> int:
        (self.handlers.append if add else self.handlers.remove)(handler)
        return 1


def _fake_agent(posted: list, *, character: str | None = "thief", said: str = "hunting on map 10002073 for 20 min",
                waits: bool = False):
    """The agent on the test's pipe (its `post`): each command but a status kept in `posted`; a hunt asked taken
    (`said`, or `waits` for the game: asked, not running) and running until a stop, then over (`ctl stop`'s 9); its
    status says who it plays (`character`; None: not said)."""
    from gamelab.agent.control import HuntAsk
    from gamelab.agent.states import Reply
    from gamelab.agent.supervisor import Status, Stop

    def post(cmd, flags):
        if not isinstance(cmd, Status):
            posted.append(cmd)
        if isinstance(cmd, HuntAsk):
            return Reply(True, said)
        if isinstance(cmd, Stop):
            return Reply(True, "she parked on a safe platform (27)")
        hunts = [c for c in posted if isinstance(c, HuntAsk)]
        stopped = any(isinstance(c, Stop) for c in posted)
        running = bool(hunts) and not stopped
        controller = {"state": "waiting" if running and waits else "hunting" if running else "idle", "halt": None,
                      "why": None, "map": 10002073, "session": {"map": 10002073} if running and not waits else None,
                      "hunt_asked": running and waits, "last_outcome": None,
                      "last_hunt": {"n": len(hunts), "over": "stopped", "exit": 9} if hunts and stopped else None}
        agent = {"agent": {"character": character}} if character else {}
        return Reply(True, "the agent runs", {**agent, "controller": controller})
    return post


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_tour_loop_sends_its_flags_as_ctl_hunt(monkeypatch, capsys):
    """`tour --loop` while the agent runs is `ctl hunt --wait` with its flags (a fake agent on the test's own pipe:
    conftest's, never the live agent's): the flags given alone go, as the wire's (agent.control.HuntAsk), its `--camp`
    the hunt's camp; none given is none asked, never `tour`'s own defaults (Victoria Road's map, its attack, its potion
    threshold: the agent's [hunt] or the hunt's own decide), a default given by name going all the same; but --minutes,
    20 unless given (TOUR_LOOP_MINUTES: as its own loop hunted; the review of C29 found none given asked [hunt]
    minutes, until stopped by default). The hunt is followed to its end (`ctl status`) and its exit code is the hunt's
    (a safety stop's 4), the agent's words said; nothing is hunted here, and with its end known no stop is asked, its
    console handler let go of. A character named that the agent plays: nothing said."""
    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from gamelab.agent.control import HuntAsk
    from gamelab.agent.states import Reply
    from test_agent_control import agent_running, served
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.0)
    monkeypatch.setattr(ctl, "_kernel32", lambda: console)
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    console, asked, others = _Console(), [], []

    def post(cmd, flags):  # (the agent: a hunt asked and over at once, a safety stop's end)
        if isinstance(cmd, HuntAsk):
            asked.append(cmd)
            return Reply(True, "hunting on map 10002073 for 30 min")
        others.append(type(cmd).__name__)
        return Reply(True, "the agent runs", {"agent": {"character": "thief"}, "controller": {
            "state": "idle", "halt": None, "why": None, "map": 10002073, "session": None, "hunt_asked": False,
            "last_outcome": None, "last_hunt": {"n": len(asked), "over": "safety stop", "exit": 4}}})
    with agent_running(), served(post, []):
        assert cli.main(["tour", "--loop", "--minutes", "30", "--map", "10002073", "--camp", "--attack", "skill",
                         "--low-hp", "0.4", "--potion-hp", "0.6", "--seed", "7", "--ways", "2", "--ground-tie", "0.1",
                         "--kinds", "slime,pig"]) == 4
        assert capsys.readouterr().out.splitlines() == ["hunting on map 10002073 for 30 min",
                                                        "the hunt is over (safety stop)"]
        assert cli.main(["tour", "--loop"]) == 4
        assert cli.main(["tour", "--loop", "--skill", "--map", str(cli.DEFAULT_MAP), "--potion-hp", "0.45"]) == 4
        assert cli.main(["tour", "--loop", "--attack", "choice"]) == 4
        capsys.readouterr()
        monkeypatch.setenv("GAMELAB_CHARACTER", "thief")  # (what --character sets in this process: gone at the end)
        assert cli.main(["--character", "thief", "tour", "--loop"]) == 4
        assert capsys.readouterr().out.splitlines() == ["hunting on map 10002073 for 30 min",
                                                        "the hunt is over (safety stop)"]
    assert asked == [HuntAsk(30.0, 10002073, True, "skill", 0.4, 0.6, 7, 2, 0.1, ("slime", "pig"), False),
                     HuntAsk(20.0), HuntAsk(20.0, map=cli.DEFAULT_MAP, attack="skill", potion_hp=0.45),
                     HuntAsk(20.0, attack="choice"), HuntAsk(20.0)]
    assert set(others) == {"Status"} and console.handlers == []


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_tour_loop_with_another_character_than_the_agents_asks_no_hunt(monkeypatch, capsys):
    """`tour --loop` naming a character (--character, GAMELAB_CHARACTER) that the agent doesn't play asks no hunt and
    exits 2, saying whom it plays and how to start it as the one named (the review of C29: it asked the hunt all the
    same, so the agent's keys, attack and physics drove whoever the command named: the grind loops' `--character
    magician` with the agent started as the thief); one whose status doesn't say whom it plays, none either."""
    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from test_agent_control import agent_running, served
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: pytest.fail("no hunt asked: no console handler set"))
    posted = []
    with agent_running(), served(_fake_agent(posted), []):
        monkeypatch.setenv("GAMELAB_CHARACTER", "magician")  # (--character's, as main sets it: gone at the end)
        assert cli.main(["tour", "--loop"]) == ctl.REFUSED == 2
        assert capsys.readouterr().out.splitlines() == [
            "refused: the agent plays thief (`ctl status`), not magician: no hunt asked. `python -m gamelab run "
            "--restart --character magician` starts it again as magician"]
        monkeypatch.delenv("GAMELAB_CHARACTER")
        args = cli.build_parser().parse_args(["tour", "--character", "magician", "--loop"])
        assert cli._tour_loop(args) == 2  # (named after the command's name: the grind loops' way)
    with agent_running(), served(_fake_agent(posted, character=None), []):
        assert cli._tour_loop(args) == 2
    assert capsys.readouterr().out.splitlines()[-1] == ("refused: the agent didn't say who it plays (`ctl status`): no "
                                                        "hunt asked for magician")
    assert posted == []


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_ctl_hunt_naming_another_character_than_the_agents_asks_no_hunt(monkeypatch, capsys):
    """`ctl hunt` with a character named (--character before `ctl` or after it, GAMELAB_CHARACTER), `--wait` or not,
    asks the agent's status first and no hunt if it plays another or doesn't say whom: exit 2, said as `tour --loop`
    says it (the audit of S1: the name was ignored, and the hunt ran as the agent's character, its keys, attack and
    physics in the named one's game, nothing said). Named as the agent plays, or not named, the hunt is asked."""
    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from gamelab.agent.control import HuntAsk
    from test_agent_control import agent_running, served
    posted = []
    refused = ("refused: the agent plays thief (`ctl status`), not magician: no hunt asked. `python -m gamelab run "
               "--restart --character magician` starts it again as magician")
    with agent_running(), served(_fake_agent(posted), []):
        monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
        for argv in (["--character", "magician", "ctl", "hunt", "--minutes", "20"],  # (as main has them: its physics
                     ["ctl", "--character", "magician", "hunt", "--minutes", "20"],  # the thief's here, so a name
                     ["--character", "magician", "ctl", "hunt", "--minutes", "20", "--wait"]):  # is too late in it)
            assert cli.cmd_ctl(cli.build_parser().parse_args(argv)) == ctl.REFUSED == 2, argv
            assert capsys.readouterr().out.splitlines() == [refused], argv
        monkeypatch.setenv("GAMELAB_CHARACTER", "magician")  # (what --character sets in a process of its own)
        assert cli.main(["ctl", "hunt", "--minutes", "20"]) == 2 and capsys.readouterr().out.splitlines() == [refused]
        assert posted == []
        monkeypatch.setenv("GAMELAB_CHARACTER", "thief")
        assert cli.main(["ctl", "hunt", "--minutes", "20"]) == 0
        monkeypatch.delenv("GAMELAB_CHARACTER")
        assert cli.main(["ctl", "hunt", "--minutes", "20"]) == 0
        assert capsys.readouterr().out.splitlines() == ["hunting on map 10002073 for 20 min"] * 2
    with agent_running(), served(_fake_agent(posted, character=None), []):
        monkeypatch.setenv("GAMELAB_CHARACTER", "magician")
        assert cli.main(["ctl", "hunt"]) == 2
        assert capsys.readouterr().out.splitlines() == ["refused: the agent didn't say who it plays (`ctl status`): no "
                                                        "hunt asked for magician"]
    assert posted == [HuntAsk(20.0), HuntAsk(20.0)]


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
@pytest.mark.parametrize("waits", [False, True])
def test_ctrl_c_on_tour_loop_stops_its_hunt(monkeypatch, capsys, waits):
    """Ctrl+C on `tour --loop` as it follows its hunt (KeyboardInterrupt in its wait between statuses) asks the held
    stop of the agent (`ctl stop` naming the hunt it asked, by the name its hunt's ask gave it; its reply not waited
    for): the hunt ends with the command where she is, with no park of the agent's own (a park wanted, the guard's),
    a hunt still waiting for the game withdrawn (`waits`), said, exit 130. The review of C29 found it left the agent's
    hunt going ("no longer followed: the hunt goes on"), where the hunt `tour --loop` ran in its own process had ended
    with it, and then that the plain `ctl stop` it asked parked her over whoever had just pressed Ctrl+C (decided in
    S1T-agent: the end-to-end tests below)."""
    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from gamelab.agent.supervisor import Stop
    from test_agent_control import agent_running, served
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: console)
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    console, posted, slept = _Console(), [], []

    def sleep(s):  # (the follower's wait between statuses: Ctrl+C there)
        slept.append(s)
        raise KeyboardInterrupt
    monkeypatch.setattr(ctl, "time", SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleep))
    said = "the hunt starts once the game is back (the game is minimized)" if waits else None
    with agent_running(), served(_fake_agent(posted, waits=waits, **({"said": said} if said else {})), []):
        assert cli.main(["tour", "--loop"]) == ctl.INTERRUPTED == 130
    assert [type(c).__name__ for c in posted] == ["HuntAsk", "Stop"] and slept == [ctl.WAIT_POLL_S]
    held = posted[0].held
    assert isinstance(held, str) and len(held) == 32 and posted[1] == Stop(held=held)  # (its hunt's: not the hard stop)
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"Ctrl+C: {ctl.HELD_ASKED}"
    assert ctl.HELD_ASKED == (  # (the review of S1T-agent: the guard's mode said, and what's known as it's sent: a
        # hunt not started yet is withdrawn, nothing wanted, `waits` here)
        "`ctl stop` asked: the hunt ends with `tour --loop`, where she is (running: no park of the agent's own, a park "
        "wanted, the guard's to make, unless it's off or on alert only; not started yet: withdrawn, nothing wanted; "
        "`ctl status` says how it came out)")
    assert "no longer followed: the hunt goes on (`ctl stop` ends it)" not in out and console.handlers == []


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_ctrl_c_on_tour_loop_as_its_hunts_reply_is_awaited_stops_it_and_before_its_ask_asks_nothing(monkeypatch,
                                                                                                 capsys):
    """Ctrl+C on `tour --loop` while the agent's reply to its hunt is awaited (her stack being built: about 6 s), the
    hunt asked: `ctl stop` asked, exit 130 (the review of C29: KeyboardInterrupt came out of main, the hunt asked and
    left going). Before the connection that asks it is made, nothing asked: none stopped either (no park for a hunt
    never asked), said, 130."""
    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from test_agent_control import agent_running, served
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: _Console())
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    real, posted = ctl.request, []

    def asked_then_ctrl_c(verb, args=None, timeout=None, *, wait=True, seen=None, **kw):
        if verb == "hunt":
            real(verb, args, timeout, wait=False, seen=seen)  # (asked: the agent takes it)
            raise KeyboardInterrupt  # (as its reply is awaited)
        return real(verb, args, timeout, wait=wait, seen=seen, **kw)

    def tour_loop() -> int:  # (a Ctrl+C come out of it a failure of the test's, not the end of the test run)
        try:
            return cli.main(["tour", "--loop"])
        except KeyboardInterrupt:
            pytest.fail("Ctrl+C came out of `tour --loop`")
    monkeypatch.setattr(ctl, "request", asked_then_ctrl_c)
    with agent_running(), served(_fake_agent(posted), []):
        assert tour_loop() == 130
    assert sorted(type(c).__name__ for c in posted) == ["HuntAsk", "Stop"]  # (each on its connection's thread)
    assert capsys.readouterr().out.splitlines()[-1].startswith("Ctrl+C: `ctl stop` asked: the hunt ends with")

    def ctrl_c_first(verb, args=None, timeout=None, *, wait=True, seen=None, **kw):
        if verb == "hunt":
            raise KeyboardInterrupt  # (as the connection is being made: nothing written)
        return real(verb, args, timeout, wait=wait, seen=seen, **kw)
    monkeypatch.setattr(ctl, "request", ctrl_c_first)
    posted.clear()
    with agent_running(), served(_fake_agent(posted), []):
        assert tour_loop() == 130
    assert posted == [] and capsys.readouterr().out.splitlines() == ["Ctrl+C: no hunt asked"]


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_tour_loops_console_closed_or_no_reply_to_its_hunt_stops_it(monkeypatch, capsys):
    """`tour --loop`'s console closed as it follows its hunt (its console control handler, agent.ctl.console_ends: on
    Windows' thread, before the process ends) asks the held stop once (its hunt's), said; Ctrl+C's own event is
    Python's (no stop from the handler), and the handler is let go of at the end. No reply to its hunt in time: what
    was asked may stand, so it's stopped too (the review of C29: the command's end is its hunt's end)."""
    from gamelab import __main__ as cli
    from gamelab.agent import control, ctl
    from gamelab.agent.control import HuntAsk
    from gamelab.agent.supervisor import Stop
    from test_agent_control import agent_running, served
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: console)
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    console, posted, handled = _Console(), [], []

    def sleep(s):  # (the console's events while it follows: Ctrl+C's, then its close)
        if not handled:
            handled.append(console.handlers[-1](ctl.CTRL_C_EVENT))
            handled.append(console.handlers[-1](ctl.CTRL_CLOSE_EVENT))
    monkeypatch.setattr(ctl, "time", SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleep))
    with agent_running(), served(_fake_agent(posted), []):
        assert cli.main(["tour", "--loop"]) == 9  # (its process not ended here: the stop's own end followed)
    assert [type(c).__name__ for c in posted] == ["HuntAsk", "Stop"] and handled == [0, 0]
    assert console.handlers == [] and posted[1] == Stop(held=posted[0].held) and posted[0].held
    assert f"its console closed: {ctl.HELD_ASKED}" in capsys.readouterr().out.splitlines()

    posted = []
    real_post = _fake_agent(posted)

    def slow(cmd, flags):  # (the hunt's reply later than REPLY_S)
        if isinstance(cmd, HuntAsk):
            time.sleep(2.5)
        return real_post(cmd, flags)
    monkeypatch.setattr(control, "REPLY_S", 1.0)
    with agent_running(), served(slow, []):
        assert cli.main(["tour", "--loop"]) == 1
    assert sorted(type(c).__name__ for c in posted) == ["HuntAsk", "Stop"]  # (the stop's own thread may come first)
    hunts = [c for c in posted if isinstance(c, HuntAsk)]
    assert [c for c in posted if isinstance(c, Stop)] == [Stop(held=hunts[0].held)] and hunts[0].held
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "the agent didn't answer in 1 s (see lab/agent.log): what was asked stands if it took it"
    assert out[1].startswith("`tour --loop` ended before its hunt: `ctl stop` asked")


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_ctrl_c_on_tour_loop_withdraws_its_hunt_waiting_for_the_game(monkeypatch, capsys):
    """End to end (the test's pipe, Agent._post, the Supervisor's loop on test_supervisor's fake world): `tour --loop`
    with the game minimized asks a hunt that waits for it ("the hunt starts once the game is back"); Ctrl+C as it
    follows asks its held stop, which withdraws it, so none starts at the game's return and nothing is sent (the
    review of C29: the hunt asked waited on and started at the game's return, whoever played her then), nor is a park
    wanted for a hunt that never moved her (the plain `ctl stop` it asked before S1T-agent wanted one in WAITING)."""
    import threading

    from gamelab import __main__ as cli, settings
    from gamelab.agent import ctl, host, main
    from gamelab.agent.supervisor import Hunt, Stop
    from test_agent_control import agent_running, served
    from test_supervisor import World, _agent, _grinds, _moves, _run
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: _Console())
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    world.minimized = True
    world.at(1020.0, lambda: setattr(world, "minimized", False))
    submitted, real_submit = {Hunt: threading.Event(), Stop: threading.Event()}, sup.submit

    def submit(cmd):  # (the world waits for the pipe's posts)
        ticket = real_submit(cmd)
        for kind, event in submitted.items():
            if isinstance(cmd, kind):
                event.set()
        return ticket
    sup.submit = submit

    def sleep(s):  # (Ctrl+C as `tour --loop` follows its hunt)
        raise KeyboardInterrupt
    monkeypatch.setattr(ctl, "time", SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleep))
    threads, codes = [], []

    def tour_loop():  # (`python -m gamelab tour --loop`, as from a console)
        thread = threading.Thread(target=lambda: codes.append(cli.main(["tour", "--loop"])), name="tour-loop",
                                  daemon=True)
        threads.append(thread)
        thread.start()
        assert submitted[Hunt].wait(5.0)
    world.at(1002.0, tour_loop)
    world.at(1005.0, lambda: submitted[Stop].wait(5.0))  # (its stop in, before the game is back)
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1060.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    assert threads and not any(thread.is_alive() for thread in threads) and codes == [130]
    assert submitted[Stop].is_set() and not sup.sessions and world.sent == [] and went == []
    assert sup.wanted_park is None and sup.snapshot().hunt_asked is False
    assert ("agent: the hunt asked for while the game was away withdrawn (`tour --loop`'s end): nothing sent for it, "
            "no park wanted for it") in sup.said
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "the hunt starts once the game is back (the game is minimized)"
    assert out[-1].startswith("Ctrl+C: `ctl stop` asked: the hunt ends with `tour --loop`")


def _agent_served(monkeypatch, took: dict | None = None):
    """The agent for `tour --loop` on the test's pipe (served by the test: Agent._post, the Supervisor's loop on
    test_supervisor's fake world, her fake retreats and parks taking `took` s by kind; nothing hunted, recorded or
    brought forward in the test's process, its console handler faked): (world, sup, agent, went, posted), each Hunt and
    Stop the Supervisor is posted kept in `posted` as (the world's time, the command), `sup.posted` told of each."""
    import threading

    from gamelab import __main__ as cli, settings
    from gamelab.agent import ctl, host, main
    from gamelab.agent.supervisor import Hunt, Stop
    from test_supervisor import World, _agent, _grinds, _moves
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: _Console())
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.05)
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world, took=took)
    sup = _agent(world)
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    posted, real_submit, sup.posted = [], sup.submit, threading.Condition()

    def submit(cmd):
        ticket = real_submit(cmd)
        if isinstance(cmd, (Hunt, Stop)):
            with sup.posted:
                posted.append((round(world.t, 2), cmd))
                sup.posted.notify_all()
        return ticket
    sup.submit = submit
    return world, sup, agent, went, posted


def _tour_loop_asked(sup, posted: list, argv: list, codes: list, threads: list, hunts: int = 1) -> None:
    """`python -m gamelab tour --loop ARGV` as from a console (a daemon thread of the test's, joined by it: main), the
    world held until its hunt is posted (the `hunts`-th Hunt the Supervisor is posted)."""
    import threading

    from gamelab import __main__ as cli
    from gamelab.agent.supervisor import Hunt
    thread = threading.Thread(target=lambda: codes.append(cli.main(["tour", "--loop", *argv])), name="tour-loop",
                              daemon=True)
    threads.append(thread)
    thread.start()
    with sup.posted:
        assert sup.posted.wait_for(lambda: sum(isinstance(c, Hunt) for _, c in posted) >= hunts, 10.0)


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_tour_loop_follows_a_hunt_whose_start_outlasts_the_agents_reply(monkeypatch, capsys):
    """The second review of C29, end to end (the test's pipe, Agent._post, the Supervisor's loop on test_supervisor's
    world): `tour --loop` asks its hunt and her stack's build outlasts the Supervisor's reply time (REPLY_S: 60 s, here
    0.2 s, the build 2 s; live, `_fit_start` waits up to 180 s for a client set right). Its reply, not ok, says the
    hunt stands and carries its session's number: `tour --loop` follows it as taken, to its time up (exit 0), still
    running as its first plan goes, and asks no `ctl stop` (its end known). It had taken that reply for a refusal (exit
    1 at once), and the hunt started after it, held by nothing."""
    from gamelab.agent import supervisor
    from gamelab.agent.supervisor import Stop
    from test_agent_control import agent_running, served
    from test_supervisor import WENT, _run
    monkeypatch.setattr(supervisor, "REPLY_S", 0.2)
    world, sup, agent, went, posted = _agent_served(monkeypatch)
    made = sup.session_for

    def slow_for(policy):  # (her stack built in 2 s of real time: the reply's wait is real time)
        session = made(policy)
        build = session.build
        session.build = lambda policy: time.sleep(2.0) or build(policy)
        return session
    sup.session_for = slow_for
    threads, codes, first, real_send = [], [], [], world.send

    def send(what):  # (whether `tour --loop` still ran as its hunt's first plan went)
        if what == "hunt" and not first:
            first.append(threads[0].is_alive())
        real_send(what)
    world.send = send
    world.at(1002.0, lambda: _tour_loop_asked(sup, posted, ["--minutes", "0.2"], codes, threads))
    world.at(1040.0, lambda: threads[0].join(10.0))  # (the world held till it has seen its hunt's end)
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1060.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    assert not threads[0].is_alive() and codes == [0] and first == [True]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "no answer in 0.2 s (hunting): her stack still being built, the hunt stands"
    assert out[-1] == f"the hunt is over (time up); her last park: {WENT.said()}"
    assert not [c for _, c in posted if isinstance(c, Stop)]
    assert len(sup.sessions) == 1 and sup.sessions[0].policy.minutes == 0.2 and sup.last_hunt["n"] == 1


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
@pytest.mark.parametrize("command", ["tour --loop", "ctl hunt --wait --no-resume"])
def test_a_lie_detector_at_the_hunts_start_is_followed_as_one_in_the_hunt_and_exits_as_one(monkeypatch, capsys,
                                                                                           command):
    """The owner's answer 3 of 2026-11-22, end to end (the test's pipe, Agent._post, the Supervisor's loop on
    test_supervisor's world): the Lie Detector come as the hunt's stack is built at its start had `tour --loop` and
    `ctl hunt --wait` told "the hunt didn't start" and exit 1 (build failed: the audit of S1), where the grind loop
    before S1 waited for the answer and hunted again. Its reply comes as the Lie Detector stops the start, numbered:
    followed as the hunt it is, it's a Lie Detector in the hunt. `tour --loop`: answered, its start built again from
    scratch and hunted to its time up, exit 0; `ctl hunt --wait --no-resume`: no resume after it, over once it's
    answered, exit 3 (as `tour --loop` exited after a Lie Detector that ended it)."""
    import threading

    from gamelab import __main__ as cli
    from gamelab.agent.supervisor import START_ALARMED, Stop
    from test_agent_control import agent_running, served
    from test_supervisor import WENT, _alarmed_starts, _run
    world, sup, agent, went, posted = _agent_served(monkeypatch)
    starts = _alarmed_starts(world, sup)
    world.lie_detector(1002.5, 1040.0)
    threads, codes = [], []
    if command == "tour --loop":
        world.at(1002.0, lambda: _tour_loop_asked(sup, posted, ["--minutes", "3"], codes, threads))
    else:
        def asked():
            thread = threading.Thread(target=lambda: codes.append(cli.main(
                ["ctl", "hunt", "--wait", "--no-resume", "--minutes", "3"])), name="ctl-hunt", daemon=True)
            threads.append(thread)
            thread.start()
            with sup.posted:
                assert sup.posted.wait_for(lambda: posted, 10.0)
        world.at(1002.0, asked)
    world.at(1250.0, lambda: threads[0].join(10.0))  # (the world held till it has seen its hunt's end)
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1260.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    session = sup.sessions[0]
    out = capsys.readouterr().out.splitlines()
    assert not threads[0].is_alive() and out[0].startswith(f"{START_ALARMED}: ") and session.lie_detectors == 1
    assert not [c for _, c in posted if isinstance(c, Stop)] and len(sup.sessions) == 1
    if command == "tour --loop":
        assert codes == [0] and session.over.value == "time up" and [s[1] for s in starts] == ["alarmed", "built"]
        assert out[-1] == f"the hunt is over (time up); her last park: {WENT.said()}"
        assert [w[1:3] for w in went] == [("LIE DETECTOR", "lie_detector"), ("PARK", "park")]
    else:
        assert codes == [3] and session.over.value == "lie detector" and [s[1] for s in starts] == ["alarmed"]
        assert out[-1].startswith("the hunt is over (lie detector)")
        assert [w[1:3] for w in went] == [("LIE DETECTOR", "lie_detector")]


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_tour_loop_asked_as_the_last_hunt_parks_at_its_end_is_refused_and_that_park_goes_on(monkeypatch, capsys):
    """The second review of C29, end to end: a hunt of 0.1 min (`ctl hunt`) parks her at its time up (3 s here);
    `tour --loop` asked meanwhile is refused at once (exit 1, said: that park is that hunt's own), the park going on to
    its end, no other hunt started and no `ctl stop` asked. It had cancelled that park and followed the session that
    ended as its own ("the hunt is over (time up)", exit 0) while its own 20 minutes ran on, held by nothing."""
    from gamelab.agent.session import HuntPolicy
    from gamelab.agent.supervisor import SESSION_ENDING, Hunt, Stop
    from test_agent_control import agent_running, served
    from test_supervisor import _run
    world, sup, agent, went, posted = _agent_served(monkeypatch, took={"park": 3.0})
    threads, codes = [], []
    world.at(1008.0, lambda: _tour_loop_asked(sup, posted, [], codes, threads, hunts=2))
    world.at(1009.0, lambda: threads[0].join(10.0))
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 0.1)))])
        finally:
            for thread in threads:
                thread.join(10.0)
    assert not threads[0].is_alive() and codes == [1]
    assert capsys.readouterr().out.splitlines() == [f"parking: {SESSION_ENDING}"]
    assert [w[1:] for w in went] == [("PARK", "park", "there")] and len(sup.sessions) == 1
    assert not [c for _, c in posted if isinstance(c, Stop)]


def _ctrl_c_at(monkeypatch, world, sup, posted: list, at: float):
    """Ctrl+C on `tour --loop` at the world's time `at` (as it follows its hunt: its wait between statuses raises
    KeyboardInterrupt from then), the world held there till the stop it asks is posted, so it reaches the agent then."""
    import threading

    from gamelab.agent import ctl
    from gamelab.agent.supervisor import Stop
    pressed = threading.Event()

    def sleep(s):
        if pressed.is_set():
            raise KeyboardInterrupt
        time.sleep(s)
    monkeypatch.setattr(ctl, "time", SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleep))

    def press():
        pressed.set()
        with sup.posted:
            assert sup.posted.wait_for(lambda: any(isinstance(c, Stop) for _, c in posted), 10.0)
    world.at(at, press)


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_ctrl_c_on_tour_loop_ends_its_hunt_where_she_is_and_leaves_her_park_to_the_guard(monkeypatch, capsys):
    """S1T-agent (the review of C29's finding left to the owner, decided by the standing rule: where the agent can't
    tell whether someone plays her, it sends nothing of its own), end to end (the test's pipe, Agent._post, the
    Supervisor's loop on test_supervisor's world): Ctrl+C on `tour --loop` as its hunt runs asks its held stop, which
    ends that hunt with no park of the agent's own: the plan playing cut, nothing sent after it, she stays where she
    is, a park wanted, the guard's (which makes it only once nobody plays her: tests/test_agent_care.py). It had asked
    a plain `ctl stop`, which parked her: seconds of keys right as whoever pressed Ctrl+C in the console comes to the
    game, held up to a minute for the game's return and then driven at her first look with it in front."""
    from gamelab.agent.session import Over
    from gamelab.agent.supervisor import Hunt, Stop
    from gamelab.behavior.safety import StopAsked
    from test_agent_control import agent_running, served
    from test_supervisor import _run
    world, sup, agent, went, posted = _agent_served(monkeypatch)
    _ctrl_c_at(monkeypatch, world, sup, posted, 1010.0)
    threads, codes = [], []
    world.at(1002.0, lambda: _tour_loop_asked(sup, posted, [], codes, threads))
    world.at(1030.0, lambda: threads[0].join(10.0))
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1060.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    assert not threads[0].is_alive() and codes == [130]
    hunt = next(c for _, c in posted if isinstance(c, Hunt))
    assert hunt.held and [(t, c) for t, c in posted if isinstance(c, Stop)] == [(1010.0, Stop(held=hunt.held))]
    assert went == [] and world.cuts == [1010.0]  # (no park, no retreat: the plan playing cut at the stop)
    assert [t for t, what in world.sent if what == "hunt" and t >= 1010.0] == [] and world.sent
    assert sup.sessions[0].over is Over.STOPPED and sup.last_hunt == {"n": 1, "over": "stopped", "exit": 9}
    held = StopAsked(held=True)
    assert sup.wanted_park is not None and sup.wanted_park.by == str(held) and not sup.wanted_park.urgent
    assert f"STOP ASKED: {held}. The hunt ends: {held.ends}" in sup.said
    from gamelab.agent import ctl
    assert capsys.readouterr().out.splitlines()[-1] == f"Ctrl+C: {ctl.HELD_ASKED}"


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_ctrl_c_on_tour_loop_as_its_hunt_parks_at_its_end_stops_that_park_where_she_is(monkeypatch, capsys):
    """S1T-agent, end to end: Ctrl+C on `tour --loop` while its hunt parks her at its time up (5 s here) stops that
    park where she is (its held stop: the park's cancel), the park left wanted, the guard's (not stood down as for a
    `ctl stop` by hand: `on_stood_down` isn't told), nothing sent after it."""
    from gamelab.agent.supervisor import Stop
    from test_agent_control import agent_running, served
    from test_supervisor import _run
    world, sup, agent, went, posted = _agent_served(monkeypatch, took={"park": 5.0})
    hooks = []
    sup.features = (SimpleNamespace(tick=lambda now: None, on_stood_down=lambda by: hooks.append(("stood down", by))),)
    _ctrl_c_at(monkeypatch, world, sup, posted, 1010.0)
    threads, codes = [], []
    world.at(1002.0, lambda: _tour_loop_asked(sup, posted, ["--minutes", "0.1"], codes, threads))
    world.at(1030.0, lambda: threads[0].join(10.0))
    with agent_running(), served(agent._post, []):
        try:
            _run(sup, world, 1060.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    assert not threads[0].is_alive() and codes == [130]
    assert [c for _, c in posted if isinstance(c, Stop)][0].held
    assert [w[1:] for w in went] == [("PARK", "park", "cancelled")] and 1010.0 <= went[0][0] <= 1010.5
    assert [t for t, what in world.sent if t > 1010.5] == [] and hooks == []
    assert sup.last_hunt["over"] == "time up" and sup.wanted_park is not None
    assert sup.wanted_park.by == "the hunt's time up" and sup.wanted_park.why == "not parked: cancelled"


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")
def test_a_held_stop_that_reaches_the_agent_before_its_hunt_has_that_hunt_never_start(monkeypatch, capsys):
    """The review of C29, end to end: `tour --loop` Ctrl+C'd right after its hunt's request is sent asks its stop on a
    connection of its own, which the agent's control server serves on another thread; one that reaches the agent
    first (forced here: the hunt's post held until the stop is in) had parked her from IDLE, and the hunt then started
    after it and hunted its 20 minutes with `tour --loop` gone (exit 130), held by nothing. The stop names its hunt
    (its held stop): that hunt, come after it, is refused (HELD_GONE) and never starts, and nothing is sent, nor any
    park made or wanted."""
    import threading

    from gamelab import __main__ as cli
    from gamelab.agent import ctl
    from gamelab.agent.control import HuntAsk
    from gamelab.agent.supervisor import HELD_GONE, Hunt, Stop
    from test_agent_control import agent_running, served
    from test_supervisor import _run
    world, sup, agent, went, posted = _agent_served(monkeypatch)
    real_request, real_post = ctl.request, agent._post

    def asked_then_ctrl_c(verb, args=None, timeout=None, *, wait=True, seen=None, **kw):
        if verb == "hunt":
            real_request(verb, args, timeout, wait=False, seen=seen)  # (sent: the agent takes it)
            raise KeyboardInterrupt  # (Ctrl+C as its reply is awaited, right after the send)
        return real_request(verb, args, timeout, wait=wait, seen=seen, **kw)
    monkeypatch.setattr(ctl, "request", asked_then_ctrl_c)

    def post(cmd, flags):  # (the hunt's connection's thread slower than the stop's)
        if isinstance(cmd, HuntAsk):
            with sup.posted:
                assert sup.posted.wait_for(lambda: any(isinstance(c, Stop) for _, c in posted), 10.0)
        return real_post(cmd, flags)
    threads, codes, said = [], [], []

    def tour_loop():
        thread = threading.Thread(target=lambda: codes.append(cli.main(["tour", "--loop"])), name="tour-loop",
                                  daemon=True)
        threads.append(thread)
        thread.start()
        with sup.posted:  # (the world held until both are in)
            assert sup.posted.wait_for(lambda: {type(c) for _, c in posted} >= {Hunt, Stop}, 10.0)
        thread.join(10.0)
    world.at(1002.0, tour_loop)
    with agent_running(), served(post, said):
        try:
            _run(sup, world, 1100.0)
        finally:
            for thread in threads:
                thread.join(10.0)
    assert not any(t.is_alive() for t in threads) and codes == [130]
    assert [type(c) for _, c in posted] == [Stop, Hunt] and posted[0][1].held == posted[1][1].held
    assert [s for s in world.sent if s[1] == "hunt"] == [] and sup.sessions == [] and went == []
    assert sup.wanted_park is None and sup.last_hunt is None
    assert any(line.startswith("ctl: ctl hunt (`tour --loop`'s) from ") and line.endswith(f"not done: {HELD_GONE}")
               for line in said), said


def test_tour_loop_and_its_stop_tell_a_control_pipe_gone_from_the_agent_gone(monkeypatch, capsys):
    """The review of C29: no instance of the agent's control pipe while the agent runs (its mutex held: its control
    server failed, paged) isn't the agent's end. `tour --loop` following its hunt says the hunt can't be followed and
    may run on, with the stops that still work (ctl.NOT_SERVED: `ctl stop --now`, `stop-player`), exit 1, and its
    end's stop, not asked, says the same; `ctl hunt --wait` exits 1 likewise. It had said "the agent has ended: the
    hunt with it", and its Ctrl+C "no agent runs: its hunt has ended with it", as its hunt ran on. With no agent
    running it's the agent's end, as before: no stop asked."""
    from gamelab import __main__ as cli, winsec
    from gamelab.agent import ctl
    from gamelab.agent.states import Reply
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: _Console())
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.0)
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    running = [True]
    monkeypatch.setattr(winsec, "agent_running", lambda: running[0])
    idle = Reply(True, "the agent runs", {"agent": {"character": "thief"}, "controller": {
        "state": "idle", "halt": None, "why": None, "map": 1, "session": None, "hunt_asked": False,
        "last_outcome": None, "last_hunt": None}})
    hunting = Reply(True, "the agent runs", {"agent": {"character": "thief"}, "controller": {
        "state": "hunting", "halt": None, "why": None, "map": 1, "session": {"map": 1}, "hunt_asked": False,
        "last_outcome": None, "last_hunt": None}})
    asked, script = [], []

    def request(verb, args=None, timeout=None, *, wait=True, seen=None, **kw):  # (the replies in turn, then no pipe)
        asked.append(verb)
        if seen is not None:
            seen(None)
        if not script:
            raise ctl.NoAgent(winsec.AGENT_PIPE)
        return script.pop(0)
    monkeypatch.setattr(ctl, "request", request)
    script[:] = [idle, Reply(True, "hunting on map 1 for 20 min", hunt=1), hunting]
    assert cli.main(["tour", "--loop"]) == 1
    assert asked == ["status", "hunt", "status", "status", "stop"]
    assert capsys.readouterr().out.splitlines() == [
        "hunting on map 1 for 20 min", "it's hunting (map 1)",
        f"the hunt can't be followed, and may run on: {ctl.NOT_SERVED}",
        f"`tour --loop` ended before its hunt: `ctl stop` not asked: {ctl.NOT_SERVED}"]
    asked.clear()
    script[:] = [idle, Reply(True, "hunting on map 1 for 20 min", hunt=1), hunting]
    assert ctl.cmd_ctl(cli.build_parser().parse_args(["ctl", "hunt", "--wait"])) == 1
    assert asked == ["status", "hunt", "status", "status"]
    assert capsys.readouterr().out.splitlines()[-1] == f"the hunt can't be followed, and may run on: {ctl.NOT_SERVED}"
    running[0] = False  # (gone with the agent: its end, as before)
    assert ctl._follow(0, 1) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "the agent has ended: the hunt with it"
    assert ctl._stop_held("Ctrl+C", "x") is False
    assert capsys.readouterr().out.splitlines() == ["Ctrl+C: no agent runs: its hunt has ended with it"]


def test_tour_loop_whose_agent_ended_since_its_look_exits_2(monkeypatch, capsys):
    """The second review of C29: an agent that ends between `tour --loop`'s look at it and its asks (the status before
    its hunt, or the hunt itself): no agent runs, said, exit 2 as with none at its start (TOUR_LOOP_NO_AGENT), not
    `ctl`'s 4, a safety stop's code; nothing asked, so nothing stopped."""
    from gamelab import __main__ as cli, winsec
    from gamelab.agent import ctl
    from gamelab.agent.states import Reply
    _hunts_nothing_here(monkeypatch)
    monkeypatch.setattr(ctl, "_kernel32", lambda: _Console())
    monkeypatch.delenv("GAMELAB_CHARACTER", raising=False)
    running = [True]  # (at `_tour_loop`'s look; none at its status's: the test's pipe isn't served)
    monkeypatch.setattr(winsec, "agent_running", lambda: running.pop(0) if running else False)
    assert cli.main(["tour", "--loop"]) == cli.TOUR_LOOP_NO_AGENT == ctl.REFUSED
    assert capsys.readouterr().out.splitlines() == [ctl.NO_AGENT]
    status = Reply(True, "the agent runs", {"agent": {"character": "thief"}, "controller": {
        "state": "idle", "halt": None, "why": None, "map": 10002073, "session": None, "hunt_asked": False,
        "last_outcome": None, "last_hunt": None}})
    asked = []

    def request(verb, args=None, timeout=None, **kw):  # (its status answered; the agent gone by its hunt)
        asked.append(verb)
        if verb == "hunt":
            raise ctl.NoAgent(winsec.AGENT_PIPE)
        return status
    monkeypatch.setattr(ctl, "request", request)
    running[:] = [True]
    assert cli.main(["tour", "--loop"]) == 2 and asked == ["status", "hunt"]
    assert capsys.readouterr().out.splitlines() == [ctl.NO_AGENT]


def test_the_console_handler_of_tour_loop_meets_the_conftest_refusal():
    """`tour --loop`'s console control handler (agent.ctl.console_ends, by agent.ctl._kernel32) is never set on a
    worker's console: conftest refuses it, so a test of `tour --loop` with an agent fakes it."""
    from gamelab.agent import ctl
    with pytest.raises(AssertionError, match="gamelab.agent.ctl._kernel32"):
        with ctl.console_ends(lambda kind: None):
            pass


def test_a_pile_objective_no_longer_worth_it_ends_the_trip_to_it():
    pile = _pile(10, status="gone")  # seen gone on the way
    h = _hunt([pile])
    h.obj = Objective("pile", 2, 100.0, pile=pile)
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=1), where=SimpleNamespace(x=0.0, y=0.0), monsters=[])
    assert h._interrupt(s)
    pile.status = "seen"  # still there: the trip goes on
    h.kinds = None
    assert not h._interrupt(s)


def test_kills_count_for_the_visit_only_on_its_ground_or_from_it_and_its_spot():
    from gamelab.behavior.hunt import HuntReport
    from gamelab.behavior.ledger import Kill
    h = _hunt([])
    now = time.monotonic()
    h.visit = Visit(36, Spot(36, 540.0, 1.0, False), arrived=now - 30)
    h.tour = SimpleNamespace(exp={"pig": 13, "slime": 12})
    h.kinds = {"pig", "slime"}
    h.report, h.obj, h._fs_key, h._gone, h._kills_seen = HuntReport(), None, None, 0, 0
    h.h.report = SimpleNamespace(exp_kills=0)
    h.h.drops.gone_tried = 0
    h.h.ledger = SimpleNamespace(kills=[Kill(now, "pig", 36, 500.0, 575.0, 36),   # on the ground: hers
                                        Kill(now, "slime", 17, 900.0, -335.0, 17)])  # on 17, while she's on 17
    h._book(SimpleNamespace(platform=SimpleNamespace(id=17)))
    assert h.visit.exp == 13 and len(h.visit.kills) == 1 and h.report.on_the_way == 1 and h.report.exp == 25


def test_the_ground_is_judged_empty_only_from_looks_that_cover_it_for_a_while():
    h = _hunt([])
    h.visit = Visit(17, Spot(16, 636.0, 0.35, True), arrived=time.monotonic() - 30)
    h.kinds, h._skip, h._idle_since = None, {4: time.monotonic() + 60}, None  # another ground to go back to
    h.model = SimpleNamespace(platform=lambda pid: SimpleNamespace(id=17, left=861.0, right=1389.0, y_at=lambda x: -335.0))
    h.tour = SimpleNamespace(stats={}, ground_values=lambda: {}, hunting_grounds=lambda visit_s=None: [])

    def look(pid, span):  # (span: the map x its search for monsters took in at 17's level, Scene.searched_x)
        return SimpleNamespace(platform=SimpleNamespace(id=pid), searched_x=lambda y: span, monsters=[],
                               where=SimpleNamespace(x=0.0, y=0.0), t=time.monotonic())
    assert h._leaving(look(36, None)) is None  # down on 36, 17's level not searched: no verdict
    assert h._leaving(look(20, (300, 886))) is None and h.visit.empty_since is None  # a sliver of it
    on_spot = look(16, (501, 1300))  # 83% of 17
    assert h._leaving(on_spot) is None and h.visit.empty_since is not None  # empty: to be confirmed
    assert h._leaving(look(16, None)) is None and h.visit.empty_since is not None  # band look: kept
    h.visit.empty_since -= hunt.EMPTY_CONFIRM_S
    assert h._leaving(on_spot) == "nothing left here, and nothing due back" and 17 in h._skip


def test_she_doesnt_leave_a_ground_for_itself_she_waits_there():
    """With the ground she's at the only one she'd go to (23 alone, live on 2026-10-24), neither an empty ground nor
    her patience running out is a reason to leave: she stays (waiting), says so once, and it's progress as a new ground
    was. With another ground to go to, or one skipped to come back to, she leaves as before."""
    lines = []
    h = _hunt([])
    h.log = lines.append
    h.visit = Visit(23, Spot(24, 231.0, 0.95, False), arrived=time.monotonic() - 30)
    h.kinds, h._skip, h._idle_since, h._stay_said, h._progress = None, {}, None, None, 0.0
    h.model = SimpleNamespace(platform=lambda pid: SimpleNamespace(id=23, left=-197.0, right=186.0, y_at=lambda x: -448.0))
    grounds = [23]
    h.tour = SimpleNamespace(stats={}, ground_values=lambda: {}, hunting_grounds=lambda visit_s=None: list(grounds))
    empty = SimpleNamespace(platform=SimpleNamespace(id=24), searched_x=lambda y: (-658.0, 708.0), monsters=[],
                            players=[], where=SimpleNamespace(x=231.0, y=-430.0), t=time.monotonic())
    assert h._leaving(empty) is None and h.visit.empty_since is not None  # empty: to be confirmed
    h.visit.empty_since -= hunt.EMPTY_CONFIRM_S
    assert h._leaving(empty) is None and 23 not in h._skip and h._progress > 0  # stays, not skipped
    assert h._leaving(empty) is None and len(lines) == 1 and "staying at platform 23" in lines[0]  # said once
    # Out of view of the ground (not covered), her patience run out: the same.
    away = SimpleNamespace(platform=SimpleNamespace(id=24), searched_x=lambda y: None, monsters=[], players=[],
                           where=SimpleNamespace(x=231.0, y=-430.0), t=time.monotonic())
    h._idle_since = time.monotonic() - 10
    assert h._leaving(away) is None
    h.visit.throws += 1  # a throw since: said again
    assert h._leaving(away) is None and len(lines) == 2
    h._skip = {20: time.monotonic() + 60}  # another ground, skipped for now: the soonest back, so she goes
    assert h._leaving(away) == "nothing came into reach"
    h._skip, grounds[:] = {}, [23, 20]  # another ground to go to
    assert h._leaving(away) == "nothing came into reach"
    assert h._leaving(empty) == "nothing left here, and nothing due back" and 23 in h._skip


def test_a_monster_her_memory_has_on_the_ground_keeps_it_from_being_judged_empty():
    # The look covering 17 sees nothing on it, but her memory has a pig there (hidden under damage numbers a moment,
    # or seen by the last slice of the sweep): not empty. Once the memory lets it go, the clock starts.
    h = _hunt([])
    h.visit = Visit(17, Spot(16, 636.0, 0.35, True), arrived=time.monotonic() - 30)
    h.kinds, h._skip, h._idle_since = None, {}, None
    h.model = SimpleNamespace(platform=lambda pid: SimpleNamespace(id=17, left=861.0, right=1389.0, y_at=lambda x: -335.0))
    h.tour = SimpleNamespace(stats={}, ground_values=lambda: {}, hunting_grounds=lambda visit_s=None: [])
    on_spot = SimpleNamespace(platform=SimpleNamespace(id=16), searched_x=lambda y: (501.0, 1300.0), monsters=[],
                              where=SimpleNamespace(x=0.0, y=0.0), t=time.monotonic())
    h.h.memory.seen = [SimpleNamespace(platform=17, x=1000.0, kind="pig")]
    assert h._leaving(on_spot) is None and h.visit.empty_since is None
    h.h.memory.seen = []
    assert h._leaving(on_spot) is None and h.visit.empty_since is not None


def test_she_finishes_what_she_hurt_before_she_sets_off_for_another_platform(monkeypatch):
    from gamelab.behavior import fight
    hurt = SimpleNamespace(kind="pig", x=-200.0, platform=4, bar=0.4)
    monkeypatch.setattr(fight, "owed", lambda h, s, st=None, hurt_by=None: [hurt])
    monkeypatch.setattr(fight, "finish_act", lambda h, s, wounds, around: ("throw", "left") if wounds else None)
    monkeypatch.setattr(fight, "finish_targets", lambda s, wounds, around: list(wounds))
    h = _hunt([])
    s = _scene()
    h.obj = Objective("spot", 7, 0.0)            # going to another platform: she finishes it first
    assert h._owed(s, []) == [hurt]
    h.obj = Objective("pile", 1, 50.0)           # along her own platform she leaves nothing behind
    assert h._owed(s, []) is None
    h.obj = Objective("spot", 7, 0.0)
    h.obj.finishing = hunt.FINISH_S              # done finishing for this one: off she goes
    assert h._owed(s, []) is None
    h.obj = None                                 # at the ground, shooting goes on as before
    assert h._owed(s, []) is None


def test_in_passing_she_steps_out_from_under_a_target_off_her_level(monkeypatch):
    # From 22 a pig on 21 near its right end is under the star's search: a step along 22 brings it in, and that's
    # a reason to stop a trip (and shoot in passing), as one in reach is; a long walk isn't.
    acts = {"act": ("back", "right", 80.0)}
    monkeypatch.setattr(hunt, "stance", lambda *a, **k: acts["act"])
    h = _hunt([])
    h.model, h._tops, h._halves = None, {}, {}
    h.h.actions = SimpleNamespace(facing=None)
    h.kinds = None
    h._hits = lambda s, m: False
    h._close_quarters = lambda s, monsters: False
    h._standable = lambda pid: False
    h.obj = Objective("spot", 19, 36.0)
    pig = SimpleNamespace(kind="pig", x=-86.0, y=-85.0, platform=21, bar=None)
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=22), where=SimpleNamespace(x=-10.0, y=-25.0), monsters=[pig])
    assert h._can_pass_shoot(s, [pig]) and h._interrupt(s)
    acts["act"] = ("back", "right", hunt.PASS_STEP + 1)
    assert not h._can_pass_shoot(s, [pig]) and not h._interrupt(s)
    acts["act"] = ("approach", "left", 60.0)  # closing in on one isn't for passing through
    assert not h._can_pass_shoot(s, [pig])


def test_in_passing_she_throws_at_her_targets_only_and_never_at_a_kill_fading_out():
    # The wanted monsters in view that aren't targets (out of reach) are only stepped out from under; and one seen
    # fading out where this look's kill died (in `visible`, which was taken before the kill was counted) not even
    # that: thrown at, it took a star, then its "hidden" ghost more.
    h = _hunt([])
    h.kinds, h.obj = None, Objective("spot", 19, 36.0)
    dead, above, pig = (SimpleNamespace(kind=kind, x=x, y=-85.0, platform=21, bar=None)
                        for kind, x in (("slime", -60.0), ("orange-mushroom", -86.0), ("pig", -300.0)))
    h.fs.dying = [(dead, time.monotonic())]
    got = {}
    h._can_pass_shoot = lambda s, targets, others=(): got.update(can=(list(targets), list(others))) or True
    h._passing_shot = lambda s, targets, others, visible, hidden, now: got.update(shot=(list(targets), list(others)))
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=22), where=SimpleNamespace(x=-10.0, y=-25.0),
                        monsters=[dead, above, pig])
    h._while_travelling(s, [pig], [dead, above, pig], [], time.monotonic())
    assert got["can"] == got["shot"] == ([pig], [above])


def test_a_jump_with_no_key_in_passing_is_a_move_and_her_time_there_still_counts(monkeypatch):
    h = _hunt([])
    h.obj = Objective("spot", 19, 36.0)
    h._note, h._stance, h._toward = (lambda rule: None), (lambda *a, **k: ("jump_back", "right")), (lambda s: None)
    monkeypatch.setattr(hunt.fight, "knocked_move", lambda *a: False)
    monkeypatch.setattr(hunt.fight, "throw_act", lambda *a: True)
    monkeypatch.setattr(hunt.fight, "keyless", lambda h: True)
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=22), where=SimpleNamespace(x=-10.0, y=-25.0), monsters=[])
    h._passing_shot(s, [], [], [], [], time.monotonic())
    assert h.fs.moves == 1 and h.fs.thrown == [] and 22 in h.obj.passing  # (not a throw, and PASSING_S still bounds her)


def test_a_valuable_drop_is_gone_for_at_once_and_only_so_often():
    bubble = _pile(5, items=("slime-bubble", "mesos"), worth=65.0, dearest=50.0)
    coins = _pile(5, items=("mesos", "mesos", "leather"), worth=40.0, dearest=15.0)  # worth more than 30, but cheap drops
    h = _hunt([coins, bubble])
    assert h._valuable_pile(_scene()) is bubble
    assert _hunt([coins])._valuable_pile(_scene()) is None
    assert _hunt([bubble], travel=hunt.VALUABLE_TRAVEL + 1)._valuable_pile(_scene()) is None
    h.obj = Objective("pile", 2, 100.0, pile=bubble, why="valuable pile")  # going for it already
    assert h._valuable_pile(_scene()) is None
    h.obj = None
    bubble.rushed = hunt.VALUABLE_TRIES  # gone for at once that often (a monster by it): a pile like the others
    assert h._valuable_pile(_scene()) is None


def _shooter(piles, kill_s=4.0, exp=40.0, travel=2.0, players=()):
    """_hunt with what EXP before loot reads too: a wanted monster takes `kill_s` to kill and gives `exp`, a star from
    where she stands hits any monster off her platform, her log kept (`said`)."""
    h = _hunt(piles, travel=travel)
    h.kinds, h.tour = None, SimpleNamespace(exp={"horny-mushroom": exp})
    h.h.attacks = SimpleNamespace(kill_s=lambda m: kill_s)
    h._hits = h._star_hits = lambda s, m: True
    h._loot_said, h.said = {}, []
    h.log = h.said.append
    h._seen = SimpleNamespace(players=list(players))
    return h


def _horny(platform=3):
    return SimpleNamespace(kind="horny-mushroom", platform=platform, x=200.0, y=-60.0)


def test_exp_before_loot_a_valuable_pile_waits_for_what_is_in_reach():
    """The user, 2026-10-24: "The hunt should be driven by maximizing the exp gain"; 2026-11-01: "My idea is just
    picking up mesos and items as we kill mobs". A valuable pile 10 s old: with a Horny Mushroom in reach she shoots
    first, said once; with nothing in reach it goes; a monster not worth hunting in reach doesn't hold it up."""
    ore = _pile(10, items=("sapphire-ore",), worth=120.0, dearest=120.0)
    h = _shooter([ore])
    s = _scene()
    assert not h._loot_first(s, ore, [_horny()]) and not h._loot_first(s, ore, [_horny()])
    assert h.said == ["  sapphire-ore on platform 2 at x 100 (worth 120) against 10.0 EXP a second in reach for 4 s: "
                      "shooting first"]
    assert h._loot_first(s, ore, [])  # nothing in reach: at once
    h.kinds = {"horny-mushroom"}
    assert h._loot_first(s, ore, [SimpleNamespace(kind="slime", platform=3, x=0.0, y=0.0)])


def test_exp_before_loot_has_no_exchange_of_mesos_for_exp_even_with_another_player_by_the_pile():
    """The review of 2026-11-01: until then a valuable pile at risk (another player by it once it was no longer hers
    alone: RIVAL_TAKES) went first where what waiting would likely lose of it, at MESO_EXP an meso, was more than what's
    in reach would give over the trip there and back (120 x 0.5 x 0.5 = 30 against the regular attack's 3.6 EXP a second
    x 6.6 s). Now it waits for what's in reach whatever its worth, at whatever rate; none of that exchange is left."""
    rival = SimpleNamespace(rival=True, near=lambda x, y, dx, dy: True, x=120.0)
    ore = _pile(20, hers=False, items=("sapphire-ore",), worth=120.0, dearest=120.0)
    for kill_s in (3.3, 11.0, 60.0):
        assert not _shooter([ore], kill_s=kill_s, players=[rival])._loot_first(_scene(), ore, [_horny()])
    assert not hasattr(hunt, "RIVAL_TAKES") and not hasattr(Hunt, "_at_risk")


def test_a_trip_for_a_pile_that_went_first_is_called_off_for_what_goes_first_now():
    ore = _pile(10, items=("sapphire-ore",), worth=120.0, dearest=120.0, rushed=1)
    h = _shooter([ore])
    spot = Objective("spot", 1, 0.0, ground=1)
    h.stack, h.obj = [spot], Objective("pile", 2, 100.0, pile=ore, why="valuable pile")
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=1), where=SimpleNamespace(x=0.0, y=0.0), monsters=[],
                        players=[])
    h._travel = lambda rule: rule
    assert h._while_travelling(s, [], [], [], time.monotonic()) == "valuable pile"  # nothing in reach: on her way
    assert h._while_travelling(s, [_horny()], [], [], time.monotonic()) is None
    assert h.obj is spot and ore.rushed == 0 and ore.tries == 0 and ore in h.h.drops.known
    assert "sapphire-ore on platform 2 at x 100: later, shooting what's in reach first" in h.said[-1]




def test_a_trip_stops_for_what_is_in_reach_only_where_the_pass_would_shoot_it():
    """In reach from a jump alone, a monster off the ground and off her platform isn't one of the pass's targets
    (fight._wanted: a star from where she stands must hit it): it stopped every trip on its first look, and the pass
    sent her on again, 2,373 times in 107 s in loop_tree_walls (found offline, 2026-10-25). On the ground, on her
    platform, or in a star's reach, it stops the trip as before."""
    h = _shooter([])
    h.model, h._tops, h._halves = None, {}, {}
    h._close_quarters = lambda s, monsters: False
    h._owed = lambda s, monsters: None
    h._standable = lambda pid: False
    h._sweep_calls = lambda s: False
    h._pass_step = lambda s, targets: None
    h._star_hits = lambda s, m: False  # a jump's attack reaches it, a star from the ground doesn't
    h.obj = Objective("spot", 19, 36.0)  # her time in passing not spent
    s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=5), where=SimpleNamespace(x=0.0, y=0.0),
                        monsters=[_horny(3)], players=[])
    assert not h._interrupt(s)
    s.monsters = [_horny(1)]  # on the ground she hunts (the visit's, 1)
    assert h._interrupt(s)
    s.monsters = [_horny(5)]  # on her platform
    assert h._interrupt(s)
    h._star_hits = lambda s, m: True
    s.monsters = [_horny(3)]
    assert h._interrupt(s)


def test_a_trip_s_question_asks_what_is_in_reach_only_where_it_decides():
    """From 2026-11-01 (the latency analysis's option d): in passing, a monster a star from where she stands hits
    decides it, the others' jump-shot searches not made (most of the question's time, at the made-up place the "better
    way" check asks about); with neither her time in passing there left nor a spot's ground to shoot at from there,
    nothing in reach is asked. Its answer the old question's in every case: every objective, her time in passing,
    the spot's platform, monsters on the ground, on hers and elsewhere, each one's star and jump hits, the step from
    under one."""
    import random

    def old(h, s):  # (the question as it was asked until then, its rules from what's in reach on)
        o, here = h.obj, s.platform.id
        wanted = [m for m in s.monsters if h.kinds is None or m.kind in h.kinds]
        ground = None if h.visit is None else h.visit.ground
        in_reach = [m for m in wanted if h._hits(s, m)
                    and (ground is None or m.platform in (ground, here) or h._star_hits(s, m))]
        if (in_reach or h._pass_step(s, wanted) is not None) and o is not None \
                and o.passing.get(here, 0.0) < hunt.PASSING_S:
            return True
        if o is not None and o.kind == "spot" and h._standable(here) and any(m.platform == o.ground for m in in_reach):
            return True
        return h._sweep_calls(s)

    rng, asked, answers = random.Random(5), [], set()
    h = _shooter([])
    h._close_quarters = lambda s, monsters: False
    h._owed = lambda s, monsters: None
    for case in range(600):
        star, jump = rng.random(), rng.random()
        hits = {}
        s = SimpleNamespace(hp=1.0, platform=SimpleNamespace(id=5), where=SimpleNamespace(x=0.0, y=0.0), players=[],
                            monsters=[_horny(rng.choice((1, 3, 5, 9))) for _ in range(rng.randint(0, 4))])
        for m in s.monsters:
            hits[id(m)] = (rng.random() < star, rng.random() < jump)
        h._star_hits = lambda s, m: asked.append(("star", id(m))) or hits[id(m)][0]
        h._hits = lambda s, m: asked.append(("any", id(m))) or hits[id(m)][0] or hits[id(m)][1]
        h._pass_step = (lambda s, t: None) if rng.random() < 0.5 else (lambda s, t: ("back", "right", 10.0))
        h._standable = (lambda pid: True) if rng.random() < 0.5 else (lambda pid: False)
        h._sweep_calls = (lambda s: True) if rng.random() < 0.3 else (lambda s: False)
        h.obj = rng.choice((None, Objective("spot", 19, 36.0, ground=rng.choice((1, 9))), Objective("pile", 9, 10.0)))
        if h.obj is not None and rng.random() < 0.4:
            h.obj.passing[5] = hunt.PASSING_S  # (her time in passing here spent)
        want = old(h, s)
        asked.clear()
        assert h._interrupt(s) == want, case
        answers.add(want)
        passing = h.obj is not None and h.obj.passing.get(5, 0.0) < hunt.PASSING_S
        if passing and any(hits[id(m)][0] for m in s.monsters):  # a star's hit: no jump search after it
            assert not any(kind == "any" for kind, _ in asked)
            first = next(m for m in s.monsters if hits[id(m)][0])
            assert asked[-1] == ("star", id(first))
        if not passing and not (h.obj is not None and h.obj.kind == "spot" and h._standable(5)):
            assert not asked  # (nothing in reach asked)
    assert answers == {True, False}


def test_picking_up_yields_to_what_is_in_reach_while_she_hunts():
    from gamelab.behavior.looting import DropSpot, Looter
    said = []
    s = SimpleNamespace(where=SimpleNamespace(x=0.0), platform=SimpleNamespace(id=1), monsters=[], loot=[])
    hunter = SimpleNamespace(look=lambda **kw: s, log=said.append)
    looter = Looter(hunter)
    looter.yield_to = lambda look: True
    drops = DropSpot(10.0, 0.0, 1, time.monotonic(), True)
    assert looter.collect(drops) is False and looter.pending == [drops]
    assert said == ["  something in reach first: the drops later"]


def test_on_another_map_a_drop_is_valuable_at_twice_its_bronze_coin():
    # Tree Dungeon's monsters drop 25-53 mesos (looting.coins_for: a bronze coin there 33.4): a Slime Bubble (50) is
    # under two of them, a Topaz Ore (80) not; on the first map a bubble is 3 of its coins (15), valuable.
    from gamelab.behavior.looting import Worth
    bubble = _pile(5, items=("slime-bubble", "mesos"), worth=83.4, dearest=50.0)
    topaz = _pile(5, items=("topaz-ore",), worth=80.0, dearest=80.0)
    h = _hunt([bubble])
    assert h.valuable == hunt.VALUABLE and h._valuable_pile(_scene()) is bubble
    h.valuable = Worth({"bronze": 33.4, "gold": 51.5}).valuable
    assert h._valuable_pile(_scene()) is None
    h.h.drops.known.append(topaz)
    assert h._valuable_pile(_scene()) is topaz


def test_a_pile_is_rushed_and_put_first_only_for_what_she_can_take():
    """The independent check of 2026-11-01: rule 6a went by the pile's dearest drop and its whole worth, a full tab's
    items too: with her Etc tab full she rushed a pile of a coin and an ore for the coin. Now by the dearest drop she
    can take (Hunt._dearest: looting.Looter.can_take): on Tree Dungeon (a bronze coin 33.4, valuable from 66.8) a coin
    and a Silver Ore (80) with Etc full isn't rushed; with room it is; a Magic Potion (Use) still is. Neither goes ahead
    of a Horny Mushroom in reach (EXP before loot, from the review of that day)."""
    from gamelab.behavior.looting import Worth, tab_of
    tree_worth = Worth({"bronze": 33.4, "gold": 51.5})
    ore = _pile(20, hers=False, items=("mesos", "silver-ore"), worth=113.4, dearest=80.0, each=(33.4, 80.0), mesos=True)
    rival = SimpleNamespace(rival=True, near=lambda x, y, dx, dy: True, x=120.0)
    for full, rushed in ((set(), True), ({"Etc"}, False)):
        h = _shooter([ore], kill_s=11.0, players=[rival])
        h.valuable, h.h.drops.value = tree_worth.valuable, tree_worth
        h.h.looter = SimpleNamespace(inventory_full=bool(full), items_full=False,
                                     can_take=lambda k, full=full: k == "mesos" or tab_of(k) not in full)
        assert (h._valuable_pile(_scene()) is ore) == rushed and h._dearest(ore) == (80.0 if rushed else 33.4)
        assert not h._loot_first(_scene(), ore, [_horny()])  # (EXP before loot: what's in reach first, whatever)
    potion = _pile(5, items=("mesos", "magic-potion"), worth=283.4, dearest=250.0, each=(33.4, 250.0), mesos=True)
    h.h.drops.known = [potion]
    assert h._valuable_pile(_scene()) is potion and h._dearest(potion) == 250.0


@pytest.mark.skipif(not (mapdata.CACHE / "10002073.json").exists() and not (COPY / "Map").is_dir(),
                    reason="needs Tree Dungeon's map data")
def test_a_hunter_on_tree_dungeon_and_its_hunt_go_by_the_maps_worth():
    # The hunter takes its map's worth (looting.worth_for), and its Hunt rule 6a's line from it: 66.8 on Tree Dungeon,
    # twice its bronze coin's 33.4 (on the first map 30). Its monsters' drops are all known: nothing said of them.
    from gamelab.behavior.hunter import Hunter
    model, said = mapdata.load(10002073), []
    h = Hunter(SimpleNamespace(), KEYS, model, log=said.append)
    assert h.worth.coins["bronze"] == pytest.approx(33.4, abs=0.05) and h.drops.value is h.worth
    hunting = Hunt(SimpleNamespace(h=h, nav=SimpleNamespace(model=model), rng=random.Random(1), worth=None),
                   log=said.append)
    assert hunting.valuable == h.worth.valuable == pytest.approx(66.8, abs=0.1)
    assert [line for line in said if not line.startswith("safety stop: ")] == []  # (her reserve, said at her start)


def test_a_hunter_on_a_map_whose_monsters_drops_are_not_known_says_so_once():
    # perception.drops.MONSTERS doesn't know a Snail off the first map (whose drops are pinned): its drops (but potions
    # and mesos) aren't looked for there.
    from gamelab.behavior.hunter import Hunter
    said = []
    Hunter(SimpleNamespace(), KEYS, mapdata.parse(1, tree(), "Test Map", {}, {"2": "Snail"}, {"2": 2}), log=said.append)
    said = [line for line in said if not line.startswith("safety stop: ")]  # (her reserve, said at her start)
    assert len(said) == 1 and said[0].startswith("drops not known for Snail ")












def test_a_pile_by_another_player_is_left_to_them_unless_it_is_valuable_or_hers(monkeypatch):
    """PLAYER_PILES (off by default): a pile no kill of hers explains, with another player by it in the latest look
    (400 units across, 100 up or down), isn't worth a trip, however old, unless a drop in it is worth VALUABLE; her own
    are."""
    from gamelab.localization.players import Player
    monkeypatch.setattr(hunt, "PLAYER_PILES", True)
    theirs = _pile(hunt.OWN_S + 1, hers=False)
    dear = _pile(hunt.OWN_S + 1, hers=False, dearest=hunt.VALUABLE, worth=hunt.VALUABLE)
    mine = _pile(10)
    h = _hunt([theirs, dear, mine])
    assert h._candidate(theirs) and h._candidate(dear) and h._candidate(mine)
    for kind, left in (("stranger", True), ("party", False)):  # her party doesn't hunt against her
        h._seen = SimpleNamespace(players=[Player(1, kind, 300.0, 0.0, 2, (0.0, 0.0), 0.0, 1.0, seen=2)])
        assert h._candidate(theirs) != left and h._candidate(dear) and h._candidate(mine)
    h._seen = SimpleNamespace(players=[Player(1, "stranger", 600.0, 0.0, 2, (0.0, 0.0), 0.0, 1.0, seen=2)])
    assert h._candidate(theirs)  # 500 units off it


# --- the map's danger for her pile tests (test_danger's kinds) ------------------------------------------------------------

def _ground():
    """Tree Dungeon's 23 and 24, made up (test_danger's kinds): the ground (500..900, y 500) with a Horny Mushroom's spawn
    point at 800, and her spot's platform beside it (900..1100, y 480)."""
    from test_danger import build
    m = build([(500, 500, 900, 500), (900, 480, 1100, 480)], [("19", 800, 500)])
    ground, spot = (m.platform_under(700, 500).id, m.platform_under(1000, 480).id)
    return m, ground, spot


def _priced(model, piles, memory=(), kills=(), land=880.0, travel=1.0):
    """_shooter with the map's danger for her (test_danger's HER), her memory's monsters (`memory`, as the memory's
    entries), her kills (`kills`: ledger.Kill), a route onto any platform landing at map x `land` taking `travel` s."""
    from gamelab.attack.danger import Danger
    from test_danger import HER
    h = _shooter(piles, travel=travel)
    h.h.danger, h.model = Danger(model, HER), model
    h.h.memory = SimpleNamespace(alive=lambda t, min_p=0.0: list(memory), there=lambda *a, **k: [])
    h.h.ledger = SimpleNamespace(kills=list(kills))
    h.nav.planner.plan = lambda src, x, dst: [SimpleNamespace(land_x=land)]
    h._unseen_for, h._unseen_list, h._landings, h._block_said = None, [], (None, {}), {}
    return h


def _on(pid, x, model, monsters=()):
    return SimpleNamespace(platform=model.platform(pid), where=SimpleNamespace(x=x, y=model.platform(pid).y_at(x)),
                           monsters=list(monsters), swept=[], tracks=[], t=time.monotonic(), players=[])


def _remembered(kind, pid, x, age, model):
    from gamelab.localization.monsters import Monster
    from gamelab.perception.mobs import Mob
    m = Monster(Mob(kind, 0, 0, 30, 30, 0.9), x, model.platform(pid).y_at(x), pid)
    return SimpleNamespace(kind=kind, platform=pid, x=x, seen=time.monotonic() - age, monster=m)


# --- the loot sweep in the hunt loop (from 2026-10-30: behavior.sweep) ----------------------------------------------------

def test_with_her_etc_tab_full_a_pile_of_etc_items_alone_is_no_candidate_and_one_with_coins_is_worth_the_coins():
    """Her inventory by tab (looting.Looter.full, from 2026-10-31): her Etc tab full, a pile seen holding a Horny
    Mushroom's cap alone holds nothing she can take: not a candidate, and one she's going for is worthless; one with
    coins and a cap is, worth its coins (`_worth`); one not seen yet, while her Use tab has room, still is."""
    from gamelab.behavior.looting import FIRST, Looter
    h = _hunt([])
    looter = Looter(SimpleNamespace(log=lambda m: None))
    looter.full = {"Etc": (time.monotonic(), "test")}
    h.h.looter, h.h.drops.value = looter, FIRST
    cap = _pile(10, items=("horny-mushroom-cap",), worth=FIRST("horny-mushroom-cap"), status="seen")
    both = _pile(10, mesos=True, items=("mesos", "horny-mushroom-cap"), status="seen",
                 worth=FIRST("mesos", "bronze") + FIRST("horny-mushroom-cap"))
    assert not h._candidate(cap) and h._worthless(cap)
    assert h._candidate(both) and h._worth(both) == pytest.approx(FIRST("mesos", "bronze"))
    assert h._candidate(_pile(10))  # (not seen yet: it may hold a Use item, or mesos)
    looter.full["Use"] = (time.monotonic(), "test")
    assert not h._candidate(_pile(10)) and looter.items_full


def test_with_her_etc_tab_full_a_pile_not_seen_yet_is_worth_its_kinds_drops_but_its_etc_items():
    """The review of 2026-10-31: a kill's pile no look has seen yet was priced at all its kind's expected drops
    (looting.expected_worth) with her Etc tab full, its Etc items too; now at those she can take (Looter.can_take: the
    mesos, a kind she holds a stack of), and all of it again once the tab has room."""
    from gamelab.behavior.looting import Looter, Worth, expected_worth, tab_of
    tree = Worth({"bronze": 33.4, "gold": 51.5})
    h = _hunt([])
    looter = Looter(SimpleNamespace(log=lambda m: None))
    h.h.looter, h.h.drops.value = looter, tree
    pile = _pile(10, kind="horny-mushroom", unseen=expected_worth("horny-mushroom", tree))
    assert h._worth(pile) == pytest.approx(pile.value) and pile.value == pytest.approx(23.5, abs=0.1)
    looter.full = {"Etc": (time.monotonic(), "test")}
    no_etc = expected_worth("horny-mushroom", tree, lambda k: tab_of(k) != "Etc")  # (its mesos and potions)
    assert h._worth(pile) == pytest.approx(no_etc) and no_etc < pile.value - 5.0
    looter.held.add("horny-mushroom-cap")  # (a stack of caps of hers: still taken)
    assert no_etc + 5.0 < h._worth(pile) <= pile.value


def test_a_pile_is_a_candidate_by_its_survival_its_owner_and_its_tries():
    """Not a fixed life (DROP_LIFE, 90 s, until 2026-10-30): a pile of hers 100 s old, never seen since her kill, lies
    there still 93% of the time (ledger.SURVIVAL, by the live evidence since 2026-10-31: hers alone for OWN_S, others'
    0.05 a minute after) and is gone for, one 170 s old too (the raw curve until then, 3%, under SURVIVE_MIN from about
    163 s), and one 150 s old seen 10 s ago; just past EXPIRE_S too (its expiry pass may not have come yet), past
    EXPIRE_S and EXPIRE_PASS_S not. Another's once past its killer's ownership (OWN_S,
    where OTHERS_AFTER waited 30 s); one stood on or gone for PILE_TRIES times, not; nor one seen gone."""
    h = _hunt([])
    seen = _pile(150, status="seen", last_seen=time.monotonic() - 10.0)
    assert h._candidate(_pile(10)) and h._candidate(_pile(100)) and h._candidate(_pile(170)) and h._candidate(seen)
    assert h._candidate(_pile(EXPIRE_S + 1)) and not h._candidate(_pile(EXPIRE_S + EXPIRE_PASS_S + 1))
    assert not h._candidate(_pile(10, hers=False)) and h._candidate(_pile(hunt.OWN_S + 1, hers=False))
    assert not h._candidate(_pile(10, tries=hunt.PILE_TRIES)) and h._candidate(_pile(10, tries=hunt.PILE_TRIES - 1))
    assert not h._candidate(_pile(10, status="gone"))
    h.h.looter.inventory_full = True
    assert not h._candidate(_pile(10)) and h._candidate(_pile(10, mesos=True))


def test_a_pile_of_hers_by_her_is_left_to_her_pets_for_a_moment(monkeypatch):
    """PET_LOOT (the user, 2026-11-01: her pets "will pick up whatever thing when the pet walks past those loot"; off by
    default from the review of that day): a pile of hers on her platform 40 units off her is no candidate until she has
    been by it PET_WAIT s, from its drops' landing at the soonest, then one; 190 units off (over PET_NEAR), on another
    platform, or another's past its ownership, one at once; her time by it counted afresh once she has been farther;
    with PET_LOOT off, one at once."""
    assert not hunt.PET_LOOT
    monkeypatch.setattr(hunt, "PET_LOOT", True)
    h = _hunt([])
    h._s = SimpleNamespace(platform=SimpleNamespace(id=2), where=SimpleNamespace(x=60.0))  # (the piles at x 100, on 2)
    fresh, landing = _pile(DROP_LANDS), _pile(0.5)  # (its drops just landed; landing in 1.5 s)
    assert not h._candidate(fresh) and not h._candidate(landing)
    assert h._pet_by[landing.key] == pytest.approx(landing.since + DROP_LANDS)  # (counted from the landing)
    h._pet_by[fresh.key] -= hunt.PET_WAIT  # (PET_WAIT s on)
    assert h._candidate(fresh) and not h._candidate(landing)
    far = Pile(250.0, 0.0, 2, time.monotonic() - DROP_LANDS, True)
    assert h._candidate(far) and h._candidate(_pile(DROP_LANDS, platform=3))
    assert h._candidate(_pile(hunt.OWN_S + 1, hers=False))
    h._s.where.x = 300.0  # (farther than PET_NEAR from it: counted afresh when she's back by it)
    assert h._candidate(fresh) and fresh.key not in h._pet_by
    h._s.where.x = 60.0
    assert not h._candidate(fresh)
    monkeypatch.setattr(hunt, "PET_LOOT", False)
    assert h._candidate(fresh) and h._candidate(landing)


def test_a_pile_left_to_her_pets_is_judged_from_the_look_asked_about_and_counted_from_her_own_looks(monkeypatch):
    """The review of 2026-11-01: `_pets_first` read where she is from her last pass's look whatever look the candidate
    was asked about (the navigator's on a trip, through _interrupt and _sweep_calls, and the made-up ones), so a pile
    was judged by her from where her trip began. Now from the look asked about: one 40 units off where a look on her
    trip has her is hers to wait for, though her pass's had her 300 off; one made up from another (Scene.what_if)
    reads her time by it and starts or resets nothing."""
    monkeypatch.setattr(hunt, "PET_LOOT", True)
    h = _hunt([])
    h._s = SimpleNamespace(platform=SimpleNamespace(id=2), where=SimpleNamespace(x=400.0))  # (the pass's: 300 off)
    fresh = _pile(DROP_LANDS)
    on_trip = SimpleNamespace(platform=SimpleNamespace(id=2), where=SimpleNamespace(x=60.0))
    assert h._candidate(fresh) and not h._candidate(fresh, on_trip) and fresh.key in h._pet_by
    made_up = SimpleNamespace(platform=SimpleNamespace(id=2), where=SimpleNamespace(x=400.0), what_if=True)
    assert h._candidate(fresh, made_up) and fresh.key in h._pet_by  # (farther there: not reset)
    other = _pile(DROP_LANDS)
    near = SimpleNamespace(platform=SimpleNamespace(id=2), where=SimpleNamespace(x=60.0), what_if=True)
    assert not h._candidate(other, near) and other.key not in h._pet_by  # (by it there: not started)


def _line_hunt(piles):
    """_hunt with the sweep's reads: route times on a line of platforms (a walk, and 1.5 s a platform between)."""
    h = _hunt(piles)

    def arrive(src, x, dst, dst_x=None, keep_off=()):
        return abs((dst_x if dst_x is not None else x) - x) / 149.0 + 1.5 * abs(dst - src)
    h.nav.planner.arrive = arrive
    h.nav.planner.travel = lambda src, x, dst, keep_off=(): 1.5 * abs(dst - src)
    h.log, h.said = (lambda line: h.said.append(line)), []
    h.model = None
    return h


def _on_line(pid, x):
    return SimpleNamespace(platform=SimpleNamespace(id=pid), where=SimpleNamespace(x=x), monsters=[], swept=[],
                           t=time.monotonic(), players=[])


def test_the_sweep_takes_a_pile_within_what_it_may_add_to_her_way():
    """From x 0 on platform 1 to x 600 on 3, coins on 2 at x 300 (on her way: 0.24 s more for its stand): taken fresh
    and old (on her way: ALLOW_OLD), and said; coins 150 behind her on 1 (2.0 s there and back, and the stand) taken
    fresh (ALLOW_FRESH 3 s), not 70 s old (ALLOW_OLD 1 s: no late trips for old far piles), whatever her time's
    worth (the user, 2026-11-01: "piles should be picked up soon after killing")."""
    coins = _pile(5, platform=2, items=("mesos",), worth=33.4, xs=(300.0,), status="seen")
    coins.x, coins.last_seen = 300.0, time.monotonic()
    h = _line_hunt([coins])
    stop = h._sweep(_on_line(1, 0.0), (3, 600.0))
    assert stop is not None and h._pile_of[stop.spot.key] is coins and stop.spot.stand == pytest.approx(0.24)
    assert stop.spot.allow == hunt.ALLOW_FRESH and h.said[-1].startswith("  sweep: mesos on 2 at x 300: ")
    coins.since -= 70.0
    assert _line_hunt([coins])._sweep(_on_line(1, 0.0), (3, 600.0)).spot.allow == hunt.ALLOW_OLD
    behind = _pile(5, platform=1, items=("mesos",), worth=33.4, xs=(-150.0,), status="seen")
    behind.x, behind.last_seen = -150.0, time.monotonic()
    assert _line_hunt([behind])._sweep(_on_line(1, 0.0), (1, 0.0)) is not None
    behind.since -= 70.0
    assert _line_hunt([behind])._sweep(_on_line(1, 0.0), (1, 0.0)) is None


def test_the_sweep_waits_for_a_kills_drops_to_land_within_what_the_pile_may_add_to_her_way(monkeypatch):
    """By her kill of a Horny Mushroom (its pile expected: looting.expected_worth's 23.5 on Tree Dungeon's worth), its
    drops 1.0 s from landing (DROP_LANDS after the kill), about 1.7 s in all with its stand and back: she waits for them
    within a fresh pile's ALLOW_FRESH, not within 1.5 s."""
    kill = _pile(DROP_LANDS - 1.0, platform=1)
    kill.x, kill.unseen = 20.0, 23.5
    stop = _line_hunt([kill])._sweep(_on_line(1, 0.0), (1, 0.0))
    assert stop is not None and stop.spot.lands == pytest.approx(1.0, abs=0.05)
    monkeypatch.setattr(hunt, "ALLOW_FRESH", 1.5)
    assert _line_hunt([kill])._sweep(_on_line(1, 0.0), (1, 0.0)) is None


def _walker(kind, pid, x, facing, model, pose="move"):
    from gamelab.localization.monsters import Monster
    from gamelab.perception.mobs import Mob
    return Monster(Mob(kind, 0, 0, 30, 30, 0.9), x, model.platform(pid).y_at(x), pid, facing=facing, pose=pose)


def test_a_monster_walking_at_where_she_would_stand_is_shot_first_or_the_pile_left():
    """The user, 2026-10-30: "in general you should kill all the mobs that are in the way, try not to hit by mobs just
    for picking up loots". Drops at x 745-755 on the ground (500..900), she on her spot beside it (her trip there 1.1 s:
    the planner's 0.1 and 1 to get off): a Horny Mushroom at 890 walking left at its 100 units a second is by them as she
    stands there: shot first where a star from her spot hits it (its kill time and EXP the pile's), else the pile is
    left; one at 600 walking left, away, guards nothing; one standing at 870 may set off either way any time (its
    heading not known: sweep.UNSURE_S of walking, the review of 2026-10-30, where until then it stayed put and guarded
    nothing): a guard too; one the look didn't find (about: her memory's) leaves it, never thrown at."""
    m, ground, spot = _ground()
    pile = Pile(750.0, 500.0, ground, time.monotonic() - 3.0, True, status="seen", xs=(745.0, 755.0),
                last_seen=time.monotonic())
    s = _on(spot, 1000.0, m, [_walker("horny-mushroom", ground, 890.0, -1, m)])
    h = _priced(m, [pile], travel=0.1)
    guards, why = h._guards(s, pile, h._travel_to_pile(s, pile), h._stand_s(pile))
    assert why is None and [g.monster.x for g in guards] == [890.0] and guards[0].kill_s == 4.0
    h._hits = lambda s, m: False
    assert h._guards(s, pile, 1.1, h._stand_s(pile)) == ((), f"a horny-mushroom at x 890 on {ground} would meet her there")
    away = _walker("horny-mushroom", ground, 600.0, -1, m)
    assert _priced(m, [pile], travel=0.1)._guards(_on(spot, 1000.0, m, [away]), pile, 1.1, 0.5) == ((), None)
    stands = _walker("horny-mushroom", ground, 870.0, 0, m, "stand")
    standing = _priced(m, [pile], travel=0.1)
    assert standing._reach_of(stands)[0] is None  # (either way, as one whose heading isn't known)
    # Its middle turns where the game turns a walker, 20 along its end footholds from the ground's ends (500..900:
    # monsters.walk_edges, since master 072e1ec the stack's danger's too), where until then the ends themselves.
    from gamelab.localization.monsters import WALK_EDGE
    assert standing._reach_of(stands)[3:] == (500.0 + WALK_EDGE, 900.0 - WALK_EDGE)
    assert [g.monster.x for g in standing._guards(_on(spot, 1000.0, m, [stands]), pile, 1.1, 0.5)[0]] == [870.0]
    about = _priced(m, [pile], memory=[_remembered("horny-mushroom", ground, 765.0, 1.0, m)], travel=0.1)
    assert about._guards(_on(spot, 1000.0, m), pile, 1.1, 0.5)[1].startswith("a horny-mushroom unseen at x 765")
    first = _priced(m, [pile], travel=0.1)  # where nothing counts as a danger (the first map): nothing guards
    first.h.danger = None
    assert first._guards(s, pile, 1.1, 0.5) == ((), None)


def test_a_monster_on_the_platform_just_under_a_pile_guards_it_as_one_on_the_pile_s_own(monkeypatch):
    """Her full box against theirs (the review of 2026-10-31: BESIDE_GUARDS): a Horny Mushroom walking left at 880 on a
    platform 30 under the ground (its top, 51, reaches into her standing there) is by the drops at 745-755 as she
    stands there, as one on the ground would be: shot first, or the pile left. One on a platform 70 under it walks
    under her feet: nothing. Until then the pile's own platform's alone guarded it. And rule 1, with her fights'
    BESIDE (on by default since 2026-10-31), counts the one under her, too close (inside its keep-off), as one on her
    platform."""
    from test_danger import build
    m = build([(500, 500, 900, 500), (900, 480, 1100, 480), (400, 530, 900, 530), (400, 570, 900, 570)],
              [("19", 800, 500)])
    ground, spot = m.platform_under(700, 500).id, m.platform_under(1000, 480).id
    low, deep = m.platform_under(600, 531).id, m.platform_under(600, 571).id
    pile = Pile(750.0, 500.0, ground, time.monotonic() - 3.0, True, status="seen", xs=(745.0, 755.0),
                last_seen=time.monotonic())
    s = _on(spot, 1000.0, m, [_walker("horny-mushroom", low, 880.0, -1, m)])
    h = _priced(m, [pile], travel=0.1)
    assert [g.monster.x for g in h._guards(s, pile, 1.1, h._stand_s(pile))[0]] == [880.0]
    h._hits = lambda s, m: False
    assert h._guards(s, pile, 1.1, h._stand_s(pile)) == ((), f"a horny-mushroom at x 880 on {low} would meet her there")
    deeper = _on(spot, 1000.0, m, [_walker("horny-mushroom", deep, 880.0, -1, m)])
    assert _priced(m, [pile], travel=0.1)._guards(deeper, pile, 1.1, 0.5) == ((), None)
    monkeypatch.setattr(hunt, "BESIDE_GUARDS", False)
    assert _priced(m, [pile], travel=0.1)._guards(s, pile, 1.1, 0.5) == ((), None)
    # Rule 1 with her fights' BESIDE (on by default): the one under her 120 off (its keep-off 169) is too close; 70
    # under her it isn't on her level.
    from gamelab.attack import stance
    assert stance.BESIDE
    h = _priced(m, [], travel=0.1)
    h._halves = {"horny-mushroom": 28.0}
    h.h.actions = SimpleNamespace(facing="right", lock_until=0.0, attack_at=None)
    assert h._close_quarters(_on(ground, 760.0, m), [_walker("horny-mushroom", low, 880.0, -1, m)])
    assert not h._close_quarters(_on(ground, 760.0, m), [_walker("horny-mushroom", deep, 880.0, -1, m)])


def test_her_own_kill_dying_by_its_drops_guards_nothing():
    """Live on 2026-10-30 12-28% of the piles' waits (PILE_CLEAR) were for the pile's own monster, drawn dying where it
    dropped them: her kill placed on it (ledger.dying) guards nothing, nor a track the feed has taken for dead."""
    from gamelab.behavior.ledger import Kill
    m, ground, spot = _ground()
    now = time.monotonic()
    pile = Pile(750.0, 500.0, ground, now - 0.3, True, xs=(750.0,), status="seen", last_seen=now)
    corpse = _walker("horny-mushroom", ground, 752.0, 0, m, "stand")
    from dataclasses import replace
    s = _on(spot, 1000.0, m, [corpse])
    s.t = now
    assert _priced(m, [pile], travel=0.1)._guards(s, pile, 1.1, 0.5)[0]  # (a live one there: a guard)
    dead = _priced(m, [pile], kills=[Kill(now - 0.3, "horny-mushroom", ground, 750.0, 500.0, ground)], travel=0.1)
    assert dead._guards(s, pile, 1.1, 0.5) == ((), None)
    s.monsters = [replace(corpse, track=7)]
    gone = _priced(m, [pile], travel=0.1)
    gone.h.ledger.dead = {7: now}
    assert gone._guards(s, pile, 1.1, 0.5) == ((), None)


class _Acts:
    """Her actions' stand-in: the walks and pick-ups, in order."""

    def __init__(self):
        self.done = []

    def walk(self, side, units):
        self.done.append(("walk", side, round(units)))

    def pick_here(self, presses):
        self.done.append(("pick", presses))


def test_a_stand_walks_to_each_bunch_presses_once_a_drop_and_leaves_what_she_stood_on_twice():
    from gamelab.behavior.looting import Looter
    now = time.monotonic()
    pile = Pile(130.0, 0.0, 1, now - 5, True, status="seen", xs=(100.0, 105.0, 160.0), last_seen=now)
    h = _hunt([pile])
    said = []
    h.h.looter = Looter(SimpleNamespace(log=said.append))
    h.h.actions, h.h.report = _Acts(), SimpleNamespace(loot_runs=0)
    h.h.drops.tried = lambda p: setattr(p, "tries", p.tries + 1)
    h.report, h.model, h._stood = hunt.HuntReport(), None, {}
    coins = [SimpleNamespace(platform=1, x=x, mesos=True, item=SimpleNamespace(kind="mesos")) for x in (100.0, 105.0, 160.0)]
    s = _on_line(1, 90.0)
    s.loot = list(coins)
    h._stand(s, pile)
    assert h.h.actions.done == [("walk", "right", 12), ("pick", 3), ("walk", "right", 58), ("pick", 2)]
    assert pile.tries == 1 and h._stood[id(pile)][1] == [102.5, 160.0]
    h.h.actions.done.clear()
    h._stand(s, pile)                         # still there: stood on again (from the far end: she's at 90)
    assert [a for a in h.h.actions.done if a[0] == "pick"] == [("pick", 3), ("pick", 2)] and pile.tries == 2
    h.h.actions.done.clear()
    h._stand(s, pile)                         # stood on twice and still there: someone else's
    assert h.h.actions.done == [] and pile.tries == 3 and said[-1].startswith("  can't pick up 3 mesos at x 100, 105, 160")


def test_a_stand_is_not_made_where_a_monster_would_meet_her_now():
    m, ground, spot = _ground()
    now = time.monotonic()
    pile = Pile(750.0, 500.0, ground, now - 5, True, status="seen", xs=(750.0,), last_seen=now)
    h = _priced(m, [pile], travel=0.1)
    h.h.actions = _Acts()
    h._hits = lambda s, m: False
    s = _on(ground, 740.0, m, [_walker("horny-mushroom", ground, 800.0, -1, m)])
    s.loot = []
    h._stand(s, pile)
    assert h.h.actions.done == [] and pile.tries == 0


def test_leaving_a_ground_the_sweep_has_her_drops_on_her_way_to_the_next_first():
    h = _hunt([])
    asked, acted = [], []
    h._next_dest = lambda s: (7, -95.0)
    h._sweep = lambda s, dest, say=True: asked.append(dest) or "a stop"
    h._sweep_act = lambda s, stop, visible, hidden, now: acted.append(stop)
    h._leave(_scene(), "nothing left here")
    assert asked == [(7, -95.0)] and acted == ["a stop"]
    h._sweep = lambda s, dest, say=True: None
    h._next_ground = lambda s: acted.append("next ground")
    h._travel = lambda rule: acted.append(rule)
    h.log = lambda line: acted.append(line)
    h._leave(_scene(), "nothing left here")
    assert acted[1:] == ["  leaving platform 1: nothing left here", "next ground", "advance"]


def test_on_her_way_to_a_sweeps_pile_she_goes_on_while_it_is_first_else_takes_what_is():
    """The objective a pile of the sweep's: solved again from every look on her way on (Objective.after: leaving, the next
    ground; else the objective under it, else her spot); the same pile first, on her trip there; another, or none, the
    objective under it and what the sweep has now."""
    pile, other = _pile(5), _pile(5, platform=3)
    h = _hunt([pile, other])
    h.stack, h.obj = [Objective("spot", 9, 50.0)], Objective("pile", 2, 100.0, pile=pile, why="sweep", after=(7, 0.0))
    first, asked, acted = [pile], [], []
    h._pile_of = {pile.key: pile, other.key: other}

    def solve(s, dest, say=True):
        asked.append(dest)
        return SimpleNamespace(spot=SimpleNamespace(key=first[0].key, guards=()))
    h._sweep = solve
    h._at_pile = lambda s, p: False
    h._travel = lambda rule: rule
    h._sweep_act = lambda s, stop, visible, hidden, now: acted.append(stop.spot.key)
    assert h._on_sweep(_scene(), [], [], 0.0) == "sweep" and asked == [(7, 0.0)]
    first[0] = other
    h._on_sweep(_scene(), [], [], 0.0)
    assert acted == [other.key] and h.obj.kind == "spot"


def test_a_made_up_look_leaves_the_sweeps_itinerary_as_it_was():
    """The navigator asks the hunt's `until` on a look made up from another, her put where a chain ends (its
    _stop_calls, _look_ahead: Scene.what_if): the sweep's answer there is given, but its itinerary (sweep.Sweeper), its
    piles and what it said stay as they were, and its "later, ..." isn't said from a place she isn't at (the review of
    2026-10-30)."""
    coins = _pile(5, platform=2, items=("mesos",), worth=33.4, xs=(300.0,), status="seen")
    coins.x, coins.last_seen = 300.0, time.monotonic()
    h = _line_hunt([coins])
    h.obj = SimpleNamespace(kind="spot", why="travel", platform=3, x=600.0)
    real = _on_line(1, 0.0)
    assert h._sweep_calls(real)  # (the pile on her way)
    before = (h._sweeper.current, h._sweeper.dest, dict(h._pile_of), h._swept_for, h._sweep_said, list(h.said))
    there = _on_line(3, 590.0)  # (where a chain ends: past the pile)
    there.what_if = True
    h._sweep_calls(there)
    assert (h._sweeper.current, h._sweeper.dest, dict(h._pile_of), h._swept_for, h._sweep_said, list(h.said)) == before


def test_the_grinds_way_back_to_its_stop_is_never_cut_for_a_pile_on_it():
    """The grind's way back to its stop (behavior.grind's `_back`, 'back to spot'): the sweep doesn't call her off it for
    a pile on her way (`_sweep_calls`), as it does a trip's; until 2026-10-31 it did, and the pass after the cut didn't
    sweep on that way, so she set off again, cut again, about 900 times in a row on the harness's seed 9."""
    coins = _pile(5, platform=2, items=("mesos",), worth=33.4, xs=(300.0,), status="seen")
    coins.x, coins.last_seen = 300.0, time.monotonic()
    h = _line_hunt([coins])
    h.obj = SimpleNamespace(kind="spot", why="travel", platform=3, x=600.0)
    assert h._sweep_calls(_on_line(1, 0.0))
    h.obj = SimpleNamespace(kind="spot", why="back to spot", platform=3, x=600.0)
    assert not h._sweep_calls(_on_line(1, 0.0))


def test_leaving_a_ground_the_sweep_has_its_budgets_over_the_whole_way_out():
    """DEPART_BUDGETS: the piles on her way out within twice the sweep's budget over the whole way from when she
    decided (sweep.budget_for of the straight way then), less the straight way on from where she is, not a fresh
    budget at each solve (the review of 2026-10-30: master's "she never left" guard gone, tour_tree_run 534 -> 628 s);
    spent, nothing more is worth a detour; staying after all, as before."""
    h = _line_hunt([])
    h.visit = None
    s = _on_line(1, 0.0)
    h._exit_reason = "nothing came into reach"
    decided = time.monotonic() - 3.0  # (she decided 3 s ago, her way out then 1.5 s straight: 1.5 + 2 x 2.0 = 5.5 s)
    h._depart = (decided, 1.5 + hunt.DEPART_BUDGETS * sweep.budget_for(1.5))
    budget, floor = h._sweep_terms(s, (2, 0.0))  # (1.5 s straight on from here)
    assert budget == pytest.approx(5.5 - 3.0 - 1.5, abs=0.05) and floor == 0.0
    h._depart = (decided - 10.0, h._depart[1])
    assert h._sweep_terms(s, (2, 0.0))[0] == 0.0
    h._exit_reason = None  # (not leaving: its piles' allowances alone)
    assert h._sweep_terms(s, (2, 0.0)) == (None, 0.0)


def test_a_pile_may_add_to_her_way_by_its_age_and_less_where_it_is_more_dangerous():
    """`_allow` (the user, 2026-11-01: "piles should be picked up soon after killing. If a pile is about to expire, it
    probably means they aren't important enough to get picked up anyway"): ALLOW_FRESH to FRESH_S, ALLOW_OLD from OLD_S,
    straight between; and ALLOW_OLD at most for a pile where the danger is SAFER_MARGIN over where she stands ("try not
    to hit by mobs just for picking up loots"): on Tree Dungeon's made-up 23 and 24, fresh drops by the Horny Mushroom's
    spawn point on the ground, she on her spot beside it, against drops on her spot's platform. A bar of her HP is still
    its potions' mesos at MESO_EXP (bar_exp: the HP price of her touches, not of loot)."""
    h = _hunt([])
    now = time.monotonic()
    assert h._allow(_pile(5), now) == h._allow(_pile(hunt.FRESH_S), now) == hunt.ALLOW_FRESH
    assert h._allow(_pile(hunt.OLD_S + 1), now) == hunt.ALLOW_OLD
    mid = (hunt.FRESH_S + hunt.OLD_S) / 2
    assert h._allow(_pile(mid), now) == pytest.approx((hunt.ALLOW_FRESH + hunt.ALLOW_OLD) / 2, abs=0.01)
    m, ground, spot = _ground()
    by_point = Pile(790.0, 500.0, ground, now - 3.0, True, status="seen", xs=(785.0, 795.0), last_seen=now)
    by_her = Pile(960.0, 480.0, spot, now - 3.0, True, status="seen", xs=(955.0, 965.0), last_seen=now)
    h = _priced(m, [by_point, by_her], travel=0.1)
    s = _on(spot, 1060.0, m)
    d = h.h.danger
    assert d.at(ground, 790.0, []) > d.at(spot, 1060.0, []) + hunt.SAFER_MARGIN >= d.at(spot, 960.0, [])
    found, out = h._spots(s)
    allow = {h._pile_of[sp.key] is by_point: sp.allow for sp in found}
    assert allow == {True: hunt.ALLOW_OLD, False: hunt.ALLOW_FRESH} and not out
    assert hunt.bar_exp(774.0) == 774.0 / hunt.HP_PER_MESO * hunt.MESO_EXP == 193.5


def test_in_a_lull_every_pile_may_take_the_wait_but_one_more_dangerous_than_where_she_stands():
    """The hunt loop's lull (`_sweep_terms`' floor: the wait for the respawn, her time worth nothing until then): every
    pile may take the wait, but one where the danger is SAFER_MARGIN over where she stands keeps ALLOW_OLD (the review
    of 2026-11-01: the wait lifted that cap too), and the itinerary has the wait for its budget, without sweep.MOST_S;
    out of a lull, the piles' own allowances and MOST_S."""
    m, ground, spot = _ground()
    now = time.monotonic()
    by_point = Pile(790.0, 500.0, ground, now - 3.0, True, status="seen", xs=(785.0, 795.0), last_seen=now)
    by_her = Pile(960.0, 480.0, spot, now - 3.0, True, status="seen", xs=(955.0, 965.0), last_seen=now)
    h = _priced(m, [by_point, by_her], travel=0.1)
    h._sweeper, h._pile_of, h._stood, h._sweep_said = sweep.Sweeper(), {}, {}, None
    got = {}

    def solve(spots, here, dest, arrive, budget=None, most=sweep.MOST_S):
        got.update(allow={h._pile_of[sp.key] is by_point: sp.allow for sp in spots}, budget=budget, most=most)
        return sweep.Itinerary()
    h._sweeper.solve = solve
    for terms, want in (((8.0, 8.0), {"allow": {True: hunt.ALLOW_OLD, False: 8.0}, "budget": 8.0, "most": None}),
                        ((None, 0.0), {"allow": {True: hunt.ALLOW_OLD, False: hunt.ALLOW_FRESH}, "budget": None,
                                       "most": sweep.MOST_S})):
        h._sweep_terms = lambda s, dest, terms=terms: terms
        h._sweep(_on(spot, 1060.0, m), (spot, 1060.0), say=False)
        assert got == want


def test_with_a_tab_full_a_pile_may_add_the_share_of_its_allowance_she_can_take_of_its_worth():
    """The review of 2026-11-01: with her Etc tab full (her drops as live, Meat and her pets) the allowances alone had
    her hurt at piles 10.5 times a run against 4.8 before, for no more loot. A pile's allowance now goes by the share of
    its worth she can take (`_share`: `_worth` against Pile.value): a coin and a cap with Etc full the coin's share of
    it, a Horny Mushroom's pile not seen yet its drops' but the Etc items' (looting.expected_worth); with room for all
    of it, the whole allowance."""
    from gamelab.behavior.looting import Looter, Worth, expected_worth, tab_of
    tree = Worth({"bronze": 33.4, "gold": 51.5})
    now = time.monotonic()
    both = Pile(100.0, 0.0, 2, now - 3.0, True, mesos=True, items=("mesos", "horny-mushroom-cap"), status="seen",
                worth=33.4 + 22.0, xs=(95.0, 105.0), last_seen=now)
    unseen = _pile(3, kind="horny-mushroom", unseen=expected_worth("horny-mushroom", tree))
    h = _line_hunt([both, unseen])
    looter = Looter(SimpleNamespace(log=lambda m: None))
    h.h.looter, h.h.drops.value = looter, tree
    s = _on_line(1, 0.0)
    assert {sp.key: sp.allow for sp in h._spots(s)[0]} == {both.key: hunt.ALLOW_FRESH, unseen.key: hunt.ALLOW_FRESH}
    looter.full = {"Etc": (now, "test")}
    no_etc = expected_worth("horny-mushroom", tree, lambda k: tab_of(k) != "Etc")
    allow = {sp.key: sp.allow for sp in h._spots(s)[0]}
    assert allow[both.key] == pytest.approx(hunt.ALLOW_FRESH * 33.4 / 55.4)
    assert allow[unseen.key] == pytest.approx(hunt.ALLOW_FRESH * no_etc / unseen.value) and no_etc < unseen.value
