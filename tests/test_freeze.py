"""`gc.freeze()` after warm-up (gamelab.__main__._freeze, gcstats.freeze): `tour`, `pet --every` and `nav` move what
they built into the permanent generation once, as the perception service does as each run is made: after their hunter
(its OCR's models' load waited for, 3 s at most), its navigator and what they run are made, before they hunt (the
hunt's, the trip's or the follow's first key). `nav --park`, which lives seconds, never does. Live until 2026-11-17,
every `gc` record of `tour` (1,501 in 25 h), `pet` and `nav` said `frozen: 0`, with pauses of up to 164 ms. One test a
command, so a command that goes takes its test with it. The freeze is faked: the tests' own process isn't frozen."""

from types import SimpleNamespace

import pytest

from gamelab import __main__ as cli
from gamelab.agent import supervisor
from gamelab.behavior import retreat


class OcrLoad:
    """The OCR's models' load, on a thread of its own, as `_hunter` keeps it on the hunter (`ocr_warm`): its joins
    said."""

    def __init__(self, seen):
        self.seen = seen

    def join(self, timeout=None):
        self.seen.append(("ocr joined", timeout))


@pytest.fixture
def seen(monkeypatch):
    """What a command did, in order: its telemetry (`_record`), the game brought forward (`_to_game`), the freeze
    (gcstats.freeze, faked), its activity's run by the Supervisor, with the Lie Detector's watch (gamelab.agent's
    Supervisor.run_once: its run alone), and what each test's fakes add."""
    seen = []
    monkeypatch.setattr("gamelab.gcstats.freeze", lambda: seen.append("freeze") or (123456, 0.05))
    monkeypatch.setattr(cli, "_record", lambda command, map_id: seen.append(("record", command)))
    monkeypatch.setattr(cli, "_to_game", lambda: seen.append("to game") or True)
    monkeypatch.setattr(cli, "_game_title", lambda: "MapleStory")

    def run_once(self, activity):
        seen.append("run once")
        return supervisor.Done(end=activity.run())
    monkeypatch.setattr(supervisor.Supervisor, "run_once", run_once)
    return seen


def _hunter(monkeypatch, seen, nav=None, **kw):
    """`_hunter`'s hunter, faked: its making said, its OCR's load kept (`ocr_warm`), its navigator `nav`."""
    hunter = SimpleNamespace(ocr_warm=OcrLoad(seen), navigator=lambda **k: nav, **kw)
    monkeypatch.setattr(cli, "_hunter", lambda args, **k: seen.append("hunter") or hunter)
    return hunter


def test_tour_loop_freezes_once_after_its_runner_is_built(seen, monkeypatch, capsys):
    """`tour --loop`: its runner (Grind, its patrol with it; Hunt with --camp) is made before the freeze, which comes
    once, the OCR's load waited for first, and before the hunt and the park at its end."""
    from gamelab.behavior import grind, hunt, tour
    _hunter(monkeypatch, seen)
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: seen.append("tour") or SimpleNamespace())

    class Runner:
        def __init__(self, tour, log):
            seen.append(type(self).__name__)

        def run(self, minutes):
            seen.append("run")
            return "ok"
    monkeypatch.setattr(grind, "Grind", type("Grind", (Runner,), {}))
    monkeypatch.setattr(hunt, "Hunt", type("Hunt", (Runner,), {}))
    monkeypatch.setattr(retreat, "park", lambda hunter, log=None: seen.append("park"))
    for argv, runner in ((["tour", "--loop"], "Grind"), (["tour", "--loop", "--camp"], "Hunt")):
        seen.clear()
        assert cli.cmd_tour(cli.build_parser().parse_args(argv)) == 0
        assert seen == [("record", "tour"), "hunter", "to game", "tour", runner, ("ocr joined", 3.0), "freeze",
                        "run once", "run", "park"], argv
    assert "tour: 123,456 objects frozen for the garbage collector in 50 ms" in capsys.readouterr().out


def test_a_tour_freezes_once_after_its_tour_is_built(seen, monkeypatch):
    """A tour of the stops (no --loop): once its Tour is made, before it runs."""
    from gamelab.behavior import tour

    class Tour:
        def __init__(self, hunter, nav, log, rng):
            seen.append("tour")

        def run(self, **kw):
            seen.append("run")
            return "done"
    _hunter(monkeypatch, seen)
    monkeypatch.setattr(tour, "Tour", Tour)
    assert cli.cmd_tour(cli.build_parser().parse_args(["tour"])) == 0
    assert seen == [("record", "tour"), "hunter", "to game", "tour", ("ocr joined", 3.0), "freeze", "run once", "run"]


def test_pet_every_freezes_once_after_its_record(seen, monkeypatch):
    """`pet --every`: once its telemetry records, before its first follow; its hunter sends keys but doesn't hunt, so
    there's no OCR load to wait for. A one-shot `pet` ends in seconds: no freeze."""

    class Fed(Exception):
        pass

    class Pet:
        def tend(self, present=True):
            seen.append("tend")
            raise Fed  # (the follow given: the test ends here)
    hunter = SimpleNamespace(pet=Pet(), senses=SimpleNamespace(feed=SimpleNamespace()), ocr_warm=None)
    monkeypatch.setattr(cli, "_hunter", lambda args, **kw: seen.append("hunter") or hunter)
    monkeypatch.setattr(cli, "_wait_for_game", lambda title: False)
    monkeypatch.setattr(cli, "_said_minimized", lambda title: None)
    monkeypatch.setattr(cli.window, "find_game", lambda title: 1)
    monkeypatch.setattr(cli.window, "minimized", lambda hwnd: False)
    with pytest.raises(Fed):
        cli.cmd_pet(cli.build_parser().parse_args(["pet", "--every", "1"]))
    assert seen == ["hunter", ("record", "pet"), "freeze", "tend"]
    seen.clear()
    with pytest.raises(Fed):
        cli.cmd_pet(cli.build_parser().parse_args(["pet"]))
    assert seen == ["hunter", ("record", "pet"), "tend"]


def test_nav_freezes_once_after_to_game(seen, monkeypatch):
    """`nav PLATFORM`: once the game is in front, before the trip (none when it won't come: test_navigation)."""
    trip = SimpleNamespace(result="arrived", moves=[], chains=0, misses=0, hits=0, waits=0, kills=0,
                           time={"look": 0.0, "think": 0.0, "move": 0.0})
    nav = SimpleNamespace(go=lambda platform, x=None, seconds=None: seen.append("go") or trip,
                          tracker=SimpleNamespace(speeds={}))
    _hunter(monkeypatch, seen, nav=nav)
    assert cli.cmd_nav(cli.build_parser().parse_args(["nav", "3"])) == 0
    assert seen == [("record", "nav"), "hunter", "to game", ("ocr joined", 3.0), "freeze", "run once", "go"]


def test_nav_walk_freezes_once_after_to_game(seen, monkeypatch):
    """`nav --walk MINUTES`: once the game is in front, before the first trip."""
    from gamelab.behavior import walk
    from gamelab.control import rolling
    _hunter(monkeypatch, seen, nav=SimpleNamespace(), model=None)
    monkeypatch.setattr(walk, "walk", lambda nav, model, rng, minutes, log, save: seen.append("walk") or [])
    monkeypatch.setattr(retreat, "park", lambda hunter, log=None: seen.append("park") or SimpleNamespace(
        said=lambda: "parked"))
    monkeypatch.setattr(rolling, "ask", lambda seconds, name: {"folder": name})
    assert cli.cmd_nav(cli.build_parser().parse_args(["nav", "--walk", "1"])) == 0
    assert seen == [("record", "nav"), "hunter", "to game", ("ocr joined", 3.0), "freeze", "run once", "walk", "park"]


def test_nav_park_never_freezes(seen, monkeypatch):
    """`nav --park` lives seconds: a full collection (20-220 ms) would only delay the park."""
    monkeypatch.setattr(cli.window, "foreground_title", lambda: "MapleStory")
    monkeypatch.setattr(cli, "_park_map", lambda args: True)
    monkeypatch.setattr(cli, "_hunter", lambda args, **kw: seen.append("hunter") or SimpleNamespace(ocr_warm=None))
    out = SimpleNamespace(said=lambda: "parked", there=lambda: True, place=SimpleNamespace(why="the spot"),
                          result="there")
    monkeypatch.setattr(retreat, "park", lambda hunter, log=None: seen.append("park") or out)
    assert cli.cmd_nav(cli.build_parser().parse_args(["nav", "--park"])) == 0
    assert seen == [("record", "nav-park"), "hunter", "run once", "park"]


def test_a_hunting_commands_hunter_keeps_its_ocr_load_for_the_freeze(monkeypatch):
    """`_hunter` keeps perception.messages.warm's thread on the hunter it makes (`ocr_warm`), for `_freeze` to wait
    for; one that doesn't hunt (the pet's) or sends no keys (`hunt look`) has none."""
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.localization import mapdata, service
    from gamelab.perception import messages

    class Client:
        def __init__(self, name, **kw):
            self.welcome, self.why = {"pid": 1, "epoch": 1, "map": kw["map_id"]}, ""

        def ready(self, timeout):
            return True
    load = OcrLoad([])
    monkeypatch.setattr(messages, "warm", lambda: load)
    monkeypatch.setattr(service, "ServiceClient", Client)
    monkeypatch.setattr(mapdata, "load", lambda map_id: SimpleNamespace(id=map_id))
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore: SimpleNamespace(
        geo=SimpleNamespace(client=(0, 0))))
    monkeypatch.setattr(cli, "_fit_start", lambda title, fix: None)
    monkeypatch.setattr(hunter_mod, "Hunter", lambda eyes, keys, model, log, feed, **kw: SimpleNamespace())
    args = cli.build_parser().parse_args(["tour"])
    try:
        assert cli._hunter(args).ocr_warm is load
        assert cli._hunter(args, throws=False).ocr_warm is None
        assert cli._hunter(args, viewer=True).ocr_warm is None
    finally:
        cli._PERCEPTION.clear()
