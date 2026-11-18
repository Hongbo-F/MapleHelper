"""gamelab.agent.build: her hunter built from the parts it's given (hunter_for, `_hunter`'s body since S1), never from
gamelab.__main__ (the agent layer can't import it: tests/test_architecture.py), and a hunt session's stack
(hunt_stack: the hunter, a fighting navigator and the tour, as `tour --loop` made them). gamelab.__main__'s dev
commands build through it with their own helpers (`_hunter`, `_MainParts`): tests/test_service.py,
test_window_size.py, test_bootstrap.py, test_chatbox.py, test_statcheck.py and test_freeze.py patch those on the
module and call `cli._hunter`."""

import random
from pathlib import Path
from types import SimpleNamespace

from gamelab.agent import build
from gamelab.agent.session import HuntPolicy


class Parts:
    """build.Parts, faked: what each was asked, in turn (`calls`), the game's client at `client` px."""

    def __init__(self, client=(1366, 768)):
        self.calls, self.client = [], client
        self.cfg = SimpleNamespace(keys=SimpleNamespace(name="config keys"), game_window_title="MapleStory")

    def setup(self):
        self.calls.append("setup")
        return self.cfg, None, None

    def log(self, text):
        self.calls.append(("log", text))

    def perception(self, model, title, name, acts, throws=False, **kw):
        self.calls.append(("perception", model.id, title, name, acts, throws, kw))
        return SimpleNamespace(name=name)

    def size_fix(self, title, perception):
        self.calls.append(("size_fix", title, perception.name))
        return "the fix"

    def fit_start(self, title, fix):
        self.calls.append(("fit_start", title, fix))

    def eyes(self, model, title, perception, restore):
        self.calls.append(("eyes", model.id, title, perception.name, restore))
        return SimpleNamespace(geo=SimpleNamespace(client=self.client))


def _fakes(monkeypatch, made):
    """The rest of hunter_for's world faked: her keys at the start, the map, the OCR's load and the Hunter (made with
    what it was given, `made`): one that hunts (her max HP waited for, her chat box and stat window read at the
    start, not too strong)."""
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.control import keymap
    from gamelab.localization import mapdata
    from gamelab.perception import messages
    monkeypatch.setattr(keymap, "at_start", lambda keys: SimpleNamespace(keys="her keys",
                                                                         source="config.toml's [keys]"))
    monkeypatch.setattr(mapdata, "load", lambda map_id: SimpleNamespace(id=map_id))
    monkeypatch.setattr(messages, "warm", lambda: "the OCR's load")

    def hunter(eyes, keys, model, log, feed, **kw):
        h = SimpleNamespace(eyes=eyes, keys=keys, model=model, log=log, feed=feed, kw=kw, asked=[], max_hp=840,
                            senses=SimpleNamespace(window_fix=None))
        h.wait_max_hp = lambda: h.asked.append("max HP") or True
        h.collapse_chat = lambda at_start, loop=None: h.asked.append(("chat", at_start, loop))
        h.read_stats = lambda at_start, loop=None: h.asked.append(("stats", at_start, loop))
        h.too_strong = lambda: h.asked.append("strong")
        h.navigator = lambda fighting, rng: SimpleNamespace(fighting=fighting, rng=rng, model=model)
        made.append(h)
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", hunter)


def test_hunter_for_calls_only_its_parts(monkeypatch):
    """hunter_for builds her hunter with its parts alone (a fake Parts here, no gamelab.__main__): her config, her keys
    said, the perception client named for the command (its mode too) that acts and tells her throws (and the further
    options it's given, the agent's), the client set right at the start (a command that hunts), her eyes, the OCR's
    load kept, what a command that hunts reads at its start (`loop` from what it's built for, or given), and the fix
    on her looks at the game's own size; a viewer acts on nothing; build.py imports nothing of gamelab.__main__."""
    import ast
    made = []
    _fakes(monkeypatch, made)
    parts = Parts()
    what = build.BuildArgs(10002073, "tour", None, 0.5, takes_low_hp=True, loop=True)
    h = build.hunter_for(what, parts, perception_kw={"server_pid": 7}, low_hp=0.5, attack="choice")
    assert parts.calls == ["setup", ("log", "her keys: config.toml's [keys]"),
                           ("perception", 10002073, "MapleStory", "tour", True, True, {"server_pid": 7}),
                           ("size_fix", "MapleStory", "tour"), ("fit_start", "MapleStory", "the fix"),
                           ("eyes", 10002073, "MapleStory", "tour", True)]
    assert h is made[-1] and h.log == parts.log and h.feed.name == "tour"
    assert h.kw == {"low_hp": 0.5, "attack": "choice"}
    assert h.config_keys is parts.cfg.keys and h.ocr_warm == "the OCR's load" and h.senses.window_fix == "the fix"
    assert h.asked == [("chat", True, True), ("stats", True, True), "strong"]  # (--low-hp 0.5, a share: no max HP)

    # `hunt look`: a viewer (no keys, no throws, no fix, the game never brought back), named with its mode.
    parts = Parts()
    h = build.hunter_for(build.BuildArgs(10002073, "hunt", "look", None, takes_low_hp=True), parts, viewer=True)
    assert parts.calls[2:] == [("perception", 10002073, "MapleStory", "hunt-look", False, False, {}),
                               ("eyes", 10002073, "MapleStory", "hunt-look", False)]
    assert h.ocr_warm is None and h.asked == [] and h.senses.window_fix is None

    # A command's args, as gamelab.__main__'s parser gives them, as what it's built for.
    from gamelab import __main__ as cli
    assert build.BuildArgs.of(cli.build_parser().parse_args(["tour", "--loop", "--map", "10002073"])) == \
        build.BuildArgs(10002073, "tour", None, None, True, True)
    assert build.BuildArgs.of(cli.build_parser().parse_args(["hunt", "kill"])).name == "hunt-kill"
    assert build.BuildArgs.of(cli.build_parser().parse_args(["nav", "3"])).takes_low_hp is False

    path = Path(build.__file__)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            assert "__main__" not in (node.module or ""), "gamelab.agent.build imports gamelab.__main__"


def test_hunt_stack_is_tour_loops_stack_for_the_policy(monkeypatch):
    """A session's stack (hunt_stack): her hunter as `tour --loop`'s (its perception client "tour", what a command
    that hunts reads at its start: her max HP waited for with no --low-hp; the hunt loop's `loop`), with the policy's
    low HP, potion HP and attack; a fighting
    navigator and the tour with the policy's seed; the tour's kinds and the route's ways and grounds' tie the
    policy's."""
    from gamelab.behavior import hunt, tour
    from gamelab.motion import route
    monkeypatch.setattr(route, "ROUTES", route.ROUTES)  # (put back after: hunt_stack sets them for the process)
    monkeypatch.setattr(hunt, "GROUND_TIE", hunt.GROUND_TIE)
    made = []
    _fakes(monkeypatch, made)
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: SimpleNamespace(h=hunter, nav=nav, log=log, rng=rng,
                                                                                    worth=None))
    parts = Parts()
    policy = HuntPolicy(10002073, 20.0, attack="choice", potion_hp=0.5, seed=7, ways=3, ground_tie=0.2,
                        kinds=frozenset({"green-mushroom"}))
    hunter, nav, t = build.hunt_stack(policy, parts)
    assert hunter is made[-1] and hunter.kw == {"low_hp": None, "potion_hp": 0.5, "attack": "choice"}
    assert parts.calls[2] == ("perception", 10002073, "MapleStory", "tour", True, True, {})
    assert hunter.asked == ["max HP", ("chat", True, True), ("stats", True, True), "strong"]
    assert nav.fighting and nav.rng.random() == random.Random(7).random() and t.h is hunter and t.nav is nav
    assert t.rng.random() == random.Random(7).random() and t.log == parts.log
    assert t.worth == {"green-mushroom"} and route.ROUTES == 3 and hunt.GROUND_TIE == 0.2
