"""gamelab.agent.build: her hunter built from the parts it's given (hunter_for, `_hunter`'s body since S1), never from
gamelab.__main__ (the agent layer can't import it: tests/test_architecture.py), and a hunt session's stack
(hunt_stack: the hunter, a fighting navigator and the tour, as `tour --loop` made them). gamelab.__main__'s dev
commands build through it with their own helpers (`_hunter`, `_MainParts`): tests/test_service.py,
test_window_size.py, test_bootstrap.py, test_chatbox.py, test_statcheck.py and test_freeze.py patch those on the
module and call `cli._hunter`."""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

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
                            senses=SimpleNamespace(window_fix=None, listeners=[]), looter=SimpleNamespace(push=None))
        h.wait_max_hp = lambda: h.asked.append("max HP") or True
        h.collapse_chat = lambda at_start, loop=None: h.asked.append(("chat", at_start, loop))
        h.read_stats = lambda at_start, loop=None: h.asked.append(("stats", at_start, loop))
        h.too_strong = lambda: h.asked.append("strong")
        h.regular_off = lambda why: h.asked.append(("regular off", why))
        h.checks_off = lambda **off: h.asked.append(("checks off", tuple(sorted(k for k, v in off.items() if v))))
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



def test_a_build_that_fails_once_its_perception_client_is_made_closes_that_client(monkeypatch):
    """A hunter whose build fails once its perception client is made (her eyes not calibrated for the client's size,
    a map too strong for her, ...) has that client closed before the failure goes on: nothing else holds it, and the
    agent, which builds her idle hunter again BUILD_AGAIN_S after a failure, would keep each one open, taking every
    state the service sends, for its whole life. One that won't close is said, the failure going on as it was; one
    built isn't closed."""
    made, clients = [], []
    _fakes(monkeypatch, made)

    class Client(SimpleNamespace):
        def close(self):
            self.closes += 1
            if self.name == "stuck":
                raise OSError("its pipe won't close")

    class Clients(Parts):
        def __init__(self, uncalibrated: bool, name: str = "agent"):
            super().__init__()
            self.uncalibrated, self.name = uncalibrated, name

        def perception(self, model, title, name, acts, throws=False, **kw):
            super().perception(model, title, name, acts, throws, **kw)
            clients.append(Client(name=self.name, closes=0))
            return clients[-1]

        def eyes(self, model, title, perception, restore):
            if self.uncalibrated:
                raise RuntimeError("not calibrated at 3840x2160 yet")
            return super().eyes(model, title, perception, restore)
    idle = build.BuildArgs(10002073, "agent")
    with pytest.raises(RuntimeError, match="not calibrated"):
        build.hunter_for(idle, Clients(uncalibrated=True), throws=False, restore=False)
    assert [c.closes for c in clients] == [1] and made == []
    parts = Clients(uncalibrated=True, name="stuck")
    with pytest.raises(RuntimeError, match="not calibrated"):
        build.hunter_for(idle, parts, throws=False, restore=False)
    said = ("log", "its perception client not closed (OSError: its pipe won't close)")
    assert clients[-1].closes == 1 and said in parts.calls
    h = build.hunter_for(idle, Clients(uncalibrated=False), throws=False, restore=False)
    assert h is made[-1] and h.feed is clients[-1] and clients[-1].closes == 0
    # Refused once built (a map too strong for her: behavior.safety.TooStrong, here a stand-in): closed the same.
    from gamelab.behavior import hunter as hunter_mod
    refused, built = RuntimeError("too strong for her"), hunter_mod.Hunter
    tour = build.BuildArgs(10002073, "tour", None, None, takes_low_hp=True, loop=True)

    def strong(*args, **kw):
        h = built(*args, **kw)
        h.too_strong = lambda: refused
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", strong)
    with pytest.raises(RuntimeError, match="too strong"):
        build.hunter_for(tour, Clients(uncalibrated=False, name="tour"))
    assert clients[-1].closes == 1


def test_a_sessions_start_takes_its_stop_through_its_steps_and_gives_it_back(monkeypatch):
    """The review of S1T-agent: a hunt session's start (hunter_for's `stopped`: its Stop's `stopping`, a held or a
    hard stop) takes nothing more once its stop says why (`refuse`: StopAsked), and through her start's steps
    (`stoppable_start`) her hunter is stoppable on it (Hunter.stop_asked: her looks' hands off, her plans refused) and
    her eyes' whole frames are refused once it says why (a frame's read brings the game forward for one it can't take),
    all as they were after them; none given (a dev command's, her idle hunter's), nothing changed. gamelab.__main__'s
    parts hand it to _fit_start and _eyes; none given, theirs is the dev commands' call as it was."""
    from gamelab import __main__ as cli
    from gamelab.agent.session import Stop
    from gamelab.behavior.safety import StopAsked
    stop, frames = Stop(), []
    hunter = SimpleNamespace(stoppable=False)
    eyes = SimpleNamespace(full_frames=lambda after, any_size=False: frames.append(after) or "frame")
    full = eyes.full_frames
    build.refuse(None)
    build.refuse(stop.stopping)  # (none asked)
    stop.ask("ctl stop")  # (a plain `ctl stop`: her park at the hunt's end is the agent's own)
    build.refuse(stop.stopping)
    with build.stoppable_start(hunter, eyes, stop.stopping):
        assert hunter.stoppable and not hunter.stop_asked() and eyes.full_frames(1.0) == "frame"
        stop.ask("`tour --loop`'s end", park=False)
        assert hunter.stop_asked()
        with pytest.raises(StopAsked):
            eyes.full_frames(2.0, any_size=True)
    assert frames == [1.0] and eyes.full_frames is full and hunter.stoppable is False
    assert not hasattr(hunter, "stop_asked")
    with pytest.raises(StopAsked):
        build.refuse(stop.stopping)
    with build.stoppable_start(hunter, eyes, None):
        assert hunter.stoppable is False and eyes.full_frames is full

    calls = []
    monkeypatch.setattr(cli, "_fit_start", lambda title, fix, **kw: calls.append(("fit", kw)))
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore=True, **kw: calls.append(("eyes", kw)))
    parts = cli._MainParts()
    parts.fit_start("MapleStory", "the fix")
    parts.fit_start("MapleStory", "the fix", stopped=stop.stopping)
    parts.eyes(None, "MapleStory", None, True)
    parts.eyes(None, "MapleStory", None, True, stopped=stop.stopping)
    parts.waits = False
    parts.eyes(None, "MapleStory", None, False)
    assert calls == [("fit", {}), ("fit", {"stopped": stop.stopping}), ("eyes", {}),
                     ("eyes", {"wait": True, "stopped": stop.stopping}), ("eyes", {"wait": False, "stopped": None})]


def test_a_sessions_start_the_lie_detector_stops_says_where_and_hands_over_the_hunter_its_steps_drove(monkeypatch):
    """The owner's answer 3 of 2026-11-22 (a Lie Detector as a hunt's start is built is one during the hunt): a hunt
    session's start (hunter_for's `stopped` given) stopped by the Lie Detector's alarm says where it was (its
    `at_start`: build.AtStart). In her start's steps (her chat box's check here: her HP's wait and her stat window's
    read are in the same block), the hunter they drove her with, handed over with its perception client open, for
    her retreat from it (`handed_over`; the Supervisor closes it after); in the size fix's wait (`_fit_start`), no
    hunter, its client closed as for any failure: SIZING once that wait had found the client at a size her eyes can't
    read (the alarm's `sizing`), else no why (its first look, before any read: the review of S1X-start-ld found it
    taken for SIZING, her idle hunter never asked to drive her). A dev command's start (no `stopped`), and any other
    failure, says nothing of it and closes its client, as before."""
    from gamelab.control import client
    made, clients = [], []
    _fakes(monkeypatch, made)

    class Client(SimpleNamespace):
        def close(self):
            self.closes += 1

    class Clients(Parts):
        def __init__(self, where: str):
            super().__init__()
            self.where = where

        def perception(self, model, title, name, acts, throws=False, **kw):
            super().perception(model, title, name, acts, throws, **kw)
            clients.append(Client(name=name, closes=0))
            return clients[-1]

        def fit_start(self, title, fix, **kw):
            if self.where in ("sizing", "first look"):  # (`_fit_start`'s: what its last look found, None at its first)
                alarmed = client.LieDetectorAlarm("Lie Detector seen at 12:00:00")
                alarmed.sizing = (3840, 2160) if self.where == "sizing" else None
                raise alarmed
            super().fit_start(title, fix)

        def eyes(self, model, title, perception, restore, **kw):
            return super().eyes(model, title, perception, restore)
    from gamelab.behavior import hunter as hunter_mod
    built = hunter_mod.Hunter

    def steps_raise(*args, **kw):  # (her chat box's check at the start: its plan refused with the alarm up)
        h = built(*args, **kw)

        def chat(at_start, loop=None):
            raise (client.LieDetectorAlarm("refused: the Lie Detector", alarm={"age": 0.2}) if parts.where == "steps"
                   else RuntimeError("her chat box not read"))
        h.collapse_chat = chat
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", steps_raise)
    tour = build.BuildArgs(10002073, "tour", None, None, takes_low_hp=True, loop=True)
    for where, stopped in (("steps", lambda: None), ("sizing", lambda: None), ("first look", lambda: None),
                           ("steps", None), ("other", lambda: None)):
        parts = Clients(where)
        with pytest.raises((client.LieDetectorAlarm, RuntimeError)) as e:
            build.hunter_for(tour, parts, stopped=stopped)
        at = getattr(e.value, "at_start", None)
        if where == "steps" and stopped is not None:
            assert at == build.AtStart(made[-1], None) and build.handed_over(e.value) is made[-1]
            assert clients[-1].closes == 0 and made[-1].feed is clients[-1] and e.value.alarm == {"age": 0.2}
        elif where in ("sizing", "first look"):
            assert at == build.AtStart(None, build.SIZING if where == "sizing" else None), where
            assert build.handed_over(e.value) is None and clients[-1].closes == 1
        else:  # (a dev command's start, and a failure that isn't the alarm: nothing said, its client closed)
            assert at is None and build.handed_over(e.value) is None and clients[-1].closes == 1, where
    assert len(clients) == 5


def test_a_sessions_start_checks_its_looks_with_the_sessions_checks_before_its_steps(monkeypatch):
    """The review of S1Z-ld-dialog: a hunt session's `checks` (agent.session.HuntSession.checks: the agent's pass
    dialog's, Supervisor._dialog_check) are her start's hunter's at each look and glance (Senses.checks,
    glance_checks) from before her start's steps, so one that raises at a step's look (agent.session.PassDialogUp: the
    dialog seen up, the game brought forward by her start) ends her start there, nothing more of it sent (her stat
    window not read), its perception client closed as for any failure; hunt_stack hands them on (the agent's host gives
    the session's); none given, none added."""
    from gamelab.agent.session import PassDialogUp
    made, clients = [], []
    _fakes(monkeypatch, made)
    from gamelab.behavior import hunter as hunter_mod
    built = hunter_mod.Hunter

    def looking(*args, **kw):  # (her chat box's check takes a look, its checks after it)
        h = built(*args, **kw)
        h.senses.checks, h.senses.glance_checks = [], []

        def chat(at_start, loop=None):
            h.asked.append(("chat", at_start, loop))
            for check in list(h.senses.checks):
                check(SimpleNamespace(t=1.0))
        h.collapse_chat = chat
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", looking)

    class Client(SimpleNamespace):
        def close(self):
            self.closes += 1

    class Steps(Parts):
        def perception(self, model, title, name, acts, throws=False, **kw):
            super().perception(model, title, name, acts, throws, **kw)
            clients.append(Client(name=name, closes=0))
            return clients[-1]

        def fit_start(self, title, fix, **kw):
            super().fit_start(title, fix)

        def eyes(self, model, title, perception, restore, **kw):
            return super().eyes(model, title, perception, restore)
    up = [False]

    def check(*_):
        if up[0]:
            raise PassDialogUp("the Lie Detector's pass dialog is up")
    tour = build.BuildArgs(10002073, "tour", None, None, takes_low_hp=True, loop=True)
    h = build.hunter_for(tour, Steps(), stopped=lambda: None, checks=[check])
    assert h.senses.checks == h.senses.glance_checks == [check] and clients[-1].closes == 0
    assert h.asked == ["max HP", ("chat", True, True), ("stats", True, True), "strong"]
    up[0] = True
    with pytest.raises(PassDialogUp):
        build.hunter_for(tour, Steps(), stopped=lambda: None, checks=[check])
    assert made[-1].asked == ["max HP", ("chat", True, True)] and clients[-1].closes == 1  # (no stats read)
    h = build.hunter_for(tour, Steps(), stopped=lambda: None)
    assert h.senses.checks == [] and h.senses.glance_checks == []
    stacks = []

    def handed(*a, **kw):  # (what hunt_stack hands her start: its checks; the stack's rest not built here)
        stacks.append(kw.get("checks"))
        raise LookupError("handed")
    monkeypatch.setattr(build, "hunter_for", handed)
    with pytest.raises(LookupError):
        build.hunt_stack(HuntPolicy(10002073), Steps(), checks=[check])
    assert stacks == [[check]]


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


def test_a_sessions_ways_and_ground_tie_never_carry_into_the_next(monkeypatch):
    """route.ROUTES and behavior.hunt.GROUND_TIE are the process's: each session's stack sets both, the policy's, or
    the process's own when it names none (OWN_WAYS, OWN_GROUND_TIE: the modules' own, as they were before any
    session's), so in the agent's long-lived process a hunt that names none after one that did (`ctl hunt --ways 3
    --ground-tie 0.2`, then `ctl hunt`) hunts as the process does. (They stayed the first one's for every hunt after
    it.)"""
    from gamelab.behavior import hunt, tour
    from gamelab.motion import route
    monkeypatch.setattr(route, "ROUTES", route.ROUTES)  # (put back after: hunt_stack sets them for the process)
    monkeypatch.setattr(hunt, "GROUND_TIE", hunt.GROUND_TIE)
    _fakes(monkeypatch, [])
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: SimpleNamespace(worth=None))
    assert (build.OWN_WAYS, build.OWN_GROUND_TIE) == (1, 0.0)  # (the modules' own)
    build.hunt_stack(HuntPolicy(10002073, 20.0, ways=3, ground_tie=0.2), Parts())
    assert (route.ROUTES, hunt.GROUND_TIE) == (3, 0.2)
    build.hunt_stack(HuntPolicy(10002073, 20.0), Parts())
    assert (route.ROUTES, hunt.GROUND_TIE) == (1, 0.0)
    build.hunt_stack(HuntPolicy(10002073, 20.0, ground_tie=0.1), Parts())
    assert (route.ROUTES, hunt.GROUND_TIE) == (1, 0.1)


def test_a_resumes_stack_is_built_on_the_hunter_befores_client_and_eyes_sending_nothing(monkeypatch):
    """At a resume after a Lie Detector (HuntSession's `again`: hunt_stack's `on`), her hunter is built afresh
    (hunter_again) on the hunter before's perception client and eyes, with its keys, config.toml's [keys], backpack's
    push, window fix and stats' run: no part asked (no client made, no fit, no eyes, a minimized game never brought
    back), no OCR load, nothing asked of the hunter at all (no chat box's collapse, no stat window's read, no HP wait,
    no too-strong check: the new hunter's own), her keys not published; its navigator and tour as at the start, the
    policy's ways and tie set."""
    from gamelab.behavior import hunt, tour
    from gamelab.control import keymap
    from gamelab.motion import route
    from gamelab.perception import messages
    made = []
    _fakes(monkeypatch, made)
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: SimpleNamespace(h=hunter, nav=nav, log=log, rng=rng,
                                                                                    worth=None))
    monkeypatch.setattr(keymap, "publish", lambda *a, **k: made.append("published") or True)
    monkeypatch.setattr(messages, "warm", lambda: made.append("warmed"))
    monkeypatch.setattr(route, "ROUTES", route.ROUTES)
    monkeypatch.setattr(hunt, "GROUND_TIE", hunt.GROUND_TIE)
    parts = Parts()
    before = SimpleNamespace(senses=SimpleNamespace(feed="the client", eyes="the eyes", window_fix="the fix"),
                             actions=SimpleNamespace(keys="her keys now"), model=SimpleNamespace(id=10002073),
                             config_keys="config keys", looter=SimpleNamespace(push="the push"), stats="her stats",
                             keys_read_at=123.0, attacks=SimpleNamespace(watch=SimpleNamespace(off="on no key")))
    policy = HuntPolicy(10002073, 10.0, seed=7, ways=2, ground_tie=0.3, kinds=frozenset({"slime"}))
    h, nav, tour = build.hunt_stack(policy, parts, on=before)
    assert parts.calls == [] and "published" not in made and "warmed" not in made
    assert h is made[-1] and (h.eyes, h.feed, h.keys, h.model) == ("the eyes", "the client", "her keys now",
                                                                   before.model)
    assert h.kw == {"low_hp": None, "potion_hp": 0.45, "attack": "choice", "run": "her stats"}
    assert (h.config_keys, h.looter.push, h.senses.window_fix) == ("config keys", "the push", "the fix")
    [told] = h.senses.listeners  # (the fix told of the new Senses' first look that passes, once: FixPassed)
    assert isinstance(told, build.FixPassed) and told.fix == "the fix"
    assert h.keys_read_at == 123.0 and h.asked == [("regular off", "on no key")] and not hasattr(h, "ocr_warm")
    assert nav.fighting and nav.rng.random() == random.Random(7).random() and tour.worth == {"slime"}
    assert (route.ROUTES, hunt.GROUND_TIE) == (2, 0.3)


# --- lab/settings.toml's [checks] and [alerts] in a hunt the agent runs (S1's settings) -------------------------------

def test_a_sessions_checks_off_are_built_into_its_hunter_at_its_start_and_at_a_resume(monkeypatch):
    """A hunt session's [checks] (its policy's, as lab/settings.toml had them when the hunt was asked for: agent.host's
    policy_of) are built into her hunter (BuildArgs.hunt, `_checks_off`): her loot, the key check and the out-of-darts
    and out-of-MP stops off on her hunter (Hunter.checks_off), her stat window not read and her chat box not collapsed
    at its start, said; at a resume's rebuild the same on the new hunter. All on (the default), none of that: her start
    reads both, nothing turned off, nothing said (as test_hunt_stack_is_tour_loops_stack_for_the_policy has it)."""
    from gamelab import settings
    from gamelab.behavior import hunt, tour
    from gamelab.motion import route
    monkeypatch.setattr(route, "ROUTES", route.ROUTES)  # (put back after: hunt_stack sets them for the process)
    monkeypatch.setattr(hunt, "GROUND_TIE", hunt.GROUND_TIE)
    made = []
    _fakes(monkeypatch, made)
    monkeypatch.setattr(tour, "Tour", lambda hunter, nav, log, rng: SimpleNamespace(worth=None))
    assert build.BuildArgs.hunt(HuntPolicy(10002073, 20.0)).checks == settings.Checks()
    every = ("key_check", "loot", "out_of_darts")  # (the fake's record: sorted)
    for off, asked in ((settings.Checks(loot=False, chat_box=False), [("checks off", ("loot",)), "max HP",
                                                                         ("stats", True, True), "strong"]),
                       (settings.Checks(stat_window=False, key_check=False, out_of_darts=False),
                        [("checks off", ("key_check", "out_of_darts")), "max HP", ("chat", True, True), "strong"]),
                       (settings.Checks(**{name: False for name in build.CHECKS}),
                        [("checks off", every), "max HP", "strong"])):
        parts = Parts()
        h, _, _ = build.hunt_stack(HuntPolicy(10002073, 20.0, checks=off), parts)
        assert h.asked == asked, off
        said = [c[1] for c in parts.calls if isinstance(c, tuple) and c[0] == "log" and "[checks]" in c[1]]
        assert len(said) == 1 and said[0].startswith("[checks] off for this hunt: ")
        assert all((build.CHECKS[name] in said[0]) is (getattr(off, name) is False) for name in build.CHECKS)
    # At a resume: the new hunter's the same (no start of its own to read or collapse anything).
    before = SimpleNamespace(senses=SimpleNamespace(feed="the client", eyes="the eyes", window_fix=None),
                             actions=SimpleNamespace(keys="her keys now"), model=SimpleNamespace(id=10002073),
                             config_keys="config keys", looter=SimpleNamespace(push="the push"), stats="her stats",
                             keys_read_at=None, attacks=SimpleNamespace(watch=SimpleNamespace(off=None)))
    h, _, _ = build.hunt_stack(HuntPolicy(10002073, 20.0, checks=settings.Checks(loot=False, key_check=False)),
                               Parts(), on=before)
    assert h.asked == [("checks off", ("key_check", "loot"))]
    h, _, _ = build.hunt_stack(HuntPolicy(10002073, 20.0), Parts(), on=before)
    assert h.asked == []


def test_a_hunt_the_agent_runs_pages_through_its_notifier_by_each_kinds_channels(monkeypatch):
    """Every hunter the agent builds is given its notifier's page (agent.build's `page`; agent.host gives
    LivePorts' Notifier.page to her idle hunter's build, a session's and a resume's): her own pages (her key check's,
    her stat window's: safety.pager), her backpack's pushes (as alert "backpack") and her vitals' ("vitals") go each to
    its [alerts] channels as lab/settings.toml has them at the page, on the notifier's thread: the hunt's own thread
    never waits for the PC's beeps (control.alarm.page, about 1.2 s); her pet food's doubt so too, through the agent's
    one PetCare's page ("pet_food"). With none given (a dev command's), her pages are the PC's at once
    (safety.page_here) and her backpack's and vitals' the phone's, as before."""
    import threading
    import time

    from gamelab import settings
    from gamelab.agent.ports import Notifier, routed
    from gamelab.behavior.safety import page_here, pager
    from gamelab.control import alarm, notify
    sent = []

    def beeps(title, text):  # (control.alarm.page: its beeps take a while)
        time.sleep(0.4)
        sent.append(("pc", title, threading.current_thread().name))
    monkeypatch.setattr(alarm, "page", beeps)
    monkeypatch.setattr(notify, "phone", lambda title, text, critical=False, log=None: sent.append(
        ("phone", title, critical, threading.current_thread().name)))
    monkeypatch.setattr(notify, "load_mail", lambda: {"to": ["a text address"]})
    monkeypatch.setattr(notify, "mail", lambda cfg, subject, text, log=None: sent.append(
        ("text", subject, threading.current_thread().name)))
    settings.save({"alerts": {"key_check": ["pc", "phone"], "stat_window": ["text"], "backpack": [],
                              "vitals": ["phone"]}})
    notifier = Notifier(routed(lambda line: None), log=lambda line: None)
    made = []
    _fakes(monkeypatch, made)
    what = build.BuildArgs(10002073, "tour", None, None, takes_low_hp=True, loop=True)
    h = build.hunter_for(what, Parts(), page=notifier.page)
    assert h.page == notifier.page and pager(h) == notifier.page
    t0 = time.monotonic()
    pager(h)("MapleStory: the attack key", "x", False, "key_check")
    pager(h)("MapleStory: her stat window", "x", True, "stat_window")
    assert h.looter.push.full("Etc")
    h.vitals.push("Her potions", "x", False)
    assert time.monotonic() - t0 < 0.2  # (none of it on the hunt's own thread)
    assert notifier.flush(10.0)
    on = "gamelab-notifier"
    assert sent == [("pc", "MapleStory: the attack key", on), ("phone", "MapleStory: the attack key", False, on),
                    ("text", "MapleStory: her stat window", on), ("phone", "Her potions", False, on)]
    settings.save({"alerts": {"backpack": ["phone"]}})  # (read at each page)
    h.looter.push.clear("Etc")
    h.looter.push.full("Etc")
    assert notifier.flush(10.0) and sent[-1] == ("phone", "Backpack full", False, on)
    # Her pet food's doubt: the agent's one PetCare pages through the same notifier (agent.care's PetFeature gives it
    # _paged's page), as alert pet_food.
    from gamelab.agent import care
    settings.save({"alerts": {"pet_food": ["text"]}})
    care._paged(SimpleNamespace(ports=SimpleNamespace(notifier=notifier)))("MapleStory: her pet food", "x", False,
                                                                          "pet_food")
    assert notifier.flush(10.0) and sent[-1] == ("text", "MapleStory: her pet food", on)
    # A dev command's: no page given, the PC's at once and the phone's, as before.
    h = build.hunter_for(what, Parts())
    assert not hasattr(h, "page") and pager(h) is page_here
    sent.clear()
    pager(h)("MapleStory: the attack key", "x", False, "key_check")
    assert sent == [("pc", "MapleStory: the attack key", threading.current_thread().name)]
    pushed = []
    monkeypatch.setattr(notify, "bark", lambda cfg, title, text, level="critical", call=False, log=None, sound=None:
                        pushed.append((title, level)))
    h.looter.push.full("Use")
    assert pushed == [("Backpack full", "active")]


def test_a_hunts_start_pages_through_the_page_it_was_built_with(monkeypatch):
    """Her start's own steps page (her stat window's stop at a hunt's start, or a window that may still be open as the
    Lie Detector comes: behavior.statcheck through safety.pager), so the build gives her hunter its `page` (the agent's
    notifier's: hunter_for's) before them: a page at her start goes there, by its [alerts] channels, never at once at
    the PC from the hunt's own thread (control.alarm.page: the tests' refusal). The review of S1V-settings found it
    untested: given after her start's steps, her stat window's stop at a hunt's start paged the PC itself."""
    from gamelab.behavior import hunter as hunter_mod
    from gamelab.behavior.safety import pager
    made, paged = [], []
    _fakes(monkeypatch, made)
    fake = hunter_mod.Hunter

    def hunter(*a, **kw):  # (her stat window's read at her start pages, as statcheck's stop does)
        h = fake(*a, **kw)
        h.read_stats = lambda at_start, loop=None: pager(h)("MapleStory: her stat window", "x", True, "stat_window")
        return h
    monkeypatch.setattr(hunter_mod, "Hunter", hunter)
    what = build.BuildArgs(10002073, "tour", None, None, takes_low_hp=True, loop=True)
    h = build.hunter_for(what, Parts(), page=lambda title, text, critical, kind: paged.append((title, critical, kind)))
    assert h is made[-1] and paged == [("MapleStory: her stat window", True, "stat_window")]
