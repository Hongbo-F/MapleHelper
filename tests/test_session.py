"""A hunt session (gamelab.agent.session.HuntSession) and the Supervisor's driver of it (Supervisor.run_session): its
stack built at its start and afresh at a resume after an answered Lie Detector (decision 2; the owner's answer 5 of
2026-11-19), on the client and eyes before, nothing of the stack before carried into the resumed segment, its client's
backlog dropped, its damage book closed and the stack before collected; each segment's Grind re-pointing what it sets
on its hunter and navigator, each segment's end typed from what escaped it (no log grepped) and through the one end
handler (its time up's park too), its stop in memory (and a hard stop: no park, her retreat or park cancelled), each
segment's own telemetry, a gc freeze after its start and after each resume's build; the wait on the Lie Detector's
alarm (its clear, its settle, a test never seen, the Truth Booth, ten minutes unanswered, a stop), the alarm over a
failure, no resume after a safety stop (decision 4) nor without the time for a segment, no park wanted after the Truth
Booth, the alarm unanswered or the game gone, the game window gone for a minute ending it (on the real Senses), one
reason for its end whatever escapes it, and nothing she perceived before the wait kept after it (slow, on the
simulator). Fakes for the ports, the clock and the segments' Grind; the simulator where it's the real stack that's
built afresh (sim.scenarios.Sim.session; the golden traces loop_tree_lie_detector_resume, loop_tree_safety_stop_session
and loop_tree_lie_detector_age_out)."""

import dataclasses
import functools
import math
from types import SimpleNamespace

import pytest

from gamelab.agent import session as sessions
from gamelab.agent.session import (FRONT_QUIET_S, GAME_GONE_S, TAKEN_BY, Failed, FrontTaken, FrontWatch, GameGone,
                                   GameWatch, HuntPolicy, HuntSession, HuntStopped, LieDetected, Over, Segment, Stop,
                                   Stopped, TakenOver, TimeUp)
from gamelab.agent.supervisor import RESUME_SETTLE_S, TICK_S, UNSEEN_TEST_S, Supervisor, WantedPark
from gamelab.behavior import retreat
from gamelab.behavior.darts import OutOfDarts, OutOfMp
from gamelab.behavior.grind import Grind as REAL_GRIND  # (the real one, before any test fakes it: _resumed's)
from gamelab.behavior.retreat import Place, Retreat
from gamelab.behavior.safety import SafetyStop, StopAsked
from gamelab.control import alarm, client

EPOCH = 1_700_000_000.0  # the fake clock's wall time at its monotonic 0
NOTICE = {"age": 0.2, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": False}  # a refusal's payload
WENT = Retreat(0.0, Place(27, None, "a safe platform", 3.0), "arrived", 4.0, (27, 80.0))
REAL_AWAY = retreat.away  # (her real retreat, before any test fakes it: _resumed's)


class Clock:
    """A fake clock (the ports' and the session's: monotonic, time, sleep): its time moves by sleep alone."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def monotonic(self) -> float:
        return self.t

    def time(self) -> float:
        return EPOCH + self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


class Ports:
    """The Supervisor's ports, faked: the game window there, in front, the player up, the clock `clock`; the Lie
    Detector's alarm as `alarm(t)` says at the clock's time (None: not up); pages kept."""

    def __init__(self, clock: Clock, alarm=lambda t: None):
        self.clock, self._alarm, self.pages = clock, alarm, []
        self.window = SimpleNamespace(present=lambda: True, minimized=lambda: False, in_front=lambda: True)
        self.alarm = SimpleNamespace(info=lambda: self._alarm(self.clock.t))
        self.input = SimpleNamespace(up=lambda: True)
        self.notifier = SimpleNamespace(page=lambda title, text, critical=True, kind="hunt_stop": self.pages.append(
            (round(self.clock.t, 2), title, text, kind)), flush=lambda timeout=None: True)


def _cycle(at: float, clear: float, forms=("mini-game notice", "mini-game"), seen_first="mini-game notice",
           shown: float | None = None):
    """A Lie Detector's alarm up from `at` until `clear` (the fake clock's), its record as the player writes it: its
    `forms` those seen in the cycle so far, as its watchdog adds each, the first from the sighting and the rest `shown`
    s after it (None: the warning's lead it was first seen as, control.alarm.WARNING_LEAD_S, the mini-game's board 10 s
    after its notice; at once after a test seen first)."""
    lead = alarm.WARNING_LEAD_S.get(seen_first, 0.0) if shown is None else shown

    def info(t):
        if not at <= t < clear:
            return None
        return {"reason": "lie_detector", "at": EPOCH + at, "form": forms[0], "seen_first": seen_first,
                "retreat_s": 9.0, "forms": list(forms if t >= at + lead else forms[:1])}
    return info


def _runners(monkeypatch, ends: list, seen: list | None = None):
    """The segments' Grind faked (gamelab.behavior.grind.Grind, as Segment.run makes it): each made with the session's
    tour, log and patrol (a patrol of its own if none), its making said in `seen`, its run ending as `ends` says in
    turn (an exception raised, else returned as its report; a callable called first, then what it returns is) after
    `run_s` s of the clock its tour's hunter has (`clock`), its minutes kept, and what that hunter held as it ran
    (`held`: its memory, drops and ledger). The ones made."""
    from gamelab.behavior import grind
    made = []

    class Runner:
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.log = tour, log
            self.patrol = patrol if patrol is not None else SimpleNamespace(belief=object())
            made.append(self)
            if seen is not None:
                seen.append("grind")

        def run(self, minutes):
            self.minutes = minutes
            self.held = {name: getattr(self.tour.h, name, None) for name in ("memory", "drops", "ledger")}
            if seen is not None:
                seen.append("run")
            end = ends.pop(0)
            if callable(end) and not isinstance(end, BaseException):
                end = end()
            clock = getattr(self.tour.h, "clock", None)
            if clock is not None:
                clock.sleep(getattr(end, "run_s", 30.0))
            if isinstance(end, BaseException):
                raise end
            return end
    monkeypatch.setattr(grind, "Grind", Runner)
    return made


def _ran(error: BaseException, run_s: float) -> BaseException:
    """`error`, raised `run_s` s into a segment's run (_runners)."""
    error.run_s = run_s
    return error


def _senses() -> SimpleNamespace:
    """A fake hunter's senses: what a session hooks on them (GameWatch: `waits`, `listeners`) and what her retreats
    and parks do (the session's cancel, behavior.retreat.retreat_to_safety: `checks`, `glance_checks`)."""
    return SimpleNamespace(waits=[], listeners=[], checks=[], glance_checks=[])


def _session(clock: Clock, policy: HuntPolicy | None = None, built: list | None = None, **kw) -> HuntSession:
    """A session on `clock` with a fake stack (a hunter that says into `said`, its memory, drops and ledger, its senses,
    a navigator and a tour), built when it starts and afresh at a resume (each build in `built`: a fake's builds send
    nothing, so its `again` is its `build` unless one is given); no gc freeze unless asked."""
    said = []

    def build(policy):
        h = SimpleNamespace(log=said.append, clock=clock, memory=object(), drops=object(), ledger=object(),
                            ocr_warm=None, senses=_senses())
        stack = h, SimpleNamespace(), SimpleNamespace(h=h)
        if built is not None:
            built.append(stack)
        return stack
    kw.setdefault("again", lambda policy, before: build(policy))
    kw.setdefault("freeze", False)
    s = HuntSession(policy or HuntPolicy(10002073, 10.0), build, clock=clock, log=said.append, **kw)
    s.said = said
    return s


@pytest.fixture
def went(monkeypatch):
    """Her retreats and parks faked (behavior.retreat.away, as retreat_to_safety calls it): each one's terms kept
    (label, kind, its seconds), and `WENT` how each went (there)."""
    terms = []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        terms.append((why.label, why.kind, why.seconds))
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    return terms


def test_a_policys_attack_is_choice_unless_it_names_one_as_her_hunts_today():
    """A HuntPolicy that names no attack hunts with the attack choice (behavior.attacks: Lucky Seven, the regular
    attack to finish a monster and with her MP under a cast), as her hunts do today: `tour --loop`'s --attack, which
    C29 forwards to `ctl hunt` only when it's given, and lab/settings.toml's [hunt] attack, which `ctl hunt` takes
    without one, both "choice". (It was "regular": the regular attack alone.)"""
    from gamelab import __main__ as cli
    from gamelab import settings
    assert HuntPolicy(10002073).attack == "choice"
    assert cli.build_parser().parse_args(["tour", "--loop"]).attack == settings.DEFAULT.hunt.attack == "choice"
    assert HuntPolicy(10002073, attack="regular").attack == "regular"


def test_the_stack_is_built_at_its_start_and_afresh_at_each_resume(monkeypatch, went):
    """A session's stack is built at its start and afresh at a resume after an answered Lie Detector (the owner's
    answer 5 of 2026-11-19), by `again(policy, the hunter before)` (the agent's, the simulator's); the resumed segment
    hunts with the new hunter, navigator and tour, its hunter's stop the session's and stoppable; a second start is
    refused. With no `again` the resume fails closed (the review of U2): over (Over.BUILD_FAILED) and raised, nothing
    built again and nothing of the stack before touched, never the start's whole build in its place (live: a new
    perception client, the size fit with Alt+Enter, a minimized game brought forward, her start's reads)."""
    clock, built = Clock(), []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock, built=built)
    assert Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session) is Over.TIME_UP
    assert len(built) == 2 and (session.hunter, session.nav, session.tour) == built[1]
    assert session.hunter is not built[0][0] and len(session.segments) == 2 and session.resumes == 1
    assert session.hunter.stop_asked == session.stop.asked and session.hunter.stoppable
    with pytest.raises(RuntimeError):
        session.start()

    clock, built, closed = Clock(), [], []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock, built=built, again=None)
    build = session.build

    def booked(policy):  # (a hunter with a damage book: a resume's build closes it first)
        stack = build(policy)
        stack[0].attacks = SimpleNamespace(book=SimpleNamespace(close=lambda: closed.append(True)))
        return stack
    session.build = booked
    with pytest.raises(RuntimeError, match=r"no build afresh on its perception client and eyes \(`again`\)"):
        Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session)
    assert session.over is Over.BUILD_FAILED and len(built) == 1 and session.hunter is built[0][0]
    assert len(session.segments) == 1 and closed == []  # (nothing of the stack before touched: its book still open)
    assert ("session: an error in the resume's build (RuntimeError: no build afresh on its perception client and "
            "eyes (`again`): the hunt doesn't resume)") in session.said

    clock, built, asked = Clock(), [], []
    made = _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])

    def again(policy, before):
        asked.append((policy, before))
        h = SimpleNamespace(log=lambda line: None, clock=clock, memory=object(), drops=object(), ledger=object(),
                            ocr_warm=None, senses=_senses())
        return h, SimpleNamespace(), SimpleNamespace(h=h)
    session = _session(clock, built=built, again=again)
    assert Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session) is Over.TIME_UP
    assert len(built) == 1 and asked == [(session.policy, built[0][0])]
    assert made[1].tour is session.tour and session.hunter is not built[0][0] and session.hunter.stoppable


def test_a_start_the_lie_detector_stops_is_built_again_from_scratch_once_it_is_answered(monkeypatch, went):
    """The owner's answer 3 of 2026-11-22, in a session: the Lie Detector's alarm raised out of its start's build (the
    agent's hunter_for: her chat box's check, say) is one during the hunt, not Over.BUILD_FAILED raised. `alarmed()`
    told at once (the agent's reply), her retreat from it driven by the hunter her start's steps drove her with
    (agent.build.AtStart: handed over, its perception client closed after it), kept with the session's retreats;
    halted, and at the clear, RESUME_SETTLE_S on, its whole start built again (HuntSession.start_again: `build`, never
    `again`, there being no stack to build on), then `started()` and its segment to the time up. `start_again` only
    for a start the Lie Detector stopped (RuntimeError before its start, or with a stack of its own); `rebuild` none
    with no stack of its own."""
    from gamelab.agent.build import AtStart
    clock, built, told, closed = Clock(), [], [], []
    _runners(monkeypatch, ["report"])
    session = _session(clock, built=built)
    build = session.build

    def start(policy):  # (her start's steps; the alarm come at 1001.0: refused there, the steps' hunter handed over)
        if not built and clock.t < 1030.0:
            clock.sleep(1.0)
            h = SimpleNamespace(log=session.said.append, senses=SimpleNamespace(
                feed=SimpleNamespace(close=lambda: closed.append(clock.t)), **vars(_senses())))
            alarmed = client.LieDetectorAlarm("refused: the Lie Detector", alarm=NOTICE)
            alarmed.at_start = AtStart(h)
            raise alarmed
        return build(policy)
    session.build = start
    with pytest.raises(RuntimeError, match="only after the Lie Detector stopped it"):
        session.start_again()  # (not started yet)
    sup = Supervisor(Ports(clock, _cycle(1001.0, 1040.0)))
    assert sup.run_session(session, started=lambda: told.append(("started", clock.t)),
                           alarmed=lambda: told.append(("alarmed", clock.t))) is Over.TIME_UP
    assert told == [("alarmed", 1001.0), ("started", told[1][1])] and 1042.0 <= told[1][1] <= 1042.0 + TICK_S
    assert went == [("LIE DETECTOR", "lie_detector", 9.0), ("PARK", "park", retreat.PARK_S)]
    assert [r["for"] for r in session.retreats] == ["the Lie Detector", "the hunt's time up"]
    assert closed == [1001.0] and len(built) == 1 and session.hunter is built[0][0]
    assert (session.resumes, session.lie_detectors, len(session.segments)) == (1, 1, 1)
    assert session.deadline == pytest.approx(1000.0 + 600.0)  # (its minutes from its first start)
    with pytest.raises(RuntimeError, match="only after the Lie Detector stopped it"):
        session.start_again()  # (a stack of its own)
    blank = _session(Clock())
    blank.started = 1000.0  # (started, its start stopped: no stack of its own)
    with pytest.raises(RuntimeError, match="built afresh only once its start has built one"):
        blank.rebuild()


def test_nothing_of_the_stack_before_carries_into_the_resumed_segment(monkeypatch, went):
    """Across a resume the next segment's Grind is given no patrol (it makes its own) and the tour built afresh, whose
    hunter holds a memory, drops and ledger of its own as it runs, none of the first segment's (the fakes'; the
    simulator's real ones: the test after this one)."""
    clock = Clock()
    made = _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock)
    Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session)
    first, second = made
    assert second.patrol is not first.patrol and session.patrol is second.patrol and second.tour is not first.tour
    assert second.tour.h is session.hunter and session.hunter is not first.tour.h
    assert all(second.held[name] is not first.held[name] for name in ("memory", "drops", "ledger"))


def test_on_the_simulator_the_resumed_segment_has_a_stack_of_its_own_on_the_same_feed_and_eyes():
    """On the simulator's stack (_resumed: the real Grind, retreat and park), the resumed segment's Grind has a patrol
    and belief, a hunter, navigator and tour of its own, and at its first pass her hunter holds a memory, drops and
    ledger of its own, none the first's; it looks through the same feed and eyes, and her stats' run is the first's
    (HerStats's `run`)."""
    out = _resumed()
    assert out["resumes"] == 1
    assert all(out["afresh"].values()), out["afresh"]
    assert out["same feed"] and out["same eyes"] and out["same run"], out


def test_a_resumed_segment_rebinds_every_hook_grind_set():
    """On the simulator's stack: each segment's Grind points what it sets on its hunter and navigator at itself (or at
    its target-first planner) as its hunt runs: grind.Grind's making, the attack lock's watch and the escort's
    set-aside; Hunt.run, the looter's yield and the monsters a look missed, her attacks' unseen. The resumed segment's
    are the resumed Grind's, on its own hunter; and once the session is over, what Hunt.run and Grind.run put back on
    each hunter is as it was before that hunter's first Grind."""
    out = _resumed()
    assert len(out["bound"]) == 2
    for i, owners in enumerate(out["bound"]):
        assert owners and all(owner == i for owner in owners.values()), (i, owners)
    assert out["restored"] == [True, True]


@functools.lru_cache(maxsize=1)
def _resumed() -> dict:
    """A session on the simulator (Tree Dungeon, loop_tree_lie_detector_resume's world), the Lie Detector seen 15 s
    in and answered at once: at each segment's Grind's first pass, which segment's Grind (0, 1), itself or its
    target-first planner, each hook of its hunter and navigator that's a callable is bound to (the landing asks are a
    flag), and the memory, drops and ledger her hunter holds then; whether the second segment's Grind has another
    patrol, belief, hunter, navigator and tour than the first's, its first pass another memory, drops and ledger, the
    same feed and eyes and her stats' run the first's; whether, after the session, the hooks Hunt.run and Grind.run
    put back on each hunter are as they were before its first Grind. Its tests take no fixture that fakes what it runs
    (her retreat: `went`; the Grind: `_runners`), so whichever runs it first, it runs the same (a worker that runs both
    runs it once)."""
    from gamelab.behavior import grind
    from gamelab.sim import scenarios
    if not scenarios.available(scenarios.TREE):
        pytest.skip("needs Tree Dungeon's game data (gamedata/data)")
    assert retreat.away is REAL_AWAY and grind.Grind is REAL_GRIND, "_resumed runs on the real retreat and Grind"
    base = scenarios.SCENARIOS["loop_tree_lie_detector_resume"]

    def owner(fn, made):
        me = getattr(fn, "__self__", None)
        cells = [c.cell_contents for c in (getattr(fn, "__closure__", None) or ())]
        for i, g in enumerate(made):
            if me is g or me is getattr(g, "tp", None) or any(c is g for c in cells):
                return i
        return None

    def fn(sim):
        made, bound, held, befores = [], [], [], []

        class Seen(REAL_GRIND):
            def __init__(self, *a, **k):
                h = a[0].h
                befores.append({"h": h, "unseen": h.looter.unseen, "yields": h.looter.yield_to,
                                "lock": h.actions.lock_watch})
                super().__init__(*a, **k)
                made.append(self)

            def _pass(self):
                if len(bound) < len(made) and made[-1] is self:
                    h, nav = self.h, self.nav
                    hooks = {"looter.unseen": h.looter.unseen, "looter.yield_to": h.looter.yield_to,
                             "attacks.unseen": getattr(h.attacks, "unseen", None),
                             "landing_asks": nav.landing_asks, "lock_watch": h.actions.lock_watch,
                             "set_aside": getattr(nav.escort, "set_aside", None)}
                    bound.append({k: owner(v, made) for k, v in hooks.items() if callable(v)})
                    held.append({"memory": h.memory, "drops": h.drops, "ledger": h.ledger})
                return super()._pass()
        grind_was = grind.Grind
        grind.Grind = Seen
        try:
            session = sim.session(HuntPolicy(sim.model.id, 1.8))
            sim.player.lie_detector(sim.clock.now + 15.0, "mini-game notice", answered_s=1.0)
            _, over, _ = scenarios._run_session(sim, session)
        finally:
            grind.Grind = grind_was
        a, b = made
        afresh = {name: len(held) == 2 and held[1][name] is not held[0][name] for name in ("memory", "drops", "ledger")}
        afresh.update(patrol=b.patrol is not a.patrol, belief=b.patrol.belief is not a.patrol.belief,
                      hunter=b.h is not a.h, nav=b.nav is not a.nav, tour=b.tour is not a.tour)
        return {"bound": bound, "resumes": session.resumes, "over": over.value, "afresh": afresh,
                "same feed": b.h.senses.feed is a.h.senses.feed, "same eyes": b.h.senses.eyes is a.h.senses.eyes,
                "same run": b.h.stats.run_start == a.h.stats.run_start,
                "restored": [(x["h"].looter.unseen, x["h"].looter.yield_to) == (x["unseen"], x["yields"])
                             and x["h"].actions.lock_watch is x["lock"] for x in befores]}
    return scenarios.run_scenario(dataclasses.replace(base, fn=fn, limit=300.0, expects=()))["result"]


def _raised_in(module: str, error: BaseException) -> BaseException:
    """`error` as raised by code of module `module` (its frame's __name__)."""
    try:
        exec("raise error", {"__name__": module, "error": error})
    except BaseException as e:
        return e
    raise AssertionError("not raised")


def test_each_escaped_exception_is_its_typed_end():
    """What escapes a segment, typed (Segment.end_of), so no log is grepped: the Lie Detector alarm (before
    client.PlayerError, its base), a stop asked for, every other stop, the game gone, the player's error, and anything
    else by the innermost of gamelab's modules it was raised in; nothing escaped: its time up."""
    seen = client.LieDetectorAlarm("Lie Detector on screen: all input stopped", alarm=NOTICE)
    assert Segment.end_of(seen) == LieDetected(seen) and Segment.end_of(seen).raised is seen
    stop = StopAsked()
    assert Segment.end_of(stop) == Stopped(stop) and Segment.end_of(stop).raised is stop
    for stop in (SafetyStop(300.0, 2.0, 5, 378.0), OutOfDarts(32, 28.4, 0.35, said=""), OutOfMp(30.0, 40.0, 12.5)):
        assert Segment.end_of(stop) == HuntStopped(stop)
    from gamelab.behavior.keycheck import KeyCheckStop
    from gamelab.behavior.statcheck import StatWindowStop
    for kind in (KeyCheckStop, StatWindowStop):
        assert isinstance(Segment.end_of(kind.__new__(kind)), HuntStopped)
    gone = GameGone("no game window for 60 s")
    assert Segment.end_of(gone) == Failed(gone, "game")
    refused = client.PlayerError("the player refused it")
    assert Segment.end_of(refused) == Failed(refused, "player")
    for module, where in (("gamelab.localization.senses", "perception"), ("gamelab.perception.eyes", "perception"),
                          ("gamelab.control.navigator", "navigator"), ("gamelab.control.mover", "navigator"),
                          ("gamelab.behavior.hunt", "other"), ("numpy.core", "other")):
        error = _raised_in(module, ValueError("no dot"))
        assert Segment.end_of(error) == Failed(error, where), module
    assert TimeUp("report").raised is None and TimeUp("report").report == "report"


def test_stop_is_in_memory_and_the_hunter_reads_it(monkeypatch, went):
    """A session's stop (Stop: in place of lab/stop_hunt.json): asked from anywhere, by whom and when, and cleared; its
    hunter reads it (Hunter.stop_asked, set at the session's start): StopAsked at its next look; a hunter with none
    has no stop asked (a dev command's hunt ends by Ctrl+C in its console: no lab file asks it since S1). A stop asked
    while the session waits on the Lie Detector ends it there, with no resume."""
    from gamelab.behavior.hunter import Hunter
    clock = Clock()
    stop = Stop(clock)
    assert not stop.asked() and stop.at is None
    stop.ask("ctl stop")
    assert stop.asked() and (stop.by, stop.at) == ("ctl stop", EPOCH + 1000.0) and stop.parks
    stop.clear()
    assert not stop.asked() and stop.by is None
    stop.ask("`tour --loop`'s end", park=False)  # (a held stop's: no park of the agent's own at its end) ...
    stop.ask("ctl stop")  # (... whatever's asked after it)
    assert stop.asked() and not stop.parks and not stop.now
    stop.clear()
    assert stop.parks

    h = Hunter.__new__(Hunter)
    h.stoppable, h.retreating, h.asked, h._stop_wait, h.senses = True, False, False, 0.0, _senses()
    h._stop_now(None)  # (no session: none asked)
    session = HuntSession(HuntPolicy(10002073, 10.0), lambda p: (h, SimpleNamespace(), SimpleNamespace(h=h)),
                          clock=clock, freeze=False)
    session.start()
    assert h.stop_asked == session.stop.asked
    h._stop_now(None)  # (the session's hunter: its Stop not asked yet)
    session.stop.ask("ctl stop")
    with pytest.raises(StopAsked):
        h._stop_now(None)

    # Asked while it waits on the Lie Detector (`ctl stop` from the control pipe's thread): over, no resume.
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock)

    def ask():  # (between the looks at the alarm, 10 s into the wait)
        if clock.t >= 1040.0:
            session.stop.ask("ctl stop")
    assert Supervisor(Ports(clock, _cycle(1030.0, 1e9))).run_session(session, between=ask) is Over.STOPPED
    assert len(session.segments) == 1 and session.resumes == 0 and clock.t < 1041.0
    assert "session: stopped while halted (ctl stop): no resume" in session.said


def test_each_segment_records_its_own_tour_telemetry(monkeypatch, went):
    """Each segment starts its own telemetry (the session's `telemetry`, as `tour --loop` recorded "tour" for its
    map: gamelab.agent's loop gives it its file) before its Grind is made, and is recorded in the session (its start,
    the minutes it was given: the time left, the wait counted; its end and how)."""
    clock, seen = Clock(), []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"], seen)
    session = _session(clock, HuntPolicy(10002073, 10.0),
                       telemetry=lambda name, map_id: seen.append(("telemetry", name, map_id)))
    Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session)
    assert seen == [("telemetry", "tour", 10002073), "grind", "run"] * 2
    first, second = session.segments
    assert (first.started, first.minutes, first.ended, first.end.what) == (1000.0, 10.0, 1030.0, "the Lie Detector")
    assert second.started == pytest.approx(1060.0 + RESUME_SETTLE_S, abs=TICK_S)
    assert second.minutes == pytest.approx((1600.0 - second.started) / 60.0) and second.end == TimeUp("report")
    assert "hunt done: report" in str(session.report())


def test_a_session_freezes_after_its_start_and_after_each_resumes_build(monkeypatch, went):
    """The session's own gc freeze (gcstats.freeze) after its stack is built (its OCR's load waited for first, 3 s at
    most) and before its first segment, and again after a resume's build and before its segment; none with `freeze`
    off (the simulator's)."""
    clock, seen = Clock(), []
    monkeypatch.setattr("gamelab.gcstats.freeze", lambda: seen.append("freeze") or (123456, 0.05))
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"], seen)
    load = SimpleNamespace(join=lambda timeout=None: seen.append(("ocr joined", timeout)))

    def build(policy):
        seen.append("build")
        h = SimpleNamespace(log=seen.append, clock=clock, ocr_warm=load, senses=_senses())
        return h, SimpleNamespace(), SimpleNamespace(h=h)
    session = HuntSession(HuntPolicy(10002073, 10.0), build, clock=clock, log=seen.append,
                          again=lambda policy, before: build(policy))
    Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session)
    assert seen.count("freeze") == 2 and seen.count("build") == 2
    second = len(seen) - 1 - seen[::-1].index("build")
    first, rest = seen[:second], seen[second:]
    for part in (first, rest):
        assert part.index("build") < part.index(("ocr joined", 3.0)) < part.index("freeze") < part.index("grind")
    assert seen.count("session: 123,456 objects frozen for the garbage collector in 50 ms") == 2
    seen.clear()
    _runners(monkeypatch, ["report"], seen)
    Supervisor(Ports(clock)).run_session(HuntSession(HuntPolicy(10002073, 10.0), build, clock=clock,
                                                     log=seen.append, freeze=False))
    assert "freeze" not in seen and ("ocr joined", 3.0) not in seen


def test_a_resume_drops_the_clients_backlog_closes_her_book_and_lets_the_stack_before_be_collected(monkeypatch,
                                                                                                    went):
    """At a resume (HuntSession.rebuild, run once the segment that ended on the Lie Detector has returned): the hunter
    before's damage book closed and the events its perception client holds that nothing drained dropped, both before
    the new stack is built (by `again`, given the hunter before); the new drop store takes no strip searched before
    then (DropStore.strips_since: the clock at the resume); the segment's end kept without its frames; the GameWatch on
    the new hunter's looks; its build said after the resume's line; the client, the new hunter's too, not closed; and
    the gc freeze after it finds the stack before collected (the hunter in a reference cycle, as every real one is:
    nothing holds it by then)."""
    import gc
    import weakref
    from gamelab.behavior import grind
    from gamelab.behavior.ledger import DropStore
    clock, order, said = Clock(), [], []
    ends = [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"]

    class Runner:  # (the segments' Grind, keeping nothing of the stack it ran on)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, SimpleNamespace(belief=object())

        def run(self, minutes):
            end = ends.pop(0)
            clock.sleep(getattr(end, "run_s", 30.0))
            if isinstance(end, BaseException):
                raise end
            return end
    monkeypatch.setattr(grind, "Grind", Runner)

    class Feed:
        events = ["an event of the wait"]

        def drain_events(self, upto=None):
            order.append(("drained", len(self.events), upto))
            self.events = []
            return []

        def close(self):
            order.append("closed")
    feed = Feed()

    class Hunter(SimpleNamespace):  # (one a weakref takes)
        pass

    def hunter():
        h = Hunter(log=said.append, clock=clock, memory=object(), ledger=object(), ocr_warm=None, drops=DropStore(),
                   senses=SimpleNamespace(waits=[], listeners=[], checks=[], glance_checks=[], feed=feed),
                   attacks=SimpleNamespace(book=SimpleNamespace(close=lambda: order.append("book closed"))))
        h.me = h  # (a reference cycle, as a real Hunter's hooks make)
        return h
    stacks = [hunter()]
    alive = weakref.ref(stacks[0])

    def build(policy):
        h = stacks.pop()
        return h, SimpleNamespace(), SimpleNamespace(h=h)

    def again(policy, before):
        order.append(("again", before is alive()))
        h = hunter()
        return h, SimpleNamespace(), SimpleNamespace(h=h)

    def freeze():
        gc.collect()
        order.append(("freeze", alive() is None))
        return 1, 0.0
    monkeypatch.setattr("gamelab.gcstats.freeze", freeze)
    session = HuntSession(HuntPolicy(10002073, 10.0), build, clock=clock, log=said.append, again=again)
    assert Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session) is Over.TIME_UP
    assert order == [("freeze", False), "book closed", ("drained", 1, None), ("again", True), ("freeze", True)]
    assert session.hunter.drops.strips_since == session.segments[1].started
    assert session.segments[0].end.raised.__traceback__ is None
    assert session.game.passed in session.hunter.senses.listeners
    resumed = next(i for i, line in enumerate(said) if line.startswith("session: resumed (1)"))
    assert said[resumed + 1].startswith("session: her hunter, navigator and tour built afresh on its perception client")


def test_a_resume_whose_build_fails_and_the_stops_asked_while_it_builds(monkeypatch, went):
    """A resume's build that raises ends the session (Over.BUILD_FAILED) and goes on raised, said with its part, the
    stack before still the session's and nothing of it let go. A hard stop asked while it builds (the build sends
    nothing) runs no segment after it (Over.STOPPED, said, no park wanted); asked as the resume begins, nothing is
    built. A held stop (`tour --loop`'s end: agent.session.Stop.stopping) is the same, a park wanted after it, the
    guard's (`_held_before`). A `ctl stop` asked while it builds is the resumed segment's to end at its first look (its
    hunter stoppable, the session's stop its own) and she parks."""
    from gamelab.agent.states import State
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])

    def broken(policy, before):
        raise RuntimeError("her hunter not built")
    session = _session(clock, again=broken)
    with pytest.raises(RuntimeError, match="her hunter not built"):
        Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session)
    assert session.over is Over.BUILD_FAILED and len(session.segments) == 1 and session.hunter.stoppable
    assert "session: an error in the resume's build (RuntimeError: her hunter not built)" in session.said

    def fake(policy, before):
        h = SimpleNamespace(log=lambda line: None, clock=clock, memory=object(), drops=object(), ledger=object(),
                            ocr_warm=None, senses=_senses())
        return h, SimpleNamespace(), SimpleNamespace(h=h)

    clock, went[:] = Clock(), []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock, again=lambda policy, before: session.stop.ask("ctl stop --now", now=True)
                       or fake(policy, before))
    sup = Supervisor(Ports(clock, _cycle(1030.0, 1060.0)))
    assert sup.run_session(session) is Over.STOPPED and len(session.segments) == 1 and sup.wanted_park is None
    assert "session: stopped now (ctl stop --now) before its next segment: no park, no resume" in session.said
    assert went == [("LIE DETECTOR", "lie_detector", 9.0)]

    # ... and asked as the resume begins (HUNTING again, from the control pipe's thread): nothing built.
    real = Supervisor._to
    for now in (True, False):  # (the hard stop; the held stop, `tour --loop`'s end: no park of the agent's own)
        clock, went[:], built = Clock(), [], []
        _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
        session = _session(clock, built=built)

        def to(self, state, *a, now=now, **k):
            real(self, state, *a, **k)
            if state is State.HUNTING and session.lie_detectors and not session.stop.asked():
                session.stop.ask("ctl stop --now" if now else "`tour --loop`'s end", now=now, park=now)
        monkeypatch.setattr(Supervisor, "_to", to)
        sup = Supervisor(Ports(clock, _cycle(1030.0, 1060.0)))
        assert sup.run_session(session) is Over.STOPPED
        assert len(built) == 1 and len(session.segments) == 1 and went == [("LIE DETECTOR", "lie_detector", 9.0)]
        if now:
            assert sup.wanted_park is None
        else:  # (`_held_before`: a park wanted, the guard's)
            assert sup.wanted_park is not None and sup.wanted_park.by == str(StopAsked(held=True))
            assert any(line.endswith("(before its next segment)") for line in session.said), session.said
        monkeypatch.setattr(Supervisor, "_to", real)

    # ... a held stop asked while it builds: built, but no segment runs after it, a park wanted (the guard's).
    clock, went[:], built = Clock(), [], []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock, built=built, again=lambda policy, before: session.stop.ask("`tour --loop`'s end",
                                                                                        park=False)
                       or fake(policy, before))
    sup = Supervisor(Ports(clock, _cycle(1030.0, 1060.0)))
    assert sup.run_session(session) is Over.STOPPED and len(session.segments) == 1
    assert session.hunter is not built[0][0] and sup.wanted_park.by == str(StopAsked(held=True))
    assert went == [("LIE DETECTOR", "lie_detector", 9.0)]

    clock, went[:] = Clock(), []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0),
                           lambda: _ran(StopAsked(), 1.0) if session.hunter.stoppable and session.hunter.stop_asked()
                           else "report"])
    session = _session(clock, again=lambda policy, before: session.stop.ask("ctl stop") or fake(policy, before))
    assert Supervisor(Ports(clock, _cycle(1030.0, 1060.0))).run_session(session) is Over.STOPPED
    assert len(session.segments) == 2 and isinstance(session.segments[1].end, Stopped)
    assert went == [("LIE DETECTOR", "lie_detector", 9.0), ("STOP ASKED", "park", retreat.PARK_S)]


def test_an_answered_lie_detector_resumes_the_same_session_after_its_settle(monkeypatch, went):
    """The Lie Detector: her retreat within her window, then the wait, the alarm looked at every TICK_S; cleared, the
    session resumes RESUME_SETTLE_S later for its time left (the wait counted), once; a cycle whose test was never
    seen (its forms the warning's alone: owner question 36) not before its warning's lead and UNSEEN_TEST_S more from
    its sighting; ten minutes' budget, the second segment given what's left of it."""
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock)
    sup = Supervisor(Ports(clock, _cycle(1030.0, 1050.0)))
    assert sup.run_session(session) is Over.TIME_UP and session.resumes == 1 and session.lie_detectors == 1
    assert went == [("LIE DETECTOR", "lie_detector", 9.0), ("PARK", "park", retreat.PARK_S)]
    resumed = session.segments[1].started
    assert 1050.0 + RESUME_SETTLE_S <= resumed <= 1050.0 + RESUME_SETTLE_S + TICK_S
    assert session.segments[1].minutes == pytest.approx((1600.0 - resumed) / 60.0)
    assert [r["for"] for r in session.retreats] == ["the Lie Detector", "the hunt's time up"]
    assert sup.last_outcome.there and sup.wanted_park is None
    assert any(line.startswith("session: resumed (1)") for line in session.said)

    # Its test never seen (the forms its warning's alone), cleared 5 s on: not before 10 + 10 s from its sighting.
    clock, went[:] = Clock(), []
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock)
    Supervisor(Ports(clock, _cycle(1030.0, 1035.0, forms=("mini-game notice",)))).run_session(session)
    assert session.segments[1].started >= 1030.0 + 10.0 + UNSEEN_TEST_S
    # ... its sighting as the countdown's box (its window named the same: never taken for the test).
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "report"])
    session = _session(clock)
    Supervisor(Ports(clock, _cycle(1030.0, 1035.0, forms=("countdown",), seen_first="countdown box"))).run_session(
        session)
    assert session.segments[1].started >= 1030.0 + 15.0 + UNSEEN_TEST_S


def test_no_resume_without_the_time_for_a_segment_or_with_resume_off(monkeypatch, went):
    """Cleared with the session not resumable, it's over with no park of the Supervisor's own: under the shortest
    segment left (Over.TIME_UP), or with resume off (Over.LIE_DETECTOR); a park wanted (by "lie detector", for the
    guard, by hand or not) unless her retreat got her there."""
    for policy, clear, over in ((HuntPolicy(10002073, 1.5), 1040.0, Over.TIME_UP),
                                (HuntPolicy(10002073, 10.0, resume=False), 1040.0, Over.LIE_DETECTOR)):
        clock = Clock()
        _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0)])
        session, went[:] = _session(clock, policy), []
        sup = Supervisor(Ports(clock, _cycle(1030.0, clear)))
        assert sup.run_session(session) is over and session.resumes == 0 and len(session.segments) == 1
        assert went == [("LIE DETECTOR", "lie_detector", 9.0)]  # (no park after it)
        assert sup.last_outcome.there and sup.wanted_park is None  # (her retreat got her there)
    monkeypatch.setattr(retreat, "away", lambda *a, **k: Retreat(0.0, None, "too late"))
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0)])
    sup = Supervisor(Ports(clock, _cycle(1030.0, 1040.0)))
    assert sup.run_session(_session(clock, HuntPolicy(10002073, 10.0, resume=False))) is Over.LIE_DETECTOR
    assert sup.wanted_park == WantedPark("after the Lie Detector", False, EPOCH + clock.t, "lie detector")


def test_the_truth_booth_and_an_alarm_left_unanswered_end_the_session_with_a_page(monkeypatch, went):
    """The Truth Booth seen in the cycle (its alarm's forms) ends the session at once, paged: the map to confirm; an
    alarm still up `alarm_wait_s` into the wait ends it too, paged; neither resumes, nor parks her."""
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0)])
    session = _session(clock)
    ports = Ports(clock, _cycle(1030.0, 1e9, forms=("mini-game notice", "mini-game", "truth booth")))
    assert Supervisor(ports).run_session(session) is Over.TRUTH_BOOTH and session.resumes == 0
    assert ports.pages == [(1040.0, "MapleStory: Truth Booth", "Truth Booth: the hunt is over; clear the alarm and "
                            "confirm the map", "truth_booth")]  # (in its forms 10 s on, with the board: `_cycle`)
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0)])
    session, went[:] = _session(clock, HuntPolicy(10002073, 30.0)), []
    ports = Ports(clock, _cycle(1030.0, 1e9))
    assert Supervisor(ports).run_session(session) is Over.UNANSWERED
    assert ports.pages == [(pytest.approx(1630.0, abs=TICK_S), "MapleStory: the Lie Detector unanswered",
                            "The Lie Detector wasn't answered in 10 minutes: the hunt is over", "lie_detector")]
    assert went == [("LIE DETECTOR", "lie_detector", 9.0)]

    # Her retreat came out short ("too late": a test seen first), which wants a park: after either end no park is
    # wanted all the same, said ([SUP] 4.1 (4), 4.2: she may not be where she was; the guard's note from C24).
    monkeypatch.setattr(retreat, "away", lambda *a, **k: Retreat(0.0, None, "too late"))
    for forms, policy, over, why in ((("mini-game notice", "mini-game", "truth booth"), HuntPolicy(10002073, 30.0),
                                      Over.TRUTH_BOOTH, "she may be on another map"),
                                     (("mini-game notice", "mini-game"), HuntPolicy(10002073, 30.0), Over.UNANSWERED,
                                      "she may not be where she was")):
        clock = Clock()
        _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0)])
        session = _session(clock, policy)
        sup = Supervisor(Ports(clock, _cycle(1030.0, 1e9, forms=forms)))
        assert sup.run_session(session) is over and sup.last_outcome.outcome == "too late"
        assert sup.wanted_park is None, sup.wanted_park
        assert (f"session: no park wanted after it ({why}), not the one her retreat left (not parked: too late)"
                in session.said)


def test_a_stop_ends_the_session_and_a_safety_stop_never_resumes(monkeypatch, went):
    """A stop ends the session by its end handler (paged first, her retreat by its terms), with its own reason and no
    resume: the safety stop (decision 4, its terms SAFETY's), another stop, a stop asked for (a park's terms); with the
    Lie Detector's alarm up meanwhile, her retreat the Lie Detector's and the stop's reason all the same."""
    for stop, over, terms in ((SafetyStop(300.0, 2.0, 5, 378.0), Over.SAFETY_STOP, ("SAFETY STOP", "stop", 60.0)),
                              (OutOfDarts(32, 28.4, 0.35, said=""), Over.STOP, ("OUT OF DARTS", "stop", 60.0)),
                              (StopAsked(), Over.STOPPED, ("STOP ASKED", "park", retreat.PARK_S))):
        clock = Clock()
        _runners(monkeypatch, [_ran(stop, 20.0), "never"])
        monkeypatch.setattr("gamelab.control.alarm.keep_recent", lambda s, name: "kept")
        session, went[:] = _session(clock), []
        ports = Ports(clock)
        assert Supervisor(ports).run_session(session) is over and session.resumes == 0
        assert len(session.segments) == 1 and session.segments[0].end.raised is stop and went == [terms]
        assert [p[1] for p in ports.pages] == ([] if stop.page() is None else [stop.page()[0]])
    clock = Clock()
    monkeypatch.setattr(client, "alarm_retreat", lambda: (1.0, 9.0, "mini-game notice"))  # (the alarm file's)
    _runners(monkeypatch, [_ran(SafetyStop(300.0, 2.0, 5, 378.0), 30.0)])
    session, went[:] = _session(clock), []
    assert Supervisor(Ports(clock, _cycle(1029.0, 1e9))).run_session(session) is Over.SAFETY_STOP
    assert went == [("LIE DETECTOR", "lie_detector", 9.0)] and session.lie_detectors == 0


def test_a_failure_ends_the_session_and_goes_on_raised(monkeypatch, went):
    """Anything else a segment raises ends the session (Over.ERROR; the game gone, Over.GAME_GONE) and goes on
    raised, untouched (the agent's loop handles it); a start that fails is Over.BUILD_FAILED, raised too."""
    for error, over in ((ValueError("no dot"), Over.ERROR), (GameGone("no window"), Over.GAME_GONE)):
        clock = Clock()
        _runners(monkeypatch, [_ran(error, 10.0)])
        session = _session(clock)
        with pytest.raises(type(error)) as e:
            Supervisor(Ports(clock)).run_session(session)
        assert e.value is error and session.over is over and not went

    def broken(policy):
        raise RuntimeError("the perception service refused")
    session = HuntSession(HuntPolicy(10002073, 10.0), broken, clock=Clock(), freeze=False)
    with pytest.raises(RuntimeError):
        Supervisor(Ports(Clock())).run_session(session)
    assert session.over is Over.BUILD_FAILED and session.end(Over.ERROR) is False  # (one reason, once)


def test_whatever_escapes_a_session_ends_it_once_said_where(monkeypatch, went):
    """What escapes a session past its start other than its segment's failure (`between()` raising in the wait on the
    Lie Detector: C24's vitals drain; the alarm's port; Ctrl+C) ends it, Over.ERROR, before it goes on raised, said with
    the part it failed in: the agent's loop never has a session raise that isn't over. A reason given before stays
    (one, once): an end handler that fails after a stop ended it (its `on_outcome`) leaves it STOPPED, said too."""
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock)

    def between():
        raise OSError("the vitals tap failed")
    with pytest.raises(OSError):
        Supervisor(Ports(clock, _cycle(1030.0, 1e9))).run_session(session, between=between)
    assert session.over is Over.ERROR and session.resumes == 0
    assert "session: over on an error in the wait on the Lie Detector (OSError: the vitals tap failed)" in session.said

    class Interrupted(BaseException):  # (as Ctrl+C is: no Exception)
        pass
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock)
    ports = Ports(clock, _cycle(1030.0, 1e9))
    looks = iter(range(10**6))

    def info():  # (the alarm's port interrupted at its 9th look: in the wait)
        if next(looks) == 8:
            raise Interrupted("interrupted")
        return _cycle(1030.0, 1e9)(clock.t)
    ports.alarm = SimpleNamespace(info=info)
    with pytest.raises(Interrupted):
        Supervisor(ports).run_session(session)
    assert session.over is Over.ERROR
    assert "session: over on an error in the wait on the Lie Detector (Interrupted: interrupted)" in session.said

    clock = Clock()
    _runners(monkeypatch, [_ran(StopAsked(), 20.0)])
    session = _session(clock)

    def told(outcome, by):
        raise RuntimeError("the note wasn't written")
    with pytest.raises(RuntimeError):
        Supervisor(Ports(clock), on_outcome=told).run_session(session)
    assert session.over is Over.STOPPED
    assert "session: an error in a segment's end (RuntimeError: the note wasn't written)" in session.said


def test_time_up_parks_her_through_the_end_handler_by_parks_at_end(monkeypatch, went):
    """A segment's time up goes through the one end handler (Supervisor._after) as every other end does: she parks
    there because the segment says so (Segment.parks_at_end), with the session's cancel; a segment that didn't say so
    wouldn't park her."""
    clock, cancels = Clock(), []
    real = retreat.retreat_to_safety

    def kept(session, terms, cancel=None, **kw):
        cancels.append(cancel)
        return real(session, terms, cancel, **kw)
    monkeypatch.setattr(retreat, "retreat_to_safety", kept)
    _runners(monkeypatch, ["report"])
    session = _session(clock)
    sup = Supervisor(Ports(clock))
    assert sup.run_session(session) is Over.TIME_UP and went == [("PARK", "park", retreat.PARK_S)]
    assert cancels == [session.cancel] and sup.done.end == "report" and sup.last_outcome.by == "the hunt's time up"
    assert [r["for"] for r in session.retreats] == ["the hunt's time up"]
    monkeypatch.setattr(Segment, "parks_at_end", False)
    clock, went[:] = Clock(), []
    _runners(monkeypatch, ["report"])
    session = _session(clock)
    assert Supervisor(Ports(clock)).run_session(session) is Over.TIME_UP and went == [] and not session.retreats


def test_the_alarm_wins_over_a_failure_but_not_over_the_game_gone(monkeypatch, went):
    """A segment that fails while the Lie Detector's alarm is up (a look lost to the test's board, say: LookLost in the
    mover's settle, before the hunt stands still for it) ends on the Lie Detector all the same ([SUP] 4.1 (2)): the
    failure said, her retreat within her window, the wait, then the resume (decision 2). The game gone with the alarm
    up still ends the session (Over.GAME_GONE, raised): no retreat could go, and a resume would act on a game
    relaunched meanwhile."""
    monkeypatch.setattr(client, "alarm_retreat", lambda: (1.0, 9.0, "mini-game notice"))  # (the alarm file's)
    clock = Clock()
    lost = _raised_in("gamelab.localization.senses", ValueError("a look lost to the board"))
    _runners(monkeypatch, [_ran(lost, 30.0), "report"])
    session = _session(clock)
    assert Supervisor(Ports(clock, _cycle(1029.0, 1060.0))).run_session(session) is Over.TIME_UP
    assert session.lie_detectors == 1 and session.resumes == 1
    assert went == [("LIE DETECTOR", "lie_detector", 9.0), ("PARK", "park", retreat.PARK_S)]
    first = session.segments[0].end
    assert isinstance(first, LieDetected) and first.raised.__cause__ is lost
    assert ("session: the hunt failed with the Lie Detector's alarm up (perception: ValueError: a look lost to the "
            "board): the Lie Detector's end") in session.said

    clock, went[:] = Clock(), []
    gone = GameGone("no game window for 60 s")
    _runners(monkeypatch, [_ran(gone, 30.0)])
    session = _session(clock)
    with pytest.raises(GameGone):
        Supervisor(Ports(clock, _cycle(1029.0, 1e9))).run_session(session)
    assert session.over is Over.GAME_GONE and went == [] and session.lie_detectors == 0


def test_a_hard_stop_ends_the_session_with_no_park_and_cancels_her_retreat_or_park(monkeypatch, went):
    """The session's Stop asked `now` (a hard stop: `ctl stop --now`, every input stopped) ends it, Over.STOPPED,
    whatever ended its segment (the Lie Detector's alarm up too), with no end handler: no page, no retreat, no park, no
    wait, no resume; and no park wanted after it, whatever her retreat or park in it left (owner question 73: the
    review of C22 found one left by its segment's end, none by its wait on the Lie Detector). Asked while her retreat
    or park runs (from another thread), the session's cancel, which every retreat and park of the session's driver is
    given, ends it at her next look. A stop that isn't now is as before (a park's terms:
    test_a_stop_ends_the_session_and_a_safety_stop_never_resumes); a run_once's retreat (the dev commands', the
    simulator's hunts') has no cancel, as before."""
    stop = Stop(Clock(), cancel := retreat.Cancel())
    stop.ask("ctl stop")
    assert stop.asked() and not stop.now and not cancel.is_set()
    stop.ask("ctl stop --now", now=True)
    assert stop.now and cancel.is_set() and stop.by == "ctl stop --now"
    stop.clear()
    assert not stop.asked() and not stop.now

    # In a segment: StopAsked at her next look, the alarm down, then up since before it; no retreat, nothing paged.
    for alarm_at in (1e9, 1015.0):
        clock = Clock()
        session = _session(clock)

        def now():
            session.stop.ask("ctl stop --now", now=True)
            return _ran(StopAsked(), 20.0)
        _runners(monkeypatch, [now])
        ports = Ports(clock, _cycle(alarm_at, 1e9))
        sup = Supervisor(ports)
        assert sup.run_session(session) is Over.STOPPED and went == [] and ports.pages == []
        assert session.resumes == 0 and session.lie_detectors == 0 and session.cancel.is_set()
        assert sup.wanted_park is None
        assert any(line.startswith("session: stopped now (ctl stop --now): no park, no resume (its segment's end: "
                                   "stopped") for line in session.said)

    # While her Lie Detector retreat runs: it ends at her next plan (the cancel's check), the session over in the wait.
    terms = []

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        terms.append((why.kind, before_play is not None))
        if why.kind == "lie_detector":
            session.stop.ask("ctl stop --now", now=True)
            with pytest.raises(retreat.Cancelled):
                before_play()  # (her next plan: not sent)
            return Retreat(0.0, None, "cancelled")
        return WENT
    monkeypatch.setattr(retreat, "away", away)
    clock = Clock()
    _runners(monkeypatch, [_ran(client.LieDetectorAlarm("x", alarm=NOTICE), 30.0), "never"])
    session = _session(clock)
    sup = Supervisor(Ports(clock, _cycle(1030.0, 1040.0)))
    assert sup.run_session(session) is Over.STOPPED and session.resumes == 0 and len(session.segments) == 1
    assert terms == [("lie_detector", True)] and sup.last_outcome.outcome == "cancelled"
    assert "session: stopped while halted (ctl stop --now): no resume" in session.said
    assert sup.wanted_park is None  # (none of her retreat's, cut short: the hard stop's end)

    # While she parks at the time up: her park ends at its next look, not parked, and no park wanted after it.
    terms.clear()

    def parking(h, seen, why, log=None, rng=None, *, before_play=None):
        terms.append((why.kind, before_play is not None))
        session.stop.ask("ctl stop --now", now=True)
        with pytest.raises(retreat.Cancelled):
            before_play()
        return Retreat(0.0, None, "cancelled")
    monkeypatch.setattr(retreat, "away", parking)
    clock = Clock()
    _runners(monkeypatch, ["report"])
    session = _session(clock)
    sup = Supervisor(Ports(clock))
    assert sup.run_session(session) is Over.TIME_UP and terms == [("park", True)]
    assert sup.last_outcome.outcome == "cancelled" and sup.wanted_park is None

    # A run_once's (the dev commands', the simulator's) has none: as before.
    terms.clear()
    clock = Clock()
    from gamelab.agent.supervisor import FnActivity

    def hunt():
        raise StopAsked()
    h = SimpleNamespace(log=lambda line: None, senses=_senses())
    monkeypatch.setattr(retreat, "away", lambda h, seen, why, log=None, rng=None, *, before_play=None: (
        terms.append((why.kind, before_play is not None)), WENT)[1])
    with pytest.raises(StopAsked):
        Supervisor(Ports(clock)).run_once(FnActivity("tour", h, hunt))
    assert terms == [("park", False)]


def test_a_session_over_already_builds_nothing_and_runs_no_segment(went):
    """The review of S1S-stop (the C22 review's probe for its item 44): run_session with its session over already
    (Over.STOPPED: ended before it ran) builds nothing (its start sends keys live: agent.build.hunter_for's size fix,
    chat box and stat window), runs no segment and returns why it's over, said. Its stack had been built all the
    same."""
    clock, built = Clock(), []
    session = _session(clock, built=built)
    session.end(Over.STOPPED)
    sup = Supervisor(Ports(clock))
    assert sup.run_session(session) is Over.STOPPED
    assert built == [] and session.hunter is None and session.segments == [] and went == []
    assert "session over: stopped (0 segment(s), 0 resume(s))" in session.said


def test_the_game_window_gone_for_a_minute_ends_the_session_with_no_park(monkeypatch, went):
    """Hunting with no game window (the feed's fault "gone"), she stands still as for any fault (Senses.regain, as
    Hunt.run meets LookLost: owner question 44), and GAME_GONE_S of it in a row ends the session: GameGone from the
    session's hook on her Senses (GameWatch: Senses.waits), raised out of regain, her segment's end Failed where
    "game", Over.GAME_GONE, raised, with no park and none wanted (after a relaunch she's at login or in town). The game
    minimized meanwhile, or a look that passes, starts it afresh; the perception service not reached for a while
    doesn't. On the real Senses and feed (test_feed's), with the segments' Grind a loop of looks as Hunt.run's."""
    from test_feed import Clock as FrameClock
    from test_worldstate import Drawn, small_map

    from gamelab.behavior import grind
    from gamelab.localization import feed
    from gamelab.localization import senses as senses_mod
    from gamelab.localization.feed import SyncFeed
    from gamelab.localization.senses import Senses
    from gamelab.localization.worldstate import WorldStep
    from gamelab.perception.framecheck import LookLost, Problem

    class Frames(FrameClock):  # (a frame of the game every 1/60 s; this file's Clock's t and wall time too)
        t = property(lambda self: self.now)

        def time(self) -> float:
            return EPOCH + self.now

    model, clock = small_map(), Frames(1000.0)
    eyes = Drawn(model)
    monkeypatch.setattr(feed, "time", clock)
    monkeypatch.setattr(senses_mod, "time", clock)
    f = SyncFeed(WorldStep(Senses(eyes, model, band=(100, 100))), lambda ropes: eyes.frame(clock.now, ropes))
    senses = Senses(eyes, model, band=(100, 100), feed=f)
    # The faults by the clock: none 10 s, then no window 40 s, minimized 2 s, no window 38 s (standing still on, 80 s),
    # the game back 10 s (its looks pass), then no window from 1100 on, the perception service not reached 1130-1135
    # within it: no window for 60 s at 1160.
    gone, small = Problem("gone", "the game isn't running (no window)"), Problem("minimized", "the game is minimized")
    unsure = Problem("perception", "the perception service isn't reached")
    faults = [(1010.0, None), (1050.0, gone), (1052.0, small), (1090.0, gone), (1100.0, None), (1130.0, gone),
              (1135.0, unsure), (math.inf, gone)]

    def fault():
        return next(p for until, p in faults if clock.now < until)
    clock.tick = lambda t: f.tick(t) if fault() is None else None  # (no frame of a game not there to act on)
    real = f.latest

    def latest(want, timeout=feed.FEED_WAIT_S, ask=True):
        if fault() is not None:
            clock.sleep(timeout)
            return None
        return real(want, timeout, ask)
    monkeypatch.setattr(f, "latest", latest)
    monkeypatch.setattr(f, "problem", fault)

    class Looking:  # (the segments' Grind: Hunt.run's loop, its looks alone)
        def __init__(self, tour, log=print, rng=None, patrol=None):
            self.tour, self.patrol = tour, patrol

        def run(self, minutes):
            h, end = self.tour.h, clock.now + 60.0 * minutes
            while clock.now < end:
                try:
                    h.senses.look(mobs=False)
                    clock.sleep(0.5)
                except LookLost as lost:
                    if h.senses.regain(lost, end) is None:
                        break
            return "report"
    monkeypatch.setattr(grind, "Grind", Looking)
    said = []
    senses.log = said.append
    h = SimpleNamespace(log=said.append, senses=senses)
    # (10 minutes: were it never raised, the segment would stand still to its end, not for ever, as with none)
    session = HuntSession(HuntPolicy(10002073, 10.0), lambda p: (h, SimpleNamespace(), SimpleNamespace(h=h)),
                          clock=clock, log=said.append, freeze=False)
    sup = Supervisor(Ports(clock))
    sup.wanted_park = WantedPark("not parked: too late", False, EPOCH, "the Lie Detector")  # (one from before)
    with pytest.raises(GameGone):
        sup.run_session(session)
    # (its first look with no window waits for the feed first; regain's looks are PAUSE_POLL_S apart, each waiting too)
    late = 2 * feed.FEED_WAIT_S + senses_mod.PAUSE_POLL_S
    assert 1100.0 + GAME_GONE_S <= clock.now <= 1100.0 + GAME_GONE_S + late, clock.now
    assert session.over is Over.GAME_GONE and went == [] and sup.wanted_park is None and len(session.segments) == 1
    end = session.segments[0].end
    assert isinstance(end, Failed) and end.where == "game" and isinstance(end.exc, GameGone)
    assert sum(line.startswith("  standing still: ") for line in said) == 2  # (from about 1013 and 1103)
    assert sum(line.startswith("  the game looks as expected again") for line in said) == 1  # (at 1090)
    assert any(line.startswith("session: the hunt failed (game: GameGone: no game window for 60 s") for line in said)
    assert not session.game.armed  # (her retreats and parks aren't watched: no segment runs)

    # Not armed (no segment running), it never raises; any other fault starts it afresh.
    watch = GameWatch(clock)
    for _ in range(3):
        watch.wait(gone)
        clock.now += GAME_GONE_S
    watch.arm(True)
    watch.wait(gone)
    clock.now += GAME_GONE_S - 1.0
    watch.wait(small)
    clock.now += 1.0
    watch.wait(gone)
    with pytest.raises(GameGone):
        clock.now += GAME_GONE_S
        watch.wait(gone)


def test_the_session_report_says_each_segment_and_the_whole():
    """A session's report (SessionReport): `hunt done: <report>` for each segment that ran its time, as `tour --loop`
    printed it, and a line for the whole; with no minutes it hunts until stopped, always resumable."""
    session = HuntSession(HuntPolicy(10002073, 4.0), lambda p: None, clock=Clock(), freeze=False)
    session.segments += [sessions.SegmentRecord(0.0, 4.0, 60.0, LieDetected(client.LieDetectorAlarm("x"))),
                         sessions.SegmentRecord(102.0, 2.3, 240.0, TimeUp("240 s; grounds [7]"))]
    session.resumes, session.lie_detectors, session.over = 1, 1, Over.TIME_UP
    assert str(session.report()) == ("hunt done: 240 s; grounds [7]\nsession: 2 segment(s), 1 resume(s) after 1 Lie "
                                     "Detector(s); over: time up")
    assert session.left_s(0.0) == math.inf  # (no budget until it starts)
    session = HuntSession(HuntPolicy(10002073, None), lambda p: (SimpleNamespace(senses=_senses()), None, None),
                          clock=Clock(), freeze=False)
    session.start()
    assert session.deadline is None and session.left_s(1e9) == math.inf and session.can_resume(1e9)


# --- the hard stop, on the simulator: nothing sent after its cut -----------------------------------------------------

def _hard_stop_on_the_simulator(scenario: str, start: tuple, build_then=None, segment=None, *, held: str | None = None,
                                **kw) -> dict:
    """A session on the simulator (Tree Dungeon from `start`), driven by the real Supervisor.run_session on the
    simulator's ports, its input's cut every plan the fake player plays or has yet to take (client.cut_running, as
    test_retreat's stop has it), the session known as running (as _start_hunt sets it); `ctl stop --now` (the
    Supervisor's submit) asked from inside the run as `build_then(sim, ask, tour)` (after the stack's build: tour
    --loop's) or `segment(self, sim, ask, holder)` (its segment's run) says; with `held`, the held stop of the hunt so
    named (`tour --loop`'s end) in its place, the build's steps taken as agent.build.hunter_for takes them (its
    `stopped` the session's Stop's `stopping`: stoppable_start). What came of it: why the session is over, its
    segments, the plans sent before the cut, those after it (s into the run, name), how her retreat ended (if one ran:
    `holder["retreat"]`), the gate's word (control.client.stopped) at the end, and whether her hunter's hands are off
    then (Senses.hands_off: the game neither brought forward nor set right for her looks) and right as the stop was
    asked (`hands_off_asked`)."""
    import contextlib
    import random

    from gamelab.agent import build as agent_build
    from gamelab.agent.states import State
    from gamelab.agent.supervisor import Stop as StopCommand
    from gamelab.sim import scenarios
    from gamelab.sim.fakes import SimPorts
    if not scenarios.available(scenarios.TREE):
        pytest.skip("needs Tree Dungeon's game data (gamedata/data)")

    def run(sim):
        holder, cuts = {}, []

        def ask():
            stop = StopCommand(now=True, by="ctl stop --now") if held is None else StopCommand(held=held)
            holder.setdefault("ticket", holder["sup"].submit(stop))
            holder.setdefault("hands_off_asked", holder["tour"].h.senses.hands_off())

        def build(policy):
            tour = holder["tour"] = sim.tour_stack()
            if build_then is not None:
                with (contextlib.nullcontext() if held is None else
                      agent_build.stoppable_start(tour.h, tour.h.senses.eyes, holder["session"].stop.stopping)):
                    build_then(sim, ask, tour)
            return tour.h, tour.nav, tour

        def cut_running():
            cuts.append((sim.clock.now, len(sim.trace.plans)))
            for p in list(sim.player.order):
                if p.state not in ("withdrawn", "untaken", "cut") and sim.clock.now < p.end:
                    sim.player.cancel(p.id)
        if segment is not None:
            Segment.run = lambda self: segment(self, sim, ask, holder)
        session = holder["session"] = HuntSession(HuntPolicy(scenarios.TREE, 1.0), build, clock=sim.clock,
                                                  log=sim.log, rng=random.Random(1), freeze=False)
        ports = SimPorts(sim.player)
        ports.input = SimpleNamespace(up=lambda: True, cut_running=cut_running)
        sup = holder["sup"] = Supervisor(ports, log=sim.log)
        sup.session, sup.state, sup._session_held = session, State.HUNTING, held
        over = sup.run_session(session)
        (at, n), = cuts
        return {"over": over.value, "segments": len(session.segments), "before": [p[1] for p in sim.trace.plans[:n]],
                "after": [(round(sim.trace.at(t), 3), name) for t, name, _, _ in sim.trace.plans[n:]],
                "retreat": holder.get("retreat"), "gate": client.stopped(),
                "hands_off": holder["tour"].h.senses.hands_off(), "hands_off_asked": holder.get("hands_off_asked"),
                "built": session.hunter is not None, "parks": session.stop.parks,
                "wanted": None if sup.wanted_park is None else sup.wanted_park.by}

    real = Segment.run
    try:
        tr = scenarios.run_scenario(scenarios.Scenario(scenario, run, start, map_id=scenarios.TREE, **kw))
    finally:
        Segment.run = real
    assert isinstance(tr["result"], dict), (tr["result"], "\n".join(tr["log"][-30:]))
    return tr["result"]


def test_on_the_simulator_a_hard_stop_while_a_hunts_start_reads_her_stat_window_sends_nothing_after_its_cut():
    """The reviews of C22 and C23: `ctl stop --now` while a hunt's stack is built (agent.build.hunter_for's start for a
    command that hunts reads her stat window: S, a click on DETAIL, S) let the read's click and key go after its cut
    and play: her hunter takes the session's stop (`stoppable`) only once it's built. The hard stop shuts the process's
    gate before its cut (control.client.stop_all; the fake player's hand-overs ask it as the client's do): the read's
    next plan is refused, its start cut short, the session over (Over.STOPPED: a hard stop's, not a build that failed,
    and not raised), no segment, nothing sent after the cut, her hunter's hands off (not stoppable yet, its looks
    bring the game forward or set it right no more). The real Hunter.read_stats(at_start=True), run_session and submit;
    the hard stop 0.7 s into the read (its stats key gone)."""
    from gamelab.sim import harness, scenarios
    from gamelab.sim.world import LEVEL_25, Realism

    def read_then(sim, ask, tour):  # (hunter_for's start for a command that hunts: her stat window read)
        scenarios._stat_calibrated(sim)
        sim.world.call_at(sim.clock.now + 0.7, lambda w: ask())
        tour.h.read_stats(at_start=True)
    out = _hard_stop_on_the_simulator("hard_stop_in_build", (23, 73.0), build_then=read_then,
                                      monsters=set(range(0, 17)), seed=1, limit=400, attack="choice",
                                      her=dataclasses.replace(LEVEL_25, **harness.ATTACK_HER),
                                      realism=Realism(zero_walls=True))
    assert out["over"] == "stopped" and out["segments"] == 0, out
    assert out["before"], out  # (the read under way as it came: its stats key gone)
    assert out["after"] == [] and out["gate"] == "a hard stop (ctl stop --now)" and out["hands_off"], out


def test_on_the_simulator_a_held_stop_while_a_hunts_start_reads_her_stat_window_sends_nothing_after_its_cut():
    """The review of S1T-agent: `tour --loop`'s held stop (Ctrl+C as its hunt's reply is awaited: her stack still
    being built) while a hunt's start reads her stat window let the read's click on DETAIL and its keys go after its
    cut and play, her hunter's hands not off: it takes the session's stop only once it's built, and no gate is shut for
    a stop that isn't the hard one. Her start's steps take the session's stop that has nothing more sent
    (agent.build.stoppable_start, as hunter_for takes them, on its Stop's `stopping`): her hands off as it's asked, the
    read's next plan refused, its start cut short, the session over (Over.STOPPED: not a build that failed, not raised)
    with no segment and nothing sent after the cut, a park wanted, the guard's; no gate shut (the stop is the hunt's
    alone). The real Hunter.read_stats(at_start=True), run_session and submit; the held stop 0.7 s into the read."""
    from gamelab.agent.supervisor import HELD_BY
    from gamelab.behavior.safety import StopAsked
    from gamelab.sim import harness, scenarios
    from gamelab.sim.world import LEVEL_25, Realism

    def read_then(sim, ask, tour):  # (hunter_for's start for a command that hunts: her stat window read)
        scenarios._stat_calibrated(sim)
        sim.world.call_at(sim.clock.now + 0.7, lambda w: ask())
        tour.h.read_stats(at_start=True)
    out = _hard_stop_on_the_simulator("held_stop_in_build", (23, 73.0), build_then=read_then, held="0123abcd",
                                      monsters=set(range(0, 17)), seed=1, limit=400, attack="choice",
                                      her=dataclasses.replace(LEVEL_25, **harness.ATTACK_HER),
                                      realism=Realism(zero_walls=True))
    assert out["over"] == "stopped" and out["segments"] == 0 and not out["built"] and not out["parks"], out
    assert out["before"] and out["hands_off_asked"] is True, out  # (the read under way as it came; hands off at once)
    assert out["after"] == [] and out["gate"] is None, out
    assert out["wanted"] == str(StopAsked(held=True)) and HELD_BY == "`tour --loop`'s end", out


def test_on_the_simulator_a_hard_stop_in_a_key_checks_retreat_sends_nothing_after_its_cut():
    """The review of C23: `ctl stop --now` while a segment's key check retreats her (behavior.keycheck._place: away(h,
    now, KEY_CHECK, log), no cancel; Hunter._stop_asked off while she retreats) let her retreat's chains and walks go
    on after its cut for up to KEY_CHECK_WINDOW_S, its next look ending it. The gate the hard stop shuts before its cut
    refuses her retreat's next plan: it ends there ("stopped: the player refused a plan"), her next look ends the
    segment (StopAsked), the session over (Over.STOPPED), nothing sent after the cut. The real retreat and Hunter, the
    real run_session and submit; the hard stop 1 s into the retreat."""
    import time

    def segment(self, sim, ask, holder):  # (a segment come to a key check with a monster near her: keycheck._place)
        s = self.session
        now = s.clock.monotonic()
        self.record = sessions.SegmentRecord(now, s.left_s(now) / 60.0)
        s.segments.append(self.record)
        sim.world.call_at(sim.clock.now + 1.0, lambda w: ask())
        holder["retreat"] = retreat.away(s.hunter, time.monotonic(), retreat.KEY_CHECK, s.log).result
        s.hunter.look()  # (keycheck._place's look after it: its stop at the soonest)
        return TimeUp(None)
    out = _hard_stop_on_the_simulator("hard_stop_in_key_check_retreat", (33, 0.0), segment=segment)
    assert out["over"] == "stopped" and out["segments"] == 1, out
    assert out["retreat"] == "stopped: the player refused a plan" and out["before"], out
    assert out["after"] == [] and out["gate"] == "a hard stop (ctl stop --now)", out


def test_on_the_simulator_a_held_stop_in_a_key_checks_retreat_sends_nothing_after_its_cut():
    """The review of S1T-agent: `tour --loop`'s held stop (its hunt ends where she is, nothing of the agent's own sent
    for it) while a segment's key check retreats her (behavior.keycheck._retreat: retreat.away_till_alarm, its plans
    asked of the Lie Detector's alarm alone; Hunter._stop_asked off while she retreats) let her retreat's chain and
    walk go on after its cut (0.15 and 3.0 s after it): a held stop shuts no gate. Now her retreat ends at her next
    look, glance or plan once her hunt's stop has nothing more of the agent's own sent (Hunter.stopping, the session's
    Stop.stopping): "cancelled", her next look ends the segment (StopAsked), the session over (Over.STOPPED) with no park
    of the agent's own, a park wanted (the guard's), no gate shut, nothing sent after the cut. The real retreat and
    Hunter, the real run_session and submit; the held stop 1 s into the retreat."""
    from gamelab.behavior.safety import StopAsked

    def segment(self, sim, ask, holder):  # (a segment come to a key check with a monster near her: keycheck._place)
        s = self.session
        now = s.clock.monotonic()
        self.record = sessions.SegmentRecord(now, s.left_s(now) / 60.0)
        s.segments.append(self.record)
        sim.world.call_at(sim.clock.now + 1.0, lambda w: ask())
        holder["retreat"] = retreat.away_till_alarm(s.hunter, retreat.KEY_CHECK, s.log).result  # (keycheck._retreat's)
        s.hunter.look()  # (keycheck._place's look after it: its stop at the soonest)
        return TimeUp(None)
    out = _hard_stop_on_the_simulator("held_stop_in_key_check_retreat", (33, 0.0), segment=segment, held="0123abcd")
    assert out["over"] == "stopped" and out["segments"] == 1 and not out["parks"], out
    assert out["retreat"] == "cancelled" and out["before"], out
    assert out["after"] == [] and out["gate"] is None, out
    assert out["wanted"] == str(StopAsked(held=True)), out


@pytest.mark.parametrize("stop", ["held", "hard"])
def test_a_held_or_hard_stop_refuses_every_whole_frame_of_its_hunt_and_her_idle_hunter_has_them_back(monkeypatch,
                                                                                                         stop):
    """The review of S1T-agent: a whole frame her eyes read in a segment (Eyes._capture: a key check's window read, her
    stat window's put off to the hunt loop, her pet's panels; Eyes.chat_line, messages) goes to the perception client's
    full_frame, whose bring_forward brings the game in front for a frame it can't take, which the hard stop's gate alone
    held off: after `tour --loop`'s held stop, with the game behind the console it ended in, such a read between two of
    her looks (their hands off) brought it forward. Her start's were refused (agent.build.stoppable_start), not the
    segments'. The session's hunter's eyes refuse them for its whole life once its stop has nothing more of the agent's
    own sent (agent.session.Frames: StopAsked before the read, nothing read nor brought forward), a resume's stack's too
    (the same eyes, wrapped once); a plain `ctl stop` (her park the agent's own) refuses none. Her idle hunter after it
    (Supervisor._adopt) has the eyes' own back and nothing of the hunt's stop, its `stopping` too (the review of
    S1T-ld). The real ServiceClient.full_frame and bring_forward on a bare client (the game behind till brought
    forward), the real Eyes._capture and chat_line."""
    from gamelab import window
    from gamelab.agent.session import Frames
    from gamelab.localization import service
    from gamelab.perception.eyes import Eyes
    from gamelab.perception.framecheck import BadLook, Problem
    fronted, reads = [], []
    monkeypatch.setattr(window, "bring_to_front", lambda title, wait=0.0: fronted.append(title) or True)
    perception = service.ServiceClient.__new__(service.ServiceClient)
    perception.hello, perception.title, perception.restores = SimpleNamespace(acts=True), "MapleStory", False
    perception._while_open, perception._fronted = None, -1e18

    def full(after, timeout, any_size=False):  # (its frame fails the window's check till the game is in front)
        reads.append(after)
        if not fronted:
            raise BadLook(Problem("window", "the game isn't in front"))
        return "frame"
    perception._full = full
    eyes = Eyes.__new__(Eyes)
    eyes.full_frames = own = perception.full_frame  # (as gamelab.__main__._eyes gives a command's eyes)
    clock = Clock()

    def build(policy):
        h = SimpleNamespace(log=lambda line: None, clock=clock, ocr_warm=None,
                            senses=SimpleNamespace(eyes=eyes, waits=[], listeners=[], checks=[], glance_checks=[]))
        return h, SimpleNamespace(), SimpleNamespace(h=h)
    session = HuntSession(HuntPolicy(10002073, 10.0), build, clock=clock, freeze=False,
                          again=lambda policy, before: build(policy))
    session.start()
    session.stop.ask("ctl stop")  # (a plain `ctl stop`: none refused, as before it)
    assert eyes._capture() == "frame" and fronted == ["MapleStory"] and len(reads) == 2
    session.stop.clear()
    fronted.clear()
    reads.clear()
    if stop == "held":
        session.stop.ask("`tour --loop`'s end", park=False)
    else:
        session.stop.ask("ctl stop --now", now=True)
    for read in (eyes._capture, eyes.chat_line):
        with pytest.raises(StopAsked):
            read()
    session.rebuild()  # (its stack afresh on the same eyes: wrapped once, refused still)
    assert isinstance(eyes.full_frames, Frames) and eyes.full_frames.own == own
    with pytest.raises(StopAsked):
        eyes._capture()
    assert reads == [] and fronted == []
    Supervisor(Ports(clock), log=lambda line: None)._adopt(session.hunter, 10002073)  # (her idle hunter now)
    assert eyes.full_frames == own and session.hunter.stopping() is None and not session.hunter.stop_asked()
    assert eyes._capture() == "frame" and fronted == ["MapleStory"]


def test_a_hunts_checks_off_are_undone_on_her_idle_hunter_after_it():
    """The review of S1V-settings: a hunt's [checks] off (agent.build._checks_off: Hunter.checks_off, at its start and
    at a resume's build) lasted on its hunter after the hunt, which the loop keeps as her idle one (Supervisor.
    _session_over: _adopt): her key check, loot and out-of-darts and out-of-MP stops off until her idle hunter was built
    again, whatever [checks] said by then, so her pet food's doubt from her pet's care between hunts (PetCare.on_doubt:
    Hunter._pet_doubted) marked no remembered binding, where a fresh idle hunter's did. Her idle hunter has every check
    on now (Hunter.checks_on), as one built with none off; a hunter with none off is left as it is. The real Hunter
    (test_loot's) and the real Supervisor._adopt."""
    from gamelab.behavior.darts import MpWatch
    from test_loot import _hunter

    def checks(h):
        return h.key_checks, h.looter.off, h.drops.off, h.actions.picks, h.darts.stops, h.mp_watch.stops
    fresh, h = _hunter(), _hunter()
    fresh.mp_watch, h.mp_watch = MpWatch(20.0, 1007.0), MpWatch(20.0, 1007.0)  # (the magician's out of MP)
    h.checks_off(loot=True, key_check=True, out_of_darts=True)  # (the hunt's, at its start)
    assert checks(h) == (False, True, True, False, False, False)
    marked = []
    h.keys_doubted = lambda kind, why: marked.append(kind)
    h._pet_doubted("HER PET FOOD TOOK NO EFFECT 2 TIMES IN A ROW (...)")  # (in the hunt: nothing, its key check off)
    assert marked == []
    sup = Supervisor(Ports(Clock()), log=lambda line: None)
    sup._adopt(h, 10002073)  # (the session over: its hunter her idle one now)
    assert sup.hunter is h and checks(h) == checks(fresh) == (True, False, False, True, True, True)
    h._pet_doubted("HER PET FOOD TOOK NO EFFECT 2 TIMES IN A ROW (...)")  # (between hunts: her pet's care's doubt)
    assert marked == ["pet"]
    sup._adopt(fresh, 10002073)  # (an idle hunter built: none off, nothing to undo)
    assert sup.hunter is fresh and checks(fresh) == (True, False, False, True, True, True)


@pytest.mark.parametrize("stop", ["held", "now"])
def test_a_stop_come_as_a_whole_frame_is_read_has_nothing_brought_forward_by_the_agents_gate(monkeypatch, went,
                                                                                            stop):
    """The review of S1U-agent: Frames asks the session's stop before a whole frame's read, not inside it, and a stop
    come as one was under way (the perception client's round trip, FULL_WAIT_S at most, then its bring-forward for a
    frame it couldn't take, BRING_WAIT_S) still had the game brought forward: the agent's gate (Supervisor.
    front_refused) knew the hard stop's gate and a takeover's hold, nothing of the session's own stop (`tour --loop`'s
    held stop; one asked `now` with no gate shut, the agent's end's). It refuses while the running session's stop has
    nothing more of the agent's own sent for it (Stop.stopping), before a segment's own rules, at the switch and at
    every look of the wait: nothing done to any window. In a segment with nobody at the keyboard or mouse for 20 s and
    the key player up (her looks' bring-back let through), another window in front: the real Eyes._capture,
    ServiceClient.full_frame and bring_forward through the hard stop's gate (client.while_open), the real
    window.bring_to_front and come_to_front (test_front's copy of gamelab/window.py: its Windows calls kept, nothing
    done). At a hunt's start too (the session the loop made known as running, before run_session drives it: no
    segment, the key player up): its stop's words; a plain `ctl stop` (her park the agent's own) holds nothing. And
    the agent's end with no session (the review of S1U-agent's fixes: IDLE, her pet's panel read under way as Ctrl+C
    came, Supervisor.shutdown asking no session's stop, had the game brought in front of the console): refused from
    the end's asking, in its words, whatever the state (IDLE, and WAITING, a Supervisor's state as it's made)."""
    from gamelab.agent.states import State
    from gamelab.control import player
    from gamelab.localization import service
    from gamelab.perception.eyes import Eyes
    from gamelab.perception.framecheck import BadLook, Problem
    from test_front import _window
    monkeypatch.setattr(player, "running", lambda name=None: True)  # (the key player's mutex held)
    shown = {"title": "Notepad"}  # (the game behind the console `tour --loop` was ended in)
    win, calls, _ = _window(monkeypatch, shown)
    monkeypatch.setattr(service, "window", win)  # (the perception client's bring-forward: the copy's real one)
    clock = Clock()
    sup = Supervisor(_gate_ports(clock, {"s": 20.0}, {"now": True}, {"now": False}), log=lambda line: None)
    win.set_front_gate(sup.front_refused)  # (as the agent's loop sets it for its process)

    def ask(s: HuntSession) -> None:
        if stop == "held":
            s.stop.ask("`tour --loop`'s end", park=False)
        else:  # (the agent's end's: Supervisor.shutdown, which shuts no gate)
            s.stop.ask("the agent stopping (ctl stop --quit)", now=True)
    perception = service.ServiceClient.__new__(service.ServiceClient)
    perception.hello, perception.title, perception.restores = SimpleNamespace(acts=True), "MapleStory", False
    perception._while_open, perception._fronted = client.while_open, -1e18
    reads, got = [], []

    def full(after, timeout, any_size=False):  # (the stop asked as the read is under way; the game behind all along)
        reads.append(after)
        if len(reads) == 1:
            ask(session)
        raise BadLook(Problem("window", "the game isn't in front"))
    perception._full = full
    eyes = Eyes.__new__(Eyes)
    eyes.full_frames = perception.full_frame  # (as gamelab.__main__._eyes gives a command's eyes)

    def build(policy):
        h = SimpleNamespace(log=lambda line: None, clock=clock, ocr_warm=None,
                            senses=SimpleNamespace(eyes=eyes, waits=[], listeners=[], checks=[], glance_checks=[]))
        return h, SimpleNamespace(), SimpleNamespace(h=h)
    session = HuntSession(HuntPolicy(10002073, 10.0), build, clock=clock, log=lambda line: None, freeze=False,
                          again=lambda policy, before: build(policy))

    def look():  # (a key check's window read in her segment, between two of her looks)
        try:
            eyes._capture()
        except BadLook as e:
            got.append(e.kind)
        return "report"
    _runners(monkeypatch, [look])
    sup.foreground(False)  # (Windows' word: another window in front)
    assert sup.run_session(session) is Over.STOPPED
    assert len(reads) == 2 and got == ["window"] and calls == [], calls  # (the read asked again once: nothing done)
    start = _session(clock)  # (a hunt's start: known as running, its stack being built, no segment)
    sup.session = start
    start.stop.ask("ctl stop")
    assert sup.front_refused() is None and win.bring_to_front("MapleStory") is False and calls  # (brought forward)
    calls.clear()
    start.stop.clear()
    ask(start)
    assert sup.front_refused() == sup.front_refused(plan=True) == sup.front_refused(own=0.0) == start.stop.stopping()
    assert win.bring_to_front("MapleStory", wait=3.0) is False and calls == []
    if stop == "held":
        return
    for state in (State.IDLE, State.WAITING):  # (no session, no segment, the key player up)
        idle = Supervisor(_gate_ports(clock, {"s": 20.0}, {"now": True}, {"now": False}), log=lambda line: None)
        assert idle.state is State.WAITING  # (as it's made: the agent's start)
        idle.state = state
        win.set_front_gate(idle.front_refused)
        assert idle.front_refused() is None and win.bring_to_front("MapleStory") is False and calls  # (brought forward)
        calls.clear()
        reads.clear()

        def ending(after, timeout, any_size=False):  # (her pet's panel read: the agent's end asked as it's under way)
            reads.append(after)
            if len(reads) == 1:
                idle.shutdown("Ctrl+C")
            raise BadLook(Problem("window", "the game isn't in front"))
        perception._full, perception._fronted = ending, -1e18
        with pytest.raises(BadLook):
            perception.full_frame(clock.monotonic())
        assert len(reads) == 2 and calls == [], (state, calls)  # (read again once: nothing done to any window)
        assert idle.session is None and idle._hunting is None and idle.state is state and client.stopped() is None
        assert idle.front_refused() == idle.front_refused(plan=True) == idle.front_refused(own=0.0) == (
            "the agent stopping (Ctrl+C)")


# --- the game sent behind while she hunts (the owner's answer 2 of 2026-11-19) ----------------------------------------

def test_each_time_the_game_is_sent_behind_while_a_segment_runs_is_one_loss():
    """FrontWatch: a loss each time the foreground goes from the game to another window while a segment runs (armed),
    one however many windows come after it; none between hunts or in her retreats and parks (disarmed); a change not
    read (None) isn't one, nor is the next told after it; the foreground followed all the same, asked as a segment
    starts (behind then: no loss till it's back and sent behind again)."""
    clock, said, taken = Clock(), [], []
    front = {"now": True}
    watch = FrontWatch(clock.monotonic, in_front=lambda: front["now"], on_taken=taken.append, say=said.append)
    watch.start(3, 60.0)
    assert not watch.heard
    watch.told(True)
    watch.told(False)  # (between hunts: not counted)
    assert list(watch.lost) == [] and said == [] and watch.heard
    watch.arm(True)  # (the game in front as it starts: asked)
    watch.told(False)
    watch.told(False)  # (another window after it: the same loss)
    clock.sleep(1.0)
    watch.told(True)  # (brought back)
    watch.told(False)
    assert len(watch.lost) == 2 and watch.taken is None and taken == []
    assert said == [f"the game sent behind while she hunts ({n} within 60 s; 3 end the hunt): brought back once "
                    f"nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s" for n in (1, 2)]
    watch.told(True)
    watch.told(None)  # (a change whose window couldn't be read: not known, no loss)
    watch.told(False)
    assert len(watch.lost) == 2 and watch.front is False
    watch.arm(False)  # (her park)
    watch.told(True)
    watch.told(False)
    assert len(watch.lost) == 2
    front["now"] = False
    watch.arm(True)  # (behind as it starts: no loss till it's back and sent behind again)
    watch.told(False)
    assert len(watch.lost) == 2 and watch.front is False
    front["now"] = None  # (where the foreground is can't be told as a segment starts: not known)
    watch.arm(True)
    assert watch.front is None


def test_a_loss_says_how_the_game_comes_back_by_its_back_words():
    """FrontWatch's `back` (the Supervisor's: while her hunt's stop for a `ctl stop --quit` waits for the game, the
    agent brings it back at once, the owner's answer 3 of 2026-11-25): each loss says how the game comes back by its
    words where it gives any, else by the quiet rule; one that gives none or fails, by the rule (the review of 11bc6e1f
    found agent.log saying the quiet rule's words in a quit's stop)."""
    clock, said, words = Clock(), [], ["brought back at once"]

    def back():
        if words[0] == "fails":
            raise RuntimeError("no words")
        return words[0]
    watch = FrontWatch(clock.monotonic, in_front=lambda: True, say=said.append, back=back)
    watch.start(5, 60.0)
    watch.told(True)
    watch.arm(True)
    for given in ("brought back at once", None, "fails"):
        words[0] = given
        watch.told(False)
        watch.told(True)
    rule = f"brought back once nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s"
    assert said == [f"the game sent behind while she hunts ({n} within 60 s; 5 end the hunt): {how}"
                    for n, how in ((1, "brought back at once"), (2, rule), (3, rule))]


@pytest.mark.parametrize("came", ["the game", "another window"])
def test_a_change_told_while_a_segment_is_armed_is_kept_over_the_answer_it_asked(came):
    """The review of U4: FrontWatch.arm(True) asked where the foreground is (the ports' in_front), then set it, so a
    change Windows told meanwhile (`told`, the desktop's thread) was overwritten by the older answer: the game come to
    the front as a segment was armed taken for behind, and the person's click away after it not counted as a loss; or
    another window come to the front taken for the game, and a switch between two other windows after it counted as
    one. The change told meanwhile is kept, newer than the answer."""
    clock, said, taken, told = Clock(), [], [], {}
    to_game = came == "the game"

    def in_front():  # (Windows asked: the foreground as it was; the change told before the answer is taken)
        told["watch"].told(to_game)
        return not to_game
    watch = told["watch"] = FrontWatch(clock.monotonic, in_front=in_front, on_taken=taken.append, say=said.append)
    watch.start(3, 60.0)
    watch.told(not to_game)
    watch.arm(True)
    assert watch.front is to_game
    clock.sleep(1.0)
    watch.told(False)  # (the person sends the game behind; or one other window gives way to another)
    assert len(watch.lost) == (1 if to_game else 0) and taken == []


def test_the_agents_own_bring_forward_has_the_game_in_front_till_windows_tells_a_departure_after_it():
    """FrontWatch.came (the review of S1J-restart-park): the agent's own bring-forward that came has the game in front
    by its word, Windows' word of that return told later changing nothing, and a departure told after it a loss as any;
    one Windows tells while it runs (`departures()` as it began) is newer, and stands; `word()` reads where the game is
    and the takeover's words in one hold of its lock, as `told` sets them."""
    clock, taken = Clock(), []
    watch = FrontWatch(clock.monotonic, in_front=lambda: True, on_taken=taken.append, say=lambda text: None)
    watch.start(3, 60.0)
    watch.told(True)
    watch.arm(True)
    watch.told(False)  # (the console's switch: a loss)
    assert watch.word() == (False, None) and len(watch.lost) == 1
    since = watch.departures()
    watch.came(since)  # (the agent's own bring-forward came: Windows' word of it still to come)
    assert watch.word() == (True, None) and len(watch.lost) == 1
    watch.told(True)  # (that word, late: nothing changes)
    assert watch.word() == (True, None) and len(watch.lost) == 1
    watch.told(False)  # (the person sends it behind again: a loss)
    assert watch.word() == (False, None) and len(watch.lost) == 2
    since = watch.departures()
    watch.told(True)  # (a return and a departure told as the agent's next bring-forward runs: the takeover)
    watch.told(False)
    watch.came(since)
    assert watch.word() == (False, "the game sent behind 3 times in 0 s while she hunted") == (False, watch.taken)
    assert taken == [watch.taken]
    watch.arm(False)
    watch.told(True)  # (between hunts too: a departure Windows tells is one, though it counts no loss)
    since = watch.departures()
    watch.told(False)
    watch.came(since)
    assert watch.word()[0] is False and watch.departures() == since + 1
    # (the review of S1J-restart-park: a foreground Windows told as one it couldn't read while the bring-forward ran,
    # no departure counted, stands, as newer: not known, so the gate fails closed on it, not the game in front)
    since = watch.departures()
    watch.told(None)
    watch.came(since)
    assert watch.word()[0] is None and watch.departures() == since


def test_a_send_behind_after_an_unreadable_foreground_in_the_agents_own_bring_forward_is_a_loss():
    """The audit of run J (FrontWatch.came): a foreground Windows told as one it couldn't read while the agent's own
    bring-forward ran stands (not known: the gate fails closed on it), but the game is in front by that bring-forward
    behind it, so the next other window Windows tells is a departure, and a loss while a segment runs: two losses, a
    bring-forward with such a word in it, then the person's third send-behind takes the hunt over. Before, that word
    standing (None) had the third told from not known to behind, no departure and no loss counted, so no takeover, and
    her hunt's stop's at-once gate let the next bring-forward through over the person who had taken the hunt over. A
    readable word after it is that word's (another unreadable one keeps it so); between hunts, a departure counted, no
    loss."""
    clock, taken = Clock(), []
    watch = FrontWatch(clock.monotonic, in_front=lambda: True, on_taken=taken.append, say=lambda text: None)
    watch.start(3, 60.0)
    watch.told(True)
    watch.arm(True)
    for _ in range(2):  # (two losses: the game sent behind, and back to the front between them)
        watch.told(False)
        watch.told(True)
    watch.told(False)
    assert len(watch.lost) == 3 and watch.taken is not None  # (a third told from in front: taken over, as ever)
    watch.start(3, 60.0)  # (afresh: a session's start)
    taken.clear()
    for _ in range(2):  # (two losses)
        watch.told(True)
        watch.told(False)
    assert len(watch.lost) == 2 and watch.taken is None and watch.word() == (False, None)
    since = watch.departures()  # (the agent's own bring-forward begins: her hunt's stop's, the game behind)
    watch.told(None)  # (a foreground Windows couldn't read as it ran)
    watch.came(since)  # (it came: the game in front by it, that word standing)
    assert watch.word() == (None, None) and watch.departures() == since  # (the gate still fails closed on it)
    watch.told(None)  # (another such word: the game still taken for in front by that bring-forward)
    watch.told(False)  # (the person sends it behind a third time)
    assert watch.departures() == since + 1 and len(watch.lost) == 3
    assert taken == [watch.taken] == ["the game sent behind 3 times in 0 s while she hunted"]
    # A readable word after it is that word's, as ever: the game told in front, then a foreground Windows couldn't
    # read, then another window: no departure, no loss (a change not read isn't one, nor is the next told after it).
    watch.start(3, 60.0)
    watch.told(True)
    since = watch.departures()
    watch.told(None)
    watch.came(since)
    watch.told(True)
    watch.told(None)
    watch.told(False)
    assert watch.departures() == since and len(watch.lost) == 0
    # Between hunts: the departure counted (her hunt's stop's gate goes by it), no loss.
    watch.arm(False)
    watch.told(True)
    since = watch.departures()
    watch.told(None)
    watch.came(since)
    watch.told(False)
    assert watch.departures() == since + 1 and len(watch.lost) == 0


def test_the_losses_within_the_window_take_it_over_once_and_zero_never_does():
    """FrontWatch: `losses` within `window_s` take it over (one aged out doesn't count), told once (`on_taken`, its
    words), `check` raising FrontTaken from then on; a session's start counts afresh; 0 never; 1 the first."""
    clock, taken = Clock(0.0), []
    watch = FrontWatch(clock.monotonic, in_front=lambda: True, on_taken=taken.append, say=lambda text: None)
    watch.start(3, 60.0)
    watch.arm(True)

    def lose(at):
        clock.t = at
        watch.told(True)
        watch.told(False)
    for at in (0.0, 30.0, 70.0):  # (the first out of the window by the third)
        lose(at)
    assert watch.taken is None and len(watch.lost) == 2
    watch.check(None)
    lose(80.0)
    assert taken == ["the game sent behind 3 times in 50 s while she hunted"] == [watch.taken]
    with pytest.raises(FrontTaken):
        watch.check(None)
    lose(81.0)
    assert len(taken) == 1
    watch.start(0, 60.0)
    for at in (100.0, 101.0, 102.0, 103.0):
        lose(at)
    assert watch.taken is None and len(taken) == 1
    watch.start(1, 60.0)
    lose(200.0)
    assert watch.taken == "the game sent behind once while she hunted"
    assert isinstance(Segment.end_of(FrontTaken("x")), TakenOver)
    assert isinstance(Segment.end_of(client.GameBehind("game not in front (foreground: 'x')")), Failed)


@pytest.mark.parametrize("last", ["in the wait", "while she hunted"])
def test_a_takeover_of_losses_while_she_hunted_and_in_a_resumes_wait_says_where_the_last_came(last):
    """The review of 43363950: losses while she hunts and in a hunt's resume's wait after a Lie Detector count together
    (FrontWatch: `arm`, `count`), and a takeover's words named where its last loss came alone: two while she hunted and
    one in the wait read "3 times in 54 s in the hunt's wait to resume after the Lie Detector" (its page, agent.log,
    the front's hold in `ctl status`, a quit's reply). Losses of both now say where the last came ("the last in ...");
    those of one place say it as before."""
    from gamelab.agent.session import RESUME_WAIT
    clock, taken = Clock(0.0), []
    watch = FrontWatch(clock.monotonic, in_front=lambda: True, on_taken=taken.append, say=lambda text: None)
    watch.start(3, 60.0)

    def lose(at, wait):
        clock.t = at
        if wait:
            watch.arm(False)
            watch.count(True)
        else:
            watch.count(False)
            watch.arm(True)
        watch.told(True)
        watch.told(False)
    order = ((20.0, False), (25.0, False), (74.0, True)) if last == "in the wait" else (
        (20.0, True), (25.0, True), (74.0, False))
    for at, wait in order:
        lose(at, wait)
    where = RESUME_WAIT if last == "in the wait" else "while she hunted"
    assert taken == [f"the game sent behind 3 times in 54 s, the last {where}"] == [watch.taken], taken
    watch.start(3, 60.0)  # (a session's start: afresh, of one place as before)
    for at in (100.0, 101.0, 102.0):
        lose(at, True)
    assert watch.taken == f"the game sent behind 3 times in 2 s {RESUME_WAIT}"


def _gate_ports(clock: Clock, age: dict, up: dict, front: dict) -> Ports:
    """test_session's Ports with a desktop whose last input is `age["s"]` s old, a player `up["now"]` (PLAYER_INFO's
    pid alive), the game in front as `front["now"]` says."""
    ports = Ports(clock)
    ports.desktop = SimpleNamespace(input_age=lambda: age["s"])
    ports.input = SimpleNamespace(up=lambda: up["now"])
    ports.window = SimpleNamespace(present=lambda: True, minimized=lambda: False, in_front=lambda: front["now"])
    return ports


def test_the_agents_gate_says_when_the_game_may_be_brought_forward(monkeypatch, went):
    """Supervisor.front_refused (the agent's process's gate: window.front_refused): held after a takeover, every
    bring-forward and every plan's focus refused till `ctl hunt`; the hard stop too; while a segment runs no plan's
    focus, and the rest (her looks' bring-back, the size fix's Alt+Enter) only with Windows heard from, the foreground
    known and nobody at the keyboard or mouse for FRONT_QUIET_S (not known: someone is), the game in front or not and
    wherever it was as the segment began, from the segment's start, its words with no age in them; a size fix's press
    after one it played (`own`: the s since its keys) not held by those keys, an input past them is someone's (the
    review of U4); no key player up (PLAYER_INFO's pid, and its mutex held: control.player.running, a pid Windows gave
    again passing the first alone), no bring-forward (a plan's focus is the player's own); between hunts, as before. In
    a segment Supervisor._segment arms, the game behind as it began, its hunter's `regains` False (her first settle, her
    walk to stand by) or True (her loop): the quiet rule alike (no "at once": the merge's `stands` read `regains`)."""
    from gamelab.control import player
    held_mutex = {"now": True}
    monkeypatch.setattr(player, "running", lambda name=None: held_mutex["now"])
    clock, age, up, front = Clock(), {"s": 0.5}, {"now": True}, {"now": True}
    sup = Supervisor(_gate_ports(clock, age, up, front), log=lambda line: None)
    quiet = (f"the keyboard or mouse was used within {FRONT_QUIET_S:g} s: nothing is brought forward till "
             f"{FRONT_QUIET_S:g} s after its last use")
    assert sup.front_refused() is None and sup.front_refused(plan=True) is None  # (between hunts)
    assert sup.front_refused(own=0.0) is None
    sup.front.arm(True)
    assert sup.front_refused(plan=True) == "a hunt's segment runs: its looks bring the game back, not its plans"
    assert sup.front_refused() == "Windows tells nothing of the foreground's changes: the game isn't brought back"
    assert sup.front_refused(own=0.5) == "Windows tells nothing of the foreground's changes: the game isn't brought back"
    sup.foreground(True)  # (in front: the size fix's Alt+Enter goes by the quiet rule too)
    assert sup.front_refused() == quiet
    age["s"] = 9.0
    assert sup.front_refused() == quiet  # (its words with no age: a try it holds says them once)
    # (a size fix's press after one it played `own` s ago: the last input its own keys, or someone's since them)
    assert sup.front_refused(own=9.0) is None and sup.front_refused(own=9.04) is None
    assert sup.front_refused(own=9.1) == quiet
    age["s"] = FRONT_QUIET_S
    assert sup.front_refused() is None
    age["s"] = 0.5
    sup.foreground(None)
    assert sup.front_refused() == "where the foreground is isn't known: the game isn't brought back"
    assert sup.front_refused(own=0.5) == "where the foreground is isn't known: the game isn't brought back"
    sup.foreground(False)
    assert sup.front_refused() == quiet and sup.front_refused(own=0.5) is None
    age["s"] = None
    assert sup.front_refused() == "whether the keyboard or mouse is in use can't be told: nothing is brought forward"
    assert sup.front_refused(own=0.5) == sup.front_refused()
    age["s"] = FRONT_QUIET_S
    assert sup.front_refused() is None
    sup.front.arm(False)
    front["now"], age["s"] = False, 0.5
    sup.front.arm(True)  # (behind as the segment begins: the quiet rule from its start, no "at once")
    assert sup.front_refused() == quiet and sup.front_refused(plan=True) is not None
    age["s"] = FRONT_QUIET_S
    assert sup.front_refused() is None
    up["now"] = False
    assert sup.front_refused() == "no key player up: a Lie Detector on screen would raise no alarm"
    assert sup.front_refused(own=FRONT_QUIET_S) == "no key player up: a Lie Detector on screen would raise no alarm"
    up["now"], held_mutex["now"] = True, False  # (PLAYER_INFO's pid alive, but no player holds its mutex)
    assert sup.front_refused() == "no key player up: a Lie Detector on screen would raise no alarm"
    sup.front.arm(False)
    assert sup.front_refused() == "no key player up: a Lie Detector on screen would raise no alarm"
    assert sup.front_refused(plan=True) is None  # (a plan's focus: the player's own, between hunts)
    held_mutex["now"] = True
    client.stop_all("ctl stop --now")
    assert sup.front_refused() == sup.front_refused(plan=True) == "a hard stop (ctl stop --now)"
    assert sup.front_refused(own=0.0) == "a hard stop (ctl stop --now)"
    client.resume_all()
    sup.front.hold("the hunt taken over (x)")
    assert sup.front_held() == "the hunt taken over (x)"
    assert sup.front_refused() == sup.front_refused(plan=True) == ("the hunt taken over (x): nothing brings the game "
                                                                   "forward until `ctl hunt`")
    assert sup.front_refused(own=0.0) == sup.front_refused()
    assert sup.front.release() == "the hunt taken over (x)" and sup.front_refused() is None
    asked = []

    def run():  # (the segment's hunter standing still, `regains` as each of her looks has it, asks the gate)
        senses = session.hunter.senses
        for regains in (False, True):
            senses.regains = regains
            for s in (0.5, 9.0, FRONT_QUIET_S):
                age["s"] = s
                asked.append((regains, s, sup.front_refused()))
        return "report"
    _runners(monkeypatch, [run])
    session = _session(clock)
    front["now"] = False  # (the game behind as the segment begins, and kept so: her park at its end is blocked)
    assert sup.run_session(session) is Over.TIME_UP and not sup.front.armed
    assert asked == [(regains, s, quiet if s < FRONT_QUIET_S else None) for regains in (False, True)
                     for s in (0.5, 9.0, FRONT_QUIET_S)]


@pytest.mark.parametrize("ends", ["its next look", "its time up", "the lie detector", "the players refusal",
                                  "a safety stop", "out of mp", "a hard stop too"])
def test_a_segment_the_game_is_taken_over_in_ends_the_session_with_no_retreat_no_park_and_a_page(monkeypatch, went,
                                                                                               ends):
    """The game sent behind three times in its segment (and brought back between): the session's stop asked at the
    third (TAKEN_BY: her hunter's own gates at once), its plans cut then, the front held; the session over as taken over
    (Over.TAKEN_OVER) whatever else ended the segment, the hard stop aside (Over.STOPPED): no retreat and no park
    (nothing of `away`), no resume, no park wanted (a stale one dropped), nothing raised, the front's check off her
    hunter's looks after it, its page (not critical, [alerts] hunt_stop), or a safety stop's own (critical, its alert,
    saying she stays) with its recording kept; the segment's own end kept."""
    from gamelab.agent.supervisor import TAKEN_TITLE
    clock, cuts, pages, kept = Clock(), [], [], []
    up = {"info": None}
    ports = Ports(clock, alarm=lambda t: up["info"])
    ports.input = SimpleNamespace(up=lambda: True, cut_running=lambda: cuts.append(clock.t))
    ports.notifier = SimpleNamespace(page=lambda title, text, critical=True, kind="hunt_stop": pages.append(
        (title, text, critical, kind)), flush=lambda timeout=None: True)
    monkeypatch.setattr(alarm, "keep_recent", lambda seconds, name: kept.append((seconds, name)) or "kept")
    sup = Supervisor(ports, log=lambda line: None)
    sup.wanted_park = WantedPark("her retreat from the Lie Detector: too late", False, 0.0, "lie detector")  # (stale)
    session = _session(clock)

    def run():
        for _ in range(3):  # (sent behind and brought back, three times in 2.5 s)
            sup.foreground(True)
            clock.sleep(0.5)
            sup.foreground(False)
            clock.sleep(0.5)
        assert session.stop.asked() and session.stop.by == TAKEN_BY and not session.stop.now
        if ends == "its next look":
            for check in list(session.hunter.senses.checks):
                check(None)
        if ends == "the lie detector":
            up["info"] = _cycle(0.0, 1e9)(1.0)
            raise client.LieDetectorAlarm("Lie Detector on screen", alarm=NOTICE)
        if ends == "the players refusal":
            raise client.PlayerError("game not in front (foreground: 'Notepad')")
        if ends == "a safety stop":
            raise SafetyStop(0.2, 5.0, 10, 0.3)
        if ends == "out of mp":
            raise OutOfMp(30.0, 40.0, 12.5)
        if ends == "a hard stop too":
            session.stop.ask("ctl stop --now", now=True)
        return "report"
    _runners(monkeypatch, [run])
    over = sup.run_session(session)
    assert went == [] and sup.wanted_park is None and cuts == [1002.5] and session.resumes == 0
    assert sup.front_held() == "the hunt taken over (the game sent behind 3 times in 2 s while she hunted)"
    senses = session.hunter.senses
    assert not [hooks for hooks in (senses.checks, senses.glance_checks, senses.waits) if sup.front.check in hooks]
    if ends == "a hard stop too":
        assert over is Over.STOPPED and pages == []
        return
    assert over is Over.TAKEN_OVER
    own = {"its next look": TakenOver, "its time up": TimeUp, "the lie detector": LieDetected,
           "the players refusal": Failed, "a safety stop": HuntStopped, "out of mp": HuntStopped}[ends]
    assert isinstance(session.segments[0].end, own)
    assert any(line.startswith("session: taken over (the game sent behind 3 times in 2 s") for line in session.said)
    if ends in ("a safety stop", "out of mp"):  # (the stop's own page, critical, by its alert; its recording kept)
        title, kind, keep = (("MapleStory: her HP stayed low", "safety_stop", []) if ends == "a safety stop" else
                             ("MapleStory: out of MP", "hunt_stop", [(OutOfMp.keep_s, "out-of-mp")]))
        assert [(p[0], p[2], p[3]) for p in pages] == [(title, True, kind)] and kept == keep
        assert "she stays where she is" in pages[0][1] and "safe place" not in pages[0][1]
        return
    assert [(p[0], p[2], p[3]) for p in pages] == [(TAKEN_TITLE, False, "hunt_stop")] and kept == []


def test_two_losses_leave_the_hunt_going_and_none_counts_outside_its_segment(monkeypatch):
    """Two losses in the segment, a third told while she parks at its time up (no segment runs): the session over
    at its time up, parked, nothing taken over, the front not held, its stop not asked."""
    clock, parks = Clock(), []
    sup = Supervisor(Ports(clock), log=lambda line: None)

    def away(h, seen, why, log=None, rng=None, *, before_play=None):
        sup.foreground(True)
        sup.foreground(False)  # (her park: not counted)
        parks.append(why.kind)
        return WENT
    monkeypatch.setattr(retreat, "away", away)

    def run():
        for _ in range(2):
            sup.foreground(True)
            sup.foreground(False)
        return "report"
    _runners(monkeypatch, [run])
    session = _session(clock)
    assert sup.run_session(session) is Over.TIME_UP and parks == ["park"]
    assert sup.front_held() is None and sup.front.taken is None and len(sup.front.lost) == 2
    assert not session.stop.asked()


def test_a_minimized_game_is_brought_back_by_her_looks_only_while_a_segment_runs(monkeypatch):
    """The segment's hunter's feed (the perception service's client: its `restores`) brings a minimized game back too
    while the segment runs, and not after it (her park, between hunts: the user restores it, framecheck.WAIT_KINDS)."""
    clock = Clock()
    sup = Supervisor(Ports(clock), log=lambda line: None)
    seen = []
    session = _session(clock)

    def run():
        seen.append(session.hunter.senses.feed.restores)
        return "report"
    _runners(monkeypatch, [run])
    monkeypatch.setattr(retreat, "away", lambda h, seen_, why, log=None, rng=None, *, before_play=None: (
        seen.append(session.hunter.senses.feed.restores), WENT)[1])
    real = session.build

    def build(policy):
        stack = real(policy)
        stack[0].senses.feed = SimpleNamespace(restores=False)
        return stack
    session.build = build
    assert sup.run_session(session) is Over.TIME_UP
    assert seen == [True, False] and session.hunter.senses.feed.restores is False


# --- what she knew, across the wait: on the simulator (slow) ---------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("halt", [60.0, 300.0, 590.0])
def test_nothing_she_perceived_before_a_lie_detector_wait_is_kept_after_its_resume(halt):
    """loop_tree_lie_detector_age_out's world and checks (sim.scenarios.lie_detector_age_out) with the Lie Detector's
    alarm up 60, 300 and 590 s (the sighting to its clear: its board answered halt - 20 s after it showed; the 600 s
    wait's end, HuntPolicy.alarm_wait_s, just past the last), 120 s of the hunt after the resume, its stack built
    afresh (the owner's answer 5 of 2026-11-19), however short the wait: nothing her memory has at her first search
    first seen before the rebuild, no feed event from before it drained at her first look, no pile tried that was
    known before it (DropStore.strips_since: none from a strip searched before it), no kill credited from a gain
    before it."""
    from gamelab.sim import scenarios
    if not scenarios.available(scenarios.TREE):
        pytest.skip("needs Tree Dungeon's game data (gamedata/data)")
    base = scenarios.SCENARIOS["loop_tree_lie_detector_age_out"]
    sc = dataclasses.replace(base, fn=scenarios.lie_detector_age_out(scenarios.AGE_OUT_AFTER_S, answered_s=halt - 20.0))
    trace = scenarios.run_scenario(sc)
    r = trace["result"]
    assert r["resumes"] == 1 and r["cycle"]["clear"] - r["cycle"]["seen"] == halt, r["segments"]
    unmet = scenarios.unmet(trace, sc)
    assert not unmet, (unmet, r)
