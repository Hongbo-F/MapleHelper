"""Building her hunter and a hunt's stack, for the agent and for gamelab.__main__'s dev commands alike: `hunter_for`
(what `_hunter` built: her keys, the perception service's client, the client set to a size the eyes know, her eyes, the
hunter, what a command that hunts waits for and reads at its start) and `hunt_stack` (a session's: the hunter, a
fighting navigator and the tour, as `tour --loop` made them; at a resume after a Lie Detector built afresh on the
perception client and eyes of the hunter before, nothing sent: `hunter_again`).

The live parts it builds with are gamelab.__main__'s helpers (her_setup, _log, _perception, _size_fix, _fit_start,
_eyes), which stay there; this layer may not import gamelab.__main__, so they come in as a Parts object: __main__'s
_MainParts for its dev commands (`_hunter(args, ...)`), and for the agent the same, handed in from the top
(`python -m gamelab run`). The simulator builds its own stack (sim.scenarios.Sim.tour_stack, Sim.session).

A hunt session's stack is built with its stop's `stopping` (`stopped`: agent.session.Stop's, a held or a hard stop):
its start sends nothing of the agent's own once it says why (`refuse` before each step, `stoppable_start` through
them, and the size fix's and the eyes' parts asked it as they go). The Lie Detector's alarm that stops its start is
told where it was (`at_start`: AtStart; in her start's steps, the hunter they drove her with handed over, its client
open, for her retreat from it: agent.supervisor's run_session). It's built with its policy's [checks] too
(lab/settings.toml as the hunt was asked for: BuildArgs' `checks`), each off for that hunt (CHECKS, `_checks_off`), at
its start and at a resume; and every hunter the agent builds with its notifier's `page` (her pages, her backpack's
pushes and her vitals' each by its [alerts] channels, on the notifier's thread). A dev command's has neither: all on,
its pages at once at the PC, as before S1's settings.
"""

import contextlib
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ..behavior import hunt as _hunt
from ..control import client
from ..motion import route as _route

# The route's ways and the grounds' tie the process has of its own (route.ROUTES, behavior.hunt.GROUND_TIE as they
# are when this is first imported, before any session's): a session whose policy names none hunts with these, so a
# session's `--ways` or `--ground-tie` never carries into the next (the agent's process runs one after another)
OWN_WAYS, OWN_GROUND_TIE = _route.ROUTES, _hunt.GROUND_TIE
# A hunt's [checks] (gamelab.settings.Checks, its policy's: lab/settings.toml as the hunt was asked for) its build
# takes, each off for that hunt (`_checks_off`), in words: [checks] window_size_fix is the agent's own Alt+Enter between
# hunts' alone (agent.care), never a hunt's
CHECKS = {"loot": "her loot (no pickups)", "stat_window": "her stat window's read at its start",
          "chat_box": "her chat box's collapse at its start", "key_check": "the key check",
          "out_of_darts": "the out-of-darts and out-of-MP stops"}
BACKPACK, VITALS = "backpack", "vitals"  # (gamelab.settings.Alerts) her backpack's pushes' and her vitals' kinds


class Parts(Protocol):
    """What a hunter is built with, live (gamelab.__main__'s _MainParts): `setup()` (her config, as her_setup gives it:
    (cfg, ...), its game window's title and her keys from cfg), `log(text)` (said, and in the telemetry),
    `perception(model, title, name, acts, throws=False, **kw)` (a client of the perception service, named `name`, that
    acts (sends keys) and tells her throws as asked; `kw` its further options), `size_fix(title, perception)` (what sets
    a client of the wrong size right: control.window_size.SizeFix), `fit_start(title, fix)` (the client set right at the
    start, waited for; the Lie Detector's alarm that stops its wait carries `sizing`, the size it had found the client
    at, one the eyes aren't calibrated for: SIZING; or None) and `eyes(model, title, perception, restore)` (her eyes on
    the game, a minimized game brought back with `restore`). A hunt session's build gives `fit_start` and `eyes` its
    `stopped` too (`refuse`: asked at each of the wait's looks and before the game is brought back); a part that takes
    none is never given one."""

    def setup(self) -> tuple: ...

    def log(self, text: str) -> None: ...

    def perception(self, model, title: str, name: str, acts: bool, throws: bool = False, **kw): ...

    def size_fix(self, title: str, perception): ...

    def fit_start(self, title: str, fix, stopped: Callable[[], str | None] | None = None) -> None: ...

    def eyes(self, model, title: str, perception, restore: bool, stopped: Callable[[], str | None] | None = None): ...


@dataclass(frozen=True)
class BuildArgs:
    """What a hunter is built for, as `_hunter` read it off a command's args: its map, its command (`cmd`) and the mode
    of it (`hunt kill`'s: None for a command with none), which name its perception client (`name`), the safety stop's
    `low_hp` (None: her reserve), whether it's a command that hunts and so takes --low-hp at all (`takes_low_hp`:
    `hunt`, `tour`; `nav`'s trips have the stop as it is), `loop` (`tour --loop`: a put-off of her chat box's
    collapse or her stat window's read tried again in the hunt loop), and `checks`, a hunt session's [checks]
    (gamelab.settings.Checks, its policy's: CHECKS each off for it; None, a dev command's and her idle hunter's: all
    on, as before S1's settings)."""
    map: int
    cmd: str
    mode: str | None = None
    low_hp: float | None = None
    takes_low_hp: bool = False
    loop: bool = False
    checks: object = None

    @property
    def name(self) -> str:
        """The perception client's name: the command's, with its mode (`hunt-kill`)."""
        return self.cmd + ("" if self.mode is None else "-" + self.mode)

    @classmethod
    def of(cls, args) -> "BuildArgs":
        """A command's args (gamelab.__main__'s parser's) as what it's built for."""
        return cls(args.map, args.cmd, getattr(args, "mode", None), getattr(args, "low_hp", None),
                   hasattr(args, "low_hp"), bool(getattr(args, "loop", False)))

    @classmethod
    def hunt(cls, policy) -> "BuildArgs":
        """A hunt session's (agent.session.HuntPolicy): `tour --loop`'s, on the policy's map, with its low HP and its
        [checks]."""
        return cls(policy.map_id, "tour", None, policy.low_hp, True, True, policy.checks)


def hunter_for(policy: BuildArgs, parts: Parts, *, viewer: bool = False, throws: bool = True, fit=None,
               restore: bool = True, loop: bool = False, perception_kw: dict | None = None,
               stopped: Callable[[], str | None] | None = None, page: Callable | None = None, checks=(), **kw):
    """The hunter on map `policy.map` (BuildArgs: what it's built for), logging through `parts` (sim.scenarios builds
    its stack the same way): her looks and glances from the perception service (`parts.perception`), as a command
    that sends keys and tells her throws, or with `viewer` one that does neither (`hunt look`); `throws` False: it sends
    keys but doesn't hunt (the agent's idle hunter). A command that hunts sets a client of the wrong size right with
    Alt+Enter twice (control.window_size.SizeFix: `parts.size_fix`): at its start if the eyes have no calibration at
    its size (`parts.fit_start`: it waits START_WAIT_S at most, where it stopped; at the wrong resolution, windowed at
    1920x1080 or at a size Alt+Enter twice comes back to, it ends at once instead, no Alt+Enter more), and on its looks
    later (Senses.window_fix: none at the wrong resolution, and held in the agent's there, agent.supervisor's
    `_hunt_wrong`), the game at its own 1366x768. `fit(perception)`: what else is checked before the eyes are
    made (a minimized game an error: the agent's idle hunter's, agent.host.unminimized, where the wait below held the
    agent's loop). `restore` False: a minimized game isn't brought back, but waited for
    (`hunt look`). A command that hunts has the OCR's models loaded at its start, on a thread of their own
    (perception.messages.warm: the message bar's first read comes in a fight), which the hunter keeps (`ocr_warm`, None
    without one: gamelab.__main__._freeze and the session's freeze wait for it). A command that hunts (one that takes
    `--low-hp`: `hunt`, `tour`) waits for her max HP off her HUD's HP number (Hunter.wait_max_hp: the perception
    service's newest states, behavior.safety.HP_WAIT_S at most) and hunts nothing without it
    (behavior.safety.HpNotRead), and on a map whose monsters are too strong for her (behavior.safety.TooStrong: her
    safety stop's reserve at or over her pet's warning) is refused before it hunts; with `--low-hp` given neither is
    refused, but `--low-hp` in HP (over 1) needs her max HP too: it's waited for as without it. `loop` (or
    `policy.loop`): the hunt loop's, a put-off of her chat box's collapse or her stat window's read tried again in it.
    `perception_kw`: `parts.perception`'s further options (the agent's). `kw`: the Hunter's (low_hp, potion_hp,
    attack). A build that fails once its perception client is made closes that client (`_close_client`): nothing else
    holds it, and the agent, which builds again after a failure (her idle hunter every BUILD_AGAIN_S), would keep it
    open, taking every state the service sends, for its whole life. `stopped` (a hunt session's build: its Stop's
    `stopping`, agent.session): why nothing more of the agent's own is sent for its hunt (a held or a hard stop), so
    its start sends nothing once it says why: StopAsked (`refuse`) before its client is made, the size fix's wait at
    the start, her eyes and each step her hunter takes at the start (her max HP waited for, her chat box's check, her
    stat window's read), and through them (the size fix's own tries and the wait's looks, `fit_start`'s, before a
    minimized game is brought back, `eyes`', and her hunter's looks, plans and whole frames: `stoppable_start`); the
    review of S1T-agent found `tour --loop`'s Ctrl+C as its hunt's reply was awaited let all of it go out after its
    held stop. None (a dev command's, her idle hunter's): nothing asked. Given, the Lie Detector's alarm that stops its
    start says where it was (its `at_start`: AtStart, `_stopped_at`): in her start's steps, with the hunter they drove
    her with, its perception client left open (not closed as a failure's is) for her retreat from it, which closes it
    (Supervisor.run_session: `handed_over`, the owner's answer 3 of 2026-11-22; or Supervisor._build_start, a hard or
    a held stop asked by then); in the size fix's wait, none (SIZING once that wait had found the client at a size her
    eyes aren't calibrated for: `fit_start`'s `sizing`; before it, no why: her idle hunter may drive her retreat).
    `page` (the agent's: its notifier's, agent.ports.Notifier.page): who her pages go to, (title, text,
    critical, kind), each kind of alert to its [alerts] channels on the notifier's thread, given before her start's
    steps (Hunter.page: her key check's and her stat window's, the one at her start too; her backpack's pushes and her
    vitals' as kinds "backpack" and "vitals"); None (a dev command's): at once at the PC on the hunt's own thread, her
    backpack and vitals on the phone, as before.
    `policy.checks` (a hunt session's [checks]): each of CHECKS off for its hunt (`_checks_off`: Hunter.checks_off, and
    no stat window read or chat box collapsed at its start); None: all on. `checks` (a hunt session's, the agent's:
    agent.session.HuntSession.checks): what her hunter checks at each look and glance (Senses.checks, glance_checks),
    given it as it's made, before her start's steps: the Lie Detector's pass dialog seen up raises there
    (agent.session.PassDialogUp), so none of their keys goes into it."""
    from ..control import keymap
    from ..localization import mapdata
    refuse(stopped)
    cfg, _, _ = parts.setup()
    start = keymap.at_start(cfg.keys)  # (the binding last read off the game's window, else config.toml's [keys])
    keys = start.keys
    parts.log(f"her keys: {start.source}")
    title = cfg.game_window_title
    model = mapdata.load(policy.map)
    perception = parts.perception(model, title, policy.name, acts=not viewer, throws=throws and not viewer,
                                  **(perception_kw or {}))
    try:
        return _hunter_on(perception, policy, parts, cfg, keys, model, viewer=viewer, throws=throws, fit=fit,
                          restore=restore, loop=loop, stopped=stopped, page=page, checks=checks, **kw)
    except BaseException as e:
        if handed_over(e) is None:  # (a hunter handed over with the Lie Detector's alarm: its catcher closes it)
            _close_client(perception, parts.log)
        raise


def _hunter_on(perception, policy: BuildArgs, parts: Parts, cfg, keys, model, *, viewer: bool, throws: bool, fit,
               restore: bool, loop: bool, stopped: Callable[[], str | None] | None = None,
               page: Callable | None = None, checks=(), **kw):
    """hunter_for's hunter once its perception client (`perception`) is made: for her config `cfg` (its game window's
    title), her `keys` and the map (`model`), the rest as hunter_for has them."""
    from ..behavior.hunter import Hunter
    from ..control import keymap
    from ..screen import GAME_VIEW
    title = cfg.game_window_title
    start = {} if stopped is None else {"stopped": stopped}  # (parts that take none are never given one)
    fix = parts.size_fix(title, perception) if throws and not viewer else None
    if fix is not None:
        if stopped is not None and hasattr(fix, "stopped"):  # (its tries ask it: control.window_size.SizeFix)
            fix.stopped = stopped
        refuse(stopped)
        try:
            parts.fit_start(title, fix, **start)
        except client.LieDetectorAlarm as e:  # (a session's: no hunter of its start's yet, nor eyes; SIZING once its
            # wait had found the client at a size they aren't calibrated for: `_fit_start`'s `sizing`)
            _stopped_at(e, stopped, why=SIZING if getattr(e, "sizing", None) is not None else None)
            raise
    if fit is not None:
        fit(perception)
    refuse(stopped)
    eyes = parts.eyes(model, title, perception, restore=restore and not viewer, **start)
    warming = None
    if throws and not viewer:  # (the OCR's models loaded now, not at the message bar's first read in a fight)
        from ..perception.messages import warm
        warming = warm()
    hunter = Hunter(eyes, keys, model, log=parts.log, feed=perception, **kw)
    for check in checks:  # (a hunt session's: at each look and glance from her start's steps on, which may raise)
        for hook in (hunter.senses.checks, hunter.senses.glance_checks):
            hook.append(check)
    if page is not None:  # (the agent's: her pages through its notifier, by [alerts], from her start's steps on)
        hunter.page = page
    off = _checks_off(hunter, policy, parts.log)  # (a hunt session's [checks]: none off for any other)
    hunter.config_keys = cfg.keys  # (the game's Attack on no key when last read: said, the regular attack tried again)
    hunter.ocr_warm = warming  # (their load's thread, None without one: the freezes wait for it)
    if throws and not viewer and hasattr(hunter, "looter"):  # (her backpack full, on the phone: a regular push)
        from ..behavior.vitals import Vitals
        from ..control import notify
        if page is None:
            hunter.looter.push = notify.BackpackPush.from_lab(log=parts.log)
            hunter.vitals = Vitals(lambda title_, text, critical: notify.phone(title_, text, critical, log=parts.log),
                                   log=parts.log)
        else:  # (the agent's: [alerts] backpack's and vitals' channels, on its notifier's thread)
            hunter.looter.push = notify.BackpackPush(lambda title_, text: page(title_, text, False, BACKPACK))
            hunter.vitals = Vitals(lambda title_, text, critical: page(title_, text, critical, VITALS), log=parts.log)
    if not viewer and hasattr(hunter, "actions") and not keymap.publish(keys, why=f"`{policy.cmd}` at its start"):
        parts.log("  her keys for the Lie Detector's allowance not written (the player keeps the ones it has)")
    hunts = throws and not viewer and policy.takes_low_hp  # (`nav`'s trips have the stop as it is)
    wait = getattr(hunter, "wait_max_hp", None) if hunts and (policy.low_hp is None or policy.low_hp > 1) else None
    # (her stat window, her W.DEF: behavior.statcheck; her chat box: behavior.chatcheck; neither with its [checks] off)
    read = getattr(hunter, "read_stats", None) if hunts and "stat_window" not in off else None
    chat = getattr(hunter, "collapse_chat", None) if hunts and "chat_box" not in off else None
    loop = loop or policy.loop  # (`tour --loop`: a put-off of either tried again in the hunt loop)
    try:
        with stoppable_start(hunter, eyes, stopped):  # (a session's: none of its steps sends after its stop)
            refuse(stopped)
            waited = wait is None or wait()  # (--low-hp in HP needs her max HP too)
            if chat is not None:  # (collapsed if it's expanded: it hides the play area's bottom left, before her stat
                refuse(stopped)   # window's quiet moment looks for monsters)
                chat(at_start=True, loop=loop)
            if not waited:
                if read is not None:  # (her stat window shows her max HP too)
                    refuse(stopped)
                    read(at_start=True, loop=loop)
                if getattr(hunter, "max_hp", None) is None:
                    from ..behavior.safety import HP_WAIT_S, HpNotRead
                    raise HpNotRead(HP_WAIT_S, hunter.hp_why)
            elif read is not None:
                refuse(stopped)
                read(at_start=True, loop=loop)
    except client.LieDetectorAlarm as e:  # (a session's: the hunter her steps drove her with, its client open)
        _stopped_at(e, stopped, hunter=hunter)
        raise
    strong = getattr(hunter, "too_strong", None) if hunts else None
    if strong is not None and (refused := strong()) is not None:
        raise refused  # (the commands that hunt, which take --low-hp)
    if fix is not None and eyes.geo.client == GAME_VIEW:  # (Alt+Enter sets the game's own size, not the stretched one)
        hunter.senses.window_fix = fix
    return hunter


def _checks_off(hunter, policy: BuildArgs, log) -> set[str]:
    """The [checks] of CHECKS off for what `policy` builds (its `checks`: a hunt session's, as its policy read them at
    its ask; None, any other build: none), those that are its hunter's turned off on `hunter` (Hunter.checks_off: her
    loot, her keys' doubts, the out-of-darts and out-of-MP stops; her stat window's read and her chat box's collapse
    are her start's, which _hunter_on then asks for none of) and said (`log`); the set of their names."""
    checks = policy.checks
    off = set() if checks is None else {name for name in CHECKS if getattr(checks, name, True) is False}
    if off:
        hunter.checks_off(loot="loot" in off, key_check="key_check" in off, out_of_darts="out_of_darts" in off)
        log("[checks] off for this hunt: " + "; ".join(words for name, words in CHECKS.items() if name in off))
    return off


def _close_client(perception, log) -> None:
    """A perception client closed (its `close`, if it has one) after the build it was made for failed; one that won't
    close is said (`log`)."""
    close = getattr(perception, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as e:
        log(f"its perception client not closed ({type(e).__name__}: {e})")


@dataclass(frozen=True)
class AtStart:
    """Where a hunt session's start was as the Lie Detector's alarm stopped it (client.LieDetectorAlarm's `at_start`,
    set by hunter_for for a session's build alone, `stopped` given: `_stopped_at`), for her retreat from it
    (Supervisor.run_session: the owner's answer 3 of 2026-11-22, a Lie Detector as a hunt's start is built is one
    during the hunt). `hunter`: the hunter her start's steps drove her with (her HP's wait, her chat box's check, her
    stat window's read), its eyes made for the client as it is, handed over with its perception client open, which its
    catcher closes (`handed_over`: her retreat's, Supervisor._start_alarmed, else Supervisor._build_start's); None
    with none made yet, and `why` says why none drives her (SIZING: its client found at a size her eyes can't read,
    being set right, `_fit_start`), or None: none of hers yet, her idle hunter may (Supervisor._idle_for)."""
    hunter: object = None
    why: str | None = None


# (AtStart's `why`) The Lie Detector's alarm come as a session's start waited for the client set to a size her eyes are
# calibrated for, having found it at one they aren't (`_fit_start`'s `sizing`): none of its eyes made, and none, her
# idle hunter's either, reads the client at that size
SIZING = "her start found the game's client at a size her eyes can't read (`_fit_start` was setting it right)"


def _stopped_at(alarm, stopped: Callable[[], str | None] | None, hunter=None, why: str | None = None) -> None:
    """(hunter_for, a session's build: `stopped` given) The Lie Detector's alarm that stopped its start told where it
    was (its `at_start`: AtStart, `hunter` the one handed over with it, its client open); a dev command's, nothing."""
    if stopped is not None:
        alarm.at_start = AtStart(hunter, why)


def handed_over(error: BaseException):
    """The hunter a session's start handed over with the Lie Detector's alarm that stopped it (`error`'s `at_start`:
    AtStart), its perception client open, its catcher's to close; None: none (any other error, or no hunter made)."""
    at = getattr(error, "at_start", None) if isinstance(error, client.LieDetectorAlarm) else None
    return getattr(at, "hunter", None)


def refuse(stopped: Callable[[], str | None] | None) -> None:
    """(a hunt session's start: `stopped`, its Stop's `stopping`) StopAsked once its stop has nothing more of the
    agent's own sent for its hunt (a held or a hard stop: `stopped()` says why), so the start's next step isn't taken
    (Supervisor.run_session takes it for that stop's: not a build that failed); None (a dev command's, her idle
    hunter's): nothing asked."""
    if stopped is not None and stopped() is not None:
        from ..behavior.safety import StopAsked
        raise StopAsked()


@contextlib.contextmanager
def stoppable_start(hunter, eyes, stopped: Callable[[], str | None] | None):
    """(a hunt session's start: `stopped`, its Stop's `stopping`) Her start's steps (her max HP waited for, her chat
    box's check, her stat window's read) end at its stop that sends nothing more of the agent's own, as her hunt does at
    its stop: her hunter stoppable on it meanwhile (Hunter.stoppable and stop_asked: her looks' hands off, the game
    neither brought forward nor set right for them, StopAsked at the next; her plans refused before they're sent,
    Actions.before_play), and her eyes' whole frames refused (`refuse`: a frame's read brings the game forward for one
    it can't take, localization.service.ServiceClient.full_frame, her stat window's among them); after them, all as
    they were (her session's own stop is hers from its start, agent.session.HuntSession.start, her eyes' whole frames
    refused by it from then on, agent.session.Frames, and she's stoppable once it hunts, Supervisor.run_session). None
    (a dev command's, her idle hunter's): nothing changed."""
    if stopped is None:
        yield
        return
    stoppable, asked = getattr(hunter, "stoppable", False), getattr(hunter, "stop_asked", None)
    frames = getattr(eyes, "full_frames", None)
    hunter.stoppable, hunter.stop_asked = True, lambda: stopped() is not None
    if frames is not None:
        def refused(*args, **kw):
            refuse(stopped)
            return frames(*args, **kw)
        eyes.full_frames = refused
    try:
        yield
    finally:
        hunter.stoppable = stoppable
        if asked is not None:
            hunter.stop_asked = asked
        else:
            del hunter.stop_asked
        if frames is not None:
            eyes.full_frames = frames


def hunter_again(before, policy: BuildArgs, parts: Parts, *, page: Callable | None = None, **kw):
    """Her hunter built afresh on hunter `before`'s perception client and eyes, for a hunt session's resume after an
    answered Lie Detector (agent.session.HuntSession.rebuild; the owner's answer 5 of 2026-11-19): a new Hunter, its
    memory, ledger, drops, meter, senses and the rest empty, on `before`'s client (what that holds undrained is the
    session's to drop) and eyes, with `before`'s keys (as the session last had them: a key check's follow too) and what
    this session's key checks concluded (her regular attack off for the run: Hunter.regular_off; when a read had her
    keys: keys_read_at), its config.toml's [keys], its backpack's push (the tabs told of full), its window fix
    (Alt+Enter twice on her looks later, as hunter_for gave it, its `stopped` the session's still) and her stats' run
    (behavior.bootstrap.HerStats's `run`: her max HP and level as last read, so her safety stop counts in HP from the
    first, and her stat window read this session stands as it did). Nothing else of a hunt's start: no part asked but
    `log` (no client made, no fit, no eyes made, a minimized game not brought back, no OCR load: done already),
    nothing sent (no chat box's collapse, no stat window's read), nothing waited for (her max HP is the run's), her
    keys not published again; the map's too-strong check is the new hunter's own, at its first look
    (Hunter._reserve_check, _stop_now). So it needs no `stopped`: there's no step of its own to refuse. Its window fix
    is told of the new Senses' first look that passes (`FixPassed`), as the Senses before would have told it once its
    failing looks passed. `policy`: what it's built for (BuildArgs.hunt's), as hunter_for's: its [checks] off on the
    new hunter as on the one before (`_checks_off`). `page`: hunter_for's (the agent's notifier). `kw`: the Hunter's
    (low_hp, potion_hp, attack)."""
    from ..behavior.hunter import Hunter
    senses = before.senses
    hunter = Hunter(senses.eyes, before.actions.keys, before.model, log=parts.log, feed=senses.feed, run=before.stats,
                    **kw)
    if page is not None:
        hunter.page = page
    _checks_off(hunter, policy, parts.log)
    hunter.config_keys = before.config_keys
    hunter.keys_read_at = before.keys_read_at
    if (off := before.attacks.watch.off) is not None:  # (a check found her regular attack on no key: off for the run)
        hunter.regular_off(off)
    hunter.looter.push = before.looter.push
    hunter.senses.window_fix = senses.window_fix
    if senses.window_fix is not None:
        hunter.senses.listeners.append(FixPassed(senses.window_fix))
    return hunter


class FixPassed:
    """(a hunter built afresh at a resume: hunter_again) A listener of its Senses' (a look that passed) that tells the
    window fix it took over from the hunter before (`fix`: the session's control.window_size.SizeFix) of its first
    passing look, once (SizeFix.passed: the client right again, its going wrong again started afresh); nothing after
    that. The Senses tells the fix only of a look that passes after its own failing looks (Senses._passed, its
    `_failing`), and the new one has none of the looks before, so a fault the fix held from before the Lie Detector
    (since when it stood, its tries, a give-up) went on past a resume that found the client right: a later fault at the
    same client rect was tried at its first failing look, with no STEADY_S (the review of U2). A fault that still stands
    at the resume is kept, a give-up too, until a look passes."""

    def __init__(self, fix):
        self.fix = fix

    def __call__(self, scene) -> None:
        fix, self.fix = self.fix, None
        if fix is not None:
            fix.passed()


def hunt_stack(policy, parts: Parts, log=None, *, perception_kw: dict | None = None,
               stopped: Callable[[], str | None] | None = None, on=None, page: Callable | None = None,
               checks=()) -> tuple:
    """A hunt session's stack (agent.session.HuntSession's build), as `tour --loop` made it: her hunter for the
    policy's map as a command that hunts (hunter_for: its low HP, potion HP and attack the policy's), a fighting
    navigator and the tour, both with the policy's seed (the route choices too, as the simulator does), the tour's
    kinds worth hunting the policy's (None: the tour's own), and the route's ways and the grounds' tie the policy's,
    or the process's own when it gives none (OWN_WAYS, OWN_GROUND_TIE: `tour --ways`, `--ground-tie`, route.ROUTES and
    behavior.hunt.GROUND_TIE, are set for the process as those flags set them, so each session sets both, and one's
    never carries into the next). `log`: the tour's (None: `parts.log`). `stopped`: the session's Stop's `stopping`
    (hunter_for's: its start sends nothing once its stop has nothing more sent, and the Lie Detector's alarm that stops
    it says where it was, AtStart; agent.host gives it). `on`: the
    session's hunter before, at a resume after an answered Lie Detector (agent.session.HuntSession's `again`): the
    stack built afresh on its perception client and eyes, nothing sent and no window touched (hunter_again, which
    takes no `stopped`); None: at its start (hunter_for). The policy's [checks] (its `checks`) each off for the hunt,
    at its start and at a resume (BuildArgs.hunt: `_checks_off`). `page`: who her pages go to (the agent's notifier,
    by [alerts]: hunter_for's; None, at once at the PC). `checks`: what her start's hunter checks at each look and
    glance from before its steps (hunter_for's: the session's, the agent's pass dialog's); none at a resume, whose
    segments the Supervisor checks itself. (hunter, nav, tour)."""
    from ..behavior.tour import Tour
    _route.ROUTES = OWN_WAYS if policy.ways is None else policy.ways
    _hunt.GROUND_TIE = OWN_GROUND_TIE if policy.ground_tie is None else policy.ground_tie
    kw = dict(low_hp=policy.low_hp, potion_hp=policy.potion_hp, attack=policy.attack)
    hunter = (hunter_for(BuildArgs.hunt(policy), parts, perception_kw=perception_kw, stopped=stopped, page=page,
                         checks=checks, **kw)
              if on is None else hunter_again(on, BuildArgs.hunt(policy), parts, page=page, **kw))
    nav = hunter.navigator(fighting=True, rng=random.Random(policy.seed))
    tour = Tour(hunter, nav, log=log or parts.log, rng=random.Random(policy.seed))
    if policy.kinds is not None:
        tour.worth = set(policy.kinds)
    return hunter, nav, tour
