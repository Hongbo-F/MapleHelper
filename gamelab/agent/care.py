"""Her care between hunts, as the agent's features (the plan's S1: one Vitals, one PetCare, the guard in the agent, one
window fixer), in place of the pet host (`pet --every 1`, deleted) and the guard it ran, which the
babysitter killed whenever a hunt or `nav` started. The Supervisor (agent.supervisor) ticks them on its controller
thread (`tick(now)`: IDLE or WAITING alone, never with the Lie Detector's alarm up, never halted: halted, only what
sends no input goes on, the VitalsTap's drain and the guard's look at her input, but the window fix's `quit_tick(now)`
in a Lie Detector's pass dialog's wait whose look the client's size keeps from being made; in a `ctl stop --quit`'s
wait, the window fix's `quit_tick(now)` alone), and calls their hooks where they have
them: `drain()` at every tick in every state and at every look at the alarm while a hunt waits on it, `adopt(hunter)`
for each hunter it builds or takes, `parked(outcome, by)` for how each retreat and park came out, `hunt_began()`,
`on_start(marker)`, `on_stood_down(by)` (a park stopped by `ctl stop`, a hard stop, a park wanted dropped as the game
was started again), `hunting(words)` and `hunting_right()` (her hunt's looks at the wrong resolution, and one
passing after them), and `status()` for `ctl status`.
A hard stop or the agent's end asked while a feature sends (her pet's check: a double-click, foods, Esc, seconds apart;
its Alt+Enter-twice try, and the window fix's) stops it there: each plan and each Alt+Enter of theirs asks the
Supervisor's `stopping` first (Stopping, or the FixGate's `stopped`), nothing more sent; a hard stop come between that
ask and the plan's write has the plan refused by the gate it shuts before its cut (control.client.stop_all,
HardStopped), or cut by it once written.
- VitalsTap: the one Vitals (behavior.vitals: her potions running out and her death, on the phone, its state in memory)
  fed every usable state of her map the perception service hands her client: its receiver thread only queues them,
  the controller thread drains them in order, at every tick (halted too: it sends no input) and at each of her looks
  while a hunter looks (a hunt, a park, a retreat). The agent's hunters have no Vitals of their own.
- GuardFeature: the guard (behavior.guard's Guard and Pass, their decisions as they were), its state in memory and
  fresh at every hunt's start: a pass every guard.GUARD_S on the Supervisor's idle hunter (the perception service's
  newest state, her HP against her safety stop's rule; none: blind), its mode lab/settings.toml's [guard] mode as it
  is now, its note the Supervisor's wanted park (WantedPark: a Lie Detector's, a crash's, a park that didn't get her
  there), whether she's known parked the Supervisor's last outcome, and its park the Supervisor's (`request_park`,
  made after the tick, in-process, on her idle hunter: under a second, where `nav --park --tell` took about 6 s to
  start), its page the critical phone push "Parking her" (owner question 53) and how each of its parks came out
  pushed after it as `--tell` did ("She's parked", "She can't park"; nothing for one stopped by hand, nor for one
  the Lie Detector's alarm ended or blocked). Its park held while the Lie Detector's pass dialog is seen up (the
  Supervisor's `pass_dialog_up`, Pass's `dialog`: the owner's answer 2 of 2026-11-24's second round, nothing moves her
  with it up), the episode kept, "She can't park yet" said once an episode, as with the game not in front; after a
  Lie Detector no pass at all till it's seen gone, the agent halted on it, but after a hunt taken over in its wait to
  resume with that dialog not seen gone (the agent not halted on it then: the Supervisor's `_taken_waiting`), its park
  held till a look has the dialog not up (the Supervisor's `park_unseen`, as after the agent before ended with it not
  seen gone, a park kept or not). No pass with no game window (owner question
  60: a closed game can't touch her, and a park wanted stays wanted), nor with the client unfit to read (`calibrated`
  given). An episode
  pending on a game since started again (another process than the one it was set off on: she's at login or in town) is
  stood down at its next pass, said, as the Supervisor stands it down with a park wanted on the game before
  (`_relaunched`, `on_stood_down`). Her input (the game in front, Windows' last input, the player's keys) is looked at
  every tick whatever the state and the mode (`drain`), so whether someone plays her (its passes' check, and the
  Supervisor's `by_hand` before a retreat of its own from the Lie Detector) goes by all of it: the person come to the
  game to answer a Lie Detector while it was halted, their keys before a food the player played. Where it can't tell,
  `by_hand` can't say nobody plays her (not known: no retreat of the agent's own): her input not looked at all along
  lately, nor told by Windows, and for HAND_S after the agent's own plans (an activity: a park, a hunt, her pet's
  food), which hide the person's keys among theirs. Whether it knows she's parked (`known_parked`, the Supervisor's as a
  `ctl stop --quit` is taken idle or waiting: the owner's answer 1 of 2026-11-24's second round, none made then) is its
  rule (Pass._parked: her last park or a stop's retreat there, none since a hunt's start, nobody playing her since) on a
  safe place (Place.safe: a park's, or a stop's retreat that reached a safe platform or rope, not one to the safest
  place within reach), failing closed: only on an outcome of this agent's (in memory: none of an agent's before it, so
  none known from its start till her next park), on her input looked at all along since that outcome (the activity's
  own gap before it aside, the first look within HANDS_FRESH_S of it: not past its pages' flush), no input of anyone's
  seen since it at a look with the game in front at it or at the look before (input between two looks may have reached
  the game before it went behind; the first look since it takes the game for in front before it), stricter than its
  rule (which lets the click or Alt+Tab that brought the game back pass, guard.BACK_S, and keys within
  guard.KEY_SLACK_S of the player's whole-second stamp: a plan of the player's since leaves her not known parked anyway,
  so any input then counts), told by Windows at every look, the agent IDLE or WAITING at each, the PC's clock not set
  back since (its wall times tell input after her park from input before: CLOCK_SLACK_S), each pass due made with the
  guard not off and not failing, none of them counting a new touch of hers (a hit may knock her off her platform) nor
  finding her HP 0 (`_hurt`: the guard's own episode doesn't say so for long, on alert only or once she died), no
  plan of the player's since, the guard not off now, no park wanted, its own or the agent's, not her retreat from the
  Lie Detector, no stand-down since, and the game the process she was parked on. A visit to the game and back between
  two looks, another window in front at both, no look sees; the switch to a console by hand (a click on it, a mouse
  move with the game in front, Alt+Tab from it) is seen, so a quit typed by hand at the PC is seldom answered at once
  (the strict rule kept: its trade-off the owner's to weigh). Halted (an error's halt among it) it makes no pass, so it
  doesn't know then, nor after till her next park.
- PetFeature: the one PetCare (behavior.pet), shared by the idle tick and every hunter the agent builds (`share_pet`, as
  the simulator shares its own), so pet.json has one writer: every PET_EVERY_S her keys followed (`follow_keys`), then
  her pet tended as [pet] has it (with the game away its time not counted; back, `back`), a food the player refuses
  said and tried at the next tick. [pet] care and read_fullness are the one PetCare's own (PetCare.switches, read at
  each tend), so her hunts' looks (Hunter.feed_pet_if_due) tend it by them too (nothing does on her parks' or retreats'
  trips: behavior.retreat._away's navigator has no health), and its pet food doubt is paged through the notifier
  ([alerts] pet_food: PetCare.page). With `calibrated`, while the client is unfit to read (`client_fit`, looked at every
  WAIT_POLL_S and right before each tend) its PetWait instead (said once, nothing sent but the one bounded
  Alt+Enter-twice try, booked in control.window_size.FIXER, by the FixGate, refit never bringing the game forward for
  it; its pictures through her idle hunter's client, which acts, so a game sent behind just before one of them while it
  draws off its client is brought forward once by that read, with no key; none with [pet] care off, nor at the wrong
  resolution). Its PetWait is her idle hunter's (its picture and eyes): with none built (the client at another size
  than her eyes', full screen or windowed at another, say: it's dropped as the client leaves that size,
  WindowFeature.misfit, and its build fails until the client is set right) there's no PetWait and no tend, nothing
  said, and no Alt+Enter tried for her pet: the window fix sets the client right first, or says it's the wrong
  resolution (WindowFeature). After a hunt taken over,
  while the front is held (Supervisor.front_held, until `ctl hunt`: someone is using the PC, the owner's answer 2 of
  2026-11-19), nothing is tended, the game in front or not, and its PetWait isn't tried either (the client not looked
  at), said once.
- FixGate: when the agent may send an Alt+Enter-twice try of its own between hunts (the window fix's, her pet's), or
  in a Lie Detector's pass dialog's wait at another client size, a hunt's resume's wait among it (the window fix's),
  one gate for both (the owner's answer 4 of 2026-11-19). Before a try (`why_not`): the front not held after a hunt
  taken over (Supervisor.front_held: no Alt+Enter of the agent's own until `ctl hunt`, the owner's answer 2 of
  2026-11-19); no hard stop, end, `ctl stop` or `ctl park` waiting (for the loop, or with a `ctl stop --quit`), nor the
  running session's stop asked (in its resume's wait: the session ends, no resume; Supervisor.command_waiting);
  [checks] window_size_fix on (a lab/settings.toml that can't be taken counts as off); the
  game in front already, never brought forward; the player up; nobody playing her by the guard's check (`by_hand` known
  False) and the game not come to the front within twice guard.BACK_S (`just_back`), but within guard.BACK_S alone for
  a return that was a `ctl stop --quit`'s own bring-forward at once with nobody's input in it or since
  (Supervisor.own_return: not a hunt's resume's look nor `run --restart`'s, nor the agent's own after a Lie Detector
  with nothing else waiting on it, nor one that may have found the game in front already, so its wait leaves room for
  her park after the client is set right; OWN_BACK: the guard's looks tell no touch from what brought the game back
  till then, so from then on `stopped` sees every touch through the try); anything that holds it off has its caller's
  STEADY_S counted afresh. Through a try (`stopped`, before each Alt+Enter, right before its keys and through
  the hold between them): the same hold, stops and commands, the alarm down, the game still in front, and one look at
  her input (`played_now`), stopping on someone's input seen or Windows not telling it.
- WindowFeature: the window fix. Her idle hunter dropped as the client leaves the size her eyes are made for (`misfit`,
  Supervisor._refit, each tick IDLE or WAITING, a quit's wait among it: full screen, or windowed at another size; the
  owner's answer of 2026-12-01), so its build fails there and the agent waits on it, built again at once as the client
  is back at her eyes' size before an episode was opened (`fit_again`: the review of 87ef7301 found her unbuilt for
  BUILD_AGAIN_S after a moment of full screen). While the agent waits on her idle
  build that failed at a size her eyes aren't calibrated for (Supervisor.idle_build_failed; in a `ctl stop --quit`'s
  wait too, `quit_tick`, the one feature ticked
  then, so she parks within it where there's time for it, none begun once that wait is over; its last Alt+Enter's
  answer kept, `pressed_at`, which that quit takes for the agent's own input), or on a Lie Detector's pass dialog whose
  look isn't known with the game in front at a size her eyes aren't calibrated for (Supervisor.dialog_unseen: the
  perception service looks for it at the game's own 1366x768 alone, so that wait would never end by itself; HALTED on a
  Lie Detector's clear, its `quit_tick` through the Supervisor's `_quit_fix`, or WAITING on it seen up; the audit of
  ded92acf), the client set right with Alt+Enter
  twice (control.window_size.SizeFix, counted in its FIXER with the hunts' and her pet's tries, its plans with no focus,
  by the FixGate), the HUD and the Lie Detector looked for on the picture of a perception client of its own that sends
  no keys (`viewer`); set right, her idle hunter built at once (Supervisor.build_soon); given up, its viewer let go of,
  paged once, and the person waited for. A hunt asked meanwhile is told what will come (the Supervisor's `build_help`):
  the agent's Alt+Enter, or with the fix given up or [checks] window_size_fix off, that the person sets the client back.
  Full screen or windowed at another size than the game's native 1366x768 (window.CLIENT_SIZES; its window resized by
  something else, Chrome Remote Desktop's desktop say), the same fix (the owner's rule of 2026-11-19: the review of
  87ef7301 found every windowed size taken for the wrong resolution, which Alt+Enter twice had set right). At the wrong
  resolution, set in the game's options (the owner's answer of 2026-12-01: 1920x1080 never used live;
  window_size.wrong_resolution: windowed at 1920x1080, window.WRONG_RESOLUTIONS, or at a size a try's way back left it
  windowed at, the game's own resolution, window_size.WindowFixer.resolution, which Alt+Enter twice comes back to): no
  Alt+Enter, nothing of the agent's own setting it right, its words (window.wrong_resolution) said once, paged once a
  size seen ([alerts] resolution: RESOLUTION), again once the client was set right and goes wrong again, and told to a
  hunt asked meanwhile; a `ctl stop --quit` or `run --restart` there is answered at once, not parked (`resolution()`:
  Supervisor._wrong_resolution), in a hunt too (Supervisor._quit_hunt).
  So too with no idle hunter built nor failing (no map between hunts, or the agent waiting on the game or the desktop:
  `_unbuilt`), and in a hunt at a look whose fault is the client's size (`hunting`: Supervisor._hunt_wrong, her hunt's
  own fix held there), paged once a size across them till the client is set right (`_page_wrong`; a look of her hunt's
  passing, `hunting_right`): the review of f4c8b0b8 found it neither said nor paged there.
  `kept_size()` (Supervisor._kept_size: the agent's own look at a Lie Detector's pass dialog with nothing else waiting
  on it, and a `ctl stop --quit`'s or `run --restart`'s park or look) says the client's size where the dialog isn't
  looked at and nothing of the agent's own sets it right (the wrong resolution, or full screen or windowed at another
  size with the fix given up or switched off), and how to set it right at the game, so no such bring-forward is made
  there: it would mend nothing (the review of a4df5fc1; the audit of S1J). Read off the window alone, a minimized
  game's from its last read of that same window, which is let go of once the episode ends or her idle hunter is built
  (`_over`; the review of f4c8b0b8 found a resolution set right still read as wrong there, a quit answered not parked
  in its words).
`follow_keys` and `client_fit` are the pet host's helpers, moved here from gamelab.__main__ with what they took of it
as parameters (`log`, `calibrated`: this layer never imports it). `install` makes the four features and their gate for
a Supervisor.
"""

import time
from collections import deque
from collections.abc import Callable

from .. import settings as settings_file
from .. import telemetry, window
from ..behavior.guard import (ALERT, BACK_S, GUARD_S, HAND_S, KEY_SLACK_S, OFF, ON, STATE_AGE_S, Guard, Pass,
                              player_last_key)
from ..behavior.pet import WAIT_POLL_S, PetCare, PetWait, due_to_feed
from ..behavior.vitals import Vitals
from ..control import client, window_size
from ..localization.worldstate import Asks
from ..perception import framecheck
from . import marker
from .states import State, WantedPark
# (the Supervisor's words: a check that someone plays her that can't tell; for whom the guard stands down once the
# game is started again; for whom her retreat from the Lie Detector is, after which she isn't known parked)
from .supervisor import LIE_DETECTOR_BY, NOT_KNOWN, RELAUNCHED

PET_EVERY_S = 60.0  # s between her pet's tends between hunts (`pet --every 1`'s minute)
STATES_KEPT = 300   # states the VitalsTap holds between two drains at most (20 s at 15 a second)
# The guard's check that someone plays her says nobody does only on her input looked at all along (`drain`: every
# Supervisor tick, 0.25 s), each look within HANDS_FRESH_S of the one before, for HANDS_KNOWN_S at least from the
# agent's start (one look can't tell when the game came to the front: as after the game's return, guard.BACK_S); a
# longer gap starts the looks afresh, and till then it's not known
HANDS_FRESH_S = 1.0
HANDS_KNOWN_S = BACK_S
# ... for HIDDEN_S after a gap or a hunt's start: an activity of the agent's own ran (a park, a hunt, her pet's food:
# nothing looks at her input then), whose plans hide the person's keys among theirs (Windows' last input is anyone's,
# and theirs within guard.KEY_SLACK_S of a plan's whole-second stamp aren't told from its own), anywhere in it up to its
# last plan, so they may have been within HAND_S of now till HAND_S past its end. The same goes from the player's last
# plan (its log: guard.player_last_key), a food played inside a tick with no gap among them. The review of S1S-care:
# keys of theirs all through a guard's park, none after it, and its retreat went 7.9 s after their last one
HIDDEN_S = HAND_S + KEY_SLACK_S
# (`known_parked`) Her input since a park is told newer than it by the guard's wall clock (Pass.input_at, the outcome's
# time, the player's log's stamps), which the PC's clock set back makes older than it (w32time, the VM's time sync): the
# park followed is followed no more at a look that finds that clock gone back against the Supervisor's monotonic one by
# more than CLOCK_SLACK_S since it came out (`_back`; a slow drift of the PC's clock isn't that, nor is a read's delay).
# The review of S1Z-parked-quit found keys at the game 2 s after it was set back 10 s unseen
CLOCK_SLACK_S = 0.05
GUARD_BY = "the guard"  # whom the guard's parks are for (Supervisor.request_park's `by`, Outcome.by)
CANCELLED = ("cancelled", "blocked: cancelled")  # how a park stopped by hand came out (its cancel: `ctl stop`, a hunt
                                                 # asked for, the hard stop, the agent's end): nothing pushed for it
NO_SAFE_PLACE = "no safe place"  # a place chosen that's no safe place (behavior.retreat's why): her park not safe


class Stopping(Exception):
    """(before a plan of a care feature's: PetFeature's gate on her actions' plays) A hard stop or the agent's end has
    been asked (Supervisor.stopping, its words): nothing more is sent."""


def _feed_of(hunter):
    """A hunter's perception service client (its Senses' feed), or None."""
    return getattr(getattr(hunter, "senses", None), "feed", None)


def _eyes_of(hunter) -> tuple[int, int] | None:
    """The client size a hunter's eyes are made for (its Senses' eyes' geometry), or None."""
    geo = getattr(getattr(getattr(hunter, "senses", None), "eyes", None), "geo", None)
    return getattr(geo, "client", None)


def _settings(supervisor):
    """lab/settings.toml as the Supervisor reads it now (gamelab.settings.Features)."""
    return (supervisor.settings or settings_file.current)()


def _pager(supervisor, kind: str) -> Callable[[str, str, bool], None]:
    """A push(title, text, critical) through the Supervisor's notifier (its own thread), as alert `kind` ([alerts])."""
    def push(title: str, text: str, critical: bool) -> None:
        supervisor.ports.notifier.page(title, text, critical, kind)
    return push


def _paged(supervisor) -> Callable[[str, str, bool, str], None]:
    """A page(title, text, critical, kind) through the Supervisor's notifier (its own thread), each kind of alert by its
    [alerts] channels: the pages of the behavior layer's own (behavior.pet.PetCare.page)."""
    def page(title: str, text: str, critical: bool, kind: str) -> None:
        supervisor.ports.notifier.page(title, text, critical, kind)
    return page


# --- what moved here from gamelab.__main__ -------------------------------------------------------------------------

def follow_keys(hunter, *, log: Callable[[str], None] = print,
                why: str = "her care between hunts: the remembered key bindings changed") -> None:
    """Her keys as the binding last read off the game's window has them now (control.keymap.at_start: a hunt that
    followed her pet food elsewhere since this hunter was made wrote it), followed if they changed (said through
    `log`), and her moves' and pet food's for the player (keymap.publish, `why` in its record): before each tend of
    her pet between hunts (`pet --every`'s before each follow, as the pet host had it)."""
    from ..control import keymap
    actions = getattr(hunter, "actions", None)
    if actions is None or not hasattr(hunter, "follow"):
        return
    start = keymap.at_start(getattr(hunter, "config_keys", actions.keys))
    if not keymap.changes(hunter.actions.keys, start.keys):
        return
    log(f"pet: her keys changed since it started ({keymap.changes_text(keymap.changes(hunter.actions.keys, start.keys))}"
        f"): {start.source}")
    hunter.follow(start.keys)
    keymap.publish(start.keys, why=why)


def client_fit(title: str, perception, want: tuple[int, int] | None = None, *,
               calibrated: Callable[[tuple[int, int]], bool]):
    """What keeps her pet's care from following on now (behavior.pet.PetWait), or None: the client full screen,
    another size than `want` (her eyes'; before they're made, any the eyes have a calibration for: `calibrated`,
    gamelab.__main__._calibrated), or the game drawing off it (`perception`'s newest state: the perception service's;
    None: not asked). No try of another's is waited for: the agent's own come one after another on its controller
    thread, and `window --recover` is refused while it runs (the pet host waited while a named mutex said another
    process was trying). Read off the window alone, no capture; no game window or a minimized one is `tend`'s (its time
    not counted), not this. (The pet host's, `pet --every`'s.)"""
    from ..perception.framecheck import Problem, size_problem
    from ..screen import NATIVE, geometry
    try:
        hwnd = window.find_game(title)
        if window.minimized(hwnd):
            return None
        area = window.client_rect(hwnd)
    except RuntimeError:
        return None
    size = (area["width"], area["height"])
    if window.full_screen(hwnd, area):
        return Problem("size", f"the game is full screen ({size[0]}x{size[1]})")
    wrong = size != want if want is not None else not calibrated(size)
    if wrong:
        return size_problem(size, geometry(*want) if want is not None else NATIVE)
    problem = perception.problem() if perception is not None else None
    return problem if problem is not None and problem.kind == "drawn" else None


def _client(title: str) -> tuple[tuple[int, int], bool] | None:
    """The game's client size and whether it's full screen, read off the window alone (no capture); None: no game
    window, or the game minimized (its client then not its own)."""
    try:
        hwnd = window.find_game(title)
        if window.minimized(hwnd):
            return None
        area = window.client_rect(hwnd)
    except RuntimeError:
        return None
    return (area["width"], area["height"]), window.full_screen(hwnd, area)


def _shown(size: tuple[int, int], full: bool) -> str:
    """A client's size in words: "full screen (WxH)" or "WxH"."""
    return f"full screen ({size[0]}x{size[1]})" if full else f"{size[0]}x{size[1]}"


def share_pet(hunter, care: PetCare) -> PetCare:
    """`care` the PetCare of `hunter` (Hunter.pet): its keys, eyes and log the hunter's, and whether her pet food key may
    be fed by blind and what's told of a doubt of it the hunter's own (Hunter._pet_key_trusted, _pet_doubted), as
    sim.scenarios gives its hunters theirs. One PetCare for every hunter the agent builds: the only writer of
    pet.json, its `_verified` and her name read once kept across hunts. `care`."""
    care.actions, care.eyes, care.log = hunter.actions, hunter.senses.eyes, hunter.log
    care.trusted, care.on_doubt = hunter._pet_key_trusted, hunter._pet_doubted
    hunter.pet = care
    return care


# --- the features ---------------------------------------------------------------------------------------------------

class VitalsTap:
    """The one Vitals (`vitals`) fed every usable state of her map (see the top): `attach(client)` (a perception service
    client's states from now on: its `on_state`, called on its receiver thread under its lock, queues each one's (t,
    hp, mp, hp_of) if it's usable and of the client's map, `latest`'s, and does nothing more), `drain()` on the
    controller thread (the queue in order into Vitals.see, each at its wall time: WorldState.t is time.monotonic's,
    Vitals keeps wall time), and `adopt(hunter)` (its client attached, none other's, and the queue drained at each of
    its looks: a listener on its Senses, after Hunter._vitals). STATES_KEPT at most between two drains."""
    name = "vitals"

    def __init__(self, vitals: Vitals, kept: int = STATES_KEPT):
        self.vitals = vitals
        self.client = None  # the client whose states it takes
        self._hook = None   # ... its on_state (this tap's, for that client)
        self._states: deque = deque(maxlen=kept)

    def attach(self, feed) -> None:
        """Her states from `feed` (a localization.service.ServiceClient: its `on_state`) from now on, none from the
        client before it any more; nothing for a feed that hands none (no `on_state`: the simulator's)."""
        if feed is None or feed is self.client or not hasattr(feed, "on_state"):
            return
        old, hook = self.client, self._hook
        if old is not None and getattr(old, "on_state", None) is hook:
            old.on_state = None

        def on_state(st, feed=feed) -> None:
            self.on_state(st, feed)
        self.client, self._hook = feed, on_state
        feed.on_state = on_state

    def on_state(self, st, feed=None) -> None:
        """(the client's receiver thread) A state handed to `feed` (None: its client): queued if it's usable and of the
        client's map (ServiceClient.on_map), as `latest` would hand it out. Nothing else."""
        feed = self.client if feed is None else feed
        if st.usable and (feed is None or feed.on_map()):
            self._states.append((st.t, st.hp, st.mp, st.hp_of))

    def drain(self) -> int:
        """(the controller thread) The states queued since, in order, into Vitals.see at their wall time; how many."""
        shift, n = time.time() - time.monotonic(), 0
        while True:
            try:
                t, hp, mp, hp_of = self._states.popleft()
            except IndexError:
                return n
            self.vitals.see(hp, mp, hp_of, t=t + shift)
            n += 1

    def tick(self, now: float) -> None:
        self.drain()

    def adopt(self, hunter) -> None:
        """A hunter the agent builds or takes: its client's states taken (`attach`), and drained at each of its looks."""
        senses = getattr(hunter, "senses", None)
        if senses is None:
            return
        self.attach(getattr(senses, "feed", None))
        listeners = getattr(senses, "listeners", None)
        if listeners is not None and self._look not in listeners:
            listeners.append(self._look)

    def _look(self, scene) -> None:
        """(a hunter's Senses.listeners: a look that passed) The states queued drained."""
        self.drain()

    def status(self) -> dict:
        """What's been told (Vitals.state), the states waiting, and whether her HP was 0 at the last."""
        return {"told": dict(self.vitals.state), "queued": len(self._states), "zero": self.vitals.zero}


class GuardFeature:
    """The guard in the agent (see the top), for `supervisor` and the game window titled `title`: its Guard and Pass
    (behavior.guard), their state in memory and fresh at every hunt's start (`hunt_began`, as a dev command's claim of
    lab/hunt.json and the babysitter's restart of the pet host had it before S1), the Pass's inputs the
    Supervisor's (`mode` [guard] mode as it is now, `note` its wanted park, `busy` anything but IDLE or WAITING,
    `parked` its last outcome since that time) and `vitals` read, not fed (Pass(feed_vitals=False): the VitalsTap feeds
    them). Its pushes go through the Supervisor's notifier: the guard's own as alert "guard", how its parks came out as
    "park". Her input looked at every tick (`drain`), the passes made or not. `log` its lines; `calibrated`
    (gamelab.__main__._calibrated): no pass while the client is unfit to read (`client_fit`); None: not looked at."""
    name = "guard"

    def __init__(self, supervisor, title: str, vitals: Vitals, *, log: Callable[[str], None] = print,
                 calibrated: Callable[[tuple[int, int]], bool] | None = None):
        self.supervisor, self.title, self.vitals, self.log, self.calibrated = supervisor, title, vitals, log, calibrated
        self.clock = supervisor.ports.clock.time  # (the Guard's wall time: its episodes, its parks' cool-down)
        self.skipped: str | None = None  # why the last pass due wasn't made (no game window, the client unfit)
        self._next = float("-inf")  # when the next pass is due (the Supervisor's monotonic)
        self._fresh(activity=False)

    def _fresh(self, activity: bool = True) -> None:
        """A Guard and a Pass of its own, afresh: its episode, cool-down and alerts, her touches and lows, who played
        her and since when, all new (her input not looked at yet for them), no park of hers followed (`known_parked`);
        `activity`: as one starts (a hunt), its plans to hide the person's keys (HIDDEN_S), not the agent's start."""
        self.guard = Guard(_pager(self.supervisor, "guard"), self._start_park, log=self.log, clock=self.clock,
                           note_done=self._note_done)
        self.pass_ = Pass(self.guard, self._latest, self._low, self.title, self.vitals, mode=self._pass_mode,
                          note=self._note, busy=self._busy, parked=self._parked, feed_vitals=False,
                          dialog=self._dialog)
        self._episode_on = None  # the game's process its episode was set off on, while it's pending (`_relaunched`)
        self._looked_at = float("-inf")  # when her input was last looked at for them (the Supervisor's monotonic) ...
        self._since = float("inf")       # ... and since when it's been looked at all along (`_look`), ...
        self._known_s = HIDDEN_S if activity else HANDS_KNOWN_S  # ... and how long it takes so to be known
        # (`known_parked`) The Supervisor's last outcome that got her there, followed all along since it came out by
        # her input's looks and the passes (`parked` sets it, whatever breaks that drops it: None), the game's process
        # she was parked on, and when it came out while no look has been made since (the Supervisor's monotonic; None
        # once one has): the gap in the looks before it is its activity's own, the park's, but the first look after it
        # comes within HANDS_FRESH_S of it or it's a gap (the activity's end waits for its pages first, the
        # Supervisor's FLUSH_S at most, a PC page's beeps 1.2 s, and nothing looks at her input meanwhile: the review
        # of S1Z-parked-quit found keys at the game then, the game sent behind before it was over, unseen), and the
        # least its wall time less the Supervisor's monotonic has been since it came out (`_back`: the PC's clock set
        # back)
        self._followed = self._followed_on = None
        self._first: float | None = None
        self._skew: float | None = None

    # --- what the Supervisor calls ----------------------------------------------------------------------------------

    def drain(self) -> None:
        """(the Supervisor's, at every tick in every state, halted too, and at every look at the alarm while a hunt
        waits on it) Her input looked at (`_look`, Pass.hands: the game in front and since when, Windows' last input
        and whether it was the player's keys; nothing sent), whatever the guard's mode and whether a pass is made, so
        its check that someone plays her goes by all of it, not one look as it's asked: the person come to the game
        while the Lie Detector's alarm was up (their clicks answering it more than BACK_S after), their keys before a
        food the player played since (its keys hide what came before them)."""
        self._look(self.supervisor.ports.clock.monotonic())

    def tick(self, now: float) -> None:
        """A pass every GUARD_S (behavior.guard's; the Supervisor's `now`): none with no game window, or with the
        client unfit to read (said in `skipped`; nothing pushed, a park wanted stays wanted); its episode pending on a
        game since started again stood down first (`_relaunched`), and the game's process an episode is set off on
        kept while it's pending (`_episode_on`: the Supervisor's game_process, at the pass that set it off, or the
        first that tells it)."""
        if now < self._next:
            return
        self._next = now + GUARD_S
        try:
            if self.guard.state.get("pending"):
                self._relaunched()
            self.skipped = self._why_not()
            if self.skipped is None:
                was = bool(self.pass_.front)  # (the game in front at the look before its own: `_seen`)
                told = self.pass_.told  # (her newest touch as of the pass before: `_hurt`)
                self.pass_.tick()
                self._seen(was)  # (its own look at her input, Pass._hands: as `_look`'s)
                self._hurt(told)
        except BaseException:
            self._followed = None  # (a pass that fails follows her through nothing: `known_parked`)
            raise
        if self.skipped is not None:
            self._followed = None  # (nor one not made: no game window, the client unfit, ...)
        if not self.guard.state.get("pending"):
            self._episode_on = None
        elif self._episode_on is None:
            self._episode_on = self.supervisor.game_process()

    def want(self, why: str, urgent: bool = False, by: str = GUARD_BY) -> WantedPark:
        """A park wanted (the Supervisor's wanted_park, the passes' note): why, urgent (nobody asked: a crash), for
        whom; at the guard's wall time now."""
        wanted = WantedPark(why, urgent, self.clock(), by)
        self.supervisor.wanted_park = wanted
        return wanted

    def hunt_began(self) -> None:
        """A hunt starts: the Supervisor's wanted park and last outcome over, and the guard afresh (`_fresh`)."""
        self.supervisor.wanted_park = self.supervisor.last_outcome = None
        self._fresh()

    def on_start(self, record) -> None:
        """The agent's start: the crash marker of the one before (`record`, agent.marker's): an agent that died hunting,
        parking or retreating wants her parked at once (urgent), unless a park is wanted already; the mode said, and
        where it comes from: `run --guard`'s for this run (agent.host.GuardOver, its `mode`: lab/settings.toml's [guard]
        mode not followed until `ctl guard MODE` sets one), else the file's (the audit of S1: the line named the file
        for a mode the file didn't hold)."""
        left = marker.left_behind(record) if isinstance(record, dict) else None
        if left is not None and self.supervisor.wanted_park is None:
            self.want(left.why, True, left.by)
        over = getattr(self.supervisor.settings, "mode", None)  # (`run --guard`'s, over the file's: GuardOver)
        where = ("`run --guard`, this run: a hand edit of lab/settings.toml's [guard] mode isn't followed until `ctl "
                 "guard MODE`" if over is not None else "lab/settings.toml [guard] mode")
        self.log(f"guard: {self._mode()} ({where})")

    def on_stood_down(self, by: str) -> None:
        """Her park stopped by hand (`by`: `ctl stop`), or a hard stop (`ctl stop --now`, `stop-player`, a lab/STOP the
        agent didn't write: Supervisor._halt_stopped, owner question 73): as input by hand has it (Guard.act), the
        episode not pending and the park wanted dropped, she's theirs now: its next pass starts no park on what set
        this one off (a park wanted it had taken while it couldn't park yet, the game away or the player down, among
        it), only on touches or her HP seen after it; and the game it was set off on forgotten (`_episode_on`), so one
        set off after it is on the game it's set off on (the review of 89a66f76 found the game of one a hard stop ended
        kept through the halt, and an episode set off after `ctl resume` on a game started again meanwhile stood down
        at its next pass, "the game started again" said of it); nor is she known parked any more till her next park
        (`known_parked`)."""
        self.guard.state["pending"] = False
        self._episode_on = self._followed = None  # (she's theirs: not known parked, `known_parked`)
        self._note_done()
        self.log(f"guard: stood down ({by}): no park until something sets it off again")

    def _relaunched(self) -> None:
        """(a pass due, its episode pending) The episode stood down once the game is another process than the one it
        was set off on (`_episode_on`, marker.same_game: a game started again has her at login or in town), as the
        Supervisor's `_drop_relaunched` stands it down with a park wanted on the game before (RELAUNCHED), said: its
        next pass starts no park on what set it off, only on touches or her HP seen after it (run G found an episode
        of touches or her HP, with no park wanted, kept pending through the relaunch, parking her at the new game's
        return). The park wanted is kept: one wanted on the game before is the Supervisor's to drop (`_drop_relaunched`,
        at its tick, before this), so one still wanted is wanted on this game, or on none known (owner question 60: a
        park wanted with no game window stays wanted). Kept while that can't be told: no game window now, ports that
        don't tell, none known as it was set off."""
        on, now = self._episode_on, self.supervisor.game_process()
        if on is None or now is None or marker.same_game(on, now):
            return
        self._episode_on = None
        self.guard.state["pending"] = False
        self.log(f"guard: stood down ({RELAUNCHED}): no park until something sets it off again")

    def parked(self, outcome, by: str) -> None:
        """How a retreat or a park came out (the Supervisor's `outcome`, for `by`; every one, its last_outcome and
        wanted park the passes' to read): one that got her there followed from now (`known_parked`: on the game's
        process now, the next look the first since it, due within HANDS_FRESH_S of now, and the guard's wall clock
        against the monotonic one from its wall time, `_back`), any other ending the one followed; one of the guard's
        own pushed as `nav --park --tell` did, "She's parked" (regular) on a safe place, else "She can't park"
        (critical, with how it came out); nothing for one stopped by hand (CANCELLED), nor for one that came out with
        the Lie Detector's alarm up (it ended her park at her next look or plan, or blocked it: her retreat from it is
        the Supervisor's next, and `--tell` pushed nothing then either, the alarm raised out of its park before its
        push), said in the log."""
        there = outcome is not None and outcome.there
        self._followed = outcome if there else None
        self._first = self.supervisor.ports.clock.monotonic() if there else None
        self._followed_on = self.supervisor.game_process() if there else None
        # (its wall time less the monotonic read after it: the clocks' difference or under it, `_back`)
        self._skew = outcome.t - self._first if there and outcome.t is not None else None
        if by != GUARD_BY or outcome is None or outcome.outcome in CANCELLED:
            return
        if self._alarm_up():
            self.log(f"guard: its park came out with the Lie Detector's alarm up, nothing pushed: {outcome.said()}")
            return
        safe = outcome.there and outcome.place is not None and NO_SAFE_PLACE not in outcome.place.why
        title, said = ("She's parked" if safe else "She can't park"), outcome.said()
        self.log(f"guard: {title}: {said}")
        telemetry.emit("event", kind="guard", text=f"{title}: {said}")
        _pager(self.supervisor, "park")(title, said, not safe)

    def by_hand(self) -> bool | None:
        """Whether someone plays her now, by the guard's check (Pass.hands: input later than the player's own keys, the
        game in front, within HAND_S), on her input as it was looked at all along (`drain`), whatever the guard's mode:
        the Supervisor's `by_hand`, before a retreat of its own from the Lie Detector. None, not known (no retreat
        then: fail closed), unless it shows someone playing now, where it can't tell: Windows wouldn't tell her input
        at this look (Pass.hands' None); it hasn't been looked at all along (each look within HANDS_FRESH_S of the one
        before, this tick's and its own as it's asked among them) for HANDS_KNOWN_S from the agent's start (one look
        can't tell when the game came to the front), nor for HIDDEN_S after a gap or a hunt's start (an activity ran,
        a park, a hunt, her pet's food: keys of the person's hidden among its plans' up to its end); or the player's
        last plan (its log: guard.player_last_key) is within HIDDEN_S of now (a food played inside a tick, with no gap
        in the looks). It had said nobody plays her 5 s after a park all through which someone did (the review of
        S1S-care)."""
        now = self.supervisor.ports.clock.monotonic()
        played = self._look(now)
        if played:
            return True
        if played is None or now - self._since < self._known_s:
            return None
        wall = self.clock()
        last = player_last_key(wall)
        return None if last is not None and wall - last <= HIDDEN_S else False

    def played_now(self) -> bool | None:
        """Her input looked at now, one look (`_look`): True, input of someone's seen with the game in front within
        HAND_S; None, Windows wouldn't tell; False, none seen. Not `by_hand`'s answer: no HANDS_KNOWN_S nor HIDDEN_S of
        looks after a gap. The checks through an Alt+Enter-twice try of the agent's own between hunts (FixGate.stopped),
        whose gaps are its own Alt+Enter's settle (`by_hand` would stay not known all through the hold between its two,
        and the way back would never go): Windows' last input is anyone's, the newest, and the game was in front at the
        look before, so a key since that look is seen at this one, but for keys within guard.KEY_SLACK_S of the
        player's whole-second stamp of that Alt+Enter, and none since, which it can't tell from its own."""
        return self._look(self.supervisor.ports.clock.monotonic())

    def just_back(self) -> float | None:
        """How long ago (s) the game came to the front, while that's under twice guard.BACK_S (Seen.held, the guard's
        own hold of a park after the game's return: whoever brought it may be about to play her, and their input
        before BACK_S isn't told from the click or Alt+Tab that brought it); None: longer ago, not in front, or not
        seen come back since its looks began (Pass.front_at 0)."""
        p, now = self.pass_, self.clock()
        if p.front and p.front_at and now < p.front_at + 2 * BACK_S:
            return max(0.0, now - p.front_at)
        return None

    def _look(self, now: float) -> bool | None:
        """Her input looked at now (Pass.hands; `now` the Supervisor's monotonic), the looks afresh from it after a gap
        over HANDS_FRESH_S (`_since`; its activity's plans may hide keys: HIDDEN_S): whether someone plays her (None:
        Windows wouldn't tell). The park followed (`known_parked`) followed no more after a gap (the one before the
        first look since it came out counted from when it came out: `_first`), at a look with the agent neither IDLE
        nor WAITING (halted, an error's halt among them: no pass of the guard's is made then; a hunt), at one that
        finds the guard's wall clock gone back since it came out (`_back`: its wall time read after `now`), and as
        each look has it (`_seen`: with the game in front at the look before this one, or this the first since it
        came out, which takes the game for in front since it)."""
        before = self._looked_at
        gap = now - before > HANDS_FRESH_S
        if gap:
            if before > float("-inf"):  # (a gap, not the first look: an activity ran)
                self._known_s = HIDDEN_S
            self._since = now
        self._looked_at = now
        was = bool(self.pass_.front)  # (the game in front at the look before this one)
        wall = self.clock()
        played = self.pass_.hands(wall)
        first, self._first = self._first, None
        back = self._back(wall - now)
        if (back or now - (before if first is None else first) > HANDS_FRESH_S
                or self.supervisor.state not in (State.IDLE, State.WAITING)):
            self._followed = None
        self._seen(was or first is not None)
        return played

    def _back(self, skew: float) -> bool:
        """Whether the guard's wall clock has gone back since the park followed came out (`skew`: that clock less the
        Supervisor's monotonic at a look, its wall time read after the monotonic one): more than CLOCK_SLACK_S under
        the least it has been since (`_skew`, from the outcome's wall time less the monotonic read after it). A delay
        between the two reads only adds to it, so it's never taken for the clock set back, nor is a slow drift of the
        PC's clock, which the least follows down."""
        least = self._skew
        if least is None:
            return False
        self._skew = min(least, skew)
        return skew < least - CLOCK_SLACK_S

    def _seen(self, was: bool) -> None:
        """(after each look at her input, Pass._hands: `_look`'s, and a pass's own) The park followed (`known_parked`)
        followed no more at a look Windows wouldn't tell (Pass.unknown), or one that sees input newer than it came out
        (Pass.input_at: anyone's, the click or Alt+Tab that brought the game to the front and keys within
        guard.KEY_SLACK_S of the player's whole-second stamp among it, which Pass._hands doesn't count as playing her:
        a plan of the player's since leaves her not known parked anyway, `known_parked`'s player_last_key, so any input
        then counts) with the game in front at it, or at the look before it (`was`): input between two looks may have
        reached the game before it was sent behind, and a look tells only where the foreground is as it's made. The
        review of S1Z-parked-quit found keys at the game within guard.BACK_S of its return, or right after her park,
        answered "nobody playing her since", and then a key at the game with the console clicked before the next look,
        Alt+Tab from the game (its Alt down at the game, her jump key) and keys at it while her park's end flushed its
        pages for half a second, the console clicked before the first look since it (`_look`'s `first`)."""
        p, out = self.pass_, self._followed
        if out is not None and (p.unknown or (out.t is not None and (p.front or was) and p.input_at > out.t)):
            self._followed = None

    def _hurt(self, told) -> None:
        """(after each pass of the guard's) The park followed (`known_parked`) followed no more, till her next park,
        at a pass that counts a new touch of hers (Pass.told moved from `told`, the pass before's: a hit may knock her
        off her platform), or finds her HP 0 (her Vitals' `zero`: dead, or dying). The guard's own episode doesn't say
        so for long: on alert only its "She needs you" ends it at once, so do her parks spent ("She can't park"), and
        her death ends its note (behavior.guard.Guard.act); the review of 4b0a388d found a quit answered "parked: where
        her last park left her" after touches on alert only, or after "She died"."""
        p = self.pass_
        if self._followed is not None and ((told is not None and p.told is not None and p.told != told)
                                           or self.vitals.zero):
            self._followed = None

    def known_parked(self):
        """(the Supervisor's, as a `ctl stop --quit` is taken IDLE or WAITING: the owner's answer 1 of 2026-11-24's
        second round) Its last outcome (the Supervisor's last_outcome) when the guard knows she's parked by its rule
        (behavior.guard.Pass._parked: a park or a stop's retreat told she's there, none since a hunt's start, nobody
        playing her since) on a safe place, at a look now, nobody having touched the game since by its looks: no input
        of anyone's seen since that outcome at a look with the game in front then or at the look before (`_seen`:
        stricter than its rule, which lets the click or Alt+Tab that brought the game back pass, and keys right after
        her park's plans, so its own check is spent within this one); None where it doesn't know, failing closed: no
        outcome of this agent's (the Supervisor's last_outcome and `_followed` are in memory, from its start: none of
        the agent's before it, `run --restart`'s among them, is known); an outcome on a place that isn't safe
        (retreat.Place.safe: a stop's retreat to the safest place within reach, say, the safety stop's, which isn't to
        a safe place, retreat.why_of: "parked: where her last park left her" would say so of it, and the quit would make
        no park of its own, the review of S1Z-parked-quit); the guard off (its rule isn't tracked then); a park wanted
        (the Supervisor's), or one of its own (its episode pending); her retreat from the Lie Detector (after one she
        isn't known parked: the person answered the test at the game); her input not looked at all along since that
        outcome (`_followed`: `_look`, a gap in the looks, the first since it counted from it, an activity of the
        agent's own among it, her pet's check or the window fix's try, or its pages' flush; one with the agent halted,
        an error's halt among it, or hunting; one that finds the PC's clock set back since it, `_back`; `_seen`, input
        seen since it with the game in front at that look or the one before, the first since it taking the game for in
        front before it, a look Windows wouldn't tell, this one's too; the switch to a console by hand among it, a
        click on it with the game in front at the look before: kept so, its trade-off put to the owner by the review of
        4b0a388d); a pass due not made (no game window, the client unfit), made with the guard off, or failing; a pass
        since that counted a new touch of hers or found her HP 0 (`_hurt`: on alert only, or once she died, the guard's
        episode ends at once and says nothing of it after; the review of 4b0a388d); a stand-down (`on_stood_down`: a
        hard stop, her park stopped by hand); a plan of the player's since that outcome's second (its log's last line:
        guard.player_last_key, whole seconds; its keys hide the person's, her pet's food among them, one played as the
        game was sent behind, no look seeing its key with the game in front); the game another process now than she was
        parked on, or either not known (a game started again has her at login or in town). Not seen by any look: a visit
        to the game and back between two of them (0.25 s apart), another window in front at both."""
        sup = self.supervisor
        out = sup.last_outcome
        if (out is None or out is not self._followed or out.t is None or out.place is None or not out.place.safe
                or out.by == LIE_DETECTOR_BY or sup.wanted_park is not None or self.guard.state.get("pending")
                or self._mode() == OFF):
            return None
        self._look(sup.ports.clock.monotonic())
        if out is not self._followed or not self.pass_._parked():
            return None
        last = player_last_key(self.clock())
        if last is not None and last > out.t:
            return None
        on, now = self._followed_on, sup.game_process()
        return out if on is not None and on[1] is not None and now == on else None

    def _alarm_up(self) -> bool:
        """Whether the Lie Detector's alarm is up now (the Supervisor's ports; one that can't be read: not up)."""
        try:
            return self.supervisor.ports.alarm.info() is not None
        except Exception:
            return False

    def status(self) -> dict:
        """The guard now, for `ctl status`: its mode, its episode (pending, parks made, alerts told), the park wanted,
        how her last park or retreat came out, and why the last pass wasn't made (None: it was)."""
        st, want, out = dict(self.guard.state), self.supervisor.wanted_park, self.supervisor.last_outcome
        return {"mode": self._mode(), "episode": st.get("episode"), "pending": bool(st.get("pending")),
                "parks": st.get("parks", 0), "told": list(st.get("told", ())),
                "note": None if want is None else want.why, "parked": None if out is None else out.said(),
                "skipped": self.skipped}

    # --- its helpers -------------------------------------------------------------------------------------------------

    @staticmethod
    def latest(hunter):
        """The perception service's newest state to act on through `hunter`'s client (no older than STATE_AGE_S, none
        waited for nor asked); None: none, or no client that hands states."""
        feed = _feed_of(hunter)
        if feed is None or not hasattr(feed, "latest"):
            return None
        return feed.latest(Asks(time.monotonic() - STATE_AGE_S), timeout=0.0, ask=False)

    @staticmethod
    def low(hunter, st) -> bool:
        """Whether state `st` has her HP under the stop rule, as `hunter`'s reserve has it (its hp_watch's threshold: in
        HP by her HP number, else her bar's share of her max HP)."""
        cur, most = st.hp_of if st.hp_of is not None else (None, hunter.max_hp)
        return (st.hp * (most or 1.0) if cur is None else cur) < hunter.hp_watch.threshold(most)

    # --- the Pass's and the Guard's inputs ----------------------------------------------------------------------------

    def _why_not(self) -> str | None:
        window_port = self.supervisor.ports.window
        present = window_port.present()
        if present is not True:
            return "no game window" if present is False else "whether the game window is there isn't known"
        if self.calibrated is not None:
            hunter = self.supervisor.hunter
            problem = client_fit(self.title, _feed_of(hunter), _eyes_of(hunter), calibrated=self.calibrated)
            if problem is not None:
                return problem.why
        return None

    def _latest(self):
        hunter = self.supervisor.hunter
        return None if hunter is None else self.latest(hunter)

    def _low(self, st) -> bool:
        hunter = self.supervisor.hunter
        return hunter is not None and self.low(hunter, st)

    def _mode(self) -> str:
        """[guard] mode as lab/settings.toml has it now (or `run --guard`'s over it for that run: agent.host.GuardOver):
        on unless it says off or alert. A file gone bad keeps its last good mode (gamelab.settings.current; the agent
        pages that version on the PC: agent.main.Agent._settings_look); on only if reading the settings raises."""
        try:
            mode = _settings(self.supervisor).guard.mode
        except Exception:
            return ON
        return mode if mode in (OFF, ALERT) else ON

    def _pass_mode(self) -> str:
        """(its Pass's `mode`, read at each pass) `_mode`; a pass made with the guard off follows no park of hers
        through it (`known_parked`: its rule isn't tracked off)."""
        mode = self._mode()
        if mode == OFF:
            self._followed = None
        return mode

    def _note(self) -> dict:
        want = self.supervisor.wanted_park
        return {} if want is None else {"why": want.why, "urgent": want.urgent}

    def _dialog(self) -> bool | str:
        """(its Pass's `dialog`) Whether the Lie Detector's pass dialog is seen up now (the Supervisor's
        `pass_dialog_up`: no move of hers starts while it is), or, the agent before having ended with that dialog not
        seen gone, or a hunt taken over in its wait to resume with it not seen gone (the review of ac3c5f24), why
        its park waits till a look has it not up (the Supervisor's `park_unseen`, in words, whatever park is wanted
        since, as every park of hers waits so: the audit of S1J, the review of 994b93f8): its park held,
        the episode kept, "She can't park yet" said once an episode, as with the game not in front; she parks once it's
        closed, or so seen."""
        sup = self.supervisor
        if sup.pass_dialog_up() is not None:
            return True
        unseen = getattr(sup, "park_unseen", None)
        why = None if unseen is None else unseen()
        return why if isinstance(why, str) else False

    def _note_done(self) -> None:
        self.supervisor.wanted_park = None

    def _busy(self) -> dict | None:
        sup = self.supervisor
        state = sup.state
        if state in (State.IDLE, State.WAITING):
            return None
        return {"command": sup.activity or state.value, "state": state.value}

    def _parked(self, since: float) -> tuple[bool, str] | None:
        out = self.supervisor.last_outcome
        if out is None or (out.t if out.t is not None else float("-inf")) < since:
            return None
        return out.there, out.said()

    def _start_park(self) -> None:
        self.supervisor.request_park(GUARD_BY)


class PetFeature:
    """Her pet between hunts (see the top), for `supervisor` and the game window titled `title`: the one PetCare
    (`care`; one made if None), shared by every hunter the agent builds (`adopt`: share_pet). Every PET_EVERY_S (the
    Supervisor's `now`) her keys followed (follow_keys: a park drives her by them too), then her pet tended as [pet]
    has it now (`care` off: no tend; `read_fullness` off: no read; `only_when_in_front`: none with another window in
    front), the game there or not (`present`: its window there and not minimized; away, the time isn't the pet's); a
    food the player refuses or doesn't answer said and tried at the next tick; the game's window back after none,
    `back`. With `calibrated` (gamelab.__main__._calibrated), every WAIT_POLL_S the client looked at, and right before
    each tend once a look said it may go (`pet --every` asked before each: the client may have gone full screen, or to
    its login screen where a key types into a field, since; at another size than her eyes' her idle hunter is dropped
    meanwhile, WindowFeature.misfit): unfit to read (client_fit), its PetWait instead of a tend (said once,
    nothing sent but the one bounded Alt+Enter-twice try when the pet is due a food, booked in window_size.FIXER, by
    the FixGate, refit never bringing the game forward for it: `gate`, its PetWait's `may_try` and `in_front_only`, its
    pictures her idle hunter's, whose client acts: see the top; with `[pet] care` off, or no gate, none). No PetWait
    without her idle hunter (see the top: the window fix sets the client right first, WindowFeature). A hard stop or
    the agent's end asked while it sends (Supervisor.stopping): its tend's next plan isn't sent (her actions'
    before_play, while it tends: Stopping), nor its try's next Alt+Enter (the PetWait's `stopped`: the gate's,
    FixGate.stopped, which asks it first). After a hunt taken over, until `ctl hunt`
    (Supervisor.front_held: someone is using the PC, the owner's answer 2 of 2026-11-19), nothing: no tend, the game in
    front or not, and no look at the client, so no PetWait try either, said once; so too while the Lie Detector's pass
    dialog is seen up, or not seen gone since (Supervisor.pass_dialog_up: its keys, a food's, a fullness read's
    double-click and Esc, would go to the dialog; the review of S1Z-ld-dialog), till it's closed, and while it isn't
    known with no look having had it not up since the agent's start, the Lie Detector's last alarm or a key player
    last down or held by a hard stop (Supervisor.dialog_unsure: left up by the agent before, or come in a halt whose
    clear the agent didn't follow, an error's or a hard stop's, a Lie Detector raising no alarm with no key player up;
    the game behind meanwhile, nothing tended till it's seen in front with no dialog), said once a change of why. `log`
    its lines."""
    name = "pet"

    def __init__(self, supervisor, title: str, care: PetCare | None = None, *, log: Callable[[str], None] = print,
                 calibrated: Callable[[tuple[int, int]], bool] | None = None, gate: "FixGate | None" = None):
        self.supervisor, self.title, self.log, self.calibrated = supervisor, title, log, calibrated
        self.gate = gate          # when its PetWait's Alt+Enter-twice try may go (None: never)
        self.care = care if care is not None else PetCare(None, None, log=log)
        # (the one PetCare, every hunter's: [pet] read at each tend, between hunts and at her hunts' looks, not on her
        # parks' or retreats' trips, and her pet food's doubt paged through its notifier, [alerts] pet_food)
        self.care.switches = lambda: _settings(self.supervisor).pet
        self.care.page = _paged(supervisor)
        self.hunter = None        # the hunter it was last shared with (her idle one between hunts)
        self.wait: PetWait | None = None  # its wait while the client is unfit (with `calibrated`)
        self.waiting = False      # ... waiting now
        self.level: float | None = None  # the fullness followed at the last tend
        self._next = float("-inf")  # when the next tend is due (the Supervisor's monotonic)
        self._poll = float("-inf")  # ... and the next look at the client
        self._gone = False        # no game window since the last look: `back` once it's there again
        self._held_said = False   # (a hunt taken over) said that nothing is tended till `ctl hunt`
        # (the Lie Detector's pass dialog up, or not known) why nothing is tended till it's seen not up, as said last
        self._dialog_said: str | None = None

    def adopt(self, hunter) -> None:
        """A hunter the agent builds or takes: the one PetCare its own (share_pet), its wait (with `calibrated`) for its
        eyes. Nothing for a hunter that sends no keys."""
        if hunter is self.hunter or getattr(hunter, "actions", None) is None:
            return
        share_pet(hunter, self.care)
        self.hunter, self.waiting = hunter, False
        self.wait = self._wait_for(hunter) if self.calibrated is not None else None

    def tick(self, now: float) -> None:
        hunter = self.supervisor.hunter
        if hunter is not None and hunter is not self.hunter:  # (one the Supervisor didn't hand it)
            self.adopt(hunter)
        if hunter is None:  # (none built yet, or to be built again: nothing to feed her pet by)
            self.hunter, self.wait = None, None
        window_port = self.supervisor.ports.window
        there = window_port.present() is True
        if not there:
            self._gone = True
        elif self._gone:
            self._gone = False
            self.back()
        if self.hunter is None or self.care.actions is None:
            return
        # (a hunt taken over, until `ctl hunt`: someone is using the PC, so nothing of her pet's care, its client's try
        # neither: Supervisor.front_held)
        if (held := getattr(self.supervisor, "front_held", lambda: None)()) is not None:
            if not self._held_said:
                self._held_said = True
                self.log(f"pet: nothing tended ({held}: someone is using the PC)")
            return
        self._held_said = False
        # (the Lie Detector's pass dialog seen up, or not seen gone since, or not known with no look having had it not
        # up since the agent's start, the Lie Detector's last alarm or a key player last down or held: no food, no
        # fullness read, no client look, so no PetWait try either, till it's seen not up; keys then would go to the
        # dialog: Supervisor.pass_dialog_up, Supervisor.dialog_unsure)
        up = (getattr(self.supervisor, "pass_dialog_up", lambda: None)()
              or getattr(self.supervisor, "dialog_unsure", lambda: None)())
        if up is not None:
            if self._dialog_said != up:
                self._dialog_said = up
                self.log(f"pet: nothing tended ({up})")
            return
        self._dialog_said = None
        due = now >= self._next
        # (the client looked at every WAIT_POLL_S, and once more right before a tend a look said may go)
        if there and self.calibrated is not None and (now >= self._poll or (due and not self.waiting)):
            self._poll = now + WAIT_POLL_S
            self.waiting = self.wait is not None and self.wait()
        if there and self.waiting:  # (the client unfit: nothing sent, said once)
            return
        if not due:
            return
        self._next = now + PET_EVERY_S
        follow_keys(self.hunter, log=self.log)
        pet = _settings(self.supervisor).pet
        if not pet.care:
            return
        if pet.only_when_in_front and window_port.in_front() is not True:
            return
        present = there and window_port.minimized() is False
        actions = self.care.actions
        before = getattr(actions, "before_play", None)
        actions.before_play = self._gate(before)  # (each plan of its tend: none once a hard stop or the end is asked)
        try:
            self.level = self.care.tend(present=present, read_ok=pet.read_fullness)
        except (Stopping, client.HardStopped) as e:  # (a hard stop or the agent's end asked as it tended, the gate's
            self.log(f"pet: its care cut short, nothing more sent: {e}")  # refusal among them: client.stop_all)
        except client.PlayerError as e:  # refused (the alarm come meanwhile), the player stopped: again next time
            self.log(f"pet: no food given ({type(e).__name__}: {e}); tried again at the next tick")
        finally:
            actions.before_play = before

    def back(self) -> None:
        """The game's window back after none: the time since her pet's fullness was last followed isn't counted, the
        pet not out (PetCare.away), once."""
        self.care.away()

    def status(self) -> dict:
        """Her pet now, for `ctl status`: its fullness followed and whether a food is due (behavior.pet.due_to_feed),
        why it waits (None: it doesn't), and the hour's Alt+Enter tries (window_size.FIXER)."""
        now = self.care.clock()
        due, level = due_to_feed(now)
        why = None if self.wait is None or not self.waiting or self.wait.waiting is None else self.wait.waiting[1]
        return {"fullness": None if level is None else round(level, 1), "due": due, "waiting": why,
                "window_tries": len(window_size.FIXER.recent(time.monotonic()))}

    def _stopped(self) -> str | None:
        """Why nothing more of her pet's care may be sent now (the Supervisor's `stopping`: a hard stop or its end
        asked), or None."""
        return self.supervisor.stopping()

    def _gate(self, before: Callable[[], None] | None) -> Callable[[], None]:
        """Her actions' before_play while it tends (Actions.play asks it before each plan: PetCare's double-click, foods
        and Esc): Stopping once nothing more may be sent (`_stopped`), else `before` (her hunter's own) as ever."""
        def gate() -> None:
            if (why := self._stopped()) is not None:
                raise Stopping(why)
            if before is not None:
                before()
        return gate

    def _wait_for(self, hunter) -> PetWait | None:
        """Her pet's wait while the client is unfit, for `hunter`'s eyes and client (its picture and the Lie Detector on
        it, as gamelab.__main__._lie_detector_look has it), on the Supervisor's clock, its try made only by the gate
        (`may_try`: `_may_try`), refit never bringing the game forward for it (`in_front_only`; its pictures are the
        hunter's client's, which acts: the game sent behind just before one while it draws off its client is brought
        forward once by that read, with no key), and stopped by the gate's checks through it (FixGate.stopped; no gate:
        `_stopped`); None: no client that gives pictures, or no eyes."""
        feed, eyes = _feed_of(hunter), _eyes_of(hunter)
        if feed is None or eyes is None or not hasattr(feed, "full_frame"):
            return None

        def picture():
            return feed.full_frame(time.monotonic(), any_size=True)

        def spot():
            return window_size.lie_detector_sighting(picture())
        return PetWait(self.title, lambda: client_fit(self.title, feed, eyes, calibrated=self.calibrated), picture,
                       spot=spot, log=self.log, clock=self.supervisor.ports.clock.time, fixer=window_size.FIXER,
                       stopped=self._stopped if self.gate is None else self.gate.stopped, may_try=self._may_try,
                       in_front_only=True)

    def _may_try(self) -> str | None:
        """Why its PetWait may make no Alt+Enter-twice try now (PetWait's `may_try`), or None: her pet's care off
        ([pet] care: no try, as no tend), no gate given, or the gate's (FixGate.why_not)."""
        try:
            if not _settings(self.supervisor).pet.care:
                return "her pet's care is off ([pet] care)"
        except Exception as e:
            return f"lab/settings.toml not read ({type(e).__name__}: {e})"
        if self.gate is None:
            return "nothing tells when an Alt+Enter of the agent's own may go (no gate)"
        return self.gate.why_not()


NOT_IN_FRONT = "the game isn't in front: nothing brings it forward between hunts"  # (FixGate's)
# (FixGate.why_not) Its hold after the game's return by a `ctl stop --quit`'s own bring-forward, nobody's input in it or
# since (Supervisor.own_return), in words, by how long ago (`back`, s): guard.BACK_S alone, not twice, the guard's looks
# not telling a touch from what brought the game back till then (the review of S1J-quit-now)
OWN_BACK = (f"the game came to the front {{back:.0f}} s ago, by the agent's own bring-forward: none till {BACK_S:g} s "
            "after (till then its looks can't tell a touch of someone's from what brought it)")
# (WindowFeature.kept_size) Why a look at the Lie Detector's pass dialog can't follow the game brought to the front at
# the client's size, in words, where nothing of the agent's own sets it right: at the wrong resolution
# (window_size.wrong_resolution: windowed at 1920x1080, or at a size a try's way back left it windowed at), its words;
# full screen or windowed at another size (`size`) with the window fix not setting it right (`why`: given up, switched
# off, lab/settings.toml not taken), and how the person sets it back at the game while the agent runs (`keys`: from
# full screen one Alt+Enter, FROM_FULL; windowed, Alt+Enter twice or its resolution in the game's options,
# FROM_WINDOWED, whether it's the game's own not known with no try made), `python -m gamelab window 1366x768` being
# refused then (the audit of S1J found those words naming it)
KEPT_WONT = ("its client is {size}, a size the pass dialog isn't looked at, which the window fix won't set right "
             "({why}): set it back to 1366x768 at the game ({keys}: `python -m gamelab window` is refused while the "
             "agent runs)")
FROM_FULL = "Alt+Enter, windowed at its own size"
FROM_WINDOWED = "Alt+Enter twice, full screen then windowed at its own size, or its resolution in the game's options"
# (WindowFeature: the client at the wrong resolution, windowed at 1920x1080 or at a size a try's way back left it
# windowed at, set in the game's options, which nothing of the agent's own sets right: `_wrong`) its page's kind of
# alert ([alerts] resolution:
# the PC's beeps and toast and the phone, by default), title and text, and what a hunt asked meanwhile is told (the
# Supervisor's `build_help`)
RESOLUTION = "resolution"
RESOLUTION_TITLE = "MapleStory: the wrong resolution"
RESOLUTION_PAGE = ("{words}. Till then nothing that needs her eyes runs: no guard's pass or park, no hunt, no pet "
                   "food, no look at the Lie Detector's pass dialog")
RESOLUTION_HELP = "{words} (nothing of the agent's own sets it right)"


class FixGate:
    """When the agent may send an Alt+Enter-twice try of its own between hunts (the WindowFeature's, her pet's
    PetWait's), or in a Lie Detector's pass dialog's wait at another client size, a hunt's resume's wait among it (the
    WindowFeature's, through Supervisor._quit_fix), for `supervisor` and `guard` (the GuardFeature: its check that
    someone plays her): `why_not()` before a try (any why: none then, its caller's STEADY_S counted afresh), `stopped()`
    through it (window_size.refit's: before each Alt+Enter, right before its keys and every POLL_S of the hold between
    them). Each says why not in words, or None, the front held after a hunt taken over first (Supervisor.front_held: no
    Alt+Enter of the agent's own until `ctl hunt`, the owner's answer 2 of 2026-11-19); a `ctl stop` or `ctl park`
    waiting, or the running session's stop asked in its resume's wait, among the rest (Supervisor.command_waiting).
    Neither brings the game forward nor sends anything."""

    def __init__(self, supervisor, guard: GuardFeature):
        self.supervisor, self.guard = supervisor, guard

    def why_not(self) -> str | None:
        """Why no try may start now, the first that holds: the front held after a hunt taken over
        (Supervisor.front_held, until `ctl hunt`: `_held`); a hard stop or the agent's end asked, or a `ctl stop` or
        `ctl park` waiting for the loop or with a `ctl stop --quit` (Supervisor.command_waiting: the one waiting with a
        quit, all through its wait, never taken by the loop), or the running session's stop asked (a try in a hunt's
        resume's wait on the pass dialog: the session ends); [checks] window_size_fix off, or lab/settings.toml
        that can't be taken as written (fail closed: `_switch`); the game not in front (nothing brings it forward
        between hunts) or that not known; the player not up; someone playing her by the guard's check, or that not known
        (GuardFeature.by_hand: her input looked at all along, HANDS_KNOWN_S from the agent's start, HIDDEN_S after a gap
        or the player's last plan; fail closed); the game come to the front under twice BACK_S ago
        (GuardFeature.just_back: the guard's own hold of a park after the game's return, for whoever brought it), but
        for a return that was a `ctl stop --quit`'s own bring-forward at once with nobody's input in it or since
        (Supervisor.own_return: the owner's answer 3 of 2026-11-25, its hold had left no room within the quit's
        QUIT_WAIT_S for her park after the client set right; not a hunt's resume's look nor `run --restart`'s, nor
        the agent's own after a Lie Detector with nothing else waiting on it: Supervisor._idle_front), held
        under BACK_S alone (OWN_BACK): the guard's looks don't count input within BACK_S of a return as someone playing
        her (behavior.guard.Pass._hands), so a try begun sooner would go on through a touch then, `stopped` blind to it,
        and a `ctl stop --quit` take that touch for its Alt+Enter's (the review of S1J-quit-now found her park begun at
        once over it); from BACK_S on they see every touch, through the try too, and own_return any since the return
        before it."""
        sup = self.supervisor
        why = self._held() or sup.stopping() or sup.command_waiting()
        if why is not None:
            return why
        why = self._switch()
        if why is not None:
            return why
        front = sup.ports.window.in_front()
        if front is not True:
            return NOT_IN_FRONT if front is False else "whether the game is in front isn't known"
        if sup.ports.input.up() is not True:
            return "the player isn't running"
        try:
            played = self.guard.by_hand()
        except Exception as e:
            return f"whether someone's playing her isn't known ({type(e).__name__}: {e})"
        if played is None:
            return NOT_KNOWN
        if played:
            return "someone's playing her"
        back = self.guard.just_back()
        if back is None:
            return None
        if not self._own_return(back):
            return (f"the game came to the front {back:.0f} s ago: whoever brought it may be about to play her "
                    f"(none till {2 * BACK_S:g} s after)")
        return OWN_BACK.format(back=back) if back < BACK_S else None

    def _own_return(self, back: float) -> bool:
        """Whether the game's return to the front `back` s ago was a `ctl stop --quit`'s own bring-forward, nobody's
        input since (Supervisor.own_return), so its hold has nobody to wait for but the guard's looks' own BACK_S
        (OWN_BACK); a Supervisor without it, or one that fails: no."""
        own = getattr(self.supervisor, "own_return", None)
        try:
            return own is not None and own(back) is True
        except Exception:
            return False

    def stopped(self) -> str | None:
        """Why nothing more of a try may be sent now, the first that holds: the front held after a hunt taken over
        (`_held`); a hard stop or the agent's end asked, a `ctl stop` or `ctl park` waiting (for the loop, or with a
        `ctl stop --quit`: the review of ce2e65da found its try in that quit's wait going on through one), the Lie
        Detector's alarm up (the ports': the alarm file) or unreadable, the game not in front any more, someone's input
        seen or Windows not telling it (GuardFeature.played_now: one look each time, as a try's own settle is a gap in
        the looks); None: go on."""
        sup = self.supervisor
        why = self._held() or sup.stopping() or sup.command_waiting()
        if why is not None:
            return why
        try:
            up = sup.ports.alarm.info() is not None
        except Exception:
            return "the Lie Detector's alarm can't be read"
        if up:
            return "the Lie Detector's alarm is up"
        if sup.ports.window.in_front() is not True:
            return "the game isn't in front any more: nothing brings it forward between hunts"
        try:
            played = self.guard.played_now()
        except Exception as e:
            return f"whether someone's playing her isn't known ({type(e).__name__}: {e})"
        if played:
            return "someone's playing her"
        if played is None:
            return "whether someone's playing her isn't known (Windows won't tell her input)"
        return None

    def _held(self) -> str | None:
        """The front held after a hunt taken over (Supervisor.front_held, as PetFeature asks it), in words: no Alt+Enter
        of the agent's own until `ctl hunt` (a try would be held at window_size._press at every WAIT_POLL_S, its viewer
        made each time); None: not held."""
        held = getattr(self.supervisor, "front_held", lambda: None)()
        return None if held is None else f"{held}: no Alt+Enter of the agent's own until `ctl hunt`"

    def _switch(self) -> str | None:
        """[checks] window_size_fix as the Supervisor reads it now, off when lab/settings.toml can't be taken as
        written (gamelab.settings.load raising): gamelab.settings.current keeps the last good settings for a file gone
        bad, defaults included, so a switch turned off in a file with a typo would read on."""
        try:
            on = _settings(self.supervisor).checks.window_size_fix
        except Exception as e:
            return f"lab/settings.toml not read ({type(e).__name__}: {e})"
        if not on:
            return "[checks] window_size_fix is off"
        try:
            settings_file.load()
        except settings_file.SettingsError as e:
            return f"lab/settings.toml can't be taken ({e}): [checks] window_size_fix taken as off"
        return None


class WindowFeature:
    """The game's client set to a size her eyes are calibrated for, between hunts, when her idle hunter can't be built
    at the size it is (the owner's answer 4 of 2026-11-19: at the agent's start full screen, say, her idle build fails,
    and with no idle hunter there's no guard's pass, no tend, no PetWait and no park). Every WAIT_POLL_S (the
    Supervisor's `now`) while the agent waits on her failed idle build (Supervisor.idle_build_failed), or on a Lie
    Detector's pass dialog whose look isn't known with the game in front (Supervisor.dialog_unseen: the perception
    service looks for it at the game's own 1366x768 alone, so at another size that wait never ends by itself, the agent
    halted for good; its first line says so, DIALOG_SIZE; the audit of ded92acf), the client looked at (client_fit, the
    window alone: no capture); at a size her eyes have no calibration for, an episode (said once, with what the person
    may do by what will come, which is also the Supervisor's `build_help`, what a hunt asked meanwhile is told:
    `_help`), and the one window fix (control.window_size.SizeFix: Alt+Enter twice, STEADY_S, AGAIN_S, TRIES, UNPRESSED,
    HOURLY in window_size.FIXER, the HUD seen and the Lie Detector looked for before each Alt+Enter on its picture) when
    its gate allows (`gate`, FixGate.why_not; none: STEADY_S afresh, its why said once an episode), on the perception
    service's picture through a client of its own that sends no keys (`viewer()`: made once a try may come, closed
    whenever none may, at the episode's end, while the game is minimized and once the fix has given up), never bringing
    the game forward (`in_front_only`), cut short by the gate (FixGate.stopped). Set right, by it or by hand: her idle
    hunter tried again at once (Supervisor.build_soon). Given up: its viewer closed and not made again, paged once
    (alert "guard", regular), and it waits for the person (the client set right, the episode over: `_gave_up`).
    Full screen or windowed at another size (its window resized by something else: the owner's rule of 2026-11-19
    covers both), the same fix; at the wrong resolution (window_size.wrong_resolution: windowed at 1920x1080, or at a
    size a try's way back left it windowed at, the game's own resolution set in its options, which Alt+Enter twice comes
    back to), no try, its words said and paged (`_wrong`, after a try that finds it too; with no idle hunter built nor
    failing, no map between hunts say: `_unbuilt`; in a hunt, from its looks: `hunting`). Her idle hunter dropped as
    the client leaves the size her eyes are made for (`misfit`), built again at once as it's back before an episode was
    opened (`fit_again`), and the client's size where nothing of the agent's own sets it right, for its look at the pass
    dialog and a quit (`kept_size`, `resolution`). Nothing with no `calibrated`; no tick with no `viewer`. Only on the
    controller thread, as every Alt+Enter of the agent's (window_size: one try at a time)."""
    name = "window"

    def __init__(self, supervisor, title: str, gate: FixGate, *,
                 calibrated: Callable[[tuple[int, int]], bool] | None = None,
                 viewer: Callable[[], object] | None = None, log: Callable[[str], None] = print):
        self.supervisor, self.title, self.gate, self.calibrated, self.viewer, self.log = (
            supervisor, title, gate, calibrated, viewer, log)
        self.fix = window_size.SizeFix(title, log=log, spot=self._spot, in_play=self._in_play, stopped=gate.stopped,
                                       in_front_only=True)  # (counted in window_size.FIXER, the hunts' and the pet's)
        self.client = None               # its viewer, a perception client (None: none open)
        self.unfit: str | None = None    # the client's size while it's unfit, in words (an episode on)
        self.why_not: str | None = None  # why no try may come now (None: one may)
        self._said: set[str] = set()     # whys said this episode
        self._paged = False              # its give-up paged this episode
        # the wrong resolutions paged since the client was last set right, in words (`_page_wrong`: between hunts and in
        # a hunt alike)
        self._wrong_paged: set[str] = set()
        self._hunt_said: str | None = None  # the wrong resolution said in her hunt's looks (`hunting`), in words
        self._dropped = False  # her idle hunter dropped for the client's size, not built since (`misfit`, `fit_again`)
        self._next = float("-inf")       # when the client is looked at next (the Supervisor's monotonic)
        # (`_read`) its last read: the window's handle, its words for `kept_size` and for `resolution`
        self._kept: tuple[int, str | None, str | None] | None = None

    def tick(self, now: float) -> None:
        if self.calibrated is None or self.viewer is None or now < self._next:
            return
        self._next = now + WAIT_POLL_S
        sup = self.supervisor
        built = sup.idle_build_failed() is None
        dialog = getattr(sup, "dialog_unseen", lambda: None)() if built else None
        if built and dialog is None:  # (built, or none wanted, or the agent waits on the game or the desktop)
            if sup.hunter is None and self._unbuilt():  # (none built, none failing: no map, say)
                return
            return self._over(gone=sup.hunter is not None or sup.ports.window.present() is False)
        wrong = self._read()[1]
        if wrong is not None:  # (windowed at 1920x1080 or at a size a try came back to: no Alt+Enter mends it)
            return self._wrong(wrong, dialog)
        problem = client_fit(self.title, None, None, calibrated=self.calibrated)
        if problem is None or problem.kind != "size":
            return self._fit(dialog)
        helps = self._help()
        size = self._size_words()
        if self.unfit != size:  # (said by what will come, as a hunt asked meanwhile is told: the review of S1U-agent;
            self.unfit = size   # again where the size changed in it, the wrong resolution sent full screen, say)
            held = "her idle hunter can't be built at this size" if dialog is None else dialog
            self.log(f"window: the client is {self.unfit}: {held}; {helps}")
        sup.build_help = helps
        if self.fix.gave_up is not None:  # (no try till the client is set right, the episode over then: no viewer)
            return self._gave_up()
        why = self.gate.why_not()
        if why is not None:  # (no try now: its STEADY_S afresh once one may, its viewer let go of)
            self.why_not = why
            self.fix.restart_steady()
            self._close()
            if why not in self._said:
                self._said.add(why)
                self.log(f"window: no Alt+Enter: {why}")
            return
        self.why_not = None
        if self.client is None:  # (made once a try may come: it connects while the fault stands STEADY_S)
            self.client = self.viewer()
        if self.fix(problem):
            sup.build_soon("the game's client set right with Alt+Enter")
        elif (wrong := self._read()[1]) is not None:  # (its try came back windowed at the game's own resolution)
            self._wrong(wrong, dialog)
        elif self.fix.gave_up is not None:
            sup.build_help = self._help()
            self._gave_up()

    def quit_tick(self, now: float) -> None:
        """(the Supervisor's `_quit_fix`: a `ctl stop --quit`'s wait, its idle build failed, time left of that wait; or a
        Lie Detector's pass dialog's wait, HALTED, its look not known with the game in front at another size, a hunt's
        resume's among it, Supervisor.dialog_unseen; the Lie Detector's alarm down, no hard stop nor end asked) Its tick
        as between hunts, by its own rules and gate
        (FixGate: the game in front already, which the quit's wait brings there itself at once, the try never bringing
        it forward; nobody playing her, the game not just come to the front, the quit's own bring-forward with nobody's
        input since held guard.BACK_S alone, no `ctl stop` or `ctl park` waiting with the quit, [checks]
        window_size_fix; SizeFix's bound), so a client at a size her eyes aren't calibrated for is set right and she
        parks within that wait where there's time for it (the owner's decision of 2026-11-19: the agent sets a wrong
        window size right itself)."""
        self.tick(now)

    @property
    def pressed_at(self) -> float | None:
        """When the player answered the last Alt+Enter of its tries (SizeFix.pressed_at, time.monotonic; None: none
        yet): Windows' last input till someone else's, which the Supervisor's `ctl stop --quit` doesn't take for the
        person's keyboard or mouse (`_quit_fix`)."""
        return self.fix.pressed_at

    def kept_size(self) -> str | None:
        """(Supervisor._kept_size: a bring-forward of the agent's own that a look at a Lie Detector's pass dialog must
        follow: its own look with nothing else waiting on it, `_idle_front`, and its words, `_idle_never`; a `ctl stop
        --quit`'s or `run --restart`'s park or look, `_quit_front`; the review of a4df5fc1, and the audit of S1J, which
        found the quit's pulling the game over the person's window again and again, her park never coming) The
        client's size in words, why the look can't follow and how to set it right, where the pass dialog isn't looked
        at (the perception service looks for it at the game's own 1366x768 alone, as the Violetta watcher does) and
        nothing of the agent's own sets it right, so bringing the game to the front mends nothing, the person's to set
        right (`_read`): the wrong resolution (window_size.wrong_resolution: windowed at 1920x1080, or at a size a try's
        way back left it windowed at; set in the game's options), or full screen or windowed at another size with the
        fix given up or switched off (KEPT_WONT: the review of a4df5fc1's fixes found the tries made there). None:
        1366x768, full screen or windowed at another size this fix sets right by its own gate once the game is in front
        (a look is useful there), not known, no game window, or no `calibrated` (no fix)."""
        return self._read()[0]

    def resolution(self) -> str | None:
        """(Supervisor._wrong_resolution: a `ctl stop --quit` or `run --restart` answered at once there, not parked,
        nothing of the agent's own setting it right; IDLE's no-map why, `_ready_tick`; her hunt's looks, `_hunt_wrong`)
        The wrong resolution's words (window.wrong_resolution) while the client is windowed at it
        (window_size.wrong_resolution: at 1920x1080, or at a size a try's way back left it windowed at, the game's own
        resolution; `_read`: a minimized game's last read of that same window, let go of once the episode ends or her
        idle hunter is built); None: not so (windowed at another size, a size this fix sets right, among it), not known,
        no game window, or no `calibrated` (no fix)."""
        return self._read()[1]

    def misfit(self) -> str | None:
        """(Supervisor._refit: each tick IDLE or WAITING with her idle hunter built, a `ctl stop --quit`'s wait among
        it) Why her idle hunter's eyes don't fit the client now, in words: they're made for another size than the
        client's (full screen, or windowed at another size), so she's dropped (Supervisor.rebuild), her build fails at
        that size and the agent waits on it: this fix sets it right by its own gate, then she's built and the look and
        her park follow; at the wrong resolution it's said (`_wrong`). Remembered (`_dropped`): back at her eyes' size
        before an episode was opened, she's built again at once (`fit_again`). The owner's answer of 2026-12-01 and the
        call stated with it (i): the audit of S1J found the agent IDLE at full screen with her idle hunter built for
        1366x768, this fix never ticking and a quit bringing the game forward again and again, never parking her. None:
        they fit, the game minimized (its client then not its own) or gone, no idle hunter or eyes known, or no
        `calibrated` (no fix). Read off the window alone, no capture."""
        if self.calibrated is None:
            return None
        eyes = _eyes_of(self.supervisor.hunter)
        read = None if eyes is None else _client(self.title)
        if read is None or read[0] == tuple(eyes):
            return None
        self._dropped = True
        return f"the game's client is {_shown(*read)} now, not her eyes' {eyes[0]}x{eyes[1]}"

    def fit_again(self) -> None:
        """(Supervisor._refit: each tick the agent waits on her idle build that failed, a `ctl stop --quit`'s wait among
        it) Its episode over as soon as the client is windowed at a size her eyes are calibrated for again, set so by
        the person most often (the wrong resolution set right in the game's options, full screen left by Alt+Enter at
        the game), her idle hunter built in that very tick (`_fit`, `build_soon`): `tick`'s own look comes every
        WAIT_POLL_S, and the guard's pass, every guard.GUARD_S, had come between, her park wanted asked with her not
        built yet, blocked ("She can't park" pushed, the next one 120 s on). So too with no episode opened, after her
        idle hunter was dropped for the client's size (`_dropped`: `misfit`), the client back before this fix's tick
        opened one: her build had failed at that size, tried again BUILD_AGAIN_S on only (the review of 87ef7301 found
        a full screen moment of 2 s leave her unbuilt for 30 s, the guard blind and her pet untended), once (her build
        failing then for something else waits its BUILD_AGAIN_S). Read off the window alone; nothing with neither, the
        game minimized or gone, or no `calibrated`."""
        if self.calibrated is None or (self.unfit is None and not self._dropped):
            return
        if not self._fits():
            return
        if self.unfit is not None:
            return self._fit(None)
        self._dropped = False  # (said by the build's own line: "her idle hunter tried again at once: ...")
        self.supervisor.build_soon("the game's client is a size her eyes are calibrated for again")

    def _fits(self) -> bool:
        """(`fit_again`, `_unbuilt`) Whether the client is windowed at a size her eyes are calibrated for now, read off
        the window alone; not with the game minimized or gone."""
        read = _client(self.title)
        return read is not None and not read[1] and self.calibrated(read[0])

    def _unbuilt(self) -> bool:
        """(`tick`: no idle hunter built and none failing to be, as none is wanted with no map between hunts, or as
        the agent waits on the game or the desktop) The wrong resolution said and paged all the same (`_wrong`: the
        review of f4c8b0b8 found it neither with no map, the agent IDLE there, a `ctl hunt --map M` the first to meet
        it), its episode over once the client is windowed at a size her eyes are calibrated for (`_fit`, said; gone
        full screen or windowed at another size meanwhile, kept till then: no fix of the agent's own is wanted there
        with nothing to build, and a hunt's start sets it right); whether it's either (nothing more in the tick)."""
        wrong = self._read()[1]
        if wrong is not None:
            self._wrong(wrong, None)
            return True
        if self.unfit is not None and self._fits():
            self._fit(None, build=False)
            return True
        return False

    def _fit(self, dialog: str | None, build: bool = True) -> None:
        """(`tick`, `fit_again`, `_unbuilt`) The client fit again: with an episode on, said (her idle hunter built at
        once where it waits on her idle build: `dialog` None and `build`), her idle hunter tried again at once
        (Supervisor.build_soon, her drop for the client's size answered: `_dropped`); the episode over."""
        if self.unfit is not None:
            self.log("window: the client is fit again"
                     + (": her idle hunter is built at once" if dialog is None and build else ""))
            self._dropped = False
            self.supervisor.build_soon("the game's client is a size her eyes are calibrated for again")
        self._over(gone=True)

    def _read(self) -> tuple[str | None, str | None]:
        """(`kept_size`, `resolution`, `tick`, `_unbuilt`) The client's size read off the window alone, no capture
        (client_fit's way), in words: (where nothing of the agent's own sets it right, `kept_size`'s; the wrong
        resolution, `resolution`'s). At the wrong resolution (window_size.wrong_resolution: windowed at 1920x1080, or at
        a size a try's way back left it windowed at, kept in its fix's fixer, window_size.FIXER), its words, both
        (window.wrong_resolution); full screen or windowed at another size with this fix not setting it right (given
        up, switched off, lab/settings.toml not taken: `_wont_fix`), KEPT_WONT's, the first alone; the game minimized
        (its client then not its own), those last read off that same window (its handle: let go of once the episode
        ends or her idle hunter is built, `_over`), else not known. (None, None): 1366x768, full screen or windowed at
        another size this fix sets right (the owner's rule of 2026-11-19: the review of 87ef7301 found every windowed
        size taken for the wrong resolution, which Alt+Enter twice had set right), not known, no game window, or no
        `calibrated` (no fix)."""
        if self.calibrated is None:
            return None, None
        try:
            hwnd = window.find_game(self.title)
        except RuntimeError:  # (no game window)
            self._kept = None
            return None, None
        if window.minimized(hwnd):
            kept = self._kept
            return (kept[1], kept[2]) if kept is not None and kept[0] == hwnd else (None, None)
        area = window.client_rect(hwnd)
        size = (area["width"], area["height"])
        full = window.full_screen(hwnd, area)
        if size in window.CLIENT_SIZES:
            kept = wrong = None
        elif (wrong := window_size.wrong_resolution(size, full, self.fix.fixer)) is not None:
            kept = wrong
        else:  # (full screen, or windowed at another size: this fix's to set right by its own gate, unless it won't)
            wont = self._wont_fix()
            kept = None if wont is None else KEPT_WONT.format(size=_shown(size, full), why=wont,
                                                              keys=FROM_FULL if full else FROM_WINDOWED)
        self._kept = (hwnd, kept, wrong)
        return kept, wrong

    def _wrong(self, words: str, dialog: str | None) -> None:
        """(`tick`: the client at the wrong resolution, windowed at 1920x1080 or at a size its try's way back left it
        windowed at, `_read`; `_unbuilt`) The wrong resolution, set in the game's options (the owner's answer of
        2026-12-01: "the 1920x1080 window size should never happen, should throw a warning complaining about the wrong
        resolution"): no Alt+Enter (Alt+Enter twice comes back to it), nothing of the agent's own setting it
        right (its viewer let go of, STEADY_S afresh); why none comes its words (`why_not`), and a hunt asked meanwhile
        told them (`build_help`: RESOLUTION_HELP); said in lab/agent.log with what it holds up (her idle build, with no
        map between hunts any hunt's start, or the Lie Detector's pass dialog's look, `dialog`), once a change, and
        paged (`_page_wrong`) once a size seen, again once the client was set right and goes wrong again (the episode
        over then: `_over`)."""
        sup = self.supervisor
        self.fix.restart_steady()
        self._close()
        self.why_not = words
        sup.build_help = RESOLUTION_HELP.format(words=words)
        if self.unfit == words:
            return
        self.unfit = words
        held = (dialog if dialog is not None else
                "her idle hunter isn't built at it" if getattr(sup, "map_id", None) else "no hunt starts at it")
        self.log(f"window: {words}: {held}, and no Alt+Enter of the agent's own sets it right")
        self._page_wrong(words)

    def _page_wrong(self, words: str) -> None:
        """The wrong resolution (`words`) paged (RESOLUTION: the PC's beeps and toast and the phone by default, not
        critical), once a size seen since the client was last set right, between hunts (`_wrong`) and in a hunt
        (`hunting`) alike: one seen in a hunt isn't paged again as her idle build fails at it after the hunt."""
        if words not in self._wrong_paged:
            self._wrong_paged.add(words)
            _pager(self.supervisor, RESOLUTION)(RESOLUTION_TITLE, RESOLUTION_PAGE.format(words=words), False)

    def hunting(self, words: str) -> None:
        """(Supervisor._hunt_wrong: a look of her hunt's with nothing to act on for the client's size, windowed at the
        wrong resolution, `words` its words; her hunt stands still there, its own Alt+Enter held) Said in lab/agent.log
        once a change, and paged once a size seen (`_page_wrong`), as between hunts: the review of f4c8b0b8 found
        nothing said or paged till the hunt ended. No episode of its own (the hunt's end, its hunter taken for her idle
        one, ends none, so a size paged in it isn't paged again after it)."""
        if words == self._hunt_said:
            return
        self._hunt_said = words
        self.log(f"window: {words}: her hunt stands still, and no Alt+Enter of the agent's own sets it right")
        self._page_wrong(words)

    def hunting_right(self) -> None:
        """(Supervisor._hunt_saw: a look of her hunt's passed after it stood still at the wrong resolution) The client
        set right: a wrong resolution after it said and paged again, and the client's last read let go of (`_read`'s,
        kept for a minimized game: its words not kept past their setting right, as `_over` has it)."""
        self._hunt_said, self._kept = None, None
        self._wrong_paged = set()

    def _wont_fix(self) -> str | None:
        """(`_read`, the client full screen, or windowed at another size not the wrong resolution) Why this fix won't
        set it right, in words: given up (SizeFix.gave_up: no try till the person sets it right), or [checks]
        window_size_fix off or lab/settings.toml not taken (FixGate._switch); None: it will, by its own gate once the
        game is in front."""
        if self.fix.gave_up is not None:
            return "it has given up"
        switch = getattr(self.gate, "_switch", None)
        try:
            return None if switch is None else switch()
        except Exception as e:  # (not known: as a switch that can't be read, off)
            return f"lab/settings.toml not read ({type(e).__name__}: {e})"

    def _gave_up(self) -> None:
        """Its fix given up (SizeFix.gave_up: no try comes until the client is set right, by the person, which ends the
        episode): its viewer closed and not made again (it had been made again whenever the gate let a try come, and
        kept every state perceive sent for as long as the person took: the review of U3), why no try may come its
        give-up's, and paged once (alert "guard", regular)."""
        self._close()
        self.why_not = self.fix.gave_up
        if not self._paged:
            self._paged = True
            _pager(self.supervisor, "guard")("The game's window is the wrong size",
                                             f"the client is {self.unfit}; {self.fix.gave_up}. Till then her idle "
                                             f"hunter isn't built: the guard can't see her, her pet isn't fed and no "
                                             f"hunt starts", False)

    def _help(self) -> str:
        """What a hunt asked for while the agent waits on her idle build that failed at this size is told the person
        may do (the Supervisor's `build_help`), and what the episode's first line says, by what will come: no Alt+Enter
        of the agent's own with its fix given up, or with [checks] window_size_fix off or lab/settings.toml unreadable
        (the gate's `_switch`), so the person sets the client back; else the agent's Alt+Enter once the game is in
        front and nobody plays her. It had promised the agent's Alt+Enter with the switch off too, and the hunt waited
        for one that never came (the review of U3); so had that line (the review of S1U-agent)."""
        if self.fix.gave_up is not None:
            return f"no Alt+Enter of the agent's own will come: {self.fix.gave_up}"
        if (off := self.gate._switch()) is not None:
            return f"no Alt+Enter of the agent's own will come ({off}): set its client back to 1366x768 yourself"
        return ("the agent sets it back with Alt+Enter twice once the game is in front and nobody plays her: bring the "
                "game to the front and leave it alone, or set its client back to 1366x768 yourself")

    def adopt(self, hunter) -> None:
        """A hunter the agent builds or takes: the episode over (her idle hunter built), its viewer let go of, her drop
        for the client's size answered (`_dropped`); a hunt's words of the wrong resolution said afresh in the next
        (`hunting`)."""
        self._hunt_said, self._dropped = None, False
        self._over(gone=True)

    def status(self) -> dict:
        """The window fix now, for `ctl status`: the client's size while it's unfit (None: no episode), why no try may
        come now, its tries since it went wrong and why it gave up (None: it hasn't)."""
        return {"unfit": self.unfit, "why_not": self.why_not, "tries": self.fix.tries, "gave_up": self.fix.gave_up}

    def _over(self, gone: bool) -> None:
        """No try now: its viewer closed, STEADY_S afresh; with `gone` (her idle hunter built, the client fit, the game
        window gone) the episode over too (the fix's tries and give-up, the whys said, the pages, the wrong resolutions
        paged among them, `build_help`), and the client's last read let go of (`_read`'s, kept for a minimized game:
        read afresh at the next, so a minimized game's size is not known till it's restored; the review of f4c8b0b8
        found the wrong resolution's words kept from before the person set it right, a quit then answered not parked
        in them with nothing restored, her park never made)."""
        self._close()
        self.fix.restart_steady()
        if gone:
            self._kept = None
        if gone and self.unfit is not None:
            self.fix.passed()
            self.unfit, self.why_not, self._said, self._paged = None, None, set(), False
            self._wrong_paged = set()
            self.supervisor.build_help = None

    def _close(self) -> None:
        """Its viewer closed and dropped, if one is open (a failure said)."""
        viewer, self.client = self.client, None
        if viewer is not None:
            try:
                viewer.close()
            except Exception as e:
                self.log(f"window: its perception client not closed ({type(e).__name__}: {e})")

    def _size_words(self) -> str:
        """The client's size, in words: "full screen (WxH)" or "WxH"."""
        try:
            hwnd = window.find_game(self.title)
            area = window.client_rect(hwnd)
        except RuntimeError:
            return "of a size her eyes aren't calibrated for"
        size = f"{area['width']}x{area['height']}"
        return f"full screen ({size})" if window.full_screen(hwnd, area) else size

    def _picture(self):
        """The client's picture at whatever size, through its viewer (BadLook with none, or none to give)."""
        if self.client is None:
            raise framecheck.BadLook(framecheck.Problem("perception", "no perception client"))
        return self.client.full_frame(time.monotonic(), any_size=True)

    def _spot(self):
        """The Lie Detector on its picture (the fix's look before each Alt+Enter)."""
        return window_size.lie_detector_sighting(self._picture())

    def _in_play(self) -> float:
        """How well the HUD's buttons match on its picture (the fix's look before a try: the game in play)."""
        return framecheck.hud_seen(self._picture())[0]


def install(supervisor, title: str, *, calibrated: Callable[[tuple[int, int]], bool] | None = None,
            log: Callable[[str], None] | None = None, care: PetCare | None = None,
            viewer: Callable[[], object] | None = None) -> tuple:
    """The care features made for `supervisor` and given to it (its `features`, after any it has, and its `by_hand` the
    guard's check unless it has one), for the game window titled `title`: the one Vitals (its state in memory, its
    pushes through the Supervisor's notifier as alert "vitals") with its VitalsTap, the GuardFeature, the PetFeature
    (the one PetCare: `care`, made if None) and the WindowFeature (its `viewer`: a perception client that sends no
    keys, made when asked; None: no window fix), the two Alt+Enter-twice tries of the agent's own between hunts by one
    FixGate. `calibrated`: gamelab.__main__._calibrated, for the client's fit (None: not looked at); `log`: their lines
    (None: the Supervisor's). (tap, guard, pet, fit)."""
    log = log or supervisor.log
    vitals = Vitals(_pager(supervisor, "vitals"), log=log)
    tap = VitalsTap(vitals)
    guard = GuardFeature(supervisor, title, vitals, log=log, calibrated=calibrated)
    gate = FixGate(supervisor, guard)
    pet = PetFeature(supervisor, title, care, log=log, calibrated=calibrated, gate=gate)
    fit = WindowFeature(supervisor, title, gate, calibrated=calibrated, viewer=viewer, log=log)
    supervisor.features = (*supervisor.features, tap, guard, pet, fit)
    if supervisor.by_hand is None:
        supervisor.by_hand = guard.by_hand
    return tap, guard, pet, fit
