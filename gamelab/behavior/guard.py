"""While no hunt runs she isn't left to die, and a hunt can be stopped so she parks first. 2026-11-05: a grind killed at
11:15:35 ("Stop now, i need to work") left her among 7-9 monsters; 133 touches, her pet's potions out at 11:26, dead at
11:27:48 and nothing said for 5 h 40 min. The user, on being offered a stop that parks and a guard that parks her
between hunts: "you should build both, but the platform picking should be dynamically chosen based on the current map".

The guard (`Guard`, `Pass`) runs in the agent (`python -m gamelab run`: gamelab.agent.care.GuardFeature, its one host
since the pet host, `pet --every`, went): a pass every GUARD_S on the Supervisor's controller thread while it's idle or
waits for the game, none while she hunts, parks or retreats, none halted. It's on the perception service client of the
hunter the Supervisor holds between hunts, so no process of its own, and nothing but the service's newest state (no
frame work, no keys of its own). What sets it off, from perception alone (never from where she seems to be): she's
touched TOUCHES times in TOUCH_WITHIN_S (her popup: perception.touches; not one `crowded` by another player on her), her
HP under the user's stop rule on LOW_PASSES passes (behavior.safety's: her profile's hits of the map's largest touch)
unless she's known parked (a park or a stop's retreat told she's there, none hunting or playing her since:
`Pass._parked`), or a note: a park wanted (the Supervisor's: a stop's with the game away, after a Lie Detector with no
hunt to resume, a park or retreat that didn't get her there, an agent that died hunting). Then, in order:
- dead (behavior.vitals: one critical push, none repeated): nothing, until she's alive;
- the Lie Detector alarm up: no moves, as ever;
- played by hand (Pass._hands): she's left alone with nothing said; under the stop rule one alert, still no moves;
- the game in front, the player up and the Lie Detector's pass dialog not up (the agent's `dialog`: nothing moves her
  with it up, the owner's answer 2 of 2026-11-24's second round): her park (`start_park`: the Supervisor's,
  in-process, on her hunter between hunts), one push saying so, and again at most every PARK_AGAIN_S and PARK_MOST
  times an episode; how it came out is pushed after it (GuardFeature.parked: where she ended up);
- else one push saying why not, and she parks at the game's return, or the dialog's close (it never brings the game
  forward, nor starts the player, nor clicks the dialog), however long that takes: an episode with a park still wanted
  doesn't end. The game just back she waits BACK_S twice over.
A push is critical but for a stop's note alone (the user asked for that one). An episode ends after EPISODE_S with nothing
setting it off; a hunt's start begins the guard afresh (GuardFeature.hunt_began). Its state is in memory.

Blind: with the game behind another window or minimized, or the service looking at another map (`service._hello`), or
none, there's no usable state: touches, her HP and her potions can't be seen. After BLIND_S of that, one regular push if
she isn't known parked; it re-arms when states are back. With no game window at all the agent makes no pass (a closed
game can't touch her), and a park wanted stays wanted.

The switch: lab/settings.toml's [guard] mode, as it is at each pass (`ctl guard off`, `alert`, `on`): off, nothing;
alert only, the push and no moves. Her potions and her death are told in any mode but off (behavior.vitals).

The agent hands a Pass its mode, its note, what's hunting and how her last park came out as callables (`mode`, `note`,
`busy`, `parked`), and the Vitals it reads without feeding them (`feed_vitals`); a Guard its note's end (`note_done`).
No lab file holds any of it (lab/guard_mode.txt, park_note.json, hunt.json, parked.json and guard.json went with the
pet host's guard in S1): with none given, a Pass goes by the module hooks MODE_OF and HUNTING (`read_mode`: on with
none set; `running_hunt`: nothing hunting with none set), has no note and knows of no park, and a Guard's note's end is
nobody's.

`python -m gamelab stop` is `ctl stop`'s alias (gamelab.agent.ctl), whatever runs: the agent's Supervisor stops her
hunt (its stop in memory, read at the hunt's next look or glance: Hunter._stop_now, behavior.safety.StopAsked, so no
plan after it but her moves), cuts the plan playing (not with the Lie Detector's alarm up) and says what came of it
once she's gone to the chosen place (behavior.retreat.park_place), with no page; with no hunt running she parks, and
with the game away a park is wanted, which the guard makes once it's back unless it's off or on alert only (its reply
says which: agent.supervisor, `ctl stop` in every state). With no agent running it sends nothing: a dev command's
hunt isn't asked to stop (Ctrl+C in its console ends it). A hunt of the agent's that ends on its own time parks too
(`ctl hunt`, and `tour --loop`, which asks it and ends it with its own end: that end, Ctrl+C in its console say, makes
no park of the agent's own but leaves one wanted, this guard's, which it makes only once nobody plays her, unless it's
off or on alert only).

Input: Windows' last input (window.last_input_age) moves with the player's injected keys too (measured live: at 0.09 s
at the median, 500 updates a minute, in a hunt on 2026-11-05), so what counts is input later than the player's last key
(its log's last line, `player_last_key`), looked at each pass and remembered for HAND_S (the pet's food tap moves it too,
and would hide a key pressed before it), with the game in front, and more than BACK_S after the game came back (the click
or Alt+Tab that brought it isn't playing her). A look Windows won't answer (GetLastInputInfo failing) tells nothing of
her input: no park at that pass (`held`), and whether someone plays her isn't known (Pass.hands: None). Chrome Remote
Desktop's host injects its keys the same way from the console session (remoting_desktop.exe there, session 1, as the
game and the player; read off the process list, not tried: the README's live check does)."""

import os
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .. import paths, telemetry, window
from ..control import client
from .vitals import Vitals

GUARD_S = 0.5        # s between passes (two under the stop rule within 0.5-1.0 s, where 1.0 s made it 1-2 s)
STATE_AGE_S = 3.0    # a state older than this says nothing
LOW_PASSES = 2       # passes in a row under the stop rule (a bar misread for a frame isn't a stop rule)
TOUCHES = 2          # touches within TOUCH_WITHIN_S: she's being touched (one on her touches every 1.5 s or so; a lone popup
TOUCH_WITHIN_S = 30.0  # is mostly another player's: 4 MISSes in 5.6 h on platform 27, where nothing walks)
HAND_S = 60.0        # s since real input that has her played by hand
BACK_S = 5.0         # s after the game comes back in which input is what brought it (a park's held twice this, for whoever
                     # has come back to play to show it)
BLIND_S = 300.0      # s with no usable state before it's said
KEY_SLACK_S = 1.5    # s past the player's log's last line (its stamps are whole s, written as a plan ends) that's not its keys
LOG_TAIL = 2048      # bytes of the player's log read for it: only once something's set the guard off
LIE_TAIL = 16384     # ... and for the agent's own Lie Detector clicks (`player_lie_clicks`: a quit's quiet rule)
DAY_RACE_S = 2.0     # (`_dated`) a line stamped up to this much past the one after it is of the same day (the player's
                     # threads stamp their lines as they write them), more is of the day before
WRITE_SLACK_S = 0.5  # (`player_lie_clicks`) s the log's last write may be off its last line's stamp's second and be
                     # that line's (its stamp taken as its write begins); further, the file was touched since: not known
PARK_AGAIN_S = 120.0 # s between parks an episode, and ...
PARK_MOST = 3        # ... parks at most: a park that fails doesn't loop
EPISODE_S = 300.0    # s with nothing setting it off that end an episode: what comes next is told afresh
OFF, ALERT, ON = "off", "alert", "on"
RAN = re.compile(rb"^(\d\d):(\d\d):(\d\d) (?:ran|spliced) ", re.M)
STAMPED = re.compile(rb"^(\d\d):(\d\d):(\d\d) ([^\r\n]*)", re.M)  # a line of the player's log, its stamp and the rest
# A Lie Detector click of the agent's own the key player played (control.player's 'ran <id>: ok' line, after its stamp;
# its id control.client's, which names the plan: `lie_ok` the pass's OK, `lie_answer` a Violetta answer's click,
# `lie_cursor` a move on the board, the last two alarm.LIE_CURSOR's; one refused says its error, not ok)
LIE_CLICK = re.compile(rb"ran [0-9A-Za-z-]*_(?:lie_ok|lie_answer|lie_cursor)_[0-9A-Za-z-]*: ok$")
# The module's hooks (None: none set): what hunts now (running_hunt's answer; none set, nothing), and the guard's mode
# now (read_mode's; none set, on). A Pass goes by them when it's given no callable of its own; the agent gives its own
# (agent.care.GuardFeature: the Supervisor's state, lab/settings.toml's [guard] mode)
HUNTING: Callable[[], dict | None] | None = None
MODE_OF: Callable[[], str] | None = None


def read_mode() -> str:
    """The switch as it is now, MODE_OF's: on unless it says off or alert (on with none set, or one that can't say)."""
    if MODE_OF is None:
        return ON
    try:
        mode = str(MODE_OF()).strip().lower()
    except Exception:
        return ON
    return mode if mode in (OFF, ALERT) else ON


def player_last_key(now: float, log: Path | None = None) -> float | None:
    """When the player last played a plan (wall clock), by its log's last 'ran' or 'spliced' line (time-only stamps: the
    newest such time not past `now`); None if its tail has none."""
    return _last_line(RAN, LOG_TAIL, now, log)


def player_lie_clicks(now: float, log: Path | None = None) -> list[tuple[float, float | None]]:
    """When the key player played each of the agent's own Lie Detector clicks its log's tail (LIE_TAIL) has (LIE_CLICK:
    the Violetta watcher's pass's OK, an answer's click or a move on the board, played: its 'ran ...: ok' line, written
    as the plan ended), oldest first: each line's whole-second stamp dated (`_dated`: wall clock, a line of a day
    before dated so, the review of S1Z-ld-dialog having found a day-old click's line read as today's), and when the
    line was written, to the fraction, where it's the log's last (its file's last write: the click a moment before it,
    `_dated`'s `written`; None for one with a line after it, and where the file's time is past `now`, the caller's
    clock: a test's); [] with none, or the log not read. A `ctl stop --quit`'s quiet rule takes every input it sees of a
    click's plan (its pointer's trail, its press and release: within agent.supervisor.CLICK_S before its release, the
    newest input seen no later than its line was written) for that click, not someone's, where they fit that click's own
    events (agent.supervisor's `_Quiet._fits`; else every input of it someone's), and one past that write, or with the
    write not known, for someone's (agent.supervisor: `_Quiet`; the review of S1Z-ld-dialog's fixes found a touch of
    the person's in the click's own second, the click hidden by it, taken for it by its stamp alone; the review of its
    last version a click taken as one input, its trail's first move someone's; and the review of 126edf74 a touch in
    the click's span, between its trail and its press, taken for it)."""
    lines, written = _dated(LIE_TAIL, now, log)
    last = len(lines) - 1

    def wrote(i: int, at: float) -> float | None:  # (the log's last write, its last line's: in its stamp's second)
        if i != last or written is None or not at - WRITE_SLACK_S <= written < at + 1.0 + WRITE_SLACK_S:
            return None
        return written
    return [(at, wrote(i, at)) for i, (at, rest) in enumerate(lines) if LIE_CLICK.match(rest)]


def _dated(tail: int, now: float, log: Path | None = None) -> tuple[list[tuple[float, bytes]], float | None]:
    """Each stamped line of the player's log's last `tail` bytes (STAMPED: its time-only stamp, then the rest), in the
    log's order, dated: the last at the newest such time not past the log's last write (its file's modification time;
    `now`, the caller's clock, where that's sooner: a test's), each before it the newest such time not past the one
    after it (DAY_RACE_S: lines a thread stamped a second before another's that went first are of the same day), so a
    line of a day before, followed by today's or written as the log last was, is dated so; [] with none, or the log
    not read. (A line's wall time, the rest of it), and when the log was last written, its last line then (its file's
    modification time; None with no line, the log not read, or that time past `now` by more than DAY_RACE_S: another
    clock's)."""
    try:
        with open(log or paths.PLAYER_LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail))
            found = STAMPED.findall(f.read())
            written = os.fstat(f.fileno()).st_mtime
    except OSError:
        return [], None
    out, after = [], min(now, written)
    slack = 1.0  # (the last line: its stamp is its write's, the file's time a fraction past it)
    for h, m, s, rest in reversed(found):
        at = datetime.fromtimestamp(after).replace(hour=int(h), minute=int(m), second=int(s), microsecond=0)
        if at.timestamp() > after + slack:
            at -= timedelta(days=1)
        after, slack = at.timestamp(), DAY_RACE_S
        out.append((after, rest))
    out.reverse()
    return out, written if out and written <= now + DAY_RACE_S else None


def _last_line(pattern: re.Pattern, tail: int, now: float, log: Path | None = None) -> float | None:
    """The wall time of the last line of the player's log (its last `tail` bytes) `pattern` finds, by its time-only
    stamp (its hours, minutes and seconds, the first three groups): the newest such time not past `now`; None with
    none, or the log not read."""
    try:
        with open(log or paths.PLAYER_LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail))
            found = pattern.findall(f.read())
    except OSError:
        return None
    if not found:
        return None
    h, m, s = (int(v) for v in found[-1])
    at = datetime.fromtimestamp(now).replace(hour=h, minute=m, second=s, microsecond=0)
    return (at if at.timestamp() <= now + 1 else at - timedelta(days=1)).timestamp()


@dataclass
class Seen:
    """What one pass has to go by."""
    touched: bool = False
    low: bool = False    # her HP under the stop rule
    note: str = ""       # a note: she was to park, why
    urgent: bool = False  # ... nobody having asked for it (a hunt that died)
    dead: bool = False
    alarm: bool = False
    front: bool = True   # the game in front
    held: bool = False   # ... only just back, or her input not told by Windows at this pass (Pass._hands): no park now
    player: bool = True  # the player up
    dialog: bool = False  # the Lie Detector's pass dialog up (the agent's: her moves held while it is), no park yet ...
    dialog_why: str = ""  # ... or why it holds her park in words where it isn't seen up (not known gone, the agent's)
    by_hand: bool = False
    hp: str = ""         # her HP in words


class Guard:
    """The guard's decisions (`act`). `push(title, text, critical)` for the phone, `start_park()` her park (the agent's:
    the Supervisor's, in-process). `note_done()`: the note is over (dead, played by hand, or its parks spent: the
    agent's drops its park wanted); None: nobody's told. Its state (`state`: the episode, its parks and cool-down, the
    alerts told) is in memory, a Guard's own (the agent's afresh at every hunt's start: GuardFeature.hunt_began)."""

    def __init__(self, push: Callable[[str, str, bool], None], start_park: Callable[[], None],
                 log: Callable[[str], None] = print, clock=None, note_done: Callable[[], None] | None = None):
        self.push, self.start_park, self.log, self.clock = push, start_park, log, clock or time.time
        self.note_done = note_done if note_done is not None else _nobody
        self.state = {}

    def _over(self) -> None:
        if self.state.get("episode") is not None:
            self.state = {"park_at": self.state.get("park_at", 0.0)}

    def say(self, title: str, text: str, critical: bool) -> None:
        """A push, logged."""
        self.log(f"guard: {title}: {text}")
        telemetry.emit("event", kind="guard", text=f"{title}: {text}")
        self.push(title, text, critical)

    def _alert(self, key: str, title: str, text: str, critical: bool = True) -> bool:
        """A push, once an episode by `key`; whether it went."""
        if key in self.state.get("told", ()):
            return False
        self.state.setdefault("told", []).append(key)
        self.say(title, text, critical)
        return True

    def act(self, seen: Seen, mode: str = ON) -> str | None:
        """One pass's decision (see the top): 'park' if it started one, 'alert' on alert only's push, else None."""
        now, st = self.clock(), self.state
        if mode == OFF:
            return None
        if seen.dead:
            self.note_done()
        if seen.dead or (st.get("episode") is not None and not st.get("pending") and now - st["last"] >= EPISODE_S):
            self._over()
            st = self.state
            if seen.dead:
                return None
        if seen.touched or seen.low or seen.note:
            if st.get("episode") is None:
                st.update(episode=now, told=[], parks=0)
            st.update(pending=True, last=now)
        elif st.get("episode") is None:
            return None
        if not st.get("pending") or seen.alarm:
            return None
        why = "her HP is under the stop rule" if seen.low else seen.note or "she's being touched"
        why = f"{why}{f' ({seen.hp})' if seen.hp else ''}, no hunt running"
        critical = seen.touched or seen.low or seen.urgent or not seen.note  # (a stop's note alone: the user asked)
        if seen.by_hand:
            if seen.low:
                self._alert("low", "HP low", f"{why}; you're playing her: no moves")
            st["pending"] = False  # (left alone: the next touch, once nobody's playing, sets it off again)
            self.note_done()  # (she's theirs now)
            return None
        if mode == ALERT:
            st["pending"] = False
            return "alert" if self._alert("alert", "She needs you", f"{why}; the guard is on alert only: no moves") else None
        if not seen.front or not seen.player or seen.dialog:
            whose = ("the game isn't in front" if not seen.front else "the player isn't running" if not seen.player
                     else seen.dialog_why or "the Lie Detector's pass dialog is up (nothing moves her with it up)")
            self._alert("wait", "She can't park yet", f"{why}; {whose}: she parks once it's put right", critical)
            return None
        if seen.held or now - st.get("park_at", 0.0) < PARK_AGAIN_S:
            return None
        if st.get("parks", 0) >= PARK_MOST:
            self._alert("failed", "She can't park", f"{why}; {PARK_MOST} parks haven't ended it: she's yours to see to")
            st["pending"] = False
            self.note_done()
            return None
        st.update(park_at=now, parks=st.get("parks", 0) + 1, pending=False)
        self._alert("parking", "Parking her", f"{why}; she's going to a safe place", critical)
        self.start_park()
        return "park"


class Pass:
    """A pass of the guard (`tick`: the agent's GuardFeature makes one every GUARD_S): `latest()` the perception
    service's newest state to act on (None: none), `low(st)` whether it's under the stop rule, `title` the game's
    window, `vitals` her potions' and death's (fed each pass's state: `feed_vitals`; False, the agent's, whose Vitals
    every state feeds: read alone). What it goes by besides, each a callable (the agent's GuardFeature gives each):
    `mode()` the switch (None: read_mode, the MODE_OF hook's), `note()` the note, {} for none (None: no note),
    `busy()` what hunts now (None: running_hunt, the HUNTING hook's), `parked(since)` how her last park or stop's
    retreat came out since `since`, (there, in words) or None (None: none known), and `dialog()` whether the Lie
    Detector's pass dialog is up now (the agent's: her moves held while it's seen up, agent.supervisor; None: never),
    or, in words, why it holds her park where it isn't seen up (the agent's: the agent before having ended with it not
    seen gone, till a look has it not up), which holds her park as the game not in front does."""

    def __init__(self, guard: Guard, latest: Callable, low: Callable, title: str, vitals: Vitals, *,
                 mode: Callable[[], str] | None = None, note: Callable[[], dict] | None = None,
                 busy: Callable[[], dict | None] | None = None,
                 parked: Callable[[float], tuple[bool, str] | None] | None = None, feed_vitals: bool = True,
                 dialog: Callable[[], bool] | None = None):
        self.guard, self.latest, self.low, self.title, self.vitals = guard, latest, low, title, vitals
        self.mode = mode if mode is not None else (lambda: read_mode())
        self.note = note if note is not None else _no_note
        self.busy = busy if busy is not None else (lambda: running_hunt())
        self.parked = parked if parked is not None else _none_known
        self.dialog = dialog
        self.feed_vitals = feed_vitals
        self.told: float | None = None  # the newest touch as of the last pass: none set it off from before the guard
        self.touches: deque[float] = deque(maxlen=TOUCHES)
        self.lows = 0
        self.front: bool | None = None  # the game in front at the last pass ...
        self.front_at = 0.0             # ... since when, if it's come back since the pass began
        self.input_at = 0.0             # Windows' last input as last seen ...
        self.played_at = 0.0            # ... and the last that was someone playing her
        self.unknown = False            # Windows wouldn't tell her input at the last look (`_hands`)
        self.blind_at: float | None = None  # no usable state since then
        self.blind_told = False

    def _hands(self, now: float) -> None:
        """Each pass, whatever else is going on: when the game came back, and the last input that was someone playing her
        (see the top); `unknown` when Windows wouldn't tell (the window in front, or the last input:
        window.last_input_age None, GetLastInputInfo failing), nothing of her input seen at this look."""
        try:
            front = window.foreground_title() == self.title
        except OSError:
            self.unknown = True
            return
        if front and self.front is False:
            self.front_at = now
        self.front = front
        age = window.last_input_age()
        self.unknown = age is None
        if age is None or now - age <= self.input_at + 0.05:  # (GetTickCount's 16 ms steps: no new input)
            return
        self.input_at = now - age
        if front and self.input_at >= self.front_at + BACK_S:
            key = player_last_key(now)
            if key is None or self.input_at > key + KEY_SLACK_S:
                self.played_at = self.input_at

    def hands(self, now: float) -> bool | None:
        """Whether someone plays her now (see the top): `_hands` looked at, and input of theirs within HAND_S with the
        game in front, as a pass has it (the agent's, before a retreat of its own from the Lie Detector); None, not
        known, when there's none known and Windows wouldn't tell her input at this look (`unknown`: fail closed, it
        can't say nobody does)."""
        self._hands(now)
        if bool(self.front) and now - self.played_at <= HAND_S:
            return True
        return None if self.unknown else False

    def _parked(self) -> bool:
        """A park or a stop's retreat told she's there (`parked`: the agent's last outcome, none since a hunt's start:
        GuardFeature.hunt_began), and nobody's played her since."""
        done = self.parked(self.played_at)
        return done is not None and done[0]

    def _blind(self, now: float) -> None:
        """No usable state (see the top)."""
        self.blind_at = now if self.blind_at is None else self.blind_at
        if self.blind_told or now - self.blind_at < BLIND_S or client.alarm_up() or self.busy() is not None \
                or self._parked():
            return
        self.blind_told = True
        away = "the game isn't in front" if not self.front else "no usable state from the perception service"
        self.guard.say("The guard can't see her", f"{away} for {BLIND_S / 60:g} minutes: nothing tells if she's touched, "
                                                  "and she isn't known to be on a safe place", False)

    def tick(self) -> str | None:
        mode = self.mode()
        if mode == OFF:
            return None
        now = self.guard.clock()
        self._hands(now)
        note = self.note() or {}
        seen, st = Seen(note=note.get("why", ""), urgent=bool(note.get("urgent"))), self.latest()
        if st is None:
            self._blind(now)
        else:
            self.blind_at, self.blind_told = None, False
            if self.feed_vitals:
                self.vitals.see(st.hp, st.mp, st.hp_of)
            touch = st.touch
            if touch is not None and not touch.get("crowded"):
                if self.told is not None and touch["told"] > self.told:
                    self.touches.append(touch["told"])
                    seen.touched = len(self.touches) == TOUCHES and self.touches[-1] - self.touches[0] <= TOUCH_WITHIN_S
                self.told = touch["told"]
            elif self.told is None:
                self.told = 0.0
            self.lows = self.lows + 1 if self.low(st) else 0
            seen.low = self.lows >= LOW_PASSES and not self._parked()
            seen.hp = f"HP {st.hp_of[0]} of {st.hp_of[1]}" if st.hp_of is not None else f"HP {st.hp:.0%}"
        seen.dead = self.vitals.zero  # (from the pass that reads HP 0: told once it's lasted)
        if seen.touched or seen.low or seen.note or self.guard.state.get("pending"):
            if self.busy() is not None:  # (a hunt, a park or a retreat going on: the agent's)
                return None
            seen.alarm, seen.player = client.alarm_up(), client.player_up()
            dialog = None if self.dialog is None else self.dialog()
            seen.dialog, seen.dialog_why = bool(dialog), dialog if isinstance(dialog, str) else ""
            # (her input not told: whether someone plays her isn't known, so no park this pass, the episode kept)
            seen.front = self.front
            seen.held = bool(self.front and now < self.front_at + 2 * BACK_S) or self.unknown
            seen.by_hand = self.front and now - self.played_at <= HAND_S
        return self.guard.act(seen, mode)


def running_hunt() -> dict | None:
    """What hunts now, if anything does: HUNTING's answer when the hook is set; none set, nothing (no lab file says it
    since S1: the agent hands its Pass its own `busy`, by the Supervisor's state)."""
    return HUNTING() if HUNTING is not None else None


def _no_note() -> dict:
    """A Pass's note with no `note` given: none."""
    return {}


def _none_known(since: float) -> None:
    """A Pass's `parked` with none given: no park known to have got her there."""
    return None


def _nobody() -> None:
    """A Guard's note over with no `note_done` given: nobody to tell."""
