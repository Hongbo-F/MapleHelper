"""Admin-side key player and frame recorder for in-game tests.

MapleStory runs as administrator, and Windows blocks key presses from normal programs into admin
windows. So this one process runs elevated (one UAC prompt per test session) and everything else
runs normally and talks to it through files. To keep that safe it only ever:

- reads plans from gamelab/lab/inbox (plain JSON data, never code),
- presses keys (any key config.toml can name: ALL_KEYS) and the mouse buttons, only while the game is in
  front,
- moves the mouse pointer and clicks only inside the game window,
- resizes the game window to one of window.CLIENT_SIZES when a plan asks (`window_client`; a normal program can't),
- watches the game for the Lie Detector (the game's anti-bot check) the whole time it runs; if it
  appears, input stops at once (all that goes out after is letting go of the keys and buttons a plan
  held), the player pages whoever is at the PC, records the Lie Detector's whole cycle
  (control.lie_recorder) while refusing every plan but three kinds (alarm_refusal: her retreat's moves, arrows, jump,
  up and down, no mouse; the Lie Detector cursor moved inside the mini-game's board, or Violetta's detected answer
  clicked on one of its four buttons alone, no focus, key or recording (lie_cursor_refusal); and the pass's dialog's OK
  clicked, on its button alone (lie_ok_refusal)), and those only for her retreat's window (decision 1, the user's of
  2026-11-16: from the sighting until the countdown of the form seen first is a second from running out, 9 s from the
  mini-game's notice, 14 from the countdown's box, 27 from the quiz's warning, none from a test seen first:
  alarm.retreat_window_s; the window closed at once once a test is on screen: Alarm.closed): then every input stops,
  mid-plan too, the cursor's and OK's included (owner question 34), and no pet food goes; all held to it with the alarm
  file up too, raised by another program (its `retreat_s`); her keys for her moves config.toml's, or where the running
  commands follow them to, paths.ALARM_KEYS: alarm.AlarmKeys), and
  stops once a person has run `python -m gamelab clear-alarm` and the Lie Detector has been off the screen for a
  minute; it won't start again until the alarm is cleared (it never moves her by itself: her retreat is the running
  hunt's, behavior.retreat, which knows the map and where she is; with no hunt running, nothing moves her),
- records the game's client area while a plan runs,
- takes a plan that takes over from the running one (a splice: `{id}.splice` beside it, control.client.splice), checked
  as any plan and held to the alarm as any, at the moment it asks, the keys held then that it holds kept down,
- writes results to gamelab/lab/outbox, each played plan's with its times (from 2026-11-17, `clock`: when the plan was
  taken, its clock started and its first key sent, on time.perf_counter, the client's `plan` record's: control.client),
- writes its own telemetry (from 2026-11-17: gamelab/lab/telemetry/<time>-player.jsonl, its garbage collections and its
  process's CPU and memory once a minute, `_telemetry`) and, as every run's recorder does when its file is made (or goes
  on in a new part), deletes the oldest files there, any process's, until the rest take at most telemetry.KEEP_BYTES
  (telemetry.prune).

One runs at a time on the PC (a named mutex, MUTEX, as the perception service's): a second refuses to start, before it
touches the inbox, the log or the running one's plans (it would have taken the first one's plans, its claimed one's
marker among them, for left over). Its code and key list are loaded once at startup. It exits when gamelab/lab/STOP appears, after 24 idle
hours (not while it records a Lie Detector) or after a Lie Detector, as above: plans are taken again
only by a player started again, which takes the user's UAC click (or the agent's start of it). Start it with
`python -m gamelab player --elevate`; stop it with `python -m gamelab stop-player`. The agent (`python -m gamelab run`,
the plan's S1) starts it as its child, elevated as the agent is (no prompt), and again after it ends, by the agent's
policy (gamelab.agent.children); it hands it its own process's handle (AGENT_ENV), on which the player's leash waits
(`_leash`): the agent gone however it went (a crash, Task Manager), the playing plan is cut at its next key, what it
held let go of in its `finally`, and the player stops as at STOP. A STOP left behind is deleted as the player starts,
but by the agent's player: the agent deleted it before it started it, so one there was asked since (someone's
`stop-player` as it started), and it stops at once, as asked.

Of gamelab, this module itself imports only paths, window and control.alarm (its constants: what goes with the alarm
up), telemetry and gcstats (its telemetry file: gcstats imports the standard library alone, telemetry the standard
library and paths), and control.lie_recorder, perception.lie_detector and perception.framecheck (its capture anchors;
it imports paths, screen and window) when a Watchdog is created. Plans come from control.client.
"""

import ctypes
import json
import os
import sys
import threading
import time
import traceback
from dataclasses import fields

import cv2
import mss
import numpy as np

from maplehelper import config, win32
from maplehelper.combos import COMBOS
from maplehelper.config import GameKeys
from maplehelper.keys import KEY_CODES, Key
from maplehelper.keys import parse as parse_key

from .. import gcstats, telemetry, window
from ..paths import ALARM, ALARM_KEYS, CONFIG, INBOX, LAB, LIE_RECORDINGS, OUTBOX, PLAYER_INFO, PLAYER_LOG, STOP
from .alarm import (ALARM_UNSAFE, LIE_ANSWER_BOXES, LIE_CLICK_DOWN_MS, LIE_CLICK_HOLD_MS, LIE_CURSOR, LIE_CURSOR_BOX,
                    LIE_DETECTOR_ERROR, LIE_OK, LIE_OK_BOX, PLAN_KINDS,
                    RETREAT, SEEN_LATE_S, AlarmKeys, retreat_over, retreat_window_s)

# It used to stop after 3 idle hours; on 2026-10-23 the user asked that it not be exited proactively (starting it
# again needs their UAC click), and it had stopped by itself overnight: a day, so it outlasts a night without plans.
IDLE_LIMIT_S = 24 * 60 * 60
MAX_EVENTS = 400
MAX_PLAN_MS = 20_000
MAX_FRAMES = 900
TAP_MAX_MS = 200   # with the alarm up, a plan let through starts within this of its start (its lead: 0 from Actions,
                   # the client's default 100): it can't hold the player waiting for its first key
RETREAT_OVER = "the retreat's time after the Lie Detector is over: stopped pressing"
# A plan let through with the alarm up that the test's showing halts (Alarm.closed), or one of the Lie Detector cursor's
# or OK's at her window's end: its result's error, not only a problem, so the client raises LieDetectorAlarm on it at
# once (client.wait) and her retreat ends there (behavior.retreat._away). Her retreat cut at her window's end keeps
# RETREAT_OVER, a problem alone.
RETREAT_CLOSED = (f"{LIE_DETECTOR_ERROR}: the Lie Detector's test is on screen or its countdown has run out: stopped "
                  "pressing")
# The Lie Detector cursor's and OK's plans refused once her window is over, the test on screen, or when the sighting's
# time isn't known (decision 1, the user's of 2026-11-16: "at count down exhaustion, stop every input"; owner question
# 34): alarm_refusal's gate, ahead of their kinds' own checks.
INPUT_CLOSED = f"{LIE_DETECTOR_ERROR}: the countdown has run out or the test is on screen: no input of any kind"
# The agent's process handle in the environment of the player it starts (gamelab.agent: inherited, SYNCHRONIZE alone),
# which the player's leash waits on (`_leash`)
AGENT_ENV = "GAMELAB_AGENT_HANDLE"
# An answered Lie Detector (off the screen for lie_recorder.END_S, the Truth Booth never seen in its cycle) clears its
# own alarm and the player takes plans again, with no start again (the user, 2026-10-29 ~20:00: "Stop requesting uac
# after a lie detector. Just detect that I manually solved it and carry on"). A cycle that saw the Truth Booth stays
# locked as before, for `clear-alarm` and a start again (she may be on another map); so does one whose alarm file
# couldn't be written. Seen again after, it's a new cycle: input stops at once (Watchdog.tick; Alarm.set halts a plan
# let through under the cycle before too).
AUTO_RESUME = True
# Past this, the player's log becomes player.log.1 (the one before goes) when the player starts. It writes
# about 40 bytes a plan, some 150 KB an hour of hunting, and was never cut: 5 MB is about 30 hours.
LOG_MAX_BYTES = 5 * 1024 * 1024
# A claimed plan's file, refused by Windows (PermissionError: another program has it open, a scanner looking at the file
# just renamed), is read again for up to this long: on 2026-10-29 17:04:41 a walk's plan failed so ("Permission denied:
# ...inbox\170440_walk_a709.running"), its answer an error, and the grind ended there.
READ_RETRY_S = 0.5

# Every key config.toml can name, and both mouse buttons: since 2026-10-23 the player may press any of
# them (the key bindings window, \, needs clicks to save a change). The Lie Detector still stops all of it.
ALL_KEYS = tuple(KEY_CODES)
MOUSE_BUTTONS = ("lbutton", "rbutton")


def allowed_keys(keys: GameKeys | None = None, extra=ALL_KEYS) -> dict[str, Key]:
    """Her bound in-game actions and every other key (`extra`), by name."""
    bound = ([getattr(keys, f.name) for f in fields(GameKeys)] if keys else []) + [parse_key(n) for n in extra]
    return {k.name: k for k in bound if k}


def validate(plan: dict, allowed: dict[str, Key]) -> None:
    """Raise ValueError unless the plan is well-formed and only uses allowed keys.

    Events are [ms, key, 'down'|'up'] (a key, or a mouse button: 'lbutton', 'rbutton', where the pointer
    is) or [ms, 'mouse', x, y] (move the pointer to client pixel x, y).
    """
    events = plan.get("events", [])
    if not isinstance(events, list) or len(events) > MAX_EVENTS:
        raise ValueError(f"events must be a list of at most {MAX_EVENTS}")
    last = 0
    for event in events:
        if isinstance(event, list) and len(event) == 4 and event[1] == "mouse":
            t, _, x, y = event
            if not (isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0):
                raise ValueError(f"bad mouse position in {event!r}")
        elif isinstance(event, list) and len(event) == 3:
            t, name, kind = event
            if name not in allowed and name not in MOUSE_BUTTONS:
                raise ValueError(f"key {name!r} is not allowed; allowed: {sorted(allowed)}")
            if kind not in ("down", "up"):
                raise ValueError(f"bad event kind {kind!r}")
        else:
            raise ValueError(f"bad event {event!r}; expected [ms, key, 'down'|'up'] or [ms, 'mouse', x, y]")
        if not (isinstance(t, (int, float)) and last <= t <= MAX_PLAN_MS):
            raise ValueError(f"event times must be sorted and within 0-{MAX_PLAN_MS} ms")
        last = t
    end = plan.get("end_ms")
    if end is not None and not (isinstance(end, (int, float)) and last <= end <= MAX_PLAN_MS):
        raise ValueError(f"end_ms must be after the last event and within {MAX_PLAN_MS} ms")
    size = plan.get("window_client")
    if size is not None and (not isinstance(size, list) or tuple(size) not in window.CLIENT_SIZES):
        raise ValueError(f"window_client must be one of {window.CLIENT_SIZES}")
    cap = plan.get("capture", {})
    fps, duration = cap.get("fps", 0), cap.get("duration_ms", 0)
    if not (0 <= fps <= 60 and 0 <= duration <= MAX_PLAN_MS):
        raise ValueError(f"capture needs fps 0-60 and duration 0-{MAX_PLAN_MS} ms")
    if fps * (duration + cap.get("lead_ms", 100)) / 1000 > MAX_FRAMES:
        raise ValueError(f"capture would exceed {MAX_FRAMES} frames")
    if cap.get("scale", 1) not in (1, 2, 3, 4):
        raise ValueError("scale must be 1-4")
    crop = cap.get("crop")
    if crop is not None and not (len(crop) == 4 and all(isinstance(v, int) and v >= 0 for v in crop)):
        raise ValueError("crop must be [x, y, width, height] in client pixels")


def _lie_click_refusal(plan: dict, boxes, what: str, button: str) -> str | None:
    """Why a Lie Detector click plan isn't its one allowed click: a move into one of `boxes` at 0 ms, the left button
    down within LIE_CLICK_DOWN_MS and up LIE_CLICK_HOLD_MS after, and nothing else; no focus, lead, final wait, resize
    or recording. Clicking kinds are held to this whether or not the alarm is up."""
    events = plan.get("events", [])
    cap = plan.get("capture", {})
    if plan.get("window_client") is not None or cap.get("fps", 0):
        return f"no window resize or recording in {what}"
    if plan.get("focus") or cap.get("lead_ms", 100) != 0 or plan.get("end_ms") not in (None, 0):
        return f"{what} goes at once, without focus or a wait at the plan's end"
    if (len(events) != 3 or len(events[0]) != 4 or events[0][:2] != [0, "mouse"]
            or [e[1:] for e in events[1:]] != [["lbutton", "down"], ["lbutton", "up"]]):
        return f"{what} is a move at 0 ms, then the left button down and up, and nothing else"
    _, _, x, y = events[0]
    if not (isinstance(x, int) and isinstance(y, int)
            and any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in boxes)):
        return f"{what} stays on its button"
    down, up = events[1][0], events[2][0]
    if not (LIE_CLICK_DOWN_MS[0] <= down <= LIE_CLICK_DOWN_MS[1]
            and LIE_CLICK_HOLD_MS[0] <= up - down <= LIE_CLICK_HOLD_MS[1]):
        return (f"{button} is pressed {LIE_CLICK_DOWN_MS[0]}-{LIE_CLICK_DOWN_MS[1]} ms in and let go "
                f"{LIE_CLICK_HOLD_MS[0]}-{LIE_CLICK_HOLD_MS[1]} ms later")
    return None


def lie_ok_refusal(plan: dict) -> str | None:
    """Why a `lie_ok` plan isn't the pass dialog's one OK click (None: it is)."""
    return _lie_click_refusal(plan, (LIE_OK_BOX,), "the pass's OK click", "the pass's OK button")


def lie_answer_refusal(plan: dict) -> str | None:
    """Why a `lie_cursor` click isn't one click on a Violetta answer button (None: it is)."""
    return _lie_click_refusal(plan, LIE_ANSWER_BOXES, "the Violetta answer click", "a Violetta answer button")


def lie_cursor_refusal(plan: dict) -> str | None:
    """Why a `lie_cursor` plan is neither its move-only board form nor its Violetta answer-click form (None: it is).
    Any mouse-button event selects the click form; its coordinates may not fall back to the board-wide move allowance."""
    events = plan.get("events", [])
    if any(len(e) == 3 and e[1] in MOUSE_BUTTONS for e in events):
        return lie_answer_refusal(plan)
    cap = plan.get("capture", {})
    if plan.get("window_client") is not None or cap.get("fps", 0):
        return "no window resize or recording in the mini-game's cursor move"
    if plan.get("focus") or cap.get("lead_ms", 100) != 0 or plan.get("end_ms") not in (None, 0):
        return "the mini-game's cursor moves at once, without focus or a wait at the plan's end"
    if len(events) != 1 or len(events[0]) != 4 or events[0][:2] != [0, "mouse"]:
        return "the mini-game's cursor plan is one mouse move at 0 ms and nothing else"
    _, _, x, y = events[0]
    x0, y0, x1, y1 = LIE_CURSOR_BOX
    if not (isinstance(x, int) and isinstance(y, int) and x0 <= x < x1 and y0 <= y < y1):
        return f"the mini-game's cursor stays inside its board ({x0} <= x < {x1}, {y0} <= y < {y1})"
    return None


def alarm_refusal(plan: dict, keys: GameKeys | None, left: float | None, *_old, over: str | None = None,
                  closed: bool = False) -> str | None:
    """Why the player won't run `plan` with the Lie Detector alarm up (None: it will), `left` s of her retreat's window
    left (None: when the Lie Detector was seen isn't known; `over`: why there are none, once it's 0 or less:
    Alarm.retreat_left, alarm.retreat_over). `closed`: no input of any kind goes any more, the window over, a test on
    screen, or when it was seen not known (decision 1, owner question 34: the gate). Three kinds go (alarm.PLAN_KINDS),
    and only as their kind says:
    - `retreat`: her moves alone (her arrows, jump, up and down: walking, jumping, climbing, dropping), every key it
      presses let go by its end, while her window has time left;
    - `lie_cursor`: either one immediate mouse move inside the mini-game's board, or one Violetta answer click inside
      LIE_ANSWER_BOXES (control.lie_tracking and control.violetta_live). No focus change, key, recording or final wait.
    - `lie_ok`: the pass's dialog's OK button clicked (control.violetta_live): a move to a point inside LIE_OK_BOX at
      0 ms, the left button down within LIE_CLICK_DOWN_MS and up LIE_CLICK_HOLD_MS later, nothing else, no focus change;
      the button pressed only with the game the window under the pointer (`_press_refusal`).
    The last two only while it isn't `closed` (INPUT_CLOSED: the gate, ahead of their own checks). None resizes the
    window or records; her retreat neither moves the mouse nor clicks. Every plan starts within TAP_MAX_MS (its lead).
    `plan` is well-formed already (`validate`). Pet food goes no more (decision 1, 2026-11-16). `*_old`: the arguments
    it took before her window (`fed, now`), which the Violetta, chatbox and cursor tests still pass (left as they are
    until S4: owner question 42); `closed` False for them, they get its answers as before."""
    kind = plan.get("kind")
    if kind not in PLAN_KINDS:
        return "only her retreat, the Lie Detector cursor and the pass's OK go with the alarm up"
    if closed and kind in (LIE_CURSOR, LIE_OK):  # (decision 1: at the countdown's end every input stops, these too)
        return INPUT_CLOSED
    events = plan.get("events", [])
    cap = plan.get("capture", {})
    if plan.get("window_client") is not None or cap.get("fps", 0):
        return "no window resize or recording with the alarm up"
    if kind == LIE_CURSOR:
        return lie_cursor_refusal(plan)
    if kind == LIE_OK:
        return lie_ok_refusal(plan)
    if any(len(e) != 3 or e[1] in MOUSE_BUTTONS for e in events):
        return "no mouse with the alarm up"
    # Its start bounded: `validate` bounds a plan's lead only by the frames it records, and with none a plan let
    # through could wait any time before its first key, holding the player (a retreat's moves, the stop once the alarm
    # is cleared) while it did.
    lead = cap.get("lead_ms", 100)
    if not (isinstance(lead, (int, float)) and 0 <= lead <= TAP_MAX_MS):
        return f"a plan with the alarm up starts within {TAP_MAX_MS} ms (its lead_ms: {lead!r})"
    if left is None:
        return "when the Lie Detector was seen isn't known"
    if left <= 0:
        return over or "her retreat's window is over"
    moves = {k.name for k in (keys.left, keys.right, keys.jump, keys.up, keys.down) if k} if keys is not None else set()
    held = set()
    for _, name, how in events:
        if name not in moves:
            return f"{name!r} isn't one of her moves' keys (her arrows, jump, up, down)"
        (held.add if how == "down" else held.discard)(name)
    if held:
        return f"a retreat lets go of every key it presses ({', '.join(sorted(held))} held at its end)"
    return None


# What the player can do, said in paths.PLAYER_INFO as it starts (control.client.can_splice): 1, it takes splices. A
# player started before this code writes none, and the navigator cuts and sends at once instead.
SPLICE = 1
SPLICED = "spliced"  # a plan's result's problem once another took over from it (control.client.SPLICED)
# With the alarm up, this player's or the file's alone, a splice of her retreat is refused unless `run` took her retreat
# first, let through then (Player._splice_refusal): that plan's window stops a splice's keys, and another may have none
# (a plan from before an alarm file another program raised, which nothing halts either; the Lie Detector cursor's).
RETREAT_SPLICE = "her retreat takes over only from a retreat of hers, whose window's end stops it too"
# ... and so is one of the Lie Detector cursor's or OK's holding a key as it takes over (`held`, which `switch` presses):
# their plans are a mouse move or a click alone, and their own checks look at their events only.
LIE_SPLICE = "the Lie Detector cursor's and OK's splices hold no key"
# `python -m gamelab stop-player` (paths.STOP) is read inside a plan too, not only between plans (_serve): the plan
# playing stops at once as at a cancel, every key it holds let go, with this among its problems; and a splice handed
# over after it is refused with this as its error, so the chain ends with the plan playing (client.taken: False). Each
# splice taking over had kept the same plan's play going, and the navigator's replans, three a second, played on past
# the stop (the safety re-review of C17, 2026-11-17: two splices handed over 0.05 and 0.45 s after it, their keys down
# 0.5-1 s after it).
STOPPED = "stopped (lab/STOP)"
# A plan playing stops when the game leaves the foreground while it holds a key or moves the pointer, every key let go
# (Player.run's `stopping`, and its releaser for the keys: they'd be typed into the window brought forward)
BEHIND = "game left the foreground; stopped pressing keys"
# A splice whose id a plan here has already (the plan playing's, or one with a file in the inbox or an answer in the
# outbox) is dropped, logged, not answered: its answer and its own .running would have been that plan's. The client's
# ids had 16 random bits, so the navigator's chain and its splice, both "flow", came alike once in 65,536 in the same
# second: taken, the chain's cut and `gamelab stop` found nothing to cut; refused, the plan playing lost its .running
# and its answer was the refusal (the review of C18S, 2026-11-18).
SPLICE_ID_TAKEN = "its id is a plan's the player has already (not answered: the answer would be that plan's)"
# The plan playing stops at a splice so dropped, or one whose file can't be read (for READ_RETRY_S: another program has
# it open), with this among its problems: the chain ends there, where the client sees it (client.taken: False). It had
# played on to its end, and the navigator's cut of the splice was lost, said withdrawn (client.cancel: True) or waited
# for 120 s for a result that never came (the review of C18S, 2026-11-18).
SPLICE_DROPPED = "a splice into it was dropped, not answered (its file unreadable, or its id a plan's here): stopped"

# The key thread waits for a key's time in 15 ms steps (the cancel files, lab/STOP, a retreat's window and, with a key
# held or the pointer moving, the game in front looked at between: Player.run's `wait`, and `hold_on` while a plan that
# records holds keys past its last event), each slept on the alarm (`halt.wait`: it ends at once when the alarm goes
# off), and the last FINAL_S before the key as ever (_sleep_until: time.sleep's precise steps, the last 4 ms spun).
# Every step was _sleep_until's, spun at its end: 0.12 cores while plans ran back to back, about 0.02 so
# (D:/MapleHelper-scratch/cpu/apply/keywait.py). FINAL_S is more than an alarm wait's lateness (1-2 ms with the 1 ms
# timer serve asks for, up to a tick of 15.6 ms without). The plan's releaser (Player.run's `release`) looks at
# lab/STOP, the cancel files and, with a key held, the game in front every WAIT_STEP_S too, on its own thread.
WAIT_STEP_S = 0.015
FINAL_S = 0.02


def _sleep_until(t: float, stop: threading.Event | None = None) -> bool:
    """Sleep until perf_counter() reaches t. Returns False early if `stop` gets set."""
    while (left := t - time.perf_counter()) > 0:
        if stop is not None and stop.is_set():
            return False
        # Sleep in steps of at most 10 ms (so `stop` is seen) that wake 2 ms early; spin under 4 ms.
        time.sleep(min(left - 0.002, 0.01) if left > 0.004 else 0)
    return stop is None or not stop.is_set()


def alarm_up() -> bool:
    """Whether the alarm file (paths.ALARM) is there; when that can't be told, it is (the lock stays). Asked of
    os.stat: Path.exists answers False for any error (Python 3.15 here), so an alarm file it couldn't look at had
    read as cleared."""
    try:
        os.stat(ALARM)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


UNKNOWN_WHEN = "when the Lie Detector was seen isn't known"
# Alarm.add_halt's `at` for a plan sent with the alarm down (Player.run's, not let through): its releaser's wake, set at
# the next sighting whatever its cycle, as every input stops then (decision 1)
SIGHTING = "sighting"


def _filed_retreat_left() -> tuple[float | None, str]:
    """Her retreat's window left by the alarm file alone, this player not having seen the Lie Detector (`watch
    --lie-detector` or the window fix raised it): from the file's `at` (alarm.raise_alarm: time.time()) its `retreat_s`
    (none: 0, no retreat; those two write none) after its `seen_first`, as Alarm.retreat_left gives it: (s left, its
    words once there are none: alarm.retreat_over), or (None, why) when when it was seen can't be told (no file, no
    `at`, an `at` to come)."""
    try:
        info = json.loads(ALARM.read_text(encoding="utf-8"))
        at, window, seen_first = info.get("at"), info.get("retreat_s"), info.get("seen_first")
    except (OSError, ValueError, AttributeError):
        return None, UNKNOWN_WHEN
    now = time.time()
    if not isinstance(at, (int, float)) or at > now:
        return None, UNKNOWN_WHEN
    window = float(window) if isinstance(window, (int, float)) and window > 0 else 0.0
    seen_first = seen_first if isinstance(seen_first, str) else None
    left = at + window - now
    return left, (f"her {window:g} s after the {seen_first or 'Lie Detector'}" if left > 0 else
                  retreat_over(seen_first, window))


class Alarm(threading.Event):
    """The Lie Detector seen: set by the Watchdog, cleared by it only once an answered one is over (AUTO_RESUME); `at`,
    when it was first set (time.monotonic()), from which the player takes her retreat's moves (and the Lie Detector
    cursor's and OK's) until `until`: its window, `open`ed by the Watchdog at the sighting with the form seen first
    (`seen_first`) and how long it has (alarm.retreat_window_s; none until it's opened, `until` = `at`). `closed` is
    set once a test is on screen (`close`, with `why`): every plan let through with the alarm up stops then, mid-plan
    too (Player.run's halt: `add_halt`), and none goes after; so does one let through under a cycle before, once
    another is seen (`set` after a `clear`), and every plan sent with the alarm down is let go of at the sighting by its
    releaser (`add_halt`'s SIGHTING). Its window goes to the client with each refusal (`payload`)."""

    def __init__(self):
        super().__init__()
        self.at: float | None = None
        self.seen_first: str | None = None  # the form seen first (perception.lie_detector's, the box told apart)
        self.until: float | None = None     # (monotonic) her window's end: what's let through stops there
        self.opened = False                 # its window opened (`open`: once an alarm)
        self.closed = threading.Event()     # a test on screen: nothing more goes
        self.why: str | None = None         # ... and why (`close`)
        self._halts: dict[threading.Event, float | None] = {}  # the plans let through playing: their halts, by the
        self._lock = threading.Lock()                          # cycle they were let through under (`add_halt`)

    def set(self) -> None:
        with self._lock:
            again = self.at is None  # (a new cycle)
            if again:
                at = time.monotonic()
                self.until = at  # (no window until it's opened)
                self.at = at
        super().set()
        # (every plan sent with the alarm down stops now, its releaser woken; and a plan let through under a cycle
        # before, as every plan does at a sighting: Player.run)
        if again:
            self._halt(lambda seen: seen is SIGHTING or (seen is not None and seen != at))
        else:
            self._halt(lambda seen: seen is SIGHTING)

    def add_halt(self, halt: threading.Event, at: float | str | None) -> None:
        """`halt`, a plan's let through with the alarm up (Player.run's: its key thread and its releaser wait on it),
        set once nothing more of it goes: her window closed (`close`), or another cycle seen after the one it was let
        through under (`at`, that one's; None for one let through by the alarm file, this player having seen none: the
        closing alone, as before); at once if that has come already. Its cycle cleared since (Watchdog._resume) with
        none seen after it is no other cycle: its halt is set at the next one's sighting (`set`), as one added before
        the clear is (the review of S1S-player: one added in the gap between `run`'s let-through check and its threads'
        start had stopped the plan before its first key, "her window closed", no test shown). Until the plan's end
        (`drop_halt`). Its halt had been `closed` itself: a warning's sighting after an answered cycle cleared
        (Watchdog._resume) sets none, and a retreat of the cycle before went on pressing for its window (the review of
        C18: 12 keys 1.1 s past it), where the simulator's cuts at that sighting (sim.fakes.FakePlayer._cutoff). `at`
        SIGHTING: the releaser's wake of a plan sent with the alarm down (its key thread waits on the alarm itself), set
        at the next sighting (`set`), at once if the alarm is up already: every input stops then, whatever its key
        thread is doing."""
        with self._lock:
            now = (self.is_set() if at is SIGHTING else
                   self.closed.is_set() or (at is not None and self.at is not None and self.at != at))
            if now:
                halt.set()
            else:
                self._halts[halt] = at

    def drop_halt(self, halt: threading.Event) -> None:
        """The plan `halt` was added for is over (`add_halt`)."""
        with self._lock:
            self._halts.pop(halt, None)

    def _halt(self, which) -> None:
        """The halts added whose cycle's `at` `which` takes set (`add_halt`)."""
        with self._lock:
            halts = [halt for halt, at in self._halts.items() if which(at)]
        for halt in halts:
            halt.set()

    def open(self, seen_first: str | None, window_s: float) -> bool:
        """Her window: `window_s` s from the sighting, `seen_first` the form seen first. Once an alarm (True: it took):
        a later cycle under the same alarm (the Truth Booth's lock, an alarm file that couldn't be written) opens none,
        its window the first's."""
        if self.at is None or self.opened:
            return False
        self.seen_first, self.until, self.opened = seen_first, self.at + max(0.0, window_s), True
        return True

    def close(self, why: str) -> None:
        """A test on screen (`why`): her window closed, nothing more goes, mid-plan too (every halt added of a plan let
        through; one sent with the alarm down was let go of at the sighting, `set`)."""
        with self._lock:
            if self.closed.is_set():
                return
            self.why = why
            self.closed.set()
        self._halt(lambda at: at is not SIGHTING)

    def retreat_left(self, now: float | None = None) -> tuple[float | None, str]:
        """The seconds of her window left at `now` (time.monotonic(); by default now), and why there are none: 0 and
        why once it's closed; at most 0 and its words once it ran out (alarm.retreat_over, "... are over"), none if it
        wasn't opened; None and why when when it was seen isn't known. With some left, what her window is."""
        at, until, seen_first = self.at, self.until, self.seen_first
        if self.closed.is_set():
            return 0.0, self.why or "the Lie Detector's test is on screen"
        if at is None or until is None:
            return None, UNKNOWN_WHEN
        left = until - (time.monotonic() if now is None else now)
        window = until - at
        return left, (f"her {window:g} s after the {seen_first or 'Lie Detector'}" if left > 0 else
                      retreat_over(seen_first, window))

    def payload(self) -> dict | None:
        """Her window as a refusal carries it to the client (client.LieDetectorAlarm.alarm: behavior.retreat's
        lie_detector_window), on this player's clock: `age` (s since the sighting), `retreat_s` (her window from it; 0:
        none), `seen_first` and `closed`. None until its window is opened (the Watchdog opens it a few ms after the
        alarm, before the alarm file is written): a refusal then carries none, and the client waits for the file."""
        at, until = self.at, self.until
        if at is None or until is None or not self.opened:
            return None
        return {"age": round(max(0.0, time.monotonic() - at), 3), "retreat_s": round(max(0.0, until - at), 3),
                "seen_first": self.seen_first, "closed": self.closed.is_set()}

    def clear(self) -> None:
        """An answered cycle over (Watchdog._resume): no alarm, no window. The halts added stay, those of the cycle
        cleared set at the next one's sighting (`set`)."""
        with self._lock:
            self.at = self.until = self.seen_first = self.why = None
            self.opened = False
            self.closed.clear()
        super().clear()


# A look more than this many looks' time (`interval`s) after the one before breaks the run of the game's frames her
# window counts on (Watchdog.timed), as a look without a frame does: none was taken between (the watchdog busy, a write
# it waited for, the PC starved), so a warning seen at it may have been up since the one before, its lead's margin gone
# (the second review of C18: 9 looks of the game, 4 s with none, then the notice: its 9 s counted from then).
RUN_GAP = 2.0
# Why a cycle's sighting under an alarm not cleared since an earlier cycle's (the Truth Booth's lock, an alarm file that
# couldn't be written, `auto_resume` off) opens no window of its own (Alarm.open: once an alarm)
FIRST_WINDOW = "its window was the first Lie Detector's under this alarm"


class Watchdog(threading.Thread):
    """Looks at the game every `interval` seconds, whether or not a plan is running, and records each Lie Detector's
    whole cycle.

    A cycle starts when the Lie Detector is first seen, in any of its forms (`form`: the one it was seen as, the best
    match; since 2026-10-25 also the mini-game's notice and the image quiz's warning, ahead of their tests): `alarm` is
    set first (any keys stop within ~10 ms, mid-plan too), then her retreat's window is opened (decision 1, 2026-11-16:
    Alarm.open, by the form seen first, `seen_first`: the spotter's `seen_as`, the countdown's box told from its
    window; `retreat_s`: alarm.retreat_window_s, 9 s for the notice, 14 for the box, 27 for the quiz's warning (less
    when the run's look of the whole frame before its sighting was more than 2 s before it), none for a test seen
    first, and none for a warning seen with less than 2 s and WHOLE_EVERY looks of the game's own frames before it,
    nothing over them, none more than RUN_GAP looks' time after the one before, `timed`: how long it had been up isn't
    known, owner question 37), then on_alarm writes the alarm, named for that form, with `seen_first`, `retreat_s` and
    the cycle's `forms`, and its screenshot and pages (control.alarm.raise_alarm); only then does the recording start
    (control.lie_recorder), with that first frame. Every look of the cycle that sees a test (the spotter's `test_on`:
    any form but a warning) closes the window (Alarm.close: nothing more goes) before anything else it does, the
    sighting's own as soon as its window is opened, before the alarm's writing and paging, a later one's before it
    writes the alarm file again; and each new form seen in it (the spotter's `forms_on`: the board's template on the
    notice's portrait and title isn't the board) goes into the alarm file's `forms` (alarm.update_alarm), so whoever
    reads it sees the test or the Truth Booth come. From there every grab goes into it
    until the game has shown no Lie Detector for `end_s` (lie_recorder.END_S): the cycle's end; or its test (every
    form but the Truth Booth) for `test_tail_s` (lie_recorder.TEST_TAIL_S, the user's of 2026-11-03), when the
    recording stops and the cycle goes on unrecorded, its folder saying so (lie_recorder.cycle_going: `clear-alarm`
    waits for it) to its end or `cap_s`; or, at the latest, `cap_s` after the first sight, when the recording stops
    and the cycle goes on unrecorded. A grab with the game
    window gone or minimized is recorded as such, with no frame, and doesn't count as the Lie Detector gone; one with
    another window over some of the game (checked for the Lie Detector all the same: the screen as it is there) is
    recorded with no frame too, but counts as gone when the check sees none (the user, 2026-10-29: "count seconds when
    game window is covered": this app's window over a corner of the game had kept the player locked after the answer).

    The mouse mini-game's target is followed by the perception service, on its own frames (control.lie_tracking): the
    YOLO shadow that checked this watchdog's frames for the board's patterns went on 2026-11-02 (the user: "remove the
    old yolo-based live detection"). The template spotter alone sees each recorded cycle from its first sight to its
    end with no gap over 1 s, and the board's own form on every look of its rounds (the 11 alarm clips of 2026-10-26
    to 30, a look a second), which the shadow's sight of the board had been kept for.

    An answered Lie Detector (its cycle over, `end_s` off the screen, no Truth Booth seen in it) has its alarm cleared
    here (`_resume`, with `auto_resume`: AUTO_RESUME by default): the alarm file goes, `alarm` is cleared, and the player
    takes plans again with no start again (the user's word, 2026-10-29). Otherwise (the Truth Booth seen, the alarm
    file never written, `auto_resume` off) `alarm` stays set: the player takes plans again only once it's started again
    (the agent's Keeper starts it, or with no agent `player --elevate`: the user's UAC click), as when it shut down at
    the alarm. `cleared` is set, and the player stops
    (serve), once both a person has cleared the alarm (the alarm file, paths.ALARM, gone: `python -m gamelab
    clear-alarm`) and the game has shown no Lie Detector for `end_s` since the cycle; until then it watches, and
    records a new cycle as any. Taking plans again by itself, a file any program can delete (`clear-alarm` is an
    ordinary command) would be all that stood between the keys and a Lie Detector the spotter can't see (the figure
    tracking: lie_recorder.END_S). Seen again with the alarm file gone (cleared while it's still up), it's raised
    again, paged too, so gamelab's commands go on refusing. An alarm file that never got written (the disk full)
    can't be cleared: then the player stays up, locked, until it's stopped.

    A look matches each form only around the places it has always shown (the spotter's `near`) on a frame of the
    game's own size, 1366x768, whose picture is where it belongs: either capture anchor in its place (the minimap's
    title strip, the HUD's border: perception.framecheck.anchors_off, 0.04 ms). Every lie_detector.WHOLE_EVERY-th look
    (the first too) is of the whole frame (`scores`): a form shown anywhere else on such a frame is seen within that
    many looks, 2 s. The whole frame is looked at every time while a cycle is in progress (what it records is as it
    ever was), on a frame of any other size (a client of 1920x1080, or of another size brought to it: no anchors are
    measured there), and with neither anchor in its place: the game drawing its picture off its client (2026-10-25
    23:40 and 2026-10-26 00:29, 18 px left and 85 up) moves every form off its places too, and `near` saw none of the
    2,230 such frames the whole frame sees (D:/MapleHelper-scratch/cpu/review-safety/ld). Of the 16,050 saved frames
    at 1366x768 (the recordings, before/, the rolling saves, the clips, the fixtures), the 3,809 that show a form all
    have an anchor in place, and every one of the 16,050 drawn off so has neither (D:/MapleHelper-scratch/cpu/fix/
    anchors_scan.py). A check that fails says the whole frame. At 4 looks a second on saved hunt frames, 0.07-0.12
    cores against 0.55-0.58 with the whole frame every look (D:/MapleHelper-scratch/cpu/fix/out/watch.txt). A spotter
    without `near` (the tests' own) is asked for `scores` every time.

    `grab` (for tests) stands in for grabbing the game: it returns a frame (RGB), (a frame, "covered"), or why
    there's none ("no window", "minimized"; None is "no window"). Nothing that goes wrong in a look, the recording or
    the log stops the watching: it's logged and the next look comes."""

    def __init__(self, game_title: str, alarm: threading.Event, spotter=None, grab=None,
                 interval: float = 0.25, on_alarm=None, folder=None, log=None, end_s=None, cap_s=None,
                 pusher=None, auto_resume=None, test_tail_s=None):
        super().__init__(name="lie-detector-watch", daemon=True)
        from ..perception.framecheck import anchors_off
        from ..perception.lie_detector import NATIVE_FRAME, WARNINGS, WHOLE_EVERY, LieDetectorSpotter
        from . import lie_recorder
        from .alarm import raise_alarm
        self.title = game_title
        self.alarm = alarm
        self.spotter = spotter or LieDetectorSpotter()
        self.whole_every = WHOLE_EVERY
        self.warnings = WARNINGS              # the forms before their test (a spotter without test_on: any other is
                                              # one)
        self.looks = 0                        # looks with a frame so far (every whole_every-th of the whole frame)
        self.framed_since: float | None = None  # since when every look has had the game's own frame, nothing over it,
        self.framed = 0                         # and how many have (`timed`; None and 0: the last hadn't)
        self.last_look: float | None = None     # when the look before this one was (RUN_GAP)
        self.whole = False                      # this look is of the whole frame (`_scores`)
        self.whole_at: float | None = None      # the run's last look of the whole frame, and its last before this one
        self.whole_before: float | None = None  # (how late the quiz's warning may have been seen: `_open_window`)
        self.anchors_off, self.native = anchors_off, NATIVE_FRAME
        self.grab = grab
        self.interval = interval
        self.form: str | None = None  # the form the cycle in progress was first seen as (the spotter's name)
        self.seen_first: str | None = None  # ... as her window goes by it (the spotter's seen_as: the box told apart)
        self.retreat_s: float | None = None  # ... and her window from its sighting (s; 0: none)
        self.no_window: str | None = None  # ... and why it has none of its own (FIRST_WINDOW; None: the form's words)
        self.cause: str | None = None  # the cycle's lie_recorder.UNKNOWN_CAUSE: the Truth Booth, no test seen before it
        self.on_alarm = on_alarm or (lambda frame: raise_alarm(
            frame, form=self.form, cause=self.cause, seen_first=self.seen_first, retreat_s=self.filed_retreat_s,
            forms=sorted(self.cycle_forms)))
        self.folder = folder or LIE_RECORDINGS
        self.log = log or _log
        self.end_s = lie_recorder.END_S if end_s is None else end_s
        self.cap_s = lie_recorder.CAP_S if cap_s is None else cap_s
        self.test_tail_s = lie_recorder.TEST_TAIL_S if test_tail_s is None else test_tail_s
        self.Recording = lie_recorder.Recording
        self.cycle_going, self.cycle_over = lie_recorder.cycle_going, lie_recorder.cycle_over
        self.pusher = pusher                  # the phone's pushes of a cycle (control.notify.Pusher; None: none)
        self.auto_resume = AUTO_RESUME if auto_resume is None else auto_resume
        self.truth_booth = lie_recorder.TRUTH_BOOTH
        self.unknown_cause = lie_recorder.UNKNOWN_CAUSE
        self.booth_unread_s, self.booth_slack_s = lie_recorder.BOOTH_UNREAD_S, lie_recorder.BOOTH_SLACK_S
        try:  # when the Truth Booth stay seen last ends (time.time's clock), the recordings' to begin with
            self.booth_until: float | None = lie_recorder.last_booth_until(self.folder)
        except Exception:
            self.booth_until = None
        self.booth_ends: list[float] = []      # the cycle's stay's end, by each look that read the booth's clock
        self.booth_first: float | None = None  # the cycle's first sight of the Truth Booth (time.time's clock)
        self.cycle_forms: set[str] = set()    # the forms seen in the cycle in progress (the spotter's names)
        self.filed_retreat_s: float | None = None  # her window as the alarm file has it (from its `at`: _raise_again;
                                                   # none once it's closed, the sighting's own frame showing a test)
        self.resumed = 0                      # answered Lie Detectors whose alarm it cleared (_resume)
        self.stopped = threading.Event()
        self.looked = threading.Event()       # its first look is done: the player takes no plan before (serve)
        self.cleared = threading.Event()      # the alarm cleared by a person and the screen clear since: the player
                                              # stops (serve)
        self.cycle_t0: float | None = None    # when the cycle in progress was first seen (monotonic s), else None
        self.gone_since: float | None = None  # since when the game has shown no Lie Detector (None: seen, or the game
                                              # not showing, since the last look)
        self.test_seen = False                # the cycle's test (a form but the Truth Booth) seen in it
        self.test_gone_since: float | None = None  # since when the game has shown no test, as gone_since
        self.test_ended = None                # the folder of the cycle's recording ended at its test's end
        self.recording = None                 # the cycle's recording while it's written
        self.ended: list = []                 # recordings finished, their writers maybe still at it
        self.troubles: dict[str, int] = {}
        self.alarm_written = alarm.is_set()   # whether the alarm file was there since `alarm` was set: its going
                                              # is a person clearing it
        self.filed_at: float | None = None    # the last look that found the alarm file there, `alarm` set

    def run(self) -> None:
        # OpenCV on this thread alone (its 24 threads cost 0.27 cores more at 4 looks a second, for no less time a look)
        cv2.setNumThreads(1)
        with mss.MSS() as sct:
            due = time.monotonic()
            while not self.stopped.is_set():
                try:
                    self.tick(time.monotonic(), sct)
                except Exception as e:  # nothing stops the watching
                    self._trouble("a look failed", e)
                self.looked.set()
                # 4 a second from the start of each look (it waited `interval` after each, about 3 a second with the
                # look's own 70 ms: 3.10 a second on a 1366x768 frame, D:/MapleHelper-scratch/ld/rate_measure.py);
                # one that ran long (the paging's beeps) is followed at once, not caught up.
                due = max(due + self.interval, time.monotonic())
                self.stopped.wait(due - time.monotonic())
        if self.recording is not None:
            self._end_recording("stopped")
        for rec in self.ended:
            rec.join(timeout=20)  # its last frames and summary written before the player exits

    def tick(self, now: float, sct=None) -> None:
        """One look at the game (`now`: monotonic s), and what follows from it."""
        frame, why = self._look(sct)
        scores, self.whole = None, False
        if frame is not None:
            try:
                scores = self._scores(frame)
            except Exception as e:  # (a frame it can't take, such as one smaller than its templates)
                self._trouble("the Lie Detector check failed", e)
                frame, why = None, "check failed"
        seen = scores is not None and max(scores.values()) >= 1
        tested = seen and any(score >= 1 for name, score in scores.items() if name != self.truth_booth)
        shown = frame is not None and why is None  # the game itself, nothing over it: only then is the frame saved
        # (a look without the game's own frame, none or another window over some of it, a form maybe under that; or one
        # more than RUN_GAP looks' time after the one before, none taken between: how long a form seen after it has
        # been up isn't known, `timed`)
        gap = self.last_look is not None and now - self.last_look > RUN_GAP * self.interval
        self.last_look = now
        if not shown or gap:
            self.framed_since, self.framed, self.whole_at = None, 0, None
        self.whole_before = self.whole_at
        if shown:
            if self.framed_since is None:
                self.framed_since = now
            self.framed += 1
            if self.whole:
                self.whole_at = now
        if seen or frame is None:
            self.gone_since = None  # a game not showing (gone, minimized) may have it up behind; a covered one counts
        elif self.gone_since is None:
            self.gone_since = now
        here = self._forms(frame, scores) if seen else set()
        grew = not here <= self.cycle_forms  # (a form new to the cycle: the alarm file's `forms` again)
        self.cycle_forms |= here  # (before the alarm's raising: it writes them)
        sighted = seen and self.cycle_t0 is None
        if sighted:
            first_seen = time.time()  # (before the alarm's raising, its screenshot and paging)
            self.alarm.set()  # first: keys stop within ~10 ms
            self.form = max(scores, key=scores.get)
            self._open_window(frame, scores, now)  # her retreat's window, by the form seen first, and closed at once
            closed_by = self._test_shown(frame, scores, say=False)  # by a test on this frame too (not after paging)
            closed = getattr(self.alarm, "closed", None)
            if closed is not None and closed.is_set():  # (the alarm file says none, as _raise_again's: its window had
                self.filed_retreat_s = 0.0             # gone into it, 9 s, and the retreats it raised planned for it)
            self.cause = self.unknown_cause if not tested and not self.in_stay(first_seen) else None
            info = self._raise(frame)  # the alarm, its screenshot, paging: before anything of the recording
            self.cycle_t0 = now
            self.alarm_written = alarm_up()
            self._say(f"LIE DETECTOR seen ({self.form}): input stopped; the player stays up refusing every plan ("
                      + self._window_said() + "), records it, and "
                      + (f"carries on by itself once it has been off the screen for {self.end_s:g} s without the "
                         "Truth Booth (the Truth Booth: it stops once `clear-alarm` has been run, and takes plans "
                         "again only once it's started again)" if self.auto_resume else
                         f"stops once `clear-alarm` has been run and none has been on screen for {self.end_s:g} s "
                         "(it takes plans again only once it's started again)")
                      + ("" if self.alarm_written else " (the alarm file couldn't be written: locked until it's "
                                                       "stopped)"))
            if closed_by is not None:  # (closed above, said after the sighting's own line)
                self._say_closed(closed_by)
            if self.cause is not None:
                self._say("the Truth Booth with no test seen before it, and not a stay seen before (its clock): its "
                          "cause unknown, a check missed? The rolling recorder saves the 5 minutes before it at once, "
                          "for analysis (lab/booth_unknown)")
            self._start_recording(info, first_seen)
        else:
            if seen and self.alarm.is_set():  # a test on screen: her window closed first, before the alarm file is
                self._test_shown(frame, scores)  # written again or paged (the second review of C18: closed after)
            if seen and self.alarm_written and not alarm_up():
                self._raise_again(frame, now)
            elif grew and self.alarm_written:  # (the file this player's: written with the forms seen up to now)
                self._forms_grew()
        if tested:
            self.test_seen, self.test_gone_since = True, None
        elif frame is None:
            self.test_gone_since = None  # (as gone_since: the game not showing may have it up behind)
        elif self.test_gone_since is None:
            self.test_gone_since = now
        if seen and scores.get(self.truth_booth, 0) >= 1:
            self._booth_seen(frame)
        if seen and self.pusher is not None:  # (after the alarm: the keys have stopped, the PC paged)
            self._pushed(lambda: self.pusher.seen(now, max(scores, key=scores.get), cause=self.cause))
        if self.recording is not None:
            self.recording.add(now - self.cycle_t0, frame if shown else None, scores, why)
            if now - self.cycle_t0 >= self.cap_s:
                self._end_recording("cap")
            elif self.test_seen and self.test_gone_since is not None and now - self.test_gone_since >= self.test_tail_s:
                self.test_ended = self.recording.folder
                self._end_recording("test over")
        if self.test_ended is not None and self.cycle_t0 is not None:
            if now - self.cycle_t0 < self.cap_s and not self.gone_for(now):
                self.cycle_going(self.test_ended)  # (its folder says the cycle goes on: `clear-alarm` waits)
            else:
                self.cycle_over(self.test_ended, self.truth_booth in self.cycle_forms, self.booth_until)
                self.test_ended = None
        if self.cycle_t0 is not None and self.gone_for(now):
            if self.recording is not None:
                self._end_recording("gone")
            self.cycle_t0, self.cause = None, None
            self.booth_ends, self.booth_first = [], None
            self.test_seen, self.test_gone_since = False, None
            if self.pusher is not None:
                self._pushed(lambda: self.pusher.ended(now))
            answered, self.cycle_forms = self.truth_booth not in self.cycle_forms, set()
            if self.auto_resume and answered and self.alarm.is_set() and self.alarm_written and alarm_up():
                self._resume()
            else:
                self._say(f"the Lie Detector has been off the screen for {self.end_s:g} s: its cycle is over"
                          + (" (waiting for `clear-alarm`, then the player stops)" if alarm_up() else ""))
        if self.alarm.is_set() and not self.cleared.is_set():
            if alarm_up():
                self.alarm_written, self.filed_at = True, now
            elif self.alarm_written and self.cycle_t0 is None and self.gone_for(now):
                self.cleared.set()  # a person cleared it, and none on screen for end_s: the player stops
                self._say(f"the Lie Detector alarm was cleared and none has been on screen for {self.end_s:g} s: "
                          "the player stops (it takes plans again once it's started again: the agent's Keeper starts "
                          "it, or with no agent `python -m gamelab player --elevate`)")

    def in_stay(self, t: float) -> bool:
        """Whether `t` (time.time's clock) is in the Truth Booth stay seen last (till its clock's end, BOOTH_SLACK_S
        on): a Truth Booth seen then is that stay's, its cause known or flagged already."""
        return self.booth_until is not None and t <= self.booth_until + self.booth_slack_s

    def _booth_seen(self, frame) -> None:
        """The Truth Booth on this look: its stay's end (`booth_until`), the median of the ends the cycle's looks read
        off its clock (the spotter's `clock_left`); with none read, a stay seen before still running is kept, else it
        ends BOOTH_UNREAD_S after the cycle's first sight of it. Into the recording's summary as well."""
        now = time.time()
        if self.booth_first is None:
            self.booth_first = now
        clock, left = getattr(self.spotter, "clock_left", None), None
        if clock is not None and frame is not None:
            try:
                left = clock(frame)
            except Exception as e:
                self._trouble("reading the Truth Booth's clock failed", e)
        if left is not None:
            self.booth_ends.append(now + left)
        if self.booth_ends:
            self.booth_until = sorted(self.booth_ends)[len(self.booth_ends) // 2]
        elif not self.in_stay(self.booth_first):
            self.booth_until = self.booth_first + self.booth_unread_s
        if self.recording is not None:
            self.recording.booth_until = self.booth_until

    def _resume(self) -> None:
        """An answered Lie Detector's cycle over (AUTO_RESUME): its alarm cleared here as `clear-alarm` would (the alarm
        file gone), and the lock lifted: plans are taken again, no start again. An alarm file that can't go keeps it
        locked as before."""
        try:
            ALARM.unlink(missing_ok=True)
        except OSError as e:
            self._trouble("clearing the answered Lie Detector's alarm failed (locked: `clear-alarm`, then a start "
                          "again)", e)
            return
        self.alarm.clear()
        self.alarm_written, self.filed_at = False, None
        self.resumed += 1
        self._say(f"the Lie Detector answered (off the screen for {self.end_s:g} s, no Truth Booth): its alarm "
                  "cleared by the player, plans taken again (no start again); seen again, input stops at once")

    def _pushed(self, fn) -> None:
        """A push to the phone (control.notify), whatever goes wrong in it said, never raised."""
        try:
            fn()
        except Exception as e:
            self._trouble("the phone push failed", e)

    def _scores(self, frame) -> dict[str, float]:
        """The spotter's scores of a look's frame: near the forms' places (`near`), or of the whole frame (`scores`) on
        every whole_every-th look, the first too, while a cycle is in progress, and on a frame whose places aren't
        known: of another size than the game's own, or its picture off its place (`in_place`; see the top). `whole`
        says which it was."""
        self.looks += 1
        near = getattr(self.spotter, "near", None)
        if (near is None or self.looks % self.whole_every == 1 % self.whole_every or self.cycle_t0 is not None
                or not self.in_place(frame)):
            scores = self.spotter.scores(frame)
            self.whole = True
            return scores
        return near(frame)

    def in_place(self, frame) -> bool:
        """Whether a frame is of the game's own size (lie_detector.NATIVE_FRAME) with its picture where it belongs:
        either capture anchor in its place (framecheck.anchors_off). False if that can't be told (the minimap title's
        picture unreadable, say): the whole frame is looked at then."""
        try:
            return (frame.shape[1], frame.shape[0]) == self.native and not self.anchors_off(frame)
        except Exception as e:
            self._trouble("the capture anchors' check failed", e)
            return False

    def gone_for(self, now: float) -> bool:
        """Whether the game has shown no Lie Detector for end_s, every look of it having a frame (the game, or the
        screen over it where another window covers some of it)."""
        return self.gone_since is not None and now - self.gone_since >= self.end_s

    def _raise_again(self, frame, now: float) -> None:
        """Cleared while it's still up (the cycle not over): raised again, so gamelab's commands go on refusing (exit
        code 3) and the player doesn't stop with it on screen; paged again, as nobody may be at it. Its `at` is now's,
        so its `retreat_s` is what's left of her window (none once it's closed)."""
        closed = getattr(self.alarm, "closed", None)
        left = 0.0 if closed is not None and closed.is_set() else (self.retreat_s or 0.0) - (now - self.cycle_t0)
        self.filed_retreat_s = max(0.0, left)
        try:
            self._raise(frame)
        finally:
            self.filed_retreat_s = self.retreat_s
        self.alarm_written = alarm_up()
        self._say("the Lie Detector alarm was cleared while the Lie Detector is still on screen: raised again "
                  f"(clear it once it has been off the screen for {self.end_s:g} s)")

    def timed(self, now: float) -> bool:
        """Whether this look (at `now`) comes after a run of `whole_every` looks or more at the game's own frames,
        nothing over them, begun `whole_every` looks' time (2 s) or more before it: a form seen now came up since
        (every whole_every-th look is of the whole frame, so one of the run's was, `near` the others), so her window
        can count from its sighting. Counted in looks as well as seconds: looks slower than `interval` (the PC busy)
        make no run without a look of the whole frame. Not after a look without a frame (the player just started, the
        game gone or minimized: owner question 37), nor one with another window over some of the game (the frame is
        whatever is on top: a warning under it isn't seen), this one included, nor a look more than RUN_GAP looks'
        time after the one before (none taken between: the run starts again at it): a warning seen then may have been
        up for any time, and gets no window (fail closed). How late the quiz's warning, seen by the whole frame's looks
        alone, may be seen: `_open_window`."""
        return (self.framed_since is not None and self.framed > self.whole_every
                and now - self.framed_since >= self.whole_every * self.interval)

    def _open_window(self, frame, scores, now: float) -> None:
        """Her retreat's window at the cycle's first sighting: the form seen first (`seen_first`: the spotter's seen_as,
        the countdown's box told from its window; for a spotter without it, or one that fails, its best name), how long
        (`retreat_s`: alarm.retreat_window_s, 0 unless `timed`), the alarm's window opened with them (Alarm.open:
        once an alarm; a later cycle under it opens none, its file says 0, and its line why: `no_window`). A warning
        seen by the whole frame's looks alone (alarm.SEEN_LATE_S: the quiz's, anywhere on the screen) may have come up
        just after the run's look of the whole frame before its sighting: its window is less that time when it's more
        than SEEN_LATE_S's (looks slower than `interval`; the second review of C18: 27 s from a sighting up to 3.6 s
        late had run past the quiz). A plain Event alarm has none to open."""
        seen_as = getattr(self.spotter, "seen_as", None)
        self.seen_first = None
        if seen_as is not None:
            try:
                self.seen_first = seen_as(frame, scores)
            except Exception as e:
                self._trouble("telling the form seen first failed", e)
        if self.seen_first is None:
            self.seen_first = self.form
        late = 0.0
        if self.seen_first in SEEN_LATE_S:  # (no look of the whole frame in the run before it: how late isn't known)
            late = float("inf") if self.whole_before is None else now - self.whole_before
        self.retreat_s = retreat_window_s(self.seen_first, late) if self.timed(now) else 0.0
        self.no_window = None
        opener = getattr(self.alarm, "open", None)
        if opener is not None and not opener(self.seen_first, self.retreat_s):
            self.retreat_s, self.no_window = 0.0, FIRST_WINDOW  # (its window the alarm's first cycle's, none its own)
        self.filed_retreat_s = self.retreat_s

    def _window_said(self) -> str:
        """What the sighting's line says the player takes, by her window from it (`retreat_s`), or why there's none; a
        later cycle's under the same alarm (`no_window`), by the first's: what's left of it (Alarm.retreat_left), or
        that it was the first's."""
        moves = "but her retreat's moves, and the Lie Detector cursor's and OK's, "
        then = "; nothing at all once that's over or a test is on screen"
        if self.retreat_s:
            return f"{moves}for {self.retreat_s:g} s, the {self.seen_first} seen first{then}"
        if self.no_window is None:
            return f"nothing at all: {retreat_over(self.seen_first, 0.0)}"
        left, why = self.alarm.retreat_left()
        if left is not None and left > 0:
            return f"{moves}for the {left:.1f} s left of {why}, the first Lie Detector's under this alarm{then}"
        return f"nothing at all: {self.no_window}"

    def _forms(self, frame, scores) -> set[str]:
        """The forms a look sees, the cycle's (the alarm file's `forms`): the spotter's forms_on (the board's template
        on the notice's portrait and title isn't the board, as test_on has it); for a spotter without it, or one that
        fails, every name at 1 or more."""
        forms_on = getattr(self.spotter, "forms_on", None)
        if forms_on is not None:
            try:
                return set(forms_on(frame, scores))
            except Exception as e:
                self._trouble("telling the forms seen failed", e)
        return {name for name, score in scores.items() if score >= 1}

    def _test_shown(self, frame, scores, say: bool = True) -> str | None:
        """A look with the alarm up: a test on screen (the spotter's test_on; for a spotter without it, or one that
        fails, any form but a warning, the countdown counted) closes her window (Alarm.close), said once (`say`). The
        cycle's first look asks as soon as her window is opened, before the alarm's writing and paging (a second and
        more: a plan of hers let through meanwhile had gone with a test on screen), and says it after its own line; a
        later look asks before anything else it does, the cycle's forms written or the alarm raised again (half a
        second and more: the second review of C18). The test's name, when this look closed her window; else None."""
        closed = getattr(self.alarm, "closed", None)
        if closed is None or closed.is_set():
            return None
        test_on, name = getattr(self.spotter, "test_on", None), None
        try:
            name = test_on(frame, scores) if test_on is not None else self._a_test(scores)
        except Exception as e:
            self._trouble("looking for the Lie Detector's test failed", e)
            name = self._a_test(scores)
        if name is not None:
            self.alarm.close(f"the {name} is on screen: nothing goes")
            if say:
                self._say_closed(name)
        return name

    def _say_closed(self, name: str) -> None:
        self._say(f"the Lie Detector's test is on screen ({name}): her retreat's window closed, no input of any kind "
                  "goes")

    def _a_test(self, scores) -> str | None:
        """The first form seen at 1 or more that isn't a warning (the countdown counted: its box isn't told here; nor
        the board from the notice, whose portrait and title its template matches: by the frame alone, test_on)."""
        return next((name for name, score in scores.items() if score >= 1 and name not in self.warnings), None)

    def _forms_grew(self) -> None:
        """A form new to the cycle: the alarm file's `forms` again (alarm.update_alarm: only if it's there), so whoever
        reads it sees the test or the Truth Booth come. A file that can't be written stops nothing: said."""
        from .alarm import update_alarm
        try:
            update_alarm(forms=sorted(self.cycle_forms))
        except Exception as e:
            self._trouble("writing the cycle's forms into the alarm file failed", e)

    def _look(self, sct):
        """(the frame, None); (the frame, "covered"): another window is over some of the game, the frame being
        whatever is on top; or (None, why there's none)."""
        try:
            got = self.grab() if self.grab else self._grab(sct)
        except Exception as e:
            self._trouble("grabbing the game failed", e)
            return None, "grab failed"
        if isinstance(got, tuple):
            return got
        if got is None or isinstance(got, str):
            return None, got or "no window"
        return got, None

    def _grab(self, sct):
        """The game's client area (RGB); with another window over some of it, (that, "covered"); or why there's none:
        "no window" or "minimized"."""
        try:
            hwnd = window.find_game(self.title)
        except RuntimeError:
            return "no window"
        # Minimized, its client area isn't 0 x 0 (GetClientRect gave 432x54 on 2026-10-24): ask Windows.
        if window.minimized(hwnd):
            return "minimized"
        client_area = window.client_rect(hwnd)
        if client_area["width"] <= 0 or client_area["height"] <= 0:
            return "minimized"
        # A screen capture sees whatever is on top (window.shows: the middle and near each corner). Still checked for
        # the Lie Detector, as it always was (it may show round the window over it), but not saved, nor counted as
        # the Lie Detector gone: a terminal opened over the game had gone to disk as frames of it, and after a
        # minute of it ended the cycle as answered with the Lie Detector maybe up behind.
        covered = not window.shows(hwnd, client_area)
        # RGB, full size, a picture of its own: viewed as RGB in place, every OpenCV call on it copied it first. A
        # client of another size than the game's own or 1920x1080 (full screen at 3840x2160, resized) is brought to
        # 1920x1080, the templates' size (lie_detector.to_template): as it was, no saved Lie Detector screen was seen
        # at such a size (0.53-0.78 of the thresholds), and Alt+Enter twice puts the game full screen on purpose.
        from ..perception.lie_detector import to_template
        frame = to_template(cv2.cvtColor(np.asarray(sct.grab(client_area)), cv2.COLOR_BGRA2RGB))
        return (frame, "covered") if covered else frame

    def _raise(self, frame) -> dict | None:
        try:
            info = self.on_alarm(frame)
        except Exception as e:  # (the alarm Event is up already: nothing goes out)
            self._trouble("raising the alarm failed", e)
            return None
        return info if isinstance(info, dict) else None

    def _start_recording(self, info, first_seen: float | None = None) -> None:
        try:
            self.recording = self.Recording(self.folder, info, log=self._say, end_s=self.end_s, cap_s=self.cap_s,
                                            t0=first_seen)
        except Exception as e:  # (no folder: the cycle goes on unrecorded)
            self._trouble("starting the Lie Detector recording failed", e)
            return
        self._say(f"recording the Lie Detector's looks (its video: the rolling recorder's clip), until it's been off "
                  f"the screen {self.end_s:g} s, or its test {self.test_tail_s:g} s: {self.recording.folder}")

    def _end_recording(self, end: str) -> None:
        rec, self.recording = self.recording, None
        try:
            rec.finish(end)  # its writer logs the end once it has written the rest and the summary
        except Exception as e:
            self._trouble("ending the Lie Detector recording failed", e)
        self.ended = [r for r in self.ended if not r.join(0)] + [rec]  # (those still writing, and this one)

    def _trouble(self, what: str, e: Exception) -> None:
        """Logged the first time, then every 1000th (4 a second would fill the log)."""
        n = self.troubles[what] = self.troubles.get(what, 0) + 1
        if n == 1 or n % 1000 == 0:
            self._say(f"{what} ({type(e).__name__}: {e}); {n} time{'s' if n > 1 else ''} so far, watching on")

    def _say(self, msg: str) -> None:
        try:
            self.log(msg)
        except Exception:
            pass  # a log that can't be written stops nothing


class Player:
    """Plays one plan at a time: presses its keys on time (on a thread of their own) while recording
    the game's client area, and stops at once when the alarm goes off, the plan is cancelled or the player is stopped
    (lab/STOP), every key it holds let go then and there (a plan that records too, not at its recording's end), as when
    the game leaves the foreground with a key held or the pointer moving: by the plan's releaser, on a thread of its
    own, whatever its key thread is doing then (Player.run's `release`). With the alarm up it
    plays only what alarm_refusal lets through, for her retreat's window (Alarm.retreat_left), by `keys` (her bindings:
    config.toml's at its start), or with `keys_file` by those keys with the file's over her moves (alarm.AlarmKeys,
    read again whenever it changes, none of `unsafe`: where the running commands follow them to, control.keymap), and
    says so in its log. Every refusal for the Lie Detector carries her window as this player has it (Alarm.payload),
    for the client (client.LieDetectorAlarm.alarm): the alarm file may not be written yet."""

    def __init__(self, allowed: dict[str, Key], game_title: str, alarm: threading.Event | None = None,
                 keys: GameKeys | None = None, log=None, keys_file=None, unsafe=ALARM_UNSAFE):
        self.allowed = allowed
        self.title = game_title
        self.alarm = alarm if alarm is not None else Alarm()
        self.keys = keys
        self.log = log or _log
        self.alarm_keys = None if keys_file is None else AlarmKeys(keys, keys_file, unsafe, log=self.log)

    def allowance(self) -> GameKeys | None:
        """Her keys as the alarm's allowance takes them now: `keys`, the file's over them (`keys_file`)."""
        return self.keys if self.alarm_keys is None else self.alarm_keys.current()

    def _refused(self, error: str) -> dict:
        """A plan's answer with the Lie Detector's `error` (LIE_DETECTOR_ERROR, or one that starts with it): with her
        window as this alarm has it (`alarm`: Alarm.payload), when it has one. The watchdog sets the alarm a few ms
        before the alarm file is written, so the client may get the refusal first (behavior.retreat's
        lie_detector_window takes it from there). A plain Event alarm, or one whose window isn't opened yet: the error
        alone."""
        payload = getattr(self.alarm, "payload", None)
        window = payload() if payload is not None and error.startswith(LIE_DETECTOR_ERROR) else None
        return {"error": error} if window is None else {"error": error, "alarm": window}

    def retreat_left(self) -> tuple[float | None, str]:
        """Her retreat's window left by this player's alarm (Alarm.retreat_left); a plain Event's isn't known."""
        left = getattr(self.alarm, "retreat_left", None)
        return left() if left is not None else (None, UNKNOWN_WHEN)

    def _closed(self) -> bool:
        """Whether a test on screen has closed her window (Alarm.closed; a plain Event: never)."""
        closed = getattr(self.alarm, "closed", None)
        return closed is not None and closed.is_set()

    def run(self, plan: dict) -> dict:
        """Play a plan (checked by `validate` first) and return its result: the keys sent and when,
        any problems, and the frames (saved beside the result) if it records. With the alarm up already, only a
        plan alarm_refusal lets through: never brought to the front, and played to its end or her window's (the cut
        there, `cutoff`: her retreat's a problem, RETREAT_OVER; the Lie Detector cursor's and OK's an error,
        RETREAT_CLOSED), not stopped by the alarm it came in but by a test on screen (`halt`, its own, which the alarm
        sets as Alarm.closed is: the error RETREAT_CLOSED; decision 1, every input stops then, mid-plan too) or another
        cycle's sighting (LIE_DETECTOR_ERROR, as any plan then). Every plan has a releaser of its own (`release`): every
        key it holds is let go as it stops, whatever its key thread is doing then (a splice's read, a file written, a
        log line): at the alarm's sighting (one sent with the alarm down), her window's end or closing (one let
        through), lab/STOP, a cancel, or the game out of the foreground. One to be resized for or brought to the front
        that's cut before it began (its cancel file, lab/STOP) is answered so at once, nothing done to the game, said
        (`_cut_already`). A plan of a kind that
        goes with the alarm up (alarm.PLAN_KINDS) is held to the same with the alarm file up though this player hasn't
        seen the Lie Detector (`watch --lie-detector` raised it), its window the file's (its `at` and `retreat_s`): such
        a plan gets past the client's check of the file (client.send), and had played as any, the game brought to the
        front while the test was being answered.
        A plan played has its times in its result (`clock`, for the client's `plan` record): `asked` (the client's,
        handed back), `taken` (the plan's `taken`, serve's claim of its file; else this call's start), `t0` (its clock's
        start) and `first_key` (its first key sent; None if none was), all time.perf_counter's."""
        taken = plan.get("taken")
        if not isinstance(taken, (int, float)):  # (called directly, not by serve)
            taken = time.perf_counter()
        during = self.alarm.is_set()
        kind = plan.get("kind")
        if during and kind not in PLAN_KINDS:
            return self._refused(LIE_DETECTOR_ERROR)
        # (any kind: one no more, `pet_food` from a client started before 2026-11-16, gets past the client's check too)
        filed = not during and kind is not None and alarm_up()
        validate(plan, self.allowed)
        why = (lie_cursor_refusal(plan) if kind == LIE_CURSOR else
               lie_ok_refusal(plan) if kind == LIE_OK else None)  # cursor forms and the OK click: always enforced
        if why is not None:
            self.log(f"refused {plan.get('id', '?')} ({kind}): {why}")
            return {"error": why}
        cutoff = None  # (perf_counter) when her window ends: what was let through with the alarm up stops there
        cycle = None  # (monotonic) the sighting of the cycle it was let through under (Alarm.at; None: the file's)
        if during or filed:
            measured = time.perf_counter()  # (the instant `left` is from: her window's end is that far from it)
            cycle = None if filed else getattr(self.alarm, "at", None)
            left, over = _filed_retreat_left() if filed else self.retreat_left()  # (a plain Event: none known)
            if (refused := self._with_alarm(plan, left, over, filed)) is not None:
                return refused
            # (let through: some left at `measured`. Not from after the check, its log line and the alarm keys file
            # read again: that moved her window's end later by their time. Past it already, nothing goes: `wait`)
            cutoff = measured + left
            during = True  # (filed: as if it came in with this player's alarm)
        if (cut_already := _cut_already(plan)) is not None:  # (nothing done to the game: neither resized nor fronted)
            self.log(f"{plan.get('id') or '?'}: cut before it began ({cut_already}): nothing done, the game not "
                     "brought forward")
            return {"sent": [], "problems": [cut_already],
                    "clock": {"asked": plan.get("asked"), "taken": taken, "t0": None, "first_key": None}}
        hwnd = window.find_game(self.title)
        if plan.get("window_client"):  # before anything else: the capture's area is the new client area
            window.resize_client(hwnd, *plan["window_client"])
            time.sleep(0.5)  # let the game lay itself out again
        # The alarm looked at again after each wait: a Lie Detector seen in one had the game brought to the front all
        # the same (the keys' own waits stop at it, but bringing it forward isn't one of them). With it up already,
        # never: whoever is at the PC is answering it.
        if plan.get("focus") and not during and win32.foreground_title() != self.title and not self.alarm.is_set():
            window.bring_to_front(self.title)
            time.sleep(0.5)  # let the window come to the front
        if self.alarm.is_set() and not during:
            return self._refused(LIE_DETECTOR_ERROR)
        if win32.foreground_title() != self.title:
            return {"error": f"game not in front (foreground: {win32.foreground_title()!r})"}

        client_area = window.client_rect(hwnd)
        cap = plan.get("capture", {})
        x, y, w, h = cap.get("crop") or [0, 0, client_area["width"], client_area["height"]]
        region = {"left": client_area["left"] + x, "top": client_area["top"] + y, "width": w, "height": h}
        scale, lead_ms = cap.get("scale", 1), cap.get("lead_ms", 100)
        fps, duration = cap.get("fps", 0), cap.get("duration_ms", 0)

        t0 = time.perf_counter() + lead_ms / 1000
        sent, held, problems = [], set(), []
        # The plan playing (a splice takes over from it: `{id}.splice`, control.client.splice), its clock's start, what it
        # sent and its problems; `pending`, a splice taken (its file claimed) to take over at its time; `answered`, the
        # plans spliced away, answered as they're left. `taken` and `first_key`: its times for its `clock`. `moving`:
        # the pointer on its way (window.move_cursor's trail, the game in front looked at every step: `stopping`).
        # `released`: the releaser has let go of every key, and why (none goes down after: `stop_seen`'s); `over`: the
        # plan's end, its releaser done; `again`: stopped by another cycle's sighting than the one it was let through
        # under.
        cur = {"plan": plan, "t0": t0, "sent": sent, "problems": problems, "pending": None, "taken": taken,
               "first_key": None, "closed": False, "moving": False, "released": False, "over": False, "again": False}
        # Set once its recording is over (none: at once): keys it holds past its last event are held until then, as
        # ever, and let go at a stop meanwhile (`hold_on`).
        recorded = threading.Event()
        if not (fps and duration):
            recorded.set()
        # Let through with the alarm up, it plays on, but not once a test is on screen or another cycle is seen: its
        # own halt, set by the alarm then (Alarm.add_halt; a plain Event alarm has none: nothing sets it), whatever its
        # kind, the Lie Detector cursor's and OK's too: at the countdown's end every input stops (decision 1, owner
        # question 34). Else the alarm stops it.
        halt = threading.Event() if during else self.alarm
        # The releaser's wake (`release`): that halt where it's the plan's own (set by the alarm, and by `run` at the
        # plan's end); for a plan sent with the alarm down, an Event of its own the alarm sets at its sighting
        # (Alarm.add_halt's SIGHTING) and `run` at the plan's end: never the alarm itself.
        wake = halt if during else threading.Event()
        windowed = cutoff is not None and kind == RETREAT  # (her retreat first: a splice of hers is held to its window)
        # The keys and buttons held (`held`) are pressed and let go under this lock, by the key thread and by the plan's
        # releaser (`release`), which lets go of all of them as the plan stops (the alarm, her window's end or closing,
        # lab/STOP, a cancel, the game out of the foreground) whatever the key thread is doing then.
        keys_lock = threading.Lock()
        # The keys the releaser couldn't let go of (SendInput refusing), said among the plan's problems at its end,
        # after why it stopped (the key thread's, as it finds the stop or the releaser's mark)
        unreleased: list[str] = []
        # Why the releaser let go (`released`) where the key thread says it as `wait` does: the plan's halt, her
        # window's end; else the problem itself (STOPPED, "cancelled", BEHIND)
        HALTED, ENDED = "halted", "her window's end"

        def again() -> bool:
            """Whether another cycle than the one it was let through under has been seen since (Alarm.at)."""
            at = getattr(self.alarm, "at", None)
            return cycle is not None and at is not None and at != cycle

        def stopped_by(why: str) -> None:
            """The plan playing stopped by the alarm (LIE_DETECTOR_ERROR) or, let through with it up, by her window's
            closing (`halt`: RETREAT_CLOSED, its result's error then too), or by another cycle's sighting (`halt` too:
            as any plan at a sighting, LIE_DETECTOR_ERROR, its result's error then too)."""
            if during and not again():
                cur["problems"].append(RETREAT_CLOSED)
                cur["closed"] = True
            elif during:
                cur["problems"].append(LIE_DETECTOR_ERROR)
                cur["again"] = True
            else:
                cur["problems"].append(why)

        def clock() -> dict:
            """The playing plan's times for its result (see `run`)."""
            return {"asked": cur["plan"].get("asked"), "taken": cur["taken"], "t0": cur["t0"],
                    "first_key": cur["first_key"]}

        def splice_taken():
            """A splice into the plan playing: the one taken already, or one waiting now, claimed and checked as any
            plan, and refused once the player is stopping (lab/STOP: STOPPED) (a refusal is answered under its id and
            it's dropped); None if none. One claimed that can't be answered, its file unreadable (for READ_RETRY_S) or
            its id a plan's here (SPLICE_ID_TAKEN), is dropped unanswered and said, and the plan playing stops there
            (False: SPLICE_DROPPED among its problems), so the chain ends where the client sees it (client.taken: False,
            the plan's result not SPLICED). Its claim (`{id}.spliced`) stays until its own .running is written or it's
            answered, so client.cancel tells it from a splice never taken (deleted at the plan's end): gone once read, a
            cancel of one never taken had left a cancel file never read and said to wait for a result that never came
            (the review of C18S)."""
            if cur["pending"] is not None:
                return cur["pending"]
            path = INBOX / f"{cur['plan']['id']}.splice"
            if not path.exists():
                return None
            claimed = path.with_suffix(".spliced")
            try:
                path.replace(claimed)  # claimed: the client can't withdraw it any more (client.unsplice)
            except OSError:
                return None  # (withdrawn just now)
            try:
                taken = time.perf_counter()  # (its `clock`'s)
                try:
                    new = _read_plan(claimed)
                except (OSError, ValueError) as e:
                    self.log(f"couldn't read the splice into {cur['plan']['id']} ({type(e).__name__}: {e}): dropped, "
                             "not answered; the plan stops there")
                    cur["problems"].append(SPLICE_DROPPED)
                    return False
                new_id = "".join(ch for ch in str(new.get("id", "")) if ch.isalnum() or ch in "-_")[:64] or "spliced"
                new["id"] = new_id
                new["taken"] = taken
                if new_id == cur["plan"]["id"] or any(
                        p.exists() for p in (INBOX / f"{new_id}.running", INBOX / f"{new_id}.json",
                                             OUTBOX / f"{new_id}.json")):
                    self.log(f"refused the splice {new_id} into {cur['plan']['id']}: {SPLICE_ID_TAKEN}")
                    cur["problems"].append(SPLICE_DROPPED)
                    return False
                # (none after `stop-player`, STOPPED, come as it was claimed and read: the chain ends with the plan
                # playing)
                refused = STOPPED if STOP.exists() else self._splice_refusal(new, during, windowed=windowed)
                if refused is not None:
                    self.log(f"refused the splice {new_id} into {cur['plan']['id']}: {refused}")
                    _answer(INBOX / f"{new_id}.running", self._refused(refused))
                    return None
                (INBOX / f"{new_id}.running").write_text("", encoding="utf-8")  # its own (client.cancel)
                at = cur["t0"] + max(0, new.get("at_ms", 0)) / 1000
                cur["pending"] = (new, at)
                return cur["pending"]
            finally:
                _remove(claimed)  # (only once it's taken or answered: client.cancel)

        def cut() -> bool:
            """Whether the plan playing is cut short now, and why among its problems: cancelled (its cancel file, or the
            splice taken's: client.cancel, client.cut_running) or the player stopping (lab/STOP: STOPPED)."""
            pending = cur["pending"]
            ids = [cur["plan"]["id"]] + ([pending[0]["id"]] if pending is not None else [])
            if any((INBOX / f"{i}.cancel").exists() for i in ids):  # (the splice taken too: cut short now)
                cur["problems"].append("cancelled")
                return True
            if STOP.exists():  # (`stop-player`: every key let go now, not only after the plan's last)
                cur["problems"].append(STOPPED)
                return True
            return False

        def window_over(now: float | None = None) -> bool:
            """Whether her window has ended (`cutoff`; by `now`, perf_counter, else now), the plan playing stopped then
            as its kind is: her retreat's a problem (RETREAT_OVER), the Lie Detector cursor's or OK's an error (past her
            window no input of any kind goes)."""
            if cutoff is None or (time.perf_counter() if now is None else now) < cutoff:
                return False
            if cur["plan"].get("kind") == RETREAT:
                cur["problems"].append(RETREAT_OVER)
            else:
                stopped_by(LIE_DETECTOR_ERROR)
            return True

        def stopping() -> bool:
            """Whether the plan playing stops now, why among its problems: cancelled or the player stopped (`cut`), her
            window over, the releaser having let go of every key (`released_why`: why it did, the game out of the
            foreground among them), or the game out of the foreground while a key is held or the pointer moves, as
            press_keys looks before each key: a walk's arrow had stayed down 1.4 s in the window brought forward, until
            the walk's next key (the safety re-review of C17, 2026-11-17), and a pointer's trail had gone on over it to
            its end (the review of C18S, 2026-11-18)."""
            if cut() or window_over():
                return True
            if cur["released"]:  # (as the releaser saw it: what it let go of held nothing for the look below)
                released_why()
                return True
            if (held or cur["moving"]) and win32.foreground_title() != self.title:  # (let go, or not moved on, now)
                cur["problems"].append(BEHIND)
                return True
            return False

        def wait(due: float):
            """Until `due` (True), unless the plan stops (`stopping`, every step: a cancel, the player stopped, her
            window's end, the releaser's mark, the game out of the foreground with a key held or the pointer moving; or
            the alarm going off, or her window closing; or a splice claimed and dropped unanswered) (False), or a splice
            taken comes before it ("splice", at its time). Her window's end and its closing, and a cancel or the stop,
            are looked at again right before either is said: a splice's check (its file read, its log line, a refusal's
            answer) may have taken past them (the second review of C18: a log line of 0.6 s, her key down 0.3 s past her
            window's end; what's held then is let go as the plan stops by the releaser, `release`, not here), and a
            cancel or the stop come meanwhile, or in the last spin, stops the plan before its key, not after it."""
            while True:
                if stopping():
                    return False
                pending = splice_taken()
                if pending is False:  # (dropped unanswered: the plan stops there, SPLICE_DROPPED)
                    return False
                to = min(due, pending[1]) if pending is not None else due
                end = min(to, cutoff) if cutoff is not None else to
                left = end - time.perf_counter()
                if left > FINAL_S:  # slept (no spin), WAIT_STEP_S at most: the checks above between
                    stopped = halt.wait(min(WAIT_STEP_S, left - FINAL_S))
                else:               # the last FINAL_S: to the key's time as ever
                    stopped = not _sleep_until(end, halt)
                if stopped:
                    stopped_by(LIE_DETECTOR_ERROR)
                    return False
                now = time.perf_counter()
                spliced = pending is not None and now >= pending[1]
                if spliced or now >= due:
                    if window_over(now):
                        return False
                    if halt.is_set():
                        stopped_by(LIE_DETECTOR_ERROR)
                        return False
                    if cut():
                        return False
                    return "splice" if spliced else True

        def blocked() -> bool:
            """Whether a splice's held keys can't go down now, the plan playing stopped with why (as at its own next
            key): halted (`stopped_by`, as `wait` has it: the alarm, her window's closing, another cycle's sighting),
            her window over, or the game not in front."""
            if halt.is_set():
                stopped_by(LIE_DETECTOR_ERROR)
                return True
            if window_over():
                return True
            if win32.foreground_title() != self.title:
                cur["problems"].append(BEHIND)
                return True
            return False

        def press(name: str, down: bool) -> bool:
            """A key or button pressed or let go now, `held` kept with it, under the keys' lock; nothing once the
            releaser has let go of every key (False: the plan stops there, `released_why`)."""
            with keys_lock:
                if cur["released"]:
                    return False
                _press(self.allowed, name, down)
                (held.add if down else held.discard)(name)
            return True

        def released_why() -> None:
            """The releaser has let go of every key (`release`): why among the problems of the plan playing, as the key
            thread says it when it finds it itself: halted (`stopped_by`, as `wait` has it: the alarm, her window's
            closing, another cycle's sighting), her window over, the player stopped, cancelled, or the game out of the
            foreground."""
            why = cur["released"]
            if why == HALTED:
                stopped_by(LIE_DETECTOR_ERROR)
            elif why == ENDED:
                if not window_over():  # (not reached: it let go at her window's end)
                    stopped_by(LIE_DETECTOR_ERROR)
            else:
                cur["problems"].append(why)

        def switch() -> bool:
            """The splice taken takes over now: the keys held that it doesn't hold let go and those it holds that
            aren't pressed pressed, the plan left answered (SPLICED: the new id, its at_ms, how late it took over), and
            the new one plays from its time (its clock's start: the splice's time, so a key due already goes at once).
            A key it holds goes down only as any plan's key does, with the game in front, nothing halting the plan, her
            window not over (`blocked`) and its keys not let go of by the releaser (`release`): else nothing more is
            pressed, the plan playing stops with why (as at its own next key) and the splice is left to be answered as
            one never reached (False). Its held arrow had gone down in the window brought forward (the review of C17,
            2026-11-17). The keys go down before the answer and its log line, as they did before C18 (a navigator's
            replan had its new arrow pressed only after a file and a log line: the review of C18): what's held through
            them (a busy disk's 0.8 s) is let go by the plan's releaser as the plan stops, whatever this thread is doing
            then: her window's end or closing, the alarm's sighting, lab/STOP, a cancel, the game out of the foreground.
            An arrow the splice kept held had stayed down 0.4 s past her window's end (the reviews of C18), and with a
            releaser for a plan let through with the alarm up alone and at those two alone, a new one 0.65 s after the
            sighting, the stop or a cancel, where the order before (the answer and its line, then `cut` and `blocked`)
            had pressed none (the review of S1S-player). A cancel is acted on, never deleted unread: one come as the
            splice was claimed and read, or in the last spin before its time, has stopped the plan playing already, the
            splice answered as one never reached (`wait` looks again right before it says "splice"); one of the plan
            left come while that's answered cuts the new plan here (False), every key let go as its file is taken,
            before the line (the releaser looks at the cancel files of the plan playing and of the splice taken: that
            one gone, it can't see it, and a key had stayed down the whole line, the review of S1S-player), as one of
            the new plan's or the stop (lab/STOP) come by then does at its first step (`cut`). A cancel made as a splice
            already due was claimed (client.cut_running: the splice's own .running not written yet) had been deleted
            here, and the splice played whole (the safety re-review of C17, 2026-11-17)."""
            new, at = cur["pending"]
            now = time.perf_counter()
            want = {k for k in new.get("held", []) if k in self.allowed}
            if (pressing := sorted(want - held)) and blocked():
                return False
            with keys_lock:
                released = cur["released"]
                if not released:  # (none of it, the releaser having let go of every key: the plan stopped)
                    for name in sorted(held - want):
                        _press(self.allowed, name, False)
                        held.discard(name)
                    for name in pressing:
                        _press(self.allowed, name, True)
                        held.add(name)
            if released:
                released_why()
                return False
            old = cur["plan"]["id"]
            late = round(max(0.0, now - at) * 1000, 1)
            result = {"sent": cur["sent"], "problems": cur["problems"] + [SPLICED],
                      "spliced": {"to": new["id"], "at_ms": new.get("at_ms", 0), "late_ms": late}, "clock": clock()}
            try:
                _answer(INBOX / f"{old}.running", result)
            except OSError as e:
                self.log(f"couldn't answer {old} (spliced): {e}")
            try:  # (a cancel of the plan left, come as it was answered: the new plan's, below, never deleted unread)
                (INBOX / f"{old}.cancel").unlink()
                carried = True
            except FileNotFoundError:
                carried = False
            except OSError:  # (there, Windows not letting it go as it's made: a cancel all the same)
                carried = True
            if carried:  # (every key let go now, as the releaser would: its file gone, the releaser can't see it)
                let_go(released="cancelled")
            self.log(f"spliced {old} -> {new['id']} at {new.get('at_ms', 0)} ms ({late:.1f} ms late)")
            cur.update(plan=new, t0=at, sent=[], problems=[], pending=None, taken=new.get("taken"), first_key=None)
            if carried:
                cur["problems"].append("cancelled")
                return False
            return True

        def press_keys():
            i = 0
            while True:
                events = cur["plan"].get("events", [])
                if i < len(events):
                    event = events[i]
                    got = wait(cur["t0"] + event[0] / 1000)
                    if got == "splice":
                        if not switch():
                            return
                        i = 0
                        continue
                    if not got:
                        return
                    if win32.foreground_title() != self.title:
                        cur["problems"].append(BEHIND)
                        return
                    if event[1] == "mouse":
                        x, y = event[2], event[3]
                        if x >= client_area["width"] or y >= client_area["height"]:
                            cur["problems"].append(f"mouse {x},{y} is outside the game; skipped")
                            i += 1
                            continue
                        played = []
                        cur["moving"] = True  # (the game in front looked at every step of its trail: `stopping`)
                        try:
                            moved = window.move_cursor(client_area["left"] + x, client_area["top"] + y, wait=wait,
                                                       played=played)
                        except OSError as e:
                            cur["problems"].append(f"cursor movement failed ({type(e).__name__}: {e})")
                            return
                        finally:  # where the pointer went, in client px (its result's `trail`)
                            cur["moving"] = False
                            cur.setdefault("trail", []).extend(
                                [t, px - client_area["left"], py - client_area["top"]] for t, px, py in played)
                        if moved == "splice":
                            if not switch():
                                return
                            i = 0
                            continue
                        if not moved:
                            return
                    else:
                        _, name, kind = event
                        plan_kind = cur["plan"].get("kind")
                        if (plan_kind in (LIE_CURSOR, LIE_OK) and name in MOUSE_BUTTONS and kind == "down"
                                and not window.pointer_on(hwnd)):  # the click lands on the game or nowhere
                            button = "OK" if plan_kind == LIE_OK else "answer"
                            cur["problems"].append(f"another window is under the pointer; the {button} not clicked")
                            return
                        if not (kind == "down" and name in held):  # (held already: a splice's held key, left down)
                            if not press(name, kind == "down"):  # (the releaser let go of every key: none goes now)
                                released_why()
                                return
                    now = time.perf_counter()
                    cur["sent"].append([round((now - cur["t0"]) * 1000, 1), *event[1:]])
                    if cur["first_key"] is None:  # (its `clock`'s: its SendInput, or its mouse move, done)
                        cur["first_key"] = now
                    i += 1
                    continue
                if cur["plan"].get("end_ms") is not None:  # the plan lasts this long (the next one follows on)
                    got = wait(cur["t0"] + cur["plan"]["end_ms"] / 1000)
                    if got == "splice":
                        if not switch():
                            return
                        i = 0
                        continue
                    if not got:
                        return
                # Over: a splice taken, or one there now, carries it on from its time with no key let go between (the
                # keys held until then).
                if (pending := splice_taken()) is False:  # (dropped unanswered: SPLICE_DROPPED)
                    return
                if pending is not None:
                    got = wait(pending[1])
                    if got == "splice":
                        if not switch():
                            return
                        i = 0
                        continue
                    return  # (stopped before it)
                return True  # (played to its end: `play`)

        def hold_on() -> bool:
            """Played to its end with keys held while it records: they stay down until its recording is over
            (`recorded`; `run` lets go of them then, as ever: `gamelab act right+ 1500` holds her arrow so), but not
            past a stop come meanwhile, looked at as `wait` looks (`stopping`; the alarm, or her window's closing:
            `halt`), or one the releaser saw first, letting go of them (`released`): False then, why among its
            problems."""
            while held and not recorded.is_set():
                if stopping():
                    return False
                if halt.wait(WAIT_STEP_S):
                    stopped_by(LIE_DETECTOR_ERROR)
                    return False
            if cur["released"]:  # (let go of by the releaser between two looks: a stop come as it played)
                released_why()
                return False
            return True

        def let_go(released: str | None = None) -> bool:
            """Every key and button held let go, each on its own, under the keys' lock: one SendInput refuses
            (win32.send_key raises) is logged and said among the plan's problems once the rest are let go (the
            releaser's at the plan's end, after why it stopped: `unreleased`). One refused had left every later one
            down, and the rest of `run`'s cleanup undone (the review of C18S, 2026-11-18). `released`: the releaser's
            (`release`), and why, after which nothing goes down (`press`, `switch`), unless the plan is over (`over`:
            `run` let go of what it held) or, for the game out of the foreground (BEHIND), nothing is held (a plan
            holding none waits on, as the key thread's own look has it): False then, nothing done."""
            failed = []
            with keys_lock:
                if released is not None:
                    if cur["over"] or (released == BEHIND and not held):
                        return False
                    cur["released"] = released
                for name in sorted(held):
                    held.discard(name)
                    try:
                        _press(self.allowed, name, False)
                    except Exception as e:
                        failed.append((name, e))
            for name, e in failed:  # (said once every key is let go: the log may be slow)
                self.log(f"couldn't let go of {name} ({cur['plan']['id']}): {type(e).__name__}: {e}")
                (cur["problems"] if released is None else unreleased).append(
                    f"couldn't let go of {name} ({type(e).__name__}: {e})")
            return True

        def stop_seen() -> str | None:
            """Why every key held is let go now, as the releaser looks (`release`), or None: the plan's halt (the
            alarm's sighting for a plan sent with it down: its `wake`; her window's closing or another cycle's sighting
            for one let through: HALTED), her window's end (ENDED), the plan playing or the splice taken cancelled
            (client.cancel, client.cut_running: "cancelled"), the player stopped (lab/STOP: STOPPED), or the game out of
            the foreground with a key held (BEHIND), as the key thread looks (`stopping`, `cut`)."""
            if halt.is_set() or wake.is_set():
                return HALTED
            if cutoff is not None and time.perf_counter() >= cutoff:
                return ENDED
            pending = cur["pending"]
            ids = [cur["plan"]["id"]] + ([pending[0]["id"]] if pending is not None else [])
            if any((INBOX / f"{i}.cancel").exists() for i in ids):
                return "cancelled"
            if STOP.exists():
                return STOPPED
            if held and win32.foreground_title() != self.title:
                return BEHIND
            return None

        def release() -> None:
            """The plan's releaser, on a thread of its own: as the plan stops (`stop_seen`), it lets go of every key and
            button held, and none goes down after (`released`: `press`, `switch`; the key thread stops at its next
            look, `stopping`), whatever the key thread is doing then: a splice's claim, read (retried for up to
            READ_RETRY_S), check, log line or answer, or switch's answer and its line. Woken at once by the plan's halt
            (`wake`: the alarm's sighting, Alarm.add_halt's SIGHTING, for a plan sent with it down; her window's
            closing or another cycle's sighting for one let through) and at her window's end (`cutoff`, to its time as
            a key's: the last FINAL_S spun); lab/STOP, the cancel files and the game in front looked at every
            WAIT_STEP_S. The key thread let go of them only once it was back in `wait`: a splice's read held up 0.5 s
            had her arrow down 0.38 s after the test showed, and a log line of 0.8 s her arrow 0.34-0.4 s past her
            window's end, one a splice kept held among them (the reviews of C18, 2026-11-17: decision 1, every input
            stops at her window's end and when the test shows); a plan sent with the alarm down had no releaser, its
            arrow held 0.37 s after a test seen first, and 0.38-0.65 s after `stop-player` or a cancel, any plan's (the
            review of S1S-player). Woken at the plan's end (`over`, `wake` set by `run`), it lets go of nothing."""
            while not cur["over"]:
                if (why := stop_seen()) is not None and let_go(released=why):
                    return
                step = WAIT_STEP_S
                if cutoff is not None:
                    left = cutoff - time.perf_counter()
                    if left <= FINAL_S:
                        _sleep_until(cutoff, wake)
                        continue
                    step = min(step, left - FINAL_S)
                wake.wait(step)

        def play() -> None:
            """The key thread: press_keys, then hold_on. Stopped short (a cancel, the player stopped, her window's end
            or closing, the alarm, the game leaving the foreground, a key that couldn't be sent), it lets go of every
            key held here and now (the releaser may have, as the stop came: `release`): they had been let go only by
            `run`, once the plan's recording was over, up to 20 s on (a walk's arrow held 1.3 s past `stop-player`, a
            cancel or another window brought forward: the review of C18S, 2026-11-18). Played to its end, what it holds
            still is `run`'s to let go of, as ever."""
            over = False
            try:
                over = press_keys() is True and hold_on()
            except Exception as e:  # (a key SendInput refused, ...: the plan stops there, and says so)
                self.log(f"stopped pressing the keys of {cur['plan']['id']}: {type(e).__name__}: {e}")
                cur["problems"].append(f"key sending failed ({type(e).__name__}: {e}); stopped pressing keys")
            finally:
                if not over:
                    let_go()

        presser = threading.Thread(target=play, name="key-player")
        releaser = threading.Thread(target=release, name="key-releaser", daemon=True)
        add_halt = getattr(self.alarm, "add_halt", None)
        if add_halt is not None:  # (its halt the alarm's to set, let through with it up; else the releaser's wake)
            add_halt(wake, cycle if during else SIGHTING)
        frames, times = [], []
        try:
            releaser.start()
            presser.start()
            if fps and duration:
                with mss.MSS() as sct:
                    start = t0 - lead_ms / 1000
                    for i in range(int(fps * (duration + lead_ms) / 1000)):
                        if not _sleep_until(start + i / fps, self.alarm):
                            break
                        shot = np.asarray(sct.grab(region))[::scale, ::scale, 2::-1]  # BGRA -> RGB
                        times.append(round((time.perf_counter() - t0) * 1000, 1))
                        frames.append(shot.copy())
        finally:
            recorded.set()  # (its keys held past its last event let go now: `hold_on`)
            if presser.ident is not None:  # (started)
                presser.join()
            let_go()  # (what it holds still: played to its end. Stopped short, the key thread let go of them)
            with keys_lock:  # (the releaser, woken, lets go of nothing now: the plan is over)
                cur["over"] = True
            wake.set()  # (its own: never the alarm)
            if releaser.ident is not None:
                releaser.join()
            drop_halt = getattr(self.alarm, "drop_halt", None)
            if drop_halt is not None:
                drop_halt(wake)
            cur["problems"].extend(unreleased)  # (after why it stopped)
            # (whatever happens to one of these, the rest are done: each on its own)
            _remove(INBOX / f"{cur['plan']['id']}.cancel")
            if cur["pending"] is not None:  # (taken, never reached: cut short first) answered, nothing pressed
                pending, at = cur["pending"]
                new = pending["id"]
                never = {"asked": pending.get("asked"), "taken": pending.get("taken"), "t0": at, "first_key": None}
                try:
                    _answer(INBOX / f"{new}.running", {"sent": [], "problems": ["cancelled"], "clock": never})
                except OSError:
                    pass
                _remove(INBOX / f"{new}.cancel")
            _remove(INBOX / f"{cur['plan']['id']}.splice")  # (one come too late: never taken)
        result = {"sent": cur["sent"], "problems": cur["problems"], "region": region, "scale": scale,
                  "client": client_area, "clock": clock()}
        if cur.get("trail"):
            result["trail"] = cur["trail"]
        if cur["plan"] is not plan:  # spliced: this is the last plan's result (serve answers it under its id)
            result["id"] = cur["plan"]["id"]
        if self.alarm.is_set() and not during or cur["again"]:  # (as at a sighting: another cycle's, `again`)
            result.update(self._refused(LIE_DETECTOR_ERROR))
        elif cur["closed"]:  # (halted by her window's closing, or the cursor's or OK's at its end: client.wait raises)
            result.update(self._refused(RETREAT_CLOSED))
        if frames:
            np.savez_compressed(OUTBOX / f"{plan['id']}.npz", frames=np.stack(frames), times=np.array(times))
            result["frames"] = len(frames)
        return result

    def _splice_refusal(self, new: dict, during: bool, windowed: bool = False) -> str | None:
        """Why a splice isn't taken (None: it is): checked as any plan (`validate`; no window resize nor recording, it
        takes over in the middle; its at_ms a number within 0-MAX_PLAN_MS), and with the alarm up (this player's or the
        file's, or the plan playing let through with it: `during`) only a kind that goes then (alarm_refusal), as `run`
        holds any plan to it (her window as `run` takes it: `retreat_left`, or the file's), the keys it holds as it
        takes over (`held`: kept down or pressed then, `switch`) among the keys it presses, let go by its end as those
        (her retreat's; the Lie Detector cursor's and OK's hold none, LIE_SPLICE: their own checks look at their events
        only). Her retreat goes only where `run` holds the plans to her retreat's window (`windowed`: it took her
        retreat first, let through with the alarm up; not said, it doesn't), whose end stops the splice's keys too: into
        another (the Lie Detector cursor's, a plan from before an alarm file another program raised) it's refused
        (RETREAT_SPLICE)."""
        try:
            validate(new, self.allowed)
        except ValueError as e:
            return str(e)
        if new.get("window_client") is not None or new.get("capture", {}).get("fps", 0):
            return "a splice neither resizes the window nor records"
        # Its time bounded as a plan's events are (`validate`): one far off had the plan playing wait for it, its keys
        # held all the while, and one not a number stopped the key thread (the safety re-review of C17, 2026-11-17).
        at_ms = new.get("at_ms", 0)
        if not (isinstance(at_ms, (int, float)) and 0 <= at_ms <= MAX_PLAN_MS):
            return f"a splice takes over within 0-{MAX_PLAN_MS} ms of the plan playing's clock (its at_ms: {at_ms!r})"
        if during or self.alarm.is_set() or alarm_up():
            kind = new.get("kind")
            if kind not in PLAN_KINDS:
                return LIE_DETECTOR_ERROR
            if kind == RETREAT and not windowed:
                return f"{LIE_DETECTOR_ERROR}: {RETREAT_SPLICE}"
            held = sorted({k for k in new.get("held", []) if k in self.allowed})  # (what `switch` holds)
            if held and kind in (LIE_CURSOR, LIE_OK):
                return f"{LIE_DETECTOR_ERROR}: {LIE_SPLICE} ({', '.join(held)} held)"
            if held:
                new = dict(new, events=[[0, k, "down"] for k in held] + list(new.get("events", [])))
            filed = not self.alarm.is_set()
            left, over = _filed_retreat_left() if filed else self.retreat_left()
            if (refused := self._with_alarm(new, left, over, filed)) is not None:
                return refused["error"]
        return None

    def _with_alarm(self, plan: dict, left: float | None, over: str, filed: bool = False) -> dict | None:
        """A plan of a kind that goes with the alarm up, `left` s of her window left (None: when it was seen isn't
        known; `over`: why there are none, or with some left what her window is: Alarm.retreat_left): its refusal (the
        Lie Detector error, and why; her window with it, `_refused`), or None. No input of any kind once her window is
        over, closed by a test on screen, or not known (`closed`: alarm_refusal's gate, decision 1, the Lie Detector
        cursor's and OK's too; it fails closed, a countdown whose start isn't known having no known end). Refusals are
        logged, her retreat's plans too. Cursor trails (about 15 a second) are recorded in the perception service's
        telemetry, not one log line each. `filed`: the alarm is the alarm file's, this player not having seen the Lie
        Detector."""
        kind, name = plan["kind"], plan.get("id", "?")
        up = "Lie Detector alarm up" + (" (its file's; this player hasn't seen it)" if filed else "")
        closed = left is None or left <= 0 or self._closed()
        if why := alarm_refusal(plan, self.allowance(), left, over=over, closed=closed):
            self.log(f"{up}: refused {name} ({kind}): {why}")
            return self._refused(why if why.startswith(LIE_DETECTOR_ERROR) else f"{LIE_DETECTOR_ERROR}: {why}")
        if kind == RETREAT:
            self.log(f"{up}: her retreat's plan {name}, {left:.1f} s left of {over} "
                     f"({sum(1 for e in plan['events'] if e[2] == 'down')} keys; it's cut there)")
        return None


def _press(allowed: dict[str, Key], name: str, down: bool) -> None:
    """Press or release a key or a mouse button by name."""
    if name in MOUSE_BUTTONS:
        win32.send_mouse_button(name, down)
    else:
        win32.send_key(allowed[name], down)


MUTEX = "Local\\gamelab-player"  # one player at a time on this PC (`only_one`)
ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS = 5, 183
SYNCHRONIZE = 0x00100000


def only_one(name: str = MUTEX):
    """A named mutex held for as long as this process runs, so only one player runs on the PC: its handle, or None if
    another player holds it (localization.service.only_one's way; an elevated player's is refused to one not
    elevated, which says as much)."""
    if sys.platform != "win32":
        return True
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k32.CreateMutexW(None, False, name)
    error = ctypes.get_last_error()
    if not handle:
        if error == ERROR_ACCESS_DENIED:
            return None
        raise ctypes.WinError(error)
    if error == ERROR_ALREADY_EXISTS:
        k32.CloseHandle(handle)
        return None
    return handle


def running(name: str | None = None) -> bool:
    """Whether a player holds its mutex now (`player --elevate`, before its UAC prompt): asked of the mutex, which Windows
    lets go however the player ended, not of PLAYER_INFO, which one closed or killed leaves behind with a pid Windows
    may give again. An elevated player's is refused to one not elevated: running too."""
    if sys.platform != "win32":
        return False
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenMutexW.restype = wintypes.HANDLE
    k32.OpenMutexW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k32.OpenMutexW(SYNCHRONIZE, False, name or MUTEX)
    if handle:
        k32.CloseHandle(handle)
        return True
    return ctypes.get_last_error() == ERROR_ACCESS_DENIED


def _let_go(handle) -> None:
    """A mutex `only_one` gave, let go as `serve` ends."""
    if sys.platform == "win32" and handle not in (None, True):
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle(handle)


def _log(msg: str) -> None:
    """A line in the player's log (paths.PLAYER_LOG)."""
    with open(PLAYER_LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def _pid_running() -> str:
    """The running player's pid as it wrote it (PLAYER_INFO), for its log; '?' if it can't be read."""
    try:
        return str(json.loads(PLAYER_INFO.read_text(encoding="utf-8"))["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return "?"


def _rotate_log(limit: int = LOG_MAX_BYTES) -> None:
    """Past `limit` bytes the log is moved to player.log.1, replacing the one before, and a new one starts
    (only when the player starts, so a log is never moved while it's written)."""
    try:
        if PLAYER_LOG.stat().st_size > limit:
            PLAYER_LOG.replace(PLAYER_LOG.with_name(PLAYER_LOG.name + ".1"))
    except OSError:
        pass  # no log yet, or it can't be moved now: it goes on


def _read_plan(path) -> dict:
    """A claimed plan's JSON, read again every 5 ms for up to READ_RETRY_S while Windows refuses it (PermissionError:
    another program has the file open); raised past that."""
    deadline = time.monotonic() + READ_RETRY_S
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.005)


def _cut_already(plan: dict) -> str | None:
    """Why a plan that would act on the game's window before its first wait (`focus`: the game brought to the front;
    `window_client`: resized) is cut before it began, so Player.run answers it with nothing done (None: it goes on), as
    its first wait would find it (`cut`): its cancel file ("cancelled": client.cancel, client.cut_running, the agent's
    hard stop's cut and `stop-player`'s, the leash's), or lab/STOP (STOPPED: `stop-player`, the agent's hold of the
    player). Its cancel file, and a splice come for it (never taken), are deleted as at a plan's end. That wait came
    after the resize and the focus: one claimed as the hard stop cut it pulled the game in front of the console `ctl
    stop --now` was typed in, then stopped with no key sent (the reviews of S1S-ld). Any other plan is cut at its first
    wait as before, nothing done to the game before it: the Lie Detector's kinds and her retreat's moves, sent with
    no focus, never come here."""
    if not (plan.get("focus") or plan.get("window_client")):
        return None
    plan_id = plan.get("id")
    if plan_id is not None and (INBOX / f"{plan_id}.cancel").exists():
        why = "cancelled"
    elif STOP.exists():
        why = STOPPED
    else:
        return None
    if plan_id is not None:
        _remove(INBOX / f"{plan_id}.cancel")
        _remove(INBOX / f"{plan_id}.splice")
    return why


def _remove(path) -> None:
    """A file of the inbox deleted if it's there; one Windows won't let go of now (another program has it open) is
    left, and what Player.run does after it is done all the same (client.wait deletes a cancel file left over, the
    player's next start any other)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _answer(path, result: dict) -> str:
    """Write a plan's result to the outbox (atomically) in place of the plan file at `path`; returns
    the plan id."""
    # Output names come from the sanitized file name, never from the plan's contents.
    plan_id = "".join(ch for ch in path.stem if ch.isalnum() or ch in "-_")[:64] or "plan"
    path.unlink(missing_ok=True)
    tmp = OUTBOX / f"{plan_id}.tmp"
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(OUTBOX / f"{plan_id}.json")
    return plan_id


def serve() -> None:
    """The player: take plans from the inbox in name order and answer each, until STOP, 24 idle hours (not counting
    a Lie Detector's recording, at most lie_recorder.CAP_S) or a Lie Detector dealt with. From a Lie Detector's
    sight it refuses every plan (Player.run: the alarm Event) but the three kinds alarm_refusal lets through (her
    retreat's moves; the Lie Detector cursor's board move or Violetta answer click; the pass's OK), those only for her
    window (alarm.retreat_window_s, by the form seen first: 9 s from the mini-game's notice, 14 from the countdown's
    box, 27 from the quiz's warning, none from a test) and until a test is on screen, then nothing at all, while the
    watchdog records it; and it stops once a person has cleared the alarm and the screen has been clear since
    (Watchdog.cleared): plans are taken again only by a player started again, which takes the user's UAC click, as
    when it shut down at the alarm, or the agent's Keeper's start of it (no prompt). It won't start with the alarm
    up, takes no plan before the watchdog's first look at the game, and stops if the watchdog does."""
    for d in (LAB, INBOX, OUTBOX):
        d.mkdir(parents=True, exist_ok=True)
    held = only_one(MUTEX)
    if held is None:
        _log(f"refusing to start: another player is running (pid {_pid_running()}); `python -m gamelab stop-player` "
             "stops it")
        return
    try:
        _serve_held()
    finally:
        _let_go(held)


def _serve_held() -> None:
    """serve, its mutex held (see serve)."""
    _rotate_log()
    agent = os.environ.get(AGENT_ENV)  # (started by the agent: its process handle, the leash's below)
    if agent is None:  # (the agent's player keeps a STOP it finds: one touched since the agent deleted the one before)
        STOP.unlink(missing_ok=True)
    if alarm_up():
        _log("refusing to start: a Lie Detector alarm hasn't been cleared (python -m gamelab clear-alarm)")
        return
    for stale in [*INBOX.glob("*.json"), *INBOX.glob("*.cancel"), *INBOX.glob("*.running"), *INBOX.glob("*.splice"),
                  *INBOX.glob("*.spliced")]:  # left over
        stale.unlink()
    cfg = config.load(CONFIG, (c.name for c in COMBOS))
    alarm = Alarm()
    # (never onto config.toml's [hotkeys] and [control] keys either: reserved; the S3 STOP hotkey takes their place)
    unsafe = (*ALARM_UNSAFE, *(k.name for k in getattr(cfg, "hotkeys", {}).values()),
              *(k.name for k in (getattr(cfg, "abort", None), getattr(cfg, "slow_mode", None)) if k is not None))
    player = Player(allowed_keys(cfg.keys), cfg.game_window_title, alarm, keys=cfg.keys, keys_file=ALARM_KEYS,
                    unsafe=unsafe)
    win32.enable_dpi_awareness()
    from . import notify
    pusher = notify.Pusher.from_lab(log=_log)  # the phone's alerts (lab/bark.json, lab/smtp.json, read at each push)
    watchdog = Watchdog(cfg.game_window_title, alarm, pusher=pusher)
    watchdog.start()
    if agent is not None:  # (started by the agent: leashed to it)
        try:
            _leash(int(agent))
        except ValueError:
            _log(f"{AGENT_ENV}={agent!r} isn't a handle: no leash to the agent")
    player.allowance()  # (the alarm keys file read and said now, for the line below: whose keys her moves are on)
    windows = ", ".join(f"{retreat_window_s(form):g} s after the {form}" for form in
                        ("mini-game notice", "countdown box", "quiz warning"))
    _log(f"player started; {len(player.allowed)} keys and the mouse buttons allowed; watching for the Lie Detector "
         f"(with it seen: her retreat's moves, and the Lie Detector cursor's two forms and the pass's OK, until her "
         f"window's end ({windows}; none after a test seen first) or a test on screen, then nothing; no pet food; her "
         "keys for her moves "
         + ("config.toml's" if player.alarm_keys.used is None else f"{ALARM_KEYS.name}'s, as followed") + ", and "
         f"{ALARM_KEYS.name}'s whenever it changes); "
         + ("critical alerts to the phone through Bark" if notify.load_bark() is not None else
            "no Bark alerts yet (no lab/bark.json: `python -m gamelab notify --setup-bark KEY`)")
         + ("; texts through the mail" if notify.load_mail() is not None else "; no texts"))
    _telemetry()
    idle_since = time.monotonic()
    try:  # what it can do (control.client.can_splice), while it runs
        PLAYER_INFO.write_text(json.dumps({"splice": SPLICE, "pid": os.getpid(), "started": time.time()}),
                               encoding="utf-8")
    except Exception as e:  # (it plays plans all the same: the navigator cuts and sends again instead of splicing)
        _log(f"couldn't write {PLAYER_INFO.name}: {e} (plans are cut and sent again, not spliced)")
    try:
        _serve(player, watchdog, idle_since)
    finally:
        try:
            PLAYER_INFO.unlink(missing_ok=True)
        except Exception as e:
            _log(f"couldn't remove {PLAYER_INFO.name}: {e}")
        telemetry.stop()  # (what's waiting written, its file closed)


LEASH_ROUNDS = 10  # the leash's listings of the inbox at most (as control.client.cut_running's CUT_ROUNDS)


def _leash(handle: int, wait=None) -> threading.Thread:
    """The player's leash to the agent that started it (AGENT_ENV: the agent's process handle, inherited): a daemon
    thread, player-leash, that waits on it; once the agent is gone, however it went, it says so, cuts every plan the
    player plays or is yet to take (a `.cancel` beside each in the inbox: read before its next key, and its `finally`
    lets go of what it held) and touches STOP, so the player stops as at `stop-player` and logs "player stopped". The
    plans waiting are listed before those playing, and the inbox again once their cancel files are made, until it shows
    none not cut yet (LEASH_ROUNDS at most), as control.client.cut_running does: a plan the serve loop took between the
    two listings (its .json, then its .running) had been in neither, and a splice that took over as the cancel files
    were made (its own .running new) had played whole. The player's Job isn't killed with the agent (its `finally`
    would be skipped with keys held, and nobody left to let go of them). `wait(handle)`: True once the agent is gone
    (by default WaitForSingleObject, no time limit); False: it can't be waited on, said, and the player runs on
    unleashed."""
    def run() -> None:
        if not (wait or _gone)(handle):
            _log(f"the agent's handle ({handle}) can't be waited on: no leash to the agent")
            return
        _log("the agent has gone: stopping")
        cut: set[str] = set()
        for _ in range(LEASH_ROUNDS):
            found = {path.stem for path in [*INBOX.glob("*.json"), *INBOX.glob("*.running")]} - cut
            if not found:
                break
            for stem in sorted(found):
                try:
                    (INBOX / f"{stem}.cancel").touch()
                except OSError:
                    pass
            cut |= found
        STOP.touch()
    thread = threading.Thread(target=run, name="player-leash", daemon=True)
    thread.start()
    return thread


def _gone(handle: int) -> bool:
    """Whether the process `handle` is to has ended, waited for with no time limit (False: it can't be waited on)."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    return k32.WaitForSingleObject(handle, 0xFFFFFFFF) == 0  # (INFINITE; WAIT_OBJECT_0)


def _telemetry() -> None:
    """The player's own telemetry file, from 2026-11-17 (<time>-player.jsonl in telemetry.FOLDER): its `session` record,
    then once a minute its garbage collections and its process's CPU, memory, threads and handles (`gc` and `proc`:
    gcstats.report_every), so the elevated process's share of the PC is in the same records as the other processes'.
    Making the file first deletes the folder's oldest files past telemetry.KEEP_BYTES, any process's, as every run's
    does (telemetry.record_to: prune). Telemetry never stops the player: a file that can't be made is said in its log,
    and it plays all the same."""
    try:
        path = telemetry.record_to("player", telemetry.FOLDER)
        if path is None:  # (record_to said why)
            _log("no telemetry: its file couldn't be made")
            return
        telemetry.emit("session", command="player", mode="live")
        gcstats.report_every(telemetry.emit, when=telemetry.to_file)
        _log(f"telemetry: {path} (its garbage collections, CPU and memory once a minute)")
    except Exception as e:
        _log(f"no telemetry: {type(e).__name__}: {e}")


def _serve(player: "Player", watchdog: "Watchdog", idle_since: float) -> None:
    """serve's loop, until it stops (see serve)."""
    alarm = player.alarm
    with win32.precise_timers():
        while not STOP.exists() and not watchdog.cleared.is_set() and time.monotonic() - idle_since < IDLE_LIMIT_S:
            if watchdog.recording is not None or watchdog.test_ended is not None:  # a Lie Detector's recording goes
                # on to its end, idle or not, and its cycle after its test's end (its folder saying so) up to the cap
                idle_since = time.monotonic()
            if not watchdog.is_alive():  # (it can't take a picture: mss refused) nothing would see a Lie Detector
                _log("the Lie Detector watch has stopped: stopping, as nothing would see one")
                break
            plans = sorted(INBOX.glob("*.json"))
            # No plan before the watchdog's first look: a Lie Detector on screen as the player starts (started again
            # with the Truth Booth up) is seen before any key, not up to a look and its 70 ms later.
            if not plans or not watchdog.looked.is_set():
                time.sleep(0.01)  # idle: look for plans every 10 ms
                continue
            path = plans[0]
            running = path.with_suffix(".running")
            try:
                path.replace(running)  # claimed: from now on the client can't withdraw it, only cancel it
            except OSError:
                continue  # withdrawn just now
            taken = time.perf_counter()  # (its result's `clock`: Player.run)
            try:
                plan = _read_plan(running)
                plan["id"] = "".join(ch for ch in path.stem if ch.isalnum() or ch in "-_")[:64] or "plan"
                plan["taken"] = taken
                result = player.run(plan)
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
            if (last := result.pop("id", None)) is not None:  # spliced: the last plan's result, under its own id
                running = INBOX / f"{last}.running"
            try:
                plan_id = _answer(running, result)
                _log(f"ran {plan_id}: {result.get('error') or 'ok'}")
            except OSError as e:
                _log(f"couldn't answer {path.stem}: {e}")
                running.unlink(missing_ok=True)
            idle_since = time.monotonic()
    watchdog.stopped.set()
    # Let the watchdog finish writing the alarm, paging and its recording: it's a background thread, and exiting at
    # once killed it mid-write once (no ALARM.json, an empty screenshot).
    watchdog.join(timeout=30)
    if alarm.is_set():
        for path in INBOX.glob("*.json"):
            _answer(path, player._refused(LIE_DETECTOR_ERROR))
        _log("stopping after the Lie Detector, its alarm cleared: it takes plans again once it's started again (the "
             "agent's Keeper starts it, or with no agent `python -m gamelab player --elevate`)"
             if watchdog.cleared.is_set() else "stopping with the Lie Detector alarm up (locked)")
    _log("player stopped")
