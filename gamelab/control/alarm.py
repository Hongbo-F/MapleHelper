"""The Lie Detector alarm: once the player has seen it, gamelab refuses to run until a person has
answered it and cleared the alarm (the alarm file, paths.ALARM). Paging whoever is at the PC.
(Spotting it on screen: perception.lie_detector.) And the kinds of plan that still go while it's up, and for how long:
her retreat's window, by the form seen first (retreat_window_s).

The elevated key player loads this module: it imports nothing else of gamelab but paths.
"""

import json
import os
import subprocess
import threading
import time

import numpy as np
from PIL import Image

from ..paths import ALARM

BEEPS = 3         # alert sounds when paging ...
BEEP_GAP_S = 0.4  # ... this far apart
TOAST_NOT_SHOWN = "the PC's toast not shown"  # (`page`'s words when its notification can't be started, for its sender)
WRITE_RETRY_S = 0.5  # the alarm file's replace tried again for this long while a reader has it open (`_write`)
LIE_DETECTOR_ERROR = "Lie Detector on screen: all input stopped"  # the player's answer to a plan it refuses for it
# What's paged for each form the spotter knows (perception.lie_detector, by its names), each asking you to answer it
# yourself (owner question 34): the notice and the quiz's warning come before their test, so the page says how long.
PAGED = {
    "mini-game notice": ("MapleStory Lie Detector mini-game in 10 s",
                         "gamelab stopped the hunt (a hunt moves her to a safe place). Follow the figure with the "
                         "mouse yourself: gamelab sends no input once the board shows."),
    "mini-game": ("MapleStory Lie Detector mini-game on screen",
                  "gamelab stopped all input. Follow the figure with the mouse yourself."),
    "quiz warning": ("MapleStory image quiz in 30 s",
                     "gamelab stopped the hunt (a hunt moves her to a safe place). Click the matching images and "
                     "Confirm yourself."),
    "quiz": ("MapleStory image quiz on screen",
             "gamelab stopped all input. Click the matching images and Confirm yourself."),
    # The Violetta countdown's box at the right (perception.lie_detector.COUNTDOWN_BOX, the form seen first: the
    # player's watchdog tells it from its window), 15 s before the window (owner question 39)
    "countdown box": ("MapleStory Lie Detector in 15 s",
                      "gamelab stopped the hunt (a hunt moves her to a safe place). Answer it in the game yourself."),
}
PAGE = ("MapleStory Lie Detector on screen", "gamelab stopped all input. Answer it in the game yourself.")

# What still goes with the alarm up, named by a plan's `kind` (control.client.send), each only as its kind says
# (control.player.alarm_refusal), and only until her retreat's window is over (retreat_window_s) or the test is on
# screen; every other plan is refused, as before. The user, 2026-10-24: "just stop any in-progress hunt when this
# happens", and "On a lie detector you should move to a safe place, within 10s"; and 2026-11-16 (decision 1, which
# supersedes 2026-10-24's "don't block pet feeding"): she retreats while the countdown runs, every input stops when it
# runs out or the test shows, and no pet food under the alarm.
RETREAT = "retreat"    # her moves to a safe place (behavior.retreat), until her window's end (retreat_window_s)
LIE_CURSOR = "lie_cursor"  # one mouse move inside the board, or one click on a Violetta answer button
LIE_OK = "lie_ok"  # one click on the pass's dialog's OK button and nothing else (control.violetta_live)
PLAN_KINDS = (RETREAT, LIE_CURSOR, LIE_OK)
# Client-pixel bounds of the mini-game's board (perception.lie_target.BOARD_AT_NATIVE, which the elevated player's
# dependencies don't import). A move-only lie_cursor plan may move only here; it can't point at other game controls.
LIE_CURSOR_BOX = (308, 180, 1058, 680)
# Client-pixel bounds of the Violetta game's four answer buttons (perception.violetta.BUTTON_AT). A lie_cursor click
# may land only inside one of these, never between them or on any other control.
LIE_ANSWER_BOXES = ((479, 487, 576, 522), (583, 487, 680, 522),
                    (687, 487, 784, 522), (791, 487, 888, 522))
# Client-pixel bounds of the OK button of the Lie Detector's "You have successfully passed" dialog (perception.violetta:
# its template at (560, 325) on every passed game's frames, the button 762-807 x 423-437, a few px around it). A lie_ok
# plan clicks only here: never the Violetta game's answer buttons or anything else.
LIE_OK_BOX = (758, 419, 812, 442)
LIE_CLICK_DOWN_MS = (1, 1500)  # the button pressed this long after the plan's start (its pointer's trail first) ...
LIE_CLICK_HOLD_MS = (30, 300)  # ... and let go this long after

# Her retreat's window (decision 1, 2026-11-16): from the sighting until the countdown of the form seen first is
# WINDOW_MARGIN_S from running out, by the warning's lead: how long it shows before its test, measured on the 33 alarm
# clips of 2026-10-26 to 11-05 (lab/alarm_clips, from the warning's first frame to its test's): the mini-game's notice
# 9.98-10.09 s before the board (18 clips), the Violetta countdown's box 14.96-15.07 s before its window (13), the image
# quiz's warning 30.00 and 30.06 s before the quiz (2). By perception.lie_detector's names (WARNINGS), the box told from
# the window. A test seen first (the board, the countdown's window, the quiz, the Truth Booth) or no form known: none.
WARNING_LEAD_S = {"mini-game notice": 10.0, "countdown box": 15.0, "quiz warning": 30.0}
WINDOW_MARGIN_S = 1.0  # the user's margin (2026-11-16): her moves stop this long before the test is due
# ... and less how late the player may see the warning: the quiz's moves about the screen (three places on three days),
# so it's seen by the whole frame's look alone, every WHOLE_EVERY-th (2 s; 1.39 and 1.52 s late on its two clips), or
# more when those looks are further apart (the player's watchdog's own measure: retreat_window_s's `seen_late_s`). The
# notice and the box always showed at their places, which every look checks.
SEEN_LATE_S = {"quiz warning": 2.0}


def retreat_window_s(seen_first: str | None, seen_late_s: float = 0.0) -> float:
    """How long from the sighting the player takes her retreat's moves when `seen_first` was the form seen first (by
    perception.lie_detector's names, the countdown's box "countdown box"): its lead, less WINDOW_MARGIN_S and how late
    it may be seen (SEEN_LATE_S, or `seen_late_s` when that's more: the player's watchdog's, the time since its look of
    the whole frame before the sighting): 9 s for the notice, 14 for the box, 27 for the quiz's warning; 0 for a test
    seen first or a form not known (None)."""
    lead = WARNING_LEAD_S.get(seen_first)
    late = max(SEEN_LATE_S.get(seen_first, 0.0), seen_late_s)
    return 0.0 if lead is None else max(0.0, lead - WINDOW_MARGIN_S - late)


def retreat_over(seen_first: str | None, window_s: float) -> str:
    """Why the player takes no more of her retreat's moves, its window (`window_s` s from the sighting, `seen_first`
    the form seen first) over: its words (control.player.alarm_refusal's) once it ran out ("... are over"), or why it
    had none (a test seen first; a warning seen when how long it had been up wasn't known; no form known)."""
    if window_s > 0:
        return f"her retreat's {window_s:g} s after the {seen_first or 'Lie Detector'} are over"
    if seen_first is None:
        return "the form the Lie Detector was first seen as isn't known: no retreat"
    if seen_first in WARNING_LEAD_S:
        return f"no retreat after the {seen_first}: how long it had been up when it was seen isn't known"
    return f"the {seen_first} was seen first: no retreat"


# Her keys for her retreat's moves, as the running commands follow them (the user, 2026-10-28: "Follow them", her moves'
# keys moved in the game; behavior.keycheck, control.keymap): the elevated player, which reads config.toml once at its
# start, learns them from paths.ALARM_KEYS, a file of key names alone that it reads again whenever it changes
# (`alarm_keys`). Only these fields: her moves and her pet food, by whatever keys they're on. The player takes no pet
# food with the alarm up since 2026-11-16, but the file keeps its field until S4 deletes it (owner question 40:
# keymap.publish writes it, and a file with an unknown field is left out).
ALARM_FIELDS = ("left", "right", "jump", "up", "down", "pet_food")
# Keys none of them is followed onto (control.keymap) nor taken from the file: Esc (it closes or opens the game's windows)
# and the backslash (the KEY BINDINGS window); Enter, Tab and Backspace (a form's: the image quiz has its Confirm, the
# keypad quiz its numbers to type); the digits (the Violetta quiz's buttons are 1 to 4, the keypad's numbers): with the
# alarm up a retreat's move or a pet food tap must never answer the Lie Detector. (The reserved keys too, config.toml
# [hotkeys] and [control]: the player and control.keymap add them; the S3 STOP hotkey takes this slot.)
ALARM_UNSAFE = ("esc", "\\", "enter", "tab", "backspace", *"0123456789")
ALARM_MOVES = ("left", "right", "jump", "up", "down")


def alarm_keys_problem(names: dict, unsafe=ALARM_UNSAFE) -> str | None:
    """Why key names `names` (ALARM_FIELDS -> a key name, or None: not bound) can't be the alarm's allowance (None: they
    can): a field not one of ALARM_FIELDS, a name config.toml can't name (maplehelper.keys.KEY_CODES), one of `unsafe`,
    two of her moves on one key, her pet food on one of her moves' keys, or her arrows or jump on none (named None)."""
    from maplehelper.keys import KEY_CODES
    if not isinstance(names, dict) or (extra := set(names) - set(ALARM_FIELDS)):
        return f"not only her moves and pet food ({', '.join(sorted(map(str, extra)))})" if isinstance(names, dict) \
            else "not a table of her keys"
    for f, k in names.items():
        if k is None:
            continue
        if not isinstance(k, str) or k not in KEY_CODES:
            return f"{f} {k!r}: not a key config.toml can name"
        if k in unsafe:
            return f"{f} on {k!r}: a key not pressed with the alarm up"
    moves = [names.get(f) for f in ALARM_MOVES if names.get(f) is not None]
    if any(f in names and names[f] is None for f in ("left", "right", "jump")):
        return "her arrows or jump on no key"
    if len(set(moves)) != len(moves):
        return "two of her moves on one key"
    if names.get("pet_food") is not None and names["pet_food"] in moves:
        return "her pet food on one of her moves' keys"
    return None


class AlarmKeys:
    """Her moves' and pet food's keys for the plans that go with the alarm up (the player's: `current`): config.toml's
    (`base`, read at the player's start) with paths.ALARM_KEYS's over them, the file read again whenever it changes (its
    size or modification time). A file that can't be read, or doesn't hold only her keys as they can be
    (alarm_keys_problem: each a key config.toml can name, none of `unsafe`, her five moves on five keys, her pet food on
    none of those) is left out: config.toml's then, said once a change of it (`log`). What it holds can only move which
    keys her moves are on: the player lets through with the alarm up what it always did, her retreat's moves (for her
    window, retreat_window_s), by these keys; since 2026-11-16 no pet food (the field is kept, unused, until S4). One
    the file has on a key config.toml has for anything else of hers (her attack, Lucky Seven, potions, pick-up, chair,
    sit: what isn't let through with the alarm up) goes on no key with the alarm up, said (`clashed`): neither that key
    nor config.toml's own for it, as the game may have either on something else (the review of 2026-10-28: a remembered
    binding put back in the game without `keys --forget`, published again at a command's start, had her pet food on
    Ctrl, which the game had on ATTACK again)."""

    def __init__(self, base, path=None, unsafe=ALARM_UNSAFE, log=None):
        from ..paths import ALARM_KEYS
        self.base, self.path = base, ALARM_KEYS if path is None else path
        self.unsafe, self.log = tuple(unsafe), log or (lambda msg: None)
        self._stamp: tuple | None = None
        self._keys = base
        self.why: str | None = None   # why the file was left out (None: used, or not there)
        self.used: dict | None = None  # the file's keys in use (None: config.toml's)
        self.clashed: dict = {}        # the file's fields on a key config.toml has for another of hers: -> which

    def current(self):
        """Her keys as the alarm's allowance takes them now (a GameKeys; `base` if None)."""
        if self.base is None:
            return None
        try:
            st = self.path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            stamp = None
        except OSError as e:
            stamp = ("error", str(e))
        if stamp == self._stamp:
            return self._keys
        self._stamp = stamp
        keys, why, used, clashed = self.base, None, None, {}
        if stamp is not None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                names = data.get("keys") if isinstance(data, dict) else None
                why = alarm_keys_problem(names, self.unsafe)  # (the file's alone: only her keys, as they can be)
                if why is None:  # (... and with config.toml's where it gives none)
                    merged = {f: getattr(getattr(self.base, f, None), "name", None) for f in ALARM_FIELDS}
                    merged.update(names)
                    why = alarm_keys_problem(merged, self.unsafe)
                if why is None:
                    clashed = self._clashes(merged)
                    used = {**merged, **{f: None for f in clashed}}
                    keys = self._over({**names, **{f: None for f in clashed}})
            except (OSError, ValueError) as e:
                why = f"not read ({type(e).__name__})"
        if why is not None:
            self.log(f"her keys for the alarm: {self.path.name} left out ({why}): config.toml's")
        elif used is not None and (used != self.used or clashed != self.clashed):
            self.log(f"her keys for the alarm from {self.path.name}: " + ", ".join(
                f"{f} {used.get(f) or '-'}" for f in ALARM_FIELDS) + "".join(
                f"; {f} {merged[f]!r} is config.toml's {other}: not let through with the alarm up"
                for f, other in clashed.items()))
        self._keys, self.why, self.used, self.clashed = keys, why, used, clashed
        return keys

    def _clashes(self, merged: dict) -> dict:
        """The fields of `merged` (her alarm fields' keys) on a key `base` (config.toml's) has for another of hers that
        isn't one of ALARM_FIELDS: field -> that other's name."""
        import dataclasses
        others = {}
        for f in dataclasses.fields(self.base):
            k = getattr(self.base, f.name, None)
            if f.name not in ALARM_FIELDS and k is not None:
                others.setdefault(k.name, f.name)
        return {f: others[k] for f, k in merged.items() if k is not None and k in others}

    def _over(self, names: dict):
        """`base` with the file's keys in place of its own (a field it doesn't give: `base`'s)."""
        import dataclasses

        from maplehelper.keys import parse
        return dataclasses.replace(self.base, **{f: None if k is None else parse(k) for f, k in names.items()})


def raise_alarm(frame: np.ndarray | None, reason: str = "lie_detector", form: str | None = None,
                cause: str | None = None, seen_first: str | None = None, retreat_s: float | None = None,
                forms=None) -> dict:
    """Record the alarm (gamelab refuses to run until it's cleared) and page whoever is at the PC. An alarm that
    can't be written (the disk full) is still paged, and its error raised after that: it had raised before the
    paging, so then nobody was told. `at` is when (time.time(): her retreat's window counts from it); `form` the form
    seen (perception.lie_detector's name), recorded; `cause`, recorded: the watchdog's lie_recorder.UNKNOWN_CAUSE for
    the Truth Booth with no test seen before it (the rolling recorder saves the 5 minutes before it at once). The
    player's watchdog also gives `seen_first` (the form seen first, the countdown's box told from its window:
    "countdown box"), paged by it (PAGED; else by `form`), `retreat_s` (how many s from `at` the player takes her
    retreat's moves: 0, none) and `forms` (the forms seen in the cycle so far, the spotter's names), each recorded when
    given (`forms` as [form] when only `form` is); `watch --lie-detector` and the window fix give neither of the first
    two, and their readers take 0 (client.alarm_retreat)."""
    info = {"reason": reason, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "at": round(time.time(), 3)}
    if form is not None:
        info["form"] = form
    if seen_first is not None:
        info["seen_first"] = seen_first
    if retreat_s is not None:
        info["retreat_s"] = round(retreat_s, 3)
    if forms is not None or form is not None:
        info["forms"] = sorted(set(forms)) if forms is not None else [form]
    if cause is not None:
        info["cause"] = cause
    try:
        ALARM.parent.mkdir(parents=True, exist_ok=True)
        _write(info)  # first: everything else may fail
        if frame is not None:
            shot = ALARM.parent / f"lie_detector_{time.strftime('%H%M%S')}.png"
            try:
                Image.fromarray(frame).save(shot)
                info["screenshot"] = str(shot)
                _write(info)
            except OSError:
                pass
    finally:
        page(*PAGED.get(seen_first, PAGED.get(form, PAGE)))
    return info


def update_alarm(**fields) -> dict | None:
    """The alarm file, if it's there, rewritten with `fields` over what it holds (the player's watchdog: `forms`, a new
    form seen in the cycle, so whoever reads it sees the Truth Booth or the test come): what it holds now, or None if
    there's no alarm file, or one that can't be read as an alarm's (nothing written then)."""
    try:
        info = json.loads(ALARM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    info.update(fields)
    _write(info)
    return info


def clear_alarm() -> dict | None:
    """Remove the alarm (after a person has dealt with the Lie Detector); returns what it was."""
    info = alarm_info()
    ALARM.unlink(missing_ok=True)
    return info


def alarm_info() -> dict | None:
    """What the alarm says (reason, time, screenshot), or None if no alarm is up."""
    if not ALARM.exists():
        return None
    try:
        return json.loads(ALARM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"reason": "unknown"}


def page(title: str, text: str) -> str | None:
    """Get attention at the PC without taking focus from the game: alert sounds plus a Windows
    notification. (Paging a phone is done by whoever drives gamelab, e.g. Claude's push.) A notification that can't be
    started is gone, the sounds made all the same, nothing raised: Windows refusing its PowerShell (OSError), or words
    its command line can't carry (a NUL: subprocess's ValueError, which run G found raised out of it, its caller's
    notifier saying its send failed; the agent's page of a broken settings file escapes it: settings._printable). What
    it returns says so, for its sender's log (agent.ports.routed, the agent's own PC page, control.notify's): "the PC's
    toast not shown (<why>)"; None once its PowerShell is started (whether the toast shows then is that process's,
    unwatched). The review of 89a66f76 found the toast's failure said nowhere once it was caught here."""
    try:
        import winsound
        for _ in range(BEEPS):
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            time.sleep(BEEP_GAP_S)
    except Exception:
        pass
    toast = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
        "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
        "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        "$n = $t.GetElementsByTagName('text');"
        f"$n.Item(0).AppendChild($t.CreateTextNode('{_ps(title)}')) | Out-Null;"
        f"$n.Item(1).AppendChild($t.CreateTextNode('{_ps(text)}')) | Out-Null;"
        "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($t))"
    )
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", toast],
                         creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, ValueError) as e:  # (no notification: the sounds were made, its sender says it)
        return f"{TOAST_NOT_SHOWN} ({type(e).__name__}: {e})"
    return None


def keep_recent(seconds: float, name: str) -> str:
    """Have the rolling recorder save its last `seconds` (control.rolling.ask: lab/recent/<time>-<name>/), as
    `save-recent` does, for a stop whose screen nobody has seen yet (gamelab.agent's Supervisor.run_once): what came of
    it, said for the log (its folder, or why nothing was saved). Never raises. (Imported only when it's asked: the
    player loads this module.)"""
    try:
        from . import rolling
        out = rolling.ask(seconds, name)
    except Exception as e:  # (no recorder running, or it didn't answer)
        return f"the recording not saved ({type(e).__name__}: {e})"
    if "error" in out:
        return f"the recording not saved: {out['error']}"
    return f"the recording's last {out.get('seconds', seconds):g} s saved: {out.get('folder')}"


def keep_recent_after(delay: float, seconds: float, name: str, then) -> None:
    """`keep_recent` `delay` s from now, beside whoever asks (a thread: a hunt doesn't wait for the recorder), what came of
    it told to `then`."""
    def run():
        time.sleep(delay)
        then(keep_recent(seconds, name))
    threading.Thread(target=run, daemon=True, name="keep-recent").start()


def _write(info: dict) -> None:
    """The alarm file written whole or not at all: a file of its own, then put in its place (os.replace), so a reader
    (client.alarm_retreat, the agent) never takes half a file for one with no window; a read Windows refuses while
    it's put in place is a window not known yet there, not none. Windows refuses the replace while a reader has the
    file open (a few µs a read): tried again every 5 ms for up to WRITE_RETRY_S, raised past that; the file of its own
    is gone either way."""
    tmp = ALARM.with_name(f"{ALARM.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
        deadline = time.monotonic() + WRITE_RETRY_S
        while True:
            try:
                os.replace(tmp, ALARM)
                return
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)
    finally:
        tmp.unlink(missing_ok=True)


_QUOTES = "'\u2018\u2019\u201a\u201b"  # what PowerShell ends a single-quoted string at: ' and the curly ones


def _ps(s: str) -> str:
    """`s` quoted for a single-quoted PowerShell string: each of the characters PowerShell takes for a single quote
    (the apostrophe, and U+2018 to U+201B: a pasted smart one) doubled, which PowerShell reads as that one character.
    (With the apostrophe alone doubled, a curly one in a page's words ended its string there: a value of
    lab/settings.toml repeated in the agent's page of it, the toast's script no longer parsed and no notification
    showed, and a crafted one could have run what followed it: the review of S1X-settings.)"""
    return "".join(c + c if c in _QUOTES else c for c in s)
