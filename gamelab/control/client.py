"""Talking to the elevated key player (control.player) through files: a plan goes into the inbox
(paths.INBOX) as JSON, and the player answers in the outbox (paths.OUTBOX), with any frames it
recorded beside the answer. Submit a plan and wait for its result, or send it, watch for it to be
done and cut it short, or (a player that takes them: can_splice) hand it a plan that takes over from the running one at
a moment of its own, the keys held then kept held (`splice`: the navigator's plans replanned as she goes,
control.navigator.REPLAN). No plan goes out while the Lie Detector alarm is up (control.alarm), but the three kinds the
player still takes then, for her retreat's window (alarm.PLAN_KINDS: her retreat's moves, the mini-game/Violetta
cursor and the pass's OK click), sent with their `kind`; no pet food since 2026-11-16. Her window: `alarm_retreat`
(the alarm file's), or a refusal's (LieDetectorAlarm.alarm: the player's, which can come before the file).

Every plan the player played is recorded as its result is read (from 2026-11-17: telemetry's `plan`, `wait`), from the
time it was handed over (`asked`, written into the plan) to the player's own times in its result (`clock`: when it took
the plan, started its clock and sent its first key), all on time.perf_counter, the PC's clock and not a process's own.
The Lie Detector's plans (alarm.LIE_CURSOR, LIE_OK) go as they are, with no record.

The agent's hard stop (`ctl stop --now`, `stop-player`, a lab/STOP it didn't write: gamelab.agent's Supervisor) shuts
this process's gate before its cut (`stop_all`): from then until `ctl resume` (`resume_all`) every send, submit and
splice is refused here (HardStopped), whatever asks (a hunt's start reads, a retreat, a park, her pet's food, the Lie
Detector's kinds too: owner question 73). A plan's check and its file's write are one under the gate's lock, as its
shutting is, so the cut that follows it finds every plan handed over before it; what brings the game forward without a
plan has its check and its act one step too (`while_open`: the perception client's, the window fix's, a hunt's start's
restore of a minimized game), the act outside the lock, which a window not answering would hold: none begins once the
gate is shut, and one already under way is waited for by the shutting (ACT_WAIT_S at most), so none comes after it but
one still under way past that (a window not answering), which the shutting says for the agent's log (the game may yet
come to the front).

A plan asks the player to bring the game to the front first (`focus`, `send`'s default) only while this process's gate
lets it (window.front_refused with `plan`: in the agent's process its loop's, gamelab.agent's Supervisor.front_refused:
never while a hunt's segment runs, whose looks bring the game back once nobody is at the keyboard or mouse, nor after a
hunt taken over, until `ctl hunt`; the owner's answer 2 of 2026-11-19). A plan held back so that the player refuses for
another window in front (NOT_IN_FRONT_ERROR: nothing of it sent) is GameBehind, a LookLost too: her hunt stands still
until her looks bring the game back, where a PlayerError had ended it.
"""

import json
import os
import threading
import time
import uuid

import numpy as np

from .. import telemetry, window
from ..paths import ALARM, INBOX, OUTBOX, PLAYER_INFO, PLAYER_LOG
from ..perception.framecheck import LookLost, Problem
from .alarm import LIE_CURSOR, LIE_DETECTOR_ERROR, LIE_OK, PLAN_KINDS, RETREAT

POLL_S = 0.01  # how often `wait` looks for the result
LIE_CLICK_DOWN_AT, LIE_CLICK_HOLD = 1000, 80  # pressed (its pointer's trail done by then) and held, ms
_KINDS: set[str] = set()  # plans sent with a kind, not answered yet: the alarm doesn't withdraw them (`wait`)
_HELD_BACK: set[str] = set()  # plans sent without the `focus` asked, the gate holding it back (`send`): not answered
# How the player's refusal of a plan with another window in front starts (control.player.Player.run); named apart from
# control.window_size's and agent.care's NOT_IN_FRONT, which are words of their own
NOT_IN_FRONT_ERROR = "game not in front"
_SENT: dict[str, dict] = {}  # plans handed over, not answered yet: what their `plan` record says of them (`_stamp`)
SPLICED = "spliced"  # a plan's result's problem when another took over from it (`splice`)
_SPLICES: dict[str, str] = {}  # a splice's plan id -> the plan it takes over from, until it's known taken or not (`taken`)
_NEVER: set[str] = set()       # splices the player never took (withdrawn: `cancel`, `taken`)
_INFO: dict = {"stamp": None, "can": False}  # can_splice's last read of paths.PLAYER_INFO, by its stamp


class PlayerError(RuntimeError):
    """The player refused or failed a plan, or never answered it."""


class LieDetectorAlarm(PlayerError):
    """The game's Lie Detector was seen; gamelab won't send input until the alarm is cleared. `alarm`: her retreat's
    window as the player's refusal carried it (control.player.Alarm.payload: `age`, `retreat_s`, `seen_first`,
    `closed`), the player's own clock, ahead of the alarm file; None when it carried none (the client's own check of
    the file, a player without it, a window not opened yet)."""

    def __init__(self, message: str = "", alarm: dict | None = None):
        super().__init__(message)
        self.alarm = alarm


class HardStopped(PlayerError):
    """A plan refused as it's handed over: the agent's hard stop holds every input until `ctl resume` (`stop_all`)."""


class GameBehind(PlayerError, LookLost):
    """A plan sent without the `focus` it asked for, this process's gate holding it back (window.front_refused: a hunt's
    segment running, its looks bring the game back), refused by the player with another window in front
    (NOT_IN_FRONT_ERROR): nothing of it was sent. A LookLost too (the game isn't as expected, its kind "window"), so her
    hunt stands still as for a look that failed (Hunt.run, Navigator.go: Senses.regain) where a PlayerError had ended
    it; a PlayerError to everything that took the refusal as one."""

    def __init__(self, error: str):
        PlayerError.__init__(self, error)
        self.problem = Problem("window", error)


# How long the hard stop (`stop_all`) waits at most for an act `while_open` let through before it to be done (the game
# brought forward with no wait: a few ms). One past it is a window not answering (BringWindowToTop, SetForegroundWindow
# and ShowWindow wait for the thread of the window they change): the hard stop goes on without it, and says so.
ACT_WAIT_S = 0.5


class _Gate:
    """The hard stop's gate (`stop_all`): who shut it (None: open), the lock its shutting and each plan's handing over
    (`send`, `splice`: the check and the file's write) take, and the acts `while_open` let through that are under way
    (`acting`), whose ends are told on `done` (the lock's condition)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = threading.Condition(self.lock)
        self.by: str | None = None
        self.acting = 0


_GATE = _Gate()


def stop_all(by: str) -> str | None:
    """The hard stop (`by`: who asked it) before its cut: every send, submit and splice of this process refused from
    now until `resume_all` (HardStopped). Taken under the lock a plan's handing over holds, so a plan being handed over
    is in the inbox before this returns, for the cut after it to find; the first asker's kept; no act of `while_open`
    begins from then on. Then one it let through before (the game brought forward) is waited for, ACT_WAIT_S at most,
    the lock let go meanwhile (a plan or an act asked then is refused at once), and this returns None as soon as none is
    under way. One still under way past ACT_WAIT_S (a window not answering) may yet bring the game forward after this
    has returned: it is said, the words returned for the caller's log."""
    with _GATE.lock:
        if _GATE.by is None:
            _GATE.by = by
        if _GATE.done.wait_for(lambda: _GATE.acting == 0, ACT_WAIT_S):
            return None
        n = _GATE.acting
    return (f"the hard stop ({by}) went on with {n} bring-forward{'s' if n != 1 else ''} of the game under way since "
            f"before it, not done in {ACT_WAIT_S:g} s (a window not answering?): the game may yet come to the front")


def resume_all() -> None:
    """The gate open again (`ctl resume`, the agent's end): plans handed over as before."""
    with _GATE.lock:
        _GATE.by = None


def stopped() -> str | None:
    """Why nothing is handed over now (the hard stop, by whom), or None while the gate is open."""
    by = _GATE.by
    return None if by is None else f"a hard stop ({by})"


def refuse_stopped() -> None:
    """HardStopped while the gate is shut (`stop_all`), else nothing: what isn't a plan (the game brought forward, a
    start's wait) asks it before it acts."""
    if (why := stopped()) is not None:
        raise HardStopped(f"{why}: nothing is sent until `ctl resume`")


def while_open(act) -> bool:
    """`act()` done only while the gate is open, its check and `act` one step: begun only if the gate is open as it's
    checked under the gate's lock, so none begins once the hard stop's `stop_all` has shut it, and counted as under way
    (`acting`) until it's done, which `stop_all` waits for (ACT_WAIT_S at most), so none comes after it has returned but
    one still under way past ACT_WAIT_S (a window not answering), which it says. True once done; False, not done, while
    the gate is shut. For what acts on the game and isn't a plan, with no wait in it: the perception client's
    bring-forward (localization.service.ServiceClient's `while_open`, which gamelab.__main__._perception hands it), the
    window fix's (control.window_size's) and a hunt's start's restore of a minimized game (gamelab.__main__.
    _game_geometry), each with its wait after it, its switch through this again (window.come_to_front). A check before
    it and the act after (`stopped`, then the act) let a hard stop come between them, the game brought in front of the
    console `ctl stop --now` was typed in after it had returned (the review of S1S-ld; the start's restore, the review
    of S1V-fixes). The act isn't done under the lock: a window not answering holds its call (BringWindowToTop,
    SetForegroundWindow, ShowWindow wait for its thread), and the hard stop, its cut and the agent's status had waited
    behind it (the review of S1T-ld)."""
    with _GATE.lock:
        if _GATE.by is not None:
            return False
        _GATE.acting += 1
    try:
        act()
    finally:
        with _GATE.lock:
            _GATE.acting -= 1
            _GATE.done.notify_all()
    return True


def check_alarm() -> None:
    """Raise LieDetectorAlarm while the Lie Detector alarm is up."""
    from .alarm import alarm_info
    if info := alarm_info():
        raise LieDetectorAlarm(f"Lie Detector seen at {info.get('time', '?')}")


def alarm_up() -> bool:
    """Whether the Lie Detector alarm is up (its file there: control.alarm)."""
    return ALARM.exists()


def alarm_age() -> float | None:
    """Seconds since the player saw the Lie Detector, by the alarm's `at` (alarm.raise_alarm; an alarm without one, by
    when its file was last written); None with no alarm up."""
    from .alarm import alarm_info
    try:
        written = os.stat(ALARM).st_mtime
    except OSError:
        return None
    at = (alarm_info() or {}).get("at")
    return max(0.0, time.time() - (at if isinstance(at, (int, float)) else written))


def alarm_retreat() -> tuple[float, float, str | None] | None:
    """Her retreat's window by the alarm file (alarm.raise_alarm, the player's watchdog): (s since the sighting, by its
    `at`, else when the file was last written, as `alarm_age`; `retreat_s`, how long from the sighting the player takes
    her retreat's moves, 0 if it has none or none that's positive: `watch --lie-detector` and the window fix write
    none; `seen_first`, the form seen first, or None). None with no alarm up (nor its file written yet), and with a
    file there that can't be read whole as an alarm's at this instant: its window isn't known yet, never one of 0 s
    (behavior.retreat's lie_detector_window looks again). Windows refuses a read while the watchdog puts a new file in
    the alarm's place (alarm._write's os.replace: at the sighting, and again with its screenshot), and alarm_info takes
    such a read for an alarm with nothing in it: 471 of 111,613 reads across two processes had a 9 s alarm as one with
    no window (the second review of C18)."""
    try:
        written = os.stat(ALARM).st_mtime
        info = json.loads(ALARM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict):
        return None
    at, window, seen_first = info.get("at"), info.get("retreat_s"), info.get("seen_first")
    age = max(0.0, time.time() - (at if isinstance(at, (int, float)) else written))
    window = float(window) if isinstance(window, (int, float)) and window > 0 else 0.0
    return age, window, seen_first if isinstance(seen_first, str) else None


def submit(events=(), *, fps=0, duration_ms=0, crop=None, scale=1, focus=True, lead_ms=100,
           name="plan", timeout=120, window_client=None, kind: str | None = None) -> dict:
    """Hand a plan to the running player and wait for the result (frames included if recorded). `window_client`:
    (width, height) to resize the game's client area to first (window.CLIENT_SIZES). `kind`: as `send`'s."""
    plan_id = send(events, fps=fps, duration_ms=duration_ms, crop=crop, scale=scale, focus=focus,
                   lead_ms=lead_ms, name=name, window_client=window_client, kind=kind)
    return wait(plan_id, timeout)


def send(events=(), *, fps=0, duration_ms=0, crop=None, scale=1, focus=True, lead_ms=100, name="plan",
         end_ms: int | None = None, window_client=None, kind: str | None = None) -> str:
    """Hand a plan to the running player without waiting; returns its id (for wait / cancel).
    `end_ms`: the plan lasts this long even after its last key (the next plan starts then). `kind`: one of
    alarm.PLAN_KINDS (her retreat's moves, the Lie Detector cursor, the pass's OK), which goes out with the Lie
    Detector alarm up too, for the player to take or refuse by what the kind allows and her window (player.
    alarm_refusal); any other plan is refused here then, and any other kind always (ValueError: `pet_food` among them,
    since 2026-11-16 no kind: her pet's food is a plan as any). Every plan is refused while the hard stop's gate is
    shut (HardStopped: `stop_all`), checked as it's written, under the gate's lock. `focus` (the game brought to the
    front by the player first) is asked only while this process's gate lets a plan ask it (window.front_refused with
    `plan`: the agent's, never while a hunt's segment runs; see the top): held back, the plan goes without it, and
    the player's refusal of it for another window in front is GameBehind (`wait`)."""
    asked = time.perf_counter()  # (its `plan` record's start: `_stamp`)
    if kind is None:
        check_alarm()
    elif kind not in PLAN_KINDS:
        raise ValueError(f"no plan kind {kind!r}; the kinds are {', '.join(PLAN_KINDS)}")
    INBOX.mkdir(parents=True, exist_ok=True)
    # Only what the player keeps of a plan's file name (player._answer): a name with a space in it ("pet food")
    # was answered as "petfood", and its result never found.
    plan_id = _plan_id(name)
    capture = {"fps": fps, "duration_ms": duration_ms, "scale": scale, "lead_ms": lead_ms}
    if crop:
        capture["crop"] = [int(v) for v in crop]
    # (her retreat's moves never bring the game forward: refused while another window is in front, control.player;
    # nor does a plan while this process's gate holds it back: window.front_refused, the agent's: a hunt's segment
    # running, a hunt taken over until `ctl hunt`; such a plan refused with the game behind is GameBehind: `wait`)
    held_back = focus and kind != RETREAT and window.front_refused(plan=True) is not None
    plan = {"events": [list(e) for e in events], "capture": capture,
            "focus": focus and kind != RETREAT and not held_back}
    if end_ms is not None:
        plan["end_ms"] = end_ms
    if window_client is not None:
        plan["window_client"] = [int(v) for v in window_client]
    if kind is not None:
        plan["kind"] = kind
    with _GATE.lock:  # (its check and its write in one: the hard stop's cut, after its gate, finds it)
        refuse_stopped()
        if kind is not None:
            _KINDS.add(plan_id)
        if held_back:
            _HELD_BACK.add(plan_id)
        _stamp(plan_id, plan, asked, name, kind, spliced=False)
        tmp = INBOX / f"{plan_id}.tmp"
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        tmp.replace(INBOX / f"{plan_id}.json")
    return plan_id


def move_lie_cursor(x: int, y: int, active, trail: list | None = None) -> bool:
    """Move to client pixel x, y through the elevated player while `active()` says the mini-game's round is still on.

    This is the move-only mouse plan allowed with the alarm up: no focus, click, key, capture or final wait. The player
    generates and plays the trail (window.move_cursor). Returns False when the round ends and the plan is cancelled.
    `trail`, a list: where the player's pointer went, [clock time (s), client x, client y] (its result's `trail`), as
    far as it went.
    """
    plan_id = send([[0, "mouse", x, y]], focus=False, lead_ms=0, name="lie_cursor", kind=LIE_CURSOR)
    try:
        while not done(plan_id):
            if not active():
                if cancel(plan_id):  # not picked up: withdrawn, and no result will come
                    return False
                got = wait(plan_id, timeout=5)  # already running: its result, whether it finished or was cancelled
                if trail is not None:
                    trail.extend(got.get("trail", []))
                return False
            time.sleep(POLL_S)
        result = wait(plan_id, timeout=5)
    except BaseException:
        cancel(plan_id)  # also withdraw it if the service is closing or the mover failed
        raise
    if trail is not None:
        trail.extend(result.get("trail", []))
    if result.get("problems") == ["cancelled"]:
        return False
    if not result.get("sent"):
        raise PlayerError(f"the Lie Detector cursor plan sent no movement: {result!r}")
    return True


def _lie_click_events(x: int, y: int) -> list:
    return [[0, "mouse", x, y], [LIE_CLICK_DOWN_AT, "lbutton", "down"],
            [LIE_CLICK_DOWN_AT + LIE_CLICK_HOLD, "lbutton", "up"]]


def _lie_click_result(result: dict, what: str) -> bool:
    if result.get("error"):
        raise PlayerError(f"{what} was refused: {result['error']}")
    clicked = [e[1:] for e in result.get("sent", [])][-2:] == [["lbutton", "down"], ["lbutton", "up"]]
    return clicked and not result.get("problems")


def click_lie_ok(x: int, y: int, timeout: float = 10.0) -> bool:
    """Click the Lie Detector's pass dialog's OK button at client pixel x, y through the elevated player (alarm.LIE_OK:
    a move there, the left button down at LIE_CLICK_DOWN_AT ms and up LIE_CLICK_HOLD ms later; the player refuses
    anything else, or a point off the button). Whether it was clicked."""
    plan_id = send(_lie_click_events(x, y), focus=False, lead_ms=0, name="lie_ok", kind=LIE_OK)
    return _lie_click_result(wait(plan_id, timeout=timeout), "the pass's OK click")


def click_lie_answer(x: int, y: int, active, timeout: float = 10.0) -> bool:
    """Click Violetta's answer button at client pixel x, y while `active()` says its answer window is still open.

    The elevated player takes only alarm.LIE_CURSOR's click form: one move and left click on an answer button. Returns
    False when the window closes first and the plan is withdrawn or cancelled; no focus, key, capture or final wait.
    """
    plan_id = send(_lie_click_events(x, y), focus=False, lead_ms=0, name="lie_answer", kind=LIE_CURSOR)
    try:
        while not done(plan_id):
            if not active():
                if cancel(plan_id):  # not picked up: withdrawn, and no result will come
                    return False
                result = wait(plan_id, timeout=5)  # already running: collect its result after cancellation
                return _lie_click_result(result, "the Violetta answer click")
            time.sleep(POLL_S)
        result = wait(plan_id, timeout=timeout)
    except BaseException:
        cancel(plan_id)  # also withdraw it if the service is closing or the clicker failed
        raise
    return _lie_click_result(result, "the Violetta answer click")


def _plan_id(name: str) -> str:
    """A new plan's id: the time, its name (only what the player keeps of a file's name: player._answer; cut so the id
    keeps its tail within the player's 64 characters) and a random tail of 32 bits. With 16, two plans of one name in
    one second came alike once in 65,536: the navigator's chain and its splice, both "flow" (the review of C18S)."""
    name = ("".join(ch for ch in name if ch.isalnum() or ch in "-_") or "plan")[:48]
    return f"{time.strftime('%H%M%S')}_{name}_{uuid.uuid4().hex[:8]}"


def _stamp(plan_id: str, plan: dict, asked: float, name: str, kind: str | None, spliced: bool) -> None:
    """When plan `plan_id` was handed over (`asked`: time.perf_counter() as `send` or `splice` was called), written into
    it for the player to hand back (its result's `clock`), and kept here with what its `plan` record says of it until
    its result is read (`wait`), or it's known never to come (withdrawn: `cancel`, `taken`, `splice`). The Lie
    Detector's plans (alarm.LIE_CURSOR, LIE_OK) go as they are, with no record."""
    if kind in (LIE_CURSOR, LIE_OK):
        return
    plan["asked"] = round(asked, 6)
    events = plan["events"]
    _SENT[plan_id] = {"asked": asked, "name": name, "kind": kind, "n": len(events),
                      "at_ms": events[0][0] if events else None, "lead_ms": plan["capture"]["lead_ms"],
                      "spliced": spliced}


def _record(plan_id: str, sent: dict, result: dict) -> None:
    """Plan `plan_id`'s `plan` telemetry record, its result read (`sent`: what `_stamp` kept of it). Only a plan the
    player played has one: its result has the player's times (`clock`: control.player.Player.run), which a refusal and
    a player started before 2026-11-17 don't. All are time.perf_counter readings, which subtract across processes (it's
    the PC's clock, QueryPerformanceCounter's, with no origin of a process's own), in ms:
    - handoff_ms: from `send` called to the player taking the plan's file (it looks at its inbox every 10 ms);
    - setup_ms: from then to its clock's start less its lead (Player.run's checks before that: the alarm, the window);
    - first_key_ms: from `send` called to its first key's SendInput (or mouse move) done; None if none went (cut short);
    - key_overhead_ms: first_key_ms less the plan's own wait for it (its lead_ms, its first event's ms), what the
      hand-off itself cost.
    A splice's (`spliced`) clock starts at its time on the running plan's (`splice`'s at_ms), so its setup_ms and
    key_overhead_ms aren't a hand-off's. A plan another took over from has `spliced` among its `problems`."""
    clock = result.get("clock")
    if not isinstance(clock, dict) or not telemetry.recording():
        return

    def ms(a, b) -> float | None:
        number = (int, float)
        return round((a - b) * 1000, 3) if isinstance(a, number) and isinstance(b, number) else None

    asked, lead, at_ms = sent["asked"], sent["lead_ms"], sent["at_ms"]
    setup, first_key = ms(clock.get("t0"), clock.get("taken")), ms(clock.get("first_key"), asked)
    telemetry.emit("plan", id=plan_id, name=sent["name"], kind=sent["kind"], n=sent["n"], at_ms=at_ms, lead_ms=lead,
                   handoff_ms=ms(clock.get("taken"), asked), setup_ms=None if setup is None else round(setup - lead, 3),
                   first_key_ms=first_key,
                   key_overhead_ms=None if first_key is None else round(first_key - lead - (at_ms or 0), 3),
                   spliced=sent["spliced"], problems=result.get("problems", []))


def can_splice() -> bool:
    """Whether the running player takes splices (`splice`): it says so in paths.PLAYER_INFO as it starts (control.
    player.serve; it removes the file as it stops), and its process is still there. A player started before that code
    (its code is loaded once, and starting it again takes the user's UAC click) writes none: the navigator falls back
    to cutting the running plan and sending the next at once. Read again whenever the file changes (its stamp)."""
    try:
        st = os.stat(PLAYER_INFO)
    except OSError:
        _INFO.update(stamp=None, can=False)
        return False
    stamp = (st.st_mtime_ns, st.st_size)
    if _INFO["stamp"] != stamp:
        try:
            info = json.loads(PLAYER_INFO.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False  # (being written: asked again next time)
        _INFO.update(stamp=stamp, can=bool(info.get("splice")) and _alive(info.get("pid")))
    return _INFO["can"]


def player_up() -> bool:
    """Whether a player is running (paths.PLAYER_INFO's pid, written as it starts, removed as it stops)."""
    try:
        return _alive(json.loads(PLAYER_INFO.read_text(encoding="utf-8")).get("pid"))
    except (OSError, ValueError, AttributeError):
        return False


def _alive(pid) -> bool:
    """Whether process `pid` is still running (Windows: OpenProcess and its exit code, which an elevated process's
    gives too; elsewhere os.kill's probe; never Windows' os.kill, which ends a process)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def started(pid) -> int | None:
    """When process `pid` started (Windows' creation time), which tells it from a later one given its pid; None if it can't
    be told (agent.marker.alive, the agent's crash marker; agent.oldstack's orphan player)."""
    if os.name != "nt" or not isinstance(pid, int) or pid <= 0:
        return None
    import ctypes
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        made, *rest = [ctypes.c_ulonglong() for _ in range(4)]
        ok = k32.GetProcessTimes(handle, ctypes.byref(made), *(ctypes.byref(t) for t in rest))
        return made.value if ok else None
    finally:
        k32.CloseHandle(handle)


def splice(running_id: str, events=(), at_ms: int = 0, held=(), *, end_ms: int | None = None, name: str = "plan",
           kind: str | None = None) -> str:
    """Hand the player a plan that takes over from the running plan `running_id` at `at_ms` of that plan's own clock
    (its first key's time 0; at once if that's gone by when the player sees it): the running plan's keys from then on
    don't come, the keys it holds then that `held` (key names) doesn't have are let go and those `held` has that it
    doesn't are pressed, the new plan's events play from then on (a 'down' of a key held then is left out), and its
    `end_ms` is as `send`'s. Returns its id (for done / wait / cancel / splice). It goes into the inbox as
    `{running_id}.splice` (not a `*.json`, so the player never takes it as a plan of its own), replacing one not taken
    yet. The player answers the running plan with the problem SPLICED (and `spliced`: the new id, at_ms, how late it
    took it) and the new one as any. A splice the player never took (the running plan was over first: its result has
    no SPLICED) is withdrawn with `unsplice`. Refused with the Lie Detector alarm up as `send` is (`kind` as its), and
    while the hard stop's gate is shut as `send` is (HardStopped)."""
    asked = time.perf_counter()  # (its `plan` record's start: `_stamp`)
    if kind is None:
        check_alarm()
    elif kind not in PLAN_KINDS:
        raise ValueError(f"no plan kind {kind!r}; the kinds are {', '.join(PLAN_KINDS)}")
    INBOX.mkdir(parents=True, exist_ok=True)
    plan_id = _plan_id(name)
    if plan_id == running_id:  # (not the id of the plan it takes over from: the player drops such a splice)
        plan_id = _plan_id(name)
    plan = {"id": plan_id, "events": [list(e) for e in events], "at_ms": int(at_ms), "held": [str(k) for k in held],
            "capture": {"fps": 0, "duration_ms": 0, "scale": 1, "lead_ms": 0}, "focus": False}
    if end_ms is not None:
        plan["end_ms"] = end_ms
    if kind is not None:
        plan["kind"] = kind
    with _GATE.lock:  # (its check and its write in one, as `send`'s)
        refuse_stopped()
        if kind is not None:
            _KINDS.add(plan_id)
        _stamp(plan_id, plan, asked, name, kind, spliced=True)
        tmp = INBOX / f"{running_id}.splice.tmp"
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        tmp.replace(INBOX / f"{running_id}.splice")
    for child, parent in list(_SPLICES.items()):  # (one into the same plan not taken yet: replaced, never taken)
        if parent == running_id:
            del _SPLICES[child]
            _NEVER.add(child)
            _SENT.pop(child, None)
    _SPLICES[plan_id] = running_id
    return plan_id


def taken(plan_id: str) -> bool | None:
    """For a plan handed over with `splice`: whether the player took it (True), never will (False: the plan it was to
    take over from was over first, its result without SPLICED, and the splice is withdrawn; or it was withdrawn), or
    None while that isn't known yet (that plan still runs). The plan it takes over from has its result read here, once
    it's there (`wait`); a plan not sent by `splice` was taken."""
    parent = _SPLICES.get(plan_id)
    if parent is None:
        return plan_id not in _NEVER
    if not done(parent):
        return None
    del _SPLICES[plan_id]
    try:
        result = wait(parent, timeout=5)
    except PlayerError:
        result = {}
    if SPLICED in result.get("problems", ()) and result.get("spliced", {}).get("to") == plan_id:
        return True
    unsplice(parent)
    _NEVER.add(plan_id)
    _SENT.pop(plan_id, None)
    return False


def unsplice(running_id: str) -> bool:
    """Withdraw the splice into plan `running_id` if the player hasn't taken it (True: it never will; False: it took
    it, or there was none)."""
    try:
        (INBOX / f"{running_id}.splice").unlink()
        return True
    except FileNotFoundError:
        return False


def busy() -> bool:
    """Whether a plan is waiting for the player or being played (its file in the inbox, from this process or any
    other): keys of a plan sent now would come after it, or in the middle of what it does (control.window_size)."""
    return any(INBOX.glob("*.json")) or any(INBOX.glob("*.running"))


def done(plan_id: str) -> bool:
    """Whether the player has answered the plan (its result is waiting)."""
    return (OUTBOX / f"{plan_id}.json").exists()


def cancel(plan_id: str) -> bool:
    """Cut a plan short: if the player hasn't picked it up it's withdrawn (returns True: no result
    will come), else the player stops pressing and lets go of every key it holds (wait for its
    result as usual). A plan that is over already is left as it is: no cancel file is made for it. A splice the player
    hasn't taken yet is withdrawn and the plan it was to take over from, still running, is cut short (its result read by
    `taken`); one it has claimed is cut as a plan it took, the plan it was for with it, and one it never took (the plan
    it was for over first, or it claimed and dropped it unanswered) is withdrawn (`_cancel_claimed`)."""
    if plan_id in _NEVER:
        return True
    parent = _SPLICES.get(plan_id)
    if parent is not None and unsplice(parent):
        _NEVER.add(plan_id)  # (`taken` reads the result of the plan it was to take over from, cut short now)
        _SENT.pop(plan_id, None)
        cancel(parent)
        return True
    try:
        (INBOX / f"{plan_id}.json").unlink()  # the player renames plans it takes, so it's not started
        _KINDS.discard(plan_id)
        _HELD_BACK.discard(plan_id)
        _SENT.pop(plan_id, None)  # (withdrawn: no record)
        return True
    except FileNotFoundError:
        if parent is not None:  # (a splice `unsplice` was too late for)
            return _cancel_claimed(plan_id, parent)
        # It renames a plan to .running when it takes it, and deletes that only once its keys are let go
        # of: without it, the plan is over (a cancel made then was never read, and stayed in the inbox).
        if (INBOX / f"{plan_id}.running").exists():
            (INBOX / f"{plan_id}.cancel").touch()
        return False


# The player answers a plan by deleting its .running and then writing its result (player._answer): a splice seen in
# neither is looked at again for this long before it's taken for one never taken (`_cancel_claimed`).
ANSWER_GAP_S = 0.1
# A splice the player has claimed (`{parent}.spliced`) is read, retried for up to its READ_RETRY_S (0.5 s) while Windows
# refuses the file, and checked: `_cancel_claimed` follows the claim for up to this long to see what comes of it.
CLAIM_S = 2.0


def _cancel_claimed(plan_id: str, parent: str) -> bool:
    """`cancel` of splice `plan_id` (into plan `parent`) that `unsplice` was too late for: the player claimed it, or it
    deleted it never taken (the plan it was for over first: control.player's Player.run). Claimed, it's
    `{parent}.spliced` while the player reads and checks it, then its own .running until it's answered: its cancel file
    is made, which the player reads as the splice taken's or the plan playing's, unless it's answered already (False:
    wait for its result). Seen claimed, the cancel file of the plan it was for is made too, and the claim followed (for
    CLAIM_S at most) to what comes of it: taken or answered (False), or dropped unanswered (its file unreadable, its id
    a plan's there: the player stops the plan it was for then, player.SPLICE_DROPPED), which is one never taken (True,
    its cancel file taken away). Seen in none of these (for ANSWER_GAP_S), it was never taken and never will be:
    withdrawn, as `taken` withdraws one (True). Its cancel file had been made all the same, never read, and its False
    had the navigator's cut wait 120 s for a result that never came (the review of C18S, 2026-11-18), as one claimed
    then dropped had too, the plan it was for playing on (the review of C18S's fix); and made only once its .running
    was there, a cancel of one claimed had been lost, and the replanned chain played whole (the safety re-review of
    C17, 2026-11-17)."""
    cut = INBOX / f"{plan_id}.cancel"
    end = time.monotonic() + ANSWER_GAP_S
    claimed = None  # (when it was first seen claimed)
    while True:
        # (in the player's order: its claim, then its .running written before the claim goes, then its answer)
        if (INBOX / f"{plan_id}.running").exists():
            cut.touch()
            return False
        if done(plan_id):
            return False
        if (INBOX / f"{parent}.spliced").exists():
            if claimed is None:  # (cut whatever comes of it: the splice taken, the plan it was for)
                claimed = time.monotonic()
                cut.touch()
                (INBOX / f"{parent}.cancel").touch()
            if time.monotonic() - claimed >= CLAIM_S:
                return False  # (still claimed: its result waited for)
            end = time.monotonic() + ANSWER_GAP_S
        elif time.monotonic() >= end:
            break
        time.sleep(POLL_S)
    if claimed is not None:  # (dropped unanswered: never read)
        try:
            cut.unlink(missing_ok=True)
        except OSError:
            pass  # (the player's next start takes it away)
    _NEVER.add(plan_id)
    _SENT.pop(plan_id, None)
    return True


CUT_ROUNDS = 10  # cut_running's listings of the inbox at most (each but the last finding a plan not cut yet)


def cut_running() -> None:
    """Cut short whatever the player is playing or is yet to take, whoever sent it (a throw's key not pressed yet isn't
    pressed): each one's cancel file, read before its next key, its first's too (and what's spliced in with it). Asked
    by the agent in its own process (its Supervisor's `ctl stop` and hard stop, through its ports; its Keeper as it
    stops the player; its start, of an orphan player: agent.oldstack), and by `stop-player` and `ctl stop --now` from
    theirs (agent.ctl.stop_here). Never a plan withdrawn from here: its sender's `wait` would get no result for
    `timeout`. The plans waiting are listed before those playing, and the inbox again once their cancel files are made,
    until it shows none not cut yet: a plan the player took between the two listings (its .json, then its .running) had
    been in neither, and a splice that took over as the cancel files were made (its own .running new, the plan it took
    over from answered, that one's cancel file never read) had played whole (the review of C18S, 2026-11-18)."""
    cut: set[str] = set()
    for _ in range(CUT_ROUNDS):
        found = {path.stem for path in [*INBOX.glob("*.json"), *INBOX.glob("*.running")]} - cut
        if not found:
            return
        for stem in sorted(found):
            (INBOX / f"{stem}.cancel").touch()
        cut |= found


def wait(plan_id: str, timeout: float = 120) -> dict:
    """The result of a plan sent with `send` (frames included if recorded), recorded as it's read if the player played
    it (telemetry's `plan`: `_record`). One sent without its `focus`, the gate holding it back, that the player refused
    for another window in front raises GameBehind (a LookLost: her hunt stands still), the Lie Detector's alarm
    first."""
    plan_path = INBOX / f"{plan_id}.json"
    result_path = OUTBOX / f"{plan_id}.json"
    frames_path = OUTBOX / f"{plan_id}.npz"
    kind = plan_id in _KINDS  # sent with a kind: the player decides, the alarm up or not
    _KINDS.discard(plan_id)
    held_back = plan_id in _HELD_BACK  # sent without its focus, the gate holding it back (`send`)
    _HELD_BACK.discard(plan_id)
    sent = _SENT.pop(plan_id, None)  # (what its record says of it; dropped here too if no result comes)
    end = time.monotonic() + timeout
    while not result_path.exists():
        if plan_path.exists() and ALARM.exists() and not kind:  # not taken yet, and it would only be refused (or
            plan_path.unlink(missing_ok=True)                    # no player)
            check_alarm()
        if time.monotonic() > end:
            plan_path.unlink(missing_ok=True)
            raise PlayerError(f"no result after {timeout}s; is the player running? "
                              f"Start it with `python -m gamelab player --elevate` (log: {PLAYER_LOG})")
        time.sleep(POLL_S)
    result = _read_result(result_path)
    result_path.unlink(missing_ok=True)
    # The plan is over: a cancel the player didn't use up (it came as the plan ended) would stay for good.
    (INBOX / f"{plan_id}.cancel").unlink(missing_ok=True)
    if sent is not None:
        _record(plan_id, sent, result)
    if "error" in result:
        frames_path.unlink(missing_ok=True)
        error = str(result["error"])
        if not kind:
            check_alarm()
        if error.startswith(LIE_DETECTOR_ERROR):  # refused for it: its file not written yet, or a kind's refusal
            raise LieDetectorAlarm(error, alarm=result.get("alarm"))  # (her window as the player has it)
        if held_back and error.startswith(NOT_IN_FRONT_ERROR):  # (the game behind: her hunt stands still, its looks
            raise GameBehind(error)                             # bring the game back)
        raise PlayerError(error)
    if frames_path.exists():
        with np.load(frames_path) as data:
            result["frames"], result["times"] = data["frames"], data["times"]
        frames_path.unlink()
    return result


def _read_result(path, tries: int = 50) -> dict:
    """A result file, retried for up to ~1 s: just after the player moves it into place, Windows can
    still hold it locked (a sweep crashed on PermissionError reading one)."""
    for i in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, ValueError):
            if i == tries - 1:
                raise
            time.sleep(0.02)
