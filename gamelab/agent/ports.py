"""What the agent knows of the world outside a hunt, as ports: the game's window (`window`: present, minimized,
in_front, process, bring_forward), the Lie Detector alarm (`alarm.info`: its record, None while it isn't up), the key
player (`input`: up, cut_running, and lie_clicks), the clock (`clock`: monotonic, time, sleep), whoever is paged
(`notifier`: page, flush), the desktop (`desktop`: locked, keep_awake, input_age), and the Lie Detector's pass dialog
(`dialog.look`: the perception service's last look at it). The Supervisor (agent.supervisor) pages through
them, and the parker it runs (behavior.retreat.retreat_to_safety) asks them before it sends anything; the input's
`cut_running` and `lie_clicks`, the window's `process` (the park it wants kept for its next start on that game's
process alone) and `bring_forward` (a `ctl stop --quit`'s: the agent brings the game to the front itself once its gate
lets it; and, after a Lie Detector, a quit's, a restart's or a hunt's resume's look at its pass dialog) and the desktop
are the agent's loop's alone (a stop's cut; the desktop locked, the PC kept awake while she hunts; the agent's own Lie
Detector clicks, which a quit's quiet rule doesn't count as anyone's input). LivePorts are the live ones, for the game
window's title; the simulator's are sim.fakes.SimPorts (duck-typed: the simulator imports nothing of the agent for
them, and never runs the loop; it has no pass dialog, nor a port for one).

A page goes on a thread of its own (Notifier), so it never delays her moves: control.alarm.page beeps for about 1.2 s
before its toast. Every hunter the agent builds pages through it too (agent.build's `page`: her key check's, her stat
window's, her backpack's pushes and her vitals'), and so does its one PetCare (agent.care: her pet food's doubt).
`flush` waits for the pages so far, as an activity's end does before it goes on, and says whether each
was handed to its channels with none raising (none waiting, none failed since the last flush): a phone push or a text
goes on a thread of control.notify's own, which says its failure itself and raises nothing, so neither counts here.
Each kind of alert goes to the channels lab/settings.toml's [alerts] gives it (gamelab.settings.current, read at each
page: a change made while the agent runs is followed): "pc" the PC's beeps and toast (control.alarm.page), "phone" a
push (control.notify.phone: critical as the page is), "text" a mail to the user's text address (control.notify.mail);
a kind [alerts] doesn't know goes where a hunt's stop does (HUNT_STOP). A channel that fails is said, and the others
still go. The channels' senders are the ones there as the live ports are made (`routed`): a page their thread sends
after a test's end goes to that test's fake or refusal, never to the PC.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import fields
from typing import Protocol

from .. import settings, window
from ..control import alarm, client, notify

HUNT_STOP = "hunt_stop"  # (gamelab.settings.Alerts) a page's kind when its caller names none, or one it doesn't know
KINDS = frozenset(f.name for f in fields(settings.Alerts))  # the kinds of alert [alerts] knows
FRONT_WAIT_S = 3.0  # s the game is waited for to come to the front once the agent brings it there (`bring_forward`: a
                    # `ctl stop --quit`'s, as control.window_size.FRONT_WAIT_S for a press)
# (`dialog.look`) a state of the perception service's older than this says nothing of the pass dialog: not known (the
# service hands one every frame, or every feed.NOT_VISIBLE_S without the game; behavior.guard.STATE_AGE_S's 3 s)
DIALOG_AGE_S = 3.0


class WindowPort(Protocol):
    """The game's window: there, minimized, the window in front; None where it couldn't be told. `process` (the agent's
    loop's: Supervisor._mark, _start): the game's process, its pid and when Windows says it started (a game started
    again is another), None with no game window or where it couldn't be told; a port without it tells none.
    `bring_forward` (the agent's loop's alone, once its gate lets it: a `ctl stop --quit`'s or `run --restart`'s park or
    look at the Lie Detector's pass dialog, and her hunt's stop's for a quit, Supervisor._quit_front; a hunt's resume's
    look at that dialog, Supervisor._resume_front; and the agent's own look at it after a Lie Detector with nothing else
    waiting on it, Supervisor._idle_front): the game brought to the front, a minimized one restored; whether it's in
    front then. A port without it brings nothing forward."""

    def present(self) -> bool | None: ...

    def minimized(self) -> bool | None: ...

    def in_front(self) -> bool | None: ...

    def process(self) -> tuple[int, int | None] | None: ...

    def bring_forward(self) -> bool: ...


class AlarmPort(Protocol):
    """The Lie Detector alarm: its record (control.alarm.alarm_info), None while it isn't up."""

    def info(self) -> dict | None: ...


class InputPort(Protocol):
    """The key player: whether it's running (None: couldn't be told); `cut_running`, every plan it plays or is yet to
    take cut short (control.client.cut_running: a stop's; the agent's loop's alone); `lie_clicks`, when it played each
    of the agent's own Lie Detector clicks its log's tail has (the Violetta watcher's: the pass's OK, an answer's, a
    move on the board; each line's whole-second stamp dated, and when it was written, to the fraction, where it's the
    log's last line: its file's last write, else None; wall times, oldest first: behavior.guard.player_lie_clicks;
    none, or the log not read: []), by which a `ctl stop --quit`'s quiet rule tells an input it saw for the agent's own
    click, not someone's (the agent's loop's alone; a port without it tells none)."""

    def up(self) -> bool | None: ...

    def cut_running(self) -> None: ...

    def lie_clicks(self) -> list[tuple[float, float | None]]: ...


class ClockPort(Protocol):
    """The clock: time's monotonic, time and sleep (the simulator's, its fake clock's)."""

    def monotonic(self) -> float: ...

    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class NotifierPort(Protocol):
    """Whoever is paged: `page` a title and a line (`critical`; `kind`, the alert's, gamelab.settings.Alerts), and
    `flush`, which waits up to `timeout` for the pages so far: whether each was handed to its channels with none raising
    (none waiting, and none failed since the last flush; a phone push's or a text's own failure is control.notify's to
    say, on its thread)."""

    def page(self, title: str, text: str, critical: bool = True, kind: str = HUNT_STOP) -> None: ...

    def flush(self, timeout: float | None = None) -> bool: ...


class DesktopPort(Protocol):
    """The desktop (the agent's loop's alone): whether it's locked (window.desktop_locked; None: couldn't be told), the
    PC kept awake while she hunts, or let sleep again (window.keep_awake, for the calling thread: whether it took), and
    the s since the last keyboard or mouse input, anyone's (window.last_input_age; None: couldn't be told: the agent's
    gate on bringing the game forward while she hunts, Supervisor.front_refused)."""

    def locked(self) -> bool | None: ...

    def keep_awake(self, on: bool) -> bool: ...

    def input_age(self) -> float | None: ...


class DialogPort(Protocol):
    """The Lie Detector's pass dialog ("You have successfully passed the Lie Detector Test") as the perception service's
    looks last had it (WorldState.pass_dialog: localization.service's look on its own frames at the game's own size):
    `look()`, (True seen, False not seen, None not known, the game behind or minimized among it; since when every look
    has had it so; when that last look was: the clock's monotonic, None with it not known). The agent moves her only
    with it not seen up, and after a Lie Detector, or once it has brought the game to the front itself, only once a
    look since has it not up (agent.supervisor); ports without it (the simulator's) have no dialog."""

    def look(self) -> tuple[bool | None, float | None, float | None]: ...


class Ports(Protocol):
    """What the agent asks of the world outside a hunt (see the top)."""
    window: WindowPort
    alarm: AlarmPort
    input: InputPort
    clock: ClockPort
    notifier: NotifierPort
    desktop: DesktopPort
    dialog: DialogPort


class Notifier:
    """Pages on a thread of its own: `send(title, text, critical, kind)` for each page, in turn, so a page never delays
    her moves. The thread lives while pages wait (a daemon: it never keeps the process up). A page whose send fails
    (raises: logged; or answers False: `routed`'s, a channel that raised, said by it) is counted, and the rest go.
    `flush(timeout)` waits for every page so far, and says whether each was handed over in that time with none failing:
    none waiting, and none failed since the last flush (a test's page refused by its conftest among them, whatever
    logged it). A phone push or a text that fails on control.notify's own thread after it was handed over isn't seen
    here."""

    def __init__(self, send: Callable[[str, str, bool, str], bool | None], log: Callable[[str], None] = print):
        self._send, self._log = send, log
        self._lock = threading.Condition()
        self._waiting: deque = deque()
        self._pending = 0  # pages taken and not sent yet (waiting, or the one sending)
        self._failed = 0   # pages whose send failed since the last flush
        self._thread: threading.Thread | None = None

    def page(self, title: str, text: str, critical: bool = True, kind: str = HUNT_STOP) -> None:
        with self._lock:
            self._waiting.append((title, text, critical, kind))
            self._pending += 1
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="gamelab-notifier", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._waiting:
                    self._thread = None
                    return
                title, text, critical, kind = self._waiting.popleft()
            went = False
            try:
                went = self._send(title, text, critical, kind) is not False
            except Exception as e:  # (a page lost is said and counted; it stops nothing)
                self._log(f"page: not sent ({type(e).__name__}: {e}): {title}")
            finally:
                with self._lock:
                    self._pending -= 1
                    self._failed += not went
                    self._lock.notify_all()

    def flush(self, timeout: float | None = None) -> bool:
        with self._lock:
            done = self._lock.wait_for(lambda: self._pending == 0, timeout)
            failed, self._failed = self._failed, 0
            return done and not failed


def channels(kind: str) -> tuple[str, ...]:
    """The channels alert `kind` goes to, by lab/settings.toml's [alerts] as it is now (gamelab.settings.current); a
    kind it doesn't know goes where a hunt's stop does (HUNT_STOP)."""
    alerts = settings.current().alerts
    return alerts.to(kind if kind in KINDS else HUNT_STOP)


def routed(log: Callable[[str], None] = print) -> Callable[[str, str, bool, str], bool]:
    """A Notifier's send that pages each kind of alert by its channels (`channels`: "pc" control.alarm.page, "phone"
    control.notify.phone, critical as the page is, "text" control.notify.mail through lab/smtp.json's account), each
    channel's failure said through `log`, the others still sent; [alerts] that can't be read at all, the PC's alone
    (a page is never lost to the settings). The send says whether each channel it chose took the page without raising:
    the PC's page is made here (its beeps; its toast not started is said, by alarm.page's words, and counts as taken:
    the beeps went), while a phone push and a text go on threads of control.notify's own, which never raise and say
    their failure themselves (nothing at all without lab/bark.json or lab/smtp.json), so theirs isn't counted.
    The channels' senders are the ones there as it's made (LivePorts': as the live ports are made), not looked up at
    each page: a page its thread sends after a test's end goes to that test's fake or refusal, never to the PC's beeps
    and toast."""
    page, phone, mail, load_mail = alarm.page, notify.phone, notify.mail, notify.load_mail

    def send(title: str, text: str, critical: bool, kind: str) -> bool:
        try:
            chosen = channels(kind)
        except Exception as e:
            log(f"page: [alerts] not read ({type(e).__name__}: {e}): {title} to the PC alone")
            chosen = ("pc",)
        went = True
        for channel in chosen:
            try:
                if channel == "pc":  # (its toast not started, said: control.alarm.page's words; its beeps went)
                    if isinstance(why := page(title, text), str):
                        log(f"page: {why}: {title}")
                elif channel == "phone":
                    phone(title, text, critical, log=log)
                elif channel == "text":
                    mail(load_mail(), title, text, log=log)
            except Exception as e:  # (a channel lost is said; the others still go)
                went = False
                log(f"page: not sent to {channel} ({type(e).__name__}: {e}): {title}")
        return went
    return send


class _GameWindow:
    """The game's window, looked up by its title at each question; None where Windows couldn't tell."""

    def __init__(self, title: str):
        self.title = title

    def present(self) -> bool | None:
        try:
            window.find_game(self.title)
        except RuntimeError:  # (no window of that title)
            return False
        except OSError:
            return None
        return True

    def minimized(self) -> bool | None:
        try:
            return window.minimized(window.find_game(self.title))
        except (RuntimeError, OSError):  # (gone since, or Windows wouldn't say)
            return None

    def in_front(self) -> bool | None:
        try:
            return window.foreground_title() == self.title
        except OSError:
            return None

    def process(self) -> tuple[int, int | None] | None:
        """The game's process: its window's pid, and when Windows says it started (control.client.started: None if it
        won't say); None with no game window, or where Windows couldn't tell."""
        try:
            pid = window._process(window.find_game(self.title))
        except (RuntimeError, OSError):
            return None
        return (pid, client.started(pid)) if pid else None

    def bring_forward(self) -> bool:
        """The game brought to the front (a minimized one restored), as a press of the window fix's brings it
        (control.window_size._brought): the hard stop's check and the focus change one step (client.while_open:
        window.bring_to_front with no wait, which asks the process's gate first, window.front_refused: the Lie
        Detector's alarm file, the agent's own), the wait for it outside that step, FRONT_WAIT_S at most, its switch
        through it again (window.come_to_front). Whether the game is in front then; False with no game window, the
        hard stop's gate shut, or Windows not bringing it (its foreground lock)."""
        came: list = []

        def front() -> None:
            try:
                came.append(window.bring_to_front(self.title))
            except (RuntimeError, OSError):  # (no game window: gone since)
                came.append(None)
        if not client.while_open(front) or not came or came[0] is None:
            return False
        if came[0]:
            return True
        try:
            return window.come_to_front(self.title, FRONT_WAIT_S, through=client.while_open)
        except (RuntimeError, OSError):
            return False


class _Alarm:
    """The Lie Detector alarm's record (control.alarm.alarm_info; None while it isn't up)."""

    def info(self) -> dict | None:
        return alarm.alarm_info()


class _Player:
    """Whether the key player is running (control.client.player_up), every plan it has cut short
    (control.client.cut_running), and when it played each of the agent's own Lie Detector clicks its log's tail has
    (each line's whole-second stamp dated, and the log's last line's write: behavior.guard.player_lie_clicks)."""

    def up(self) -> bool:
        return client.player_up()

    def cut_running(self) -> None:
        client.cut_running()

    def lie_clicks(self) -> list[tuple[float, float | None]]:
        from ..behavior.guard import player_lie_clicks
        return player_lie_clicks(time.time())


class _Dialog:
    """The Lie Detector's pass dialog as the perception service's looks last had it (DialogPort): the newest state of a
    perception client of its own (`make()`: the agent's, made at the first ask and kept, none of its hunters', so the
    dialog is known whether or not her idle hunter is built; it sends no keys and never brings the game forward), its
    `pass_dialog`, since when and when that look was; not known with none made (`make` None: a dev command's ports,
    none), the client not connected, or its newest state older than DIALOG_AGE_S. `close` lets that client go."""

    def __init__(self, make: Callable[[], object] | None = None):
        self._make, self._client = make, None

    def look(self) -> tuple[bool | None, float | None, float | None]:
        if self._client is None:
            if self._make is None:
                return None, None, None
            self._client = self._make()
        st = self._client.newest_state()
        if st is None or time.monotonic() - st.t > DIALOG_AGE_S:
            return None, None, None
        return st.pass_dialog, st.pass_dialog_since, st.pass_dialog_at

    def close(self) -> None:
        client_, self._client = self._client, None
        if client_ is not None:
            client_.close()


class _Desktop:
    """Whether the desktop is locked (window.desktop_locked; None where Windows couldn't tell), the PC kept awake
    (window.keep_awake), and the s since the last keyboard or mouse input, anyone's (window.last_input_age; None where
    Windows couldn't tell)."""

    def locked(self) -> bool | None:
        try:
            return window.desktop_locked()
        except OSError:
            return None

    def keep_awake(self, on: bool) -> bool:
        return window.keep_awake(on)

    def input_age(self) -> float | None:
        return window.last_input_age()


class LivePorts:
    """The live ports, for the game window titled `title`: its window looked up by its title at each question, the
    alarm's file, the player's, the process's clock, a Notifier that pages each kind of alert by its channels (see the
    top: `routed`, its senders the ones there as these are made), the desktop, and the pass dialog through a perception
    client `dialog()` makes (the agent's: agent.host; None, a dev command's, not known); `log` says a page that couldn't
    be sent."""

    def __init__(self, title: str, log: Callable[[str], None] = print, dialog: Callable[[], object] | None = None):
        self.title = title
        self.window = _GameWindow(title)
        self.alarm = _Alarm()
        self.input = _Player()
        self.clock = time
        self.notifier = Notifier(routed(log), log=log)
        self.desktop = _Desktop()
        self.dialog = _Dialog(dialog)
