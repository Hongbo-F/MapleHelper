"""What the agent knows of the world outside a hunt, as ports: the game's window (`window`: present, minimized,
in_front), the Lie Detector alarm (`alarm.info`: its record, None while it isn't up), the key player (`input.up`), the
clock (`clock`: monotonic, time, sleep) and whoever is paged (`notifier`: page, flush). The Supervisor
(agent.supervisor) pages through them, and the parker it runs (behavior.retreat.retreat_to_safety) asks them before it
sends anything. LivePorts are the live ones, for the game window's title; the simulator's are sim.fakes.SimPorts
(duck-typed: the simulator imports nothing of the agent for them).

A page goes on a thread of its own (Notifier), so it never delays her moves: control.alarm.page beeps for about 1.2 s
before its toast. `flush` waits for the pages so far, as an activity's end does before it goes on. Until the settings
send each kind of alert to its channels ([alerts] in lab/settings.toml), every page goes to the PC (control.alarm.page),
as before.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from .. import window
from ..control import alarm, client

HUNT_STOP = "hunt_stop"  # (gamelab.settings.Alerts) a page's kind when its caller names none


class WindowPort(Protocol):
    """The game's window: there, minimized, the window in front; None where it couldn't be told."""

    def present(self) -> bool | None: ...

    def minimized(self) -> bool | None: ...

    def in_front(self) -> bool | None: ...


class AlarmPort(Protocol):
    """The Lie Detector alarm: its record (control.alarm.alarm_info), None while it isn't up."""

    def info(self) -> dict | None: ...


class InputPort(Protocol):
    """The key player: whether it's running (None: couldn't be told)."""

    def up(self) -> bool | None: ...


class ClockPort(Protocol):
    """The clock: time's monotonic, time and sleep (the simulator's, its fake clock's)."""

    def monotonic(self) -> float: ...

    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class NotifierPort(Protocol):
    """Whoever is paged: `page` a title and a line (`critical`; `kind`, the alert's, gamelab.settings.Alerts), and
    `flush`, which waits up to `timeout` for the pages so far: whether they all went."""

    def page(self, title: str, text: str, critical: bool = True, kind: str = HUNT_STOP) -> None: ...

    def flush(self, timeout: float | None = None) -> bool: ...


class Ports(Protocol):
    """What the agent asks of the world outside a hunt (see the top)."""
    window: WindowPort
    alarm: AlarmPort
    input: InputPort
    clock: ClockPort
    notifier: NotifierPort


class Notifier:
    """Pages on a thread of its own: `send(title, text, critical, kind)` for each page, in turn, so a page never delays
    her moves. The thread lives while pages wait (a daemon: it never keeps the process up). A page whose send fails is
    logged and the rest go. `flush(timeout)` waits for every page so far, and says whether they all went in that
    time."""

    def __init__(self, send: Callable[[str, str, bool, str], None], log: Callable[[str], None] = print):
        self._send, self._log = send, log
        self._lock = threading.Condition()
        self._waiting: deque = deque()
        self._pending = 0  # pages taken and not sent yet (waiting, or the one sending)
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
            try:
                self._send(title, text, critical, kind)
            except Exception as e:  # (a page lost is said; it stops nothing)
                self._log(f"page: not sent ({type(e).__name__}: {e}): {title}")
            finally:
                with self._lock:
                    self._pending -= 1
                    self._lock.notify_all()

    def flush(self, timeout: float | None = None) -> bool:
        with self._lock:
            return self._lock.wait_for(lambda: self._pending == 0, timeout)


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


class _Alarm:
    """The Lie Detector alarm's record (control.alarm.alarm_info; None while it isn't up)."""

    def info(self) -> dict | None:
        return alarm.alarm_info()


class _Player:
    """Whether the key player is running (control.client.player_up)."""

    def up(self) -> bool:
        return client.player_up()


def _to_the_pc(title: str, text: str, critical: bool, kind: str) -> None:
    """Every page to the PC (control.alarm.page: alert sounds and a Windows notification), as before the settings'
    channels."""
    alarm.page(title, text)


class LivePorts:
    """The live ports, for the game window titled `title`: its window looked up by its title at each question, the
    alarm's file, the player's, the process's clock, and a Notifier that pages the PC (see the top); `log` says a page
    that couldn't be sent."""

    def __init__(self, title: str, log: Callable[[str], None] = print):
        self.title = title
        self.window = _GameWindow(title)
        self.alarm = _Alarm()
        self.input = _Player()
        self.clock = time
        self.notifier = Notifier(_to_the_pc, log=log)
