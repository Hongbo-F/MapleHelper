"""The keys and mouse buttons the agent lets go of itself (the plan's S1, [AGT] 7.2): after its key player ended
uncleanly (killed by its Job, an exit code other than 0, a log with no "player stopped" after its "player started":
agent.children.unclean_end), or at its start after an agent that died (lab/session.json unclean), when nothing let go
of what a plan held. `release_held` sends a key-up for each of the player's keys and buttons Windows says is down: the
only input the agent's process sends itself, and only ever releases, which nothing must block (plan section 2, the
gate). Never after a clean end: the player's own `finally` let go of what it held, so a key still down then is the
person's (owner question 75).

Each sender is looked up as `release_held` is called (`down` None: `async_down`; `send_key`, `send_button` None:
maplehelper.win32's; `locked` None: gamelab.window.desktop_locked), never bound as a default when this module is
imported: a test module imports it at collection, before tests/conftest.py's `offline` puts its refusals in their
place.
"""

import ctypes
from collections.abc import Callable, Mapping

from maplehelper import win32

from .. import window

VK_BUTTONS = {"lbutton": 0x01, "rbutton": 0x02}  # the player's mouse buttons (control.player.MOUSE_BUTTONS), by VK
DOWN = 0x8000  # GetAsyncKeyState's bit: the key is down now


class Released(list):
    """What `release_held` let go of: the names (a list, in order), with those Windows refused a key-up for (`failed`)
    and whether Windows could tell which were down (`read`: the desktop that takes input the user's as they were read;
    off it, the PC locked or a UAC prompt up, GetAsyncKeyState says every key is up and SendInput is refused; not known
    counts as not). `whole`: every key and button Windows said was down let go of, and its word to go by (agent.main's
    `_keys_after_a_death` marks a dead agent's keys handled only then: the review of 2a30a90b found a key-up Windows
    refused, or none read off the input desktop, marked handled all the same, and a later start sending none)."""

    def __init__(self, names=(), failed=(), read: bool = True):
        super().__init__(names)
        self.failed, self.read = list(failed), read

    @property
    def whole(self) -> bool:
        return self.read and not self.failed


def _users_desktop(locked: Callable[[], object]) -> bool:
    """Whether the desktop that takes input is the user's now (`locked()` False: release_held's; raising, whatever it
    raises, not known: not). Nothing it raises keeps a key-up from going: asked before the reads, a raise had stopped
    the release before its first key-up (the review of S1X-start-ld), a test's refusal of it among them (counted as not
    known: what's read and sent are the test's own, or refused in turn)."""
    try:
        return locked() is False
    except Exception:
        return False


def async_down(vk: int) -> bool:
    """Whether Windows says virtual key `vk` is down now (GetAsyncKeyState)."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & DOWN)


def release_held(log: Callable[[str], None] = print, *, keys: Mapping | None = None, down=None, send_key=None,
                 send_button=None, locked=None) -> Released:
    """A key-up sent for each of the player's keys (`keys`: name -> maplehelper.keys.Key; None, its whole allowance:
    control.player.allowed_keys, every key config.toml can name, her bound ones among them) and both its mouse buttons
    that Windows says are down (`down(vk)`: async_down), through maplehelper.win32 (`send_key(key, False)`,
    `send_button(name, False)`); each looked up now. A send Windows refuses is said and the rest go; anything else
    raised goes on (a test's refusal among them). Whether that word of Windows' was the input desktop's (`locked()`:
    window.desktop_locked; False, the user's; raising, whatever it raises, not known: `_users_desktop`, never in the
    way of a key-up), asked before the reads and again after the key-ups, the user's both times (a lock that ended
    between them had the reads off it, where every key reads up: the review of S1X-quit), said when it wasn't. What
    was let go of (Released: the names, said through `log`; those refused, `failed`; whether it was read, `read`)."""
    if keys is None:
        from ..control import player
        keys = player.allowed_keys()
    locked = window.desktop_locked if locked is None else locked
    before = _users_desktop(locked)
    down = async_down if down is None else down
    send_key = win32.send_key if send_key is None else send_key
    send_button = win32.send_mouse_button if send_button is None else send_button
    released, failed = [], []
    for name, key in keys.items():
        if down(key.vk):
            try:
                send_key(key, False)
            except OSError as e:
                log(f"keys: {name} not let go of ({type(e).__name__}: {e})")
                failed.append(name)
                continue
            released.append(name)
    for name, vk in VK_BUTTONS.items():
        if down(vk):
            try:
                send_button(name, False)
            except OSError as e:
                log(f"keys: {name} not let go of ({type(e).__name__}: {e})")
                failed.append(name)
                continue
            released.append(name)
    after = _users_desktop(locked)
    read = before and after
    log("keys: let go of " + (", ".join(released) if released else "nothing" if failed or not read else
                              "nothing (none was down)")
        + ("" if read else ": which were down isn't known (the desktop that takes input isn't the user's, or can't be "
                           "told: the PC locked or a UAC prompt up, where Windows says none is)"))
    return Released(released, failed, read)
