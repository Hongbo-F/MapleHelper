"""The keys and mouse buttons the agent lets go of itself (the plan's S1, [AGT] 7.2): after its key player ended
uncleanly (killed by its Job, an exit code other than 0, a log with no "player stopped" after its "player started":
agent.children.unclean_end), or at its start after an agent that died (lab/session.json unclean), when nothing let go
of what a plan held. `release_held` sends a key-up for each of the player's keys and buttons Windows says is down: the
only input the agent's process sends itself, and only ever releases, which nothing must block (plan section 2, the
gate). Never after a clean end: the player's own `finally` let go of what it held, so a key still down then is the
person's (owner question 75).

Each sender is looked up as `release_held` is called (`down` None: `async_down`; `send_key`, `send_button` None:
maplehelper.win32's), never bound as a default when this module is imported: a test module imports it at collection,
before tests/conftest.py's `offline` puts its refusals in their place.
"""

import ctypes
from collections.abc import Callable, Mapping

from maplehelper import win32

VK_BUTTONS = {"lbutton": 0x01, "rbutton": 0x02}  # the player's mouse buttons (control.player.MOUSE_BUTTONS), by VK
DOWN = 0x8000  # GetAsyncKeyState's bit: the key is down now


def async_down(vk: int) -> bool:
    """Whether Windows says virtual key `vk` is down now (GetAsyncKeyState)."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & DOWN)


def release_held(log: Callable[[str], None] = print, *, keys: Mapping | None = None, down=None, send_key=None,
                 send_button=None) -> list[str]:
    """A key-up sent for each of the player's keys (`keys`: name -> maplehelper.keys.Key; None, its whole allowance:
    control.player.allowed_keys, every key config.toml can name, her bound ones among them) and both its mouse buttons
    that Windows says are down (`down(vk)`: async_down), through maplehelper.win32 (`send_key(key, False)`,
    `send_button(name, False)`); each looked up now. The names let go of, said through `log`. A send Windows refuses
    is said and the rest go; anything else raised goes on (a test's refusal among them)."""
    if keys is None:
        from ..control import player
        keys = player.allowed_keys()
    down = async_down if down is None else down
    send_key = win32.send_key if send_key is None else send_key
    send_button = win32.send_mouse_button if send_button is None else send_button
    released = []
    for name, key in keys.items():
        if down(key.vk):
            try:
                send_key(key, False)
            except OSError as e:
                log(f"keys: {name} not let go of ({type(e).__name__}: {e})")
                continue
            released.append(name)
    for name, vk in VK_BUTTONS.items():
        if down(vk):
            try:
                send_button(name, False)
            except OSError as e:
                log(f"keys: {name} not let go of ({type(e).__name__}: {e})")
                continue
            released.append(name)
    log("keys: let go of " + (", ".join(released) if released else "nothing (none was down)"))
    return released
