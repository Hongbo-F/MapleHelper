"""Elevation once (the plan's S1, [AGT] 4.2): the agent runs elevated, so every child it starts is elevated with no
prompt of its own (the key player after a Truth Booth's `clear-alarm`, its 24 idle hours or a crash). From an
unelevated shell `python -m gamelab run` starts it through the logon task when there is one (agent.task: no prompt),
else relaunches itself through one UAC prompt: ShellExecuteW "runas" on pythonw.exe beside this interpreter, so no
console window ever sits over the game, minimized and not activated, in the repo.

The prompt doesn't carry the environment (the elevated process gets a fresh one from the user's profile): the
character is passed as `--character <id>`, resolved on this side, and any other GAMELAB_* switch set here is said as not
carried (`uncarried_env`). `wait_until_up` then waits for the agent to be up: its control pipe answering `ctl status`
(agent.ctl.status_now), polled every POLL_S. `status_now` is its crash marker's word (its mutex held and the marker
naming a live process), what `run` says while the pipe doesn't answer.
"""

import ctypes
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from .. import paths, winsec

SW_SHOWMINNOACTIVE = 7  # minimized, not activated: as `player --elevate` (gamelab.__main__.cmd_player)
SHELL_ERRORS = {2: "python not found", 3: "folder not found", 5: "the UAC prompt was declined"}
POLL_S = 0.5  # s between looks for the agent while `run` waits for it
CARRIED = ("GAMELAB_CHARACTER",)  # (the one switch carried: as --character)


def pythonw() -> Path:
    """pythonw.exe beside this interpreter: the agent's (no console)."""
    return Path(sys.executable).with_name("pythonw.exe")


def python() -> Path:
    """python.exe beside this interpreter: the children's (created with no window, their output in their logs)."""
    return Path(sys.executable).with_name("python.exe")


def _shell32():
    """shell32, for ShellExecuteW (its return: an instance handle as an int, 32 or less an error)."""
    return ctypes.windll.shell32


def relaunch_elevated(argv: list[str]) -> int:
    """`python -m gamelab <argv>` started elevated under pythonw through one UAC prompt (ShellExecuteW "runas", in the
    repo, minimized and not activated): ShellExecuteW's return, 32 or less an error (SHELL_ERRORS; 5: the prompt
    declined)."""
    params = subprocess.list2cmdline(["-X", "utf8", "-m", "gamelab", *argv])
    return int(_shell32().ShellExecuteW(None, "runas", str(pythonw()), params, str(paths.REPO), SW_SHOWMINNOACTIVE))


def uncarried_env(environ: Mapping[str, str]) -> list[str]:
    """The GAMELAB_* switches set in `environ` that the UAC prompt doesn't carry to the elevated agent (all but
    GAMELAB_CHARACTER, passed as --character), by name."""
    return sorted(k for k, v in environ.items() if k.upper().startswith("GAMELAB_") and k.upper() not in CARRIED
                  and v != "")


def status_now() -> dict | None:
    """The agent as its crash marker says it is now (its mutex held, and lab/session.json naming a process that's
    alive and hasn't ended cleanly: what `run` says while its control pipe doesn't answer): the marker's record; None
    while it isn't up."""
    from . import marker
    if not winsec.agent_running():
        return None
    record = marker.read()
    if record is None or record.get("clean") is not False or not marker.alive(record):
        return None
    return record


def wait_until_up(timeout: float, *, status: Callable[[], dict | None] | None = None,
                  clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) \
        -> dict | None:
    """The agent's status once it's up (`status`: its control pipe's `ctl status`, agent.ctl.status_now, each look
    waiting agent.ctl.UP_POLL_S at most for its answer), looked for every POLL_S for `timeout` s at most; None if it
    isn't up by then."""
    status = status or _pipe_status
    deadline = clock() + timeout
    while True:
        said = status()
        if said is not None:
            return said
        if clock() >= deadline:
            return None
        sleep(POLL_S)


def _pipe_status() -> dict | None:
    """The agent's `ctl status` over its control pipe (None: not up, or no answer in agent.ctl.UP_POLL_S)."""
    from .ctl import UP_POLL_S, status_now as ask
    return ask(UP_POLL_S)
