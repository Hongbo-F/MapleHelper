"""The agent's crash marker, lab/session.json (paths.SESSION): what the agent is doing, written whole at each of its
loop's transitions (agent.supervisor's Supervisor.loop; never by run_once or run_session alone, the dev commands' and
the simulator's), so that its next start can tell an agent that died while she hunted, parked or retreated from the
Lie Detector, and park her (`left_behind`: an urgent WantedPark, as the pet host's guard made an urgent note of a dead
hunt's lab/hunt.json before S1).

Its fields, the union of the specs' (one file, one writer at a time): `pid` and `created` (the agent's process, and
when Windows says it started: a pid given again later isn't it), `started` (the agent's start, wall time), `state` and
`halt` (agent.states' values), `activity` (what runs: its telemetry name) and `command` (who asked for it), `map`, and
`t` (the write's wall time); and the process's own, which `python -m gamelab run` writes (agent.main, [AGT] 6.2):
`elevated`, `clean` (false from its start, true once its shutdown is over), `children` ({name: {pid, created}}, at each
child's start) and `character`; at its start it writes the Supervisor's fields afresh too (none of the agent before's
kept: an agent's start is a fresh one, a hard stop lasting while the agent runs). `update` merges fields into what's
there and puts the file in place whole (os.replace: a reader never sees half of it); `read` gives it (None: none, or one
that can't be read). An agent whose marker isn't clean and whose process is gone died (`died`): its next start adopts
the key player it left running (agent.oldstack) or lets go of the keys its player may have held (agent.keys), and its
Supervisor wants her parked if it died hunting, parking or retreating (`left_behind`)."""

import json
import os
import threading
import time

from .. import paths
from ..control import client
from .states import State, WantedPark

WRITE_RETRY_S = 0.5  # s the file's replace is tried again while a reader holds it (as control.alarm._write)
# The states a marker left behind by an agent that died means she was left where it had her (a park's due at once)
LEFT_BEHIND = (State.HUNTING.value, State.PARKING.value, State.RETREATING.value)
CRASH = "crash"  # whom the park wanted after a dead agent is for (WantedPark.by)

_LOCK = threading.Lock()  # (one update at a time in a process: read, merged, written)


def read() -> dict | None:
    """The marker as it is (paths.SESSION, looked up now): None if there's none, or it can't be read whole."""
    try:
        record = json.loads(paths.SESSION.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def update(**fields) -> dict:
    """`fields` merged into the marker (paths.SESSION; none there: a new one), written whole or not at all (a file of
    its own, then os.replace; a replace Windows refuses while a reader has the file open tried again every 5 ms for
    WRITE_RETRY_S, raised past that). The marker as written."""
    path = paths.SESSION
    with _LOCK:
        record = {**(read() or {}), **fields}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
            deadline = time.monotonic() + WRITE_RETRY_S
            while True:
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.005)
        finally:
            tmp.unlink(missing_ok=True)
    return record


def alive(record: dict) -> bool:
    """Whether the agent a marker names is still running: its pid (this process's own, or one Windows says is alive)
    and, when the marker says when it started (`created`), the same process, not a later one given its pid."""
    pid, created = record.get("pid"), record.get("created")
    if pid == os.getpid():
        return created is None or created == client.started(pid)
    return client._alive(pid) and (created is None or created == client.started(pid))


def died(record: dict | None) -> bool:
    """Whether the agent a marker names (`record`, as read before this agent wrote its own) died: an agent's pid in it,
    its end not clean, and its process gone (`alive`). False with no marker."""
    return (isinstance(record, dict) and isinstance(record.get("pid"), int) and record.get("clean") is not True
            and not alive(record))


def left_behind(record: dict | None = None, now: float | None = None) -> WantedPark | None:
    """A park wanted at once (urgent, for a crash: CRASH) when the marker (`record`; None: the file's now) says the
    agent was hunting, parking or retreating from the Lie Detector (LEFT_BEHIND), its end wasn't clean and its process
    is gone: nothing parked her after it, so she's where it left her. None otherwise. `now`: the wanted park's wall
    time (now by default)."""
    record = read() if record is None else record
    if not isinstance(record, dict) or record.get("state") not in LEFT_BEHIND or record.get("clean") is True:
        return None
    if alive(record):
        return None
    activity = record.get("activity")
    return WantedPark(f"the agent ended while she was {record['state']}" + (f" ({activity})" if activity else ""),
                      True, time.time() if now is None else now, CRASH)
