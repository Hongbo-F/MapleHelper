"""The agent's crash marker, lab/session.json (paths.SESSION): what the agent is doing, written whole at each of its
loop's transitions (agent.supervisor's Supervisor.loop; never by run_once or run_session alone, the dev commands' and
the simulator's), so that its next start can tell an agent that died while she hunted, parked or retreated from the
Lie Detector, and park her (`left_behind`: an urgent WantedPark, as the pet host's guard made an urgent note of a dead
hunt's lab/hunt.json before S1).

Its fields, the union of the specs' (one file, one writer at a time): `pid` and `created` (the agent's process, and
when Windows says it started: a pid given again later isn't it), `started` (the agent's start, wall time), `state` and
`halt` (agent.states' values), `activity` (what runs: its telemetry name) and `command` (who asked for it), `map`, `t`
(the write's wall time), `wanted` (the park the Supervisor wants, with the game's process it was first wanted on:
`wanted`; none: none wanted, none kept, or no game window then) and, apart from it, `dialog` (a Lie Detector's pass
dialog not seen gone, `seen` UNSEEN, with the game's process it may be up on: at a quit's or a restart's bound, parked
or not, or with the agent halted on that Lie Detector's cycle, its own or a hunt's wait's, whatever ends it then;
none after a hard stop: `dialog`, `unseen`; the audit of run J found it kept inside a kept park alone, so lost with no
park wanted, another map watched next or a quit answered parked at that bound); and the process's own, which
`python -m gamelab run` writes (agent.main, [AGT] 6.2): `elevated`, `clean` (false from its start, true once its
shutdown is over), `children` ({name: {pid, created}}, at each child's start), `character` and `keys_let_go` (after an
agent that died, whose keys a start let go of: that dead agent's {pid, created}, kept by a start that refused after
it, so the next lets go of none again for that death); at its start it writes the Supervisor's fields afresh too (none
of the agent before's kept: an agent's start is a fresh one, a hard stop lasting while the agent runs). `update`
merges fields into what's there and puts the file in place whole (os.replace: a reader never sees half of it); `read`
gives it (None: none, or one that can't be read). An agent whose marker isn't clean and whose process is gone died
(`died`): its next start adopts the key player it left running (agent.oldstack) or lets go of the keys its player may
have held (agent.keys), once a death (`keys_let_go`), and its Supervisor wants her parked if it died hunting, parking
or retreating (`left_behind`). After an end that was clean, its next start wants the park it still wanted then, on the
game's same process alone (`carried`: the owner's answer 2 of 2026-11-22, `ctl stop --quit` with the game behind the
console it was typed in; a game started again since has her at login or in town) and on the same map (another may
have her elsewhere); none after a hard stop, nor halted on the Truth Booth (she may be on another map), whose
Supervisor keeps none (owner question 73); the game's process with it is the one the park was first wanted on (the
Supervisor's `wanted_park`), not the one at the write. Whatever its end and its map, its next start holds every park of
hers for a look at a pass dialog it ended with not seen gone, on the game's same process, or where that process isn't
told as it starts (`unseen`)."""

import dataclasses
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
UNSEEN = "not seen gone"  # (`dialog`'s `seen`) a Lie Detector's pass dialog not seen gone as the agent ended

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


def wanted(park: WantedPark | None, game) -> dict | None:
    """A park wanted (the Supervisor's wanted_park) as the marker keeps it (`wanted`): its fields, and the game's
    process it was first wanted on (`game`: its pid and when Windows says it started, as agent.ports' window `process`
    gives them; a game started again is another); None with none wanted, or with the game's process not known (no game
    window then: she was in no game for a park). A pass dialog not seen gone is kept apart from it (`dialog`)."""
    if park is None or not game:
        return None
    return {**dataclasses.asdict(park), "game": [game[0], game[1]]}


def dialog(game) -> dict | None:
    """A Lie Detector's pass dialog not seen gone as the agent ends (the Supervisor's `_kept_unseen`: at a quit's or a
    restart's bound, parked or not, or halted on that Lie Detector's cycle, its own or a hunt's wait's) as the marker
    keeps it (`dialog`), apart from any park wanted (`wanted`): `seen` UNSEEN, and the game's process it may be up on
    (`game`: its pid and when Windows says it started, as agent.ports' window `process` gives them; a game started again
    has none up), so the next start on that process holds every park of hers till a look has the dialog not up
    (`unseen`); None with the game's process not known (no game window: no dialog either)."""
    if not game:
        return None
    return {"seen": UNSEEN, "game": [game[0], game[1]]}


def unseen(record: dict | None, game) -> bool:
    """Whether the agent before ended with a Lie Detector's pass dialog not seen gone (`record`'s `dialog`, the marker
    as it was before this agent wrote its own: `dialog`) on the game's same process now (`game()`: its pid and when it
    started, asked only then; `same_game`), whatever map it watched and whether a park is kept (`carried`), its end
    clean or not: the next start holds every park of hers till a look has the dialog not up (the Supervisor's
    `park_unseen`; the audit of S1J found that park made blind to the dialog, its look not known; the review of
    994b93f8, the guard's alone held; the audit of run J, the hold kept inside a kept park alone, so lost with none
    wanted, another map watched or a quit answered parked at its bound). Its game's process not read (a record written
    otherwise): held all the same, fail closed; and so with the game's process not told now (no game window as the
    agent starts, or Windows not telling whose it is: the review of 45c46985 found a window not found at the loop's
    start, there half a second on on the same process, drop the hold for the whole run), the hold lifting at the
    first look that has the dialog not up (a game started again since has her at login, no dialog up)."""
    kept = record.get("dialog") if isinstance(record, dict) else None
    if not isinstance(kept, dict) or kept.get("seen") != UNSEEN:
        return False
    now = game()
    if not now:
        return True
    try:
        pid, created = kept["game"]
    except (KeyError, TypeError, ValueError):
        return True
    return same_game((pid, created), now)


def same_game(was, now) -> bool:
    """Whether the game's process `now` (its pid and when Windows says it started, as agent.ports' window `process`
    gives them) is the one `was` names: the same pid, started the same (or not known when `was` didn't know it, as
    `alive` has it); a game started again is another."""
    return now[0] == was[0] and (was[1] is None or now[1] == was[1])


def carried(record: dict | None, game, map_id: int | None) -> tuple[WantedPark | None, str | None]:
    """The park the agent before still wanted as it ended cleanly (`record`'s `wanted`, the marker as it was before this
    agent wrote its own), wanted again as it was: (it, None) on the game's same process now (`game()`: its pid and when
    it started, asked only then: `same_game`) and the map this agent watches between hunts (`map_id`, the record's
    `map`, where its idle hunter parks her); (None, why not) on another process, with no game window now (a game
    started again has her at login or in town), on another map (she may be on another: the review of S1X-quit found
    it built on the new map's model), or with a `wanted` that can't be read; (None, None) with none, or after an end
    that wasn't clean (its park is `left_behind`'s)."""
    if not isinstance(record, dict) or record.get("clean") is not True or record.get("wanted") is None:
        return None, None
    kept = record["wanted"]
    try:
        park = WantedPark(str(kept["why"]), bool(kept["urgent"]), float(kept["t"]), str(kept["by"]))
        pid, created = kept["game"]
    except (KeyError, TypeError, ValueError):
        return None, f"its record can't be read ({kept!r})"
    if record.get("map") != map_id:
        return None, (f"the agent before watched map {record.get('map')}, this one map {map_id}: she may be on "
                      "another")
    now = game()
    if not now:
        return None, "no game window now: a game started again has her at login or in town"
    if not same_game((pid, created), now):
        return None, "the game was started again since: she's at login or in town"
    return park, None
