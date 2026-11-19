"""The agent's children (the plan's S1, [AGT] 5.1, 5.3, 7.1): perceive, the key player and the viewer, each made by
agent.jobs.spawn in a Job of its own with the agent's interpreter (`python -u -X utf8 -m gamelab <argv>`, no window,
its output appended to its log, rotated past 20 MB as it starts), and kept running by the Keeper, which the agent's
main thread ticks every second.

Each child's environment (`child_env`): the agent's, with PYTHONUNBUFFERED and OPENBLAS_NUM_THREADS as
localization.service.ensure sets them, GAMELAB_CHARACTER always (the agent's character: a child never resolves `character
use`'s choice on its own), GAMELAB_AGENT_CHILD the agent's pid (winsec.agent_child), and no GAMELAB_PERCEIVE; and the
handles it inherits, named there: perceive an event the agent sets to stop it (localization.service.STOP_EVENT_ENV, one
a start), the player the agent's own process handle (control.player.AGENT_ENV: its leash).

What each one's end leads to is a pure function of it (`decide_perceive`, `decide_player`, `decide_viewer`: a Decision,
its wait before the restart, None held or given up), so the tests drive them with a fake clock:
- perceive: its stuck exit (localization.service.EXIT_STUCK, its watchdog's) restarted at once; any other after
  PERCEIVE_BACKOFF_S by the restarts within STABLE_S (then every 60 s, never given up), its fifth there paging once an
  episode ("Perception keeps failing"); up PERCEIVE_HUNG_S and its client silent as long (the controller's
  ServiceClient.heard), killed and restarted at once: a hang holding Python's lock stops its own watchdog too;
- the player: stopped by hand (a lab/STOP there that the Keeper didn't write: someone's `stop-player`, or the file
  touched) held until `ctl resume` or the agent's end (owner question 73: a hard stop lasts while the agent runs; the
  next agent's start is a fresh one), and the controller told (HardStop: nothing more is sent), whether that STOP is
  found at its end, at any tick while it's down (its backoff, held for the alarm or for another player's mutex: told
  at once, not at its next start), before a start of it or as a restart is asked while it runs; held while the Lie
  Detector's alarm is up (it refuses to start with it up), and while a player outside the agent holds its mutex (a
  player that never served refused to start beside it); else restarted after PLAYER_BACKOFF_S. Its keys are let go
  of after an unclean end alone (`unclean_end`: killed, an exit code but 0, or no "player stopped" in its log since
  its "player started", `stopped_cleanly`, whatever lines came after it): after a clean one its own `finally` let go
  of what it held, and a key still down is the person's;
- the viewer: closed by hand (exit 0) not restarted until the agent's next start; else after VIEWER_BACKOFF_S, VIEWER_MOST
  times within STABLE_S, then given up; never started while its port is taken (a `gamelab web` of the user's own,
  looked at again every HELD_AGAIN_S), nor a mini-map window with no game window to put it beside.
A child up STABLE_S has its backoff (and its episode's page) reset. Before its restart a child gone has its Job
terminated (perceive's lie tracker left behind by its os._exit) and closed.

lab/STOP's time alone (its modification time as the Keeper reads it, `_stop_by_hand`) tells whose it is: the
Keeper's own while it has the time the Keeper's last touch gave it (`_stop_known`); the one there as the agent took
its mutex (`stop_known`: the agent before's shutdown's, its player's leash's, a hard stop's that ended with the agent
before) isn't by hand either, nor the agent's own touch as it adopts an orphan player (agent.oldstack); any other is,
one touched while the agent starts among them (`stop-player` once the agent holds its mutex, before its control pipe
is served): its first start of the player holds it by hand. `ctl resume` (`unhold`) lifts the STOP there as it's
asked (its time read as it comes, Agent._resume's, before the controller resumes), whatever the player is doing as
the tick applies it: held (started now), still stopping for a hold (started again at its end), or running, ended and
not seen yet by that tick, or waiting out its backoff (that STOP the Keeper's own from then on: the player's end or
its backoff restarts it by its policy, neither held by hand nor told as a hard stop); one touched after it, before the
controller's answer (`stopped_by_hand`: no unhold then), before the tick that applies it or after, holds the player
again by hand, the controller told. The Keeper deletes a STOP that isn't by hand before it starts the player
(one by hand only at `ctl resume`: the one there as it was asked), deciding on the very file it deletes (moved aside
first: one touched by hand since it looked is put back, the player held), never while a hold asked is still to be
applied (its STOP kept, the player not started), and the agent's player keeps a STOP it finds as it starts
(control.player._serve_held): one touched while it starts stops it at once, and its end finds it.
The player's end is read from its log (PLAYER_LOG) since it started: from the log's size then in the same file, from
the start of a new one (the player moves a log past its LOG_MAX_BYTES aside as it starts: control.player._rotate_log),
the two told apart by the file's id.

The main thread alone changes a child (`start` at the agent's start): `restart` (AgentPort's, which nothing asks yet),
`hold_player` (the hard stop's: lab/STOP touched at once on the asking thread, so the player stops within its step
whatever plan comes after the Supervisor's cut, perceive's lie tracker's and Violetta's among them; the player stopped
and held until `unhold`) and `unhold` (`ctl resume`), from any thread, are applied by its next tick, each on its own
(one that fails is said, the others applied); `snapshot`, `pid` and `stopped_by_hand` only read. The Keeper's
touches, moves and deletes of lab/STOP, and what it knows of it, are under one lock (`_stop_lock`), whichever thread
asks.
`stop_player` is [AGT] 7.1, the agent's shutdown's once its main loop has ended: lab/STOP (the Keeper's: the player
reads it inside a plan too), its plans cut unless the Lie Detector's alarm is up (her retreat's or the test's then; a
cut that fails is said, the STOP stopping it all the same), a wait, else its Job killed and its keys let go of.
"""

import os
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .. import character, paths, winsec
from ..control import client, player
from ..control.player import AGENT_ENV
from ..localization import service
from . import jobs

PERCEIVE, PLAYER, VIEWER = "perceive", "player", "viewer"
ORDER = (PERCEIVE, PLAYER, VIEWER)  # started in this order: perceive's first state comes about 2 s after its start
STABLE_S = 600.0       # s up that reset a child's backoff; restarts counted within it
PERCEIVE_BACKOFF_S = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
PLAYER_BACKOFF_S = (0.0, 2.0, 5.0, 10.0, 30.0, 60.0)
VIEWER_BACKOFF_S = (2.0, 10.0, 30.0)
VIEWER_MOST = 3        # the viewer's restarts within STABLE_S; its next end gives it up
PAGE_AT = 5            # perceive's restart within STABLE_S that pages (once an episode)
PERCEIVE_HUNG_S = 90.0  # s up and silent that make perceive hung (past its BUILD_STUCK_S, 60; a state comes every
                        # 0.25 s at least, game or not)
HELD_AGAIN_S = 60.0    # s between looks at what holds a child: its port taken, a player outside the agent
GAME_AGAIN_S = 5.0     # s between looks for the game's window before the mini-map's window starts beside it
PLAYER_STOP_S = 35.0   # s a player is given to stop (its watchdog's 30 s join after a Lie Detector's recording)
PERCEIVE_STOP_S = 30.0  # s perceive is given to stop on its event (its recording's queued saves written)
POLL_S = 0.1
LOG_ROTATE_BYTES = 20 * 1024 * 1024
TAIL_BYTES = 2048
PLAYER_STOPPED = "player stopped"           # the player's line at a clean end, once its loop is over (control.player)
PLAYER_STARTED = "player started"           # ... its line once it serves (before it takes a plan: control.player)
ANOTHER_PLAYER = "another player is running"  # ... at its refusal to start beside another (control.player.serve)
BY_HAND = "stopped by hand (lab/STOP): held until `ctl resume`"
STOP_BY_HAND = "lab/STOP"  # who asked the hard stop the Keeper posts for a player stopped by hand (HardStop.by)
STOP_TAKEN = ".taken"  # lab/STOP moved aside as the player starts (STOP.taken), its time read there (`_clear_stop`)
DOWN, UP, BACKOFF, HELD, STOPPING, GIVEN_UP = "down", "up", "backoff", "held", "stopping", "given_up"
# What holds a child (Child.hold): rechecked each tick (the alarm), every HELD_AGAIN_S or GAME_AGAIN_S, or never
HOLD_ALARM, HOLD_MUTEX, HOLD_HAND, HOLD_PORT, HOLD_GAME, HOLD_CLOSED = ("alarm", "mutex", "by hand", "port", "game",
                                                                         "closed")


@dataclass(frozen=True)
class ChildSpec:
    """A child: its `name`, its `argv` after `-m gamelab` (built at each start), its `log`, whether its Job kills it as
    its handle closes (`kill_on_close`), the environment names of the handles it inherits (`inherit`), its restart
    waits (`backoff`), its most restarts within STABLE_S (`most`; None: no limit), the s it's given to stop (`stop_s`),
    where it serves (`serves`: host and port, which must be free before it starts) and whether it starts only with the
    game's window there (`game`, the mini-map's window)."""
    name: str
    argv: Callable[[], list[str]]
    log: Path
    kill_on_close: bool
    inherit: tuple[str, ...] = ()
    backoff: tuple[float, ...] = (0.0,)
    most: int | None = None
    stop_s: float = 0.0
    serves: tuple[str, int] | None = None
    game: str | None = None


@dataclass
class Child:
    """A child as the Keeper keeps it: its process and Job (None while it's down), when it started (monotonic) and when
    Windows says it did (`created`), its restarts' times, its last exit code, its state (DOWN, UP, BACKOFF, HELD,
    STOPPING, GIVEN_UP), why, when it's due again (a restart, or a look at what holds it), what holds it, whether its
    episode paged, whether the Keeper killed it (an unclean end), a restart asked of it, a hold asked of it (why: its
    end holds it), its own inherited handles."""
    spec: ChildSpec
    proc: object = None
    job: object = None
    started_at: float | None = None
    created: int | None = None
    restarts: deque = field(default_factory=deque)
    marks: dict = field(default_factory=dict)  # (the player's) its logs' (size, file id) as it started (`mark`): its
                                               # end read after them
    last_exit: int | None = None
    state: str = DOWN
    why: str = ""
    due: float | None = None
    hold: str | None = None
    paged: bool = False
    killed: bool = False
    asked: str | None = None
    holding: str | None = None
    stop_by: float | None = None
    handles: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """What a child's end (or perceive's silence) leads to: the s before its restart (None: held, or given up: `state`),
    why in words, and whether to page."""
    wait_s: float | None
    why: str
    page: bool = False
    state: str | None = None
    hold: str | None = None


def restarts_within(child: Child, now: float) -> int:
    """The child's restarts within STABLE_S before `now`; none once it's been STABLE_S since its last start (it ran
    that long: its backoff reset)."""
    if child.started_at is not None and now - child.started_at >= STABLE_S:
        return 0
    return sum(1 for t in child.restarts if now - t < STABLE_S)


def _wait(backoff: tuple[float, ...], n: int) -> float:
    return backoff[min(n, len(backoff) - 1)]


def decide_perceive(code: int | None, child: Child, now: float, heard_at: float | None) -> Decision | None:
    """Perceive's end (`code`), or, up (`code` None), whether it's hung: up PERCEIVE_HUNG_S and its client silent as long
    (`heard_at`, monotonic; None: no client yet, not known) gives a kill and a restart at once; None: it's fine. Its
    stuck exit (EXIT_STUCK), or an end after the Keeper killed it, restarts at once; any other after PERCEIVE_BACKOFF_S
    by its restarts within STABLE_S, the PAGE_AT-th of them paging once an episode."""
    if code is None:
        if child.started_at is None or now - child.started_at < PERCEIVE_HUNG_S or heard_at is None:
            return None
        if now - heard_at < PERCEIVE_HUNG_S:
            return None
        return Decision(0.0, f"perceive silent {PERCEIVE_HUNG_S:g} s: killed")
    if code == service.EXIT_STUCK:
        return Decision(0.0, "perceive stuck: restarted")
    if child.killed:
        return Decision(0.0, f"perceive killed ({child.why or 'by the agent'}): restarted")
    n = restarts_within(child, now)
    wait = _wait(PERCEIVE_BACKOFF_S, n)
    return Decision(wait, f"perceive exited ({code}): restarted in {wait:g} s", page=n + 1 >= PAGE_AT and not child.paged)


def decide_player(code: int | None, child: Child, now: float, alarm_up: bool, console_tail: str,
                  stop_by_hand: bool, served: bool = False) -> Decision:
    """The player's end (`code`), or a start of it due: stopped by hand (`stop_by_hand`: a lab/STOP the Keeper didn't
    write there) held until `ctl resume`, with no page; held while the Lie Detector's alarm is up (`alarm_up`); held
    while a player outside the agent holds its mutex (`console_tail`, the end of its log and console, says another is
    running), a player that never served alone (`served` False): one that did held the mutex all its life, and that
    line is another's refusal to start beside it (a `player` run by hand); else restarted after PLAYER_BACKOFF_S by its
    restarts within STABLE_S."""
    if stop_by_hand:
        return Decision(None, BY_HAND, False, HELD, HOLD_HAND)
    if alarm_up:
        return Decision(None, "the Lie Detector alarm is up: held until it clears", False, HELD, HOLD_ALARM)
    if not served and ANOTHER_PLAYER in (console_tail or ""):
        return Decision(None, "a player outside the agent holds Local\\gamelab-player", False, HELD, HOLD_MUTEX)
    wait = _wait(PLAYER_BACKOFF_S, restarts_within(child, now))
    return Decision(wait, f"the player ended ({code}): restarted in {wait:g} s")


def decide_viewer(code: int | None, child: Child, now: float) -> Decision:
    """The viewer's end (`code`): closed by hand (0) not restarted until the agent's next start; else after
    VIEWER_BACKOFF_S, VIEWER_MOST times within STABLE_S, then given up."""
    if code == 0:
        return Decision(None, "closed by hand: not restarted until the agent's next start", False, HELD, HOLD_CLOSED)
    n = restarts_within(child, now)
    most = child.spec.most if child.spec.most is not None else VIEWER_MOST
    if n >= most:
        return Decision(None, f"given up: it ended {n + 1} times within {STABLE_S / 60:g} minutes (last: {code})",
                        False, GIVEN_UP)
    wait = _wait(VIEWER_BACKOFF_S, n)
    return Decision(wait, f"the viewer ended ({code}): restarted in {wait:g} s")


def stopped_cleanly(log_tail: str) -> bool:
    """Whether a player's log (its last lines: `tail`) says its end was clean: a "player stopped" with no "player
    started" after it, whatever else came after it. The player logs that line once its loop is over (control.player
    _serve: each plan's keys let go of by its own `finally`, and none taken after it), and lines can follow it from
    the process still ending: its `finally`'s ("couldn't remove player.json: ..." while another process reads that
    file), a watchdog's past its 30 s join, its leash's as the agent goes. A "player started" after it is another
    player's, which served; a log with no "player stopped" in it says nothing of the kind."""
    for line in reversed((log_tail or "").rstrip().splitlines()):
        if PLAYER_STARTED in line:
            return False
        if line.rstrip().endswith(PLAYER_STOPPED):
            return True
    return False


def none_served_since_a_clean_end(log_tail: str) -> bool:
    """Whether a player's log (its last lines: `tail`) shows nothing held by a player now: its last "player stopped"
    (a clean end) with no "player started" after it, only refusals to start since if anything (a player that never
    served took no plan: `unclean_end`'s `served`), `stopped_cleanly`'s rule. A log with no "player stopped" in it
    says nothing of the kind."""
    return stopped_cleanly(log_tail)


def unclean_end(code: int | None, killed: bool, log_tail: str, served: bool = True) -> bool:
    """Whether a player's end was unclean, its keys maybe held (they're let go of then): killed (its Job terminated by
    the Keeper), an exit code other than 0, or no "player stopped" in its log after its "player started"
    (`stopped_cleanly`: lines after that one are no matter). A clean end (lab/STOP, `clear-alarm` after a Truth Booth)
    let go of what its plans held in the player's own `finally`; and a player that never served (`served` False: its
    log since it started has no "player started", as when it refused to start with the Lie Detector's alarm up or
    beside another player) took no plan, so nothing held is its own."""
    if not served:
        return False
    return killed or code != 0 or not stopped_cleanly(log_tail)


def child_env(base: Mapping[str, str], character_id: str, pid: int | None = None) -> dict:
    """A child's environment (see the top): `base` (the agent's), unbuffered, one BLAS thread, GAMELAB_CHARACTER
    `character_id` always, GAMELAB_AGENT_CHILD the agent's pid (`pid`; None: this process's), no GAMELAB_PERCEIVE."""
    env = {k: v for k, v in base.items() if k.upper() != service.WHICH}
    env.update({"PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1", character.ENV: character_id,
                winsec.AGENT_CHILD_ENV: str(os.getpid() if pid is None else pid)})
    return env


def port_free(host: str, port: int) -> bool:
    """Whether `host`:`port` is free to serve on: a bind test, exclusive where Windows has it (a server on any address
    of that port refuses it too)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def game_there(title: str) -> bool:
    """Whether the game's window titled `title` is there now."""
    from .. import window
    try:
        window.find_game(title)
    except (RuntimeError, OSError):
        return False
    return True


def tail(path: Path, size: int = TAIL_BYTES, since: int = 0) -> str:
    """The last `size` bytes of a log as text, none of it before byte `since` (what a child wrote since it started:
    `since_mark`; past the log's end, all of it); "" with none."""
    try:
        with open(path, "rb") as f:
            end = f.seek(0, os.SEEK_END)
            f.seek(max(0, end - size, since if since <= end else 0))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def head(path: Path, since: int = 0, size: int = TAIL_BYTES * 2) -> str:
    """The first `size` bytes of a log from byte `since` (what a child wrote first since it started: `since_mark`; past
    the log's end, from its start) as text; "" with none."""
    try:
        with open(path, "rb") as f:
            end = f.seek(0, os.SEEK_END)
            f.seek(since if since <= end else 0)
            return f.read(size).decode("utf-8", errors="replace")
    except OSError:
        return ""


def mark(path: Path) -> tuple[int, int]:
    """A log as a child starts: its size and its file's id ((0, 0) with none; an id of 0 where Windows gives none)."""
    try:
        st = path.stat()
    except OSError:
        return 0, 0
    return st.st_size, st.st_ino


def since_mark(path: Path, marked: tuple[int, int]) -> int:
    """Where what a child wrote in log `path` since it started (`marked`: `mark`'s then) begins: at the size marked in
    the same file; at 0 in another, the one marked moved aside since and a new one begun (control.player._rotate_log as
    the player starts), told by its file id (with none, by a size short of the mark's)."""
    size, ident = marked
    try:
        st = path.stat()
    except OSError:
        return 0
    if ident and st.st_ino and st.st_ino != ident:
        return 0
    return size if size <= st.st_size else 0


def stop_time() -> int | None:
    """lab/STOP's modification time (ns) now; None with none."""
    try:
        return paths.STOP.stat().st_mtime_ns
    except OSError:
        return None


AS_MADE = object()  # (Keeper's `stop_known` not given: lab/STOP's time as the Keeper is made)
AS_ASKED = object()  # (Keeper.unhold's `seen` not given: lab/STOP's time as the unhold is asked)


def rotate(path: Path, limit: int = LOG_ROTATE_BYTES) -> None:
    """A log past `limit` bytes moved to <name>.1 (the one before it goes) as its child starts."""
    try:
        if path.stat().st_size > limit:
            path.replace(path.with_name(path.name + ".1"))
    except OSError:
        pass


def specs(features, map_id: Callable[[], int | None], title: str = "MapleStory") -> dict[str, ChildSpec]:
    """The agent's children by lab/settings.toml (`features`, gamelab.settings.Features): perceive on `map_id()` at each
    start (the controller's map; none: perceive's own default, which its lab/perceive.json says wasn't named, so that
    no map is ever resolved from it: gamelab.settings.map_source), without the rolling recording if [recording]
    rolling is off; the player; and the viewer by [agent] viewer: "web" the mini-map's page on viewer_host:viewer_port,
    "minimap" its window too (beside the game window titled `title`, which it waits for), "off" none."""
    rolling = features.recording.rolling

    def perceive() -> list[str]:
        m = map_id()
        return ["perceive", *(["--map", str(int(m))] if m else []), *([] if rolling else ["--no-record"])]
    out = {PERCEIVE: ChildSpec(PERCEIVE, perceive, service.log_path(), True, (service.STOP_EVENT_ENV,),
                               PERCEIVE_BACKOFF_S, None, PERCEIVE_STOP_S),
           PLAYER: ChildSpec(PLAYER, lambda: ["player"], paths.PLAYER_CONSOLE, False, (AGENT_ENV,), PLAYER_BACKOFF_S,
                             None, PLAYER_STOP_S)}
    agent = features.agent
    serve = ["--host", agent.viewer_host, "--port", str(agent.viewer_port)]
    if agent.viewer == "web":
        out[VIEWER] = ChildSpec(VIEWER, lambda: ["web", *serve], paths.VIEWER_LOG, True, (), VIEWER_BACKOFF_S,
                                VIEWER_MOST, 0.0, (agent.viewer_host, agent.viewer_port))
    elif agent.viewer == "minimap":
        def minimap() -> list[str]:
            m = map_id()
            return ["minimap", *(["--map", str(int(m))] if m else []), *serve]
        out[VIEWER] = ChildSpec(VIEWER, minimap, paths.VIEWER_LOG, True, (), VIEWER_BACKOFF_S, VIEWER_MOST, 0.0,
                                (agent.viewer_host, agent.viewer_port), title)
    return out


class Keeper:
    """The children kept running (see the top): `specs` by name, played as `character_id`, its lines through `log`,
    its pages through `page(title, text, critical)`, a player stopped by hand told through `hard_stop(by)` (the
    controller's HardStop), perceive's client last heard from as `heard_at()` says (the controller's; None: not
    known). `spawn`, `release` (the keys let go of: agent.keys.release_held) and `python` (the children's
    interpreter: agent.elevate.python) as the tests have them; looked up as they're called by default. `clock` and
    `sleep` its time's (monotonic). `stop_known`: lab/STOP's time as the agent took its mutex (None: none there),
    or its own touch's since as it adopted an orphan player (Agent._touch_stop): not by hand; by default, the time it
    has as the Keeper is made. Its children are changed on the main thread alone: from another, `restart`,
    `hold_player` and `unhold` (queued for its next tick: `hold_player` touches lab/STOP at once, and `unhold` is
    given its time as `ctl resume` came, or reads it then), `snapshot`, `pid` and `stopped_by_hand`."""

    def __init__(self, specs: Mapping[str, ChildSpec], character_id: str, *, log: Callable[[str], None] = print,
                 page: Callable[[str, str, bool], None] | None = None, hard_stop: Callable[[str], None] | None = None,
                 heard_at: Callable[[], float | None] | None = None, spawn=None, release=None, python=None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 stop_known=AS_MADE):
        self.children = {name: Child(spec) for name, spec in specs.items()}
        self.character_id, self.log, self.page, self.hard_stop = character_id, log, page, hard_stop
        self.heard_at, self.spawn, self.release, self.python = heard_at, spawn, release, python
        self.clock, self.sleep = clock, sleep
        self.changed = False     # a child started or ended at the last tick (the marker's children written)
        self._stop_known = stop_time() if stop_known is AS_MADE else stop_known  # lab/STOP's time as the Keeper knows
        # it (None: none): the one there as the agent took its mutex, then its own touches' (`_touch_stop`) and the one
        # `ctl resume` lifted; a STOP with another time is by hand (`_stop_by_hand`: that time alone decides), one
        # touched while the agent started among them
        self._requests: list[tuple[str, str, str, int | None]] = []  # (kind, name, why, lab/STOP's time as asked)
        self._lock = threading.Lock()  # (the requests)
        self._stop_lock = threading.RLock()  # (lab/STOP's touch, move and delete by the Keeper, from any thread, and
        # what it knows of it: _stop_known, _holds)
        self._holds = 0  # holds asked (`hold_player`) that no tick has applied yet: no player is started meanwhile
        self._self_handle: int | None = None  # this process's handle, inheritable (the player's leash), made once

    # --- from any thread ------------------------------------------------------------------------------------------

    def restart(self, name: str, why: str) -> None:
        """Child `name` restarted at the main thread's next tick; never one held by hand or for the alarm
        (`_restart`). AgentPort's (agent.host), for the controller to ask ([AGT] 5.3: after the player's plans time
        out again and again, say), which asks none yet: a silent perceive is the Keeper's own look (`heard_at`), and a
        player whose plans keep timing out isn't restarted by anyone."""
        with self._lock:
            self._requests.append(("restart", name, why, None))

    def hold_player(self, why: str) -> None:
        """The player stopped and held until `unhold` (the hard stop's, `ctl stop --now`: `why` what its state says):
        lab/STOP touched now, on the asking thread (the Keeper's own: the player stops within its step, whatever plan
        comes after the Supervisor's cut, perceive's lie tracker's moves and Violetta's clicks among them; no player
        is started until a tick has applied the hold), then at the main thread's next tick stopped as a restart stops
        it (lab/STOP again, its plans cut unless the Lie Detector's alarm is up, killed past PLAYER_STOP_S) and held,
        not started again (`_hold`). A STOP that can't be touched now is said, and the tick touches it."""
        with self._stop_lock:
            self._holds += 1
            with self._lock:
                self._requests.append(("hold", PLAYER, why, None))
            try:
                self._touch_stop()
            except OSError as e:
                self.log(f"agent: lab/STOP not touched as the hold was asked ({type(e).__name__}: {e}): the next tick "
                         f"touches it")

    def unhold(self, name: str, why: str, seen=AS_ASKED) -> None:
        """Child `name` started again once it's held or given up (`ctl resume`), at the main thread's next tick
        (`_unhold`): the player with the lab/STOP there as it was asked lifted, `seen` its time then (Agent._resume
        reads it as `ctl resume` comes, before the controller's resume; not given: read now, on the asking thread).
        One touched after it, before that tick or after, holds the player again by hand and tells the controller; one
        a hold is still stopping is started again at its end; one not held (running, ended and not seen yet by that
        tick, or in its backoff) is restarted by its policy, that STOP lifted all the same."""
        with self._stop_lock:
            if seen is AS_ASKED:
                seen = stop_time()
            with self._lock:
                self._requests.append(("unhold", name, why, seen))

    def stopped_by_hand(self, seen: int | None) -> bool:
        """Whether a lab/STOP the Keeper didn't write is there now (from any thread) other than the one there at `seen`
        (its time as `ctl resume` was asked: the STOP that resume lifts): someone's stop since (`stop-player`, the file
        touched), a hard stop of its own (Agent._resume: no unhold then)."""
        return self._stop_by_hand((seen,))

    def pid(self, name: str) -> int | None:
        """Child `name`'s pid while it runs (the controller's ServiceClient checks perceive's pipe is its); else None."""
        child = self.children.get(name)
        proc = None if child is None else child.proc
        return None if proc is None else proc.pid

    def pids(self) -> dict:
        """The children running, by name: {pid, created} (the crash marker's `children`; the main thread's)."""
        return {name: {"pid": c.proc.pid, "created": c.created} for name, c in self.children.items()
                if c.proc is not None}

    def snapshot(self) -> dict:
        """Each child now (`ctl status`, from any thread while the main thread changes them: each child's fields read
        once, its restarts copied whole before they're counted): its pid, state, why, s up, restarts within STABLE_S,
        last exit and its Job's pids."""
        now, out = self.clock(), {}
        for name, c in self.children.items():
            proc, job, started_at, restarts = c.proc, c.job, c.started_at, list(c.restarts)
            try:
                job_pids = [] if job is None else job.pids()
            except Exception:
                job_pids = []
            out[name] = {"pid": None if proc is None else proc.pid, "state": c.state, "why": c.why or None,
                         "up_s": None if proc is None or started_at is None else round(now - started_at, 1),
                         "restarts": sum(1 for t in restarts if now - t < STABLE_S), "last_exit": c.last_exit,
                         "job_pids": job_pids}
        return out

    # --- the main thread ------------------------------------------------------------------------------------------

    def start(self, name: str) -> None:
        """Child `name` started now (its first start), if it's one of the specs."""
        child = self.children.get(name)
        if child is not None and child.proc is None:
            self._try_start(child, self.clock())

    def tick(self, now: float | None = None) -> bool:
        """One look at the children (the main thread's, every KEEP_S): the restarts, holds and unholds asked meanwhile,
        each on its own (one that fails is said and the others applied: a hold, the hard stop's, never lost to a
        restart's failure before it), then each child's end, its silence (perceive), a stop asked of it that's overdue
        (a restart's, a hold's), a lab/STOP by hand while the player is down (held by hand at once, the controller
        told: its backoff, held for the alarm or another player's mutex), or its restart or what holds it when they're
        due. Whether a child started or ended (the crash marker's children are written again)."""
        now = self.clock() if now is None else now
        self.changed = False
        with self._lock:
            requests, self._requests = self._requests, []
        for kind, name, why, seen in requests:
            if kind == "hold":  # (applied now: no start of the player waits for it any more)
                with self._stop_lock:
                    self._holds -= 1
            child = self.children.get(name)
            if child is None:
                continue
            try:
                if kind == "unhold":
                    self._unhold(child, why, now, seen)
                else:
                    {"restart": self._restart, "hold": self._hold}[kind](child, why, now)
            except Exception as e:  # (said; what it changed before it failed stands)
                self.log(f"agent: {name}'s {kind} ({why}) failed: {type(e).__name__}: {e}")
        for child in self.children.values():
            if child.proc is not None:
                code = child.proc.poll()
                if code is None:
                    self._up(child, now)
                else:
                    self._ended(child, code, now)
            elif child.spec.name == PLAYER and child.hold != HOLD_HAND and self._stop_by_hand():
                self._hold_by_hand(child, now)
            elif child.state in (BACKOFF, HELD) and child.due is not None and now >= child.due:
                self._due(child, now)
        return self.changed

    def _up(self, child: Child, now: float) -> None:
        """A child running: perceive silent too long killed (decide_perceive), a stop asked of it overdue killed."""
        if child.spec.name == PERCEIVE and not child.killed:
            try:
                heard = None if self.heard_at is None else self.heard_at()
            except Exception as e:
                heard = None
                self.log(f"agent: perceive's client not asked when it last heard ({type(e).__name__}: {e})")
            decision = decide_perceive(None, child, now, heard)
            if decision is not None:
                self.log(f"agent: {decision.why}")
                self._kill(child, decision.why)
        if child.stop_by is not None and now >= child.stop_by and not child.killed:
            self.log(f"agent: {child.spec.name} didn't stop in {child.spec.stop_s:g} s: killed")
            self._kill(child, child.asked or child.holding or "it didn't stop")

    def _kill(self, child: Child, why: str) -> None:
        child.killed, child.why = True, why
        child.job.terminate()

    def _ended(self, child: Child, code: int, now: float) -> None:
        """A child's end (see the top): its Job terminated and closed first, its own handles closed, then its policy
        applied."""
        name, up = child.spec.name, now - (child.started_at or now)
        self._finish(child, code)
        self.changed = True
        if up >= STABLE_S:  # (its backoff reset, a new episode)
            child.restarts.clear()
            child.paged = False
        while child.restarts and now - child.restarts[0] >= STABLE_S:
            child.restarts.popleft()
        self.log(f"agent: {name} ended ({code}) after {up:.0f} s" + (f": {child.why}" if child.killed else ""))
        if child.holding is not None:  # (a hold asked: held, until `unhold`)
            if name == PLAYER:
                self._player_keys(child, code)
            decision = Decision(None, child.holding, False, HELD, HOLD_HAND)
        elif child.asked is not None:  # (a restart asked: at once)
            if name == PLAYER:
                self._player_keys(child, code)
            decision = Decision(0.0, f"restarted: {child.asked}")
        elif name == PERCEIVE:
            decision = decide_perceive(code, child, now, None)
        elif name == PLAYER:
            decision = self._player_ended(child, code, now)
        else:
            decision = decide_viewer(code, child, now)
        self._apply(child, decision, now)

    def _finish(self, child: Child, code: int | None) -> None:
        """A child gone: its Job terminated (what it left: perceive's lie tracker after its os._exit) and closed, its
        own inherited handles closed, its exit kept."""
        job, child.proc, child.job = child.job, None, None
        if job is not None:
            try:
                job.terminate()
            finally:
                job.close()
        for handle in child.handles.values():
            jobs.close(handle)
        child.handles, child.last_exit, child.stop_by = {}, code, None

    def _player_ended(self, child: Child, code: int, now: float) -> Decision:
        """The player's end: stopped by hand if a lab/STOP the Keeper didn't write is there (`_stop_by_hand`: whatever
        its log says, as the STOP asked; the controller told: HardStop); its keys let go of if it ended uncleanly
        (`unclean_end`); then its policy (decide_player), on its log's and console's lines since it started (another
        player's mutex for one that never served alone: `_served`)."""
        log_tail, served = self._log_tail(child), self._served(child)
        by_hand = self._stop_by_hand()
        self._player_keys(child, code, log_tail, served)
        console = tail(child.spec.log, since=since_mark(child.spec.log, child.marks.get("console", (0, 0))))
        decision = decide_player(code, child, now, client.alarm_up(), log_tail + "\n" + console, by_hand, served)
        if by_hand:
            self._tell_hard_stop()
        return decision

    def _log_tail(self, child: Child) -> str:
        """The player's own log (paths.PLAYER_LOG) since it started: its last lines."""
        return tail(paths.PLAYER_LOG, since=since_mark(paths.PLAYER_LOG, child.marks.get("log", (0, 0))))

    def _served(self, child: Child) -> bool:
        """Whether the player served: its log since it started, in the log it moved aside to start a new one too, has
        "player started" (one that refused to start, with the Lie Detector's alarm up or beside another player, took
        no plan and held no mutex)."""
        return PLAYER_STARTED in head(paths.PLAYER_LOG, since_mark(paths.PLAYER_LOG, child.marks.get("log", (0, 0))))

    def _player_keys(self, child: Child, code: int | None, log_tail: str | None = None,
                     served: bool | None = None) -> None:
        """The player's keys let go of after an unclean end alone (`unclean_end`: never one that didn't serve,
        `_served`)."""
        served = self._served(child) if served is None else served
        if not unclean_end(code, child.killed, self._log_tail(child) if log_tail is None else log_tail, served):
            return
        try:
            (self.release or _release_held)(self.log)
        except Exception as e:
            self.log(f"agent: the player's keys not let go of ({type(e).__name__}: {e})")

    def _stop_by_hand(self, lifted: tuple = ()) -> bool:
        """Whether a lab/STOP the Keeper didn't write is there (someone's `stop-player`, or the file touched): one with
        another time than the one it knows (the one there as the agent took its mutex, its own touches' since, the one
        `ctl resume` lifted) and than `lifted`'s (the one there as `ctl resume` was asked: `unhold`)."""
        with self._stop_lock:
            now = stop_time()
            return now is not None and now != self._stop_known and now not in lifted

    def _tell_hard_stop(self) -> None:
        """The controller told of a player stopped by hand (HardStop: nothing more is sent)."""
        if self.hard_stop is None:
            return
        try:
            self.hard_stop(STOP_BY_HAND)
        except Exception as e:
            self.log(f"agent: the controller not told of the hard stop ({type(e).__name__}: {e})")

    def _hold_by_hand(self, child: Child, now: float) -> None:
        """The player, down, held by hand until `ctl resume` (a lab/STOP the Keeper didn't write: found at a tick while
        it's down, or before its start), and the controller told then (HardStop)."""
        self._apply(child, decide_player(child.last_exit, child, now, False, "", True), now)
        self._tell_hard_stop()

    def _apply(self, child: Child, decision: Decision, now: float) -> None:
        name = child.spec.name
        if decision.page and not child.paged:
            child.paged = True
            self._page("Perception keeps failing", f"{name} has ended {restarts_within(child, now) + 1} times in "
                                                  f"{STABLE_S / 60:g} minutes: {decision.why}")
        child.why, child.asked, child.holding, child.killed = decision.why, None, None, False
        if decision.wait_s is None:
            child.state, child.hold = decision.state or HELD, decision.hold
            child.due = {HOLD_ALARM: now, HOLD_MUTEX: now + HELD_AGAIN_S}.get(decision.hold)
            self.log(f"agent: {name}: {decision.why}")
            return
        child.restarts.append(now)
        if decision.wait_s <= 0:
            self.log(f"agent: {name}: {decision.why}")
            self._try_start(child, now)
        else:
            child.state, child.hold, child.due = BACKOFF, None, now + decision.wait_s
            self.log(f"agent: {name}: {decision.why}")

    def _due(self, child: Child, now: float) -> None:
        """A child's restart due, or a look at what holds it: the alarm cleared (the player restarted by its policy; a
        lab/STOP by hand that came while the alarm held it was found at the tick it came, `tick`), the mutex, the port,
        the game window looked at again (`_try_start`)."""
        if child.state == HELD and child.hold == HOLD_ALARM:
            if client.alarm_up():
                child.due = now
                return
            self._apply(child, decide_player(child.last_exit, child, now, False, "", False), now)
            return
        self._try_start(child, now)

    def _restart(self, child: Child, why: str, now: float) -> None:
        """A restart asked (`restart`): none of a child held by hand (lab/STOP's, a hold's: until `ctl resume`; the
        viewer closed) or for the Lie Detector's alarm, nor of one a hold is stopping (said); none of a player running
        with a lab/STOP by hand there (touched while it ran: the Keeper's own touch would take it for its own, and the
        restart undo it), held by hand at its end instead, killed if it hasn't stopped in PLAYER_STOP_S, and the
        controller told; one down started now; perceive and the viewer killed (their end restarts them at once); the
        player stopped as `stop_player` does, but without waiting here: killed if it hasn't stopped PLAYER_STOP_S after
        the first ask (each tick looks; asked again, as a hung player's plans keep timing out, its deadline stays), then
        lab/STOP and its plans cut unless the alarm is up (`_stop_asked`)."""
        if child.holding is not None or (child.state == HELD and child.hold in (HOLD_HAND, HOLD_CLOSED, HOLD_ALARM)):
            self.log(f"agent: {child.spec.name} not restarted ({why}): {child.holding or child.why}")
            return
        if child.spec.name == PLAYER and child.proc is not None and self._stop_by_hand():
            self.log(f"agent: {child.spec.name} not restarted ({why}): {BY_HAND}")
            child.state, child.asked, child.holding = STOPPING, None, BY_HAND
            if child.stop_by is None:
                child.stop_by = now + (child.spec.stop_s or PLAYER_STOP_S)
            self._tell_hard_stop()
            return
        self.log(f"agent: {child.spec.name} restarted: {why}")
        if child.proc is None:
            child.asked = None
            self._try_start(child, now)
            return
        child.asked = why
        if child.spec.name != PLAYER:
            self._kill(child, why)
            return
        if child.stop_by is None:  # (set by the first ask: one asked again, its plans timing out, doesn't put it off)
            child.stop_by = now + (child.spec.stop_s or PLAYER_STOP_S)
        self._stop_asked()

    def _hold(self, child: Child, why: str, now: float) -> None:
        """A hold asked of the player (`hold_player`, which touched lab/STOP as it was asked): one down held by hand
        now; one running stopping, held by hand at its end (`_ended`), killed if it hasn't stopped in PLAYER_STOP_S
        (each tick looks); then lab/STOP again (the Keeper's) and its plans cut unless the alarm is up (`_stop_asked`):
        the hold stands whatever they do."""
        self.log(f"agent: {child.spec.name} held: {why}")
        child.asked = None
        if child.proc is None:
            child.state, child.hold, child.why, child.due, child.holding = HELD, HOLD_HAND, why, None, None
        else:
            child.state, child.holding = STOPPING, why
            if child.stop_by is None:
                child.stop_by = now + (child.spec.stop_s or PLAYER_STOP_S)
        self._stop_asked()

    def _unhold(self, child: Child, why: str, now: float, seen: int | None = None) -> None:
        """A child held or given up started now (`unhold`, `ctl resume`: the player with the lab/STOP there as it was
        asked lifted, `seen` its time then, a STOP by hand among them; one touched since by someone holds it by hand
        again, the controller told), its restarts and its episode's page forgotten. A player that isn't started now
        (still stopping for a hold, the hard stop's or a restart's held by hand; or not held: running, ended and not
        seen yet by this tick, which looks at it next, or waiting out its backoff) has the lab/STOP there now taken as
        the Keeper's own all the same if it's that one or the Keeper's, so the start its end or its backoff leads to
        deletes it: one stopping for a hold is started again at its end, one not held restarted by its policy, neither
        held by hand nor told as a hard stop for the STOP lifted. One touched since by someone stands: the player held
        by hand at its end or at the next tick's look while it's down, the controller told (at once, for one stopping
        for a hold)."""
        if child.proc is not None or child.state not in (HELD, GIVEN_UP, DOWN):  # (not started now)
            if child.spec.name != PLAYER:
                return
            with self._stop_lock:
                there = stop_time()
                by_hand = there is not None and there not in (self._stop_known, seen)
                lifted = not by_hand and there is not None and there != self._stop_known
                if not by_hand:
                    self._stop_known = there
            if child.holding is None:  # (its end or its backoff restarts it by its policy)
                if lifted:
                    self.log(f"agent: {child.spec.name}: lab/STOP lifted ({why}): it's restarted by its policy")
                return
            if by_hand:  # (someone's stop again since `ctl resume` was asked: it stands)
                self.log(f"agent: {child.spec.name} not started again ({why}): {BY_HAND}")
                child.holding, child.asked = BY_HAND, None
                self._tell_hard_stop()
                return
            self.log(f"agent: {child.spec.name} started again once it's stopped: {why}")
            child.holding, child.asked = None, why
            return
        self.log(f"agent: {child.spec.name} started again: {why}")
        child.restarts.clear()
        child.paged, child.hold = False, None
        self._try_start(child, now, resume=True, seen=seen)

    def _try_start(self, child: Child, now: float, resume: bool = False, seen: int | None = None) -> None:
        """Child started now, unless what it needs isn't there: its port taken (held, looked at again every
        HELD_AGAIN_S) or no game window for the mini-map's (GAME_AGAIN_S); the player, unless a lab/STOP the Keeper
        didn't write is there (held by hand and the controller told, but at `ctl resume` (`resume`) the one there as
        it was asked: `seen`), with the STOP there deleted first (`_clear_stop`, which decides on the very file it
        deletes; the agent's player keeps one it finds as it starts), nor while a hold asked is still to be applied
        (`hold_player`: DOWN, the next tick holds it). One that can't be started is said and tried again by its policy,
        as after an end."""
        spec = child.spec
        if spec.name == PLAYER:
            may = self._clear_stop(resume, seen)
            if may is None:  # (the hard stop's hold asked meanwhile: its STOP kept, applied at the next tick)
                self.log(f"agent: {spec.name} not started: a hold was asked (applied at the next tick)")
                child.state, child.hold, child.why, child.due = DOWN, None, "a hold asked: held at the next tick", None
                return
            if not may:  # (by hand, while it was down or as it starts)
                self._hold_by_hand(child, now)
                return
        if spec.serves is not None and not port_free(*spec.serves):
            self._held(child, now, HOLD_PORT, HELD_AGAIN_S, f"port {spec.serves[1]} taken (another `gamelab web`?): "
                                                            f"looked at again every {HELD_AGAIN_S:g} s")
            return
        if spec.game is not None and not game_there(spec.game):
            self._held(child, now, HOLD_GAME, GAME_AGAIN_S, "no game window to put it beside: it starts with one")
            return
        rotate(spec.log)
        handles, own = {}, {}
        try:
            for env_name in spec.inherit:
                if env_name == AGENT_ENV:
                    if self._self_handle is None:
                        self._self_handle = jobs.inheritable_self()
                    handles[env_name] = self._self_handle
                else:  # (perceive's stop event: one a start)
                    handles[env_name] = own[env_name] = jobs.inheritable_event()
            argv = [str(self.python or _python()), "-u", "-X", "utf8", "-m", "gamelab", *spec.argv()]
            env = child_env(os.environ, self.character_id)
            marks = {}
            if spec.name == PLAYER:
                marks = {"log": mark(paths.PLAYER_LOG), "console": mark(spec.log)}
            proc, job = (self.spawn or jobs.spawn)(argv, env, spec.log, spec.kill_on_close, handles)
        except Exception as e:
            for handle in own.values():
                jobs.close(handle)
            self.log(f"agent: {spec.name} not started ({type(e).__name__}: {e})")
            child.started_at, child.killed, child.asked, child.holding = now, False, None, None
            self._apply(child, self._decide_failed(child, now), now)
            return
        child.proc, child.job, child.handles, child.marks = proc, job, own, marks
        child.started_at, child.created = now, client.started(proc.pid)
        child.state, child.hold, child.due, child.killed, child.asked, child.stop_by = UP, None, None, False, None, None
        child.why, child.holding = "", None
        self.changed = True
        self.log(f"agent: {spec.name} started (pid {proc.pid}): {' '.join(spec.argv())}")

    def _decide_failed(self, child: Child, now: float) -> Decision:
        """A start that failed, as an end of its kind (exit code -1: none)."""
        if child.spec.name == PERCEIVE:
            return decide_perceive(-1, child, now, None)
        if child.spec.name == PLAYER:
            return decide_player(-1, child, now, False, "", False)
        return decide_viewer(-1, child, now)

    def _held(self, child: Child, now: float, hold: str, again: float, why: str) -> None:
        if child.hold != hold or child.why != why:
            self.log(f"agent: {child.spec.name}: {why}")
        child.state, child.hold, child.why, child.due = HELD, hold, why, now + again

    def _page(self, title: str, text: str, critical: bool = False) -> None:
        if self.page is None:
            return
        try:
            self.page(title, text, critical)
        except Exception as e:
            self.log(f"agent: page not sent ({type(e).__name__}: {e}): {title}")

    def _stop_asked(self) -> None:
        """The player asked to stop: lab/STOP first, the Keeper's own (`_touch_stop`: the time its touch gave it known),
        which the player reads inside a plan too (the plan playing cut short at its next key, every key let go) as
        between plans; then every plan cut unless the Lie Detector's alarm is up (they're her retreat's or the test's
        then: behavior.guard's rule). A cut that fails is said: the STOP stops the player all the same."""
        with self._stop_lock:
            self._touch_stop()
        try:
            if not client.alarm_up():
                client.cut_running()
        except Exception as e:
            self.log(f"agent: the player's plans not cut ({type(e).__name__}: {e}): lab/STOP stops it all the same")

    def _touch_stop(self) -> None:
        """lab/STOP touched by the Keeper, its own (the time its touch gave it known: `_stop_known`, which alone tells
        it from one by hand), with `_stop_lock` held (the main thread's stop, or `hold_player` on the asking thread)."""
        paths.STOP.parent.mkdir(parents=True, exist_ok=True)
        paths.STOP.touch()
        self._stop_known = stop_time()

    def _clear_stop(self, resume: bool = False, seen: int | None = None) -> bool | None:
        """Before the player starts: whether it may (None: not while a hold asked is still to be applied, `hold_player`,
        its STOP kept: the next tick holds the player). Not with a lab/STOP the Keeper didn't write there (by hand:
        kept, the player held), but at `ctl resume` (`resume`) the one there as it was asked (`seen`, its time then:
        one touched since by someone is by hand all the same). A STOP is left to a player outside the agent that holds
        the mutex (this one refuses to start beside it: the STOP stops that one, an orphan's that its leash wrote among
        them); any other is deleted (it keeps one it finds as it starts: one touched since stops it at once, as asked),
        decided on the very file deleted: moved aside first (STOP_TAKEN) and its time read there, so one touched by
        hand since it was looked at (someone's `stop-player` as the player starts or as `ctl resume` is applied) is put
        back and kept, never deleted unread. One that can't be moved is said, and the player started stops at once.
        All under `_stop_lock`: no hold's touch comes between its look and its delete."""
        lifted = (seen,) if resume else ()
        with self._stop_lock:
            if self._holds:
                return None
            if self._stop_by_hand(lifted):
                return False
            if player.running():
                return True
            taken = paths.STOP.with_name(paths.STOP.name + STOP_TAKEN)
            try:
                paths.STOP.replace(taken)
            except FileNotFoundError:
                self._stop_known = None
                return True
            except OSError as e:
                self._stop_known = stop_time()
                self.log(f"agent: lab/STOP not deleted ({type(e).__name__}: {e}): the player started stops at once")
                return True
            try:
                moved = taken.stat().st_mtime_ns
            except OSError:
                moved = None
            if moved is not None and moved != self._stop_known and moved not in lifted:  # (by hand, touched since)
                try:
                    taken.replace(paths.STOP)
                except OSError as e:  # (held by hand all the same)
                    self.log(f"agent: lab/STOP by hand not put back ({type(e).__name__}: {e}): it's {taken.name}")
                return False
            try:
                taken.unlink(missing_ok=True)
            except OSError as e:
                self.log(f"agent: {taken.name} not deleted ({type(e).__name__}: {e})")
            self._stop_known = None
            return True

    # --- the agent's shutdown (the main thread's, once its loop has ended) -----------------------------------------

    def stop_player(self, wait_s: float = PLAYER_STOP_S) -> bool:
        """The player stopped ([AGT] 7.1; the shutdown's, on the main thread once its loop has ended: the hard stop's
        is `hold_player`): lab/STOP (the Keeper's) and its plans cut unless the alarm is up (`_stop_asked`), `wait_s`
        for it to end; else its Job killed and its keys let go of (an unclean end: `unclean_end`). Afterwards it's due
        again by its policy at the next tick (none comes in the shutdown). Whether it ended by itself (or wasn't
        running)."""
        child = self.children.get(PLAYER)
        self._stop_asked()
        if child is None or child.proc is None:
            return True
        child.state, child.asked, child.holding = STOPPING, None, None
        deadline = self.clock() + wait_s
        while child.proc.poll() is None and self.clock() < deadline:
            self.sleep(POLL_S)
        code = child.proc.poll()
        ended = code is not None
        if not ended:
            self.log(f"agent: the player didn't stop in {wait_s:g} s: its Job killed")
            child.killed = True
            child.job.terminate()
        self._finish(child, code)
        self._player_keys(child, code)
        now = self.clock()
        decision = decide_player(code, child, now, client.alarm_up(), "", False)  # (the Keeper's own STOP: by policy)
        if decision.wait_s is None:
            child.state, child.hold, child.why = HELD, decision.hold, decision.why
            child.due = now if decision.hold == HOLD_ALARM else None
        else:
            child.restarts.append(now)
            child.state, child.hold, child.why, child.due = BACKOFF, None, decision.why, now + decision.wait_s
        child.killed = False
        self.changed = True
        self.log("agent: the player stopped" + (" (killed)" if not ended else "") + f": {child.why}")
        return ended

    def stop_viewer(self) -> None:
        """The viewer's Job killed (it only reads files): DOWN."""
        child = self.children.get(VIEWER)
        if child is not None and child.proc is not None:
            code = child.proc.poll()
            self._finish(child, code)
            child.state, child.why = DOWN, "stopped"

    def stop_perceive(self, wait_s: float = PERCEIVE_STOP_S) -> bool:
        """Perceive stopped on its event (as on Ctrl+C: its recording's queued saves written), `wait_s` for it to end;
        still running, its Job killed, unless `wait_s` is 0 (the Job's close kills it: `close`). Whether it ended."""
        child = self.children.get(PERCEIVE)
        if child is None or child.proc is None:
            return True
        for handle in child.handles.values():
            jobs.set_event(handle)
        deadline = self.clock() + wait_s
        while child.proc.poll() is None and self.clock() < deadline:
            self.sleep(POLL_S)
        code = child.proc.poll()
        if code is None and wait_s <= 0:
            child.state, child.why = STOPPING, "its Job's close ends it"
            return False
        if code is None:
            self.log(f"agent: perceive didn't stop in {wait_s:g} s: its Job killed")
            child.job.terminate()
        self._finish(child, code)
        child.state, child.why = DOWN, "stopped"
        return code is not None

    def close(self) -> None:
        """Every Job handle closed (a kill-on-close Job's processes killed with it: perceive's, the viewer's; never the
        player's, which its leash stops), and every handle the children inherited."""
        for child in self.children.values():
            job, child.job = child.job, None
            if job is not None:
                job.close()
            for handle in child.handles.values():
                jobs.close(handle)
            child.handles = {}
        handle, self._self_handle = self._self_handle, None
        jobs.close(handle)


def _python():
    from .elevate import python
    return python()


def _release_held(log):
    from .keys import release_held
    return release_held(log)
