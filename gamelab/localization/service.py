"""The perception service: the game looked at every frame by one process that runs at all times (`python -m gamelab
perceive`, kept up by the agent while it runs, its child: `python -m gamelab run`; by the babysitter before S1), the
latest of what it saw handed to every command that asks, and published for the mini-map. (The user, 2026-10-25:
"perception should just always run and the other modules just work based on latest perception result"; and, asked
how: "run one shared perception process at all times".)

What it runs is the feed's frame loop (localization.feed.run: one pass of the world step a frame, localization.
worldstate: her look and the whole screen's search at once, her place, the HUD and her touches, the monsters matched to
their tracks, the drops) on the screen (perception.frames.ScreenFrames, the process's one DXGI duplication:
capture.shared). It never sends a key and never brings the game forward; it waits for the game window when there's
none. Only one runs on the PC (a named mutex, MUTEX). It looks at one pace whoever is attached (the user, 2026-10-26:
"Run the perception at the same rate between hunt and idle. The idea is perception is running as a constant thing and
hunt is only a consumer of it"): HZ frames a second (localization.rate: 15 since 2026-10-30, everything once a frame:
"I meant everything at 15 fps"); what a command asks for goes into the next frame due (feed.run: no frame of its own),
and the drops it asks for are searched on it, besides a strip of drops in view by rotation every third frame placed
firmly in height (worldstate.DROPS_STRIPS, DROPS_EVERY_S; SCHEDULE, HUNTING alike). Her throws are known to the tracker while a command
that tells them is attached. Its telemetry is `watch`'s was (a scene 10 times a second, the tracks twice, the events,
her EXP: `Publisher`), in <time>-perceive.jsonl, and every 10 s the pass's pace and time (a 'perf' record, as its
console line says them: `Perf`).
It keeps the rolling recording too (control.recording, handed to it by `perceive`: its own frames, every one, the last 5
minutes in memory; `perceive --no-record` without), which `gamelab recorder` kept with a capture of its own until
2026-10-26. And while the Lie Detector's alarm is up, its frames go to the mini-game's target tracking too
(control.lie_tracking, handed to it by `perceive`: the newest frame kept, the tracker in a process of its own), which
replaced the player's YOLO shadow on 2026-11-02. And every DIALOG_LOOK_S, whatever the alarm, it looks for the Lie
Detector's pass dialog on its own frames at the game's own size (perception.violetta.OkDialog), each state saying what
the last look saw (WorldState.pass_dialog: seen, not seen, not known), which the agent holds her moves back by; it
never clicks it (control.violetta_live's watcher does, among its lie_tracking).

The commands are its clients (`ServiceClient`, a localization.feed.Feed: what Senses reads), attaching and detaching
as they start and end, any number at once, none of them its children:
- a named pipe (multiprocessing.connection, ADDRESS, an authkey kept in lab/perceive.json beside its pid) to each:
  down it each frame's state (plain data, a few KB, pickled once) by a writer thread of the client's own, so a client
  that doesn't read never holds up the frame loop (its queue keeps the newest QUEUE_KEEP; the older are dropped,
  counted, and a `gap` said); up it what the command asks: `hello` (its name, pid, whether it sends keys, tells her
  throws, wants the hunt's pace, its map), `ask` (what to search on the next frame: localization.worldstate.Asks,
  merged with the others'), `throw`, `full` (the next frame at full size: the pet's panels, the pick-up log's OCR),
  `status`, `bye`;
- the frames in shared memory (localization.feed.Ring: RING_SLOTS look frames, FULL_SLOTS full-size ones), each
  run's own (`epoch`): when the map changes (a command that hunts names another, or one that acts while none hunts:
  Service._hello) or the game is first seen, a new run with new rings, told to every client.
A client gone (its pipe closed) is dropped. A client of a service gone (or silent SILENT_S) reconnects every
RECONNECT_S, and starts one (`ensure`: detached, through WMI as the babysitter does, so it outlives the command) at
most every ENSURE_EVERY_S, never while the agent runs (`python -m gamelab run`: its perceive is its child), nor from
one of the agent's children. A service whose frame loop hangs ends itself (STUCK_S), for another to be started. The
agent stops its perceive with an event it hands it (STOP_EVENT_ENV, `stop_on_event`), through `close` as Ctrl+C.

Measured before it was built (D:/MapleHelper-scratch/perceive: README, The perception service): a state reaches a
client 0.13-0.25 ms after it goes, a frame copies out of the ring in 1-1.6 ms, and a client that never read held the
frame loop up for 10.5 s with the writes in the loop, none with a writer thread per client.

What the pipe, the rings and the mutex let in (the plan's S1, gamelab.winsec): `perceive` makes them for this user,
SYSTEM and the administrators alone, at a Medium label (`sddl`: winsec.for_user()), its pipe rejecting remote clients;
what it takes from a client is unpickled with no class but Asks (`inbound`: an elevated perceive unpickled whatever an
unelevated process sent it); and a client that's told whose perceive it's for (`server_pid`, the agent's) checks the
pipe's server is that process before it unpickles a thing of it.
"""

import ctypes
import io
import json
import multiprocessing.connection
import os
import pickle
import secrets
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .. import character, gcstats, paths, telemetry, window, winsec
from ..perception.framecheck import BadLook, Problem
from ..screen import Geometry, geometry
from . import feed
from .feed import Feed, Ring, Runner, frame_shape, newest_fresh, newest_frame, to_ask
from .tracking import Event
from .worldstate import Asks, Schedule, WorldState, WorldStep, to_scene

ADDRESS = r"\\.\pipe\gamelab-perceive"
MUTEX = "Local\\gamelab-perceive"
# `perceive --frames` (saved frames, offline) has a pipe, mutex and info file of its own: the live service starts and is
# reached beside it (with the live ones, a run of it on the PC kept the service from starting, and a command from the
# same checkout acted on saved frames). A command reaches it with GAMELAB_PERCEIVE=saved (`which`), and starts none.
SAVED_ADDRESS = ADDRESS + "-saved"
SAVED_MUTEX = MUTEX + "-saved"
WHICH = "GAMELAB_PERCEIVE"
# The handle of an event `perceive` stops on once it's set (stop_on_event): the agent's, unnamed and inherited by its
# perceive alone, so no other process can stop it this way
STOP_EVENT_ENV = "GAMELAB_STOP_EVENT"
# What the service takes from a client (`inbound`): a request of MAX_INBOUND bytes at most (a hello or an ask is a few
# hundred), unpickled with no class but INBOUND_CLASSES' (an ask's Asks; the rest are plain values)
MAX_INBOUND = 65_536
INBOUND_CLASSES = frozenset({("gamelab.localization.worldstate", "Asks")})
# Look frames kept in shared memory: at 15 frames a second the newest 1.07 s (50 MB at 1366x768; at 30 a second until
# 2026-10-30, 533 ms). A look's frame is copied out as its state is taken, and one overwritten since comes out black
# (ServiceClient.frame_of: counted, `lost`). 8 until 2026-10-26, 533 ms at the 15 frames a second live made then; at the
# 30 the native hot paths made, 267 ms, and on the crowd's replays a look's frame was then overwritten 86-88 ms after the
# look had its state at the soonest (whole-screen looks, their frames 254-268 ms old then:
# D:/MapleHelper-scratch/pconst/review-native-correct; master's 153-324 ms). With 16 at 30, 346-356 ms
# (D:/MapleHelper-scratch/pconst/pnative-finish/margin.txt); twice that margin at 15.
RING_SLOTS = 16
FULL_SLOTS = 2        # full-size frames, for the `full` asks (at 1920x1080 a look frame is half size)
# Frames a second, whoever is attached (a look's frame comes at once, whatever the rate). Until 2026-10-26 this was the
# pace with a command that hunts attached (ACTIVE_HZ) and 10 a second with none (IDLE_HZ, with `watch`'s searches: her
# band every 0.5 s, the screen every 2 s); the user, that morning: "Run the perception at the same rate between hunt and
# idle". Not 20 (tried the same day): on the saved frames with a hunt's asks, 1.05-1.20 cores against 1.35-1.45 at 30
# (D:/MapleHelper-scratch/cpu/apply/perc/prof_service.py), but live, 30 asked made 15.1 a second (2026-10-25 and 26: the
# frame loop saturated), so 20 would have saved 0.03-0.15 cores there; and in the harness (Tree Dungeon, the hunt loop,
# 24 seeds of 5 minutes, the simulator's feed at the rate) EXP a minute was 7.7% lower (by 17.5 a seed, standard error
# 18.5; 10 seeds of 24 better), kills 12.8% fewer, HP lost 3.2% more (D:/MapleHelper-scratch/cpu/review-numbers/hz;
# README, CPU). At 20 a glance (63 ms after the last) asked a frame of its own just after the regular one, and waited
# behind its step. Nor 5 between hunts with fewer searches (0.20 cores on the saved frames against 0.83): the user,
# "Don't reduce perception fps please". Between hunts on the crowd's saved frames (D:/MapleHelper-scratch/pconst/plan,
# replay.py, no client): 10 a second with `watch`'s searches took 1.00 core; 30 with the hunt's, 1.42 cores, the frame
# loop saturated at 14.5 a second (README, Perception at one pace). Since 2026-10-30 the one rate of localization.rate
# (15: everything once a frame, the whole screen's search in every frame's pass; README, Perception at 15 frames a
# second, one pass a frame).
HZ = feed.HZ
# What's searched without being asked: since 2026-10-30 the whole screen in every frame's pass and a strip of drops in
# view by rotation every third frame (worldstate.DROPS_STRIPS, DROPS_EVERY_S), whoever is attached. Until then the
# whole screen every 1/15 s on a thread of its own, her band with it (its own search every 0.2 s only when no search for monsters came in that
# long; every 0.1 s on 2026-10-28 till the evening, once a second and her band every 0.2 s until then; the hunt's
# schedule, until 2026-10-26 only while a command that hunts was), and the drops at `watch`'s rates (her
# platform's every 0.5 s, every platform in view every 2 s: SCHEDULE) for the mini-map while none hunts. While one does,
# the drops only when asked (HUNTING): the hunt asks for those it wants on the frames it takes (55% of the tours' looks),
# published as any. Searched on schedule beside them (worldstate.WATCH whoever is attached, as first built), the
# service took 0.20 cores more (1.86 against 1.67) and a look with her drops waited 31 ms longer (median: 177 against
# 146; her band's 11 longer): the crowd's saved frames with a hunting client, 3 runs of each alternated, the machine
# 73-89% busy (D:/MapleHelper-scratch/pconst/build1/replay, pooled.py; README, Perception at one pace).
SCHEDULE = Schedule()
HUNTING = Schedule()  # the hunt's: the same (the drops it wants asked for on its frames)
QUEUE_KEEP = 64       # states a client's writer holds at most (4.3 s at HZ): older ones are dropped, a gap said
KEEP = 8              # states a client keeps (feed.KEEP)
EVENTS_KEPT = 10_000  # events a client keeps for its next drain at most
RECONNECT_S = 0.5     # s between a client's tries to reach the service
ENSURE_EVERY_S = 10.0  # s at least between two starts of the service by a client (ensure)
HELLO_WAIT_S = 3.0    # s a command waits at its start for the service's welcome before it says why there's none
FULL_WAIT_S = 1.0     # s a `full` ask waits for its frame
# s bring_forward waits for the game to come to the front: from half way, Windows' Alt+Tab-like switch as well
# (window.SWITCH_FALLBACK), where Windows' focus change alone has been refused live (window.py's comment)
BRING_WAIT_S = 0.5
STATUS_S = 10.0       # s between the service's lines on the console
# A service whose frame loop hasn't gone round for STUCK_S (BUILD_STUCK_S while it makes a run: the map's templates
# loaded), a pass hung in it (the whole screen's search too: it's in the pass since 2026-10-30), ends its process
# (EXIT_STUCK): its clients' `ensure` and the babysitter start another (the agent, while it runs: its child). With the
# process and its pipe up and the loop hung, every look found nothing to act on and a hunt stood still to its end,
# nothing restarting it. The loop goes round at least every 1/HZ s, and every NOT_VISIBLE_S without the game; a pass
# takes 10-60 ms. A client that hears nothing for SILENT_S (a state comes every 1/HZ s at the least, every 0.25 s
# without the game) drops its connection and reconnects.
STUCK_S = 10.0
BUILD_STUCK_S = 60.0
EXIT_STUCK = 3
SILENT_S = 10.0
# watch's records (now the service's): scenes 10 times a second, tracks twice a second (a scene is ~400 bytes, the
# tracks ~850: about 20 MB an hour, which telemetry's 2 GB hold 4 days of)
SCENE_S = 0.1
TRACKS_S = 0.5
# tracker events published as telemetry 'event' records (and hits, new ones): deaths, gains, and her kills' monsters as
# the tracker binds them to her gains and lets them go (tracking: 'victim', 'let_go'); her HP number read at each
# change of it ('hp_read': cur, max, before; perception.hp_number), and her level's digits at each change of theirs
# ('lv_read': level; perception.lv_number), from 2026-10-28; and her touches (worldstate's 'touch': MISS or damage,
# perception.touches), each also said in the service's log
EVENTS = ("died", "exp_gain", "victim", "let_go", "hp_read", "lv_read", "touch")
# The Lie Detector's pass dialog ("You have successfully passed the Lie Detector Test": perception.violetta.OkDialog,
# its template at its place on the game's 1366x768 client, used as it is) looked for on the service's own frames this
# often, whoever is attached and whatever the alarm, and at once on the first frame fit to look at after none was (the
# game come back into view: brought to the front, say), each state handing the last look on (WorldState.pass_dialog:
# seen, not seen, or not known with no frame at the game's own size or a look that failed; since when, and when that
# look was): the agent moves her only with it not seen up, and after a Lie Detector, or once it has brought the game to
# the front itself, only once a look since has it not up (agent.supervisor; the owner's answer 2 of 2026-11-24's second
# round: "you can not move her if the 'successfully passed' dialog is still up"). It never clicks, presses or brings
# anything forward: the Violetta watcher's own look clicks its OK (control.violetta_live, as ever). Its cost on the
# frame loop, measured on the fixtures' 1366x768 frames with OpenCV on one thread (2026-11-25): 0.5 ms a look, with the
# dialog or without, so 0.1% of a core and one frame in seven or eight half a millisecond longer (one look more each
# time the game comes back into view)
DIALOG_LOOK_S = 0.5


def saved(which: str | None = None) -> bool:
    """Whether the service meant is the one on saved frames (`perceive --frames`): `which`, by default GAMELAB_PERCEIVE's."""
    return (os.environ.get(WHICH, "") if which is None else which) == "saved"


def pipe_address(saved_frames: bool | None = None) -> str:
    """The pipe of the live service, or of the one on saved frames (`saved`)."""
    return SAVED_ADDRESS if (saved() if saved_frames is None else saved_frames) else ADDRESS


def info_path(saved_frames: bool | None = None) -> Path:
    """Where the running service says how to reach it (its pid, the pipe, the authkey): lab/perceive.json, or
    lab/perceive-saved.json for the one on saved frames (`saved`)."""
    on_saved = saved() if saved_frames is None else saved_frames
    return paths.LAB / ("perceive-saved.json" if on_saved else "perceive.json")


def log_path() -> Path:
    """Where a service started by `ensure` writes its console."""
    return paths.LAB / "perceive.log"


# --- one at a time, and started when none runs ---------------------------------------------------------------

def only_one(name: str = MUTEX, sddl: str | None = None):
    """A named mutex held for as long as this process runs, so only one service runs on the PC: its handle, or None if
    another service holds it, its access denied too (an elevated service's, asked from one that isn't: it runs;
    control.player.only_one's way). `sddl`: the mutex's security (perceive's: winsec.for_user(); None, Windows'
    default)."""
    if sys.platform != "win32":
        return True
    handle, existed = winsec.create_mutex(name, sddl)
    return None if existed else handle


def running(name: str = MUTEX) -> bool:
    """Whether a service holds its mutex now (one is running), its access denied too (control.player.running's way:
    before, an unelevated `ensure` beside an elevated service took it for none, and the service it started raised)."""
    return winsec.mutex_held(name)


_ENSURED = [-1e18]  # when ensure last started one
_AGENT_SAID = [False]  # whether ensure has said the agent runs perception (once while it does: ensure's asked often)


def ensure(map_id: int | None = None, log: Callable[[str], None] = print) -> bool:
    """Start the service (`python -m gamelab perceive`, from this checkout, its console in lab/perceive.log) unless one
    runs, at most every ENSURE_EVERY_S: detached through WMI, as the babysitter starts its programs, so it outlives the
    command that started it and a restart of whatever started that. True if one was started. None is started for a
    command reaching the one on saved frames (GAMELAB_PERCEIVE=saved: it's started by hand), nor while the agent runs
    (winsec.agent_running: its perceive is a child of its own, restarted by it, which a command attaches to) or by one
    of the agent's children (winsec.agent_child): said once while it does."""
    now = time.monotonic()
    if saved():
        return False
    if winsec.agent_running() or winsec.agent_child(paths.SESSION):
        if not _AGENT_SAID[0]:
            _AGENT_SAID[0] = True
            log("perception: the agent runs perception (python -m gamelab run): none is started here")
        return False
    _AGENT_SAID[0] = False
    if now - _ENSURED[0] < ENSURE_EVERY_S or running():
        return False
    _ENSURED[0] = now
    # (for the character this command plays, named: hers; else whoever `character use` chose, as the babysitter's;
    # gamelab.__main__.IN_GAME. A command that hunts refuses a service perceiving another: _perceives_her)
    who = os.environ.get(character.ENV)
    unnamed = f"set {character.ENV}={who}&& " if who and who != character.DEFAULT else ""
    command = (f'cmd.exe /c {unnamed}set PYTHONUNBUFFERED=1&& set OPENBLAS_NUM_THREADS=1&& "{sys.executable}" -u -X utf8 '
               f'-m gamelab perceive' + ("" if map_id is None else f" --map {int(map_id)}") + f' >> "{log_path()}" 2>&1')
    try:
        _start_detached(command, str(paths.REPO))
    except (OSError, subprocess.SubprocessError) as e:
        log(f"perception: couldn't start the service ({type(e).__name__}: {e})")
        return False
    log(f"perception: started the service (map {map_id}); its console: {log_path()}")
    return True


def _who() -> str:
    """Who the service perceives: the character this process plays (her name tag, pictures and Shape)."""
    try:
        return character.active().id
    except Exception:  # (a config.toml that doesn't parse: said where it's loaded)
        return character.DEFAULT


def _start_detached(command: str, folder: str) -> None:
    """Run `command` in `folder` as a process of WMI's (Win32_Process.Create), hidden: not this one's child."""
    script = ("$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
              "Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$env:GAMELAB_CMD; "
              "CurrentDirectory=$env:GAMELAB_DIR; ProcessStartupInformation=$si} | Out-Null")
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], check=True, timeout=60,
                   env=dict(os.environ, GAMELAB_CMD=command, GAMELAB_DIR=folder), capture_output=True)


def settle() -> None:
    """The service's process: normal priority (it isn't starved when the machine is busy: at below normal it didn't
    start within 30 s beside 22 busy processes, at normal it looked at 14 frames a second), OpenCV on one thread (the
    monster search's own threads do the work: feed.quiet), and Windows' timers at 1 ms (its waits ended on 15.6 ms ticks
    otherwise: a 33 ms wait took 47)."""
    import cv2
    cv2.setNumThreads(1)
    if sys.platform == "win32":
        ctypes.WinDLL("winmm").timeBeginPeriod(1)


def stop_on_event(svc: "Service", handle, wait: Callable[[object], bool] | None = None,
                  log: Callable[[str], None] | None = None) -> threading.Thread:
    """`svc` stopped once the event `handle` is set (Service.stop: its frame loop ends, and `serve`'s close writes the
    recording's queued saves, stops the Lie Detector's tracking and lets go of the rings, the way Ctrl+C ends it): the
    agent's stop for the perceive it starts, with no console to press Ctrl+C in (STOP_EVENT_ENV). Waited for on a
    daemon thread, perceive-stop, which it returns. `wait(handle)`: True once it's set (by default WaitForSingleObject
    with no time limit; a test's threading.Event, its own wait); False, it can't be waited on: said (`log`, svc.log by
    default), and the service runs on."""
    def run() -> None:
        if (wait or _wait_set)(handle):
            svc.stop()
        else:
            (log or svc.log)(f"perception: {STOP_EVENT_ENV} ({handle}) can't be waited on: it stops only as it would "
                             f"without it")
    thread = threading.Thread(target=run, name="perceive-stop", daemon=True)
    thread.start()
    return thread


def _wait_set(handle: int) -> bool:
    """Whether the event `handle` was set, waited for with no time limit (False: it can't be waited on)."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    return k32.WaitForSingleObject(handle, 0xFFFFFFFF) == 0  # (INFINITE; WAIT_OBJECT_0)


# --- the game on screen ---------------------------------------------------------------------------------------

def screen_world(map_id: int, title: str, template: np.ndarray, band: tuple[float, float],
                 schedule: Schedule = SCHEDULE, geo: Geometry = None, log: Callable[[str], None] = print) -> Runner:
    """The game on screen (perception.frames.ScreenFrames on the process's grabber: never brought to the front), with
    monster templates for map `map_id` and her name tag (`template`, calibration's), for a game window of geometry
    `geo`. Raises RuntimeError if the map has a minimap picture that won't load."""
    from ..perception.eyes import Eyes
    from ..perception.frames import ScreenFrames
    from ..perception.sprites import detector_for
    from . import mapdata
    from .senses import Senses
    model = mapdata.load(map_id)
    frames = ScreenFrames(title, geo=geo, log=log)
    try:  # as the commands that act load it: the service doesn't place her with the first map's origin
        picture = mapdata.load_minimap_picture(model.id)
    except (KeyError, OSError, ValueError) as e:
        if model.minimap.get("width"):  # the map has one: without it her dot is read with the first map's origin
            raise RuntimeError(f"map {model.id}'s minimap picture didn't load ({e!r})") from None
        picture = None
    eyes = Eyes(title, template, detector_for(model, geo), screen=frames.grabber, geo=geo, minimap_picture=picture)
    eyes.log = log
    senses = Senses(eyes, model, band, shape=character.active().shape)  # (her Shape: who plays, the thief's by default)
    return Runner(frames, eyes, WorldStep(senses, False, schedule), title)


def serve_saved(files: list[str], map_id: int, template: np.ndarray, band: tuple[float, float], address: str,
                info: str, seconds: float | None = None, hold: int = 30, quiet: bool = True) -> None:
    """A service on saved frames (feed.saved_world, each `hold` frames in a row, round and round) at a pipe of its own
    (`address`, `info`), for `seconds` (None: until killed): a process's target, offline (sim.soak's, the measurements').
    `quiet`: nothing said."""
    from PIL import Image

    from ..screen import of_frame
    settle()
    geo = of_frame(np.asarray(Image.open(files[0]).convert("RGB")))
    svc = Service(lambda m, g: feed.saved_world(files, m, template, band, hold=hold, schedule=SCHEDULE), map_id,
                  lambda: (geo, None), address=address, info=Path(info), log=(lambda m: None) if quiet else print,
                  stuck_s=STUCK_S)
    svc.serve(None if seconds is None else time.monotonic() + seconds)


def window_geometry(title: str) -> tuple[Geometry | None, Problem | None]:
    """The game window's geometry now (screen.Geometry, from its client size), or why there's none to read: gone,
    minimized (its client area isn't the game's then), another size than the game's native 1366x768
    (window.CLIENT_SIZES: the one live, the owner's answer of 2026-12-01; 1920x1080 the saved screenshots' alone,
    `serve_saved` and `perceive --frames` reading theirs). A run is made at the geometry its first build reads and kept
    for the service's life (Service._build), so one built at 1920x1080 had every frame unfit once the client was set to
    1366x768, as the agent's warning asks and its window fix does (the audit of run K: the pass dialog never looked at,
    the guard blind, a hunt standing still, till the agent was started again); none is built now till the client is
    1366x768 (the rolling recording takes its own moments meanwhile, at any size: control.recording)."""
    from ..perception import framecheck
    try:
        hwnd = window.find_game(title)
        if window.minimized(hwnd):
            return None, Problem("minimized", "the game is minimized: waiting for it to be restored")
        area = window.client_rect(hwnd)
    except RuntimeError as e:
        return None, Problem("gone", f"the game isn't running ({e})")
    size = (area["width"], area["height"])
    if size not in window.CLIENT_SIZES:
        return None, framecheck.size_problem(size, geometry(*window.CLIENT_SIZES[0]))
    return geometry(*size), None


# --- the service ------------------------------------------------------------------------------------------------

class _Inbound(pickle.Unpickler):
    """An unpickler that finds no class but INBOUND_CLASSES' (an ask's Asks): any other a request names (a `__reduce__`
    to os.system, say) is refused before it's looked up (pickle.UnpicklingError)."""

    def find_class(self, module: str, name: str):
        if (module, name) in INBOUND_CLASSES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"the perception service takes no {module}.{name} from a client")


def inbound(data: bytes) -> tuple:
    """A client's request as the service takes it (Service._read): `data` unpickled with no class but INBOUND_CLASSES'
    (`_Inbound`: what every client sends loads, a hello's dict, an ask's Asks, a throw's, a full ask's, a status's and a
    bye's plain values), a tuple named by its first item. pickle.UnpicklingError for anything else, or for data that
    doesn't load, whatever its unpickler raised: the client is dropped. (Until S1 any pickle was loaded: an elevated
    perceive ran whatever an unelevated process of the user's sent it.)"""
    try:
        msg = _Inbound(io.BytesIO(data)).load()
    except pickle.UnpicklingError:
        raise
    except Exception as e:  # (malformed: the unpickler's own errors, an Asks made of wrong fields)
        raise pickle.UnpicklingError(f"a request that doesn't load ({type(e).__name__}: {e})") from None
    if not isinstance(msg, tuple) or not msg or not isinstance(msg[0], str):
        raise pickle.UnpicklingError(f"a request that isn't one: {type(msg).__name__}")
    return msg


@dataclass
class Hello:
    """What a client said of itself."""
    name: str = "?"
    pid: int = 0
    acts: bool = False    # it sends keys (the game is brought forward for it; its map is followed)
    throws: bool = False  # it tells her throws (the tracker's kills are hers only after one her way)
    fast: bool = False    # it hunts: it holds the map looked at (a second that hunts on another map is refused). Until
                          # 2026-10-26 also the frames at the hunt's pace while it was attached (one pace now: HZ)
    map: int | None = None


class Writer:
    """A client's pipe, written by a thread of its own from a queue: the newest QUEUE_KEEP states at most, the older
    dropped (counted, and a `gap` said before the next), so a client that doesn't read never holds anything up (a pipe's
    buffer is 8 KB, and a write waits until it's read). What's said to the client alone (`put` with `keep`: its
    welcome, a new run, a full frame's answer) is never dropped, and goes first."""

    def __init__(self, conn, keep: int = QUEUE_KEEP, name: str = "perceive-writer"):
        self.conn, self.keep = conn, keep
        self.q: deque[bytes] = deque()
        self.said: deque[bytes] = deque()  # (never dropped)
        self.cond = threading.Condition()
        self.dropped, self.gap, self.alive = 0, 0, True
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def put(self, data: bytes, keep: bool = False) -> None:
        with self.cond:
            if not self.alive:
                return
            if keep:
                self.said.append(data)
                self.cond.notify()
                return
            if len(self.q) >= self.keep:
                self.q.popleft()
                self.dropped += 1
                self.gap += 1
            self.q.append(data)
            self.cond.notify()

    def close(self) -> None:
        with self.cond:
            self.alive = False
            self.cond.notify()

    def _run(self) -> None:
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.q or self.said or not self.alive)
                if not self.alive:
                    return
                if self.said:
                    gap, data = 0, self.said.popleft()
                else:
                    gap, self.gap = self.gap, 0
                    data = self.q.popleft()
            try:
                if gap:
                    self.conn.send_bytes(pickle.dumps(("gap", gap)))
                self.conn.send_bytes(data)
            except (OSError, EOFError, ValueError):
                with self.cond:
                    self.alive = False
                return


class _Client:
    """One command attached: its pipe, its writer, what it said of itself."""

    def __init__(self, cid: int, conn):
        self.id, self.conn = cid, conn
        self.hello: Hello | None = None
        self.writer = Writer(conn, name=f"perceive-writer-{cid}")
        self.since = time.monotonic()

    def send(self, *msg) -> None:
        """A message to this client alone (never dropped)."""
        self.writer.put(pickle.dumps(msg), keep=True)


class Service:
    """The perception service's process (see the top). `make(map_id, geo)` builds what it looks with (screen_world, or
    saved frames: feed.saved_world); `geometry()` says the game window's geometry or why there's none (window_geometry;
    saved frames: theirs). Clients reach it at `address` with `authkey` (written to `info` for them). `publish`: its
    telemetry (Publisher), or None. `stuck_s`: its watchdog's (STUCK_S: the process ends if the frame loop hangs that
    long; None, the tests' in-process services: none). `glimpse()`: the game's client as the screen shows it at any
    size (perception.frames.glimpse), for a `full` ask that takes any size while the frames aren't fit to read for a
    fault Alt+Enter mends (framecheck.FIX_KINDS); None: such an ask is answered as any. `sddl`: the security of its
    pipe (remote clients rejected too: winsec.SecureListener) and of its rings (`perceive`'s: winsec.for_user()); None,
    Windows' default and any client (the tests', serve_saved's). `map_named`: whether its start map was named (said in
    `info` as `map_named`): False, `perceive` with no --map, on its own default map, which no hunt takes for hers
    (gamelab.settings.map_source: no fallback to it, owner question 62)."""

    def __init__(self, make: Callable[[int, Geometry], Runner], map_id: int,
                 geometry: Callable[[], tuple[Geometry | None, Problem | None]], *, address: str = ADDRESS,
                 authkey: bytes | None = None, info: Path | None = None, log: Callable[[str], None] = print,
                 publish: "Publisher | None" = None, hz: float = HZ, stuck_s: float | None = None,
                 glimpse: Callable[[], np.ndarray | None] | None = None, recording=None, lie_tracking=None,
                 sddl: str | None = None, map_named: bool = True):
        self.make, self.map_id, self.geometry, self.log = make, map_id, geometry, log
        self.map_named = map_named
        self.glimpse = glimpse
        self.address, self.authkey = address, authkey or secrets.token_bytes(32)
        self.sddl = sddl
        self.info = info
        self.publish = publish
        self.hz = hz
        self.recording = recording  # control.recording.Recording (the command line's: no layer below imports it)
        self.lie_tracking = lie_tracking  # control.lie_tracking.LieTracking (the command line's too)
        self.stuck_s = stuck_s
        self._beat = (time.monotonic(), BUILD_STUCK_S)  # when the frame loop last went round, and how long it may not
        self.runner: Runner | None = None
        self.geo: Geometry | None = None
        self.epoch = 0
        self.ring: Ring | None = None
        self.full_ring: Ring | None = None
        self.clients: dict[int, _Client] = {}
        self._next_id = 1
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._inbox: deque = deque()      # (client, message) for the frame loop: asks, throws, full asks
        self._fulls: list = []            # full asks waiting for their frame: (client, request id, after)
        self._full_seq = 0
        self._stop = False
        self._rebuild: int | None = None  # a map to look at next (an acting client's)
        self._seq = 0                     # states made while there's no runner
        self.counts = {"connected": 0, "states": 0, "dropped": 0, "fulls": 0, "epochs": 0, "refused": 0}
        # The pass dialog's look (DIALOG_LOOK_S): its finder (perception.violetta.OkDialog, made at the first look; a
        # test's own), when it last looked, what that look said (None: not known, so before any), since when every look
        # has said so and when that look was, which each state carries (`_emit`, `_not_visible`), and whether the last
        # look had no frame fit to look at (`_dialog_unfit`: the next fit one is looked at at once)
        self.ok_dialog = None
        self._dialog_at = float("-inf")
        now = time.monotonic()
        self._dialog: tuple[bool | None, float, float] = (None, now, now)
        self._dialog_unfit = True
        self._dialog_failed: str | None = None
        gcstats.install()  # (the collections' counts and pauses on its console line: `_say`)
        self._status = time.monotonic()
        self._frames_since = 0
        self._listener = None

    # --- clients ---------------------------------------------------------------------------------------------

    def listen(self) -> None:
        """Open the pipe (with `sddl`, if it has one), say how to reach it (`info`: its start map too, and whether it
        was named), and accept clients on a thread of its own."""
        if self.sddl is not None:
            self._listener = winsec.SecureListener(self.address, self.sddl, authkey=self.authkey)
        else:
            self._listener = multiprocessing.connection.Listener(self.address, family="AF_PIPE", authkey=self.authkey)
        if self.info is not None:
            write_info(self.info, {"pid": os.getpid(), "address": self.address, "authkey": self.authkey.hex(),
                                   "started": time.time(), "map": self.map_id, "map_named": self.map_named,
                                   "character": _who()})
        threading.Thread(target=self._accept, name="perceive-accept", daemon=True).start()

    def _accept(self) -> None:
        while not self._stop:
            try:
                conn = self._listener.accept()
            except (OSError, EOFError, multiprocessing.AuthenticationError):
                if self._stop:
                    return
                continue
            with self._lock:
                c = _Client(self._next_id, conn)
                self._next_id += 1
                self.clients[c.id] = c
                self.counts["connected"] += 1
            threading.Thread(target=self._read, args=(c,), name=f"perceive-reader-{c.id}", daemon=True).start()

    def _read(self, c: _Client) -> None:
        """A client's requests, as they come: what it says of itself and `status` answered here; asks, throws and full
        asks handed to the frame loop. Each MAX_INBOUND bytes at most, unpickled with no class but an ask's (`inbound`):
        a client that sends anything else is dropped."""
        try:
            while True:
                msg = inbound(c.conn.recv_bytes(MAX_INBOUND))
                kind = msg[0]
                if kind == "hello":
                    self._hello(c, Hello(**msg[1]))
                elif kind == "status":
                    c.send("status", self.status())
                elif kind == "bye":
                    break
                else:
                    with self._cond:
                        self._inbox.append((c, msg))
                        self._cond.notify_all()
        except (EOFError, OSError, pickle.UnpicklingError, TypeError, ValueError):
            pass
        self._drop(c)

    def _hello(self, c: _Client, hello: Hello) -> None:
        """A client said what it is: welcomed with the run's rings, or refused (a second command that hunts, on another
        map). The map looked at is held by the commands that hunt (`fast`): one on another map than the one looked at
        has the service look at its map (a new run); any other client (a viewer, or the agent's idle hunter, which sends
        keys but doesn't hunt: its guard's newest states, its pet's whole frames) moves it only while none holds it, and
        is never refused. (The pet's babysitter, `pet --every 1` on its map outside hunts, held it as a command that
        acts, and a hunt on any other map was refused at its start: the babysitter stopped the pet only once it saw a
        hunt.)"""
        with self._lock:
            holding = [o for o in self.clients.values() if o is not c and o.hello is not None and o.hello.fast
                       and o.hello.map is not None]
            wanted = self._rebuild if self._rebuild is not None else self.map_id
            if hello.map is not None and hello.map != wanted:
                held = [o for o in holding if o.hello.map == wanted]
                if held and hello.fast:
                    self.counts["refused"] += 1
                    c.send("refused", f"the perception service is looking at map {wanted} for {held[0].hello.name} "
                                      f"(pid {held[0].hello.pid}): stop it first, or run this on map {wanted}")
                    c.hello = hello
                    return
                if not held:
                    self._rebuild = hello.map
                    self._cond.notify_all()
            c.hello = hello
            c.send("welcome", self._welcome())
        self.log(f"perception: {hello.name} (pid {hello.pid}) attached" + (", sends keys" if hello.acts else "")
                 + (f", map {hello.map}" if hello.map is not None else ""))

    def _drop(self, c: _Client) -> None:
        with self._lock:
            if self.clients.pop(c.id, None) is None:
                return
            c.writer.close()
            self.counts["dropped"] += c.writer.dropped
            self._fulls = [f for f in self._fulls if f[0] is not c]
            self._follow()
        try:
            c.conn.close()
        except OSError:
            pass
        if c.hello is not None:
            self.log(f"perception: {c.hello.name} (pid {c.hello.pid}) detached")

    def _follow(self) -> None:
        """A client gone: with no command that hunts left to hold the map, the newest command that acts on another map
        has the service look at its map (its states wait for that run: ServiceClient.on_map)."""
        hellos = [o.hello for o in self.clients.values() if o.hello is not None and o.hello.map is not None]
        if any(h.fast for h in hellos):
            return
        wanted = self._rebuild if self._rebuild is not None else self.map_id
        acting = [h for h in hellos if h.acts]
        if acting and acting[-1].map != wanted:
            self._rebuild = acting[-1].map
            self._cond.notify_all()

    def _welcome(self) -> dict:
        """What a client needs to read this run's frames (None for the rings while the game hasn't been seen)."""
        return {"epoch": self.epoch, "pid": os.getpid(), "map": self.map_id, "character": _who(),
                "next": self._rebuild if self._rebuild is not None else self.map_id,  # (a new run due: its map)
                "ring": None if self.ring is None else self.ring.name, "slots": RING_SLOTS,
                "shape": None if self.ring is None else list(self.ring.shape),
                "full": None if self.full_ring is None else self.full_ring.name, "full_slots": FULL_SLOTS,
                "full_shape": None if self.full_ring is None else list(self.full_ring.shape)}

    def _broadcast(self, *msg) -> None:
        data = pickle.dumps(msg)
        with self._lock:
            targets = [c for c in self.clients.values() if c.hello is not None]
        for c in targets:
            c.writer.put(data, keep=True)

    def attached(self) -> list[Hello]:
        with self._lock:
            return [c.hello for c in self.clients.values() if c.hello is not None]

    def fast(self) -> bool:
        """Whether a command that hunts is attached (the recording's saves are written on fewer threads then)."""
        return any(h.fast for h in self.attached())

    def rate(self) -> float:
        """Frames a second asked of the frame loop: `hz` (HZ), whoever is attached."""
        return self.hz

    def status(self) -> dict:
        with self._lock:
            return {"pid": os.getpid(), "epoch": self.epoch, "map": self.map_id,
                    "frames": None if self.runner is None else self.runner.step.counts["frames"],
                    "clients": [{"name": c.hello.name, "pid": c.hello.pid, "acts": c.hello.acts,
                                 "dropped": c.writer.dropped} for c in self.clients.values() if c.hello is not None],
                    "hz": self.rate(), **self.counts}

    # --- the frame loop ----------------------------------------------------------------------------------------

    def serve(self, until: float | None = None) -> None:
        """Look at the game until `until` (time.monotonic) or `stop`: the frame loop (feed.run) on the run of now,
        a new run when the map changes or the game is first seen; while there's nothing to look with (no game window
        yet), a state every feed.NOT_VISIBLE_S saying why."""
        if self._listener is None:
            self.listen()
        if self.stuck_s is not None:
            threading.Thread(target=self._watchdog, name="perceive-watchdog", daemon=True).start()
        if self.recording is not None:
            self.recording.start(hunting=self.fast)
        if self.lie_tracking is not None:
            self.lie_tracking.start()
        try:
            while not self._stop and (until is None or time.monotonic() < until):
                if self.runner is None or self._rebuild is not None:
                    if not self._build():
                        self._not_visible()
                        continue
                self._tune()
                feed.run(self.runner, self.rate, self._poll, self._emit, until, self._shown)
        finally:
            self.close()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _went_round(self, limit: float | None = None) -> None:
        """The frame loop went round (its next turn due within `limit` s, by default `stuck_s`)."""
        self._beat = (time.monotonic(), limit if limit is not None else (self.stuck_s or STUCK_S))

    def stuck(self, now: float | None = None) -> str | None:
        """Why the service is stuck (the frame loop not gone round in time: a pass hung), or None."""
        now = time.monotonic() if now is None else now
        at, limit = self._beat
        if now - at > limit:
            return f"the frame loop hasn't gone round for {now - at:.1f} s"
        return None

    def _watchdog(self) -> None:
        """The process ended (EXIT_STUCK) once it's `stuck`, so that another is started (the clients' `ensure`, the
        babysitter; while the agent runs, the agent, whose child it is): its pipe and mutex go with it."""
        while not self._stop:
            time.sleep(min(1.0, self.stuck_s / 4))
            if self._stop:
                return
            if (why := self.stuck()) is not None:
                self.log(f"perception: stuck ({why}): the service ends, for another to be started")
                telemetry.drain(1.0)  # (the console's and the telemetry's writers hold what's not written yet)
                for out in (sys.stdout, sys.stderr):
                    try:
                        out.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                os._exit(EXIT_STUCK)

    def _build(self) -> bool:
        """A new run: the map to look at (an acting client's, or the one before) on the window's geometry, new rings,
        told to every client. False while the window can't be read (no game, minimized, another size)."""
        self._went_round(BUILD_STUCK_S)
        geo, problem = (self.geo, None) if self.geo is not None else self.geometry()
        if geo is None:
            self._why = problem
            return False
        with self._lock:
            map_id = self._rebuild if self._rebuild is not None else self.map_id
        try:
            runner = self.make(map_id, geo)
        except Exception as e:  # (its minimap picture won't load: the run before goes on, if there's one)
            self.log(f"perception: can't look at map {map_id}: {type(e).__name__}: {e}")
            with self._lock:
                self._rebuild = None
            self._why = Problem("picture", f"the perception service can't look at map {map_id}: {e}")
            return self.runner is not None
        self._went_round()
        if self.recording is not None and hasattr(runner.frames, "cover_check"):
            runner.frames.cover_check = True  # (the screen's frames say whether a window was over the game: Frame.over)
        old = (self.runner, self.ring, self.full_ring)
        with self._lock:
            self.runner, self.geo, self.map_id, self._rebuild = runner, geo, map_id, None
            self.epoch += 1
            self.counts["epochs"] += 1
            self.ring = Ring(slots=RING_SLOTS, shape=frame_shape(geo), sddl=self.sddl)
            self.full_ring = Ring(slots=FULL_SLOTS, shape=(geo.client[1], geo.client[0], 3), sddl=self.sddl)
            welcome = self._welcome()
        self._broadcast("epoch", welcome)
        if self.publish is not None:
            self.publish.started(runner, map_id)
        if old[0] is not None:
            old[0].step.close()
        for ring in old[1:]:
            if ring is not None:
                ring.close(unlink=True)
        del old
        # Everything there is now (the run's templates, models, the modules) left alone by the garbage collector from
        # here on, the run before (frozen with the one before it) collected first: gcstats.freeze.
        frozen, took = gcstats.freeze()
        self._went_round()
        self.log(f"perception: looking at map {map_id}, the game's client {geo.client[0]}x{geo.client[1]} "
                 f"(run {self.epoch}); {frozen:,} objects frozen for the garbage collector in {1000 * took:.0f} ms")
        return True

    def _tune(self) -> None:
        """The step as the clients attached want it: the drops searched on schedule while no command hunts (SCHEDULE;
        HUNTING while one does: her band and the screen alike, whoever is attached), her throws known while one tells
        them. (Until 2026-10-26 the hunt's band and screen while one hunted, `watch`'s slower ones otherwise.)"""
        attached = self.attached()
        step = self.runner.step
        step.schedule = HUNTING if any(h.fast for h in attached) else SCHEDULE
        step.tracker.throws_known = any(h.throws for h in attached)

    def _not_visible(self) -> None:
        """No run to look with: a state saying why, to every client, the full asks in answered with it, then a wait
        (cut short by a full ask; asks and throws are dropped meanwhile). Its number goes on from the last state's (a
        run's frames are numbered from 1, the run before's carry on here). A full ask was dropped here too, so with
        the game full screen at the service's start (no run: 3840x2160 has no calibration, 23:01-23:22 on 2026-10-25)
        the size fix's look for the Lie Detector never had a picture, and no Alt+Enter could go out."""
        self._went_round()
        with self._cond:
            self._keep_fulls()
        self._seq += 1
        why = getattr(self, "_why", None) or Problem("gone", "the game isn't running")
        now = time.monotonic()
        self._dialog_seen(None, now)  # (no frame to look at: whether the pass's dialog is up isn't known)
        self._dialog_unfit = True
        seen, since, at = self._dialog
        st = WorldState(self._seq, now, False, why=why.why, bad=why, epoch=self.epoch, pass_dialog=seen,
                        pass_dialog_since=since, pass_dialog_at=at)
        self._send_state(st)
        self._answer_fulls(None, st)
        with self._cond:
            self._cond.wait_for(lambda: self._stop or any(m[0] == "full" for _, m in self._inbox), feed.NOT_VISIBLE_S)
            self._keep_fulls()

    def _keep_fulls(self) -> None:
        """With no run (_not_visible; the lock held): the full asks in the inbox kept for their answer, the rest
        dropped (nothing to ask of)."""
        while self._inbox:
            c, msg = self._inbox.popleft()
            if msg[0] == "full":
                self._take(c, msg, None)

    def _poll(self, wait: float) -> tuple[Asks | None, bool]:
        """feed.run's: what the clients asked (merged), and whether to stop (asked to, or a new run is due), waiting up
        to `wait` s for a request."""
        self._went_round()
        deadline = time.monotonic() + wait
        asks = None
        with self._cond:
            while True:
                while self._inbox:
                    c, msg = self._inbox.popleft()
                    asks = self._take(c, msg, asks)
                if self._stop or self._rebuild is not None:
                    return asks, True
                left = deadline - time.monotonic()
                if asks is not None or left <= 0:
                    break
                self._cond.wait(left)
        self._tune()
        return asks, False

    def _take(self, c: _Client, msg: tuple, asks: Asks | None) -> Asks | None:
        """A request for the frame loop: an ask merged into `asks` (mesos only if each client asked only for mesos), a
        throw told to the step, a full ask kept for its frame (and its time asked of the frames)."""
        kind = msg[0]
        if kind == "ask":
            ask: Asks = msg[1]
            if asks is None:
                return ask
            merged = asks.merge(ask)
            return replace(merged, mesos_only=asks.mesos_only and ask.mesos_only)
        if kind == "throw" and self.runner is not None:  # (t, side, her attack's id and her aim if told)
            self.runner.step.throw(msg[1], msg[2], msg[3] if len(msg) > 3 else None, msg[4] if len(msg) > 4 else None)
        elif kind == "full":
            self._fulls.append((c, msg[1], msg[2], len(msg) > 3 and bool(msg[3])))  # (its last: any size will do)
            ask = Asks(msg[2])
            return ask if asks is None else replace(asks.merge(ask), mesos_only=asks.mesos_only)
        return asks

    def _shown(self, frame) -> None:
        """A frame showing the game, as it's taken: the full asks waiting for it answered with it."""
        self._answer_fulls(frame, None)

    def _answer_fulls(self, frame, st: WorldState | None) -> None:
        """The full asks due answered: with `frame` (one showing the game, into the full ring), or with why there's none
        (`st`'s problem); an ask that takes any size, while the problem is one Alt+Enter mends (FIX_KINDS: the client
        another size, the game drawing off it), with the client's picture as it is (`glimpse`, down the pipe: 6 MB at
        most, a few times a minute at most)."""
        from ..perception.framecheck import FIX_KINDS
        with self._lock:
            due = [f for f in self._fulls if (frame.t if frame is not None else st.t) >= f[2] - 1e-9]
            self._fulls = [f for f in self._fulls if f not in due]
        seen = None
        for c, rid, _, any_size in due:
            if frame is not None and self.full_ring is not None and frame.full is not None:
                self._full_seq += 1
                slot = self.full_ring.put(self._full_seq, frame.t, frame.full)
                self.counts["fulls"] += 1
                c.send("full", rid, {"seq": self._full_seq, "slot": slot, "t": frame.t, "epoch": self.epoch,
                                     "bad": None if slot is not None else Problem("size", "another size")})
                continue
            bad = st.bad if st is not None else Problem("gone", "no frame")
            if any_size and self.glimpse is not None and bad is not None and bad.kind in FIX_KINDS:
                seen = self.glimpse() if seen is None else seen
                if seen is not None:
                    self.counts["fulls"] += 1
                    c.send("full", rid, {"seq": None, "slot": None, "t": time.monotonic(), "epoch": self.epoch,
                                         "bad": None, "frame": seen})
                    continue
            c.send("full", rid, {"seq": None, "slot": None, "t": st.t if st is not None else time.monotonic(),
                                 "epoch": self.epoch, "bad": bad})

    def _emit(self, st: WorldState, frame) -> None:
        """feed.run's: each frame's state into the ring and to every client (pickled once), with the pass dialog's last
        look (`_look_dialog`, every DIALOG_LOOK_S), and published."""
        if st.frame is not None:
            st.slot = self.ring.put(st.seq, st.t, st.frame)
        if not st.visible:
            self._answer_fulls(None, st)
        if self.recording is not None:
            self.recording.saw(st, frame, self.epoch)  # (its picture by reference: never waits)
        if self.lie_tracking is not None:
            self.lie_tracking.saw(st, frame, self.epoch)  # (the newest kept while the alarm is up: never waits)
        self._look_dialog(st, frame)
        seen, since, at = self._dialog
        self._send_state(replace(st, frame=None, epoch=self.epoch, pass_dialog=seen, pass_dialog_since=since,
                                 pass_dialog_at=at), st)
        self._frames_since += 1
        self._say()

    def _look_dialog(self, st: WorldState, frame) -> None:
        """The Lie Detector's pass dialog looked for (DIALOG_LOOK_S after the last look at the soonest, by the frames'
        time, or at once on the first frame fit to look at after the last look had none: the game come back into view,
        brought to the front, say, its first state saying what's there) on `frame`'s full picture at the game's own
        1366x768 (perception.violetta.OkDialog, as it is): seen or not; not known on a frame that isn't the game's, at
        another size or not wholly on screen (the game behind or minimized among it), or a look that fails (said once).
        Nothing but the look: no click, no key, nothing brought forward."""
        full = getattr(frame, "full", None)
        fit = full is not None and getattr(frame, "visible", True) and full.shape[:2] == (768, 1366)
        if st.t - self._dialog_at < DIALOG_LOOK_S and not (fit and self._dialog_unfit):
            return
        self._dialog_at, self._dialog_unfit = st.t, not fit
        seen = None
        if fit:
            try:
                if self.ok_dialog is None:
                    from ..perception.violetta import OkDialog
                    self.ok_dialog = OkDialog()
                seen = self.ok_dialog(full) is not None
            except Exception as e:  # (not known: the agent's rule after a Lie Detector holds her moves on it)
                if self._dialog_failed is None:
                    self._dialog_failed = f"{type(e).__name__}: {e}"
                    self.log(f"perception: the pass dialog's look failed ({self._dialog_failed}): whether it's up "
                             "isn't known")
        self._dialog_seen(seen, st.t)

    def _dialog_seen(self, seen: bool | None, t: float) -> None:
        """What the pass dialog's look said at `t` (None: not known), since when every look has said so (from `t` at a
        change), and that the last look was at `t`."""
        if seen is not self._dialog[0]:
            self._dialog = (seen, t, t)
        else:
            self._dialog = (seen, self._dialog[1], t)

    def _send_state(self, out: WorldState, st: WorldState | None = None) -> None:
        self._seq = max(self._seq, out.seq)  # (`_not_visible`'s go on from it)
        data = pickle.dumps(("state", out))
        with self._lock:
            targets = [c for c in self.clients.values() if c.hello is not None]
        for c in targets:
            c.writer.put(data)
        self.counts["states"] += 1
        if self.publish is not None and st is not None:
            self.publish.state(st)

    def _say(self) -> None:
        now = time.monotonic()
        if now - self._status < STATUS_S:
            return
        rate = self._frames_since / max(1e-9, now - self._status)
        self._status, self._frames_since = now, 0
        names = ", ".join(f"{h.name}{'*' if h.acts else ''}" for h in self.attached()) or "nobody"
        line = f"{rate:.1f} frames a second (asked {self.rate():.0f}); attached: {names}"
        if self.publish is not None:
            line += self.publish.status(now, rate)
        if self.recording is not None:
            line += self.recording.line()
        if self.lie_tracking is not None:
            line += self.lie_tracking.line()
        if self.runner is not None and hasattr(self.runner.frames, "holds"):
            held, longest = self.runner.frames.holds()  # (frames.HELD_COUNT_S: how often the capture holds a frame)
            if held:
                line += f"; {held} frames held 50-500 ms (the longest {1000 * longest:.0f} ms), stamped as now"
        grabber = getattr(getattr(self.runner, "frames", None), "grabber", None)
        if grabber is not None and hasattr(grabber, "fence_line") and (fenced := grabber.fence_line()):
            line += f"; {fenced}"  # (only with `[capture] fence` on: capture.Grabber.fence_line)
        self.log(line + "; " + gcstats.STATS.line("status"))

    def close(self) -> None:
        self._stop = True
        with self._lock:
            clients = list(self.clients.values())
        for c in clients:
            self._drop(c)
        if self.recording is not None:  # (its saves queued written, the clips cut short)
            self.recording.close()
        if self.lie_tracking is not None:
            self.lie_tracking.close()
        if self.runner is not None:
            self.runner.step.close()
        for ring in (self.ring, self.full_ring):
            if ring is not None:
                ring.close(unlink=True)
        self.ring = self.full_ring = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        if self.publish is not None:
            self.publish.close()


def write_info(path: Path, info: dict) -> None:
    """lab/perceive.json, written whole (a client never reads half of it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info), encoding="utf-8")
    tmp.replace(path)


def read_info(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --- what the service publishes (watch's records) --------------------------------------------------------------

def _q(values: list[float], q: float) -> float | None:
    """The q-quantile of `values` (the nearest rank), or None if there are none."""
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def _ms(v: float | None) -> float | None:
    return None if v is None else round(1000 * v, 1)


def _hist(values: list[float]) -> dict[str, int]:
    """`values` (s) counted by the whole ms nearest each, only the ms that have any, in order: {"12": 87, "13": 40}
    (strings, as JSON keeps a record's keys). A 'perf' record's `pass_hist`, from 2026-11-17: windows' counts add up,
    so a pass's percentiles over hours come out to the ms, where its windows' medians and p99s don't add."""
    counts: dict[int, int] = {}
    for v in values:
        ms = round(1000 * v)
        counts[ms] = counts.get(ms, 0) + 1
    return {str(ms): counts[ms] for ms in sorted(counts)}


class Perf:
    """What the frame loop did over a window, for the console's 10 s line and the 'perf' telemetry record (the user,
    2026-10-28: the whole screen's search time on the line): gathered off each state as it goes out (Publisher.state: a
    few floats a state, nothing of its frame's), told and begun again at each line.
    - each frame's pass (its state's work 's': her look and the whole screen's search at once, worldstate.HALVES, then
      her place, the monsters matched, their bars and deaths, the drops), and of it her look's ('look s') and the
      search's ('wide s', on the halves' thread); the passes are also counted by the ms ('pass_hist', from 2026-11-17:
      `_hist`), so percentiles over many windows are exact;
    - the whole screen's detections, the monsters followed (alive) and the strips of drops searched, a frame;
    - the spawn watch's time a frame ('spawns s': perception.spawns, after her look, beside the search), where it runs,
      and the newborns it found fading in (worldstate's 'newborns found': first found in the frame), a minute;
    - the exact finder's time a frame ('exact s': perception.exact, on the search's thread), where it runs, what it added
      a minute ('exact'), and the bars left unread as another's could be there ('bars shared': hud.bar_shared), a minute;
    - how old each frame's state is as it goes out: its time then less the frame's (the pass, and the capture's wait for
      a frame; a look takes it 0.13-0.25 ms later down the pipe);
    - the process's CPU (time.process_time: all its threads), and the tracker's tracks made and flickers (a track
      seen in a frame or two and dropped: tracking's 'flickers').
    Until 2026-10-30, the whole screen's search on its thread and its result's age in each frame's state, her band's
    own searches, the thread's busy share (`wide_a_s`, `wide_age_ms`, `band_alone_*`, `busy`)."""

    def __init__(self, now: float):
        self.begin(now, None)

    def begin(self, now: float, tracker_counts: dict | None) -> None:
        self.at, self.cpu = now, time.process_time()
        self.tracks = dict(tracker_counts) if tracker_counts is not None else None
        self.frames = 0
        self.passes: list[float] = []  # s: each frame's pass ...
        self.looks: list[float] = []   # ... her look in it ...
        self.wides: list[float] = []   # ... and the whole screen's search
        self.spawns: list[float] = []  # ... and the spawn watch (where it runs)
        self.exacts: list[float] = []  # ... and the exact finder (where it runs)
        self.ages: list[float] = []    # s: each frame's state's age as it went out
        self.detections = self.followed = self.strips = self.newborns = self.exact_finds = self.bars_shared = 0

    def state(self, st: WorldState, now: float) -> None:
        if not st.visible:
            return
        w = st.work or {}
        self.frames += 1
        for key, into in (("s", self.passes), ("look s", self.looks), ("wide s", self.wides),
                          ("spawns s", self.spawns), ("exact s", self.exacts)):
            if key in w:
                into.append(w[key])
        self.detections += w.get("detections", 0)
        self.followed += sum(1 for tr in st.tracks if tr.state != "dead")
        self.strips += w.get("strips", 0)
        self.newborns += w.get("newborns found", 0)
        self.exact_finds += w.get("exact", 0)
        self.bars_shared += w.get("bars shared", 0)
        self.ages.append(now - st.t)

    def record(self, now: float, tracker_counts: dict, fps: float | None = None) -> dict:
        """The window's numbers (the 'perf' record's fields), and a new window begun."""
        dt = max(1e-9, now - self.at)
        n = max(1, self.frames)
        p = self.passes
        out = {"s": round(dt, 2), "fps": None if fps is None else round(fps, 1),
               "cores": round((time.process_time() - self.cpu) / dt, 3),
               "pass_ms": [_ms(_q(p, 0.5)), _ms(_q(p, 0.9)), _ms(_q(p, 0.99)), _ms(max(p, default=None))],
               "pass_hist": _hist(p),
               "look_ms": [_ms(_q(self.looks, 0.5)), _ms(_q(self.looks, 0.9))],
               "wide_ms": [_ms(_q(self.wides, 0.5)), _ms(_q(self.wides, 0.9)), _ms(max(self.wides, default=None))],
               "detections_a_frame": round(self.detections / n, 2), "tracks_a_frame": round(self.followed / n, 2),
               "strips_a_frame": round(self.strips / n, 2),
               "age_ms": [_ms(_q(self.ages, 0.5)), _ms(_q(self.ages, 0.9))]}
        if self.spawns:
            out["spawns_ms"] = [_ms(_q(self.spawns, 0.5)), _ms(_q(self.spawns, 0.9)), _ms(max(self.spawns))]
            out["newborns_a_min"] = round(60 * self.newborns / dt, 1)
        if self.exacts:
            out["exact_ms"] = [_ms(_q(self.exacts, 0.5)), _ms(_q(self.exacts, 0.9)), _ms(max(self.exacts))]
            out["exact_finds_a_min"] = round(60 * self.exact_finds / dt, 1)
            out["bars_shared_a_min"] = round(60 * self.bars_shared / dt, 1)
        if self.tracks is not None:
            for k in ("tracks", "flickers"):
                out[f"{k}_a_min"] = round(60 * (tracker_counts.get(k, 0) - self.tracks.get(k, 0)) / dt, 1)
        self.begin(now, tracker_counts)
        return out


def perf_line(r: dict) -> str:
    """The 10 s line's part on the frame loop's time, from a 'perf' record: the pass's (median, p90, p99, the most), her
    look's and the whole screen's in it, the detections, the monsters followed and the strips of drops a frame, a state's
    age as it goes out, the process's cores."""
    def ms(v):
        return "-" if v is None else f"{v:.0f}"
    p, look, w, age = r["pass_ms"], r["look_ms"], r["wide_ms"], r["age_ms"]
    out = "" if p[0] is None else (f"; a pass {ms(p[0])} ms (p90 {ms(p[1])}, p99 {ms(p[2])}, max {ms(p[3])}): her look "
                                   f"{ms(look[0])} and the whole screen {ms(w[0])} at once (p90 {ms(look[1])}, "
                                   f"{ms(w[1])})")
    out += (f"; {r['detections_a_frame']:.1f} monsters found and {r['tracks_a_frame']:.1f} followed a frame, "
            f"{r['strips_a_frame']:.1f} strips of drops")
    if r.get("spawns_ms"):
        sp = r["spawns_ms"]
        out += (f"; the spawn watch {sp[0]:.1f} ms (p90 {sp[1]:.1f}, max {sp[2]:.1f}), {r['newborns_a_min']:.0f} "
                f"newborns found a minute")
    if r.get("exact_ms"):
        ex = r["exact_ms"]
        out += (f"; the exact finder {ex[0]:.1f} ms (p90 {ex[1]:.1f}, max {ex[2]:.1f}), {r['exact_finds_a_min']:.0f} added a "
                f"minute")
    if age[0] is not None:
        out += f"; a state {ms(age[0])} ms old as it goes out (p90 {ms(age[1])})"
    return out + f"; {r['cores']:.2f} cores"


class Publisher:
    """The service's telemetry, as `watch` published it (README, Continuous perception): a `scene` SCENE_S apart (every
    monster on screen, the drops last searched), the `tracks` TRACKS_S apart, an `event` for each death, EXP gain and
    new hit, and an `exp` record for each gain (her EXP as read, the kinds it was, EXP a minute), into the telemetry
    file it was made with (telemetry.record_to). And the console's line every STATUS_S (`status`)."""

    def __init__(self, band: tuple[float, float], log: Callable[[str], None] = print):
        self.band, self.log = band, log
        self.runner: Runner | None = None
        self.model = None
        self.w = {"scene": -1e9, "tracks": -1e9, "visible": None, "loot": [], "looked": []}
        self.native, self.slow = "", False  # native.state() as the run started, and whether the C's not all in use
        self._paced: tuple | None = None  # (when, the step) at the last console line
        self.perf = Perf(time.monotonic())  # the frame loop's pace and time since then (the line's, the 'perf' record's)

    def started(self, runner: Runner, map_id: int) -> None:
        from .. import native  # (whether its C is in use: a DLL that couldn't be built shows only as fewer frames)
        self.runner, self.model = runner, runner.step.model
        self.native = f"{native.state()}; the monster search's step 1 {native.search_state()}"
        self.slow = not native.masked_in_c() or native.search_lib() is None
        sch = runner.step.schedule
        finder = runner.step.finder_line()
        telemetry.emit("session", map=map_id, command="perceive", mode="watch", native=self.native, finder=finder,
                       schedule={"hz": HZ, "drops_strips": sch.drops_strips, "drops_every_s": sch.drops_every_s})
        self.log(f"perception: gamelab's C pieces {self.native}; {HZ:g} frames a second, the whole screen in every "
                 f"frame's pass, {sch.drops_strips} strip(s) of drops every {sch.drops_every_s:g} s by rotation; {finder}")

    def state(self, st: WorldState) -> None:
        if self.runner is None:
            return
        w, now = self.w, time.monotonic()
        self.perf.state(st, now)
        if st.visible != w["visible"]:
            w["visible"] = st.visible
            self.log("the game is on screen: watching" if st.visible else f"not watching: {st.why} (nothing is read)")
        if st.visible and st.bad is None:
            for e in st.events:
                if e.kind in ("touch", "touch_fix"):  # (what it was, when its popup showed, how seen: Touch.data)
                    telemetry.emit("event", kind=e.kind, text=touch_line(e.data), touch=e.data.get("kind"),
                                   at=e.data.get("at"), how=e.data.get("how"), number=e.data.get("text") or None,
                                   late=e.data.get("late"), dx=e.data.get("dx"), dy=e.data.get("dy"))
                elif e.kind in EVENTS or (e.kind == "hp_drop" and e.data.get("new")):
                    telemetry.emit("event", kind=e.kind, text=e.text(), track=e.track)
                if e.kind == "died":
                    by = e.data.get("by")
                    self.log(f"  {e.data['kind']} #{e.track} died on platform {e.data['platform']}: "
                             + ("hers" if e.data["cause"] == "hers" else "someone else's"
                                + (f" (another player's, #{by})" if by is not None else ""))
                             + (" (its death seen)" if e.data.get("seen") else ""))
                elif e.kind == "victim":
                    self.log(f"  her kill: {e.data['kind']} #{e.track} at x {e.data['x']} on platform "
                             f"{e.data['platform']}")
                elif e.kind == "let_go":
                    why = {"retold": "her throw went the other way", "another seen dying": "another seen dying"}
                    self.log(f"  {e.data['kind']} #{e.track} not her kill: "
                             + why.get(e.data.get("why"), "seen alive"))
                elif e.kind in ("touch", "touch_fix"):
                    self.log(f"  {touch_line(e.data, st.hp)}")
            if st.drops:  # (every strip in view as last searched: the rotation's, and what was asked for)
                w["loot"] = [d for strip in st.drops for d in strip.loot]
                w["looked"] = [(strip.platform, strip.x0, strip.x1) for strip in st.drops if strip.at is not None]
            if now - w["scene"] >= SCENE_S:
                w["scene"] = now
                s = to_scene(st, self.model, self.band, mobs=True, wide=True)
                s.loot, s.looked = w["loot"], w["looked"]  # as of the last frame searched for drops
                telemetry.emit("scene", **s.record())
            if now - w["tracks"] >= TRACKS_S:
                w["tracks"] = now
                telemetry.emit("tracks", list=[tr.record() for tr in st.tracks], frames=st.seq)
        meter = self.runner.step.meter
        while self.runner.step.gains:  # each gain as the hunter records it, for the mini-map's EXP line
            g = self.runner.step.gains.popleft()
            if meter.at is not None:
                rate = meter.per_minute(now)
                telemetry.emit("exp", exp=meter.at[1], level=meter.at[0], gain=g.exp, kinds=list(g.kinds),
                               total=meter.total, per_minute=None if rate is None else round(rate, 1))

    def status(self, now: float, fps: float | None = None) -> str:
        """The console line's part on what it saw: the monsters followed, deaths, her EXP a minute, her touches, her
        place by the scene where it's used (localization.locate.Locator.line: the share of frames each cue placed her
        in, carried, covered (carried under the Lie Detector, her stat window or a portal's light), the views
        registered, its time a frame), the frame loop's time
        (`_pace`, also published as a 'perf' record; `fps`: the frames a second the line says, for it); gamelab's C
        pieces
        while they're not all in use (native.state: perception slower); and, if it ever happens, the monster search's
        noise bound broken (MobDetector.noise_over: a peak where OpenCV's score lay outside mobs.NOISE_K's bound of the
        exact one, at a shape worked out as master does; measured, not proven: README, A cheaper whole screen)."""
        if self.runner is None:
            return ""
        step = self.runner.step
        over = getattr(getattr(getattr(step, "eyes", None), "detector", None), "noise_over", 0)
        c, meter = step.tracker.counts, step.meter
        for note in meter.notes:
            self.log(f"  {note}")
        meter.notes.clear()
        live = [tr for tr in step.tracker.tracks.values() if tr.state != "dead"]
        per_minute = meter.per_minute(now)
        exp = "" if meter.at is None else f"; EXP {meter.at[1]:,}" + (
            "" if per_minute is None else f", {per_minute:.0f} a minute")
        n = step.counts
        touched = f"; touches {n['touches']} ({n['misses']} MISS" + (
            f", {n['touches by HP']} by her HP bar alone)" if n["touches by HP"] else ")")
        locator = getattr(getattr(step, "senses", None), "locator", None)  # (her place by the scene: locate.py)
        placed = "" if locator is None else locator.line()
        return (f"; {len(live)} monsters followed; deaths seen: {c['died hers']} hers, {c['died other']} others'"
                f"{exp}{touched}" + (f"; {placed}" if placed else "") + self._pace(now, fps)
                + (f"; gamelab's C pieces {self.native}" if self.slow else "")
                + (f"; the monster search's noise bound broken {over} times" if over else ""))

    def _pace(self, now: float, fps: float | None = None) -> str:
        """The frame loop's time since the last console line (`Perf`, `perf_line`), the same numbers published as a
        'perf' record. '' at a run's first line (and a new window begun)."""
        step = self.runner.step
        was, self._paced = self._paced, (now, step)
        if was is None or was[1] is not step or now - was[0] <= 0:
            self.perf.begin(now, step.tracker.counts)
            return ""
        r = self.perf.record(now, step.tracker.counts, fps)
        telemetry.emit("perf", **r)
        return perf_line(r)

    def close(self) -> None:
        telemetry.stop()


def touch_line(data: dict, hp: float | None = None) -> str:
    """A touch event's data (perception.touches.Touch.data) as the service's log says it: MISS or the damage's number,
    how it was seen and how late it was told, and her HP then."""
    kind = data.get("kind")
    what = "MISS" if kind == "MISS" else (f"damage {data['text']}" if data.get("text") else f"{kind}")
    how = " (her HP bar alone: no popup of hers)" if data.get("how") == "hp" else (
        f" ({data['late']:.2f} s after its popup)" if data.get("late") else "")
    if data.get("was"):  # (worldstate's 'touch_fix')
        how = f" after all (its popup read {data['was']}: her HP dropped)"
    if data.get("crowded"):
        how += " (another player on her: maybe theirs)"
    return f"touched: {what}{how}" + ("" if hp is None else f", HP {hp:.0%}")


# --- the commands' side -----------------------------------------------------------------------------------------

class ServiceClient(Feed):
    """The perception service from a command's side (a localization.feed.Feed: what Senses reads). `name`, `acts` (it
    sends keys: the game is brought forward for it, `bring_forward`), `throws` (it tells her throws), `fast` (it hunts:
    the service's hunting pace while it's attached; by default as `acts` and `throws`), `map_id` (the map it decides
    on): what it says of itself. It connects (and reconnects, every RECONNECT_S, and after SILENT_S without a word from
    the service) on a thread of its own; while it can't, `ensure` (service.ensure; None: never) starts the service.
    `address`, `info`: where to reach it (by default the live service's, or with GAMELAB_PERCEIVE=saved the one on saved
    frames: `pipe_address`, `info_path`; tests: their own). `title`: the game window's, for `bring_forward`. A command that
    acts on a map is handed only states of the service's run on that map (`on_map`), and of the run it was last
    welcomed to (a state of the run before can come after the new run's welcome, which goes first). `server_pid()`: the
    pid the pipe's server must be (the agent's: its perceive child's; None, no perceive of its now), asked of Windows as
    it connects, before a thing it sends is unpickled (another process that took the pipe's name and wrote
    lab/perceive.json first would feed the elevated agent its pickles); None: any. `while_open(act)`: `act` (the game
    brought forward) begun only while the agent's hard stop's gate is open, its check and `act` one step (True: done;
    False, not done: the gate is shut), control.client.while_open, which gamelab.__main__._perception hands every
    command's client (this layer imports no control): none begins once the gate is shut, one already under way is
    waited for by the hard stop (control.client.ACT_WAIT_S at most), and one still under way past that (a window not
    answering) may yet bring the game forward, which the agent's log says; with none given, done at any time. `heard`:
    when it last heard from the service (time.monotonic; None: never), each message. `restores`: a minimized game is
    brought back too (`bring_forward`): the agent's hunt sets it while a segment runs (agent.supervisor's `_segment`);
    False, the default: the user restores it, as for any other command."""

    def __init__(self, name: str, *, acts: bool = False, throws: bool = False, fast: bool | None = None,
                 map_id: int | None = None, title: str = "", address: str | None = None, info: Path | None = None,
                 ensure: Callable[..., bool] | None = ensure, log: Callable[[str], None] = print,
                 start: bool = True, server_pid: Callable[[], int | None] | None = None,
                 while_open: Callable[[Callable[[], object]], bool] | None = None):
        self.hello = Hello(name, os.getpid(), acts, throws, acts and throws if fast is None else fast, map_id)
        self.title, self.address, self.info = title, address or pipe_address(), info or info_path()
        self._ensure, self.log = ensure, log
        self._server_pid = server_pid
        self._while_open = while_open
        self.heard: float | None = None
        self.states: deque[WorldState] = deque(maxlen=KEEP)
        self.events: deque[Event] = deque(maxlen=EVENTS_KEPT)
        self.dropped = 0           # events lost because nothing drained them
        self.gaps = 0              # states the service dropped for this client (it read too slowly)
        self.served = self.refused = 0
        self.stale = 0             # states of a run before the one it was welcomed to, left out
        self.lost = 0              # looks' frames overwritten in the ring before they were copied out (black: frame_of)
        self.on_state: Callable[[WorldState], None] | None = None
        self.alive, self.why = False, "not connected yet"
        self.welcome: dict | None = None
        self.refusal: str | None = None
        self.epoch = 0
        self.run: tuple[int, int] | None = None  # the service's pid and run its rings are of
        self.ring: Ring | None = None
        self.full_ring: Ring | None = None
        self.connects = 0          # times it connected
        self._fulls: dict[int, dict] = {}
        self._rid = 0
        self._cond = threading.Condition()
        self._send_lock = threading.Lock()
        self._conn = None
        self._closing = False
        self._fronted = -1e18
        self._thread = None
        # A minimized game brought back too (`bring_forward`): the agent's hunt, while a segment runs (its Supervisor
        # sets it; gamelab.agent.session.FrontWatch); else never, as the user restores it (framecheck.WAIT_KINDS)
        self.restores = False
        if start:
            self.start()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="perceive-client", daemon=True)
        self._thread.start()

    # --- the connection ---------------------------------------------------------------------------------------

    def _run(self) -> None:
        said = False
        while not self._closing:
            conn = self._connect()
            if conn is None:
                if self._ensure is not None:
                    self._ensure(self.hello.map, log=self.log)
                with self._cond:
                    self._cond.wait_for(lambda: self._closing, RECONNECT_S)
                continue
            said, silent = False, False
            try:
                self._send_on(conn, ("hello", self.hello.__dict__))
                while not self._closing:
                    if not conn.poll(SILENT_S):  # (a service whose frame loop hangs: its pipe up, nothing said)
                        silent = True
                        break
                    self._take(conn.recv())
                    if self.refusal is not None:
                        break
            except (EOFError, OSError, pickle.UnpicklingError, ValueError):
                pass
            except TypeError:  # (closed by `close` between the poll and the read: its handle None)
                if not self._closing:
                    raise
            with self._cond:
                self._conn = None
                down = self.alive
                self.alive = False
                self.why = self.refusal or ("closed" if self._closing else
                                            f"nothing from the perception service for {SILENT_S:g} s" if silent else
                                            "the perception service's process ended")
                self._cond.notify_all()
            try:
                conn.close()
            except OSError:
                pass
            if self.refusal is not None:
                return
            if down and not said:
                said = True
                self.log(f"perception: {self.why}; reconnecting")

    def _connect(self):
        info = read_info(self.info)
        if info is None or info.get("address", self.address) != self.address:
            self.why = f"the perception service isn't running (no {self.info})"
            return None
        try:
            conn = multiprocessing.connection.Client(self.address, family="AF_PIPE",
                                                     authkey=bytes.fromhex(info["authkey"]))
        except (OSError, EOFError, ValueError, KeyError, multiprocessing.AuthenticationError) as e:
            self.why = f"the perception service can't be reached ({type(e).__name__}: {e})"
            return None
        if self._server_pid is not None and (why := self._not_its_server(conn)) is not None:
            try:
                conn.close()
            except OSError:
                pass
            if why != self.why:  # (said once a server: it's tried again every RECONNECT_S)
                self.log(f"perception: {why}: not attached")
            self.why = why
            return None
        with self._cond:
            self._conn = conn
            self.connects += 1
        return conn

    def _not_its_server(self, conn) -> str | None:
        """Why the pipe's server isn't the process `server_pid` says (Windows asked: winsec.pipe_server_pid), or None
        if it is. Nothing has been read off the pipe yet but the authkey's challenge (bytes). Either lookup failing
        (the agent's Keeper with no perceive for a moment, a handle gone) counts as not its server, said: the
        connection is closed and tried again every RECONNECT_S, the client's thread going on (it had ended for good)."""
        try:
            expected, server = self._server_pid(), winsec.pipe_server_pid(conn._handle)
        except Exception as e:
            return f"the pipe's server can't be checked ({type(e).__name__}: {e})"
        if expected is not None and server == expected:
            return None
        return (f"the pipe's server (pid {server}) isn't the agent's perceive "
                + (f"(pid {expected})" if expected is not None else "(it has none running)"))

    def _take(self, msg) -> None:
        self.heard = time.monotonic()  # (the agent's: a perceive silent too long is restarted)
        kind = msg[0]
        with self._cond:
            if kind == "state":
                st = msg[1]
                if st.epoch != self.epoch:  # (the run before's, queued before the new run's welcome went: it goes first)
                    self.stale += 1
                    return
                self.states.append(st)
                if self.on_state is not None:
                    self.on_state(st)
                if self.on_map():  # (another map's run's events aren't this command's)
                    room = EVENTS_KEPT - len(self.events)
                    self.dropped += max(0, len(st.events) - room)
                    self.events.extend(st.events)
            elif kind in ("welcome", "epoch"):
                self._open(msg[1])
                self.alive, self.why = True, ""
            elif kind == "full":
                self._fulls[msg[1]] = msg[2]
            elif kind == "gap":
                self.gaps += msg[1]
            elif kind == "refused":
                self.refusal = msg[1]
            elif kind == "status":
                self._fulls[-1] = msg[1]
            self._cond.notify_all()

    def _open(self, welcome: dict) -> None:
        """A new run's rings (a new epoch: its frames and track ids are new)."""
        self.welcome = welcome
        run = (welcome["pid"], welcome["epoch"])  # (a service started again counts its runs from 1 again)
        if run == self.run and (self.ring is not None or not welcome.get("ring")):
            return
        for ring in (self.ring, self.full_ring):
            if ring is not None:
                ring.close()
        self.ring = self.full_ring = None
        self.run, self.epoch = run, welcome["epoch"]
        if welcome.get("ring"):
            self.ring = Ring(welcome["ring"], slots=welcome["slots"], shape=tuple(welcome["shape"]))
            self.full_ring = Ring(welcome["full"], slots=welcome["full_slots"], shape=tuple(welcome["full_shape"]))
        self.states.clear()  # (the run before's: other frames, other track ids)

    def _send_on(self, conn, msg) -> None:
        with self._send_lock:
            conn.send(msg)

    def _send(self, *msg) -> bool:
        conn = self._conn
        if conn is None:
            return False
        try:
            self._send_on(conn, msg)
            return True
        except (OSError, ValueError):
            return False

    def ready(self, timeout: float = HELLO_WAIT_S) -> bool:
        """Wait (`timeout` s at most) to be welcomed, and if the service is to look at another map for it, for that run
        (no state of the map before is handed out then). Raises RuntimeError if the service refused this command
        (another command that acts holds it on another map)."""
        def welcomed():
            w = self.welcome or {}
            return self.refusal is not None or (self.alive and w.get("next", w.get("map")) == w.get("map"))
        with self._cond:
            self._cond.wait_for(welcomed, timeout)
        if self.refusal is not None:
            raise RuntimeError(self.refusal)
        return self.alive

    def status(self, timeout: float = 2.0) -> dict | None:
        """What the service says of itself (its clients, frames, epoch), or None."""
        with self._cond:
            self._fulls.pop(-1, None)
        if not self._send("status"):
            return None
        with self._cond:
            self._cond.wait_for(lambda: -1 in self._fulls, timeout)
            return self._fulls.pop(-1, None)

    # --- the Feed -------------------------------------------------------------------------------------------

    def on_map(self) -> bool:
        """Whether the states it's handed are of its map: a command that acts on one is handed only those of the
        service's run on it (once a reconnect has it welcomed to a service on another map, the babysitter's say, that
        service's run is moving to its map: its states till then are the other map's). Any other: whatever it looks at."""
        if not self.hello.acts or self.hello.map is None:
            return True
        w = self.welcome or {}
        return w.get("map") == w.get("next", w.get("map")) == self.hello.map

    def latest(self, want: Asks, timeout: float = feed.FEED_WAIT_S, ask: bool = True) -> WorldState | None:
        deadline, asked = time.monotonic() + timeout, None
        with self._cond:
            while True:
                live = self.alive and self.on_map()
                st = newest_fresh(self.states, want) if live else None
                if st is not None:
                    self.served += 1
                    return st
                left = deadline - time.monotonic()
                newest = newest_frame(self.states) if live else None
                if (newest is not None and newest.t >= want.after and not newest.usable) or left <= 0:
                    self.refused += 1
                    return None
                if live and ask and asked is None:  # (once: a frame asked for comes, or the look asks again)
                    wanted = to_ask(want)
                    if self._send("ask", wanted):
                        asked = wanted
                self._cond.wait(left)

    def problem(self) -> Problem | None:
        """Why there's no state to act on now: the newest one's (the game not on screen or not as expected), or the
        service not reached, or its run not on this command's map yet; None if the newest is usable."""
        with self._cond:
            if not self.alive:
                return Problem("perception", self.why or "the perception service isn't reached")
            if not self.on_map():
                w = self.welcome or {}
                return Problem("perception", f"the perception service looks at map {w.get('map')}, not "
                                             f"{self.hello.map}: waiting for its run on {self.hello.map}")
            newest = newest_frame(self.states)
            if newest is None:
                return Problem("perception", "no state from the perception service yet")
            return newest.bad

    def bring_forward(self, problem: Problem | None) -> None:
        """A command that sends keys brings the game to the front when it isn't (the service never does), once a second
        at most, waiting BRING_WAIT_S for it (Windows' Alt+Tab-like switch from half way: window.SWITCH_FALLBACK); never
        while the window is unfit in a way only the user sets right (framecheck.WAIT_KINDS), but for a minimized game
        with `restores` (the agent's hunt, while a segment runs), which is restored; nor while the agent's hard stop
        holds every input (`while_open`: the hard stop's check and the bring-forward one step, so none begins once the
        hard stop has shut its gate, and one already under way is waited for, control.client.ACT_WAIT_S at most; one
        still under way past that, a window not answering, is said in the agent's log): a whole frame's read under way
        at its cut (`full_frame`: the pet's panel, a hunt's start reads, a key check's) had pulled the game in front of
        the console it was typed in, where Senses.look's no longer did, its hands off (the review of S1S-stop); and
        asked first, then done, a hard stop shut between the two had it pulled forward after `ctl stop --now` had
        returned (the review of S1S-ld). None held by the hard stop starts its once-a-second wait. The wait is outside
        that step (window.come_to_front: a hard stop never waits on it), its switch through `while_open` again. Whether
        it may at all is window.bring_to_front's to say (window.front_refused: the Lie Detector alarm's file, the
        agent's gate, asked at every look of the wait)."""
        kinds = ("window", "minimized") if self.restores else ("window",)
        if not self.hello.acts or problem is None or problem.kind not in kinds or not self.title:
            return
        now = time.monotonic()
        if now - self._fronted < 1.0:
            return
        came: list = []

        def front() -> None:  # (no wait in it: window.bring_to_front's `wait` 0, all a hard stop waits for)
            try:
                came.append(window.bring_to_front(self.title))
            except RuntimeError:
                pass
        if self._while_open is None:
            front()
        elif not self._while_open(front):
            return
        self._fronted = now
        if came == [False]:  # (not in front at once: waited for outside `while_open`, its switch through it)
            try:
                window.come_to_front(self.title, BRING_WAIT_S, through=self._while_open)
            except RuntimeError:
                pass

    def frame_of(self, st: WorldState) -> np.ndarray:
        """The state's look frame, copied out of the ring; black if it's no longer there (counted: `lost`; her
        heading's pictures never learn a black box: perception.heading.Heading.add)."""
        ring = self.ring
        frame = None if ring is None or st.slot is None or st.epoch != self.epoch else ring.get(st.slot, st.seq)
        if frame is not None:
            return frame
        self.lost += 1
        w, h = st.geo.frame_size
        return np.zeros((h, w, 3), np.uint8)

    def full_frame(self, after: float, timeout: float = FULL_WAIT_S, any_size: bool = False) -> np.ndarray:
        """The game window at full size (RGB) as shown at `after` or later: the pet's panels, the pick-up log. Raises
        BadLook if the service had none to give (the game not on screen, the service not reached). A command that sends
        keys has the game brought to the front first if it wasn't, and asks again once (as its own capture did). With
        `any_size`, while the frames aren't fit to read for a fault Alt+Enter mends (the client another size, the game
        drawing off it), the client's picture as it is, unchecked (perception.frames.glimpse: 1366x768, or 1920x1080
        brought from any other size): what the size fix looks for the Lie Detector on, and the pet for the HUD."""
        try:
            return self._full(after, timeout, any_size)
        except BadLook as e:
            if not self.hello.acts or e.kind != "window":
                raise
            self._fronted = -1e18
            self.bring_forward(e.problem)
            time.sleep(0.3)
            return self._full(time.monotonic(), timeout, any_size)

    def _full(self, after: float, timeout: float, any_size: bool = False) -> np.ndarray:
        with self._cond:
            self._rid += 1
            rid = self._rid
        if not self._send("full", rid, after, *((True,) if any_size else ())):
            raise BadLook(Problem("perception", self.why or "the perception service isn't reached"))
        with self._cond:
            self._cond.wait_for(lambda: rid in self._fulls or not self.alive, timeout)
            got = self._fulls.pop(rid, None)
            ring = self.full_ring
        if got is None:
            raise BadLook(Problem("perception", self.why or f"no frame from the perception service within {timeout} s"))
        if got["bad"] is not None:
            raise BadLook(got["bad"])
        if got.get("frame") is not None:  # (any size: the client's picture down the pipe)
            return got["frame"]
        frame = None if ring is None or got["epoch"] != self.epoch else ring.get(got["slot"], got["seq"])
        if frame is None:
            raise BadLook(Problem("perception", "the frame was gone before it was copied"))
        return frame

    def wait_frame(self, timeout: float) -> bool:
        with self._cond:
            newest = lambda: max((st.seq for st in self.states), default=0)
            seen = newest()
            return self._cond.wait_for(lambda: not self.alive or newest() > seen, timeout) and self.alive

    def drain_events(self, upto: float | None = None) -> list[Event]:
        with self._cond:
            return feed._drain(self.events, upto)

    def pending_events(self, upto: float | None = None) -> list[Event]:
        with self._cond:
            return super().pending_events(upto)

    def newest(self, after: float) -> WorldState | None:
        with self._cond:
            if not self.alive or not self.on_map():
                return None
            st = newest_frame(self.states)
        return st if st is not None and st.usable and st.t >= after else None

    def newest_state(self) -> WorldState | None:
        """The newest state the service handed it, whatever it says (the game not on screen too: one saying why), while
        it's connected and on its map; None otherwise. (The agent's look at the pass dialog: agent.ports.)"""
        with self._cond:
            if not self.alive or not self.on_map() or not self.states:
                return None
            return self.states[-1]

    def throw(self, t: float, side: str, attack: str | None = None, aim: tuple | None = None) -> None:
        if self.hello.throws:  # (her attack's id and aim only when told: a service started before takes the message as
            # ever, reading what it knows of it)
            self._send("throw", t, side, *(() if attack is None and aim is None else (attack,)),
                       *(() if aim is None else (tuple(aim),)))

    def close(self) -> None:
        self._closing = True
        self._send("bye")
        conn = self._conn
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        with self._cond:
            self.alive = False
            self.why = self.why or "closed"
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(2.0)
        for ring in (self.ring, self.full_ring):
            if ring is not None:
                ring.close()
        self.ring = self.full_ring = None

    @property
    def closed(self) -> bool:
        """Whether it's been closed (`close`): it connects no more, and a command lets it go (gamelab.__main__'s
        _perception: the agent's, whose hunters' clients are closed as each is let go of)."""
        return self._closing
