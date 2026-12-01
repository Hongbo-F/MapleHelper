"""gamelab's command line (`python -m gamelab -h`): the key player, calibration, exploring and measuring
moves with recordings, hunting, navigation and tours in the game, the mini-map, and the simulator.

The top of the stack: it may import every layer. Only what many commands share (analysis, control and
the shared modules) is imported up here; the other layers are imported by the commands that use them.
"""

import argparse
import ctypes
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from maplehelper.combos import COMBOS
from maplehelper.engine import LEFT, RIGHT

from . import paths, telemetry, window, winsec
from .analysis import analyze, calibration, recordings
from .analysis.track import airborne, track
from .control import client
from .control.timeline import action_events, chain, her_setup
from .perception.framecheck import BadLook
from .paths import LAB, PLAYER_LOG, RECORDINGS, REPO, SHOTS
from .screen import STRETCHED, geometry

DEFAULT_MAP = 10000012  # Victoria Road: Thicket Around the Beach II
FRONT_WAIT_S = 3.0  # s a hunting command waits for the game to come to the front before it gives up (_to_game)
MINIMIZED_POLL_S = 0.5  # s between looks at whether the minimized game was restored (`watch` waits: _game_geometry)
MINIMAP_TRIES = 3       # times the map's minimap picture is tried before a command that acts stops (_minimap_picture),
MINIMAP_RETRY_S = 0.5   # ... this long apart (in case what kept it from loading passes)
# `watch`: how often it says on the console how what the perception service sees is going (the service publishes the
# telemetry itself: localization.service.SCENE_S, TRACKS_S).
WATCH_STATUS_S = 10.0
WATCH_LIE_DETECTOR_S = 0.5  # --lie-detector: s between checks of the screen for it (the player checks 4 a second)
# Commands that bring the game to the front or send it input; refused while the alarm is set.
GAME_COMMANDS = {"player", "calibrate", "window", "snap", "act", "do", "lock", "combo", "hunt", "nav", "tour"}
# Commands that attack in the game: refused for a character whose attacks aren't built for
# them (_refused_as): the magician hunts (`hunt`, `nav`, `tour`: her Magic Claw, gamelab.attack.magic, from 2026-10-29),
# the rest stay the thief's (HERS_NOT_YET)
ATTACKING = {"lock", "combo", "hunt", "nav", "tour"}
HUNTS_AS_ANY = {"hunt", "nav", "tour", "run"}  # (`run`: the agent hunts in its own process, as the one chosen)
HERS_NOT_YET = {"lock": "its lock measurements are the thief's throws (her Magic Claw's lock is L1's to measure)",
                "combo": "its combos are the thief's (jump throws and jump-back shots: Magic Claw isn't cast mid-jump)"}
# Commands that look at the game or act in it. Until her bottom bar is read (the design's S0g: nothing tells a running
# process who plays) each plays another character than the thief only when she's named (--character, before or after
# the command's name, or GAMELAB_CHARACTER): under `character use`'s setting (lab/settings.toml [hunt] character) or
# [characters] default alone the thief plays it, and says so (_unnamed); but the agent and the perception service
# (FOLLOW_CHOICE) and the commands that hunt play the one chosen (the agent, `python -m gamelab run`, plays the one
# chosen as it starts and names her to its children, GAMELAB_CHARACTER; the babysitter started the perception service
# with no --character: `character use` and its restart switch it), and a command that hunts refuses a service
# perceiving another character than hers (_perceives_her). On saved frames (`perceive --frames`, its own pipe, offline)
# it's anyone's. `run` isn't a GAME_COMMAND: it starts with the Lie Detector's alarm up too, halted on it.
IN_GAME = GAME_COMMANDS | {"perceive", "watch", "save-recent", "spot", "run"}
FOLLOW_CHOICE = {"perceive", "run"}
LIE_DETECTOR_EXIT = 3   # exit code after the Lie Detector stopped a command (the safety stop's: behavior.safety.EXIT,
                        # out of darts': behavior.darts.EXIT)

SW_SHOWMINNOACTIVE = 7  # ShellExecute: start the player minimized, not activated
SHELL_ERRORS = {5: "the UAC prompt was declined", 2: "python not found", 3: "folder not found"}
STOP_PLAYER_ASK_S = 2.0  # s `stop-player` waits for the agent's answer to its hard stop, then stops the player itself
TOUR_LOOP_NO_AGENT = 2  # `tour --loop`'s exit code with no agent running (its hunt is the agent's: _tour_loop)
TOUR_LOOP_MINUTES = 20.0  # `tour --loop`'s hunt with no --minutes, as long as its own loop hunted before S1 (`ctl
                          # hunt` with none: [hunt] minutes, 0 there until stopped)

TAP_MS = 40             # a key tap: down, and up this much later
SETTLE_S = 0.6          # rest between recorded runs (lock, combo)
MOVES_BACK = {"jump_back_shot", "hop_back"}  # combos whose jumps must carry her away
FACE_MS = 600  # each run first taps the arrow she should face, like her own last arrow press
SHOT_BAND = 30          # `hunt shots` groups throws by the target's height in bands this tall (map units)
# `sheet --around-her`: a box around her name tag (x, y from its top-left corner, width, height; she
# stands above it), shown this many times larger.
AROUND_HER = (-40, -60, 120, 80)
AROUND_HER_ZOOM = 3


def _game_title() -> str:
    return her_setup()[0].game_window_title


def _game_geometry(title: str, restore: bool = False, wait: bool = True, stopped=None):
    """The game window's geometry (screen.Geometry, from its client size). Minimized, its client area isn't the
    game's (GetClientRect gave 432x54 on 2026-10-24), so it's read once the window is back: with `restore` (the
    commands that bring the game to the front anyway: their first look did, before its size was read here) the
    window is restored and brought forward first (window.bring_to_front); without (`watch`, `hunt look`, which never
    bring it forward), this waits until whoever is at the PC restores it; and with `wait` False too (the agent's idle
    hunter: its parts', agent.host), it doesn't: the build fails at once, a wait on the game
    (agent.supervisor.GameAway: the look and the failure one step, where its `fit`'s look before it left a game
    minimized in between to hold the agent's loop here, the review of C28). Otherwise it reads the window only. Not
    restored once the agent's hard stop has shut its gate (client.HardStopped: a hunt's start, the agent's), nor once
    a hunt session's stop has nothing more sent (`stopped`, its start's: agent.build.refuse, StopAsked). The gate's
    check and the focus change are one step, as a press's (control.window_size._brought): client.while_open, the focus
    change with no wait in it (window.bring_to_front's; False, not done: the gate shut since, HardStopped), so none
    begins once the gate is shut, and one under way is waited for by the hard stop (client.ACT_WAIT_S at most; one
    still under way past that, a window not answering, may yet bring the game forward, which the agent's log says);
    the wait for the game outside that step (window.come_to_front, FRONT_WAIT_S), its switch through while_open again.
    Asked, then brought forward with its wait, a hard stop come between the two had the game restored and brought in
    front of the console `ctl stop --now` was typed in after it had returned (the review of S1V-fixes)."""
    hwnd = window.find_game(title)
    if window.minimized(hwnd):
        if restore:
            client.refuse_stopped()
            if stopped is not None:  # (a held stop's too: the review of S1T-agent)
                from .agent.build import refuse
                refuse(stopped)
            came: list = []
            if not client.while_open(lambda: came.append(window.bring_to_front(title))):
                raise client.HardStopped(f"{client.stopped() or 'a hard stop'}: nothing is sent until `ctl resume`")
            if not came[0]:
                window.come_to_front(title, FRONT_WAIT_S, through=client.while_open)
            if window.minimized(hwnd):
                raise RuntimeError("the game is minimized and didn't come back: restore it, then run this again")
        elif not wait:
            from .agent.supervisor import GameAway
            raise GameAway("the game is minimized")
        else:
            print("the game is minimized: waiting for it to be restored (nothing is read; Ctrl+C stops)", flush=True)
            while window.minimized(hwnd):
                time.sleep(MINIMIZED_POLL_S)
    area = window.client_rect(hwnd)
    return geometry(area["width"], area["height"])


# --- the player and the Lie Detector ---------------------------------------------------------------------

def cmd_player(args) -> int:
    client.check_alarm()
    if not args.elevate:
        from .control.player import serve
        serve()
        return 0
    from .control import player
    if player.running():  # (one at a time: player.only_one; no UAC prompt for one that would refuse)
        print("a player is already running: `python -m gamelab stop-player` first to start a new one")
        return 0
    # ShellExecute "runas" shows the UAC prompt and starts `python -m gamelab player` elevated.
    rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, "-X utf8 -m gamelab player",
                                             str(REPO), SW_SHOWMINNOACTIVE)
    if rc <= 32:  # ShellExecute's error codes
        reason = SHELL_ERRORS.get(rc, "see ShellExecute docs")
        print(f"couldn't start the player as administrator: error {rc} ({reason})")
        return 1
    print(f"player starting as administrator; log: {PLAYER_LOG}")
    return 0


def cmd_run(args) -> int:
    """`run`: the agent (gamelab.agent.main, imported here alone: the elevated player's process never loads it), with
    perceive, the key player and the viewer as its children and her hunts, parks and care between hunts in its own
    process, the hunters built with this module's helpers (_MainParts)."""
    from .agent.main import cmd_run as run
    return run(args, _MainParts())


def cmd_ctl(args) -> int:
    """`ctl`: the agent's commands over its control pipe (gamelab.agent.ctl, imported here alone: unelevated, it plays
    no character and loads nothing of the stack). A character named (--character, GAMELAB_CHARACTER: `main` set it) is
    passed on: `ctl hunt` asks no hunt of an agent that plays another (the audit of S1: it hunted as the agent's, the
    name ignored), as `tour --loop` doesn't."""
    from . import character
    from .agent.ctl import cmd_ctl as ctl
    named = getattr(args, "character", None) or (character.active_id() if character.named() else None)
    return ctl(args, character=named)


def cmd_stop(args) -> int:
    """`stop`: `ctl stop` (agent.ctl), whatever runs (owner question 50: the command's name kept as its two-line
    alias): the agent's hunt stops and she parks (with none, she parks; parking or retreating, she stops where she is),
    its reply once her park is over, 0 she's there or no park is made now (waiting: a park wanted, the guard's; halted,
    or a hunt stopped in its wait on the Lie Detector: nothing moves her), 1 a park short of a safe place or stopped
    where she is. With no agent running nothing is sent, exit 4 (no agent): a dev command's hunt isn't asked to stop,
    nor is she parked (Ctrl+C in its console ends it). Nor is the grind loops' STOP file touched any more ([AGT] 9.3:
    the loops go with S1; a grind of theirs is the agent's hunt, `tour --loop`'s, which `ctl stop` ends)."""
    from .agent.ctl import cmd_ctl as ctl
    return ctl(SimpleNamespace(verb="stop", now=False, quit=False, no_wait=False))


def cmd_guard(args) -> int:
    """`guard [mode]`: `ctl guard [mode]` (agent.ctl), whatever runs. The guard runs in the agent alone since the pet
    host went, and goes by lab/settings.toml's [guard] mode: while the agent runs, set (and said) through its pipe;
    with none, written for its next start (`guard` alone says the file's mode, exit 4: no agent). Its old switch,
    lab/guard_mode.txt, which the pet host's guard read and lab/settings.toml's first write imports (this one's, with
    no file), isn't written: a `guard off` that wrote it left the agent started next on its guard."""
    from .agent.ctl import cmd_ctl as ctl
    return ctl(SimpleNamespace(verb="guard", mode=args.mode))


def cmd_stop_player(args) -> int:
    """`stop-player`: the key player stopped, its "player stopped" waited for. With no agent running, as ever: lab/STOP,
    which the player reads between plans and inside one. While the agent runs, the hard stop (owner question 73): `ctl
    stop --now` over its control pipe (every plan cut at once, the Lie Detector's alarm up too, she goes nowhere, the
    player held until `ctl resume`); with no answer in STOP_PLAYER_ASK_S (the agent hung, its pipe not served yet,
    failing or another's), or one that says it wasn't done (not ok: a request this agent doesn't take, one it failed
    to take, the player not held), it stops the player here as before (agent.ctl.stop_here), lab/STOP touched and
    every plan cut (the alarm up too), which the Keeper takes as a stop by hand: the player held, its controller told
    (HardStop). lab/STOP and the player's log as gamelab.paths has them as it runs (the Keeper's own: one file)."""
    stop, log = paths.STOP, paths.PLAYER_LOG
    stop.parent.mkdir(parents=True, exist_ok=True)
    if winsec.agent_running():
        from .agent import ctl
        reply = ctl.hard_stop(STOP_PLAYER_ASK_S)
        if reply is not None:
            print(f"the agent: {reply.said}")
        if reply is None or not reply.ok:
            print((f"the agent didn't answer in {STOP_PLAYER_ASK_S:g} s" if reply is None else
                   "the agent didn't do it") + ": lab/STOP touched and every plan cut here (the agent holds the player "
                                               "until `ctl resume`)")
            ctl.stop_here()
    else:
        stop.touch()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if log.exists() and log.read_text(encoding="utf-8").rstrip().endswith("player stopped"):
            print("player stopped")
            return 0
        time.sleep(0.2)
    print("asked the player to stop; it hasn't confirmed (maybe it wasn't running)")
    return 0


def cmd_notify(args) -> int:
    """The phone's pushes (control.notify): set up, say where they go, send a test."""
    from .control import notify
    if args.setup_bark or args.test_bark:
        if args.setup_bark:
            notify.setup_bark(args.setup_bark)
            print(f"critical alerts go to the Bark app through {notify.BARK_CONFIG} (its device key kept there)")
        if args.test_bark:
            bcfg = notify.load_bark()
            if bcfg is None:
                print(f"no Bark set up: {notify.BARK_CONFIG} missing or its key empty (`notify --setup-bark KEY`)")
                return 1
            try:
                notify.send_bark(bcfg, "gamelab test", f"a test critical alert at {time.strftime('%H:%M:%S')}: a "
                                                       "Lie Detector comes like this", "critical")
            except Exception as e:
                print(f"the test Bark push failed: {type(e).__name__}: {e}")
                return 1
            print("test critical alert sent through Bark")
        return 0
    if args.setup_sms or args.test_sms:
        if args.setup_sms:
            got, ready = notify.setup_mail(args.setup_sms)
            print(f"texts go to {', '.join(got['to'])} through {got['host']}:{got['port']} ({notify.MAIL_CONFIG})"
                  + ("" if ready else ": fill in its \"user\" (your email address) and \"password\" yourself (for "
                                      "Gmail an app password: Google Account, Security, 2-Step Verification, App "
                                      "passwords), then `python -m gamelab notify --test-sms`"))
        if args.test_sms:
            mcfg = notify.load_mail()
            if mcfg is None:
                print(f"no text set up: {notify.MAIL_CONFIG} missing or its user, password or addresses empty")
                return 1
            try:
                notify.send_mail(mcfg, "gamelab test", f"a test text at {time.strftime('%H:%M:%S')}: a Lie "
                                                       "Detector comes like this")
            except Exception as e:
                print(f"the test text failed: {type(e).__name__}: {e}")
                return 1
            print(f"test text sent to {', '.join(mcfg['to'])}")
        return 0
    bcfg, mcfg = notify.load_bark(), notify.load_mail()
    print("critical alerts: " + ("through Bark" if bcfg else f"none ({notify.BARK_CONFIG} missing: `notify "
                                                                  "--setup-bark KEY`)"))
    print("texts: " + (f"to {', '.join(mcfg['to'])} through {mcfg['host']}" if mcfg else
                       f"none ({notify.MAIL_CONFIG} missing or not filled in: `notify --setup-sms ADDRESS`)"))
    return 0 if bcfg or mcfg else 1


def cmd_clear_alarm(args) -> int:
    from .control import lie_recorder
    from .control.alarm import alarm_info, clear_alarm
    folder = lie_recorder.going()
    if folder is not None and alarm_info() is not None:
        # Cleared now, a running player would stop END_S after the Lie Detector's last sight, the person maybe
        # still at it (the spotter can't see the figure tracking: lie_recorder.END_S); and the commands would run.
        print(f"the Lie Detector's recording is still going ({folder}): it ends once the game has shown no Lie "
              f"Detector for {lie_recorder.END_S:g} s (a window over some of it counts; the game minimized or gone "
              "doesn't). The alarm stays up: run `clear-alarm` again then.")
        return LIE_DETECTOR_EXIT
    info = clear_alarm()
    if info is None:
        print("no Lie Detector alarm is set")
    else:
        print(f"cleared the Lie Detector alarm from {info.get('time', '?')} "
              f"(screenshot: {info.get('screenshot', 'none')})")
    if folder is not None:
        print(f"the Lie Detector recording is still going: {folder} (until it has been off the screen for "
              f"{lie_recorder.END_S:g} s)")
    elif folders := lie_recorder.recordings():
        summary = lie_recorder.summary_of(folders[-1])
        print(f"the last recording: {folders[-1]} " + (
            f"({summary['outcome']}: {summary.get('grabs', '?')} looks over {summary['duration_s']:.0f} s, ended: "
            f"{summary['end']})" if summary else "(unfinished: the player stopped while it was written)"))
    if info is not None:
        print(f"a running player stops now (or, if the Lie Detector is still up, once it has been off the screen "
              f"for {lie_recorder.END_S:g} s): the agent's Keeper starts it again (then `ctl resume [--map M]` "
              "lifts its halt on the Truth Booth), or with no agent `python -m gamelab player --elevate`. The game "
              "flagged automated play once; keep sessions short and supervised.")
    return 0


def cmd_stats(args) -> int:
    """Her stats as perception has them (behavior.bootstrap): her stats file (her DEF, kept: her stat window's W.DEF if
    read, else the last fit to her touches; her max HP and level as last read) and her DEF fitted to her kept touches
    now; with `--frame`, her W.DEF read off a saved frame with her stat window's Detail panel open
    (perception.stat_window), kept as hers from then on. Offline: no game, no keys. Live: `--read` (her stat window
    opened, read and closed as a hunt's start does it: behavior.statcheck, the reader calibrated first), `--read
    --record` (the calibrating capture: _stats_recorded); `--calibrate FRAME` the reader set up from a saved live frame
    (_stats_calibrate)."""
    import json as _json

    from PIL import Image

    from .behavior.bootstrap import HerStats, fit_defence
    from .behavior.safety import Touches
    from .perception import stat_window
    if getattr(args, "calibrate", None):
        return _stats_calibrate(args)
    if getattr(args, "read", False):
        return _stats_live(args)
    files = paths.of()
    touches = Touches(files.touches)
    stats = HerStats(files.stats, touches.rows)
    cal = stat_window.Calibration.load()
    print("her stat window's reader: " + (cal.words() if cal is not None else
                                           "not calibrated on this client yet (`gamelab stats --read --record`, live)"))
    if args.frame:
        frame = np.asarray(Image.open(args.frame).convert("RGB"))
        got = stat_window.read_wdef(frame)
        if got.wdef is None:
            print(f"{args.frame}: W.DEF not read: {got.why}")
            return 1
        print(f"{args.frame}: W.DEF {got.wdef} (the stat window's Detail panel at {got.at}; read {got.text!r})")
        if (note := stats.see_window(got.wdef, rows=touches.rows)) is not None:
            print(f"  {note}")
    try:
        kept = _json.loads(files.stats.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = None
    print(f"her stats file: {files.stats}" + ("" if kept else " (none kept yet)"))
    if kept:
        def when(key: str) -> str:
            at = kept.get(f"{key}_at", kept.get("at"))
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(at)) if at else "never"
        print(f"  as last read: max HP {kept.get('max_hp')} ({when('max_hp')}), level {kept.get('level')} "
              f"({kept.get('level_from') or '?'}, {when('level')}) (her HUD's: a hunt reads them again at its start, "
              "these aren't used for it)")
    print(f"  her {stats.defence.words()}")
    fit = fit_defence(touches.rows)
    print(f"  her kept touches ({len(touches.rows)}, {files.touches}) fit {fit.words()}")
    read = stats.window_read.get("read") if stats.window is not None else None
    if read:
        print(f"  her stat window's other values then (level {stats.window_read.get('level')}): "
              + ", ".join(f"{k} {v}" for k, v in read.items()))
    return 0


STAT_RECORD_FPS = 15   # stats --record: frames a second recorded after each of its keys and its click ...
STAT_OPEN_MS = 1500    # ... for this long after her stats key ...
STAT_CLICK_MS = 1200   # ... after the click on DETAIL ...
STAT_CLOSE_MS = 1200   # ... and after each closing key
STAT_LATE_S = 1.0      # ... and one frame this long after the key's recording if it showed nothing open


def _stats_live(args) -> int:
    """stats --read: live (the player running), her stat window opened, read and closed (behavior.statcheck), as a
    hunt's start does it but whatever her stats file says (`--record`: the calibrating capture, _stats_recorded).
    Nothing but her stats key, a mouse move, one click on DETAIL and Esc (only with it seen open) is sent; with the Lie
    Detector alarm up, nothing."""
    from .behavior.statcheck import StatCheck, stats_key
    if client.alarm_up():
        print("the Lie Detector alarm is up: nothing sent")
        return 3
    _record("stats", args.map)
    hunter = _hunter(args, throws=False)
    if not _to_game():
        return 1
    key, where = stats_key(hunter.actions.keys)
    if key is None:
        print(f"her stat window: not opened: {where}")
        return 2
    if args.record:
        return _stats_recorded(hunter, key, where, click=not args.no_click)
    check = StatCheck(hunter, log=_log)
    hunter.stat_check = check
    out = check.run(quiet=not args.anywhere, force=True)  # (whatever her stats file says)
    print(out.text)
    if check.window_state == "may be open":
        print("HER STAT WINDOW MAY BE OPEN IN THE GAME: close it with S or Esc")
    return 0 if out.what == "read" else 1


def _stats_recorded(hunter, key: str, where: str, click: bool = True) -> int:
    """stats --read --record: the calibrating capture, live. A frame before (the client at 1366x768, else nothing sent;
    the window open already, nothing sent: the capture needs a frame without it); the mouse off where it opens and her
    stats key (`key`), recorded (STAT_RECORD_FPS for STAT_OPEN_MS; one more frame STAT_LATE_S later if none showed it),
    each frame looked at for the game data's pictures (and a calibration's own, if there is one). Not found by them:
    the last frame against the one before (perception.stat_window.changed_boxes) tells a window that opened (then
    calibrated from it by its labels, `calibrate`, the OCR) from nothing (no more sent). The DETAIL panel not open with
    it: a click on DETAIL (not with `click` False), recorded. The last frame read (the OCR). Closed: her stats key,
    recorded, Esc only if the frames at its end still show it, once more so. Seen and closed: the calibration saved
    (lab/stat_window.json: a hunt opens it from then on), her W.DEF kept as hers. Frames and a report under
    lab/shots/statwindow-<time>/."""
    import json
    from .behavior.statcheck import MOUSE_AT
    from .perception import stat_window as sw
    out = SHOTS / f"statwindow-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"key": key, "key_from": where, "sent": []}
    print(f"her stats key: {key.upper()} ({where})")

    def keep(name, frame):
        Image.fromarray(np.asarray(frame)).save(out / f"{name}.png")

    def done(code: int) -> int:
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"  (frames and report: {out})")
        return code

    old = sw.Calibration.load()
    before = np.asarray(hunter.senses.eyes._capture())
    keep("before", before)
    h, w = before.shape[:2]
    report["client"] = [w, h]
    if (w, h) != sw.FRAME:
        report["result"] = f"the client is {w}x{h}, not 1366x768: nothing sent (the window is read at 1366x768)"
        print(report["result"])
        return done(2)
    if sw.is_open(before, old):
        report["result"] = ("her stat window is open already: close it (S or Esc) and run this again (the capture needs "
                            "a frame without it); nothing sent")
        print(report["result"])
        return done(2)

    def recorded(events, ms, name, use):
        res = client.submit(events, fps=STAT_RECORD_FPS, duration_ms=ms, scale=1, lead_ms=0, name=name)
        report["sent"].append(name)
        frames, times = [np.asarray(f) for f in _frames_of(res)], res.get("times")  # (a numpy array of them, live)
        found = [sw.find_all(f, use) for f in frames]
        report[f"{name}_frames"] = [[None if times is None else float(times[i]),
                                     {k: (None if v[0] is None else list(v[0])) for k, v in x.items()},
                                     {k: round(v[1], 1) for k, v in x.items()}] for i, x in enumerate(found)]
        return frames, found

    def seen(found) -> bool:
        return any(v[0] is not None for v in found.values())

    state = {"window": "not sent"}  # (how her stat window was left: what an error halfway says)
    try:
        state["window"] = "may be open"  # (before her stats key goes out: a plan stopped halfway may have sent it)
        frames, found = recorded([[0, "mouse", *MOUSE_AT], [150, key, "down"], [190, key, "up"]], STAT_OPEN_MS,
                                 "stat_window_open", old)
        if not found or not seen(found[-1]):
            time.sleep(STAT_LATE_S)
            late = np.asarray(hunter.senses.eyes._capture())
            keep("late", late)
            frames, found = [*frames, late], [*found, sw.find_all(late, old)]
        if not frames:
            report["result"] = ("no frame after her stats key: not known whether it opened. Look at the game; close it "
                                f"with {key.upper()} or Esc if it's open")
            print(report["result"])
            return done(1)
        last = frames[-1]
        keep("open", last)
        # Whose templates find it: a calibration's from before (its own cut ones, if live), else the game data's (None);
        # `known`: found by them (else a window cut from the frame by `calibrate`, or one not told: the frame against the
        # one before says whether it's still open)
        use, cal, known = old, None, True
        if seen(found[-1]):
            first = next(i for i, x in enumerate(found) if seen(x))
            rows = report["stat_window_open_frames"]
            when = rows[first][0] if first < len(rows) else None
            print("seen open by the " + ("game data's" if old is None or old.source == "copy" else "calibration's")
                  + " pictures" + ("" if when is None else f", {when:.2f} s into the plan") + ": "
                  + ", ".join(f"{k} at {tuple(v[0])} (fit {v[1]:.1f})" for k, v in found[-1].items() if v[0] is not None))
        else:
            boxes = sw.changed_boxes(before, last)
            report["changed"] = [list(b) for b in boxes]
            if not boxes:
                state["window"] = "not opened"
                report["result"] = (f"nothing opened after {key.upper()} (no window where the frame changed): "
                                    f"{key.upper()} may not be ABILITY in her key bindings (`gamelab keys --read`); "
                                    "nothing more sent")
                print(report["result"])
                return done(1)
            print(f"a window opened at {', '.join(str(tuple(b)) for b in boxes)} that the game data's pictures don't "
                  "match: calibrating from its labels (the OCR)")
            cal, said = sw.calibrate(last, before)
            report["calibrate"] = said
            print(f"  {said}")
            use, known = cal, cal is not None
        place = sw.find_all(last, use) if known else {}
        with_main = place.get("detail", (None,))[0] is not None
        if (place.get("main", (None,))[0] is not None and sw.wants_detail({k: v[0] for k, v in place.items()}, use)
                and sw.can_click(use)):
            if click:
                x, y = sw.detail_button(place["main"][0], use)
                frames2, _ = recorded([[0, "mouse", x, y], [80, "lbutton", "down"], [140, "lbutton", "up"],
                                       [200, "mouse", *MOUSE_AT]], STAT_CLICK_MS, "stat_window_detail", use)
                if frames2:
                    was, last = last, frames2[-1]
                    keep("detail", last)
                    if use is not None and use.source == "live" and "detail" not in use.panels:
                        boxes = sw.changed_boxes(was, last)
                        if boxes:  # (the DETAIL panel cut too: what opened since the click)
                            more, said = sw.calibrate(last, was, boxes=boxes[:1])
                            print(f"  the DETAIL panel: {said}")
                            if more is not None and more.source == "live":
                                for k, v in more.panels.items():
                                    use.panels["detail" if "wdef" in v.get("cells", {}) else k] = v
                                sw._live_template.cache_clear()
            else:
                print("  the DETAIL panel isn't open and --no-click: her W.DEF isn't read")
        reading = sw.read(last, None, use) if known else sw.StatReading(why="not found by any pictures")
        report["reading"] = reading.record()
        print(f"her stat window: {reading.text()}")

        def shown(frame) -> bool:
            if known:
                return seen(sw.find_all(frame, use))
            return bool(sw.changed_boxes(before, frame))

        for go, k in ((1, key), (2, "esc"), (3, "esc")):
            frames3, _ = recorded([[0, k, "down"], [40, k, "up"]], STAT_CLOSE_MS, f"stat_window_close{go}", use)
            if frames3:
                keep(f"closed{go}", frames3[-1])
            if not frames3:  # (no frame after it: not known, and no Esc sent unseen, the MENU's)
                report["result"] = (f"not known whether it closed (no frames after {k.upper()}): look at the game, "
                                    f"close it with {key.upper()} or Esc if it's open")
                break
            if not shown(frames3[-1]):
                report["result"] = f"read and closed ({k.upper()})"
                break
            if len(frames3) < 2 or not shown(frames3[-2]):  # (Esc only with two frames at its end still showing it)
                report["result"] = "not known whether it closed (open in one frame at the end): look at the game"
                break
        else:
            report["result"] = f"STILL OPEN after {key.upper()} and Esc twice: close it yourself ({key.upper()} or Esc)"
        print(report["result"])
        closed = report["result"].startswith("read and closed")
        if not closed:
            print("  not calibrated: it wasn't seen closed")
            return done(1)
        state["window"] = "closed"
        to_calibrate = ("run `python -m gamelab stats --calibrate "
                        f"{out / 'open.png'} --before {out / 'before.png'}` (or with --box x0,y0,x1,y1 for each panel) "
                        "once the frames are looked at")
        if not known or not reading.open:
            print(f"  not calibrated: {to_calibrate}")
            return done(1)
        from .behavior.statcheck import disagreement
        if (off := disagreement(reading, hunter.stats)) is not None:  # (its cells or the OCR off: a hunt would refuse it)
            report["disagreement"] = off
            print(f"  not calibrated: its read says {off}, her HUD's being the game's own (a misread: look at open.png "
                  f"and detail.png, then {to_calibrate})")
            return done(1)
        if cal is None:  # (found by the pictures it had: where they are now)
            at = {k: list(v) for k, v in reading.at.items() if v is not None}
            if old is not None and old.source == "live":
                cal = old
                for k, v in at.items():
                    cal.panels.setdefault(k, {})["at"] = v
            else:
                cal = sw.Calibration("copy", {k: {"at": v, "size": list(sw.templates()[k].size)} for k, v in at.items()})
        cal.detail_with_main, cal.key, cal.frames, cal.client, cal.at = with_main, key, str(out), (w, h), time.time()
        path = cal.save()
        report["calibration"] = str(path)
        print(f"calibrated: {cal.words()} -> {path}: a hunt's start reads it from now on")
        if reading.wdef is not None:
            from .behavior.bootstrap import HerStats
            from .behavior.statcheck import session_of
            files = paths.of()
            stats = HerStats(files.stats, hunter.touches.rows, session=session_of(hunter))
            note = stats.see_window(reading.wdef, rows=hunter.touches.rows,
                                    level=reading.level if reading.level is not None else hunter.stats.level,
                                    session=session_of(hunter), read=reading.values)
            kept = stats.window is not None and stats.window.low == float(reading.wdef)
            print(f"  her W.DEF {reading.wdef} " + (f"kept in her stats file ({files.stats})" if kept else "not kept")
                  + (f": {note}" if note else "") + (f"; her {stats.defence.words()}" if kept and note is None else ""))
        else:
            print(f"  her W.DEF not read ({reading.why}): run `gamelab stats --read` once it can be")
        return done(0 if reading.wdef is not None else 1)
    except BaseException as e:  # (the review of 2026-10-28: a crash after S left the window open, nothing said)
        import traceback
        report["error"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()
        if state["window"] == "may be open":
            report["result"] = (f"stopped halfway ({type(e).__name__}: {e}): HER STAT WINDOW MAY BE OPEN IN THE GAME: "
                                f"close it with {key.upper()} or Esc")
            print(report["result"])
        try:
            done(1)
        except Exception:  # (the report not written: the error goes on all the same)
            pass
        raise


def _stats_calibrate(args) -> int:
    """stats --calibrate FRAME [--before FRAME] [--box x0,y0,x1,y1 ...]: the stat window's reader set up from a saved
    live frame with the window open (perception.stat_window.calibrate: the game data's pictures if they're found, else
    each window cut from the frame, its value cells found by their labels with the OCR), the frame read with it, and the
    calibration saved (lab/stat_window.json). Offline: no game, no keys."""
    from .perception import stat_window as sw
    frame = np.asarray(Image.open(args.calibrate).convert("RGB"))
    before = np.asarray(Image.open(args.before).convert("RGB")) if args.before else None
    boxes = None
    if args.box:
        try:
            boxes = [tuple(int(v) for v in b.split(",")) for b in args.box]
            assert all(len(b) == 4 and b[0] < b[2] and b[1] < b[3] for b in boxes)
        except (ValueError, AssertionError):
            print("--box takes x0,y0,x1,y1 (client px, x0 < x1, y0 < y1)")
            return 2
    h, w = frame.shape[:2]
    if (w, h) != sw.FRAME:
        print(f"{args.calibrate} is {w}x{h}, not 1366x768: the window is read at 1366x768")
        return 2
    cal, said = sw.calibrate(frame, before, boxes=boxes)
    print(said)
    if cal is None:
        return 1
    reading = sw.read(frame, None, cal)
    print(f"read with it: {reading.text()}")
    cal.frames = str(args.calibrate)
    path = cal.save()
    print(f"calibrated: {cal.words()} -> {path}")
    return 0 if reading.wdef is not None else 1


def cmd_character(args) -> int:
    """Who plays (gamelab.character): her profiles, the one a command plays and why; `use <id>`: the one played when
    neither --character nor GAMELAB_CHARACTER names one (lab/settings.toml's [hunt] character: gamelab.settings);
    `check`: what the game's bottom bar shows, which isn't read yet (perception.whoami, to come): nothing is looked at."""
    from maplehelper.config import ConfigError

    from . import character
    from .settings import SettingsError
    try:
        if args.action == "use":
            if not args.id:
                print(f"use which? one of {', '.join(character.known())}")
                return 2
            klass = character.load(args.id).klass  # (one whose table doesn't parse isn't chosen: why is said)
            path = character.choose(args.id)
            print(f"{args.id} plays from now on when nothing names another ({path} [hunt] character; --character and "
                  f"{character.ENV} still come first)")
            if klass != "thief":
                print(f"  the agent and the perception service play her once they start again (the agent and "
                      f"perceive processes running now keep the character they started as: `python -m "
                      f"gamelab run` again, once the agent's stopped, starts its children as her), and `tour`, `hunt` "
                      f"and `nav` play her (refusing a service perceiving another); "
                      f"until her bottom bar is read (the design's S0g) any other command in the game plays her only "
                      f"when named (`python -m gamelab --character {args.id} ...`), and `lock` and `combo` "
                      f"are the thief's")
            return 0
        if args.action == "check":
            print("her bottom bar (job above name) isn't read yet (perception.whoami, to come): nothing was looked at; "
                  f"this process plays {character.active_id()}")
            return 2
        which = character.active_id()
        print(f"plays: {which} (by {character.how_chosen()})")
        if which != character.DEFAULT and not character.named():
            print(f"  (in the game: the agent, the perception service, `tour`, `hunt` and `nav` play her; any "
                  f"other command only with --character {which}, until her bottom bar is read)")
        for cid in character.known():
            try:
                lines = character.describe(character.load(cid))
            except ConfigError as e:  # (her table: the others play on)
                lines = [f"{cid}: {e}"]
            for i, line in enumerate(lines):
                print(("* " if cid == which and i == 0 else "  ") + line)
    except (ConfigError, SettingsError) as e:  # (a settings file `use` can't write: nothing written, why said)
        print(f"error: {e}")
        return 2
    print("what the game shows: not read (`character check` is to come)")
    return 0


def _play_as(which: str) -> str | None:
    """--character: `which` plays in this process and its children (gamelab.character.ENV), set before any command
    loads motion.physics (her walk and jumps are worked out once, at its import). What's wrong with it, or None."""
    from maplehelper.config import ConfigError

    from . import character
    try:
        known = character.known()
    except ConfigError as e:
        return f"error: {e}"
    if which not in known:
        return f"error: no character {which!r} (--character): known {', '.join(known)}"
    if (character.resolved() is not None or "gamelab.motion.physics" in sys.modules) and character.active().id != which:
        return f"error: her physics was loaded as {character.active().id} already: --character {which} comes too late"
    os.environ[character.ENV] = which
    return None


def _in_game(args) -> bool:
    return args.cmd in IN_GAME and not _saved_frames(args)


def _saved_frames(args) -> bool:
    return args.cmd == "perceive" and bool(getattr(args, "frames", None))


def _unnamed(args) -> str | None:
    """A command in the game (IN_GAME) with another character than the thief chosen only by `character use`'s setting
    or [characters] default, none named: the thief plays it (ENV set, for its children too) unless it attacks
    (_refused_as says why not). What it says of that, or None."""
    from maplehelper.config import ConfigError

    from . import character
    if not _in_game(args) or character.named() or args.cmd in ATTACKING or args.cmd in FOLLOW_CHOICE:
        return None
    try:
        which, how = character.active_id(), character.how_chosen()
    except ConfigError:
        return None  # (said where it's loaded)
    if which == character.DEFAULT:
        return None
    os.environ[character.ENV] = character.DEFAULT
    return (f"{args.cmd} plays the thief: {how} names {which}, but until her bottom bar is read (the design's S0g) a "
            f"command in the game plays her only when named (--character {which})")


def _refused_as(args) -> str | None:
    """A command that attacks in the game, played by a character whose attacks aren't built for it (a magician's
    `lock` and `combo`: HERS_NOT_YET): why it doesn't run, saying what chose her. None for the thief, for
    the commands that hunt (HUNTS_AS_ANY), and for everything else (the perception service is whoever plays)."""
    if args.cmd not in ATTACKING:
        return None
    from maplehelper.config import ConfigError

    from . import character
    try:
        c, how = character.active(), character.how_chosen()
    except ConfigError as e:
        return f"error: {e}"
    if c.klass == "thief" or args.cmd in HUNTS_AS_ANY:
        return None
    return (f"{args.cmd} plays {c.id} ({c.klass}) by {how}, and {HERS_NOT_YET.get(args.cmd, 'is the thief only')}: "
            f"only the thief runs it so far; `python -m gamelab character` says who plays")


def cmd_spot(args) -> int:
    """Check one image, or the game right now, for the Lie Detector (read-only, no keys)."""
    from .perception.lie_detector import LieDetectorSpotter
    if args.image:
        frame = np.asarray(Image.open(args.image).convert("RGB"))
    else:
        import mss
        hwnd = window.find_game(_game_title())
        with mss.MSS() as sct:
            frame = np.asarray(sct.grab(window.client_rect(hwnd)))[:, :, 2::-1]
    spotter = LieDetectorSpotter()
    scores = spotter.scores(frame)
    seen = max(scores.values()) >= 1
    print(f"{'LIE DETECTOR ON SCREEN' if seen else 'not on screen'} (match / threshold, 1 = seen: "
          + ", ".join(f"{name} {v:.2f}" for name, v in scores.items()) + ")")
    return 0


def cmd_lie_target(args) -> int:
    """The Lie Detector target tracker (perception.lie_target) on recorded alarm clips, scored against the reference
    tracks the user approved (tests/fixtures/lie_detector/references, not their crosshair: 2026-11-02). Sends no keys."""
    import json as _json
    from .perception import lie_target
    refs = sorted((REPO / "tests" / "fixtures" / "lie_detector" / "references").glob("*.json"))
    if args.clips:
        refs = [r for r in refs if any(r.stem.startswith(c) or c.startswith(r.stem) for c in args.clips)]
    total = []
    for path in refs:
        ref = _json.loads(path.read_text(encoding="utf-8"))
        clip = paths.ALARM_CLIPS / ref["clip"]
        if not (clip / "index.jsonl").is_file():
            print(f"{path.stem}: its clip isn't here ({clip})")
            continue
        answers = lie_target.track_clip(clip, ref["first"], ref["end"] - 1, fps=ref["fps"], seed=args.seed)
        r = lie_target.against_reference(answers, ref)
        total.append(r)
        print(f"{path.stem} ({ref['fps']} fps): {r['mean']:.1f} px off the reference on average, within 10 px "
              f"{r['within10']:.0%}, within 20 px {r['within20']:.0%}, worst {r['worst']:.0f} px ({r['frames']} frames)",
              flush=True)
    if len(total) > 1:
        n = sum(r["frames"] for r in total)
        print(f"all: {sum(r['mean'] * r['frames'] for r in total) / n:.1f} px off on average, within 10 px "
              f"{sum(r['within10'] * r['frames'] for r in total) / n:.1%}, within 20 px "
              f"{sum(r['within20'] * r['frames'] for r in total) / n:.1%} ({n} frames)")
    return 0


# --- calibrating, exploring, recording -------------------------------------------------------------------

def cmd_calibrate(args) -> int:
    window.bring_to_front(_game_title())
    tag = tuple(int(v) for v in args.tag.split(",")) if args.tag else None
    cal = calibration.calibrate(tag, fresh=args.fresh)
    print(f"recording crop {cal.crop} (client px), name tag template {cal.template.shape[1]}x{cal.template.shape[0]}")
    print(f"check {calibration.pictures(cal.geo)[1]}: her name tag should be near the middle, a bit below centre")
    return 0


def _shot(name: str) -> Path:
    """Where a command saves a picture: gamelab/lab/shots (the lab's own screenshots are test data: `snap` and
    `hunt look` once wrote over two of them)."""
    shots = LAB / SHOTS.name  # LAB as it is when called (tests point it elsewhere)
    shots.mkdir(parents=True, exist_ok=True)
    return shots / name


def cmd_window(args) -> int:
    """Resize the game's client area to the game's native 1366x768 (window.CLIENT_SIZES, through the player: a normal
    program can't), then save a full-size screenshot of it. Sends no keys. With --recover, set a client of another size
    than 1366x768 (or the game drawing off it) back with Alt+Enter twice instead (_window_recover)."""
    if args.recover:
        return _window_recover(args.force)
    if args.size is None:
        print("give the size (1366x768, the game's native resolution), or --recover")
        return 1
    width, height = (int(v) for v in args.size.lower().split("x"))
    result = client.submit(fps=10, duration_ms=200, scale=1, lead_ms=0, name="window", window_client=(width, height))
    path = _shot(f"window_{width}x{height}.png")
    Image.fromarray(result["frames"][-1]).save(path)
    print(f"client area now {result['client']['width']}x{result['client']['height']}: {path}")
    return 0


def _window_recover(force: bool) -> int:
    """`window --recover`: one try at setting the client back to 1366x768 with Alt+Enter twice, full screen and back
    (control.window_size.refit, as a hunt does when its looks have nothing to act on for it; not counted in its tries
    an hour), saying the client's size and place before and after, and how long the window took to settle after each
    Alt+Enter. A client that's 1366x768 already, windowed and drawn where it is (by the perception service's newest
    state), is left as it is, unless `force` (to try it). At the wrong resolution (control.window_size.wrong_resolution:
    windowed at 1920x1080, set in the game's options, which Alt+Enter twice comes back to) none either, its words said
    (window.wrong_resolution: the owner's answer of 2026-12-01), exit 1, as a command's start has it (`_fit_start`),
    unless `force` (a window resized to that size by something else is set right by it; the audit of run K found two
    Alt+Enters sent there and nothing said of the game's options); a try whose way back leaves the client windowed at
    another size says those words of it (the game's own resolution). The Lie Detector is looked for before each
    Alt+Enter on the
    service's picture, as a viewer of it (started if none runs). Refused while the agent runs (owner question 55): it
    sets her client right itself, full screen or windowed at another size, its hunts' Alt+Enter tries counted
    (control.window_size.FIXER); at the wrong resolution (windowed at 1920x1080, or at a size Alt+Enter twice comes back
    to) it sets nothing right (agent.care.WindowFeature: set in the game's options), which its words say (the review of
    f4c8b0b8 found them promising the agent's own fix there)."""
    from .control import window_size
    from .localization import service
    from .screen import GAME_VIEW
    if winsec.agent_running() and not winsec.agent_child(paths.SESSION):
        pid = _agent_pid()
        print(f"refused: the agent runs{f' (pid {pid})' if pid else ''} and sets her client right itself (its "
              "Alt+Enter tries counted; at the wrong resolution, windowed at 1920x1080 or at another size Alt+Enter "
              "twice comes back to, set it to 1366x768 in the game's options): `ctl stop --quit` first to try it by "
              "hand")
        return 1
    title = _game_title()
    hwnd = window.find_game(title)
    area = window.client_rect(hwnd)
    full = window.full_screen(hwnd, area)
    print(f"the game's client: {area['width']}x{area['height']} at ({area['left']}, {area['top']}) (desktop px)"
          f"{', full screen' if full else ''}; DPI awareness {window.dpi_awareness()}", flush=True)
    if (wrong := window_size.wrong_resolution(window_size.size_of(area), full)) is not None and not force:
        print(f"no Alt+Enter: {wrong} (Alt+Enter twice comes back to it; --force tries it all the same, for a window "
              "resized to it by something else)")
        return 1
    perception = service.ServiceClient("window", title=title, log=_log)
    _PERCEPTION.append(perception)
    perception.ready(PERCEPTION_WAIT_S)
    problem = perception.problem()
    drawn = problem is not None and problem.kind == "drawn"
    if drawn:
        print(f"the perception service says: {problem.why}")
    if window_size.size_of(area) == GAME_VIEW and not full and not drawn and not force:
        print("it's 1366x768 already, drawn where it is: nothing to do (--force switches full screen and back all the "
              "same, to try it)")
        return 0
    out = window_size.refit(title, GAME_VIEW, log=print, spot=_lie_detector_look(perception))
    if out.held:  # (not tried, and not said: minimized, the alarm, or something going on)
        print(f"no Alt+Enter: {out.why}")
    elif out.after is not None:
        area = window.client_rect(window.find_game(title))
        print(f"the game's client now: {area['width']}x{area['height']} at ({area['left']}, {area['top']})"
              f"{', full screen' if out.full else ''}")
        if out.back and not out.full and not out.ok:  # (its way back windowed at another size: the game's own)
            print(window.wrong_resolution(out.after))
    return 0 if out.ok else 1


def cmd_snap(args) -> int:
    window.bring_to_front(_game_title())
    frame = recordings.screenshot("snap", scale=args.scale)
    path = _shot("snap.png")
    Image.fromarray(frame).save(path)
    print(path)
    return 0


def parse_steps(steps: list[str], tap_ms: int = TAP_MS) -> tuple[list, int]:
    """Explore-step mini language -> (plan events, end ms).

    KEY       tap the key          KEY*MS   hold it MS ms        KEY+ / KEY-   press / release
    MS        wait MS ms           @X,Y     move the mouse to client pixel X,Y
    click@X,Y / rclick@X,Y         move the mouse there and click (left / right button)
    Steps run one after another; KEY+ / KEY- let a key stay held across later steps (e.g. right+ alt right-).
    """
    events, t = [], 0
    for step in steps:
        if step.isdigit():
            t += int(step)
        elif step.startswith(("click@", "rclick@")):
            button, _, at = step.partition("@")
            x, y = (int(v) for v in at.split(","))
            name = "lbutton" if button == "click" else "rbutton"
            events += [[t, "mouse", x, y], [t, name, "down"], [t + tap_ms, name, "up"]]
            t += tap_ms
        elif step.startswith("@"):
            x, y = (int(v) for v in step[1:].split(","))
            events.append([t, "mouse", x, y])
        elif step.endswith(("+", "-")) and len(step) > 1:
            events.append([t, step[:-1], "down" if step.endswith("+") else "up"])
        else:
            name, _, hold = step.partition("*")
            ms = int(hold) if hold else tap_ms
            events += [[t, name, "down"], [t + ms, name, "up"]]
            t += ms
    return events, t


def _tap(key: str, at_ms: int) -> list[list]:
    """Plan events that tap `key` at `at_ms`."""
    return [[at_ms, key, "down"], [at_ms + TAP_MS, key, "up"]]


def _recording_setup() -> tuple[calibration.Calibration, list[int]]:
    """The calibration for the game window at the size it is now, and the crop to record her in: around her name
    tag as the game shows it now, or the stored one if the tag isn't found (calibration.crop_on_her, on a short
    capture through the player, no keys, which also says the window's size); what it found is said."""
    full = client.submit(fps=10, duration_ms=100, scale=1, lead_ms=0, name="find_her")
    w, h = full["client"]["width"], full["client"]["height"]
    cal = _calibration(geometry(w, h))
    crop, note = calibration.crop_on_her(cal, full["frames"][-1], w, h)
    if note:
        print(note)
    return cal, crop


def _calibration(geo) -> calibration.Calibration:
    """The saved calibration for a game window of geometry `geo` (calibration.load)."""
    return calibration.load() if geo == STRETCHED else calibration.load(geo)


def cmd_act(args) -> int:
    """Run a few explore steps, then save a screenshot (and optionally a recording around her: where her name tag
    is when it starts, not where calibrate found her)."""
    window.bring_to_front(_game_title())
    events, end = parse_steps(args.steps)
    duration = end + args.settle
    if args.record:
        cal, crop = _recording_setup()
        rec = recordings.record(events, name=args.name, duration_ms=duration, crop=crop, scale=cal.scale, fps=30)
        path = _shot(f"{args.name}_sheet.png")
        recordings.contact_sheet(rec.frames, rec.times, path, cols=8, every=args.every)
        print(path)
        frame = recordings.screenshot("act", scale=args.scale, duration_ms=100)  # the steps already ran
    else:  # a few full-size frames while the steps run (~9 over the run, 2-10 fps); only the last is kept
        fps = max(2, min(10, int(9000 / (duration + 100))))
        frame = client.submit(events, fps=fps, duration_ms=max(duration, 200), scale=args.scale, lead_ms=0,
                              name="act")["frames"][-1]
    path = _shot(f"{args.name}.png")
    Image.fromarray(frame).save(path)
    print(path)
    return 0


def cmd_do(args) -> int:
    """Run one maplehelper.actions move in the game, recording it, then screenshot."""
    from maplehelper.actions import ACTIONS

    from .control.player import MAX_PLAN_MS
    fn, converters = ACTIONS[args.action]
    if len(args.args) > len(converters):
        print(f"{args.action} takes at most {len(converters)} argument(s)")
        return 1
    values = [conv(v) for conv, v in zip(converters, args.args)]
    cfg, keys, timing = her_setup()
    events, end = action_events(fn, values, args.facing, keys, timing)
    if events and events[-1][0] > MAX_PLAN_MS:
        print(f"{args.action} would take {events[-1][0] / 1000:.0f} s; "
              f"gamelab plans are capped at {MAX_PLAN_MS // 1000} s")
        return 1
    window.bring_to_front(cfg.game_window_title)
    cal, crop = _recording_setup()
    rec = recordings.record(events, name=args.name, duration_ms=end + 400, crop=crop, scale=cal.scale, fps=30)
    recordings.contact_sheet(rec.frames, rec.times, _shot(f"{args.name}_sheet.png"), cols=8, every=args.every)
    path = _shot(f"{args.name}.png")
    Image.fromarray(recordings.screenshot("do", scale=2, duration_ms=100)).save(path)
    print(f"{args.action}{tuple(values)}: {len(events)} key events, {end} ms; "
          f"saved {path} and recording '{args.name}'")
    return 0


# --- hunting, the map, navigation, tours -----------------------------------------------------------------

def _box(thing) -> list:
    """[left, top, right, bottom] of something seen on screen, from its centre (x, y) and size (w, h)."""
    return [thing.x - thing.w // 2, thing.y - thing.h // 2, thing.x + thing.w // 2, thing.y + thing.h // 2]


def _annotate(scene, path) -> None:
    """Save a look's frame with what it found drawn on: her name tag and floor, the monsters (red on her
    platform, orange elsewhere), the drops, and her HP and MP."""
    from PIL import ImageDraw
    img = Image.fromarray(scene.frame)
    d = ImageDraw.Draw(img)
    if scene.tag:
        x, y = scene.tag
        colour = "cyan" if scene.tag_seen else "magenta"  # magenta: placed from the minimap dot
        d.rectangle([x - 20, y - 40, x + 20, y + 6], outline=colour, width=2)
        d.line([0, scene.floor_y, img.width, scene.floor_y], fill=colour)
    for monster in scene.monsters:
        mine = scene.platform is not None and monster.platform == scene.platform.id
        colour = "red" if mine else "orange"
        mob = monster.mob
        box = _box(mob)
        d.rectangle(box, outline=colour, width=2)
        d.text((box[0], box[1] - 11), f"{mob.kind} p{monster.platform}", fill=colour)
        x, y = mob.foot_x, mob.feet_y  # where it stands, and an arrow the way it faces
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colour)
        if mob.facing:
            d.line([x, y - 4, x + 10 * mob.facing, y - 4], fill=colour, width=2)
            d.polygon([(x + 14 * mob.facing, y - 4), (x + 9 * mob.facing, y - 8), (x + 9 * mob.facing, y)], fill=colour)
    for loot in scene.loot:
        box = _box(loot.item)
        d.rectangle(box, outline="yellow", width=2)
        d.text((box[0], box[3] + 2), f"{loot.item.kind} p{loot.platform}", fill="yellow")
    d.text((8, img.height - 70), f"HP {scene.hp:.0%}  MP {scene.mp:.0%}", fill="white")
    img.save(path)


def _eyes(model, title: str, perception=None, restore: bool = True, wait: bool = True, stopped=None):
    """A command's eyes on the game, with monster templates for that map (screenshots + the game's sprites), for its
    window at the size it is now (its calibration at that size), and the map's minimap picture (_minimap_picture): what
    it reads off the frames the perception service hands it (`perception`, its client: the whole frames too,
    Eyes.full_frames). They take no shots of their own (perception.eyes.NoScreen). `restore`: a minimized game is
    brought back (the commands that act; not once `stopped`, a hunt session's start's, says its stop has nothing more
    sent: _game_geometry); else it's waited for, or with `wait` False (the agent's idle hunter) not:
    agent.supervisor.GameAway (_game_geometry). Says where the window is, at what DPI awareness, and what minimap
    picture was loaded: what a run that went wrong is told by (2026-10-24 16:46:50). None made for a client at another
    size than the game's native 1366x768 (window.CLIENT_SIZES: the owner's answer of 2026-12-01, 1920x1080 never
    live, its calibration the saved screenshots' alone): RuntimeError, at the wrong resolution in its words
    (control.window_size.wrong_resolution: windowed at 1920x1080, or at a size Alt+Enter twice came back to; the agent's
    idle build fails so, and it waits on that, agent.care.WindowFeature saying it), full screen or windowed at another
    size in its own (Alt+Enter twice sets those right: the agent's window fix, a command's start's `_fit_start`)."""
    from .control.window_size import wrong_resolution
    from .perception.eyes import Eyes
    from .perception.sprites import detector_for
    geo = _game_geometry(title, restore=restore, wait=wait, stopped=stopped)
    hwnd = window.find_game(title)
    area = window.client_rect(hwnd)
    print(f"the game's client: {area['width']}x{area['height']} at ({area['left']}, {area['top']}) (desktop px); "
          f"DPI awareness {window.dpi_awareness()}", flush=True)
    if geo.client not in window.CLIENT_SIZES:  # (live, the game's native 1366x768 alone)
        full = window.full_screen(hwnd, area)
        if (wrong := wrong_resolution(geo.client, full)) is not None:
            raise RuntimeError(wrong)
        shown = f"{geo.client[0]}x{geo.client[1]}"
        raise RuntimeError(f"the game is full screen ({shown}): her eyes read it windowed at its native 1366x768 alone"
                           if full else
                           f"the game's client is {shown}: her eyes read it windowed at its native 1366x768 alone")
    eyes = Eyes(title, _calibration(geo).template, detector_for(model, geo), geo=geo,
                minimap_picture=_minimap_picture(model))
    if perception is not None:
        eyes.full_frames = perception.full_frame
    return eyes


def _minimap_picture(model):
    """The map's minimap picture (mapdata.load_minimap_picture), tried MINIMAP_TRIES times, MINIMAP_RETRY_S apart; None
    for a map without one. Raises RuntimeError, saying why, if the map has one and it won't load: without it her dot
    is read with the first map's origin, which on Tree Dungeon put her 640 units off the map for a whole hunt (a
    process in which it was None, 2026-10-24 16:46:50; why isn't known: mapdata.minimap_picture said nothing)."""
    from .localization import mapdata
    why = None
    for attempt in range(MINIMAP_TRIES):
        try:
            picture = mapdata.load_minimap_picture(model.id)
        except (KeyError, OSError, ValueError) as e:
            why = e
            if attempt + 1 < MINIMAP_TRIES:
                time.sleep(MINIMAP_RETRY_S)
            continue
        print(f"the minimap picture of map {model.id}: {picture.shape[1]}x{picture.shape[0]} game px", flush=True)
        return picture
    if (getattr(model, "minimap", None) or {}).get("width"):
        raise RuntimeError(f"map {model.id}'s minimap picture didn't load ({why!r}): without it her minimap dot is read "
                           f"with the first map's origin (on Tree Dungeon 640 units off the map)")
    print(f"map {model.id} has no minimap picture: her dot is read with the first map's origin", flush=True)
    return None


_PERCEPTION: list = []  # this command's clients of the perception service, closed when it ends (but those closed
                        # before, let go of as each new one is made: _perception)
PERCEPTION_WAIT_S = 20.0  # s a command waits at its start for the perception service (started by it if none runs: its
                          # first state comes about 2 s after it starts) before it goes on without (its looks stand
                          # still until it comes)


_ENSURE = object()  # _perception's `ensure` by default: localization.service.ensure (imported as it's called)


def _perception(model, title: str, name: str, acts: bool, throws: bool = False, *, ensure=_ENSURE, server_pid=None):
    """This command's client of the perception service (localization.service: the game looked at all the time, by one
    process; started detached if none runs), named `name`, deciding on map `model`: `acts` (it sends keys: the game is
    brought forward for it, and its map is the one looked at), `throws` (it tells her throws: hunting). Closed when the
    command ends, or now if it raises (another command holds the service on another map, it perceives someone else);
    those closed before it (the agent's, whose hunters' clients are closed as each is let go of) let go of from
    _PERCEPTION as it's made, so a command that lives long (`run`) doesn't keep each client it ever made. `ensure` and
    `server_pid` as the client has them (service.ServiceClient): by default service.ensure starts one if none runs, and
    any server is taken; the agent's hunters start none (None) and take only its own perceive's pipe (its pid). Its
    bring-forward asks the agent's hard stop's gate in one step with the focus change (`while_open`: control.client.
    while_open, the process's gate: a dev command's never shuts): none begins once the gate is shut, one already under
    way is waited for by the hard stop (client.ACT_WAIT_S at most), and one still under way past that (a window not
    answering) may yet bring the game forward, which the agent's log says."""
    from .localization import service
    perception = service.ServiceClient(name, acts=acts, throws=throws, map_id=model.id, title=title, log=_log,
                                       ensure=service.ensure if ensure is _ENSURE else ensure, server_pid=server_pid,
                                       while_open=client.while_open)
    _PERCEPTION[:] = [kept for kept in _PERCEPTION if not getattr(kept, "closed", False)]
    _PERCEPTION.append(perception)
    started = time.monotonic()
    try:
        if perception.ready(PERCEPTION_WAIT_S):  # (raises RuntimeError if another command holds it on another map)
            w = perception.welcome
            _log(f"perception: the service (pid {w['pid']}, run {w['epoch']}, map {w['map']}) in "
                 f"{time.monotonic() - started:.1f} s")
            _perceives_her(w, throws)
            if w["map"] != model.id:  # (a viewer, while a command that acts holds it on its own map)
                _log(f"perception: it looks at map {w['map']} for another command, not {model.id}: what it places is "
                     f"on {w['map']}")
        else:
            _log(f"perception: {perception.why}; " + ("it's started if none runs, and " if ensure is not None else "")
                 + "this command stands still until it comes")
    except BaseException:  # (nothing else holds it: the agent's, open, would take every state for its whole life)
        perception.close()
        raise
    return perception


def _perceives_her(welcome: dict, hunts: bool) -> None:
    """Whether the perception service perceives the character this command plays (its welcome's "character": her name
    tag, pictures and Shape; a service of the code before is the thief's); if not, a command that hunts (`hunts`) stops
    (RuntimeError, saying how to switch it), any other says so and goes on (the agent's idle hunter: her pet's food goes
    as ever)."""
    from . import character
    from .localization import service
    theirs, mine = welcome.get("character") or character.DEFAULT, character.active().id
    if theirs == mine:
        return
    why = (f"the perception service perceives {theirs}, not {mine} who this command plays: `python -m gamelab "
           f"character use {mine}`, then start the agent again (`python -m gamelab run`: its perceive plays her), or "
           f"stop the service (its pid in {service.info_path(False)}) and start it as `python -m gamelab perceive "
           f"--character {mine} --map <map>`")
    if hunts:
        raise RuntimeError(why)
    _log(f"perception: {why}")


class _MainParts:
    """The parts a hunter is built with here (gamelab.agent.build.Parts), each this module's helper looked up when it's
    called: her_setup, _log, _perception, _size_fix, _fit_start and _eyes (and _calibrated, the agent's care
    features'). So a test's monkeypatch of one of them on
    this module (cli._eyes, cli._fit_start, cli._calibrated through _fit_start) reaches the hunter built, and
    _PERCEPTION is still the list _perception keeps this command's clients in. The agent gets them from the top
    (`python -m gamelab run`): gamelab.agent never imports this module. `fixer`: where its hunters' SizeFix counts
    the hour's tries (a control.window_size.WindowFixer: the agent sets its FIXER); None, the dev commands': SizeFix's
    own, the process's FIXER, in memory as the agent's. `waits`: eyes that don't bring a minimized game back wait for
    it (`hunt look`); the agent's (agent.host sets it False) don't: its idle build fails at once, a wait on the game
    for its loop (agent.supervisor.GameAway: _game_geometry). `stopped` (`fit_start`'s, `eyes`'): a hunt session's
    start's (agent.build.hunter_for), its stop's why nothing more is sent (a held or a hard stop); none given, a dev
    command's call as it was."""
    fixer = None
    waits = True

    def setup(self) -> tuple:
        return her_setup(remembered=False)

    def log(self, text: str) -> None:
        _log(text)

    def perception(self, model, title: str, name: str, acts: bool, throws: bool = False, **kw):
        return _perception(model, title, name, acts=acts, throws=throws, **kw)  # (kw: `ensure`, `server_pid`)

    def size_fix(self, title: str, perception):
        return _size_fix(title, perception, fixer=self.fixer)

    def fit_start(self, title: str, fix, stopped=None) -> None:
        if stopped is None:  # (the dev commands' call, as it was)
            return _fit_start(title, fix)
        _fit_start(title, fix, stopped=stopped)

    def eyes(self, model, title: str, perception, restore: bool, stopped=None):
        if self.waits and stopped is None:  # (the dev commands' call, as it was)
            return _eyes(model, title, perception, restore=restore)
        return _eyes(model, title, perception, restore=restore, wait=self.waits, stopped=stopped)

    def calibrated(self, size: tuple[int, int]) -> bool:
        """(the agent's care features: agent.care.install's `calibrated`) _calibrated, looked up as it's called."""
        return _calibrated(size)


def _hunter(args, viewer: bool = False, throws: bool = True, perception: dict | None = None, **kw):
    """The hunter on map `args.map`, as a dev command builds it: gamelab.agent.build.hunter_for, for what it reads off
    the command's args (BuildArgs: the map, the command and its mode, --low-hp and whether it takes one, --loop), with
    this module's helpers (_MainParts). `viewer`, `throws` and `kw` as hunter_for has them (its `fit` and `restore`
    are the agent's idle hunter's alone since `nav --park` went: agent.host); `perception`: its perception client's
    further options (_perception's `ensure` and `server_pid`: hunter_for's perception_kw), None: a dev command's."""
    from .agent import build
    return build.hunter_for(build.BuildArgs.of(args), _MainParts(), viewer=viewer, throws=throws,
                            perception_kw=perception, **kw)


START_POLL_S = 1.0  # s between looks at the window (no capture) while a command that acts waits at its start for it
# Guess: ... and that long at most, then it ends (the fix's two tries, AGAIN_S apart, end within a minute and a half
# with a game that never takes the way back; then a minute and a half for the user): it waited for ever, and the
# babysitter kept the pet stopped meanwhile (a command that hunts running), unfed.
START_WAIT_S = 180.0


def _calibrated(size: tuple[int, int]) -> bool:
    """Whether the eyes have a calibration for a client of this size: the game's native 1366x768 alone
    (window.CLIENT_SIZES), calibrated."""
    return size in window.CLIENT_SIZES and calibration.files(geometry(*size))[0].exists()


def _lie_detector_look(perception):
    """control.window_size.refit's look for the Lie Detector before each Alt+Enter: on the perception service's picture
    of the client at whatever size (ServiceClient.full_frame with any_size; it raises if there's none: then no
    Alt+Enter), a window_size.Sighting if it's there (the alarm is raised with it), else None."""
    from .control.window_size import lie_detector_sighting
    return lambda: lie_detector_sighting(perception.full_frame(time.monotonic(), any_size=True))


def _in_play_look(perception):
    """control.window_size.SizeFix's look for the game in play before a try: how well the HUD's buttons match on the
    perception service's picture of the client (framecheck.hud_seen; it raises if there's none)."""
    from .perception.framecheck import hud_seen
    return lambda: hud_seen(perception.full_frame(time.monotonic(), any_size=True))[0]


def _size_fix(title: str, perception, fixer=None):
    """What sets a client of the wrong size (or the game drawing off it) right with Alt+Enter twice, for a command that
    hunts (control.window_size.SizeFix), its looks for the Lie Detector and for the game in play (not at its login
    screen) on the perception service's picture, its hour's tries counted in `fixer` (the agent's FIXER; None: SizeFix's
    own, the process's FIXER)."""
    from .control.window_size import SizeFix
    return SizeFix(title, log=_log, spot=_lie_detector_look(perception), in_play=_in_play_look(perception),
                   fixer=fixer)


def _fit_start(title: str, fix, stopped=None) -> None:
    """A command that acts, at its start: a client of a size the eyes have no calibration for (full screen at
    3840x2160, say) is set right with Alt+Enter twice at once (`fix`, without its STEADY_S wait), and waited for while
    it isn't (said once; the fix's second try AGAIN_S later, then it's the user's), START_WAIT_S at most: then it ends
    (RuntimeError), as it ended at once with "not calibrated at 3840x2160 yet" before. At the wrong resolution, set in
    the game's options (the owner's answer of 2026-12-01: control.window_size.wrong_resolution, the client windowed at
    1920x1080, or at a size a try's way back left it windowed at, `_resolution_wrong`): no Alt+Enter, nothing of its
    own sets it right, so it ends at once in its words (RuntimeError; a hunt the agent starts there doesn't start, its
    reply saying so; the review of f4c8b0b8 found 1920x1080, calibrated till then, taken for a size Alt+Enter mends,
    its tries made and its end 180 s on in words that weren't its), and so does a try that leaves it so, with no try
    more. Windowed at another size (its window resized by something else: Chrome Remote Desktop's desktop, say), it's
    tried as full screen is (the owner's rule of 2026-11-19; the review of 87ef7301 found every windowed size taken for
    the wrong resolution, which Alt+Enter twice had set right). The Lie Detector alarm stops
    it, as at any such command's start, and so does the agent's hard stop (client.HardStopped: a hunt's start), and a
    hunt session's stop that has nothing more sent (`stopped`, its start's: a held stop too, agent.build.refuse,
    StopAsked; the fix's tries ask it themselves, control.window_size.SizeFix's `stopped`). The Lie Detector's alarm
    that stops it says what it had found (its `sizing`: the client's size as its last look read it, one the eyes
    aren't calibrated for; None at its first look, before any read, or after the fix set it right: agent.build's
    SIZING, a hunt session's start, where no retreat can be driven at that size)."""
    from .perception.framecheck import size_problem
    from .screen import NATIVE
    said, start = None, time.monotonic()
    held = {} if stopped is None else {"stopped": stopped}  # (none: the dev commands' look, as it was)
    if stopped is not None:
        from .agent.build import refuse
    wrong = None  # (the client's size as the last look read it, one the eyes aren't calibrated for; None: none read)
    while True:
        try:
            client.check_alarm()
        except client.LieDetectorAlarm as e:
            e.sizing = wrong
            raise
        client.refuse_stopped()
        if stopped is not None:
            refuse(stopped)
        # (a minimized game brought back first, as its first look did)
        geo = _game_geometry(title, restore=True, **held)
        if _calibrated(geo.client):
            if said is not None:
                _log(f"the game's client is {geo.client[0]}x{geo.client[1]}: going on")
            return
        if (words := _resolution_wrong(title, fix)) is not None:
            raise RuntimeError(words)  # (the wrong resolution: no Alt+Enter mends it)
        wrong = geo.client
        if fix(size_problem(geo.client, NATIVE), wait=False):
            wrong = None  # (set right: its next look reads it)
            continue
        if (words := _resolution_wrong(title, fix)) is not None:  # (its try came back to the game's own resolution:
            raise RuntimeError(words)                              # no try more, no wait for one)
        if time.monotonic() - start >= START_WAIT_S:
            raise RuntimeError(f"the game's client is still {geo.client[0]}x{geo.client[1]} after "
                               f"{START_WAIT_S:g} s, a size the eyes aren't calibrated for: start it again once it's "
                               f"1366x768")
        if said != geo.client:
            said = geo.client
            _log(f"the game's client is {geo.client[0]}x{geo.client[1]}, a size the eyes aren't calibrated for: "
                 f"waiting {START_WAIT_S:g} s at most for it to be set back (nothing else is sent; Ctrl+C stops)")
        time.sleep(START_POLL_S)


def _resolution_wrong(title: str, fix) -> str | None:
    """(`_fit_start`) The wrong resolution's words while the game's client is windowed at it, read off the window alone
    (control.window_size.wrong_resolution: at 1920x1080, or at a size a try's way back left it windowed at, kept in
    `fix`'s fixer, else the process's FIXER); None: not so (a minimized game's client, its own no more, is neither)."""
    from .control.window_size import size_of, wrong_resolution
    hwnd = window.find_game(title)
    area = window.client_rect(hwnd)
    return wrong_resolution(size_of(area), window.full_screen(hwnd, area), getattr(fix, "fixer", None))


def cmd_keys(args) -> int:
    """The game's KEY BINDINGS window read (perception.keybindings: which key the game has Attack, her regular attack,
    on, the preset in use, what each key does): off saved frames (--frame, nothing sent), or live (--read, the player
    running): the mouse moved off where the window opens, the backslash, a frame read, Esc only with the window seen
    open (with nothing open Esc opens the game's MENU), and a frame that says it closed, as the hunt's check does after a
    doubt (behavior.keycheck.KeyCheck). With --record the backslash's and Esc's plans record the client (RECORD_FPS
    for OPEN_MS and CLOSE_MS) to time the window's opening and closing, saved with a report under
    lab/shots/keybindings-<time>. Nothing else is sent: no attack, no move, no click; with the Lie Detector alarm up,
    nothing. A window read live has her keys followed to where it shows them (control.keymap.follow, said) and
    remembered for her next runs (lab/keybindings-<her>.json: every command's keys at its start, not config.toml's
    [keys]); --forget drops that; with none of the three, the keys in use are said."""
    from .control import keymap
    from .perception import keybindings as kb
    reader = kb.Reader()
    if args.forget:
        path = keymap.path_of()
        print(f"{path.name} dropped: config.toml's [keys] from the next start" if keymap.forget()
              else f"no key bindings remembered ({path.name}): config.toml's [keys] in use")
        return 0
    if args.frame:
        for path in args.frame:
            frame = np.asarray(Image.open(path).convert("RGB"))
            r = reader.read(frame)
            print(f"{path}: {r.text()}")
            if r.read:
                print(f"  {kb.functions_text(reader.functions(frame, r))}")
        return 0
    if not args.read:
        cfg, _, _ = her_setup(remembered=False)
        start = keymap.at_start(cfg.keys)
        print(f"her keys: {start.source}")
        print("  " + ", ".join(f"{f} {n}" for f, n in keymap.names(start.keys).items() if n))
        print("keys: --read (live: opens the KEY BINDINGS window with the backslash, reads it, closes it, follows and "
              "remembers her keys), --frame PNG (a saved frame, nothing sent), --forget (config.toml's [keys] again)")
        return 0
    if client.alarm_up():
        print("the Lie Detector alarm is up: nothing sent")
        return 3
    _record("keys", args.map)
    hunter = _hunter(args, throws=False)
    if not _to_game():
        return 1
    configured = hunter.actions.keys.attack.name
    if args.record:
        return _keys_recorded(hunter, reader, configured)
    from .behavior.keycheck import KeyCheck
    check = KeyCheck(hunter, reader, log=_log)
    r = check._window()
    if check.window_state == "may be open":
        print("THE KEY BINDINGS WINDOW MAY BE OPEN IN THE GAME: close it with Esc or CANCEL")
    if r is None or not r.read:
        print(f"the key bindings: {'no frame' if r is None else r.text()}")
        return 1
    fn = reader.functions(check._frame_read, r) if check._frame_read is not None else {}
    _say_keys(r, fn, configured)
    _follow_read(hunter, r, fn, check.kept)
    return 0 if check.window_state == "closed" else 1


def _follow_read(hunter, r, fn: dict, frame=None) -> None:
    """keys --read: her keys followed to where the window read `r` shows them (control.keymap.follow), said, and
    remembered for her next runs (and her moves' and pet food's for the player) unless one of them can't be followed."""
    from .control import keymap
    if not r.read or not fn or getattr(hunter, "actions", None) is None:
        return
    f = keymap.follow(hunter.actions.keys, fn, r.illegible)
    if f.stop is not None:
        print(f"  HER KEYS CAN'T BE FOLLOWED: {f.stop}: nothing remembered (put them right in the game's Key Bindings)")
        return
    print("  her keys as the game has them: " + (f.text() if f.moved else "as she has them")
          + "".join(f"; {x}" for x in f.said if not any(x.startswith(k.replace('_', ' ') + ' on ') for k in f.moved)))
    off = f.off.get("attack")
    saved = keymap.remember(f.keys, config_keys=getattr(hunter, "config_keys", None), frame=frame, preset=r.preset,
                            functions=fn, why="keys --read", attack_off=None if off is None else f"ATTACK {off}")
    keymap.publish(f.keys, why="keys --read")
    print(f"  remembered in {saved}: her keys at her next runs' start" if saved is not None
          else "  NOT REMEMBERED: its file couldn't be written")


RECORD_FPS = 15      # keys --record: frames a second recorded after the backslash and after Esc ...
OPEN_MS = 1500       # ... for this long after the backslash ...
CLOSE_MS = 1200      # ... and after Esc
LATE_S = 1.0         # ... and one frame this long after the backslash's recording if it showed the window not open


def _say_keys(r, fn: dict, configured: str) -> None:
    """A KEY BINDINGS reading said: where the game has Attack against her configured key, and the whole map; a window
    not read, only why (nothing said of where Attack is)."""
    from .perception import keybindings as kb
    print(f"the key bindings: {r.text()}")
    if not r.read:
        print("  where Attack is isn't known: the window wasn't read")
        return
    if any(kb.same_key(k, configured) for k in r.attack):
        print(f"  Attack is on {configured.upper()}, as config.toml [keys] attack has it")
    else:
        print(f"  ATTACK IS NOT ON {configured.upper()} (config.toml [keys] attack): the game has it "
              + (", ".join(k.upper() for k in r.attack) if r.attack else "on no key"))
    if fn:
        print(f"  {kb.functions_text(fn)}")


def _frames_of(res: dict) -> list:
    """A submit's recorded frames as a list: `res["frames"]` is a numpy array of them (its truth is ambiguous), or
    absent."""
    frames = res.get("frames")
    return [] if frames is None else list(frames)


def _keys_recorded(hunter, reader, configured: str) -> int:
    """keys --read --record: the window opened and closed with each plan recording the client (RECORD_FPS), every
    frame read, the frames kept and a report (lab/shots/keybindings-<time>/report.json): when it showed open after the
    backslash, when closed after Esc. Esc only with it seen open, once more only if it's still seen open."""
    import json
    from .behavior.keycheck import MOUSE_AT
    out = SHOTS / f"keybindings-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"configured": configured}

    def keep(name, frame):
        Image.fromarray(np.asarray(frame)).save(out / f"{name}.png")

    before = hunter.senses.eyes._capture()
    keep("before", before)
    h, w = before.shape[:2]
    report["client"] = [w, h]
    r = reader.read(before)
    if r.open:
        print("the KEY BINDINGS window is open already: read as it is, nothing sent")
        _say_keys(r, reader.functions(before, r) if r.read else {}, configured)
        report["reading"] = r.record()
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return 0
    if (w, h) != (1366, 768):
        print(f"the client is {w}x{h}, not 1366x768: nothing sent (the window is read at 1366x768)")
        return 2
    mouse = [0, "mouse", *MOUSE_AT]
    res = client.submit([mouse, [150, "\\", "down"], [190, "\\", "up"]], fps=RECORD_FPS, duration_ms=OPEN_MS,
                        scale=1, lead_ms=0, name="keybindings_open")
    frames, times = _frames_of(res), res.get("times")
    reads = [reader.read(np.asarray(f)) for f in frames]
    report["open_frames"] = [[None if times is None else float(times[i]), bool(x.open), round(x.title, 4)]
                             for i, x in enumerate(reads)]
    if not reads or not reads[-1].open:  # (one more frame a second later: its opening isn't measured yet)
        time.sleep(LATE_S)
        late = hunter.senses.eyes._capture()
        keep("late", late)
        r_late = reader.read(late)
        report["late_frame"] = [LATE_S, bool(r_late.open), round(r_late.title, 4)]
        if r_late.open:
            frames, reads = [*frames, late], [*reads, r_late]
    if not reads or not reads[-1].open:
        if frames:
            keep("after_backslash", frames[-1])
        report["result"] = ("the window wasn't seen open (nor in a frame a second later): no Esc sent. If it's open in "
                            "the game, close it with Esc or CANCEL")
        print(report["result"])
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return 1
    first = next(i for i, x in enumerate(reads) if x.open)
    keep("open_first", frames[first])
    keep("open", frames[-1])
    last = reads[-1]
    report["reading"] = last.record()
    fn = reader.functions(np.asarray(frames[-1]), last) if last.read else {}
    _say_keys(last, fn, configured)
    _follow_read(hunter, last, fn, out / "open.png")
    for go in (1, 2):
        res = client.submit([[0, "esc", "down"], [40, "esc", "up"]], fps=RECORD_FPS, duration_ms=CLOSE_MS, scale=1,
                            lead_ms=0, name=f"keybindings_close{go}")
        frames, times = _frames_of(res), res.get("times")
        reads = [reader.read(np.asarray(f)) for f in frames]
        report[f"close{go}_frames"] = [[None if times is None else float(times[i]), bool(x.open)]
                                       for i, x in enumerate(reads)]
        if frames:
            keep(f"closed{go}", frames[-1])
        if not reads:  # (no frame after it: not known, and no Esc sent unseen, the MENU's)
            report["result"] = (f"not known whether it closed (no frames after Esc x{go}): look at the game, close it "
                                "with Esc or CANCEL if it's open")
            break
        if not reads[-1].open:
            report["result"] = f"read and closed (Esc x{go})"
            break
        if len(reads) < 2 or not reads[-2].open:  # (Esc again only with two frames at its end still showing it)
            report["result"] = "not known whether it closed (open in one frame at the end): look at the game"
            break
    else:
        report["result"] = "STILL OPEN after two Esc: close it yourself (Esc or CANCEL)"
    print(report["result"], f"(frames and report: {out})")
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if report["result"].startswith("read") else 1


def _close_perception() -> None:
    """Detach the command from the perception service (which goes on), and say what it had of it."""
    while _PERCEPTION:
        perception = _PERCEPTION.pop()
        down = "" if perception.alive else perception.why  # it went down before the command ended
        perception.close()
        lost = getattr(perception, "lost", 0)  # looks whose frame had left the service's ring (frame_of)
        print(f"perception: {perception.served} states handed out, {perception.refused} times none in time, "
              f"{perception.connects} connections, {perception.gaps} states dropped for reading too slowly"
              + (f", {lost} looks' frames gone from the ring (black)" if lost else "")
              + (f"; {down}" if down and down != "closed" else ""))


def _to_game() -> bool:
    """Bring the game to the front before a hunting command's first look and plan, and see that it came: the
    player refuses every plan while another window is in front, and a look captures whatever is (on 2026-10-21
    at 01:01:30 a tour's first looks saw another window for 2.5 s and its first plan was refused, "game not in
    front"). If Windows won't bring it forward (window.bring_to_front, FRONT_WAIT_S), the command says so and
    doesn't start."""
    title = _game_title()
    if window.bring_to_front(title, wait=FRONT_WAIT_S):
        return True
    print(f"the game didn't come to the front ({window.foreground_title()!r} is in front): click on it, then run "
          "this again")
    return False


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)
    telemetry.emit("log", text=message)


def _record(command: str, map_id: int) -> None:
    """Record this run's telemetry (lab/telemetry), for the mini-map to follow live or replay later, Python's garbage
    collections among it once a minute (gcstats). Its 'session' record says her physics as the run plans her moves
    (`physics`: motion.physics.record, from 2026-11-02)."""
    from . import gcstats
    from .attack.stance import aside_on, hop_on
    from .motion import physics
    path = telemetry.record_to(command)
    telemetry.emit("session", map=map_id, command=command, mode="live", physics=physics.record(), jump_aside=aside_on(), hop_up=hop_on())
    gcstats.report_every(telemetry.emit, when=telemetry.to_file)
    _log(f"telemetry: {path} (watch it with `python -m gamelab minimap`: a window, and a page for a phone)")
    _log(f"jump aside {'on' if aside_on() else 'off'}, hop up {'on' if hop_on() else 'off'}")


def _freeze(what: str, hunter=None) -> None:
    """Everything this command built (the map, the planner's tables, the models, the modules) left alone by the garbage
    collector from here on (gcstats.freeze), as the perception service does (localization.service); the OCR's models
    first, their load on a thread of its own (`_hunter`) waited for 3 s at most."""
    from . import gcstats
    warm = getattr(hunter, "ocr_warm", None)
    if warm is not None:
        warm.join(3.0)
    frozen, took = gcstats.freeze()
    _log(f"{what}: {frozen:,} objects frozen for the garbage collector in {1000 * took:.0f} ms")


def cmd_hunt(args) -> int:
    if args.mode == "shots":
        for path in ((paths.OLD_SHOT_LOG,) if not paths.of().folder else ()) + (paths.of().shot_log,):  # (hers)
            _shot_summary(path)
        return 0
    if args.mode != "look":
        _record(f"hunt-{args.mode}", args.map)  # (before the hunter, whose start may set the client right: _fit_start)
    hunter = _hunter(args, viewer=args.mode == "look", low_hp=args.low_hp, potion_hp=args.potion_hp,
                     attack=_attack(args))  # (`look`: what her looks make of the game; no keys)
    if args.mode == "look":
        return _hunt_looks(hunter, args.every, args.seconds) if args.every else _hunt_look(hunter)
    kinds = set(args.kinds.split(",")) if args.kinds else None
    if not _to_game():
        return 1

    def hunt():  # (her last look; None: nothing to hunt)
        if args.mode == "kill":
            s = hunter.look()
            targets = [t for t in s.monsters if kinds is None or t.kind in kinds]
            if s.where is None or not targets:
                print("no target in sight" if s.where else "can't find her")
                return None
            near = args.near if args.near is not None else 0
            target = min(targets, key=lambda t: abs(t.x - s.where.x - near))
            hunter.report.stop = hunter.kill(target, seconds=args.seconds)
        else:
            ground = {int(v) for v in args.ground.split(",")} if args.ground else None
            hunter.clear(kinds, ground=ground, max_kills=args.kills, seconds=args.seconds)
            hunter.looter.mop_up()  # drops still on her platform: kills the fight couldn't place, or left before
        return hunter.look(loot=True)
    from .agent.ports import LivePorts
    from .agent.supervisor import FnActivity, Supervisor
    # the Lie Detector seen: she retreats to a safe place, then the command stops
    final = Supervisor(LivePorts(_game_title())).run_once(
        FnActivity(f"hunt-{args.mode}", hunter, hunt)).end
    if final is None:
        return 1
    _annotate(final, _shot("hunt_end.png"))
    left = ", ".join(f"{d.item.kind} at {d.x - final.where.x:+.0f}" for d in final.loot) or "none"
    print(f"done: {hunter.report}; now HP {final.hp:.0%}, MP {final.mp:.0%}; drops left on her platform: {left}"
          + (f"; her {' and '.join(sorted(hunter.looter.full))} tab full" if hunter.looter.full else ""))
    return 0


def _hunt_looks(hunter, every: float, seconds: float) -> int:
    """`hunt look --every S`: a look every S seconds for `seconds`, her place in a line each (no keys, and the game never
    brought forward): what looks make of the game window moved, covered, minimized or resized while it runs. One that
    fails its checks says why, and after senses.LOST_S of failing it stands still until one passes (Senses.regain), as a
    hunt does (README: Capture checks)."""
    from .perception.framecheck import LookLost
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            s = hunter.look(mobs=False)
        except LookLost as lost:
            if hunter.senses.regain(lost, end) is None:
                return 1
            continue
        p = s.platform
        _log(f"her: map ({s.where.x:.0f}, {s.where.y:.0f}) on platform {p.id if p else None} ({s.how})"
             if s.where is not None else "her minimap dot isn't seen")
        time.sleep(every)
    return 0


def _hunt_look(hunter) -> int:
    """`hunt look`: what she sees now, printed and drawn on the frame (no keys)."""
    from .attack import reach
    from .localization.scene import find_loot
    from .perception.minimap import sizes
    s = hunter.look()
    if s.where is None:
        print("can't find her minimap dot")
        return 1
    how = "name tag" if s.tag_seen else "minimap dot + camera (name tag hidden)"
    p = s.platform
    print(f"her: map ({s.where.x:.0f}, {s.where.y:.0f}) on platform {p.id if p else None} ({how}); "
          f"HP {s.hp:.0%}, MP {s.mp:.0%}; room: {s.room('left', reach.EDGE_MARGIN):.0f} left, "
          f"{s.room('right', reach.EDGE_MARGIN):.0f} right")
    exp = _exp_reading(hunter, s)
    if exp is not None and exp.exp is not None:
        print(f"  EXP {exp.text.strip()}: {exp.exp:,} into level {'/'.join(map(str, exp.levels))} (every glyph within "
              f"{exp.fit:.1f} levels of the game's, every other reading {exp.lead:.0f} or more off)")
    else:
        print(f"  EXP number not read: {exp.why if exp is not None else 'no box'}")
    shift = sizes(s.geo).other_shift
    for m in s.others:  # other players' minimap dots (perception.minimap), placed as hers is
        w = hunter.senses.localizer.where_dot((m.x - shift, m.y - shift))
        print(f"  another player ({m.kind}): map ({w.x:.0f}, {w.y:.0f}) on platform "
              f"{w.platform.id if w.platform else None} (their minimap dot at {m.x:.1f}, {m.y:.1f})")
    for t in s.monsters:
        dx, dy = t.x - s.where.x, t.y - s.where.y
        stop = reach.wall_to(p, s.where.x, s.where.y, t)
        in_reach = ("in reach" if reach.can_hit(p, s.where.x, s.where.y, t, others=s.monsters)
                    else "out of reach" if not reach.can_shoot(dx, dy, kind=t.kind)
                    else "behind a wall" if stop is not None and stop.x1 == stop.x2
                    else "a floor in the way" if stop is not None
                    else "behind one whose star is stopped")
        facing = {1: ", facing right", -1: ", facing left"}.get(t.facing, "")
        frame = f", {t.mob.template} ({t.mob.frame})" if t.mob.frame else f", {t.mob.template}"
        print(f"  {t.kind} on platform {t.platform}: {dx:+.0f}, {dy:+.0f} ({in_reach}, score {t.mob.score}{facing}{frame})")
    s.loot = find_loot(s, hunter.model, hunter.senses.eyes, wide=True)
    for d in s.loot:
        print(f"  drop: {d.item.kind} on platform {d.platform}: {d.x - s.where.x:+.0f}, "
              f"{d.y - s.where.y:+.0f} (score {d.item.score})")
    _annotate(s, _shot("hunt_look.png"))
    print(_shot("hunt_look.png"))
    return 0


def _exp_reading(hunter, s):
    """Her EXP number as `hunt look` reads it (perception.exp_number), off the look's box; a look of the perception
    service's state has none (the box is read off a full-size frame: worldstate.to_scene), so then off its full frame
    (Eyes.look on it, no keys). None: no box."""
    from .perception import exp_number
    box = s.exp_box
    if box is None:
        box = hunter.senses.eyes.look().exp_box
    return exp_number.read(box) if box is not None else None


def _shot_summary(path) -> int:
    """Hits and misses from a shot log, by how far below (+) or above (-) her the target was (throws left
    undecided aside: in flight before the one that killed it, or one of two that may have made a bar drop)."""
    import json
    if not path.exists():
        print(f"no shots logged yet ({path})")
        return 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bands: dict[int, list[int]] = {}  # band's dy -> [hits, misses, farthest hit's |dx|]
    for r in rows:
        if r["hit"] is None:
            continue
        b = bands.setdefault(round(r["dy"] / SHOT_BAND) * SHOT_BAND, [0, 0, 0])
        b[0 if r["hit"] else 1] += 1
        if r["hit"]:
            b[2] = max(b[2], abs(r["dx"]))
    undecided = sum(1 for r in rows if r["hit"] is None)
    print(f"{path.name}: {len(rows)} throws logged ({undecided} undecided); by height of the target (map units, "
          f"+ = below her):")
    for dy, (hit, miss, far) in sorted(bands.items()):
        print(f"  dy {dy:+4d}: {hit} hit, {miss} missed; farthest hit {far} units")
    return 0


def cmd_map(args) -> int:
    """The map's platforms and her position on them (no keys)."""
    from .control.mover import platform_text
    from .localization import mapdata
    from .localization.pose import Localizer
    model = mapdata.load(args.map)
    marks = []
    if not args.offline:  # the perception service's newest state (no keys, the game never brought forward)
        from .localization.worldstate import Asks
        perception = _perception(model, _game_title(), "map", acts=False)
        st = perception.latest(Asks(time.monotonic()), timeout=PERCEPTION_WAIT_S)
        if st is None:
            problem = perception.problem()
            print(f"her place isn't known: {problem.why if problem else 'no state from the perception service'}")
        elif st.dot:
            w = Localizer(model, geo=st.geo).where_dot(st.dot)  # (the dot's px are the frame's window's)
            print(f"she's at map ({w.x:.0f}, {w.y:.0f}) on {platform_text(w.platform)} "
                  f"(dot {st.dot[0]:.1f},{st.dot[1]:.1f})")
            marks.append((w.x, w.y, "her"))
    print(f"{model.name}: {len(model.platforms)} platforms, {len(model.ropes)} ropes; monster spawns by platform:",
          dict(sorted(model.spawn_platforms.items())))
    path = _shot(f"map_{args.map}.png")
    mapdata.render(model, path, marks=marks)
    print(path)
    return 0


def _ways(args) -> None:
    """`--ways N`: the ways each trip of the command chooses among (route.ROUTES; README: Route diversity)."""
    if getattr(args, "ways", None) is not None:
        from .motion import route
        route.ROUTES = args.ways


def cmd_nav(args) -> int:
    if args.walk is None and args.platform is None:
        print("nav: a platform to go to, or --walk MINUTES")
        return 2
    _ways(args)
    _record("nav", args.map)  # (before the hunter, whose start may set the client right: _fit_start)
    hunter = _hunter(args)
    nav = hunter.navigator(fighting=args.fight, rng=random.Random(args.seed) if args.walk is not None else None)
    if args.walk is not None:
        return _nav_walk(args, hunter, nav)
    if args.avoid:  # those kinds of move cost 20 times as much: any other way wins
        weight = nav.weight
        nav.weight = lambda m: weight(m) * (20.0 if m.kind in args.avoid else 1.0)
    if not _to_game():
        return 1
    _freeze("nav", hunter)
    from .agent.ports import LivePorts
    from .agent.supervisor import FnActivity, Supervisor
    supervisor = Supervisor(LivePorts(_game_title()))
    start = time.monotonic()
    # the Lie Detector seen: she retreats to a safe place, then the command stops
    trip = supervisor.run_once(FnActivity("nav", hunter,
                                          lambda: nav.go(args.platform, x=args.x, seconds=args.seconds))).end
    print(f"{trip.result} in {time.monotonic() - start:.1f} s: {len(trip.moves)} moves in {trip.chains} chains, "
          f"{trip.misses} landed somewhere else, {trip.hits} touched on the way, {trip.waits} waits for monsters, "
          f"{trip.kills} monsters shot dead on the way; time looking {trip.time['look']:.1f} s, "
          f"thinking {trip.time['think']:.1f} s, moving {trip.time['move']:.1f} s")
    for kind, v in sorted(nav.tracker.speeds.items()):
        v = sorted(v)
        print(f"  {kind} speeds seen: median {v[len(v) // 2]:.0f}, 90% {v[int(len(v) * 0.9)]:.0f} units/s ({len(v)})")
    return 0


def _nav_walk(args, hunter, nav) -> int:
    """`nav --walk MINUTES`: movement only, random trips in one navigator for MINUTES (behavior.walk; the live QA walk
    in one process), the rolling recording saved every walk.SAVE_S (save-recent's, named qa-walk; none if the recorder
    isn't running), the Lie Detector's or the safety stop's retreat ending it as any hunt's; then she parks
    (behavior.retreat.park, on the agent's parks' terms: the Supervisor's ports asked first, ended at the Lie Detector's
    alarm, which ends the walk there as at any of its trips: her retreat from it, exit 3) and the recording is saved
    once more."""
    from .agent.ports import LivePorts
    from .agent.supervisor import FnActivity, Supervisor
    from .behavior import walk
    from .behavior.retreat import park
    from .control import rolling
    if not _to_game():
        return 1
    _freeze("walk", hunter)

    def save(name: str = "qa-walk") -> None:
        try:
            out = rolling.ask(300.0, name)
            _log(f"walk: saved the recording: {out.get('folder', out.get('error'))}")
        except rolling.NotRunning as e:
            _log(f"walk: the recording not saved: {e}")
    rng = random.Random(args.seed)
    ports = LivePorts(_game_title())

    def walk_then_park():
        trips = walk.walk(nav, hunter.model, rng, minutes=args.walk, log=_log, save=save)
        _log(f"walk: {park(hunter, ports, log=_log).said()}")
        return trips
    supervisor = Supervisor(ports)
    start = time.monotonic()
    # the Lie Detector or a stop: she retreats to a safe place, then the command stops
    trips = supervisor.run_once(FnActivity("nav-walk", hunter, walk_then_park)).end
    save("qa-walk-end")
    arrived = sum(1 for t in trips if t.result in ("arrived", "in position"))
    print(f"walk done in {time.monotonic() - start:.0f} s: {len(trips)} trips, {arrived} arrived, "
          f"{sum(t.hits for t in trips)} touched on the way, {sum(t.waits for t in trips)} waits")
    return 0


def cmd_tour(args) -> int:
    """`tour`: the sweep's stops, a dev command (until S2); `--loop`, the hunt loop, is the agent's (`_tour_loop`)."""
    if args.loop:
        return _tour_loop(args)
    from .behavior.tour import Tour
    _ways(args)
    _record("tour", args.map)  # (before the hunter, whose start may set the client right: _fit_start)
    hunter = _hunter(args, low_hp=args.low_hp, potion_hp=args.potion_hp, attack=_attack(args))
    nav = hunter.navigator(fighting=True, rng=random.Random(args.seed))  # the route choices too, as the simulator does
    if not _to_game():
        return 1
    tour = Tour(hunter, nav, log=_log, rng=random.Random(args.seed))
    kinds = set(args.kinds.split(",")) if args.kinds else None
    from .agent.ports import LivePorts
    from .agent.supervisor import FnActivity, Supervisor
    _freeze("tour", hunter)
    report = Supervisor(LivePorts(_game_title())).run_once(FnActivity("tour", hunter, lambda: (
        tour.run(stops=args.stops, kinds=kinds, kills_per_stop=args.kills, seconds_per_stop=args.seconds)))).end
    print(f"tour done: {report}")
    return 0


def _tour_loop(args) -> int:
    """`tour --loop`: `ctl hunt --wait` (agent.ctl.hunt_held) with its flags, those that have a value given or not
    (--map, --attack, --potion-hp: _Given's) only as given, so none given is the agent's (lab/settings.toml's [hunt]:
    its map, its attack) or the hunt's own, never `tour`'s defaults (Victoria Road's map); --minutes TOUR_LOOP_MINUTES
    unless given, as its own loop hunted (the review of C29: none given had been [hunt] minutes, until stopped by
    default). The agent's session hunts (a Grind, or a Hunt with --camp: agent.session.Segment), followed to its end,
    and its exit code is `tour --loop`'s as before (agent.supervisor.hunt_exit: 0 its time up, 3 after a Lie Detector
    that ended it, a stop's own code), its own session followed (by the number the agent's reply gave it: one whose
    stack is still being built past the reply's time too). Its hunt is this command's, as when it hunted in its own
    process: Ctrl+C, its console's close or Ctrl+Break end it (agent.ctl's held stop, which names it: she stays where
    she is, no park of the agent's own, as nobody can tell whether whoever ended it plays her: a park wanted, the
    guard's, which it makes only once nobody does, unless it's off or on alert only; a hunt not started yet withdrawn,
    one whose stack is still being built cut short or never built, or never started if it reaches the agent after the
    stop); a kill ends nothing: the agent's hunt runs on to its minutes, until `ctl stop` or `stop-player` ends it; a
    logoff or a shutdown (no console handler is called for them in a process with user32 loaded, as this one) ends the
    agent, and its hunt, with the session. Its control pipe gone while the agent runs isn't the hunt's end: said, with
    the stops that still work. A character named (--character, GAMELAB_CHARACTER) that the agent doesn't play asks
    nothing (2): its keys, attack and physics are the one it plays. With no agent running nothing is hunted: said,
    TOUR_LOOP_NO_AGENT (4 is a safety stop's, and `ctl`'s with no agent), and so with one that ends by its asks
    (agent.ctl.REFUSED, the same 2)."""
    from . import character
    from .agent import ctl
    if not winsec.agent_running():
        print("no agent runs: `tour --loop` is the agent's hunt (`ctl hunt`): start it with `python -m gamelab run`")
        return TOUR_LOOP_NO_AGENT
    given = getattr(args, "given", frozenset())
    asked = SimpleNamespace(verb="hunt", wait=True, minutes=args.minutes, camp=not args.grind, skill=args.skill,
                            low_hp=args.low_hp, seed=args.seed, ways=args.ways, ground_tie=args.ground_tie,
                            kinds=args.kinds, no_resume=False,
                            **{name: getattr(args, name) if name in given else None
                               for name in ("map", "attack", "potion_hp")})
    named = getattr(args, "character", None) or (character.active_id() if character.named() else None)
    return ctl.hunt_held(asked, named)


# --- the mini-map and the simulator ----------------------------------------------------------------------

def _map_views(args, width: int):
    """The mini-map's map views, `width` px wide, one per map, made when first needed: `view_for(map id)`
    (None: --map)."""
    from .localization import mapdata
    from .ui.render import MapView
    views: dict = {}

    def view_for(map_id):
        map_id = map_id or args.map
        if map_id not in views:
            views[map_id] = MapView(mapdata.load(map_id), width=width)
        return views[map_id]
    return view_for


def _map_source(args):
    """What the mini-map shows: (source, live): the newest run live (the default), a recorded one
    replayed (--replay), or a route planned offline (--plan)."""
    from .localization import mapdata
    from .ui.sources import LiveSource, ReplaySource, load, planned
    if args.plan:
        src, dst = args.plan
        model = mapdata.load(args.map)
        p = model.platform(src)
        x = args.x if args.x is not None else (p.left + p.right) / 2
        return ReplaySource(planned(model, src, x, dst)), False
    if args.replay:
        return ReplaySource(load(Path(args.replay), args.map), speed=args.speed), False
    return LiveSource(), True


def cmd_minimap(args) -> int:
    """The mini-map: the window beside the game, and the same as a web page for a phone on the same Wi-Fi
    (--window-only or --web-only: just one). Both follow the newest run live (the default), replay a
    recorded one (--replay; each with its own controls), or show a route planned offline (--plan). Both
    only read telemetry: they send no keys and never touch the game."""
    from .ui import web
    server = None
    if not args.window_only:
        source, live = _map_source(args)
        feed = web.Feed(_map_views(args, args.web_width), source, live)
        ends = "Ctrl+C stops it" if args.web_only else "closing the window stops it too"
        try:
            server = web.start(feed, host=args.host, port=args.port, ends=ends)
        except OSError as e:  # the port taken (another mini-map already serving it?)
            print(f"the web page can't start on port {args.port}: {e}")
            if args.web_only:
                return 1
            print("the window only, then (--port picks another one)")
    if args.web_only:
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            web.stop(server)
        return 0
    from .ui.app import MapWindow
    view_for = _map_views(args, args.width)
    source, live = _map_source(args)
    position = _beside_game(*view_for(None).size) if live else None
    try:
        MapWindow(view_for, source, live, position=position).run()
    finally:
        if server is not None:
            web.stop(server)
    return 0


def _beside_game(width: int, height: int) -> tuple[int, int] | None:
    """Where the live mini-map goes: beside the game's client area (right, left, else below), on a
    monitor, and never over it: screen captures see whatever window is on top. None if the game isn't
    running or is minimized, or there's no such room (then the window manager places it, and it isn't
    kept on top)."""
    import mss
    try:
        area = window.client_rect(window.find_game(_game_title()))
    except RuntimeError:
        return None
    if area["width"] <= 0 or area["height"] <= 0:
        return None
    game = (area["left"], area["top"], area["left"] + area["width"], area["top"] + area["height"])
    with mss.MSS() as sct:
        monitors = sct.monitors[1:]
    gap = 16  # the window's own frame and title bar fit in this
    for x, y in ((game[2] + gap, game[1]), (game[0] - width - gap, game[1]), (game[0], game[3] + 2 * gap)):
        box = (x - gap, y - 2 * gap, x + width + gap, y + height + gap)
        on_screen = any(m["left"] <= box[0] and box[2] <= m["left"] + m["width"]
                        and m["top"] <= box[1] and box[3] <= m["top"] + m["height"] for m in monitors)
        over_game = box[0] < game[2] and game[0] < box[2] and box[1] < game[3] and game[1] < box[3]
        if on_screen and not over_game:
            return x, y
    print("no room beside the game for the mini-map: keep it off the game window (captures see what's on top)")
    return None


def cmd_sim(args) -> int:
    """Run the stack offline on the simulator (gamelab.sim), recorded for the mini-map. No game, no keys."""
    from .sim import scenarios
    if args.scenario == "list" or args.scenario not in scenarios.SCENARIOS:
        if args.scenario != "list":
            print(f"no scenario {args.scenario!r}; they are:")
        for name, sc in scenarios.SCENARIOS.items():
            print(f"  {name:28s} {sc.doc.splitlines()[0] if sc.doc else ''}")
        return 0 if args.scenario == "list" else 1
    path = telemetry.record_to(f"sim-{args.scenario}")
    print(f"telemetry: {path} (watch it with `python -m gamelab minimap`: a window, and a page for a phone)")
    try:
        trace = scenarios.run_scenario(scenarios.SCENARIOS[args.scenario], pace=args.speed or None)
    finally:
        telemetry.stop()
    for line in trace["log"][-15:]:
        print(" ", line)
    print(f"{args.scenario}: {trace['result']} ({trace['seconds']:.0f} s simulated, {len(trace['plans'])} key plans)")
    return 0


# --- measuring moves in recordings -----------------------------------------------------------------------

def cmd_lock(args) -> int:
    """Press an attack, then jump `d` ms later: from when does the game accept the jump again?"""
    cfg, keys, _ = her_setup()
    attack = getattr(keys, args.action)
    if attack is None:
        print(f"{args.action} isn't bound in config.toml")
        return 1
    window.bring_to_front(cfg.game_window_title)
    cal, crop = _recording_setup()  # she jumps in place: where she is at the start does for every run
    for d in args.delays:
        events = _tap(attack.name, 0) + _tap(keys.jump.name, d)
        rec = recordings.record(events, name=f"lock_{args.action}_{d}", duration_ms=d + 900, crop=crop, scale=cal.scale)
        jumped = [s for s in airborne(track(rec.frames, rec.times, cal.template), geo=rec.geo) if s[0] >= d]
        print(f"jump {d:4d} ms after {args.action}: " +
              (f"airborne at {jumped[0][0]:.0f} ms" if jumped else "IGNORED (still locked)"))
        time.sleep(SETTLE_S)
    return 0


def cmd_combo(args) -> int:
    """Play a combo (optionally several back to back) exactly as the helper would, and check each one."""
    cfg, keys, timing = her_setup(regular_attack=args.regular_attack)
    window.bring_to_front(cfg.game_window_title)
    cal, crop = _recording_setup()  # the runs alternate their facing, so she ends about where she started
    good_jump = {"back"} if args.name in MOVES_BACK else {"back", "up", "forward"}
    totals = {"back": 0, "up": 0, "forward": 0, "front": 0, "wrong": 0}
    for run in range(args.runs):
        facing = RIGHT if run % 2 == 0 else LEFT  # alternate so she ends up roughly where she started
        front = keys.right if facing == RIGHT else keys.left
        events, starts, end = chain(args.name, facing, args.chain, keys, timing)
        # Face the way the helper would assume, then run the combo(s) from FACE_MS on.
        events = [[0, front.name, "down"], [timing.turn_tap, front.name, "up"]] + \
                 [[t + FACE_MS, k, kind] for t, k, kind in events]
        starts, end = [s + FACE_MS for s in starts], end + FACE_MS
        rec = recordings.record(events, name=f"{args.name}_{run}", duration_ms=end + 600, crop=crop, scale=cal.scale)
        print(f"{rec.name} (facing {facing}, {args.chain} in a row):")
        for i, r in enumerate(analyze.combos(rec, starts, end, facing, cal.template)):
            jumps = ", ".join(f"{j.direction} ({j.dx:+.0f})" for j in r.jumps) or "none"
            throws = ", ".join("toward front" if t.toward_front else "WRONG WAY" for t in r.throws) or "none"
            ok = all(j.direction in good_jump for j in r.jumps) and all(t.toward_front for t in r.throws)
            print(f"  #{i} at {r.start - FACE_MS:5d} ms: jumps {jumps}; throws {throws}{'' if ok else '   <--'}")
            for j in r.jumps:
                totals[j.direction] += 1
            totals["front"] += sum(t.toward_front for t in r.throws)
            totals["wrong"] += sum(not t.toward_front for t in r.throws)
        time.sleep(SETTLE_S)
    print(f"\njumps: {totals['back']} back, {totals['up']} straight up, {totals['forward']} forward; "
          f"throws: {totals['front']} toward front, {totals['wrong']} wrong way")
    return 0


def _around_her(frame: np.ndarray, x: int, y: int, geo=None) -> np.ndarray:
    """The AROUND_HER box of a frame, around a name tag whose top-left is (x, y), in a recording of geometry `geo`
    (AROUND_HER is in half-size px of the 1920x1080 window). Cut at the frame's edges, it is padded with black at
    its right and bottom."""
    dx, dy, w, h = AROUND_HER if geo is None else (geo.ifpx(v) for v in AROUND_HER)
    out = np.zeros((h, w, 3), np.uint8)
    src = frame[max(0, y + dy):y + dy + h, max(0, x + dx):x + dx + w]
    out[:src.shape[0], :src.shape[1]] = src
    return out


def cmd_sheet(args) -> int:
    if Path(args.recording).is_dir():
        return _folder_sheet(args, Path(args.recording))
    rec = recordings.load(args.recording)
    keep = [i for i, t in enumerate(rec.times) if args.start <= t <= args.end][::args.every or 3]
    frames, times = rec.frames[keep], rec.times[keep]
    if args.around_her:
        rows = track(frames, times, _calibration(rec.geo).template)
        frames = np.stack([_around_her(f, x, y, rec.geo) for f, (_, x, y, _) in zip(frames, rows)])
    path = _shot(f"{args.recording}_sheet.png")
    recordings.contact_sheet(frames, times, path, cols=args.cols, every=1,
                             zoom=AROUND_HER_ZOOM if args.around_her else 1)
    print(path)
    return 0


def _folder_sheet(args, folder: Path) -> int:
    """A recording kept as JPEG frames with an index (save-recent's, its part before a Lie Detector, or a Lie
    Detector's own): a contact sheet of a frame every --every (by default a second's at 10 a second), --shrink times
    smaller, from --start to --end s; or with --video, all of it as an mp4 playing in real time. Saved in its folder."""
    if args.around_her:
        print("error: --around-her is for the recordings saved by name (her name tag's crop)")
        return 1
    rec = recordings.load_folder(folder)
    if args.video:
        path = folder / "video.mp4"
        n = recordings.folder_video(rec, path, start=args.start, end=args.end)
        print(f"{n} frames, {n / recordings.VIDEO_FPS:.0f} s in real time: {path}")
    else:
        path = folder / "sheet.png"
        n = recordings.folder_sheet(rec, path, start=args.start, end=args.end,
                                    every=args.every or recordings.SHEET_EVERY,
                                    shrink=args.shrink or recordings.SHEET_SHRINK, cols=args.cols)
        print(f"{n} of its {len(rec.frames)} frames: {path}")
    return 0


def cmd_track(args) -> int:
    """Her path through a recording: screen position, height above the start, world x, and jumps."""
    from .analysis.scroll import world_x
    rec = recordings.load(args.recording)
    cal = _calibration(rec.geo)
    rows = track(rec.frames, rec.times, cal.template)
    xs = world_x(rec.frames, rows, rec.geo)
    rest_y = rows[0][2]
    print("   t ms   screen x,y   height   world x   match")
    for i in range(0, len(rows), args.every):
        t, x, y, score = rows[i]
        print(f"  {t:6.0f}   {x:4d},{y:4d}   {rest_y - y:5d}   {xs[i]:7.1f}   {score:.2f}")
    print("airborne:", [(round(a), round(b) if b else None) for a, b in airborne(rows, geo=rec.geo)])
    print(f"net world dx {xs[-1] - xs[0]:+.1f} px (recording scale {cal.scale})")
    return 0


def cmd_check(args) -> int:
    rec = recordings.load(args.recording)
    lag = analyze.send_lag(rec)
    print(f"keys: {lag['sent']}/{lag['planned']} sent, late by at most {lag['max_ms']:.1f} ms (mean {lag['mean_ms']:.1f})")
    pace = analyze.frame_pacing(rec)
    print(f"game frames: {pace['frames']}, gap median {pace['median_ms']} ms, p95 {pace['p95_ms']} ms, "
          f"max {pace['max_ms']} ms; gaps over {analyze.LONG_GAP_MS} ms (start, length): {pace['long_gaps']}")
    print("(long gaps while she stands still are just frames that didn't change)")
    return 0


def cmd_list(args) -> int:
    for path in sorted(RECORDINGS.glob("*.npz"), key=lambda p: p.stat().st_mtime):
        print(path.stem)
    return 0


# --- timing perception ------------------------------------------------------------------------------------

def cmd_bench_look(args) -> int:
    """A look's stages timed on saved frames, or (--live) on the game as it is on screen. It sends no keys
    and never brings the game to the front."""
    import cv2

    from . import capture
    from .analysis import bench
    from .attack import reach
    from .localization import mapdata
    from .localization.senses import Senses
    from .perception.sprites import detector_for
    title = _game_title()
    if args.live and window.foreground_title() != title:
        print("the game isn't in front: bring it forward yourself and run this again (it never does)")
        return 1
    model = mapdata.load(args.map)
    frames = None
    if args.live:
        geo = _game_geometry(title)
        if args.look_scale:
            geo = geometry(*geo.client, args.look_scale)
        eyes = bench.FrontEyes(title, _calibration(geo).template, detector_for(model, geo),
                               screen=capture.Grabber(args.capture), geo=geo,
                               minimap_picture=mapdata.minimap_picture(model.id))
    else:
        files = [Path(f) for f in args.files] or bench.saved_frames()
        if not files:
            print(f"no frames: name some saved screenshots (1920x1080 or 1366x768; the default ones are in {LAB})")
            return 1
        frames = bench.load(files, tuple(int(v) for v in args.shrink.lower().split("x")) if args.shrink else None)
        geo = bench.geometry_of(frames, args.look_scale)
        eyes = bench.SavedEyes(_calibration(geo).template, detector_for(model, geo), geo,
                               minimap_picture=mapdata.minimap_picture(model.id), check_frames=not args.shrink)
        if args.shrink:
            print("--shrink: the frames' own checks are left out (perception.framecheck: the shrink blurs their 1-px "
                  "anchors)")
        if bad := bench.refused(eyes, Senses(eyes, model, band=(reach.LOOK_UP, reach.LOOK_DOWN)), frames):
            print(f"frames whose looks fail their checks (--map {model.id}?):" + "".join(f"\n  {b}" for b in bad))
            return 1
    from .localization.worldstate import Asks, Schedule, WorldStep
    senses = Senses(eyes, model, band=(reach.LOOK_UP, reach.LOOK_DOWN))
    # The continuous feed's pass on the same frames (localization.worldstate): her place and the whole screen's
    # monsters, matched to their tracks, and with what a frame may also be asked for (the drops). Each frame is looked at
    # several times in a row, as a still scene. Her look and the search one after the other here (the look has no
    # picture of its own to search beside it: worldstate.HALVES), and no drops by rotation.
    step = WorldStep(Senses(eyes, model, band=(reach.LOOK_UP, reach.LOOK_DOWN)), schedule=Schedule(drops_strips=0))

    def frame_step(asks=None):  # what's asked searched on the frame, on this thread
        full = eyes._capture()
        return step.step(lambda ropes: eyes.look_at(full, None, ropes), time.monotonic(), True, asks)
    # Senses.look on frames of its own: the step run inline on each when asked (feed.InlineFeed), what's asked searched
    # on it; then the step alone, as the perception service runs it on every frame.
    looks = {"Senses.look: no monsters": lambda: senses.look(mobs=False),
             "Senses.look: her band": lambda: senses.look(),
             "Senses.look: band + loot on her platform": lambda: senses.look(loot=True),
             "Senses.look: whole screen + all loot": lambda: senses.look(wide=True, loot=True),
             "feed pass: her place, the whole screen's monsters": frame_step,
             "feed pass: ... and the drops on her platform": lambda: frame_step(Asks(loot=True))}
    timer = bench.run(eyes, senses.band, looks, frames, reps=args.reps, n=args.n)
    timer.count("feed pass: monsters found", step.counts["detections"])
    timer.count("... matched to a track", step.counts["matched"])
    from . import native
    where = f"{args.n} live captures" if frames is None else f"{len(frames)} saved frames x {args.reps}"
    w, h = geo.frame_size
    print(f"{where} of a {geo.client[0]}x{geo.client[1]} client, looks at {w}x{h}; "
          f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} threads"
          + ("" if frames is None else "; the grab itself (16.7 ms with mss, about 2 with DXGI) isn't included"))
    print("the C pieces (gamelab/native.c): " + ("in use" if native.lib() is not None
                                                  else f"not in use ({native.why}): numpy instead")
          + f"; the monster search's step 1 (gamelab/search.c): {native.search_state()}")
    print("\n".join(timer.table()))
    if frames is None:
        print(eyes.screen.summary())
    return 0


NATIVE_FRAMES = REPO / "tests" / "fixtures" / "native"  # bench-paste's frames of the game at 1366x768 by default


def cmd_bench_paste(args) -> int:
    """A map's monsters (each kind with a colour gate) and its drops (perception.drops), the game's own pictures drawn
    onto frames of the game at its own 1366x768 as the game draws them, looked for at that size and on the same scenes
    stretched to 1920x1080 (analysis/pasted.py). Offline: no game, no keys."""
    from .analysis import pasted
    from .attack import reach
    from .localization import mapdata
    from .perception import drops, loot, sprites
    from .perception.kinds import kind_of
    from .perception.mobs import MobDetector
    from .screen import NATIVE
    files = [Path(f) for f in args.files] or sorted(NATIVE_FRAMES.glob("*.png"))
    backgrounds = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    if not backgrounds or any((b.shape[1], b.shape[0]) != NATIVE.client for b in backgrounds):
        print("bench-paste draws onto frames of the game at its own 1366x768: name some (by default "
              "tests/fixtures/native)")
        return 1
    model = mapdata.load(args.map)
    print(f"{len(backgrounds)} frames of 1366x768; map {args.map}; each picture drawn {args.each} times both ways")
    try:
        native = sprites.detector_for(model, NATIVE)
        detectors = {"1366x768, full size": (native, NATIVE),
                     "1920x1080 (the scene stretched), half size": (sprites.detector_for(model, STRETCHED), STRETCHED)}
        if args.full_step_1:  # step 1 at the look's own size, as before the search went coarse to fine
            detectors["1366x768, full size, step 1 at full size"] = (
                MobDetector(sprites.folder_for(NATIVE.stretch), frame_scale=NATIVE.frame_scale, search_scale=1.0),
                NATIVE)
        kinds = {kind_of(s.name) for s in model.spawns if s.name} & set(native.templates)
    except RuntimeError:  # (no picture of any kind with a colour gate there at all)
        kinds = set()
    if not kinds:
        print(f"monsters: none of map {args.map}'s has a colour gate (mobs.PALETTES), nor its background colours for a "
              f"learned one (learn-colours)")
    else:
        print(f"monsters ({', '.join(sorted(kinds))}):")
        result = pasted.monsters(backgrounds, detectors, sprites.folder_for(NATIVE.stretch),
                                 (reach.LOOK_UP, reach.LOOK_DOWN), args.each, args.seed, kinds)
        print("\n".join("   " + line for line in pasted.lines(result)))
    items = drops.items_for(model)
    found = {"1366x768, full size": (loot.detector_for(model, NATIVE), NATIVE),
             "1920x1080 (the scene stretched), half size": (loot.detector_for(model, STRETCHED), STRETCHED)}
    print(f"drops: {', '.join(items)}, and mesos")
    result = pasted.drops(backgrounds, found, loot.folder_for(NATIVE.stretch), args.each, args.seed + 1,
                          loot.kinds_of(items))
    print("\n".join("   " + line for line in pasted.lines(result, "drops")))
    return 0


def cmd_learn_colours(args) -> int:
    """A map's background colours, from saved frames of it, for the gates of its monsters without a hand-made colour
    test (perception.gates, sprites.learn_background): kept in assets/backgrounds/<map id>.npz (or --out), where the
    map's detector finds them. Offline: no game, no keys."""
    from .localization import mapdata
    from .perception import gates, sprites
    from .perception.kinds import kind_of
    from .perception.mobs import PALETTES
    from .screen import of_frame
    model = mapdata.load(args.map)
    kinds = sorted({kind_of(s.name) for s in model.spawns if s.name} - set(PALETTES))
    if not kinds:
        print(f"map {args.map}'s monsters all have a hand-made colour test: nothing to learn")
        return 0
    files = sorted(f for name in map(Path, args.files) for f in ([name] if name.is_file() else name.glob("*.png")))
    frames = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    if not frames:
        print("name saved frames of the map (full-size screenshots of the game window, or folders of them)")
        return 1
    sizes = sorted({f"{f.shape[1]}x{f.shape[0]}" for f in frames})
    print(f"map {args.map} ({', '.join(kinds)}): {len(frames)} frames ({', '.join(sizes)})")
    counts, cut = sprites.learn_background(frames, lambda geo, back: sprites.detector_for(model, geo, back),
                                           args.rounds, log=lambda line: print("   " + line))
    path = gates.save_background(args.map, counts, len(frames), cut, Path(args.out) if args.out else gates.BACKGROUNDS)
    print(f"kept {path} ({int(counts.sum()):,} pixels at step 1's scale)")
    for geo in sorted({of_frame(f) for f in frames}, key=lambda g: g.client):
        det = sprites.detector_for(model, geo, counts)
        print(f"   {geo.client[0]}x{geo.client[1]}: " + "; ".join(
            f"{k}'s gate takes {100 * det.gates.share(k, counts):.2f}% of the background" for k in sorted(det.learned))
              + "".join(f"; {', '.join(kinds)} together {100 * det.gates.share(kinds, counts):.2f}%"
                        for kinds, _, _ in det.units if len(kinds) > 1))
    return 0


def cmd_bench_capture(args) -> int:
    """A look's capture and a glance's timed through DXGI and mss, on the game's window as it is on screen
    (or a 1920x1080 box at the screen's top left if the game isn't running). Reads the screen only: no
    keys, and nothing is brought to the front."""
    from . import capture
    from .analysis import bench
    try:
        area = window.client_rect(window.find_game(_game_title()))
        what = "the game's window as it is on screen"
    except RuntimeError:
        area = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        what = "the screen's top-left 1920x1080 (the game isn't running)"
    if area["width"] <= 0 or area["height"] <= 0:
        print("the game is minimized: restore it yourself and run this again")
        return 1
    dxgi, gdi = capture.Grabber("dxgi"), capture.Grabber("mss")
    timer = bench.Timer()
    bench.capture_stages(area, dxgi, gdi, bench.Timer())  # the first duplicates the monitor: not timed
    for _ in range(args.n):
        bench.capture_stages(area, dxgi, gdi, timer)
    print(f"{args.n} rounds on {what}")
    print("\n".join(timer.table()))
    print(dxgi.summary())
    return 0


BODY_RECORDINGS = ("stand_snail", "walk_snail")  # she stands still while snails walk: the camera is still


def cmd_heading(args) -> int:
    """Which way she faces on saved frames (perception.heading: her picture above her name tag against her pictures),
    and with --learn, frames whose facing you know teach her pictures (lab, or with --seed the seed in gamelab/assets
    that stands in until she has her own). Her tag is found as a look finds it, or with --tags where a study put it (a
    JSON list of {"file", "tag": [x, y]}, look-frame px: a window's own "BugBaby" label, Character Info's, can take
    the search). Offline: no game, no keys."""
    import json

    import cv2

    from .perception.heading import Heading
    from .perception.nametag import NameTag
    from .screen import of_frame
    files = [Path(f) for f in args.frames]
    if not files:
        print("name some saved frames (PNG, the game's whole client area)")
        return 1
    fulls = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    geo = of_frame(fulls[0])
    if any(of_frame(f) != geo for f in fulls):
        print("the frames aren't all of one size")
        return 1
    mine = paths.of()  # (hers)
    template, full_path = _calibration(geo).template, paths.calibrated(mine.tag_full, geo.suffix)
    lab, seed = paths.calibrated(mine.heading, geo.suffix), paths.calibrated(mine.heading_seed, geo.suffix)
    bank = Heading(geo, seed if args.seed else lab, None if args.seed else seed, background=False, log=print)
    placed = ({Path(o["file"]).name: tuple(o["tag"]) for o in json.loads(Path(args.tags).read_text())}
              if args.tags else {})
    if args.fresh:
        bank.forget()
    print(f"her pictures: {len(bank.refs)} from {len(bank.pool)} boxes ({bank.path if bank.path.exists() else seed})")
    added = 0
    for f, full in zip(files, fulls):
        k = geo.look_scale
        frame = full if k == 1 else cv2.resize(full, (full.shape[1] // k, full.shape[0] // k),
                                               interpolation=cv2.INTER_AREA)
        # (a tag of its own each: frames of different places)
        at = placed.get(f.name) or NameTag(template, full_path, geo).find(full)
        r = bank.read(frame, at)
        print(f"{f.name}: tag {at}; " + (f"faces {r.side}" if r.side else f"can't tell ({r.why})")
              + (f" (matched {r.score:.2f}, {r.margin:.2f} ahead of the other way)" if r.why not in
                 ("no pictures", "no tag", "off the frame", "minimap") else ""))
        if args.learn and at is not None:
            added += bank.add(frame, at, args.learn)
    if args.learn:
        bank.rebuild()
        print(f"learnt {added} of {len(files)} frames as facing {args.learn}: {len(bank.refs)} pictures from "
              f"{len(bank.pool)} boxes, kept at {bank.path}")
    return 0


def cmd_bodies(args) -> int:
    """Where the monster detector puts monsters: their feet against the platform's surface on saved
    screenshots, and their x from frame to frame on recordings (analysis/bodies.py). Offline: no game, no
    keys."""
    from .analysis import bench, bodies
    from .attack import reach
    from .localization import mapdata
    from .localization.senses import Senses
    from .perception.sprites import detector_for
    if args.tracks:  # the feed's tracks in `watch`'s telemetry
        for f in args.tracks:
            print(f"{Path(f).name}:")
            for line in bodies.tracks_lines(telemetry.read(Path(f))):
                print("   " + line)
        return 0
    model = mapdata.load(args.map)
    files = [Path(f) for f in args.files] or bench.saved_frames()
    frames = bench.load(files)
    geo = bench.geometry_of(frames)
    detector = detector_for(model, geo)
    eyes = bench.SavedEyes(_calibration(geo).template, detector, geo, minimap_picture=mapdata.minimap_picture(model.id))
    if bad := bench.refused(eyes, Senses(eyes, model, band=(reach.LOOK_UP, reach.LOOK_DOWN)), frames):
        print(f"frames whose looks fail their checks (--map {model.id}?):" + "".join(f"\n  {b}" for b in bad))
        return 1
    senses = Senses(eyes, model, band=(reach.LOOK_UP, reach.LOOK_DOWN))

    def look_at(bgra):
        def look():
            eyes.show(bgra)
            return senses.look(wide=True)
        return look

    scenes = [(name, look_at(bgra)) for name, bgra in frames]
    names = BODY_RECORDINGS if args.recordings is None else args.recordings
    found = [Path(r) if Path(r).suffix else RECORDINGS / f"{r}.npz" for r in names]
    detectors = {geo: detector}  # the recordings', by their own geometry (the default ones: 1920x1080 half size)

    def for_recording(g):
        if g not in detectors:
            detectors[g] = detector_for(model, g)
        return detectors[g]
    print("\n".join(bodies.run(scenes, model, [p for p in found if p.exists()], for_recording)))
    if missing := [str(p) for p in found if not p.exists()]:
        print(f"recordings not found: {', '.join(missing)}")
    return 0


# --- watching the game, no command running -------------------------------------------------------------

def cmd_watch(args) -> int:
    """What the perception service sees (localization.service: the game looked at every frame at all times, by one
    process, whose telemetry the mini-map follows), said on the console every WATCH_STATUS_S: its frames a second, the
    monsters followed, the deaths it saw and whose, her EXP a minute, who's attached. A viewer of it: it never sends a
    key and never brings the game to the front, starts the service if none runs (service.ensure), and waits for it and
    for the game. With --lie-detector it also checks the screen for the Lie Detector, the service's frame at full size
    every WATCH_LIE_DETECTOR_S, and pages whoever is at the PC (the player keeps its own watchdog regardless); with
    --heading it reads which way she faces off every frame (perception.heading, her pictures in lab or the seed) and
    says each change: turn her with the arrows and watch. (--hz: the service's rate is its own now: service.HZ,
    whoever is attached.)"""
    from .localization import mapdata
    from .perception.drops import unknown_note
    from .perception.lie_detector import LieDetectorSpotter
    title = _game_title()
    model = mapdata.load(args.map)
    if note := unknown_note(model):  # its monsters whose drops aren't known
        print(note)
    perception = _perception(model, title, "watch", acts=False)
    spotter = LieDetectorSpotter() if args.lie_detector else None
    eyes = None
    if args.heading:  # her pictures, read off the service's frames (no shots of its own)
        eyes = _heading_eyes(title)
        bank = eyes.heading_bank()
        print(f"her facing off every frame: {len(bank.refs)} pictures of her from {len(bank.pool)} boxes"
              + ("" if bank.ready else " (none: nothing can be told; `heading --learn` makes some from saved frames)"))
    print("watching what the perception service sees; Ctrl+C stops", flush=True)
    started = time.monotonic()
    until = started + args.minutes * 60 if args.minutes else None
    w = {"status": started, "lie": -1e9, "visible": None, "frames": 0, "seen": 0, "alarm": False, "facing": "",
         "told": 0, "read": 0, "hers": 0, "others": 0, "seq": 0, "exp": None, "run": None}
    try:
        while until is None or time.monotonic() < until:
            perception.wait_frame(0.5)
            now = time.monotonic()
            if perception.run != w["run"]:  # a new run (the map changed, the service started again): numbered from 1
                w["run"], w["seq"] = perception.run, 0
            states = [st for st in list(perception.states) if st.seq > w["seq"]]
            for st in states:
                w["seq"], w["frames"] = max(w["seq"], st.seq), w["frames"] + 1
                usable = st.visible and st.bad is None
                if usable != w["visible"]:
                    w["visible"] = usable
                    _log("the game is on screen: watching" if usable else f"not watching: {st.why or st.bad}")
                if not usable:
                    continue
                w["seen"] += 1
                for e in st.events:
                    if e.kind == "died":
                        w["hers" if e.data.get("cause") == "hers" else "others"] += 1
                    elif e.kind in ("exp_gain", "exp_read") and e.data.get("exp") is not None:
                        w["exp"] = e.data["exp"]
                if eyes is not None:
                    frame = perception.frame_of(st)
                    r = eyes.heading(SimpleNamespace(frame=frame, tag=st.tag, tag_seen=st.tag_seen, geo=st.geo, t=st.t))
                    w["read"] += 1
                    w["told"] += r.side is not None
                    said = r.side or f"can't tell ({r.why})"
                    if said != w["facing"]:
                        w["facing"] = said
                        _log(f"  her frame: faces {r.side} (matched {r.score:.2f}, {r.margin:.2f} ahead)" if r.side else
                             f"  her frame: {said}")
            if spotter is not None and not w["alarm"] and now - w["lie"] >= WATCH_LIE_DETECTOR_S:
                w["lie"] = now
                try:
                    full = perception.full_frame(now)
                except BadLook:
                    full = None
                if full is not None and spotter.seen(full):
                    w["alarm"] = True
                    _lie_detector_seen(full)
            if now - w["status"] >= WATCH_STATUS_S:
                rate = w["frames"] / max(1e-9, now - w["status"])
                newest = perception.states[-1] if perception.states else None
                live = [tr for tr in (newest.tracks if newest is not None else []) if tr.state != "dead"]
                status = perception.status() or {}
                names = ", ".join(c["name"] + ("*" if c["acts"] else "") for c in status.get("clients", []))
                told = f"; her facing told on {w['told']} of {w['read']} frames" if args.heading else ""
                exp = "" if w["exp"] is None else f"; EXP {w['exp']:,}"
                print(f"{time.strftime('%H:%M:%S')} {rate:.1f} frames a second ({w['seen']} with the game on screen); "
                      f"{len(live)} monsters followed; deaths seen: {w['hers']} hers, {w['others']} others'{exp}"
                      f"{told}; attached: {names or '?'}", flush=True)
                w["status"], w["frames"], w["seen"], w["told"], w["read"] = now, 0, 0, 0, 0
    except KeyboardInterrupt:
        pass
    print(f"watched {time.monotonic() - started:.0f} s")
    return 0


def _heading_eyes(title: str):
    """Eyes that read which way she faces off the perception service's frames (`watch --heading`: her pictures for the
    window's size; no shots of their own)."""
    from .perception.eyes import Eyes
    geo = _game_geometry(title)
    return Eyes(title, _calibration(geo).template, geo=geo)


def _lie_detector_seen(frame) -> None:
    """The Lie Detector seen while watching: the alarm (gamelab refuses to send keys until it's cleared) and a
    page, once; nothing is pressed."""
    from .control import alarm
    _log("LIE DETECTOR on screen: answer it yourself; gamelab won't send keys until `clear-alarm`")
    if alarm.alarm_info() is None:
        alarm.raise_alarm(frame, "lie_detector (seen by watch)")


# --- the perception service ----------------------------------------------------------------------------

def cmd_perceive(args) -> int:
    """The perception service (localization.service): the game looked at every frame at all times, the latest of what
    it saw handed to every command (its clients) and published for the mini-map (lab/telemetry/<time>-perceive.jsonl).
    It never sends a key and never brings the game forward, and waits for the game window when there's none. One at a
    time on the PC; it ends itself if its frame loop hangs (service.STUCK_S), for the babysitter or a command to start
    another. It keeps the rolling recording (control.recording: its frames 15 times a second, the last 5 minutes)
    unless --no-record, the only recording on the PC; and while the Lie Detector's
    alarm is up, the mini-game's target followed on its frames, the cursor moved to it with a generated trail and the
    answers written down (control.lie_tracking). With --frames, saved frames
    instead of the game, round and round, nothing published or recorded (offline), at a pipe, mutex and info file of its
    own (service.SAVED_ADDRESS: the live one starts and runs beside it; a command reaches it with
    GAMELAB_PERCEIVE=saved). Its pipe, rings and mutex are this user's, SYSTEM's and the administrators' alone, at a
    Medium label, the pipe rejecting remote clients (winsec.for_user: the plan's S1); with GAMELAB_STOP_EVENT (the
    agent's, for the perceive it starts), it stops as on Ctrl+C once that event is set (service.stop_on_event)."""
    from . import gcstats, winsec
    from .attack import reach
    from .localization import feed, service
    from .screen import of_frame
    on_saved, map_named = bool(args.frames), args.map is not None  # (no --map: DEFAULT_MAP, said not named)
    sddl = winsec.for_user()
    lock = service.only_one(service.SAVED_MUTEX if on_saved else service.MUTEX, sddl)  # held until the process ends
    if lock is None:
        print("a perception service " + ("on saved frames " if on_saved else "") + "is running already (one at a time "
              "on the PC)")
        return 0
    service.settle()
    band, title = (reach.LOOK_UP, reach.LOOK_DOWN), _game_title()
    publish, glimpse, recording, tracking = None, None, None, None
    if args.frames:
        files = sorted(str(p) for p in Path(args.frames).glob("*.png"))
        if not files:
            print(f"no frames in {args.frames} (PNG: the game's whole client area, all of one size)")
            return 1
        geo = of_frame(np.asarray(Image.open(files[0]).convert("RGB")))

        def make(map_id, g):
            return feed.saved_world(files, map_id, _calibration(g).template, band, hold=args.hold,
                                    schedule=service.SCHEDULE)

        def where():
            return geo, None
        print(f"perceiving {len(files)} saved frames of {geo.client[0]}x{geo.client[1]}, each {args.hold} in a row, "
              f"at {service.SAVED_ADDRESS} (commands reach it with {service.WHICH}=saved)")
    else:
        def make(map_id, g):
            return service.screen_world(map_id, title, _calibration(g).template, band, geo=g, log=_log)

        def where():
            return service.window_geometry(title)

        def glimpse():  # (the client at any size, for the size fix's and the pet's looks)
            from .perception import frames
            return frames.glimpse(title)
        telemetry.console_in_background()  # (its lines come from the frame loop: a disk that stalls holds up neither)
        path = telemetry.record_to("perceive", telemetry.FOLDER)
        gcstats.report_every(telemetry.emit, when=telemetry.to_file)
        publish = service.Publisher(band, log=_log)
        if not args.no_record:
            from .control.recording import Recording
            recording = Recording(title, log=lambda m: print(m, flush=True))
        from .control.lie_tracking import LieTracking
        from .control.violetta_live import Together, VioletaLive
        # (the mini-game's target, alarm up; failures also in telemetry) and the Violetta game's answers, its pass's OK
        tracking = Together(LieTracking(log=_log, title=title), VioletaLive(log=_log))
        print(f"perceiving the game for every command at {service.HZ:g} frames a second; telemetry: {path} (the "
              f"mini-map follows it); " + ("the rolling recording: not kept (--no-record)" if recording is None else
                                           "the rolling recording kept here") + "; Ctrl+C stops", flush=True)
    svc = service.Service(make, args.map if map_named else DEFAULT_MAP, where, map_named=map_named, log=_log, sddl=sddl,
                          address=service.pipe_address(on_saved), info=service.info_path(on_saved), publish=publish,
                          stuck_s=service.STUCK_S, glimpse=glimpse, recording=recording, lie_tracking=tracking)
    if (event := os.environ.get(service.STOP_EVENT_ENV)) is not None:
        try:
            service.stop_on_event(svc, int(event))
        except ValueError:
            _log(f"perception: {service.STOP_EVENT_ENV}={event!r} isn't a handle: it stops only as it would without it")
    try:
        svc.serve(time.monotonic() + args.minutes * 60 if args.minutes else None)
    except KeyboardInterrupt:
        pass
    print(f"perceived: {svc.status()}")
    return 0


# --- the rolling recording -------------------------------------------------------------------------------

def cmd_save_recent(args) -> int:
    """The running recorder's last --seconds saved to gamelab/lab/recent/<time>[-name]/ (frames, index, summary): it's
    asked through its inbox, and the folder is printed last. With --status, how the perception service's recording is
    doing (its status file: rolling.status_lines), nothing saved."""
    from .analysis import disk
    from .control import rolling
    if args.status:
        print("\n".join(rolling.status_lines()))
        return 0
    try:
        out = rolling.ask(args.seconds, args.name, png=args.png)
    except rolling.NotRunning as e:
        print(f"error: {e}")
        return 1
    if "error" in out:
        print(f"error: the recorder didn't save: {out['error']}")
        return 1
    gaps = ", ".join(f"{why} {s:g} s" for why, s in out["gaps"].items())
    window_size = "" if out["window"] is None else f", the window {out['window'][0]}x{out['window'][1]}"
    print(f"saved {out['seconds']:g} s: {out['frames']} frames ({disk.size(out['bytes'])}){window_size}"
          + (f"; no frame: {gaps}" if gaps else "") + f" (`sheet FOLDER`, `sheet FOLDER --video` to look at it)")
    print(out["folder"])
    return 0


# --- what gamelab keeps on disk --------------------------------------------------------------------------

def cmd_lab_usage(args) -> int:
    """What gamelab keeps under gamelab/lab, by kind. It deletes nothing, unless --prune-telemetry: then the
    telemetry a run starting now would delete (the oldest past 2 GB in all; none for its age)."""
    from .analysis import disk
    lab = paths.LAB
    if args.prune_telemetry:
        gone = telemetry.prune(lab / "telemetry")
        print(f"deleted {len(gone)} telemetry files ({disk.size(sum(b for _, b in gone))})")
    print("\n".join(disk.report(lab)))
    return 0


def cmd_coverage(args) -> int:
    """How often each move of the map's routes was planned, taken and missed, where she spent her time, and the
    moves never taken with their cost gap and why they lost (analysis/coverage.py): from saved harness runs and the
    live telemetry, with a picture of the map. Offline: no game, no keys."""
    from .analysis import coverage
    from .localization import mapdata
    from .sim import harness
    from .ui import render
    _ways(args)  # (what the navigator's choice would do on the runs' plans: coverage.drawn)
    model = mapdata.load(args.map)
    graph = coverage.Graph(model)
    sets = []
    for name in args.runs:
        try:
            runs = harness.load(name)
        except FileNotFoundError:
            print(f"{name}: no such saved run in {harness.FOLDER}: left out")
            continue
        if (other := {r.get("map", harness.FIRST_MAP) for r in runs} - {args.map}):
            print(f"{name}: its runs are on map {', '.join(map(str, sorted(other)))}, not {args.map}: left out")
            continue
        tallies = [r["coverage"] for r in runs if "coverage" in r]
        if not tallies:
            print(f"{name}: its runs keep no coverage (saved before the harness kept it): left out")
            continue
        first = runs[0]
        sets.append((f"harness {name} ({first['policy']}, preset {first['preset']}, {len(tallies)} seeds of "
                     f"{first['minutes']:g} min)", coverage.merge(tallies, graph)))
    if args.live or not args.runs:  # (but the simulator's files, and the key player's: no run's, and on no map)
        files = [p for p in sorted(paths.TELEMETRY.glob("*.jsonl"))
                 if "-sim-" not in p.name and not telemetry.player_file(p.name)]
        tallies = []
        for path in files:
            records = telemetry.read(path)
            session = next((r for r in records if r.get("topic") == "session"), {})
            if session.get("map", args.map) == args.map:  # (another map's moves aren't this one's)
                tallies.append(coverage.tally(records, graph))
        sets.append((f"live telemetry ({len(tallies)} files in {paths.TELEMETRY})", coverage.merge(tallies, graph)))
    if not sets:
        return 1
    lines = coverage.report(graph, sets)
    print("\n".join(lines))
    if args.text:
        Path(args.text).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"report: {args.text}")
    picture = Path(args.picture) if args.picture else _shot(f"coverage_{args.map}.png")
    for i, (name, t) in enumerate(sets):
        path = picture if i == 0 else picture.with_name(f"{picture.stem}-{i + 1}{picture.suffix}")
        Image.fromarray(render.coverage_picture(model, coverage.picture_rows(graph, t), title=name)).save(path)
        print(f"picture of {name}: {path}")
    return 0


def cmd_jitter(args) -> int:
    """Her jump attacks' jitter against what came of them, from telemetry (analysis/jumps.py: jitter_report): by base
    key (the soonest or the top's), jump kind and jitter bin, and whether the jitter predicts a hit. By default the
    live telemetry (but the simulator's, the perception service's and the key player's files: telemetry.player_file).
    Offline: no game, no keys."""
    from .analysis import jumps
    files = ([Path(f) for f in args.files] if args.files else
             [p for p in sorted(paths.TELEMETRY.glob("*.jsonl"))
              if "-sim-" not in p.name and "-perceive" not in p.name and not telemetry.player_file(p.name)])
    lines = jumps.jitter_report(files)
    print("\n".join(lines))
    if args.text:
        Path(args.text).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"report: {args.text}")
    return 0


def cmd_respawn(args) -> int:
    """Respawns, drop life and how full the platforms are, from telemetry (analysis/respawn.py): by default the
    live telemetry (but the simulator's files and the key player's: telemetry.player_file), against the map's own spawn
    fields. Offline: no game, no keys."""
    import json
    from .analysis import respawn
    from .attack import reach
    from .localization import mapdata
    from .localization.pose import Camera
    model = mapdata.load(args.map)
    corner, band = Camera(model.bounds).corner, (reach.LOOK_UP, reach.LOOK_DOWN)
    files = ([Path(f) for f in args.files] if args.files else
             [p for p in sorted(paths.TELEMETRY.glob("*.jsonl"))
              if "-sim-" not in p.name and not telemetry.player_file(p.name)])
    runs = respawn.Runs()
    for path in files:
        records = telemetry.read(path)
        session = next((r for r in records if r.get("topic") == "session"), {})
        if session.get("map", args.map) != args.map:
            continue
        wide = str(session.get("command", "")).removeprefix("probe-") in respawn.WIDE_PROBES
        runs.add(records, model, corner, band, probe_wide=wide)
    raw = json.loads((mapdata.CACHE / f"{args.map}.json").read_text(encoding="utf-8"))
    lines = respawn.report(runs, model, respawn.spawn_fields(raw["tree"]))
    print("\n".join(lines))
    if args.text:
        Path(args.text).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"report: {args.text}")
    return 0


def cmd_memory(args) -> int:
    """Her memory of the monsters (localization.memory) run again on a recorded run: what it would have held at each
    look, as 'memory' records in a copy of the run (`--out`, for `minimap --replay`), and how it went. Offline: no game,
    no keys."""
    import json
    from collections import Counter
    from .attack import reach
    from .localization import mapdata, memory
    records = telemetry.read(Path(args.file))
    session = next((r for r in records if r.get("topic") == "session"), {})
    model = mapdata.load(args.map or session.get("map") or DEFAULT_MAP)
    kept = memory.Memory(model)
    out = memory.replay(records, model, (reach.LOOK_UP, reach.LOOK_DOWN), memory=kept)
    mem = [r for r in out if r.get("topic") == "memory"]
    looks = sum(1 for r in records if r.get("topic") == "scene" and r.get("searched"))
    held = Counter()
    for r in mem:
        for e in r["list"]:
            if e["state"] == "seen":
                held["sure" if e["p"] >= memory.SURE else "unsure"] += 1
    n = max(1, len(mem))
    print(f"{args.file}: map {model.id}, {looks} looks searched for monsters, {len(mem)} 'memory' records")
    print(f"  monsters held a record: {held['sure'] / n:.2f} sure (p >= {memory.SURE}), {held['unsure'] / n:.2f} less")
    c = kept.counts
    print(f"  {c['new']} monsters seen, {c['killed']} killed by her, {c['gone']} forgotten by looks covering their "
          f"place, {c['aged']} by age")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        print(f"  written: {args.out} (python -m gamelab minimap --replay {args.out})")
    return 0


def _her_offline(records: list[dict], args):
    """Her stats for an offline command's positioning model (attack.danger.Her), and where they came from in words:
    the recorded run's own (its 'scene' records' hp_of and level_of: her HUD's numbers as perception read them then),
    else `--hp` and `--level`, else her stats file's as last read (behavior.bootstrap: said so, with when); her DEF her
    stats file's, else the prior. (None, why) if neither her max HP nor her level is known."""
    import json as _json
    from .attack import danger
    from .behavior import bootstrap
    hp = level = None
    for r in records:
        if r.get("topic") == "scene":
            hp = (r.get("hp_of") or [None, hp])[1]
            level = r.get("level_of", level)
    source = "the run's own (her HUD's, as perception read it then)"
    if hp is None or level is None:
        hp, level, source = getattr(args, "hp", None) or hp, getattr(args, "level", None) or level, "--hp / --level"
    kept, defence = {}, bootstrap.PLAN_DEF
    try:
        kept = _json.loads(paths.of().stats.read_text(encoding="utf-8"))
        defence = float(kept.get("defence", {}).get("best", defence))
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    if hp is None or level is None:
        hp, level = hp or kept.get("max_hp"), level or kept.get("level")
        at = kept.get("max_hp_at") or kept.get("at")
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(at)) if at else "?"
        source = f"her stats file's, as last read ({when}: {paths.of().stats})"
    if hp is None or level is None:
        return None, ("her max HP and level aren't known (no 'scene' record of the run has them, no --hp and --level, "
                      "none kept): give --hp and --level as her HUD shows them")
    return danger.Her(float(hp), float(level), defence), f"her max HP {hp}, level {level} ({source}), DEF {defence:g}"


def cmd_patrol(args) -> int:
    """Grinding's view of a map (behavior.patrol): its stops, the loop it would take and camping's best, before she has
    seen anything; with a recorded run (`file`), its looks run through her memory and the belief, and every `--every` s
    from where she was, the next stop grinding would have taken there and why. Offline: no game, no keys."""
    import re
    from collections import Counter
    from .behavior import patrol
    from .localization import mapdata, memory
    from .localization.players import Player
    from .motion.route import Planner
    from .attack import danger, reach
    from .perception.kinds import kind_of
    records = telemetry.read(Path(args.file)) if args.file else []
    session = next((r for r in records if r.get("topic") == "session"), {})
    model = mapdata.load(args.map or session.get("map") or DEFAULT_MAP)
    exp = {kind_of(n): e for n, e in model.mob_exp.items()}
    best = max(exp.values(), default=0)
    kinds = {k for k, e in exp.items() if e >= 0.25 * best} or None  # tour.WORTH's cut
    planner = Planner(model)
    her, said = _her_offline(records, args)  # the danger hook as grinding's (Hunter.danger: her stats as read)
    if her is None:
        print(said)
        return 2
    print(said)
    d = danger.of_map(model, her)
    p = patrol.Patrol(model, kinds, exp, travel=planner.arrive, danger=lambda pid, x: d.at(pid, x))
    print(f"{model.name}: {len(p.points)} spawn points of {sorted(kinds or ())}, {len(p.stops)} stops")
    for st in p.stops:
        reached = ", ".join(f"{p.points[q].kind} on {p.points[q].platform}" + ("" if c >= 1 else f" ({c:.0%})")
                            for q, c in st.cover)
        print(f"  stop {st.platform} at x {st.x:.0f}: {reached}")
    p.belief.t = 0.0
    p.replan(0.0, force=True)
    camp = p.camping(0.0)
    print(f"loop: {p.plan.text(p.platform_of)}; camping at {p.platform_of(camp.stops[0])}: {camp.rate * 60:.0f}")
    if not records:
        return 0
    kept, kills = memory.Memory(model), []
    kept.kills = lambda: kills
    kill_re = re.compile(r"^(?P<kind>\S+) down on platform (?P<platform>-?\d+)")
    band, last, start, why = (reach.LOOK_UP, reach.LOOK_DOWN), None, None, Counter()
    for r in records:
        topic = r.get("topic")
        if topic == "event" and r.get("kind") == "kill" and (m := kill_re.match(r.get("text", ""))):
            kills.append(memory._Kill(r["t"], m["kind"], int(m["platform"]), float(r.get("x") or 0.0)))
        if topic != "scene":
            continue
        t, her = r["t"], r.get("her") or {}
        start = t if start is None else start
        if not r.get("searched") or her.get("x") is None:
            continue
        players = [Player(q["id"], q["kind"], q["x"], q["y"], q.get("platform"), (0.0, 0.0), t, t)
                   for q in r.get("players", [])]
        sights = [memory._monster(m) for m in [*r.get("monsters", []), *r.get("swept", [])]]
        kept.update(t, sights, memory.cover_of_record(r, band), players)
        p.belief.update(t, kept, players)
        if her.get("platform") is None or (last is not None and t - last < args.every):
            continue
        last = t
        if (changed := p.replan(t)) is not None:
            print(f"{t - start:7.1f}  loop: {p.plan.text(p.platform_of)} ({changed})")
        j, info = p.choose(t, her["platform"], her["x"], current=p.stop_on(her["platform"]), peek=True)
        if j is not None:
            why[info["why"]] += 1
            print(f"{t - start:7.1f}  on {her['platform']} at x {her['x']:.0f}: next {patrol.choice_text(info)}")
    print(f"choices: {dict(why)}; a free point refilling at {1 - math.exp(-p.belief.rate * patrol.TICK_S):.0%} a tick "
          f"lately ({p.belief.refills} refills seen, {p.belief.watched_s:.0f} s of points seen free); others "
          f"take {({k: round(p.belief.take(k), 2) for k in sorted({q.kind for q in p.points})})}")
    return 0


# --- the command line ------------------------------------------------------------------------------------

class _Given(argparse.Action):
    """An option's value stored as `store` stores it, and its name kept in the namespace's `given` (a frozenset): for
    `tour`'s that have a value whether given or not (--map, --attack, --potion-hp), so `tour --loop` asks the agent's
    hunt for the ones given alone (_tour_loop)."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.given = getattr(namespace, "given", frozenset()) | {self.dest}


def attack_arg(s, action: type[argparse.Action] | str = "store") -> None:
    s.add_argument("--attack", choices=["choice", "skill", "regular"], default="choice", action=action,
                   help="which attack a throw is (behavior.attacks): choice (the default), Lucky Seven but the regular "
                        "attack to finish a monster and while her MP is under a cast; skill, Lucky Seven while she has "
                        "the MP for a cast; regular, the regular attack always (out of darts, behavior.darts, is "
                        "told by her Lucky Seven presses: not watched with regular)")
    s.add_argument("--skill", action="store_true", help="the same as --attack skill")


def safety_arg(s) -> None:
    """`--low-hp`: the safety stop's threshold (behavior.safety: 1 or under a share of her max HP, over 1 HP; None: her
    reserve, which the command line doesn't import: the elevated player builds this parser). Until 2026-10-26 `tour`'s
    stopped the fight and sent her to rest on the chair (30%), and `hunt`'s handed back at once (35%);
    until 2026-10-28 it was a share always, 65% by default."""
    s.add_argument("--low-hp", type=float, default=None,
                   help="the safety stop's threshold: her HP under it on two looks 0.25 s apart by her HP number "
                        "(0.6 s by her bar) ends the hunt, she goes to a safe place and you're paged; 1 or under, a "
                        "share of her max HP; over 1, HP (default: her "
                        "profile's hits of the map's largest touch, in HP: the thief 3 for now, the magician 3; with an "
                        "HP potion key of her own, five points under --potion-hp if lower; under one touch two looks in "
                        "a row stops it too). Without it, or with it in HP, nothing is hunted until her HUD's HP number "
                        "reads her max HP (5 s at most); a share hunts without it")


def _attack(args) -> str:
    """The attack mode `--attack` (or `--skill`) asks for."""
    return "skill" if getattr(args, "skill", False) else getattr(args, "attack", "regular")


def _ctl_parser(sub) -> None:
    """`ctl` and its verbs (gamelab.agent.ctl, which this module imports only as `ctl` runs: the elevated player's
    parser loads none of it)."""
    s = sub.add_parser("ctl", help="the agent's commands over its control pipe, from any of your processes, "
                                   "unelevated (gamelab.agent.ctl): status, hunt, stop, park, guard, resume; start "
                                   "(its logon task) and check (what an unelevated process may open)")
    verbs = s.add_subparsers(dest="verb", required=True)
    v = verbs.add_parser("status", help="how the agent is: its state, its hunt, her last park, its children")
    v.add_argument("--json", action="store_true", help="its status as JSON")
    v = verbs.add_parser("hunt", help="a hunt session by `tour --loop`'s flags over lab/settings.toml's [hunt]")
    v.add_argument("--minutes", type=float, help="how long, wall clock (a Lie Detector's wait counted); default: "
                                                 "[hunt] minutes (0 there: until stopped)")
    v.add_argument("--map", type=int, help="the map (default: the agent's)")
    mode = v.add_mutually_exclusive_group()
    mode.add_argument("--grind", dest="camp", action="store_false", default=False,
                      help="go round the map in a loop of stops (the default)")
    mode.add_argument("--camp", dest="camp", action="store_true", help="hunt one ground at a time instead")
    v.add_argument("--attack", choices=["choice", "skill", "regular"], help="which attack a throw is (default: [hunt] "
                                                                            "attack)")
    v.add_argument("--skill", action="store_true", help="the same as --attack skill")
    v.add_argument("--low-hp", type=float, help="the safety stop's threshold (default: [hunt] low_hp, 0 there her "
                                                "reserve)")
    v.add_argument("--potion-hp", type=float, help="drink an HP potion below this while fighting (default 0.45)")
    v.add_argument("--seed", type=int, help="random seed for the order and the route choices (default: random)")
    v.add_argument("--ways", type=int, metavar="N", help="each trip chooses among the N best distinct ways")
    v.add_argument("--ground-tie", type=float, metavar="F", help="with --camp: grounds within this share of the "
                                                                 "best's score go by the one left longest ago")
    v.add_argument("--kinds", help="only these monsters, e.g. slime,pig")
    v.add_argument("--no-resume", action="store_true", help="no resume after a Lie Detector")
    v.add_argument("--wait", action="store_true", help="follow it to its end, and exit as `tour --loop` did (0; 3 "
                                                       "after a Lie Detector that ended it; a stop's own code)")
    v = verbs.add_parser("stop", help="the hunt stops and she parks (with none, she parks; parking or retreating, she "
                                      "stops where she is); 0 once she's there or with no park made now (waiting: a "
                                      "park wanted; halted), else 1")
    v.add_argument("--now", action="store_true", help="the hard stop: every plan cut at once, she goes nowhere, the "
                                                      "key player held: nothing is sent until `ctl resume`")
    v.add_argument("--quit", action="store_true", help="she parks first, then the agent ends: the agent brings the "
                                                       "game to the front itself now and parks her, hands off "
                                                       "meanwhile (the game in front already, or touched before she "
                                                       "parks: once nobody has used the keyboard or mouse for 10 s, "
                                                       "while they're in use it waits, 30 s at most; at the wrong "
                                                       "resolution, the client windowed at 1920x1080 or at another "
                                                       "size Alt+Enter twice comes back to, it ends at once, hunting "
                                                       "too, not parked, saying so: set it to 1366x768 in the game's "
                                                       "options; full screen or windowed at another size "
                                                       "with the window fix off or given up, it doesn't bring the "
                                                       "game forward: set it back to 1366x768 at the game and bring "
                                                       "it to the front yourself, `ctl status` saying what her park "
                                                       "waits on); hunting, her "
                                                       "hunt's stop parks her at its next look with the game in "
                                                       "front; a hunt's start under way brings the game forward at "
                                                       "once, and she parks at its first look); where the "
                                                       "guard knows she's parked already, by this agent's last park "
                                                       "and nobody touching the game since (the switch to this "
                                                       "console by hand counts: a click on it, a mouse move with the "
                                                       "game in front, Alt+Tab), none, at once, 0; a Lie Detector "
                                                       "meanwhile is waited out till its pass dialog is closed "
                                                       "(answer the test, close the dialog or leave it for the "
                                                       "agent's click; the game behind, the agent brings it to the "
                                                       "front at once to see that, not at such a size), then, where "
                                                       "a park is wanted "
                                                       "after it, she parks once nobody has used the keyboard or "
                                                       "mouse for 10 s, within 30 s of the dialog's close; not "
                                                       "parked: said with why, paged, 1; no game running: 0 (with "
                                                       "--now, no park)")
    v.add_argument("--no-wait", action="store_true", help="asked, its reply not waited for (with --now, 2 s all the "
                                                          "same: past them it's done here, as `stop-player` does)")
    v = verbs.add_parser("park", help="she parks now (or once the game is back or the Lie Detector's pass dialog is "
                                      "closed)")
    v.add_argument("--no-wait", action="store_true", help="asked, its reply not waited for")
    v = verbs.add_parser("guard", help="the guard's mode (lab/settings.toml [guard] mode): off, alert (a push, no "
                                       "moves) or on; no word: how it is. With no agent, set for its next start")
    v.add_argument("mode", nargs="?", choices=["off", "alert", "on"])
    v = verbs.add_parser("resume", help="out of a hard stop (the key player started again), an error's halt, or the "
                                        "Truth Booth's once its alarm is cleared")
    v.add_argument("--map", type=int, help="the map she's on (after the Truth Booth: she may be on another)")
    verbs.add_parser("start", help="the agent started through its logon task (no prompt), then waited for")
    verbs.add_parser("check", help="what an unelevated process may open: the control pipe, the agent's mutex, "
                                   "perceive's pipe and mutex, a look frame out of its ring (sends no key)")
    s.set_defaults(func=cmd_ctl)


def _forwarded(args) -> bool:
    """Whether the command `args` parsed is the agent's, asked of it (`tour --loop`: `ctl hunt --wait`, _tour_loop):
    it sends nothing of its own."""
    return args.cmd == "tour" and bool(getattr(args, "loop", False))


def _drives_game(args) -> bool:
    """Whether the command `args` parsed drives the game: sends it input or brings its window forward. While the agent
    runs it alone sends plans, so such a command is refused then (`_agent_refusal`, owner question 46). GAME_COMMANDS,
    but `hunt look` (a viewer), `hunt shots` (offline) and `tour --loop` (the agent's hunt: `_forwarded`); `keys
    --read` and `stats --read`, each opening a window of the game's. Not: `stop` and `guard` (`ctl stop`'s and `ctl
    guard`'s aliases), `stop-player` (the hard stop while the agent runs), `run`, `ctl`, `clear-alarm`, the viewers
    (`map`, `watch`, `minimap`, `web`, `spot`), the perception service (its own mutex keeps one), and the offline
    tools, `stats --calibrate` (a saved frame) and `bench-look --live` (it times a look, never bringing the game
    forward) among them."""
    cmd = args.cmd
    if cmd == "hunt":
        return getattr(args, "mode", None) not in ("look", "shots")
    if _forwarded(args):
        return False
    if cmd in GAME_COMMANDS:
        return True
    return cmd in ("keys", "stats") and bool(getattr(args, "read", False))


def _agent_pid() -> int | None:
    """The running agent's pid, as its crash marker says it (lab/session.json; None: not read)."""
    try:
        pid = json.loads(paths.SESSION.read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError, AttributeError):
        return None
    return pid if isinstance(pid, int) else None


def _agent_refusal(args) -> str | None:
    """Why the command `args` is refused while the agent runs (`main`: owner question 46, the agent's AgentHold not
    taken), or None: one that drives the game (`_drives_game`) while the agent runs, unless it's one of the agent's
    own children (its key player: winsec.agent_child, by lab/session.json's pid)."""
    if not _drives_game(args) or not winsec.agent_running() or winsec.agent_child(paths.SESSION):
        return None
    pid = _agent_pid()
    return (f"refused: the agent runs{f' (pid {pid})' if pid else ''} and alone sends plans: use `python -m gamelab "
            "ctl`, or `ctl stop --quit` first")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m gamelab", description="Drive the real game with exact key timelines and measure what happened.")
    p.add_argument("--character", metavar="ID", help="the character this command plays (thief, magician, or a "
                   "config.toml [characters.<id>]'s): before GAMELAB_CHARACTER, `character use` and [characters] "
                   "default; the thief by default")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("player", help="run the key player (use --elevate: the game runs as admin)")
    s.add_argument("--elevate", action="store_true", help="start it as administrator via a UAC prompt")
    s.set_defaults(func=cmd_player)
    s = sub.add_parser("run", help="the agent: perceive, the key player and the viewer as its children, kept running, "
                                   "and her hunts, parks and care between hunts (gamelab.agent); started elevated "
                                   "through the logon task (no prompt) or one UAC prompt, then it runs on its own "
                                   "(lab/agent.log)")
    s.add_argument("--foreground", action="store_true", help="run it in this process, which must be elevated (the "
                                                             "logon task's and the UAC relaunch's way); Ctrl+C stops it")
    s.add_argument("--no-controller", action="store_true", help="its children alone: nothing it does sends a plan")
    s.add_argument("--map", type=int, help="the map between hunts and perceive's (default: lab/settings.toml's [hunt] "
                                           "map, else the last hunt's)")
    s.add_argument("--hunt", type=float, metavar="MINUTES", help="a hunt of this many minutes (0: until stopped) as "
                                                                 "soon as it's idle")
    s.add_argument("--guard", choices=["off", "alert", "on"], help="the guard's mode for this run alone (default: "
                                                                    "lab/settings.toml's [guard] mode)")
    s.add_argument("--install-task", action="store_true", help="register the logon task gamelab/agent (30 s after "
                                                               "logon, elevated, no prompt; one prompt now)")
    s.add_argument("--remove-task", action="store_true", help="delete the logon task")
    s.add_argument("--restart", action="store_true", help="the agent running ended first, at once, with no park of "
                                                          "its own and no wait for the game (a park or retreat "
                                                          "moving her finishes first, and a Lie Detector under way "
                                                          "is waited out till its pass dialog is closed: answer the "
                                                          "test, close the dialog or leave it for the agent's "
                                                          "click, the game behind brought to the front by the "
                                                          "agent to see that once nobody has used the keyboard or "
                                                          "mouse for 10 s, but not at the wrong resolution, "
                                                          "windowed at 1920x1080 or at another size Alt+Enter "
                                                          "twice comes back to, nor full screen or windowed at "
                                                          "another size with the window fix off or given up): the "
                                                          "park it wants passes to the new "
                                                          "agent, whose guard parks her once the game is in front "
                                                          "and nobody plays her, nobody paged (at the wrong "
                                                          "resolution, its reply says so); where the new agent "
                                                          "won't take it over (another map than the one she's on, "
                                                          "or its guard off or on alert only, by --map, --guard, "
                                                          "--no-controller or lab/settings.toml; or another "
                                                          "`run --restart` asked meanwhile won't), the agent "
                                                          "running parks her first as `ctl stop --quit` does (the "
                                                          "game brought to the front at once: hands off; at the "
                                                          "wrong resolution answered at once, not parked; full "
                                                          "screen or windowed at another size with the window fix "
                                                          "off or given up, set it back to 1366x768 at the game and "
                                                          "bring it to the front yourself; hunting, "
                                                          "her hunt's stop's at its next look; not parked in 30 s, "
                                                          "said and paged), then ends (none where the "
                                                          "guard knows she's parked already, by its last park and "
                                                          "nobody touching the game since: the switch to this "
                                                          "console by hand counts); then started again once it has "
                                                          "ended; refused, the agent running kept, while "
                                                          "lab/settings.toml or who plays can't be taken (mend it "
                                                          "first), and with --foreground in a console that isn't "
                                                          "elevated")
    s.set_defaults(func=cmd_run)
    _ctl_parser(sub)
    sub.add_parser("stop", help="`ctl stop`: the agent's hunt stops (no attack after it) and she parks on a safe place "
                                "of the map she's on, and it says where; with no hunt running, she parks (parking or "
                                "retreating, she stops where she is); 0 once she's there or with no park made now "
                                "(waiting: a park wanted; halted), else 1").set_defaults(func=cmd_stop)
    s = sub.add_parser("guard", help="`ctl guard`: the agent's guard's mode (lab/settings.toml [guard] mode; it parks "
                                     "her while no hunt runs, behavior.guard): off, alert (the push and no moves) or "
                                     "on; no word: how it is. With no agent, set for its next start")
    s.add_argument("mode", nargs="?", choices=["off", "alert", "on"])
    s.set_defaults(func=cmd_guard)
    sub.add_parser("stop-player", help="stop the player").set_defaults(func=cmd_stop_player)
    sub.add_parser("clear-alarm", help="after a Lie Detector that sent her to the Truth Booth (an answered one's alarm "
                                       "the player clears itself), or one still up as the agent ended (its key player "
                                       "stopped with it, and none started again clears it: the next start halts on "
                                       "it, watching nothing, till this), once its recording has ended: let gamelab "
                                       "run again (the player started again after it: the agent's Keeper, or `player "
                                       "--elevate`)").set_defaults(func=cmd_clear_alarm)
    s = sub.add_parser("notify", help="the Lie Detector sent to your phone (control.notify): a critical alert through "
                                      "Bark, a text through your mail; with no option, says what's set up")
    s.add_argument("--setup-sms", metavar="ADDRESS", help="a text to ADDRESS (a carrier's email-to-text address) at a "
                                                           "Lie Detector's first sight and the Truth Booth's, mailed "
                                                           "through your account in lab/smtp.json (you fill its login)")
    s.add_argument("--test-sms", action="store_true", help="send one text through lab/smtp.json")
    s.add_argument("--setup-bark", metavar="KEY", help="critical alerts to the iPhone's Bark app (its device key, the "
                                                         "part after https://api.day.app/ in the app), kept in "
                                                         "lab/bark.json")
    s.add_argument("--test-bark", action="store_true", help="send one critical alert through lab/bark.json")
    s.set_defaults(func=cmd_notify)
    s = sub.add_parser("character", help="who plays: her profiles, the one a command plays and why; `use ID` plays ID "
                                         "when nothing names another (lab/settings.toml [hunt] character); `check`: "
                                         "her bottom bar (not read yet). Offline: no game, no keys")
    s.add_argument("action", nargs="?", choices=["use", "check"])
    s.add_argument("id", nargs="?", help="with `use`: the character (thief, magician, or a [characters.<id>]'s)")
    s.set_defaults(func=cmd_character)
    s = sub.add_parser("stats", help="her stats as perception has them (behavior.bootstrap): her DEF (her stat "
                                     "window's, else fitted to her touches) and her max HP and level as last read; "
                                     "--frame reads her W.DEF off a saved frame with her stat window's DETAIL open "
                                     "(offline); --read opens it live (her stats key, a click on DETAIL, her stats key "
                                     "or Esc to close: nothing that attacks or moves her), --read --record the "
                                     "calibrating capture; --calibrate FRAME sets the reader up from a saved live frame")
    s.add_argument("--frame", help="a saved frame (PNG, 1366x768) with her stat window's Detail panel open")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--read", action="store_true", help="live: open her stat window, read it, close it (a hunt's flow; "
                                                       "the reader calibrated first by --record)")
    s.add_argument("--record", action="store_true", help="with --read: the calibrating capture, recorded at 15 frames "
                                                         "a second into lab/shots/statwindow-<time>; saves "
                                                         "lab/stat_window.json once it's seen open and closed")
    s.add_argument("--no-click", action="store_true", help="with --read --record: no click on DETAIL (her W.DEF isn't "
                                                           "read then)")
    s.add_argument("--anywhere", action="store_true", help="with --read: no quiet moment waited for (you're watching)")
    s.add_argument("--calibrate", metavar="FRAME", help="a saved live frame (PNG, 1366x768) with the window open: "
                                                        "the reader set up from it (offline)")
    s.add_argument("--before", metavar="FRAME", help="with --calibrate: a frame from just before it opened")
    s.add_argument("--box", nargs="+", metavar="X0,Y0,X1,Y1", help="with --calibrate: where the window's panels are "
                                                                   "(client px), not found by --before")
    s.set_defaults(func=cmd_stats)
    s = sub.add_parser("spot", help="check the game (or an image) for the Lie Detector; sends no keys")
    s.add_argument("--image", help="check this screenshot instead of the game")
    s.set_defaults(func=cmd_spot)

    s = sub.add_parser("lie-target", help="the Lie Detector target tracker on recorded alarm clips, scored against the "
                       "approved reference tracks (perception.lie_target); sends no keys")
    s.add_argument("clips", nargs="*", help="clip keys (YYYYmmdd-HHMMSS); default: every clip with a reference")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_lie_target)

    s = sub.add_parser("calibrate", help="find her on screen and save her name tag template")
    s.add_argument("--tag", help="name tag centre X,Y in client pixels, if it isn't found automatically")
    s.add_argument("--fresh", action="store_true", help="rebuild the name tag template (stand clear of ropes)")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("window", help="resize the game's client area to 1366x768 (the game's native resolution: "
                                      "pixel for pixel; no other size is used live), through the player; sends no "
                                      "keys. --recover: set a client of another size (or the game drawing off it) back "
                                      "to 1366x768 with Alt+Enter twice (full screen and back), as the commands that "
                                      "act do; none at the wrong resolution (windowed at 1920x1080: set it to 1366x768 "
                                      "in the game's options), as none of theirs goes there")
    s.add_argument("size", nargs="?", choices=["1366x768"])
    s.add_argument("--recover", action="store_true", help="Alt+Enter twice, through the player, if the client isn't "
                   "1366x768 or the game draws off it; says the size before and after (the game switches to full "
                   "screen and back: only with someone at the PC); none at the wrong resolution, windowed at "
                   "1920x1080, which it says (set it in the game's options), and a try that comes back windowed at "
                   "another size says that's the game's resolution")
    s.add_argument("--force", action="store_true", help="with --recover: switch even if the client is right "
                   "already, or at the wrong resolution, to try it")
    s.set_defaults(func=cmd_window)

    s = sub.add_parser("snap", help="save a screenshot of the game to gamelab/lab/shots/snap.png")
    s.add_argument("--scale", type=int, default=2)
    s.set_defaults(func=cmd_snap)

    s = sub.add_parser("act", help="run explore steps (keys, waits, mouse moves), then screenshot",
                       description=parse_steps.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument("steps", nargs="+", help="e.g.  right*800  alt  500  up*1500  @960,540  \\\\")
    s.add_argument("--name", default="act", help="file name for the screenshot / recording")
    s.add_argument("--settle", type=int, default=400, help="ms to wait after the last step before the screenshot")
    s.add_argument("--scale", type=int, default=2, help="screenshot downscale")
    s.add_argument("--record", action="store_true", help="also record her at 30 fps and save a contact sheet")
    s.add_argument("--every", type=int, default=3, help="contact sheet: keep every Nth frame")
    s.set_defaults(func=cmd_act)

    from maplehelper.actions import ACTIONS
    s = sub.add_parser("do", help="run a maplehelper.actions move in the game (walk, climb_rope, pick_up, ...)")
    s.add_argument("action", choices=sorted(ACTIONS))
    s.add_argument("args", nargs="*", help="e.g.  walk right 200   climb_rope 300   pick_up 2   stand_up")
    s.add_argument("--facing", choices=[LEFT, RIGHT], default=RIGHT, help="which way she faces now (stand_up)")
    s.add_argument("--name", default="do", help="recording / screenshot name")
    s.add_argument("--every", type=int, default=4)
    s.set_defaults(func=cmd_do)

    s = sub.add_parser("hunt", help="hunting objectives that run on their own (see gamelab/behavior/hunter.py)")
    s.add_argument("mode", choices=["look", "kill", "clear", "shots"],
                   help="look: what she sees now; kill: one monster; clear: everything in reach, nearest "
                        "first; shots: hits and misses so far, by target height (sends no keys)")
    s.add_argument("--kinds", help="only these monsters, e.g. slime,pig")
    s.add_argument("--near", type=float, help="kill: the target closest to this many map units from her (+ = right)")
    s.add_argument("--ground", help="clear: only monsters on these platforms (and any on hers), e.g. 17,18")
    s.add_argument("--kills", type=int, default=6, help="clear: stop after this many kills")
    s.add_argument("--seconds", type=float, default=120, help="stop after this long")
    s.add_argument("--every", type=float, help="look: a look every this many seconds for --seconds, her place in a "
                                               "line each (what looks make of the window moved or resized meanwhile)")
    attack_arg(s)
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--potion-hp", type=float, default=0.5, help="drink an HP potion below this HP fraction")
    safety_arg(s)
    s.set_defaults(func=cmd_hunt)

    s = sub.add_parser("map", help="the map's platforms and where she is on them (sends no keys)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP, help="map id (default: Thicket Around the Beach II)")
    s.add_argument("--offline", action="store_true", help="don't look at the game, just draw the map")
    s.set_defaults(func=cmd_map)

    s = sub.add_parser("nav", help="go to a platform: plan a route (ropes, jumps, drops) and follow it")
    s.add_argument("platform", type=int, nargs="?", help="platform id (see `map`); none with --walk")
    s.add_argument("--walk", type=float, metavar="MINUTES",
                   help="movement only: random trips for MINUTES in one navigator (behavior.walk: the QA walk), the "
                        "rolling recording saved every 270 s, then she parks (behavior.retreat.park: the safe place "
                        "of the map she's on, chosen from the live scene)")
    s.add_argument("--seed", type=int, help="--walk's random seed for its trips and their route choices")
    s.add_argument("--x", type=float, help="and walk to this map x on it")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--seconds", type=float, default=180)
    s.add_argument("--fight", action="store_true", help="shoot monsters on the way instead of avoiding them")
    s.add_argument("--avoid", action="append", default=[], metavar="KIND",
                   help="a kind of move (climb, rope_jump, jump, ...) the route takes only if nothing else gets there: "
                        "from 23, `nav 17 --avoid climb` goes by the two rope hops")
    s.add_argument("--ways", type=int, metavar="N",
                   help="each trip chooses among the N best distinct ways by their times (route.ROUTES; default 1: "
                        "the quickest, varied by the moves' random weights; README: Route diversity)")
    s.set_defaults(func=cmd_nav)

    s = sub.add_parser("tour", help="hunt the map: sweep the platforms worth hunting (nearest next, varied a "
                                      "little), clear each, collect the drops, then stand by on a safe platform")
    attack_arg(s, _Given)
    s.add_argument("--stops", type=int, default=None,
                   help="how many hunting platforms to visit (default: every one worth it)")
    s.add_argument("--kills", type=int, default=5, help="kills per stop")
    s.add_argument("--seconds", type=float, default=90, help="time per stop")
    s.add_argument("--kinds", help="only these monsters, e.g. slime,pig")
    s.add_argument("--seed", type=int, help="random seed for the order and the route choices (default: random)")
    s.add_argument("--potion-hp", type=float, default=0.45, action=_Given,
                   help="drink an HP potion below this while fighting")
    safety_arg(s)
    s.add_argument("--loop", action="store_true",
                   help="the hunt loop instead of the sweep's stops (gamelab/docs/hunt-modes.md), the agent's: `ctl "
                        "hunt --wait` with the flags given (none given: lab/settings.toml's [hunt], but --minutes), "
                        "its hunt ended with this command (Ctrl+C or its console closed: she stays where she is; "
                        "running, no park of the agent's own, a park wanted, the guard's, which makes it once nobody "
                        "plays her, unless it's off or on alert only; not started yet, withdrawn, nothing wanted; a "
                        "kill ends nothing: `ctl stop` does); the agent must run (`python -m gamelab run`), as the one "
                        "--character names")
    s.add_argument("--minutes", type=float, default=TOUR_LOOP_MINUTES,
                   help=f"with --loop: how long to hunt, wall clock, then she parks (default {TOUR_LOOP_MINUTES:g})")
    # Grinding is the default since 2026-10-27 (the user: "Yes make that the default"; live it made 318-408 EXP a
    # minute on Tree Dungeon on 2026-10-26, camping 283 and 340 on 10-24 and 10-25); --grind is still taken.
    mode = s.add_mutually_exclusive_group()
    mode.add_argument("--grind", dest="grind", action="store_true", default=True,
                      help="with --loop (the default): go round the map in a loop of stops chosen by EXP a minute, "
                           "shooting what comes into reach on the way (behavior.grind; README: Grinding)")
    mode.add_argument("--camp", dest="grind", action="store_false",
                      help="with --loop: hunt one ground at a time instead, waiting there for its respawns and "
                           "leaving by its rate (behavior.hunt; gamelab/docs/hunt-modes.md)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP, action=_Given,
                   help="the map (default: Thicket Around the Beach II; with --loop, the agent's)")
    s.add_argument("--ways", type=int, metavar="N",
                   help="each trip chooses among the N best distinct ways by their times (route.ROUTES; default 1: "
                        "the quickest, varied by the moves' random weights; README: Route diversity)")
    s.add_argument("--ground-tie", type=float, metavar="F",
                   help="with --loop --camp: of the grounds within this share of the best's score, the one she left "
                        "longest ago goes next (hunt.GROUND_TIE; default 0: the best; README: Route diversity)")
    s.set_defaults(func=cmd_tour)

    s = sub.add_parser("keys", help="the game's KEY BINDINGS window read: which key Attack (her regular attack) is on; "
                                    "--frame PNG reads a saved frame (nothing sent), --read opens it live with the "
                                    "backslash and closes it with Esc (nothing else sent)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--read", action="store_true", help="live: open the window (\\), read it, close it (Esc)")
    s.add_argument("--record", action="store_true", help="with --read: record its opening and closing (15 frames a "
                                                          "second) into lab/shots/keybindings-<time>")
    s.add_argument("--frame", nargs="+", help="saved frames (PNG, 1366x768) to read instead: nothing sent")
    s.add_argument("--forget", action="store_true", help="drop the key bindings last read (lab/keybindings-<her>.json): "
                                                          "config.toml's [keys] from the next start")
    s.set_defaults(func=cmd_keys)

    s = sub.add_parser("perceive", help="the perception service: the game looked at every frame at all times, for "
                                        "every command and the mini-map; one at a time, never sends keys or brings "
                                        "the game forward")
    s.add_argument("--map", type=int, help=f"the map it looks at until a command names another (none: {DEFAULT_MAP}, "
                                           "which lab/perceive.json says wasn't named: no hunt takes it for hers)")
    s.add_argument("--frames", help="a folder of saved frames (PNG, the game's whole client area, all of one size) "
                                    "looked at instead of the game, round and round (offline)")
    s.add_argument("--hold", type=int, default=30, help="--frames: each looked at this many times in a row")
    s.add_argument("--minutes", type=float, default=0, help="stop after this long (default: Ctrl+C)")
    s.add_argument("--no-record", action="store_true", help="without the rolling recording (then nothing records: "
                                                            "no alarm clip, no save-recent)")
    s.set_defaults(func=cmd_perceive)

    s = sub.add_parser("watch", help="look at the game every frame with no command running (her place, the monsters "
                                     "followed, deaths and who killed them), for the mini-map; never sends keys or "
                                     "brings the game forward")
    s.add_argument("--hz", type=float, default=15.0, help="(none now: the perception service's rate is its own)")
    s.add_argument("--minutes", type=float, default=0, help="stop after this long (default: Ctrl+C)")
    s.add_argument("--lie-detector", action="store_true",
                   help="also check the screen for the Lie Detector and page whoever is at the PC")
    s.add_argument("--heading", action="store_true",
                   help="also read which way she faces off every frame and say each change (turn her and watch)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.set_defaults(func=cmd_watch)

    def map_args(s, web_only: bool) -> None:
        """The mini-map's options (`minimap`, and `web`, which is `minimap --web-only`)."""
        s.add_argument("--replay", help="a telemetry file (lab/telemetry/*.jsonl) or an older sweep track (.json)")
        s.add_argument("--speed", type=float, default=1.0, help="replay speed")
        s.add_argument("--plan", type=int, nargs=2, metavar=("SRC", "DST"), help="show the route between two platforms")
        s.add_argument("--x", type=float, help="--plan: start at this map x on SRC")
        s.add_argument("--map", type=int, default=DEFAULT_MAP)
        if not web_only:
            which = s.add_mutually_exclusive_group()
            which.add_argument("--window-only", action="store_true", help="just the window on this computer")
            which.add_argument("--web-only", action="store_true", help="just the web page (no window)")
            s.add_argument("--width", type=int, default=760, help="the window's width in px")
        s.add_argument("--web-width" if not web_only else "--width", dest="web_width", type=int, default=900,
                       help="the web page's map picture width in px")
        s.add_argument("--port", type=int, default=8765, help="the web page's port")
        s.add_argument("--host", default="0.0.0.0",
                       help="the address the web page is served on: 0.0.0.0 (the default) for a phone on the network, "
                            "127.0.0.1 for this computer only")
        s.set_defaults(func=cmd_minimap)
        if web_only:
            s.set_defaults(web_only=True, window_only=False)

    s = sub.add_parser("minimap", help="the live mini-map: a window beside the game and the same as a web page for a "
                                         "phone (--window-only, --web-only); or --replay a recorded run, --plan a "
                                         "route; sends no keys")
    map_args(s, web_only=False)
    s = sub.add_parser("web", help="the mini-map as a web page only (minimap --web-only); sends no keys")
    map_args(s, web_only=True)

    s = sub.add_parser("sim", help="run a scenario offline on the simulator, recorded for the mini-map (no game)")
    s.add_argument("scenario", help="a scenario name, or `list`")
    s.add_argument("--speed", type=float, default=0,
                   help="also play it in real time, this many times faster (0: as fast as it computes)")
    s.set_defaults(func=cmd_sim)

    s = sub.add_parser("lock", help="measure how long an attack blocks the next jump")
    s.add_argument("action", choices=["attack", "lucky_seven"])
    s.add_argument("delays", type=int, nargs="+", help="ms after the attack key to press jump")
    s.set_defaults(func=cmd_lock)

    s = sub.add_parser("combo", help="play a combo as the helper would and check jumps and throws")
    s.add_argument("name", choices=[c.name for c in COMBOS])
    s.add_argument("--runs", type=int, default=1)
    s.add_argument("--chain", type=int, default=1, help="back-to-back copies per run, like a queued press")
    s.add_argument("--regular-attack", action="store_true", help="throw with the plain attack key (no MP)")
    s.set_defaults(func=cmd_combo)

    s = sub.add_parser("sheet", help="contact sheet of a recording: one saved by name, or a folder of JPEG frames "
                                     "with an index (save-recent's, its `before` part, a Lie Detector's), saved in it; "
                                     "--video: the folder as an mp4 instead")
    s.add_argument("recording", help="a recording's name, or a folder")
    s.add_argument("--start", type=float, default=-1e9, help="from this far in: ms (a folder's: s)")
    s.add_argument("--end", type=float, default=1e9, help="to this far in: ms (a folder's: s)")
    s.add_argument("--every", type=int, help="every so many frames (default 3; a folder's 10: a second's)")
    s.add_argument("--cols", type=int, default=8)
    s.add_argument("--shrink", type=int, help="a folder's frames this many times smaller (default 4)")
    s.add_argument("--video", action="store_true", help="a folder: an mp4 playing in real time, its gaps shown")
    s.add_argument("--around-her", action="store_true", help="zoom in on her instead of the whole crop")
    s.set_defaults(func=cmd_sheet)

    s = sub.add_parser("track", help="print her path through a recording (position, height, world x)")
    s.add_argument("recording")
    s.add_argument("--every", type=int, default=3)
    s.set_defaults(func=cmd_track)

    s = sub.add_parser("check", help="key send lag and game frame pacing of a recording")
    s.add_argument("recording")
    s.set_defaults(func=cmd_check)

    sub.add_parser("list", help="list saved recordings").set_defaults(func=cmd_list)

    s = sub.add_parser("bench-look", help="time each stage of a look on saved frames, or --live on the game as "
                                          "it is (refuses unless it's in front; never brings it forward); no keys")
    s.add_argument("files", nargs="*", help="saved screenshots, 1920x1080 or 1366x768, all of one size (default: the "
                                            "1920x1080 ones listed in analysis/bench.py, from gamelab/lab)")
    s.add_argument("--shrink", metavar="WxH", help="shrink the frames to this client size first (1366x768: the same "
                                                   "scenes at the game's own size)")
    s.add_argument("--look-scale", type=int, choices=(1, 2), help="looks at full (1) or half (2) size (default: as "
                                                                  "screen.LOOK_SCALES says for the frames' size)")
    s.add_argument("--reps", type=int, default=5, help="looks at each saved frame")
    s.add_argument("--live", action="store_true", help="look at the game on screen instead (it must be in front)")
    s.add_argument("--n", type=int, default=100, help="--live: how many captures")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--capture", choices=("dxgi", "mss"), help="--live: capture this way (default: config.toml)")
    s.set_defaults(func=cmd_bench_look)
    s = sub.add_parser("bench-capture", help="time a look's capture and a glance's through DXGI and mss on the "
                                             "game as it is on screen; never brings it forward; no keys")
    s.add_argument("--n", type=int, default=100, help="rounds")
    s.set_defaults(func=cmd_bench_capture)
    s = sub.add_parser("bench-paste", help="a map's monsters (those with a colour gate) and the drops drawn onto "
                                           "frames of the game at 1366x768 as the game draws them, looked for at "
                                           "that size and stretched to 1920x1080 (offline; no game, no keys)")
    s.add_argument("files", nargs="*", help="frames of the game at 1366x768 to draw on (default: "
                                            "tests/fixtures/native)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP, help="whose monsters (default: the first map's)")
    s.add_argument("--each", type=int, default=2, help="times each picture is drawn (monsters: each way)")
    s.add_argument("--seed", type=int, default=0, help="where they're drawn")
    s.add_argument("--full-step-1", action="store_true", help="also search with step 1 at full size at 1366x768")
    s.set_defaults(func=cmd_bench_paste)
    s = sub.add_parser("learn-colours", help="a map's background colours from saved frames of it, for the colour "
                                             "gates of its monsters without a hand-made one (offline; no game, no "
                                             "keys)")
    s.add_argument("files", nargs="+", help="saved frames of the map (full-size screenshots of the game window, any "
                                            "size), or folders of them")
    s.add_argument("--map", type=int, required=True, help="the map's id")
    s.add_argument("--rounds", type=int, default=2, help="times the monsters are found and cut out "
                                                         "(sprites.CUT_ROUNDS)")
    s.add_argument("--out", help="the folder to keep it in (default: gamelab/assets/backgrounds)")
    s.set_defaults(func=cmd_learn_colours)
    s = sub.add_parser("bodies", help="where the monster detector puts monsters' feet on saved screenshots, and "
                                      "their x from frame to frame on recordings (offline; no game, no keys)")
    s.add_argument("files", nargs="*", help="saved screenshots, 1920x1080 or 1366x768, all of one size (default: "
                                            "bench-look's, from gamelab/lab)")
    s.add_argument("--recordings", nargs="*", help="recordings (names in gamelab/lab/recordings, or .npz files) "
                                                   f"with the camera still (default: {', '.join(BODY_RECORDINGS)})")
    s.add_argument("--tracks", nargs="+", help="instead: telemetry files of `watch` (.jsonl): each track's velocity "
                                               "against how its x moved")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.set_defaults(func=cmd_bodies)

    s = sub.add_parser("save-recent", help="save the perception service's recording's last minutes to "
                                           "gamelab/lab/recent/<time>/ (frames, index, summary) and print the folder")
    s.add_argument("--seconds", type=float, default=300.0, help="how far back (default 300, all it keeps)")
    s.add_argument("--name", help="a word added to the folder's name")
    s.add_argument("--status", action="store_true", help="how the perception service's recording is doing (its "
                                                         "status file); saves nothing")
    s.add_argument("--png", action="store_true", help="the frames lossless (PNG, about 800 KB a frame) instead of "
                   "JPEG: a dataset's (the 5 GB the saves keep counts them too: move a save out of lab/recent)")
    s.set_defaults(func=cmd_save_recent)

    s = sub.add_parser("heading", help="which way she faces on saved frames (her picture above her name tag), and "
                                       "her pictures learnt from frames whose facing you know (offline; no game, no "
                                       "keys)")
    s.add_argument("frames", nargs="*", help="saved frames (PNG: the game's whole client area), all of one size")
    s.add_argument("--learn", choices=(LEFT, RIGHT), help="these frames show her facing this way: her pictures learn "
                                                         "them")
    s.add_argument("--seed", action="store_true", help="the seed in gamelab/assets (in git), which stands in until "
                                                       "she has pictures of her own in gamelab/lab, not those")
    s.add_argument("--fresh", action="store_true", help="drop the pictures first (a new outfit)")
    s.add_argument("--tags", help="where her tag is on the frames, not where a look finds it: a JSON list of "
                                  "{\"file\", \"tag\": [x, y]} (look-frame px), by file name")
    s.set_defaults(func=cmd_heading)

    s = sub.add_parser("lab-usage", help="what gamelab keeps under gamelab/lab (recordings, the Lie Detector's "
                                         "recordings, screenshots, telemetry, harness runs, golden traces), by kind; "
                                         "deletes nothing")
    s.add_argument("--prune-telemetry", action="store_true",
                   help="delete the telemetry a run starting now would (the oldest past 2 GB in all; none for "
                        "its age); recordings and screenshots are never deleted (the Lie Detector's past their "
                        "10 GB, when one starts)")
    s.set_defaults(func=cmd_lab_usage)
    s = sub.add_parser("coverage", help="how often each route move was planned, taken and missed, the moves never "
                                        "taken and why, from harness runs and live telemetry; a picture of the map "
                                        "(offline; no game, no keys)")
    s.add_argument("runs", nargs="*", help="saved harness runs (names in gamelab/lab/harness; default: none, the live "
                                           "telemetry alone)")
    s.add_argument("--live", action="store_true", help="the live telemetry too (gamelab/lab/telemetry, but the "
                                                       "simulator's files and the key player's)")
    s.add_argument("--text", help="also write the report to this file")
    s.add_argument("--picture", help="the map with the first set's moves drawn, the others' beside it (-2, -3: "
                                     "default gamelab/lab/coverage_<map>.png)")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.add_argument("--ways", type=int, metavar="N",
                   help="how often the runs' plans would go through a move with each trip choosing among N ways "
                        "(route.ROUTES; default: the navigator's own)")
    s.set_defaults(func=cmd_coverage)
    s = sub.add_parser("jitter", help="her jump attacks' jitter against what came of them: by base key, jump kind and "
                                      "jitter bin, and whether the jitter predicts a hit, from telemetry (offline; no "
                                      "game, no keys)")
    s.add_argument("files", nargs="*", help="telemetry files (.jsonl; default: the live ones in gamelab/lab/telemetry, "
                                            "but the simulator's, the perception service's and the key player's)")
    s.add_argument("--text", help="also write the report to this file")
    s.set_defaults(func=cmd_jitter)
    s = sub.add_parser("respawn", help="how long monsters take to come back after a kill, how long drops lie, and "
                                       "how full the platforms are, from telemetry (offline; no game, no keys)")
    s.add_argument("files", nargs="*", help="telemetry files (.jsonl; default: the live ones in gamelab/lab/telemetry, "
                                            "but the simulator's and the key player's)")
    s.add_argument("--text", help="also write the report to this file")
    s.add_argument("--map", type=int, default=DEFAULT_MAP)
    s.set_defaults(func=cmd_respawn)

    s = sub.add_parser("memory", help="her memory of the monsters run again on a recorded run: what it would have held "
                                      "at each look, for the mini-map (offline; no game, no keys)")
    s.add_argument("file", help="a telemetry file (.jsonl)")
    s.add_argument("--out", help="write the run with 'memory' records in it here (for minimap --replay)")
    s.add_argument("--map", type=int, help="the map (default: the run's)")
    s.set_defaults(func=cmd_memory)

    s = sub.add_parser("patrol", help="grinding's view of a map: its stops, the loop and camping's best; with a "
                                      "recorded run, the next stop it would have taken along it (offline; no game, "
                                      "no keys)")
    s.add_argument("file", nargs="?", help="a telemetry file (.jsonl) to run through her memory and the belief")
    s.add_argument("--every", type=float, default=5.0, help="s between the choices printed along the run")
    s.add_argument("--map", type=int, help="the map (default: the run's, else the first)")
    s.add_argument("--hp", type=int, help="her max HP, as her HUD shows it (default: the run's, else as last read)")
    s.add_argument("--level", type=int, help="her level, as her HUD shows it (default: the run's, else as last read)")
    s.set_defaults(func=cmd_patrol)
    # --character after a command's name too (`gamelab tour --character magician ...`: the babysitter's process match,
    # `gamelab (tour|hunt|nav|perceive|pet|...)`, sees it as the command it is)
    for name, s in sub.choices.items():
        if name != "character":
            s.add_argument("--character", metavar="ID", default=argparse.SUPPRESS,
                           help="the character this command plays (as before the command's name)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if refused := _agent_refusal(args):  # (the agent alone sends plans while it runs)
        print(refused)
        return 1
    # Who plays, before any command loads her physics (gamelab.character); a command that attacks only as the thief.
    if args.character and (refused := _play_as(args.character)):
        print(refused)
        return 2
    if said := _unnamed(args):
        print(said)
    if refused := _refused_as(args):
        print(refused)
        return 2
    # (the magician's Magic Claw in the attack layer's constants: nothing for the thief, nor for `tour --loop`, which
    # hunts in the agent's process)
    if args.cmd in HUNTS_AS_ANY and not _forwarded(args):
        from maplehelper.config import ConfigError

        from . import character
        from .attack import magic
        try:
            who = character.active()
        except ConfigError:  # (who plays can't play: `hunt`, `nav` and `tour` were refused so by _refused_as)
            if args.cmd != "run":
                raise
            who = None  # (`run`: agent.main.cmd_run says so, and the agent's start lets go of a dead player's keys
            # before it refuses her, Agent._startup: the audit of S1 found the keys left down by this line's raise)
        if who is not None and magic.apply(who):
            print(f"{who.id} plays: her Magic Claw's search (50..300 ahead, nothing stops it, from the ground only) "
                  "for every decision (gamelab.attack.magic)")
    # Real pixels for window positions and screen captures, whatever the display scaling is set to.
    from maplehelper.win32 import enable_dpi_awareness
    enable_dpi_awareness()
    try:
        if args.cmd in GAME_COMMANDS and not _forwarded(args):  # (the agent's asked: it answers with the alarm up)
            client.check_alarm()
        return args.func(args)
    except client.LieDetectorAlarm as e:
        from .control import lie_recorder
        print(f"LIE DETECTOR: {e}. gamelab stopped all input (a running player stays up, locked, recording it; it "
              "takes only a hunt's retreat to a safe place, until a second before the countdown runs out or the "
              "test shows).\n"
              "Answer it in the game yourself: the player clears an answered one's alarm itself once it has been off "
              f"the screen for {lie_recorder.END_S:g} s. After the Truth Booth, run `python -m gamelab clear-alarm` "
              "then: the agent's Keeper starts the player again (then `ctl resume [--map M]`), or with no agent "
              "`python -m gamelab player --elevate`.")
        return LIE_DETECTOR_EXIT
    except (client.PlayerError, RuntimeError) as e:
        print(f"error: {e}")
        return 1
    except Exception as e:
        from .behavior.safety import HuntStop
        if not isinstance(e, HuntStop):  # (the safety stop, out of darts: behavior.safety, behavior.darts)
            raise
        print(f"{e.label}: {e}. {e.after} {e.advice}")
        return e.exit_code
    finally:
        _close_perception()


if __name__ == "__main__":
    raise SystemExit(main())
