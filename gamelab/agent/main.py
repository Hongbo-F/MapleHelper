"""The agent's process: `python -m gamelab run` (the plan's S1, [AGT] 3-7, 11), in place of the babysitter. One agent
at a time (winsec.AGENT_MUTEX), elevated once, with perceive, the key player and the viewer as its children in Jobs
(agent.children: kept running by policy) and the controller (agent.host: the Supervisor's loop, the only thread that
sends plans) on a thread of its own.

`cmd_run` (gamelab.__main__'s `run`, unelevated or not): refused off Windows and with GAMELAB_PERCEIVE=saved (the agent
is live only); with an agent up, says how it is (its control pipe's `ctl status`: agent.ctl; its crash marker while
the pipe doesn't answer: elevate.status_now), unless `--restart`, which ends it first (`ctl stop --quit` as `run
--restart`'s, its `restart` flag: the owner's answer (a) of 2026-11-24's third round: it ends at once, with no park of
its own and no wait for the game, the park it wants passed to the new agent on the same game and map, whose guard makes
it once the game is in front and nobody plays her; but where that agent won't take it over, by what the request tells
of it, `_next_agent` (another map than the one she's on, its guard off or on alert only, either not told), she parks
first by the quit's rule, then it ends: the owner's answer 2 of 2026-11-25; none where the guard knows she's parked
already; a park or retreat moving her, and a Lie Detector under way, over first; said here at once,
agent.ctl.RESTART_ASKED) and, once the agent has taken that, waits RESTART_WAIT_S for it to be gone, the new one
started only then (a reply that it didn't, busy or failed: not restarted, at once); `--foreground` runs it here (this
process must be elevated: `--restart --foreground` refused at once in one that isn't, the agent running kept); else it
starts it through the logon task when there's one and neither a flag nor a character named (--character,
GAMELAB_CHARACTER) asks for anything the task's fixed arguments don't (agent.task: no prompt), or relaunches itself
elevated under pythonw through one UAC prompt (agent.elevate), and waits AGENT_UP_WAIT_S for it to answer `ctl
status`; either way it says the GAMELAB_* switches set here that the agent won't have. Who plays can't play
(`_cant_play`: a [hunt] character naming no one): `--restart` with an agent running refused, `--foreground` or not,
that agent kept (with none, as `run`, or as `run --foreground`), and so with a character named here (but for
`--foreground`, whose start here reads it), before anything is said or stopped; else the agent started all the same,
no --character passed across the prompt, its start letting go of a dead player's keys before it refuses her
(`Agent._startup`). `--restart` with an agent running is refused too while lab/settings.toml can't be taken
(`_settings_broken`: the agent started after it would refuse the file), that agent kept with the values it read
before.
`--install-task`, `--remove-task`: the logon task (elevated: a prompt from an unelevated shell).

Its threads: MainThread (`Agent.run`: its start, then the Keeper's tick every KEEP_S, then its shutdown: the only
thread that changes the children), agent-controller (`controller.run`), agent-ctl (agent.control.ControlServer: the
control pipe, each connection on an agent-ctl-<n> thread of its own, its command routed by `Agent._post`),
agent-desktop (agent.desktop.SessionWatch: the session's end, the screen's lock, the display, and the foreground's
changes, told to the controller as the game's or another window's: `_foreground`), and the controller's perception
clients.

`Agent._post` (the control pipe's commands, [AGT] 9.1): a status, the agent's own (`status`); while it stops, nothing
else but the hard stop; the hard stop (`ctl stop --now`, `stop-player`: owner question 73), the controller's first
(every plan cut at once, the activity cancelled, HALTED(STOPPED)), then the key player held (Keeper.hold_player:
lab/STOP touched there and then, the player stopped and held at the next tick) until `ctl resume`, which, once the
controller has resumed, starts it again (Keeper.unhold: the lab/STOP there as it came lifted; one touched by someone
since, a hard stop of its own); each hard stop counted with its post and hold, the Keeper's too, and a resume's look
at that count with its post, under one lock, so a hard stop asked while a resume is under way wins; the rest, the
controller's; `quit` (`ctl stop --quit`, `ctl stop --now --quit`, `run --restart`'s), the agent's end once its reply is
in (STOPS_NOW in it: `run --restart` waits for the agent's end only then), `ctl stop --quit`'s stop posted as the
quitting one (the Supervisor's Stop `quit`: she parks first whenever she can be parked, the agent bringing the game to
the front itself at once where it's behind), `run --restart`'s as its own (Stop's
`restart`, by RUN_RESTART: no park of the agent's own, the park it wants passed to the new agent; one whose new agent
won't take it over, by its `map` and `guard`, the Supervisor takes as a quit, parking her first).

`Agent.startup` ([AGT] 6): its mutex (another agent's: it ends, 0), then lab/STOP's time read (`_stop_known`: a STOP
there then is the agent before's, deleted before its player starts; one touched since, while it starts, is by hand:
its Keeper's first start of the player holds the player and tells the controller, whose loop's first tick halts on
it); its log (lab/agent.log, moved to .1 past 5 MB; under pythonw the stack's prints and tracebacks into it too);
the stack before it refused (agent.oldstack: it pages what runs and how to stop each, and ends, 1); after an agent that
died (lab/session.json unclean, its process gone), its orphan player adopted (its keys let go of unless it stopped
cleanly: agent.oldstack), or with none the keys let go of unless its player's log says it stopped cleanly and none
served since (`_keys_after_a_death`; the Lie Detector's alarm up or not: owner question 75), once a death (the
marker's `keys_let_go`, kept by a start refused after it: the next lets go of none again for it, its orphan player's
adoption tried again all the same; not marked while a key-up was refused or which were down wasn't told, the input
desktop not the user's, by the adoption's release too: the next tries again); only then
lab/settings.toml (gamelab.settings.ensure: a bad file and it doesn't start, logged and paged) and who plays
(character.active: a [hunt] character naming no one, or a [characters] table that can't play, and it doesn't start, so
said; gamelab.__main__.main lets `run --foreground` come this far for it), so a refusal for either comes after a dead
player's keys are let go of (the audit of S1); a start refused (the stack before it, a bad file, who plays) or that
failed returns from `Agent.run` once its page is let go, its mutex let go of first (`_pages_out`, PAGES_OUT_S at most:
the phone's push, with no controller made, on a daemon thread that dies with the process, as its shutdown waits for
its pages); normal priority if a task left it below; the crash marker's
process fields (`clean` false), and the Supervisor's afresh (none of the agent before's kept: a start is a fresh one, a
hard stop lasting while the agent runs, owner question 73); the controller made (it reads the marker as it was before
this agent's), the children started (perceive first: its first state comes about 2 s later), the controller's thread,
the control pipe's (agent-ctl: one that can't be served is said and paged, `ctl` can't reach the agent then and
`stop-player` stops the player itself) and the desktop's. Its main loop ticks the Keeper and writes the marker's
children when one starts or ends, and looks at lab/settings.toml (`_settings_look`, every KEEP_S, whatever the
controller does): a version that can't be taken, its last good values kept for the readers (gamelab.settings.current),
is paged on the PC at once, whatever [alerts] says, once a version (the owner's answer 4 of 2026-11-23), and its
mending said. (The controller's Supervisor reads the marker as it was too: after a clean end, the park the agent
before still wanted then, wanted again on the same game and map: agent.marker.carried.)

`Agent.shutdown(why, fast)` ([AGT] 11), once, on the main thread as its loop ends (Ctrl+C there; `ctl stop --quit`,
the console's close and Windows' session end ask it from their own threads, `request_stop`, and the last two wait for
it), or at once from a start that failed: `stopping` (the control pipe answers a status and the hard stop alone); with
the Lie Detector's alarm up then, said in lab/agent.log that it stays up and the next start halts on it till
`clear-alarm`, watching nothing meanwhile (`_alarm_said`: its key player stops with the agent, the alarm with no one to
clear it); the controller's end, its thread joined (CONTROLLER_STOP_S; overdue, said, and the player's stop cuts its
plans anyway); the player stopped (lab/STOP, its plans cut unless the alarm is up, a wait, else its Job killed and its
keys let go of); the viewer killed; perceive stopped on its event (its recording's saves written), killed past
PERCEIVE_STOP_S; the control pipe's and the desktop's threads ended; every Job handle closed (perceive's and the
viewer's kill what's left); the marker clean; its pages so far let go (PAGES_OUT_S at most: its controller's notifier's
and its own PC page's, and the pushes and texts they started, `_pages_out`); no park kept for its next start where a
lab/STOP was touched by hand as it shut down (`_unkeep`: a hard stop that found the control pipe closed, owner question
73); the mutex let go of. The player goes before perceive (the controller needs perception until its end,
the player doesn't), perceive last (its recording's queued saves).
`fast` fits END_SESSION_S: Windows gives WM_ENDSESSION about 5 s (no wait for its pages then).
"""

import ctypes
import dataclasses
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from ctypes import wintypes

from .. import character, paths, settings, winsec
from . import elevate, marker, task

if sys.platform == "win32":
    import _winapi

KEEP_S = 1.0               # s between the Keeper's ticks (each with a look at lab/settings.toml)
CONTROLLER_STOP_S = 15.0   # s the controller's thread is given to end at the shutdown
PLAYER_STOP_S = 35.0       # ... the player (agent.children.PLAYER_STOP_S)
PERCEIVE_STOP_S = 30.0     # ... perceive (agent.children.PERCEIVE_STOP_S)
THREADS_STOP_S = 2.0       # ... the desktop's thread
# ... its pages so far, at its end: its controller's notifier's (a page's beeps 1.2 s) and the pushes and texts they
# started (control.notify: a push's 10 s, a text's 20 s at most), which die with the process (`_pages_out`)
PAGES_OUT_S = 20.0
END_SESSION_S = 4.0        # what a fast shutdown fits (WM_ENDSESSION gets about 5 s)
NORMAL = {"controller": CONTROLLER_STOP_S, "player": PLAYER_STOP_S, "perceive": PERCEIVE_STOP_S,
          "threads": THREADS_STOP_S, "pages": PAGES_OUT_S}
# (within END_SESSION_S in all, the player's last poll's overshoot too; perceive's Job's close kills it; no wait for
# its pages)
FAST = {"controller": 1.0, "player": 2.5, "perceive": 0.0, "threads": 0.25, "pages": 0.0}
AGENT_UP_WAIT_S = 30.0     # s `run` waits for the agent it started to be up
# s `run --restart` waits for the agent it asked to end (its quit, `restart`) to be gone: its reply, a quit's at most
# (agent.control.QUIT_REPLY_S: no wait for the game nor a park of its own where the new agent takes her park over, but a
# park or retreat moving her as it came and a Lie Detector under way waited out, control.QUIT_LIE_S, to its pass
# dialog's close, control.PASS_DIALOG_S: the owner's answers 1 of 2026-11-24, 2 of its second round and (a) of its
# third; where it won't, her park first by the quit's rule, QUIT_WAIT_S and her park after any of that: the owner's
# answer 2 of 2026-11-25), then its shutdown's waits ([AGT] 4.1: 80 s at most, and its pages' PAGES_OUT_S), with a
# margin
RESTART_WAIT_S = 1380.0
TASK_WAIT_S = 30.0         # s an unelevated `run --install-task` waits for its elevated self to register it
HELD_NOW = "stopped by `ctl stop --now`: held until `ctl resume`"  # the key player's why while the hard stop holds it
# (`ctl resume`'s reply) a lab/STOP touched by someone since it was asked: a hard stop of its own, which stands
STOP_SINCE = "lab/STOP touched since `ctl resume` was asked: a stop by hand, the key player held until `ctl resume`"
STOPS_NOW = "the agent stops now"   # (`ctl stop --quit`'s reply, its end asked: `run --restart` waits for it then)
STOPPING = "the agent is stopping"  # (any reply but the hard stop's while it stops)
SETTINGS_BROKEN = "MapleStory: lab/settings.toml is broken"  # (the PC's page of a version that can't be taken)
# ... what's wrong, in that page's words, at most (cut there, "…"; lab/agent.log has it whole): a value it can't hold
# is repeated as written, and one of about 32,000 characters put the toast's command line past Windows' 32,767, the
# toast not shown (the review of S1X-settings)
SETTINGS_SAID_MAX = 300
LOG_MAX_BYTES = 5 * 1024 * 1024
NOT_UP = f"the agent hasn't answered in {AGENT_UP_WAIT_S:g} s: see lab/agent.log"
# (`run --restart --guard MODE`, said after the old agent's reply where it leaves the park this speaks of: `passes_park`,
# on, the park passed to the new agent, off or on alert only, the one it won't make, the review of 126edf74 having found
# it said where none passes, she parked or nothing to park, and the review of 27904200 "on"'s after the reply that the
# new agent won't park her, another map's) the new agent's guard is by `--guard` for its run
# (agent.host.GuardOver), as the restart told the old agent (`_next_agent`), which parked her first where it's off or on
# alert only (its reply says how she came out: the owner's answer 2 of 2026-11-25); the review of S1Z-quit-now found
# "its guard's once the game is in front" said with `--guard off`
RESTART_GUARD = {"off": "the new agent's guard is off for its run (`--guard off`, over lab/settings.toml's [guard] "
                        "mode): nothing of its parks her, so the agent before parks her first (its reply above says "
                        "how she came out)",
                 "alert": "the new agent's guard is on alert only for its run (`--guard alert`, over "
                          "lab/settings.toml's [guard] mode): it pages, and nothing of its parks her, so the agent "
                          "before parks her first (its reply above says how she came out)",
                 "on": "the new agent's guard is on for its run (`--guard on`, over lab/settings.toml's [guard] mode): "
                       "it parks her once the game is in front and nobody plays her, whenever a park is wanted"}
# ... and on, where the park passed on is held for a look at the Lie Detector's pass dialog the agent before ended with
# not seen gone (agent.control.KEPT_WHEN in its reply: agent.supervisor's `_park_unseen`, the new agent's `park_unseen`,
# which at a client size the dialog isn't looked at never lifts: the review of 994b93f8 found RESTART_GUARD["on"]'s
# "whenever a park is wanted" said of it)
RESTART_HELD = (f"{RESTART_GUARD['on']}, but this one only once a look has the Lie Detector's pass dialog not up too "
                "(the agent before ended with it not seen gone: its reply above says so)")
# (`run --foreground` in a console that isn't elevated, `--restart` too: refused, and what starts it elevated)
FOREGROUND_UNELEVATED = ("`run --foreground` runs the agent in this process, which must be elevated: `python -m "
                         "gamelab {run}` starts it elevated (one UAC prompt, or the logon task)")
IDLE_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS = 0x40, 0x4000, 0x20
CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 0, 1, 2, 5, 6
HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)


def run_flags(args) -> list[str]:
    """The flags of `run` that the logon task's fixed arguments don't carry (--no-controller, --map, --hunt, --guard),
    as an argv: what the elevated relaunch passes on."""
    flags = []
    if getattr(args, "no_controller", False):
        flags.append("--no-controller")
    if getattr(args, "map", None) is not None:
        flags += ["--map", str(args.map)]
    if getattr(args, "hunt", None) is not None:
        flags += ["--hunt", f"{args.hunt:g}"]
    if getattr(args, "guard", None) is not None:
        flags += ["--guard", args.guard]
    return flags


def _next_agent(args) -> dict:
    """(`run --restart`) The new agent as it will start, for its request (agent.control: the stop's `map` and `guard`,
    agent.supervisor's Stop `next_map` and `next_guard`), so the agent running can tell whether that agent takes over
    the park it would pass it (the owner's answer 2 of 2026-11-25: where it won't, she's parked first by the quit's
    rule): `guard`, its guard's mode (`--guard`, else lab/settings.toml's [guard] mode; "off" with `--no-controller`:
    nothing of its parks her), and `map`, the map it will watch between hunts (`--map`, else gamelab.settings
    .resolve_map's, as its start resolves it: [hunt] map, the last live hunt's, the perception service's), each read
    now and left out where it can't be told (the file not read, no map, or one the wire doesn't take: the agent running
    then parks her first, fail closed)."""
    told = {}
    try:
        features = settings.load()
    except Exception:  # (refused before it is asked: `_settings_broken`; one broken since, not told)
        return told
    told["guard"] = "off" if getattr(args, "no_controller", False) else (getattr(args, "guard", None)
                                                                          or features.guard.mode)
    map_id = getattr(args, "map", None) or None
    if map_id is None:
        try:
            map_id = settings.resolve_map(features)
        except Exception:
            map_id = None
    if type(map_id) is int and 0 < map_id < 2**31:
        told["map"] = map_id
    return told


def _cant_play() -> str | None:
    """(`run` unelevated, and `run --restart`, `--foreground` too) Why who plays can't play here (character.active's
    ConfigError: a [hunt] character naming no one, a [characters] table that can't play; gamelab.__main__.main let
    `run` come this far for it), with what named her; None: she can. `run --restart` with an agent running is refused
    then, that agent kept, `--foreground` or not (with none, it goes on as `run` does, or as `run --foreground`: the
    review of S1X-audit found `--restart --foreground` ending it, its start here refusing her after it); a character
    named here (GAMELAB_CHARACTER: it isn't carried across the prompt) too, but for `--foreground`, with none running
    before `_restart` says it starts one (the review of S1X-quit found "no agent runs: starting one" said, then the
    refusal); else the agent is started all the same, its start letting go of a dead player's keys before it refuses
    her (Agent._startup)."""
    from maplehelper.config import ConfigError
    try:
        character.active()
    except ConfigError as e:
        try:
            return f"{e} (who plays: {character.how_chosen()})"
        except ConfigError:
            return str(e)
    return None


def _settings_broken() -> str | None:
    """(`run --restart` with an agent running) Why lab/settings.toml can't be taken as it is now (gamelab.settings.
    load's SettingsError: the file, then the line and column where TOML gives them, the table and key of a value it
    can't hold, neither for a value nested too deep or a whole number past 4,300 digits, which tomllib reads with no
    place of its own), which the agent started after it would refuse as it starts (Agent._startup), nothing watching
    her from then on: the restart is refused then, the agent running kept with the values it read before (the audit of
    S1X found it stopped and none started); None: it reads well, or there's none (the defaults)."""
    try:
        settings.load()
    except settings.SettingsError as e:
        return str(e)
    return None


def status_lines(status: dict | None) -> list[str]:
    """How the agent is, in lines, by its crash marker's record (elevate.status_now: while its control pipe doesn't
    answer; agent.ctl.say_status says its `ctl status`)."""
    if not status:
        return ["the agent: no word of it yet (lab/session.json)"]
    head = (f"the agent: pid {status.get('pid')}, {status.get('character') or '?'}, "
            + ("elevated" if status.get("elevated") else "not elevated")
            + (f", {status['state']}" + (f" ({status['halt']})" if status.get("halt") else "")
               if status.get("state") else ""))
    kids = status.get("children") or {}
    return [head, "its children: " + (", ".join(f"{name} (pid {kid.get('pid')})" for name, kid in kids.items()
                                               if isinstance(kid, dict)) or "none running")]


def cmd_run(args, parts) -> int:
    """`python -m gamelab run` (see the top); `parts`: gamelab.__main__'s _MainParts, which the agent builds its hunters
    with."""
    if sys.platform != "win32":
        print("the agent runs on Windows alone")
        return 1
    from ..localization import service
    if service.saved():
        print(f"refused: {service.WHICH}=saved names the perception service on saved frames; the agent is live only")
        return 1
    if getattr(args, "install_task", False) or getattr(args, "remove_task", False):
        return _task(bool(getattr(args, "install_task", False)))
    foreground, restart = getattr(args, "foreground", False), getattr(args, "restart", False)
    # (who plays: `run --foreground` leaves her to the agent's start here, which lets go of a dead player's keys before
    # it refuses her; `--restart` asks first, `--foreground` or not, the agent running kept while the one after would
    # refuse her: the review of S1X-audit found `--restart --foreground` ending it, none started after it)
    cant = _cant_play() if restart or not foreground else None
    if restart:
        if foreground and not winsec.is_elevated():  # (before anything is asked of the agent running: kept)
            print(FOREGROUND_UNELEVATED.format(run="run --restart")
                  + ("; the agent running isn't stopped" if winsec.agent_running() else ""))
            return 1
        if cant is not None and winsec.agent_running():  # (that agent kept: the one started after it would refuse)
            print(f"error: {cant}: the agent running isn't stopped (mend who plays first)")
            return 2
        if cant is not None and not foreground and character.named():  # (none running: as `run`, before `_restart`
            # says it starts one; `--foreground`'s start here refuses her itself, a dead player's keys let go of first)
            print(f"error: {cant} ({character.ENV})")
            return 2
        code = _restart(args)
        if code is not None:
            return code
    elif winsec.agent_running():
        print("an agent runs already:")
        for line in running_lines():
            print(f"  {line}")
        return 0
    if foreground:
        if not winsec.is_elevated():
            print(FOREGROUND_UNELEVATED.format(run="run"))
            return 1
        return Agent(args, parts).run()
    if cant is not None:
        if character.named():  # (named here, not carried across the prompt: never started as someone else)
            print(f"error: {cant} ({character.ENV})")
            return 2
        print(f"{cant}: the agent's start lets go of the keys a dead key player left down, then refuses to go on "
              "(lab/agent.log): mend lab/settings.toml's [hunt] character, or config.toml's [characters], first")
    flags = run_flags(args)
    uncarried = elevate.uncarried_env(os.environ)
    # (a character named, by --character or GAMELAB_CHARACTER set here, isn't the task's: its arguments are fixed)
    if not flags and not getattr(args, "character", None) and not character.named() and task.installed():
        rc = task.start()
        if rc != 0:
            print(f"the logon task {task.TASK} didn't run (schtasks: {rc})")
            return 1
        if uncarried:
            print("not carried to the agent the logon task starts (set them in your user's environment, or not at "
                  "all): " + ", ".join(uncarried))
        print(f"the agent is starting through the logon task {task.TASK} (no prompt); its log: {paths.AGENT_LOG}")
    else:
        if uncarried:
            print("not carried across the UAC prompt (set them in your user's environment, or not at all): "
                  + ", ".join(uncarried))
        # (who plays here passed on; one who can't play isn't: the agent reads lab/settings.toml's itself as it starts,
        # where her --character would be refused before its start, with nothing said under pythonw)
        who = [] if cant is not None else ["--character", character.active_id()]
        rc = elevate.relaunch_elevated([*who, "run", "--foreground", *flags])
        if rc <= 32:
            print(f"couldn't start the agent as administrator: error {rc} "
                  f"({elevate.SHELL_ERRORS.get(rc, 'see ShellExecute docs')})")
            return 1
        print(f"the agent is starting as administrator; its log: {paths.AGENT_LOG}")
    status = elevate.wait_until_up(AGENT_UP_WAIT_S)
    if status is None:
        print(NOT_UP)
        return 1
    from .ctl import say_status
    for line in say_status(status):
        print(line)
    return 0


def running_lines() -> list[str]:
    """How the agent running is: its control pipe's `ctl status` (agent.ctl.say_status), else, while that doesn't
    answer (its start, its pipe not served yet; hung), its crash marker's record (status_lines), said so."""
    from . import ctl
    status = ctl.status_now()
    if status is not None:
        return ctl.say_status(status)
    return ["its control pipe didn't answer (starting, or hung): lab/session.json says",
            *status_lines(elevate.status_now())]


def quit_taken(reply) -> bool:
    """Whether the agent's reply to `ctl stop --quit` (or `run --restart`'s) says it took it: its end asked (STOPS_NOW,
    which Agent._post adds to the stop's own words, whatever came of the stop), or under way already (STOPPING). A busy
    reply, a bad request (an agent started before `run --restart` had its own flag: `ctl stop --quit`, then `run`) or
    one it failed to take (agent.control's) says neither: nothing was asked of it."""
    said = reply.said
    return f"; {STOPS_NOW} (" in said or said.startswith(f"{STOPPING} (")


def passes_park(reply, guard: str) -> bool:
    """Whether the agent's reply to `run --restart --guard GUARD`'s quit leaves the park RESTART_GUARD[GUARD] speaks of
    (`_restart`: said then), not parked: GUARD on, the park the new agent wants passed to it, its guard's to make
    (agent.control.NEW_WANTS); off or on alert only, the one its guard won't make, the agent before having tried to
    park her first (WONT_PARK). Not where she's parked (by its last park, known so, or by its own park first),
    nothing's to park, or none passes; nor, GUARD on, where the new agent won't park her (WONT_PARK all the same: it
    will watch another map than hers, or that isn't told, or her hunt's stack wasn't built yet; RESTART_GUARD["on"],
    "it parks her ... whenever a park is wanted", said after a reply that the new agent won't park her). The review of
    126edf74 found RESTART_GUARD said of a park that doesn't exist, and the review of 27904200 RESTART_GUARD["on"]
    said after WONT_PARK for another map."""
    from .control import NEW_WANTS, WONT_PARK
    return not reply.ok and (NEW_WANTS if guard == "on" else WONT_PARK) in reply.said


def _restart(args=None, *, clock: Callable[[], float] = time.monotonic,
             sleep: Callable[[float], None] = time.sleep) -> int | None:
    """`run --restart` (`args`: its flags): the agent running asked to end (its quit as `run --restart`'s, the
    `restart` flag: the owner's answer (a) of 2026-11-24's third round: at once, with no park of its own and no wait for
    the game, the park it wants passed to the new agent through lab/session.json, whose guard makes it once the game is
    in front and nobody plays her; a park or retreat moving her, and a Lie Detector under way, over first, its alarm and
    its player up all through it, the owner's answer 1 of 2026-11-24; none where the guard knows she's parked already,
    the owner's answer 1 of its second round), told the new agent's map and guard's mode as they'll be (`_next_agent`:
    where that agent won't take her park over, or either can't be told, the agent running parks her first by the
    quit's rule, then ends, the owner's answer 2 of 2026-11-25); what comes of it said once the quit is written:
    agent.ctl.say_restart_asked; its reply waited for agent.control.QUIT_REPLY_S (a quit's: it may park her first),
    said, and with `--guard` (which holds over lab/settings.toml's for the new agent's run) what the new agent's guard
    does, RESTART_GUARD, where that reply leaves the park it speaks of (`passes_park`: by the mode; on, a park passed
    on held for a look at the Lie Detector's pass dialog, RESTART_HELD: the review of 994b93f8); and, once it has
    taken that
    (`quit_taken`), waited for RESTART_WAIT_S at most from the ask to be gone (its mutex let go of, looked at every
    elevate.POLL_S), on `clock` and `sleep`; None to start one then
    (never before the agent asked has ended), as `run` does, else the exit code (it didn't answer, didn't take it, or
    hasn't ended: 1; lab/settings.toml can't be taken, `_settings_broken`, the agent running kept, nothing asked of it:
    2). None at once with no agent running."""
    guard = getattr(args, "guard", None)
    if not winsec.agent_running():
        print("no agent runs: starting one")
        return None
    broken = _settings_broken()
    if broken is not None:
        print(f"error: {broken}: the agent running isn't stopped (mend lab/settings.toml first)")
        return 2
    from . import control, ctl
    start = clock()
    try:
        reply = ctl.request("stop", {"quit": True, "restart": True, **_next_agent(args)},
                            min(control.QUIT_REPLY_S, RESTART_WAIT_S), sent=ctl.say_restart_asked)
    except ctl.NoAgent:
        reply = None
    if reply is None:
        print("the agent didn't answer `run --restart`'s `ctl stop --quit`: not restarted (see lab/agent.log; `ctl "
              "stop --now --quit` stops it with no park)")
        return 1
    print(f"the agent: {reply.said}")
    if guard in RESTART_GUARD and quit_taken(reply) and passes_park(reply, guard):  # (`--guard`'s holds over the
        print(RESTART_HELD if guard == "on" and control.KEPT_WHEN in reply.said  # file for the new agent's run;
              else RESTART_GUARD[guard])  # a park passed on held for a look at the pass dialog, said so)
    if not quit_taken(reply):
        print("the agent didn't take `run --restart`'s `ctl stop --quit`: not restarted (`run --restart` again asks it "
              "again; an agent started before `run --restart` told it the new agent's map and guard refuses it as a "
              "bad request: `ctl stop --quit`, then `run`)")
        return 1
    while winsec.agent_running():
        if clock() - start >= RESTART_WAIT_S:
            print(f"the agent hasn't ended in {RESTART_WAIT_S:g} s: not restarted (see lab/agent.log)")
            return 1
        sleep(elevate.POLL_S)
    print("the agent has ended: starting it again")
    return None


def _task(install: bool) -> int:
    """`run --install-task` / `--remove-task`: done here when elevated; from an unelevated shell, by this command
    relaunched elevated for that alone (one prompt), waited for TASK_WAIT_S."""
    what = "--install-task" if install else "--remove-task"
    if not winsec.is_elevated():
        rc = elevate.relaunch_elevated(["run", what])
        if rc <= 32:
            print(f"couldn't run `run {what}` as administrator: error {rc} "
                  f"({elevate.SHELL_ERRORS.get(rc, 'see ShellExecute docs')})")
            return 1
        deadline = time.monotonic() + TASK_WAIT_S
        while time.monotonic() < deadline:
            if task.installed() is install:
                print(f"the logon task {task.TASK} " + ("registered" if install else "deleted"))
                return 0
            time.sleep(elevate.POLL_S)
        print(f"the logon task {task.TASK} not " + ("registered" if install else "deleted")
              + f" in {TASK_WAIT_S:g} s")
        return 1
    rc = task.install() if install else task.remove()
    print(f"the logon task {task.TASK}: " + (("registered" if install else "deleted") if rc == 0 else
                                            f"schtasks failed ({rc})"))
    return 0 if rc == 0 else 1


def normal_priority(log: Callable[[str], None]) -> None:
    """This process at normal priority if it's below (a task with Task Scheduler's default priority: its children
    would inherit it, and perceive runs at normal)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetPriorityClass.restype, k32.GetPriorityClass.argtypes = wintypes.DWORD, (wintypes.HANDLE,)
    k32.SetPriorityClass.restype, k32.SetPriorityClass.argtypes = wintypes.BOOL, (wintypes.HANDLE, wintypes.DWORD)
    me = k32.GetCurrentProcess()
    if k32.GetPriorityClass(me) in (IDLE_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS):
        if k32.SetPriorityClass(me, NORMAL_PRIORITY_CLASS):
            log("agent: its priority was below normal: set to normal")


class Agent:
    """The agent's process (see the top), for `run`'s `args` and gamelab.__main__'s `parts`. `clock` (monotonic) its
    shutdown's waits go by. It's the controller's AgentPort too: `restart`, `quit`, `children`, `pid`."""

    def __init__(self, args, parts, *, clock: Callable[[], float] = time.monotonic):
        self.args, self.parts, self.clock = args, parts, clock
        self.process_id, self.started = os.getpid(), time.time()
        self.character: str | None = None
        self.elevated: bool | None = None
        self.title = "MapleStory"
        self.features = None
        self.controller = None
        self.keeper = None
        self.stopping: str | None = None  # why the agent is stopping, once it is
        self._mutex = None
        self._stop = threading.Event()   # the main loop's end asked
        self._done = threading.Event()   # its shutdown over
        self._why: str | None = None
        self._fast = False
        self._shut = False
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._console = sys.stdout is not None  # (its lines mirrored there too; not under pythonw)
        self._threads: dict[str, threading.Thread] = {}
        self._desktop = None
        self._ctl = None        # its control pipe (agent.control.ControlServer) ...
        self._ctl_event = None  # ... and the event that ends its thread (the shutdown sets it)
        self._hard_stops = 0    # the hard stops asked or told (`_stop_now`, `_post_hard_stop`): a `ctl resume`
                                # started before one doesn't undo it
        self._routes = threading.Lock()  # (that count with each hard stop's post and hold, and a resume's look at it
                                         # with its post, then with its unhold: `_resume`)
        self._handler = None
        self._said: set = set()
        self._marked = False  # its own fields in the crash marker (only then is its end marked clean)
        self._stop_known: int | None = None  # lab/STOP's time as it took its mutex, then its own touch's (its Keeper's)
        self._settings = settings.Watch()  # (lab/settings.toml as its main loop looks at it: `_settings_look`)
        from ..control import alarm
        from .ports import Notifier
        pc = alarm.page  # (the PC's sender as the agent is made, as agent.ports.routed's: a page its thread sends after
                         # a test's end goes to that test's fake or refusal, never to the PC)

        def pc_page(title: str, text: str, critical: bool, kind: str) -> None:
            """(the PC's alone) Its toast not started said in the log, by alarm.page's words."""
            if isinstance(why := pc(title, text), str):
                self.log(f"page: {why}: {title}")
        self._pc = Notifier(pc_page, log=self.log)

    # --- the controller's AgentPort --------------------------------------------------------------------------------

    def restart(self, child: str, why: str) -> None:
        if self.keeper is not None:
            self.keeper.restart(child, why)

    def quit(self, why: str) -> None:
        self.request_stop(why)

    def children(self) -> dict:
        return {} if self.keeper is None else self.keeper.snapshot()

    def pid(self, name: str) -> int | None:
        return None if self.keeper is None else self.keeper.pid(name)

    # --- its life --------------------------------------------------------------------------------------------------

    def run(self) -> int:
        """Its start, then its console handler and, every KEEP_S until its end is asked (Ctrl+C too), the Keeper's tick
        and a look at lab/settings.toml (`_settings_look`), then its shutdown, whatever ended them (a console handler
        that raised too). Its exit code: 0, or its start's (another agent: 0; the stack before it, a bad settings file,
        a character who can't play, a start that failed: 1), returned once that start's pages are let go
        (`_pages_out`, PAGES_OUT_S at most, as its shutdown's: its page of the refusal, through the phone with no
        controller made, went on a daemon thread that dies with the process; its mutex let go of before, so the next
        start isn't told an agent runs meanwhile)."""
        code = self.startup()
        if code is not None:
            self._step("its pages", lambda: self._pages_out(PAGES_OUT_S))
            return code
        try:
            self._console_handler()
            while not self._stop.is_set():
                try:
                    if self.keeper.tick(self.clock()):
                        self._mark_children()
                except Exception as e:  # (said once a kind: the children are left as they are)
                    self._say_once(("tick", type(e)), "agent: the Keeper's tick failed: " + _trace(e))
                self._settings_look()
                self._stop.wait(KEEP_S)
        except KeyboardInterrupt:
            self.request_stop("Ctrl+C")
        finally:
            with self._lock:
                why, fast = self._why or "its main loop ended", self._fast
            self.shutdown(why, fast)
        return 0

    def startup(self) -> int | None:
        """Its start (see the top): None once it's up, else its exit code (another agent runs: 0; the stack before it,
        a bad settings file, a character who can't play, a start that failed: 1)."""
        handle, existed = winsec.create_mutex(winsec.AGENT_MUTEX, winsec.for_user())
        if existed:
            self.log("an agent runs already: this one ends")
            return 0
        self._mutex = handle
        try:
            return self._startup()
        except Exception as e:
            self.log("agent: its start failed: " + _trace(e))
            self.page("MapleStory: the agent didn't start", f"its start failed: {type(e).__name__}: {e}", False)
            self.shutdown(f"its start failed ({type(e).__name__}: {e})", fast=True)
            return 1

    def _startup(self) -> int | None:
        from maplehelper.config import ConfigError

        from . import desktop, oldstack
        from .children import ORDER, stop_time
        # lab/STOP as it took its mutex, before anything else (winsec.agent_running is true from then on: C27's
        # `stop-player` falls back to touching STOP while the control pipe isn't served yet): one there now is the
        # agent before's, not by hand; any time since but its own touch's is by hand (its Keeper holds the player)
        self._stop_known = stop_time()
        self._open_log()
        self.elevated = winsec.is_elevated()
        try:
            self.character = character.active_id()
        except Exception as e:
            self.character = character.DEFAULT
            self.log(f"agent: who plays not read ({type(e).__name__}: {e}): {self.character}")
        self.log(f"agent starting (pid {self.process_id}, {self.character}, "
                 + ("elevated" if self.elevated else "not elevated") + f", {sys.executable}, {paths.REPO})")
        previous = marker.read()
        found = oldstack.foreign_stack(previous, log=self.log)
        if found:
            said = "; ".join(f"{f.what}" + (f" (pid {f.pid})" if f.pid else "") + f": {f.how}" for f in found)
            self.log(f"agent: the stack before it runs, so it doesn't start: {said}")
            self.page("MapleStory: the agent didn't start", f"the stack before it runs: {said}", False)
            self._let_go()
            return 1
        if marker.died(previous):
            self.log(f"agent: the agent before (pid {previous.get('pid')}) ended without its shutdown")
            adopted = oldstack.adopt_orphan_player(previous, log=self.log, touch=self._touch_stop)
            if adopted is None:
                self._keys_after_a_death(previous)
            elif adopted.handled:
                self._keys_handled(previous)
            else:  # (a key-up refused, or which were down not told: the next start lets go of them again)
                self._keys_not_all(previous)
        # lab/settings.toml and who plays after the agent before's keys (the audit of S1: a bad file, or a [hunt]
        # character naming no one, refused the start before them, a dead player's key left down until it was mended)
        try:
            self.features = settings.ensure(log=lambda line: self.log(f"settings: {line}"))
        except settings.SettingsError as e:
            self.log(f"agent: {e}: it doesn't start (mend lab/settings.toml first)")
            self.page("MapleStory: the agent didn't start", f"{e}: mend lab/settings.toml first", False)
            self._let_go()
            return 1
        try:
            character.active()  # (its physics and its children's: one character per process until S7a)
        except ConfigError as e:  # (gamelab.__main__.main let `run --foreground` come this far for it)
            self.log(f"agent: {self.character} can't play ({e}): it doesn't start (mend lab/settings.toml's [hunt] "
                     "character, or config.toml's [characters], first)")
            self.page("MapleStory: the agent didn't start", f"{self.character} can't play ({e}): mend "
                      "lab/settings.toml's [hunt] character, or config.toml's [characters], first", False)
            self._let_go()
            return 1
        normal_priority(self.log)
        # Its own record: none of the agent before's Supervisor's fields (what it did, its map, a hard stop it was in,
        # the park it still wanted, a pass dialog it ended with not seen gone: `previous`, read before this, takes that
        # to its Supervisor) kept, nor whose keys were let go of: its Supervisor writes them at its loop's start.
        marker.update(pid=self.process_id, created=_created(self.process_id), elevated=self.elevated,
                      character=self.character, clean=False, children={}, started=self.started, state=None, halt=None,
                      activity=None, command=None, map=None, t=None, wanted=None, dialog=None, keys_let_go=None)
        self._marked = True
        try:
            self.title = self.parts.setup()[0].game_window_title
        except Exception as e:
            self.log(f"agent: config.toml not read ({type(e).__name__}: {e}): the game window's title "
                     f"{self.title!r}")
        self.controller = self._make_controller(previous)
        self.keeper = self._make_keeper()
        for name in ORDER:
            self.keeper.start(name)
        self._mark_children()
        self._thread("agent-controller", self._control)
        self._serve_ctl()
        self._desktop = desktop.SessionWatch(self._notice, self._end_session, self.log, foreground=self._foreground)
        self._thread("agent-desktop", self._desktop.run)
        return None

    def _keys_after_a_death(self, previous: dict) -> None:
        """After an agent that died (`previous`: its marker), no player of its left running: the keys let go of
        (agent.keys), as its player may have ended with some held (killed with the agent, crashed), the Lie Detector's
        alarm up or not (owner question 75: an unclean agent start; [AGT] 7.2: a key or button someone holds then is
        let go of too, as after the player died), but not if its log says its last player stopped cleanly and none
        served since (children.none_served_since_a_clean_end: "player stopped", as its leash stops it once the agent's
        gone, its own `finally` letting go of what it held, with no "player started" after it: only refusals to start,
        as when the agent before started during a Lie Detector, whose player took no plan, the Keeper's own rule), so
        what's down is the person's (the mouse button on the test's answer, say); nor once a start since has handled
        that very death (its marker's `keys_let_go`, that dead agent's pid and created: a start refused after it, a bad
        lab/settings.toml or who plays unable to play, keeps it), so a key or button the person holds at a later
        start isn't let go of again (the review of S1W-audit: each start until one succeeded let go of them all again).
        Handled, so marked (`_keys_handled`), but where they weren't all let go of (agent.keys.Released's `whole`: a
        key-up Windows refused, or which were down not told, the input desktop not the user's): not marked, said, so
        the next start tries them again (the review of 2a30a90b found those marked handled all the same, and the key
        left down once that start refused)."""
        if previous.get("keys_let_go") == _death(previous):
            self.log(f"agent: the keys of the agent before (pid {previous.get('pid')}) let go of by a start since (it "
                     "refused): not again")
            return
        from .children import none_served_since_a_clean_end, tail
        if none_served_since_a_clean_end(tail(paths.PLAYER_LOG)):
            self.log("agent: the keys not let go of: its player stopped cleanly, and none served since (what's down "
                     "is the person's)")
        else:
            from .keys import release_held
            if not release_held(self.log).whole:
                return self._keys_not_all(previous)
        self._keys_handled(previous)

    def _keys_not_all(self, previous: dict) -> None:
        """A dead agent's keys not all let go of by this start (its orphan player's adoption's release, or
        `_keys_after_a_death`'s, not whole: a key-up Windows refused, or which were down not told, the input desktop
        not the user's): said, and not marked (`keys_let_go`), so the next start lets go of them again."""
        self.log(f"agent: the keys of the agent before (pid {previous.get('pid')}) not all let go of: not marked, the "
                 "next start tries them again")

    def _keys_handled(self, previous: dict) -> None:
        """A dead agent's keys handled by this start (all let go of by its orphan player's adoption, agent.oldstack's
        Adopted.handled, or by `_keys_after_a_death`; or found the person's, none due): its marker's `keys_let_go` set
        to that death (`previous`'s pid and created), kept if this start refuses, so the next lets go of none again for
        it (its orphan player's adoption tried again all the same: one left running is stopped, and its keys let go of
        after an unclean end). One not written is said, and stops nothing."""
        try:
            marker.update(keys_let_go=_death(previous))
        except OSError as e:
            self.log(f"agent: whose keys were let go of not marked ({type(e).__name__}: {e}): a start after a refused "
                     "one lets go of them again")

    def _touch_stop(self) -> None:
        """lab/STOP touched by the agent itself as it starts (an orphan player's adoption: agent.oldstack), the time
        its touch gave it then known as its own (`_stop_known`: its Keeper deletes that STOP before its player starts),
        unless one by hand came since it took its mutex (another time there): that one is left as it is, by hand (it
        stops the orphan all the same; its Keeper holds the player and tells the controller)."""
        from .children import stop_time
        there = stop_time()
        if there is not None and there != self._stop_known:
            return
        paths.STOP.parent.mkdir(parents=True, exist_ok=True)
        paths.STOP.touch()
        self._stop_known = stop_time()

    def _make_controller(self, previous):
        """The controller: the Supervisor's (agent.host.build_controller), or none with --no-controller; lab/settings.toml
        as it reads it, with `run --guard`'s mode over it (this run only, until `ctl guard` sets one: host.GuardOver)."""
        from . import host
        read = host.guard_over(lambda: settings.current(log=lambda line: self.log(f"settings: {line}")),
                               getattr(self.args, "guard", None))
        if getattr(self.args, "no_controller", False):
            return host.NullController(self.log, getattr(self.args, "map", None), read)
        return host.build_controller(self, read, self.args, self.parts, previous=previous, log=self.log)

    def _make_keeper(self, **fakes):
        """Its children's Keeper (agent.children), told lab/STOP's time as the agent took its mutex (`_stop_known`, its
        own touch's since): any other is by hand, its hard stop counted as it's told to the controller
        (`_hard_stop_told`). `fakes`: its stand-ins (the tests' spawn, release, clock...)."""
        from .children import Keeper, specs
        return Keeper(specs(self.features, self.controller.map_id, self.title), self.character, log=self.log,
                      page=self.page, hard_stop=self._hard_stop_told, heard_at=self.controller.perception_heard_at,
                      stop_known=self._stop_known, **fakes)

    def _thread(self, name: str, body: Callable[[], None]) -> threading.Thread:
        def run():
            try:
                body()
            except BaseException as e:  # (said: the agent goes on without it)
                self.log(f"agent: its {name} thread failed: " + _trace(e))
        thread = threading.Thread(target=run, name=name, daemon=True)
        self._threads[name] = thread
        thread.start()
        return thread

    def _control(self) -> None:
        self.controller.run(self._stop)
        if not self.stopping:  # (its loop ended by itself: nothing sends a plan from here on)
            self.log("agent: its controller ended before the agent: nothing sends a plan now")

    # --- its control pipe ([AGT] 9.1) ------------------------------------------------------------------------------

    def _serve_ctl(self) -> None:
        """The control pipe (agent.control.ControlServer: `ctl`'s, `stop-player`'s, `run`'s) served on the agent-ctl
        thread until the shutdown sets its event (`_end_ctl`), each command routed by `_post`. One that can't be served
        (another process has its name) is said and paged: `ctl` can't reach the agent then, and `stop-player` stops
        the key player itself (its lab/STOP a stop by hand: the Keeper holds the player, the controller told)."""
        from . import control
        self._ctl_event = _winapi.CreateEventW(0, True, False, None)
        self._ctl = control.ControlServer(self._post, self.log)
        server, event = self._ctl, self._ctl_event

        def serve() -> None:
            try:
                server.serve(event)
            except Exception as e:
                self.log("agent: its control pipe isn't served: " + _trace(e))
                why = f"{type(e).__name__}: {e}"
                self.page("MapleStory: the agent's control pipe failed",
                          f"`ctl` can't reach the agent ({why}); `stop-player` still stops the key player", False)
        self._thread("agent-ctl", serve)

    def _post(self, cmd, flags: dict):
        """A command from the control pipe (agent.control.parse_request's, on an agent-ctl-<n> thread) and its reply:
        a status, the agent's (`status`: itself, its controller's snapshot, its children); while the agent stops, any
        other refused but the hard stop, which still cuts and holds; the hard stop (`_stop_now`); `ctl resume`
        (`_resume`); the rest, the controller's (a hunt's flags made its Hunt there, agent.host). With `quit` (`ctl stop
        --quit`, `--now --quit`), the agent's end asked once the reply is in ([AGT] 11: after her park, or none), said
        in it (STOPS_NOW); `ctl stop --quit`'s stop posted as the quitting one (Stop's `quit`), so the Supervisor parks
        her first whenever she can be parked, from idle or waiting bringing the game to the front itself at once where
        it's behind (the owner's answer 3 of 2026-11-25), in front already once nobody has used the keyboard or mouse
        for agent.control.FRONT_QUIET_S (the owner's answer (b) of 2026-11-24's third round; QUIT_WAIT_S at most), and
        its reply says what's left (the owner's answer 2 of 2026-11-22), or none made
        where the guard knows she's parked already, its reply at once (the owner's answer 1 of 2026-11-24's second
        round); `run --restart`'s (`restart` too) as its own (Stop's `restart`, by RUN_RESTART: the agent ends at once,
        no park of its own, the park it wants passed to the new agent: the owner's answer (a) of the third round; but
        where the new agent won't take her park over, by the stop's `map` and `guard`, Stop's `next_map` and
        `next_guard`, the Supervisor takes it as a quit, parking her first: the owner's answer 2 of 2026-11-25); a Lie
        Detector come meanwhile waited out first, its reply waited for till then (the Supervisor's QUIT_SAY_S,
        RESTART_SAY_S: the owner's answer 1 of 2026-11-24). `--now --quit` with the Lie Detector's alarm up: its reply
        says the alarm stays up, the next start halted on it till `clear-alarm` (agent.supervisor.ALARM_STAYS; a quit's
        own reply says so itself)."""
        from .states import Reply
        from .supervisor import RUN_RESTART, Resume, Status, Stop
        if isinstance(cmd, Status):
            said = "the agent runs" if self.stopping is None else f"{STOPPING} ({self.stopping})"
            return Reply(True, said, self.status())
        now = isinstance(cmd, Stop) and cmd.now
        if self.stopping is not None and not now:
            return Reply(False, f"{STOPPING} ({self.stopping})")
        if now:
            reply = self._stop_now(cmd, quitting=bool(flags.get("quit")))
        elif isinstance(cmd, Resume):
            reply = self._resume(cmd)
        else:
            if flags.get("quit") and isinstance(cmd, Stop) and cmd.held is None:
                cmd = dataclasses.replace(cmd, quit=True, **({"restart": True, "by": RUN_RESTART}
                                                             if flags.get("restart") else {}))
            reply = self.controller.post(cmd)
        if flags.get("quit"):
            why = "ctl stop --now --quit" if now else RUN_RESTART if flags.get("restart") else "ctl stop --quit"
            self.request_stop(why)
            stays = ""  # (`--now --quit` with the Lie Detector's alarm up: the agent ends with it, said; a quit's own
            if now and _alarm_up():  # reply says so itself, agent.supervisor's `_quit_answer`)
                from .supervisor import ALARM_STAYS
                stays = f"; {ALARM_STAYS}"
            reply = Reply(reply.ok, f"{reply.said}; {STOPS_NOW} ({why}){stays}", reply.status)
        return reply

    def _stop_now(self, cmd, quitting: bool = False):
        """The hard stop (`ctl stop --now`, `stop-player`: owner question 73): the controller's first (the Supervisor's
        `submit`: the process's gate shut, client.stop_all, so nothing of this process is handed over to the player till
        `ctl resume`, then every plan cut at once, the Lie Detector's alarm up too, the running activity cancelled, she
        goes nowhere, HALTED(STOPPED) once its loop is back), then the key player held (Keeper.hold_player: lab/STOP
        touched now, on this thread, so the player stops within its step whatever plan comes after the cut, perceive's
        lie tracker's and Violetta's among them; stopped and held at the main thread's next tick, its plans cut there
        again, until `ctl resume`), then the controller's reply, once the activity has ended. Its count, the
        controller's submit and the hold are taken under one lock (`_routes`), as a resume's look at the count and its
        post are: the controller and the Keeper see a hard stop and a `ctl resume` in the order the count does. With no
        controller (`run --no-controller`), the player's hold is the stop. `quitting` (`--now --quit`), or the agent
        stopping already: the player stops with the agent (its shutdown's stop)."""
        from .states import Reply
        with self._routes:  # (counted, posted and held in one: a `ctl resume` is wholly before it or after it)
            self._hard_stops += 1
            try:
                ticket = self.controller.submit(cmd)
            except Exception as e:  # (said: the player is held all the same)
                self.log(f"agent: the hard stop not taken by its controller ({type(e).__name__}: {e})")
                ticket = None
            held = self._hold_player()
        reply = Reply(False, "its controller didn't take it") if ticket is None else self.controller.answer(ticket)
        if not held:
            return Reply(False, f"{reply.said}; the key player NOT held (see lab/agent.log)")
        if quitting or self.stopping is not None:  # (its shutdown stops the player next)
            return Reply(True, f"{reply.said}; the key player stops with the agent")
        if self._no_controller():
            return Reply(True, "the key player stopped and held until `ctl resume` (no controller: nothing sends a "
                               "plan)")
        return Reply(reply.ok, f"{reply.said}; the key player stopped and held until `ctl resume`")

    def _hold_player(self) -> bool:
        """The key player held (the hard stop's: Keeper.hold_player, HELD_NOW); whether it was asked."""
        if self.keeper is None:
            return False
        try:
            self.keeper.hold_player(HELD_NOW)
        except Exception as e:
            self.log(f"agent: the key player not held ({type(e).__name__}: {e})")
            return False
        return True

    def _resume(self, cmd):
        """`ctl resume`: lab/STOP's time read as it comes (`seen`: the STOP it lifts, a STOP by hand's too), then the
        controller's (the Supervisor's Resume: out of HALTED stopped by hand, on an error, or on the Truth Booth once
        its alarm is cleared), then, once that's done (with no controller, at once), the key player started again
        (Keeper.unhold with that time, at the main thread's next tick); its reply says so when it was held. A lab/STOP
        touched by someone since it came (Keeper.stopped_by_hand) is a hard stop of its own (owner question 73: it
        holds while the agent runs): no unhold, the controller told at once (`_post_hard_stop`), said; one touched
        after this look, before that tick or after, the Keeper holds by hand and tells. A hard stop asked while it's
        under way wins: its look at the hard stops' count and its post to the controller are taken under the lock that
        each hard stop's count, post and hold are (`_routes`), so the controller saw it after any counted before its
        look, and no player is started after one counted since (none unheld; or the unhold, under that lock, queued
        before its hold, which the Keeper applies after it); `ctl resume` again starts it."""
        from .children import DOWN, GIVEN_UP, HELD, PLAYER, STOP_BY_HAND, STOPPING, stop_time
        from .states import Reply
        with self._routes:  # (its look at the count and its post in one: the controller's order is the count's)
            before, seen = self._hard_stops, stop_time()
            ticket = self.controller.submit(cmd)
        reply = self.controller.answer(ticket)
        if self.keeper is None or not (reply.ok or self._no_controller()):
            return reply
        state = (self.keeper.snapshot().get(PLAYER) or {}).get("state")
        with self._routes:
            if self._hard_stops != before:
                return Reply(False, f"{reply.said}; a hard stop came as it resumed: the key player stays held (`ctl "
                                    "resume` again starts it)")
            by_hand = self.keeper.stopped_by_hand(seen)
            if by_hand:  # (someone's stop since it came: it stands, the controller halted again on it)
                self._post_hard_stop(STOP_BY_HAND)
            else:
                self.keeper.unhold(PLAYER, "`ctl resume`", seen=seen)
        if by_hand:
            return Reply(False, f"{reply.said}; {STOP_SINCE}")
        if state not in (HELD, STOPPING, GIVEN_UP, DOWN):
            return reply
        if not reply.ok:  # (no controller)
            return Reply(True, "the key player starts again (no controller: nothing sends a plan)")
        return Reply(True, f"{reply.said}; the key player starts again", reply.status)

    def _hard_stop_told(self, by: str) -> None:
        """The Keeper's hard stop (a player stopped by a lab/STOP the agent didn't write: HardStop, by `by`, from the
        main thread's tick), counted and told to the controller under the hard stops' lock, as `ctl stop --now`'s is:
        a `ctl resume` under way as it's told starts no player after it."""
        with self._routes:
            self._post_hard_stop(by)

    def _post_hard_stop(self, by: str) -> None:
        """(`_routes` held) A hard stop by `by` counted and told to the controller (HardStop: posted, not waited for);
        one it fails to take is said."""
        self._hard_stops += 1
        try:
            self.controller.hard_stop(by)
        except Exception as e:  # (said: the player is held all the same)
            self.log(f"agent: the controller not told of the hard stop ({by}: {type(e).__name__}: {e})")

    def _no_controller(self) -> bool:
        return bool(getattr(self.args, "no_controller", False))

    def _end_ctl(self) -> None:
        """The control pipe's end asked (the shutdown's): its event set, so its thread takes no connection more (one
        still waiting for its reply has the controller's last answer: the agent is stopping)."""
        if self._ctl_event is not None:
            _winapi.SetEvent(self._ctl_event)

    def _close_ctl(self) -> None:
        """The control pipe's event closed once its thread is over (the shutdown's, after its join)."""
        event, thread = self._ctl_event, self._threads.get("agent-ctl")
        if event is not None and (thread is None or not thread.is_alive()):
            self._ctl_event = None
            _winapi.CloseHandle(event)

    def request_stop(self, why: str, fast: bool = False) -> None:
        """The agent's end asked (from any thread): its main loop ends and runs the shutdown (`fast`: Windows' session
        ends, the console closes)."""
        with self._lock:
            if self._why is None:
                self._why, self._fast = why, fast
        self._stop.set()

    def shutdown(self, why: str, fast: bool = False) -> None:
        """Its shutdown (see the top), once: a second asker waits for the first's to be over (END_SESSION_S at most
        when `fast`). Each step that fails is said and the rest go on."""
        with self._lock:
            busy, self._shut = self._shut, True
            if not busy:
                self.stopping = why
        if busy:
            self._done.wait(END_SESSION_S if fast else None)
            return
        waits = FAST if fast else NORMAL
        self._stop.set()
        self.log(f"agent stopping: {why}" + (" (fast)" if fast else ""))
        self._step("the alarm's words", self._alarm_said)
        by_hand = []  # (a lab/STOP by hand seen before its player's stop touches it: `_unkeep`)
        try:
            if self.controller is not None:
                self._step("the controller's end", lambda: self.controller.shutdown(why))
                self._join("agent-controller", waits["controller"])
            if self.keeper is not None:
                self._step("the look at lab/STOP", lambda: by_hand.append(self.keeper.stopped_by_hand(None)))
                self._step("the player's stop", lambda: self.keeper.stop_player(waits["player"]))
                self._step("the viewer's stop", self.keeper.stop_viewer)
                self._step("perceive's stop", lambda: self.keeper.stop_perceive(waits["perceive"]))
            self._step("the control pipe's end", self._end_ctl)
            if self._desktop is not None:
                self._step("the desktop's end", self._desktop.close)
            ends = self.clock() + waits["threads"]  # (both threads joined within it)
            self._join("agent-ctl", max(0.0, ends - self.clock()))
            self._join("agent-desktop", max(0.0, ends - self.clock()))
            self._step("the control pipe's close", self._close_ctl)
            if self.keeper is not None:
                self._step("its Jobs' close", self.keeper.close)
            if self._marked:  # (a start that failed before it: the marker before is left as it was, for the next)
                self._step("the marker", lambda: marker.update(clean=True, children={}))
            self._step("its pages", lambda: self._pages_out(waits["pages"]))
            if self._marked and self.keeper is not None:  # (last: its mutex let go of next)
                self._step("the park kept", lambda: self._unkeep(any(by_hand)))
        finally:
            self._let_go()
            self.log("agent stopped")
            self._done.set()

    def _alarm_said(self) -> None:
        """(its shutdown, as it starts) Ending with the Lie Detector's alarm up (Ctrl+C, the console's close, Windows'
        session end, `ctl stop --now --quit`, a quit whose halt won't clear by itself): said plainly in lab/agent.log
        (agent.supervisor.ALARM_STAYS: its key player stops with it, so nothing clears it but `clear-alarm`, and the
        next start halts on it till then, watching nothing meanwhile: no guard, no page for her potions, her death or
        another Lie Detector)."""
        if _alarm_up():
            from .supervisor import ALARM_STAYS
            self.log(f"agent: it ends with the Lie Detector's alarm up: {ALARM_STAYS}")

    def _unkeep(self, by_hand: bool) -> None:
        """(its shutdown's last step, its mutex still held) No park kept for its next start (the crash marker's
        `wanted`: the Supervisor's, which that start wants again after a clean end, agent.marker.carried), nor a pass
        dialog's hold (its `dialog`: every park of hers held at that start for a look at a Lie Detector's pass dialog
        not seen gone, agent.marker.unseen) when a lab/STOP was touched by hand as it shut down (`by_hand`: one seen
        before its player's stop touched it; or one there now, Keeper.stopped_by_hand: any time but the Keeper's own
        touches'), a hard stop no Keeper's tick reads then: `stop-player` or `ctl stop --now` once its control pipe is
        closed, which touch it themselves while its mutex says it runs (agent.ctl.stop_here), or the file touched (owner
        question 73, as the Supervisor's `_unkeep` has it for a hard stop its control pipe took as it shut down: the
        review of S1X-quit found that park kept, and the next start making it). Said when one is dropped."""
        if not (by_hand or self.keeper.stopped_by_hand(None)):
            return
        record = marker.read() or {}
        if record.get("wanted") is None and record.get("dialog") is None:
            return
        marker.update(wanted=None, dialog=None)
        self.log("agent: lab/STOP touched by hand as it shut down (a hard stop): no park kept for its next start, nor "
                 "its hold on a Lie Detector's pass dialog")

    def _pages_out(self, timeout: float) -> None:
        """(its shutdown's last step; `run`'s after a start refused or failed) Its pages so far let go before the
        process ends, `timeout` s at most in all (none when `fast`): its controller's notifier's, each handed to its
        channels (its `flush`: the PC's beeps and toast made, the phone's and the text's handed to threads of their
        own), and its own PC page's (`_pc`: a lab/settings.toml gone bad), then those pushes and texts
        (control.notify.wait_sent: a refused start's own, `page` with no controller, among them); daemon threads all,
        they'd die with the process, a page's last words with them: `ctl stop --quit`'s "she isn't parked" is for
        someone who may have walked away (the review of S1X-quit found it pending as the loop returned, nothing waiting
        for it), a refused start's "the agent didn't start" for someone who started it from afar (run G found nothing
        waiting for it). Any still going past it is said, and goes with the process."""
        if timeout <= 0:
            return
        from ..control import notify
        end = self.clock() + timeout
        flush = getattr(self.controller, "flush", None)
        handed = True if flush is None else flush(timeout)
        handed = self._pc.flush(max(0.0, end - self.clock())) and handed
        sent = notify.wait_sent(max(0.0, end - self.clock()))
        if not (handed and sent):
            self.log(f"agent: its pages not all sent in {timeout:g} s (what's left goes with the process)")

    def _step(self, what: str, fn: Callable[[], object]) -> None:
        try:
            fn()
        except Exception as e:
            self.log(f"agent: {what} failed: {type(e).__name__}: {e}")

    def _join(self, name: str, timeout: float) -> None:
        thread = self._threads.get(name)
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout)
        if thread.is_alive():
            self.log(f"agent: its {name} thread hasn't ended in {timeout:g} s (it sends nothing more)")

    def _let_go(self) -> None:
        """Its mutex let go of (another agent may start)."""
        handle, self._mutex = self._mutex, None
        if handle is not None:
            winsec.close_handle(handle)

    def _end_session(self) -> None:
        """(the desktop's thread, inside WM_ENDSESSION, which Windows ends the session after) The fast shutdown asked
        of the main thread, the only one that changes the children (it runs it once its tick is over), and waited for
        END_SESSION_S, as the console's close is."""
        self.request_stop("Windows' session is ending", fast=True)
        self._done.wait(END_SESSION_S)

    def _notice(self, event) -> None:
        if self.controller is not None:
            self.controller.notice(event)

    def _foreground(self, title: str | None) -> None:
        """(the desktop's thread: Windows' EVENT_SYSTEM_FOREGROUND) The window now in front, by its title (None: not
        read): the game's, another's, or not known, told to the controller (Supervisor.foreground: the game sent behind
        while she hunts, the owner's answer 2 of 2026-11-19)."""
        told = getattr(self.controller, "foreground", None)
        if told is not None:
            told(None if title is None else title == self.title)

    def _console_handler(self) -> None:
        """With a console (foreground, python.exe): its close, Ctrl+Break, a logoff or shutdown run the fast shutdown,
        waited for END_SESSION_S; Ctrl+C is Python's own (KeyboardInterrupt in the main loop)."""
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetConsoleWindow.restype = wintypes.HWND
            if not k32.GetConsoleWindow():
                return

            def on_event(kind: int) -> bool:
                if kind == CTRL_C_EVENT:
                    return False
                self.request_stop("the console closed" if kind == CTRL_CLOSE_EVENT else f"console event {kind}",
                                  fast=True)
                self._done.wait(END_SESSION_S)
                return True
            self._handler = HANDLER_ROUTINE(on_event)
            k32.SetConsoleCtrlHandler.argtypes = (HANDLER_ROUTINE, wintypes.BOOL)
            k32.SetConsoleCtrlHandler(self._handler, True)
        except (OSError, AttributeError) as e:
            self.log(f"agent: no console handler ({type(e).__name__}: {e})")

    # --- what it says ----------------------------------------------------------------------------------------------

    def _open_log(self) -> None:
        """lab/agent.log moved to agent.log.1 past LOG_MAX_BYTES (the one before goes); under pythonw (no console)
        the stack's prints and tracebacks go into it too."""
        path = paths.AGENT_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size > LOG_MAX_BYTES:
                path.replace(path.with_name(path.name + ".1"))
        except OSError:
            pass
        if sys.stdout is None or sys.stderr is None:
            stream = open(path, "a", encoding="utf-8", buffering=1)  # (kept open for the process's life)
            sys.stdout = sys.stdout or stream
            sys.stderr = sys.stderr or stream
            self._console = False

    def log(self, line: str) -> None:
        """A line in lab/agent.log, with its time (and on the console in the foreground)."""
        text = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}"
        with self._log_lock:
            try:
                paths.AGENT_LOG.parent.mkdir(parents=True, exist_ok=True)
                with open(paths.AGENT_LOG, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError:
                pass
        if self._console:
            try:
                print(text, flush=True)
            except (OSError, ValueError, AttributeError):
                pass

    def _say_once(self, key, line: str) -> None:
        if key not in self._said:
            self._said.add(key)
            self.log(line)

    def page(self, title: str, text: str, critical: bool = False) -> None:
        """A page of the process's (the Keeper's: "Perception keeps failing"; the stack before it): through the
        controller's notifier, or the phone (control.notify.phone) with none (a start refused: `run` waits for its
        push before it returns, `_pages_out`); said, and a page lost stops nothing."""
        self.log(f"agent: page: {title}: {text}")
        try:
            if self.controller is not None:
                self.controller.page(title, text, critical)
            else:
                from ..control import notify
                notify.phone(title, text, critical, log=self.log)
        except Exception as e:
            self.log(f"agent: page not sent ({type(e).__name__}: {e}): {title}")

    def _settings_look(self) -> None:
        """(its main loop's, every KEEP_S, whatever the controller does: idle, waiting, hunting, parking, halted)
        lab/settings.toml looked at (gamelab.settings.Watch: read again as its readers read it, whichever of them reads
        a version first). A version that can't be taken (not TOML, not UTF-8, a value it can't hold, not read), its
        readers keeping the settings read before (gamelab.settings.current), but the window fix's gate, which counts
        [checks] window_size_fix as off till it's mended (agent.care.FixGate), is said in lab/agent.log and paged on the
        PC at once (the owner's answer 4 of 2026-11-23, "I would do C"): its beeps and a Windows notification that
        takes no focus from the game (control.alarm.page, on a notifier of its own, `_pc`: no key, no click, nothing
        brought forward), whatever [alerts] says (it'd be read from that very file), with what's wrong (load's words:
        the line and column where TOML gives them, the table and key of a value it can't hold, neither for a value
        nested too deep or a whole number past 4,300 digits; each character that isn't printable escaped, a NUL the
        toast's command line can't hold among them, settings._printable; SETTINGS_SAID_MAX characters at most, the
        log's whole) and that the change isn't applied; once a version, not at each read of it, a new bad version paged
        again. Once it's taken again, said. A look that fails is said once a kind, and stops nothing (its main loop goes
        on)."""
        try:
            told = self._settings.look()
            if told is settings.MENDED:
                self.log("settings: lab/settings.toml reads well again: what it says is taken"
                         if paths.SETTINGS.exists() else "settings: lab/settings.toml is gone: the defaults taken")
            elif told is not None:
                what = told.why.removeprefix(f"{paths.SETTINGS}: ")  # (load's: the file named first)
                if len(what) > SETTINGS_SAID_MAX:  # (the toast's command line kept short: the log has it whole)
                    what = what[:SETTINGS_SAID_MAX - 1] + "…"
                text = f"{what}: your change isn't applied ({told.kept} are kept)"
                self.log(f"settings: {told.why}: your change isn't applied ({told.kept} are kept): paged on the PC")
                self._pc.page(SETTINGS_BROKEN, text, False)
        except Exception as e:  # (said once a kind)
            self._say_once(("settings", type(e)), "agent: its look at lab/settings.toml failed: " + _trace(e))

    def status(self) -> dict:
        """The agent now ([AGT] 9.1): itself, its controller's snapshot and its children."""
        try:
            controller = None if self.controller is None else self.controller.snapshot()
        except Exception as e:
            controller = {"error": f"{type(e).__name__}: {e}"}
        return {"agent": {"pid": self.process_id, "started": self.started, "elevated": self.elevated,
                          "character": self.character, "interpreter": sys.executable,
                          "no_controller": bool(getattr(self.args, "no_controller", False)),
                          "stopping": self.stopping},
                "controller": controller, "children": self.children()}

    def _mark_children(self) -> None:
        try:
            marker.update(children=self.keeper.pids())
        except OSError as e:
            self._say_once(("marker", type(e)), f"agent: the crash marker not written ({type(e).__name__}: {e})")


def _created(pid: int) -> int | None:
    """When Windows says process `pid` started (control.client.started: a pid given again later isn't it)."""
    from ..control import client
    return client.started(pid)


def _death(record: dict) -> dict:
    """A dead agent as its marker names it (`record`), for whose keys were let go of (the marker's `keys_let_go`): its
    pid and when Windows said it started."""
    return {"pid": record.get("pid"), "created": record.get("created")}


def _trace(e: BaseException) -> str:
    return "".join(traceback.format_exception(type(e), e, e.__traceback__)).rstrip()


def _alarm_up() -> bool:
    """Whether the Lie Detector's alarm is up (its file there: control.alarm); one that can't be looked at: no."""
    try:
        return paths.ALARM.exists()
    except OSError:
        return False
