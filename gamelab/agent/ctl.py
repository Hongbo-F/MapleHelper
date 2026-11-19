"""`python -m gamelab ctl ...` (the plan's S1, [AGT] 9.2): the agent's commands, sent over its control pipe
(agent.control: JSON both ways, this user's processes alone) from any of this user's processes, unelevated. It plays
no character and loads nothing of the stack.

- `ctl status [--json]`: how the agent is (`say_status`), or its status as JSON.
- `ctl hunt [policy flags] [--no-resume] [--wait]`: a hunt session, by `tour --loop`'s flags (--minutes, --map, --camp,
  --attack or --skill, --low-hp, --potion-hp, --seed, --ways, --ground-tie, --kinds) over lab/settings.toml's [hunt];
  `--wait` follows it (`ctl status` every WAIT_POLL_S) to its end and exits as `tour --loop` did: 0, 3 after a Lie
  Detector that ended it, a stop's own code (agent.supervisor.hunt_exit).
- `ctl stop [--now] [--quit] [--no-wait]`: the hunt stops and she parks (with none running she parks; parking or
  retreating, she stops where she is), its reply once her park is over: 0 she's there, 1 not. `--now`, the hard stop
  (owner question 73): every plan cut at once (the Lie Detector's alarm up too), she goes nowhere, and the key player
  stopped and held, nothing sent until `ctl resume`. `--quit`: then the agent's end (after her park; with `--now`, no
  park). `--no-wait`: asked, its reply not waited for.
- `ctl park [--no-wait]`: she parks now (or once the game is back).
- `ctl guard [off|alert|on]`: the guard's mode set (lab/settings.toml [guard] mode, through the agent), or said.
- `ctl resume [--map M]`: out of a hard stop (the key player started again), an error's halt, or the Truth Booth's
  once its alarm is cleared (on map M: she may be on another).
- `ctl start`: the logon task run (agent.task: no prompt), then the agent waited for.
- `ctl check`: what an unelevated process may open of the agent's and perceive's (S1's access check, sending no key):
  the control pipe (its reply, its DACL and label), the agent's mutex, perceive's pipe and mutex, and one look frame
  copied out of perceive's ring.
With no agent running, NOT_RUNNING (4), but `ctl start`, and `ctl guard X`, which writes the mode through
gamelab.settings for the agent's next start. With its mutex held but its control pipe not served (its start, or a pipe
that failed), 1, NOT_SERVED said, but `ctl stop --now`, which does the hard stop here as `stop-player` does
(`stop_here`: lab/STOP, a stop by hand for the agent's Keeper, then every plan cut).

`request(verb, args, timeout)`: one request over the pipe and its reply (None: none in time; NoAgent: no pipe to
reach); `status_now`, `hard_stop` and `stop_here` are what `run` (agent.main, agent.elevate) and `stop-player`
(gamelab.__main__) ask of it.
"""

import json
import sys
import time
from collections.abc import Callable
from multiprocessing import connection

from .. import winsec
from . import control
from .states import Reply

if sys.platform == "win32":
    import _winapi

NOT_RUNNING = 4         # the exit code with no agent running
WAIT_POLL_S = 2.0       # s between `ctl hunt --wait`'s looks at the agent
UP_POLL_S = 2.0         # s a look at whether the agent is up waits for its answer (agent.elevate.wait_until_up's)
PERCEIVE_WAIT_S = 10.0  # s `ctl check` waits for perceive's welcome, and for a state of its
ERROR_FILE_NOT_FOUND = 2
NO_AGENT = "no agent runs (`python -m gamelab run` starts it)"
NOT_SERVED = ("the agent runs (its mutex is held), but its control pipe isn't served: starting, or it failed (see "
              "lab/agent.log); `ctl stop --now` and `stop-player` still stop the key player")


class NoAgent(Exception):
    """No control pipe to reach: no agent runs, or its pipe isn't served (yet)."""


def _open(address: str, deadline: float):
    """A connection to the pipe `address` (multiprocessing's PipeConnection, as its Client makes one, with a deadline
    of its own: Client's waits 20 s for a busy pipe); None if none could be made by `deadline` (busy all along, or
    refused); NoAgent if there's no such pipe."""
    while True:
        left_ms = int((deadline - time.monotonic()) * 1000)
        try:
            _winapi.WaitNamedPipe(address, max(1, min(1000, left_ms)))  # (0 is the pipe's own default: for ever)
            handle = _winapi.CreateFile(address, _winapi.GENERIC_READ | _winapi.GENERIC_WRITE, 0, _winapi.NULL,
                                        _winapi.OPEN_EXISTING, _winapi.FILE_FLAG_OVERLAPPED, _winapi.NULL)
        except OSError as e:
            if e.winerror == ERROR_FILE_NOT_FOUND:
                raise NoAgent(address) from None
            if e.winerror in (_winapi.ERROR_SEM_TIMEOUT, _winapi.ERROR_PIPE_BUSY) and time.monotonic() < deadline:
                continue
            return None
        break
    _winapi.SetNamedPipeHandleState(handle, _winapi.PIPE_READMODE_MESSAGE, None, None)
    return connection.PipeConnection(handle)


def request(verb: str, args: dict | None = None, timeout: float = control.REPLY_S, *, address: str | None = None,
            wait: bool = True, seen: Callable[[object], None] | None = None) -> Reply | None:
    """`verb` with `args` asked of the agent over its control pipe (`address`; None: winsec.AGENT_PIPE as it is now),
    its reply waited for `timeout` s at most (the connection's making counted): None if none came (the agent hung or
    slow, busy all along, or the connection broken: what was asked stands if it took it). `wait` False: sent and not
    waited for (a reply saying so). NoAgent: no pipe to reach. `seen(conn)`: the connection, once made (`ctl check`
    reads its pipe's security there)."""
    deadline = time.monotonic() + timeout
    conn = _open(address or winsec.AGENT_PIPE, deadline)
    if conn is None:
        return None
    try:
        if seen is not None:
            seen(conn)
        conn.send_bytes(control.encode_request(verb, args))
        if not wait:
            return Reply(True, f"asked: `ctl {verb}` (its reply not waited for)")
        if not conn.poll(max(0.0, deadline - time.monotonic())):
            return None
        return control.parse_reply(conn.recv_bytes(control.MAX_REPLY))
    except (OSError, EOFError, control.BadReply):
        return None
    finally:
        try:
            conn.close()
        except OSError:
            pass


def status_now(timeout: float = control.STATUS_S) -> dict | None:
    """The agent's status as its control pipe answers it now (agent.main.Agent.status); None while it doesn't (no
    agent, its pipe not served yet, no answer in `timeout`)."""
    try:
        reply = request("status", {}, timeout)
    except NoAgent:
        return None
    return None if reply is None else reply.status


def hard_stop(timeout: float) -> Reply | None:
    """`ctl stop --now` asked of the agent (`stop-player`'s, while it runs), its reply waited for `timeout` s: None if
    none came (no pipe to reach, or the agent silent: the caller stops the player itself, `stop_here`, as it does for a
    reply that says it wasn't done)."""
    try:
        return request("stop", {"now": True}, timeout)
    except NoAgent:
        return None


def stop_here() -> None:
    """The hard stop done here, with no word from the agent that it did it (its control pipe silent or not served, or
    its reply that it wasn't done: `stop-player`'s, and `ctl stop --now`'s with the pipe not served): lab/STOP touched
    first (the key player reads it inside a plan too, and a cut that fails stops nothing), then every plan cut, the
    Lie Detector's alarm up too. The agent's Keeper takes that STOP as a stop by hand: the player held until `ctl
    resume`, its controller told (HardStop). A cut that fails is said."""
    from .. import paths
    from ..control import client
    paths.STOP.parent.mkdir(parents=True, exist_ok=True)
    paths.STOP.touch()
    try:
        client.cut_running()
    except OSError as e:
        print(f"the plans not cut ({type(e).__name__}: {e}): lab/STOP stops the player all the same")


# --- how it says the agent is -------------------------------------------------------------------------------------

def _span(s: float) -> str:
    s = max(0, int(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def say_status(status: dict | None) -> list[str]:
    """The agent's status (agent.main.Agent.status: itself, its controller's snapshot, its children) in lines."""
    if not isinstance(status, dict):
        return ["the agent said nothing of itself"]
    agent = status.get("agent") if isinstance(status.get("agent"), dict) else {}
    head = (f"the agent: pid {agent.get('pid')}, {agent.get('character') or '?'}, "
            + ("elevated" if agent.get("elevated") else "not elevated"))
    if isinstance(agent.get("started"), int | float):
        head += f", up {_span(time.time() - agent['started'])}"
    if agent.get("no_controller"):
        head += ", no controller (run --no-controller): nothing sends a plan"
    if agent.get("stopping"):
        head += f"; stopping ({agent['stopping']})"
    lines = [head]
    c = status.get("controller") if isinstance(status.get("controller"), dict) else {}
    if c.get("error"):
        lines.append(f"  its controller didn't say: {c['error']}")
    elif c:
        lines.append("  " + _state_line(c))
        session = c.get("session")
        if isinstance(session, dict):
            left = session.get("left_s")
            lines.append(f"  its hunt: map {session.get('map')}, "
                         + ("until stopped" if session.get("minutes") is None else
                            f"{session['minutes']:g} min" + (f" ({_span(left)} left)" if left is not None else ""))
                         + f", {session.get('segments')} segment(s), {session.get('resumes')} resume(s) after "
                           f"{session.get('lie_detectors')} Lie Detector(s)")
        if c.get("hunt_asked"):
            lines.append("  a hunt asked for starts once the game is back")
        if c.get("guard_mode"):
            lines.append(f"  the guard: {c['guard_mode']}")
        if c.get("last_outcome"):
            lines.append(f"  her last park or retreat: {c['last_outcome']}")
        want = c.get("wanted_park")
        if isinstance(want, dict):
            lines.append(f"  a park wanted{' (urgent)' if want.get('urgent') else ''}: {want.get('why')}")
        alarm = c.get("alarm")
        if isinstance(alarm, dict):
            lines.append(f"  the Lie Detector's alarm is up ({alarm.get('seen_first') or alarm.get('form') or '?'})")
        last = c.get("last_hunt")
        if isinstance(last, dict):
            lines.append(f"  its last hunt: over ({last.get('over') or '?'}), exit {last.get('exit')}")
    kids = status.get("children") if isinstance(status.get("children"), dict) else {}
    said = []
    for name, kid in kids.items():
        if not isinstance(kid, dict):
            continue
        how = kid.get("state") or "?"
        if kid.get("pid") is not None:
            how = f"pid {kid['pid']}, {how}" + (f" {_span(kid['up_s'])}" if kid.get("up_s") is not None else "")
        if kid.get("why"):
            how += f": {kid['why']}"
        said.append(f"{name} ({how})")
    lines.append("  its children: " + ("; ".join(said) or "none"))
    return lines


def _state_line(c: dict) -> str:
    """The controller's state, its halt and why, its map, in a line."""
    state = c.get("state") or "?"
    if c.get("halt"):
        state += f" ({c['halt']})"
    return (f"it's {state}" + (f": {c['why']}" if c.get("why") else "")
            + (f" (map {c['map']})" if c.get("map") else ""))


# --- the command --------------------------------------------------------------------------------------------------

def _ask(verb: str, args: dict, timeout: float, wait: bool = True,
         not_served: Callable[[], int] | None = None) -> tuple[Reply | None, int]:
    """`verb` asked (`request`), what can't be answered said: (its reply, 0), or (None, the exit code): NOT_RUNNING with
    no agent, 1 with no reply, and with its pipe not served 1, or `not_served()`'s (`ctl stop --now`'s, done here)."""
    try:
        reply = request(verb, args, timeout, wait=wait)
    except NoAgent:
        if winsec.agent_running():
            print(NOT_SERVED)
            return None, 1 if not_served is None else not_served()
        print(NO_AGENT)
        return None, NOT_RUNNING
    if reply is None:
        print(f"the agent didn't answer in {timeout:g} s (see lab/agent.log): what was asked stands if it took it")
        return None, 1
    return reply, 0


def _said(reply: Reply) -> int:
    print(reply.said)
    return 0 if reply.ok else 1


def _stopped_here(quit_: bool) -> int:
    """`ctl stop --now` with the agent's mutex held but its control pipe not served (its start, before the pipe is;
    a pipe that failed: paged): the hard stop done here as `stop-player` does it (`stop_here`: lab/STOP, which the
    agent's Keeper takes as a stop by hand, then every plan cut), said. 0; 1 with `--quit` (the agent's end can't be
    asked without its pipe)."""
    print("the hard stop done here: lab/STOP touched and every plan cut (the agent holds the key player until `ctl "
          "resume`)")
    stop_here()
    if quit_:
        print("the agent's end not asked: its control pipe isn't served (`ctl stop --quit` once it is)")
        return 1
    return 0


def hunt_args(args) -> dict:
    """`ctl hunt`'s flags (`tour --loop`'s) as the wire's args (agent.control.HUNT_ARGS): those given alone."""
    out = {}
    for name in ("minutes", "map", "low_hp", "potion_hp", "seed", "ways", "ground_tie"):
        value = getattr(args, name, None)
        if value is not None:
            out[name] = value
    attack = "skill" if getattr(args, "skill", False) else getattr(args, "attack", None)
    if attack is not None:
        out["attack"] = attack
    if getattr(args, "kinds", None):
        out["kinds"] = [kind.strip() for kind in args.kinds.split(",") if kind.strip()]
    for name in ("camp", "no_resume"):
        if getattr(args, name, False):
            out[name] = True
    return out


def cmd_ctl(args) -> int:
    """`python -m gamelab ctl <verb>` (see the top): its exit code."""
    verb = args.verb
    if verb == "start":
        return _start()
    if verb == "check":
        return _check()
    if verb == "guard" and not winsec.agent_running():
        return _guard_file(args.mode)
    if verb == "status":
        reply, code = _ask("status", {}, control.STATUS_S)
        if reply is None:
            return code
        if args.json:
            print(json.dumps(reply.status, indent=1, default=str))
        else:
            print("\n".join(say_status(reply.status)))
        return 0
    if verb == "hunt":
        return _hunt(args)
    if verb in ("stop", "park"):
        asked = {} if verb == "park" else {flag: True for flag in ("now", "quit") if getattr(args, flag, False)}
        here = (lambda: _stopped_here(bool(asked.get("quit")))) if asked.get("now") else None
        reply, code = _ask(verb, asked, control.STOP_REPLY_S, wait=not args.no_wait, not_served=here)
        return code if reply is None else _said(reply)
    if verb == "guard":
        reply, code = _ask("guard", {} if args.mode is None else {"mode": args.mode}, control.STATUS_S)
        return code if reply is None else _said(reply)
    if verb == "resume":
        reply, code = _ask("resume", {} if args.map is None else {"map": args.map}, control.REPLY_S)
        return code if reply is None else _said(reply)
    print(f"no such ctl command: {verb}")
    return 2


def _hunt(args) -> int:
    """`ctl hunt`: asked, its reply said (once her stack is built, or once the game is back); `--wait`: then followed
    to its end (`_follow`), how its last hunt ended read before it was asked."""
    before = 0
    if args.wait:
        reply, code = _ask("status", {}, control.STATUS_S)
        if reply is None:
            return code
        last = ((reply.status or {}).get("controller") or {}).get("last_hunt") or {}
        before = last.get("n", 0) if isinstance(last, dict) else 0
    reply, code = _ask("hunt", hunt_args(args), control.REPLY_S)
    if reply is None:
        return code
    print(reply.said)
    if not reply.ok or not args.wait:
        return 0 if reply.ok else 1
    try:
        return _follow(before)
    except KeyboardInterrupt:
        print("no longer followed: the hunt goes on (`ctl stop` ends it)")
        return 130


def _follow(before: int) -> int:
    """`ctl hunt --wait`: the agent's state said as it changes (`ctl status` every WAIT_POLL_S) until the hunt asked
    for is over (its controller's last hunt's count past `before`): its exit code (agent.supervisor.hunt_exit's, as
    `tour --loop` exited); 1 if it never ran (dropped by a halt while it waited for the game) or the agent ended."""
    said = None
    while True:
        try:
            reply = request("status", {}, control.STATUS_S)
        except NoAgent:
            print("the agent has ended: the hunt with it")
            return 1
        c = ((reply.status or {}).get("controller") or {}) if reply is not None else None
        if isinstance(c, dict):
            last = c.get("last_hunt") if isinstance(c.get("last_hunt"), dict) else {}
            if last.get("n", 0) > before:
                print(f"the hunt is over ({last.get('over') or '?'})"
                      + (f"; her last park: {c['last_outcome']}" if c.get("last_outcome") else ""))
                code = last.get("exit")
                return code if isinstance(code, int) else 1
            if c.get("session") is None and not c.get("hunt_asked"):
                print(f"the hunt asked for didn't run: {_state_line(c)}")
                return 1
            line = _state_line(c)
            if line != said:
                print(line, flush=True)
                said = line
        time.sleep(WAIT_POLL_S)


def _guard_file(mode: str | None) -> int:
    """`ctl guard [mode]` with no agent: the mode written for its next start (gamelab.settings.save), or said (exit
    NOT_RUNNING)."""
    from .. import settings
    try:
        if mode is None:
            print(f"{NO_AGENT}; the guard is {settings.current().guard.mode} at its start (lab/settings.toml [guard] "
                  "mode)")
            return NOT_RUNNING
        features = settings.save({"guard": {"mode": mode}})
    except settings.SettingsError as e:
        print(f"the guard's mode not set: {e}" if mode is not None else str(e))
        return 1
    print(f"the guard is {features.guard.mode} (lab/settings.toml [guard] mode): set for the agent's next start (no "
          "agent runs)")
    return 0


def _start() -> int:
    """`ctl start`: an agent running said; else its logon task run (agent.task.start: no prompt) and the agent waited
    for (agent.elevate.wait_until_up), its status said."""
    from . import elevate, main, task
    if winsec.agent_running():
        print("an agent runs already:")
        print("\n".join(say_status(status_now())))
        return 0
    rc = task.start()
    if rc != 0:
        print(f"the logon task {task.TASK} didn't run (schtasks: {rc}): `python -m gamelab run --install-task` sets it "
              "up (one prompt, once), or `python -m gamelab run` starts the agent")
        return 1
    print(f"the agent is starting through the logon task {task.TASK} (no prompt)")
    status = elevate.wait_until_up(main.AGENT_UP_WAIT_S)
    if status is None:
        print(main.NOT_UP)
        return 1
    print("\n".join(say_status(status)))
    return 0


def _check() -> int:
    """`ctl check` (see the top): each part opened or not, said; 0 if all were."""
    from ..localization import service
    from ..localization.worldstate import Asks
    ok, sddl = True, []

    def part(what: str, fn: Callable[[], str]) -> None:
        nonlocal ok
        try:
            print(f"{what}: {fn()}")
        except Exception as e:
            ok = False
            print(f"{what}: not read ({type(e).__name__}: {e})")

    def pipe(conn) -> None:  # (its security as the connection is made: a handle of this process's to the pipe)
        try:
            sddl.append(winsec.security_of(conn.fileno()))
        except OSError as e:
            sddl.append(f"not read ({type(e).__name__}: {e})")
    try:
        reply = request("status", {}, control.STATUS_S, seen=pipe)
    except NoAgent:
        print(NOT_SERVED if winsec.agent_running() else NO_AGENT)
        return 1 if winsec.agent_running() else NOT_RUNNING
    if reply is None:
        ok = False
        print(f"the agent's control pipe: opened, but no answer in {control.STATUS_S:g} s")
    else:
        print("\n".join(say_status(reply.status)))
    print("the agent's control pipe: " + (sddl[0] if sddl else "not opened"))
    part("the agent's mutex", lambda: winsec.mutex_security(winsec.AGENT_MUTEX))
    part("perceive's mutex", lambda: winsec.mutex_security(service.MUTEX))
    client = service.ServiceClient("ctl-check", ensure=None, log=lambda line: None)
    try:
        try:
            reached = client.ready(PERCEIVE_WAIT_S)
        except RuntimeError as e:  # (refused)
            reached, client.why = False, str(e)
        if not reached:
            ok = False
            print(f"perceive: not reached ({client.why})")
        else:
            conn = getattr(client, "_conn", None)
            part("perceive's pipe", lambda: "no connection to read it from" if conn is None else
                 winsec.security_of(conn._handle))
            st = client.latest(Asks(time.monotonic()), timeout=PERCEIVE_WAIT_S)
            if st is None:
                problem = client.problem()
                print(f"perceive's look ring: no state to copy a frame of ({problem.why if problem else 'none'})")
            else:
                frame, lost = client.frame_of(st), client.lost
                print("perceive's look ring: " + ("its frame was overwritten before it was copied" if lost else
                                                  f"one frame copied out ({frame.shape[1]}x{frame.shape[0]})"))
    finally:
        client.close()
    return 0 if ok else 1
