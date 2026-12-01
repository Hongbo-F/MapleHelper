"""The agent's control pipe (the plan's S1, [AGT] 9.1): how `python -m gamelab ctl` (agent.ctl, any of this user's
unelevated processes) asks the elevated agent for a thing, and what it answers.

No pickle crosses it either way. One UTF-8 JSON object a message: a request, at most MAX_REQUEST bytes, is
`{"v": 1, "cmd": <verb>, "args": {...}}`, its reply `{"v": 1, "ok": bool, "said": str, "status": {...}, "hunt": n}`
(`status` only for a status; `hunt` only for a hunt's that leaves it standing: the number its session has or gets,
agent.states.Reply's). Its verbs (VERBS, owner question 45) are high-level alone, never keys, events or plans, so a
process that isn't elevated can't steer the elevated one's input around UIPI with anything finer. Each verb's args,
and the command it becomes (agent.supervisor's):
- hunt: `tour --loop`'s policy flags (HUNT_ARGS: minutes over 0 and 1440 at most, map, camp, attack, low_hp,
  potion_hp, seed, ways, ground_tie, kinds, no_resume; each absent, lab/settings.toml's [hunt] or the hunt's own),
  and `held`, the name a command that holds the hunt gives it (`tour --loop`'s: agent.ctl._held; HELD, letters,
  digits and dashes, 64 at most): HuntAsk, which the controller makes a Hunt (agent.host);
- stop: `now`, `quit` and `restart`, true or false (false by default), `held`, and with `restart` alone `map` and
  `guard`: Stop(now, held, next_map, next_guard), `now` the hard stop (`ctl stop --now`, `stop-player`); `quit`, kept
  here, the agent's end once it's answered (`ctl stop --quit`: agent.main posts its stop as the quitting one, Stop's
  `quit`, so she parks first, the agent bringing the game to the front itself at once where it's behind, and out a
  Lie Detector come meanwhile: its reply QUIT_REPLY_S at most); `restart` (`run --restart`'s, `quit` with it), kept
  here too, that quit as `run --restart`'s, Stop's `restart`: the agent ends at once with no park of its own, the park
  it wants passed to the new agent, whose map (`map`, a map id) and guard's mode (`guard`, off, alert or on) as that
  command resolves them (agent.main's `_next_agent`) say whether it takes the park over: where it won't, or either
  isn't told, the restart parks her first as a quit does (agent.supervisor's `_first_park`; its reply QUIT_REPLY_S at
  most); `held` the stop of that command's end, which ends the hunt so named alone (agent.supervisor's held stop: no
  park of the agent's own, and a hunt that comes after it never starts);
- park, status: nothing: Park(), Status();
- guard: `mode` (off, alert or on), or nothing to say it: Guard(mode);
- resume: `map`, or nothing: Resume(map).
Anything else (a key, a type, a verb, a size, a version) is a bad request (BadRequest), answered "bad request: <why>".
`hold` and `release` (the supervisor spec's AgentHold) aren't verbs: a command that drives the game is refused while
the agent runs instead (gamelab.__main__._drives_game: owner question 46), and there's no `pet-read` (owner question
51).

- `parse_request(data)`: a request's bytes as (the command, the flags kept here: `quit`, `restart`), every field checked
  first; `encode_request(verb, args)`, `encode_reply(reply)`, `parse_reply(data)` (BadReply): the wire's both ends.
- `ControlServer(post, log)`: the pipe served on the agent's `agent-ctl` thread (`serve(stop_handle)`, until that event
  is set) at winsec.AGENT_PIPE as it is then, for this user alone (winsec.for_user(admins=False): no SYSTEM nor
  administrators' ACE, a Medium label, remote clients rejected), each connection on a thread of its own
  (`agent-ctl-<n>`): its request read within READ_S (a client that sends nothing by then is dropped), `post(cmd,
  flags)` asked (agent.main.Agent._post), its reply sent. MAX_CONNECTIONS are answered at once: a request past them is
  told it's busy, but the hard stop (`ctl stop --now`, `stop-player`), which is taken whatever else waits (owner
  question 73: it stays available while the agent runs; eight `ctl stop`s waiting for their parks don't turn it away),
  and so is `tour --loop`'s end's held stop, asked once with its reply not waited for (`_taken_busy`).
  A client gone before its reply doesn't take its command back: a stop or a park stands. Each request is logged with
  the caller's pid and image ("ctl: ctl stop from pid 1234 (python.exe): ...").

It imports nothing of the stack at its top (agent.states' Reply, winsec, gamelab.settings' lists), so `ctl` and
`stop-player` load little: the commands are agent.supervisor's, imported as a request is parsed, in the agent's process.
"""

import itertools
import json
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from multiprocessing import connection

from .. import settings, winsec
from .states import Reply

if sys.platform == "win32":
    import _winapi

V = 1                    # the wire's version
VERBS = ("hunt", "stop", "park", "guard", "status", "resume")
MAX_REQUEST = 4096       # a request's bytes at most
MAX_REPLY = 1 << 20      # a reply's bytes at most (a status: the agent, its controller's snapshot, its children)
READ_S = 2.0             # s a client is given to send its request once connected
MAX_CONNECTIONS = 8      # connections answered at once; the next is told it's busy
# What a client waits for its reply: `ctl stop` and `ctl park` (and the hard stop) till her park is over, the
# Supervisor's STOP_SAY_S (300) and REPLY_S (60), with a margin (`ctl stop --quit` longer: QUIT_REPLY_S below; one
# waiting with a quit is told so by then, at once while it waits out a Lie Detector: the Supervisor's `_with_quit`;
# its own wait covers a quit's, QUIT_WAIT_S and a park, else); any other command the Supervisor's REPLY_S (a hunt's
# start builds her stack: about 6 s), with a margin; a status at once.
STOP_REPLY_S = 370.0
# s nobody has used the keyboard or mouse for (Windows' last input, anyone's) before the agent brings the game to the
# front (the owner's answer 2 of 2026-11-19): her looks while a hunt's segment runs (agent.session.FrontWatch,
# Supervisor.front_refused: while she stands still nothing of the agent's is sent but a size fix's Alt+Enters, so it's a
# person's, or her own last keys, those included, which only hold her looks back till this long after them; a size fix's
# own don't hold back its next press: its `own`), never over what someone is typing into (guess: twice guard.BACK_S; a
# pause in typing rarely lasts it, and a window that took the front by itself costs her this much); and before a `ctl
# stop --quit` parks her with the game in front already, not by the agent's own bring-forward, or touched since it, and
# after a Lie Detector it waited out (the owner's answer (b) of 2026-11-24's third round, kept where the answer 3 of
# 2026-11-25 doesn't reach: Supervisor._quit_quiet; the quit's own bring-forward goes at once, `_quit_front`); here,
# where `ctl` reads it for its words (agent.ctl.QUIT_ASKED) with nothing of the stack loaded
FRONT_QUIET_S = 10.0
# (`ctl stop --quit`; the owner's answers 2 of 2026-11-22, (b) of 2026-11-24's third round and 3 of 2026-11-25) s, from
# the quit's taking, the agent waits for her park before it ends, idle, waiting for the game or as her hunt's stop: with
# the game behind or minimized, it brings the game to the front itself at once and she parks; in front already, or
# touched since the agent brought it there, once nobody has used the keyboard or mouse for FRONT_QUIET_S
# (agent.supervisor's `_quit_tick`, `_quit_front`, `_brought`, `_quit_hunt`); while input goes on then, or its gate
# holds the game back, it waits, and past this it ends with her not
# parked; said at once in the console that asks it (agent.ctl.QUIT_ASKED), and again from the end of a Lie Detector it
# waited out, for her moves: its pass dialog seen gone. (`run --restart` waits for no game at all, but where the new
# agent won't take her park over: then it parks her first as a quit does, agent.supervisor's `_first_park`.)
QUIT_WAIT_S = 30.0
# (the owner's answer 1 of 2026-11-24) s a quit waits out a Lie Detector come in it at most, from its sighting: the
# longest cycle the game makes by the alarm's own rules (control.lie_recorder.CAP_S: a test left unanswered and the
# Truth Booth it sends her to, then the cycle's end, with two minutes to spare); its alarm still up past it, the quit
# ends with her not parked (agent.supervisor's `_lie_ends`)
QUIT_LIE_S = 600.0
# (the owner's answer 2 of 2026-11-24's second round) s from a Lie Detector's clear to the Violetta watcher's last look
# at its pass dialog (control.violetta_live.AFTER_S after the alarm went: its OK clicked within it where it can be,
# about a minute after it showed), the Lie Detector over for her moves only once the dialog is seen gone
# (agent.supervisor's `_cleared`): still up past it, it's paged once (nothing of the agent's clicks it then), and a quit
# (or `run --restart`) waiting it out ends, the quit with her not parked, the dialog's words in their replies; one taken
# later in that wait ends QUIT_WAIT_S from its taking at the soonest (agent.supervisor's `_dialog_bound`)
PASS_DIALOG_S = 90.0
# s `ctl stop --quit` waits for its reply: the agent's own wait for it (agent.supervisor.QUIT_SAY_S: its wait for the
# quiet and the game and her park, a Lie Detector waited out to its pass dialog's close, its wait again and her park,
# 1262 s), with a margin; and `run --restart` for its own, which may park her first as a quit does where the new agent
# won't take her park over (the owner's answer 2 of 2026-11-25: one that does waits, agent.supervisor.RESTART_SAY_S,
# only for a park or retreat moving her as it came and a Lie Detector under way to its pass dialog's close, 932 s,
# seconds where neither is), then for the agent's end (agent.main.RESTART_WAIT_S)
QUIT_REPLY_S = 1270.0
# (`run --restart`'s quit's reply: agent.supervisor's `_quit_answer`) how it says the park passes to the new agent,
# wanted by it (its guard's, on, the map she's on its own), or that the new agent won't park her, the agent before
# having tried to park her first (agent.supervisor's `_wont_take`: its guard off or on alert only, another map than
# hers, either not told, her hunt's stack not built yet); agent.main.passes_park reads them by the restart's
# `--guard` (RESTART_GUARD said then: on, the first; off or on alert only, the second); and, kept or passed on at a
# quit's or a restart's Lie Detector pass dialog's bound with that dialog not seen gone (agent.supervisor's
# `_park_unseen`, the crash marker's `dialog`, marker.UNSEEN), what it adds to that park's "once the game is in
# front": that agent holds it, every park of hers with it, till a look has the dialog not up (agent.supervisor's
# `park_unseen`), as agent.main says it after the reply (RESTART_HELD: the review of 994b93f8 found "it parks her ...
# whenever a park is wanted" said of it)
NEW_WANTS = "the new agent wants her parked"
WONT_PARK = "the new agent won't park her"
KEPT_WHEN = ("and a look has the Lie Detector's pass dialog not up (not seen gone as the agent ended; a look made with "
             "the game in front at its own 1366x768 alone)")
REPLY_S = 70.0
STATUS_S = 10.0
MAX_MINUTES = 1440.0     # a hunt's minutes at most (a day)
MAX_KINDS, MAX_KIND = 32, 40  # monster kinds a hunt is given at most, and a kind's characters
HELD = re.compile(r"[0-9A-Za-z-]{1,64}")  # a held hunt's name (`held`: agent.ctl._held's, a uuid's hex)
BUSY = "busy: {n} requests are being answered; ask again"
GONE = (OSError, EOFError)  # what a connection whose other end went raises


class BadRequest(ValueError):
    """A request the agent doesn't take: its words say why."""


class BadReply(ValueError):
    """A reply that isn't the wire's (another program at the pipe's name, or a newer agent's)."""


@dataclass(frozen=True)
class HuntAsk:
    """`ctl hunt`'s flags as asked over the pipe, checked (parse_request): a hunt session's policy once the controller
    makes it (`policy`) by lab/settings.toml's [hunt] as the agent reads it then (agent.host.policy_of: its resume, its
    Lie Detector wait, its shortest segment, its attack and low HP; and its [checks], which no flag changes), these over
    it. None: the setting's (`minutes`: [hunt] minutes, its 0 until stopped; `map`: the agent's) or the hunt's own
    (`seed`: random, `ways` and `ground_tie`: the route's and the hunt's defaults, `kinds`: the tour's, `potion_hp`:
    0.45); `camp` a Hunt in place
    of a Grind (the policy's `grind` off), `no_resume` no resume after a Lie Detector. `held`: the hunt's name, given by
    the command that holds it (`tour --loop`), for its end's stop (None: none; not the policy's, nor compared: two asks
    of the same hunt are equal)."""
    minutes: float | None = None
    map: int | None = None
    camp: bool = False
    attack: str | None = None
    low_hp: float | None = None
    potion_hp: float | None = None
    seed: int | None = None
    ways: int | None = None
    ground_tie: float | None = None
    kinds: tuple[str, ...] | None = None
    no_resume: bool = False
    held: str | None = field(default=None, compare=False)

    def policy(self, features):
        """The session's policy (agent.session.HuntPolicy) by `features` (gamelab.settings.Features: its [hunt] and its
        [checks], the hunt's own from its start)."""
        from .host import policy_of
        minutes = features.hunt.minutes if self.minutes is None else self.minutes
        policy = policy_of(features, self.map, minutes)
        changes = {"grind": not self.camp, "seed": self.seed, "ways": self.ways, "ground_tie": self.ground_tie,
                   "kinds": None if self.kinds is None else frozenset(self.kinds)}
        for name in ("attack", "low_hp", "potion_hp"):
            if getattr(self, name) is not None:
                changes[name] = getattr(self, name)
        if self.no_resume:
            changes["resume"] = False
        return replace(policy, **changes)


# --- what a field may be ------------------------------------------------------------------------------------------

def _flag(name: str, value) -> bool:
    if type(value) is not bool:
        raise BadRequest(f"{name} must be true or false, not {_shown(value)}")
    return value


def _whole(name: str, value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise BadRequest(f"{name} must be a whole number from {low} to {high}, not {_shown(value)}")
    return value


def _number(name: str, value, low: float, high: float, low_open: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not (low < value if low_open else low <= value) \
            or value > high:
        raise BadRequest(f"{name} must be a number " + (f"over {low:g}" if low_open else f"from {low:g}")
                         + f" to {high:g}, not {_shown(value)}")
    return float(value)


def _one_of(name: str, value, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise BadRequest(f"{name} must be one of {', '.join(choices)}, not {_shown(value)}")
    return value


def _kinds(name: str, value) -> tuple[str, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_KINDS or not all(
            isinstance(kind, str) and 0 < len(kind) <= MAX_KIND and kind.strip() == kind for kind in value):
        raise BadRequest(f"{name} must be a list of 1 to {MAX_KINDS} monster kinds (text, {MAX_KIND} characters at "
                         f"most), not {_shown(value)}")
    return tuple(value)


def _held(name: str, value) -> str:
    if not isinstance(value, str) or HELD.fullmatch(value) is None:
        raise BadRequest(f"{name} must be 1 to 64 letters, digits or dashes, not {_shown(value)}")
    return value


def _shown(value) -> str:
    text = json.dumps(value)
    return text if len(text) <= 40 else text[:37] + "..."


# Each verb's arguments: name -> its check (a value in, the value out, BadRequest otherwise).
HUNT_ARGS = {
    "minutes": lambda n, v: _number(n, v, 0.0, MAX_MINUTES, low_open=True),
    "map": lambda n, v: _whole(n, v, 1, 2**31 - 1),
    "camp": _flag,
    "attack": lambda n, v: _one_of(n, v, settings.ATTACKS),
    "low_hp": lambda n, v: _number(n, v, 0.0, 1e6, low_open=True),
    "potion_hp": lambda n, v: _number(n, v, 0.0, 1.0),
    "seed": lambda n, v: _whole(n, v, -2**63, 2**63 - 1),
    "ways": lambda n, v: _whole(n, v, 1, 100),
    "ground_tie": lambda n, v: _number(n, v, 0.0, 1.0),
    "kinds": _kinds,
    "no_resume": _flag,
    "held": _held,
}
ARGS = {
    "hunt": HUNT_ARGS,
    "stop": {"now": _flag, "quit": _flag, "restart": _flag, "held": _held,
             "map": lambda n, v: _whole(n, v, 1, 2**31 - 1),
             "guard": lambda n, v: _one_of(n, v, settings.GUARD_MODES)},
    "park": {},
    "guard": {"mode": lambda n, v: _one_of(n, v, settings.GUARD_MODES)},
    "status": {},
    "resume": {"map": lambda n, v: _whole(n, v, 1, 2**31 - 1)},
}


def _refuse_constant(name: str):
    raise BadRequest(f"{name} isn't a number JSON has")


# --- the wire -----------------------------------------------------------------------------------------------------

def parse_request(data: bytes) -> tuple[object, dict]:
    """A request's bytes as (the command, the flags kept here: {"quit": bool}, with "restart": True where `run
    --restart` asked it, a quit too): agent.supervisor's Stop, Park, Guard, Status or Resume, or a HuntAsk for a hunt;
    every field checked before a command exists (BadRequest: its words say why). Never unpickled: JSON alone, UTF-8,
    MAX_REQUEST bytes at most, a JSON object of `v` 1, `cmd` a verb of VERBS and `args` an object of that verb's names
    (ARGS), each of its type and range; a stop's `map` and `guard` (the new agent's) with `restart` alone."""
    if not isinstance(data, bytes | bytearray):
        raise BadRequest("not bytes")
    if len(data) > MAX_REQUEST:
        raise BadRequest(f"longer than {MAX_REQUEST} bytes")
    try:
        message = json.loads(bytes(data).decode("utf-8"), parse_constant=_refuse_constant)
    except BadRequest:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise BadRequest(f"not a JSON object in UTF-8 ({type(e).__name__})") from None
    if not isinstance(message, dict):
        raise BadRequest("not a JSON object")
    if set(message) - {"v", "cmd", "args"}:
        raise BadRequest(f"no such field: {', '.join(sorted(set(message) - {'v', 'cmd', 'args'}))}")
    if type(message.get("v")) is not int or message["v"] != V:
        raise BadRequest(f"version {_shown(message.get('v'))}: this agent's is {V}")
    verb = message.get("cmd")
    if not isinstance(verb, str) or verb not in VERBS:
        raise BadRequest(f"no such command: {_shown(verb)} (the commands: {', '.join(VERBS)})")
    args = message.get("args", {})
    if not isinstance(args, dict):
        raise BadRequest(f"{verb}'s args must be a JSON object, not {_shown(args)}")
    checks = ARGS[verb]
    if unknown := sorted(set(args) - set(checks)):
        raise BadRequest(f"{verb} takes no {', '.join(unknown)}"
                         + (f" (it takes {', '.join(checks)})" if checks else " (it takes nothing)"))
    got = {name: checks[name](name, value) for name, value in args.items()}
    from .supervisor import Guard, Park, Resume, Status, Stop  # (the agent's process: loaded there already)
    if verb == "hunt":
        return HuntAsk(**got), {}
    if verb == "stop":
        restart = got.get("restart", False)
        if not restart and ("map" in got or "guard" in got):
            raise BadRequest("stop takes map and guard (the new agent's) with restart alone")
        flags = {"quit": got.get("quit", False) or restart}
        return (Stop(now=got.get("now", False), held=got.get("held"), next_map=got.get("map"),
                     next_guard=got.get("guard")), {**flags, "restart": True} if restart else flags)
    if verb == "park":
        return Park(), {}
    if verb == "guard":
        return Guard(got.get("mode")), {}
    if verb == "status":
        return Status(), {}
    return Resume(got.get("map")), {}


def encode_request(verb: str, args: dict | None = None) -> bytes:
    """A request's bytes (what parse_request reads; nothing is checked here: the agent does)."""
    return json.dumps({"v": V, "cmd": verb, "args": args or {}}, separators=(",", ":")).encode("utf-8")


def encode_reply(reply: Reply) -> bytes:
    """A reply's bytes: `ok`, `said` and, with one, `status` (what JSON can't hold in it said as text) and `hunt` (a
    hunt's that leaves it standing: its session's number)."""
    message = {"v": V, "ok": bool(reply.ok), "said": str(reply.said)}
    if reply.status is not None:
        message["status"] = reply.status
    if reply.hunt is not None:
        message["hunt"] = int(reply.hunt)
    return json.dumps(message, separators=(",", ":"), default=str).encode("utf-8")


def parse_reply(data: bytes) -> Reply:
    """A reply's bytes as a Reply (BadReply: not the wire's; a `hunt` that isn't a whole number from 1 neither)."""
    try:
        message = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise BadReply(f"not a JSON object in UTF-8 ({type(e).__name__})") from None
    if not isinstance(message, dict) or message.get("v") != V or type(message.get("ok")) is not bool \
            or not isinstance(message.get("said"), str) or not isinstance(message.get("status", {}), dict):
        raise BadReply("not the agent's reply")
    hunt = message.get("hunt")
    if hunt is not None and (type(hunt) is not int or hunt < 1):
        raise BadReply("not the agent's reply")
    return Reply(message["ok"], message["said"], message.get("status"), hunt)


# --- the server ---------------------------------------------------------------------------------------------------

def _image(pid: int | None) -> str:
    """The executable's name of process `pid`, as Windows says it ("?" if it won't)."""
    if pid is None:
        return "?"
    try:
        from .. import window
        return window._image(pid) or "?"
    except Exception:
        return "?"


class ControlServer:
    """The control pipe served (see the top): `post(cmd, flags) -> Reply` answers each request (the agent's `_post`),
    `log` says each one. `address` (None: winsec.AGENT_PIPE as `serve` starts) and `sddl` (None: this user alone,
    winsec.for_user(admins=False)) where and how its pipe is made; `read_s` (READ_S) a client's time to send its
    request; `most` (MAX_CONNECTIONS) the connections answered at once. `ready` is set once its pipe's first instance is
    made (another process holding the name: `serve` raises, and nothing is served)."""

    def __init__(self, post: Callable[[object, dict], Reply], log: Callable[[str], None] = print, *,
                 address: str | None = None, sddl: str | None = None, read_s: float = READ_S,
                 most: int = MAX_CONNECTIONS):
        self.post, self.log = post, log
        self.address, self.sddl, self.read_s, self.most = address, sddl, read_s, most
        self.ready = threading.Event()
        self._busy = 0
        self._live: set[threading.Thread] = set()  # its connections' threads still running
        self._lock = threading.Lock()
        self._count = itertools.count(1)

    def serve(self, stop_handle: int) -> None:
        """Connections taken until the event `stop_handle` is set (its stop: WaitForMultipleObjects on a connection and
        that event, as PipeListener.accept waits on the connection alone, for ever), each handed to a thread of its own
        (`_one`); a new instance of the pipe always made before one is handed on, so a client finds one free. A
        connection that fails is said and the next one taken."""
        address = self.address or winsec.AGENT_PIPE
        sddl = self.sddl or winsec.for_user(admins=False)
        queue = [winsec.create_pipe_instance(address, sddl, first=True)]  # (refused if another process has the name)
        self.ready.set()
        failed = None
        try:
            while True:
                queue.append(winsec.create_pipe_instance(address, sddl, first=False))
                handle = queue.pop(0)
                try:
                    connected = self._connected(handle, stop_handle)
                except OSError as e:
                    _winapi.CloseHandle(handle)
                    if failed != e.winerror:  # (said once a kind; a moment's wait, its stop looked at)
                        self.log(f"ctl: a connection failed ({type(e).__name__}: {e})")
                    failed = e.winerror
                    if _winapi.WaitForSingleObject(stop_handle, 1000) == _winapi.WAIT_OBJECT_0:
                        return
                    continue
                if connected is None:  # (its stop)
                    _winapi.CloseHandle(handle)
                    return
                if connected:
                    self._hand(handle)
                else:
                    _winapi.CloseHandle(handle)
        finally:
            for handle in queue:
                _winapi.CloseHandle(handle)

    @staticmethod
    def _connected(handle: int, stop_handle: int) -> bool | None:
        """A client connected to the pipe instance `handle` (True), its connection failed (False), or the stop event
        set first (None: the wait for a client cancelled)."""
        try:
            ov = _winapi.ConnectNamedPipe(handle, overlapped=True)
        except OSError as e:
            if e.winerror == _winapi.ERROR_NO_DATA:  # (a client came, wrote and went: its request is there to read)
                return True
            raise
        which = _winapi.WaitForMultipleObjects([ov.event, stop_handle], False, _winapi.INFINITE)
        if which != _winapi.WAIT_OBJECT_0:
            ov.cancel()
            try:
                ov.GetOverlappedResult(True)
            except OSError:
                pass
            return None
        _, err = ov.GetOverlappedResult(True)
        return err == 0

    def _hand(self, handle: int) -> None:
        """A connection to a thread of its own (`_one`), told whether it's past MAX_CONNECTIONS answered at once
        (`over`: its request read all the same, and answered busy unless it's the hard stop or a held stop)."""
        conn = connection.PipeConnection(handle)
        with self._lock:
            self._busy += 1
            thread = threading.Thread(target=self._one, args=(conn, self._busy > self.most),
                                      name=f"agent-ctl-{next(self._count)}", daemon=True)
            self._live.add(thread)
        try:
            thread.start()
        except BaseException:
            with self._lock:
                self._busy -= 1
                self._live.discard(thread)
            conn.close()
            raise

    def join(self, timeout: float) -> bool:
        """Its connections' threads joined, `timeout` s in all at most (a test's end: none left to act once its paths
        are put back); whether none runs any more."""
        deadline = time.monotonic() + timeout
        with self._lock:
            live = list(self._live)
        for thread in live:
            while thread.ident is None and time.monotonic() < deadline:  # (handed on, not started yet)
                time.sleep(0.005)
            if thread.ident is not None:
                thread.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            return not any(thread.ident is None or thread.is_alive() for thread in self._live)

    def _one(self, conn, over: bool = False) -> None:
        """One connection (its own thread): its request read within `read_s` (none: dropped), parsed (a bad request
        answered so), posted and its reply sent; `over` (past MAX_CONNECTIONS answered at once), answered busy unless
        it's the hard stop or a held stop (`_taken_busy`). A client gone before its reply doesn't take its command
        back."""
        who, what = self._who(conn), "a request"
        try:
            if not conn.poll(self.read_s):
                self.log(f"ctl: {who} sent nothing in {self.read_s:g} s: dropped")
                return
            try:
                data = conn.recv_bytes(MAX_REQUEST)
            except OSError as e:
                if getattr(e, "winerror", None) is not None or e.errno is not None:
                    raise
                data = None  # (multiprocessing's "bad message length": longer than MAX_REQUEST)
            try:
                if data is None:
                    raise BadRequest(f"longer than {MAX_REQUEST} bytes")
                cmd, flags = parse_request(data)
            except BadRequest as e:
                self.log(f"ctl: a bad request from {who}: {e}")
                self._send(conn, Reply(False, f"bad request: {e}"), "a bad request's reply")
                return
            what = _what(cmd, flags)
            if over and not _taken_busy(cmd):
                self.log(f"ctl: {what} from {who} turned away: {self.most} being answered")
                self._send(conn, Reply(False, BUSY.format(n=self.most)), "its busy reply")
                return
            self.log(f"ctl: {what} from {who}")
            try:
                reply = self.post(cmd, flags)
            except Exception as e:  # (said: the agent goes on)
                self.log(f"ctl: {what} from {who} failed: {type(e).__name__}: {e}")
                reply = Reply(False, f"the agent failed to take it ({type(e).__name__}: {e})")
            self.log(f"ctl: {what} from {who}: " + ("done" if reply.ok else "not done") + f": {reply.said}")
            self._send(conn, reply, f"{what}: its reply", stands=True)
        except GONE as e:
            self.log(f"ctl: {what} from {who}: the connection failed ({type(e).__name__}: {e})")
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with self._lock:
                self._busy -= 1
                self._live.discard(threading.current_thread())

    def _send(self, conn, reply: Reply, what: str, stands: bool = False) -> None:
        """`reply` sent on `conn`; a client gone said (`what`), and that what it asked stands."""
        try:
            conn.send_bytes(encode_reply(reply))
        except GONE as e:
            self.log(f"ctl: {what} not sent: its client went ({type(e).__name__})" + (": what it asked stands" if stands
                                                                                     else ""))

    @staticmethod
    def _who(conn) -> str:
        try:
            pid = winsec.pipe_client_pid(conn.fileno())
        except Exception:
            pid = None
        return f"pid {pid} ({_image(pid)})" if pid is not None else "a process Windows won't name"


def _taken_busy(cmd) -> bool:
    """Whether `cmd` is taken past MAX_CONNECTIONS answered at once, never told it's busy: the hard stop (`now`: owner
    question 73), and a held stop (agent.supervisor.Stop's `held`: `tour --loop`'s end, asked once with its reply not
    waited for, agent.ctl._stop_held, so one turned away was said to be asked while the hunt it names hunted on after
    the command, and a hunt of it come later started: the review of S1T-agent). Not a held hunt (a HuntAsk's `held`)."""
    from .supervisor import Stop  # (the agent's process: loaded there already)
    return bool(getattr(cmd, "now", False)) or (isinstance(cmd, Stop) and cmd.held is not None)


def _what(cmd, flags: dict) -> str:
    """A command in words, for the log: `ctl <verb> [--now] [--quit]`, `run --restart`'s quit so named, and a held
    hunt's or its end's stop said so."""
    name = {"HuntAsk": "hunt"}.get(type(cmd).__name__, type(cmd).__name__.lower())
    if flags.get("restart") and not getattr(cmd, "now", False):
        return "ctl stop --quit (`run --restart`'s)"
    words = [f"ctl {name}"]
    if getattr(cmd, "now", False):
        words.append("--now")
    if flags.get("quit"):
        words.append("--quit")
    if getattr(cmd, "held", None):
        words.append("(`tour --loop`'s" + (" end)" if name == "stop" else ")"))
    return " ".join(words)
