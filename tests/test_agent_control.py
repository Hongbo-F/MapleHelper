"""The agent's control pipe and `ctl` (gamelab.agent.control, gamelab.agent.ctl; the plan's S1, [AGT] 9, C27): its
wire (JSON alone both ways, every field checked, the six verbs and nothing else: no `hold`, `release` or `pet-read`),
its server on a real pipe of the test's own (conftest's winsec.AGENT_PIPE: never the live agent's), `ctl`'s commands
and exit codes, the agent's routes (Agent._post: a status its own, nothing but the hard stop while it stops, the hard
stop then the key player held, `ctl resume` then the player started again, `--quit` its end after the reply), the
commands that drive the game refused while the agent runs (but its own player), `stop-player` as the hard stop (the
pipe, else lab/STOP and a cut of its own), `ctl hunt --wait` and `run --restart`. No agent process, no key: every pipe
is the test's own, and every thread a test starts ends before it does."""

import ast
import contextlib
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gamelab import __main__ as cli
from gamelab import paths, settings, winsec
from gamelab.agent import children, control, ctl, elevate, host, jobs, main, marker
from gamelab.agent.control import BadRequest, HuntAsk, encode_request, parse_request
from gamelab.agent.session import HuntPolicy
from gamelab.agent.states import Halt, Reply, State
from gamelab.agent.supervisor import Guard, HardStop, Hunt, Park, Resume, Status, Stop, Ticket
from gamelab.control import client
from gamelab.localization import service

from test_agent_care import desk  # noqa: F401 (the fixture: what the guard reads of Windows and the lab, the test's)

if sys.platform == "win32":
    import _winapi

windows = pytest.mark.skipif(sys.platform != "win32", reason="a Windows named pipe")


def _req(verb, args=None, **top) -> bytes:
    return json.dumps({"v": 1, "cmd": verb, "args": {} if args is None else args, **top}).encode("utf-8")


def _ctl(*argv: str):
    return cli.build_parser().parse_args(["ctl", *argv])


def _tests_own(name: str) -> str:
    """`name` (a pipe's or a mutex's) if it's one of conftest's (its "-test-" names, the test's own); else the test
    fails before anything is made or served on it: never the live agent's (winsec's own defaults, back after a
    `monkeypatch.undo()`, which undoes conftest's redirects too, the review of S1X-start-ld)."""
    assert "-test-" in name, f"not the test's own name: {name}"
    return name


@contextlib.contextmanager
def served(post, said: list, **kw):
    """A ControlServer on the test's own pipe (winsec.AGENT_PIPE: conftest's, `_tests_own`), `post` answering, its
    lines in `said`: served on a thread of its own, stopped by its event, its connections' threads and its own joined
    as the block ends, whatever failed."""
    _tests_own(kw.get("address") or winsec.AGENT_PIPE)
    server = control.ControlServer(post, said.append, **kw)
    stop = _winapi.CreateEventW(0, True, False, None)
    thread = threading.Thread(target=server.serve, args=(stop,), name="agent-ctl", daemon=True)
    thread.start()
    try:
        assert server.ready.wait(5.0)
        yield server
    finally:
        _winapi.SetEvent(stop)
        thread.join(5.0)
        server.join(10.0)
        if not thread.is_alive():
            _winapi.CloseHandle(stop)
    assert not thread.is_alive() and server.join(0.0)


@contextlib.contextmanager
def agent_running():
    """The test's agent mutex held (winsec.agent_running true: conftest's name, `_tests_own`, not the live agent's)."""
    held, existed = winsec.create_mutex(_tests_own(winsec.AGENT_MUTEX))
    assert not existed
    try:
        yield
    finally:
        winsec.close_handle(held)


# --- the wire -------------------------------------------------------------------------------------------------------

def test_each_verb_parses_and_nothing_else_does():
    assert parse_request(_req("status")) == (Status(), {})
    assert parse_request(_req("park")) == (Park(), {})
    assert parse_request(_req("guard")) == (Guard(None), {}) and parse_request(_req("guard", {"mode": "alert"})) == (
        Guard("alert"), {})
    assert parse_request(_req("resume")) == (Resume(None), {})
    assert parse_request(_req("stop")) == (Stop(), {"quit": False})
    assert parse_request(_req("stop", {"now": True, "quit": True})) == (Stop(now=True), {"quit": True})
    every = {"minutes": 30, "map": 10002073, "camp": True, "attack": "skill", "low_hp": 0.3, "potion_hp": 0.5,
             "seed": 7, "ways": 3, "ground_tie": 0.1, "kinds": ["slime", "pig"], "no_resume": True}
    assert parse_request(_req("hunt", every)) == (HuntAsk(30.0, 10002073, True, "skill", 0.3, 0.5, 7, 3, 0.1,
                                                          ("slime", "pig"), True), {})
    assert parse_request(_req("hunt")) == (HuntAsk(), {}) and parse_request(_req("hunt", {"minutes": 1440}))[0].minutes
    assert parse_request(encode_request("status")) == (Status(), {})  # (the client's own bytes)
    exactly = _req("status")
    exactly += b" " * (control.MAX_REQUEST - len(exactly))
    assert len(exactly) == control.MAX_REQUEST and parse_request(exactly) == (Status(), {})
    bad = [
        b"", b"not json", b"[1, 2]", b'"status"', b"null", '{"v": 1, "cmd": "status"}'.encode("utf-16"),
        _req("keys"), _req("press", {"key": "ctrl"}), _req("plan", {"events": [[0, "ctrl", True]]}), _req("event"),
        _req("hold"), _req("release"), _req("pet-read"), _req("quit"), _req("STATUS"),
        _req("status", {"x": 1}), _req("park", {"now": True}), _req("status", plan=[]),
        b'{"v": 1, "cmd": "status", "args": null}', b'{"v": 1, "cmd": "status", "args": []}',
        b'{"v": 2, "cmd": "status", "args": {}}', b'{"cmd": "status", "args": {}}', b'{"v": true, "cmd": "status"}',
        b'{"v": "1", "cmd": "status"}', b'{"v": 1, "cmd": 5}',
        _req("stop", {"now": 1}), _req("stop", {"quit": "yes"}), _req("stop", {"now": None}),
        _req("guard", {"mode": "sideways"}), _req("guard", {"mode": None}), _req("guard", {"mode": "ON"}),
        _req("hunt", {"minutes": 0}), _req("hunt", {"minutes": 1441}), _req("hunt", {"minutes": "30"}),
        _req("hunt", {"minutes": True}), _req("hunt", {"minutes": -5}),
        b'{"v": 1, "cmd": "hunt", "args": {"minutes": NaN}}', b'{"v": 1, "cmd": "hunt", "args": {"low_hp": Infinity}}',
        _req("hunt", {"map": 0}), _req("hunt", {"map": 10002073.0}), _req("hunt", {"map": "10002073"}),
        _req("hunt", {"kinds": "slime"}), _req("hunt", {"kinds": []}), _req("hunt", {"kinds": [1]}),
        _req("hunt", {"kinds": [" slime"]}), _req("hunt", {"potion_hp": 2}), _req("hunt", {"attack": "magic"}),
        _req("hunt", {"ways": 0}), _req("hunt", {"ground_tie": -0.1}), _req("hunt", {"camp": "true"}),
        _req("hunt", {"seed": 1.5}), _req("hunt", {"low_hp": 0}), _req("hunt", {"no_resume": 1}),
        _req("hunt", {"policy": {"map": 5}}), _req("resume", {"map": "10002073"}), _req("resume", {"map": 0}),
        exactly + b" ",  # (MAX_REQUEST + 1 bytes)
    ]
    for data in bad:
        with pytest.raises(BadRequest):
            parse_request(data)
    with pytest.raises(BadRequest, match="longer than 4096 bytes"):
        parse_request(exactly + b" ")
    with pytest.raises(BadRequest, match="no such command: \"keys\""):
        parse_request(_req("keys"))


def test_a_restarts_stop_carries_the_new_agents_map_and_guard_and_no_other_stop_does():
    """The owner's answer 2 of 2026-11-25: `run --restart`'s stop carries the map the new agent will watch and its
    guard's mode as that command resolves them (`map`, `guard`: agent.supervisor's Stop `next_map`, `next_guard`, by
    which the agent running tells whether that agent takes her park over), each checked; with `restart` alone (any
    other stop carrying them is a bad request), and either may be left out (not told: she's parked first)."""
    told = {"quit": True, "restart": True, "map": 10002073, "guard": "alert"}
    assert parse_request(_req("stop", told)) == (Stop(next_map=10002073, next_guard="alert"),
                                                 {"quit": True, "restart": True})
    assert parse_request(_req("stop", {"restart": True, "guard": "on"})) == (Stop(next_guard="on"),
                                                                             {"quit": True, "restart": True})
    assert parse_request(_req("stop", {"restart": True})) == (Stop(), {"quit": True, "restart": True})
    for args in ({"quit": True, "map": 10002073}, {"guard": "off"}, {"now": True, "quit": True, "guard": "on"},
                 {"restart": True, "map": 0}, {"restart": True, "map": "10002073"}, {"restart": True, "map": 1.5},
                 {"restart": True, "guard": "ON"}, {"restart": True, "guard": None}, {"restart": True, "map": None}):
        with pytest.raises(BadRequest):
            parse_request(_req("stop", args))
    with pytest.raises(BadRequest, match="stop takes map and guard \\(the new agent's\\) with restart alone"):
        parse_request(_req("stop", {"quit": True, "guard": "off"}))


def test_no_pickle_crosses_the_control_pipe():
    """A pickle's bytes are a bad request (never unpickled: the wire is JSON alone), its `__reduce__` never run; the
    replies are JSON, and a reply that isn't the wire's is refused by the client. Neither end imports pickle, nor uses
    a Connection's pickling `send`/`recv`: `send_bytes`/`recv_bytes` alone."""
    ran = []

    class Boom:
        def __reduce__(self):
            return ran.append, ("unpickled",)
    for obj in ({"v": 1, "cmd": "status", "args": {}}, Status(), Stop(now=True), Boom()):
        with pytest.raises(BadRequest):
            parse_request(pickle.dumps(obj))
    assert ran == []
    assert json.loads(control.encode_reply(Reply(True, "x", {"a": (1, 2)}))) == {"v": 1, "ok": True, "said": "x",
                                                                                   "status": {"a": [1, 2]}}
    assert control.parse_reply(control.encode_reply(Reply(False, "no"))) == Reply(False, "no")
    for data in (pickle.dumps(Reply(True, "x")), b'{"v": 1, "ok": 1, "said": "x"}', b'{"ok": true, "said": "x"}',
                 b'{"v": 1, "ok": true, "said": "x", "status": [1]}'):
        with pytest.raises(control.BadReply):
            control.parse_reply(data)
    for module in (control, ctl):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not {"pickle", "multiprocessing.reduction", "_pickle"} & imported, module.__name__
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert not {"send", "recv"} & calls, module.__name__


def test_a_hunts_reply_carries_its_sessions_number_over_the_wire():
    """A hunt's reply that leaves it standing carries the number its session has or gets (Reply.hunt: `ctl hunt --wait`
    and `tour --loop` follow that one; the second review of C29), both ways on the wire; a reply with none carries none,
    and one whose number isn't a whole number from 1 isn't the agent's. Two replies are the same answer by what they
    say: the number isn't compared."""
    stands = Reply(False, "no answer in 60 s (hunting): her stack still being built, the hunt stands", hunt=3)
    data = control.encode_reply(stands)
    assert json.loads(data)["hunt"] == 3 and control.parse_reply(data).hunt == 3
    plain = control.encode_reply(Reply(True, "x"))
    assert "hunt" not in json.loads(plain) and control.parse_reply(plain).hunt is None
    for hunt in (0, -1, 1.5, True, "3", [3], {}):
        with pytest.raises(control.BadReply):
            control.parse_reply(json.dumps({"v": 1, "ok": True, "said": "x", "hunt": hunt}).encode("utf-8"))
    assert Reply(True, "x", hunt=1) == Reply(True, "x", hunt=2) == Reply(True, "x")


def test_hold_and_release_are_bad_requests_resume_parses_and_stop_takes_now_and_quit_as_booleans_only():
    """Owner questions 45 and 46 at their defaults: the six verbs (`resume` the sixth), no `hold`/`release` (a command
    that drives the game is refused while the agent runs instead) and no `pet-read` (owner question 51); `stop`'s
    `now`, `quit` and `restart` (`run --restart`'s quit, a quit too: kept with the flags) true or false alone."""
    assert control.VERBS == ("hunt", "stop", "park", "guard", "status", "resume")
    for verb in ("hold", "release", "pet-read"):
        with pytest.raises(BadRequest, match="no such command"):
            parse_request(_req(verb, {"pid": 1234, "command": "tour"}))
    assert parse_request(_req("resume", {"map": 10002073})) == (Resume(10002073), {})
    assert parse_request(_req("stop", {"now": False, "quit": False})) == (Stop(), {"quit": False})
    assert parse_request(_req("stop", {"quit": True})) == (Stop(), {"quit": True})
    assert parse_request(_req("stop", {"quit": True, "restart": True})) == (Stop(), {"quit": True, "restart": True})
    assert parse_request(_req("stop", {"restart": True})) == (Stop(), {"quit": True, "restart": True})
    assert parse_request(_req("stop", {"restart": False})) == (Stop(), {"quit": False})
    for args in ({"now": 1}, {"now": "true"}, {"quit": 0}, {"quit": None}, {"by": "stop-player"}, {"now": [True]},
                 {"restart": 1}, {"restart": "yes"}):
        with pytest.raises(BadRequest):
            parse_request(_req("stop", args))


def test_ctl_hunts_flags_are_its_policy_over_the_settings_hunt():
    """`ctl hunt`'s flags (HuntAsk) over lab/settings.toml's [hunt] as the agent reads it when it's posted: absent, the
    setting's (minutes: [hunt] minutes, its 0 until stopped; the map: the agent's; resume, its wait, the shortest
    segment, the attack, low HP) or the hunt's own; the controller makes it the Supervisor's Hunt (a settings file
    that can't be read: refused, said)."""
    features = settings.Features(hunt=settings.HuntPolicy(minutes=45, lie_detector_wait_s=300, min_segment_s=90,
                                                          attack="regular", low_hp=0.25))
    p = HuntAsk().policy(features)
    assert (p.map_id, p.minutes, p.resume, p.alarm_wait_s, p.shortest_segment_s, p.attack, p.low_hp, p.grind,
            p.potion_hp, p.seed, p.ways, p.ground_tie, p.kinds) == (0, 45, True, 300, 90, "regular", 0.25, True, 0.45,
                                                                    None, None, None, None)
    p = HuntAsk(30.0, 10002073, True, "skill", 0.4, 0.6, 7, 2, 0.1, ("slime",), True).policy(features)
    assert (p.map_id, p.minutes, p.resume, p.grind, p.attack, p.low_hp, p.potion_hp, p.seed, p.ways, p.ground_tie,
            p.kinds) == (10002073, 30.0, False, False, "skill", 0.4, 0.6, 7, 2, 0.1, frozenset({"slime"}))
    assert HuntAsk().policy(settings.DEFAULT).minutes is None  # ([hunt] minutes 0: until stopped)
    posted = []
    sup = SimpleNamespace(post=lambda cmd, timeout=None: posted.append(cmd) or Reply(True, "hunting"),
                          submit=lambda cmd: posted.append(cmd) or "ticket", answer=lambda ticket: Reply(True, ticket))
    controller = host.SupervisorController(sup, lambda: features, log=lambda line: None)
    assert controller.post(HuntAsk(minutes=10.0)) == Reply(True, "hunting")
    assert posted == [Hunt(HuntAsk(minutes=10.0).policy(features))] and posted[0].policy.minutes == 10.0
    assert controller.answer(controller.submit(Stop(now=True))) == Reply(True, "ticket")
    assert posted[-1] == Stop(now=True)

    def unreadable():
        raise settings.SettingsError("[hunt] map must be a map id")
    reply = host.SupervisorController(sup, unreadable, log=lambda line: None).post(HuntAsk())
    assert not reply.ok and "[hunt] map must be a map id" in reply.said and len(posted) == 2


# --- the server, on a real pipe of the test's own -------------------------------------------------------------------

@windows
def test_a_round_trip_on_a_test_pipe():
    """A request over the pipe (ctl.request) reaches `post` on a thread of its own (agent-ctl-<n>) as the command and
    its flags, and its reply comes back; each is logged with the caller's pid and image. The pipe is this user's alone
    (no SYSTEM nor administrators' ACE, a Medium label) and the test's own, never the live agent's."""
    asked, said, sddl = [], [], []

    def post(cmd, flags):
        asked.append((cmd, flags, threading.current_thread().name))
        return Reply(True, "she parked on a safe platform", {"state": "idle"} if isinstance(cmd, Status) else None)
    assert winsec.AGENT_PIPE.startswith("\\\\.\\pipe\\gamelab-agent-test-")
    with served(post, said):
        assert ctl.request("park", {}, 5.0, seen=lambda conn: sddl.append(winsec.security_of(conn.fileno()))) == \
            Reply(True, "she parked on a safe platform")
        assert ctl.request("status", {}, 5.0) == Reply(True, "she parked on a safe platform", {"state": "idle"})
        assert ctl.request("stop", {"now": True, "quit": True}, 5.0).ok
        assert ctl.status_now() == {"state": "idle"}
    assert [(type(cmd).__name__, flags) for cmd, flags, _ in asked] == [
        ("Park", {}), ("Status", {}), ("Stop", {"quit": True}), ("Status", {})]
    assert asked[2][0].now and all(name.startswith("agent-ctl-") for *_, name in asked)
    assert f"ctl: ctl park from pid {os.getpid()} (python.exe)" in said
    assert any(line.startswith("ctl: ctl stop --now --quit from pid ") for line in said)
    [text] = sddl
    assert f";;;{winsec.user_sid()})" in text and ";;;SY)" not in text and ";;;BA)" not in text, text
    assert "ML;;NW;;;ME" in text, text


@windows
def test_the_server_ends_on_its_stop_handle():
    said = []
    with served(lambda cmd, flags: Reply(True, "x"), said):
        assert ctl.request("status", {}, 5.0) == Reply(True, "x")
    with pytest.raises(ctl.NoAgent):  # (its pipe gone with it)
        ctl.request("status", {}, 2.0)
    assert ctl.status_now() is None and ctl.hard_stop(1.0) is None


@windows
def test_a_slow_client_is_dropped_after_2_s():
    """A client that connects and sends nothing is dropped READ_S (2 s) on, its connection closed; the server goes on.
    (Here `read_s` 0.3: the same, sooner.)"""
    assert control.READ_S == 2.0
    said = []
    with served(lambda cmd, flags: Reply(True, "x"), said, read_s=0.3):
        conn = ctl._open(winsec.AGENT_PIPE, time.monotonic() + 5.0)
        try:
            deadline = time.monotonic() + 5.0
            while not any("sent nothing in 0.3 s: dropped" in line for line in said) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert any(f"pid {os.getpid()} (python.exe) sent nothing in 0.3 s: dropped" in line for line in said)
            with pytest.raises((OSError, EOFError)):
                conn.recv_bytes()
        finally:
            conn.close()
        assert ctl.request("status", {}, 5.0) == Reply(True, "x")


@windows
def test_what_a_console_says_of_a_quit_once_it_is_written_never_holds_the_quit_back(monkeypatch, capsys):
    """The review of S1X-quit: `ctl stop --quit` and `run --restart` said what to do for her park (ctl.QUIT_ASKED) as
    the connection was made, before the request was written, so a console's print that stalled past READ_S (a
    QuickEdit selection in a Windows console holds every write till it ends; Ctrl+S, Pause) had the agent drop the
    connection: no stop delivered, "the agent didn't answer", the agent hunting on. One that failed (its stdout closed
    or full) was taken for no reply the same. It's said once the request is written (`request`'s `sent`), so it
    delays nothing but its own words: one stalled 2.5 s (here past a `read_s` of 0.3) is posted and answered all the
    same, and one that fails (`say_quit_asked`'s print) is no matter to it."""
    from gamelab.agent import ctl as ctl_mod
    asked, said = [], []
    with served(lambda cmd, flags: asked.append((type(cmd).__name__, flags)) or Reply(True, "she parked"), said,
                read_s=0.3):
        assert ctl.request("stop", {"quit": True}, 10.0, sent=lambda: time.sleep(2.5)) == Reply(True, "she parked")
        assert asked == [("Stop", {"quit": True})]
        assert not any("dropped" in line for line in said)

        def broken(*a, **k):  # (a console whose stdout is gone: print raises)
            raise ValueError("I/O operation on closed file")
        with monkeypatch.context() as m:  # (print given back as it ends, and nothing else: conftest's redirects stay)
            m.setattr("builtins.print", broken)
            ctl_mod.say_quit_asked()  # (nothing raised)
            assert ctl.request("stop", {"quit": True}, 10.0, sent=ctl_mod.say_quit_asked) == Reply(True, "she parked")
        assert asked == [("Stop", {"quit": True})] * 2
    # `ctl stop --quit` itself: its words after the request, before its reply (exit 0: she parked).
    with agent_running(), served(lambda cmd, flags: asked.append((type(cmd).__name__, flags)) or Reply(
            True, "she parked; the agent stops now (ctl stop --quit)"), said):
        assert cli.main(["ctl", "stop", "--quit"]) == 0
    assert capsys.readouterr().out.splitlines() == [ctl.QUIT_ASKED, "she parked; the agent stops now (ctl stop --quit)"]
    assert asked[-1] == ("Stop", {"quit": True})


@windows
def test_a_bad_request_and_one_too_long_are_answered_so():
    asked, said = [], []
    with served(lambda cmd, flags: asked.append(cmd) or Reply(True, "x"), said):
        for data, why in ((pickle.dumps(Stop(now=True)), "bad request: not a JSON object in UTF-8"),
                          (_req("hold", {"pid": 1}), "bad request: no such command: \"hold\""),
                          (b"x" * (control.MAX_REQUEST + 1), "bad request: longer than 4096 bytes")):
            conn = ctl._open(winsec.AGENT_PIPE, time.monotonic() + 5.0)
            try:
                conn.send_bytes(data)
                assert conn.poll(5.0)
                reply = control.parse_reply(conn.recv_bytes(control.MAX_REPLY))
            finally:
                conn.close()
            assert not reply.ok and reply.said.startswith(why), reply
    assert asked == [] and sum("a bad request from" in line for line in said) == 3


@windows
def test_a_stop_stands_when_its_client_goes_away():
    """A client that sends `ctl stop` and goes before its reply (`--no-wait`, Ctrl+C) doesn't take it back: the stop
    is posted and answered all the same, its reply's loss said."""
    asked, said, go = [], [], threading.Event()

    def post(cmd, flags):
        asked.append(cmd)
        go.wait(5.0)
        return Reply(True, "she parked")
    with served(post, said) as server:
        try:
            assert ctl.request("stop", {}, 5.0, wait=False) == Reply(True, "asked: `ctl stop` (its reply not waited "
                                                                            "for)")
            deadline = time.monotonic() + 5.0
            while not asked and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            go.set()
        assert server.join(5.0)
    assert asked == [Stop()]
    assert any(line.startswith("ctl: ctl stop: its reply not sent: its client went") and line.endswith(
        "what it asked stands") for line in said), said


@windows
def test_a_ninth_connection_is_answered_busy_but_the_hard_stop():
    """MAX_CONNECTIONS (8) answered at once: a ninth request is told it's busy, nothing posted for it; but the hard
    stop (`ctl stop --now`, `stop-player`) is taken all the same (owner question 73: it stays available while the
    agent runs, eight `ctl stop`s waiting for their parks or not), and so is `tour --loop`'s end's held stop (the
    review of S1T-agent: asked once, its reply not waited for, it was turned away and said asked, the hunt it names
    hunting on after the command); a held hunt isn't."""
    entered, said, go = [], [], threading.Event()

    def post(cmd, flags):
        entered.append(cmd)
        if getattr(cmd, "now", False):
            return Reply(True, "stopped (ctl stop --now)")
        if isinstance(cmd, Stop) and cmd.held:
            return Reply(True, "its hunt isn't running")
        go.wait(10.0)
        return Reply(True, "she parked")
    conns = []
    with served(post, said) as server:
        try:
            for _ in range(control.MAX_CONNECTIONS):
                conn = ctl._open(winsec.AGENT_PIPE, time.monotonic() + 5.0)
                conns.append(conn)
                conn.send_bytes(encode_request("park"))
            deadline = time.monotonic() + 5.0
            while len(entered) < control.MAX_CONNECTIONS and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(entered) == 8
            assert ctl.request("status", {}, 5.0) == Reply(False, "busy: 8 requests are being answered; ask again")
            assert ctl.request("park", {}, 5.0) == Reply(False, "busy: 8 requests are being answered; ask again")
            assert len(entered) == 8
            assert ctl.request("stop", {"now": True}, 5.0) == Reply(True, "stopped (ctl stop --now)")
            assert entered[8:] == [Stop(now=True)]
            assert ctl.request("stop", {"held": "0123abcd"}, 5.0) == Reply(True, "its hunt isn't running")
            assert ctl.request("hunt", {"held": "0123abcd"}, 5.0) == Reply(False, "busy: 8 requests are being "
                                                                                  "answered; ask again")
            assert entered[9:] == [Stop(held="0123abcd")]
            assert sum("turned away: 8 being answered" in line for line in said) == 3
        finally:
            go.set()
            for conn in conns:
                with contextlib.suppress(OSError, EOFError):
                    if conn.poll(5.0):
                        conn.recv_bytes(control.MAX_REPLY)
                conn.close()
        assert server.join(5.0)
        assert ctl.request("status", {}, 5.0) == Reply(True, "she parked")  # (free again)


@windows
def test_tour_loops_held_stop_is_taken_however_busy_the_agent_is(capsys):
    """The review of S1T-agent: `tour --loop`'s end asks its held stop once and doesn't wait for its reply
    (agent.ctl._stop_held), saying it's asked once it's sent; the agent's control server turned it away past
    MAX_CONNECTIONS answered at once (here none: `most` 0), as anything but the hard stop, so what was said asked never
    reached the agent: the hunt it names hunted on to its minutes after the command, and one of its come later
    started. It's taken however busy (agent.control._taken_busy); a held hunt (`tour --loop`'s ask) is told it's
    busy."""
    posted, said = [], []
    with served(lambda cmd, flags: posted.append(cmd) or Reply(True, "its hunt isn't running"), said, most=0):
        assert ctl._stop_held("Ctrl+C", "0123abcd") is True
        deadline = time.monotonic() + 5.0
        while not posted and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ctl.request("hunt", {"held": "0123abcd"}, 5.0) == Reply(False, control.BUSY.format(n=0))
    assert posted == [Stop(held="0123abcd")]
    assert capsys.readouterr().out.splitlines() == [f"Ctrl+C: {ctl.HELD_ASKED}"]
    assert any(line.startswith("ctl: ctl stop (`tour --loop`'s end) from ") and line.endswith(
        "done: its hunt isn't running") for line in said), said
    assert any(line.startswith("ctl: ctl hunt (`tour --loop`'s) from ") and "turned away: 0 being answered" in line
               for line in said), said


# --- ctl ------------------------------------------------------------------------------------------------------------

@windows
def test_ctl_stop_waits_for_the_parks_reply_and_exits_0_there_1_not(capsys):
    """`ctl stop` waits for her park's end (the Supervisor's reply) and exits 0 if she's there, 1 if not; `--no-wait`
    doesn't wait (0: asked). Its flags go as the wire's."""
    replies = iter([Reply(True, "she parked on a safe platform (27)"), Reply(False, "not parked: too late"),
                    Reply(True, "x"), Reply(True, "stopped (ctl stop --now)")])
    asked, said = [], []

    def post(cmd, flags):
        asked.append((cmd, flags))
        time.sleep(0.2)
        return next(replies)
    with served(post, said) as server:
        assert ctl.cmd_ctl(_ctl("stop")) == 0
        assert ctl.cmd_ctl(_ctl("stop")) == 1
        assert ctl.cmd_ctl(_ctl("park", "--no-wait")) == 0
        deadline = time.monotonic() + 5.0
        while len(asked) < 3 and time.monotonic() < deadline:  # (taken by the agent all the same)
            time.sleep(0.02)
        assert server.join(5.0)
        assert ctl.cmd_ctl(_ctl("stop", "--now", "--quit")) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["she parked on a safe platform (27)", "not parked: too late", "asked: `ctl park` (its reply not "
                   "waited for)", "stopped (ctl stop --now)"]
    assert asked == [(Stop(), {"quit": False}), (Stop(), {"quit": False}), (Park(), {}),
                     (Stop(now=True), {"quit": True})]
    assert control.STOP_REPLY_S >= 300.0 + 60.0  # (the Supervisor's STOP_SAY_S and REPLY_S: its own wait)


def test_ctl_with_no_agent_exits_4(capsys):
    """With no agent, `ctl` exits NOT_RUNNING (4), said (no lab/STOP for `ctl stop --now` either); with its mutex held
    but no pipe served (it's starting), 1, said so; through `main` the same."""
    assert not winsec.agent_running()
    for argv in (["status"], ["status", "--json"], ["hunt", "--minutes", "5"], ["hunt", "--wait"], ["stop"],
                 ["stop", "--now"], ["park"], ["resume"], ["guard"], ["check"]):
        assert ctl.cmd_ctl(_ctl(*argv)) == ctl.NOT_RUNNING, argv
    out = capsys.readouterr().out
    assert out.count(ctl.NO_AGENT) == 10 and not paths.STOP.exists()
    assert cli.main(["ctl", "status"]) == 4
    with agent_running():
        assert ctl.cmd_ctl(_ctl("status")) == 1 and ctl.cmd_ctl(_ctl("stop")) == 1
    assert capsys.readouterr().out.count(ctl.NOT_SERVED) == 2 and not paths.STOP.exists()


def test_ctl_stop_now_with_the_agents_pipe_not_served_does_the_hard_stop_here(capsys, monkeypatch):
    """`ctl stop --now` with the agent's mutex held but its control pipe not served (its start, before the pipe is; a
    pipe that failed, paged): the hard stop done here as `stop-player` does it (lab/STOP first, which the agent's
    Keeper takes as a stop by hand, then every plan cut, the Lie Detector's alarm up too), said: 0; with `--quit`, 1
    (the agent's end can't be asked). Any other verb then: 1 and nothing done, the words naming the stops that work."""
    cuts = []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    monkeypatch.setattr(client, "alarm_up", lambda: True)  # (cut all the same)
    with agent_running():
        assert ctl.cmd_ctl(_ctl("park")) == 1 and cuts == [] and not paths.STOP.exists()
        assert ctl.cmd_ctl(_ctl("stop", "--now")) == 0 and cuts == [True] and paths.STOP.exists()
        paths.STOP.unlink()
        assert ctl.cmd_ctl(_ctl("stop", "--now", "--quit")) == 1 and cuts == [True, True] and paths.STOP.exists()
    out = capsys.readouterr().out
    assert out.count(ctl.NOT_SERVED) == 3 and "`stop-player` still stop the key player" in ctl.NOT_SERVED
    assert out.count("the hard stop done here: lab/STOP touched and every plan cut") == 2
    assert "the agent's end not asked: its control pipe isn't served" in out


@windows
def test_ctl_stop_now_does_the_hard_stop_here_when_the_agent_cant_be_known_to_have(capsys, monkeypatch):
    """`ctl stop --now`, the hard stop, the one command that must always work: its answer waited for HARD_STOP_ASK_S
    (as `stop-player`'s 2 s), `--no-wait` or not, and with none by then (the agent's pipe connects but it never
    answers: hung) or one that says it wasn't done (not ok: the player not held, a request it failed to take), done
    here as `stop-player` does (lab/STOP touched first, then every plan cut, the alarm up too): 0, never a wait of
    STOP_REPLY_S (370 s) that stops nothing. With `--quit`, 1 unless the agent's answer says its end was asked."""
    assert ctl.HARD_STOP_ASK_S == 2.0
    monkeypatch.setattr(ctl, "HARD_STOP_ASK_S", 0.3)
    cuts, go = [], threading.Event()
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    monkeypatch.setattr(client, "alarm_up", lambda: True)  # (cut all the same)
    with agent_running():
        with served(lambda cmd, flags: go.wait(10.0) and Reply(True, "late"), []) as server:
            try:
                for argv, code in ((["--now"], 0), (["--now", "--no-wait"], 0), (["--now", "--quit"], 1)):
                    paths.STOP.unlink(missing_ok=True)
                    started = time.monotonic()
                    assert ctl.cmd_ctl(_ctl("stop", *argv)) == code, argv
                    assert time.monotonic() - started < 5.0 and cuts[-1] is True and paths.STOP.exists(), argv
            finally:
                go.set()
            assert server.join(5.0)
        out = capsys.readouterr().out
        assert out.count("the agent didn't answer in 0.3 s: the hard stop done here: lab/STOP touched and every plan "
                         "cut") == 3 and len(cuts) == 3
        assert "the agent's end not known to be asked: the agent didn't answer in 0.3 s" in out
        not_held = "stopped (ctl stop --now): every plan cut; the key player NOT held (see lab/agent.log)"
        for said, argv, code in ((not_held, [], 0), ("the agent failed to take it (RuntimeError: x)", [], 0),
                                 (f"{not_held}; {main.STOPS_NOW} (ctl stop --now --quit)", ["--quit"], 0),
                                 ("bad request: version 1: this agent's is 2", ["--quit"], 1)):
            paths.STOP.unlink(missing_ok=True)
            with served(lambda cmd, flags, said=said: Reply(False, said), []):
                assert ctl.cmd_ctl(_ctl("stop", "--now", *argv)) == code, said
            out = capsys.readouterr().out
            assert out.startswith(f"{said}\nthe agent didn't do it: the hard stop done here") and paths.STOP.exists()
        assert len(cuts) == 7
        with served(lambda cmd, flags: Reply(True, "stopped (ctl stop --now); the key player stopped and held"), []):
            assert ctl.cmd_ctl(_ctl("stop", "--now")) == 0  # (done by the agent: nothing done here)
        assert len(cuts) == 7


def test_ctl_guard_with_no_agent_sets_it_for_the_next_start(capsys):
    assert ctl.cmd_ctl(_ctl("guard", "off")) == 0
    assert settings.current().guard.mode == "off"
    assert "the guard is off (lab/settings.toml [guard] mode): set for the agent's next start" in \
        capsys.readouterr().out
    assert ctl.cmd_ctl(_ctl("guard")) == ctl.NOT_RUNNING
    assert "the guard is off at its start (lab/settings.toml [guard] mode)" in capsys.readouterr().out
    assert ctl.cmd_ctl(_ctl("guard", "on")) == 0 and settings.current().guard.mode == "on"


@windows
def test_the_guards_switch_by_ctl(capsys):
    """`ctl guard [mode]` with the agent up: through its pipe to its Supervisor (Guard: lab/settings.toml's [guard]
    mode written and said, read at the guard's next pass), as `gamelab guard` switched the pet host's (test_guard's
    test_the_guards_switch_by_its_command, retired with it: `guard` is `ctl guard`'s alias since C28)."""
    from test_supervisor import World, _agent
    sup = _agent(World())
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    said = []
    with agent_running(), served(agent._post, said):
        assert ctl.cmd_ctl(_ctl("guard", "off")) == 0 and settings.current().guard.mode == "off"
        assert ctl.cmd_ctl(_ctl("guard")) == 0
        assert ctl.cmd_ctl(_ctl("guard", "alert")) == 0 and settings.current().guard.mode == "alert"
    assert capsys.readouterr().out.splitlines() == ["the guard is off (lab/settings.toml [guard] mode)",
                                                    "the guard is off",
                                                    "the guard is alert (lab/settings.toml [guard] mode)"]


@windows
def test_ctl_status_says_the_agent_its_state_and_its_children(capsys):
    started = time.time() - 3700
    status = {"agent": {"pid": 4242, "character": "magician", "elevated": True, "started": started,
                        "no_controller": False, "stopping": None},
              "controller": {"state": "halted", "halt": "stopped", "why": "stopped by ctl stop --now: nothing is sent "
                             "until `ctl resume`", "map": 10002073, "guard_mode": "on", "last_outcome": "there (27)",
                             "wanted_park": {"why": "stopped now", "urgent": False}, "alarm": None,
                             "session": None, "last_hunt": {"n": 1, "over": "stopped", "exit": 9}},
              "children": {"perceive": {"pid": 11, "state": "up", "up_s": 3600.0, "why": None},
                           "player": {"pid": None, "state": "held", "up_s": None, "why": main.HELD_NOW}}}
    with served(lambda cmd, flags: Reply(True, "the agent runs", status), []):
        assert ctl.cmd_ctl(_ctl("status")) == 0
        lines = capsys.readouterr().out.splitlines()
        assert ctl.cmd_ctl(_ctl("status", "--json")) == 0
        assert json.loads(capsys.readouterr().out)["agent"]["pid"] == 4242
    assert lines == [
        "the agent: pid 4242, magician, elevated, up 1 h 01 min",
        "  it's halted (stopped): stopped by ctl stop --now: nothing is sent until `ctl resume` (map 10002073)",
        f"  the guard: on, {ctl.GUARD_HALTED}", "  her last park or retreat: there (27)", "  a park wanted: stopped now",
        "  its last hunt: over (stopped), exit 9",
        f"  its children: perceive (pid 11, up 1 h 00 min); player (held: {main.HELD_NOW})"]


def test_ctl_status_says_the_guard_makes_no_pass_while_the_agent_is_halted():
    """`ctl status`'s line for the guard's mode: halted (on the Lie Detector's alarm left up as the agent started, a hard
    stop, an error), with the guard on or on alert only, it says the guard makes no pass then (GUARD_HALTED); off, or
    the agent not halted, the mode alone. The audit of S1Y-ld-quit found "the guard: on" said of a start halted on the
    alarm left up, which watched nothing till `clear-alarm`."""
    def guard_line(state: str, mode: str) -> list:
        status = {"agent": {"pid": 1}, "controller": {"state": state, "halt": "lie detector" if state == "halted" else
                                                      None, "guard_mode": mode}}
        return [line for line in ctl.say_status(status) if line.startswith("  the guard")]
    assert ctl.GUARD_HALTED == "but it makes no pass while the agent is halted"
    assert guard_line("halted", "on") == [f"  the guard: on, {ctl.GUARD_HALTED}"]
    assert guard_line("halted", "alert") == [f"  the guard: alert, {ctl.GUARD_HALTED}"]
    assert guard_line("halted", "off") == ["  the guard: off"]
    assert [guard_line(state, "on") for state in ("idle", "waiting", "hunting")] == [["  the guard: on"]] * 3


@windows
def test_ctl_status_says_a_busy_or_failed_reply_and_exits_1(capsys):
    """A reply to `ctl status` that carries no status (the server busy: past MAX_CONNECTIONS answered at once; a request
    the agent failed to take) isn't one: its words said, exit 1, `--json` too; never "the agent said nothing of itself"
    and 0."""
    posted = []
    with served(lambda cmd, flags: posted.append(cmd) or Reply(True, "the agent runs", {}), [], most=0):
        assert ctl.cmd_ctl(_ctl("status")) == 1 and ctl.cmd_ctl(_ctl("status", "--json")) == 1
    assert capsys.readouterr().out.splitlines() == [control.BUSY.format(n=0)] * 2 and posted == []
    with served(lambda cmd, flags: 1 / 0, []):
        assert ctl.cmd_ctl(_ctl("status")) == 1
    assert capsys.readouterr().out.strip() == "the agent failed to take it (ZeroDivisionError: division by zero)"


def test_ctl_hunt_wait_follows_the_session_and_exits_as_tour_loop_did(monkeypatch, capsys):
    """`ctl hunt --wait`: the hunt asked (its flags as the wire's), then followed (`ctl status`) until its controller's
    last hunt is a newer one: its exit code (hunt_exit's: `tour --loop`'s), the state said as it changes; one that
    never ran (a hunt asked for while the game was away, dropped by a halt) exits 1."""
    def status(state, session=False, n=2, code=0, over="time up", asked=False, halt=None):
        return {"controller": {"state": state, "halt": halt, "why": None, "map": 10002073,
                               "session": {"map": 10002073} if session else None, "hunt_asked": asked,
                               "last_outcome": "there (27)", "last_hunt": {"n": n, "over": over, "exit": code}}}
    script, asked = [], []

    def request(verb, args=None, timeout=None, **kw):
        asked.append((verb, args))
        if verb == "hunt":
            return Reply(True, "hunting on map 10002073 for 30 min")
        return Reply(True, "", script.pop(0))
    monkeypatch.setattr(ctl, "request", request)
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.0)
    script[:] = [status("idle"), status("hunting", True), status("hunting", True),
                 status("halted", True, halt="lie detector"), status("idle", n=3, code=4, over="safety stop")]
    assert ctl.cmd_ctl(_ctl("hunt", "--minutes", "30", "--camp", "--kinds", "slime,pig", "--wait")) == 4
    assert asked[:2] == [("status", {}), ("hunt", {"minutes": 30.0, "kinds": ["slime", "pig"], "camp": True})]
    out = capsys.readouterr().out.splitlines()
    assert out == ["hunting on map 10002073 for 30 min", "it's hunting (map 10002073)",
                   "it's halted (lie detector) (map 10002073)", "the hunt is over (safety stop); her last park: "
                   "there (27)"]
    script[:] = [status("waiting"), status("waiting", asked=True), status("halted", halt="error")]
    assert ctl.cmd_ctl(_ctl("hunt", "--wait")) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "the hunt asked for didn't run: it's halted (error) (map " \
                                                      "10002073)"
    script[:] = []
    assert ctl.cmd_ctl(_ctl("hunt")) == 0 and asked[-1] == ("hunt", {})  # (without --wait: its reply alone)


def test_ctl_hunt_wait_follows_its_own_session_by_the_number_its_reply_gave(monkeypatch, capsys):
    """The second review of C29: `ctl hunt --wait` (and `tour --loop`) follows the session the agent's reply numbered
    (Reply.hunt), not the first whose count is past the one read before it was asked: another's end in between (one
    over as this was asked) is none of its own (it had been taken for it: its words, its exit code, while this one
    hunted on). Its own over: its exit code; one past it (it and another over between two looks): over, its end not
    known, 1. A reply not ok but numbered (her stack still being built past the reply's time: it stands) is followed
    too; one not ok with no number leaves nothing standing: 1, nothing followed. Without --wait, its reply alone."""
    def status(state, session=False, n=1, code=0, over="time up"):
        return Reply(True, "the agent runs", {"controller": {
            "state": state, "halt": None, "why": None, "map": 10002073, "session": {"map": 10002073} if session else
            None, "hunt_asked": False, "last_outcome": None, "last_hunt": {"n": n, "over": over, "exit": code}}})
    script, asked, hunt = [], [], []

    def request(verb, args=None, timeout=None, **kw):
        asked.append(verb)
        return hunt[0] if verb == "hunt" else script.pop(0)
    monkeypatch.setattr(ctl, "request", request)
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.0)
    hunt[:] = [Reply(True, "hunting on map 10002073 for 30 min", hunt=3)]
    script[:] = [status("parking", True, n=1), status("hunting", True, n=2, code=9, over="stopped"),
                 status("idle", n=3)]
    assert ctl.cmd_ctl(_ctl("hunt", "--wait")) == 0 and script == []
    assert capsys.readouterr().out.splitlines() == ["hunting on map 10002073 for 30 min", "it's hunting (map 10002073)",
                                                    "the hunt is over (time up)"]
    hunt[:] = [Reply(False, "no answer in 60 s (hunting): her stack still being built, the hunt stands", hunt=2)]
    script[:] = [status("idle", n=1), status("hunting", True, n=1), status("idle", n=2, code=4, over="safety stop")]
    assert ctl.cmd_ctl(_ctl("hunt", "--wait")) == 4 and script == []
    assert capsys.readouterr().out.splitlines()[-1] == "the hunt is over (safety stop)"
    hunt[:] = [Reply(True, "hunting on map 10002073 for 30 min", hunt=2)]
    script[:] = [status("idle", n=1), status("idle", n=3, code=0)]
    assert ctl.cmd_ctl(_ctl("hunt", "--wait")) == 1 and script == []
    assert capsys.readouterr().out.splitlines()[-1] == ("the hunt is over, and another since: how it ended isn't known "
                                                        "(it's idle (map 10002073))")
    hunt[:] = [Reply(False, "no answer in 60 s (idle): the hunt not started, withdrawn (`ctl hunt` again)")]
    script[:] = [status("idle", n=1)]
    asked.clear()
    assert ctl.cmd_ctl(_ctl("hunt", "--wait")) == 1 and script == [] and asked == ["status", "hunt"]
    hunt[:] = [Reply(True, "hunting on map 10002073 for 30 min", hunt=2)]
    assert ctl.cmd_ctl(_ctl("hunt")) == 0 and asked[-1] == "hunt"


def test_ctl_hunt_wait_reads_no_status_from_a_busy_or_failed_reply(monkeypatch, capsys):
    """`ctl hunt --wait` tells its hunt's end by `ctl status`: a reply with no status of its controller's (the server
    busy, a request the agent failed to take, its controller's snapshot that failed) says neither that the hunt is
    over nor that it never ran. The status before the hunt so: said, 1, no hunt asked (its end couldn't be told from
    the one before, its last hunt's count not known); one while it runs: said, asked again, the hunt followed to its
    end and its own exit code."""
    busy = Reply(False, control.BUSY.format(n=control.MAX_CONNECTIONS))
    failed = Reply(False, "the agent failed to take it (RuntimeError: x)")
    unsaid = Reply(True, "the agent runs", {"agent": {"pid": 4242}, "controller": {"error": "RuntimeError: y"}})

    def status(state, session=False, n=5, code=0, over="time up"):
        return Reply(True, "the agent runs", {"controller": {
            "state": state, "halt": None, "why": None, "map": 10002073, "session": {"map": 10002073} if session else
            None, "hunt_asked": False, "last_outcome": None, "last_hunt": {"n": n, "over": over, "exit": code}}})
    script, asked = [], []

    def request(verb, args=None, timeout=None, **kw):
        asked.append(verb)
        return Reply(True, "hunting on map 10002073 for 30 min") if verb == "hunt" else script.pop(0)
    monkeypatch.setattr(ctl, "request", request)
    monkeypatch.setattr(ctl, "WAIT_POLL_S", 0.0)
    for first, why in ((busy, busy.said), (failed, failed.said),
                       (unsaid, "its controller didn't say: RuntimeError: y")):
        asked.clear()
        script[:] = [first]
        assert ctl.cmd_ctl(_ctl("hunt", "--minutes", "30", "--wait")) == 1 and asked == ["status"]
        assert capsys.readouterr().out.splitlines() == [f"the hunt not asked: the agent didn't say how it is ({why}); "
                                                        "`ctl hunt --wait` again"]
    script[:] = [status("idle"), status("hunting", True), busy, failed, unsaid, status("hunting", True),
                 status("idle", n=6, code=4, over="safety stop")]
    assert ctl.cmd_ctl(_ctl("hunt", "--minutes", "30", "--wait")) == 4 and script == []
    assert capsys.readouterr().out.splitlines() == [
        "hunting on map 10002073 for 30 min", "it's hunting (map 10002073)",
        f"the agent didn't say how it is ({busy.said}): asked again",
        f"the agent didn't say how it is ({failed.said}): asked again",
        "the agent didn't say how it is (its controller didn't say: RuntimeError: y): asked again",
        "it's hunting (map 10002073)", "the hunt is over (safety stop)"]


# --- the agent's routes (Agent._post) ---------------------------------------------------------------------------

class Controller:
    """The agent's controller faked: each command kept as it's posted, submitted or answered, and each hard stop it's
    told of (`hard_stop`), its replies by kind (`replies`: a resume's)."""

    def __init__(self, events: list):
        self.events = events
        self.replies = {Resume: Reply(True, "resumed: idle")}

    def _reply(self, cmd):
        if isinstance(cmd, Stop) and cmd.now:
            return Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is sent "
                               "until `ctl resume`")
        return self.replies.get(type(cmd), Reply(True, f"{type(cmd).__name__} done"))

    def post(self, cmd):
        self.events.append(("post", cmd))
        return self._reply(cmd)

    def submit(self, cmd):
        self.events.append(("submit", cmd))
        ticket = Ticket(cmd)
        ticket.answer(self._reply(cmd))
        return ticket

    def answer(self, ticket):
        self.events.append(("answer", ticket.cmd))
        return ticket.reply

    def hard_stop(self, by):
        self.events.append(("hard stop", by))

    def snapshot(self):
        return {"state": "idle"}


class Keeper:
    """The Keeper faked: its hold and unhold kept (the lab/STOP time an unhold lifts, `seen`, kept in `seen`), the
    player's state as given, and whether a lab/STOP was touched by hand since a time (`by_hand`)."""

    def __init__(self, events: list, player: str = "up"):
        self.events, self.player = events, player
        self.seen, self.by_hand = [], False

    def hold_player(self, why):
        self.events.append(("hold", why))
        self.player = "stopping"

    def unhold(self, name, why, seen=None):
        self.events.append(("unhold", name, why))
        self.seen.append(seen)

    def stopped_by_hand(self, seen):
        return self.by_hand

    def snapshot(self):
        return {"player": {"pid": None, "state": self.player}}


def _routed(events: list, player: str = "up", *argv: str) -> main.Agent:
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground", *argv]), None)
    agent.controller, agent.keeper = Controller(events), Keeper(events, player)
    return agent


def test_run_restarts_quit_is_posted_as_its_own_and_its_reply_says_so():
    """Agent._post with the `restart` flag (`run --restart`'s quit): the controller posted Stop(quit, restart) by
    RUN_RESTART (the Supervisor ends the agent at once with no park of its own, the park it wants passed to the new
    agent), the agent's end asked by `run --restart` once the reply is in (STOPS_NOW, `quit_taken`); `ctl stop --quit`'s
    as before. `ctl status` says what a quit or restart taken waits on (the controller's snapshot's `quit`)."""
    from gamelab.agent.supervisor import RUN_RESTART
    for flags, cmd, why in (({"quit": True, "restart": True}, Stop(quit=True, restart=True, by=RUN_RESTART),
                             "run --restart"),
                            ({"quit": True}, Stop(quit=True), "ctl stop --quit")):
        events = []
        agent = _routed(events)
        reply = agent._post(Stop(), flags)
        assert events[0] == ("post", cmd) and agent._why == why, flags
        assert reply == Reply(True, f"Stop done; the agent stops now ({why})") and main.quit_taken(reply), flags
    quit_ = "`ctl stop --quit`: she parks once ..."
    from gamelab.agent.states import Snapshot
    controller = Snapshot(State.IDLE, quit=quit_).as_dict()  # (the controller's status as the pipe carries it)
    lines = ctl.say_status({"agent": {"pid": 77}, "controller": controller})
    assert controller["quit"] == quit_ and "  `ctl stop --quit`: she parks once ..." in lines


def test_the_hard_stop_goes_to_the_controller_first_then_holds_the_player_and_resume_starts_it_again():
    """Agent._post's hard stop (`ctl stop --now`, `stop-player`): the controller's submit (its cut at once), then the
    key player held (lab/STOP touched on this thread: the Keeper's), then the controller's reply; `ctl resume`:
    lab/STOP's time read as it's asked, the controller's first, then the player started again (Keeper.unhold, that time
    the STOP it lifts), said when it was held; a resume the controller refuses starts nothing. With no controller
    (`run --no-controller`), the player's hold is the stop, and a resume starts it."""
    events = []
    agent = _routed(events)
    reply = agent._post(Stop(now=True), {"quit": False})
    assert events == [("submit", Stop(now=True)), ("hold", main.HELD_NOW), ("answer", Stop(now=True))]
    assert reply == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is sent "
                                "until `ctl resume`; the key player stopped and held until `ctl resume`")
    agent.keeper.player = "held"
    events.clear()
    paths.STOP.touch()  # (the hard stop's, the Keeper's: there as `ctl resume` is asked)
    assert agent._post(Resume(), {}) == Reply(True, "resumed: idle; the key player starts again")
    assert events == [("submit", Resume()), ("answer", Resume()), ("unhold", "player", "`ctl resume`")]
    assert agent.keeper.seen == [children.stop_time()] and agent.keeper.seen[0] is not None
    events.clear()
    agent.keeper.player = "up"
    assert agent._post(Resume(), {}) == Reply(True, "resumed: idle")  # (not held: nothing said of it)
    agent.controller.replies[Resume] = Reply(False, "nothing to resume (idle)")
    events.clear()
    assert agent._post(Resume(), {}) == Reply(False, "nothing to resume (idle)")
    assert events == [("submit", Resume()), ("answer", Resume())]
    # A controller that fails to take the hard stop: the player held all the same.
    events.clear()
    agent.controller.submit = lambda cmd: (_ for _ in ()).throw(RuntimeError("its lock"))
    reply = agent._post(Stop(now=True), {})
    assert events == [("hold", main.HELD_NOW)] and not reply.ok and "the key player stopped and held" in reply.said
    # --no-controller: the hold is the stop; a resume starts the player.
    events.clear()
    agent = _routed(events, "up", "--no-controller")
    agent.controller = host.NullController(lambda line: None)
    assert agent._post(Stop(now=True), {}) == Reply(True, "the key player stopped and held until `ctl resume` (no "
                                                          "controller: nothing sends a plan)")
    agent.keeper.player = "held"
    assert agent._post(Resume(), {}) == Reply(True, "the key player starts again (no controller: nothing sends a "
                                                    "plan)")
    assert events == [("hold", main.HELD_NOW), ("unhold", "player", "`ctl resume`")]


def test_a_hard_stop_asked_while_ctl_resume_is_under_way_wins():
    """A hard stop (`stop-player`) asked while a `ctl resume` waits for the controller's answer: the resume starts no
    player after it (no unhold; said so), so the hold stands within the agent's run; `ctl resume` again starts it. One
    asked once the resume has queued its unhold has its hold queued after it, which the Keeper applies after."""
    events = []
    agent = _routed(events, "held")
    real = agent.controller.answer

    def answer(ticket):  # (stop-player's hard stop comes on its own thread as the Supervisor resumes)
        reply = real(ticket)
        if isinstance(ticket.cmd, Resume):
            agent._post(Stop(now=True), {})
        return reply
    agent.controller.answer = answer
    reply = agent._post(Resume(), {})
    assert reply == Reply(False, "resumed: idle; a hard stop came as it resumed: the key player stays held (`ctl "
                                 "resume` again starts it)")
    assert [e[0] for e in events] == ["submit", "answer", "submit", "hold", "answer"]  # (no unhold)
    agent.controller.answer = real
    events.clear()
    agent.keeper.player = "held"
    assert agent._post(Resume(), {}) == Reply(True, "resumed: idle; the key player starts again")
    assert [e[0] for e in events] == ["submit", "answer", "unhold"]
    # Asked just after the resume's unhold was queued: its hold queued after it.
    events.clear()
    real_unhold, asked = agent.keeper.unhold, []

    def unhold(name, why, seen=None):
        real_unhold(name, why, seen)
        asked.append(threading.Thread(target=agent._post, args=(Stop(now=True), {}), name="agent-ctl-2"))
        asked[0].start()
    agent.keeper.unhold = unhold
    agent.keeper.player = "held"
    try:
        assert agent._post(Resume(), {}) == Reply(True, "resumed: idle; the key player starts again")
    finally:
        for thread in asked:
            thread.join(5.0)
    assert not any(thread.is_alive() for thread in asked)
    assert [e[0] for e in events] == ["submit", "answer", "unhold", "submit", "hold", "answer"]


def test_a_hard_stop_and_a_resume_reach_the_controller_and_the_keeper_in_one_order():
    """The hard stop's count, its controller's submit and the player's hold are taken under one lock, as a resume's look
    at the count and its post to the controller are: a `ctl resume` asked while a hard stop is being submitted (its cut
    on the way) waits for it, so the controller sees the two in the order the count does, and the Keeper too (the hold,
    then the unhold: the player runs, as the Supervisor resumed after the hard stop). Were the resume's post to slip in
    between the hard stop's count and its submit, the Supervisor would end halted by the hard stop taken last while
    the resume, seeing no hard stop after its own look, started the player."""
    events = []
    agent = _routed(events, "held")
    real_submit, real_post, posted, threads, replies = agent.controller.submit, agent.controller.post, \
        threading.Event(), [], {}

    def submit(cmd):
        if isinstance(cmd, Stop) and cmd.now:  # (its cut on the way, `ctl resume` asked meanwhile on its own thread)
            thread = threading.Thread(target=lambda: replies.__setitem__("resume", agent._post(Resume(), {})),
                                      name="agent-ctl-2", daemon=True)
            threads.append(thread)
            thread.start()
            posted.wait(0.5)  # (the resume's post waits for this submit, its count and its hold: not set in time)
        else:
            posted.set()
        return real_submit(cmd)

    def post(cmd):
        posted.set()
        return real_post(cmd)
    agent.controller.submit, agent.controller.post = submit, post
    try:
        reply = agent._post(Stop(now=True), {})
    finally:
        for thread in threads:
            thread.join(5.0)
    assert not any(thread.is_alive() for thread in threads)
    assert reply.ok
    assert [e[1] for e in events if e[0] in ("post", "submit")] == [Stop(now=True), Resume()]  # (the controller's)
    assert [e[0] for e in events if e[0] in ("hold", "unhold")] == ["hold", "unhold"]  # (the Keeper's: the same)
    assert replies["resume"] == Reply(True, "resumed: idle; the key player starts again")


def test_a_stop_by_hand_since_ctl_resume_was_asked_is_a_hard_stop_of_its_own():
    """A lab/STOP touched by someone since `ctl resume` was asked (Keeper.stopped_by_hand, against the STOP there as it
    was asked: that one the resume lifts) as the controller answers it: no unhold, the controller told (a hard stop
    by lab/STOP, counted as any: a `ctl resume` under way starts no player after it), said in the reply."""
    events = []
    agent = _routed(events, "held")
    agent.keeper.by_hand = True
    assert agent._post(Resume(), {}) == Reply(False, f"resumed: idle; {main.STOP_SINCE}")
    assert events == [("submit", Resume()), ("answer", Resume()), ("hard stop", children.STOP_BY_HAND)]
    assert agent._hard_stops == 1


def test_the_keepers_hard_stop_is_counted_so_a_resume_under_way_starts_no_player():
    """The Keeper's hard stop (a player stopped by a lab/STOP the agent didn't write: HardStop by lab/STOP, told from
    the main thread's tick) reaches the controller counted, as `ctl stop --now`'s, under the same lock: the Keeper the
    agent makes tells it so (Agent._make_keeper), and a `ctl resume` under way as it's told starts no player after
    it."""
    events = []
    agent = _routed(events, "held")
    real_keeper = agent.keeper
    agent.features = settings.Features(agent=settings.AgentSettings(viewer="off"))
    agent.controller.map_id = lambda: 10002073
    agent.controller.perception_heard_at = lambda: None
    made = main.Agent._make_keeper(agent, spawn=lambda *a: pytest.fail("no child started here"), python="python.exe")
    made.hard_stop(children.STOP_BY_HAND)  # (as its tick tells it of a player stopped by hand)
    assert events == [("hard stop", children.STOP_BY_HAND)] and agent._hard_stops == 1
    agent.keeper = real_keeper
    events.clear()
    real = agent.controller.answer

    def answer(ticket):  # (the Keeper's tick tells its hard stop as the Supervisor resumes)
        reply = real(ticket)
        if isinstance(ticket.cmd, Resume):
            made.hard_stop(children.STOP_BY_HAND)
        return reply
    agent.controller.answer = answer
    assert agent._post(Resume(), {}) == Reply(False, "resumed: idle; a hard stop came as it resumed: the key player "
                                                     "stays held (`ctl resume` again starts it)")
    assert [e[0] for e in events] == ["submit", "answer", "hard stop"]  # (no unhold)


def test_ctl_stop_quit_stops_the_agent_after_the_parks_reply():
    """`ctl stop --quit`: the stop's reply first (her park over), then the agent's end asked ([AGT] 11), the stop posted
    to the controller as the quitting one (Stop's `quit`: the Supervisor parks her first, waiting for the game, and
    says what's left: the audit of S1 found it asked only after the reply, so the Supervisor parked as for a plain
    stop and promised the guard's park); `--now --quit`: the hard stop's (no park), then its end."""
    events = []
    agent = _routed(events)
    real = agent.request_stop
    agent.request_stop = lambda why, fast=False: events.append(("end", why)) or real(why, fast)
    assert agent._post(Stop(), {"quit": True}) == Reply(True, "Stop done; the agent stops now (ctl stop --quit)")
    assert events == [("post", Stop(quit=True)), ("end", "ctl stop --quit")] and agent._stop.is_set()
    events.clear()
    agent = _routed(events)
    assert agent._post(Stop(), {"quit": False}) == Reply(True, "Stop done") and events == [("post", Stop())]
    events.clear()
    agent = _routed(events)
    real = agent.request_stop
    agent.request_stop = lambda why, fast=False: events.append(("end", why)) or real(why, fast)
    reply = agent._post(Stop(now=True), {"quit": True})
    assert [e[0] for e in events] == ["submit", "hold", "answer", "end"] and events[-1][1] == "ctl stop --now --quit"
    assert reply.ok and reply.said.endswith("the agent stops now (ctl stop --now --quit)")


def test_while_stopping_only_status_and_the_hard_stop_are_answered():
    """While the agent stops ([AGT] 11 step 1), a status is answered (it says so) and the hard stop still cuts and
    holds; anything else is refused, its controller not asked."""
    events = []
    agent = _routed(events)
    agent.stopping = "ctl stop --quit"
    for cmd in (Park(), Stop(), HuntAsk(), Guard("off"), Resume()):
        assert agent._post(cmd, {}) == Reply(False, "the agent is stopping (ctl stop --quit)")
    assert events == []
    reply = agent._post(Status(), {})
    assert reply.ok and reply.said == "the agent is stopping (ctl stop --quit)"
    assert reply.status["agent"]["stopping"] == "ctl stop --quit" and reply.status["controller"] == {"state": "idle"}
    assert reply.status["children"] == {"player": {"pid": None, "state": "up"}}
    assert agent._post(Stop(now=True), {}).ok and [e[0] for e in events] == ["submit", "hold", "answer"]


@windows
def test_the_agent_serves_its_control_pipe_and_ends_it_at_its_shutdown(monkeypatch):
    """The agent's control pipe on its agent-ctl thread (Agent._serve_ctl), its commands routed by Agent._post; its
    shutdown sets its event, joins its thread and closes the event; a pipe that can't be served (another process has
    its name) is said and paged."""
    events = []
    agent = _routed(events)
    agent._serve_ctl()
    try:
        assert agent._ctl.ready.wait(5.0)
        assert ctl.request("park", {}, 5.0) == Reply(True, "Park done")
        status = ctl.status_now()
        assert status["agent"]["pid"] == os.getpid() and status["children"]["player"]["state"] == "up"
    finally:
        agent._end_ctl()
        agent._join("agent-ctl", 5.0)
        agent._ctl.join(5.0)
        agent._close_ctl()
    assert not agent._threads["agent-ctl"].is_alive() and agent._ctl_event is None
    with pytest.raises(ctl.NoAgent):
        ctl.request("status", {}, 1.0)
    # Its name taken (a squatter's pipe of the same name, first instance): said and paged, nothing served.
    pages, lines = [], []
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append(title))
    monkeypatch.setattr(main.Agent, "log", lambda self, line: lines.append(line))
    squatter = winsec.create_pipe_instance(winsec.AGENT_PIPE, winsec.for_user(admins=False), first=True)
    try:
        agent = _routed([])
        agent._serve_ctl()
        agent._join("agent-ctl", 5.0)
        assert not agent._threads["agent-ctl"].is_alive()
        agent._close_ctl()
    finally:
        _winapi.CloseHandle(squatter)
    assert pages == ["MapleStory: the agent's control pipe failed"]
    assert any(line.startswith("agent: its control pipe isn't served") for line in lines)


# --- the hard stop end to end: the Supervisor and the Keeper ---------------------------------------------------

def _hard_stop_rig(monkeypatch, tmp_path) -> SimpleNamespace:
    """The hard stop end to end: the Supervisor's loop on a fake world (test_supervisor's World: its time moves as the
    loop sleeps, running what's due), the agent's routes (Agent._post, asked on a thread of its own as the control
    pipe's are: `ask`, back once the Supervisor has the command, and for a hard stop once the player's hold is asked),
    and a real Keeper (fake spawns, its hard stop told through the agent's own route: Agent._hard_stop_told) with the
    player started, ticked at each half second of the world's clock; `player_ends`: the player's clean end at its
    STOP; `run(until)`: the loop to `until`, every thread joined."""
    from test_agent_keeper import Spawns
    from test_supervisor import World, _agent, _grinds, _moves
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _agent(world)
    events, released, lines = [], [], []
    monkeypatch.setattr(service, "log_path", lambda: tmp_path / "perceive.log")
    monkeypatch.setattr(jobs, "inheritable_self", lambda: 99)
    monkeypatch.setattr(jobs, "close", lambda h: None)
    monkeypatch.setattr(client, "started", lambda pid: 7)
    monkeypatch.setattr(client, "alarm_up", lambda: world.alarm is not None)
    monkeypatch.setattr(client, "cut_running", lambda: events.append(("keeper's cut", round(world.t, 2))))
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lines.append)
    spawns = Spawns(events)
    keeper = children.Keeper(children.specs(settings.Features(agent=settings.AgentSettings(viewer="off")),
                                            lambda: 10002073), "thief", log=lines.append,
                             hard_stop=agent._hard_stop_told, spawn=spawns,
                             release=lambda log: released.append(world.t), python="python.exe",
                             clock=world.monotonic, sleep=world.sleep)
    keeper.start("player")
    first = spawns.last("player")
    with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
        f.write("12:00:00 player started; ...\n")
    agent.keeper = keeper
    replies, threads, submitted = {}, [], threading.Event()
    real_submit = sup.submit

    def submit(cmd):  # (the loop's world waits until the pipe's thread has posted)
        ticket = real_submit(cmd)
        if not isinstance(cmd, HardStop):
            submitted.set()
        return ticket
    sup.submit = submit

    def ask(name, cmd):  # (on the control pipe's thread, as agent.control.ControlServer posts it)
        submitted.clear()
        held = threading.Event()
        if isinstance(cmd, Stop):
            real_hold = keeper.hold_player
            keeper.hold_player = lambda why: (real_hold(why), held.set())
        thread = threading.Thread(target=lambda: replies.__setitem__(name, agent._post(cmd, {})),
                                  name="agent-ctl-1", daemon=True)
        threads.append(thread)
        thread.start()
        assert submitted.wait(5.0) and (held.wait(5.0) if isinstance(cmd, Stop) else True)

    def player_ends():  # (its STOP read: it stops cleanly)
        with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
            f.write("12:00:12 player stopped\n")
        first.proc.code = 0

    def run(until: float) -> None:
        world.at(until, lambda: sup.shutdown("the test's end"))
        try:
            sup.loop()
        finally:
            for thread in threads:
                thread.join(5.0)
        assert not any(thread.is_alive() for thread in threads)
    for t in range(1001, 1060):
        world.at(t + 0.5, keeper.tick)
    return SimpleNamespace(world=world, went=went, sup=sup, events=events, released=released, lines=lines,
                           agent=agent, keeper=keeper, spawns=spawns, first=first, replies=replies, threads=threads,
                           ask=ask, player_ends=player_ends, run=run)


def _stop_by_hand() -> int:
    """lab/STOP touched by someone, not the Keeper: its time set apart from any the Keeper's touches gave it (a touch
    in the same tick of Windows' clock would have the same)."""
    paths.STOP.touch()
    later = paths.STOP.stat().st_mtime_ns + 3_000_000_000
    os.utime(paths.STOP, ns=(later, later))
    return later


def test_ctl_stop_now_holds_the_player_and_sends_nothing_after(monkeypatch, tmp_path):
    """`ctl stop --now` while she hunts (Agent._post on the control pipe's thread, the Supervisor's loop on its own,
    the Keeper ticked every second): the Supervisor's one cut at once (and the Keeper's as its tick stops the player:
    two cut_running in all), no park, no plan after it, the hunt over; the player stopped and held (lab/STOP the
    Keeper's), not restarted, its keys not let go of (it stopped cleanly); `ctl resume` (the Supervisor's Resume, then
    Keeper.unhold) starts it again, lab/STOP lifted."""
    rig = _hard_stop_rig(monkeypatch, tmp_path)
    world, sup, keeper, spawns, events = rig.world, rig.sup, rig.keeper, rig.spawns, rig.events
    world.at(1001.0, lambda: sup.submit(Hunt(HuntPolicy(0, 10.0))))
    world.at(1011.0, lambda: rig.ask("stop", Stop(now=True)))
    world.at(1013.0, rig.player_ends)
    world.at(1030.0, lambda: rig.ask("resume", Resume()))
    world.at(1032.0, lambda: rig.threads[-1].join(5.0))
    rig.run(1060.0)
    assert world.cuts == [1011.0] and [e for e in events if e[0] == "keeper's cut"] == [("keeper's cut", 1011.5)]
    assert rig.went == [] and sup.sessions[0].over.value == "stopped" and sup.sessions[0].stop.now
    assert not [s for s in world.sent if 1011.0 < s[0] < 1030.0]
    assert spawns.count("player") == 2 and spawns.last("player") is not rig.first and rig.released == []
    assert rig.replies["stop"] == Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; "
                                              "nothing is sent until `ctl resume`; the key player stopped and held "
                                              "until `ctl resume`")
    assert rig.replies["resume"] == Reply(True, "resumed: idle; the key player starts again")
    assert f"agent: player held: {main.HELD_NOW}" in rig.lines
    assert "agent: player started again: `ctl resume`" in rig.lines
    assert keeper.children["player"].state == children.UP and not paths.STOP.exists()
    assert sup.last_hunt == {"n": 1, "over": "stopped", "exit": 9}


@pytest.mark.parametrize("hard", ["ctl stop --now", "a lab/STOP by hand"])
def test_a_resume_asked_before_the_hard_stop_is_handled_is_queued_and_both_resume(monkeypatch, tmp_path, hard):
    """The review of S1W-audit: `ctl resume` posted after a hard stop was asked but before the Supervisor's loop has
    handled it (`_resume_posted`'s hard-stop branch: `ctl stop --now` waiting for the hunt's end, or a resume in the
    tick the Keeper told it of a lab/STOP by hand, HardStop) waits for the loop, is answered "resumed: ..." once the
    halt it lifts has come, and both the agent and its key player resume (the player started again, lab/STOP lifted).
    Answered at once ("nothing to resume"), it had unheld the player while the agent ended HALTED(STOPPED)."""
    rig = _hard_stop_rig(monkeypatch, tmp_path)
    world, sup, keeper, spawns = rig.world, rig.sup, rig.keeper, rig.spawns
    seen = {}
    if hard == "ctl stop --now":
        world.at(1001.0, lambda: sup.submit(Hunt(HuntPolicy(0, 10.0))))
        world.at(1011.0, lambda: rig.ask("stop", Stop(now=True)))
        at = 1011.0
    else:  # (idle: the player ends at a STOP touched by hand, the Keeper's tick at 1020.5 holds it and tells)
        world.at(1020.2, lambda: (_stop_by_hand(), rig.player_ends()))
        at = 1020.5
    world.at(at, lambda: seen.update(hard=sup._hard, state=sup.state))  # (asked, not handled yet)
    world.at(at, lambda: rig.ask("resume", Resume()))
    if hard == "ctl stop --now":
        world.at(1013.0, rig.player_ends)
    world.at(1032.0, lambda: [thread.join(5.0) for thread in rig.threads])
    rig.run(1060.0)
    assert seen["hard"] is not None and seen["state"] is not State.HALTED, seen
    assert rig.replies["resume"].ok and rig.replies["resume"].said.startswith("resumed: idle"), rig.replies
    assert (sup.state, sup.halt) == (State.IDLE, None)
    player = keeper.children["player"]
    assert player.state == children.UP and spawns.count("player") == 2 and not paths.STOP.exists()


def test_a_stop_by_hand_after_ctl_resume_is_asked_holds_the_player_and_halts_the_supervisor_again(monkeypatch,
                                                                                                   tmp_path):
    """`ctl resume` lifts the lab/STOP there as it's asked (lab/STOP's time read then), a STOP by hand's among them, and
    not one touched after it: a STOP touched by someone once `ctl resume` is asked, before the Supervisor answers it
    (its loop's next tick, or seconds as her idle hunter is built for `--map M`), is a hard stop of its own (owner
    question 73: it holds while the agent runs). The player isn't started again, its STOP kept, and the Supervisor,
    resumed, halts again on it (by lab/STOP), said in the resume's reply; nothing is sent. One touched before `ctl
    resume` is asked is lifted with it: the player starts again, that STOP deleted."""
    rig = _hard_stop_rig(monkeypatch, tmp_path)
    world, sup, keeper, spawns = rig.world, rig.sup, rig.keeper, rig.spawns
    world.at(1001.0, lambda: sup.submit(Hunt(HuntPolicy(0, 10.0))))
    world.at(1011.0, lambda: rig.ask("stop", Stop(now=True)))
    world.at(1013.0, rig.player_ends)
    world.at(1030.05, lambda: rig.ask("resume", Resume()))  # (between two of the loop's ticks: 1030.0 and 1030.25)
    world.at(1030.15, _stop_by_hand)
    world.at(1032.0, lambda: rig.threads[-1].join(5.0))
    rig.run(1060.0)
    assert spawns.count("player") == 1 and paths.STOP.exists()
    player = keeper.children["player"]
    assert (player.state, player.hold) == (children.HELD, children.HOLD_HAND)
    assert (sup.state, sup.halt) == (State.HALTED, Halt.STOPPED)
    assert sup.why == "stopped by lab/STOP: nothing is sent until `ctl resume`"
    assert rig.replies["resume"] == Reply(False, f"resumed: idle; {main.STOP_SINCE}")
    assert not [s for s in world.sent if s[0] > 1011.0]

    # Touched before `ctl resume` is asked: lifted with it.
    paths.STOP.unlink()
    paths.PLAYER_LOG.unlink()
    rig = _hard_stop_rig(monkeypatch, tmp_path)
    world, sup, keeper, spawns = rig.world, rig.sup, rig.keeper, rig.spawns
    world.at(1001.0, lambda: sup.submit(Hunt(HuntPolicy(0, 10.0))))
    world.at(1011.0, lambda: rig.ask("stop", Stop(now=True)))
    world.at(1013.0, rig.player_ends)
    world.at(1029.95, _stop_by_hand)
    world.at(1030.05, lambda: rig.ask("resume", Resume()))
    world.at(1032.0, lambda: rig.threads[-1].join(5.0))
    rig.run(1060.0)
    assert spawns.count("player") == 2 and not paths.STOP.exists()
    assert keeper.children["player"].state == children.UP and sup.state is State.IDLE
    assert rig.replies["resume"] == Reply(True, "resumed: idle; the key player starts again")


# --- the commands that drive the game, and stop-player ----------------------------------------------------------

# Every subcommand, classed: the ones that drive the game (send it input or bring its window forward) and the rest.
DRIVES = {"player", "calibrate", "window", "snap", "act", "do", "lock", "combo", "hunt", "nav", "tour"}
DOESNT = {"run", "ctl", "stop", "guard", "stop-player", "clear-alarm", "notify", "character", "stats", "spot",
          "lie-target", "map", "keys", "perceive", "watch", "minimap", "web", "sim", "sheet", "track", "check", "list",
          "bench-look", "bench-capture", "bench-paste", "learn-colours", "bodies", "save-recent", "heading", "lab-usage",
          "coverage", "jitter", "respawn", "memory", "patrol"}
# The fewest words each subcommand parses with (its positionals)
ARGV = {"act": ["left"], "do": ["walk"], "lock": ["attack", "100"], "combo": ["jump_throw"], "hunt": ["kill"],
        "sheet": ["r"], "track": ["r"], "check": ["r"], "memory": ["f"], "patrol": ["f"], "sim": ["s"],
        "learn-colours": ["f", "--map", "1"], "ctl": ["status"]}


def test_every_subcommand_is_classed_as_driving_the_game_or_not():
    """Each of build_parser()'s subcommands is classed here, so a new one must be (owner question 46: the ones that
    drive the game are refused while the agent runs); and `_drives_game` says so of each, with the modes that differ
    (`hunt look` and `hunt shots` don't; `keys --read` and `stats --read` do; `stats --calibrate`, a saved frame, and
    `bench-look --live`, which never brings the game forward, don't; nor does `tour --loop`, the agent's hunt asked of
    it, while `tour`'s stops do; `stop` and `guard` are `ctl`'s aliases)."""
    parser = cli.build_parser()
    names = set(parser._subparsers._group_actions[0].choices)
    assert names == DRIVES | DOESNT and not DRIVES & DOESNT, sorted(names ^ (DRIVES | DOESNT))
    for name in names:
        args = parser.parse_args([name, *ARGV.get(name, [])])
        assert cli._drives_game(args) is (name in DRIVES), name
    for argv, drives in ((["hunt", "look"], False), (["hunt", "shots"], False), (["hunt", "clear"], True),
                         (["keys", "--read"], True), (["keys", "--frame", "f.png"], False), (["stats", "--read"], True),
                         (["stats", "--calibrate", "f.png"], False), (["bench-look", "--live"], False),
                         (["window", "--recover"], True), (["tour", "--loop"], False),
                         (["tour", "--stops", "2"], True), (["stop-player"], False), (["ctl", "stop", "--now"], False)):
        assert cli._drives_game(parser.parse_args(argv)) is drives, argv


def test_the_agents_start_sees_the_commands_that_drive_the_game_by_their_command_lines():
    """The review of C31: the agent's start refuses a dev command that drives the game by its process's command line
    (agent.oldstack.driving: lab/hunt.json, the claim it went by, went in S1), and those are the very commands
    `_drives_game` says drive it (the agent's layer doesn't import gamelab.__main__), but the key player (`player`,
    foreign_stack's own check by its mutex, whose orphan is adopted): every subcommand, the modes that differ, its
    options before its mode, --character before the command's name or after it, and how a command line may run it.
    The review of C31: the interpreter's flags in one word with its m (`-um gamelab`, `-Im gamelab`: Python takes
    them as `-u -m gamelab`), the package's __main__ by name (`-m gamelab.__main__`), a bare `--` before the command's
    name and the abbreviations argparse takes (`keys --rea`, `stats --rea`, `tour --loo`) run the same commands, and
    had gone unseen (`-m gamelab -- tour`, `keys --rea`) or been read as others. The review of S1T-agent: each word as
    Python is given it (quoted or not), and a word whose whitespace is neither a space nor a tab not looked into (it
    had been, for ever)."""
    from gamelab.agent import oldstack
    parser = cli.build_parser()
    names = set(parser._subparsers._group_actions[0].choices)
    cases = [[name, *ARGV.get(name, [])] for name in sorted(names)] + [
        ["hunt", "look"], ["hunt", "shots"], ["hunt", "clear"], ["hunt", "--kinds", "slime", "kill"],
        ["hunt", "--every", "1", "look"], ["keys", "--read"], ["keys", "--read", "--record"], ["keys", "--frame", "f.png"],
        ["stats", "--read"], ["stats", "--calibrate", "f.png"], ["bench-look", "--live"], ["window", "--recover"],
        ["tour", "--loop"], ["tour", "--map", "10002073", "--loop"], ["tour", "--stops", "2"], ["nav", "--walk", "5"],
        ["stop-player"], ["ctl", "stop", "--now"], ["ctl", "hunt", "--wait"], ["--character", "magician", "tour"],
        ["--character=magician", "hunt", "kill"], ["tour", "--character", "magician"],
        ["--character", "magician", "run"], ["--", "tour"], ["--character", "thief", "--", "hunt", "kill"],
        ["--character=thief", "--", "nav", "17"],
        ["--", "tour", "--loop"], ["--", "hunt", "look"], ["keys", "--rea"], ["stats", "--rea"], ["keys", "--rec"],
        ["tour", "--loo"], ["tour", "--map", "10002073", "--loo"]]
    for argv in cases:
        args = parser.parse_args(argv)
        drives = cli._drives_game(args) and args.cmd != "player"
        quoted = " ".join(f'"{word}"' for word in argv)
        for line in (f"python.exe -m gamelab {' '.join(argv)}",
                     f'"C:\\Program Files\\Python\\python.exe" -u -X utf8 -m gamelab {" ".join(argv)}',
                     f"python.exe -um gamelab {' '.join(argv)}", f"python.exe -X utf8 -Im gamelab {' '.join(argv)}",
                     f"python.exe -m gamelab.__main__ {' '.join(argv)}", f"python.exe -mgamelab {' '.join(argv)}",
                     f'python.exe -m "gamelab" {" ".join(argv)}', f'python.exe "-m" "gamelab" {quoted}',
                     f'"C:\\Program Files\\Python\\python.exe" "-um" "gamelab.__main__" {quoted}',
                     f'python.exe -m"gamelab" {quoted}',
                     f'powershell.exe -NoProfile -Command "python.exe -m gamelab {" ".join(argv)}"'):
            assert (oldstack.driving(line) is not None) is drives, line
    assert [oldstack.driving(f"python.exe -m gamelab {words}") for words in (
        "--character magician tour --map 10002073", "hunt --kinds slime kill", "keys --read --record", "nav 17",
        "-- tour", "keys --rea", '--character "two words" tour')] == [
        "tour", "hunt kill", "keys --read", "nav", "tour", "keys --read", "tour"]
    for line in ("python.exe -m gamelab", "python.exe -m gamelab.sim.golden check --jobs 8", "python.exe -m pytest -q",
                 "python.exe -m gamelabs tour", "python.exe C:/loops/grind_loop_thief.py",
                 "python.exe -um gamelab.agent tour", "python.exe -m gamelab.__main__x tour",
                 "python.exe --m gamelab tour", 'python.exe -m "gamelab tour"', 'python.exe "-m gamelab" tour',
                 'python.exe -m "gamelab" "tour --loop"'):
        assert oldstack.driving(line) is None, line
    # The review of S1T-agent: each word as Python is given it (the C runtime's rules: python.exe's own argv agrees,
    # 312 lines tried), so a quoted -m or module is seen: `-m "gamelab" tour` and `"-m" "gamelab" "tour"` run `tour`.
    assert oldstack.argv('python.exe "-m" "gamelab" "tour"') == ["python.exe", "-m", "gamelab", "tour"]
    assert oldstack.argv('"C:\\Py thon\\python.exe" a\\\\"b c" d "e""f" g\\h "x\\"y"') == [
        "C:\\Py thon\\python.exe", "a\\b c", "d", 'e"f', "g\\h", 'x"y']
    # The review of S1T-agent: whitespace but a space or a tab splits no word (python.exe's own argv agrees: a
    # newline, a vertical tab, a form feed, NEL, a no-break or an ideographic space), so a word with it alone is never
    # looked into as a command line of its own. It had been, `argv` giving it back whole, for ever (RecursionError):
    # any python.exe or powershell.exe with a multi-line `-c` or `-Command` script (as Git Bash runs one) failed the
    # agent's start. A dev command after such a word is still seen.
    for line in ('python.exe -c "import sys\nprint(sys.argv)"', "python.exe -c a\nb",
                 'powershell.exe -NoProfile -Command "Get-Date\r\nGet-Process"',
                 'powershell.exe -NoProfile -Command "$a = 1\n$b = 2"', 'python.exe -c "x\xa0y"',
                 'pythonw.exe "a\xa0b"', 'python.exe "a\x0bb"', 'python.exe "a\x0cb"', 'python.exe "a\x85b"',
                 'python.exe "a\u3000b"', 'python.exe -c "import os\n\nos.getpid()" "-m gamelab\ntour"'):
        assert oldstack.driving(line) is None, repr(line)
    assert oldstack.argv('python.exe -c "a\nb" c\xa0d') == ["python.exe", "-c", "a\nb", "c\xa0d"]
    assert oldstack.driving('python.exe -X "a\nb" -m gamelab tour') == "tour"


def test_a_command_that_drives_the_game_is_refused_while_the_agent_runs_but_not_the_agents_player(monkeypatch,
                                                                                                    capsys):
    """While the agent runs (its mutex held), a command that drives the game is refused (exit 1, said, nothing run):
    the agent alone sends plans (owner question 46). The viewers go on, and so do `ctl`'s alias `stop` and `tour
    --loop` (the agent's hunt, asked of it); the agent's own key player (its environment's GAMELAB_AGENT_CHILD, the pid
    its crash marker names) passes, another's doesn't. With no agent, all run as ever."""
    ran = []
    for name in ("cmd_tour", "cmd_hunt", "cmd_player", "cmd_keys", "cmd_stats", "cmd_stop", "cmd_window", "cmd_map",
                 "cmd_clear_alarm"):
        monkeypatch.setattr(cli, name, lambda args, name=name: ran.append(name) or 0)
    monkeypatch.delenv(winsec.AGENT_CHILD_ENV, raising=False)
    marker.update(pid=4242, clean=False)
    refused = "refused: the agent runs (pid 4242) and alone sends plans: use `python -m gamelab ctl`, or `ctl stop " \
              "--quit` first"
    with agent_running():
        for argv in (["tour"], ["hunt", "kill"], ["keys", "--read"], ["stats", "--read"], ["window", "--recover"],
                     ["player"]):
            assert cli.main(argv) == 1, argv
        assert ran == [] and capsys.readouterr().out.count(refused) == 6
        for argv in (["hunt", "look"], ["map", "--offline"], ["keys"], ["stats"], ["clear-alarm"], ["stop"],
                     ["tour", "--loop"]):
            assert cli.main(argv) == 0, argv
        assert ran == ["cmd_hunt", "cmd_map", "cmd_keys", "cmd_stats", "cmd_clear_alarm", "cmd_stop", "cmd_tour"]
        monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "4242")  # (the agent's own player)
        assert cli.main(["player"]) == 0 and ran[-1] == "cmd_player"
        monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "999")  # (another agent's: not this one's)
        assert cli.main(["player"]) == 1
    monkeypatch.delenv(winsec.AGENT_CHILD_ENV)
    ran.clear()
    assert cli.main(["tour"]) == 0 and cli.main(["player"]) == 0 and ran == ["cmd_tour", "cmd_player"]


@windows
def test_stop_player_while_the_agent_runs_sends_ctl_stop_now(capsys, monkeypatch):
    """`stop-player` while the agent runs is the hard stop over its pipe (`ctl stop --now`: the agent cuts, holds the
    player, touches lab/STOP itself), then waits for "player stopped" as ever; it cuts nothing and touches no STOP of
    its own. With no agent, today's: lab/STOP alone."""
    asked, said = [], []
    monkeypatch.setattr(client, "cut_running", lambda: pytest.fail("the agent cuts, not stop-player"))

    def post(cmd, flags):
        asked.append((cmd, flags))
        paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 player stopped\n", encoding="utf-8")
        return Reply(True, "stopped (ctl stop --now): every plan cut, she stays where she is; nothing is sent until "
                           "`ctl resume`; the key player stopped and held until `ctl resume`")
    with agent_running(), served(post, said):
        assert cli.main(["stop-player"]) == 0
    assert asked == [(Stop(now=True), {"quit": False})] and not paths.STOP.exists()
    out = capsys.readouterr().out
    assert "the agent: stopped (ctl stop --now): every plan cut" in out and out.rstrip().endswith("player stopped")
    assert cli.main(["stop-player"]) == 0 and paths.STOP.exists()  # (no agent: lab/STOP, as ever)


@windows
def test_stop_player_with_a_silent_agent_cuts_and_touches_stop(capsys, monkeypatch):
    """`stop-player` while the agent runs but doesn't answer in STOP_PLAYER_ASK_S (hung), or has no pipe served yet (it
    starts): lab/STOP touched here first, then every plan cut (the alarm up too), as the stop before the agent; the
    agent's Keeper takes that STOP as by hand (the player held, the controller told: tests/test_agent_keeper.py)."""
    assert cli.STOP_PLAYER_ASK_S == 2.0
    monkeypatch.setattr(cli, "STOP_PLAYER_ASK_S", 0.3)
    cuts, said, go = [], [], threading.Event()
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    monkeypatch.setattr(client, "alarm_up", lambda: True)  # (cut all the same)
    paths.PLAYER_LOG.write_text("12:00:01 player stopped\n", encoding="utf-8")
    with agent_running():
        with served(lambda cmd, flags: go.wait(10.0) and Reply(True, "late"), said) as server:
            try:
                assert cli.main(["stop-player"]) == 0
            finally:
                go.set()
            assert server.join(5.0)
        assert cuts == [True] and paths.STOP.exists()
        assert "the agent didn't answer in 0.3 s: lab/STOP touched and every plan cut here" in capsys.readouterr().out
        paths.STOP.unlink()
        assert cli.main(["stop-player"]) == 0  # (its pipe not served: the same)
        assert cuts == [True, True] and paths.STOP.exists()


@windows
def test_stop_player_stops_the_player_itself_when_the_agent_says_the_hard_stop_wasnt_done(capsys, monkeypatch):
    """`stop-player` while the agent runs takes its reply as the hard stop done only when it says so (ok): one that
    says it wasn't (a request this agent doesn't take, as after a pull that changed the wire under an agent that runs
    on; one it failed to take; its player not held) is said, then the stop is done here as with no answer: lab/STOP
    touched first, then every plan cut."""
    cuts = []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    paths.PLAYER_LOG.write_text("12:00:01 player stopped\n", encoding="utf-8")
    for said in ("bad request: version 2: this agent's is 1", "the agent failed to take it (RuntimeError: x)",
                 "stopped (ctl stop --now): every plan cut; the key player NOT held (see lab/agent.log)"):
        paths.STOP.unlink(missing_ok=True)
        with agent_running(), served(lambda cmd, flags, said=said: Reply(False, said), []):
            assert cli.main(["stop-player"]) == 0
        out = capsys.readouterr().out
        assert f"the agent: {said}" in out and "the agent didn't do it: lab/STOP touched and every plan cut here" in out
        assert paths.STOP.exists(), said
    assert cuts == [True, True, True]


@windows
def test_the_hard_stop_is_done_here_when_a_pipe_not_the_agents_has_its_name(capsys, monkeypatch):
    """A pipe at the agent's pipe name that isn't the agent's (another program's, in byte mode: the wire's message mode
    refused, ERROR_INVALID_PARAMETER) gives `ctl.request` no connection (None, its handle closed), never an OSError out
    of it: so `stop-player` and `ctl stop --now` while the agent runs stop the key player here (lab/STOP touched first,
    then every plan cut), not a traceback that stops nothing."""
    monkeypatch.setattr(cli, "STOP_PLAYER_ASK_S", 0.5)
    monkeypatch.setattr(ctl, "HARD_STOP_ASK_S", 0.5)
    cuts = []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    paths.PLAYER_LOG.write_text("12:00:01 player stopped\n", encoding="utf-8")
    handles = []
    try:
        for _ in range(3):  # (an instance a connection: PIPE_TYPE_BYTE, PIPE_READMODE_BYTE, PIPE_WAIT, all 0)
            handles.append(_winapi.CreateNamedPipe(winsec.AGENT_PIPE, _winapi.PIPE_ACCESS_DUPLEX |
                                                   _winapi.FILE_FLAG_OVERLAPPED, 0, _winapi.PIPE_UNLIMITED_INSTANCES,
                                                   4096, 4096, 0, _winapi.NULL))
        assert ctl.request("status", {}, 1.0) is None
        with agent_running():
            assert cli.main(["stop-player"]) == 0 and cuts == [True] and paths.STOP.exists()
            paths.STOP.unlink()
            assert ctl.cmd_ctl(_ctl("stop", "--now")) == 0 and cuts == [True, True] and paths.STOP.exists()
    finally:
        for handle in handles:
            _winapi.CloseHandle(handle)
    out = capsys.readouterr().out
    assert "the agent didn't answer in 0.5 s: lab/STOP touched and every plan cut here" in out
    assert "the agent didn't answer in 0.5 s: the hard stop done here: lab/STOP touched and every plan cut" in out


@windows
def test_the_hard_stop_is_done_here_when_a_pipe_at_the_agents_name_never_takes_its_request(capsys, monkeypatch):
    """The review of S1S-agent: a pipe at the agent's name that takes the wire's messages but has no buffer and never
    reads (another program's: the agent's own instances take a request whole, MAX_REQUEST bytes into BUFSIZE) held
    `ctl.request`'s send for as long as it lived (multiprocessing's send_bytes waits for ever), so `stop-player` and
    `ctl stop --now` never came to their fallback while it held it, nothing stopped. The send has the request's
    deadline too (ctl._send): the ask comes back None in its time, its write cancelled, and the hard stop is done here
    (lab/STOP touched first, then every plan cut); `tour --loop`'s end's stop, not waited for, comes back too. Each
    runs on a thread of the test's, the pipe's handles closed whatever came (a write it holds fails then) and the
    thread joined: none outlives the test."""
    monkeypatch.setattr(cli, "STOP_PLAYER_ASK_S", 0.5)
    monkeypatch.setattr(ctl, "HARD_STOP_ASK_S", 0.5)
    cuts = []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))
    paths.PLAYER_LOG.write_text("12:00:01 player stopped\n", encoding="utf-8")

    def against_it(fn) -> tuple:
        """`fn()` with such a pipe at the test's agent pipe name: (whether it was over within 5 s, what it returned, how
        long it took)."""
        mode = _winapi.PIPE_TYPE_MESSAGE | _winapi.PIPE_READMODE_MESSAGE | _winapi.PIPE_WAIT  # (no buffer: 0, 0)
        handles = [_winapi.CreateNamedPipe(winsec.AGENT_PIPE, _winapi.PIPE_ACCESS_DUPLEX | _winapi.FILE_FLAG_OVERLAPPED,
                                           mode, _winapi.PIPE_UNLIMITED_INSTANCES, 0, 0, 0, _winapi.NULL)
                   for _ in range(3)]
        out = {}

        def run():
            started = time.monotonic()
            try:
                out["value"] = fn()
            finally:
                out["s"] = time.monotonic() - started
        thread = threading.Thread(target=run, name="held-send", daemon=True)
        try:
            thread.start()
            thread.join(5.0)
            over = not thread.is_alive()
        finally:
            for handle in handles:
                _winapi.CloseHandle(handle)
            thread.join(10.0)
        assert not thread.is_alive()
        return over, out.get("value"), out.get("s")

    over, value, took = against_it(lambda: ctl.hard_stop(0.5))
    assert over and value is None and took < 2.0, (over, value, took)
    over, value, took = against_it(lambda: ctl.request("stop", {"held": "x"}, 0.5, wait=False))
    assert over and value is None and took < 2.0, (over, value, took)
    with agent_running():
        over, value, took = against_it(lambda: cli.main(["stop-player"]))
        assert over and value == 0 and took < 3.0 and cuts == [True] and paths.STOP.exists(), (over, value, took)
        paths.STOP.unlink()
        over, value, took = against_it(lambda: ctl.cmd_ctl(_ctl("stop", "--now")))
        assert over and value == 0 and took < 3.0 and cuts == [True, True] and paths.STOP.exists(), (over, value, took)
    out = capsys.readouterr().out
    assert "the agent didn't answer in 0.5 s: lab/STOP touched and every plan cut here" in out
    assert "the agent didn't answer in 0.5 s: the hard stop done here: lab/STOP touched and every plan cut" in out


@windows
def test_ctrl_c_in_a_send_that_a_pipe_holds_cancels_its_write_and_goes_on_raised(monkeypatch):
    """The review of S1T-agent: Ctrl+C as `ctl.request`'s send waits on a pipe at the agent's name that holds the write
    (no buffer, never read: `tour --loop`'s or `ctl hunt`'s ask waits up to REPLY_S there) cancels its write before it
    goes on (ctl._send's `except BaseException`): the write's end waited for in its `finally` comes at once, and the
    KeyboardInterrupt comes out of the request. Without the cancel that wait was for as long as the pipe held the write
    (here till its handles closed, then an OSError that ate the interrupt: None). Ctrl+C is the wait's KeyboardInterrupt
    here (ctl's _winapi, its wait for the write raising it), on a thread of the test's, joined, the pipe's handles closed
    whatever came."""
    class Interrupted:  # (ctl's _winapi, Ctrl+C come in its wait for the write)
        def __getattr__(self, name):
            return getattr(_winapi, name)

        @staticmethod
        def WaitForMultipleObjects(handles, wait_all, ms):
            raise KeyboardInterrupt
    monkeypatch.setattr(ctl, "_winapi", Interrupted())
    mode = _winapi.PIPE_TYPE_MESSAGE | _winapi.PIPE_READMODE_MESSAGE | _winapi.PIPE_WAIT  # (no buffer: 0, 0)
    handles = [_winapi.CreateNamedPipe(winsec.AGENT_PIPE, _winapi.PIPE_ACCESS_DUPLEX | _winapi.FILE_FLAG_OVERLAPPED,
                                       mode, _winapi.PIPE_UNLIMITED_INSTANCES, 0, 0, 0, _winapi.NULL)
               for _ in range(2)]
    out = {}

    def run():
        started = time.monotonic()
        try:
            out["value"] = ctl.request("hunt", {"minutes": 20}, 30.0)
        except BaseException as e:  # (KeyboardInterrupt: kept for the test, never this thread's end by it)
            out["raised"] = e
        finally:
            out["s"] = time.monotonic() - started
    thread = threading.Thread(target=run, name="interrupted-send", daemon=True)
    try:
        thread.start()
        thread.join(5.0)
        over = not thread.is_alive()
    finally:
        for handle in handles:
            _winapi.CloseHandle(handle)
        thread.join(10.0)
    assert not thread.is_alive()
    assert over and isinstance(out.get("raised"), KeyboardInterrupt) and "value" not in out, out
    assert out["s"] < 2.0, out


@pytest.mark.parametrize("error", [OSError(87, "The parameter is incorrect"), RuntimeError("x")])
def test_an_ask_that_raises_still_has_the_hard_stop_done_here(capsys, monkeypatch, error):
    """The review of S1S-agent: `stop-player` and `ctl stop --now` while the agent runs do the hard stop here whatever
    their ask raises but NoAgent (ctl.hard_stop's and ctl._hard_stop's catch-alls: an OSError of the pipe's, a failure
    of the ask's own), said ("the agent not asked (...)"): lab/STOP touched first, then every plan cut, exit 0, never a
    traceback that stops nothing. No test had reached either catch-all."""
    cuts = []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append(paths.STOP.exists()))

    def request(*a, **k):
        raise error
    monkeypatch.setattr(ctl, "request", request)
    paths.PLAYER_LOG.write_text("12:00:01 player stopped\n", encoding="utf-8")
    with agent_running():
        assert cli.main(["stop-player"]) == 0 and cuts == [True] and paths.STOP.exists()
        paths.STOP.unlink()
        assert ctl.cmd_ctl(_ctl("stop", "--now")) == 0 and cuts == [True, True] and paths.STOP.exists()
    out = capsys.readouterr().out
    said = f"the agent not asked ({type(error).__name__}: {error})"
    assert out.count(said) == 2, out
    assert f"{said}: the hard stop done here: lab/STOP touched and every plan cut" in out


def test_a_held_hunt_and_its_ends_stop_name_it_on_the_wire():
    """`tour --loop`'s hunt and its end's stop carry the name it gives its hunt (`held`: letters, digits and dashes,
    64 at most; agent.ctl._held's, a uuid's hex), the stop's command a Stop naming it, the hunt's a HuntAsk with it,
    which the controller makes the Hunt with; anything else for it is a bad request. Two asks of one hunt are equal
    whatever names they have (HuntAsk's `held` isn't compared). The log says which they are."""
    name = "0123456789abcdef0123456789abcdef"
    assert parse_request(_req("stop", {"held": name})) == (Stop(held=name), {"quit": False})
    ask = parse_request(_req("hunt", {"minutes": 20, "held": name}))[0]
    assert ask == HuntAsk(20.0) and ask.held == name and HuntAsk(20.0, held="x") == HuntAsk(20.0)
    for value in ("", "a b", "x" * 65, 5, None, ["x"], "naïve"):
        for verb in ("hunt", "stop"):
            with pytest.raises(BadRequest, match="held must be"):
                parse_request(_req(verb, {"held": value}))
    posted = []
    sup = SimpleNamespace(post=lambda cmd, timeout=None: posted.append(cmd) or Reply(True, "hunting"))
    host.SupervisorController(sup, lambda: settings.DEFAULT, log=lambda line: None).post(ask)
    assert posted == [Hunt(ask.policy(settings.DEFAULT), held=name)]
    assert control._what(ask, {}) == "ctl hunt (`tour --loop`'s)"
    assert control._what(Stop(held=name), {"quit": False}) == "ctl stop (`tour --loop`'s end)"
    # (`run --restart`'s quit so named, but with `--now`: the review of S1Z-quit-now found it untested)
    assert control._what(Stop(quit=True, restart=True), {"quit": True, "restart": True}) == ("ctl stop --quit (`run "
                                                                                              "--restart`'s)")
    assert control._what(Stop(now=True), {"quit": True, "restart": True}) == "ctl stop --now --quit"


@windows
def test_the_guard_command_is_ctl_guard_whatever_runs(capsys):
    """`python -m gamelab guard [mode]` is `ctl guard [mode]`: the guard runs in the agent alone and goes by
    lab/settings.toml's [guard] mode, and its old switch's file (lab/guard_mode.txt) no guard reads since the pet host
    went, so a `guard off` that wrote that file and said "off" left the agent's guard on, the one running then (C27's
    review) and, with no agent, the one started next (C28's): it parked her against the person's word. While the
    agent runs, through its pipe; with none, written for its next start (`guard` alone: the file's mode, no agent)."""
    from gamelab.agent import care
    from gamelab.behavior.vitals import Vitals
    from test_supervisor import World, _agent
    sup = _agent(World())
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    assert settings.current().guard.mode == "on"
    with agent_running(), served(agent._post, []):
        assert cli.main(["guard", "off"]) == 0 and settings.current().guard.mode == "off"
        assert cli.main(["guard"]) == 0
    old_switch = paths.SETTINGS.parent / settings.OLD_GUARD_MODE  # (lab/guard_mode.txt, which the first start imports)
    assert not old_switch.exists()
    assert capsys.readouterr().out.splitlines() == ["the guard is off (lab/settings.toml [guard] mode)",
                                                    "the guard is off"]
    assert cli.main(["guard", "alert"]) == 0 and settings.current().guard.mode == "alert"  # (no agent)
    assert cli.main(["guard"]) == ctl.NOT_RUNNING
    assert not old_switch.exists()
    assert capsys.readouterr().out.splitlines() == [
        "the guard is alert (lab/settings.toml [guard] mode): set for the agent's next start (no agent runs)",
        f"{ctl.NO_AGENT}; the guard is alert at its start (lab/settings.toml [guard] mode)"]
    assert cli.main(["guard", "off"]) == 0  # (no agent: the guard of the agent started next is off)
    nxt = _agent(World())
    assert care.GuardFeature(nxt, "MapleStory", Vitals())._mode() == "off"


def test_the_stop_command_is_ctl_stop_whatever_runs(capsys):
    """`python -m gamelab stop` is `ctl stop` (C29; behavior.guard.stop went): no command that drives the game, so not
    refused while the agent runs, where it's asked over its pipe (test_ctl_stop_while_hunting_parks_her_and_says_where);
    with no agent running it sends nothing: no dev command's hunt asked to stop (lab/stop_hunt.json, which `gamelab
    stop` wrote, went in S1, with the guard's note and lab/parked.json), no lab/STOP, no park and none promised (the
    review of C28 had a dev command's hunt it ended with the game away told the guard would park her, where no guard
    ran), exit 4 (no agent)."""
    assert not winsec.agent_running() and not cli._drives_game(cli.build_parser().parse_args(["stop"]))
    assert cli.main(["stop"]) == ctl.NOT_RUNNING
    assert capsys.readouterr().out.splitlines() == [ctl.NO_AGENT]
    assert not paths.STOP.exists()


def test_the_stop_command_is_ctl_stops_two_line_alias_and_nothing_more(capsys, monkeypatch):
    """`gamelab stop` is `ctl stop` and nothing more (owner question 50's two-line alias; the second review of C29):
    with no agent running (a dev command hunting or not: nothing names one since lab/hunt.json went in S1), it says no
    agent runs and no more, nothing sent (no lab/STOP), exit 4; and it asks `ctl stop` exactly as `ctl stop` does (no
    --now, --quit or --no-wait), its exit code `ctl`'s, nothing else done (the grind loops' STOP file isn't touched:
    [AGT] 9.3, the loops go with S1)."""
    assert cli.main(["stop"]) == ctl.NOT_RUNNING
    assert capsys.readouterr().out.splitlines() == [ctl.NO_AGENT]
    assert not paths.STOP.exists()
    asked = []
    monkeypatch.setattr(ctl, "cmd_ctl", lambda args: asked.append(args) or 7)
    assert cli.main(["stop"]) == 7 and capsys.readouterr().out == ""
    assert asked == [SimpleNamespace(verb="stop", now=False, quit=False, no_wait=False)]


@windows
def test_the_stop_command_while_the_agent_runs_asks_its_ctl_stop(capsys):
    """`gamelab stop` while the agent runs: a plain `ctl stop` over its pipe (Stop(), not the hard stop), its reply
    said, exit 0 she's there."""
    asked = []
    with agent_running(), served(lambda cmd, flags: asked.append((cmd, flags)) or Reply(True, "she parked on "
                                                                                         "platform 27"), []):
        assert cli.main(["stop"]) == 0
    assert asked == [(Stop(), {"quit": False})]
    assert capsys.readouterr().out.splitlines() == ["she parked on platform 27"]


@windows
def test_ctl_stop_while_hunting_parks_her_and_says_where(monkeypatch, capsys):
    """`gamelab stop`, `ctl stop`'s alias, while the agent hunts (test_guard's
    test_stop_with_a_hunt_running_asks_it_and_says_what_came_of_it, `gamelab stop`'s own, retired with it): asked over
    the agent's control pipe (Agent._post on the pipe's thread, the Supervisor's loop on its own, on test_supervisor's
    fake world), her hunt's stop asked and the plan playing cut at once, StopAsked at its next look and she parks
    (PARK's terms, nobody paged), and once her park is over it says where: exit 0 she's there; short of a safe place,
    1, a park wanted (the guard's)."""
    from test_supervisor import WENT, World, _agent, _grinds, _moves, _run
    for there, code, said in ((True, 0, WENT.said()), (False, 1, "not parked: too late; a park wanted, the guard's")):
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world, there=there)
        sup = _agent(world)
        agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
        agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
        submitted, threads, codes, real_submit = threading.Event(), [], [], sup.submit

        def submit(cmd, real_submit=real_submit, submitted=submitted):  # (the world waits for the pipe's post)
            ticket = real_submit(cmd)
            if isinstance(cmd, Stop):
                submitted.set()
            return ticket
        sup.submit = submit

        def stop(threads=threads, codes=codes, submitted=submitted):  # (`python -m gamelab stop`, as from a console)
            thread = threading.Thread(target=lambda: codes.append(cli.main(["stop"])), name="gamelab-stop",
                                      daemon=True)
            threads.append(thread)
            thread.start()
            assert submitted.wait(5.0)
        world.at(1011.0, stop)
        with agent_running(), served(agent._post, []):
            try:
                _run(sup, world, 1060.0, [(1001.0, Hunt(HuntPolicy(0, 10.0)))])
            finally:
                for thread in threads:
                    thread.join(10.0)
        assert threads and not any(thread.is_alive() for thread in threads)
        assert codes == [code] and capsys.readouterr().out.splitlines() == [said]
        assert world.cuts == [1011.0] and sup.sessions[0].over.value == "stopped" and world.pages == []
        assert [w[1:] for w in went] == [("STOP ASKED", "park", "there" if there else "not there")]
        assert not [s for s in world.sent if s[1] == "hunt" and s[0] > 1011.5]


@windows
def test_ctl_stop_quit_typed_in_a_console_brings_the_game_forward_itself_parks_her_then_the_agent_ends(monkeypatch,
                                                                                                       capsys):
    """`python -m gamelab ctl stop --quit` typed in a console (the console in front: the game isn't), over the agent's
    control pipe (Agent._post on the pipe's thread, the Supervisor's loop on its own, on test_supervisor's fake world):
    what to do is said at once, as the agent is reached (ctl.QUIT_ASKED: the agent brings the game to the front now and
    parks her, hands off; the owner's answer 3 of 2026-11-25); it does so at once (1002), she parks, the reply where,
    exit 0, then the agent's end asked (Agent.request_stop, by `ctl stop --quit`). With the game in front as it's
    taken (from a remote shell, someone at the game) and keys typed at it all through its 30 s: no park (its quiet
    rule, the owner's answer (b) of 2026-11-24's third round, kept there), the reply says she isn't parked and why (the
    keyboard or mouse in use), exit 1, the agent's end asked all the same, and its real shutdown (Agent.shutdown: the
    marker clean) keeps the park for its next start, which wants it (the audit of S1: none was kept, and the reply
    promised the guard's park as the agent ended). A Lie Detector come in its wait (1008, answered at 1050; its gate
    shut till then, Windows telling nothing of the foreground's changes, so the wait lasts): no reply and no end asked
    while it's waited out (the owner's answer 1 of 2026-11-24: run G's audit found the console answered "not parked"
    at the alarm and the agent ended with it up), then from its clear's settle: brought forward at once to look at its
    pass dialog (1052), she parks once nobody has used the keyboard or mouse for 10 s (nobody since 1002), exit 0, then
    the agent's end."""
    from test_supervisor import KEPT, UNPARKED, WENT, World, _agent, _grinds, _heard_from, _moves, _run, _told, _typed
    from gamelab.agent.supervisor import KEPT_IN_USE
    unparked = f"not parked: {KEPT_IN_USE}; {UNPARKED}{KEPT}"
    for typing, code, said, ld in ((False, 0, WENT.said(), False), (True, 1, unparked, False),
                                   (False, 0, WENT.said(), True)):
        _grinds(monkeypatch, world := World())
        went = _moves(monkeypatch, world)
        sup = _heard_from(monkeypatch, world, _agent(world), 1008.5) if ld else _told(monkeypatch, world, _agent(world))
        world.front = typing  # (the console in front; the game, with someone typing at it)
        _typed(world, 1002.0, 1100.0 if typing else None)
        if ld:
            world.lie_detector(1008.0, 1050.0)
        agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
        agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
        agent._marked = True  # (its start wrote its own fields: its shutdown marks the marker clean)
        agent._console = False  # (its lines in lab/agent.log alone: this console is `ctl`'s)
        submitted, threads, codes, real_submit = threading.Event(), [], [], sup.submit

        def submit(cmd, real_submit=real_submit, submitted=submitted):  # (the world waits for the pipe's post)
            ticket = real_submit(cmd)
            if isinstance(cmd, Stop):
                submitted.set()
            return ticket
        sup.submit = submit

        def stop(threads=threads, codes=codes, submitted=submitted):  # (`ctl stop --quit`, from a console)
            thread = threading.Thread(target=lambda: codes.append(cli.main(["ctl", "stop", "--quit"])),
                                      name="gamelab-ctl", daemon=True)
            threads.append(thread)
            thread.start()
            assert submitted.wait(5.0)
        world.at(1002.0, stop)
        early = []
        world.at(1045.0, lambda agent=agent, codes=codes, early=early: early.append((agent._stop.is_set(),
                                                                                       list(codes))))
        with agent_running(), served(agent._post, []):
            try:
                _run(sup, world, 1100.0)
            finally:
                for thread in threads:
                    thread.join(10.0)
        assert threads and not any(thread.is_alive() for thread in threads)
        out = capsys.readouterr().out.splitlines()
        assert codes == [code] and out == [ctl.QUIT_ASKED, f"{said}; the agent stops now (ctl stop --quit)"]
        assert agent._stop.is_set() and agent._why == "ctl stop --quit"
        assert early == [(False, [])] or not ld  # (no reply, and no end asked, while it's waited out)
        assert ([w[1:] for w in went] == [("PARK", "park", "there")]) is (not typing)
        assert world.fronted == ([] if typing else [1052.0] if ld else [1002.0])
        assert not [s for s in world.sent if s[0] < (world.fronted or [2000.0])[0]]  # (none before it was in front)
        agent.shutdown(agent._why)  # (its main thread's, once its end is asked: the controller's end, the marker)
        record = marker.read()
        assert record["clean"] is True and (record["wanted"] is None) is (not typing)
        nxt = _agent(world := World(t=3000.0), previous=record)
        _run(nxt, world, 3005.0)
        assert (nxt.wanted_park is None) is (not typing)


@windows
@pytest.mark.parametrize("asked", ["ctl stop --quit", "run --restart"])
def test_a_quit_or_restart_while_the_guard_knows_shes_parked_ends_the_agent_at_once(monkeypatch, capsys, desk, asked):
    """The owner's answer 1 of 2026-11-24's second round, over the agent's control pipe (Agent._post on the pipe's
    thread, the Supervisor's loop with its care features, the real guard's, on its own: test_supervisor's fake world
    and test_agent_care's desk): idle, her last park on her safe platform (`ctl park` with the game in front), then the
    game sent behind a console with nothing of anyone's at the game since. `ctl stop --quit` typed there says its
    notice as the quit is written (ctl.QUIT_ASKED), then at once "parked: where her last park left her, ...", exit 0,
    the agent's end asked; `run --restart` the same (its own notice, ctl.RESTART_ASKED, and its own quit, by
    `run --restart`: no park passed to the new agent), and starts the new agent (here the logon task) once the one
    asked has ended (its shutdown done, its mutex let go of), not before. Nobody paged; the agent's real shutdown leaves
    no park in lab/session.json, and its next start wants none. (Before it: a minute's wait for the game, "not parked",
    exit 1, "she isn't parked" paged, a park kept.)"""
    from test_agent_care import CONSOLE, PARKED_ALREADY, Feed, _keyed_parks
    from test_agent_care import _agent as _cared
    from test_supervisor import World, _run
    paths.PLAYER_LOG.unlink(missing_ok=True)
    world = desk.world = World()
    went = _keyed_parks(monkeypatch, desk, world)
    sup = _cared(world, Feed(world))

    def behind():
        desk.front, world.front = CONSOLE, False
    world.at(1010.0, behind)
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    agent._marked = True  # (its start wrote its own fields: its shutdown marks the marker clean)
    agent._console = False  # (its lines in lab/agent.log alone: this console is the command's)
    order, threads, codes, submitted, real_submit = [], [], [], threading.Event(), sup.submit

    def submit(cmd, real_submit=real_submit):  # (the world waits for the pipe's post)
        ticket = real_submit(cmd)
        if isinstance(cmd, Stop):
            submitted.set()
        return ticket
    sup.submit = submit
    monkeypatch.setattr(main.task, "installed", lambda: True)
    monkeypatch.setattr(main.task, "start", lambda: order.append("started") or 0)
    monkeypatch.setattr(main.elevate, "wait_until_up", lambda timeout: {"agent": {"pid": 77}})
    command = ((lambda: cli.main(["ctl", "stop", "--quit"])) if asked == "ctl stop --quit" else
               (lambda: main.cmd_run(cli.build_parser().parse_args(["run", "--restart"]), None)))

    def ask():  # (typed in the console, in front now)
        thread = threading.Thread(target=lambda: codes.append(command()), name="gamelab-ctl", daemon=True)
        threads.append(thread)
        thread.start()
        assert submitted.wait(5.0)
    world.at(1012.0, ask)
    try:
        with agent_running():
            with served(agent._post, []):
                _run(sup, world, 1100.0, [(1002.0, Park())])
            agent.shutdown(agent._why)  # (its main thread's, once its end is asked: the controller's end, the marker)
            order.append("ended")  # (its mutex let go of next)
    finally:
        for thread in threads:  # (`run --restart`'s, the mutex let go of: its only wait left is `_restart`'s poll, so
            # joined till it has ended, never left running past the test's end, where the logon task it starts next
            # would be the real one: the review of S1Z-parked-quit; faulthandler_timeout names a hang. The quit's can
            # reach no more than a closed pipe)
            thread.join() if asked == "run --restart" else thread.join(10.0)
    assert threads and not any(thread.is_alive() for thread in threads)
    assert codes == [0] and agent._why == asked
    out = capsys.readouterr().out.splitlines()
    said = f"{PARKED_ALREADY}; the agent stops now ({asked})"
    if asked == "ctl stop --quit":
        assert out == [ctl.QUIT_ASKED, said] and order == ["ended"]
    else:
        assert out[:3] == [ctl.RESTART_ASKED, f"the agent: {said}", "the agent has ended: starting it again"], out
        assert order == ["ended", "started"]  # (the new agent started once the one asked had ended)
    assert [w[1:] for w in went] == [("park", "there")] and not [s for s in world.sent if s[0] > went[0][0] + 2.0]
    assert world.pages == []
    record = marker.read()
    assert record["clean"] is True and record["wanted"] is None
    nxt = _cared(world := World(t=3000.0), Feed(world), previous=record)
    desk.world, desk.input_at = world, None
    _run(nxt, world, 3005.0)
    assert nxt.wanted_park is None


@windows
@pytest.mark.parametrize("case", ["[hunt] map another", "--map another", "[hunt] map edited", "--guard off",
                                  "--guard alert", "not told", "the same map, the guard on"])
def test_run_restart_parks_her_first_where_the_new_agent_wont_take_her_park_over(monkeypatch, capsys, case):
    """The owner's answer 2 of 2026-11-25, over the agent's control pipe (Agent._post on the pipe's thread, the
    Supervisor's loop on test_supervisor's fake world): the old agent idles on OTHER (the map of her hunt there), the
    game behind the console `run --restart` is typed in (1010, Windows telling it). Its request tells the agent the
    map the new agent will watch and its guard's mode (main._next_agent: `--map`, `--guard`, else lab/settings.toml's
    [hunt] map and [guard] mode as they read now, an edit of [hunt] map since the old agent's start among it); where
    the new agent won't take her park over (another map, its guard off or on alert only, either not told), the old
    agent parks her first by the quit's rule, the game brought to the front at once (1012) and her park, said in its
    reply ("parked ...; parked before the agent ends, as the new agent won't take her park over (why)"), nobody paged,
    then it ends, and the new agent is started only once it has; with the same map and the guard on, it ends at once,
    no park of its own and nothing brought forward, the park passed on, as before. Run I's audit found the park passed
    on and dropped by a new agent on another map, or never made by one whose guard was off or on alert only, she left
    where she was, the console having said the new agent would park her, nobody paged."""
    from gamelab.agent.supervisor import FIRST, NEXT_ALERT, NEXT_OFF, NEXT_UNTOLD, RESTARTS
    from test_supervisor import (MAP, OTHER, PASSED, WENT, World, _agent, _console, _grinds, _moves, _run, _told,
                                 _typed)
    named = 10002099  # (`--map`'s)
    extra = {"--map another": ["--map", str(named)], "--guard off": ["--guard", "off"],
             "--guard alert": ["--guard", "alert"]}.get(case, [])
    if case != "not told":  # (none set, none hunted, none named: no map told)
        settings.save({"hunt": {"map": MAP if case == "[hunt] map another" else OTHER}})
    why = {"[hunt] map another": f"it will watch map {MAP}, not map {OTHER}, where she is",
           "--map another": f"it will watch map {named}, not map {OTHER}, where she is",
           "[hunt] map edited": f"it will watch map {MAP}, not map {OTHER}, where she is",
           "--guard off": NEXT_OFF, "--guard alert": NEXT_ALERT, "not told": NEXT_UNTOLD}.get(case)
    _grinds(monkeypatch, world := World())
    went = _moves(monkeypatch, world)
    sup = _told(monkeypatch, world, _agent(world, map_id=OTHER))
    if case == "[hunt] map edited":
        world.at(1005.0, lambda: settings.save({"hunt": {"map": MAP}}))  # (after the old agent's start)
    _console(world, sup, 1010.0)
    _typed(world, 1010.0, 1011.5, every=0.5)  # (`run --restart` typed there)
    agent = main.Agent(cli.build_parser().parse_args(["run", "--foreground"]), None)
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    agent._marked = True  # (its start wrote its own fields: its shutdown marks the marker clean)
    agent._console = False  # (its lines in lab/agent.log alone: this console is the command's)
    order, threads, codes, submitted, real_submit = [], [], [], threading.Event(), sup.submit

    def submit(cmd, real_submit=real_submit):  # (the world waits for the pipe's post)
        ticket = real_submit(cmd)
        if isinstance(cmd, Stop):
            submitted.set()
        return ticket
    sup.submit = submit
    monkeypatch.setattr(main.task, "installed", lambda: True)
    monkeypatch.setattr(main.task, "start", lambda: order.append("started") or 0)
    monkeypatch.setattr(main.elevate, "relaunch_elevated", lambda argv: order.append("started") or 42)  # (flags)
    monkeypatch.setattr(main.elevate, "wait_until_up", lambda timeout: {"agent": {"pid": 77}})

    def ask():  # (typed in the console, in front now)
        thread = threading.Thread(target=lambda: codes.append(main.cmd_run(cli.build_parser().parse_args(
            ["run", "--restart", *extra]), None)), name="gamelab-run", daemon=True)
        threads.append(thread)
        thread.start()
        assert submitted.wait(5.0)
    world.at(1012.0, ask)
    try:
        with agent_running():
            with served(agent._post, []):
                _run(sup, world, 1100.0)
            agent.shutdown(agent._why)  # (its main thread's, once its end is asked: the controller's end, the marker)
            order.append("ended")  # (its mutex let go of next)
    finally:
        for thread in threads:  # (its only wait left is `_restart`'s poll of the mutex, let go of: joined till it has
            thread.join()       # ended, never left running past the test's end; faulthandler_timeout names a hang)
    assert threads and not any(thread.is_alive() for thread in threads)
    assert codes == [0] and agent._why == "run --restart" and order == ["ended", "started"], case
    out = capsys.readouterr().out.splitlines()
    if why is None:
        said = f"not parked: {RESTARTS}; she's where she was, and {PASSED}"
        assert world.fronted == [] and went == [] and marker.read()["wanted"]["by"] == "run --restart"
    else:
        said = f"{WENT.said()}; {FIRST} ({why})"
        assert world.fronted == [1012.0] and [w[1:] for w in went] == [("PARK", "park", "there")], case
        assert marker.read()["wanted"] is None
    assert out[:2] == [ctl.RESTART_ASKED, f"the agent: {said}; the agent stops now (run --restart)"], (case, out)
    # (`--guard off` or `alert`: she's parked, no park passed on, so nothing said of the new agent's guard's park: the
    # review of 126edf74 found main.RESTART_GUARD said of a park that doesn't exist)
    assert not [line for line in out if line.startswith("the new agent's guard")], out
    assert "the agent has ended: starting it again" in out and world.pages == []


# --- run: its status, --restart, and the wait for the agent it started -------------------------------------------

@windows
def test_run_with_an_agent_up_says_its_ctl_status(capsys):
    status = {"agent": {"pid": 4242, "character": "thief", "elevated": True}, "controller": {"state": "idle"},
              "children": {}}
    with agent_running(), served(lambda cmd, flags: Reply(True, "the agent runs", status), []):
        assert main.cmd_run(cli.build_parser().parse_args(["run"]), None) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:3] == ["an agent runs already:", "  the agent: pid 4242, thief, elevated", "    it's idle"]


@windows
def test_wait_until_up_asks_ctl_status_over_the_pipe_by_default():
    """elevate.wait_until_up's look, by default, is `ctl status` over the control pipe (`_pipe_status`): None with no
    pipe (not up), the agent's status once one answers. (Its looks every half second, until its timeout:
    tests/test_agent_lifecycle.py's test_wait_until_up_looks_every_half_second_until_its_timeout.)"""
    status = {"agent": {"pid": 4242}}
    with pytest.raises(ctl.NoAgent):
        ctl.request("status", {}, 0.5)
    assert elevate._pipe_status() is None  # (no pipe yet: not up)
    with served(lambda cmd, flags: Reply(True, "the agent runs", status), []):
        assert elevate.wait_until_up(5.0) == status


def test_run_restart_stops_the_agent_then_starts_one(monkeypatch, capsys):
    """`run --restart`: its own quit to the agent running (`ctl stop --quit` with the `restart` flag: the agent ends at
    once, with no park of its own and no wait for the game, the park it wants passed to the new agent: the owner's
    answer (a) of 2026-11-24's third round; told the new agent's map and guard's mode, main._next_agent, where it won't
    take her park over she's parked first, the owner's answer 2 of 2026-11-25, so its reply control.QUIT_REPLY_S at
    most), then, once it took it (its end asked, or under way), its mutex waited for (RESTART_WAIT_S at most), then
    started as `run` does (here the logon task); not answered, not taken (busy, or the agent failed to take it, an agent
    from before the flag among them: said at once, with no wait) or not gone, not restarted (1); with no agent running,
    started at once. Once the quit is written to the agent (`request`'s `sent`: no connection made waits on it, the
    review of S1X-quit), what comes of it is said at once (ctl.RESTART_ASKED: the old agent ends at once, the new one's
    guard parks her, or where it won't take her park over, the old one parks her first: the review of dae952ff found
    the new one's park promised whatever its mode), before the reply."""
    asked, ran = [], []
    running = iter([True, True, False])  # (asked once, then looked at as it ends)
    monkeypatch.setattr(winsec, "agent_running", lambda: next(running, False))

    def request(verb, args=None, timeout=None, seen=None, sent=None, **kw):  # (its request written: `sent`, then its
        asked.append((verb, args, timeout, seen))                          # reply)
        if sent is not None:
            sent()
        print("(the reply comes)")
        return Reply(True, "she parked; the agent stops now (ctl stop --quit)")
    monkeypatch.setattr(ctl, "request", request)
    monkeypatch.setattr(main.task, "installed", lambda: True)
    monkeypatch.setattr(main.task, "start", lambda: ran.append("task") or 0)
    monkeypatch.setattr(main.elevate, "wait_until_up", lambda timeout: {"agent": {"pid": 77}})
    assert main.cmd_run(cli.build_parser().parse_args(["run", "--restart"]), None) == 0
    # (the new agent's guard's mode as it will read it, lab/settings.toml's; no map: none set, none hunted, none named)
    assert asked == [("stop", {"quit": True, "restart": True, "guard": "on"}, control.QUIT_REPLY_S, None)]
    assert ran == ["task"]
    out = capsys.readouterr().out
    assert out.splitlines()[:2] == [ctl.RESTART_ASKED, "(the reply comes)"]
    assert ctl.RESTART_ASKED == ("`run --restart`: the agent running ends at once, with no park of its own and no "
                                 "wait for the game (a park or retreat moving her finishes first, and a Lie Detector "
                                 "under way is waited out till its pass dialog is closed: answer the test at the "
                                 "game, then close the dialog or leave it for the agent's click; with the game "
                                 "behind, the agent brings it to the front itself to see that once nobody has used "
                                 "the keyboard or mouse for 10 s, but not at the wrong resolution, windowed at "
                                 "1920x1080 or at another size Alt+Enter twice comes back to, nor at another size with "
                                 "the window fix off or given up: set it to 1366x768 then). The "
                                 "park it wants passes to the new agent, whose guard parks her once the game is in "
                                 "front and nobody plays her (with the game at the wrong resolution its reply says so: "
                                 "set it to 1366x768 in the game's "
                                 "options). Where the new agent won't take it over (it will watch another map than "
                                 "the one she's on, or its guard will be off or on alert only: by this command's "
                                 "--map, --guard or --no-controller, or by lab/settings.toml; or another `run "
                                 "--restart` asked meanwhile won't), the agent running parks her first as `ctl stop "
                                 "--quit` does, then ends: it brings the game to the front now and parks her, so keep "
                                 "your hands off the keyboard and mouse till then (with the game in front already, or "
                                 "touched before she parks, she parks once nobody has used either for 10 s; at the "
                                 "wrong resolution it ends at once, not parked, saying so; at another size with the "
                                 "window fix off or given up it doesn't bring it forward: set it back to 1366x768 at "
                                 "the game and bring it to the front yourself, she parking then but where her park "
                                 "waits on a look at that dialog all the same, `ctl status` saying so; while she "
                                 "hunts, her hunt's stop parks her at its next look with the game in front, whoever "
                                 "is at it; 30 s at most, then it ends with her where she is, says so and pages). "
                                 "None passes, and none is made, if the guard knows she's parked already (this "
                                 "agent's last park got her there and nobody has touched the game since: typed by "
                                 "hand at the PC that's seldom so, as the switch to this console counts as touching "
                                 "the game)")
    assert ctl.QUIT_ASKED == ("`ctl stop --quit`: she parks, then the agent ends. The agent brings the game to the "
                              "front now and parks her: keep your hands off the keyboard and mouse till then (touched "
                              "before she parks, or with the game in front already, she parks once nobody has used "
                              "either for 10 s; with the game at the wrong resolution, windowed at 1920x1080 or at "
                              "another size Alt+Enter twice comes back to, it ends at once, while she hunts too, not "
                              "parked, saying so: set it to 1366x768 in the game's options; at another size with the "
                              "window fix off or given up, the agent doesn't bring it forward: set it back to "
                              "1366x768 at the game and bring it to the front "
                              "yourself, she parking then but where her park waits on a look at the Lie Detector's "
                              "pass dialog all the same, which doesn't come at that size (the agent having restored a "
                              "minimized game to read its size, or the agent before having ended with that dialog not "
                              "seen gone: `ctl status` says so); while the keyboard or mouse is in use it waits, 30 s "
                              "at most; past that, or with no park to be made, the agent ends with her where she is, "
                              "and says so; while she hunts, her hunt's stop parks her at its next look with the game "
                              "in front, whoever is at it, and a hunt's start under way brings the game forward at "
                              "once, as a hunt's start does, and she parks at its first look). If the guard knows "
                              "she's parked already (this agent's last park got her there and nobody has touched the "
                              "game since), it ends at once; typed by hand at the PC that's seldom so, as the switch "
                              "to this console counts as touching the game (a click on it, a mouse move with the game "
                              "in front, Alt+Tab from it). A Lie Detector meanwhile is waited out: answer the test at "
                              "the game, close its pass dialog (\"You have successfully passed\") or leave it for the "
                              "agent's click about a minute after it shows (with the game behind, the agent brings it "
                              "to the front at once to see the dialog closed, but not at the wrong resolution nor at "
                              "another size with the window fix off or given up: set it to 1366x768 then), then keep "
                              "your hands off the keyboard and mouse "
                              "for 10 s: she parks then, within 30 s of the dialog's close, where a park is wanted "
                              "after it")
    assert "the agent: she parked; the agent stops now (ctl stop --quit)" in out
    assert "the agent has ended: starting it again" in out and "the agent: pid 77" in out
    assert main.cmd_run(cli.build_parser().parse_args(["run", "--restart"]), None) == 0  # (none running: started)
    assert "no agent runs: starting one" in capsys.readouterr().out and ran == ["task", "task"] and len(asked) == 1
    assert main.RESTART_WAIT_S == 1380.0
    # Not answered: not restarted.
    monkeypatch.setattr(winsec, "agent_running", lambda: True)
    monkeypatch.setattr(ctl, "request", lambda *a, **k: None)
    assert main.cmd_run(cli.build_parser().parse_args(["run", "--restart"]), None) == 1
    assert ("didn't answer `run --restart`'s `ctl stop --quit`: not restarted" in capsys.readouterr().out
            and len(ran) == 2)
    # Answered but never gone in RESTART_WAIT_S: not restarted.
    clock = [0.0]
    monkeypatch.setattr(ctl, "request", lambda *a, **k: Reply(False, "not parked: too late; the agent stops now (run "
                                                                     "--restart)"))
    assert main._restart(clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)) == 1
    assert "hasn't ended in 1380 s: not restarted" in capsys.readouterr().out and clock[0] >= 1380.0
    # Answered but not taken (busy, or it failed to take it): not restarted, at once, nothing waited for.
    for said in (control.BUSY.format(n=control.MAX_CONNECTIONS), "the agent failed to take it (RuntimeError: x)",
                 "bad request: version 1: this agent's is 2"):
        clock = [0.0]
        monkeypatch.setattr(ctl, "request", lambda *a, said=said, **k: Reply(False, said))
        assert main._restart(clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)) == 1
        out = capsys.readouterr().out
        assert f"the agent: {said}" in out and "didn't take `run --restart`'s `ctl stop --quit`: not restarted" in out
        assert clock[0] == 0
    # The agent stopping already: its end waited for, then started.
    running = iter([True, False])
    monkeypatch.setattr(winsec, "agent_running", lambda: next(running, False))
    monkeypatch.setattr(ctl, "request", lambda *a, **k: Reply(False, "the agent is stopping (Ctrl+C)"))
    assert main.cmd_run(cli.build_parser().parse_args(["run", "--restart"]), None) == 0 and len(ran) == 3
    assert "the agent has ended: starting it again" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["off", "alert", "on"])
def test_run_restart_with_guard_says_what_the_new_agents_guard_does_with_the_park_passed_on(monkeypatch, capsys,
                                                                                           mode):
    """The review of S1Z-quit-now: `run --restart --guard M` starts the new agent with M held over lab/settings.toml's
    [guard] mode for its run (run_flags: agent.host.GuardOver). Its request tells the agent running that mode (the
    owner's answer 2 of 2026-11-25: off or on alert only, nothing of the new agent's parks her, so the old agent parks
    her first), over the file's (off here); and after its reply, where that leaves the park the line speaks of
    (main.passes_park, by M: on, the park the new agent wants, NEW_WANTS; off or on alert only, the one it won't make,
    the old agent having tried first, WONT_PARK), it says what the new agent's guard does (main.RESTART_GUARD); with no
    `--guard`, the file's mode told, and nothing more said. Where none passes (she's parked: by its last park, known
    so, or by its own park first; nothing to park; none passing), nothing of it said: the review of 126edf74 found it
    said of a park that doesn't exist. Nor, on, where the new agent won't park her (another map than hers: the old
    agent tried first, WONT_PARK): the review of 27904200 found "it parks her ... whenever a park is wanted" said right
    after that reply, with `--map M` or no map told; nor, off or on alert only, after the words of a park passed on
    (never their reply live: the rule is the mode's). On, a park passed on held for a look at the Lie Detector's pass
    dialog the agent before ended with not seen gone (KEPT_WHEN in its reply) has that said too (main.RESTART_HELD:
    the review of 994b93f8 found "it parks her ... whenever a park is wanted" said of it, which at 1920x1080 windowed
    it never does)."""
    from gamelab.agent.control import KEPT_WHEN, NEW_WANTS, WONT_PARK
    from gamelab.agent.supervisor import (FIRST, KNOWN_PARKED, NEXT_ALERT, NEXT_OFF, NEXT_UNTOLD, NOBODY_SINCE,
                                          NOTHING_TO_PARK, RESTARTS)
    ran, asked = [], []
    settings.save({"guard": {"mode": "off"}})
    stops = "; the agent stops now (run --restart)"
    wont = NEXT_OFF if mode == "off" else NEXT_ALERT
    new_wants = (f"not parked: {RESTARTS}; she's where she was, and {NEW_WANTS}, on this game and map: its guard's once "
                 "the game is in front and nobody plays her")
    passed = (new_wants if mode == "on" else
              f"not parked: no idle hunter to drive her with; she's where she was, and {WONT_PARK} ({wont})")
    replies = [(Reply(False, passed + stops), True),
               (Reply(True, f"{KNOWN_PARKED}, on platform 27 (a ledge), {NOBODY_SINCE}{stops}"), False),
               (Reply(True, f"parked on platform 27 (a ledge); {FIRST} ({wont}){stops}"), False),
               (Reply(True, NOTHING_TO_PARK + stops), False),
               (Reply(False, f"not parked: {RESTARTS}; she's where she was, and no park passes to the new agent (none "
                             f"is wanted){stops}"), False)]
    if mode == "on":  # (the old agent tried first, the new agent won't park her: another map, or none told)
        replies += [(Reply(False, f"not parked: no idle hunter to drive her with; she's where she was, and {WONT_PARK} "
                                  f"(it will watch map 10002099, not map 10002074, where she is){stops}"), False),
                    (Reply(False, f"not parked: no idle hunter to drive her with; she's where she was, and {WONT_PARK} "
                                  f"({NEXT_UNTOLD}){stops}"), False)]
    else:  # (a park passed on: not this mode's)
        replies.append((Reply(False, new_wants + stops), False))
    held = Reply(False, f"{new_wants}, {KEPT_WHEN}{stops}")  # (passed on held for a look at the pass dialog)
    replies.append((held, mode == "on"))
    for guard, (reply, says) in [(mode, replies[0]), (None, replies[0]), *((mode, r) for r in replies[1:])]:
        running = iter([True, True, False])
        monkeypatch.setattr(winsec, "agent_running", lambda running=running: next(running, False))
        monkeypatch.setattr(ctl, "request", lambda verb, args=None, *a, reply=reply, **k: asked.append(args) or reply)
        monkeypatch.setattr(main.task, "installed", lambda: True)
        monkeypatch.setattr(main.task, "start", lambda: ran.append("task") or 0)
        monkeypatch.setattr(main.elevate, "relaunch_elevated", lambda argv: ran.append(argv) or 42)  # (with flags)
        monkeypatch.setattr(main.elevate, "wait_until_up", lambda timeout: {"agent": {"pid": 77}})
        argv = ["run", "--restart"] + ([] if guard is None else ["--guard", guard])
        assert main.cmd_run(cli.build_parser().parse_args(argv), None) == 0
        out = capsys.readouterr().out.splitlines()
        said = [line for line in out if line.startswith("the new agent's guard")]
        line = main.RESTART_HELD if reply is held else main.RESTART_GUARD[mode]
        assert said == ([line] if guard and says else []), (reply.said, out)
        assert main.passes_park(reply, mode) is says, reply.said
        assert main.passes_park(Reply(True, reply.said), mode) is False  # (parked: none passes)
        if guard and says:
            assert out.index(said[0]) == out.index(next(line for line in out if line.startswith("the agent: "))) + 1
    assert asked[:2] == [{"quit": True, "restart": True, "guard": mode},
                         {"quit": True, "restart": True, "guard": "off"}]
    assert "nothing of its parks her" in main.RESTART_GUARD["off"] and "first" in main.RESTART_GUARD["alert"]
    assert "it parks her once the game is in front" in main.RESTART_GUARD["on"]
    assert main.RESTART_HELD.startswith(main.RESTART_GUARD["on"]) and main.RESTART_HELD.endswith(
        ", but this one only once a look has the Lie Detector's pass dialog not up too (the agent before ended with it "
        "not seen gone: its reply above says so)")


def test_run_restart_tells_the_agent_the_new_agents_map_and_guard_as_it_will_have_them(monkeypatch):
    """The owner's answer 2 of 2026-11-25: `run --restart`'s request tells the agent running the map the new agent will
    watch between hunts and its guard's mode, as its start will resolve them (main._next_agent), so it can tell whether
    that agent takes her park over: `--map`, else lab/settings.toml's [hunt] map as it reads now (an edit since the
    agent running started among it), else the last live hunt's, else none (left out: not told); `--guard`, else the
    file's [guard] mode, "off" with `--no-controller` (nothing of its parks her); the file not read, neither."""
    def told(*argv: str) -> dict:
        return main._next_agent(cli.build_parser().parse_args(["run", "--restart", *argv]))
    assert told() == {"guard": "on"}  # (none set, none hunted, none named: no map)
    assert told("--map", "10002099") == {"guard": "on", "map": 10002099}
    assert told("--guard", "alert") == {"guard": "alert"} and told("--no-controller") == {"guard": "off"}
    assert told("--no-controller", "--guard", "on") == {"guard": "off"}
    settings.save({"hunt": {"map": 10002074}, "guard": {"mode": "alert"}})
    assert told() == {"guard": "alert", "map": 10002074} and told("--map", "10002099")["map"] == 10002099
    settings.save({"hunt": {"map": 10002073}})  # ([hunt] map edited: as the new agent will read it)
    assert told() == {"guard": "alert", "map": 10002073}
    settings.save({"hunt": {"map": 0}})  # (0: the last live hunt's, decision 8)
    folder = paths.SETTINGS.parent / settings.TELEMETRY
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "20261125-101010-tour.jsonl").write_text(
        json.dumps({"topic": "session", "map": 10002075, "command": "tour", "mode": "live"}) + "\n", encoding="utf-8")
    assert told() == {"guard": "alert", "map": 10002075}
    assert told("--map", "0") == {"guard": "alert", "map": 10002075}  # (`--map 0`: none named)
    assert told("--map", "-5") == {"guard": "alert"}  # (none the wire takes: not told)
    paths.SETTINGS.write_text("[guard]\nmode = \"sideways\"\n", encoding="utf-8")
    assert told("--guard", "on", "--map", "10002099") == {}  # (the file not read: nothing told, fail closed)


def test_a_quits_clients_wait_out_its_lie_detector_and_restart_only_once_the_agent_has_ended(monkeypatch, capsys):
    """The owner's answers 1 of 2026-11-24 and (a), (b) of its third round: a `ctl stop --quit` waits out a Lie Detector
    come in it, so its reply can take its wait (QUIT_WAIT_S, 30 s now) and her park, the Lie Detector's longest cycle by
    the alarm's own rules (control.QUIT_LIE_S, lie_recorder.CAP_S), its wait again and her park: the agent waits that
    long for it (the Supervisor's QUIT_SAY_S, a quit's alone: a plain stop's STOP_SAY_S + REPLY_S), `ctl stop --quit` a
    margin more (control.QUIT_REPLY_S, `ctl stop` and `ctl park` STOP_REPLY_S still). `run --restart`'s quit waits for
    neither the game nor a park of its own where the new agent takes her park over, but for a park or retreat moving her
    as it came and a Lie Detector under way, which still needs its longest bound (the Supervisor's RESTART_SAY_S); where
    it won't, it's a quit (QUIT_SAY_S: the owner's answer 2 of 2026-11-25), so its client waits a quit's bound
    (control.QUIT_REPLY_S), then the agent's shutdown (RESTART_WAIT_S). On a fake clock, a restart's reply 800 s on (a
    Lie Detector waited out) and the agent gone 100 s after it: no "didn't answer", and the new agent started only once
    the one asked has ended. Past the agent's own wait, its reply says she isn't known to be parked, the alarm's words
    with it if it's up (agent.main asks its end after it all the same)."""
    from gamelab.agent import supervisor as sup_mod
    from gamelab.behavior.retreat import PARK_S
    from gamelab.control import lie_recorder
    from gamelab.control import violetta_live
    assert control.QUIT_LIE_S == lie_recorder.CAP_S == 600.0 and control.QUIT_WAIT_S == 30.0
    # (the owner's answer 2 of 2026-11-24's second round: a Lie Detector waited out till its pass dialog is seen gone,
    # PASS_DIALOG_S from its clear at most: the Violetta watcher's last look, its OK clicked within it where it can be)
    assert control.PASS_DIALOG_S == violetta_live.AFTER_S == 90.0
    lie = control.QUIT_LIE_S + sup_mod.RESUME_SETTLE_S + control.PASS_DIALOG_S
    longest = sup_mod.STOP_SAY_S + lie + control.QUIT_WAIT_S + PARK_S
    assert sup_mod.QUIT_SAY_S >= longest + sup_mod.REPLY_S and control.QUIT_REPLY_S > sup_mod.QUIT_SAY_S
    restart = PARK_S + lie  # (a park moving her, then a Lie Detector to its pass dialog's close)
    assert sup_mod.RESTART_SAY_S >= restart + sup_mod.REPLY_S and control.QUIT_REPLY_S > sup_mod.RESTART_SAY_S
    assert main.RESTART_WAIT_S >= control.QUIT_REPLY_S + sum(main.NORMAL.values())
    assert (sup_mod.RESTART_SAY_S, main.RESTART_WAIT_S) == (932.0, 1380.0) and not hasattr(control, "RESTART_REPLY_S")
    assert (sup_mod.QUIT_SAY_S, control.QUIT_REPLY_S) == (1262.0, 1270.0)  # (its waits 30 s each, not a minute)
    # (a `ctl stop` or `ctl park` waiting with the quit is told so at once all through its Lie Detector, the pass
    # dialog's wait among it, `_with_quit`: no bound of theirs to cover it; past their own wait, told so all the same)
    # `ctl stop --quit` waits QUIT_REPLY_S for its reply; `ctl stop` and `ctl park`, STOP_REPLY_S.
    waits = []
    monkeypatch.setattr(ctl, "request", lambda verb, args=None, timeout=None, **kw: waits.append((verb, args, timeout))
                        or Reply(True, "she parked"))
    for argv in (["stop", "--quit"], ["stop"], ["park"]):
        assert ctl.cmd_ctl(_ctl(*argv)) == 0
    assert waits == [("stop", {"quit": True}, control.QUIT_REPLY_S), ("stop", {}, control.STOP_REPLY_S),
                     ("park", {}, control.STOP_REPLY_S)]
    capsys.readouterr()
    # `run --restart`: the reply 800 s on (a Lie Detector waited out), the agent gone 100 s later; restarted then.
    clock, events = [0.0], []
    gone_at = 900.0
    monkeypatch.setattr(winsec, "agent_running", lambda: clock[0] < gone_at)

    def request(verb, args=None, timeout=None, sent=None, **kw):
        events.append(("asked", args, timeout))
        sent()
        clock[0] += 800.0  # (the agent's own wait: the Lie Detector)
        return Reply(False, f"not parked: the Lie Detector is over: ...; {main.STOPS_NOW} (run --restart)")
    monkeypatch.setattr(ctl, "request", request)
    assert main._restart(clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)) is None
    out = capsys.readouterr().out
    assert events == [("asked", {"quit": True, "restart": True, "guard": "on"}, control.QUIT_REPLY_S)]
    assert gone_at <= clock[0] < gone_at + 1.0
    assert "didn't answer" not in out and "hasn't ended" not in out and out.rstrip().endswith("starting it again")
    # The agent's own wait for a quit's reply (Supervisor.answer), and its words past it.
    asked = []
    real_wait = Ticket.wait
    monkeypatch.setattr(Ticket, "wait", lambda self, timeout=None: asked.append(timeout) or real_wait(self, 0.0))
    from test_supervisor import World, _agent
    sup = _agent(world := World())
    world.alarm = {"reason": "lie_detector", "forms": ["mini-game"]}
    for cmd in (Stop(quit=True), Stop(quit=True, restart=True), Stop(), Park()):
        ticket = Ticket(cmd)
        reply = sup.answer(ticket)
        assert not reply.ok and reply.said.startswith(f"no answer in {asked[-1]:g} s ("), cmd
    assert asked == [sup_mod.QUIT_SAY_S, sup_mod.RESTART_SAY_S, sup_mod.STOP_SAY_S + sup_mod.REPLY_S,
                     sup_mod.STOP_SAY_S + sup_mod.REPLY_S]
    # A restart whose new agent won't take her park over is a quit from its posting (`_first_park`): a quit's wait.
    sup.submit(Stop(quit=True, restart=True, by=sup_mod.RUN_RESTART, next_map=10002073, next_guard="off"))
    ticket = next(t for t in list(sup._queue) if t.cmd.quit)
    assert not ticket.cmd.restart and sup.answer(ticket).said.startswith(f"no answer in {sup_mod.QUIT_SAY_S:g} s (")
    assert asked[-1] == sup_mod.QUIT_SAY_S
    ticket = Ticket(Stop(quit=True))
    assert sup.answer(ticket).said == (f"no answer in {sup_mod.QUIT_SAY_S:g} s (waiting): she isn't known to be "
                                       f"parked; {sup_mod.ALARM_STAYS}")
    world.alarm = None
    assert sup.answer(Ticket(Stop(quit=True))).said.endswith("she isn't known to be parked")
    assert sup.answer(Ticket(Stop())).said.endswith(": it stands")


def test_ctl_stop_now_quit_with_the_alarm_up_says_it_stays_up():
    """The owner's answer 1 of 2026-11-24: wherever the agent still ends with the Lie Detector's alarm up, it says so
    plainly: `ctl stop --now --quit` (the hard stop, then its end at once: no park, none kept, owner question 73) adds
    to its reply that the alarm stays up and its next start halts on it till `clear-alarm`; a `ctl stop --quit`'s own
    reply says so itself (agent.supervisor's, nothing added here); with the alarm down, neither. (Its shutdown's line in
    lab/agent.log, whatever ended it: test_agent_lifecycle's test_the_shutdown_with_the_lie_detectors_alarm_up_says_in_
    its_log_that_it_stays_up.)"""
    from gamelab.agent.supervisor import ALARM_STAYS
    for up in (True, False):
        paths.ALARM.parent.mkdir(parents=True, exist_ok=True)
        if up:
            paths.ALARM.write_text(json.dumps({"reason": "lie_detector"}), encoding="utf-8")
        else:
            paths.ALARM.unlink(missing_ok=True)
        events = []
        agent = _routed(events)
        reply = agent._post(Stop(now=True), {"quit": True})
        assert reply.said.endswith(f"; {main.STOPS_NOW} (ctl stop --now --quit)" + (f"; {ALARM_STAYS}" if up else ""))
        assert main.quit_taken(reply) and [e[0] for e in events] == ["submit", "hold", "answer"], up
        agent = _routed(events)
        assert agent._post(Stop(), {"quit": True}) == Reply(True, "Stop done; the agent stops now (ctl stop --quit)")
    assert ALARM_STAYS == ("the Lie Detector's alarm stays up: the agent's next start halts on it, nothing sent and "
                           "nothing watched (no guard, no page for her potions, her death or another Lie Detector), "
                           "until `python -m gamelab clear-alarm` (once the Lie Detector has been off the screen 10 s)")


# --- ctl start and ctl check ------------------------------------------------------------------------------------

def test_ctl_start_runs_the_logon_task_and_waits_for_the_agent(monkeypatch, capsys):
    calls = []
    from gamelab.agent import task
    monkeypatch.setattr(task, "schtasks", lambda *a: calls.append(a) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: calls.append(("wait", timeout)) or {
        "agent": {"pid": 77, "character": "thief", "elevated": True}})
    assert ctl.cmd_ctl(_ctl("start")) == 0
    assert calls == [("/Run", "/TN", task.TASK), ("wait", main.AGENT_UP_WAIT_S)]
    assert "the agent: pid 77, thief, elevated" in capsys.readouterr().out
    monkeypatch.setattr(task, "schtasks", lambda *a: SimpleNamespace(returncode=1))
    assert ctl.cmd_ctl(_ctl("start")) == 1 and "didn't run (schtasks: 1)" in capsys.readouterr().out


@windows
def test_ctl_check_says_what_an_unelevated_process_opens(monkeypatch, capsys):
    """`ctl check`: the control pipe's reply and its DACL, the agent's mutex's, perceive's mutex's and pipe's, and one
    look frame copied out of perceive's ring (a viewer of it, `ensure` None: it starts no perceive); sends no key."""
    import numpy as np
    from gamelab.localization import service as svc
    made = []

    class Viewer:
        why, lost, ring = "", 0, object()

        def __init__(self, name, **kw):
            made.append((name, kw))
            self._conn = SimpleNamespace(_handle=123)  # (its connection to perceive's pipe)

        def ready(self, timeout):
            return True

        def latest(self, want, timeout=None):
            return SimpleNamespace(slot=1)

        def frame_of(self, st):
            return np.zeros((768, 1366, 3), np.uint8)

        def close(self):
            made.append("closed")
    monkeypatch.setattr(svc, "ServiceClient", Viewer)
    monkeypatch.setattr(svc, "MUTEX", winsec.AGENT_MUTEX + "-perceive")
    monkeypatch.setattr(winsec, "security_of", lambda handle: "D:P(A;;FA;;;S-1-5-21-1)S:(ML;;NW;;;ME)")
    perceive, _ = winsec.create_mutex(svc.MUTEX, winsec.for_user())
    try:
        with agent_running(), served(lambda cmd, flags: Reply(True, "the agent runs", {"agent": {"pid": 4242}}), []):
            assert ctl.cmd_ctl(_ctl("check")) == 0
    finally:
        winsec.close_handle(perceive)
    out = capsys.readouterr().out
    assert "the agent: pid 4242" in out and "the agent's control pipe: D:P(A;;FA;;;S-1-5-21-1)S:(ML;;NW;;;ME)" in out
    assert "the agent's mutex: D:P(A;;FA;;;S-1-5-21-1)S:(ML;;NW;;;ME)" in out
    assert "perceive's mutex: D:P(A;;FA;;;S-1-5-21-1)" in out and "perceive's pipe: D:P(A;;FA;;;S-1-5-21-1)" in out
    assert "perceive's look ring: one frame copied out (1366x768)" in out
    assert made[0] == ("ctl-check", {"ensure": None, "log": made[0][1]["log"]}) and made[-1] == "closed"


def test_a_hunts_policy_takes_its_focus_losses_from_the_settings():
    """`ctl hunt`'s policy (HuntAsk.policy, agent.host.policy_of) takes [hunt] focus_losses and focus_loss_window_s as
    lab/settings.toml has them (the owner's answer 2 of 2026-11-19: the game sent behind that often ends the hunt), the
    defaults 3 within 60 s."""
    from dataclasses import replace

    from gamelab import settings
    from gamelab.agent.control import HuntAsk
    features = replace(settings.DEFAULT, hunt=replace(settings.DEFAULT.hunt, focus_losses=5, focus_loss_window_s=30))
    policy = HuntAsk().policy(features)
    assert (policy.focus_losses, policy.focus_loss_window_s) == (5, 30)
    policy = HuntAsk().policy(settings.DEFAULT)
    assert (policy.focus_losses, policy.focus_loss_window_s) == (3, 60)


def test_a_hunts_policy_takes_its_checks_from_the_settings_as_it_is_asked_for():
    """`ctl hunt`'s policy (HuntAsk.policy, agent.host.policy_of) takes lab/settings.toml's [checks] as the agent reads
    them when the hunt is asked for (its loot, her stat window's read, her chat box's collapse, the key check, the
    out-of-darts and out-of-MP stops: each off for that hunt, agent.build), whatever its flags say; the defaults all
    on, as before. A change after it is the next hunt's (the controller's settings read at each ask)."""
    from dataclasses import replace

    from gamelab import settings
    from gamelab.agent.control import HuntAsk
    off = replace(settings.DEFAULT.checks, loot=False, key_check=False, out_of_darts=False)
    features = replace(settings.DEFAULT, checks=off)
    assert HuntAsk().policy(features).checks == off
    assert HuntAsk(30.0, 10002073, True, "skill", 0.4, 0.6, 7, 2, 0.1, ("slime",), True).policy(features).checks == off
    assert HuntAsk().policy(settings.DEFAULT).checks == settings.Checks() == HuntPolicy(0).checks
    assert all(getattr(HuntPolicy(0).checks, name) for name in ("loot", "stat_window", "chat_box", "key_check",
                                                                  "out_of_darts"))
    read = [features]
    posted = []
    sup = SimpleNamespace(post=lambda cmd, timeout=None: posted.append(cmd) or Reply(True, "hunting"))
    controller = host.SupervisorController(sup, lambda: read[0], log=lambda line: None)
    controller.post(HuntAsk())
    read[0] = settings.DEFAULT
    controller.post(HuntAsk())
    assert [cmd.policy.checks for cmd in posted] == [off, settings.Checks()]
