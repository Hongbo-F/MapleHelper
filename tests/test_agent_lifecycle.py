"""The agent's process (gamelab.agent.main, the plan's S1, [AGT] 4, 6, 7, 10, 11): `python -m gamelab run` relaunched
elevated through one UAC prompt with the character it resolved, or through the logon task; the task's XML and its
schtasks calls; one agent at a time; the stack before it refused, an agent that died followed by its keys let go of and
its orphan player adopted; its shutdown's order (and with the alarm up, a player that won't stop, Windows' session
ending); lab/settings.toml gone bad while it runs, paged on the PC; the keys it lets go of; its controller (agent.host)
and its desktop's window (agent.desktop). With fakes: no process is started, no UAC prompt, no task registered, no key
read or sent, no page made."""

import ctypes
import dataclasses
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from maplehelper import win32
from maplehelper.keys import Key

from gamelab import __main__ as cli
from gamelab import character, paths, settings, window, winsec
from gamelab.agent import children, desktop, elevate, host, jobs, keys, main, marker, oldstack, task
from gamelab.agent.desktop import _user32 as REAL_USER32  # (before conftest's refusal takes its place)
from gamelab.agent.elevate import relaunch_elevated as REAL_RELAUNCH  # (before conftest's refusal takes its place)
from gamelab.agent.supervisor import Hunt, HardStop, Status
from gamelab.control import alarm, client, window_size
from gamelab.control.alarm import page as REAL_PAGE  # (before conftest's refusal takes its place)
from gamelab.localization import service
from test_agent_keeper import Clock, Spawns, _hand_stop
from test_alarm import powershell_read, toasts

UP = {"agent": {"pid": 77, "character": "magician", "elevated": True, "started": 1.0, "no_controller": False,
                "stopping": None},
      "controller": {"state": "waiting", "halt": None, "why": "starting", "map": 10002073},
      "children": {"perceive": {"pid": 78, "state": "up", "up_s": 2.0, "why": None}}}  # (its `ctl status`)
MAKE_KEEPER = main.Agent._make_keeper  # (the agent's own, before a test's stand-in takes its place: `_keeping`)


def _args(*argv: str):
    return cli.build_parser().parse_args(list(argv))


def _shell(monkeypatch, rc: int) -> list:
    """ShellExecuteW faked (relaunch_elevated the real one again): its calls kept, `rc` returned."""
    calls = []
    monkeypatch.setattr(elevate, "relaunch_elevated", REAL_RELAUNCH)
    monkeypatch.setattr(elevate, "_shell32", lambda: SimpleNamespace(ShellExecuteW=lambda *a: calls.append(a) or rc))
    return calls


# --- starting: `python -m gamelab run` ---------------------------------------------------------------------------

def test_run_unelevated_relaunches_pythonw_runas_with_the_resolved_character(monkeypatch, capsys):
    shell = _shell(monkeypatch, 42)
    monkeypatch.setattr(task, "installed", lambda: False)
    monkeypatch.setattr(character, "active_id", lambda: "magician")
    waited = []
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: waited.append(timeout) or UP)
    assert main.cmd_run(_args("run", "--map", "10002073", "--guard", "off", "--hunt", "30"), None) == 0
    [(hwnd, verb, file, params, folder, show)] = shell
    assert (hwnd, verb, file, folder, show) == (None, "runas", str(Path(sys.executable).with_name("pythonw.exe")),
                                                str(paths.REPO), 7)  # (SW_SHOWMINNOACTIVE: no window over the game)
    assert params == ("-X utf8 -m gamelab --character magician run --foreground --map 10002073 --hunt 30 "
                      "--guard off")
    out = capsys.readouterr().out
    assert waited == [main.AGENT_UP_WAIT_S] and "the agent: pid 77, magician, elevated" in out
    assert "it's waiting: starting (map 10002073)" in out and "its children: perceive (pid 78, up 2 s)" in out
    # The switches the prompt doesn't carry are said (the tests' own two here); the character is passed instead.
    assert "not carried across the UAC prompt" in out and "GAMELAB_NO_PUSH" in out
    assert elevate.uncarried_env({"GAMELAB_CHARACTER": "thief", "GAMELAB_SCREEN": "0", "PATH": "x",
                                  "GAMELAB_TARGET": ""}) == ["GAMELAB_SCREEN"]


def test_run_uses_the_task_when_installed_and_no_flags_given(monkeypatch, capsys):
    calls = []
    monkeypatch.delenv(character.ENV, raising=False)
    monkeypatch.setattr(task, "schtasks", lambda *a: calls.append(a) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: UP)
    assert main.cmd_run(_args("run"), None) == 0
    assert calls == [("/Query", "/TN", task.TASK), ("/Run", "/TN", task.TASK)]
    out = capsys.readouterr().out
    assert "through the logon task" in out
    # The switches set here that its agent won't have are said on this path too (the tests' own two here).
    assert "not carried to the agent the logon task starts" in out and "GAMELAB_NO_PUSH" in out
    # A flag the task's fixed arguments don't carry, or a character named (--character, or GAMELAB_CHARACTER set
    # here): the UAC relaunch instead, the character named passed on.
    shell = _shell(monkeypatch, 42)
    calls.clear()
    assert main.cmd_run(_args("run", "--no-controller"), None) == 0
    assert main.cmd_run(_args("--character", "thief", "run"), None) == 0
    monkeypatch.setenv(character.ENV, "magician")
    assert main.cmd_run(_args("run"), None) == 0
    assert calls == [] and [a[3].split(" run ")[1] for a in shell] == ["--foreground --no-controller", "--foreground",
                                                                       "--foreground"]
    assert shell[2][3].startswith("-X utf8 -m gamelab --character magician run")


def test_a_declined_uac_prompt_says_so_and_exits_1(monkeypatch, capsys):
    _shell(monkeypatch, 5)
    monkeypatch.setattr(task, "installed", lambda: False)
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: pytest.fail("nothing to wait for"))
    assert main.cmd_run(_args("run"), None) == 1
    assert "couldn't start the agent as administrator: error 5 (the UAC prompt was declined)" in \
        capsys.readouterr().out


def test_run_with_an_agent_up_prints_its_status(monkeypatch, capsys):
    held, existed = winsec.create_mutex(winsec.AGENT_MUTEX)  # (this test's own name: conftest)
    assert not existed
    try:
        marker.update(pid=os.getpid(), created=client.started(os.getpid()), elevated=True, character="thief",
                      clean=False, state="idle", children={"player": {"pid": 11, "created": 3}})
        assert main.cmd_run(_args("run"), None) == 0
        out = capsys.readouterr().out
        assert "an agent runs already:" in out and f"the agent: pid {os.getpid()}, thief, elevated, idle" in out
        assert "its children: player (pid 11)" in out
        assert elevate.status_now()["pid"] == os.getpid()
        marker.update(clean=True)  # (one that ended cleanly isn't up)
        assert elevate.status_now() is None
    finally:
        winsec.close_handle(held)
    assert not winsec.agent_running() and elevate.status_now() is None


def test_run_refuses_gamelab_perceive_saved(monkeypatch, capsys):
    monkeypatch.setenv(service.WHICH, "saved")
    assert main.cmd_run(_args("run"), None) == 1
    assert "the agent is live only" in capsys.readouterr().out
    monkeypatch.delenv(service.WHICH)
    monkeypatch.setattr(winsec, "is_elevated", lambda: False)  # (--foreground here: this process must be elevated)
    assert main.cmd_run(_args("run", "--foreground"), None) == 1
    assert "must be elevated" in capsys.readouterr().out


def test_wait_until_up_looks_every_half_second_until_its_timeout():
    clock, said = Clock(0.0), iter([None, None, None, UP])
    assert elevate.wait_until_up(30.0, status=lambda: next(said), clock=clock, sleep=clock.sleep) == UP
    assert clock.t == 1.5
    clock = Clock(0.0)
    assert elevate.wait_until_up(3.0, status=lambda: None, clock=clock, sleep=clock.sleep) is None and clock.t == 3.0


def test_run_is_a_command_in_the_game_as_the_one_chosen_that_starts_with_the_alarm_up():
    """`run` plays the character chosen (its children named her: GAMELAB_CHARACTER) and hunts as any (the magician's
    Magic Claw set up in its process); it isn't one of the commands refused with the Lie Detector's alarm up (it starts
    halted on it); and `run`'s module is loaded by the command alone (the elevated player's import test holds)."""
    assert {"run"} <= cli.IN_GAME & cli.FOLLOW_CHOICE & cli.HUNTS_AS_ANY and "run" not in cli.GAME_COMMANDS
    assert cli._unnamed(_args("run")) is None and cli._refused_as(_args("run")) is None
    assert _args("run").func is cli.cmd_run


# --- the logon task -----------------------------------------------------------------------------------------------

def test_the_task_xml_runs_elevated_at_logon_without_time_limit_at_normal_priority():
    text = task.task_xml("DESKTOP-1\\Admin", "D:\\conda-envs\\maplehelper314\\pythonw.exe", task.ARGUMENTS,
                         "D:\\MapleHelper")
    root = ET.fromstring(text.encode("utf-16"))
    ns = {"t": task.NS}

    def one(path: str) -> str:
        return root.find(path, ns).text
    assert one("t:Triggers/t:LogonTrigger/t:UserId") == "DESKTOP-1\\Admin"
    assert one("t:Triggers/t:LogonTrigger/t:Delay") == "PT30S"  # (owner question 70)
    assert one("t:Principals/t:Principal/t:UserId") == "DESKTOP-1\\Admin"
    assert one("t:Principals/t:Principal/t:LogonType") == "InteractiveToken"
    assert one("t:Principals/t:Principal/t:RunLevel") == "HighestAvailable"
    assert one("t:Settings/t:ExecutionTimeLimit") == "PT0S" and one("t:Settings/t:Priority") == "5"
    assert one("t:Settings/t:MultipleInstancesPolicy") == "IgnoreNew"
    assert one("t:Settings/t:DisallowStartIfOnBatteries") == one("t:Settings/t:StopIfGoingOnBatteries") == "false"
    assert root.find("t:Settings/t:RestartOnFailure", ns) is None  # (decision 6 is S3's)
    assert one("t:Actions/t:Exec/t:Command") == "D:\\conda-envs\\maplehelper314\\pythonw.exe"
    assert one("t:Actions/t:Exec/t:Arguments") == "-X utf8 -m gamelab run --foreground"
    assert one("t:Actions/t:Exec/t:WorkingDirectory") == "D:\\MapleHelper"
    assert "&lt;" in task.task_xml("a<b", "c", "d", "e")  # (its values escaped)


def test_install_task_calls_schtasks_create_xml_force(monkeypatch, tmp_path, capsys):
    seen = []

    def schtasks(*a):
        if a[0] == "/Create":
            xml = Path(a[4])
            seen.append((a, xml.read_bytes()[:2], ET.fromstring(xml.read_bytes()).tag))
        else:
            seen.append((a,))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(task, "schtasks", schtasks)
    assert task.install(tmp_path, command="X:\\pythonw.exe") == 0
    [(called, bom, tag)] = seen
    assert called == ("/Create", "/TN", "\\gamelab\\agent", "/XML", str(tmp_path / "agent-task.xml"), "/F")
    assert bom == b"\xff\xfe" and tag == f"{{{task.NS}}}Task"  # (UTF-16 with its BOM)
    assert not (tmp_path / "agent-task.xml").exists()  # (deleted once registered)
    seen.clear()
    assert task.remove() == 0 and task.start() == 0 and task.installed() is True
    assert [s[0] for s in seen] == [("/Delete", "/TN", task.TASK, "/F"), ("/Run", "/TN", task.TASK),
                                    ("/Query", "/TN", task.TASK)]
    # `run --install-task` from an unelevated shell: itself relaunched elevated for that alone, then waited for.
    shell = _shell(monkeypatch, 42)
    monkeypatch.setattr(winsec, "is_elevated", lambda: False)
    assert main.cmd_run(_args("run", "--install-task"), None) == 0
    assert [a[3] for a in shell] == ["-X utf8 -m gamelab run --install-task"]
    assert "registered" in capsys.readouterr().out


# --- one agent; the stack before it; an agent that died ---------------------------------------------------------

class Parts:
    """gamelab.__main__._MainParts' stand-in: her config's game window title."""
    fixer = None

    def setup(self):
        return SimpleNamespace(game_window_title="MapleStory"), None, None


def test_a_second_agent_exits_0_on_the_mutex(monkeypatch):
    held, _ = winsec.create_mutex(winsec.AGENT_MUTEX)
    try:
        agent = main.Agent(_args("run", "--foreground"), Parts())
        assert agent.startup() == 0
        assert "an agent runs already: this one ends" in paths.AGENT_LOG.read_text(encoding="utf-8")
        assert agent.keeper is None and agent.controller is None and agent._mutex is None
    finally:
        winsec.close_handle(held)


def test_foreign_stack_refuses_a_hand_started_player_a_service_a_hunt_and_the_babysitter(monkeypatch, tmp_path):
    """A key player started by hand, a perception service, and by their command lines a dev command that drives the
    game (a hunt among them: no lab file says one runs since S1) and the old stack; not the agent's own commands, `tour
    --loop`, a viewer, its key player's process; nor the orphan player of an agent that died, adopted, but for a dev
    command hunting on it (the review of C31), seen by the agent's own checks with its perception service not up."""
    (tmp_path / "player.json").write_text('{"pid": 31}', encoding="utf-8")  # (paths.PLAYER_INFO: conftest's)
    monkeypatch.setattr(service, "info_path", lambda saved_frames=None: tmp_path / "perceive.json")
    lines = [(11, "powershell.exe -NoProfile -File C:\\live\\babysit3.ps1"),
             (12, "python.exe -m gamelab --character magician pet --every 1 --map 10002073"),
             (13, "python.exe C:/loops/grind_loop_thief.py"),
             (14, "python.exe -u -m gamelab recorder"),
             (21, "python.exe -m gamelab --character magician tour --map 10002073"),
             (22, "python.exe -X utf8 -m gamelab hunt clear --ground 17,18"),
             (15, "python.exe -m pytest -q"), (16, "pythonw.exe -X utf8 -m gamelab run --foreground"),
             (17, "python.exe -m gamelab petrol"), (18, "python.exe -m gamelab hunt look --every 1"),
             (19, "python.exe -m gamelab tour --loop"), (20, "python.exe -u -X utf8 -m gamelab player")]
    found = oldstack.foreign_stack(None, player_running=lambda: True, service_running=lambda: True,
                                   lines=lambda: lines)
    assert [(f.pid, f.what) for f in found] == [
        (31, "a key player started by hand"), (None, "a perception service (lab/perceive.json)"),
        (11, "the babysitter (babysit3.ps1)"),
        (12, "a pet feeder (-m gamelab --character magician pet)"), (13, "a grind loop (grind_loop_thief.py)"),
        (14, "an old recorder (-m gamelab recorder)"), (21, "a command that drives the game (-m gamelab tour)"),
        (22, "a command that drives the game (-m gamelab hunt clear)")]
    assert found[0].how == "`python -m gamelab stop-player`"
    assert found[6].how == "end it (Ctrl+C in its console, or end its python in Task Manager)"
    assert oldstack.foreign_stack(None, player_running=lambda: False, service_running=lambda: False,
                                  lines=lambda: lines[6:]) == []
    # The key player an agent that died left running is its orphan: adopted, not refused ...
    monkeypatch.setattr(client, "_alive", lambda pid: pid == 31)
    monkeypatch.setattr(client, "started", lambda pid: 9)
    previous = {"pid": 4242, "created": 1, "clean": False, "children": {"player": {"pid": 31, "created": 9}}}
    assert oldstack.orphan_player(previous) == {"pid": 31, "created": 9}
    assert oldstack.foreign_stack(previous, player_running=lambda: True, service_running=lambda: False,
                                  lines=lambda: lines[6:]) == []
    # ... but a dev command hunting on it is refused, its own perception service not up (not started yet, or between
    # two of its starts): the agent's own checks as it starts, the process list's command lines alone faked.
    monkeypatch.setattr("gamelab.control.player.running", lambda name=None: True)
    monkeypatch.setattr(service, "running", lambda name=service.MUTEX: False)
    monkeypatch.setattr(oldstack, "command_lines", lambda images=oldstack.IMAGES: [lines[4], *lines[6:]])
    assert [(f.pid, f.what) for f in oldstack.foreign_stack(previous)] == [
        (21, "a command that drives the game (-m gamelab tour)")]
    assert oldstack.orphan_player({**previous, "clean": True}) is None  # (it ended cleanly: a player of another's)


# A process's command line with a word whose whitespace isn't a space or a tab: a multi-line `python -c` script (as Git
# Bash runs one), a PowerShell script of several lines, a no-break space
OTHER_WHITESPACE = [(41, 'python.exe -c "import time\ntime.sleep(15)"'),
                    (42, 'powershell.exe -NoProfile -Command "$a = 1\r\n$b = 2"'), (43, 'pythonw.exe "a\xa0b"')]
REAL_FOREIGN_STACK = oldstack.foreign_stack  # (before a test's stand-in takes its place: `_startable`)


def test_foreign_stack_reads_every_command_line_and_passes_over_one_it_fails_on(monkeypatch):
    """The review of S1T-agent: a command line with a word whose whitespace isn't a space or a tab had `driving` recurse
    for ever (RecursionError) out of the stack check, failing it whole for as long as such a process ran. Such lines are
    read as any other (none drives the game; one that runs a dev command after such a word does), the other lines'
    findings kept, nothing said; and a line `driving` fails on whatever the reason is said with its pid and passed
    over, never the whole check's failure."""
    lines = [*OTHER_WHITESPACE, (21, "python.exe -m gamelab --character magician tour --map 10002073"),
             (44, 'python.exe -X "a\nb" -m gamelab hunt kill'), (12, "python.exe -m gamelab pet --every 1")]
    said = []

    def stack() -> list:
        return [(f.pid, f.what) for f in oldstack.foreign_stack(None, player_running=lambda: False,
                                                                service_running=lambda: False, lines=lambda: lines,
                                                                log=said.append)]
    found = [(21, "a command that drives the game (-m gamelab tour)"),
             (44, "a command that drives the game (-m gamelab hunt kill)"), (12, "a pet feeder (-m gamelab pet)")]
    assert stack() == found and said == []
    real = oldstack.driving

    def driving(line):  # (one line `driving` fails on, whatever the reason)
        if line == lines[1][1]:
            raise RecursionError("maximum recursion depth exceeded")
        return real(line)
    monkeypatch.setattr(oldstack, "driving", driving)
    assert stack() == found
    assert said == ["agent: the command line of pid 42 not read (RecursionError: maximum recursion depth exceeded): "
                    "passed over"]


@pytest.mark.parametrize("fails", [False, True])
def test_a_command_line_never_keeps_the_agent_from_its_start_nor_a_dead_agents_keys_down(monkeypatch, fails):
    """The review of S1T-agent: the agent's start after an agent that died lets go of the keys its player may have left
    down (owner question 75: `_keys_after_a_death`) after its check of the stack before it (the real
    oldstack.foreign_stack, its process list faked). A process with a newline in its command line (a multi-line `python
    -c` script) had that check raise: the start failed ("its start failed: RecursionError", paged), no agent ran, and
    the keys stayed down. Such a line is read as any other; one the check fails on all the same (`fails`) is said in
    lab/agent.log with its pid and passed over: the agent starts and lets go of the keys."""
    events, released, pages = [], [], []
    _startable(monkeypatch, events)
    monkeypatch.setattr(oldstack, "foreign_stack", REAL_FOREIGN_STACK)
    monkeypatch.setattr("gamelab.control.player.running", lambda name=None: False)
    monkeypatch.setattr(service, "running", lambda name=service.MUTEX: False)
    monkeypatch.setattr(oldstack, "command_lines", lambda images=oldstack.IMAGES: OTHER_WHITESPACE)
    monkeypatch.setattr(keys, "release_held", lambda log: released.append(True) or keys.Released())
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before gone, its player too)
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append((title, text)))
    real = oldstack.driving

    def driving(line):  # (`fails`: the no-break space's line failed on)
        if fails and "\xa0" in line:
            raise ValueError("x")
        return real(line)
    monkeypatch.setattr(oldstack, "driving", driving)
    marker.update(pid=4242, created=1, clean=False, state="hunting", children={})
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
        assert released == [True] and pages == []
    finally:
        agent.shutdown("the test's end")
    assert not winsec.agent_running()
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    said = [line for line in log.splitlines() if "the command line of pid" in line]
    assert [line.endswith("agent: the command line of pid 43 not read (ValueError: x): passed over")
            for line in said] == ([True] if fails else [])
    assert "its start failed" not in log


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' process list")
def test_command_lines_reads_this_process_s_own():
    mine = dict(oldstack.command_lines((Path(sys.executable).name,)))
    assert os.getpid() in mine and mine[os.getpid()]


class Controller:
    """agent.host's Controller faked: what it's asked kept; `run` ends at its shutdown."""

    def __init__(self, events: list, previous=None):
        self.events, self.previous, self.ended = events, previous, threading.Event()

    def run(self, stop):
        self.ended.wait(10.0)

    def shutdown(self, why):
        self.events.append("controller.shutdown")
        self.ended.set()

    def hard_stop(self, by):
        self.events.append(("hard stop", by))

    def map_id(self):
        return 10002073

    def perception_heard_at(self):
        return None

    def snapshot(self):
        return {"state": "idle"}

    def notice(self, event):
        self.events.append(("notice", event.kind))

    def page(self, title, text, critical):
        self.events.append(("page", title))


class Desktop:
    """agent.desktop.SessionWatch faked: `run` until `close`."""

    def __init__(self, notice, end, log, events=None):
        self.closed, self.events = threading.Event(), events

    def run(self):
        self.closed.wait(10.0)

    def close(self):
        if self.events is not None:
            self.events.append("desktop stop")
        self.closed.set()


def _startable(monkeypatch, events: list) -> dict:
    """An Agent's start made safe: its priority left alone, nothing of the stack before it found, its controller,
    Keeper and desktop stand-ins (what's made kept)."""
    made = {}
    monkeypatch.setattr(main, "normal_priority", lambda log: events.append("priority"))
    monkeypatch.setattr(oldstack, "foreign_stack", lambda previous, log=print: [])
    monkeypatch.setattr(desktop, "SessionWatch", lambda notice, end, log, **kw: made.setdefault("desktop", Desktop(
        notice, end, log)))

    def controller(self, previous):
        made["controller"] = Controller(events, previous)
        return made["controller"]

    def keeper(self):
        made["keeper"] = SimpleNamespace(
            start=lambda name: events.append(("start", name)), pids=lambda: {"perceive": {"pid": 5, "created": 6}},
            tick=lambda now: False, stop_player=lambda wait: events.append("stop player"),
            stop_viewer=lambda: None, stop_perceive=lambda wait: None, close=lambda: events.append("jobs closed"),
            snapshot=lambda: {}, pid=lambda name: None)
        return made["keeper"]
    monkeypatch.setattr(main.Agent, "_make_controller", controller)
    monkeypatch.setattr(main.Agent, "_make_keeper", keeper)
    return made


def test_an_unclean_marker_releases_keys_and_adopts_an_orphan_player(monkeypatch):
    events = []
    made = _startable(monkeypatch, events)
    released, adopted = [], []
    monkeypatch.setattr(keys, "release_held", lambda log: released.append(True) or keys.Released())
    real_adopt = oldstack.adopt_orphan_player
    monkeypatch.setattr(oldstack, "adopt_orphan_player", lambda previous, log, **kw: adopted.append(previous) or
                        real_adopt(previous, log=log, release=lambda log: released.append("adopted") or
                                   keys.Released(), **kw))
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before is gone, its player too)
    before = {"pid": 4242, "created": 1, "clean": False, "state": "hunting", "children": {}}
    marker.update(**before)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
        assert adopted == [before] and released == [True]  # (no orphan: its keys let go of here)
        assert made["controller"].previous == before  # (the Supervisor reads the marker as it was: its urgent park)
        record = marker.read()
        assert (record["pid"], record["clean"], record["character"], record["children"]) == (
            os.getpid(), False, character.active_id(), {"perceive": {"pid": 5, "created": 6}})
        # Nothing of the agent before's Supervisor kept in its record: `run`'s status never says this one hunts (nor
        # does it the whole run of a `run --no-controller` agent, whose fields nothing writes), nor does the start
        # after an end of this one's without its shutdown want her parked for the hunt before.
        assert [record[k] for k in ("state", "halt", "activity", "command", "map", "t")] == [None] * 6
        assert record["started"] == agent.started and "hunting" not in main.status_lines(record)[0]
        assert marker.left_behind({**record, "pid": 4243}) is None
        assert [e for e in events if isinstance(e, tuple) and e[0] == "start"] == [
            ("start", "perceive"), ("start", "player"), ("start", "viewer")]
        assert "the agent before (pid 4242) ended without its shutdown" in paths.AGENT_LOG.read_text(encoding="utf-8")
    finally:
        agent.shutdown("the test's end")
    assert marker.read()["clean"] is True and not winsec.agent_running()
    # Its player still running: stopped (STOP, its plans cut), and its keys let go of by the adoption, as its end
    # wasn't clean (its log a traceback's after its "player started", no "player stopped").
    released.clear()
    monkeypatch.setattr(client, "_alive", lambda pid: False)
    monkeypatch.setattr(client, "started", lambda pid: 9)
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 Traceback (most recent call last):\n",
                                encoding="utf-8")
    marker.update(pid=4242, created=1, clean=False, children={"player": {"pid": 77, "created": 9}})
    alive = {77}
    monkeypatch.setattr(client, "_alive", lambda pid: pid in alive)
    monkeypatch.setattr(client, "cut_running", lambda: alive.discard(77))  # (it stops at its next look)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
        assert released == ["adopted"] and paths.STOP.exists()
    finally:
        agent.shutdown("the test's end")


@pytest.mark.parametrize("end, alarm, released", [
    ("crashed", False, True), ("killed", False, True), ("stopped", False, False), ("crashed", True, True),
    ("killed", True, True), ("stopped", True, False), ("refused", True, False), ("refused", False, False),
    ("served after a refusal", False, True), ("served after a refusal", True, True)])
def test_an_unclean_start_lets_go_of_the_keys_only_after_its_player_ended_uncleanly(monkeypatch, end, alarm, released):
    """An agent that died, no player of its left running: its start lets go of the keys when its player's log says it
    ended uncleanly (a traceback last: crashed; no line since it served: killed with the agent, its retreat's key held
    as the Lie Detector came, say), the Lie Detector's alarm up or not (owner question 75: an unclean agent start;
    [AGT] 7.2: a key or button someone holds then is let go of too); not when it ends "player stopped" (as its leash
    stops it once the agent's gone: its `finally` let go of what it held, and what's down is the person's), nor when
    only refusals to start came after that clean stop (the agent before started during a Lie Detector, its player
    refusing with the alarm up, or beside another player: a player that never served took no plan, the Keeper's own
    rule, so what's down is whoever answers the test's), unless a player served after them: said."""
    events = []
    _startable(monkeypatch, events)
    let_go = []
    monkeypatch.setattr(keys, "release_held", lambda log: let_go.append(True) or keys.Released())
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before is gone, its player too)
    monkeypatch.setattr(client, "alarm_up", lambda: alarm)
    stopped = ["player started; ...", "ran hunt_1: ok", "the agent has gone: stopping", "player stopped"]
    refusals = ["refusing to start: a Lie Detector alarm hasn't been cleared (python -m gamelab clear-alarm)",
                "refusing to start: another player is running (pid 77); `python -m gamelab stop-player` stops it"]
    lines = {"crashed": ["player started; ...", "ran hunt_1: ok", "Traceback (most recent call last):"],
             "killed": ["player started; ...", "ran hunt_1: ok"], "stopped": stopped, "refused": stopped + refusals,
             "served after a refusal": stopped + refusals + ["player started; ...", "ran hunt_2: ok"]}
    paths.PLAYER_LOG.write_text("".join(f"12:00:00 {line}\n" for line in lines[end]), encoding="utf-8")
    marker.update(pid=4242, created=1, clean=False, state="idle", children={"player": {"pid": 77, "created": 9}})
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
    finally:
        agent.shutdown("the test's end")
    assert bool(let_go) is released
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert ("the keys not let go of: its player stopped cleanly" in log) is not released


@pytest.mark.parametrize("wrong", ["a file that doesn't validate", "a [hunt] character naming no one"])
def test_a_start_refused_for_its_settings_or_who_plays_lets_go_of_a_dead_players_keys_first(monkeypatch, wrong):
    """The audit of S1: after an agent killed with its key player (its log with no "player stopped": a key maybe left
    down), the next start, `run --foreground` (what the logon task, `ctl start` and the UAC relaunch run), refused for
    a lab/settings.toml that doesn't validate before it let go of the keys, and with a [hunt] character naming no one
    (it validates as any text) `run` raised in gamelab.__main__.main before the agent's start at all, nothing logged
    or paged. Driven through gamelab.__main__.main: its start lets go of them first (owner question 75), then refuses,
    said in lab/agent.log after them, paged, its mutex let go of, the dead agent's marker kept for the next start."""
    events, released, pages = [], [], []
    _startable(monkeypatch, events)
    monkeypatch.setattr(keys, "release_held", lambda log: released.append(True) or keys.Released())
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before gone, its player too)
    monkeypatch.setattr(winsec, "is_elevated", lambda: True)
    monkeypatch.setattr("maplehelper.win32.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr("gamelab.control.notify.phone", lambda title, text, critical=False, log=None: pages.append(
        (title, text)))
    monkeypatch.setattr(cli, "_MainParts", Parts)
    monkeypatch.setattr(main.Agent, "_console_handler", lambda self: pytest.fail("the agent ran"))
    text = settings.template()
    if wrong == "a file that doesn't validate":
        text = text.replace("care = true", "care = False", 1)  # (a hand edit's Python capital: not TOML)
        said = "it doesn't start (mend lab/settings.toml first)"
    else:
        monkeypatch.delenv(character.FIXED_STATS)  # (a live process: [hunt] character read; restored after the test)
        monkeypatch.delenv(character.ENV, raising=False)
        monkeypatch.setattr(character, "_ACTIVE", [])  # (a fresh process: who plays not loaded yet)
        text = text.replace('character = ""', 'character = "magican"', 1)
        said = "agent: magican can't play (no character 'magican': known"
    paths.SETTINGS.write_text(text, encoding="utf-8")
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 ran tour_17: walking right\n", encoding="utf-8")
    marker.update(pid=4242, created=1, clean=False, state="hunting", children={"player": {"pid": 77, "created": 9}})
    assert cli.main(["run", "--foreground"]) == 1
    log = paths.AGENT_LOG.read_text(encoding="utf-8").splitlines()
    died = next(i for i, line in enumerate(log) if "the agent before (pid 4242) ended without its shutdown" in line)
    refused = next(i for i, line in enumerate(log) if said in line)
    assert released == [True] and died < refused and not [e for e in events if e != "priority"]
    assert [title for title, _ in pages] == ["MapleStory: the agent didn't start"]
    assert ("mend lab/settings.toml first" if wrong == "a file that doesn't validate" else
            "mend lab/settings.toml's [hunt] character, or config.toml's [characters], first") in pages[0][1]
    assert not winsec.agent_running() and (marker.read()["pid"], marker.read()["clean"]) == (4242, False)


def test_each_start_after_a_death_lets_go_of_its_keys_once_until_one_starts(monkeypatch):
    """The review of S1W-audit: a start refused after an agent that died (a lab/settings.toml that doesn't validate,
    who plays unable to play) keeps the dead agent's marker for the next, and each start let go of every key and
    button Windows said was down again, until one started: whatever the person held then (Shift as they typed, an
    arrow in the game). The keys of a death are let go of once: the start that does it marks whose they were (the
    marker's `keys_let_go`, the dead agent's pid and created), a refused start keeps that, and the next lets go of none
    again for it, said; one that starts writes its own record, none of that kept. Its orphan player's adoption is tried
    again all the same (one still running stopped, its keys let go of after an unclean end): the first start here
    stops it and lets go of its keys, the next finds none and lets go of nothing."""
    events, released, pages = [], [], []
    _startable(monkeypatch, events)
    monkeypatch.setattr(keys, "release_held", lambda log: released.append("start") or keys.Released())
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append(title))
    good = settings.template()
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 ran tour_17: walking right\n", encoding="utf-8")
    death = {"pid": 4242, "created": 1}
    real_adopt = oldstack.adopt_orphan_player
    monkeypatch.setattr(oldstack, "adopt_orphan_player", lambda previous, log, **kw: real_adopt(
        previous, log=log, release=lambda log: released.append("adoption") or keys.Released(), **kw))
    monkeypatch.setattr(client, "started", lambda pid: 9)
    monkeypatch.setattr(client, "cut_running", lambda: None)
    for orphan in (False, True):
        released.clear()
        paths.SETTINGS.write_text(good.replace("care = true", "care = False", 1), encoding="utf-8")  # (not TOML)
        paths.STOP.unlink(missing_ok=True)
        # (the agent before gone; its player, with `orphan`, running until its STOP: an adoption stops it)
        monkeypatch.setattr(client, "_alive", lambda pid, orphan=orphan: orphan and pid == 77
                            and not paths.STOP.exists())
        marker.update(**death, clean=False, state="hunting", keys_let_go=None,
                      children={"player": {"pid": 77, "created": 9}})
        codes = []
        for _ in range(2):
            codes.append(main.Agent(_args("run", "--foreground"), Parts()).startup())
            record = marker.read()
            assert (record["pid"], record["clean"], record["keys_let_go"]) == (4242, False, death)
        paths.SETTINGS.write_text(good, encoding="utf-8")
        agent = main.Agent(_args("run", "--foreground"), Parts())
        try:
            codes.append(agent.startup())
        finally:
            agent.shutdown("the test's end")
        assert codes == [1, 1, None] and not winsec.agent_running()
        assert released == (["adoption"] if orphan else ["start"]), orphan
        log = paths.AGENT_LOG.read_text(encoding="utf-8")  # (both rounds': the second start and the third each)
        assert log.count("agent: the keys of the agent before (pid 4242) let go of by a start since (it refused): not "
                         "again") == (4 if orphan else 2)
        assert marker.read()["keys_let_go"] is None and marker.read()["pid"] == os.getpid()
        assert pages.count("MapleStory: the agent didn't start") == (4 if orphan else 2)


@pytest.mark.parametrize("why", ["a key-up refused", "off the input desktop"])
def test_a_dead_agents_keys_not_all_let_go_of_are_tried_again_by_the_next_start(monkeypatch, why):
    """The review of 2a30a90b: a start after an agent that died marked that death handled (`keys_let_go`) whatever the
    real agent.keys.release_held managed, so the next start, after this one refused (a lab/settings.toml that doesn't
    validate), sent no key-up and the dead player's key stayed down: a key-up Windows refused (SendInput, the desktop
    switched), or which were down not told (off the input desktop, the PC locked or a UAC prompt up, where
    GetAsyncKeyState says none is). Not all let go of, the death isn't marked, said, and the next start lets go of
    them again; once one has, it's marked, and the start after that lets go of none again for it."""
    from maplehelper import win32

    from gamelab import window
    from gamelab.control import player
    events, sent, pages = [], [], []
    _startable(monkeypatch, events)
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append(title))
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before gone, no orphan player)
    held = next(iter(player.allowed_keys().values()))  # (one key of the dead player's down)
    bad = {"now": True}  # (Windows refusing the key-up, or the input desktop not the user's: till the second start)
    locked = why == "off the input desktop"
    monkeypatch.setattr(keys, "async_down", lambda vk: vk == held.vk and not (locked and bad["now"]))

    def send_key(key, press):
        if not locked and bad["now"]:
            raise OSError("SendInput refused (the desktop switched)")
        sent.append((key.name, press))
    monkeypatch.setattr(win32, "send_key", send_key)
    monkeypatch.setattr(win32, "send_mouse_button", lambda name, press: sent.append((name, press)))
    monkeypatch.setattr(window, "desktop_locked", lambda: locked and bad["now"])
    paths.SETTINGS.write_text(settings.template().replace("care = true", "care = False", 1), encoding="utf-8")
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 ran tour_17: walking right\n", encoding="utf-8")
    marker.update(pid=4242, created=1, clean=False, state="idle", children={})
    codes = [main.Agent(_args("run", "--foreground"), Parts()).startup()]
    assert codes == [1] and sent == [] and marker.read().get("keys_let_go") is None
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert ("agent: the keys of the agent before (pid 4242) not all let go of: not marked, the next start tries them "
            "again") in log
    bad["now"] = False  # (Windows takes key-ups again, on the user's desktop: the key still down)
    codes.append(main.Agent(_args("run", "--foreground"), Parts()).startup())
    assert codes == [1, 1] and sent == [(held.name, False)]
    assert marker.read().get("keys_let_go") == {"pid": 4242, "created": 1}
    codes.append(main.Agent(_args("run", "--foreground"), Parts()).startup())  # (marked: none again for it)
    assert codes == [1, 1, 1] and sent == [(held.name, False)]
    assert pages.count("MapleStory: the agent didn't start") == 3 and not winsec.agent_running()


def test_an_orphan_players_keys_let_go_of_off_the_input_desktop_are_tried_again_by_the_next_start(monkeypatch):
    """The review of S1X-quit: a start that adopted a dead agent's orphan player (its leash failed; it ends at the
    adoption's lab/STOP, uncleanly: no "player stopped" in its log) marked that death's keys handled (`keys_let_go`)
    whatever its release managed: with the real agent.keys.release_held off the user's input desktop (the PC locked,
    where GetAsyncKeyState says none is down) nothing was let go of, that start refused (a lab/settings.toml that
    doesn't validate), and the next, back on the user's desktop with the dead player's key still down, sent no key-up
    ("let go of by a start since (it refused): not again"). The adoption says how its release came out
    (oldstack.Adopted): not whole, the death isn't marked, said, and the next start lets go of the key; once one has,
    it's marked, and the one after lets go of none again."""
    from maplehelper import win32

    from gamelab import window
    from gamelab.control import player
    events, sent, pages = [], [], []
    _startable(monkeypatch, events)
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append(title))
    held = next(iter(player.allowed_keys().values()))  # (one key of the dead player's down)
    state = {"locked": True, "gone": False}

    def alive(pid):  # (the agent before gone; its player running until it reads the adoption's STOP)
        state["gone"] = state["gone"] or paths.STOP.exists()
        return pid == 77 and not state["gone"]
    monkeypatch.setattr(client, "_alive", alive)
    monkeypatch.setattr(client, "started", lambda pid: 9)
    monkeypatch.setattr(client, "cut_running", lambda: None)
    monkeypatch.setattr(client, "alarm_up", lambda: False)
    monkeypatch.setattr(keys, "async_down", lambda vk: vk == held.vk and not state["locked"])
    monkeypatch.setattr(win32, "send_key", lambda key, press: sent.append((key.name, press)))
    monkeypatch.setattr(win32, "send_mouse_button", lambda name, press: sent.append((name, press)))
    monkeypatch.setattr(window, "desktop_locked", lambda: state["locked"])
    paths.SETTINGS.write_text(settings.template().replace("care = true", "care = False", 1), encoding="utf-8")
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:01 ran tour_17: walking right\n", encoding="utf-8")
    paths.STOP.unlink(missing_ok=True)
    marker.update(pid=4242, created=1, clean=False, state="hunting", children={"player": {"pid": 77, "created": 9}})
    codes = [main.Agent(_args("run", "--foreground"), Parts()).startup()]  # (locked: its release reads none down)
    assert codes == [1] and state["gone"] and sent == [] and marker.read().get("keys_let_go") is None
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert "agent: the key player the agent before left (pid 77) is stopped" in log
    assert ("agent: the keys of the agent before (pid 4242) not all let go of: not marked, the next start tries them "
            "again") in log
    state["locked"] = False  # (unlocked: the key still down, as Windows says on the user's desktop)
    codes.append(main.Agent(_args("run", "--foreground"), Parts()).startup())
    assert codes == [1, 1] and sent == [(held.name, False)]
    assert marker.read().get("keys_let_go") == {"pid": 4242, "created": 1}
    codes.append(main.Agent(_args("run", "--foreground"), Parts()).startup())  # (marked: none again for it)
    assert codes == [1, 1, 1] and sent == [(held.name, False)]
    assert pages.count("MapleStory: the agent didn't start") == 3 and not winsec.agent_running()


def test_run_unelevated_with_who_plays_unable_to_play_starts_the_agent_to_let_go_of_keys_or_refuses(monkeypatch,
                                                                                                    capsys):
    """The audit of S1: `run` (unelevated) raised in gamelab.__main__.main when who plays can't play (a [hunt]
    character naming no one), so no agent started to let go of a dead key player's keys. It goes on now, says so, and
    starts the agent all the same, through the logon task or the UAC prompt with no --character (the agent reads the
    file itself as it starts, lets go of those keys and refuses her: test_a_start_refused_..., where her --character
    would be refused before its start with nothing said under pythonw). Refused at once instead (2), nothing started
    or stopped: `run --restart` with an agent running (that agent kept: the one started after it would refuse) and a
    character named here (GAMELAB_CHARACTER, not carried across the prompt: never started as another). `run
    --restart` with none running goes on as `run` does (the review of S1W-audit: it said "the agent running isn't
    stopped" with none running, and started none to let go of a dead key player's keys)."""
    from maplehelper.config import ConfigError

    def cant():
        raise ConfigError("no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] "
                          "names more)")
    monkeypatch.delenv(character.ENV, raising=False)
    monkeypatch.setattr(character, "active", cant)
    monkeypatch.setattr(character, "active_id", lambda: "magican")
    monkeypatch.setattr(character, "how_chosen", lambda: "lab/settings.toml [hunt] character (`gamelab character use`)")
    monkeypatch.setattr("maplehelper.win32.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "_MainParts", Parts)
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: UP)
    calls = []
    monkeypatch.setattr(task, "schtasks", lambda *a: calls.append(a) or SimpleNamespace(returncode=0))
    assert cli.main(["run"]) == 0
    assert calls == [("/Query", "/TN", task.TASK), ("/Run", "/TN", task.TASK)]
    out = capsys.readouterr().out
    assert ("no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] names more) "
            "(who plays: lab/settings.toml [hunt] character (`gamelab character use`)): the agent's start lets go "
            "of the keys a dead key player left down, then refuses to go on (lab/agent.log)") in out
    shell = _shell(monkeypatch, 42)
    monkeypatch.setattr(task, "installed", lambda: False)
    assert cli.main(["run"]) == 0
    assert [a[3] for a in shell] == ["-X utf8 -m gamelab run --foreground"]  # (no --character magican)
    capsys.readouterr()
    real_restart = main._restart
    monkeypatch.setattr(main, "_restart", lambda: pytest.fail("the agent running stopped"))
    monkeypatch.setattr(winsec, "agent_running", lambda: True)  # (an agent runs: kept)
    assert cli.main(["run", "--restart"]) == 2
    assert ("error: no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] names more) "
            "(who plays: lab/settings.toml [hunt] character (`gamelab character use`)): the agent running isn't "
            "stopped (mend who plays first)") in capsys.readouterr().out
    monkeypatch.setattr(winsec, "agent_running", lambda: False)  # (none runs: `run`'s way, its start lets go of keys)
    monkeypatch.setattr(main, "_restart", real_restart)
    assert cli.main(["run", "--restart"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("no agent runs: starting one\n") and "isn't stopped" not in out
    assert "the agent's start lets go of the keys a dead key player left down, then refuses to go on" in out
    assert [a[3] for a in shell] == ["-X utf8 -m gamelab run --foreground"] * 2  # (no --character magican)
    monkeypatch.setenv(character.ENV, "magican")
    assert cli.main(["run"]) == 2 and len(shell) == 2 and len(calls) == 2
    assert capsys.readouterr().out.startswith("error: no character 'magican'")
    # `run --restart` with none running refuses her before it says it starts one (the review of S1X-quit found "no
    # agent runs: starting one", then the refusal).
    assert cli.main(["run", "--restart"]) == 2 and len(shell) == 2 and len(calls) == 2
    assert capsys.readouterr().out == (
        "error: no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] names more) (who "
        f"plays: lab/settings.toml [hunt] character (`gamelab character use`)) ({character.ENV})\n")


def test_run_restart_with_lab_settings_broken_keeps_the_agent_running(monkeypatch, capsys):
    """`run --restart` with an agent running and lab/settings.toml broken (a hand edit: not TOML, a value it can't
    hold) is refused at once (2), that agent kept, nothing asked of it, `--foreground` or not: the one started after it
    would refuse the file as it starts (Agent._startup), and nothing would watch her from then on, where the agent
    running keeps the values it read before (the owner's answer 4 of 2026-11-23) and has paged the file on the PC. The
    audit of S1X found that agent ended and none started in its place, the template's head telling the person to run
    `run --restart` after a change. With none running it goes on as `run` (the agent's start lets go of a dead key
    player's keys before it refuses the file); once mended, the restart goes on."""
    from gamelab.agent import ctl
    monkeypatch.delenv(character.ENV, raising=False)
    monkeypatch.setattr("maplehelper.win32.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "_MainParts", Parts)
    monkeypatch.setattr(elevate, "wait_until_up", lambda timeout: UP)
    monkeypatch.setattr(task, "installed", lambda: False)
    monkeypatch.setattr(winsec, "is_elevated", lambda: True)  # (`--foreground`: this console elevated)
    shell = _shell(monkeypatch, 42)
    good = settings.template()
    bad = good.replace("care = true", "care = True", 1)
    paths.SETTINGS.write_text(bad, encoding="utf-8")
    asked = []  # (what the agent running was asked: no reply comes)
    monkeypatch.setattr(ctl, "request", lambda verb, args=None, *a, **k: asked.append((verb, args)))
    monkeypatch.setattr(winsec, "agent_running", lambda: True)  # (an agent runs: kept)
    for argv in (["run", "--restart"], ["run", "--restart", "--foreground"]):
        assert cli.main(argv) == 2 and asked == [] and shell == []
        assert capsys.readouterr().out == (
            f"error: {paths.SETTINGS}: not TOML (Invalid value (at line {_line(bad, 'care = ')}, column 8)): the agent "
            "running isn't stopped (mend lab/settings.toml first)\n")
    monkeypatch.setattr(winsec, "agent_running", lambda: False)  # (none runs: `run`'s way, its start refusing it)
    assert cli.main(["run", "--restart"]) == 0 and asked == []
    assert capsys.readouterr().out.startswith("no agent runs: starting one\n")
    assert [a[3] for a in shell] == ["-X utf8 -m gamelab --character thief run --foreground"]
    paths.SETTINGS.write_text(good, encoding="utf-8")  # (mended: the agent running asked to stop)
    monkeypatch.setattr(winsec, "agent_running", lambda: True)
    assert cli.main(["run", "--restart"]) == 1 and asked == [("stop", {"quit": True, "restart": True, "guard": "on"})]
    assert len(shell) == 1 and ("the agent didn't answer `run --restart`'s `ctl stop --quit`: not restarted"
                                in capsys.readouterr().out)


def test_run_restart_foreground_keeps_the_agent_running_where_the_one_after_couldnt_start(monkeypatch, capsys):
    """`run --restart --foreground` (the agent started again in this console) is refused at once, nothing asked of the
    agent running, which goes on, where the one it would start can't: in a console that isn't elevated (1, as `run
    --foreground` is: said), and with who plays unable to play (2, as `run --restart` is: its start here would refuse
    her). The review of S1X-audit found the agent running asked to stop and ended first, then the refusal, or the start
    here refusing her, none running after it, where the `--restart` help said the restart was refused. With none
    running: unelevated, refused before "no agent runs: starting one" is said; elevated, as `run --foreground`, its
    start here (which lets go of a dead player's keys before it refuses her), a character named here among it (read
    by that start: no prompt to carry it across). Elevated, who plays able to play, the agent running is asked to
    stop."""
    from maplehelper.config import ConfigError

    from gamelab.agent import ctl
    monkeypatch.delenv(character.ENV, raising=False)
    monkeypatch.setattr("maplehelper.win32.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "_MainParts", Parts)
    asked, ran, now = [], [], {"elevated": False, "running": True}
    monkeypatch.setattr(ctl, "request", lambda verb, args=None, *a, **k: asked.append((verb, args)))  # (no reply)
    monkeypatch.setattr(main.Agent, "run", lambda self: ran.append(self.args.restart) or 0)  # (its start, here)
    monkeypatch.setattr(winsec, "is_elevated", lambda: now["elevated"])
    monkeypatch.setattr(winsec, "agent_running", lambda: now["running"])
    argv = ["run", "--restart", "--foreground"]
    refused = ("`run --foreground` runs the agent in this process, which must be elevated: `python -m gamelab run "
               "--restart` starts it elevated (one UAC prompt, or the logon task)")
    assert cli.main(argv) == 1 and asked == [] and ran == []
    assert capsys.readouterr().out == f"{refused}; the agent running isn't stopped\n"
    now["running"] = False
    assert cli.main(argv) == 1 and asked == [] and ran == []
    assert capsys.readouterr().out == f"{refused}\n"  # (no "no agent runs: starting one")
    assert cli.main(["run", "--foreground"]) == 1 and asked == [] and ran == []  # (`run --foreground`: as it was)
    assert capsys.readouterr().out == refused.replace(" --restart`", "`") + "\n"
    now.update(elevated=True, running=True)  # (who plays able to play: the agent running asked to stop)
    assert cli.main(argv) == 1 and asked == [("stop", {"quit": True, "restart": True, "guard": "on"})] and ran == []
    assert "the agent didn't answer `run --restart`'s `ctl stop --quit`: not restarted" in capsys.readouterr().out
    asked.clear()

    def cant():
        raise ConfigError("no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] "
                          "names more)")
    monkeypatch.setattr(character, "active", cant)
    monkeypatch.setattr(character, "active_id", lambda: "magican")
    monkeypatch.setattr(character, "how_chosen", lambda: "lab/settings.toml [hunt] character (`gamelab character use`)")
    who = ("no character 'magican': known ['magician', 'thief'] (config.toml [characters.<id>] names more) (who plays: "
           "lab/settings.toml [hunt] character (`gamelab character use`))")
    assert cli.main(argv) == 2 and asked == [] and ran == []
    assert capsys.readouterr().out == f"error: {who}: the agent running isn't stopped (mend who plays first)\n"
    now["running"] = False  # (none: `run --foreground`'s way)
    assert cli.main(argv) == 0 and asked == [] and ran == [True]
    assert capsys.readouterr().out == "no agent runs: starting one\n"
    monkeypatch.setenv(character.ENV, "magican")  # (named here: its start here reads it)
    assert cli.main(argv) == 0 and asked == [] and ran == [True, True]
    assert capsys.readouterr().out == "no agent runs: starting one\n"
    now["running"] = True
    assert cli.main(argv) == 2 and asked == [] and ran == [True, True]
    assert capsys.readouterr().out == f"error: {who}: the agent running isn't stopped (mend who plays first)\n"


def test_an_agent_started_with_no_map_resolved_resolves_none_at_its_next_start_either(monkeypatch, tmp_path):
    """[hunt] map 0 (the template's) and no hunt recorded (a fresh lab): no map resolves, so the agent starts perceive
    with no --map, on perceive's own default (10000012), and that perceive's lab/perceive.json says its map wasn't
    named. So neither the loop's look once it's up nor the next start (the logon task's, any `run`) takes that map:
    none resolves, perceive is started with no --map again, and there's no idle hunter on a map she may not be on, nor
    a hunt with no map named run there (conflict 13, owner questions 62-63). A perceive started on a map named is the
    perception service's map as before."""
    import multiprocessing.connection
    lab = paths.SETTINGS.parent  # (the lab map_source reads: the settings file's folder, the test's)
    ctl = host.NullController(lambda line: None)  # (perceive's map at each start: map_id(), as the live controller's)
    assert settings.map_source(settings.current()) == (None, "none: [hunt] map is 0, no hunt is recorded and no "
                                                             "perception service names one (set [hunt] map, then "
                                                             "restart the agent)")
    argv = children.specs(settings.current(), ctl.map_id)["perceive"].argv()
    assert argv == ["perceive"]
    # perceive started so: its --map not named, its own default its map (cmd_perceive, on saved frames here: its map's
    # the same line's), said in lab/perceive.json as its Service writes it at its start (Service.listen, its info file
    # the lab's lab/perceive.json as the live perceive's is; its pipe a stand-in, its accept thread over at once).
    args = cli.build_parser().parse_args(argv)
    assert args.map is None
    made = []

    class Service(service.Service):
        def __init__(self, make, map_id, geometry, **kw):
            made.append((map_id, kw["map_named"]))
            super().__init__(make, map_id, geometry, info=lab / "perceive.json", log=lambda line: None,
                             map_named=kw["map_named"])

        def serve(self, until=None):
            self.stop()  # (its accept thread ends at its first look)
            self.listen()

        def status(self):
            return {}
    monkeypatch.setattr(service, "Service", Service)
    monkeypatch.setattr(service, "only_one", lambda name=service.MUTEX, sddl=None: 1)
    monkeypatch.setattr(service, "settle", lambda: None)
    monkeypatch.setattr(multiprocessing.connection, "Listener", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.delenv(service.STOP_EVENT_ENV, raising=False)
    frames = tmp_path / "frames"
    frames.mkdir()
    from PIL import Image
    Image.new("RGB", (1366, 768)).save(frames / "a.png")
    assert cli.main([*argv, "--frames", str(frames), "--minutes", "0.01"]) == 0  # (saved frames: no game looked at)
    assert made == [(cli.DEFAULT_MAP, False)]
    info = service.read_info(lab / "perceive.json")
    assert (info["map"], info["map_named"]) == (cli.DEFAULT_MAP, False)
    # The next start: none resolved again, perceive started with no --map again.
    assert settings.resolve_map(settings.current()) is None and ctl.map_id() is None
    assert children.specs(settings.current(), ctl.map_id)["perceive"].argv() == ["perceive"]
    # A perceive started on a map named (the agent's with one resolved, a `perceive --map` of the person's): taken.
    made.clear()
    assert cli.main(["perceive", "--map", "10002073", "--frames", str(frames), "--minutes", "0.01"]) == 0
    assert made == [(10002073, True)]
    assert settings.map_source(settings.current()) == (10002073, "the perception service's (lab/perceive.json)")
    assert children.specs(settings.current(), ctl.map_id)["perceive"].argv() == ["perceive", "--map", "10002073"]


def test_the_supervisor_sees_the_marker_as_the_agent_read_it_before_writing_its_own(monkeypatch):
    """The agent writes its own pid into lab/session.json before its controller's loop starts ([AGT] 6, step 6), so the
    loop is handed the marker as the process read it first: an agent that died hunting is an urgent park wanted
    (marker.left_behind), though the file names this live process by then. Read from the file at the loop's start
    (the default, the tests' and the simulator's Supervisors), it's this process's: nothing left behind."""
    from test_supervisor import World, _agent, _grinds, _run
    monkeypatch.setattr(client, "_alive", lambda pid: pid == os.getpid())
    previous = {"pid": 4242, "created": 7, "state": "hunting", "activity": "tour", "clean": False}
    marker.update(**previous)
    marker.update(pid=os.getpid(), created=client.started(os.getpid()), clean=False)  # (the agent's own, merged in)
    _grinds(monkeypatch, world := World())
    sup = _agent(world, previous=previous)
    _run(sup, world, 1003.0)
    assert sup.wanted_park is not None and (sup.wanted_park.by, sup.wanted_park.urgent) == ("crash", True)
    assert sup.wanted_park.why == "the agent ended while she was hunting (tour)"
    marker.update(state="hunting", activity="tour")  # (the file again as the agent left it at its start)
    sup = _agent(world := World())
    _run(sup, world, 1003.0)
    assert sup.wanted_park is None


def _keeping(monkeypatch, tmp_path, events: list, made: dict, clock: Clock) -> Spawns:
    """An Agent's start with a real Keeper, the agent's own (Agent._make_keeper: told lab/STOP's time as the agent took
    its mutex), with `_startable`'s other stand-ins: its children's spawn, Jobs and handles stand-ins, on `clock`; the
    cut and the keys' release kept in `events`. The spawns."""
    spawns = Spawns([])
    monkeypatch.setattr(service, "log_path", lambda: tmp_path / "perceive.log")
    monkeypatch.setattr(children, "port_free", lambda host, port: True)
    monkeypatch.setattr(jobs, "inheritable_event", lambda: 501)
    monkeypatch.setattr(jobs, "inheritable_self", lambda: 502)
    monkeypatch.setattr(jobs, "close", lambda h: None)
    monkeypatch.setattr(jobs, "set_event", lambda h: True)
    monkeypatch.setattr(client, "started", lambda pid: 7)
    monkeypatch.setattr(client, "cut_running", lambda: events.append("cut_running"))

    def keeper(self):
        made["keeper"] = MAKE_KEEPER(self, spawn=spawns, release=lambda log: events.append("release"),
                                     python="python.exe", clock=clock, sleep=clock.sleep)
        return made["keeper"]
    monkeypatch.setattr(main.Agent, "_make_keeper", keeper)
    return spawns


@pytest.mark.parametrize("clean", [True, False])
def test_a_hard_stop_ends_with_the_agent_and_the_next_start_is_a_fresh_one(monkeypatch, tmp_path, clean):
    """A hard stop lasts while the agent runs (owner question 73: until `ctl resume` or the agent's end). The agent
    before ended in HALTED(STOPPED) (`stop-player`, then `ctl stop --quit`, a crash, the PC restarted and the logon
    task's start), its end clean or not: the next agent's start is a fresh one. Its marker's Supervisor fields written
    afresh (`run`'s status says nothing of the agent before's), its player started with the lab/STOP there as it takes
    its mutex deleted first (not by hand: no hard stop posted), and its Supervisor, handed that marker, starts WAITING,
    then IDLE, and takes a hunt."""
    from test_supervisor import MAP, World, _agent, _grinds, _moves, _run
    from gamelab.agent.session import HuntPolicy
    from gamelab.agent.supervisor import Reply
    events, clock = [], Clock(0.0)
    made = _startable(monkeypatch, events)
    spawns = _keeping(monkeypatch, tmp_path, events, made, clock)
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before is gone)
    monkeypatch.setattr(keys, "release_held", lambda log: events.append("keys let go of") or keys.Released())
    paths.STOP.touch()  # (the person's `stop-player`, touched again by that agent's shutdown)
    before = {"pid": 4242, "created": 1, "clean": clean, "state": "halted", "halt": "stopped", "command": "lab/STOP",
              "activity": None, "map": 10002073, "started": 5.0, "t": 9.0, "children": {}}
    marker.update(**before)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
        player = agent.keeper.children["player"]
        assert sorted(s.proc.name for s in spawns.started) == ["perceive", "player", "viewer"]
        assert player.state == children.UP and not paths.STOP.exists()
        assert agent.controller.previous == before
        record = marker.read()
        assert [record[k] for k in ("state", "halt", "activity", "command", "map", "t")] == [None] * 6
        assert record["clean"] is False and "halted" not in main.status_lines(record)[0]
        clock.t += 1.0
        agent.keeper.tick()
        assert ("hard stop", "lab/STOP") not in events and player.state == children.UP
        assert "hard stop" not in paths.AGENT_LOG.read_text(encoding="utf-8")
    finally:
        agent.shutdown("the test's end")
    assert marker.read()["clean"] is True
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world, previous=before)
    t = _run(sup, world, 1100.0, [(1005.0, Hunt(HuntPolicy(0, 1.0)))])
    assert "agent: waiting: starting" in sup.said and not [line for line in sup.said if line.startswith("agent: halt")]
    assert t[0].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 1


@pytest.mark.parametrize("when", ["its controller built", "its scans before an orphan's adoption",
                                  "an orphan's adoption", "none (the adoption's own STOP)"])
def test_a_stop_by_hand_while_the_agent_starts_holds_its_player_and_tells_the_controller(monkeypatch, tmp_path,
                                                                                         when):
    """lab/STOP touched by someone once the agent holds its mutex (winsec.agent_running: C27's `stop-player` falls back
    to touching it while the agent's control pipe isn't served yet) and before its Keeper is made: as its controller is
    built (seconds of imports and its parts' setup), as it scans for the stack before it (before an orphan player's
    adoption touches STOP itself: that touch doesn't make the person's its own), or during the adoption's wait (35 s at
    most). The agent read lab/STOP's time as it took its mutex, so that STOP is by hand all the same, as once the agent
    runs: its first start of the player holds the player by hand and tells the controller (HardStop: the Supervisor's
    loop, not started yet, halts at its first tick), the STOP kept, no key let go of; `ctl resume` alone starts it. The
    adoption's own STOP, with none by hand, is deleted before the player starts, as the agent before's is."""
    events, clock = [], Clock(0.0)
    made = _startable(monkeypatch, events)
    spawns = _keeping(monkeypatch, tmp_path, events, made, clock)
    monkeypatch.setattr(keys, "release_held", lambda log: events.append("keys let go of") or keys.Released())
    monkeypatch.setattr(oldstack, "POLL_S", 0.01)
    paths.STOP.touch()  # (the agent before's: there as this one takes its mutex, not by hand)
    by_hand = not when.startswith("none")
    if when == "its controller built":
        monkeypatch.setattr(client, "_alive", lambda pid: False)  # (no player of the agent before's left running)
        stand_in, seen = main.Agent._make_controller, []

        def controller(self, previous):
            seen.append(winsec.agent_running())  # (its mutex held: an agent runs, as `stop-player` sees it)
            _hand_stop()  # (the person's `stop-player`)
            return stand_in(self, previous)
        monkeypatch.setattr(main.Agent, "_make_controller", controller)
    else:  # (the agent before died, its player, pid 77, still running: adopted, stopping at its fourth look)
        looks = []

        def alive(pid):
            if pid != 77:
                return False
            looks.append(pid)
            if when == "an orphan's adoption" and len(looks) == 3:
                _hand_stop()  # (the person's `stop-player` while the agent waits for its orphan to stop)
            if len(looks) == 4:
                with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
                    f.write("12:00:09 player stopped\n")
            return len(looks) < 4
        monkeypatch.setattr(client, "_alive", alive)
        paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n", encoding="utf-8")
        if when == "its scans before an orphan's adoption":
            monkeypatch.setattr(oldstack, "foreign_stack", lambda previous, log=print: _hand_stop() or [])
        marker.update(pid=4242, created=1, clean=False, state="idle", children={"player": {"pid": 77, "created": 7}})
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        assert agent.startup() is None
        log = paths.AGENT_LOG.read_text(encoding="utf-8")
        if when == "its controller built":
            assert seen == [True]
        else:
            assert "the key player the agent before left (pid 77) is stopped" in log and len(looks) >= 4
            assert "its keys not let go of: it stopped cleanly" in log
        player = agent.keeper.children["player"]
        assert sorted(s.proc.name for s in spawns.started) == (["perceive", "viewer"] if by_hand else
                                                               ["perceive", "player", "viewer"])
        if not by_hand:
            assert player.state == children.UP and not paths.STOP.exists() and ("hard stop", "lab/STOP") not in events
            return
        assert (player.state, player.hold, player.why) == (children.HELD, children.HOLD_HAND, children.BY_HAND)
        assert paths.STOP.exists() and events.count(("hard stop", "lab/STOP")) == 1
        assert "keys let go of" not in events and "release" not in events
        clock.t += 60.0
        agent.keeper.tick()
        assert spawns.count("player") == 0 and events.count(("hard stop", "lab/STOP")) == 1
        agent.keeper.unhold("player", "ctl resume")  # (C27's route, the Supervisor resumed)
        clock.t += 1.0
        agent.keeper.tick()
        assert spawns.count("player") == 1 and player.state == children.UP and not paths.STOP.exists()
    finally:
        agent.shutdown("the test's end")


def test_a_hard_stop_posted_before_its_loop_starts_halts_its_first_tick(monkeypatch):
    """The Keeper's HardStop as the agent starts (a lab/STOP by hand while it started, found at its first start of the
    player) comes before the controller's thread runs the Supervisor's loop: its first tick halts on it, HALTED(STOPPED)
    after its start's WAITING, every plan cut as it was posted, nothing sent (a hunt asked refused, the urgent park
    after the agent before died hunting not made) until `ctl resume`."""
    from test_supervisor import MAP, World, _agent, _grinds, _moves, _run
    from gamelab.agent.session import HuntPolicy
    from gamelab.agent.supervisor import Halt, Reply, Resume, State, BY_HAND
    monkeypatch.setattr(client, "_alive", lambda pid: False)  # (the agent before is gone)
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    before = {"pid": 4242, "created": 7, "state": "hunting", "activity": "tour", "clean": False}
    sup = _agent(world, previous=before)
    posted = sup.submit(HardStop("lab/STOP"))  # (from the agent's main thread, its controller's loop not started)
    assert world.cuts == [1000.0] and sup.stopping() == "a hard stop (lab/STOP)" and not posted.answered
    t = _run(sup, world, 1100.0, [(1005.0, Hunt(HuntPolicy(0, 1.0))), (1020.0, Resume()),
                                  (1025.0, Hunt(HuntPolicy(0, 1.0)))])
    said = [line for line in sup.said if line.startswith("agent: waiting") or line.startswith("agent: halted")]
    assert said[:2] == ["agent: waiting: starting",
                        "agent: halted (stopped): stopped by lab/STOP: nothing is sent until `ctl resume`"]
    assert posted.reply.ok and t[0].reply == Reply(False, BY_HAND) and t[1].reply.ok
    assert "agent: the agent ended while she was hunting (tour): an urgent park wanted, the guard's" in sup.said
    assert not [sent for sent in world.sent if sent[0] < 1025.0]  # (nothing sent until the hunt after the resume)
    assert t[2].reply == Reply(True, f"hunting on map {MAP} for 1 min") and len(sup.sessions) == 1
    assert (sup.state, sup.halt) != (State.HALTED, Halt.STOPPED)


def test_the_stack_before_it_running_stops_the_agent_with_a_page(monkeypatch):
    events = []
    _startable(monkeypatch, events)
    monkeypatch.setattr(oldstack, "foreign_stack", lambda previous, log=print: [
        oldstack.Found(12, "a pet feeder (-m gamelab pet)", "stop it first")])
    pages = []
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append((title, text)))
    marker.update(pid=4242, created=1, clean=False, state="hunting")
    agent = main.Agent(_args("run", "--foreground"), Parts())
    assert agent.startup() == 1
    assert pages == [("MapleStory: the agent didn't start",
                      "the stack before it runs: a pet feeder (-m gamelab pet) (pid 12): stop it first")]
    assert not winsec.agent_running() and agent.keeper is None
    assert marker.read() == {"pid": 4242, "created": 1, "clean": False, "state": "hunting"}  # (left for the next)
    # A start that fails (the process list unreadable, say): said, paged, its mutex let go of, the marker left as it was.
    pages.clear()

    def unreadable(previous, log=print):
        raise OSError("the process list can't be read")
    monkeypatch.setattr(oldstack, "foreign_stack", unreadable)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    assert agent.startup() == 1
    assert pages == [("MapleStory: the agent didn't start", "its start failed: OSError: the process list can't be "
                                                            "read")]
    assert not winsec.agent_running() and agent._done.is_set()
    assert marker.read() == {"pid": 4242, "created": 1, "clean": False, "state": "hunting"}


@pytest.mark.parametrize("refused", ["a bad settings file", "the stack before it", "its start failed"])
def test_a_refused_start_returns_once_its_push_is_sent_pages_out_s_at_most(monkeypatch, refused):
    """A start refused before its controller exists (a lab/settings.toml that can't be taken, the stack before it) or
    that failed pages through the phone (Agent.page with no controller: control.notify.phone), its push on a daemon
    thread of control.notify's own, which dies with the process. Run G found Agent.run returning at once, nothing
    waiting for that push, where its shutdown waits for its pages (`_pages_out`). `run` returns once it's sent (the
    network slow here: 0.4 s), its mutex let go of before (a start meanwhile isn't told an agent runs); one that hangs
    is waited for PAGES_OUT_S at most, said."""
    import time

    from gamelab.control import notify
    _startable(monkeypatch, [])
    if refused == "a bad settings file":
        paths.SETTINGS.write_text(settings.template().replace("care = true", "care = False", 1), encoding="utf-8")
    elif refused == "the stack before it":
        monkeypatch.setattr(oldstack, "foreign_stack", lambda previous, log=print: [
            oldstack.Found(12, "a pet feeder (-m gamelab pet)", "stop it first")])
    else:
        def unreadable(previous, log=print):
            raise OSError("the process list can't be read")
        monkeypatch.setattr(oldstack, "foreign_stack", unreadable)
    monkeypatch.setattr(notify, "load_bark", lambda path=None: {"server": "https://api.day.app", "key": "k",
                                                                "ring": False})
    pushed, hang = [], threading.Event()

    def send_bark(cfg, title, text, level="critical", call=False, sound=notify.BARK_SOUND):
        if not hang.wait(10.0 if pushed else 0.4):  # (the network: 0.4 s; the second start's, till it's let go)
            pushed.append((title, level, winsec.agent_running()))  # (its mutex as it's sent: let go of)
    monkeypatch.setattr(notify, "send_bark", send_bark)
    try:
        assert main.Agent(_args("run", "--foreground"), Parts()).run() == 1
        assert pushed == [("MapleStory: the agent didn't start", "active", False)]
        monkeypatch.setattr(main, "PAGES_OUT_S", 0.3)  # (a push that hangs: the second start's)
        began = time.monotonic()
        assert main.Agent(_args("run", "--foreground"), Parts()).run() == 1
        assert 0.3 <= time.monotonic() - began < 5.0 and len(pushed) == 1
        assert "agent: its pages not all sent in 0.3 s (what's left goes with the process)" in (
            paths.AGENT_LOG.read_text(encoding="utf-8"))
    finally:  # (the hung push's thread over before the test's teardown)
        hang.set()
        assert notify.wait_sent(5.0)


def test_a_dev_command_hunting_on_the_orphan_player_stops_the_agents_start(monkeypatch):
    """The review of C31: a dev command hunting (`tour`) on the key player an agent that died left running, its own
    perception service not up (not started yet): the agent's start sees it by its command line (no lab file says one
    runs since S1), pages it and doesn't start. The orphan isn't adopted (no lab/STOP touched, none of its plans cut),
    nor a player of the agent's started to play that command's plans beside its own; its mutex let go of, the marker
    left for the next."""
    monkeypatch.setattr(main, "normal_priority", lambda log: None)
    monkeypatch.setattr("gamelab.control.player.running", lambda name=None: True)  # (the orphan's mutex)
    monkeypatch.setattr(service, "running", lambda name=service.MUTEX: False)
    # (the agent before gone, its player not, until a STOP: an adoption's wait has nothing to wait for)
    monkeypatch.setattr(client, "_alive", lambda pid: pid == 31 and not paths.STOP.exists())
    monkeypatch.setattr(client, "started", lambda pid: 9)
    cuts, pages = [], []
    monkeypatch.setattr(client, "cut_running", lambda: cuts.append("cut"))
    monkeypatch.setattr(oldstack, "command_lines", lambda images=oldstack.IMAGES: [
        (21, "python.exe -m gamelab --character magician tour --map 10002073"),
        (22, "pythonw.exe -X utf8 -m gamelab --character magician run --foreground")])
    monkeypatch.setattr(main.Agent, "page", lambda self, title, text, critical=False: pages.append((title, text)))
    before = {"pid": 4242, "created": 1, "clean": False, "state": "idle",
              "children": {"player": {"pid": 31, "created": 9}}}
    marker.update(**before)
    assert oldstack.orphan_player(before) == {"pid": 31, "created": 9}
    agent = main.Agent(_args("run", "--foreground"), Parts())
    assert agent.startup() == 1
    assert pages == [("MapleStory: the agent didn't start", "the stack before it runs: a command that drives the game "
                      "(-m gamelab tour) (pid 21): end it (Ctrl+C in its console, or end its python in Task Manager)")]
    assert not paths.STOP.exists() and cuts == [] and agent.keeper is None and not winsec.agent_running()
    assert marker.read() == before


def test_an_orphan_player_is_stopped_then_killed_then_keys_released(monkeypatch):
    """The player an agent that died left running (its leash failed) is adopted: stopped as the agent stops its own
    (lab/STOP first, which it reads inside a plan too, then its plans cut unless the Lie Detector's alarm is up),
    killed past PLAYER_STOP_S, and its keys let go of after an unclean end alone (owner question 75), the alarm up or
    not: killed (its `finally` skipped), or no "player stopped" in its log after its "player started" (a crash as it
    stopped); not after a clean stop at the adoption's STOP, whose `finally` let go of what it held, whatever lines
    came after its "player stopped": what's down is the person's (the mouse button on a Lie Detector's answer, say).
    It says how its release came out (oldstack.Adopted: handled with none due or all let go of, not with a key-up
    refused or which were down not read: the review of S1X-quit); None with no orphan player."""
    clock, events, said = Clock(0.0), [], []
    monkeypatch.setattr(client, "_alive", lambda pid: pid == 77)  # (it never stops by itself)
    monkeypatch.setattr(client, "started", lambda pid: 9 if pid == 77 else None)
    monkeypatch.setattr(client, "cut_running", lambda: events.append(("cut", paths.STOP.exists())))
    previous = {"pid": 4242, "created": 1, "clean": False, "children": {"player": {"pid": 77, "created": 9}}}
    paths.PLAYER_LOG.write_text("12:00:00 player started; ...\n12:00:05 player stopped\n", encoding="utf-8")

    def kill(pid, created) -> bool:
        events.append(("kill", pid, created, clock.t))
        return True
    adopted = oldstack.adopt_orphan_player(previous, log=lambda line: None, clock=clock, sleep=clock.sleep, kill=kill,
                                           release=lambda log: events.append(("release", clock.t)) or
                                           keys.Released(["left"]))
    assert events[0] == ("cut", True)  # (lab/STOP touched first)
    assert events[1][:3] == ("kill", 77, 9) and events[1][3] >= oldstack.PLAYER_STOP_S
    assert events[2] == ("release", events[1][3])  # (killed: whatever its log says)
    assert adopted.due and adopted.released == ["left"] and adopted.handled  # (how its release came out)
    # With the Lie Detector's alarm up, nothing is cut (her retreat's plans, the test's); killed, its keys let go of.
    # Not all of them (one refused, or read off the input desktop): not handled, so the next start tries again.
    events.clear()
    monkeypatch.setattr(client, "alarm_up", lambda: True)
    for released, handled in ((keys.Released(["left"], failed=["alt"]), False), (keys.Released(read=False), False),
                              (keys.Released(), True)):
        adopted = oldstack.adopt_orphan_player(previous, log=lambda line: None, clock=clock, sleep=clock.sleep,
                                               kill=lambda pid, created: True,
                                               release=lambda log, released=released: events.append("release") or
                                               released)
        assert adopted.released is released and adopted.handled is handled
    assert events == ["release"] * 3
    # One that stops at the adoption's STOP (the agent before died during a Lie Detector, say, and its player was
    # still recording it): let go of only if its log has no "player stopped" after its "player started", the alarm up
    # or not (lines after that one, its `finally`'s, are no matter).
    monkeypatch.setattr(client, "_alive", lambda pid: pid == 77 and not paths.STOP.exists())
    late = "player stopped\n12:00:05 couldn't remove player.json: [WinError 32] The process cannot access the file"
    for alarm in (True, False):
        monkeypatch.setattr(client, "alarm_up", lambda: alarm)
        for last, released in (("player stopped", []), (late, []),
                               ("Traceback (most recent call last):", ["release"])):
            events.clear()
            paths.STOP.unlink(missing_ok=True)
            paths.PLAYER_LOG.write_text(f"12:00:00 player started; ...\n12:00:05 {last}\n", encoding="utf-8")
            adopted = oldstack.adopt_orphan_player(previous, log=said.append, clock=clock, sleep=clock.sleep,
                                                   kill=lambda pid, created: pytest.fail("it stopped"),
                                                   release=lambda log: events.append("release") or keys.Released())
            assert [e for e in events if e == "release"] == released, (alarm, last)
            assert ("agent: its keys not let go of: it stopped cleanly (what's down is the person's)" in said) \
                is not bool(released)
            assert adopted.due is bool(released) and adopted.handled  # (none due after a clean stop: handled)
            said.clear()
    assert oldstack.adopt_orphan_player({"pid": 4242, "clean": False}, release=lambda log: pytest.fail("no")) is None


# --- its shutdown ---------------------------------------------------------------------------------------------------

class Stop:
    """paths.STOP's stand-in: its touch kept in the events (its time: how many touches), its deletion not (the Keeper
    moves it aside first: `with_name` a file of its own, whose moves and deletion aren't kept either)."""

    def __init__(self, events: list, name: str = "STOP"):
        self.events, self.name, self.touched, self.touches = events, name, False, 0
        self.parent = SimpleNamespace(mkdir=lambda **k: None)

    def touch(self):
        self.events.append("STOP")
        self.touched = True
        self.touches += 1

    def exists(self):
        return self.touched

    def stat(self):
        if not self.touched:
            raise FileNotFoundError(f"lab/{self.name}")
        return SimpleNamespace(st_mtime_ns=self.touches)

    def unlink(self, missing_ok=False):
        if not (self.touched or missing_ok):
            raise FileNotFoundError(f"lab/{self.name}")
        self.touched = False

    def with_name(self, name: str) -> "Stop":
        return Stop([], name)

    def replace(self, target: "Stop") -> "Stop":
        """Moved to `target` (os.replace: its time kept)."""
        if not self.touched:
            raise FileNotFoundError(f"lab/{self.name}")
        target.touched, target.touches, self.touched = True, self.touches, False
        return target


class Thread:
    """A thread's stand-in for the shutdown's joins: `join` takes its whole timeout on the clock unless it's ended."""

    def __init__(self, clock: Clock, ended: bool = True, events: list | None = None, name: str = ""):
        self.clock, self.ended, self.events, self.name = clock, ended, events, name

    def join(self, timeout=None):
        if self.events is not None:
            self.events.append("join")
        if not self.ended:
            self.clock.t += timeout

    def is_alive(self):
        return not self.ended


def _running(monkeypatch, tmp_path, *, player_stops: bool = True, perceive_stops: bool = True,
             controller_ends: bool = True, alarm: bool = False) -> tuple:
    """An Agent up with its three children (a real Keeper, its spawn and processes stand-ins), a controller and a
    desktop whose ends are kept, on a fake clock: (agent, events, clock). The player stops at its first look after
    STOP (`player_stops`), perceive at its first after its event (`perceive_stops`)."""
    events, clock = [], Clock()
    stop = Stop(events)
    monkeypatch.setattr(paths, "STOP", stop)
    monkeypatch.setattr(paths, "PLAYER_LOG", tmp_path / "player.log")
    monkeypatch.setattr(service, "log_path", lambda: tmp_path / "perceive.log")
    monkeypatch.setattr(client, "alarm_up", lambda: alarm)
    monkeypatch.setattr(client, "cut_running", lambda: events.append("cut_running"))
    monkeypatch.setattr(client, "started", lambda pid: 7)
    monkeypatch.setattr(children, "port_free", lambda host, port: True)
    monkeypatch.setattr(jobs, "inheritable_event", lambda: 501)
    monkeypatch.setattr(jobs, "inheritable_self", lambda: 502)
    monkeypatch.setattr(jobs, "close", lambda h: None)
    set_events = []
    monkeypatch.setattr(jobs, "set_event", lambda h: set_events.append(h) or events.append("perceive event") or True)
    spawns = Spawns([])
    released = []
    keeper = children.Keeper(children.specs(settings.DEFAULT, lambda: 10002073), "thief", log=lambda line: None,
                             spawn=spawns, release=lambda log: released.append(clock.t) or events.append("release"),
                             python="python.exe", clock=clock, sleep=clock.sleep)
    for name in children.ORDER:
        keeper.start(name)
    with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
        f.write("12:00:00 player started; ...\n")
    player, viewer, perceive = (spawns.last(name) for name in ("player", "viewer", "perceive"))

    def player_poll():
        if player.proc.code is None and stop.touched and player_stops:
            events.append("player wait")
            with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
                f.write("12:00:01 player stopped\n")
            player.proc.code = 0
        return player.proc.code
    player.proc.poll = player_poll

    def perceive_poll():
        if perceive.proc.code is None and set_events and perceive_stops:
            events.append("perceive wait")
            perceive.proc.code = 0
        return perceive.proc.code
    perceive.proc.poll = perceive_poll
    real_terminate = viewer.job.terminate
    viewer.job.terminate = lambda code=1: events.append("viewer terminate") or real_terminate(code)
    real_close = keeper.close
    keeper.close = lambda: events.append("jobs closed") or real_close()
    agent = main.Agent(_args("run", "--foreground"), Parts(), clock=clock)
    agent.keeper, agent.controller = keeper, SimpleNamespace(shutdown=lambda why: events.append("controller.shutdown"))
    agent._threads = {"agent-controller": Thread(clock, controller_ends, events), "agent-desktop": Thread(clock)}
    agent._desktop = Desktop(None, None, None, events)
    agent._mutex, agent._marked = 4242, True
    monkeypatch.setattr(winsec, "close_handle", lambda h: events.append("mutex closed"))
    real_update = marker.update
    monkeypatch.setattr(marker, "update", lambda **f: (events.append("marker clean") if f.get("clean") else None,
                                                       real_update(**f))[1])
    agent.released, agent.spawns = released, spawns
    return agent, events, clock


def test_the_shutdown_order(monkeypatch, tmp_path):
    agent, events, clock = _running(monkeypatch, tmp_path)
    # Its control pipe's thread (agent.control: its event set, the thread joined, the event closed once it's over).
    monkeypatch.setattr(main, "_winapi", SimpleNamespace(SetEvent=lambda h: events.append("ctl stop"),
                                                         CloseHandle=lambda h: events.append("ctl closed")))
    agent._ctl_event, agent._threads["agent-ctl"] = 77, Thread(clock, events=events)
    agent.shutdown("ctl stop --quit")
    # (lab/STOP before the cut: the player reads it inside a plan too, and a cut that fails stops nothing)
    assert events == ["controller.shutdown", "join", "STOP", "cut_running", "player wait", "viewer terminate",
                      "perceive event", "perceive wait", "ctl stop", "desktop stop", "join", "ctl closed",
                      "jobs closed", "marker clean", "mutex closed"]
    assert agent._ctl_event is None
    assert agent.released == []  # (the player stopped cleanly: what's down is the person's)
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert "agent stopping: ctl stop --quit" in log and log.rstrip().endswith("agent stopped")
    assert marker.read()["clean"] is True and agent._done.is_set()
    agent.shutdown("again")  # (once: a second asker finds it over)
    assert events.count("controller.shutdown") == 1


def test_the_shutdown_waits_for_its_pages_and_their_pushes_before_the_process_ends(monkeypatch, tmp_path):
    """Its pages so far let go before the process ends (`_pages_out`, PAGES_OUT_S at most), after the marker's clean
    write and before its mutex is let go of: its controller's notifier flushed (SupervisorController.flush: each page
    handed to its channels), then the pushes and texts those started on threads of their own (control.notify.
    wait_sent). The review of S1X-quit found `ctl stop --quit`'s "she isn't parked", for someone who may have walked
    away, still pending as the agent's loop returned, on daemon threads that die with the process. A fast shutdown
    (Windows' session ending: END_SESSION_S) waits for none."""
    import time

    from gamelab.agent.ports import Notifier
    from gamelab.agent.supervisor import Supervisor
    from gamelab.control import notify
    for fast in (False, True):
        agent, events, clock = _running(monkeypatch, tmp_path)
        pushed = []

        def push(cfg, title, text, level="critical", call=False, pushed=pushed, events=events, **kw):
            time.sleep(0.4)  # (the network: Bark's answer)
            pushed.append(title)
            events.append("pushed")
        monkeypatch.setattr(notify, "send_bark", push)

        def send(title, text, critical, kind, events=events):  # (as `routed` sends a page: the PC's, then the phone's
            time.sleep(0.4)                                   # push on a thread of its own)
            notify.bark({"server": "https://api.day.app", "key": "k"}, title, text, "active")
            events.append("handed")
            return True
        sup = Supervisor(SimpleNamespace(notifier=Notifier(send, log=lambda line: None)), log=lambda line: None)
        agent.controller = host.SupervisorController(sup, log=lambda line: None)
        sup.ports.notifier.page("MapleStory: she isn't parked", "the agent is ending", False, "guard")
        try:
            agent.shutdown("Windows' session is ending" if fast else "ctl stop --quit", fast=fast)
            if not fast:
                assert pushed == ["MapleStory: she isn't parked"]
                assert events.index("marker clean") < events.index("pushed") < events.index("mutex closed")
            else:
                assert pushed == [] and "handed" not in events and events[-1] == "mutex closed"
        finally:  # (its page's threads over before the test's teardown: see _ended_by_now)
            assert sup.ports.notifier.flush(5.0) and notify.wait_sent(5.0)


@pytest.mark.parametrize("kept", ["a park and its dialog", "its dialog alone"])
@pytest.mark.parametrize("when", [None, "its controller's end", "its control pipe closed"])
def test_a_stop_by_hand_as_the_agent_shuts_down_keeps_no_park_for_its_next_start(monkeypatch, tmp_path, when, kept):
    """A lab/STOP touched by hand as the agent shuts down, where no Keeper's tick reads it (its main loop is over): as
    its controller ends, before its player's stop touches lab/STOP itself, or once its control pipe is closed, while
    its mutex still says it runs (`stop-player` and `ctl stop --now` find no pipe then and touch it themselves:
    agent.ctl.stop_here). That hard stop keeps no park for its next start (the crash marker's `wanted`, which the
    Supervisor's loop's end wrote: owner question 73, as one its control pipe took has it, the Supervisor's `_unkeep`),
    nor its hold on a Lie Detector's pass dialog not seen gone (the marker's `dialog`, kept apart from any park: the
    audit of run J; "its dialog alone", no park wanted, dropped all the same), said; with none by hand, both are kept
    (the Keeper's own touch, the player's stop, isn't one). The review of S1X-quit found that park kept, and the next
    start on the same game and map making it."""
    from gamelab.agent import ctl
    agent, events, clock = _running(monkeypatch, tmp_path)
    wanted = None if kept == "its dialog alone" else {
        "why": "`ctl stop --quit` with no hunt running (the game isn't in front)", "urgent": False, "t": 9.0,
        "by": "ctl stop --quit", "game": [4040, 7]}
    dialog = marker.dialog((4040, 7))

    def controller_end(why):  # (the Supervisor's loop's end: its marker written, what it keeps for the next start)
        events.append("controller.shutdown")
        marker.update(wanted=wanted, dialog=dialog)
        if when == "its controller's end":
            ctl.stop_here()  # (`stop-player` as the agent shuts down)
    agent.controller = SimpleNamespace(shutdown=controller_end)
    if when == "its control pipe closed":
        monkeypatch.setattr(agent, "_pages_out", lambda timeout: ctl.stop_here())
    agent.shutdown("ctl stop --quit")
    record = marker.read()
    assert record["clean"] is True and events[-1] == "mutex closed"
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    said = ("agent: lab/STOP touched by hand as it shut down (a hard stop): no park kept for its next start, nor its "
            "hold on a Lie Detector's pass dialog")
    if when is None:
        assert (record["wanted"], record["dialog"]) == (wanted, dialog) and said not in log
        assert events.count("STOP") == 1
    else:
        assert record["wanted"] is None and record["dialog"] is None and said in log and events.count("STOP") == 2


def test_shutdown_with_the_alarm_up_cuts_nothing(monkeypatch, tmp_path):
    agent, events, clock = _running(monkeypatch, tmp_path, alarm=True)
    agent.shutdown("Ctrl+C")
    assert "cut_running" not in events and events[:4] == ["controller.shutdown", "join", "STOP", "player wait"]


@pytest.mark.parametrize("fast", [False, True], ids=["Ctrl+C", "Windows' session end"])
def test_the_shutdown_with_the_lie_detectors_alarm_up_says_in_its_log_that_it_stays_up(monkeypatch, tmp_path, fast):
    """The owner's answer 1 of 2026-11-24: the agent ending with the Lie Detector's alarm up (Ctrl+C; Windows' session
    end, its fast shutdown; the console's close, `ctl stop --now --quit` or a quit whose halt won't clear by itself
    alike) says so plainly in lab/agent.log as its shutdown starts, before its player's stop: the alarm stays up (its
    key player stops with the agent: nothing clears it then) and the next start halts on it till `clear-alarm`
    (agent.supervisor.ALARM_STAYS). With the alarm down, nothing of it. The review of ce2e65da found that line
    untested: the shutdown's step that says it taken out, no test failed."""
    import json

    from gamelab.agent.supervisor import ALARM_STAYS
    line = f"agent: it ends with the Lie Detector's alarm up: {ALARM_STAYS}"
    why = "Windows' session is ending" if fast else "Ctrl+C"
    for up in (True, False):
        paths.AGENT_LOG.unlink(missing_ok=True)
        if up:
            paths.ALARM.write_text(json.dumps({"reason": "lie_detector", "forms": ["mini-game"]}), encoding="utf-8")
        else:
            paths.ALARM.unlink(missing_ok=True)
        agent, events, clock = _running(monkeypatch, tmp_path, alarm=up)
        agent.shutdown(why, fast=fast)
        log = [entry.split(" ", 2)[2] for entry in paths.AGENT_LOG.read_text(encoding="utf-8").splitlines()]
        start = log.index(f"agent stopping: {why}" + (" (fast)" if fast else ""))
        assert log[-1] == "agent stopped" and "STOP" in events, (up, log)  # (its whole shutdown: the player stopped)
        if up:
            assert log[start + 1] == line and log.count(line) == 1, log
        else:
            assert not [entry for entry in log if "Lie Detector" in entry], log


def test_a_player_that_doesnt_stop_is_job_killed_and_its_keys_released(monkeypatch, tmp_path):
    agent, events, clock = _running(monkeypatch, tmp_path, player_stops=False)
    player = agent.spawns.last("player")
    start = clock.t
    agent.shutdown("ctl stop --quit")
    assert ("terminate", "player", player.proc.pid, threading.current_thread().name) in agent.spawns.events
    assert agent.released and agent.released[0] - start >= main.PLAYER_STOP_S  # (after its 35 s, then killed)
    assert events.index("release") < events.index("viewer terminate")


def _main_loop(monkeypatch, agent) -> list:
    """Agent.run as the agent's main thread runs it, its start done already (`_running`'s) and no console handler; the
    Keeper's calls kept with the thread each came on."""
    monkeypatch.setattr(agent, "startup", lambda: None)
    monkeypatch.setattr(agent, "_console_handler", lambda: None)
    calls = []
    for name in ("tick", "stop_player", "stop_viewer", "stop_perceive", "close"):
        real = getattr(agent.keeper, name)

        def kept(*a, _real=real, _name=name, **k):
            calls.append((_name, threading.current_thread().name))
            return _real(*a, **k)
        setattr(agent.keeper, name, kept)
    return calls


def _ended_by_now(agent, go: threading.Event, *threads: threading.Thread) -> None:
    """(a test's `finally`) The agent's stand-in threads ended before the test's teardown puts the real paths back
    (conftest's redirects and write guards, and the test's own patches): one left running would go on seconds later on
    the real lab (its crash marker and agent.log written, lab/STOP touched, the inbox's plans cut) and close or set
    handles of the worker's own by the fakes' values. So, whatever failed: what it waits on let go of (`go`), the
    agent's end asked, and each thread started joined."""
    go.set()
    agent.request_stop("the test's end")
    for thread in threads:
        if thread.ident is not None:  # (started)
            thread.join(15.0)


def test_end_session_shutdown_fits_4_seconds(monkeypatch, tmp_path):
    """Windows' session ending (WM_ENDSESSION gives about 5 s): the desktop's thread asks the main thread for the fast
    shutdown and waits for it inside WM_ENDSESSION (the main thread alone changes the children); its waits, a
    controller that never ends, a player that never stops and a perceive that ignores its event included, fit
    END_SESSION_S."""
    agent, events, clock = _running(monkeypatch, tmp_path, player_stops=False, perceive_stops=False,
                                    controller_ends=False)
    agent._threads["agent-desktop"].ended = False
    calls = _main_loop(monkeypatch, agent)
    start = clock.t
    desktop_thread = threading.Thread(target=agent._end_session, name="agent-desktop", daemon=True)
    desktop_thread.start()
    try:
        assert agent._stop.wait(5.0) and calls == [] and not agent._done.is_set()  # (asked: nothing done on it)
        assert agent.run() == 0  # (the main thread: its loop ends, then its fast shutdown)
    finally:  # (its thread ended before the test's teardown, whatever failed: see _ended_by_now)
        desktop_thread.join(5.0)
    assert not desktop_thread.is_alive()  # (WM_ENDSESSION answered once the shutdown was over)
    assert clock.t - start <= main.END_SESSION_S == 4.0
    assert agent.released and "perceive event" in events and "perceive wait" not in events
    assert agent.keeper.children["perceive"].state == children.STOPPING  # (its Job's close kills it)
    assert events[-3:] == ["jobs closed", "marker clean", "mutex closed"]
    assert agent.stopping == "Windows' session is ending"
    assert {thread for _, thread in calls} == {threading.current_thread().name}


def test_a_session_end_during_a_tick_stops_the_player_that_tick_started(monkeypatch, tmp_path):
    """Windows' session ends while the main thread's tick restarts a player that crashed (its start in flight): the
    shutdown waits for that tick, so its stop finds the new player and stops it (here killed, as it never stops): no
    player is left running after the agent to play what its inbox still holds."""
    agent, events, clock = _running(monkeypatch, tmp_path)
    calls = _main_loop(monkeypatch, agent)
    first = agent.spawns.last("player")
    first.proc.poll = lambda: 1  # (crashed: the next tick starts another at once)
    in_spawn, go, spawn = threading.Event(), threading.Event(), agent.keeper.spawn

    def slow_spawn(*args):
        in_spawn.set()
        go.wait(5.0)
        return spawn(*args)
    agent.keeper.spawn = slow_spawn
    main_thread = threading.Thread(target=agent.run, name="MainThread-stand-in", daemon=True)
    desktop_thread = threading.Thread(target=agent._end_session, name="agent-desktop", daemon=True)
    main_thread.start()
    try:
        assert in_spawn.wait(5.0)
        desktop_thread.start()
        assert agent._stop.wait(5.0) and agent.stopping is None  # (asked; its shutdown waits for the tick)
    finally:
        _ended_by_now(agent, go, main_thread, desktop_thread)
    assert not main_thread.is_alive() and not desktop_thread.is_alive() and agent._done.is_set()
    second = agent.spawns.last("player")
    assert second is not first and second.proc.code is not None  # (stopped by the shutdown: killed past its wait)
    assert ("terminate", "player", second.proc.pid, "MainThread-stand-in") in agent.spawns.events
    assert agent.keeper.children["player"].proc is None and "STOP" in events
    assert {thread for _, thread in calls} == {"MainThread-stand-in"}


# --- lab/settings.toml gone bad while it runs -------------------------------------------------------------------------

def _version(text: str, n: int) -> None:
    """lab/settings.toml (conftest's: the test's own) as `text`, its version `n`: its modification time set n s on from
    the others' (two saves of one size within one tick of the file system's clock read as one version), on a file of
    its own put in place whole (os.replace: a look between its write and its time set would have seen two versions),
    tried again while a reader has the file open (as gamelab.settings._write)."""
    tmp = paths.SETTINGS.with_name(paths.SETTINGS.name + ".test.tmp")
    tmp.write_text(text, encoding="utf-8")
    ns = 1_700_000_000_000_000_000 + n * 1_000_000_000
    os.utime(tmp, ns=(ns, ns))
    end = time.monotonic() + 2.0
    while True:
        try:
            os.replace(tmp, paths.SETTINGS)
            return
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.005)


def _gone() -> None:
    """lab/settings.toml (conftest's) deleted, tried again while a reader has the file open (Windows refuses it so)."""
    end = time.monotonic() + 2.0
    while True:
        try:
            paths.SETTINGS.unlink()
            return
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.005)


def _waited(done, timeout: float = 5.0) -> bool:
    """Whether `done()` came true within `timeout` s (looked at every 10 ms)."""
    end = time.monotonic() + timeout
    while not done():
        if time.monotonic() >= end:
            return False
        time.sleep(0.01)
    return True


def _line(text: str, start: str) -> int:
    """The number of `text`'s first line that starts with `start` (TOML's, from 1)."""
    return next(i for i, line in enumerate(text.splitlines(), 1) if line.startswith(start))


KEPT = "your change isn't applied (the settings read before are kept)"


def test_a_settings_file_gone_bad_while_the_agent_runs_is_paged_on_the_pc_at_once_once_a_version(monkeypatch,
                                                                                                    tmp_path):
    """The owner's answer 4 of 2026-11-23 ("I would do C": the last good values kept as now, plus a PC alert as soon as
    the file breaks, "lab/settings.toml is broken at line 29: your change isn't applied"). The audit of S1 found a hand
    edit that broke lab/settings.toml while the agent ran said once in lab/agent.log alone, whichever reader read it
    first, the agent going on with the settings read before. Its main loop (Agent.run on a thread standing in for its
    main thread, its Keeper real) looks at the file at each tick (settings.Watch): a version that can't be taken is
    paged on the PC within a tick, on its notifier's own thread (control.alarm.page, faked here: its beeps and a toast
    that takes no focus), whatever [alerts] says (pc on none of its kinds in the last good file), with what's wrong
    (the line and column where TOML gives them, the table and key of a value it can't hold) and that the change isn't
    applied, every reader keeping the settings read before; once a version (the looks after it, and a reader's read,
    page nothing more), and each new bad version paged again; mended, said in lab/agent.log; deleted, said as gone,
    the defaults taken, and a bad version after it paged with the defaults kept (the review of S1X-settings found
    neither tried). Nothing else is sent: no window brought forward, no key, no click or pointer move, nothing through
    the controller's pages."""
    pages, sent, looks = [], [], []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append((title, text, threading.current_thread().name)))
    for module, names in ((window, ("bring_to_front", "come_to_front", "move_cursor")),
                          (win32, ("send_key", "send_mouse_button", "send_mouse_move"))):
        for name in names:
            monkeypatch.setattr(module, name, lambda *a, _name=name, **k: sent.append(_name))
    quiet = settings.Alerts(lie_detector=("phone", "text"), safety_stop=("phone",), hunt_stop=(), key_check=(),
                            stat_window=(), pet_food=(), resolution=("phone",))
    good = settings.template(dataclasses.replace(settings.DEFAULT, alerts=quiet))
    _version(good, 1)
    last_good = settings.load()
    assert not [f.name for f in dataclasses.fields(settings.Alerts) if "pc" in last_good.alerts.to(f.name)]
    agent, events, clock = _running(monkeypatch, tmp_path)
    assert main.KEEP_S == 1.0  # (a look a second, live: a bad save paged within a second or so)
    monkeypatch.setattr(main, "KEEP_S", 0.02)
    calls = _main_loop(monkeypatch, agent)

    def ticks() -> int:
        return sum(1 for c in calls if c[0] == "tick")
    real_look = agent._settings.look

    def look():  # (each look kept with the Keeper's ticks so far)
        told = real_look()
        looks.append((ticks(), told))
        return told
    agent._settings.look = look
    go = threading.Event()
    main_thread = threading.Thread(target=agent.run, name="MainThread-stand-in", daemon=True)
    main_thread.start()
    try:
        assert _waited(lambda: ticks() >= 3) and pages == []  # (the file it started with: nothing to say)
        bad = good.replace("care = true", "care = True", 1)  # (a hand edit's Python capital: not TOML)
        _version(bad, 2)
        at = ticks()  # (the Keeper's ticks once it's saved: the next look tells it)
        assert _waited(lambda: len(pages) == 1)
        assert pages[0] == (main.SETTINGS_BROKEN, f"not TOML (Invalid value (at line {_line(bad, 'care = ')}, column "
                                                  f"8)): {KEPT}", "gamelab-notifier")
        assert main.SETTINGS_BROKEN == "MapleStory: lab/settings.toml is broken"
        assert next(t for t, told in looks if told is not None) <= at + 1  # (told at the look after the save)
        assert settings.current() == last_good  # (every reader: the settings read before)
        seen = ticks()
        assert _waited(lambda: ticks() >= seen + 5) and len(pages) == 1  # (the same version: once)
        bad = good.replace('mode = "on"', "mode = on", 1)  # (a word not in quotes: another version)
        _version(bad, 3)
        assert _waited(lambda: len(pages) == 2)
        assert pages[1][1] == f"not TOML (Invalid value (at line {_line(bad, 'mode = ')}, column 8)): {KEPT}"
        _version(good.replace('mode = "on"', 'mode = "of"', 1), 4)  # (TOML, but a value it can't hold)
        assert _waited(lambda: len(pages) == 3)
        assert pages[2][1] == f"[guard] mode must be one of on | alert | off, got \"of\": {KEPT}"
        _version(good.replace('mode = "on"', 'mode = "alert"', 1), 5)  # mended
        assert _waited(lambda: "reads well again" in paths.AGENT_LOG.read_text(encoding="utf-8"))
        assert settings.current().guard.mode == "alert" and len(pages) == 3
        _version(good.replace("care = true", 'care = "yes"', 1), 6)  # (bad again)
        assert _waited(lambda: len(pages) == 4)
        assert pages[3][1] == f"[pet] care must be true or false, got \"yes\": {KEPT}"
        _gone()  # (deleted: the defaults taken, said as gone, not as mended)
        assert _waited(lambda: "is gone" in paths.AGENT_LOG.read_text(encoding="utf-8"))
        assert settings.current() is settings.DEFAULT and len(pages) == 4
        _version(bad, 7)  # (bad once it's gone: the defaults kept, not the settings read before it went)
        assert _waited(lambda: len(pages) == 5)
        assert pages[4][1] == (f"not TOML (Invalid value (at line {_line(bad, 'mode = ')}, column 8)): your change "
                               "isn't applied (the defaults are kept)")
        assert settings.current() is settings.DEFAULT
    finally:  # (its thread ended before the test's teardown, whatever failed: see _ended_by_now)
        _ended_by_now(agent, go, main_thread)
    assert not main_thread.is_alive() and sent == [] and len(looks) == ticks()  # (a look at every tick)
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    said = [line.split(" ", 2)[2] for line in log.splitlines() if " settings: " in line]
    assert said == [f"settings: {paths.SETTINGS}: not TOML (Invalid value (at line {_line(good, 'care = ')}, column 8))"
                    f": {KEPT}: paged on the PC",
                    f"settings: {paths.SETTINGS}: not TOML (Invalid value (at line {_line(good, 'mode = ')}, column 8))"
                    f": {KEPT}: paged on the PC",
                    f"settings: {paths.SETTINGS}: [guard] mode must be one of on | alert | off, got \"of\": {KEPT}: "
                    "paged on the PC",
                    "settings: lab/settings.toml reads well again: what it says is taken",
                    f"settings: {paths.SETTINGS}: [pet] care must be true or false, got \"yes\": {KEPT}: paged on the "
                    "PC",
                    "settings: lab/settings.toml is gone: the defaults taken",
                    f"settings: {paths.SETTINGS}: not TOML (Invalid value (at line {_line(good, 'mode = ')}, column 8))"
                    ": your change isn't applied (the defaults are kept): paged on the PC"]
    assert "agent: page:" not in log  # (none through the controller: its notifier's channels are [alerts]'s)


def test_a_settings_file_gone_bad_idle_or_hunting_is_paged_within_a_tick(monkeypatch):
    """The same, whatever the agent does: the real Supervisor's loop on test_supervisor's world (its time moving as the
    loop sleeps), the agent's look ticked at each second of that clock as its main loop ticks it (as
    test_agent_control's hard-stop rig ticks the Keeper), its PC page sent there. A bad save while the agent is IDLE,
    and one while it hunts (a session's segment running, the loop's thread inside it, nothing of the settings read
    there), are each paged once, at the next tick; the file mended between them, nothing paged; another reader's read
    of a bad version (a guard's pass, a page's channels) pages nothing more. The Supervisor's own pages (its
    notifier's, by [alerts]) carry none of it."""
    from test_supervisor import World, _agent, _grinds, _moves, _run

    from gamelab.agent.session import HuntPolicy
    _grinds(monkeypatch, world := World())
    _moves(monkeypatch, world)
    sup = _agent(world)
    pages = []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append((round(world.t, 2), sup.state.value, text)))
    agent = main.Agent(_args("run", "--foreground"), Parts())
    agent.controller = host.SupervisorController(sup, settings.current, log=lambda line: None)
    good = settings.template()
    _version(good, 1)

    def look():  # (the main loop's, its page sent before the world goes on)
        agent._settings_look()
        assert agent._pc.flush(5.0)
    for t in range(1001, 1100):
        world.at(t + 0.5, look)
    bad = good.replace("care = true", "care = True", 1)
    world.at(1010.2, lambda: _version(bad, 2))
    world.at(1012.2, settings.current)  # (a reader's read of the same version, after the look)
    world.at(1020.2, lambda: _version(good, 3))
    world.at(1050.2, lambda: _version(good.replace('mode = "on"', "mode = on", 1), 4))
    world.at(1050.3, settings.current)  # (a reader's read of it first: said on its console, stderr)
    _run(sup, world, 1100.0, [(1030.0, Hunt(HuntPolicy(0, 1.0)))])
    line = _line(good, "care = ")
    assert pages == [(1010.5, "idle", f"not TOML (Invalid value (at line {line}, column 8)): {KEPT}"),
                     (1050.5, "hunting", f"not TOML (Invalid value (at line {_line(good, 'mode = ')}, column 8)): "
                                         f"{KEPT}")]
    assert sup.sessions and not [p for p in world.pages if "settings" in p[1] + p[2]]


def test_a_look_at_the_settings_that_fails_is_said_once_and_the_agent_goes_on(monkeypatch, tmp_path):
    """Its look at lab/settings.toml runs in its main loop, beside the Keeper's tick: one that fails (raises) is said
    once a kind in lab/agent.log, and the loop goes on ticking the Keeper (an exception out of it would have ended the
    agent: its loop's `finally` is its shutdown)."""
    agent, events, clock = _running(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "KEEP_S", 0.02)
    calls = _main_loop(monkeypatch, agent)

    def broken():
        raise OSError("the disk")
    agent._settings.look = broken
    go = threading.Event()
    main_thread = threading.Thread(target=agent.run, name="MainThread-stand-in", daemon=True)
    main_thread.start()
    try:
        assert _waited(lambda: sum(1 for c in calls if c[0] == "tick") >= 5) and agent.stopping is None
    finally:  # (its thread ended before the test's teardown, whatever failed: see _ended_by_now)
        _ended_by_now(agent, go, main_thread)
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert log.count("agent: its look at lab/settings.toml failed: Traceback") == 1 and "OSError: the disk" in log
    assert "agent stopping: the test's end" in log  # (ended by the test, not by the failed looks)


def test_the_shutdown_waits_for_its_pc_page_of_a_settings_file_gone_bad(monkeypatch, tmp_path):
    """Its own PC page (`_pc`: lab/settings.toml gone bad) let go before the process ends, as its controller's pages
    are (`_pages_out`), after the marker's clean write and before its mutex is let go of: its beeps take about 1.2 s
    (control.alarm.page, slow here), on a daemon thread that dies with the process. A fast shutdown waits for none."""
    for n, fast in enumerate((False, True)):
        held = {}

        def beeps(title, text, held=held):
            time.sleep(0.4)
            held["events"].append("pc paged")
        monkeypatch.setattr(alarm, "page", beeps)
        agent, events, clock = _running(monkeypatch, tmp_path)
        held["events"] = events
        _version(settings.template().replace("care = true", "care = True", 1), n + 1)
        agent._settings_look()
        try:
            agent.shutdown("Windows' session is ending" if fast else "ctl stop --quit", fast=fast)
            if not fast:
                assert events.index("marker clean") < events.index("pc paged") < events.index("mutex closed")
            else:
                assert "pc paged" not in events and events[-1] == "mutex closed"
        finally:  # (its page's thread over before the test's teardown)
            assert agent._pc.flush(5.0)


def test_a_value_it_cant_hold_is_paged_whole_a_curly_quote_in_it(monkeypatch):
    """A value lab/settings.toml can't hold is repeated in the PC's page of it as the person wrote it (load's words:
    settings._shown), a smart apostrophe among it, as a word pasted from elsewhere brings ([guard] mode "alert" with
    U+2019 after it). The review of S1X-settings found that apostrophe ending the toast's single-quoted string in
    control.alarm.page's PowerShell script, whose `_ps` doubled the plain one alone: the script didn't parse and no
    notification showed (its beeps alone, the line in lab/agent.log), and a crafted value would have run what followed
    it in a child of the elevated agent. The text alarm.page is handed is load's words whole, and its toast's script
    (its start faked, test_alarm.toasts: nothing sounds, nothing runs), read as PowerShell reads it, holds the title
    and that text whole, its code what it is for plain words."""
    started, pages = toasts(monkeypatch), []

    def page(title, text):  # (the real alarm.page, what it would start kept)
        pages.append((title, text))
        REAL_PAGE(title, text)
    monkeypatch.setattr(alarm, "page", page)
    agent = main.Agent(_args("run", "--foreground"), Parts())  # (its PC's page: alarm.page as it's made)
    good = settings.template()
    _version(good, 1)
    agent._settings_look()  # (the file read well: nothing to say)
    _version(good.replace('mode = "on"', 'mode = "alert\u2019"', 1), 2)
    agent._settings_look()
    assert agent._pc.flush(5.0)
    text = f"[guard] mode must be one of on | alert | off, got \"alert\u2019\": {KEPT}"
    assert pages == [(main.SETTINGS_BROKEN, text)] and len(started) == 1
    REAL_PAGE("MapleStory", "plain words")
    (strings, code), (_, plain_code) = (powershell_read(script) for script in started)
    assert strings[1:3] == [main.SETTINGS_BROKEN, text] and len(strings) == 4 and code == plain_code
    assert f"settings: {paths.SETTINGS}: [guard] mode must be one of on | alert | off, got \"alert\u2019\": {KEPT}: " \
           "paged on the PC" in paths.AGENT_LOG.read_text(encoding="utf-8")


def test_a_key_holding_a_nul_is_paged_with_its_toast_escaped(monkeypatch):
    """A key of lab/settings.toml's [imported] holding a NUL (TOML's "\\u0000"), its note not text: load's words
    repeat that key. Run G found it repeated as it was, the PC page's toast never shown: its command line can't hold a
    NUL (subprocess.Popen's ValueError, faked here as it raises, test_alarm.toasts: nothing sounds, nothing runs), and
    control.alarm.page let that ValueError out to its notifier, which said its send failed. Each character of load's
    words that isn't printable is escaped as TOML writes it (settings._printable): the page carries the key as
    "a\\u0000b", its toast started with those words whole, said in lab/agent.log as they're paged."""
    started, pages = toasts(monkeypatch), []

    def page(title, text):  # (the real alarm.page, what it would start kept)
        pages.append((title, text))
        REAL_PAGE(title, text)
    monkeypatch.setattr(alarm, "page", page)
    agent = main.Agent(_args("run", "--foreground"), Parts())  # (its PC's page: alarm.page as it's made)
    good = settings.template()
    _version(good, 1)
    agent._settings_look()  # (the file read well: nothing to say)
    _version(good + '"a\\u0000b" = 1\n', 2)  # (under [imported], the file's last table)
    agent._settings_look()
    assert agent._pc.flush(5.0)
    text = f"[imported] a\\u0000b must be text (where a value came from), got 1: {KEPT}"
    assert pages == [(main.SETTINGS_BROKEN, text)] and len(started) == 1 and "\0" not in started[0]
    assert powershell_read(started[0])[0][1:3] == [main.SETTINGS_BROKEN, text]
    assert f"settings: {paths.SETTINGS}: [imported] a\\u0000b must be text (where a value came from), got 1: {KEPT}: " \
           "paged on the PC" in paths.AGENT_LOG.read_text(encoding="utf-8")


def test_a_settings_page_whose_toast_cant_start_is_said_in_the_agents_log(monkeypatch):
    """The agent's own PC page of a lab/settings.toml gone bad (`_pc`, control.alarm.page as the agent is made): a toast
    its PowerShell can't be started for (Windows refusing it: OSError, faked) is said in lab/agent.log by page's words,
    the beeps made, the page counted as sent (its pages all out). The review of 89a66f76 found it caught in page and
    said nowhere."""
    toasts(monkeypatch)

    def refused(argv, **kw):
        raise OSError("[WinError 1260] This program is blocked by group policy")
    monkeypatch.setattr(alarm.subprocess, "Popen", refused)  # (toasts' stand-in for subprocess)
    monkeypatch.setattr(alarm, "page", REAL_PAGE)
    agent = main.Agent(_args("run", "--foreground"), Parts())  # (its PC's page: alarm.page as it's made)
    good = settings.template()
    _version(good, 1)
    agent._settings_look()  # (the file read well: nothing to say)
    _version(good + '"a" = 1\n', 2)  # (under [imported], the file's last table: not text)
    agent._settings_look()
    assert agent._pc.flush(5.0)
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert ("page: the PC's toast not shown (OSError: [WinError 1260] This program is blocked by group policy): "
            f"{main.SETTINGS_BROKEN}") in log
    assert "settings: " in log and ": paged on the PC" in log


def test_a_long_value_it_cant_hold_is_cut_in_the_page_so_its_toast_shows(monkeypatch):
    """A value lab/settings.toml can't hold is repeated in load's words as written (settings._shown), and the PC's
    page of it puts them in its toast's command line (control.alarm.page: `powershell -Command <script>`), which
    Windows refuses past 32,767 characters, unseen (alarm.page swallows the OSError, the log saying "paged on the
    PC"). The review of S1X-settings found a value of about 33,000 characters giving the beeps and no toast. The page
    says what's wrong in SETTINGS_SAID_MAX characters at most, cut there ("\u2026"), its toast's command line short of
    that limit by far, with its title and that text whole in the script; lab/agent.log has the words whole."""
    started, pages = toasts(monkeypatch), []

    def page(title, text):  # (the real alarm.page, what it would start kept)
        pages.append((title, text))
        REAL_PAGE(title, text)
    monkeypatch.setattr(alarm, "page", page)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    good = settings.template()
    _version(good, 1)
    agent._settings_look()
    long = "alert" + "\u2019x" * 16500  # (33,005 characters, a curly quote in every other one: each doubled)
    _version(good.replace('mode = "on"', f'mode = "{long}"', 1), 2)
    agent._settings_look()
    assert agent._pc.flush(5.0) and len(pages) == 1 and len(started) == 1
    what = f"[guard] mode must be one of on | alert | off, got \"{long}\""
    said = what[:main.SETTINGS_SAID_MAX - 1] + "\u2026"
    assert pages[0] == (main.SETTINGS_BROKEN, f"{said}: {KEPT}") and len(said) == main.SETTINGS_SAID_MAX
    argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", started[0]]
    assert len(subprocess.list2cmdline(argv)) < 2_000  # (Windows' limit: 32,767)
    assert powershell_read(started[0])[0][1:3] == [main.SETTINGS_BROKEN, f"{said}: {KEPT}"]
    assert f"settings: {paths.SETTINGS}: {what}: {KEPT}: paged on the PC" in paths.AGENT_LOG.read_text(
        encoding="utf-8")


@pytest.mark.parametrize("value, what", [
    ("1" + "0" * 309, "[hunt] minutes is too large: a whole number of 310 digits"),
    ("1" * 5000, "not TOML (Exceeds the limit (4300 digits) for integer string conversion: value has 5000 digits)"),
    ("[" * 600, "not TOML (nested too deep to read: maximum recursion depth exceeded"),
], ids=["past a float's range", "past 4,300 digits", "nested too deep"])
def test_a_hand_edit_whose_reading_raised_is_paged_once_and_refuses_the_restart(monkeypatch, capsys, value, what):
    """A hand edit of lab/settings.toml whose reading raised past settings.load, not as a SettingsError (a stuck key or
    a pasted number as [hunt] minutes: OverflowError, ValueError, RecursionError). The review of S1X-audit found the
    agent's look at the file failing (a traceback in lab/agent.log, nothing paged: the owner's answer 4 of 2026-11-23
    lost) and `run --restart` with an agent running dying on that traceback, or saying "error: maximum recursion depth
    exceeded" (1), never refused with 2 as the `--restart` help says. It's a SettingsError as any now: paged on the PC
    once with what's wrong, the settings read before kept ([guard] mode off here), said in lab/agent.log, and `run
    --restart` refused at once (2), nothing asked of the agent running."""
    from gamelab.agent import ctl
    pages = []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append((title, text)))
    agent = main.Agent(_args("run", "--foreground"), Parts())
    good = settings.template().replace('mode = "on"', 'mode = "off"', 1)
    _version(good, 1)
    agent._settings_look()  # (the file read well: nothing to say)
    _version(good.replace("minutes = 0", f"minutes = {value}", 1), 2)
    agent._settings_look()
    agent._settings_look()  # (the same version: nothing more)
    with pytest.raises(settings.SettingsError) as e:  # (load's words: the file, then what's wrong)
        settings.load()
    wrong = str(e.value).removeprefix(f"{paths.SETTINGS}: ")
    assert wrong.startswith(what) and len(wrong) < main.SETTINGS_SAID_MAX
    assert agent._pc.flush(5.0) and pages == [(main.SETTINGS_BROKEN, f"{wrong}: {KEPT}")]
    assert settings.current().guard.mode == "off"  # (the settings read before)
    log = paths.AGENT_LOG.read_text(encoding="utf-8")
    assert "its look at lab/settings.toml failed" not in log
    assert f"settings: {paths.SETTINGS}: {wrong}: {KEPT}: paged on the PC" in log
    asked = []
    monkeypatch.delenv(character.ENV, raising=False)
    monkeypatch.setattr("maplehelper.win32.enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(cli, "_MainParts", Parts)
    monkeypatch.setattr(ctl, "request", lambda verb, args=None, *a, **k: asked.append((verb, args)))
    monkeypatch.setattr(winsec, "agent_running", lambda: True)  # (an agent runs: kept)
    capsys.readouterr()  # (its look's lines so far)
    assert cli.main(["run", "--restart"]) == 2 and asked == []
    assert capsys.readouterr().out == (f"error: {paths.SETTINGS}: {wrong}: the agent running isn't stopped (mend "
                                       "lab/settings.toml first)\n")


# --- the keys it lets go of -----------------------------------------------------------------------------------------

def test_release_held_lets_go_only_of_keys_windows_says_are_down():
    """release_held sends a key-up for each of the player's keys and buttons Windows says is down, and says which it let
    go of (keys.Released: the names), which Windows refused (`failed`: said, the rest sent all the same), and whether
    Windows could tell which were down (`read`: the desktop that takes input the user's; off it, the PC locked or a UAC
    prompt up, GetAsyncKeyState says none is, said; not known counts as not), `whole` only with every one let go of and
    read (the review of 2a30a90b: a start marked a dead agent's keys handled whatever this managed)."""
    held = {Key("left", 0x25, True), Key("alt", 0xA4, False)}
    keymap = {k.name: k for k in (Key("left", 0x25, True), Key("alt", 0xA4, False), Key("a", 0x41, False))}
    down, sent, said = {0x25, 0xA4, 0x02}, [], []

    def send_key(key, is_down):
        if key.name == "alt":
            raise OSError("SendInput refused")
        sent.append((key.name, is_down))
    released = keys.release_held(said.append, keys=keymap, down=lambda vk: vk in down, send_key=send_key,
                                 send_button=lambda name, is_down: sent.append((name, is_down)), locked=lambda: False)
    assert released == ["left", "rbutton"] and sent == [("left", False), ("rbutton", False)]
    assert said == ["keys: alt not let go of (OSError: SendInput refused)", "keys: let go of left, rbutton"]
    assert (released.failed, released.read, released.whole) == (["alt"], True, False)
    assert held  # (Key is hashable: the player's allowance's own)
    # All of them let go of, read on the user's desktop: whole; none down, whole too.
    for down in ({0x25, 0x02}, set()):
        del said[:]
        got = keys.release_held(said.append, keys=keymap, down=lambda vk: vk in down, send_key=lambda k, d: None,
                                send_button=lambda n, d: None, locked=lambda: False)
        assert got.whole and got.failed == [] and got == (["left", "rbutton"] if down else [])
        assert said == ["keys: let go of left, rbutton" if down else "keys: let go of nothing (none was down)"]
    # Off the user's desktop (locked), or that not known (None, or OSError): not read, said, not whole, whatever was
    # sent (GetAsyncKeyState says every key is up there).
    def unknown():
        raise OSError("the input desktop not opened")
    for locked in (lambda: True, lambda: None, unknown):
        del said[:]
        got = keys.release_held(said.append, keys=keymap, down=lambda vk: False, send_key=lambda k, d: None,
                                send_button=lambda n, d: None, locked=locked)
        assert got == [] and not got.read and not got.whole
        assert said == ["keys: let go of nothing: which were down isn't known (the desktop that takes input isn't the "
                        "user's, or can't be told: the PC locked or a UAC prompt up, where Windows says none is)"]
    # By default, the player's whole allowance: every key config.toml can name, and both buttons.
    asked = []
    keys.release_held(lambda line: None, down=lambda vk: asked.append(vk) or False, locked=lambda: False)
    assert {0x01, 0x02, 0x25, 0xA4, 0x41} <= set(asked)
    # The input desktop asked before the reads and again after the key-ups, the user's both times (the review of
    # S1X-quit): a lock that ended between them had the reads off it, where every key reads up (none sent, nothing
    # failed), and one that came between them, the key-ups refused or lost: neither is read, nor whole.
    for answers in ((True, False), (False, True)):
        told = iter(answers)
        got = keys.release_held(lambda line: None, keys=keymap, down=lambda vk: False, send_key=lambda k, d: None,
                                send_button=lambda n, d: None, locked=lambda told=told: next(told))
        assert got == [] and not got.read and not got.whole, answers


def test_release_held_lets_go_of_the_keys_whatever_the_desktops_read_raises():
    """The input desktop's read (`locked`: window.desktop_locked), asked before the reads and again after the key-ups,
    keeps no key-up from going, whatever it raises: not known, counted as not the user's (not read, not whole: a dead
    agent's keys tried again by the next start), said. The review of S1X-start-ld found a raise other than OSError (a
    ctypes ArgumentError, say) stopping the release before its first key-up, a dead player's key left down."""
    keymap = {"left": Key("left", 0x25, True)}
    for error in (RuntimeError("the desktop's read failed"), ctypes.ArgumentError("argument 1"), OSError("not opened")):
        sent, said = [], []

        def locked(error=error):
            raise error
        got = keys.release_held(said.append, keys=keymap, down=lambda vk: vk in (0x25, 0x01, 0x02),
                                send_key=lambda key, down: sent.append((key.name, down)),
                                send_button=lambda name, down: sent.append((name, down)), locked=locked)
        assert sent == [("left", False), ("lbutton", False), ("rbutton", False)], error
        assert got == ["left", "lbutton", "rbutton"] and not got.read and not got.whole
        assert said == ["keys: let go of left, lbutton, rbutton: which were down isn't known (the desktop that takes "
                        "input isn't the user's, or can't be told: the PC locked or a UAC prompt up, where Windows "
                        "says none is)"]


def test_release_held_with_its_defaults_meets_the_conftest_refusal(monkeypatch):
    """Each sender is looked up as release_held is called, never bound at import: with its defaults it meets
    tests/conftest.py's refusals, and nothing real is read or sent, nor the input desktop asked (first, before the
    reads: the review of S1X-quit; its refusal, as anything that read raises, counted as not known, never in the way
    of a key-up: the review of S1X-start-ld)."""
    refusal, met = window.desktop_locked, []  # (conftest's)
    with pytest.raises(AssertionError, match="gamelab.window.desktop_locked"):
        refusal()
    monkeypatch.setattr(window, "desktop_locked", lambda: met.append(True) or refusal())
    with pytest.raises(AssertionError, match="gamelab.agent.keys.async_down"):
        keys.release_held()
    assert met == [True]  # (asked first, before the reads: refused, not known)
    on_it = {"locked": lambda: False}  # (the user's desktop: its reads next)
    with pytest.raises(AssertionError, match="gamelab.agent.keys.async_down"):
        keys.release_held(**on_it)
    with pytest.raises(AssertionError, match="maplehelper.win32.send_key"):
        keys.release_held(down=lambda vk: True, **on_it)
    with pytest.raises(AssertionError, match="maplehelper.win32.send_mouse_button"):
        keys.release_held(keys={}, down=lambda vk: True, **on_it)
    got = keys.release_held(lambda line: None, keys={}, down=lambda vk: False)
    assert got == [] and not got.read and not got.whole and met == [True] * 3  # (before the reads and after)


def test_the_agents_priority_and_console_handler_meet_the_conftest_refusal(monkeypatch):
    """The process-wide calls on the agent's start's path, its priority set (main.normal_priority: SetPriorityClass,
    Agent._startup's) and a console control handler (Agent._console_handler: SetConsoleCtrlHandler, its ctypes callback
    freed with the Agent, Agent.run's), meet tests/conftest.py's refusals, looked up as they're called: kernel32 is
    never asked (a stand-in as agent.main loads it here, should a refusal be missing: never the process's own ctypes,
    whose kernel32 another module keeps, winsec's). An Agent.run that meets one shuts the agent down all the same: none
    of its threads outlives the test."""
    asked = []

    class Kernel32:
        def __getattr__(self, name):
            return lambda *a: asked.append(name) or 0
    monkeypatch.setattr(main, "ctypes", SimpleNamespace(WinDLL=lambda *a, **k: Kernel32()))
    with pytest.raises(AssertionError, match="gamelab.agent.main.normal_priority"):
        main.normal_priority(lambda line: None)
    with pytest.raises(AssertionError, match="gamelab.agent.main.Agent._console_handler"):
        main.Agent(_args("run", "--foreground"), Parts())._console_handler()
    events = []
    _startable(monkeypatch, events)  # (its priority's stand-in: its start goes through)
    agent = main.Agent(_args("run", "--foreground"), Parts())
    try:
        with pytest.raises(AssertionError, match="gamelab.agent.main.Agent._console_handler"):
            agent.run()
        assert agent._done.is_set() and not winsec.agent_running() and "jobs closed" in events
        assert all(not thread.is_alive() for thread in agent._threads.values())
    finally:
        agent.shutdown("the test's end")  # (once: over already, unless the run left it started)
    assert asked == []


# --- its controller ---------------------------------------------------------------------------------------------

def test_the_controller_is_the_supervisors_and_reaches_the_agents_perceive_alone(monkeypatch):
    from gamelab.agent import build
    built, stacks, lines, viewers = [], [], [], []
    monkeypatch.setattr(build, "hunter_for", lambda policy, parts, **kw: built.append((policy, kw)) or "hunter")
    monkeypatch.setattr(build, "hunt_stack", lambda policy, parts, log=None, **kw: stacks.append((policy, kw)))
    monkeypatch.setattr(service, "ServiceClient", lambda name, **kw: viewers.append((name, kw)) or SimpleNamespace())
    port = SimpleNamespace(pid=lambda name: {"perceive": 4321}.get(name))
    parts = Parts()
    read = host.guard_over(lambda: settings.DEFAULT, "off")
    assert read().guard.mode == "off" and host.guard_over(read, None) is read  # (`run --guard`: this run alone)
    ctl = host.build_controller(port, read, _args("run", "--map", "10002073", "--hunt", "30"), parts,
                                previous={"pid": 1, "clean": True}, log=lines.append)
    sup = ctl.supervisor
    assert sup.agent and sup.map_id == 10002073 and sup.previous == {"pid": 1, "clean": True} and sup.settings is read
    assert parts.fixer is window_size.FIXER and sup.telemetry is not None
    assert [type(f).__name__ for f in sup.features] == ["VitalsTap", "GuardFeature", "PetFeature", "WindowFeature"]
    assert sup.by_hand == sup.features[1].by_hand
    # The window fix's viewer (U3: her idle hunter not built at the client's size): made only once a try may come, a
    # perception client of the agent's perceive alone that doesn't act (no keys, the game never brought forward).
    assert viewers == []
    sup.features[3].viewer()
    [(name, kw)] = viewers
    assert name == host.FIT_NAME == "agent-fit" and not kw.get("acts", False)
    assert kw["ensure"] is None and kw["server_pid"]() == 4321 and kw["title"] == "MapleStory"
    # The Lie Detector's pass dialog (the owner's answer 2 of 2026-11-24's second round): read off a perception client
    # of the ports' own (LivePorts' `dialog`), made at its first look (the loop's first tick), the agent's perceive
    # alone, sending no keys; once, kept.
    viewers.clear()
    monkeypatch.setattr(service, "ServiceClient", lambda name, **kw: viewers.append((name, kw)) or SimpleNamespace(
        newest_state=lambda: None))
    assert sup.ports.dialog.look() == (None, None, None) == sup.ports.dialog.look()  # (no state yet)
    [(name, kw)] = viewers
    assert name == host.DIALOG_NAME == "agent-dialog" and not kw.get("acts", False)
    assert kw["ensure"] is None and kw["server_pid"]() == 4321 and kw["title"] == "MapleStory"
    # Her idle hunter: sends keys but doesn't hunt, a minimized game not brought back, the agent's perceive alone; her
    # pages through the agent's notifier, by [alerts] (agent.build's `page`).
    assert sup.build(10002073) == "hunter"
    policy, kw = built[-1]
    assert (policy.map, policy.name, kw["throws"], kw["restore"]) == (10002073, "agent", False, False)
    assert kw["perception_kw"]["ensure"] is None and kw["perception_kw"]["server_pid"]() == 4321
    assert kw["page"] == sup.ports.notifier.page and policy.checks is None  # (no hunt's: all on)
    # `--hunt 30`: a session asked at once, by [hunt]'s policy and [checks]; its stack on the agent's perceive alone
    # too, its pages through the agent's notifier.
    [ticket] = list(sup._queue)
    assert isinstance(ticket.cmd, Hunt)
    hunt = ticket.cmd.policy
    assert (hunt.map_id, hunt.minutes, hunt.attack, hunt.low_hp, hunt.resume, hunt.alarm_wait_s) == (
        10002073, 30.0, "choice", None, True, 600)
    assert hunt.checks == settings.DEFAULT.checks
    session = sup.session_for(hunt)
    session.build(hunt)
    assert stacks[-1][1]["perception_kw"]["ensure"] is None and stacks[-1][1]["perception_kw"]["server_pid"]() == 4321
    assert stacks[-1][1]["page"] == sup.ports.notifier.page
    # ... and its start asks the session's stop as it goes (the review of S1T-agent: a held stop sends nothing more)
    assert stacks[-1][1]["stopped"] == session.stop.stopping
    # ... and at a resume after a Lie Detector it's built afresh on the hunter before's client and eyes alone
    # (hunt_stack's `on`: no client made, no size fit, no restore, no start reads; the review of U2: the wiring had no
    # test, and a session with none fails closed, HuntSession.rebuild), its pages through the notifier still
    before = SimpleNamespace()
    session.again(hunt, before)
    assert stacks[-1] == (hunt, {"on": before, "page": sup.ports.notifier.page})
    # What the process asks of it.
    assert ctl.map_id() == 10002073 and ctl.perception_heard_at() is None
    sup.hunter = SimpleNamespace(senses=SimpleNamespace(feed=SimpleNamespace(heard=5.0)))
    assert ctl.perception_heard_at() == 5.0
    assert ctl.snapshot()["state"] == "waiting" and ctl.post(Status()).ok
    ctl.hard_stop("lab/STOP")  # (the Keeper's: posted, not waited for)
    assert sup.stopping() == "a hard stop (lab/STOP)"
    assert host.policy_of(settings.DEFAULT, None, 0) == host.policy_of(settings.DEFAULT, 0, None)
    assert host.policy_of(settings.DEFAULT, None, None).minutes is None


def test_the_idle_build_fails_on_a_minimized_game_never_waiting_on_the_controllers_thread(monkeypatch):
    """The review of C28: her idle hunter's eyes (`restore` False: gamelab.__main__._game_geometry) waited on the
    controller's thread for the person to restore a game minimized after the loop's look at it and before them, the
    loop held: no tick, no alarm read, none of its commands answered. Its `fit` (host.unminimized) fails the build then,
    before any eyes are made, its perception client closed (agent.build._close_client); tried again later
    (Supervisor's BUILD_AGAIN_S), it's built once the game is back. Here the eyes stand in for the wait."""
    from gamelab import window
    from test_agent_build import Parts as BuildParts, _fakes
    made, clients, minimized = [], [], [True]
    _fakes(monkeypatch, made)
    monkeypatch.setattr(window, "find_game", lambda title: 7)
    monkeypatch.setattr(window, "minimized", lambda hwnd: minimized[0])

    class Client(SimpleNamespace):
        def close(self):
            self.closes += 1

    class Parts(BuildParts):
        def perception(self, model, title, name, acts, throws=False, **kw):
            super().perception(model, title, name, acts, throws, **kw)
            clients.append(Client(name=name, closes=0))
            return clients[-1]

        def eyes(self, model, title, perception, restore):
            assert not minimized[0], "her idle hunter's eyes made with the game minimized: they wait for it there"
            return super().eyes(model, title, perception, restore)
    parts = Parts()
    sup = host.build_controller(SimpleNamespace(pid=lambda name: None), lambda: settings.DEFAULT, _args("run"),
                                parts, log=lambda line: None).supervisor
    from gamelab.agent.supervisor import GameAway
    with pytest.raises(GameAway, match="^the game is minimized$"):  # (a wait on the game: no BUILD_AGAIN_S back-off)
        sup.build(10002073)
    assert made == [] and [c.closes for c in clients] == [1]
    assert not any(call[0] == "eyes" for call in parts.calls if isinstance(call, tuple))
    minimized[0] = False
    assert sup.build(10002073) is made[-1] and made[-1].feed is clients[-1] and clients[-1].closes == 0


def test_the_idle_builds_eyes_never_wait_for_a_game_minimized_after_its_fit(monkeypatch):
    """The review of C28: a game minimized after her idle hunter's `fit` looked at it (host.unminimized) and before its
    eyes read the window (gamelab.__main__._game_geometry, `restore` False) held the controller's thread in the eyes'
    wait for the person to restore it (no tick, no alarm read, no command answered). The agent's parts don't wait
    (build_controller sets their `waits` False): the eyes' own look fails the build at once, GameAway (a wait on the
    game for the Supervisor: tried again once it's back), nothing slept, the game never brought back. A dev command's
    eyes (`waits` True: `hunt look`) wait as before."""
    import gamelab.__main__ as cli
    from gamelab import window
    from gamelab.agent.supervisor import GameAway
    from test_agent_build import Parts as BuildParts, _fakes
    made, slept = [], []
    _fakes(monkeypatch, made)
    looks = [False, True]  # (the fit's look, then the eyes': minimized right after the fit)
    monkeypatch.setattr(window, "find_game", lambda title: 7)
    monkeypatch.setattr(window, "minimized", lambda hwnd: looks.pop(0) if looks else False)
    monkeypatch.setattr(cli.time, "sleep", slept.append)

    class Parts(BuildParts):  # (her eyes as the agent's _MainParts makes them, by its `waits`)
        def eyes(self, model, title, perception, restore):
            super().eyes(model, title, perception, restore)
            return cli._MainParts.eyes(self, model, title, perception, restore)
    parts = Parts()
    sup = host.build_controller(SimpleNamespace(pid=lambda name: None), lambda: settings.DEFAULT, _args("run"),
                                parts, log=lambda line: None).supervisor
    assert parts.waits is False and cli._MainParts.waits is True
    with pytest.raises(GameAway, match="^the game is minimized$"):
        sup.build(10002073)
    assert slept == [] and made == [] and looks == []
    looks[:] = [True, True]  # (`hunt look`'s eyes: waited for, as ever, a look at a time till it's restored)
    monkeypatch.setattr(window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})
    assert cli._game_geometry("MapleStory").client == (1366, 768) and slept == [cli.MINIMIZED_POLL_S]
    seen = []
    monkeypatch.setattr(cli, "_eyes", lambda model, title, perception, restore: seen.append(restore) or "eyes")
    assert cli._MainParts().eyes(SimpleNamespace(id=1), "MapleStory", None, False) == "eyes" and seen == [False]


@pytest.mark.parametrize("asked", ["alert", "on"])
def test_ctl_guard_ends_run_guards_mode_over_the_settings(monkeypatch, asked):
    """`run --guard off` is this run's mode over lab/settings.toml's (host.GuardOver) until `ctl guard` sets one (the
    file's own mode too, which isn't written again): then the file's, as the Supervisor saved it, is the mode in effect,
    the one its reply and a later `ctl guard` say."""
    from gamelab.agent import build
    from gamelab.agent.supervisor import Guard
    monkeypatch.setattr(build, "hunter_for", lambda policy, parts, **kw: "hunter")
    read = host.guard_over(settings.current, "off")
    assert settings.current().guard.mode == "on" and read().guard.mode == "off"
    ctl = host.build_controller(SimpleNamespace(pid=lambda name: None), read, _args("run", "--guard", "off"), Parts(),
                                log=lambda line: None)
    assert ctl.supervisor.settings is read and ctl.post(Guard()).said == "the guard is off"  # (this run's, in effect)
    reply = ctl.post(Guard(asked))
    assert reply.ok and reply.said == f"the guard is {asked} (lab/settings.toml [guard] mode)"
    assert read().guard.mode == settings.current().guard.mode == asked
    assert ctl.post(Guard()).said == f"the guard is {asked}"


def test_with_no_controller_nothing_sends_a_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "resolve_map", lambda features, lab=None: 10000012)
    null = host.NullController(lambda line: None)
    assert null.map_id() == 10000012 and host.NullController(lambda line: None, map_id=5).map_id() == 5
    assert null.post(Status()).ok and null.post(Status()).status["state"] == "no controller"
    reply = null.post(HardStop("lab/STOP"))
    assert not reply.ok and reply.said == host.NO_CONTROLLER and null.perception_heard_at() is None
    stop = threading.Event()
    runner = threading.Thread(target=null.run, args=(stop,))
    runner.start()
    null.shutdown("the test")
    runner.join(5.0)
    assert not runner.is_alive()


# --- the desktop --------------------------------------------------------------------------------------------------

def test_the_desktop_tells_of_a_lock_the_display_and_the_sessions_end():
    told, ended = [], []
    watch = desktop.SessionWatch(told.append, lambda: ended.append(True), log=lambda line: None)
    assert watch.handle(desktop.WM_QUERYENDSESSION, 0, 0) == 1  # (yes: the agent stops itself in WM_ENDSESSION)
    assert watch.handle(desktop.WM_ENDSESSION, 0, 0) == 0 and ended == []  # (not ending after all)
    assert watch.handle(desktop.WM_ENDSESSION, 1, 0) == 0 and ended == [True]
    watch.handle(desktop.WM_WTSSESSION_CHANGE, desktop.WTS_SESSION_LOCK, 0)
    watch.handle(desktop.WM_WTSSESSION_CHANGE, desktop.WTS_SESSION_UNLOCK, 0)
    buf = ctypes.create_string_buffer(ctypes.sizeof(desktop.POWERBROADCAST_SETTING) + 4)
    setting = desktop.POWERBROADCAST_SETTING.from_buffer(buf)
    setting.PowerSetting, setting.DataLength = desktop.GUID_CONSOLE_DISPLAY_STATE, 4
    for state in (0, 1):
        ctypes.c_uint32.from_buffer(buf, desktop.POWERBROADCAST_SETTING.Data.offset).value = state
        assert watch.handle(desktop.WM_POWERBROADCAST, desktop.PBT_POWERSETTINGCHANGE, ctypes.addressof(buf)) == 1
    assert [e.kind for e in told] == ["locked", "unlocked", "display off", "display on"]
    assert watch.handle(0x0400, 0, 0) is None  # (anything else: Windows' default)


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows window")
def test_the_desktops_hidden_window_runs_until_it_is_closed(monkeypatch):
    monkeypatch.setattr(desktop, "_user32", REAL_USER32)  # (its own hidden window, no `foreground`: no hook set)
    watch = desktop.SessionWatch(lambda event: None, lambda: None, log=lambda line: None)
    thread = threading.Thread(target=watch.run, name="agent-desktop", daemon=True)
    thread.start()
    assert watch.ready.wait(5.0) and watch.hwnd
    watch.close()
    thread.join(5.0)
    assert not thread.is_alive() and watch.hwnd is None


def test_the_desktop_tells_each_foreground_change_by_its_windows_title():
    """SessionWatch._event (Windows' EVENT_SYSTEM_FOREGROUND, on the desktop thread): each change told by its window's
    title, no other event; a title that can't be read told as not known (None), said once; a teller that raises said
    once; nothing raised into Windows."""
    told, said = [], []
    watch = desktop.SessionWatch(lambda event: None, lambda: None, log=said.append, foreground=told.append)
    watch.title_of = {5: "MapleStory", 6: "Notepad"}.get
    for hwnd in (5, 6, 6, 5):
        watch._event(None, desktop.EVENT_SYSTEM_FOREGROUND, hwnd, 0, 0, 0, 0)
    watch._event(None, 0x8005, 6, 0, 0, 0, 0)  # (another event: nothing told)
    assert told == ["MapleStory", "Notepad", "Notepad", "MapleStory"]
    watch.title_of = lambda hwnd: 1 / 0
    watch._event(None, desktop.EVENT_SYSTEM_FOREGROUND, 5, 0, 0, 0, 0)
    watch._event(None, desktop.EVENT_SYSTEM_FOREGROUND, 5, 0, 0, 0, 0)
    assert told[4:] == [None, None]
    assert said == ["agent: a foreground's change not read (ZeroDivisionError: division by zero): told as not known"]
    watch.title_of = {5: "MapleStory"}.get
    watch.foreground = lambda title: 1 / 0
    watch._event(None, desktop.EVENT_SYSTEM_FOREGROUND, 5, 0, 0, 0, 0)
    watch._event(None, desktop.EVENT_SYSTEM_FOREGROUND, 5, 0, 0, 0, 0)
    assert said[1:] == ["agent: a foreground's change not told (ZeroDivisionError: division by zero)"]


def test_the_agent_tells_its_controller_whether_the_game_took_the_foreground():
    """Agent._foreground (the desktop's teller): the window now in front by its title told to the controller as the
    game's (True), another's (False) or not known (None); a NullController, or none, raises nothing."""
    agent = main.Agent(_args("run", "--foreground"), Parts())
    told = []
    agent.controller = SimpleNamespace(foreground=told.append)
    agent._foreground("MapleStory")
    agent._foreground("Notepad")
    agent._foreground(None)
    assert told == [True, False, None]
    agent.controller = host.NullController(log=lambda line: None)
    agent._foreground("Notepad")
    agent.controller = None
    agent._foreground("Notepad")


class _HookUser32:
    """user32 as SessionWatch.run asks it, faked (no real window, message or hook: tests set none): its window made, its
    message loop over at once, the foreground's window `fg` titled `title`; SetWinEventHook giving `hook` (0: refused);
    each call kept by name with its arguments."""

    def __init__(self, hook: int = 0x77, title: str = "MapleStory"):
        self.hook, self.title, self.calls = hook, title, []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))
            return {"RegisterClassW": 1, "CreateWindowExW": 0x1234, "GetMessageW": 0, "SetWinEventHook": self.hook,
                    "GetForegroundWindow": 0x99, "GetWindowTextLengthW": len(self.title),
                    "RegisterPowerSettingNotification": 0x55}.get(name, 1)
        if name == "GetWindowTextW":
            def text(hwnd, buf, n):
                self.calls.append((name, (hwnd, n)))
                buf.value = self.title[:n - 1]
                return len(buf.value)
            return text
        return call

    def named(self, name: str) -> list:
        return [args for called, args in self.calls if called == name]


@pytest.mark.skipif(sys.platform != "win32", reason="kernel32's module handle (the window's class)")
def test_the_desktops_foreground_hook_is_set_and_let_go_with_its_window(monkeypatch):
    """SessionWatch.run with a `foreground` to tell, on a fake user32 (no real hook is set in a test): Windows'
    EVENT_SYSTEM_FOREGROUND hook asked for out of context (told on its own thread, nothing injected), the foreground
    told once as it's set (Windows tells changes alone), and the hook let go as its window closes; a hook Windows
    refuses said once, nothing told and nothing let go; with no `foreground`, none asked for. _user32's prototypes for
    them (read-only: loading user32's functions sets nothing)."""
    from ctypes import wintypes
    real = REAL_USER32  # (its prototypes looked at last: loading user32's functions sets nothing)
    monkeypatch.setattr(desktop, "_wtsapi32", lambda: SimpleNamespace(WTSRegisterSessionNotification=lambda h, f: 1,
                                                                      WTSUnRegisterSessionNotification=lambda h: 1))
    told, said = [], []
    fake = _HookUser32()
    monkeypatch.setattr(desktop, "_user32", lambda: fake)
    watch = desktop.SessionWatch(lambda event: None, lambda: None, log=said.append, foreground=told.append)
    watch.run()
    [hooked] = fake.named("SetWinEventHook")
    assert hooked == (desktop.EVENT_SYSTEM_FOREGROUND, desktop.EVENT_SYSTEM_FOREGROUND, None, watch._on_event, 0, 0,
                      desktop.WINEVENT_OUTOFCONTEXT)
    assert told == ["MapleStory"] and fake.named("UnhookWinEvent") == [(0x77,)] and said == []
    assert watch.ready.is_set() and watch.hwnd is None
    fake = _HookUser32(hook=0)
    told.clear()
    watch = desktop.SessionWatch(lambda event: None, lambda: None, log=said.append, foreground=told.append)
    watch.run()
    assert told == [] and fake.named("UnhookWinEvent") == []
    assert said == ["agent: the foreground's changes won't be told (SetWinEventHook failed): a hunt never brings the "
                    "game back to the front (she stands still till it's back), and isn't ended for the game sent "
                    "behind"]
    fake = _HookUser32()
    desktop.SessionWatch(lambda event: None, lambda: None, log=said.append).run()
    assert fake.named("SetWinEventHook") == [] and fake.named("GetForegroundWindow") == []
    user32 = real()  # (the real prototypes, as `run` loads them)
    assert user32.SetWinEventHook.argtypes[3] is desktop.WINEVENTPROC
    assert user32.SetWinEventHook.restype is wintypes.HANDLE and user32.UnhookWinEvent.argtypes == (wintypes.HANDLE,)
    assert user32.GetWindowTextW.argtypes == (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)


def test_no_test_makes_the_desktops_window_or_hook_on_the_real_user32_unless_it_gives_its_own():
    """tests/conftest.py's `offline` refuses agent.desktop._user32 (the review of U4): a test that ran Agent.startup
    (whose SessionWatch always has a `foreground` to tell) or SessionWatch.run with one, without a user32 of its own,
    would set a real WinEvent hook and make a real window; refused before anything is made."""
    with pytest.raises(AssertionError, match="a real window or WinEvent hook"):
        desktop._user32()
    told = []  # (asked only once the refusal is seen above: without it, this would make a real window and hook)
    watch = desktop.SessionWatch(lambda event: None, lambda: None, log=lambda line: None, foreground=told.append)
    with pytest.raises(AssertionError, match="a real window or WinEvent hook"):
        watch.run()
    assert told == [] and watch.hwnd is None and not watch.ready.is_set()
