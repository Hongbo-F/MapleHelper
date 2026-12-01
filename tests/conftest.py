import copy
import functools
import os
from pathlib import Path

import pytest

# Her stats as measured, not config.toml's [character] (gamelab.motion.physics.FIXED_STATS): set before
# anything imports gamelab, which works out her walk and jumps from them once, when it's first imported.
os.environ["GAMELAB_FIXED_STATS"] = "1"
os.environ.pop("GAMELAB_CHARACTER", None)  # ... and the thief's, whoever the shell names (gamelab.character.ENV)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # 3 GB a process otherwise (gamelab/__init__.py)
# No Lie Detector alert or text to the user's phone from the lab's bark.json and smtp.json (gamelab.control.notify
# .NO_PUSH_ENV): the suite in the main checkout sent one from a test's fake screen on 2026-10-29 ~05:35.
os.environ["GAMELAB_NO_PUSH"] = "1"

# A fixed config for tests, so editing config.toml for her keys never breaks them.
BASE_CONFIG = {
    "game_window_title": "MapleStory",
    "keys": {"left": "left", "right": "right", "jump": "alt", "attack": "ctrl",
             "lucky_seven": "shift"},
    "hotkeys": {"jump_throw": "f1", "back_off": "f2", "hop_back": "f3", "jump_back_shot": "f5"},
    "control": {"abort": "esc", "slow_mode": "f12"},
    "timing": {"throw_gap": 650},
}


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true",
                     help="also run the tests marked slow: minutes more of simulation, for before a commit")


def pytest_configure(config):
    """The suite at below-normal priority (idle if started there) and OpenCV on one thread (feed.quiet), in the
    controller and in every xdist worker: the game and the perception service keep their pace beside it. gamelab's
    first import in the process, so the environment above is set before it."""
    from gamelab.localization.feed import quiet
    quiet()


def pytest_xdist_auto_num_workers(config):
    """-n auto (pyproject.toml's addopts): 8 workers for the suite or a folder of it, which take 10 minutes on one;
    one process when the run names its files or tests, as a worker takes about 4 s to start. 8, not one a core: each
    commits about half a GB."""
    return 0 if all(Path(arg.split("::")[0]).is_file() for arg in config.args) else 8


def pytest_collection_modifyitems(config, items):
    """Without --slow the tests marked slow aren't run: the long simulations and sweeps (README: Tests)."""
    if config.getoption("--slow"):
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    if slow:
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if not item.get_closest_marker("slow")]


@pytest.fixture
def config_data():
    return copy.deepcopy(BASE_CONFIG)


def _own_lab(build, live: Path, own: Path):
    """localization.locate.build with her lab folder `lab` under the live lab `live` (the lab itself, or a character's
    folder in it) taken as the same folder under `own`: her models looked for in a test's own lab, never the live one."""
    top = os.path.normcase(os.path.abspath(live))

    @functools.wraps(build)
    def built(model, template, lab, *args, **kwargs):
        p = os.path.normcase(os.path.abspath(lab))
        if p == top or p.startswith(top + os.sep):
            lab = own / os.path.relpath(p, top)
        return build(model, template, lab, *args, **kwargs)
    return built


PAGES_S = 10.0  # s a test's end waits at most for the pages its notifiers were handed (`offline`)


def _pages_sent(notifier, timeout: float) -> bool:
    """Whether every page `notifier` (gamelab.agent.ports.Notifier) was handed has been sent or refused, waited for
    `timeout` s at most; its count of failures left as it is (its flush would start it afresh)."""
    with notifier._lock:
        return notifier._lock.wait_for(lambda: notifier._pending == 0, timeout)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No test may press a key, click or move the mouse, touch the game window, capture the screen (DXGI desktop
    duplication or mss), send a plan to the player, page anyone, or write under the real gamelab/lab (learned stats,
    logs, the Lie Detector alarm). A test that needs one of these replaces it with its own fake, which takes
    precedence. A page refused (control.alarm.page) fails the test at its end whoever caught the refusal (a notifier's
    thread says what its send raised, and goes on), the pages of every notifier made in the test (agent.ports.Notifier)
    waited for first (PAGES_S at most: one still waiting then fails it too), so one its thread gets to after the test's
    own end is seen all the same: the pages refused, each (title, text), are what this yields."""
    from maplehelper import win32

    from gamelab import capture, paths, window
    from gamelab.control import alarm
    from gamelab.control import client
    from gamelab.sim.fakes import _write_guards

    def refuse(what, calls=None):
        def fn(*a, **k):
            if calls is not None:
                calls.append(a)
            raise AssertionError(f"{what} called in a test")
        return fn

    monkeypatch.setattr(win32, "send_key", refuse("maplehelper.win32.send_key"))
    # ... nor click or move the pointer: the player's buttons (control.player._press) and the pointer's moves (window's
    # move_cursor sends them by its own name for send_mouse_move) had been the real SendInput calls (the review of C17,
    # 2026-11-17)
    for name in ("send_mouse_button", "send_mouse_move"):
        monkeypatch.setattr(win32, name, refuse(f"maplehelper.win32.{name}"))
    monkeypatch.setattr(win32, "foreground_title", refuse("maplehelper.win32.foreground_title"))
    # ... nor keep the PC awake or ask whether its desktop is locked (gamelab.agent's loop: its ports' desktop)
    for name in ("bring_to_front", "come_to_front", "move_cursor", "send_mouse_move", "find_game", "client_rect",
                 "foreground_title", "shows", "minimized", "on_screen", "over", "overs", "describe", "window_rect",
                 "inset", "monitor_of", "full_screen", "keep_awake", "desktop_locked"):
        monkeypatch.setattr(window, name, refuse(f"gamelab.window.{name}"))
    monkeypatch.setattr(capture, "Dxgi", refuse("gamelab.capture.Dxgi (desktop duplication)"))
    monkeypatch.setattr(capture, "_open_mss", refuse("gamelab.capture's mss"))
    monkeypatch.setattr(capture, "_SHARED", None)  # no grabber outlives its test
    monkeypatch.setattr(client, "INBOX", tmp_path / "inbox")  # plans go nowhere a player looks
    monkeypatch.setattr(client, "OUTBOX", tmp_path / "outbox")
    # ... and the hard stop's gate is the test's own (client.stop_all: a test's agent shuts it, and a later test's plans
    # in the same worker would all be refused)
    monkeypatch.setattr(client, "_GATE", client._Gate())
    # ... and so is the agent's gate on bringing the game forward (window.set_front_gate: a test's agent's loop sets it)
    monkeypatch.setattr(window, "_GATE", None)
    # Nor is the lab's own Lie Detector alarm read: a worktree whose lab was copied while the alarm was up had every
    # plan a test sent refused (and serve() refused to start).
    from gamelab.control import player
    for mod in (paths, alarm, client, player):
        monkeypatch.setattr(mod, "ALARM", tmp_path / "ALARM.json")
    # ... nor its STOP (`stop-player`'s, left in the lab when no player was running to take it): the player reads it
    # inside a plan too, and every plan a test played would stop at its first key. (The agent's Keeper touches and
    # reads paths.STOP: the same file.)
    monkeypatch.setattr(player, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(paths, "STOP", tmp_path / "STOP")
    # Nor the real player's mutex: a served player in a test would refuse to start beside a live one, or beside
    # another test's (a parallel worker's, or one left hung by a test before) (control.player.only_one).
    monkeypatch.setattr(player, "MUTEX", f"Local\\gamelab-player-test-{os.getpid()}-{tmp_path.name}")
    # ... nor is it what the rolling recording asks before it looks for the Lie Detector itself (control.rolling: its
    # own looks run while no key player is up): a test's recording looks only when the test says so (its own
    # `player_up`), never by whether a player runs on the PC; the name it asks is the test's too
    from gamelab.control import rolling
    monkeypatch.setattr(rolling, "PLAYER_MUTEX", player.MUTEX)
    monkeypatch.setattr(rolling, "key_player_up", lambda: True)
    # ... nor the agent's mutex and control pipe (gamelab.winsec): an agent running on the PC isn't seen (the
    # perception service's `ensure` would start nothing beside it), and a test's agent is its own.
    from gamelab import winsec
    monkeypatch.setattr(winsec, "AGENT_MUTEX", f"Local\\gamelab-agent-test-{os.getpid()}-{tmp_path.name}")
    monkeypatch.setattr(winsec, "AGENT_PIPE", rf"\\.\pipe\gamelab-agent-test-{os.getpid()}-{tmp_path.name}")
    # Nor a served player's own telemetry file (control.player._telemetry, from 2026-11-17) in the lab's folder: the
    # folder is the test's (telemetry.FOLDER). Nor the thread that would record its `gc` and `proc` once a minute for
    # the rest of the worker's life, into the file of whichever later test records (gcstats.report_every): a test that
    # wants those records fakes it.
    from gamelab import gcstats, telemetry
    monkeypatch.setattr(telemetry, "FOLDER", tmp_path / "telemetry")
    monkeypatch.setattr(gcstats, "report_every", lambda *a, **k: None)
    paged = []  # (the pages refused: seen at the test's end, below)
    monkeypatch.setattr(alarm, "page", refuse("gamelab.control.alarm.page", paged))
    # ... and every notifier made in the test, its pages waited for at its end before those are looked at: a page is
    # sent on the notifier's thread whenever it gets to it, after the test's own end too (a test that pages without
    # flushing), and its refusal had landed in `paged` after the look, unseen
    from gamelab.agent import ports as agent_ports
    notifiers, made = [], agent_ports.Notifier.__init__

    def notifier(self, *a, **k):
        made(self, *a, **k)
        notifiers.append(self)
    monkeypatch.setattr(agent_ports.Notifier, "__init__", notifier)
    # Nor the settings (lab/settings.toml: gamelab.settings), `gamelab character use`'s choice of who plays and the
    # guard's mode among them (and the old switch the first start imports beside it, lab/guard_mode.txt): the tests
    # play the thief unless they say otherwise, and a test that writes a setting writes its own file. Nor the agent's
    # crash marker (lab/session.json: gamelab.agent.marker), which a test's agent loop writes and reads, its process's
    # logs (lab/agent.log, its player's console and its viewer's), and the running player's file and log as the agent
    # reads them (lab/player.json: its orphan player, gamelab.agent.oldstack; lab/player.log: how the player before
    # ended, the keys let go of or not).
    for name in ("SETTINGS", "SESSION", "AGENT_LOG", "PLAYER_CONSOLE", "VIEWER_LOG", "PLAYER_INFO", "PLAYER_LOG"):
        monkeypatch.setattr(paths, name, tmp_path / getattr(paths, name).name)
    # ... the same crash marker as winsec names it without paths (winsec.agent_child's by default): the test's own
    monkeypatch.setattr(winsec, "MARKER", paths.SESSION)
    # Nor does a test start a child of the agent's (its Job, a real process), register or run its logon task, relaunch
    # anything elevated (a UAC prompt), read the keyboard's and the mouse's state for the keys it lets go of, or kill
    # an orphan player: gamelab.agent's only calls of each kind. Nor does the agent's start set the worker's priority
    # (main.normal_priority: SetPriorityClass, normal from feed.quiet's below normal) or its run a console control
    # handler on the worker's console (Agent._console_handler: SetConsoleCtrlHandler, its ctypes callback freed with
    # the Agent): the process-wide calls on its start's path. A test that drives one fakes it (the refusals' names are
    # looked up as they're called: agent.keys.release_held's senders, the Keeper's spawn, Agent._startup's
    # normal_priority, Agent.run's self._console_handler).
    from gamelab.agent import desktop, elevate, jobs, keys, main, oldstack, task
    monkeypatch.setattr(jobs, "spawn", refuse("gamelab.agent.jobs.spawn (a child of the agent started)"))
    # ... nor make the agent's hidden window or set its foreground hook (agent.desktop.SessionWatch.run: Windows'
    # EVENT_SYSTEM_FOREGROUND WinEvent hook, which Agent.startup always asks for): a test that runs one gives it a user32
    # of its own (desktop._user32: a fake; or the real one, for a window with no `foreground` to tell, so no hook)
    monkeypatch.setattr(desktop, "_user32", refuse("gamelab.agent.desktop._user32 (a real window or WinEvent hook)"))
    monkeypatch.setattr(task, "schtasks", refuse("gamelab.agent.task.schtasks (the logon task)"))
    monkeypatch.setattr(elevate, "relaunch_elevated", refuse("gamelab.agent.elevate.relaunch_elevated (a UAC prompt)"))
    monkeypatch.setattr(keys, "async_down", refuse("gamelab.agent.keys.async_down (the keyboard's state read)"))
    monkeypatch.setattr(oldstack, "terminate", refuse("gamelab.agent.oldstack.terminate (a process killed)"))
    monkeypatch.setattr(main, "normal_priority", refuse("gamelab.agent.main.normal_priority (the process's priority "
                                                        "set)"))
    monkeypatch.setattr(main.Agent, "_console_handler", refuse("gamelab.agent.main.Agent._console_handler (a console "
                                                               "control handler set)"))
    # ... nor does `tour --loop` set one (agent.ctl.console_ends: its hunt stopped at its console's close)
    from gamelab.agent import ctl
    monkeypatch.setattr(ctl, "_kernel32", refuse("gamelab.agent.ctl._kernel32 (a console control handler set)"))
    from gamelab.localization import service
    monkeypatch.setattr(service, "_start_detached", refuse("gamelab.localization.service._start_detached (the "
                                                           "perception service started)"))
    # The size fix's tries an hour, her pet's last try and the resolution a try found are the test's own
    # (control.window_size.FIXER, the process's count in memory: a test's tries would count against a later test's in
    # the same worker).
    from gamelab.control import window_size
    monkeypatch.setattr(window_size, "FIXER", window_size.WindowFixer())
    # Who plays as a test resolves her is its own: the process's is the thief's, her physics loaded as hers first.
    from gamelab import character
    from gamelab.motion import physics  # noqa: F401 (character.active: the thief, whatever a test plays later)
    monkeypatch.setattr(character, "_ACTIVE", list(character._ACTIVE))
    # Nor her touches as her HP number measured them live (lab/touches.jsonl: the safety stop's reserve rises with them):
    # a test's hunter has none but its own.
    monkeypatch.setattr(paths, "TOUCHES", tmp_path / "touches.jsonl")
    # ... nor her stats as perception read them (lab/her_stats.json: her DEF kept), behavior.bootstrap.
    monkeypatch.setattr(paths, "STATS", tmp_path / "her_stats.json")
    # ... nor the stat window's live calibration (lab/stat_window.json: a hunt opens the window only with one),
    # behavior.statcheck, nor a remembered key binding's stats key
    monkeypatch.setattr(paths, "STAT_WINDOW", tmp_path / "stat_window.json")
    monkeypatch.setattr(paths, "STAT_TEMPLATES", tmp_path / "stat_window")
    # ... nor her damage as the bars showed it live (lab/characters/<hers>/damage.json, behavior.damage): a test's hunter
    # learns from its own looks alone, its fits made at once (the same every run)
    from gamelab.behavior import damage
    monkeypatch.setattr(paths, "DAMAGE", tmp_path / "damage.json")
    monkeypatch.setattr(paths.Files, "damage", property(
        lambda self: paths.DAMAGE if not self.folder else tmp_path / f"damage-{self.folder}.json"), raising=False)
    monkeypatch.setattr(damage, "THREADED", False)
    # ... nor her scene's models from the live lab: her plate's model and pose bank (lab/plate_1366x768.npz,
    # poses_1366x768.npz; another character's under lab/characters/<hers>/), which the Senses of eyes at 1366x768 with
    # her name tag load from her lab folder (paths.of().lab) for her scene's locator (localization.locate.build). Where
    # the live lab had them (and Tree Dungeon's art cached in lab/mapart), that locator placed her in 7 tests whose
    # frames expect her dot and tag (test_framecheck, test_bench, test_window_size), failing them in the main checkout
    # only. A lab folder under the live lab is the same folder under the test's own lab (none there: her place as
    # before); a test that wants a locator saves the models in a folder of its own and builds from that.
    from gamelab.localization import locate
    monkeypatch.setattr(locate, "build", _own_lab(locate.build, paths.LAB, tmp_path / "lab"))
    for obj, name, value in _write_guards(paths.LAB):
        monkeypatch.setattr(obj, name, value)
    yield paged
    waiting = [n for n in notifiers if not _pages_sent(n, PAGES_S)]
    if paged:  # (its refusal caught on the way: a notifier's thread, a handler that says what failed and goes on)
        pytest.fail(f"gamelab.control.alarm.page called in a test ({len(paged)}, the first {paged[0]!r}), its refusal "
                    "caught on the way: a test that pages fakes it", pytrace=False)
    if waiting:
        pytest.fail(f"{len(waiting)} notifier(s) of the test still sending its pages {PAGES_S:g} s after its end: "
                    "a test that pages lets them go", pytrace=False)


@pytest.fixture(autouse=True)
def her_profile_speed():
    """Her planner's walk and climb her profile's SPEED's after every test (motion.physics.reset): a test that sets
    another (physics.set_speed, a hunter that took her stat window's) leaves the next its own."""
    yield
    from gamelab.motion import physics
    physics.reset()
