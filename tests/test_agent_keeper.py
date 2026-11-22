"""The agent's children kept running (gamelab.agent.children, the plan's S1, [AGT] 5.1, 5.3, 7.1): what each one's end
leads to (perceive restarted at once after its stuck exit, else by its backoff, paging once an episode, and killed when
silent; the player held while stopped by hand, while the Lie Detector's alarm is up or another player holds the mutex,
its keys let go of after an unclean end alone; the viewer left closed by hand, given up after its restarts, waiting for
its port and for the game window), a restart asked from another thread applied on the main thread, and each child's
environment. All with fakes: no process is started (its spawn, Job and process are stand-ins), on a fake clock."""

import itertools
import os
import threading
from types import SimpleNamespace

import pytest

from gamelab import character, paths, settings, winsec
from gamelab.agent import children, jobs
from gamelab.agent.children import HELD, Keeper
from gamelab.control import client
from gamelab.localization import service


class Clock:
    """The Keeper's clock: monotonic `t`, which its sleeps move on."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class Proc:
    """A child's process: its pid, and its exit code once it ended (`code`)."""
    pids = itertools.count(5001)

    def __init__(self, events: list, name: str):
        self.pid, self.code, self.events, self.name = next(Proc.pids), None, events, name

    def poll(self):
        return self.code


class Job:
    """A child's Job: its terminate ends its process (exit 1, unless it ended already), and its close; both kept."""

    def __init__(self, events: list, proc: Proc):
        self.events, self.proc = events, proc

    def terminate(self, code: int = 1) -> bool:
        self.events.append(("terminate", self.proc.name, self.proc.pid, threading.current_thread().name))
        if self.proc.code is None:
            self.proc.code = code
        return True

    def close(self) -> None:
        self.events.append(("close", self.proc.name, self.proc.pid))

    def pids(self) -> list:
        return [] if self.proc.code is not None else [self.proc.pid]


class Spawns:
    """jobs.spawn's stand-in: each start kept (its argv, environment, log, Job kind and inherited handles, its process
    and Job)."""

    def __init__(self, events: list):
        self.events, self.started = events, []

    def __call__(self, argv, env, log_path, kill_on_close, inherit=None):
        name = argv[6]  # (python -u -X utf8 -m gamelab <command>)
        proc = Proc(self.events, {"web": "viewer", "minimap": "viewer"}.get(name, name))
        job = Job(self.events, proc)
        self.started.append(SimpleNamespace(argv=argv, env=env, log=log_path, kill=kill_on_close,
                                            inherit=dict(inherit or {}), proc=proc, job=job))
        self.events.append(("spawn", proc.name, proc.pid))
        return proc, job

    def last(self, name: str):
        return [s for s in self.started if s.proc.name == name][-1]

    def count(self, name: str) -> int:
        return sum(1 for s in self.started if s.proc.name == name)


@pytest.fixture
def kit(monkeypatch, tmp_path):
    """A Keeper's world: its children's logs in tmp_path, its inherited handles stand-ins, the alarm down, the cut and
    the keys' release kept, Windows' start times made up. `kit.keeper(viewer=...)` makes one (its pages, hard stops and
    lines kept)."""
    events = []
    monkeypatch.setattr(service, "log_path", lambda: tmp_path / "perceive.log")
    monkeypatch.setattr(paths, "PLAYER_LOG", tmp_path / "player.log")
    handles = itertools.count(100)
    monkeypatch.setattr(jobs, "inheritable_event", lambda: next(handles))
    monkeypatch.setattr(jobs, "inheritable_self", lambda: 99)
    monkeypatch.setattr(jobs, "close", lambda h: events.append(("handle closed", h)) if h else None)
    monkeypatch.setattr(jobs, "set_event", lambda h: events.append(("event set", h)) or True)
    monkeypatch.setattr(client, "started", lambda pid: 7)
    alarm = {"up": False}
    monkeypatch.setattr(client, "alarm_up", lambda: alarm["up"])
    monkeypatch.setattr(client, "cut_running", lambda: events.append(("cut",)))
    port = {"free": True}
    monkeypatch.setattr(children, "port_free", lambda host, p: port["free"])
    game = {"there": True}
    monkeypatch.setattr(children, "game_there", lambda title: game["there"])
    kit = SimpleNamespace(events=events, alarm=alarm, port=port, game=game, clock=Clock(), released=[], pages=[],
                          stops=[], lines=[], heard=[None], spawns=Spawns(events))

    def keeper(viewer: str = "web", map_id=lambda: 10002073):
        features = settings.Features(agent=settings.AgentSettings(viewer=viewer))
        return Keeper(children.specs(features, map_id), "magician", log=kit.lines.append,
                      page=lambda title, text, critical: kit.pages.append((title, text, critical)),
                      hard_stop=kit.stops.append, heard_at=lambda: kit.heard[0], spawn=kit.spawns,
                      release=lambda log: kit.released.append(kit.clock.t) or [], python="python.exe",
                      clock=kit.clock, sleep=kit.clock.sleep)
    kit.keeper = keeper
    return kit


def _ran(kit, keeper: Keeper, until: float, step: float = 1.0) -> None:
    """The Keeper ticked every `step` s of its clock until `until`."""
    while kit.clock.t < until - 1e-9:
        kit.clock.t += step
        keeper.tick()


def _player_log(*lines: str) -> None:
    with open(paths.PLAYER_LOG, "a", encoding="utf-8") as f:
        f.writelines(f"12:00:00 {line}\n" for line in lines)


def _hand_stop() -> None:
    """lab/STOP touched by someone (`stop-player`, or the file by hand), with a time of its own: one the Keeper's touch
    never gave it (a person's comes seconds after the Keeper's; a test's within the same tick of Windows' clock)."""
    paths.STOP.touch()
    later = paths.STOP.stat().st_mtime_ns + 1_000_000_000
    os.utime(paths.STOP, ns=(later, later))


# --- perceive -----------------------------------------------------------------------------------------------------

def test_perceive_stuck_exit_3_restarts_at_once(kit):
    keeper = kit.keeper()
    keeper.start("perceive")
    first = kit.spawns.last("perceive")
    assert first.argv == ["python.exe", "-u", "-X", "utf8", "-m", "gamelab", "perceive", "--map", "10002073"]
    assert first.kill and first.log == service.log_path() and list(first.inherit) == [service.STOP_EVENT_ENV]
    first.proc.code = service.EXIT_STUCK
    kit.clock.t += 1.0
    assert keeper.tick() is True
    assert kit.spawns.count("perceive") == 2 and keeper.pid("perceive") == kit.spawns.last("perceive").proc.pid
    assert "agent: perceive: perceive stuck: restarted" in kit.lines
    # (a stuck exit is the hand-off its watchdog was built for: at once every time, no backoff, no page)
    for _ in range(6):
        kit.spawns.last("perceive").proc.code = service.EXIT_STUCK
        kit.clock.t += 1.0
        keeper.tick()
    assert kit.spawns.count("perceive") == 8 and not kit.pages


def test_perceive_crashes_back_off_1_2_5_10_30_60_and_reset_after_10_minutes_up(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    waits = []
    for _ in range(8):
        kit.spawns.last("perceive").proc.code = 1  # (it crashes as soon as it starts)
        crashed, n = kit.clock.t, kit.spawns.count("perceive")
        keeper.tick()
        while kit.spawns.count("perceive") == n:
            kit.clock.t += 0.5
            keeper.tick()
        waits.append(kit.clock.t - crashed)
    assert waits == [1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 60.0, 60.0]  # (then every 60 s, never given up)
    assert keeper.children["perceive"].state == children.UP
    _ran(kit, keeper, kit.clock.t + children.STABLE_S)  # (up 10 minutes: its backoff reset)
    kit.spawns.last("perceive").proc.code = 1
    crashed, n = kit.clock.t, kit.spawns.count("perceive")
    keeper.tick()
    assert keeper.children["perceive"].due == crashed + 1.0 and kit.spawns.count("perceive") == n


def test_perceive_five_restarts_in_10_minutes_page_once(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")

    def crashes(times: int) -> None:
        for _ in range(times):
            kit.spawns.last("perceive").proc.code = 2
            n = kit.spawns.count("perceive")
            keeper.tick()
            while kit.spawns.count("perceive") == n:
                kit.clock.t += 1.0
                keeper.tick()
    crashes(4)
    assert kit.pages == []
    crashes(1)  # (the fifth within 10 minutes)
    assert len(kit.pages) == 1
    title, text, critical = kit.pages[0]
    assert title == "Perception keeps failing" and "5 times in 10 minutes" in text and critical is False
    crashes(3)
    assert len(kit.pages) == 1  # (once an episode)
    _ran(kit, keeper, kit.clock.t + children.STABLE_S)  # (a stable run ends the episode)
    crashes(5)
    assert len(kit.pages) == 2


def test_perceive_silent_90_s_is_killed_and_restarted_but_not_while_young(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    start = kit.clock.t
    kit.heard[0] = None  # (no client of the controller's yet: not known, never killed)
    _ran(kit, keeper, start + 200.0)
    assert kit.spawns.count("perceive") == 1
    kit.heard[0] = kit.clock.t  # (heard now, then silent)
    first = kit.spawns.last("perceive")
    _ran(kit, keeper, kit.heard[0] + 89.0)
    assert first.proc.code is None  # (silent 89 s: not yet)
    kit.clock.t += 1.0
    keeper.tick()  # (silent 90 s: its Job killed, on this thread)
    assert first.proc.code == 1 and ("terminate", "perceive", first.proc.pid, threading.current_thread().name) \
        in kit.events
    assert "agent: perceive silent 90 s: killed" in kit.lines
    kit.clock.t += 1.0
    keeper.tick()  # (its end: restarted at once)
    assert kit.spawns.count("perceive") == 2
    second = kit.spawns.last("perceive")
    _ran(kit, keeper, kit.clock.t + 60.0)  # (the client last heard the one before 152 s ago, but this one is young)
    assert second.proc.code is None and kit.spawns.count("perceive") == 2
    kit.heard[0] = kit.clock.t - 10.0  # (it hears this one: fine)
    _ran(kit, keeper, kit.clock.t + 60.0)
    assert second.proc.code is None


def test_a_child_gone_has_its_job_terminated_before_the_restart(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    first = kit.spawns.last("perceive")
    stop_event = first.inherit[service.STOP_EVENT_ENV]
    first.proc.code = 0  # (gone through os._exit, its lie tracker left behind: the Job ends it)
    kit.events.clear()
    keeper.tick()
    assert kit.events[:3] == [("terminate", "perceive", first.proc.pid, threading.current_thread().name),
                              ("close", "perceive", first.proc.pid), ("handle closed", stop_event)]
    kit.clock.t += 1.0
    keeper.tick()
    assert kit.events[3] == ("spawn", "perceive", kit.spawns.last("perceive").proc.pid)
    assert kit.spawns.last("perceive").inherit[service.STOP_EVENT_ENV] != stop_event  # (an event of its own a start)


# --- the player ---------------------------------------------------------------------------------------------------

def test_the_player_held_while_the_alarm_is_up_and_restarted_once_cleared(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    first = kit.spawns.last("player")
    assert first.argv[6:] == ["player"] and not first.kill and list(first.inherit) == ["GAMELAB_AGENT_HANDLE"]
    assert first.inherit["GAMELAB_AGENT_HANDLE"] == 99 and first.log == paths.PLAYER_CONSOLE
    _player_log("player started; ...", "stopping with the Lie Detector alarm up (locked)", "player stopped")
    kit.alarm["up"] = True
    first.proc.code = 0
    keeper.tick()
    child = keeper.children["player"]
    assert child.state == HELD and "the Lie Detector alarm is up" in child.why
    _ran(kit, keeper, kit.clock.t + 120.0)
    assert kit.spawns.count("player") == 1 and kit.stops == []
    kit.alarm["up"] = False
    kit.clock.t += 1.0
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP


def test_the_player_held_when_another_player_holds_the_mutex(kit):
    keeper = kit.keeper(viewer="off")
    _player_log("player started; ...", "ran plan_1: ok", "player stopped")  # (an earlier run's, before the agent's)
    keeper.start("player")
    _player_log("refusing to start: another player is running (pid 77); `python -m gamelab stop-player` stops it")
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    child = keeper.children["player"]
    assert child.state == HELD and child.why == "a player outside the agent holds Local\\gamelab-player"
    assert kit.released == []  # (it never served: what's held is the other player's, or the person's)
    _ran(kit, keeper, kit.clock.t + children.HELD_AGAIN_S - 1.0)
    assert kit.spawns.count("player") == 1
    _ran(kit, keeper, kit.clock.t + 1.0)  # (looked at again after a minute: tried)
    assert kit.spawns.count("player") == 2


def test_another_players_refusal_beside_one_that_served_doesnt_hold_it(kit):
    """"another player is running" in the log of a player that served is another's refusal to start beside it (a
    `player` run by hand while it played: control.player.serve logs it in the same lab/player.log): that player held
    the mutex all its life, so its end, a crash or a clean `clear-alarm` end, is restarted by its policy, never held a
    minute for a mutex it held itself."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    refusal = "refusing to start: another player is running (pid 5); `python -m gamelab stop-player` stops it"
    _player_log("player started; ...", "ran plan_1: ok", refusal)
    kit.spawns.last("player").proc.code = 1  # (crashed after it, its keys maybe held)
    kit.clock.t += 1.0
    keeper.tick()
    assert child.hold is None and child.state == children.UP and kit.spawns.count("player") == 2  # (at once)
    assert len(kit.released) == 1
    _player_log("player started; ...", refusal, "stopping after the Lie Detector, its alarm cleared: it takes plans "
                "again once it's started again (the agent's Keeper starts it, or with no agent `python -m gamelab "
                "player --elevate`)", "player stopped")
    kit.spawns.last("player").proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert child.hold is None and child.state == children.BACKOFF and len(kit.released) == 1  # (2 s: its second)
    _ran(kit, keeper, kit.clock.t + 2.0)
    assert kit.spawns.count("player") == 3 and child.state == children.UP


def test_keys_are_released_only_after_an_unclean_end(kit):
    """After a kill (its Job terminated), an exit code but 0, a log with no "player stopped" since its "player
    started": its keys let go of. After a clean STOP or `clear-alarm`'s end: not (its own `finally` let go of what it
    held; a key still down is the person's). Nor after a player that never served (it refused to start: the alarm up,
    another player)."""
    keeper = kit.keeper(viewer="off")

    def ended(code, *lines, killed=False, stop=False) -> bool:
        before = len(kit.released)
        child = keeper.children["player"]
        if child.proc is None:  # (held, or waiting out its backoff: started again now)
            child.state = HELD
            keeper._unhold(child, "the test", kit.clock.t)
        assert child.proc is not None
        _player_log(*lines)
        if stop:
            keeper._stop_asked()  # (the Keeper's own STOP: not by hand)
        if killed:
            keeper._kill(keeper.children["player"], "the test's")
        else:
            kit.spawns.last("player").proc.code = code
        kit.clock.t += 1.0
        keeper.tick()
        return len(kit.released) > before
    assert ended(1, "player started; ...", "ran plan_1: ok", killed=True)
    assert ended(1, "player started; ...", "Traceback (most recent call last):")
    assert ended(0, "player started; ...", "ran plan_2: ok")  # (no "player stopped" in its log since it started)
    assert not ended(0, "player started; ...", "player stopped", stop=True)  # (a clean STOP, the Keeper's)
    paths.STOP.unlink(missing_ok=True)  # (the clear-alarm end below with no STOP there: its own, not one by hand)
    assert not ended(0, "player started; ...", "stopping after the Lie Detector, its alarm cleared: it takes plans "
                        "again once it's started again (the agent's Keeper starts it, or with no agent `python -m "
                        "gamelab player --elevate`)", "player stopped")  # (clear-alarm)
    assert kit.stops == [] and keeper.children["player"].hold is None  # (that end's path: not a stop by hand)
    kit.alarm["up"] = True
    assert not ended(3)  # (the alarm up as it started: it refused, `player`'s exit 3, and never served)
    assert keeper.children["player"].hold == children.HOLD_ALARM
    kit.alarm["up"] = False
    assert not ended(0, "refusing to start: another player is running (pid 77)")
    assert kit.stops == []
    assert children.unclean_end(None, True, "12:00:00 player stopped")  # (killed: whatever its log says)
    # The same rule on the log alone (an unclean agent start's, agent.main): a clean end, then refusals at most.
    clean = "12:00:00 player stopped\n"
    refused = "12:00:01 refusing to start: a Lie Detector alarm hasn't been cleared (python -m gamelab clear-alarm)\n"
    assert children.none_served_since_a_clean_end(clean) and children.none_served_since_a_clean_end(clean + refused)
    assert not children.none_served_since_a_clean_end(clean + refused + "12:00:02 player started; ...\n")
    assert not children.none_served_since_a_clean_end("12:00:00 ran plan_1: ok\n")  # (no clean end in it: not known)
    assert not children.none_served_since_a_clean_end("")


@pytest.mark.parametrize("end", ["a crash seen at a tick", "the kill at a hard stop's hold's end",
                                 "the kill after `ctl resume` turned that hold into a restart",
                                 "the kill at the agent's shutdown",
                                 "a crash seen at a tick, a lab/STOP by hand there"])
def test_its_keys_are_let_go_of_after_an_unclean_end_wherever_the_keeper_sees_it_the_alarm_up_or_not(kit, end):
    """The owner's answer 3 of 2026-11-19 (owner question 75): every key and button let go of after an unclean
    key-player end, the Lie Detector's alarm up or not, at each place the Keeper sees one: a crash at its tick
    (`_player_ended`: held for the alarm, or held by hand with a lab/STOP the agent didn't write there, the controller
    told), the kill at the end of a hard stop's hold (`hold_player`) and at the end of the restart `ctl resume` made
    of that hold while it stopped (`unhold`: `child.asked`), and the kill at the agent's shutdown (`stop_player`). The
    audit of S1 found none of them tested with the alarm up, nor the crash with a STOP by hand: a release skipped
    there would have left her retreat's arrow down while the person answered the test, every test passing."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child, player = keeper.children["player"], kit.spawns.last("player")
    _player_log("player started; ...", "ran flow_1: ok")  # (served: her retreat's arrow maybe down as it ends)
    by_hand = end.endswith("by hand there")
    kit.alarm["up"] = not by_hand
    if end.startswith("a crash"):
        if by_hand:
            _hand_stop()
        _player_log("Traceback (most recent call last):")
        player.proc.code = 1
        _ran(kit, keeper, kit.clock.t + 1.0)
        assert (child.state, child.hold) == (HELD, children.HOLD_HAND if by_hand else children.HOLD_ALARM)
        assert kit.stops == ([children.STOP_BY_HAND] if by_hand else [])
    elif end == "the kill at the agent's shutdown":
        assert keeper.stop_player(children.PLAYER_STOP_S) is False and ("cut",) not in kit.events  # (the alarm up)
    else:
        keeper.hold_player("stopped by `ctl stop --now`")
        _ran(kit, keeper, kit.clock.t + 1.0)
        assert child.state == children.STOPPING
        if end.startswith("the kill after"):
            keeper.unhold("player", "`ctl resume`")
            _ran(kit, keeper, kit.clock.t + 1.0)
            assert child.holding is None and child.asked == "`ctl resume`"
        _ran(kit, keeper, kit.clock.t + children.PLAYER_STOP_S + 2.0)
    if "kill" in end:
        assert ("terminate", "player", player.proc.pid, threading.current_thread().name) in kit.events
    assert len(kit.released) == 1, end


def test_a_clean_end_is_told_by_its_player_stopped_whatever_lines_come_after_it(kit):
    """The player logs "player stopped" once its loop is over (each plan's keys let go of by its own `finally`, none
    taken after), and lines can follow it as its process ends: its `finally`'s "couldn't remove player.json: ..."
    (another process reading that file then: a sharing violation), a watchdog's past its 30 s join, its leash's as the
    agent goes. An end so, exit 0, is clean: nothing let go of, as what's down then is the person's (owner question
    75), a STOP's end and a `clear-alarm` one's alike. Not clean: no "player stopped" since its "player started", or
    one with a "player started" after it (another player's, which served)."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    after = ["couldn't remove player.json: [WinError 32] The process cannot access the file because it is being used "
             "by another process: 'D:\\lab\\player.json'",
             "the Lie Detector has been off the screen for 30 s: its cycle is over", "the agent has gone: stopping"]
    cleared = "stopping after the Lie Detector, its alarm cleared: it takes plans again once it's started again (...)"
    for end in (["player stopped", *after], [cleared, "player stopped", after[0]]):
        _player_log("player started; ...", "ran plan_1: ok", *end)
        if end[0] == "player stopped":
            keeper._stop_asked()  # (the Keeper's own STOP: a restart's)
        kit.spawns.last("player").proc.code = 0
        n = kit.spawns.count("player")
        kit.clock.t += 1.0
        keeper.tick()
        _ran(kit, keeper, kit.clock.t + 5.0)  # (started again by its policy)
        assert kit.released == [] and kit.stops == [] and kit.spawns.count("player") == n + 1 and child.state == \
            children.UP, end
    tail = "12:00:00 player started; ...\n12:00:05 player stopped\n" + "".join(f"12:00:05 {line}\n" for line in after)
    assert children.stopped_cleanly(tail) and not children.unclean_end(0, False, tail)
    assert children.unclean_end(1, False, tail) and children.unclean_end(0, True, tail)  # (its code, a kill: unclean)
    assert not children.stopped_cleanly(tail + "12:00:06 player started; ...\n12:00:07 ran plan_1: ok\n")
    assert not children.stopped_cleanly(f"12:00:00 player started; ...\n12:00:01 {after[0]}\n")
    _player_log("player started; ...", "ran plan_1: ok", after[0])  # (no "player stopped" since it started: exit 0 or
    kit.spawns.last("player").proc.code = 0                           # not, its keys let go of)
    kit.clock.t += 1.0
    keeper.tick()
    assert len(kit.released) == 1


def test_a_player_stopped_by_hand_is_not_restarted_and_the_controller_is_told(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    _player_log("player started; ...", "ran plan_1: ok", "player stopped")
    paths.STOP.touch()  # (`stop-player`, or the person's: not the Keeper's)
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    child = keeper.children["player"]
    assert child.state == HELD and child.why == "stopped by hand (lab/STOP): held until `ctl resume`"
    assert kit.stops == ["lab/STOP"] and kit.released == [] and kit.pages == []
    _ran(kit, keeper, kit.clock.t + 900.0)
    assert kit.spawns.count("player") == 1 and kit.stops == ["lab/STOP"]
    keeper.unhold("player", "ctl resume")  # (C27's route: from the control pipe's thread)
    assert kit.spawns.count("player") == 1
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP
    assert not paths.STOP.exists()  # (deleted as `ctl resume` starts it: the agent's player would keep it)


def test_the_keepers_own_stop_restarts_by_policy(kit):
    """lab/STOP written by the Keeper (stop_player; a restart asked of the player) isn't a stop by hand: no hard stop,
    and the player is started again by its policy."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    first = kit.spawns.last("player")
    _player_log("player started; ...")

    def stops_when_asked(s):
        _player_log("player stopped")
        first.proc.code = 0
    kit.clock.sleep = lambda s: (stops_when_asked(s), Clock.sleep(kit.clock, s))
    keeper.sleep = kit.clock.sleep
    assert keeper.stop_player(5.0) is True
    assert paths.STOP.exists() and not keeper._stop_by_hand() and ("cut",) in kit.events  # (its own, by its time)
    assert keeper.children["player"].state == children.BACKOFF and kit.released == []
    keeper.tick()
    assert kit.spawns.count("player") == 2 and kit.stops == []  # (by its policy: at once, the first time)
    assert not paths.STOP.exists()  # (its STOP deleted before the new player started)
    # ... and a restart asked of it (AgentPort.restart): its plans cut, STOP, then started again at once
    second = kit.spawns.last("player")
    keeper.restart("player", "its plans time out")
    keeper.tick()
    assert keeper.children["player"].stop_by is not None and kit.spawns.count("player") == 2
    _player_log("player started; ...", "player stopped")
    second.proc.code = 0
    keeper.tick()
    assert kit.spawns.count("player") == 3 and kit.stops == [] and kit.released == []


def test_a_stop_by_hand_while_the_player_is_held_for_the_alarm_holds_it_and_tells_the_controller_at_once(kit):
    """The player ended with the Lie Detector's alarm up (held for it), and someone stopped it meanwhile (`stop-player`
    as she answers the test: lab/STOP): at the Keeper's next tick, the alarm still up, the player is held by hand and
    the controller told (HardStop: the Supervisor halts then, her retreat's plans cut, not once the alarm clears); once
    the alarm clears it isn't started (a new one would delete the STOP and play the controller's plans), nor told
    again; `ctl resume` starts it."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    _player_log("player started; ...", "stopping with the Lie Detector alarm up (locked)", "player stopped")
    kit.alarm["up"] = True
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    child = keeper.children["player"]
    assert child.hold == children.HOLD_ALARM and kit.stops == []
    _ran(kit, keeper, kit.clock.t + 5.0)
    assert child.hold == children.HOLD_ALARM and kit.stops == []  # (its alarm looked at each tick: nothing by hand)
    _hand_stop()
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.stops == ["lab/STOP"] and f"agent: player: {children.BY_HAND}" in kit.lines
    _ran(kit, keeper, kit.clock.t + 30.0)
    kit.alarm["up"] = False  # (she answered it, the alarm cleared)
    _ran(kit, keeper, kit.clock.t + 900.0)
    assert kit.spawns.count("player") == 1 and child.state == HELD and child.why == children.BY_HAND
    assert kit.stops == ["lab/STOP"] and paths.STOP.exists() and kit.released == []
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and not paths.STOP.exists()


@pytest.mark.parametrize("down", ["its backoff", "a restart asked in its backoff", "another player's mutex"])
def test_a_stop_by_hand_while_the_player_is_down_holds_it_and_tells_the_controller_at_once(kit, down):
    """lab/STOP touched by someone while the player is down (its backoff after crashes, a restart asked then by
    AgentPort.restart, a player outside the agent holding the mutex: looked at again every minute): the Keeper's next
    tick finds it, not the player's next start a minute on, so the player is held by hand and the controller told then
    (once), never started to delete it and play on."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    if down == "another player's mutex":
        _player_log("refusing to start: another player is running (pid 77); ...")
        kit.spawns.last("player").proc.code = 0
        keeper.tick()
        assert child.hold == children.HOLD_MUTEX
    else:
        for _ in range(2):  # (two crashes: its next start 2 s off)
            _player_log("player started; ...", "Traceback (most recent call last):")
            kit.spawns.last("player").proc.code = 1
            kit.clock.t += 1.0
            keeper.tick()
        assert child.state == children.BACKOFF
    before = kit.spawns.count("player")
    _hand_stop()
    if down == "a restart asked in its backoff":
        keeper.restart("player", "its plans time out")
    kit.clock.t += 0.5  # (before its backoff's 2 s or its next look at the mutex are due)
    keeper.tick()
    assert child.state == HELD and child.hold == children.HOLD_HAND and kit.stops == ["lab/STOP"]
    _ran(kit, keeper, kit.clock.t + children.HELD_AGAIN_S + 1.0)
    assert kit.spawns.count("player") == before and paths.STOP.exists()
    assert child.state == HELD and child.hold == children.HOLD_HAND and kit.stops == ["lab/STOP"]


def test_a_stop_from_before_the_agent_or_the_keepers_own_is_deleted_before_the_player_starts(kit):
    """lab/STOP there as the agent takes its mutex (here as the Keeper is made, its default `stop_known`: the agent
    before's shutdown's, its player's leash's, an orphan's stop) isn't by hand, nor the Keeper's own (a restart it
    asked): each is deleted before the player starts, which keeps a STOP it finds as it starts
    (control.player._serve_held: one there was asked since, and it stops at once)."""
    paths.STOP.touch()  # (the agent before's)
    keeper = kit.keeper(viewer="off")
    seen, fake = [], kit.spawns

    def spawn(*args):
        seen.append(paths.STOP.exists())
        return fake(*args)
    keeper.spawn = spawn
    keeper.start("player")
    assert seen == [False] and kit.stops == [] and keeper.children["player"].state == children.UP
    _player_log("player started; ...")
    keeper.restart("player", "its plans time out")  # (the Keeper's own STOP)
    keeper.tick()
    assert paths.STOP.exists() and not keeper._stop_by_hand()
    _player_log("player stopped")
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert seen == [False, False] and kit.stops == [] and not paths.STOP.exists()
    # Touched by someone while the Keeper's own was there: by hand all the same (its time isn't the Keeper's).
    keeper.restart("player", "its plans time out")
    keeper.tick()
    _hand_stop()
    _player_log("player started; ...", "player stopped")
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert seen == [False, False] and kit.stops == ["lab/STOP"] and keeper.children["player"].why == children.BY_HAND


def test_a_stop_is_left_to_a_player_outside_the_agent_that_holds_the_mutex(kit, monkeypatch):
    """A player outside the agent holding the mutex (an orphan its agent's death stopped, that wouldn't die): the STOP
    there is left to stop it, the agent's player refusing to start beside it; once the mutex is free, it's deleted
    before the agent's player starts."""
    from gamelab.control import player as player_mod
    paths.STOP.touch()  # (the orphan's leash's, as its agent died)
    other = {"running": True}
    monkeypatch.setattr(player_mod, "running", lambda name=None: other["running"])
    keeper = kit.keeper(viewer="off")
    seen, fake = [], kit.spawns

    def spawn(*args):
        seen.append(paths.STOP.exists())
        return fake(*args)
    keeper.spawn = spawn
    keeper.start("player")
    _player_log("refusing to start: another player is running (pid 77); ...")
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert seen == [True] and keeper.children["player"].hold == children.HOLD_MUTEX and kit.stops == []
    other["running"] = False
    _ran(kit, keeper, kit.clock.t + children.HELD_AGAIN_S)
    assert seen == [True, False] and keeper.children["player"].state == children.UP and kit.stops == []


def test_a_stop_by_hand_as_the_player_starts_is_never_deleted_unread(kit, monkeypatch):
    """`stop-player` as the Keeper starts the player (a crash's restart at once): the STOP it deletes is the very file
    it decided on (moved aside, its time read there), so one touched by hand after the Keeper looked at lab/STOP and
    before its delete is put back, the player held by hand and the controller told; one touched after its delete, as
    the new player starts, is left there for that player, which keeps it (control.player._serve_held) and stops at
    once, and its end holds it by hand."""
    from gamelab.control import player as player_mod
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    _player_log("player started; ...", "Traceback (most recent call last):")
    kit.spawns.last("player").proc.code = 1  # (crashed: started again at once)
    real_running = player_mod.running

    def running(name=None):  # (asked between the Keeper's look at lab/STOP and its delete: the person's touch then)
        _hand_stop()
        return real_running(name)
    monkeypatch.setattr(player_mod, "running", running)
    kit.clock.t += 1.0
    keeper.tick()
    assert kit.spawns.count("player") == 1 and (child.state, child.hold) == (HELD, children.HOLD_HAND)
    assert paths.STOP.exists() and kit.stops == ["lab/STOP"]
    assert not paths.STOP.with_name("STOP" + children.STOP_TAKEN).exists()
    monkeypatch.setattr(player_mod, "running", real_running)
    real_rotate = children.rotate

    def rotate(path, *a, **k):  # (the player's start under way, its STOP deleted: the person's touch now)
        if path == paths.PLAYER_CONSOLE:
            _hand_stop()
        return real_rotate(path, *a, **k)
    monkeypatch.setattr(children, "rotate", rotate)
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and paths.STOP.exists()
    _player_log("player started; ...", "player stopped")  # (it kept that STOP: stopped at once)
    kit.spawns.last("player").proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold) == (HELD, children.HOLD_HAND) and kit.stops == ["lab/STOP", "lab/STOP"]
    assert kit.spawns.count("player") == 2 and paths.STOP.exists() and len(kit.released) == 1  # (the crash's alone)


def test_keys_are_released_after_a_crash_once_the_player_moved_its_log_aside(kit):
    """The player moves its log aside as it starts when it's past its size (control.player._rotate_log), so its lines
    begin a new log: grown past the old one's size, that log's end is still read from its start (the file's id tells
    the two apart), and a crash with keys down lets them go; a clean end there doesn't."""
    for code, last, released in ((1, "Traceback (most recent call last):", 1), (0, "player stopped", 0)):
        kit.released.clear()
        paths.PLAYER_LOG.unlink(missing_ok=True)
        _player_log(*[f"ran plan_{i}: ok" for i in range(200)])  # (the log before it: its size the mark)
        keeper = kit.keeper(viewer="off")
        keeper.start("player")
        size = paths.PLAYER_LOG.stat().st_size
        paths.PLAYER_LOG.replace(paths.PLAYER_LOG.with_name("player.log.1"))  # (as it starts: _rotate_log)
        _player_log("player started; ...", *[f"ran hunt_{i}: ok" for i in range(400)], last)  # (hours of plans)
        assert paths.PLAYER_LOG.stat().st_size > size + children.TAIL_BYTES * 2  # (past the old size, and a head)
        kit.spawns.last("player").proc.code = code  # (crashed with its plan's keys held, or stopped cleanly)
        kit.clock.t += 1.0
        keeper.tick()
        assert len(kit.released) == released, last


def test_a_restart_asked_leaves_a_player_held_by_hand_or_for_the_alarm_alone(kit):
    """A restart asked (AgentPort.restart, as [AGT] 5.3 has the controller ask one while the player's plans time out;
    nothing asks one yet) starts no player held by hand (until `ctl resume` alone), nor one held for the Lie Detector's
    alarm (until it clears): said, and nothing done."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    _player_log("player started; ...", "ran plan_1: ok", "player stopped")
    _hand_stop()
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    child = keeper.children["player"]
    assert child.hold == children.HOLD_HAND and kit.stops == ["lab/STOP"]
    keeper.restart("player", "its plans time out")
    _ran(kit, keeper, kit.clock.t + 60.0)
    assert kit.spawns.count("player") == 1 and child.hold == children.HOLD_HAND and paths.STOP.exists()
    assert f"agent: player not restarted (its plans time out): {children.BY_HAND}" in kit.lines
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    _player_log("player started; ...", "stopping with the Lie Detector alarm up (locked)", "player stopped")
    kit.alarm["up"] = True
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert child.hold == children.HOLD_ALARM
    keeper.restart("player", "its plans time out")
    _ran(kit, keeper, kit.clock.t + 60.0)
    assert kit.spawns.count("player") == 2 and child.hold == children.HOLD_ALARM


def test_a_restart_asked_after_a_stop_by_hand_holds_the_player_by_hand(kit):
    """lab/STOP by hand while the player runs (it finishes its plan, or waits on its watchdog), then a restart asked
    (AgentPort.restart, as [AGT] 5.3 has the controller ask one when its plans time out, what a stopped player's plans
    do; nothing asks one yet): no restart, whose own STOP would take that one for the Keeper's and delete it to start
    a new player, but a hold by hand at once, the controller told then, the STOP kept and nothing cut; the player held
    at its end until `ctl resume`, or killed past PLAYER_STOP_S and its keys let go of if it doesn't stop."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child, first = keeper.children["player"], kit.spawns.last("player")
    _player_log("player started; ...", "ran plan_1: ok")
    _hand_stop()
    keeper.restart("player", "its plans time out")
    kit.clock.t += 1.0
    keeper.tick()
    assert kit.stops == ["lab/STOP"] and ("cut",) not in kit.events and child.state == children.STOPPING
    assert f"agent: player not restarted (its plans time out): {children.BY_HAND}" in kit.lines
    _player_log("player stopped")
    first.proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.spawns.count("player") == 1 and paths.STOP.exists() and kit.stops == ["lab/STOP"] and not kit.released
    _ran(kit, keeper, kit.clock.t + 900.0)
    assert kit.spawns.count("player") == 1
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and not paths.STOP.exists()
    second = kit.spawns.last("player")  # (one that doesn't stop: its plans timed out, it hangs)
    _player_log("player started; ...")
    _hand_stop()
    keeper.restart("player", "its plans time out")
    _ran(kit, keeper, kit.clock.t + children.PLAYER_STOP_S + 2.0)
    assert ("terminate", "player", second.proc.pid, threading.current_thread().name) in kit.events
    assert len(kit.released) == 1 and (child.state, child.hold) == (HELD, children.HOLD_HAND)
    assert kit.spawns.count("player") == 2 and kit.stops == ["lab/STOP", "lab/STOP"]


def test_restarts_asked_again_and_again_kill_a_hung_player_by_the_first_asks_deadline(kit):
    """A player hung mid-plan with a key held, a restart asked of it every 10 s (AgentPort.restart, as [AGT] 5.3 has
    the controller ask them while its plans time out; nothing asks one yet). The first ask sets its stop's deadline
    and the next don't put it off: it's killed PLAYER_STOP_S after the first, its keys let go of, and started
    again."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child, hung = keeper.children["player"], kit.spawns.last("player")
    _player_log("player started; ...", "ran plan_1: ok")
    first = kit.clock.t
    for second in range(120):
        if second % 10 == 0:
            keeper.restart("player", "its plans time out")
        kit.clock.t += 1.0
        keeper.tick()
        if hung.proc.code is not None:
            break
    killed = [e for e in kit.events if e[:3] == ("terminate", "player", hung.proc.pid)]
    assert killed and kit.clock.t - first <= children.PLAYER_STOP_S + 1.0
    assert f"agent: player didn't stop in {children.PLAYER_STOP_S:g} s: killed" in kit.lines
    kit.clock.t += 1.0
    keeper.tick()  # (its end: its keys let go of, and started again at once, as asked)
    assert len(kit.released) == 1 and kit.spawns.count("player") == 2 and child.state == children.UP
    assert child.stop_by is None and kit.stops == []


def test_a_hold_asked_from_another_thread_stops_the_player_on_the_main_thread_and_holds_it(kit):
    """The hard stop's hold (`ctl stop --now`, from the control pipe's thread): `hold_player` touches lab/STOP there
    and then (the Keeper's own, not one by hand: the player stops within its step, whatever plan comes after the
    Supervisor's cut) and is queued, and the main thread's next tick stops the player as a restart does (its plans cut,
    lab/STOP again); its end then holds it by hand (a clean end lets go of nothing, nor is the controller told: it
    asked), never started again until `ctl resume`; one that doesn't stop is killed past PLAYER_STOP_S and its keys let
    go of; one down is held at once."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child, first = keeper.children["player"], kit.spawns.last("player")
    _player_log("player started; ...")
    asked = threading.Thread(target=keeper.hold_player, args=("stopped by `ctl stop --now`",), name="agent-ctl-1")
    asked.start()
    asked.join()
    assert paths.STOP.exists() and not keeper._stop_by_hand()  # (at once, the Keeper's: by its time)
    assert ("cut",) not in kit.events and child.state == children.UP  # (nothing else done on that thread)
    keeper.tick()
    assert ("cut",) in kit.events and paths.STOP.exists() and not keeper._stop_by_hand()
    assert child.state == children.STOPPING
    _player_log("player stopped")
    first.proc.code = 0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, "stopped by `ctl stop --now`")
    assert kit.released == [] and kit.stops == []
    keeper.restart("player", "its plans time out")  # (not by a restart either)
    _ran(kit, keeper, kit.clock.t + 900.0)
    assert kit.spawns.count("player") == 1
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and not paths.STOP.exists()
    second = kit.spawns.last("player")  # (one that doesn't stop)
    _player_log("player started; ...")
    keeper.hold_player("stopped by `ctl stop --now`")
    _ran(kit, keeper, kit.clock.t + children.PLAYER_STOP_S + 2.0)
    assert ("terminate", "player", second.proc.pid, threading.current_thread().name) in kit.events
    assert len(kit.released) == 1 and child.state == HELD and child.hold == children.HOLD_HAND
    keeper.unhold("player", "ctl resume")
    keeper.tick()
    _player_log("player started; ...", "Traceback (most recent call last):")  # (one down: in its backoff)
    kit.spawns.last("player").proc.code = 1
    keeper.tick()
    _player_log("player started; ...", "Traceback (most recent call last):")
    kit.spawns.last("player").proc.code = 1
    keeper.tick()
    assert child.state == children.BACKOFF
    keeper.hold_player("stopped by `ctl stop --now`")
    _ran(kit, keeper, kit.clock.t + 120.0)
    assert kit.spawns.count("player") == 4 and child.state == HELD and child.hold == children.HOLD_HAND


def test_ctl_resume_while_a_held_player_is_still_stopping_starts_it_again_at_its_end(kit):
    """`ctl resume` (`unhold`: C27's route once the Supervisor resumed) before a player held by hand has ended, as a
    hung player's stop takes up to PLAYER_STOP_S: held by a restart the controller asked that found someone's lab/STOP
    (the controller told then), or by the hard stop's hold (`hold_player`, the Keeper's own STOP). The resume lifts the
    STOP there as it's asked, the person's too: at its end the player is started again, that STOP deleted first, no
    second hard stop posted, nothing let go of after its clean end. A STOP touched after the resume, while it's still
    stopping, is by hand again: held at its end and the controller told."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    for hold in ("a restart's, by hand", "the hard stop's"):
        first = kit.spawns.last("player")
        _player_log("player started; ...", "ran plan_1: ok")
        if hold == "the hard stop's":
            keeper.hold_player("stopped by `ctl stop --now`")
        else:
            _hand_stop()
            keeper.restart("player", "its plans time out")
        kit.clock.t += 1.0
        keeper.tick()
        assert child.state == children.STOPPING and child.holding is not None and paths.STOP.exists(), hold
        told = list(kit.stops)
        assert told == (["lab/STOP"] if hold.endswith("by hand") else [])
        keeper.unhold("player", "ctl resume")
        kit.clock.t += 1.0
        keeper.tick()
        assert child.holding is None and kit.spawns.last("player") is first  # (started again once it's stopped)
        _player_log("player stopped")
        first.proc.code = 0
        kit.clock.t += 1.0
        keeper.tick()
        assert kit.spawns.last("player") is not first and child.state == children.UP, hold
        assert not paths.STOP.exists() and kit.stops == told and kit.released == [], hold
        kit.stops.clear()
    second = kit.spawns.last("player")
    _player_log("player started; ...")
    _hand_stop()
    keeper.restart("player", "its plans time out")
    kit.clock.t += 1.0
    keeper.tick()
    keeper.unhold("player", "ctl resume")
    kit.clock.t += 1.0
    keeper.tick()
    again = paths.STOP.stat().st_mtime_ns + 2_000_000_000  # (someone's `stop-player` again, after the resume)
    os.utime(paths.STOP, ns=(again, again))
    _player_log("player stopped")
    second.proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.spawns.count("player") == 3 and paths.STOP.exists() and kit.stops == ["lab/STOP", "lab/STOP"]


def _hand_stop_again() -> int:
    """Someone's lab/STOP touched again, seconds after the one there (a time no touch before gave it): its time."""
    again = paths.STOP.stat().st_mtime_ns + 5_000_000_000
    os.utime(paths.STOP, ns=(again, again))
    return again


def _asked(fn, *args) -> None:
    """`fn(*args)` asked from the control pipe's thread (C27's routes), and waited for."""
    asked = threading.Thread(target=fn, args=args, name="agent-ctl-1")
    asked.start()
    asked.join()


def test_a_stop_by_hand_after_ctl_resume_is_asked_holds_the_player_down_again(kit, monkeypatch):
    """`ctl resume` (`unhold`, from the control pipe's thread) lifts the lab/STOP there as it's asked, its time read
    then: someone's stop touched after it, before the main thread's tick applies it (`stop-player` again within that
    second) or as that tick starts the player (between its look at lab/STOP and its delete), is by hand all the same:
    kept, never deleted unread as the player is started, the player held by hand again and the controller told
    (HardStop: the Supervisor, resumed, halts again); a `ctl resume` after it starts it."""
    from gamelab.control import player as player_mod
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    _player_log("player started; ...", "ran plan_1: ok", "player stopped")
    _hand_stop()  # (the person's first `stop-player`)
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert (child.state, child.hold) == (HELD, children.HOLD_HAND) and kit.stops == ["lab/STOP"]
    kit.stops.clear()
    _asked(keeper.unhold, "player", "ctl resume")
    kit.clock.t += 0.5
    again = _hand_stop_again()  # (after the resume was asked, before the tick that applies it)
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.spawns.count("player") == 1 and paths.STOP.stat().st_mtime_ns == again and kit.stops == ["lab/STOP"]
    _ran(kit, keeper, kit.clock.t + 120.0)
    assert kit.spawns.count("player") == 1 and kit.stops == ["lab/STOP"] and kit.released == []
    real_running = player_mod.running

    def running(name=None):  # (asked between the tick's look at lab/STOP and its delete: the person's touch then)
        again.append(_hand_stop_again())
        return real_running(name)
    again = []
    monkeypatch.setattr(player_mod, "running", running)
    _asked(keeper.unhold, "player", "ctl resume")
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND) and len(again) == 1
    assert kit.spawns.count("player") == 1 and paths.STOP.stat().st_mtime_ns == again[0]
    assert kit.stops == ["lab/STOP", "lab/STOP"] and not paths.STOP.with_name("STOP" + children.STOP_TAKEN).exists()
    monkeypatch.setattr(player_mod, "running", real_running)
    _asked(keeper.unhold, "player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and not paths.STOP.exists()


@pytest.mark.parametrize("hold", ["a restart's, by hand", "the hard stop's"])
def test_a_stop_by_hand_after_ctl_resume_is_asked_holds_a_player_still_stopping_again(kit, hold):
    """The same for a player a hold is still stopping (a hung one's stop takes up to PLAYER_STOP_S): the tick that
    applies `ctl resume` takes as the Keeper's own only the lab/STOP there as it was asked (or the Keeper's); someone's
    touched since is by hand: the player held by hand at its end, its STOP kept, the controller told at that tick, not
    started again; a second `ctl resume` starts it."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child, first = keeper.children["player"], kit.spawns.last("player")
    _player_log("player started; ...", "ran plan_1: ok")
    if hold == "the hard stop's":
        _asked(keeper.hold_player, "stopped by `ctl stop --now`")
    else:
        _hand_stop()
        keeper.restart("player", "its plans time out")
    kit.clock.t += 1.0
    keeper.tick()
    assert child.state == children.STOPPING and child.holding is not None and paths.STOP.exists()
    kit.stops.clear()
    _asked(keeper.unhold, "player", "ctl resume")
    kit.clock.t += 0.5
    again = _hand_stop_again()  # (the person's `stop-player` after the resume was asked, before the tick)
    keeper.tick()
    assert child.holding == children.BY_HAND and child.asked is None and kit.stops == ["lab/STOP"]
    _player_log("player stopped")
    first.proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.spawns.count("player") == 1 and paths.STOP.stat().st_mtime_ns == again and kit.stops == ["lab/STOP"]
    assert kit.released == []
    _asked(keeper.unhold, "player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and not paths.STOP.exists()


@pytest.mark.parametrize("player", ["ended, not seen yet", "still running", "in its backoff"])
def test_ctl_resume_lifts_a_stop_by_hand_whatever_the_player_is_doing_as_the_tick_comes(kit, player):
    """Someone's lab/STOP (`stop-player` with a silent agent, the file touched), then `ctl resume` (`unhold`, C27's
    route once the controller answered: "nothing to resume" while it hunts, the Keeper not having told it yet) before
    the Keeper's next tick has seen the player end on that STOP (up to KEEP_S), or while the player still runs or waits
    out its backoff: the resume lifts that STOP all the same (its time read as it was asked), so the player's end or its
    backoff restarts it by its policy, that STOP deleted first, and it's neither held by hand nor the controller told of
    a hard stop after the resume. A STOP touched by someone after the resume was asked is by hand all the same: the
    player held at its end, the controller told."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    if player == "in its backoff":
        for _ in range(2):  # (two crashes: its next start 2 s off)
            _player_log("player started; ...", "Traceback (most recent call last):")
            kit.spawns.last("player").proc.code = 1
            kit.clock.t += 1.0
            keeper.tick()
        assert child.state == children.BACKOFF
    else:
        _player_log("player started; ...", "ran plan_1: ok")
    n, released, first = kit.spawns.count("player"), len(kit.released), kit.spawns.last("player")
    _hand_stop()
    if player == "ended, not seen yet":
        _player_log("player stopped")
        first.proc.code = 0
    _asked(keeper.unhold, "player", "ctl resume")  # (its time read now: the STOP it lifts)
    kit.clock.t += 0.5
    keeper.tick()
    assert kit.stops == [] and child.hold != children.HOLD_HAND
    assert "agent: player: lab/STOP lifted (ctl resume): it's restarted by its policy" in kit.lines
    if player == "still running":  # (it stops on that STOP after the tick that applied the resume)
        assert child.state == children.UP and kit.spawns.count("player") == n
        _player_log("player stopped")
        first.proc.code = 0
    _ran(kit, keeper, kit.clock.t + 5.0)
    assert kit.stops == [] and kit.spawns.count("player") == n + 1 and child.state == children.UP
    assert not paths.STOP.exists() and len(kit.released) == released
    second = kit.spawns.last("player")
    _player_log("player started; ...")
    _hand_stop()
    _asked(keeper.unhold, "player", "ctl resume")
    _hand_stop_again()  # (someone's stop again, after the resume was asked)
    _player_log("player stopped")
    second.proc.code = 0
    kit.clock.t += 0.5
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, children.BY_HAND)
    assert kit.stops == ["lab/STOP"] and kit.spawns.count("player") == n + 1 and paths.STOP.exists()


def test_no_player_is_started_between_the_hard_stops_ask_and_the_tick_that_applies_it(kit, monkeypatch):
    """`ctl stop --now` asked just as the main thread is about to start the player (here as its tick finds the Lie
    Detector's alarm cleared, which held it: after that tick took the requests queued): the hold's lab/STOP, touched at
    once on the asking thread, is kept and no player is started, so nothing is played until the next tick applies the
    hold and holds it (by the hold's why: the controller isn't told, it asked); `ctl resume` starts it, that STOP
    deleted first."""
    keeper = kit.keeper(viewer="off")
    keeper.start("player")
    child = keeper.children["player"]
    _player_log("player started; ...", "stopping with the Lie Detector alarm up (locked)", "player stopped")
    kit.alarm["up"] = True
    kit.spawns.last("player").proc.code = 0
    keeper.tick()
    assert child.hold == children.HOLD_ALARM
    asks = []

    def alarm_up():  # (cleared, and the hard stop asked from the control pipe's thread just then)
        if not asks:
            asks.append("ctl stop --now")
            _asked(keeper.hold_player, "stopped by `ctl stop --now`")
        return False
    monkeypatch.setattr(client, "alarm_up", alarm_up)
    kit.clock.t += 1.0
    keeper.tick()
    assert asks and kit.spawns.count("player") == 1 and paths.STOP.exists() and child.state == children.DOWN
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold, child.why) == (HELD, children.HOLD_HAND, "stopped by `ctl stop --now`")
    _ran(kit, keeper, kit.clock.t + 120.0)
    assert kit.spawns.count("player") == 1 and paths.STOP.exists() and kit.stops == [] and kit.released == []
    _asked(keeper.unhold, "player", "ctl resume")
    keeper.tick()
    assert kit.spawns.count("player") == 2 and child.state == children.UP and not paths.STOP.exists()


def test_a_cut_that_fails_loses_neither_the_stop_nor_the_requests_after_it(kit, monkeypatch):
    """The cut before a stop fails (a .cancel the inbox won't take): lab/STOP is touched first all the same (the
    player reads it inside a plan too: the plan playing cut short at once), the failure said, and the hard stop's hold
    (C27's `ctl stop --now`) stands: the player held by hand at its end. Each request queued is applied on its own, so
    one that fails (lab/STOP that can't be touched, for a restart of the player) loses none after it (a restart of
    perceive), and the player whose STOP failed is still killed PLAYER_STOP_S after the ask and started again; a hold
    whose STOP fails, as it's asked (on the asking thread) and at the tick that applies it, is said each time and
    recorded all the same (killed past PLAYER_STOP_S, then held by hand)."""
    def cut():
        raise PermissionError("lab/inbox/0001_walk.cancel: in use")
    monkeypatch.setattr(client, "cut_running", cut)
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    keeper.start("player")
    child, first, perceive = keeper.children["player"], kit.spawns.last("player"), kit.spawns.last("perceive")
    _player_log("player started; ...")
    keeper.hold_player("stopped by `ctl stop --now`")
    keeper.restart("perceive", "its client hears nothing")
    kit.clock.t += 1.0
    keeper.tick()
    assert paths.STOP.exists() and child.state == children.STOPPING and child.holding == "stopped by `ctl stop --now`"
    assert perceive.proc.code == 1  # (killed for its restart: the request after the hold applied)
    assert ("agent: the player's plans not cut (PermissionError: lab/inbox/0001_walk.cancel: in use): lab/STOP "
            "stops it all the same") in kit.lines
    _player_log("player stopped")
    first.proc.code = 0
    kit.clock.t += 1.0
    keeper.tick()
    assert (child.state, child.hold) == (HELD, children.HOLD_HAND) and kit.spawns.count("player") == 1
    assert kit.spawns.count("perceive") == 2
    # A request that fails: the player's restart, lab/STOP not touched (once); perceive's restart after it applied.
    keeper.unhold("player", "ctl resume")
    kit.clock.t += 1.0
    keeper.tick()
    second, perceive = kit.spawns.last("player"), kit.spawns.last("perceive")
    _player_log("player started; ...")
    stop_path, failing = paths.STOP, [1]  # (the touches of lab/STOP still to fail)

    class Unwritable(type(stop_path)):
        def touch(self, *a, **k):
            if failing[0] > 0:
                failing[0] -= 1
                raise PermissionError(f"{self.name}: access denied")
            return super().touch(*a, **k)
    monkeypatch.setattr(paths, "STOP", Unwritable(stop_path))
    keeper.restart("player", "its plans time out")
    keeper.restart("perceive", "its client hears nothing")
    kit.clock.t += 1.0
    asked = kit.clock.t
    keeper.tick()
    assert failing == [0] and perceive.proc.code == 1 and not stop_path.exists()
    assert any(line.startswith("agent: player's restart (its plans time out) failed: PermissionError")
               for line in kit.lines)
    _ran(kit, keeper, asked + children.PLAYER_STOP_S + 1.0)  # (a hung player: never stops by itself)
    assert ("terminate", "player", second.proc.pid, threading.current_thread().name) in kit.events
    assert kit.spawns.count("player") == 3 and child.state == children.UP and len(kit.released) == 1
    # The hard stop's hold whose STOP fails as it's asked and again at the tick: each said, the hold recorded first
    # stands, the player killed past PLAYER_STOP_S and held by hand, never started again.
    third = kit.spawns.last("player")
    _player_log("player started; ...")
    failing[0] = 2
    keeper.hold_player("stopped by `ctl stop --now`")
    assert failing == [1] and not stop_path.exists()
    assert ("agent: lab/STOP not touched as the hold was asked (PermissionError: STOP: access denied): the next tick "
            "touches it") in kit.lines
    kit.clock.t += 1.0
    asked = kit.clock.t
    keeper.tick()
    assert failing == [0] and child.holding == "stopped by `ctl stop --now`" and child.state == children.STOPPING
    assert any(line.startswith("agent: player's hold (stopped by `ctl stop --now`) failed: PermissionError")
               for line in kit.lines)
    _ran(kit, keeper, asked + children.PLAYER_STOP_S + 1.0)
    assert ("terminate", "player", third.proc.pid, threading.current_thread().name) in kit.events
    assert (child.state, child.hold) == (HELD, children.HOLD_HAND) and kit.spawns.count("player") == 3
    assert len(kit.released) == 2


def test_the_snapshot_is_read_from_another_thread_while_the_main_thread_changes_the_children(kit):
    """`ctl status` (Agent.children, the control pipe's thread) reads the Keeper while its main thread restarts
    children: each child's restarts copied whole before they're counted, never "deque mutated during iteration" (with
    threads switching every microsecond, the count made over the deque itself raised within a few thousand reads)."""
    import sys
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    restarts, stop = keeper.children["perceive"].restarts, threading.Event()

    def main_thread():
        while not stop.is_set():
            restarts.append(kit.clock.t)
            if len(restarts) > 6:
                restarts.popleft()
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    churn = threading.Thread(target=main_thread, name="MainThread-stand-in")
    churn.start()
    try:
        for _ in range(20000):
            assert keeper.snapshot()["perceive"]["restarts"] <= 7
    finally:
        stop.set()
        churn.join()
        sys.setswitchinterval(switch)


# --- the viewer ---------------------------------------------------------------------------------------------------

def test_the_viewer_closed_by_hand_stays_closed(kit):
    keeper = kit.keeper(viewer="web")
    keeper.start("viewer")
    first = kit.spawns.last("viewer")
    assert first.argv[6:] == ["web", "--host", "127.0.0.1", "--port", "8765"] and first.kill
    assert first.log == paths.VIEWER_LOG and first.inherit == {}
    first.proc.code = 0  # ("closing the window stops it too")
    keeper.tick()
    _ran(kit, keeper, kit.clock.t + 3600.0)
    assert kit.spawns.count("viewer") == 1 and keeper.children["viewer"].state == HELD
    assert "closed by hand" in keeper.children["viewer"].why


def test_the_viewer_given_up_after_3_crashes_in_10_minutes(kit):
    """Its three restarts within 10 minutes used (2, 10, 30 s), its next end gives it up."""
    keeper = kit.keeper(viewer="web")
    keeper.start("viewer")
    waits = []
    for _ in range(3):
        kit.spawns.last("viewer").proc.code = 1
        crashed, n = kit.clock.t, kit.spawns.count("viewer")
        keeper.tick()
        while kit.spawns.count("viewer") == n:
            kit.clock.t += 1.0
            keeper.tick()
        waits.append(kit.clock.t - crashed)
    assert waits == [2.0, 10.0, 30.0]
    kit.spawns.last("viewer").proc.code = 1
    keeper.tick()
    child = keeper.children["viewer"]
    assert child.state == children.GIVEN_UP and child.why.startswith("given up: it ended 4 times within 10 minutes")
    _ran(kit, keeper, kit.clock.t + 3600.0)
    assert kit.spawns.count("viewer") == 4


def test_the_viewer_waits_while_its_port_is_taken(kit):
    kit.port["free"] = False  # (a `gamelab web` of the user's own)
    keeper = kit.keeper(viewer="web")
    keeper.start("viewer")
    child = keeper.children["viewer"]
    assert kit.spawns.count("viewer") == 0 and child.state == HELD and "port 8765 taken" in child.why
    _ran(kit, keeper, kit.clock.t + 2 * children.HELD_AGAIN_S)
    assert kit.spawns.count("viewer") == 0
    kit.port["free"] = True
    _ran(kit, keeper, kit.clock.t + children.HELD_AGAIN_S)
    assert kit.spawns.count("viewer") == 1 and child.state == children.UP


def test_the_minimap_viewer_waits_for_the_game_window(kit):
    kit.game["there"] = False
    keeper = kit.keeper(viewer="minimap")
    keeper.start("viewer")
    assert kit.spawns.count("viewer") == 0 and "no game window" in keeper.children["viewer"].why
    _ran(kit, keeper, kit.clock.t + 30.0)
    assert kit.spawns.count("viewer") == 0
    kit.game["there"] = True
    _ran(kit, keeper, kit.clock.t + children.GAME_AGAIN_S)
    assert kit.spawns.last("viewer").argv[6:] == ["minimap", "--map", "10002073", "--host", "127.0.0.1", "--port",
                                                   "8765"]


# --- from the controller, and each child's environment -------------------------------------------------------------

def test_restart_requests_from_the_controller_are_applied_on_the_main_thread(kit):
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    first = kit.spawns.last("perceive")
    asked = threading.Thread(target=lambda: keeper.restart("perceive", "its client hears nothing"), name="ctl")
    asked.start()
    asked.join()
    assert first.proc.code is None and not [e for e in kit.events if e[0] == "terminate"]  # (not on that thread)
    keeper.tick()
    assert first.proc.code == 1 and ("terminate", "perceive", first.proc.pid, threading.current_thread().name) \
        in kit.events
    keeper.tick()
    assert kit.spawns.count("perceive") == 2  # (asked: at once)
    assert "agent: perceive: restarted: its client hears nothing" in kit.lines


def test_child_env_sets_the_character_unbuffered_one_blas_thread_and_drops_gamelab_perceive(kit, monkeypatch):
    base = {"PATH": "C:\\x", service.WHICH: "saved", character.ENV: "thief", "OPENBLAS_NUM_THREADS": "8"}
    env = children.child_env(base, "magician", pid=4242)
    assert env == {"PATH": "C:\\x", character.ENV: "magician", "PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1",
                   winsec.AGENT_CHILD_ENV: "4242"}
    assert children.child_env({}, "thief")[winsec.AGENT_CHILD_ENV] == str(os.getpid())
    # A child started by the Keeper gets it, the agent's environment underneath (its character always named).
    monkeypatch.setenv(service.WHICH, "saved")
    keeper = kit.keeper(viewer="off")
    keeper.start("perceive")
    env = kit.spawns.last("perceive").env
    assert env[character.ENV] == "magician" and service.WHICH not in env and env["PYTHONUNBUFFERED"] == "1"
    assert env[winsec.AGENT_CHILD_ENV] == str(os.getpid())


def test_each_childs_command_by_the_settings(kit, monkeypatch):
    """perceive on the controller's map (none: its own default), without the rolling recording when [recording] says
    so; the viewer by [agent] (off: none)."""
    off = settings.Features(recording=settings.Recording(rolling=False),
                            agent=settings.AgentSettings(viewer="off"))
    specs = children.specs(off, lambda: None)
    assert set(specs) == {"perceive", "player"} and specs["perceive"].argv() == ["perceive", "--no-record"]
    there = children.specs(settings.Features(agent=settings.AgentSettings(viewer_host="0.0.0.0", viewer_port=9000)),
                           lambda: 10000012)
    assert there["perceive"].argv() == ["perceive", "--map", "10000012"]
    assert there["viewer"].argv() == ["web", "--host", "0.0.0.0", "--port", "9000"]
    assert there["viewer"].serves == ("0.0.0.0", 9000) and there["viewer"].game is None
    assert [c for c in children.ORDER if c in there] == ["perceive", "player", "viewer"]


def test_a_port_is_free_until_something_listens_on_it():
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))  # (a port Windows picks: never 8765)
        server.listen()
        port = server.getsockname()[1]
        assert children.port_free("127.0.0.1", port) is False
    assert children.port_free("127.0.0.1", port) is True


def test_the_keepers_snapshot_and_the_markers_children(kit):
    keeper = kit.keeper(viewer="web")
    for name in children.ORDER:
        keeper.start(name)
    kit.clock.t += 12.0
    snap = keeper.snapshot()
    assert {name: (s["state"], s["up_s"], s["restarts"]) for name, s in snap.items()} == {
        "perceive": ("up", 12.0, 0), "player": ("up", 12.0, 0), "viewer": ("up", 12.0, 0)}
    assert keeper.pids() == {name: {"pid": kit.spawns.last(name).proc.pid, "created": 7} for name in children.ORDER}
    keeper.close()
    assert ("handle closed", 99) in kit.events  # (the agent's own handle, the player's leash's)
