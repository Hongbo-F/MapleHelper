"""A plan that takes over from the running one (a splice: control.client.splice, control.player's Player.run): the
navigator's chains replanned while one runs (control.navigator.REPLAN) are handed over with no key let go between. And
every plan the player played recorded as its result is read (telemetry's `plan`, from 2026-11-17: control.client.wait),
from its send to the player taking it and to its first key, on time.perf_counter, one clock for every process."""

import contextlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from gamelab import telemetry
from gamelab.control import client
from gamelab.control import player as player_mod
from gamelab.control.alarm import LIE_CURSOR, LIE_DETECTOR_ERROR, LIE_OK
from gamelab.control.player import Alarm, Player, allowed_keys


def _player(monkeypatch, tmp_path, flag=None, keys=None):
    """A Player whose keys go to `sent` (name, down) and whose inbox and outbox are tmp_path's, the game in front."""
    from maplehelper.keys import parse
    sent = []
    inbox, outbox = tmp_path / "inbox", tmp_path / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    for mod in (player_mod, client):
        monkeypatch.setattr(mod, "INBOX", inbox)
        monkeypatch.setattr(mod, "OUTBOX", outbox)
    monkeypatch.setattr(player_mod, "ALARM", tmp_path / "ALARM.json")
    monkeypatch.setattr(client, "ALARM", tmp_path / "ALARM.json")
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect",
                        lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down)))
    allowed = allowed_keys(keys) if keys is not None else {k: parse(k) for k in ("right", "left", "alt", "z", "f")}
    return Player(allowed, "Game", flag, keys=keys, log=lambda m: None), sent, inbox, outbox


def _splice_later(inbox, running: str, delay: float, plan: dict) -> threading.Timer:
    """Write a splice into plan `running` after `delay` s, as client.splice does (its tmp file, then in place)."""
    def put():
        tmp = inbox / f"{running}.splice.tmp"
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        tmp.replace(inbox / f"{running}.splice")
    timer = threading.Timer(delay, put)
    timer.start()
    return timer


class _Watch:
    """The Lie Detector's watch as the served player's loop asks it (control.player._serve): it has looked at the game,
    records nothing, and runs until the test lets the loop end (`cleared`)."""
    recording = test_ended = None

    def __init__(self):
        self.looked, self.cleared, self.stopped = threading.Event(), threading.Event(), threading.Event()
        self.looked.set()

    def is_alive(self):
        return True

    def join(self, timeout=None):
        pass


@contextlib.contextmanager
def _serving(monkeypatch, tmp_path, p):
    """Player `p` served by its loop (control.player._serve: its inbox looked at every 10 ms, each plan claimed, played
    and answered) on a thread of its own until the block ends."""
    monkeypatch.setattr(player_mod, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(player_mod, "PLAYER_LOG", tmp_path / "player.log")
    monkeypatch.setattr(player_mod.win32, "precise_timers", contextlib.nullcontext)
    watch = _Watch()
    thread = threading.Thread(target=player_mod._serve, args=(p, watch, time.monotonic()), name="served-player",
                              daemon=True)
    thread.start()
    try:
        yield
    finally:
        watch.cleared.set()
        thread.join(10)


def _claim(inbox, plan_id: str) -> dict:
    """Plan `plan_id` taken from the inbox as the served player takes it (control.player._serve): its file renamed
    .running and read, with its id and when it was taken."""
    running = inbox / f"{plan_id}.running"
    (inbox / f"{plan_id}.json").replace(running)
    taken = time.perf_counter()
    return dict(json.loads(running.read_text(encoding="utf-8")), id=plan_id, taken=taken)


def _plans(records) -> list[dict]:
    return [r for r in records if r["topic"] == "plan"]


def test_a_plan_cancelled_before_its_first_key_presses_nothing_and_is_answered(monkeypatch, tmp_path):
    """`gamelab stop` (client.cut_running) on a plan the player has yet to take: its sender gets its answer, at once and
    with nothing pressed, not a wait of 120 s for a plan withdrawn."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], lead_ms=0, focus=False, name="throw")
    client.cut_running()
    plan = json.loads((inbox / f"{plan_id}.json").read_text())
    (inbox / f"{plan_id}.json").replace(inbox / f"{plan_id}.running")  # (taken: control.player's serve)
    result = p.run(dict(plan, id=plan_id))
    assert sent == [] and result["problems"] == ["cancelled"] and not (inbox / f"{plan_id}.cancel").exists()


def test_a_splice_takes_over_at_its_time_with_the_arrow_held_kept_down(monkeypatch, tmp_path):
    """Mid-plan, a splice into it takes over at its at_ms of the running plan's clock: the running plan's keys after it
    don't go, the arrow both hold isn't let go (no 'up' for it, no second 'down'), a key the running plan holds that the
    new one doesn't is let go, and the new plan's events play from then on (its clock's start the splice's time). The
    running plan is answered at once with SPLICED (the new id, its at_ms, how late), the new one as any (the last plan's
    result, its id for serve), each with its own .running while it plays."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [100, "z", "down"], [400, "z", "up"], [900, "right", "up"]],
           "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 250, "held": ["right"], "events": [[0, "right", "down"], [100, "alt", "down"],
                                                                     [140, "alt", "up"], [300, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.12, new)
    started = time.perf_counter()
    result = p.run(old)
    took = time.perf_counter() - started
    assert result["id"] == "new" and result["problems"] == []
    assert [e[1:] for e in result["sent"]] == [["right", "down"], ["alt", "down"], ["alt", "up"], ["right", "up"]]
    assert sent == [("right", True), ("z", True), ("z", False), ("alt", True), ("alt", False), ("right", False)]
    assert 0.5 <= took < 0.8  # (250 ms into the old plan, then the new one's 300)
    answered = json.loads((outbox / "old.json").read_text())
    assert answered["problems"] == [client.SPLICED] and answered["spliced"]["to"] == "new"
    assert answered["spliced"]["at_ms"] == 250 and answered["spliced"]["late_ms"] < 20
    assert [e[1:] for e in answered["sent"]] == [["right", "down"], ["z", "down"]]
    assert not (inbox / "old.running").exists() and (inbox / "new.running").exists()  # (serve answers the new one)
    assert not (inbox / "old.splice").exists()


def test_a_splice_at_a_plans_end_carries_it_on_with_no_key_let_go_between(monkeypatch, tmp_path):
    """A splice whose time is the running plan's end (or past it): taken as its continuation, the keys held until it, so
    the arrow held through the end isn't let go (the end_ms queue let go of every key between two plans)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"]], "end_ms": 200, "capture": {"lead_ms": 0}}
    new = {"id": "next", "at_ms": 260, "held": ["right"], "events": [[100, "right", "up"]], "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.05, new)
    started = time.perf_counter()
    result = p.run(old)
    assert result["id"] == "next" and 0.33 <= time.perf_counter() - started < 0.6
    assert sent == [("right", True), ("right", False)]  # (down once, up once: nothing let go at the old plan's end)
    assert json.loads((outbox / "old.json").read_text())["spliced"]["to"] == "next"


def test_a_splice_seen_late_takes_over_at_once_and_says_how_late(monkeypatch, tmp_path):
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [600, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "late", "at_ms": 50, "held": ["right"], "events": [[0, "right", "down"], [50, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.2, new)
    p.run(old)
    late = json.loads((outbox / "old.json").read_text())["spliced"]["late_ms"]
    assert 120 <= late < 260, late
    assert sent == [("right", True), ("right", False)]


def test_a_malformed_or_disallowed_splice_is_refused_and_the_running_plan_plays_on(monkeypatch, tmp_path):
    """A splice is checked as any plan (player.validate: its keys allowed, its times sorted): refused, it's answered with
    the error under its own id and dropped, and the running plan plays on to its end as it was."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "right", "down"], [300, "right", "up"]], "capture": {"lead_ms": 0}}
    bad = {"id": "bad", "at_ms": 100, "held": [], "events": [[0, "ctrl", "down"], [40, "ctrl", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.03, bad)
    result = p.run(old)
    assert "id" not in result and result["problems"] == []
    assert sent == [("right", True), ("right", False)]
    assert "not allowed" in json.loads((outbox / "bad.json").read_text())["error"]


def test_the_alarm_stops_a_spliced_plan_and_with_it_up_no_splice_but_its_kinds_is_taken(monkeypatch, tmp_path):
    """The Lie Detector's alarm halts a spliced plan as any (every key let go), and a splice that comes with the alarm up
    is refused unless it's of a kind that goes then (alarm.PLAN_KINDS: alarm_refusal), so nothing else is pressed."""
    flag = Alarm()
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path, flag)
    old = {"id": "old", "events": [[0, "right", "down"], [2000, "right", "up"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 100, "held": ["right"], "events": [[0, "right", "down"], [1500, "right", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    _splice_later(inbox, "old", 0.03, new)
    threading.Timer(0.3, flag.set).start()
    result = p.run(old)
    assert result["id"] == "new" and result["error"] == LIE_DETECTOR_ERROR
    assert sent == [("right", True), ("right", False)]  # (let go at the alarm, nothing after)
    # With the alarm up already: a splice of no kind is refused, nothing pressed
    p2, sent2, inbox2, outbox2 = _player(monkeypatch, tmp_path / "two")
    p2.alarm.set()
    refused = p2._splice_refusal({"id": "x", "events": [[0, "right", "down"], [40, "right", "up"]],
                                  "capture": {"lead_ms": 0}}, during=True)
    assert refused == LIE_DETECTOR_ERROR and sent2 == []


def test_the_client_hands_a_splice_over_and_withdraws_one_not_taken(monkeypatch, tmp_path):
    """client.splice writes `{running}.splice` (no *.json: never a plan of its own), refused with the alarm up as `send`
    is; cancelling a splice the player hasn't taken withdraws it and cuts the plan it was to take over from short;
    `taken` reads that plan's result: SPLICED to it, taken; over without it, never (the splice withdrawn)."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(client, "check_alarm", lambda: None)
    (inbox / "a.running").write_text("")
    sid = client.splice("a", [[0, "right", "down"]], 120, ["right"], end_ms=300, name="flow")
    assert (inbox / "a.splice").exists() and not list(inbox.glob("*.json"))
    plan = json.loads((inbox / "a.splice").read_text())
    assert plan["id"] == sid and plan["at_ms"] == 120 and plan["held"] == ["right"] and plan["end_ms"] == 300
    assert client.taken(sid) is None  # (its plan still runs)
    assert client.cancel(sid) is True  # withdrawn: no result will come for it ...
    assert not (inbox / "a.splice").exists() and (inbox / "a.cancel").exists()  # ... and the plan it was for cut
    (outbox / "a.json").write_text(json.dumps({"sent": [], "problems": ["cancelled"]}))
    assert client.taken(sid) is False
    # Taken: the plan it was for answered SPLICED to it
    (inbox / "b.running").write_text("")
    sid2 = client.splice("b", [], 0, [], name="flow")
    (inbox / "b.splice").unlink()  # (the player claimed it)
    (outbox / "b.json").write_text(json.dumps({"sent": [], "problems": [client.SPLICED], "spliced": {"to": sid2}}))
    assert client.taken(sid2) is True
    # Over first, never taken: the splice withdrawn
    (inbox / "c.running").write_text("")
    sid3 = client.splice("c", [], 0, [], name="flow")
    (outbox / "c.json").write_text(json.dumps({"sent": [], "problems": []}))
    assert client.taken(sid3) is False and not (inbox / "c.splice").exists()
    monkeypatch.setattr(client, "check_alarm", lambda: (_ for _ in ()).throw(client.LieDetectorAlarm("up")))
    with pytest.raises(client.LieDetectorAlarm):
        client.splice("c", [], 0, [])


def test_can_splice_follows_the_players_info_file(monkeypatch, tmp_path):
    """client.can_splice: a player that takes splices says so in paths.PLAYER_INFO as it starts (its pid, alive); none,
    a dead pid, or one that doesn't say splice: no (the navigator cuts and sends at once)."""
    info = tmp_path / "player.json"
    monkeypatch.setattr(client, "PLAYER_INFO", info)
    monkeypatch.setattr(client, "_INFO", {"stamp": None, "can": False})
    assert client.can_splice() is False
    info.write_text(json.dumps({"splice": 1, "pid": os.getpid(), "started": time.time()}))
    assert client.can_splice() is True
    time.sleep(0.02)
    info.write_text(json.dumps({"splice": 1, "pid": 2 ** 30, "started": time.time(), "x": 1}))  # (no such process)
    assert client.can_splice() is False
    info.unlink()
    assert client.can_splice() is False


def test_a_splice_during_a_mouse_trail_takes_over_before_the_next_event(monkeypatch, tmp_path):
    """A trail waits through the plan's own wait: a splice due during it takes over before the old plan's next key."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    old = {"id": "old", "events": [[0, "mouse", 100, 100], [0, "f", "down"]], "capture": {"lead_ms": 0}}
    new = {"id": "new", "at_ms": 0, "held": [], "events": [[0, "alt", "down"], [40, "alt", "up"]],
           "capture": {"lead_ms": 0}}
    (inbox / "old.running").write_text("")
    (inbox / "old.splice").write_text(json.dumps(new))
    monkeypatch.setattr(player_mod.window, "move_cursor", lambda x, y, wait: wait(time.perf_counter()))

    result = p.run(old)

    assert result["id"] == "new" and result["problems"] == []
    assert sent == [("alt", True), ("alt", False)]  # the old plan's f never goes after its interrupted mouse move
    answered = json.loads((outbox / "old.json").read_text())
    assert answered["sent"] == [] and answered["problems"] == [client.SPLICED]


# --- plan to first key: a `plan` record for each plan played (control.client.wait, from 2026-11-17) ---------------------

def test_a_played_plan_is_recorded_from_its_send_to_its_first_key(monkeypatch, tmp_path):
    """client.send writes when the plan was asked for into it (time.perf_counter), the served player hands that back
    with when it took the plan, started its clock and sent its first key (its result's `clock`), and client.wait records
    it as the result is read: one `plan` record, with the hand-off, the player's setup, the first key and that less the
    plan's own wait (its lead_ms and its first event's ms) in ms."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    seen, play = [], p.run
    monkeypatch.setattr(p, "run", lambda plan: seen.append(dict(plan)) or play(plan))
    with telemetry.captured() as records, _serving(monkeypatch, tmp_path, p):
        plan_id = client.send([[30, "z", "down"], [70, "z", "up"]], lead_ms=20, focus=False, name="throw")
        result = client.wait(plan_id, timeout=10)
    assert sent == [("z", True), ("z", False)] and plan_id not in client._SENT
    clock = result["clock"]
    assert seen[0]["asked"] == clock["asked"] and seen[0]["taken"] == clock["taken"]  # (serve's: its file claimed)
    assert clock["asked"] < clock["taken"] < clock["t0"] - 0.02 <= clock["first_key"] - 0.05
    [record] = _plans(records)
    assert {k: record[k] for k in ("id", "name", "kind", "n", "at_ms", "lead_ms", "spliced", "problems")} == {
        "id": plan_id, "name": "throw", "kind": None, "n": 2, "at_ms": 30, "lead_ms": 20, "spliced": False,
        "problems": []}
    assert 0 <= record["handoff_ms"] <= record["first_key_ms"] and record["setup_ms"] >= 0
    assert record["key_overhead_ms"] == pytest.approx(record["first_key_ms"] - 20 - 30, abs=1e-6)
    # (it's the hand-off and the setup, and the key's lateness: ms, never another clock's hours)
    assert record["handoff_ms"] + record["setup_ms"] - 0.01 <= record["key_overhead_ms"] < 2000


def test_a_splice_is_recorded_from_its_own_send_and_the_plan_it_took_over_from_as_cut(monkeypatch, tmp_path):
    """A splice (client.splice) is recorded as any plan from its own send, `spliced` in its record (its clock starts at
    its at_ms of the running plan's); the plan it took over from is recorded as its result is read (client.taken), its
    first key there and SPLICED among its problems."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records, _serving(monkeypatch, tmp_path, p):
        old = client.send([[0, "right", "down"], [3000, "right", "up"]], lead_ms=0, focus=False, name="flow")
        deadline = time.monotonic() + 10
        while not (inbox / f"{old}.running").exists() and time.monotonic() < deadline:  # (taken: playing)
            time.sleep(0.002)
        asking = time.perf_counter()
        new = client.splice(old, [[0, "right", "down"], [50, "right", "up"]], 100, ["right"], name="flow")
        result = client.wait(new, timeout=10)
        assert client.taken(new) is True
    assert sent == [("right", True), ("right", False)]
    by_id = {r["id"]: r for r in _plans(records)}
    assert set(by_id) == {old, new}
    cut, then = by_id[old], by_id[new]
    assert cut["spliced"] is False and cut["problems"] == [client.SPLICED] and cut["first_key_ms"] is not None
    assert then["spliced"] is True and then["problems"] == [] and then["n"] == 2 and then["lead_ms"] == 0
    clock = result["clock"]
    assert clock["asked"] >= asking - 1e-5  # its own send's, not the running plan's
    assert then["handoff_ms"] == pytest.approx((clock["taken"] - clock["asked"]) * 1000, abs=0.01)
    assert 0 <= then["handoff_ms"] <= then["first_key_ms"]


def test_a_splice_taken_but_cut_before_its_time_is_recorded_with_no_first_key(monkeypatch, tmp_path):
    """A splice the player has taken, cut short before it takes over (client.cancel: the plan it was for with it), is
    answered with nothing pressed and its times all the same: its record has its hand-off and no first key."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        old = client.send([[0, "right", "down"], [3000, "right", "up"]], lead_ms=0, focus=False, name="flow")
        plan = _claim(inbox, old)
        new = client.splice(old, [[0, "alt", "down"], [40, "alt", "up"]], 2000, ["right"], name="flow")
        refused = []

        def cut():  # once the player has taken it (to take over 2 s in)
            deadline = time.monotonic() + 10
            while not (inbox / f"{new}.running").exists() and time.monotonic() < deadline:
                time.sleep(0.002)
            refused.append(client.cancel(new))
        cutter = threading.Thread(target=cut)
        cutter.start()
        result = p.run(plan)
        cutter.join()
        player_mod._answer(inbox / f"{old}.running", result)
        assert client.wait(new, timeout=5)["problems"] == ["cancelled"]
        client.wait(old, timeout=5)
    assert refused == [False] and sent == [("right", True), ("right", False)]  # (taken: cut, not withdrawn)
    by_id = {r["id"]: r for r in _plans(records)}
    assert by_id[new]["spliced"] is True and by_id[new]["handoff_ms"] >= 0
    assert by_id[new]["first_key_ms"] is None and by_id[new]["key_overhead_ms"] is None
    assert by_id[old]["problems"] == ["cancelled"] and by_id[old]["first_key_ms"] is not None


def test_a_plan_cut_short_before_its_first_key_is_recorded_with_no_first_key(monkeypatch, tmp_path):
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], lead_ms=0, focus=False, name="throw")
        client.cut_running()  # (`gamelab stop`: its cancel file, read before its first key)
        player_mod._answer(inbox / f"{plan_id}.running", p.run(_claim(inbox, plan_id)))
        client.wait(plan_id, timeout=5)
    [record] = _plans(records)
    assert sent == [] and record["problems"] == ["cancelled"] and record["handoff_ms"] >= 0
    assert record["first_key_ms"] is None and record["key_overhead_ms"] is None


def test_the_lie_detectors_plans_go_as_they_were_with_no_record(monkeypatch, tmp_path):
    """The Lie Detector's cursor and OK plans (alarm.LIE_CURSOR, LIE_OK) aren't stamped (their plans as before:
    tests/test_alarm.py, tests/test_violetta.py) and get no `plan` record, though the player hands its times back for
    every plan it plays."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.window, "move_cursor", lambda x, y, wait, played: True)
    with telemetry.captured() as records:
        cursor = client.send([[0, "mouse", 309, 182]], focus=False, lead_ms=0, name="lie_cursor", kind=LIE_CURSOR)
        plan = _claim(inbox, cursor)
        assert "asked" not in plan and cursor not in client._SENT
        player_mod._answer(inbox / f"{cursor}.running", p.run(plan))
        result = client.wait(cursor, timeout=5)
        assert [e[1:] for e in result["sent"]] == [["mouse", 309, 182]]
        assert result["clock"]["asked"] is None and result["clock"]["first_key"] is not None
        ok = client.send([[0, "mouse", 784, 430], [1000, "lbutton", "down"], [1080, "lbutton", "up"]], focus=False,
                         lead_ms=0, name="lie_ok", kind=LIE_OK)
        assert "asked" not in json.loads((inbox / f"{ok}.json").read_text(encoding="utf-8")) and ok not in client._SENT
        clock = {"asked": None, "taken": 1.0, "t0": 1.0, "first_key": 1.5}  # (played, its times handed back)
        (outbox / f"{ok}.json").write_text(json.dumps({"sent": [], "problems": [], "clock": clock}), encoding="utf-8")
        client.wait(ok, timeout=5)
    assert _plans(records) == [] and sent == []


def test_plans_withdrawn_or_never_answered_leave_nothing_behind(monkeypatch, tmp_path):
    """What a plan's record needs is dropped wherever no result will come: a plan withdrawn before the player took it
    (client.cancel), a splice withdrawn, replaced by another or never taken (client.taken), a wait with no result."""
    p, sent, inbox, outbox = _player(monkeypatch, tmp_path)
    with telemetry.captured() as records:
        plan_id = client.send([[0, "z", "down"], [40, "z", "up"]], name="throw")
        assert plan_id in client._SENT and client.cancel(plan_id) is True and plan_id not in client._SENT
        (inbox / "a.running").write_text("")
        withdrawn = client.splice("a", [[0, "right", "down"]], 0, [], name="flow")
        assert client.cancel(withdrawn) is True and withdrawn not in client._SENT
        (inbox / "b.running").write_text("")
        replaced = client.splice("b", [], 0, [], name="flow")
        never = client.splice("b", [], 0, [], name="flow")
        assert replaced not in client._SENT and never in client._SENT
        (outbox / "b.json").write_text(json.dumps({"sent": [], "problems": []}))  # (over first: never taken)
        assert client.taken(never) is False and never not in client._SENT
        unanswered = client.send([], name="x")
        with pytest.raises(client.PlayerError, match="no result"):
            client.wait(unanswered, timeout=0.05)
        assert unanswered not in client._SENT
    assert _plans(records) == []


def test_perf_counter_is_the_pcs_clock_not_a_processs_own():
    """A plan's record subtracts the client's time.perf_counter from the player's, another process's
    (control.client._record): it's the PC's clock (QueryPerformanceCounter's on Windows), with no origin of a
    process's own, so a child's reading falls between this process's readings before and after it."""
    before = time.perf_counter()
    out = subprocess.run([sys.executable, "-I", "-c", "import time; print(repr(time.perf_counter()))"],
                         capture_output=True, text=True, check=True, timeout=60)
    after = time.perf_counter()
    assert before <= float(out.stdout) <= after
