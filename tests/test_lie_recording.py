"""The Lie Detector's whole cycle recorded (control.lie_recorder): every look the watchdog takes from the first sight
until it has been gone a while, in an index and a summary (no pictures since 2026-11-01: the rolling recorder's clip
is the video), under a disk cap. All in temp folders, with made-up
frames and scores; nothing touches the game."""

import contextlib
import functools
import json
import os
import threading
import time

import numpy as np
import pytest

from gamelab.control import lie_recorder
from gamelab.control.lie_recorder import INDEX, SUMMARY, Recording

GONE = {"countdown": 0.4, "mini-game": 0.5, "truth booth": 0.6}
COUNTDOWN = {**GONE, "countdown": 1.3}
MINI_GAME = {**GONE, "mini-game": 1.01}
BOOTH = {**GONE, "truth booth": 1.17}


def frame(value=90, w=64, h=48):
    out = np.full((h, w, 3), value, np.uint8)
    out[:, : w // 2, 0] = 250  # some colour
    return out


def lines(folder):
    return [json.loads(s) for s in (folder / INDEX).read_text(encoding="utf-8").splitlines()]


def finished(rec, end="gone"):
    rec.finish(end)
    assert rec.join(timeout=10)
    return json.loads((rec.folder / SUMMARY).read_text(encoding="utf-8"))


def test_a_cycle_seen_then_gone_saves_every_look_in_an_index_and_a_summary_and_no_pictures(tmp_path):
    said = []
    rec = Recording(tmp_path, {"screenshot": "lab/lie_detector_101500.png"}, log=said.append, end_s=1.0)
    plan = [COUNTDOWN] * 4 + [GONE] + [MINI_GAME] * 3 + [GONE] * 5  # a moment between the two windows
    for n, scores in enumerate(plan):
        assert rec.add(n * 0.25, frame(n * 10), scores) == n  # numbered
    summary = finished(rec)
    assert rec.folder.parent == tmp_path and len(rec.folder.name) == len("20261024-101500")
    assert sorted(p.name for p in rec.folder.iterdir()) == [INDEX, SUMMARY]  # no pictures: the rolling clip's
    index = lines(rec.folder)
    assert [r["t"] for r in index] == [n * 0.25 for n in range(13)]
    assert [r["seen"] for r in index] == [s is not GONE for s in plan]
    assert index[0] == {"t": 0.0, "i": 0, "seen": True, "scores": COUNTDOWN}
    assert summary["first_seen"] == 0.0 and summary["last_seen"] == 1.75 and summary["seen_s"] == 1.75
    assert summary["duration_s"] == 3.0 and summary["grabs"] == 13 and "frames" not in summary
    assert summary["forms"] == {"countdown": {"first": 0.0, "last": 0.75, "frames": 4},
                                "mini-game": {"first": 1.25, "last": 1.75, "frames": 3}}
    assert summary["truth_booth"] is False and summary["outcome"] == "answered" and summary["end"] == "gone"
    assert summary["alarm_screenshot"] == "lab/lie_detector_101500.png" and summary["window"] == [64, 48]
    assert summary["dropped"] == 0 and summary["not_showing"] == {} and summary["end_stretch_s"] == 1.0
    assert said[-1].startswith("Lie Detector recording ended (gone): 13 looks over 3 s") and "answered" in said[-1]


def test_the_truth_booth_is_the_outcome_when_it_shows(tmp_path):
    rec = Recording(tmp_path, log=lambda m: None)
    for n, scores in enumerate([MINI_GAME, MINI_GAME, GONE, GONE, BOOTH, BOOTH, GONE]):
        rec.add(n * 0.25, frame(), scores)
    summary = finished(rec)
    assert summary["truth_booth"] is True and summary["outcome"] == "sent to the Truth Booth"
    assert summary["forms"]["truth booth"] == {"first": 1.0, "last": 1.25, "frames": 2}


def test_one_still_up_when_it_ends_has_no_outcome_yet(tmp_path):
    rec = Recording(tmp_path, log=lambda m: None)
    rec.add(0.0, frame(), COUNTDOWN)
    assert finished(rec, "cap")["outcome"].startswith("unknown")


def test_a_game_window_gone_or_minimized_is_recorded_as_such_with_no_frame(tmp_path):
    rec = Recording(tmp_path, log=lambda m: None)
    rec.add(0.0, frame(), COUNTDOWN)
    rec.add(0.25, None, why="minimized")
    rec.add(0.5, None, why="no window")
    rec.add(0.75, frame(), COUNTDOWN)
    summary = finished(rec)
    assert lines(rec.folder)[1:3] == [{"t": 0.25, "game": "minimized"}, {"t": 0.5, "game": "no window"}]
    assert [r.get("i") for r in lines(rec.folder)] == [0, None, None, 1] and summary["grabs"] == 4
    assert summary["not_showing"] == {"minimized": 1, "no window": 1}


def test_an_index_that_cant_be_written_is_logged_once_and_the_recording_goes_on(tmp_path, monkeypatch):
    said = []
    real = open
    fail = {"left": 2}

    def failing_open(path, *a, **k):
        if str(path).endswith(INDEX) and fail["left"]:
            fail["left"] -= 1
            raise OSError(28, "No space left on device")
        return real(path, *a, **k)

    monkeypatch.setattr("builtins.open", failing_open)
    rec = Recording(tmp_path, log=said.append)
    for n in range(4):
        rec.add(n * 0.25, frame(n), COUNTDOWN)
    summary = finished(rec)
    assert summary["grabs"] == 4 and len(lines(rec.folder)) == 2  # the first two lines lost, the rest written
    assert sum("couldn't write its index" in m for m in said) == 1  # once, not 4 times a second


def test_adding_never_waits_for_the_disk_a_full_queue_drops_looks_and_says_how_many(tmp_path, monkeypatch):
    taken, stuck, said = threading.Event(), threading.Event(), []
    real = Recording._write_one

    def slow(self, record):
        taken.set()
        stuck.wait(10)
        real(self, record)

    monkeypatch.setattr(Recording, "_write_one", slow)
    rec = Recording(tmp_path, log=said.append)
    rec.add(0.0, frame(), COUNTDOWN)
    assert taken.wait(5)  # the writer has the first and is stuck on it (a disk that hangs)
    started = time.perf_counter()
    for n in range(1, lie_recorder.QUEUE_ITEMS + 6):
        rec.add(n * 0.25, frame(), COUNTDOWN)
    assert time.perf_counter() - started < 1.0
    stuck.set()
    for _ in range(250):  # the disk catches up
        if rec._queue.qsize() < lie_recorder.QUEUE_ITEMS:
            break
        time.sleep(0.02)
    rec.add(99.0, frame(), COUNTDOWN)
    summary = finished(rec)
    # The writer had taken one when it stuck; the queue held QUEUE_ITEMS; the rest went.
    assert summary["dropped"] == 5 and len(lines(rec.folder)) == lie_recorder.QUEUE_ITEMS + 2
    assert lines(rec.folder)[-1]["dropped_before"] == 5
    assert sum("disk is behind" in m for m in said) == 1


def test_a_grab_added_as_the_writer_finds_the_queue_empty_is_still_written(tmp_path, monkeypatch):
    # The watchdog adds its last grab and ends the recording in the same look: the writer, between finding the
    # queue empty and looking whether it was ended, had quit with that grab unwritten and uncounted.
    found_empty, go_on = threading.Event(), threading.Event()
    armed = {"on": False}

    class Queue(lie_recorder.queue.Queue):
        def get(self, block=True, timeout=None):
            try:
                return super().get(block, timeout)
            except lie_recorder.queue.Empty:
                if armed["on"]:
                    armed["on"] = False
                    found_empty.set()  # the writer has found it empty ...
                    go_on.wait(5)      # ... and Python switches to the watchdog before the writer goes on
                raise

    monkeypatch.setattr(lie_recorder.queue, "Queue", Queue)
    rec = Recording(tmp_path, log=lambda m: None)
    rec.add(0.0, frame(), COUNTDOWN)
    for _ in range(250):
        if (rec.folder / INDEX).exists():
            break
        time.sleep(0.02)
    armed["on"] = True
    assert found_empty.wait(5)
    rec.add(0.25, frame(), COUNTDOWN)  # the cycle's last look ...
    rec.finish("cap")                  # ... and its end
    go_on.set()
    assert rec.join(timeout=10)
    summary = lie_recorder.summary_of(rec.folder)
    assert summary["grabs"] == 2 and len(lines(rec.folder)) == 2


def test_a_recording_that_cant_make_its_folder_raises_for_the_watchdog_to_log(tmp_path):
    blocker = tmp_path / "lie_detector"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    with pytest.raises(OSError):
        Recording(blocker / "x", log=lambda m: None)


def _fake_recording(root, name, nbytes, summary=True):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "00000.jpg").write_bytes(b"x" * nbytes)
    (folder / INDEX).write_text("{}\n", encoding="utf-8")
    if summary:
        (folder / SUMMARY).write_text("{}", encoding="utf-8")
    return folder


def test_the_oldest_recordings_go_past_the_cap_never_the_one_being_written(tmp_path):
    a = _fake_recording(tmp_path, "20261020-010000", 400)
    b = _fake_recording(tmp_path, "20261021-010000", 400)
    c = _fake_recording(tmp_path, "20261022-010000", 400)
    n = lie_recorder.size_of(a)  # 400 and the index's and summary's few bytes
    assert 400 < n < 420
    assert lie_recorder.prune(tmp_path, keep_bytes=2 * n + 10, dry_run=True) == [(a, n)]
    assert a.exists()
    assert lie_recorder.prune(tmp_path, keep_bytes=10_000) == []
    # The one being written is left out of the sum and never deleted, whatever its size.
    d = _fake_recording(tmp_path, "20261023-010000", 5000, summary=False)
    assert lie_recorder.prune(tmp_path, keep_bytes=n + 10, spare=d) == [(a, n), (b, n)]
    assert not a.exists() and not b.exists() and c.exists() and d.exists()
    assert lie_recorder.prune(tmp_path, keep_bytes=0, spare=d) == [(c, n)] and d.exists()
    assert lie_recorder.prune(tmp_path / "none") == []


def test_one_that_cant_be_deleted_wholly_counts_only_what_is_left_of_it(tmp_path):
    a = tmp_path / "20261020-010000"
    a.mkdir()
    (a / "00000.jpg").write_bytes(b"x" * 2990)
    (a / "00001.jpg").write_bytes(b"x" * 10)
    b = _fake_recording(tmp_path, "20261021-010000", 280)
    c = _fake_recording(tmp_path, "20261022-010000", 280)
    with open(a / "00001.jpg", "rb"):  # a frame open in a viewer: Windows won't delete it
        gone = lie_recorder.prune(tmp_path, keep_bytes=1000)
    # The rest of the oldest went; it and the two newer ones (about 300 bytes each) fit the 1,000 kept.
    assert gone == [] and lie_recorder.size_of(a) == 10 and b.exists() and c.exists()
    nb, nc = lie_recorder.size_of(b), lie_recorder.size_of(c)
    assert lie_recorder.prune(tmp_path, keep_bytes=0) == [(a, 10), (b, nb), (c, nc)]  # closed, the rest of it goes
    assert not a.exists()


def test_a_new_recording_deletes_the_oldest_past_the_cap(tmp_path):
    old = _fake_recording(tmp_path, "20261020-010000", 3000)
    keep = _fake_recording(tmp_path, "20261021-010000", 300)
    said = []
    rec = Recording(tmp_path, log=said.append, keep_bytes=1000)
    for _ in range(100):  # the pruning runs on a thread of its own
        if not old.exists():
            break
        time.sleep(0.02)
    finished(rec)
    assert not old.exists() and keep.exists() and rec.folder.exists()
    assert any("deleted the 1 oldest" in m for m in said)


def test_whether_a_recording_is_still_being_written(tmp_path):
    assert lie_recorder.going(tmp_path) is None
    rec = Recording(tmp_path, log=lambda m: None)
    rec.add(0.0, frame(), COUNTDOWN)
    for _ in range(250):
        if (rec.folder / INDEX).exists():
            break
        time.sleep(0.02)
    assert lie_recorder.going(tmp_path) == rec.folder
    assert lie_recorder.going(tmp_path, now=time.time() + lie_recorder.LIVE_S + 1) is None  # the player stopped
    finished(rec)
    assert lie_recorder.going(tmp_path) is None
    assert lie_recorder.summary_of(rec.folder)["grabs"] == 1 and lie_recorder.summary_of(tmp_path) is None
    # Two in one second (they can't be: END_S apart at least) still get folders of their own.
    other = lie_recorder._new_folder(tmp_path)
    again = lie_recorder._new_folder(tmp_path)
    assert other != again and other.exists() and again.exists()
    os.utime(again, (time.time() - 60, time.time() - 60))
    assert lie_recorder.going(tmp_path) is None  # made a minute ago, never written to


# --- the watchdog records each cycle (control.player.Watchdog) ---

from gamelab.control.player import Watchdog  # noqa: E402

FORMS = [GONE, COUNTDOWN, MINI_GAME, BOOTH]


class Spotter:
    """Scores a made-up frame by its green value: 0 nothing, 1 the countdown, 2 the mini-game, 3 the Truth Booth."""

    def scores(self, frame):
        return FORMS[int(frame[0, 0, 1])]


def game(kind):
    """A made-up frame the fake spotter scores as `kind` (an index into FORMS), or why there's none (a str); for
    ("covered", kind), that frame with another window over the game."""
    if isinstance(kind, tuple):
        return game(kind[1]), kind[0]
    if isinstance(kind, str):
        return kind
    out = frame(40)
    out[..., 1] = kind
    return out


class Screen:
    """What the fake grab hands the watchdog, set as the test goes."""

    def __init__(self, kind=0):
        self.kind = kind

    def __call__(self):
        return game(self.kind)


def make_dog(tmp_path, screen, flag=None, on_alarm=None, end_s=1.0, cap_s=60.0, **kw):
    said, alarms = [], []
    flag = flag or threading.Event()

    def raised(frame):
        alarms.append(flag.is_set())
        return {"screenshot": "shot.png"}

    dog = Watchdog("MapleStory", flag, spotter=Spotter(), grab=screen, on_alarm=on_alarm or raised,
                   folder=tmp_path / "lie_detector", log=said.append, end_s=end_s, cap_s=cap_s, **kw)
    made, real = [], dog.Recording

    def recording(*a, **k):  # (each recording it makes kept, in turn: `written`)
        made.append(rec := real(*a, **k))
        return rec
    dog.Recording, dog.made = recording, made
    return dog, flag, said, alarms


def play(dog, screen, kinds, t0=0.0, step=0.25):
    """One look a `step` for each kind on screen in turn; returns the time of the next look."""
    t = t0
    for kind in kinds:
        screen.kind = kind
        dog.tick(t)
        t += step
        end = time.monotonic() + 10
        while dog.recording is not None and not dog.recording._queue.empty():  # looks 250 ms apart, not 0
            assert time.monotonic() < end
            time.sleep(0.001)
    return t


def written(dog):
    """The recordings the watchdog ended, once their writers are done: (folder, summary, index). Every one a dog of
    make_dog's made and ended, in turn (`made`), not its own `ended` alone, which keeps the writers still at it and the
    newest (Watchdog._end_recording: none to join at the player's end once written): an earlier one's writer done
    before a later one ended, as a pause of the test's thread under load lets it (it waits 0.05 s for a look, then
    writes its summary), was left out of it, a test of two cycles finding one. (A dog made otherwise: its `ended`.)"""
    out = []
    for rec in getattr(dog, "made", dog.ended):
        if not rec.ended.is_set():  # (the cycle's still being recorded)
            continue
        assert rec.join(timeout=10)
        out.append((rec.folder, json.loads((rec.folder / SUMMARY).read_text(encoding="utf-8")), lines(rec.folder)))
    return out


def test_a_cycle_seen_for_a_while_then_gone_is_recorded_from_its_first_sight_to_its_end(tmp_path):
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen)
    t = play(dog, screen, [0, 0, 0])
    assert not flag.is_set() and dog.recording is None and not (tmp_path / "lie_detector").exists()
    t = play(dog, screen, [1] * 6 + [2] * 4, t)  # the countdown, then the mini-game's notice
    assert flag.is_set() and alarms == [True] and dog.recording is not None
    t = play(dog, screen, [0] * 4, t)  # gone: 0.75 s after its first look without it, not yet the 1 s
    assert dog.recording is not None
    play(dog, screen, [0, 0], t)        # 1.0 s: over
    assert dog.recording is None and dog.cycle_t0 is None
    [(folder, summary, index)] = written(dog)
    assert len(index) == 15 and summary["grabs"] == 15  # 10 seen, then 5 gone (the last at the end stretch)
    assert index[0]["t"] == 0.0 and index[-1]["t"] == 3.5 and [r["seen"] for r in index] == [True] * 10 + [False] * 5
    assert summary["first_seen"] == 0.0 and summary["last_seen"] == 2.25 and summary["duration_s"] == 3.5
    assert summary["forms"] == {"countdown": {"first": 0.0, "last": 1.25, "frames": 6},
                                "mini-game": {"first": 1.5, "last": 2.25, "frames": 4}}
    assert summary["outcome"] == "answered" and summary["end"] == "gone" and summary["truth_booth"] is False
    assert summary["alarm_screenshot"] == "shot.png" and summary["window"] == [64, 48]
    assert flag.is_set()  # still locked: the alarm is lifted elsewhere (the player's rule)
    assert any(m.startswith("recording the Lie Detector") and str(folder) in m for m in said)
    assert any(m.startswith("Lie Detector recording ended (gone): 15 looks") for m in said)
    first = [i for i, m in enumerate(said) if m.startswith("LIE DETECTOR seen (countdown): input stopped")]
    assert first and first[0] < [i for i, m in enumerate(said) if m.startswith("recording the")][0]


def test_a_flicker_shorter_than_the_end_stretch_is_the_same_cycle(tmp_path):
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen)
    t = play(dog, screen, [1, 1, 0, 0, 1, 0, 0, 0, 2, 2])  # gone 0.5 s and 0.75 s: under the 1 s
    play(dog, screen, [0] * 5, t)
    [(folder, summary, index)] = written(dog)
    assert alarms == [True] and len(index) == 15
    assert summary["first_seen"] == 0.0 and summary["last_seen"] == 2.25


def test_the_truth_booth_is_the_outcome_when_a_failed_test_sends_her_there(tmp_path):
    screen = Screen()
    dog, *_ = make_dog(tmp_path, screen)
    t = play(dog, screen, [2, 2, 0, 0, 3, 3, 3])
    play(dog, screen, [0] * 5, t)
    [(_, summary, _)] = written(dog)
    assert summary["truth_booth"] is True and summary["outcome"] == "sent to the Truth Booth"
    assert summary["forms"]["truth booth"] == {"first": 1.0, "last": 1.5, "frames": 3}


def test_the_recording_ends_its_test_s_tail_after_the_board_the_truth_booth_up_its_cycle_going_on(tmp_path):
    """The user, 2026-11-03: "Only include frames of up to 5s once the board disappears", the recording of 00:01 had
    run 68 s into the Truth Booth. The cycle itself goes on (its alarm, the Truth Booth's lock) to its end, its folder
    saying so for `clear-alarm` (lie_recorder.going)."""
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen, test_tail_s=0.5)
    t = play(dog, screen, [1, 1, 2, 2, 0, 3, 3])  # the countdown, the board, gone, the Truth Booth: 0.5 s off the test
    assert dog.recording is None and dog.cycle_t0 is not None and flag.is_set()
    [(folder, summary, index)] = written(dog)
    assert summary["end"] == "test over" and summary["outcome"] == "sent to the Truth Booth"
    assert summary["test_last"] == 0.75 and index[-1]["t"] == 1.5 and len(index) == 7
    assert abs(summary["first_seen_at"] - time.time()) < 30
    assert lie_recorder.going(folder.parent) == folder  # the cycle going: `clear-alarm` waits
    t = play(dog, screen, [3] * 8, t)  # the Truth Booth on: nothing more recorded, no second alarm
    assert lines(folder) == index and alarms == [True] and lie_recorder.going(folder.parent) == folder
    play(dog, screen, [0] * 5, t)  # its end
    assert dog.cycle_t0 is None and lie_recorder.going(folder.parent) is None
    assert not (folder / lie_recorder.LIVE).exists() and len(list(folder.parent.iterdir())) == 1
    assert any(m.startswith("Lie Detector recording ended (test over): 7 looks") for m in said)


def test_a_truth_booth_seen_only_after_the_test_s_tail_goes_into_the_summary_at_the_cycle_s_end(tmp_path):
    screen = Screen()
    dog, *_ = make_dog(tmp_path, screen, test_tail_s=0.5)
    t = play(dog, screen, [2, 2, 0, 0, 0, 0])  # the board, then 1 s of nothing: under end_s, over the test's tail
    [(folder, summary, _)] = written(dog)
    assert summary["end"] == "test over" and summary["outcome"] == "answered"
    play(dog, screen, [3, 3] + [0] * 5, t)
    assert lie_recorder.summary_of(folder)["outcome"] == "sent to the Truth Booth"
    assert lie_recorder.summary_of(folder)["truth_booth_after"] is True


def causes_dog(tmp_path, screen, **kw):
    """make_dog whose alarm records the cycle's cause as raised (as control.alarm.raise_alarm puts it in the alarm)."""
    causes, dogs = [], []

    def raised(frame):
        causes.append(dogs[0].cause)
        return {"cause": dogs[0].cause}
    dog, flag, said, alarms = make_dog(tmp_path, screen, on_alarm=raised, **kw)
    dogs.append(dog)
    return dog, said, causes


class Clocked(Spotter):
    """The fake spotter, reading the Truth Booth's clock as `lefts` say in turn (the last one on), None elsewhere."""

    def __init__(self, *lefts):
        self.lefts = list(lefts)

    def clock_left(self, frame):
        if int(frame[0, 0, 1]) != 3:
            return None
        return self.lefts.pop(0) if len(self.lefts) > 1 else self.lefts[0]


def test_the_truth_booth_with_no_test_seen_before_it_is_of_unknown_cause(tmp_path):
    """The user, 2026-11-03: "if we entered a truth booth without triggering any of the mini-game/challenge, that
    probably means we missed some kind of check, we should immediately save a 5min-clip and mark them unknown reason
    that led to truth booth for later analysis". A cycle first seen as the Truth Booth with no test seen before it, no
    stay seen before: its alarm raised with the cause (the rolling recorder saves the 5 minutes before it at once),
    said, in its summary; its clock unread, its stay ends BOOTH_UNREAD_S after its first sight."""
    screen = Screen()
    dog, said, causes = causes_dog(tmp_path, screen)
    assert dog.booth_until is None
    play(dog, screen, [0, 3, 3, 3] + [0] * 5)  # the Truth Booth out of nowhere, then gone 1 s: the cycle over
    assert causes == [lie_recorder.UNKNOWN_CAUSE] and dog.cycle_t0 is None and dog.cause is None
    assert any("the Truth Booth with no test seen before it" in m and "its cause unknown" in m for m in said)
    [(_, summary, _)] = written(dog)
    assert summary["cause"] == lie_recorder.UNKNOWN_CAUSE and summary["outcome"] == "sent to the Truth Booth"
    assert abs(summary["booth_until"] - (time.time() + lie_recorder.BOOTH_UNREAD_S)) < 30


def test_a_truth_booth_seen_again_before_its_clock_runs_out_is_the_same_stay(tmp_path):
    """The user, 2026-11-03: "When you enter the truth booth you can see how much count down it has, and block the
    re-sighting". A test sends her there (its cycle's: not of unknown cause); the stay's end read off the clock (the
    median of the cycle's readings: one misread, 29:59, left out); seen again in a cycle of its own before then
    (2026-10-29 09:29:53, 2 minutes after its cycle of 09:26:37 ended, 7:04 left): that stay's. One seen after the
    stay's end (BOOTH_SLACK_S on) is of unknown cause."""
    screen = Screen()
    dog, said, causes = causes_dog(tmp_path, screen)
    dog.spotter = Clocked(300, 1799, 299, 299)
    t = play(dog, screen, [2, 2, 3, 3, 3] + [0] * 5)  # the board, the Truth Booth: over
    assert causes == [None] and abs(dog.booth_until - (time.time() + 299.5)) < 30
    t = play(dog, screen, [3, 3] + [0] * 5, t)  # the Truth Booth again, a cycle of its own, in the stay
    assert causes == [None, None] and dog.booth_until < time.time() + 330
    dog.spotter = Clocked(240)
    dog.booth_until = time.time() - lie_recorder.BOOTH_SLACK_S - 1  # the stay over
    play(dog, screen, [3, 3] + [0] * 5, t)
    assert causes == [None, None, lie_recorder.UNKNOWN_CAUSE] and abs(dog.booth_until - (time.time() + 240)) < 30
    summaries = [s for _, s, _ in written(dog)]
    assert [s["cause"] for s in summaries] == [None, None, lie_recorder.UNKNOWN_CAUSE]
    assert all(s["booth_until"] is not None for s in summaries)
    assert sum("no test seen before it" in m for m in said) == 1


def test_a_stay_s_end_goes_into_a_recording_ended_at_its_test_s_end(tmp_path):
    """A recording that ended TEST_TAIL_S after the board (the Truth Booth up, the cycle going on): its stay's end, as
    the cycle's readings have it by its end, put in its summary then (lie_recorder.cycle_over)."""
    screen = Screen()
    dog, said, causes = causes_dog(tmp_path, screen, test_tail_s=0.5)
    dog.spotter = Clocked(300)
    t = play(dog, screen, [1, 1, 2, 2, 0, 3, 3])  # the countdown, the board, gone, the Truth Booth: 0.5 s off the test
    [(folder, summary, _)] = written(dog)
    assert summary["end"] == "test over" and summary["booth_until"] is not None
    play(dog, screen, [3] * 8 + [0] * 5, t)
    assert abs(lie_recorder.summary_of(folder)["booth_until"] - (time.time() + 300)) < 30


def test_a_player_started_in_the_truth_booth_takes_its_stay_from_the_recordings(tmp_path):
    """Started again with her in the Truth Booth (`clear-alarm` stops the player; the user starts it again): the newest
    recording's summary with a stay's end (lie_recorder.last_booth_until) tells the stay."""
    root = tmp_path / "lie_detector"
    until = time.time() + 200
    summaries = {"20261103-000155": {"booth_until": until},
                 "20261103-000400": {"booth_until": None, "forms": {}},
                 "20261103-000500": {"forms": {"countdown": {"last": 3.0}}}}  # (no booth_until: before 11-03)
    for name, s in summaries.items():
        (root / name).mkdir(parents=True)
        (root / name / SUMMARY).write_text(json.dumps(s), encoding="utf-8")
    (root / "20261103-000600").mkdir()  # (no summary: the player stopped mid-way)
    assert lie_recorder.last_booth_until(root) == pytest.approx(until)
    assert lie_recorder.last_booth_until(tmp_path / "none") is None
    screen = Screen()
    dog, said, causes = causes_dog(tmp_path, screen)
    assert dog.booth_until == pytest.approx(until)
    play(dog, screen, [3, 3] + [0] * 5)
    assert causes == [None]


def test_the_recording_stops_at_the_cap_and_the_cycle_goes_on_unrecorded(tmp_path):
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen, cap_s=2.0)
    t = play(dog, screen, [1] * 12)  # 3 s of it
    assert dog.recording is None and dog.cycle_t0 is not None and flag.is_set()
    t = play(dog, screen, [1, 1, 0, 0, 0, 0, 0], t)  # still the same cycle: no new recording, no second alarm
    assert alarms == [True] and dog.cycle_t0 is None
    [(folder, summary, index)] = written(dog)
    assert summary["end"] == "cap" and summary["grabs"] == 9 and index[-1]["t"] == 2.0  # 0 to 2 s
    assert summary["outcome"].startswith("unknown")
    assert len(list((tmp_path / "lie_detector").iterdir())) == 1


def test_a_game_window_gone_or_minimized_mid_cycle_is_recorded_as_such_not_as_the_lie_detector_gone(tmp_path):
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen)
    t = play(dog, screen, [1, 1] + ["minimized"] * 8 + ["no window"] * 4)  # 3 s without the game: not gone
    assert dog.recording is not None
    t = play(dog, screen, [0, 0, "minimized", 0, 0, 0, 0], t)  # the stretch starts over after the minimized look
    assert dog.recording is not None  # 0.75 s since then
    play(dog, screen, [0], t)
    [(folder, summary, index)] = written(dog)
    assert summary["not_showing"] == {"minimized": 9, "no window": 4} and summary["grabs"] == 22
    assert index[2] == {"t": 0.5, "game": "minimized"} and index[10] == {"t": 2.5, "game": "no window"}
    assert summary["end"] == "gone" and summary["outcome"] == "answered"


def test_a_game_with_another_window_over_it_is_checked_and_counted_as_the_lie_detector_gone(tmp_path):
    """The user, 2026-10-29: "count seconds when game window is covered" (this app's window over a corner of the game
    kept the player locked after the answer): a look with another window over some of the game is checked as the
    screen is, numbered as no frame of the game, and with none seen it counts toward
    the stretch without the Lie Detector, so a cycle ends under cover too; gone or minimized still doesn't count (the
    test above)."""
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen)
    covered = ("covered", 0)
    t = play(dog, screen, [("covered", 1)])  # seen round a window over the game: raised as ever
    assert flag.is_set() and alarms == [True]
    t = play(dog, screen, [1] + [covered] * 3, t)  # 0.5 s covered without it: counting, not yet END_S
    assert dog.recording is not None and dog.gone_since == 0.5
    t = play(dog, screen, [("covered", 2), 0, 0, 0, covered], t)  # seen through it again; then gone 0.75 s
    assert dog.recording is not None
    play(dog, screen, [covered], t)  # 1 s, its last quarter covered: over
    assert dog.recording is None and dog.cycle_t0 is None
    [(folder, summary, index)] = written(dog)
    assert summary["not_showing"] == {"covered": 7} and summary["grabs"] == 11
    assert index[0] == {"t": 0.0, "game": "covered", "seen": True, "scores": COUNTDOWN}
    assert index[2] == {"t": 0.5, "game": "covered", "seen": False, "scores": GONE}
    assert index[1]["i"] == 0 and index[6]["i"] == 1 and "i" not in index[2]
    assert summary["first_seen"] == 0.0 and summary["last_seen"] == 1.25 and summary["end"] == "gone"
    assert summary["forms"] == {"countdown": {"first": 0.0, "last": 0.25, "frames": 2},
                                "mini-game": {"first": 1.25, "last": 1.25, "frames": 1}}
    assert summary["end"] == "gone" and summary["window"] == [64, 48]


def test_the_alarm_is_set_and_raised_before_anything_of_the_recording_is_written(tmp_path):
    screen, events = Screen(), []
    folder = tmp_path / "lie_detector"
    flag = threading.Event()

    def raised(frame):
        events.append(("alarm set", flag.is_set()))
        events.append(("anything written", folder.exists() and any(folder.rglob("*"))))
        return None

    dog, *_ = make_dog(tmp_path, screen, flag=flag, on_alarm=raised)
    play(dog, screen, [1])
    assert events == [("alarm set", True), ("anything written", False)]
    assert dog.recording is not None and dog.recording.folder.exists()


def test_a_failed_alarm_or_recording_doesnt_stop_the_watchdog(tmp_path):
    screen = Screen()

    def broken(frame):
        raise OSError(28, "No space left on device")

    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=broken)
    (tmp_path / "lie_detector").write_text("a file where the folder should be", encoding="utf-8")
    play(dog, screen, [1, 1, 0, 0, 0, 0, 0])
    assert flag.is_set() and dog.recording is None and dog.cycle_t0 is None
    assert any("raising the alarm failed" in m for m in said)
    assert any("starting the Lie Detector recording failed" in m for m in said)


def test_the_watchdog_thread_looks_on_its_schedule_and_finishes_its_recording_when_stopped(tmp_path):
    class SlowSpotter(Spotter):
        def scores(self, frame):  # a look takes time, as the real one's 65 ms
            time.sleep(0.05)
            return super().scores(frame)

    screen = Screen(1)
    dog = Watchdog("MapleStory", threading.Event(), spotter=SlowSpotter(), grab=screen, on_alarm=lambda f: None,
                   folder=tmp_path / "lie_detector", log=lambda m: None, end_s=1.0, cap_s=60.0, interval=0.1)
    dog.start()
    time.sleep(1.2)
    dog.stopped.set()
    dog.join(timeout=10)
    assert not dog.is_alive()
    [(folder, summary, index)] = written(dog)
    assert summary["end"] == "stopped" and summary["outcome"].startswith("unknown")
    # Every `interval` from each look's start, the look's own time inside it; waiting `interval` after each look,
    # as it did, made it 0.15 s here.
    gaps = np.diff([r["t"] for r in index])
    assert 9 <= len(index) <= 13 and np.median(gaps) == pytest.approx(0.1, abs=0.02)


# --- the player stays up through it, locked, and stops once it's cleared and the screen clear (control.player) ---

from types import SimpleNamespace  # noqa: E402

from gamelab.control import alarm, client  # noqa: E402
from gamelab.control import player as player_mod  # noqa: E402
from gamelab.control.player import LIE_DETECTOR_ERROR, Player  # noqa: E402


@pytest.fixture
def pages(monkeypatch):
    """Paging counted instead of done: the titles."""
    out = []
    monkeypatch.setattr(alarm, "page", lambda title, text: out.append(title))
    return out


@pytest.fixture
def alarm_file(tmp_path, monkeypatch, pages):
    """The alarm file in tmp_path for everyone who reads it (and paging counted)."""
    path = tmp_path / "ALARM.json"
    for mod in (alarm, client, player_mod):
        monkeypatch.setattr(mod, "ALARM", path)
    return path


def refused(flag):
    """Whether the player refuses a plan now (it does before looking for the game or pressing anything)."""
    try:
        return Player({}, "no such window", flag).run({"events": [[0, "f", "down"]]}) == {"error": LIE_DETECTOR_ERROR}
    except ValueError:  # it went on to check the plan (its key isn't allowed here): not refused
        return False


def test_after_the_lie_detector_plans_are_refused_until_the_player_is_started_again(tmp_path, alarm_file, pages):
    # (auto_resume off: as after a Truth Booth, or as it was until the user's word of 2026-10-29)
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm, auto_resume=False)
    t = play(dog, screen, [0, 0])
    assert not refused(flag)
    t = play(dog, screen, [1, 1, 2], t)
    assert refused(flag) and alarm_file.exists() and pages == ["MapleStory Lie Detector on screen"]
    # Gone well past the end stretch, the alarm not cleared: refused, and the player doesn't stop.
    t = play(dog, screen, [0] * 12, t)
    assert dog.cycle_t0 is None and refused(flag) and not dog.cleared.is_set()
    assert any(m.endswith("its cycle is over (waiting for `clear-alarm`, then the player stops)") for m in said)
    alarm.clear_alarm()  # a person, the screen clear already: the player stops at the next look
    t = play(dog, screen, [0], t)
    assert dog.cleared.is_set() and "the player stops" in said[-1]
    # It never takes plans again by itself: a file any program can delete would be all that stood between the keys
    # and a Lie Detector the spotter can't see. Only a player started again (the user's UAC click) does.
    play(dog, screen, [0] * 8, t)
    assert refused(flag)
    assert len(written(dog)) == 1


def test_an_answered_lie_detector_clears_its_own_alarm_and_the_player_carries_on_one_seen_again_locks_at_once(
        tmp_path, alarm_file, pages):
    # The user, 2026-10-29: "Stop requesting uac after a lie detector. Just detect that I manually solved it and carry
    # on". Gone for the end stretch with no Truth Booth: the alarm file goes, plans are taken again, no start again.
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    t = play(dog, screen, [1, 1, 2, 2])  # the countdown, then the mini-game: answered
    assert refused(flag) and alarm_file.exists()
    t = play(dog, screen, [0, 0, 0], t)  # under the 1 s end stretch: still locked
    assert refused(flag) and alarm_file.exists() and dog.resumed == 0
    t = play(dog, screen, [0, 0], t)
    assert dog.cycle_t0 is None and not refused(flag) and not alarm_file.exists() and dog.resumed == 1
    assert not dog.cleared.is_set()  # (the player doesn't stop: it carries on)
    assert any("answered (off the screen for 1 s, no Truth Booth): its alarm cleared by the player, plans taken "
               "again" in m for m in said)
    client.check_alarm()  # gamelab's commands run again (no LieDetectorAlarm)
    # Seen again: a new cycle, locked at once, paged again.
    t = play(dog, screen, [1], t)
    assert refused(flag) and alarm_file.exists() and len(pages) == 2 and dog.cycle_t0 is not None
    play(dog, screen, [0] * 6, t)
    assert not refused(flag) and dog.resumed == 2 and len(written(dog)) == 2


def test_a_lie_detector_that_reached_the_truth_booth_stays_locked_for_clear_alarm_and_a_start_again(
        tmp_path, alarm_file, pages):
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    t = play(dog, screen, [1, 2, 3, 3])  # the countdown, the mini-game, then the Truth Booth: missed
    t = play(dog, screen, [0] * 8, t)
    assert dog.cycle_t0 is None and dog.resumed == 0 and refused(flag) and alarm_file.exists()
    assert any(m.endswith("its cycle is over (waiting for `clear-alarm`, then the player stops)") for m in said)
    alarm.clear_alarm()
    play(dog, screen, [0], t)
    assert dog.cleared.is_set() and refused(flag)  # the player stops; only one started again takes plans


def test_cleared_while_it_is_still_on_screen_it_is_raised_again(tmp_path, alarm_file, pages):
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    t = play(dog, screen, [1, 1, 0, 0])  # the countdown, then half a second without it (under the 1 s)
    alarm.clear_alarm()                  # cleared mid-cycle
    t = play(dog, screen, [3, 3], t)     # the Truth Booth within the end stretch: the same cycle
    assert alarm_file.exists() and len(pages) == 2 and dog.ended == []
    assert any("cleared while the Lie Detector is still on screen: raised again" in m for m in said)
    with pytest.raises(client.LieDetectorAlarm):
        client.check_alarm()  # gamelab's commands go on refusing (exit code 3)
    t = play(dog, screen, [0] * 5, t)  # its cycle over, the alarm up: the player doesn't stop
    assert dog.cycle_t0 is None and not dog.cleared.is_set() and refused(flag)
    alarm.clear_alarm()
    play(dog, screen, [0], t)
    assert dog.cleared.is_set() and len(pages) == 2
    [(_, summary, _)] = written(dog)
    assert summary["outcome"] == "sent to the Truth Booth"


def test_cleared_while_it_is_up_but_not_seen_the_player_stops_at_the_cycle_s_end_sending_nothing(
        tmp_path, alarm_file, pages):
    # (The figure tracking: on screen, but nothing the spotter knows.) Nothing raises it again, and the player stops
    # once the end stretch has run out: nothing is sent, and only a person can start it again.
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    t = play(dog, screen, [2, 0])
    alarm.clear_alarm()
    t = play(dog, screen, [0, 0, 0], t)  # 0.75 s
    assert not dog.cleared.is_set()
    play(dog, screen, [0], t)  # 1 s
    assert dog.cleared.is_set() and refused(flag) and len(pages) == 1


def test_a_second_lie_detector_before_the_alarm_is_cleared_is_a_new_cycle_paged_and_recorded(
        tmp_path, alarm_file, pages):
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    t = play(dog, screen, [1, 1] + [0] * 5)
    assert dog.cycle_t0 is None
    play(dog, screen, [3, 3] + [0] * 5, t)
    assert flag.is_set() and alarm_file.exists() and len(pages) == 2 and not dog.cleared.is_set()
    first, second = written(dog)
    assert first[0] != second[0] and second[1]["outcome"] == "sent to the Truth Booth"
    assert first[1]["outcome"] == "answered"


def test_an_alarm_file_that_cant_be_written_is_still_paged(tmp_path, monkeypatch, pages):
    blocker = tmp_path / "lab_is_a_file"
    blocker.write_text("x", encoding="utf-8")
    for mod in (alarm, client, player_mod):  # its folder can't be made, as a full or failing disk would refuse it
        monkeypatch.setattr(mod, "ALARM", blocker / "ALARM.json")
    with pytest.raises(OSError):
        alarm.raise_alarm(frame())
    assert pages == ["MapleStory Lie Detector on screen"]  # raised before the paging, it had told nobody
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=alarm.raise_alarm)
    play(dog, screen, [1, 0])
    assert flag.is_set() and len(pages) == 2 and any("raising the alarm failed" in m for m in said)
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)


def test_an_alarm_file_that_cant_be_looked_at_is_up(tmp_path, monkeypatch):
    # Path.exists answers False for any error (an os.stat that raises "the name is wrong", WinError 123), which
    # had read as a person clearing it.
    bad = tmp_path / "bad?name" / "ALARM.json"
    with pytest.raises(OSError):
        os.stat(bad)
    assert not bad.exists()
    monkeypatch.setattr(player_mod, "ALARM", bad)
    assert player_mod.alarm_up() is True
    monkeypatch.setattr(player_mod, "ALARM", tmp_path / "ALARM.json")
    assert player_mod.alarm_up() is False
    (tmp_path / "ALARM.json").write_text("{}", encoding="utf-8")
    assert player_mod.alarm_up() is True


def test_an_alarm_file_that_couldnt_be_written_keeps_the_player_locked(tmp_path, alarm_file):
    # No alarm file means no person can be said to have cleared it: up and locked until it's stopped.
    screen = Screen()
    dog, flag, said, _ = make_dog(tmp_path, screen, on_alarm=lambda frame: None)
    play(dog, screen, [1] + [0] * 20)
    assert flag.is_set() and dog.cycle_t0 is None and not alarm_file.exists() and not dog.cleared.is_set()
    assert any("couldn't be written: locked until it's stopped" in m for m in said)


class Warned(Spotter):
    """Spotter, its kind 4 the mini-game's notice (a warning: her window, 9 s), as the player's watchdog names it (no
    `seen_as` or `test_on`: by the best name, and any form but a warning a test)."""

    def scores(self, frame):
        kind = int(frame[0, 0, 1])
        return {**GONE, "mini-game notice": 1.2} if kind == 4 else FORMS[kind]


def _warned_dog(tmp_path, screen):
    """A watchdog with the alarm the player has (player.Alarm), raised as the player raises it (alarm.raise_alarm, by
    its default on_alarm), on `screen`, its spotter Warned."""
    flag, said = player_mod.Alarm(), []
    dog = Watchdog("MapleStory", flag, spotter=Warned(), grab=screen, folder=tmp_path / "lie_detector",
                   log=said.append, end_s=1.0, cap_s=60.0)
    return dog, flag, said


def test_the_alarm_record_has_its_form_seen_first_window_and_forms(tmp_path, alarm_file, pages):
    """The alarm file (alarm.raise_alarm, by the watchdog) says the form seen first (`seen_first`), her retreat's window
    from `at` (`retreat_s`: the notice's 9 s, seen after 2 s of frames) and the forms seen in the cycle (`forms`), so
    whoever reads it (client.alarm_retreat, the agent) has her window when the player's refusal doesn't carry it; the
    player's alarm has the same window (Alarm.open). Written whole (os.replace): no file of its own left beside it."""
    screen = Screen()
    dog, flag, said = _warned_dog(tmp_path, screen)
    t = play(dog, screen, [0] * 8 + [4])
    info = json.loads(alarm_file.read_text(encoding="utf-8"))
    assert {k: info[k] for k in ("reason", "form", "seen_first", "retreat_s", "forms")} == {
        "reason": "lie_detector", "form": "mini-game notice", "seen_first": "mini-game notice", "retreat_s": 9.0,
        "forms": ["mini-game notice"]}
    assert flag.is_set() and flag.seen_first == "mini-game notice" and 8.5 < flag.retreat_left()[0] <= 9.0
    assert pages == ["MapleStory Lie Detector mini-game in 10 s"]
    age, window, first = client.alarm_retreat()
    assert 0 <= age < 2.0 and (window, first) == (9.0, "mini-game notice")
    assert not list(tmp_path.glob("*.tmp")) and any("for 9 s, the mini-game notice seen first" in m for m in said)
    play(dog, screen, [0] * 6, t)
    dog.recording is None or dog.recording.finish("stopped")


def test_a_new_form_in_the_cycle_rewrites_the_alarms_forms(tmp_path, alarm_file, pages):
    """Each form new to the cycle goes into the alarm file's `forms` (alarm.update_alarm), the rest of it as it was (its
    `at`, `time`, `seen_first`, `retreat_s`): whoever reads it sees the test come, then the Truth Booth (conflict 1).
    The test closes her window too (Alarm.closed). A file a person cleared isn't written again by it, and one that
    can't be read as an alarm's isn't overwritten."""
    screen = Screen()
    dog, flag, said = _warned_dog(tmp_path, screen)
    t = play(dog, screen, [0] * 8 + [4, 4])
    first = json.loads(alarm_file.read_text(encoding="utf-8"))
    assert first["forms"] == ["mini-game notice"] and not flag.closed.is_set()
    t = play(dog, screen, [2, 2], t)  # the board: a test
    then = json.loads(alarm_file.read_text(encoding="utf-8"))
    assert then["forms"] == ["mini-game", "mini-game notice"] and flag.closed.is_set()
    assert {k: v for k, v in then.items() if k != "forms"} == {k: v for k, v in first.items() if k != "forms"}
    assert flag.retreat_left() == (0.0, "the mini-game is on screen: nothing goes")
    assert sum("the Lie Detector's test is on screen (mini-game)" in m for m in said) == 1
    t = play(dog, screen, [3], t)  # the Truth Booth
    assert json.loads(alarm_file.read_text(encoding="utf-8"))["forms"] == ["mini-game", "mini-game notice",
                                                                            "truth booth"]
    assert not list(tmp_path.glob("*.tmp"))
    alarm.clear_alarm()
    assert alarm.update_alarm(forms=["x"]) is None and not alarm_file.exists()
    alarm_file.write_text("{not json", encoding="utf-8")
    assert alarm.update_alarm(forms=["x"]) is None and alarm_file.read_text(encoding="utf-8") == "{not json"
    alarm_file.unlink()
    dog.recording is None or dog.recording.finish("stopped")


def fake_lab(tmp_path, monkeypatch, screen, end_s=0.4, cap_s=60.0, keys=None):
    """serve() with everything outside faked: the lab in tmp_path (the inbox and outbox the client's, as
    tests/conftest.py points them), the game a fake screen, the config made up (her keys `keys`)."""
    for name, path in (("LAB", tmp_path), ("INBOX", client.INBOX), ("OUTBOX", client.OUTBOX),
                       ("STOP", tmp_path / "STOP"), ("PLAYER_LOG", tmp_path / "player.log"),
                       ("PLAYER_INFO", tmp_path / "player.json")):
        monkeypatch.setattr(player_mod, name, path)
    monkeypatch.setattr(player_mod.config, "load",
                        lambda path, combos: SimpleNamespace(keys=keys, game_window_title="MapleStory"))
    monkeypatch.setattr(player_mod.win32, "precise_timers", contextlib.nullcontext)
    monkeypatch.setattr(player_mod.win32, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "MapleStory")
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect",
                        lambda hwnd: {"left": 0, "top": 0, "width": 64, "height": 48})
    def watchdog(*args, **kwargs):
        return Watchdog(*args, spotter=Spotter(), grab=screen, interval=0.02, end_s=end_s, cap_s=cap_s,
                        folder=tmp_path / "lie_detector", **kwargs)

    monkeypatch.setattr(player_mod, "Watchdog", watchdog)


class Served:
    """serve() on a thread of its own, in fake_lab. A plan with no keys runs through Player.run as any would."""

    def __init__(self, tmp_path, monkeypatch, screen, end_s=0.4, cap_s=60.0, keys=None):
        self.screen, self.end_s, self.lab = screen, end_s, tmp_path
        fake_lab(tmp_path, monkeypatch, screen, end_s, cap_s, keys)
        self.thread = threading.Thread(target=player_mod.serve, name="served-player")
        self.thread.start()
        self.wait_for(lambda: "player started" in self.log())

    def log(self):
        try:
            return (self.lab / "player.log").read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def wait_for(self, cond, timeout=10.0):
        end = time.monotonic() + timeout
        while not cond():
            assert time.monotonic() < end, f"timed out; the player's log:\n{self.log()}"
            time.sleep(0.01)

    def send(self, name):
        """A plan put in the inbox as the client does (but past its check of the alarm); its answer's file."""
        client.INBOX.mkdir(parents=True, exist_ok=True)
        tmp = client.INBOX / f"{name}.tmp"
        tmp.write_text(json.dumps({"events": [], "capture": {"lead_ms": 0}, "focus": False}), encoding="utf-8")
        tmp.replace(client.INBOX / f"{name}.json")
        return client.OUTBOX / f"{name}.json"

    def plan(self, name):
        """A plan sent (`send`), and the player's answer."""
        out = self.send(name)
        self.wait_for(out.exists)
        result = client._read_result(out)
        out.unlink()
        return result

    def ended(self, timeout=10.0):
        """Wait for the player to stop by itself; its log."""
        self.thread.join(timeout=timeout)
        assert not self.thread.is_alive(), f"still running; the player's log:\n{self.log()}"
        assert self.log().rstrip().endswith("player stopped")  # (what `python -m gamelab stop` waits for)
        return self.log()

    def stop(self):
        """Stop it (`python -m gamelab stop`), if it's still running."""
        if self.thread.is_alive():
            (self.lab / "STOP").touch()
            self.ended(timeout=30)


def test_the_player_stays_up_through_the_lie_detector_recording_it_and_stops_once_it_is_cleared(
        tmp_path, monkeypatch, alarm_file, pages):
    monkeypatch.setattr(player_mod, "AUTO_RESUME", False)  # (the locked way: a Truth Booth's, or auto_resume off)
    screen = Screen()
    served = Served(tmp_path, monkeypatch, screen)
    try:
        assert "error" not in served.plan("before")
        screen.kind = 1
        served.wait_for(alarm_file.exists)
        assert served.plan("during")["error"] == LIE_DETECTOR_ERROR
        with pytest.raises(client.LieDetectorAlarm):  # the stack's side, as before
            client.submit([], focus=False, timeout=5)
        screen.kind = 0
        served.wait_for(lambda: "its cycle is over" in served.log())
        time.sleep(2 * served.end_s)  # gone long enough, not cleared: still up, still refusing
        assert served.thread.is_alive() and served.plan("gone")["error"] == LIE_DETECTOR_ERROR
        alarm.clear_alarm()
        log = served.ended()
    finally:
        served.stop()
    # (who starts it again: the agent's Keeper; `player --elevate` only with no agent, the agent refusing a `player`
    # started by hand: the review of C33)
    assert ("the Lie Detector alarm was cleared and none has been on screen for 0.4 s: the player stops (it takes "
            "plans again once it's started again: the agent's Keeper starts it, or with no agent `python -m gamelab "
            "player --elevate`)") in log
    assert ("stopping after the Lie Detector, its alarm cleared: it takes plans again once it's started again (the "
            "agent's Keeper starts it, or with no agent `python -m gamelab player --elevate`)") in log
    [folder] = (tmp_path / "lie_detector").iterdir()
    assert json.loads((folder / SUMMARY).read_text(encoding="utf-8"))["end"] == "gone"
    assert log.count("LIE DETECTOR seen") == 1 and log.count("recording the Lie Detector") == 1
    assert log.count("Lie Detector recording ended (gone)") == 1


def test_the_served_player_carries_on_after_an_answered_lie_detector(tmp_path, monkeypatch, alarm_file, pages):
    screen = Screen()
    served = Served(tmp_path, monkeypatch, screen)
    try:
        assert "error" not in served.plan("before")
        screen.kind = 2
        served.wait_for(alarm_file.exists)
        assert served.plan("during")["error"] == LIE_DETECTOR_ERROR
        screen.kind = 0
        served.wait_for(lambda: "plans taken again" in served.log())
        assert served.thread.is_alive() and not alarm_file.exists()
        assert "error" not in served.plan("after")  # no start again
        assert "player stopped" not in served.log()
    finally:
        served.stop()


def test_with_the_alarm_up_the_served_player_takes_no_pet_food_and_nothing_else(tmp_path, monkeypatch, alarm_file,
                                                                               pages):
    """Decision 1 (the user, 2026-11-16, superseding 2026-10-24's "don't block pet feeding"): from the sighting no pet
    food goes, its old kind refused by the client (ValueError), a food of no kind refused as any plan, by the client and
    by the player past it; nor anything else, a hunt's plan. Its first log line says her window by the form seen first,
    and no pet food; a refusal carries her window (`alarm`)."""
    from test_alarm import _keys, _tap
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down)))
    screen = Screen()
    served = Served(tmp_path, monkeypatch, screen, keys=_keys())
    try:
        assert ("with it seen: her retreat's moves, and the Lie Detector cursor's two forms and the pass's OK, until "
                "her window's end (9 s after the mini-game notice, 14 s after the countdown box, 27 s after the quiz "
                "warning; none after a test seen first) or a test on screen, then nothing; no pet food") in served.log()
        screen.kind = 1
        served.wait_for(alarm_file.exists)
        with pytest.raises(ValueError, match="no plan kind 'pet_food'"):
            client.submit(_tap("u"), name="pet_food", kind="pet_food", focus=False, timeout=5)
        for name, events in (("pet_food", _tap("u")), ("throw", _tap("ctrl"))):  # (refused here already)
            with pytest.raises(client.LieDetectorAlarm):
                client.submit(events, name=name, focus=False, timeout=5)
        raw = served.plan("raw")  # and by the player, past the client's check
        assert raw["error"] == LIE_DETECTOR_ERROR and raw["alarm"]["seen_first"] == "countdown"
        assert sent == [] and "her pet's food" not in served.log()
    finally:
        served.stop()


def test_the_served_player_says_at_its_start_whose_keys_her_moves_are_on(tmp_path, monkeypatch, alarm_file):
    """Her keys followed (the alarm keys file, alarm.AlarmKeys): read as the player starts, said then (its own line),
    and its first line says her moves are on the file's keys, not config.toml's (the review of C18: the read had gone
    with the pet food's words, and the line said config.toml's whatever the file held)."""
    from test_alarm import _keys
    keys_file = tmp_path / "alarm_keys.json"
    keys_file.write_text(json.dumps({"keys": {"jump": "c"}}), encoding="utf-8")
    monkeypatch.setattr(player_mod, "ALARM_KEYS", keys_file)
    served = Served(tmp_path, monkeypatch, Screen(), keys=_keys())
    try:
        log = served.log()
        read = log.index("her keys for the alarm from alarm_keys.json: left left, right right, jump c, up up, "
                         "down down")
        assert read < log.index("player started") and "her keys for her moves alarm_keys.json's, as followed" in log
    finally:
        served.stop()


def test_the_player_wont_start_with_the_alarm_up(tmp_path, monkeypatch, alarm_file):
    alarm_file.write_text(json.dumps({"reason": "lie_detector", "time": "2026-10-24 10:15:00"}), encoding="utf-8")
    fake_lab(tmp_path, monkeypatch, Screen(2))
    player_mod.serve()  # returns at once
    log = (tmp_path / "player.log").read_text(encoding="utf-8")
    assert "refusing to start: a Lie Detector alarm hasn't been cleared" in log and "player started" not in log
    assert not (tmp_path / "lie_detector").exists()


def test_the_idle_limit_waits_for_a_lie_detector_s_recording_to_end(tmp_path, monkeypatch, alarm_file, pages):
    # Idle 24 hours with the Lie Detector come in the last minute, the player had stopped in the middle of its
    # recording, nothing left watching.
    monkeypatch.setattr(player_mod, "IDLE_LIMIT_S", 0.5)
    served = Served(tmp_path, monkeypatch, Screen(1), cap_s=1.5)  # on screen the whole time
    try:
        log = served.ended()
    finally:
        served.stop()
    [folder] = (tmp_path / "lie_detector").iterdir()
    assert json.loads((folder / SUMMARY).read_text(encoding="utf-8"))["end"] == "cap"  # not "stopped"
    assert "stopping with the Lie Detector alarm up (locked)" in log


def test_the_player_takes_no_plan_before_its_watchdog_has_looked_at_the_game(tmp_path, monkeypatch, alarm_file,
                                                                             pages):
    looking = threading.Event()

    class Slow(Screen):
        """The first grab held until the test lets it go."""

        def __call__(self):
            looking.wait(10)
            return super().__call__()

    served = Served(tmp_path, monkeypatch, Slow(1))  # the Lie Detector on screen as it starts (the Truth Booth, say)
    try:
        out = served.send("first")
        time.sleep(0.3)
        assert not out.exists()  # waiting for the first look
        looking.set()
        served.wait_for(out.exists)
        assert client._read_result(out)["error"] == LIE_DETECTOR_ERROR  # seen before any key of it
    finally:
        served.stop()


def test_the_served_player_says_it_takes_splices_while_it_runs(tmp_path, monkeypatch, alarm_file):
    """paths.PLAYER_INFO (control.client.can_splice): written as serve starts (`splice`, its pid), removed as it stops; a
    player started before it writes none, and the navigator cuts and sends at once instead of splicing."""
    served = Served(tmp_path, monkeypatch, Screen())
    try:
        info = json.loads((tmp_path / "player.json").read_text(encoding="utf-8"))
        assert info["splice"] == player_mod.SPLICE and info["pid"] == os.getpid()
    finally:
        served.stop()
    assert not (tmp_path / "player.json").exists()


def test_the_player_stops_if_its_watchdog_does(tmp_path, monkeypatch):
    class Dead(Watchdog):
        def run(self):  # as when mss can't be opened: the thread ends at once
            pass

    fake_lab(tmp_path, monkeypatch, Screen())
    monkeypatch.setattr(player_mod, "Watchdog", functools.partial(Dead, spotter=Spotter(), grab=Screen()))
    thread = threading.Thread(target=player_mod.serve, name="served-player")
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()
    log = (tmp_path / "player.log").read_text(encoding="utf-8")
    assert "the Lie Detector watch has stopped: stopping, as nothing would see one" in log
    assert log.rstrip().endswith("player stopped")


def test_a_lie_detector_seen_while_a_plan_waits_on_the_window_brings_nothing_forward_and_sends_nothing(monkeypatch):
    # Seen during the resize's wait (or the bring-to-front's), the plan stops before the game is brought forward and
    # before its first key: those waits weren't watched (the keys' own are).
    from maplehelper.keys import parse
    flag, brought = threading.Event(), []
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "resize_client", lambda hwnd, w, h: flag.set())  # seen meanwhile
    monkeypatch.setattr(player_mod.window, "bring_to_front", lambda title: brought.append(title))
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "another window")
    plan = {"id": "p", "events": [[0, "f", "down"], [10, "f", "up"]], "window_client": [1366, 768], "focus": True}
    assert Player({"f": parse("f")}, "MapleStory", flag).run(plan) == {"error": LIE_DETECTOR_ERROR}
    assert brought == []  # (and no key: conftest refuses win32.send_key)
    flag.clear()
    monkeypatch.setattr(player_mod.window, "bring_to_front", lambda title: (brought.append(title), flag.set()))
    plan.pop("window_client")
    assert Player({"f": parse("f")}, "MapleStory", flag).run(plan) == {"error": LIE_DETECTOR_ERROR}
    assert brought == ["MapleStory"]


# --- clear-alarm waits for the recording to end, and says how it went ---

def test_clear_alarm_waits_for_the_lie_detector_s_recording_to_end(tmp_path, monkeypatch, alarm_file, capsys):
    from gamelab.__main__ import LIE_DETECTOR_EXIT, main
    monkeypatch.setattr(lie_recorder, "LIE_RECORDINGS", tmp_path / "lie_detector")
    alarm.raise_alarm(frame())
    rec = Recording(tmp_path / "lie_detector", log=lambda m: None)
    rec.add(0.0, frame(), COUNTDOWN)
    for _ in range(250):
        if (rec.folder / INDEX).exists():
            break
        time.sleep(0.02)
    # Cleared now, a running player would stop END_S after the last sight, the person maybe still at it.
    assert main(["clear-alarm"]) == LIE_DETECTOR_EXIT
    out = capsys.readouterr().out
    assert out.startswith(f"the Lie Detector's recording is still going ({rec.folder}): it ends once the game has "
                          "shown no Lie Detector for 10 s (a window over some of it counts")
    assert "The alarm stays up" in out and alarm_file.exists()
    rec.add(0.25, frame(), GONE)
    finished(rec)
    assert main(["clear-alarm"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("cleared the Lie Detector alarm from ") and not alarm_file.exists()
    assert f"the last recording: {rec.folder} (answered: 2 looks over 0 s, ended: gone)" in out
    assert "a running player stops now" in out and "python -m gamelab player --elevate" in out
    assert main(["clear-alarm"]) == 0
    assert capsys.readouterr().out.startswith("no Lie Detector alarm is set")
