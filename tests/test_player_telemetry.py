"""The key player's own telemetry file (control.player._telemetry, from 2026-11-17): `<time>-player.jsonl` in
telemetry.FOLDER, its `session` record, then its `gc` and `proc` records once a minute (gcstats.report_every), the file
closed as the player stops; a file that can't be made stops nothing, and a player that refuses to start makes none.
`_serve_held` with everything outside faked (tests/conftest.py gives each test a telemetry folder of its own and no
reporting thread). And no reader of the live runs takes the file for a run's (telemetry.player_file)."""

import sys
from types import SimpleNamespace

from gamelab import gcstats, telemetry
from gamelab.control import player as player_mod


class _Watch:
    """The Lie Detector's watch, started and nothing more (the loop that would look to it, `_serve`, is faked)."""

    def start(self):
        pass


def _held(tmp_path, monkeypatch, serve=None) -> list:
    """`_serve_held` made ready to run: the lab in tmp_path, the config made up, its watch a stand-in and its loop
    (`_serve`) `serve`, by default one that returns at once. Returns the reporter's calls, (emit, when) each: each makes
    the records of a minute at once (gcstats.report, as report_every's thread does once a minute)."""
    (tmp_path / "inbox").mkdir()
    for name, path in (("LAB", tmp_path), ("INBOX", tmp_path / "inbox"), ("OUTBOX", tmp_path / "outbox"),
                       ("STOP", tmp_path / "STOP"), ("PLAYER_LOG", tmp_path / "player.log"),
                       ("PLAYER_INFO", tmp_path / "player.json"), ("ALARM_KEYS", tmp_path / "alarm_keys.json")):
        monkeypatch.setattr(player_mod, name, path)
    monkeypatch.setattr(player_mod.config, "load",
                        lambda path, combos: SimpleNamespace(keys=None, game_window_title="MapleStory"))
    monkeypatch.setattr(player_mod.win32, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(player_mod, "Watchdog", lambda *a, **k: _Watch())
    monkeypatch.setattr(player_mod, "_serve", serve or (lambda player, watchdog, idle_since: None))
    calls = []

    def report_every(emit, seconds=gcstats.REPORT_S, reader="telemetry", when=lambda: True):
        calls.append((emit, when))
        gcstats.STATS.take("test-player")
        gcstats.report(emit, "test-player", gcstats.Usage(), when)
    monkeypatch.setattr(gcstats, "report_every", report_every)
    return calls


def _log(tmp_path) -> str:
    return (tmp_path / "player.log").read_text(encoding="utf-8")


def test_the_player_records_its_session_then_its_gc_and_proc_in_a_file_of_its_own(tmp_path, monkeypatch):
    serving = []

    def serve(player, watchdog, idle_since):  # (its plans: the file is being written meanwhile)
        serving.append(telemetry.to_file())
    calls = _held(tmp_path, monkeypatch, serve)
    player_mod._serve_held()
    [path] = (tmp_path / "telemetry").glob("*.jsonl")
    assert path.name.endswith("-player.jsonl") and serving == [True]
    assert calls == [(telemetry.emit, telemetry.to_file)]  # (the records go into its file, never a test's)
    assert not telemetry.recording()  # stopped as the player stops: its file closed, with all of it
    session, collections, proc = telemetry.read(path)
    assert (session["topic"], session["command"], session["mode"]) == ("session", "player", "live")
    assert collections["topic"] == "gc" and set(collections) >= {"collections", "pause_ms", "longest_ms", "frozen"}
    assert proc["topic"] == "proc" and set(proc) == {"t", "topic", "cores", "cpu_s", "seconds", "rss_mb",
                                                     "private_mb", "threads", "handles"}
    assert proc["cores"] >= 0 and proc["cpu_s"] >= 0 and proc["threads"] >= 1
    if sys.platform == "win32":
        assert proc["rss_mb"] > 0 and proc["private_mb"] > 0 and proc["handles"] > 0
    assert f"telemetry: {path} (its garbage collections, CPU and memory once a minute)" in _log(tmp_path)


def test_a_player_whose_telemetry_file_cant_be_made_plays_all_the_same(tmp_path, monkeypatch):
    served = []
    calls = _held(tmp_path, monkeypatch, lambda player, watchdog, idle_since: served.append(True))
    monkeypatch.setattr(telemetry, "record_to", lambda *a, **k: None)  # (as on a full disk: record_to says why)
    player_mod._serve_held()
    assert served == [True] and calls == []
    assert "no telemetry: its file couldn't be made" in _log(tmp_path)

    def broken(*a, **k):
        raise RuntimeError("no folder")
    monkeypatch.setattr(telemetry, "record_to", broken)
    player_mod._serve_held()
    assert served == [True, True] and calls == [] and not telemetry.recording()
    assert "no telemetry: RuntimeError: no folder" in _log(tmp_path)


def test_a_player_that_refuses_to_start_makes_no_telemetry_file(tmp_path, monkeypatch):
    def serve(player, watchdog, idle_since):
        raise AssertionError("it started")
    calls = _held(tmp_path, monkeypatch, serve)
    monkeypatch.setattr(player_mod, "alarm_up", lambda: True)
    player_mod._serve_held()
    assert "refusing to start: a Lie Detector alarm hasn't been cleared" in _log(tmp_path)
    assert calls == [] and not (tmp_path / "telemetry").exists() and not telemetry.recording()


def test_no_reader_of_the_live_runs_takes_the_players_file_for_one(tmp_path, monkeypatch, capsys):
    """The player outlives every hunt (STOP, 24 idle hours, a cleared Lie Detector or its watch stopping end it) and
    writes its file once a minute, so a minute after a hunt that file, or its latest part, is the one written to last;
    and its session record names no map. `python -m gamelab.analysis.jumps` with no file takes the hunt's all the same,
    and `coverage --live`, `respawn` and `jitter` count and read the hunt's alone: the player's counted as a run of
    whichever map was asked, and `jitter` looked through the perception service's files for its hours."""
    import json
    import os
    import time

    from gamelab import paths
    from gamelab.__main__ import main
    from gamelab.analysis import jumps
    t = time.time()
    tour = tmp_path / "20261117-085500-tour.jsonl"
    files = {tour: ([{"topic": "session", "command": "tour", "map": 10002073, "mode": "live", "t": t - 180},
                     {"topic": "log", "text": "a", "t": t - 120}], 120),
             tmp_path / "20261117-080000-player.jsonl": ([{"topic": "session", "command": "player", "mode": "live",
                                                           "t": t - 7200}, {"topic": "gc", "t": t - 70}], 10),
             tmp_path / "20261117-200000-player-part2.jsonl": ([{"topic": "session", "command": "player", "t": t - 60,
                                                                 "continues": "20261117-080000-player.jsonl",
                                                                 "part": 2}, {"topic": "proc", "t": t - 1}], 1)}
    for path, (records, ago) in files.items():
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        os.utime(path, (t - ago, t - ago))
    assert [telemetry.player_file(p.name) for p in files] == [False, True, True]
    monkeypatch.setattr(jumps, "TELEMETRY", tmp_path)
    assert jumps.main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{tour.name}: 0 jump throws chosen for their reach in 1.0 min"), out
    monkeypatch.setattr(paths, "TELEMETRY", tmp_path)
    assert main(["respawn", "--map", "10002073"]) == 0
    assert capsys.readouterr().out.startswith("1 files: ")
    assert main(["coverage", "--live", "--map", "10002073", "--picture", str(tmp_path / "coverage.png")]) == 0
    assert f"== live telemetry (1 files in {tmp_path}): 1 runs ==" in capsys.readouterr().out
    asked = []
    looked = jumps.service_records
    monkeypatch.setattr(jumps, "service_records", lambda path, rows: asked.append(path.name) or looked(path, rows))
    assert main(["jitter"]) == 0
    assert asked == [tour.name]
