"""analysis.budget, the live processes' budget sheet (its module docstring), on telemetry made up in the test's own
telemetry folder (tests/conftest.py makes telemetry.FOLDER the test's): the perception service's half hour from
06:00, its first 10 minutes seeing the game with nothing hunting, the next 10 with a tour hunting, the last 10 with the
game closed; the tour's file; the key player's; and a simulated run's, which no sheet reads."""

import json
import os
import time
from pathlib import Path

import pytest

from gamelab import telemetry
from gamelab.analysis import budget

T0 = time.mktime(time.strptime("20261117-060000", telemetry.STAMP))
HUNT = (T0 + 600, T0 + 1200)  # the tour's first record and its last
CROWDED = (70, 90, 110)  # the perception service's hunting windows with a crowd in them (the others' passes 18 ms)


@pytest.fixture(autouse=True)
def own_base(monkeypatch, tmp_path):
    """No test reads or writes the committed base (budget.BASE): each has its own, not written yet."""
    monkeypatch.setattr(budget, "BASE", tmp_path / "budget_base.json")


def _rec(t: float, topic: str, **data) -> dict:
    return {"t": round(t, 3), "topic": topic, **data}


def _write(folder: Path, start: float, name: str, records: list[dict], separators=(",", ":")) -> Path:
    """A telemetry file as telemetry.record_to names it and its Recorder writes it, last written at its last record."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime(telemetry.STAMP, time.localtime(start))}-{name}.jsonl"
    records = sorted(records, key=lambda r: r["t"])
    path.write_text("".join(json.dumps(r, separators=separators) + "\n" for r in records), encoding="utf-8")
    last = records[-1]["t"]
    os.utime(path, (last, last))
    return path


def _minutes(start: float, end: float, gc, proc) -> list[dict]:
    """A process's gc and proc records once a minute from `start` + 60 s to `end` (gcstats.report_every), each made by
    `gc(t)` and `proc(t)` (proc None: before 2026-11-17, none)."""
    out, t = [], start + 60
    while t <= end + 1e-6:
        out.append(_rec(t, "gc", seconds=60.0, **gc(t)))
        if proc is not None:
            out.append(_rec(t, "proc", seconds=60.0, threads=12, handles=300, **proc(t)))
        t += 60
    return out


def _hunting(t: float) -> bool:
    return HUNT[0] < t <= HUNT[1]


def _perceive(folder: Path, hist=True, proc=True, calm=18) -> Path:
    """The perception service: a perf record every 10 s (a hunting window's passes `calm` ms, but for 3 with a crowd in
    them: CROWDED), its scenes (never a hunt's frame age), gc and proc once a minute."""
    records = [_rec(T0, "session", map=10002073, command="perceive", mode="watch")]
    for i in range(1, 181):
        t = T0 + 10 * i
        if t <= HUNT[0]:  # seeing the game, nothing hunting
            fps, cores, passes, h, age = 15.0, 0.3, [10.0, 10.0, 12.0, 12.0], {"10": 140, "12": 10}, [20.0, 25.0]
        elif t <= HUNT[1] and i in CROWDED:
            fps, cores, passes, age = 15.0, 0.75, [30.0, 60.0, 60.0, 60.0], [25.0, 30.0]
            h = {"18": 50, "30": 80, "60": 20}
        elif t <= HUNT[1]:
            fps, cores, passes, h, age = 15.0, 0.75, [float(calm)] * 4, {str(calm): 150}, [25.0, 30.0]
        else:  # the game closed
            fps, cores, passes, h, age = 0.0, 0.01, [None] * 4, {}, [None, None]
        r = _rec(t, "perf", s=10.0, fps=fps, cores=cores, pass_ms=passes, look_ms=[3.0, 4.0], age_ms=age)
        if hist:
            r["pass_hist"] = h
        records += [r, _rec(t - 5, "scene", her=None, seq=i, age=999)]
    records += _minutes(T0, T0 + 1800, lambda t: dict(collections=[10, 2, 0], pause_ms=6.0, longest_ms=3.0,
                                                      frozen=120000),
                        (lambda t: dict(cores=0.0, cpu_s=0.0, rss_mb=640.0 if t == T0 + 900 else
                                        620.0 if _hunting(t) else 450.0 if t > HUNT[1] else 500.0,
                                        private_mb=700.0)) if proc else None)
    return _write(folder, T0, "perceive", records)


def _tour(folder: Path, plans=True, proc=True) -> Path:
    """A tour hunting from 06:10 to 06:20: a look every 2 s (its frame 40 ms old but every 30th's 150), a replan every
    30 s (3 ms but one of 12.5), a plan every 10 s, gc and proc once a minute (a collection of 164 ms once)."""
    a, b = HUNT
    records = [_rec(a, "session", map=10002073, command="tour", mode="live")]
    records += [_rec(a + 2 + 2 * i, "scene", her=None, seq=i, age=150 if i % 30 == 29 else 40) for i in range(300)]
    records += [_rec(a + 15 + 30 * j, "replan", why="x", kind="flow", think_ms=12.5 if j == 7 else 3.0)
                for j in range(20)]
    if plans:
        for k in range(60):
            if k in (3, 10, 17, 24, 31, 38, 45, 52):  # spliced: its clock the running plan's
                handoff, first, over, spliced = 4.0, 300.0, -250.0, True
            elif k in (20, 40):  # cut before its first key
                handoff, first, over, spliced = 5.0, None, None, False
            elif k in (11, 33):
                handoff, first, over, spliced = 30.0, 50.0, 31.0, False
            else:
                handoff, first, over, spliced = 5.0, 25.0, 6.0, False
            records.append(_rec(a + 5 + 10 * k, "plan", id=f"p{k}", name="flow", kind="flow", n=4, at_ms=0,
                                lead_ms=14, handoff_ms=handoff, setup_ms=1.0, first_key_ms=first,
                                key_overhead_ms=over, spliced=spliced, problems=[]))
    records += _minutes(a, b, lambda t: dict(collections=[30, 5, 1 if t == a + 300 else 0], pause_ms=20.0,
                                             longest_ms=164.0 if t == a + 300 else 8.0,
                                             frozen=0 if t == a + 60 else 250000),
                        (lambda t: dict(cores=0.2, cpu_s=12.0, rss_mb=820.0 if t == b else 800.0, private_mb=900.0))
                        if proc else None)
    return _write(folder, a, "tour", records)


def _player(folder: Path) -> Path:
    """The key player through the half hour: 3 s of CPU a minute while she hunts, 0.6 otherwise."""
    records = [_rec(T0, "session", command="player", mode="live")]
    records += _minutes(T0, T0 + 1800, lambda t: dict(collections=[1, 0, 0], pause_ms=0.5, longest_ms=0.4, frozen=0),
                        lambda t: dict(cores=0.0, cpu_s=3.0 if _hunting(t - 30) else 0.6, rss_mb=60.0,
                                       private_mb=50.0))
    return _write(folder, T0, "player", records)


def _pet(folder: Path) -> Path:
    """A pet host from 06:02 to 06:08, while nothing hunts."""
    records = [_rec(T0 + 120, "session", map=10002073, command="pet", mode="live")]
    records += _minutes(T0 + 120, T0 + 480, lambda t: dict(collections=[2, 0, 0], pause_ms=1.0, longest_ms=1.0,
                                                           frozen=5000),
                        lambda t: dict(cores=0.0, cpu_s=1.2, rss_mb=300.0, private_mb=280.0))
    return _write(folder, T0 + 120, "pet", records)


def _simulated(folder: Path) -> Path:
    """A simulated run's file in the folder, over the same half hour (no live process's)."""
    records = [_rec(T0 + 1, "session", map=10002073, command="sim", scenario="loop_tree_walls", mode="sim")]
    records += _minutes(T0 + 1, T0 + 1790, lambda t: dict(collections=[9, 9, 9], pause_ms=999.0, longest_ms=999.0,
                                                          frozen=0),
                        lambda t: dict(cores=9.0, cpu_s=540.0, rss_mb=9999.0, private_mb=9999.0))
    return _write(folder, T0 + 1, "sim-loop_tree_walls", records)


def _lab(folder: Path, *, hist=True, proc=True, plans=True, player=True, pet=False, calm=18) -> Path:
    _perceive(folder, hist=hist, proc=proc, calm=calm)
    _tour(folder, plans=plans, proc=proc)
    if player:
        _player(folder)
    if pet:
        _pet(folder)
    _simulated(folder)
    return folder


def _by(sheet, activity: str) -> dict[str, budget.Row]:
    return {r.id: r for r in sheet.rows if r.activity == activity}


def test_the_hours_split_by_activity_with_hunting_first():
    """The default window is the newest perception service's file's span (06:00-06:30): 10 minutes seeing the game
    (idle), 10 within the tour's first and last record (hunting), 10 whose windows saw no frame (closed); hunting's rows
    first, each activity's beginning with the perception service's."""
    _lab(telemetry.FOLDER)
    sheet = budget.gather()
    assert (sheet.lo, sheet.hi) == (T0, T0 + 1800)
    assert sheet.hours == pytest.approx({"hunting": 1 / 6, "idle": 1 / 6, "closed": 1 / 6})
    activities = [r.activity for r in sheet.rows]
    assert activities == sorted(activities, key=budget.ACTIVITIES.index) and activities[0] == "hunting"
    for a in budget.ACTIVITIES:
        assert next(r.id for r in sheet.rows if r.activity == a).startswith("perceive.")
    assert sorted({r.process for r in sheet.runs}) == ["perceive", "player", "tour"]  # (not the simulator's)
    assert not [r for r in sheet.rows if r.id.startswith("sim.")]
    hunting, idle, closed = (_by(sheet, a) for a in budget.ACTIVITIES)
    assert hunting["perceive.cores"].now == 0.75 and idle["perceive.cores"].now == 0.3
    assert closed["perceive.cores"].now == 0.01 and closed["perceive.fps"].now == 0.0
    assert hunting["perceive.fps"].now == 15.0 and hunting["perceive.fps"].n == 60
    assert hunting["perceive.age_ms.p50"].now == 25.0 and idle["perceive.age_ms.p50"].now == 20.0
    # No pass, no age while closed; the hunts' rows while hunting alone.
    assert "perceive.pass_ms.p50" not in closed and "perceive.age_ms.p50" not in closed
    assert "hunt.frame_age_ms.p50" in hunting and not [i for i in {**idle, **closed} if i.startswith("hunt.")]


def test_a_pass_is_exact_from_its_histogram_else_the_windows_numbers_say_it():
    """With pass_hist (from 2026-11-17) the passes' percentiles are exact: of 9,000 hunting passes, 8,700 at 18 ms, 240
    at 30 and 60 at 60, the p99 is 30. Without it, the 99th percentile of the windows' p99s is 60 (three crowded
    windows' of 60), and the row says how it was made."""
    _lab(telemetry.FOLDER)
    hunting, idle = _by(budget.gather(), "hunting"), _by(budget.gather(), "idle")
    p50, p99 = hunting["perceive.pass_ms.p50"], hunting["perceive.pass_ms.p99"]
    assert (p50.now, p99.now, p99.n, p99.source) == (18.0, 30.0, 9000, "perf.pass_hist")
    assert (idle["perceive.pass_ms.p50"].now, idle["perceive.pass_ms.p99"].now) == (10.0, 12.0)
    old = telemetry.FOLDER.parent / "old"
    _lab(old, hist=False)
    hunting = _by(budget.gather([old]), "hunting")
    p50, p99 = hunting["perceive.pass_ms.p50"], hunting["perceive.pass_ms.p99"]
    assert (p50.now, p99.now, p99.n) == (18.0, 60.0, 60)
    assert p50.source.startswith("perf.pass_ms[0], the median of the windows' medians")
    assert p99.source.startswith("perf.pass_ms[2], the 99th percentile of the windows' p99s")
    assert "60 of the 60 windows have no pass_hist" in p99.source


def test_each_process_cores_memory_and_collections_and_the_cores_in_all():
    """A process's cores are its CPU over its minutes (proc), the perception service's its windows' (perf); in all,
    every process's CPU over the activity's time: hunting 450 + 120 + 30 CPU s in 600 s, idle 180 + 6, closed 6 + 6."""
    _lab(telemetry.FOLDER)
    sheet = budget.gather()
    hunting, idle, closed = (_by(sheet, a) for a in budget.ACTIVITIES)
    assert (hunting["tour.cores"].now, hunting["tour.cores"].n) == (0.2, 10)
    assert hunting["player.cores"].now == 0.05 and idle["player.cores"].now == 0.01
    assert hunting["total.cores"].now == 1.0 and idle["total.cores"].now == 0.31 and closed["total.cores"].now == 0.02
    assert hunting["total.cores"].source == "perf.cores and proc.cpu_s over the hunting time: perceive, tour, player"
    assert hunting["perceive.rss_mb"].now == 640.0 and hunting["tour.rss_mb"].now == 820.0
    assert closed["perceive.rss_mb"].now == 450.0 and "tour.cores" not in closed  # (no tour then)
    # Its collections: the tour's 200 ms in 10 minutes, one full, the longest 164, frozen after its first minute.
    assert hunting["tour.gc.pause_ms_per_h"].now == 1200.0 and hunting["tour.gc.longest_ms"].now == 164.0
    assert hunting["tour.gc.full_per_h"].now == 6.0 and hunting["tour.gc.frozen"].now == 0.9
    assert hunting["perceive.gc.pause_ms_per_h"].now == 360.0 and hunting["perceive.gc.frozen"].now == 1.0
    assert hunting["player.gc.frozen"].now == 0.0 and idle["player.gc.longest_ms"].now == 0.4
    ids = list(hunting)
    assert ids.index("perceive.age_ms.p50") < ids.index("perceive.rss_mb") < ids.index("tour.cores") < ids.index(
        "player.cores") < ids.index("total.cores") < ids.index("perceive.gc.pause_ms_per_h") < ids.index(
        "hunt.frame_age_ms.p50")


def test_the_hunts_frame_age_replans_and_plans():
    """The hunt's looks (290 frames 40 ms old, 10 150), replans (19 of 3 ms, one 12.5) and plans: the hand-off of all
    60, the first key of the 58 that sent one, and the key overhead of the 50 sent ones (a splice's clock is the running
    plan's: its overhead is no hand-off's)."""
    _lab(telemetry.FOLDER)
    hunting = _by(budget.gather(), "hunting")
    now = {i: (r.now, r.n) for i, r in hunting.items() if i.startswith("hunt.")}
    assert now == {"hunt.frame_age_ms.p50": (40.0, 300), "hunt.frame_age_ms.p99": (150.0, 300),
                   "hunt.think_ms.p50": (3.0, 20), "hunt.think_ms.p99": (12.5, 20),
                   "hunt.handoff_ms.p50": (5.0, 60), "hunt.handoff_ms.p99": (30.0, 60),
                   "hunt.first_key_ms.p50": (25.0, 58), "hunt.first_key_ms.p99": (300.0, 58),
                   "hunt.key_overhead_ms.p50": (6.0, 50), "hunt.key_overhead_ms.p99": (31.0, 50)}


def test_a_row_whose_records_are_missing_says_why():
    """Telemetry from before 2026-11-17: no pass_hist, no proc record, no plan record, no key player's file. Each row
    that can't be made says why; the cores in all are the perception service's alone, and say whose are missing."""
    _lab(telemetry.FOLDER, hist=False, proc=False, plans=False, player=False)
    sheet = budget.gather()
    hunting = _by(sheet, "hunting")
    assert hunting["tour.cores"].now is None and hunting["tour.cores"].n == 0
    assert hunting["tour.cores"].source == "missing: no proc record of tour (gcstats, from 2026-11-17)"
    assert hunting["perceive.rss_mb"].source == "missing: no proc record of perceive (gcstats, from 2026-11-17)"
    assert hunting["player.cores"].source == ("missing: no key player's file (<time>-player.jsonl, from 2026-11-17) in "
                                              "the window")
    assert hunting["player.gc.longest_ms"].source == hunting["player.cores"].source
    assert hunting["hunt.handoff_ms.p99"].source == ("missing: no plan record (client.wait, from 2026-11-17; none from "
                                                     "a player started before)")
    assert hunting["total.cores"].now == 0.75
    assert hunting["total.cores"].source.endswith(": perceive (none from tour, player)")
    assert hunting["tour.gc.longest_ms"].now == 164.0  # (gc from 2026-10-26: there)
    text = sheet.text()
    assert "  tour.cores " in text and "missing: no proc record of tour (gcstats, from 2026-11-17)" in text
    # A tour alone: no perception service's file, so none of its rows.
    alone = budget.gather([next(telemetry.FOLDER.glob("*-tour.jsonl"))])
    hunting = _by(alone, "hunting")
    assert alone.hours == pytest.approx({"hunting": 1 / 6, "idle": 0.0, "closed": 0.0})
    assert hunting["perceive.pass_ms.p50"].source == ("missing: no perception service's file (<time>-perceive.jsonl) "
                                                      "in the window")
    assert hunting["hunt.frame_age_ms.p99"].now == 150.0


def test_the_base_it_writes_and_the_verdicts_against_it(tmp_path, monkeypatch, capsys):
    """--write-base: the window's rows with a number, every activity's, a limit each (+10%, or +2 ms where that's more;
    less 10% for those better higher), the plan's targets. Against it, a slower pass is over its limit, an unchanged row
    ok, a row with no base or no number now '-', and a row of the base's whose process didn't run is still listed."""
    monkeypatch.setattr(budget, "commit", lambda: "a" * 40)
    _lab(telemetry.FOLDER, pet=True)
    base = tmp_path / "base.json"
    assert budget.main(["--write-base", "--base", str(base)]) == 0
    assert f"base written: {base}" in capsys.readouterr().out
    made = json.loads(base.read_text(encoding="utf-8"))
    assert (made["format"], made["commit"], made["targets"]) == (1, "a" * 40, budget.TARGETS)
    assert made["made_from"] == {"from": "2026-11-17 06:00:00", "to": "2026-11-17 06:30:00", "hunting_h": 0.167,
                                 "idle_h": 0.167, "closed_h": 0.167}
    rows, limits = made["rows"], made["limits"]
    assert rows["hunting"]["perceive.pass_ms.p50"] == {"value": 18.0, "n": 9000, "unit": "ms",
                                                       "source": "perf.pass_hist"}
    assert limits["hunting"]["perceive.pass_ms.p50"] == {"max": 20.0}  # (18 + 2 ms: more than + 10%)
    assert limits["hunting"]["perceive.pass_ms.p99"] == {"max": 33.0}  # (30 + 10%)
    assert limits["hunting"]["tour.cores"] == {"max": 0.22} and limits["hunting"]["perceive.fps"] == {"min": 13.5}
    assert limits["hunting"]["tour.gc.frozen"] == {"min": 0.81} and limits["idle"]["pet.cores"] == {"max": 0.022}
    assert "tour.cores" not in rows["closed"] and not [i for i in rows["idle"] if i.startswith("hunt.")]
    assert all(v["value"] is not None for a in rows.values() for v in a.values())
    # Now slower: the calm windows' passes 21 ms, no pet, no key player.
    slower = tmp_path / "slower"
    _lab(slower, calm=21, player=False)
    out = tmp_path / "rows.json"
    assert budget.main([str(slower), "--base", str(base), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    rows = {(r["activity"], r["id"]): r for r in json.loads(out.read_text(encoding="utf-8"))["rows"]}
    assert rows["hunting", "perceive.pass_ms.p50"] == {
        "id": "perceive.pass_ms.p50", "activity": "hunting", "unit": "ms", "base": 18.0, "now": 21.0, "n": 9000,
        "limit": {"max": 20.0}, "verdict": "over", "source": "perf.pass_hist"}
    assert rows["hunting", "perceive.pass_ms.p99"]["verdict"] == "ok"  # (30 against 33)
    assert rows["hunting", "tour.cores"]["verdict"] == "ok" and rows["idle", "perceive.cores"]["verdict"] == "ok"
    player = rows["hunting", "player.cores"]
    assert (player["base"], player["now"], player["verdict"]) == (0.05, None, "-")
    pet = rows["idle", "pet.cores"]  # (the base's: no pet now)
    assert (pet["base"], pet["now"], pet["verdict"], pet["source"]) == (
        0.02, None, "-", "missing: not in this window's telemetry")
    assert f"base: {base}, commit {'a' * 40}, made from 2026-11-17 06:00:00 to 2026-11-17 06:30:00" in text
    line = next(x for x in text.splitlines() if x.startswith("  perceive.pass_ms.p50 "))
    assert line.split()[:7] == ["perceive.pass_ms.p50", "18.0", "21.0", "+3.00", "<=", "20.0", "over"]
    # No base yet: '-' throughout, and the header says how one is made.
    assert budget.main([str(slower), "--base", str(tmp_path / "none.json")]) == 1
    assert "no base at" in capsys.readouterr().out
    assert budget.main([str(slower)]) == 0  # (budget.BASE: the test's own, none)
    text = capsys.readouterr().out
    assert "isn't written yet: --write-base writes it" in text
    line = next(x for x in text.splitlines() if x.startswith("  perceive.pass_ms.p50 "))
    assert line.split()[:6] == ["perceive.pass_ms.p50", "-", "21.0", "-", "-", "-"]


def test_the_json_rows_and_one_activity(capsys):
    """--json: the window, its hours, the files read and the rows {id, activity, unit, base, now, n, limit, verdict,
    source}; `-` puts it on the console without the sheet; --activity keeps one activity's rows."""
    _lab(telemetry.FOLDER)
    assert budget.main(["--json", "-", "--activity", "hunting"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"from", "to", "hours", "files", "base", "rows"}
    assert out["hours"] == {"hunting": 0.167, "idle": 0.167, "closed": 0.167} and out["base"] is None
    names = sorted(Path(f).name.split("-", 2)[2] for f in out["files"])
    assert names == ["perceive.jsonl", "player.jsonl", "tour.jsonl"]  # (not the simulator's)
    assert {r["activity"] for r in out["rows"]} == {"hunting"}
    for r in out["rows"]:
        assert set(r) == {"id", "activity", "unit", "base", "now", "n", "limit", "verdict", "source"}
        assert r["verdict"] == "-" and (r["now"] is None) == r["source"].startswith("missing: ")
    assert budget.main(["--activity", "idle"]) == 0
    text = capsys.readouterr().out
    assert "\nidle, 0.17 h\n" in text and "hunting, " not in text and "  perceive.pass_ms.p99 " in text


def test_the_sheet_says_the_window_its_hours_and_files():
    _lab(telemetry.FOLDER)
    sheet = budget.gather()
    sheet.compare(None)
    lines = sheet.text().splitlines()
    assert lines[0] == ("budget from 2026-11-17 06:00:00 to 2026-11-17 06:30:00 (0.50 h): hunting 0.17 h, idle 0.17 h, "
                        "closed 0.17 h")
    assert lines[1] == f"3 files (perceive 1, player 1, tour 1): {telemetry.FOLDER}"
    assert lines[2].startswith("base: none (") and "--write-base" in lines[2]
    heads = [x for x in lines if x and not x.startswith(" ") and x != lines[0]][2:]
    assert heads == ["hunting, 0.17 h", "idle, 0.17 h", "closed, 0.17 h"]
    assert lines[lines.index("hunting, 0.17 h") + 1].split() == ["metric", "base", "now", "change", "limit", "verdict",
                                                                  "unit", "n", "source"]


def test_the_window_since_last_or_files_and_what_is_left_out(capsys):
    _lab(telemetry.FOLDER)
    # The last 10 minutes to 06:30: the game closed; the tour's file ends where it begins.
    sheet = budget.gather(last_s=600, now=T0 + 1800)
    assert (sheet.lo, sheet.hi) == (T0 + 1200, T0 + 1800)
    assert sheet.hours == pytest.approx({"hunting": 0.0, "idle": 0.0, "closed": 1 / 6})
    assert {r.activity for r in sheet.rows} == {"closed"}
    assert "\nhunting: none in the window\n" in sheet.text()
    # From 06:10 to now (later than the files: cut to what they hold).
    sheet = budget.gather(since=budget.since_of("20261117-0610"), now=T0 + 7200)
    assert (sheet.lo, sheet.hi) == (T0 + 600, T0 + 1800)
    assert sheet.hours == pytest.approx({"hunting": 1 / 6, "idle": 0.0, "closed": 1 / 6})
    assert budget.main(["--since", "2026-11-17 06:10", "--json", "-"], now=T0 + 7200) == 0
    assert json.loads(capsys.readouterr().out)["from"] == "2026-11-17 06:10:00"
    # A file named beside a folder is read whole, the window from the earliest to the latest: a tour of 05:00-05:10
    # and the folder's half hour from 06:00 make an hour and a half, the two tours' 20 minutes hunting, 10 idle, the
    # hour closed (05:10-06:00 with no perception service, 06:20-06:30 the game closed). A folder with no perception
    # service's file adds no span.
    early = T0 - 3600
    other = _write(telemetry.FOLDER.parent / "earlier", early, "tour",
                   [_rec(early, "session", command="tour", mode="live")]
                   + [_rec(early + 2 * i, "scene", her=None, age=70) for i in range(1, 301)])
    sheet = budget.gather([telemetry.FOLDER, other])
    assert (sheet.lo, sheet.hi) == (early, T0 + 1800)
    assert sheet.hours == pytest.approx({"hunting": 1 / 3, "idle": 1 / 6, "closed": 1.0})
    looks = _by(sheet, "hunting")["hunt.frame_age_ms.p50"]
    assert (looks.now, looks.n) == (70.0, 600)  # (the folder's tour's 300 looks, 290 of them 40 ms, and the other's)
    (telemetry.FOLDER.parent / "no-perceive").mkdir()
    sheet = budget.gather([telemetry.FOLDER.parent / "no-perceive", other])
    assert (sheet.lo, sheet.hi) == (early, early + 600)
    assert sheet.hours == pytest.approx({"hunting": 1 / 6, "idle": 0.0, "closed": 0.0})
    # Before the files: nothing.
    assert budget.main(["--last", "1h"], now=T0 - 7200) == 1
    assert "no telemetry in" in capsys.readouterr().out
    # The window's options.
    assert budget.since_of("20261117-06") == T0 and budget.since_of("20261117-063000") == T0 + 1800
    assert budget.since_of("20261117") == time.mktime(time.strptime("20261117-000000", telemetry.STAMP))
    assert budget.span_of("90m") == 5400 and budget.span_of("2") == 7200 and budget.span_of("1.5h") == 5400
    with pytest.raises(SystemExit):
        budget.main(["--last", "soon"])
    with pytest.raises(SystemExit):
        budget.main(["--since", "2026"])


def test_no_telemetry_to_read(tmp_path, capsys):
    assert budget.main([]) == 1  # (no folder yet)
    assert "no perception service's file" in capsys.readouterr().out
    _tour(telemetry.FOLDER)
    assert budget.main([]) == 1  # (a hunt's file, but no window to read it in: name it)
    assert "name its FILES, or a window with --since or --last" in capsys.readouterr().out
    # The newest perception service's file empty (a run that stopped at once): the newest with a record is the window.
    _perceive(telemetry.FOLDER)
    empty = telemetry.FOLDER / "20261117-070000-perceive.jsonl"
    empty.write_text("", encoding="utf-8")
    os.utime(empty, (T0 + 3600, T0 + 3600))
    sheet = budget.gather()
    assert (sheet.lo, sheet.hi) == (T0, T0 + 1800) and sheet.hours["hunting"] == pytest.approx(1 / 6)
    assert budget.main([str(tmp_path / "nowhere.jsonl")]) == 1
    assert "no such file or folder" in capsys.readouterr().out


def test_a_file_is_a_process_by_its_name_or_session_and_its_lines_are_read_however_written(tmp_path):
    """A part's number and the command's mode words are no process: 'hunt-kill-part2' is the hunt, a hunt's span is
    hunting. A file written with spaces after its separators, or its last line half-written, reads the same; a record
    with a time of its own (a lie_target's, its frame's clock) moves no window."""
    assert budget.named(Path("20261117-061500-hunt-kill-part2.jsonl")) == (T0 + 900, "hunt-kill")
    assert budget.named(Path("notes.jsonl")) == (None, "notes")
    assert [budget.process_of(n) for n in ("hunt-kill", "nav-park", "perceive", "sim-loop_tree")] == [
        "hunt", "nav", "perceive", "sim"]
    records = [_rec(T0, "session", map=1, command="hunt-kill", mode="live"),
               _rec(T0 + 30, "scene", her=None, age=33), _rec(T0 + 60, "scene", her=None, age=35)]
    path = _write(tmp_path, T0, "hunt-kill-part2", records, separators=(", ", ": "))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"t":%.3f,"topic":"scene","her":nu' % (T0 + 90))  # (still being written)
    run = budget.read(path)
    assert (run.process, run.first, run.last, run.ages) == ("hunt", T0, T0 + 90, [(T0 + 30, 33.0), (T0 + 60, 35.0)])
    assert budget.span(path) == (T0, T0 + 90)
    sheet = budget.gather([path])
    assert sheet.hours == pytest.approx({"hunting": 90 / 3600, "idle": 0.0, "closed": 0.0})
    assert _by(sheet, "hunting")["hunt.frame_age_ms.p50"].now == 33.0
    # A session's command over its file's name; a simulated session's file is left out.
    other = _write(tmp_path, T0, "copy", [_rec(T0, "session", command="tour", mode="live"),
                                          _rec(T0 + 10, "scene", age=50)])
    assert budget.read(other).process == "tour" and budget.read(other).ages == [(T0 + 10, 50.0)]
    sim = _write(tmp_path, T0, "copy2", [_rec(T0, "session", command="tour", mode="sim"),
                                         _rec(T0 + 10, "scene", age=1)])
    assert budget.read(sim).skip
    # A perception service's file with a lie_target record between its others, its time its frame's (no epoch time).
    odd = tmp_path / "20261117-060000-perceive.jsonl"
    records = [_rec(T0, "session", command="perceive", mode="watch"), _rec(386789.408, "lie_target", seq=1),
               _rec(T0 + 600, "perf", s=10.0, fps=15.0, cores=0.5, pass_ms=[18.0] * 4)]
    odd.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records), encoding="utf-8")
    sheet = budget.gather([odd])
    assert budget.span(odd) == (sheet.lo, sheet.hi) == (T0, T0 + 600)
