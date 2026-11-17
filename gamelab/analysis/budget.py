"""The live processes' budget: what the perception service, the hunt, the key player and every other process that
records telemetry cost while she hunts, while the game is only watched and while it's closed, against a base: a sheet
made from their telemetry, offline and read only (the plan's S0: the numbers each later stage is measured by, S4's key
overhead, S5's pass, S6's collections and cores).

    python -m gamelab.analysis.budget [FILES ...] [--since STAMP | --last SPAN] [--base PATH] [--json OUT]
                                      [--write-base] [--activity hunting|idle|closed|all]

The files: FILES (telemetry files, or folders of them), else telemetry.FOLDER's, those that overlap the window. Each is
a process by its name (`<stamp>-<name>[-partN].jsonl`: telemetry.record_to) or its `session` record's `command`, the
name's first word (`hunt-kill` is the hunt, `nav-park` the nav); the simulator's runs and the soak's (mode `sim`,
`soak`), no live process's (the simulator's on its own clock), are left out. The window: `--since` a time to now (a
telemetry stamp, 20261117-063000, or its start: 20261117-0630, 20261117); `--last` a span up to now (2h, 90m, 1.5h, 1d,
30s; a bare number is hours); else the files named, whole, and the span of the newest perception service's file in the
folders that holds a record (`<stamp>-perceive.jsonl` or its newest part: 1.5-2.5 h while she plays, more with the
game closed; a base for an hour wants --since), from the earliest of them to the latest; each cut to what they hold.

Its activities, as the hours not hunting drown the hunts' numbers otherwise (the 10 s windows of 2026-11-01 to 11-07:
0.75 cores while hunting, 0.0 in the median window: 90% of them weren't hunting, 83% closed and 6% idle):
- hunting: within a hunt's file (`tour`, `hunt`, `nav`: behavior.guard.HUNTS), from its first record to its last;
- idle: outside them, the perception service seeing the game (a `perf` window with frames and a pass);
- closed: a `perf` window with no frame or no pass (the game closed or minimized), hunting or not, and a time outside
  the hunts with no perception service at all.
A record goes by its time, a window's (`perf`, `gc`, `proc`) by its middle. The sheet has hunting first, then idle,
then closed, and the hours of each.

Each activity's rows (id, unit: what they're made from):
- perceive.pass_ms.p50, .p99 (ms): `perf.pass_hist` (from 2026-11-17: the passes by the ms, so exact); a window
  without one (before), the windows' `pass_ms`: the median of their medians and the 99th percentile of their p99s, as
  the row's source says;
- perceive.cores, .fps (1/s), .age_ms.p50 (ms): `perf`, by each window's length (`s`); no pass and no age while closed;
- <process>.cores, .rss_mb (MB): `proc` (gcstats, from 2026-11-17): its CPU over its minutes, the most of its working
  set; of each process with a `gc` or `proc` record in it, and of the perception service and the key player always
  (the service's cores are its `perf` windows', finer);
- total.cores: the processes' CPU together over the activity's time;
- <process>.gc.pause_ms_per_h (ms/h), .gc.longest_ms (ms), .gc.full_per_h (1/h), .gc.frozen (share): `gc` (gcstats,
  once a minute): its pauses an hour, its longest, its full collections an hour, and the share of its minutes with
  objects frozen (gc.freeze: the service's as each run is made; tour's, pet --every's and nav's at warm-up from
  2026-11-17);
and while hunting, of the hunts' own records:
- hunt.frame_age_ms.p50, .p99: `scene.age` (from 2026-11-02: ms since the frame of each look showed);
- hunt.think_ms.p50, .p99: `replan.think_ms` (the navigator's replans);
- hunt.handoff_ms, .first_key_ms, .key_overhead_ms, each .p50 and .p99: `plan` (client.wait, from 2026-11-17):
  client.send to the player taking the plan, to its first key, and that less the plan's own wait (a splice's isn't a
  hand-off's, so the overhead is the sent plans' alone).
A row whose records are missing says `missing:` and why, not a number.

The sheet: a header with the window, the hours of each activity and the base's commit, then a line a row: the metric,
its base, now, the change, its limit and the verdict (`ok` within the limit, `over` past it, `-` with no base or no
number now), its unit, what it's made of (`n`: passes, windows, records, looks, plans) and its source. `--json OUT`: the
window and the same rows ({id, activity, unit, base, now, n, limit, verdict, source}) as JSON into OUT (`-`: the
console, without the sheet). `--activity`: one activity's rows alone (the sheet's and the JSON's).

The base: BASE (`budget_base.json` beside this file, committed: the plan's D1 writes it from the telemetry of a
supervised hour's hunt; none before), or `--base PATH`: {format, commit, made_from {from, to, hunting_h, idle_h,
closed_h}, rows {activity: {id: {value, n, unit, source}}}, limits {activity: {id: {max | min}}}, targets {stage: {id:
{max}}}}, the aggregates alone, no record. `--write-base` writes it from the window's rows, every activity's, into
`--base`'s path or BASE, after the sheet against the base before. A row's limit is its value + 10% (+2 ms where that's
more, for a row in ms), or less 10% for those better higher (perceive.fps, .gc.frozen): a regression shows. Its targets
are the plan's (§8), for the stages that would bring them about: S4 the hunt's key overhead under 1 ms at the p99, S5 a
pass's median 14 ms and its p99 25, S6 any process's longest collection 50 ms and 0.75 cores in all while hunting.

Imports: telemetry alone (its folder, its file names and listing).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from .. import telemetry

BASE = Path(__file__).with_name("budget_base.json")  # the committed base (the plan's D1 writes it; none before)
FORMAT = 1  # the base's
ACTIVITIES = ("hunting", "idle", "closed")  # in the sheet's order
HUNTS = ("tour", "hunt", "nav")  # the commands that hunt (behavior.guard.HUNTS, which analysis may not import)
NOT_LIVE = ("sim", "soak")  # the simulator's runs and the soak's: no live process's (the simulator's on its own clock)
ALWAYS = ("perceive", "player")  # the processes every activity has rows of, missing or not
ORDER = ("perceive", "tour", "hunt", "nav", "player", "pet")  # the processes' rows in this order, the others after
SLACK = 0.10  # a row's limit: its base + 10% (less 10% for one better higher) ...
SLACK_MS = 2.0  # ... or + 2 ms where that's more, for a row in ms
TARGETS = {"S4": {"hunt.key_overhead_ms.p99": {"max": 1}},
           "S5": {"perceive.pass_ms.p50": {"max": 14}, "perceive.pass_ms.p99": {"max": 25}},
           "S6": {"<any>.gc.longest_ms": {"max": 50}, "total.cores": {"max": 0.75}}}  # the plan's (§8)
TOPICS = frozenset({"session", "perf", "gc", "proc", "scene", "replan", "plan"})  # the topics the sheet reads
TAIL = 1 << 20  # bytes read off a file's end for its last record's time (`span`)
HOUR = 3600.0

# A record's line as telemetry.Recorder writes it begins {"t":<time>,"topic":"<topic>": the time and topic read off it
# leave the lines of the topics the sheet doesn't read unparsed (most of the service's: its scenes and tracks).
_HEAD = re.compile(r'\{"t":(null|-?[0-9][0-9.eE+-]*),"topic":"([^"\\]*)"')
_NAME = re.compile(r"(\d{8}-\d{6})-(.+?)(?:-part\d+)?")
_SPAN = re.compile(r"(\d+(?:\.\d*)?|\.\d+)\s*([smhd]?)")
_SPAN_S = {"s": 1.0, "m": 60.0, "h": HOUR, "d": 24 * HOUR, "": HOUR}


class Window(NamedTuple):
    """A `perf` record: the perception service's 10 s window (localization.service.Perf), by its middle."""
    mid: float
    s: float
    frames: bool  # it saw the game: a frame and a pass
    fps: float | None
    cores: float | None
    p50: float | None  # pass_ms[0]
    p99: float | None  # pass_ms[2]
    age: float | None  # age_ms[0]
    hist: tuple | None  # pass_hist, as (ms, passes, ms, passes, ...); None before 2026-11-17


class Collections(NamedTuple):
    """A `gc` record: a process's collections over a minute (gcstats.GcStats.take), by the minute's middle."""
    mid: float
    seconds: float
    pause_ms: float
    longest_ms: float
    full: int  # generation 2's
    frozen: bool  # objects in the permanent generation (gc.freeze)


class Usage(NamedTuple):
    """A `proc` record: a process's CPU and memory over a minute (gcstats.Usage), by the minute's middle."""
    mid: float
    seconds: float
    cpu_s: float | None
    rss_mb: float | None


class Plan(NamedTuple):
    """A `plan` record (control.client._record), at its time."""
    t: float
    handoff_ms: float | None
    first_key_ms: float | None
    key_overhead_ms: float | None
    spliced: bool


@dataclass
class Run:
    """One telemetry file's records that the sheet reads, those of the window."""
    path: Path
    process: str
    first: float | None = None  # its first record's time and its last's, all of its records' (a hunt's span)
    last: float | None = None
    skip: bool = False  # the simulator's or the soak's
    perf: list = field(default_factory=list)  # Window
    gc: list = field(default_factory=list)  # Collections
    proc: list = field(default_factory=list)  # Usage
    ages: list = field(default_factory=list)  # (t, ms): a scene's frame's age
    thinks: list = field(default_factory=list)  # (t, ms): a replan's
    plans: list = field(default_factory=list)  # Plan

    def take(self, topic: str, r: dict, t: float | None, lo: float | None, hi: float | None) -> None:
        """Record `r` of `topic`, at `t`, kept if it's in the window [lo, hi] (a window's record by its middle)."""
        if topic == "session":
            command = r.get("command")
            if isinstance(command, str) and command:
                self.process = process_of(command)
            self.skip = self.skip or r.get("mode") in NOT_LIVE or self.process in NOT_LIVE
            return
        if t is None:
            return
        if topic in ("perf", "gc", "proc"):
            seconds = _number(r.get("s" if topic == "perf" else "seconds"))
            if seconds is None or seconds <= 0 or not _inside(mid := t - seconds / 2, lo, hi):
                return
            if topic == "perf":
                passes, ages, hist = _list(r.get("pass_ms")), _list(r.get("age_ms")), r.get("pass_hist")
                fps, p50 = _number(r.get("fps")), _number(passes[0] if passes else None)
                self.perf.append(Window(
                    mid, seconds, p50 is not None and (fps is None or fps > 0), fps, _number(r.get("cores")), p50,
                    _number(passes[2] if len(passes) > 2 else None), _number(ages[0] if ages else None),
                    _hist(hist) if isinstance(hist, dict) else None))
            elif topic == "gc":
                counts = _list(r.get("collections"))
                self.gc.append(Collections(mid, seconds, _number(r.get("pause_ms")) or 0.0,
                                           _number(r.get("longest_ms")) or 0.0,
                                           int(_number(counts[2] if len(counts) > 2 else None) or 0),
                                           (_number(r.get("frozen")) or 0) > 0))
            else:
                self.proc.append(Usage(mid, seconds, _number(r.get("cpu_s")), _number(r.get("rss_mb"))))
            return
        if not _inside(t, lo, hi):
            return
        if topic == "scene":
            if (age := _number(r.get("age"))) is not None:
                self.ages.append((t, age))
        elif topic == "replan":
            if (think := _number(r.get("think_ms"))) is not None:
                self.thinks.append((t, think))
        elif topic == "plan":
            self.plans.append(Plan(t, _number(r.get("handoff_ms")), _number(r.get("first_key_ms")),
                                   _number(r.get("key_overhead_ms")), bool(r.get("spliced"))))


def named(path: Path) -> tuple[float | None, str]:
    """A telemetry file's start (its name's stamp, local time: telemetry.record_to) and its run's name, a part's number
    left off ('20261117-061500-hunt-kill-part2.jsonl': that time and 'hunt-kill'); a name with no stamp is all name."""
    m = _NAME.fullmatch(path.stem)
    if m is None:
        return None, path.stem
    try:
        return time.mktime(time.strptime(m.group(1), telemetry.STAMP)), m.group(2)
    except (ValueError, OverflowError):
        return None, m.group(2)


def process_of(name: str) -> str:
    """A run's process, its name's first word: 'hunt-kill' is the hunt, 'nav-park' the nav, 'sim-loop_tree' the
    simulator."""
    return name.split("-")[0]


def read(path: Path, lo: float | None = None, hi: float | None = None) -> Run:
    """A telemetry file's records for the sheet, those of the window [lo, hi] (all without one): each line's time and
    topic read off its head where it's written as telemetry.Recorder writes it, and only the topics the sheet reads
    parsed (TOPICS; the scenes of a hunt's alone). A broken line (a half-written last one) is skipped. A simulated or
    soak run's file (by its name, or its session's mode) is marked `skip` and read no further."""
    run = Run(path, process_of(named(path)[1]))
    if run.process in NOT_LIVE:
        run.skip = True
        return run
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            head, r = _HEAD.match(line), None
            if head is not None:
                t, topic = (None if head.group(1) == "null" else _float(head.group(1))), head.group(2)
            else:
                if (r := _parse(line)) is None:
                    continue
                t, topic = _number(r.get("t")), r.get("topic")
            if t is not None:
                run.first = t if run.first is None else min(run.first, t)
                run.last = t if run.last is None else max(run.last, t)
            if topic not in TOPICS or (topic == "scene" and run.process not in HUNTS):
                continue
            if r is None and (r := _parse(line)) is None:
                continue
            run.take(topic, r, t, lo, hi)
            if run.skip:
                break
    return run


def span(path: Path) -> tuple[float | None, float | None]:
    """A file's first record's time and its last's, from its first line with a time and its last (the perception
    service's file is read for its span alone, and a part of it is up to telemetry.MAX_BYTES; a half-written last line's
    time is read off its head): (None, None) with none."""
    first = last = None
    with path.open("rb") as f:
        for line in f:
            if (first := _time_of(line)) is not None:
                break
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - TAIL))
        lines = f.read().splitlines()
        if size > TAIL:
            lines = lines[1:]  # (the first is cut)
        for line in reversed(lines):
            if (last := _time_of(line)) is not None:
                break
    if first is not None and last is None:  # (no whole line in the tail: one longer than TAIL)
        run = read(path)
        last = run.last
    return first, last


class Timeline:
    """What went on when: the hunts' spans (merged) and the perception service's windows (start, end, a frame seen)."""

    def __init__(self, hunts: list[tuple[float, float]], windows: list[tuple[float, float, bool]]):
        merged: list[tuple[float, float]] = []
        for a, b in sorted(hunts):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        self.hunts = merged
        self._starts = [a for a, _ in merged]
        self.windows = sorted(windows, key=lambda w: w[1])
        self._ends = [w[1] for w in self.windows]

    def hunting(self, t: float) -> bool:
        """Whether `t` is within a hunt's span."""
        i = bisect_right(self._starts, t) - 1
        return i >= 0 and t <= self.hunts[i][1]

    def at(self, t: float) -> str:
        """The activity at `t`: closed in a window with no frame, else hunting within a hunt, else idle in a window and
        closed outside any (no perception service)."""
        i = bisect_left(self._ends, t)
        seen = i < len(self.windows) and self.windows[i][0] <= t
        if seen and not self.windows[i][2]:
            return "closed"
        if self.hunting(t):
            return "hunting"
        return "idle" if seen else "closed"

    def hours(self, lo: float, hi: float) -> dict[str, float]:
        """The hours of each activity from `lo` to `hi`: each stretch between the spans' and windows' ends by its
        middle."""
        cuts = {lo, hi}
        for a, b in self.hunts:
            cuts.update(x for x in (a, b) if lo < x < hi)
        for a, b, _ in self.windows:
            cuts.update(x for x in (a, b) if lo < x < hi)
        ordered = sorted(cuts)
        out = dict.fromkeys(ACTIVITIES, 0.0)
        for a, b in zip(ordered, ordered[1:]):
            out[self.at((a + b) / 2)] += (b - a) / HOUR
        return out


@dataclass
class Row:
    """One line of the sheet: a metric of an activity, now, against its base."""
    activity: str
    id: str
    unit: str
    now: float | None = None
    n: int = 0
    source: str = ""  # the records it's made from; `missing: <why>` with none
    higher: bool = False  # better higher (a minimum for its limit), else lower (a maximum)
    base: float | None = None
    limit: dict | None = None  # {"max": v} or {"min": v}
    verdict: str = "-"

    def json(self) -> dict:
        return {"id": self.id, "activity": self.activity, "unit": self.unit, "base": self.base, "now": self.now,
                "n": self.n, "limit": self.limit, "verdict": self.verdict, "source": self.source}


@dataclass
class _Lot:
    """One activity's records, a process's by its name."""
    windows: list = field(default_factory=list)
    gc: dict = field(default_factory=dict)
    proc: dict = field(default_factory=dict)
    ages: list = field(default_factory=list)
    thinks: list = field(default_factory=list)
    plans: list = field(default_factory=list)


def quantile(values, q: float) -> float | None:
    """The q-quantile of `values` by the nearest rank, as the service's 10 s numbers are (localization.service._q);
    None of none."""
    v = sorted(x for x in values if x is not None)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def hist_quantile(counts: dict[int, int], q: float) -> float | None:
    """The q-quantile, by the nearest rank, of values counted by the ms ({ms: how many}); None of none."""
    total = sum(counts.values())
    if total <= 0:
        return None
    k, seen = min(total - 1, int(round(q * (total - 1)))), 0
    for ms in sorted(counts):
        seen += counts[ms]
        if seen > k:
            return float(ms)
    return None


def weighted_median(pairs) -> float | None:
    """The median of (value, weight) pairs by their weights; None of none."""
    pairs = sorted((v, w) for v, w in pairs if v is not None and w > 0)
    half, seen = sum(w for _, w in pairs) / 2, 0.0
    for v, w in pairs:
        seen += w
        if seen >= half:
            return v
    return None


def rows(runs: list[Run], timeline: Timeline, hours: dict[str, float]) -> list[Row]:
    """The sheet's rows, every activity's that has any time or any record, hunting first (module docstring)."""
    lots = {a: _Lot() for a in ACTIVITIES}
    hunting = lots["hunting"]
    for run in runs:
        for w in run.perf:  # (a window by its own frames, then by the hunts)
            lots["closed" if not w.frames else "hunting" if timeline.hunting(w.mid) else "idle"].windows.append(w)
        for g in run.gc:
            lots[timeline.at(g.mid)].gc.setdefault(run.process, []).append(g)
        for u in run.proc:
            lots[timeline.at(u.mid)].proc.setdefault(run.process, []).append(u)
        if run.process in HUNTS:  # (a hunt's looks, replans and plans while hunting alone: not those in a window
            # with no frame, the game minimized, nor those at a window's edge, a span's first or last)
            hunting.ages += [ms for t, ms in run.ages if timeline.at(t) == "hunting"]
            hunting.thinks += [ms for t, ms in run.thinks if timeline.at(t) == "hunting"]
            hunting.plans += [p for p in run.plans if timeline.at(p.t) == "hunting"]
    files = {run.process for run in runs}
    has = {"perf": any(run.perf for run in runs), "gc": {run.process for run in runs if run.gc},
           "proc": {run.process for run in runs if run.proc}}
    out = []
    for a in ACTIVITIES:
        lot = lots[a]
        if hours[a] > 0 or lot.windows or lot.gc or lot.proc:
            out += _activity(a, lot, hours[a] * HOUR, files, has)
    return out


def _activity(a: str, lot: _Lot, seconds: float, files: set[str], has: dict) -> list[Row]:
    """One activity's rows (`rows`)."""
    out: list[Row] = []
    ws = lot.windows
    no_perf = ("no perception service's file (<time>-perceive.jsonl) in the window" if not has["perf"]
               and "perceive" not in files else "no perf record (the perception service's) while " + a)
    if a != "closed":
        out += _pass_rows(a, ws, no_perf)
    timed = [w for w in ws if w.cores is not None]
    if timed or not lot.proc.get("perceive"):
        out.append(_row(a, "perceive.cores", "cores", _by_time((w.cores, w.s) for w in timed), len(timed),
                        "perf.cores, by the windows' s", no_perf))
    else:  # (no window then, but its minutes)
        out.append(_cores_row(a, "perceive", lot.proc["perceive"], files, has))
    paced = [w for w in ws if w.fps is not None]
    out.append(_row(a, "perceive.fps", "1/s", _by_time((w.fps, w.s) for w in paced), len(paced),
                    "perf.fps, by the windows' s", no_perf, higher=True))
    if a != "closed":
        aged = [w for w in ws if w.age is not None]
        out.append(_row(a, "perceive.age_ms.p50", "ms", weighted_median((w.age, w.s) for w in aged), len(aged),
                        "perf.age_ms[0], the windows' medians by their s", no_perf))
    processes = sorted(set(lot.gc) | set(lot.proc) | set(ALWAYS),
                       key=lambda p: (ORDER.index(p) if p in ORDER else len(ORDER), p))
    cpu: dict[str, tuple[float, int]] = {}  # process -> (CPU seconds while `a`, records)
    if timed:
        cpu["perceive"] = (sum(w.cores * w.s for w in timed), len(timed))
    for p in processes:
        used = lot.proc.get(p, [])
        if p != "perceive":
            out.append(_cores_row(a, p, used, files, has))
        if used and (p != "perceive" or not timed) and any(u.cpu_s is not None for u in used):
            cpu[p] = (sum(u.cpu_s for u in used if u.cpu_s is not None), sum(1 for u in used if u.cpu_s is not None))
        held = [u.rss_mb for u in used if u.rss_mb is not None]
        out.append(_row(a, f"{p}.rss_mb", "MB", max(held) if held else None, len(held),
                        "proc.rss_mb, the most", _why(p, a, "proc", files, has)))
    summed = [p for p in processes if p in cpu]
    lacking = [p for p in processes if p not in cpu]
    out.append(_row(a, "total.cores", "cores",
                    sum(c for c, _ in cpu.values()) / seconds if cpu and seconds > 0 else None,
                    sum(n for _, n in cpu.values()),
                    f"perf.cores and proc.cpu_s over the {a} time: {', '.join(summed)}"
                    + (f" (none from {', '.join(lacking)})" if lacking else ""),
                    "no CPU of any process (proc: gcstats, from 2026-11-17)" if seconds > 0 else f"no {a} time"))
    for p in processes:
        out += _gc_rows(a, p, lot.gc.get(p, []), _why(p, a, "gc", files, has))
    if a == "hunting":
        hunted = files & set(HUNTS)
        no_hunt = "no hunt's file (tour, hunt, nav) in the window"
        out += _quantile_rows(a, "hunt.frame_age_ms", lot.ages, "scene.age",
                              "no scene record with its frame's age (from 2026-11-02)" if hunted else no_hunt)
        out += _quantile_rows(a, "hunt.think_ms", lot.thinks, "replan.think_ms",
                              "no replan record (the navigator's)" if hunted else no_hunt)
        no_plan = ("no plan record (client.wait, from 2026-11-17; none from a player started before)" if hunted
                   else no_hunt)
        out += _quantile_rows(a, "hunt.handoff_ms", [p.handoff_ms for p in lot.plans], "plan.handoff_ms", no_plan)
        out += _quantile_rows(a, "hunt.first_key_ms", [p.first_key_ms for p in lot.plans], "plan.first_key_ms",
                              no_plan)
        sent = [p.key_overhead_ms for p in lot.plans if not p.spliced]
        out += _quantile_rows(a, "hunt.key_overhead_ms", sent, "plan.key_overhead_ms, the plans sent (not spliced)",
                              no_plan if not lot.plans else "no plan sent but spliced ones")
    return out


def _pass_rows(a: str, windows: list[Window], why: str) -> list[Row]:
    """perceive.pass_ms.p50 and .p99: exact from the windows' pass_hist where they all have one, else from their own
    10 s numbers, saying so."""
    seen = [w for w in windows if w.p50 is not None]
    if seen and all(w.hist is not None for w in seen):
        counts: dict[int, int] = {}
        for w in seen:
            for i in range(0, len(w.hist), 2):
                counts[w.hist[i]] = counts.get(w.hist[i], 0) + w.hist[i + 1]
        n = sum(counts.values())
        return [_row(a, "perceive.pass_ms.p50", "ms", hist_quantile(counts, 0.5), n, "perf.pass_hist", why),
                _row(a, "perceive.pass_ms.p99", "ms", hist_quantile(counts, 0.99), n, "perf.pass_hist", why)]
    lacking = sum(1 for w in seen if w.hist is None)
    note = f"{lacking} of the {len(seen)} windows have no pass_hist (before 2026-11-17)"
    p99s = [w.p99 for w in seen if w.p99 is not None]
    return [_row(a, "perceive.pass_ms.p50", "ms", quantile([w.p50 for w in seen], 0.5), len(seen),
                 f"perf.pass_ms[0], the median of the windows' medians: {note}", why),
            _row(a, "perceive.pass_ms.p99", "ms", quantile(p99s, 0.99), len(p99s),
                 f"perf.pass_ms[2], the 99th percentile of the windows' p99s: {note}", why)]


def _cores_row(a: str, p: str, used: list[Usage], files: set[str], has: dict) -> Row:
    """<process>.cores from its `proc` records: its CPU over their minutes."""
    timed = [u for u in used if u.cpu_s is not None]
    seconds = sum(u.seconds for u in timed)
    return _row(a, f"{p}.cores", "cores", sum(u.cpu_s for u in timed) / seconds if seconds > 0 else None, len(timed),
                "proc.cpu_s over proc.seconds", _why(p, a, "proc", files, has))


def _gc_rows(a: str, p: str, collections: list[Collections], why: str) -> list[Row]:
    """<process>.gc.*: its pauses an hour, its longest, its full collections an hour, the share of minutes frozen."""
    hours = sum(c.seconds for c in collections) / HOUR
    n = len(collections)
    return [_row(a, f"{p}.gc.pause_ms_per_h", "ms/h", sum(c.pause_ms for c in collections) / hours if hours else None,
                 n, "gc.pause_ms over gc.seconds", why),
            _row(a, f"{p}.gc.longest_ms", "ms", max((c.longest_ms for c in collections), default=None), n,
                 "gc.longest_ms, the most", why),
            _row(a, f"{p}.gc.full_per_h", "1/h", sum(c.full for c in collections) / hours if hours else None, n,
                 "gc.collections[2] over gc.seconds", why),
            _row(a, f"{p}.gc.frozen", "share", sum(c.frozen for c in collections) / n if n else None, n,
                 "gc.frozen > 0, the share of its minutes", why, higher=True)]


def _quantile_rows(a: str, stem: str, values: list, source: str, why: str) -> list[Row]:
    """<stem>.p50 and .p99 of `values` (ms; None left out)."""
    kept = [v for v in values if v is not None]
    return [_row(a, f"{stem}.p50", "ms", quantile(kept, 0.5), len(kept), source, why),
            _row(a, f"{stem}.p99", "ms", quantile(kept, 0.99), len(kept), source, why)]


def _row(a: str, key: str, unit: str, value: float | None, n: int, source: str, why: str, higher: bool = False) -> Row:
    """Row `key` of `value` made of `n` from `source`, or, with no value, one that's missing for `why`."""
    if value is None:
        return Row(a, key, unit, None, 0, f"missing: {why}", higher)
    return Row(a, key, unit, round(float(value), 3), n, source, higher)


def _why(p: str, a: str, topic: str, files: set[str], has: dict) -> str:
    """Why process `p` has no `topic` record while `a`: no file, none of that topic in its files, or none then."""
    if p not in files:
        return {"perceive": "no perception service's file (<time>-perceive.jsonl) in the window",
                "player": "no key player's file (<time>-player.jsonl, from 2026-11-17) in the window"}.get(
                    p, f"no {p} file in the window")
    if p not in has[topic]:
        return {"proc": f"no proc record of {p} (gcstats, from 2026-11-17)",
                "gc": f"no gc record of {p} (gcstats, once a minute)"}[topic]
    return f"no {topic} record of {p} while {a}"


def _by_time(pairs) -> float | None:
    """The mean of (value, seconds) pairs, by their seconds."""
    pairs = [(v, s) for v, s in pairs if v is not None and s > 0]
    seconds = sum(s for _, s in pairs)
    return sum(v * s for v, s in pairs) / seconds if seconds > 0 else None


class NoTelemetry(Exception):
    """Nothing to make a sheet of (it says why)."""


@dataclass
class Sheet:
    """The window's rows, against a base once `compare`d."""
    lo: float
    hi: float
    hours: dict[str, float]
    rows: list[Row]
    runs: list[Run]
    folders: list[Path]
    base: dict | None = None
    base_path: Path | None = None

    def compare(self, base: dict | None, path: Path | None = None) -> None:
        """Each row against `base` (load_base's): its base value, limit and verdict; a row of the base's that isn't
        here, in an activity with time now (a process that didn't run), as one that's missing."""
        self.base, self.base_path = base, path
        if base is None:
            return
        known = {(r.activity, r.id) for r in self.rows}
        for a in ACTIVITIES:
            if self.hours[a] <= 0:
                continue
            for key, b in (base.get("rows", {}).get(a) or {}).items():
                if (a, key) not in known:
                    self.rows.append(Row(a, key, str(b.get("unit", "")),
                                         source="missing: not in this window's telemetry"))
        self.rows.sort(key=lambda r: ACTIVITIES.index(r.activity))  # (stable: the base's own after the activity's)
        for r in self.rows:
            b = (base.get("rows", {}).get(r.activity) or {}).get(r.id) or {}
            r.base = _number(b.get("value"))
            r.limit = (base.get("limits", {}).get(r.activity) or {}).get(r.id) or None
            r.verdict = verdict(r.now, r.limit)

    def text(self, activities=ACTIVITIES) -> str:
        """The sheet: a header (the window, the hours of each activity, the files, the base), then each activity's rows
        (module docstring)."""
        hours = ", ".join(f"{a} {self.hours[a]:.2f} h" for a in ACTIVITIES)
        lines = [f"budget from {_when(self.lo)} to {_when(self.hi)} ({(self.hi - self.lo) / HOUR:.2f} h): {hours}"]
        by: dict[str, int] = {}
        for run in self.runs:
            by[run.process] = by.get(run.process, 0) + 1
        where = ", ".join(str(f) for f in self.folders) if self.folders else "as named"
        lines.append(f"{len(self.runs)} files ({', '.join(f'{p} {n}' for p, n in by.items())}): {where}")
        lines.append(self._base_line())
        for a in activities:
            mine = [r for r in self.rows if r.activity == a]
            if not mine:
                lines += ["", f"{a}: none in the window"]
                continue
            width = max(len("metric"), *(len(r.id) for r in mine))
            lines += ["", f"{a}, {self.hours[a]:.2f} h",
                      f"  {'metric':<{width}} {'base':>9} {'now':>9} {'change':>9} {'limit':>10}  {'verdict':<7} "
                      f"{'unit':<5} {'n':>7}  source"]
            for r in mine:
                if r.now is None:
                    lines.append(f"  {r.id:<{width}} {_fmt(r.base):>9}  {r.source}")
                    continue
                change = None if r.base is None else r.now - r.base
                lines.append(f"  {r.id:<{width}} {_fmt(r.base):>9} {_fmt(r.now):>9} {_fmt(change, True):>9} "
                             f"{_limit(r.limit):>10}  {r.verdict:<7} {r.unit:<5} {r.n:>7}  {r.source}")
        return "\n".join(lines)

    def _base_line(self) -> str:
        if self.base is None:
            return (f"base: none ({self.base_path or BASE} isn't written yet: --write-base writes it from a supervised "
                    "hour's telemetry)")
        made = self.base.get("made_from") or {}
        return (f"base: {self.base_path}, commit {self.base.get('commit') or 'unknown'}, made from "
                f"{made.get('from', '?')} to {made.get('to', '?')} (hunting {made.get('hunting_h', '?')} h)")

    def json(self, activities=ACTIVITIES) -> dict:
        """The window and its rows (`--json`)."""
        return {"from": _when(self.lo), "to": _when(self.hi), "hours": {a: round(h, 3) for a, h in self.hours.items()},
                "files": [str(run.path) for run in self.runs],
                "base": None if self.base is None else {"path": str(self.base_path), "commit": self.base.get("commit")},
                "rows": [r.json() for r in self.rows if r.activity in activities]}


def gather(paths=(), since: float | None = None, last_s: float | None = None, now: float | None = None) -> Sheet:
    """The sheet of the window (module docstring): FILES' `paths` (files and folders; none: telemetry.FOLDER), from
    `since` or the last `last_s` s up to `now`, else from the earliest to the latest of the spans of the files named
    (each read whole) and of the newest perception service's file in the folders; the files listed in folders read
    where their start (named) and their last write overlap it. Raises NoTelemetry with nothing to read."""
    now = time.time() if now is None else now
    paths = [Path(p) for p in paths]
    if gone := [p for p in paths if not p.exists()]:
        raise NoTelemetry(f"no such file or folder: {_names(gone)}")
    files = [p for p in paths if not p.is_dir()]
    folders = [p for p in paths if p.is_dir()] or ([] if files else [telemetry.FOLDER])
    listed = [(path, named(path)[0], st.st_mtime) for folder in folders for path, st in telemetry.files_in(folder)]
    whole: dict[Path, Run] = {}  # the files named, read whole where no --since or --last cuts them
    lo = hi = None
    if since is not None:
        lo, hi = since, now
    elif last_s is not None:
        lo, hi = now - last_s, now
    else:  # (the files named, whole, and the newest perception service's file that holds a record, first to last)
        whole = {path: read(path) for path in files}
        # (each file by its first line's time and its last's, as the service's: a record with a time of its own, as a
        # lie_target's, its frame's clock and not the epoch, moves none)
        spans = [span(path) for path, run in whole.items() if not run.skip and run.first is not None]
        perceiving = sorted(((mtime, path.name, path) for path, _, mtime in listed
                             if process_of(named(path)[1]) == "perceive"), reverse=True)
        for _, _, path in perceiving:  # (one just made, or left by a run that stopped at once, holds none)
            if (found := span(path))[0] is not None:
                spans.append(found)
                break
        if folders and not spans:
            raise NoTelemetry(f"no perception service's file (<time>-perceive.jsonl) with a record in "
                              f"{_names(folders)}: name its FILES, or a window with --since or --last")
        if spans:
            lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
    chosen = dict.fromkeys(files)
    for path, started, mtime in sorted(listed, key=lambda x: x[0].name):
        if (lo is None or mtime >= lo) and (hi is None or started is None or started <= hi):
            chosen.setdefault(path)
    runs = [run for run in (whole[path] if path in whole else read(path, lo, hi) for path in chosen) if not run.skip]
    held = [(run.first, run.last) for run in runs if run.first is not None]
    if not held:
        raise NoTelemetry(f"no telemetry in {_names(files + folders)} for the window")
    lo = min(a for a, _ in held) if lo is None else max(lo, min(a for a, _ in held))
    hi = max(b for _, b in held) if hi is None else min(hi, max(b for _, b in held))
    if hi <= lo:
        raise NoTelemetry(f"no telemetry in {_names(files + folders)} for the window")
    timeline = Timeline([(run.first, run.last) for run in runs if run.process in HUNTS and run.first is not None],
                        [(w.mid - w.s / 2, w.mid + w.s / 2, w.frames) for run in runs for w in run.perf])
    hours = timeline.hours(lo, hi)
    return Sheet(lo, hi, hours, rows(runs, timeline, hours), runs, folders)


def limit_of(row: Row) -> dict:
    """A row's limit in a base written from it: its value + 10% (SLACK), or + 2 ms where that's more (SLACK_MS, a row in
    ms); less 10% for a row better higher."""
    v = row.now
    if row.higher:
        return {"min": round(v - abs(v) * SLACK, 3)}
    up = v + abs(v) * SLACK
    if row.unit == "ms":
        up = max(up, v + SLACK_MS)
    return {"max": round(up, 3)}


def verdict(now: float | None, limit: dict | None) -> str:
    """`ok` within the limit, `over` past it, `-` with no limit or no number."""
    if now is None or not limit:
        return "-"
    if "max" in limit:
        return "ok" if now <= limit["max"] else "over"
    if "min" in limit:
        return "ok" if now >= limit["min"] else "over"
    return "-"


def base_of(sheet: Sheet, sha: str | None) -> dict:
    """The base made from `sheet`'s rows that have a number (every activity's), at commit `sha`: the module docstring's
    form."""
    rows_: dict[str, dict] = {}
    limits: dict[str, dict] = {}
    for r in sheet.rows:
        if r.now is None:
            continue
        rows_.setdefault(r.activity, {})[r.id] = {"value": r.now, "n": r.n, "unit": r.unit, "source": r.source}
        limits.setdefault(r.activity, {})[r.id] = limit_of(r)
    return {"format": FORMAT, "commit": sha,
            "made_from": {"from": _when(sheet.lo), "to": _when(sheet.hi),
                          **{f"{a}_h": round(sheet.hours[a], 3) for a in ACTIVITIES}},
            "rows": rows_, "limits": limits, "targets": TARGETS}


def load_base(path: Path) -> dict:
    """A base written by `--write-base`; ValueError if it's not one of FORMAT."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"not a budget base of format {FORMAT}")
    return data


def commit() -> str | None:
    """The checkout's commit (git rev-parse HEAD), None where git can't say."""
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                              text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def since_of(text: str) -> float:
    """A time to begin at: a telemetry stamp (20261117-063000, local time) or its start (20261117-0630, 20261117-06,
    20261117), any separators left out (2026-11-17 06:30)."""
    digits = re.sub(r"\D", "", text)
    if len(digits) not in (8, 10, 12, 14):
        raise argparse.ArgumentTypeError(f"{text!r} isn't a time: give 20261117-063000, or its start (20261117-0630)")
    try:
        return time.mktime(time.strptime(f"{digits[:8]}-{digits[8:].ljust(6, '0')}", telemetry.STAMP))
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f"{text!r} isn't a time") from None


def span_of(text: str) -> float:
    """A span in seconds: 2h, 90m, 1.5h, 1d, 30s; a bare number is hours."""
    m = _SPAN.fullmatch(text.strip().lower())
    if m is None or float(m.group(1)) <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a span: give 2h, 90m, 1d or 30s")
    return float(m.group(1)) * _SPAN_S[m.group(2)]


def main(argv: list[str] | None = None, now: float | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gamelab.analysis.budget", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", type=Path, help="telemetry files or folders (default: the lab's telemetry)")
    window = ap.add_mutually_exclusive_group()
    window.add_argument("--since", type=since_of, metavar="STAMP", help="from this time to now (20261117-0630)")
    window.add_argument("--last", type=span_of, metavar="SPAN", help="the last SPAN up to now (2h, 90m, 1d)")
    ap.add_argument("--base", type=Path, help=f"the base to measure against (default: {BASE.name} beside this file)")
    ap.add_argument("--json", metavar="OUT", help="the window and its rows as JSON into OUT ('-': the console)")
    ap.add_argument("--write-base", action="store_true",
                    help="then write the window's rows as the base, into --base's path or the default one")
    ap.add_argument("--activity", choices=(*ACTIVITIES, "all"), default="all", help="one activity's rows alone")
    a = ap.parse_args(argv)
    say = print if a.json != "-" else (lambda *x: print(*x, file=sys.stderr))
    try:
        sheet = gather(a.files, a.since, a.last, now)
    except NoTelemetry as e:
        say(e)
        return 1
    path = a.base or BASE
    base = None
    if path.exists():
        try:
            base = load_base(path)
        except (OSError, ValueError) as e:
            say(f"can't read the base {path}: {e}")
            return 1
    elif a.base is not None and not a.write_base:
        say(f"no base at {path}")
        return 1
    sheet.compare(base, path)
    shown = ACTIVITIES if a.activity == "all" else (a.activity,)
    if a.json == "-":
        print(json.dumps(sheet.json(shown), indent=1))
    else:
        print(sheet.text(shown))
        if a.json:
            Path(a.json).write_text(json.dumps(sheet.json(shown), indent=1) + "\n", encoding="utf-8")
    if a.write_base:
        made = base_of(sheet, commit())
        path.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
        say(f"base written: {path} ({sum(len(r) for r in made['rows'].values())} rows, commit "
            f"{made['commit'] or 'unknown'})")
    return 0


def _inside(t: float, lo: float | None, hi: float | None) -> bool:
    return (lo is None or t >= lo) and (hi is None or t <= hi)


def _number(v) -> float | None:
    """A JSON number as a float; None for anything else (null, text, true/false)."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _list(v) -> list:
    return v if isinstance(v, list) else []


def _hist(h: dict) -> tuple:
    """A perf record's pass_hist ({"12": 87}) as (ms, passes, ...), its whole numbers alone."""
    out = []
    for ms, n in h.items():
        try:
            ms_, n_ = int(ms), int(n)
        except (TypeError, ValueError):
            continue
        out += (ms_, n_)
    return tuple(out)


def _parse(line) -> dict | None:
    """A line's record; None for a broken one (a half-written last line) or what's not a record."""
    try:
        r = json.loads(line)
    except ValueError:
        return None
    return r if isinstance(r, dict) else None


def _time_of(line: bytes) -> float | None:
    """A line's record's time, None if it has none."""
    text = line.decode("utf-8", "replace")
    head = _HEAD.match(text)
    if head is not None:
        return None if head.group(1) == "null" else _float(head.group(1))
    r = _parse(text)
    return None if r is None else _number(r.get("t"))


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def _names(paths) -> str:
    return ", ".join(str(p) for p in paths)


def _fmt(v: float | None, sign: bool = False) -> str:
    """A number for the sheet: 3 decimals under 1, 2 under 10, 1 under 100, none from there."""
    if v is None:
        return "-"
    digits = 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2 if abs(v) >= 1 else 3
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def _limit(limit: dict | None) -> str:
    if not limit:
        return "-"
    return f"<= {_fmt(limit['max'])}" if "max" in limit else f">= {_fmt(limit['min'])}" if "min" in limit else "-"


if __name__ == "__main__":
    sys.exit(main())
