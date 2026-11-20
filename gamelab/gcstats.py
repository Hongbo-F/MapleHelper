"""Python's garbage collections, timed: how many of each generation, their pauses in all and the longest, since the
last time each reader asked (gc.callbacks; `install` once a process). The perception service says them on its console
line every 10 s and records them once a minute (telemetry topic `gc`), as the commands that record telemetry and the key
player do (`report_every`), so a lag can be told from a collection live. Beside each, from 2026-11-17, a `proc` record
of the same minute (`Usage`): the process's CPU (time.process_time, all its threads), its working set and private bytes
(GetProcessMemoryInfo), its Python threads and its handles (GetProcessHandleCount), so a budget of the live processes'
cores and memory has every process's, not the perception service's alone (its `perf.cores`).

Measured before (D:/MapleHelper-scratch/pconst/plan, the user asking on 2026-10-26 whether the hunts' lags were GC's):
the service's frame loop replayed on the crowd's saved frames made 207 collections in 1,622 s, 0.0037% of the time, the
longest 4.2 ms; a hunt in the simulator 0.016-0.018% of its time, no full collection in 40 minutes. So collections
don't lag a hunt now; these say so live, and would show one that grows (a run's objects piling up). `freeze` moves
everything there is into the permanent generation (gc.freeze): the service does it as each run is made, and the
commands at warm-up (`tour`, `nav`: gamelab.__main__._freeze; `pet --every` too until the agent's idle body took its
place in S1; until 2026-11-17 their `gc` records all said `frozen: 0`, with pauses of up to 164 ms), so a full
collection no longer goes through the map's templates, the models and the modules.

Imports: the standard library (the Windows calls through ctypes).
"""

import ctypes
import gc
import sys
import threading
import time
from collections.abc import Callable

REPORT_S = 60.0  # s between `gc` records, each with its `proc` record (report_every)
MB = 1024 * 1024


class _Window:
    """Collections since a reader last asked."""
    __slots__ = ("counts", "pause", "longest", "since")

    def __init__(self):
        self.counts, self.pause, self.longest, self.since = [0, 0, 0], 0.0, 0.0, time.monotonic()


class GcStats:
    """The collections' counts and pauses (perf_counter), for each reader by name (`take`)."""

    def __init__(self):
        self.total = [0, 0, 0]
        self.pause = 0.0
        self.longest = 0.0
        self._began: float | None = None
        self._windows: dict[str, _Window] = {}
        self._lock = threading.Lock()

    def callback(self, phase: str, info: dict) -> None:
        """gc.callbacks': a collection began or ended (they run one at a time, holding Python's lock). It takes no lock
        of its own: a collection can start in any thread at any allocation, `take`'s too, and one that waited there
        for a lock its own thread held would hang the process (the review of 2026-10-26 hung `take` so with the
        collector's threshold at 1 and 50). The readers' windows are copied in one step (list() of a dict's values,
        which no other thread interrupts) and each changed in place."""
        if phase == "start":
            self._began = time.perf_counter()
            return
        if self._began is None:
            return
        took, self._began = time.perf_counter() - self._began, None
        gen = min(2, max(0, int(info.get("generation", 0))))
        self.total[gen] += 1
        self.pause += took
        self.longest = max(self.longest, took)
        for w in list(self._windows.values()):
            w.counts[gen] += 1
            w.pause += took
            w.longest = max(w.longest, took)

    def take(self, reader: str) -> dict:
        """What came since `reader` last asked (since it first did, the first time): `collections` by generation,
        `pause_ms` in all, `longest_ms`, `seconds` the window; `frozen`, the objects in the permanent generation. The
        new window is made before the lock is taken (a collection may start as it's made: `callback`)."""
        now = time.monotonic()
        fresh = _Window()
        with self._lock:  # (between readers only)
            w = self._windows.get(reader)
            self._windows[reader] = fresh
        if w is None:
            w = fresh
        return {"collections": list(w.counts), "pause_ms": round(1000 * w.pause, 2),
                "longest_ms": round(1000 * w.longest, 2), "seconds": round(now - w.since, 1),
                "frozen": gc.get_freeze_count()}

    def line(self, reader: str) -> str:
        """`take` in words, for a console line: "GC 4 (gen 0, 1, 2: 3, 1, 0), 0.6 ms, the longest 0.3"."""
        s = self.take(reader)
        n = s["collections"]
        if not sum(n):
            return "GC none"
        return (f"GC {sum(n)} (gen 0, 1, 2: {n[0]}, {n[1]}, {n[2]}), {s['pause_ms']:.1f} ms, the longest "
                f"{s['longest_ms']:.1f}")


STATS = GcStats()
_INSTALLED: list[bool] = []
_REPORTING: list[threading.Thread] = []


def install() -> GcStats:
    """STATS timing every collection of this process from now on (once)."""
    if not _INSTALLED:
        gc.callbacks.append(STATS.callback)
        _INSTALLED.append(True)
    return STATS


def freeze() -> tuple[int, float]:
    """The young garbage collected, then every object there is moved into the permanent generation, which collections
    leave alone (gc.freeze; those frozen before let go first, so a run made before is collected): (objects frozen, s
    taken)."""
    began = time.perf_counter()
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    return gc.get_freeze_count(), time.perf_counter() - began


class _Memory(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS (psapi.h); PagefileUsage is the process's private bytes (Windows' commit charge for it,
    as sim.soak.private_bytes reads it)."""
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                             "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


_KERNEL32: list = []


def _kernel32():
    """kernel32 as a ctypes.WinDLL of this module's own, its functions' types set here (never on ctypes.windll's
    shared one, whose functions other modules type their own way)."""
    if not _KERNEL32:
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.argtypes = ()
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Memory), wintypes.DWORD)
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        k32.GetProcessHandleCount.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.GetProcessHandleCount.restype = wintypes.BOOL
        _KERNEL32.append(k32)
    return _KERNEL32[0]


def memory() -> tuple[float | None, float | None, int | None]:
    """This process's working set and private bytes, in MB (GetProcessMemoryInfo), and its handles
    (GetProcessHandleCount); None for any that can't be read, and for all of them off Windows."""
    if sys.platform != "win32":
        return None, None, None
    try:
        k32 = _kernel32()
        me = k32.GetCurrentProcess()
        counters, handles = _Memory(cb=ctypes.sizeof(_Memory)), ctypes.c_ulong()
        held = k32.K32GetProcessMemoryInfo(me, ctypes.byref(counters), counters.cb)
        counted = k32.GetProcessHandleCount(me, ctypes.byref(handles))
    except (OSError, AttributeError):  # (no such call in this kernel32)
        return None, None, None
    return (round(counters.WorkingSetSize / MB, 1) if held else None,
            round(counters.PagefileUsage / MB, 1) if held else None, handles.value if counted else None)


class Usage:
    """This process's CPU since the last `take` (time.process_time: all its threads, kernel and user), and its memory,
    Python threads and handles as it's taken: a `proc` record's fields (report_every's, beside each `gc` record)."""

    def __init__(self):
        self.at, self.cpu = time.monotonic(), time.process_time()

    def take(self) -> dict:
        """`cores` (the window's CPU over its length: 1.0 a core's whole time), `cpu_s`, `seconds` the window; `rss_mb`
        its working set, `private_mb` its private bytes, `threads` Python's alive (threading.active_count), `handles`
        (None where `memory` can't read them); a new window begun."""
        now, cpu = time.monotonic(), time.process_time()
        seconds, cpu_s = now - self.at, cpu - self.cpu
        self.at, self.cpu = now, cpu
        rss, private, handles = memory()
        return {"cores": round(cpu_s / max(seconds, 1e-9), 3), "cpu_s": round(cpu_s, 3), "seconds": round(seconds, 1),
                "rss_mb": rss, "private_mb": private, "threads": threading.active_count(), "handles": handles}


def report(emit: Callable[..., None], reader: str, usage: Usage, when: Callable[[], bool] = lambda: True) -> None:
    """One of report_every's: the `gc` record of the collections since `reader` last asked (`take`) and the `proc`
    record of `usage` since its last (`Usage.take`) through `emit` if `when()` says so, both windows begun again either
    way. Telemetry never stops a run: what fails here is dropped."""
    try:
        stats, used = STATS.take(reader), usage.take()
        if when():
            emit("gc", **stats)
            emit("proc", **used)
    except Exception:  # (telemetry never stops a run)
        pass


def report_every(emit: Callable[..., None], seconds: float = REPORT_S, reader: str = "telemetry",
                 when: Callable[[], bool] = lambda: True) -> None:
    """A `gc` record (`take`'s) and a `proc` record (`Usage.take`'s: the process's CPU, memory, threads and handles over
    the same window) every `seconds` through `emit` (telemetry.emit) while `when()` says so (telemetry.to_file: never
    into a test's records), on a daemon thread of its own (once a process): `report`."""
    install()
    if _REPORTING:
        return

    def run():
        STATS.take(reader)
        usage = Usage()  # (its window begins with the collections')
        while True:
            time.sleep(seconds)
            report(emit, reader, usage, when)
    thread = threading.Thread(target=run, name="gc-report", daemon=True)
    _REPORTING.append(thread)
    thread.start()
