"""The soak tool's own workings, briefly: the runs themselves take minutes (`python -m gamelab.sim.soak`)
and aren't part of pytest."""

import tracemalloc

import pytest

from gamelab import paths
from gamelab.sim import soak


def test_the_growth_an_hour_is_the_samples_line():
    assert soak.slope([(0, 10.0), (10, 30.0), (20, 50.0)]) == pytest.approx(2.0)
    assert soak.slope([(5, 1.0)]) == 0.0


def test_allocations_are_put_down_to_the_stack_the_simulator_or_the_rest():
    assert soak.part_of(str(paths.ROOT / "behavior" / "ledger.py")) == "stack"
    assert soak.part_of(str(paths.ROOT / "sim" / "fakes.py")) == "simulator"
    assert soak.part_of("<frozen importlib._bootstrap>") == "other"


def test_a_short_run_reports_what_grew(monkeypatch):
    monkeypatch.setattr(soak, "SAMPLE_S", 0.0)
    kept = []
    tracemalloc.start()
    try:
        meter = soak.Meter(0.3)
        while not meter.due():
            kept.append(bytearray(1000))  # what "leaks": 1 KB a step, from this file
            meter.sample()
        lines = soak.report(meter, "test", {"steps": len(kept)})
    finally:
        tracemalloc.stop()
    assert meter.warm is not None and meter.end is not None and len(meter.samples) >= 3
    assert any("test_soak.py" in line for line in lines[:-1]) and lines[-1] == f"held at the end: steps {len(kept)}"


def test_a_process_s_cpu_time_counts_its_threads_work():
    import sys
    import threading
    import time
    if sys.platform != "win32":
        assert soak.cpu_seconds() is None
        return
    before = soak.cpu_seconds()

    def spin():
        end = time.perf_counter() + 0.2
        while time.perf_counter() < end:
            pass
    th = threading.Thread(target=spin)
    th.start()
    th.join()
    assert soak.cpu_seconds() - before >= 0.1


def test_its_cpu_time_leaves_the_process_s_kernel32_as_it_was():
    """cpu_seconds sets GetProcessTimes' argtypes on a kernel32 of its own. On ctypes.windll's they refused
    client.started's buffers for the rest of the process: a hunt's claim of lab/hunt.json (the guard's, gone in S1)
    raised in whatever ran after it (tests/test_guard.py's claims, when a pytest worker ran this file first); the
    agent's crash marker reads it now (agent.marker.alive)."""
    import os
    import sys

    from gamelab.control import client
    soak.cpu_seconds()
    assert sys.platform != "win32" or isinstance(client.started(os.getpid()), int)
