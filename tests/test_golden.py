"""golden's runs on a pool of processes (`--jobs`) and under other hash seeds (`--hashseed`, `sweep`): the same traces
to the byte, the same output as in one process."""

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from gamelab.sim import golden, scenarios


def test_golden_takes_jobs_and_a_folder():
    assert golden._options(["check", "a", "--jobs", "3", "b", "--folder=x"]) == (["check", "a", "b"], 3,
                                                                                 Path("x").resolve(), 0)
    assert golden._options(["record"]) == (["record"], 1, None, 0)
    for bad in (["check", "--jobs", "0"], ["check", "--jobs"], ["check", "--jobs=two"]):
        with pytest.raises(ValueError):
            golden._options(bad)


def test_golden_takes_a_hash_seed_and_sweep_a_list_of_them():
    assert golden._options(["check", "a", "--hashseed", "7", "--jobs=2"]) == (["check", "a"], 2, None, 7)
    assert golden._options(["record", "--hashseed=4294967295"])[3] == 4294967295  # PYTHONHASHSEED's largest
    for bad in (["check", "--hashseed"], ["check", "--hashseed", "-1"], ["check", "--hashseed=random"],
                ["check", "--hashseed", "4294967296"]):
        with pytest.raises(ValueError):
            golden._options(bad)
    assert golden._hashseeds(["sweep", "a", "--hashseeds", "0,3", "b"]) == (["sweep", "a", "b"], [0, 3])
    assert golden._hashseeds(["sweep"]) == (["sweep"], [0, 1, 2, 3, 4, 5])
    for bad in (["sweep", "--hashseeds"], ["sweep", "--hashseeds="], ["sweep", "--hashseeds", "0,,1"],
                ["sweep", "--hashseeds", "0,x"]):
        with pytest.raises(ValueError):
            golden._hashseeds(bad)


def test_golden_restarts_itself_under_the_hash_seed_it_is_given(tmp_path, monkeypatch):
    """`--hashseed N`: the command restarts itself under PYTHONHASHSEED=N (her stats fixed, as always), its arguments
    passed on as given; without it, under 0."""
    restarts = []
    monkeypatch.setattr(golden.subprocess, "call", lambda args, env, cwd: restarts.append((args, env)) or 0)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    argv = ["check", "nav_tree_down", "--hashseed", "3", "--jobs", "2"]
    assert golden.main(argv) == 0
    (args, env), = restarts
    assert args[-len(argv):] == argv and env["PYTHONHASHSEED"] == "3" and env["GAMELAB_FIXED_STATS"] == "1"
    monkeypatch.setenv("PYTHONHASHSEED", "3")
    assert golden.main(["record", "nav_tree_down", "--folder", str(tmp_path)]) == 0
    assert restarts[-1][1]["PYTHONHASHSEED"] == "0"


def test_golden_main_runs_quiet(monkeypatch, capsys):
    """The run that runs the scenarios is quiet (feed.quiet: below normal, or idle if started there, and OpenCV on one
    thread) before a map loads, and so is each of a pool's workers before its own (_ready: OpenCV's thread count isn't
    inherited); a command that restarts itself under the hash seed only waits, and isn't."""
    from gamelab.localization import feed
    done = []
    monkeypatch.setattr(feed, "quiet", lambda: done.append("quiet"))
    monkeypatch.setattr(scenarios, "real_map", lambda map_id=scenarios.MAP_ID: done.append(map_id))
    monkeypatch.setattr(golden.subprocess, "call", lambda *a, **k: done.append("restarted") or 0)
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    assert golden.main(["list"]) == 0 and done == ["restarted"]
    done.clear()
    monkeypatch.setenv("PYTHONHASHSEED", "0")  # the restarted run's
    assert golden.main(["list"]) == 0
    assert done[0] == "quiet" and sorted(done[1:]) == sorted({sc.map_id for sc in scenarios.SCENARIOS.values()})
    listed = capsys.readouterr().out
    assert all(name in listed for name in scenarios.SCENARIOS)
    done.clear()
    golden._ready((scenarios.TREE,))
    assert done == ["quiet", scenarios.TREE]


def test_golden_records_under_another_hash_seed_only_into_a_folder(monkeypatch, capsys):
    """The traces in gamelab/lab/golden are seed 0's, the ones `check` compares with: `record --hashseed 1` without a
    --folder is refused before anything restarts or runs. So is `sweep --hashseed 1`: its seeds are --hashseeds'."""
    monkeypatch.setattr(golden.subprocess, "call", lambda *a, **k: pytest.fail("restarted"))
    assert golden.main(["record", "--hashseed", "1"]) == 2
    assert "writes only to a --folder" in capsys.readouterr().out
    assert golden.main(["sweep", "--hashseed", "1"]) == 2
    assert "--hashseeds" in capsys.readouterr().out


def test_golden_sweep_tells_a_stale_trace_from_hash_order(tmp_path, monkeypatch, capsys):
    """Seed 0 is the control: a scenario that differs there has a stale trace, whatever the other seeds say; one that
    matches there and differs under another seed is the finding. Each seed's `check` runs here, in this process, on
    runs made up for the seed sweep would start it under."""
    trace = {"plans": [[0.5, "walk", [], 120]], "log": ["walked"]}
    other = {**trace, "log": ["walked otherwise"]}
    for name in ("steady", "outdated", "unordered"):
        (tmp_path / f"{name}.json").write_text(json.dumps(trace), encoding="utf-8")

    class Check:  # `golden check NAMES --hashseed N ...` in a process started under PYTHONHASHSEED=N
        def __init__(self, command, env, **kw):
            seed = env["PYTHONHASHSEED"]
            assert command[command.index("--hashseed") + 1] == seed
            runs = {"steady": trace, "outdated": other, "unordered": other if seed != "0" else trace}
            monkeypatch.setattr(golden, "ran", lambda names, jobs, folder: (
                (n, golden.Ran(json.dumps(runs[n]), [], 1, 1, 1.0, 0.0)) for n in names))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.returncode = golden.check(command[command.index("check") + 1:command.index("--hashseed")],
                                               folder=tmp_path)
            self.stdout = io.StringIO(out.getvalue())

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(golden.subprocess, "Popen", Check)
    assert golden.sweep(["steady", "outdated", "unordered"], [1], folder=tmp_path) == 1  # (0 runs first, unnamed)
    lines = capsys.readouterr().out.splitlines()
    assert "seed 0: ok      steady" in lines and "seed 0: DIFFERS outdated:" in lines
    assert "seed 1: DIFFERS unordered:" in lines
    assert lines[-3:] == ["outdated: stale: differs at seed 0",
                          "unordered: hash order: matches at seed 0, differs at seed 1",
                          "1 of 3 scenario(s) match their recorded traces under every hash seed (0, 1)"]


SMALL = ("nav_tree_up_by_29", "nav_tree_rope_miss", "nav_tree_top_cluster")  # three of the shortest recorded scenarios


def _golden(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "gamelab.sim.golden", *args], capture_output=True, text=True,
                          cwd=str(Path(golden.__file__).resolve().parents[2]), encoding="utf-8")


def _needs_tree_dungeon() -> None:
    if not scenarios.available(scenarios.TREE) or any(n not in scenarios.SCENARIOS for n in SMALL):
        pytest.skip("needs Tree Dungeon's game data and its scenarios")


def test_golden_on_a_pool_records_and_checks_as_one_process_does(tmp_path):
    _needs_tree_dungeon()
    one, two = tmp_path / "one", tmp_path / "two"
    a = _golden("record", *SMALL, "--folder", str(one))
    b = _golden("record", *SMALL, "--folder", str(two), "--jobs", "2")
    assert a.returncode == b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    for name in SMALL:
        assert (one / f"{name}.json").read_bytes() == (two / f"{name}.json").read_bytes()
    assert [line.split(":")[0] for line in b.stdout.splitlines()] == [f"recorded {n}" for n in SMALL]  # in order
    trace = json.loads((two / f"{SMALL[1]}.json").read_text(encoding="utf-8"))
    trace["log"].append("a line it never logged")
    (two / f"{SMALL[1]}.json").write_text(json.dumps(trace), encoding="utf-8")
    c1 = _golden("check", *SMALL, "--folder", str(two))
    c2 = _golden("check", *SMALL, "--folder", str(two), "--jobs", "3")
    assert c1.returncode == c2.returncode == 1 and c1.stdout == c2.stdout
    assert f"DIFFERS {SMALL[1]}:" in c2.stdout and f"ok      {SMALL[0]}" in c2.stdout
    assert "2 of 3 scenario(s) match" in c2.stdout


def test_golden_records_the_same_traces_under_another_hash_seed(tmp_path):
    _needs_tree_dungeon()
    one, zero = tmp_path / "one", tmp_path / "zero"
    a = _golden("record", *SMALL, "--hashseed", "1", "--folder", str(one))
    b = _golden("record", *SMALL, "--hashseed", "0", "--folder", str(zero))
    assert a.returncode == b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    for name in SMALL:
        assert (one / f"{name}.json").read_bytes() == (zero / f"{name}.json").read_bytes()


def test_golden_sweep_checks_once_under_each_hash_seed(tmp_path):
    _needs_tree_dungeon()
    recorded = _golden("record", *SMALL, "--folder", str(tmp_path))
    assert recorded.returncode == 0, recorded.stdout + recorded.stderr
    swept = _golden("sweep", *SMALL, "--hashseeds", "0,1", "--folder", str(tmp_path))
    assert swept.returncode == 0, swept.stdout + swept.stderr
    lines = swept.stdout.splitlines()
    for seed in (0, 1):
        assert [line for line in lines if line.startswith(f"seed {seed}: ok")] == [f"seed {seed}: ok      {n}"
                                                                                   for n in SMALL]
    assert lines[-1] == "3 of 3 scenario(s) match their recorded traces under every hash seed (0, 1)"
