"""The architecture map in the web UI (gamelab.ui.architecture): /architecture/ serves the built page, straight to the
server freely and through the tunnel only with a Cloudflare Access token, and nothing else under it. And the page's
first view (tools/architecture/page.html's system view) draws the processes its system data has, the agent among them
since S1, and none that's gone."""
import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from gamelab.ui import architecture, web
from gamelab.ui.tls import access

CF = {"Cf-Ray": "8a1b2c3d4e5f-NRT", "Cf-Connecting-IP": "203.0.113.9", "Cdn-Loop": "cloudflare"}


@pytest.fixture
def served(monkeypatch, tmp_path):
    page = tmp_path / "architecture" / "index.html"
    page.parent.mkdir()
    page.write_text("<!doctype html><title>Autonomy Player Map</title>", encoding="utf-8")
    monkeypatch.setattr(architecture, "PAGE", page)
    monkeypatch.setattr(access, "CONFIG", tmp_path / "no-access.json")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web._Handler)
    srv.feed = None  # (only /architecture is asked)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", page
    srv.shutdown()
    srv.server_close()


def get(url, headers=None):
    r = urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}))
    return r.status, r.headers, r.read()


def status(url, headers=None):
    try:
        return get(url, headers)[0]
    except urllib.error.HTTPError as e:
        return e.code


def test_the_built_page_is_served_straight_to_the_server(served):
    base, page = served
    code, headers, body = get(base + "/architecture/")
    assert code == 200 and body == page.read_bytes()
    assert headers["Content-Type"].startswith("text/html")
    assert get(base + "/architecture")[2] == page.read_bytes()   # the redirect to /architecture/ followed


def test_through_the_tunnel_without_access_it_is_refused(served):
    base, _ = served
    assert status(base + "/architecture/", CF) == 403
    assert status(base + "/architecture", CF) == 403


def test_nothing_else_under_it_and_a_page_not_built_says_so(served):
    base, page = served
    for path in ("/architecture/../web.py", "/architecture/index.html", "/architecture/data/x.json"):
        assert status(base + path) == 404, path
    page.unlink()
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/architecture/")
    assert e.value.code == 404 and b"build.py" in e.value.read()


# --- the page's first view against the system data (tools/architecture/data/system), read as text: no browser ------

ARCH = Path(__file__).resolve().parents[1] / "tools" / "architecture"


def _system(name: str) -> dict:
    return json.loads((ARCH / "data" / "system" / f"{name}.json").read_text(encoding="utf-8"))


def _quoted(text: str) -> list[str]:
    return re.findall(r'"([^"]+)"', text)


def _keys(body: str) -> set[str]:
    """The keys of a JS object literal's body (`name:` or `"name-with-dashes":`)."""
    return {a or b for a, b in re.findall(r'(?:^|[\s,{])(?:"([\w-]+)"|([A-Za-z_]\w*))\s*:', body)}


def _view() -> dict:
    """What page.html's system view names: CORE (the processes it tells first and draws), POS (their places on the
    diagram), SHORT (the scenarios' short names), OUTSIDE, NOT_IN_REPO, LANES (by key) and laneOf (as a function of
    a process's entry: its rules in order, by its first starter, then its last return)."""
    js = (ARCH / "page.html").read_text(encoding="utf-8")
    body = re.search(r"function laneOf\(id\) \{(.*?)\n\}", js, re.S).group(1)
    rules = [(set(_quoted(cond)), "!first" in cond, lane)
             for cond, lane in re.findall(r'if \((.*?)\) return "([\w-]+)";', body)]
    default = re.findall(r'return "([\w-]+)";', body)[-1]

    def lane_of(p: dict) -> str:
        first = (p.get("started_by") or [None])[0]
        return next((lane for ids, none, lane in rules if first in ids or (none and not first)), default)

    return {"core": _quoted(re.search(r"const CORE = \[(.*?)\];", js).group(1)),
            "pos": _keys(re.search(r"const POS = \{(.*?)\n\};", js, re.S).group(1)),
            "short": _keys(re.search(r"const SHORT = \{(.*?)\};", js, re.S).group(1)),
            "outside": _keys(re.search(r"const OUTSIDE = \{(.*?)\};", js).group(1)),
            "not_in_repo": _quoted(re.search(r"const NOT_IN_REPO = new Set\((.*?)\);", js).group(1)),
            "lanes": re.findall(r'^\s*\["([\w-]+)",', re.search(r"const LANES = \[(.*?)\n\];", js, re.S).group(1),
                                re.M),
            "lane_of": lane_of}


def test_the_first_view_names_only_processes_the_system_data_has():
    """Every process id the first view names (the processes it tells first, their places on the diagram, the
    scenarios' short names, the ones outside the code and the ones outside the repo) is one entrypoints.json has: none
    of the processes S1 retired (the babysitter, the pet feeder, the parker, the grind loops) is drawn or told."""
    view, ids = _view(), {p["id"] for p in _system("entrypoints")["processes"]}
    for name in ("core", "pos", "short", "outside", "not_in_repo"):
        assert set(view[name]) <= ids, f"{name}: {sorted(set(view[name]) - ids)}"


def test_the_first_view_draws_and_tells_every_long_lived_process():
    """The long-lived processes (entrypoints.json's kind "service": since S1 the agent, perceive, the key player and
    the viewer) are among those the view tells first and draws (CORE), each with its place on the diagram (POS), as is
    every process outside the code: the agent's channels, children and plain words aren't left out of the overview
    (the review of C34: its diagram drew 12 boxes, the agent not among them, nor any of the 56 channel pairs that
    touch it)."""
    view, procs = _view(), _system("entrypoints")["processes"]
    services = {p["id"] for p in procs if p["kind"] == "service"}
    outside = {p["id"] for p in procs if p["kind"] == "external"}
    assert "agent" in services
    assert services <= set(view["core"]), sorted(services - set(view["core"]))
    assert (set(view["core"]) | outside) <= view["pos"], sorted((set(view["core"]) | outside) - view["pos"])


def test_its_lanes_follow_who_starts_each_process():
    """The overview's "What runs on the PC" groups the processes by who starts each (laneOf, by its first starter):
    every process the view tells first in a lane the page has, the agent started by hand (`python -m gamelab run`, or
    its logon task), and the processes it keeps running (its spawns: perceive, the key player, the viewer) in a lane
    of their own, not the agent's and not that of the perception service's children."""
    view, procs = _view(), {p["id"]: p for p in _system("entrypoints")["processes"]}
    lane = {pid: view["lane_of"](p) for pid, p in procs.items()}
    told = {pid: lane[pid] for pid in view["core"] if pid in procs}
    assert set(told.values()) <= set(view["lanes"]), told
    kept = {s["child"] for s in _system("entrypoints")["spawns"] if s["parent"] == "agent" and s["child"] in told}
    assert kept >= {"perceive", "player", "minimap"}, kept
    assert lane["agent"] == "hand", lane["agent"]
    assert len({lane[pid] for pid in kept}) == 1, {pid: lane[pid] for pid in kept}
    assert lane["perceive"] not in (lane["agent"], lane["lie-tracker"]), lane


def test_the_scenarios_have_a_short_name_for_each_process():
    """The step-by-step scenarios head their lanes with a short name (SHORT) for every process they show, the agent's
    among them, not its entry's whole name."""
    view = _view()
    parts = {x for s in _system("sequences")["sequences"] for step in s["steps"] for x in (step["from"], step["to"])}
    assert "agent" in parts
    assert parts <= view["short"], sorted(parts - view["short"])
