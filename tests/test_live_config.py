"""sim.live_config, native/live_config.json (its module docstring): the committed file is what the code makes, a flag
added to a module shows as set nowhere, attack.magic.swaps flips exactly the six per-character flags, a flag to freeze
is live at its default, and the file keeps the schema the plan's S0 gave it. The trees made up here are the test's
own, under tmp_path."""

import json
import re
import textwrap
from pathlib import Path

import pytest

from gamelab import character
from gamelab.attack import magic
from gamelab.sim import live_config

SIX = {"gamelab.attack.reach.RAMP_BELOW", "gamelab.attack.reach.WALLS_BLOCK", "gamelab.attack.stance.PASSING_JUMPS",
       "gamelab.attack.stance.ESCAPE_UP", "gamelab.attack.stance.POINT_BLANK", "gamelab.attack.stance.FIGHT_CLEAR"}
ID = re.compile(r"^gamelab(\.[a-z_0-9]+)+\.[A-Za-z_][A-Za-z_0-9]*$")
PLACE = re.compile(r"^[^:]+:\d+")


@pytest.fixture(scope="module")
def made() -> dict:
    """The file as the code makes it now, as JSON reads it back (once: the whole tree's scan takes seconds)."""
    return json.loads(live_config.text(live_config.generate()))


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return root


def test_the_committed_file_is_what_the_code_makes(made, monkeypatch, capsys):
    """`python -m gamelab.sim.live_config --check` on native/live_config.json (the code made once, for the module)."""
    monkeypatch.setattr(live_config, "generate", lambda: made)
    assert live_config.main(["--check"]) == 0, capsys.readouterr().out
    assert "as the code makes it" in capsys.readouterr().out


def test_a_check_names_the_first_difference_and_leaves_lab_and_code_aside(made, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(live_config, "generate", lambda: made)
    out = tmp_path / "live_config.json"
    assert live_config.main(["--check", "--out", str(out)]) == 1
    assert "no file" in capsys.readouterr().out
    other = {**json.loads(json.dumps(made)), "lab": {"settings.toml": {"guard.mode": "off", "hunt.character": "x"}},
             "code": {"commit": "0" * 40, "code_id": None}}
    out.write_text(live_config.text(other), encoding="utf-8")
    assert live_config.main(["--check", "--out", str(out)]) == 0  # (where and when it was written: not the code)
    row = next(r for r in other["flags"] if r["id"] == "gamelab.attack.reach.WALLS_BLOCK")
    row["set_by"]["test"] = row["set_by"].get("test", 0) + 1
    out.write_text(live_config.text(other), encoding="utf-8")
    capsys.readouterr()
    assert live_config.main(["--check", "--out", str(out)]) == 1
    said = capsys.readouterr().out
    assert "flags[gamelab.attack.reach.WALLS_BLOCK].set_by.test" in said and "is out of date" in said, said
    other["flags"] = [r for r in other["flags"] if r["id"] != "gamelab.attack.reach.WALLS_BLOCK"]
    out.write_text(live_config.text(other), encoding="utf-8")
    assert live_config.main(["--check", "--out", str(out)]) == 1
    assert "flags[gamelab.attack.reach.WALLS_BLOCK]: made now, not in the file" in capsys.readouterr().out


def test_a_plain_run_writes_the_file_sorted_with_the_lab_and_the_commit(made, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(live_config, "generate", lambda: made)
    monkeypatch.setattr(live_config.baseline, "identity", lambda: (None, "changes not committed"))
    monkeypatch.setattr(live_config.baseline, "head", lambda: "a" * 40)
    lab = tmp_path / "lab"
    lab.mkdir()
    (lab / "guard_mode.txt").write_text("off\n", encoding="utf-8")  # (the switch until S1: imported at a first start)
    (lab / "settings.toml").write_text('[guard]\nmode = "alert"\n\n[hunt]\ncharacter = "magician"\n', encoding="utf-8")
    out = tmp_path / "native" / "live_config.json"
    assert live_config.main(["--out", str(out)], lab=lab) == 0
    text = out.read_text(encoding="utf-8")
    written = json.loads(text)
    # (who plays as the lab chooses her: settings.toml's [hunt] character, the setting `character use` writes; none: "";
    # the guard's switch: its [guard] mode, `ctl guard`'s, not lab/guard_mode.txt; none: on)
    assert written["lab"] == {"settings.toml": {"guard.mode": "alert", "hunt.character": "magician"}}
    assert live_config.lab_files(tmp_path / "none") == {"settings.toml": {"guard.mode": "on", "hunt.character": ""}}
    assert written["code"] == {"commit": "a" * 40, "code_id": None}
    assert {k: v for k, v in written.items() if k not in ("lab", "code")} == made
    assert text == json.dumps(written, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    said = capsys.readouterr().out
    assert str(out) in said and f"{len(made['flags'])} flags" in said, said
    assert live_config.main(["--check", "--out", str(out)]) == 0


def test_a_flag_added_to_a_module_shows_as_set_nowhere(tmp_path):
    """A module's new flag is `never` (and freezable); one a test sets is `tests`; a latch set after `global` in its
    own module is `latch`; a flag inside a top-level if counts; a name first set to something else isn't one."""
    root = _tree(tmp_path, {
        "gamelab/__init__.py": "",
        "gamelab/newer.py": """\
            BRAND_NEW = True  # a flag nobody sets yet
            TESTED = False
            COUNT = 3
            if COUNT:
                INSIDE: bool = False
            _tried = False


            def load():
                global _tried
                _tried = True
            """,
        "tests/test_newer.py": """\
            from gamelab import newer


            def test_it(monkeypatch):
                monkeypatch.setattr(newer, "TESTED", True)
            """,
    })
    rows = {r["id"]: r for r in live_config.flags(root, values={"thief": {}, "magician": {}})}
    assert set(rows) == {"gamelab.newer.BRAND_NEW", "gamelab.newer.TESTED", "gamelab.newer.INSIDE",
                         "gamelab.newer._tried"}
    assert rows["gamelab.newer.BRAND_NEW"] == {
        "id": "gamelab.newer.BRAND_NEW", "at": "gamelab/newer.py:1", "default": True, "category": "never",
        "set_by": {}, "live": {"thief": True, "magician": True}, "live_source": "default", "scope": "live",
        "freeze": "yes"}
    assert rows["gamelab.newer.TESTED"]["category"] == "tests" and rows["gamelab.newer.TESTED"]["set_by"] == {"test": 1}
    assert rows["gamelab.newer.INSIDE"]["category"] == "never" and rows["gamelab.newer.INSIDE"]["at"].endswith(":5")
    tried = rows["gamelab.newer._tried"]
    assert (tried["category"], tried["freeze"], tried["live_source"]) == ("latch", "no (state)", "state latch")
    assert tried["set_by"] == {"runtime": ["gamelab/newer.py:11 (global in load())"]}


def test_magic_swaps_flips_exactly_the_six_per_character_flags(made):
    rows = {r["id"]: r for r in made["flags"]}
    assert {fid for fid, r in rows.items() if r["live"]["thief"] != r["live"]["magician"]} == SIX
    for fid in SIX:
        r = rows[fid]
        assert r["live"] == {"thief": r["default"], "magician": not r["default"]}, r
        assert (r["freeze"], r["live_source"]) == ("per character (S7a)", "magic.swaps"), r
    # ... and so says magic.swaps itself: of the flags in its table, those it sets off their default
    table = {f"{mod.__name__}.{name}": value for (mod, name), value in
             magic.swaps(character.load("magician", environ={})).items()}
    assert {fid for fid, value in table.items() if fid in rows and value != rows[fid]["default"]} == SIX


def test_every_flag_to_freeze_is_live_at_its_default(made):
    frozen = [r for r in made["flags"] if r["freeze"] == "yes"]
    assert frozen
    for r in frozen:
        assert r["scope"] == "live" and set(r["live"].values()) == {r["default"]}, r


def test_the_file_keeps_its_schema(made):
    assert made["format"] == live_config.FORMAT == 1
    ids = [r["id"] for r in made["flags"]]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    for r in made["flags"]:
        assert ID.match(r["id"]), r["id"]
        assert isinstance(r["default"], bool) and PLACE.match(r["at"]), r
        assert set(r["live"]) == {"thief", "magician"} and all(isinstance(v, bool) for v in r["live"].values()), r
        assert r["category"] in live_config.CATEGORIES and r["scope"] in live_config.SCOPES, r
        assert r["freeze"] in live_config.FREEZE and r["live_source"] in live_config.SOURCES, r
        for kind, sites in r["set_by"].items():
            assert (isinstance(sites, int) and sites > 0) if kind == "test" else all(map(PLACE.match, sites)), r
    names = [e["name"] for e in made["env"]]
    assert len(names) == len(set(names)) and all(n.startswith("GAMELAB_") for n in names)
    assert set(names) == set(live_config.ENV)
    for e in made["env"]:
        assert e["kind"] in live_config.KINDS and e["fate"] in live_config.FATES, e
        assert e["read_at"] and all(map(PLACE.match, e["read_at"])), e
        assert set(e["live"]) <= set(made["processes"]), e
    experiments = {"GAMELAB_STAY_OR_GO", "GAMELAB_JUMP_ASIDE", "GAMELAB_HOP_UP", "GAMELAB_TAKE_WEIGHT"}
    assert {e["name"] for e in made["env"] if e["fate"] == "keep (live trial pending)"} == experiments
    assert made["hooks"] and all(h["fate"] == "dead (S2/S7b)" and PLACE.match(h["at"]) for h in made["hooks"])
    assert {h["id"] for h in made["hooks"]} >= {"gamelab.sim.world.Realism.air_pick",
                                                "gamelab.sim.world.Realism.damage_ms"}
    assert set(made["processes"]) == set(live_config.LIVE)


def test_a_gamelab_name_read_but_not_listed_stops_it(tmp_path):
    root = _tree(tmp_path, {"gamelab/__init__.py": "", "gamelab/newer.py": """\
        import os
        SWITCH = os.environ.get("GAMELAB_BRAND_NEW", "0") == "1"
        """})
    with pytest.raises(live_config.Stale) as e:
        live_config.env(root)
    assert "GAMELAB_BRAND_NEW is read at gamelab/newer.py:2 but isn't in live_config.ENV" in str(e.value)
    # (and every name of ENV's that this tree doesn't read is named too: one gone from the code is as stale)
    assert "live_config.ENV has GAMELAB_TARGET, which nothing reads any more" in str(e.value)


def test_a_launch_site_or_a_hook_gone_from_the_code_stops_it(tmp_path):
    """LIVE's launch sites in the repository are checked to be there (LIVE['player']'s, cmd_player's ShellExecute
    "runas", its one since `stop`'s child `nav --park` went with `stop`'s own park in C29); one gone stops it."""
    root = _tree(tmp_path / "there", {"gamelab/__init__.py": "", "gamelab/__main__.py": """\
        def cmd_player(args):
            return "runas"
        """})
    assert live_config.processes(root)["player"]["started_by"] == ("gamelab/__main__.py cmd_player() (the user, "
                                                                   "elevated by ShellExecute)")
    gone = _tree(tmp_path / "gone", {"gamelab/__init__.py": "", "gamelab/__main__.py": """\
        def cmd_player(args):
            return "elevated"
        """})
    with pytest.raises(live_config.Stale, match=r"LIVE\['player'\]: gamelab/__main__.py cmd_player\(\) no longer has "):
        live_config.processes(gone)
    with pytest.raises(live_config.Stale, match=r"HOOKS names what the code no longer has: gamelab.attack.reach"):
        live_config.hooks(gone)
