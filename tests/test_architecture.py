"""gamelab's layers only import downwards (see gamelab/README.md): perception knows nothing of the map,
motion planning nothing of fighting, and so on. Checked by reading every module's imports. And the key
player, which runs as administrator, loads as little as it did before the layers."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "gamelab"
SHARED = {"capture", "character", "classes", "directions", "gcstats", "native", "paths", "screen", "settings",
          "telemetry", "window", "winsec"}
# Each layer and the gamelab layers it may import (besides itself and SHARED).
ALLOWED = {
    "perception": set(),
    "localization": {"perception"},
    "motion": {"localization"},
    "attack": {"perception", "localization", "motion"},
    "control": {"perception", "localization", "motion"},
    "behavior": {"perception", "localization", "motion", "attack", "control"},
    "ui": {"localization", "motion", "attack"},
    "analysis": {"perception", "motion", "control"},
    "agent": {"perception", "localization", "motion", "attack", "control", "behavior"},
    "sim": {"perception", "localization", "motion", "attack", "control", "behavior", "analysis", "agent"},
}


def gamelab_imports(path: Path) -> set[str]:
    """The gamelab packages and top-level modules a file imports, relative or absolute."""
    package = ["gamelab", *path.relative_to(PKG).parent.parts]  # the file's own package
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - (node.level - 1)]
            elif node.module and node.module.split(".")[0] == "gamelab":
                base = []
            else:
                continue
            module = base + (node.module.split(".") if node.module else [])
            for full in ([module] if node.module else [module + [a.name] for a in node.names]):
                if len(full) >= 2 and full[0] == "gamelab":
                    out.add(full[1])
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "gamelab" and len(parts) >= 2:
                    out.add(parts[1])
    return out


LAYER_FILES = [(layer, f) for layer in ALLOWED for f in sorted((PKG / layer).rglob("*.py"))]


@pytest.mark.parametrize("layer,path", LAYER_FILES, ids=[f"{l}/{p.name}" for l, p in LAYER_FILES])
def test_layers_only_import_downwards(layer, path):
    used = gamelab_imports(path) - SHARED - {layer}
    assert used <= ALLOWED[layer], f"{path.relative_to(PKG)} imports {sorted(used - ALLOWED[layer])}"


def test_every_module_belongs_to_a_layer():
    top = {p.stem for p in PKG.glob("*.py")} - {"__init__", "__main__"}
    assert top <= SHARED, f"modules outside the layers: {sorted(top - SHARED)}"


def test_her_profiles_are_data_only():
    """gamelab.character and gamelab.classes (her profiles) import nothing of gamelab but paths, settings (who plays:
    lab/settings.toml's [hunt] character) and each other: every layer may read them (localization's trackers take their
    Shape). gamelab.settings imports paths alone."""
    for path in [PKG / "character.py", *sorted((PKG / "classes").glob("*.py"))]:
        used = gamelab_imports(path)
        assert used <= {"paths", "settings", "character", "classes"}, f"{path.relative_to(PKG)} imports {sorted(used)}"
    assert gamelab_imports(PKG / "settings.py") == {"paths"}


def test_the_elevated_player_loads_only_what_it_needs():
    """`python -m gamelab player` runs as administrator and loads its code once: it goes through the
    command line (gamelab.__main__), then the player, and nothing of the stack (fights, navigation,
    planning, the simulator, the mini-map), the game data or gamelab's C pieces may come along. (Its own
    telemetry file, from 2026-11-17, takes telemetry and gcstats, both shared: gcstats imports the standard library
    alone, telemetry the standard library and paths.)"""
    code = ("import sys, json; import gamelab.__main__ as m; m.build_parser(); "
            "import gamelab.control.player, gamelab.control.alarm, gamelab.perception.lie_detector; "
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith(('gamelab', 'gamedata', 'tkinter')))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=PKG.parent).stdout
    loaded = set(json.loads(out))
    stack = ("gamelab.behavior", "gamelab.motion", "gamelab.localization", "gamelab.attack", "gamelab.ui",
             "gamelab.sim", "gamedata", "tkinter")
    assert not [m for m in loaded if m.startswith(stack)], sorted(loaded)
    assert "gamelab.native" not in loaded  # it loads a DLL built from the tree: never into the elevated player


def test_only_the_perception_service_captures_the_game():
    """The game is looked at by one process, the perception service (localization.service: its ScreenFrames on the
    process's one DXGI duplication, capture.shared). No command makes a capture of its own: their eyes have no screen
    (perception.eyes.NoScreen), their frames are the service's. (A third duplication failed with 0x887A0022 when
    watch, the pet's babysitter and a hunt each held one: control.rolling's README notes.) The offline tools that time
    or read captures (bench-capture, bench-look --live) make their own capture.Grabber, as before."""
    made = {}
    for path in sorted(PKG.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for what in ("ScreenFrames(", "capture.shared()"):
            if what in text:
                made.setdefault(what, set()).add(path.relative_to(PKG).as_posix())
    assert made.get("ScreenFrames(", set()) == {"localization/service.py"}, made
    assert made.get("capture.shared()", set()) == {"perception/frames.py"}, made  # (ScreenFrames' default grabber)


def test_no_command_looks_for_itself():
    """--feed/--no-feed and --sweep are gone (2026-10-25): every command's looks are the perception service's."""
    from gamelab.__main__ import build_parser
    parser = build_parser()
    choices = parser._subparsers._group_actions[0].choices
    for name, sub in choices.items():
        flags = {f for action in sub._actions for f in action.option_strings}
        assert not flags & {"--feed", "--no-feed", "--sweep", "--no-sweep"}, name
