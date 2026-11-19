"""native/live_config.json: every module flag and GAMELAB_* switch of gamelab's with the value it has live, made from
the code (the plan's S0 "Flags" row: S2, S5 and S7a freeze, port or turn into a character's fields what it lists).

    python -m gamelab.sim.live_config [--out native/live_config.json] [--check]

The flags (`flags`): a module-level `NAME = True|False` (or `NAME: bool = ...`) in gamelab/**/*.py, lab/ left out,
inside top-level if/try/with blocks too. Who sets one, anywhere in gamelab/, tests/, tools/ and maplehelper/: an
attribute assignment `mod.NAME = ...`, `mod` resolved through the file's imports; `setattr(mod, "NAME", v)` and
`monkeypatch.setattr`, with a module or a dotted string ("gamelab.x.NAME"); `patch.object`, `patch("gamelab.x.NAME")`;
an assignment after `global NAME` in a function of the flag's own module; a key of a {(mod, "NAME"): value} table
(attack.magic.swaps) and a ("gamelab.x", "NAME", value) triple (sim.harness's worlds). Its category: never (set
nowhere else), tests (by tests alone), runtime (by gamelab's own code as it runs), latch (a `_tried`-style state latch
of its own module), sim (by the simulator or an offline tool, and tests). Its live value for each character config.toml
knows (character.known), as the live processes have it (GAMELAB_FIXED_STATS aside): its default, but what
attack.magic.apply sets at a command's start (magic.swaps, from the code itself: the magician's, nothing for the
thief) and a flag config.toml overrides (CONFIGURED: localization.locate.ON, [perception] scene). `freeze`: yes where
every character's live value is the default (S2 may delete the other branch and the flag); per character (S7a) where
they differ; no (config.toml) where config.toml sets it live off its default; no (state) for a latch; n/a: the sim's.

The GAMELAB_* names (`env`): each `<mapping>.get(NAME[, default])` and `os.getenv` (NAME a literal, or a constant of the
file or of a module it imports: localization.service reads character.ENV) and each PowerShell `$env:NAME` in a string,
with ENV's kind, meaning and fate, kept by hand: a name the code reads that ENV lacks, or one of ENV's the code no
longer reads, stops the generator. The hooks (HOOKS): callables' switches and the simulator's knobs that nothing live
or in a scenario sets since S0's probe went, the tests alone (S2 and S7b delete them), each found where it is. The live
processes (LIVE): how each starts until S1's `python -m gamelab run` replaces their launchers, kept by hand with its
evidence (the launchers outside the repository by file and line, those in it by function, checked to be there).

Written sorted, indent 1. `--check` makes it again in memory and compares: 0 when the file agrees, else 1 with the
first difference (a flag moved, added, gone or set somewhere new: run it without --check and commit the file). `lab`
(guard_mode.txt and settings.toml's [hunt] character as this computer's lab has them) and `code` (the commit the
checkout was at, and its sim.baseline code_id while its code was as committed: null when written from changes not yet
committed) say where and when it was written, not what the code is, and aren't compared.

It imports attack.magic and localization.locate, so it's the simulator's layer, not analysis's.
"""

import argparse
import ast
import json
import os
import re
import sys
import tomllib
from pathlib import Path

from .. import capture, character, paths, settings
from ..attack import magic
from ..localization import locate
from . import baseline

FORMAT = 1
OUT = paths.REPO / "native" / "live_config.json"
SCANNED = ("gamelab", "tests", "tools", "maplehelper")  # where flags are set and GAMELAB_* names read (flags: gamelab)
SKIPPED = ("lab", "__pycache__", ".git", "node_modules")  # folders left out
NOT_COMPARED = ("lab", "code")  # (--check) where and when the file was written, not the code

CATEGORIES = ("never", "tests", "runtime", "latch", "sim")
SCOPES = ("live", "sim")
FREEZE = ("yes", "per character (S7a)", "no (config.toml)", "no (state)", "n/a")
SOURCES = ("default", "magic.swaps", "config.toml [perception] scene", "state latch")
KINDS = ("run", "offline", "switch", "number", "sim", "tests", "internal", "path")
FATES = ("freeze", "keep (live trial pending)", "setting (S1 [hunt] character)", "keep (offline)", "keep (internal)",
         "dead (S2/S7b)")

# A flag a config file sets live: its id -> (where, its live value read from config.toml). No other flag has one.
CONFIGURED = {"gamelab.localization.locate.ON": ("config.toml [perception] scene", locate.configured)}

# Every GAMELAB_* name the code reads: (kind, what it does, fate). Kinds: run (who plays or what is run), switch and
# number (a branch of the stack's: its default is what runs live), offline (set by the tests, goldens and harness),
# sim, tests, internal (plumbing between gamelab's own processes), path (an offline tool's folder). Fates: freeze (S2
# keeps its live branch alone); keep (live trial pending) (an experiment the user's live trial hasn't settled: an
# environment switch through S1, never frozen, never in settings.toml, not deleted without the user's word); setting
# (the one name S1's settings.toml takes over, as [hunt] character); keep (offline), keep (internal).
ENV = {
    "GAMELAB_AGENT_CHILD": ("internal", "the agent's pid, in each of its children's environment: one of them starts no "
                                        "perceive of its own (winsec.agent_child)", "keep (internal)"),
    "GAMELAB_AGENT_HANDLE": ("internal", "the agent's process handle, inherited by the key player it starts, which its "
                                         "leash waits on (control.player._leash); set, the player keeps a lab/STOP "
                                         "it finds as it starts (the agent deleted the one before)",
                             "keep (internal)"),
    "GAMELAB_BASELINES": ("path", "the harness's baseline cache (sim.baseline.ROOT)", "keep (offline)"),
    "GAMELAB_BASE_FILL": ("path", "the script that fills a base's missing seeds (sim.harness ab --fill)",
                          "keep (offline)"),
    "GAMELAB_CHARACTER": ("run", "who plays (--character sets it; child processes inherit it)",
                          "setting (S1 [hunt] character)"),
    "GAMELAB_CMD": ("internal", "a command line carried into a start through WMI (localization.service)",
                    "keep (internal)"),
    "GAMELAB_DIR": ("internal", "the folder of a start through WMI (localization.service)", "keep (internal)"),
    "GAMELAB_FIXED_STATS": ("offline", "her stats as measured, not config.toml's (the tests, goldens, harness, latency "
                                       "and soak set it)", "keep (offline)"),
    "GAMELAB_GOLDEN_CLIPS": ("path", "the replay goldens' clips (sim.replay)", "keep (offline)"),
    "GAMELAB_HOP_UP": ("switch", "'1': her throws from the ground that take nothing go from a jump (attack.stance)",
                       "keep (live trial pending)"),
    "GAMELAB_JUMP_ASIDE": ("switch", "'1': her unsure attacks up close weigh a jump aside (attack.stance)",
                           "keep (live trial pending)"),
    "GAMELAB_LOOT_CHAIN": ("switch", "'0': her drops without the loot chain (behavior.lootchain)", "freeze"),
    "GAMELAB_NO_PUSH": ("tests", "no push or text from the lab's own files (tests/conftest.py sets it)",
                        "keep (offline)"),
    "GAMELAB_NO_TESTDATA": ("tests", "a test whose saved data is missing skips, not fails (tests/testdata.py)",
                            "keep (offline)"),
    "GAMELAB_PERCEIVE": ("run", "'saved': a command reaches the perception service on saved frames (perceive "
                                "--frames)", "keep (offline)"),
    "GAMELAB_REPLAYS": ("path", "the replays' cache (sim.replay)", "keep (offline)"),
    "GAMELAB_REVIEW_ROOT": ("path", "where the review pages go (ui.review, tools/review_pages)", "keep (offline)"),
    "GAMELAB_REVIEW_WORK": ("path", "the review pages' work data (tools/review_pages)", "keep (offline)"),
    "GAMELAB_SCREEN": ("switch", "'0': the planner without the whole screen (behavior.targeting, behavior.ledger)",
                       "freeze"),
    "GAMELAB_STAY_OR_GO": ("switch", "stay or go: '0' neither, 'land' a trip's landings asked, 'go' her round weighed "
                                     "against the screen, '1' both (behavior.targeting)", "keep (live trial pending)"),
    "GAMELAB_STOP_EVENT": ("internal", "the handle of an event the agent hands the perceive it starts, which stops "
                                       "on it as on Ctrl+C (localization.service.stop_on_event)", "keep (internal)"),
    "GAMELAB_TAKE_WEIGHT": ("number", "the weight of what she never got to, counted as taken (behavior.patrol)",
                            "keep (live trial pending)"),
    "GAMELAB_TARGET": ("switch", "'0': the grind's fights without the target-first planner (behavior.targeting, "
                                 "behavior.ledger)", "freeze"),
    "GAMELAB_TARGET_SETPIECE": ("sim", "'0': the set-piece scenarios don't force the planner on (behavior.targeting)",
                                "keep (offline)"),
    "GAMELAB_TESTDATA": ("tests", "the folders the tests' saved data is looked for in (tests/testdata.py)",
                         "keep (offline)"),
    "GAMELAB_TLS_ROOT": ("path", "the captures the web page's TLS view reads (ui.tls)", "keep (offline)"),
}

# Callables' switches and the simulator's knobs that nothing live or in a scenario sets since S0's probe went, the
# tests alone: for S2 and S7b to delete. (module, function or class, its parameters or fields, what they are)
HOOKS = (
    ("gamelab.attack.reach", "search_band", ("top0", "floor0"),
     "the search's first window's top and floor other than the client's: the old probes' scorer's"),
    ("gamelab.attack.reach", "wall_between", ("shot_h", "line"),
     "the level line's height other than SHOT_H, and a line other than LINE: the old probes' scorer's"),
    ("gamelab.attack.reach", "in_area", ("model",), "an air model other than AIR_MODEL: the old probes' scorer's"),
    ("gamelab.sim.world", "Realism", ("air_pick",),
     "how an attack from a jump picks in the simulator, if not AIR_PICK"),
    ("gamelab.sim.world", "Realism", ("damage_ms",),
     "ms from an attack's key to its damage in the simulator, if not DAMAGE_SHOWS_MS"),
)

# How each live process starts, until S1's `python -m gamelab run` replaces the launchers outside the repository: its
# command line after `python -m gamelab`, who starts it (outside the repository by file and line, as read on
# 2026-11-16; in it by (file, function, a line of that function's, what it is), the function checked to hold that line
# still), the environment it gets of gamelab's and who plays. The babysitter starts perceive and pet through WMI with
# its $set alone (babysit3.ps1:266). (Its rolling recorder went in S0, with `gamelab recorder`.)
BABYSIT = "D:/MapleHelper-scratch/live/babysit3.ps1"
LOOPS = "D:/MapleHelper-scratch/mageq/empty"
_SET = {"PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1"}
LIVE = {
    "perceive": {"argv": ["perceive", "--map", "10002073"], "started_by": f"{BABYSIT}:314", "env": _SET,
                 "character": "lab default"},
    "pet": {"argv": ["pet", "--every", "1", "--map", "10002073"], "started_by": f"{BABYSIT}:320", "env": _SET,
            "character": "lab default"},
    "tour/thief": {"argv": ["tour", "--character", "thief", "--loop", "--minutes", "<left>", "--map", "10002073"],
                   "started_by": f"{LOOPS}/grind_loop_thief.py:91", "env": {"GAMELAB_CHARACTER": "thief"},
                   "character": "thief"},
    "tour/magician": {"argv": ["tour", "--character", "magician", "--loop", "--minutes", "<left>", "--map",
                               "10002073"],
                      "started_by": f"{LOOPS}/grind_loop.py:91", "env": {"GAMELAB_CHARACTER": "magician"},
                      "character": "magician"},
    "nav-park": {"argv": ["nav", "--park", "--tell"],
                 "started_by": ("gamelab/__main__.py", "_guard_pass", "-m gamelab nav --park",
                                "the guard, through WMI"),
                 "env": {"PYTHONUNBUFFERED": "1"}, "character": "lab default"},
    "player": {"argv": ["player", "--elevate"],
               "started_by": ("gamelab/__main__.py", "cmd_player", '"runas"', "the user, elevated by ShellExecute"),
               "env": {}, "character": "-"},
}


class Stale(Exception):
    """The hand-kept tables don't match the code: a GAMELAB_* name, a hook or a launch site."""


# --- reading the code ---------------------------------------------------------------------------------------------

def _walk(tree: ast.AST):
    """Every node under `tree` (ast.walk's, depth first, which is quicker)."""
    stack = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, ast.AST):
            continue
        yield node
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, ast.AST):
                stack.append(value)


def _top_level(body: list):
    """A module's statements, inside its top-level if/try/with blocks too."""
    for st in body:
        yield st
        if isinstance(st, ast.If):
            yield from _top_level(st.body)
            yield from _top_level(st.orelse)
        elif isinstance(st, (ast.Try, ast.TryStar)):
            for block in (st.body, st.orelse, st.finalbody):
                yield from _top_level(block)
            for handler in st.handlers:
                yield from _top_level(handler.body)
        elif isinstance(st, ast.With):
            yield from _top_level(st.body)


def _own_scope(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    """A function's own statements and expressions, not those of the functions and classes inside it."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _targets(node) -> list:
    """An assignment's targets, a tuple's or list's elements too."""
    tops = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [sub for t in tops for sub in [t, *(t.elts if isinstance(t, (ast.Tuple, ast.List)) else ())]]


def _text(value: ast.AST) -> str:
    return ast.unparse(value)[:60]


def _string(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


class _File:
    """What one scanned file says, read once (its tree isn't kept): the flags it defines, what in it could set one, the
    GAMELAB_* names it reads, and its top-level functions and classes."""

    def __init__(self, root: Path, path: Path):
        rel = path.relative_to(root)
        self.rel = rel.as_posix()
        parts = list(rel.with_suffix("").parts)
        package = parts[-1] == "__init__"
        self.module = ".".join(parts[:-1] if package else parts)
        self.kind = ("test" if "tests" in rel.parts[:-1] or rel.name.startswith("test_") or rel.name == "conftest.py"
                     else "sim" if self.rel.startswith("gamelab/sim/")
                     else "offline" if self.rel.startswith(("gamelab/analysis/", "tools/")) else "runtime")
        self.text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(self.text, filename=self.rel)
        self.flags = self._flags(tree) if parts[0] == "gamelab" else []  # [(name, line, default)]
        self.tops = {}  # a top-level function's or class's name -> (first line, last, {argument or field: its line})
        for st in tree.body:
            if isinstance(st, ast.FunctionDef):
                a = st.args
                self.tops[st.name] = (st.lineno, st.end_lineno,
                                      {x.arg: x.lineno for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)})
            elif isinstance(st, ast.ClassDef):
                fields = {x.target.id: x.lineno for x in st.body
                          if isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name)}
                self.tops[st.name] = (st.lineno, st.end_lineno, fields)
        self.aliases: dict[str, str] = {}  # a name in the file -> the module (or module.attribute) it was imported as
        self.consts: dict[str, str] = {}   # NAME = "GAMELAB_..." anywhere in the file
        calls, assigns, tuples, dicts, functions = [], [], [], [], []
        for node in _walk(tree):
            t = type(node)
            if t is ast.Call:
                calls.append(node)
            elif t is ast.Assign or t is ast.AugAssign or t is ast.AnnAssign:
                assigns.append(node)
            elif t is ast.Tuple:
                tuples.append(node)
            elif t is ast.Dict:
                dicts.append(node)
            elif t is ast.FunctionDef or t is ast.AsyncFunctionDef:
                functions.append(node)
            elif t is ast.Import:
                for a in node.names:
                    head = a.name.split(".")[0]
                    self.aliases[a.asname or head] = a.name if a.asname else head
            elif t is ast.ImportFrom:
                base = self._relative(package, node.level, node.module) if node.level else (node.module or "")
                for a in node.names:
                    self.aliases[a.asname or a.name] = f"{base}.{a.name}" if base else a.name
        for node in assigns:
            if isinstance(node, ast.Assign) and (_string(node.value) or "").startswith("GAMELAB_"):
                self.consts.update({t.id: node.value.value for t in node.targets if isinstance(t, ast.Name)})
        self.sets = []  # (module or None, a local name or None, flag name, line, how): resolved against the flags
        own = parts[0] == "gamelab" and "global " in self.text  # (a latch's `global` in its own module)
        self._setters(calls, assigns, tuples, dicts, functions if own else [])
        self.reads = []  # (GAMELAB_* name or (module, constant), default or None, line)
        self._reads(calls)

    def _relative(self, package: bool, level: int, module: str | None) -> str:
        parts = self.module.split(".")
        if not package:
            parts = parts[:-1]
        if level > 1:
            parts = parts[:len(parts) - (level - 1)]
        base = ".".join(parts)
        return f"{base}.{module}" if module else base

    def dotted(self, expr) -> str | None:
        """`expr` (a name, a.b.c) as the module or attribute it names through the file's imports; None if it's not."""
        if isinstance(expr, ast.Name):
            return self.aliases.get(expr.id)
        if isinstance(expr, ast.Attribute):
            d = self.dotted(expr.value)
            return f"{d}.{expr.attr}" if d else None
        return None

    @staticmethod
    def _flags(tree: ast.Module) -> list:
        """The module's flags: a name's first module-level assignment, if its value is True or False."""
        seen, out = set(), []
        for st in _top_level(tree.body):
            if isinstance(st, ast.Assign):
                targets, value = [t for t in st.targets if isinstance(t, ast.Name)], st.value
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                targets, value = [st.target], st.value
            else:
                continue
            for t in targets:
                if t.id in seen:
                    continue
                seen.add(t.id)
                if isinstance(value, ast.Constant) and isinstance(value.value, bool):
                    out.append((t.id, st.lineno, value.value))
        return out

    def _setters(self, calls, assigns, tuples, dicts, functions) -> None:
        add = self.sets.append
        for fn in functions:  # an assignment after `global NAME` in the function's own scope
            own = list(_own_scope(fn))
            declared = {n for node in own if isinstance(node, ast.Global) for n in node.names}
            for node in own if declared else ():
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    for t in _targets(node):
                        if isinstance(t, ast.Name) and t.id in declared:
                            add((self.module, None, t.id, node.lineno, f"global in {fn.name}()"))
        for node in tuples:  # ("gamelab.x", "NAME", value)
            if len(node.elts) == 3 and _string(node.elts[0]) is not None and _string(node.elts[1]) is not None:
                add((node.elts[0].value, None, node.elts[1].value, node.lineno,
                     f"(module, name, value) table entry: {_text(node.elts[2])}"))
        for node in dicts:  # {(mod, "NAME"): value}
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Tuple) and len(k.elts) == 2 and _string(k.elts[1]) is not None:
                    local = k.elts[0].id if isinstance(k.elts[0], ast.Name) else None
                    add((self.dotted(k.elts[0]), local, k.elts[1].value, k.lineno,
                         f"{{(module, name): value}} table entry: {_text(v)}"))
        for node in assigns:  # mod.NAME = ...
            for t in _targets(node):
                if isinstance(t, ast.Attribute) and (d := self.dotted(t.value)) is not None:
                    add((d, None, t.attr, node.lineno, "attribute assignment"))
        for node in calls:
            f, args = node.func, node.args
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name == "setattr" and len(args) >= 2 and _string(args[1]) is not None:
                add((self.dotted(args[0]), None, args[1].value, node.lineno, ast.unparse(f)))
            if name in ("setattr", "setenv") and args and _string(args[0]) is not None:
                m, _, n = args[0].value.rpartition(".")
                add((m, None, n, node.lineno, ast.unparse(f) + " (dotted string)"))
            if name == "object" and len(args) >= 2 and _string(args[1]) is not None:
                add((self.dotted(args[0]), None, args[1].value, node.lineno, "patch.object"))
            if name == "patch" and args and _string(args[0]) is not None:
                m, _, n = args[0].value.rpartition(".")
                add((m, None, n, node.lineno, "patch (dotted string)"))

    def _reads(self, calls) -> None:
        for node in calls:
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name not in ("get", "getenv") or not node.args:
                continue
            a = node.args[0]
            key = (_string(a) if isinstance(a, ast.Constant) else self.consts.get(a.id) if isinstance(a, ast.Name)
                   else None)
            if key is None and isinstance(a, ast.Attribute):
                d = self.dotted(a.value)
                key = (d, a.attr) if d is not None else self.consts.get(a.attr)
            if key is None or (isinstance(key, str) and not key.startswith("GAMELAB_")):
                continue
            default = _string(node.args[1]) if len(node.args) > 1 else None
            self.reads.append((key, default, node.lineno))
        if "$env:GAMELAB_" in self.text:  # PowerShell reading one (localization.service's start through WMI)
            for i, line in enumerate(self.text.splitlines(), 1):
                self.reads += [(m.group(1), None, i) for m in re.finditer(r"\$env:(GAMELAB_\w+)", line)]


def _files(root: Path) -> list[_File]:
    """Every .py file under root's SCANNED folders (SKIPPED's left out), in order of path."""
    found = []
    for top in SCANNED:
        for dirpath, dirs, files in os.walk(root / top):
            dirs[:] = [d for d in dirs if d not in SKIPPED]
            found += [Path(dirpath) / f for f in files if f.endswith(".py")]
    return [_File(root, p) for p in sorted(found, key=lambda p: p.relative_to(root).as_posix())]


def _where(rel: str, line: int) -> str:
    return f"{rel}:{line}"


# --- what it lists ------------------------------------------------------------------------------------------------

def character_values(config: Path = paths.CONFIG) -> dict[str, dict[str, object]]:
    """For each character config.toml knows: {flag id: value} that attack.magic.apply sets at a command's start for her
    ({} where it sets nothing: the thief), as the live processes play her (GAMELAB_FIXED_STATS aside), from the code
    itself: apply, then everything back."""
    environ = {k: v for k, v in os.environ.items() if k != character.FIXED_STATS}
    out = {}
    for cid in character.known(config):
        c = character.load(cid, path=config, environ=environ)
        with magic.swapped(c) as done:
            out[cid] = {f"{mod.__name__}.{name}": getattr(mod, name) for mod, name in magic.swaps(c)} if done else {}
    return out


def flags(root: Path = paths.REPO, values: dict | None = None, config: Path = paths.CONFIG,
          files: list | None = None) -> list[dict]:
    """Every flag under root's gamelab/, by id: where it is, its default, who sets it, its live value for each
    character (`values`: character_values's, by default) and whether it can be frozen."""
    files = _files(root) if files is None else files
    values = character_values(config) if values is None else values
    found = {(f.module, name): (f.rel, line, default) for f in files for name, line, default in f.flags}
    by_name: dict[str, set] = {}
    for module, name in found:
        by_name.setdefault(name, set()).add(module)
    setters: dict[tuple, list] = {key: [] for key in found}
    for f in files:
        for module, local, name, line, how in f.sets:
            if module is None and local is not None:  # (a local alias from a helper: magic's `reach`, `stance`)
                module = next((m for m in sorted(by_name.get(name, ())) if m.endswith("." + local)), None)
            if module in by_name.get(name, ()):
                setters[(module, name)].append((f.rel, line, how, f.kind))
    rows = []
    for (module, name), (rel, line, default) in found.items():
        fid = f"{module}.{name}"
        by = setters[(module, name)]
        kinds = {kind for *_, kind in by}
        latch = name.startswith("_")
        category = ("latch" if latch else "never" if not kinds else "tests" if kinds == {"test"}
                    else "runtime" if "runtime" in kinds else "sim")
        set_by: dict = {}
        for path, n, how, kind in sorted(by):
            if kind == "test":
                set_by["test"] = set_by.get("test", 0) + 1
            else:
                set_by.setdefault(kind, []).append(f"{_where(path, n)} ({how})")
        live = {cid: swapped.get(fid, default) for cid, swapped in values.items()}
        source = "default"
        if any(fid in swapped for swapped in values.values()):
            source = "magic.swaps"
        elif fid in CONFIGURED:
            source, read = CONFIGURED[fid]
            live = dict.fromkeys(live, read(config))
        elif latch:
            source = "state latch"
        scope = "sim" if module.startswith("gamelab.sim.") else "live"
        freeze = ("no (state)" if latch else "per character (S7a)" if len(set(live.values())) > 1
                  else "n/a" if scope != "live" else "yes" if all(v == default for v in live.values())
                  else "no (config.toml)")
        rows.append({"id": fid, "at": _where(rel, line), "default": default, "category": category, "set_by": set_by,
                     "live": live, "live_source": source, "scope": scope, "freeze": freeze})
    return sorted(rows, key=lambda r: r["id"])


def _place(site: tuple) -> tuple:
    return site[:2]


def env(root: Path = paths.REPO, files: list | None = None) -> list[dict]:
    """Every GAMELAB_* name the code under root reads, by name: where, its default, ENV's kind, meaning and fate, and
    what the live processes (LIVE) set it to. Stale if a name read isn't in ENV, or one of ENV's isn't read."""
    files = _files(root) if files is None else files
    consts = {f.module: f.consts for f in files}
    reads: dict[str, list] = {}
    for f in files:
        for key, default, line in f.reads:
            if isinstance(key, tuple):  # (module, constant): character.ENV
                key = consts.get(key[0], {}).get(key[1]) or f.consts.get(key[1])
            if key is not None and key.startswith("GAMELAB_"):
                reads.setdefault(key, []).append((f.rel, line, default))
    unlisted = sorted(set(reads) - set(ENV))
    gone = sorted(set(ENV) - set(reads))
    if unlisted or gone:
        raise Stale("; ".join(
            [f"{n} is read at {', '.join(_where(*s[:2]) for s in sorted(reads[n], key=_place))} but isn't in "
             f"live_config.ENV: give it a kind, a meaning and a fate there" for n in unlisted]
            + [f"live_config.ENV has {n}, which nothing reads any more: drop it" for n in gone]))
    rows = []
    for name, sites in sorted(reads.items()):
        kind, means, fate = ENV[name]
        defaults = sorted({d for _, _, d in sites if d is not None})
        rows.append({"name": name, "kind": kind, "read_at": [_where(*s[:2]) for s in sorted(sites, key=_place)],
                     "default": defaults[0] if len(defaults) == 1 else defaults or None, "means": means,
                     "live": {p: spec["env"][name] for p, spec in LIVE.items() if name in spec["env"]}, "fate": fate})
    return rows


def hooks(root: Path = paths.REPO, files: list | None = None) -> list[dict]:
    """HOOKS, each where it is now under root; Stale if one is gone."""
    by_module = {f.module: f for f in (_files(root) if files is None else files)}
    rows, missing = [], []
    for module, owner, names, means in HOOKS:
        f = by_module.get(module)
        first, _, inside = f.tops.get(owner, (None, None, {})) if f is not None else (None, None, {})
        if first is None or not set(names) <= set(inside):
            missing.append(f"{module}.{owner} ({', '.join(names)})")
        elif owner[:1].isupper():  # a class: each field where it is
            rows += [{"id": f"{module}.{owner}.{n}", "at": _where(f.rel, inside[n]), "means": means,
                      "fate": "dead (S2/S7b)"} for n in names]
        else:  # a function: where it starts
            rows.append({"id": f"{module}.{owner}({', '.join(names)})", "at": _where(f.rel, first), "means": means,
                         "fate": "dead (S2/S7b)"})
    if missing:
        raise Stale(f"live_config.HOOKS names what the code no longer has: {', '.join(missing)}")
    return rows


def processes(root: Path = paths.REPO, files: list | None = None) -> dict:
    """LIVE, its launch sites in the repository (under root) checked to be there; Stale if one is gone."""
    by_path = {f.rel: f for f in (_files(root) if files is None else files)}
    out = {}
    for name, spec in LIVE.items():
        started_by = spec["started_by"]
        if isinstance(started_by, tuple):
            rel, function, needle, who = started_by
            f = by_path.get(rel)
            first, last, _ = f.tops.get(function, (None, None, None)) if f is not None else (None, None, None)
            lines = f.text.splitlines()[first - 1:last] if first is not None else []
            if not any(needle in line for line in lines):
                raise Stale(f"live_config.LIVE[{name!r}]: {rel} {function}() no longer has {needle!r}: say how "
                            f"`{' '.join(spec['argv'])}` starts now, or drop it")
            started_by = f"{rel} {function}() ({who})"
        out[name] = {**spec, "started_by": started_by}
    return out


def config_switches(config: Path = paths.CONFIG) -> dict:
    """What config.toml sets of what a live run does: capture's method and fence, the scene's switch, and [characters]
    default as written (null: none)."""
    try:
        with open(config, "rb") as fh:
            default = (tomllib.load(fh).get("characters") or {}).get("default")
    except FileNotFoundError:
        default = None
    return {"capture.method": capture.configured_method(config), "capture.fence": capture.configured_fence(config),
            "perception.scene": locate.configured(config), "characters.default": default}


def lab_files(lab: Path) -> dict:
    """The lab's switches as this computer has them (not the code: --check doesn't compare them): guard_mode.txt as it
    reads (null: none), and settings.toml's [hunt] character, who plays when nothing names her (settings.current: ""
    with no file, none chosen or a file that isn't good), which with config_toml's characters.default says who the
    processes' "lab default" is."""
    try:
        mode = (lab / "guard_mode.txt").read_text(encoding="utf-8").strip()
    except OSError:
        mode = None
    chosen = settings.current(lab / "settings.toml").hunt.character
    return {"guard_mode.txt": mode, "settings.toml": {"hunt.character": chosen}}


def generate(root: Path = paths.REPO, config: Path = paths.CONFIG) -> dict:
    """The file as the code makes it, but `lab` and `code` (what --check compares)."""
    files = _files(root)
    return {"format": FORMAT, "processes": processes(root, files), "config_toml": config_switches(config),
            "env": env(root, files), "flags": flags(root, config=config, files=files), "hooks": hooks(root, files)}


def text(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def first_difference(old, new, where: str = "") -> str | None:
    """Where `old` (the file) and `new` (as made now) first differ, in words; None if they don't. A list of rows is
    compared row by row, each by its id (or name)."""
    keyed = (isinstance(old, list) and isinstance(new, list) and bool(old) and bool(new)
             and all(isinstance(r, dict) and ("id" in r or "name" in r) for r in old + new))
    if keyed:
        old, new = ({r.get("id", r.get("name")): r for r in rows} for rows in (old, new))
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            here = f"{where}[{k}]" if keyed else f"{where}.{k}" if where else str(k)
            if k not in new:
                return f"{here}: in the file, not made now"
            if k not in old:
                return f"{here}: made now, not in the file"
            if (d := first_difference(old[k], new[k], here)) is not None:
                return d
        return None
    if old == new and type(old) is type(new):
        return None
    return f"{where or 'the whole'}: {json.dumps(old)} in the file, {json.dumps(new)} now"


def summary(doc: dict) -> str:
    rows = doc["flags"]
    count = {c: sum(r["category"] == c for r in rows) for c in CATEGORIES}
    per = sum(r["freeze"] == "per character (S7a)" for r in rows)
    yes = sum(r["freeze"] == "yes" for r in rows)
    return (f"{len(rows)} flags ({', '.join(f'{n} {c}' for c, n in count.items())}; {per} per character, {yes} to "
            f"freeze), {len(doc['env'])} GAMELAB_* names, {len(doc['hooks'])} hooks")


def main(argv: list[str] | None = None, lab: Path | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gamelab.sim.live_config", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT, help="the file (default: native/live_config.json)")
    ap.add_argument("--check", action="store_true",
                    help="compare the file with the code (lab and code aside): exit 1 at the first difference")
    a = ap.parse_args(argv)
    try:
        doc = generate()
    except Stale as e:
        print(f"live_config: {e}")
        return 1
    if a.check:
        try:
            old = json.loads(a.out.read_text(encoding="utf-8"))
        except FileNotFoundError:
            print(f"{a.out}: no file; make it with python -m gamelab.sim.live_config")
            return 1
        except ValueError as e:
            print(f"{a.out}: not JSON ({e})")
            return 1
        made = json.loads(text(doc))
        old = {k: v for k, v in old.items() if k not in NOT_COMPARED} if isinstance(old, dict) else old
        if (d := first_difference(old, made)) is not None:
            print(f"{a.out} is out of date: {d}. Make it again with python -m gamelab.sim.live_config and commit it")
            return 1
        print(f"{a.out}: as the code makes it ({summary(doc)})")
        return 0
    code, _why = baseline.identity()
    doc = {**doc, "lab": lab_files(paths.LAB if lab is None else lab),
           "code": {"commit": baseline.head(), "code_id": code}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text(doc), encoding="utf-8")
    print(f"{a.out}: {summary(doc)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
