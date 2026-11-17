"""Shift the architecture data's line citations after a code change, mechanically (offline).

For every JSON object under tools/architecture/data that carries an int `line` and a file (its own `path` or `entry`,
else the enclosing module's `path`), the old line is mapped into the new file by difflib's opcodes between the old
and the new text: an unchanged line moves with its block, a line of an edited block to the same place in the new
block; a line in a deleted block is looked up by its `symbol`/`name` (one `def`/`class`/`NAME =` of it in the new
file), else reported GONE (the citation needs a hand edit or deletion). A module's `lines` count is updated too.
--apply rewrites the numbers in place, textually (`"line": N` in document order), so each file keeps its own layout.

    python tools/architecture/reline.py OLD_ROOT NEW_ROOT [--apply]

OLD_ROOT: a tree before the change (e.g. `git archive <commit> | tar -x -C OLD_ROOT`: the commit the data's citations
are at); NEW_ROOT: the changed tree, whose data is rewritten with --apply. Without --apply it only reports. Nothing
outside NEW_ROOT is written. Each stage's doc pass runs it once, from the tree its last doc pass left (S0: 12268394).
"""
import difflib
import json
import re
import sys
from pathlib import Path

old_root, new_root = Path(sys.argv[1]), Path(sys.argv[2])
apply = "--apply" in sys.argv
DATA = new_root / "tools/architecture/data"
_maps: dict[str, dict[int, int] | None] = {}
NUM = re.compile(r'"(line|lines)":\s*(-?\d+)')


def line_map(rel: str):
    """{old line: new line}, or None if the file is unchanged; {} if it's gone."""
    if rel in _maps:
        return _maps[rel]
    a, b = old_root / rel, new_root / rel
    if not a.is_file():
        _maps[rel] = None
    elif not b.is_file():
        _maps[rel] = {}
    else:
        x = a.read_text(encoding="utf-8", errors="replace").splitlines()
        y = b.read_text(encoding="utf-8", errors="replace").splitlines()
        if x == y:
            _maps[rel] = None
        else:
            m: dict[int, int] = {}
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        m[i1 + k + 1] = j1 + k + 1
                elif tag == "replace":
                    for k in range(i2 - i1):
                        m[i1 + k + 1] = j1 + min(k, j2 - j1 - 1) + 1
            _maps[rel] = m
    return _maps[rel]


def by_name(rel: str, name: str):
    token = name.split(".")[-1].split("(")[0].strip()
    f = new_root / rel
    if not token or not token.isidentifier() or not f.is_file():
        return None
    rx = re.compile(r"^\s*(def|class)\s+" + re.escape(token) + r"\b|^\s*" + re.escape(token) + r"\s*[:=]")
    hits = [i + 1 for i, l in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines()) if rx.search(l)]
    return hits[0] if len(hits) == 1 else None


moved = gone = 0
report: list[str] = []


def walk(o, where: str, module: str | None, fname: str, out: list) -> None:
    """In document order: every `line`/`lines` number, as (old, new) into `out`."""
    global moved, gone
    if isinstance(o, dict):
        own = next((o[k] for k in ("path", "entry", "module") if isinstance(o.get(k), str)), None)
        rel = (own or module or "").split("::")[0]
        is_module = isinstance(o.get("path"), str) and o["path"].endswith((".py", ".md", ".c", ".ps1", ".hlsl")) \
            and any(k in o for k in ("key_items", "tunables", "summary", "tagline"))
        for k, v in o.items():
            if k == "line" and isinstance(v, int):
                new = v
                m = line_map(rel) if rel else None
                if m is not None:
                    got = m.get(v) or by_name(rel, o.get("symbol") or o.get("name") or "")
                    if got is None:
                        gone += 1
                        report.append(f"GONE  {fname} {where} {rel}:{v} {o.get('symbol') or o.get('name') or ''}")
                    elif got != v:
                        moved += 1
                        new = got
                out.append((v, new))
            elif k == "lines" and isinstance(v, int):
                new = v
                if is_module and (new_root / o["path"]).is_file() and line_map(o["path"]) is not None:
                    new = len((new_root / o["path"]).read_text(encoding="utf-8", errors="replace").splitlines())
                out.append((v, new))
            elif isinstance(v, (dict, list)):
                walk(v, f"{where}.{k}", o["path"] if is_module else module, fname, out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, f"{where}[{i}]", module, fname, out)


for f in sorted(DATA.rglob("*.json")):
    text = f.read_text(encoding="utf-8")
    nums: list[tuple[int, int]] = []
    walk(json.loads(text), "$", None, f.relative_to(DATA).as_posix(), nums)
    found = list(NUM.finditer(text))
    if len(found) != len(nums) or any(int(m.group(2)) != old for m, (old, _) in zip(found, nums)):
        report.append(f"SKIP  {f.name}: its numbers don't line up with the text ({len(found)} against {len(nums)})")
        continue
    if apply and any(o != n for o, n in nums):
        it = iter(nums)
        f.write_text(NUM.sub(lambda m: f'"{m.group(1)}": {next(it)[1]}', text), encoding="utf-8")
print("\n".join(report))
print(f"moved {moved}, gone {gone}; files changed: {sorted(k for k, v in _maps.items() if v is not None)}")
