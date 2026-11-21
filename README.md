# MapleHelper

Three packages, one conda env:
- **[gamelab](gamelab/README.md)**, the bot: it drives the real game with exact key timelines through one elevated key
  player, sees it through one perception service, hunts on its own (perception, localization, motion, attack, control,
  behavior), and measures what happened; with an offline simulator, golden traces and a harness. Its README has how to
  run every command (Use).
- **maplehelper**, the library gamelab imports: `config.toml`'s loader (`config.py`), key names (`keys.py`), Win32
  input (`win32.py`, `mouse_trail.py`), the combo and move scripts with the game facts measured for them (`combos.py`,
  `actions.py`, `game.py`, run by `engine.py`), and the OCR of the pick-up log, the stat window and the pet panel
  (`ocr/`). The one-button combo app it began as (its coach overlay, keyboard hook and key viewer, `python -m
  maplehelper`) was retired on 2026-11-16 (S0); `python -m maplehelper.mouse_trail` is the one entry point left, offline.
- **[gamedata](gamedata/README.md)**, the reader of the game's own data files: item and monster names, monster stats,
  maps, skills, movement physics and animation timing.

## Setup

Windows only.

```bash
conda env create -f environment.yml
conda activate maplehelper
```

Then gamelab's README, Use: `python -m gamelab run` (the agent, from S1: the key player and the perception service as
its children, one UAC prompt), then `python -m gamelab ctl ...`; with no agent, `python -m gamelab player --elevate`
first (the key player, one UAC prompt), then the dev commands.

## config.toml

[config.toml](config.toml) holds her settings, read by gamelab through maplehelper's loader:
- **`[keys]`** must match her in-game Key Config. If she hasn't learned Lucky Seven yet, set it to `""`: stars are then
  thrown with jump + attack.
- **`[timing]`** only changes with her gear. The defaults were measured in game with her claw's regular attack. A jump
  lasts about 530 ms. The star comes out about 530 ms after the attack key. The game ignores jump and attack presses
  until about 730 ms after it. So `key_press + throw_gap` must stay above 730. Jump-Back Shot holds the away arrow from
  `run_up` ms before the jump until `air_delay` ms after it. It then holds the turn arrow `turn_lead` ms before the
  attack and keeps it held through the attack. Quick taps there were sometimes missed by the game: about 6% of shots
  jumped straight up or threw the wrong way. The held pattern went 160 for 160 in testing. A faster claw or a speed
  buff shortens these times. `walk_away` sets how far Back Off walks.
- **`[hotkeys]` and `[control]`** are reserved: none of her keys goes on F1-F4 or F12 and the bot never presses them
  (the combo app that used them was retired; the S3 STOP hotkey takes this slot); Esc (`abort`) is kept out of her keys
  too, and the bot presses it only to close the game's windows.

## What we know about the game

[maplehelper/game.py](maplehelper/game.py) records what was measured and observed in the game:
- **Movement:** walking speed, jump height and length, climbing speed.
- **Combat:** the attack lock, and when a throw actually leaves her hand.
- **Recovery:** chair and potion amounts.
- **Her key bindings and quick-slot items.**
- **Monsters met so far,** and how to read the screen.

[maplehelper/actions.py](maplehelper/actions.py) turns that into reusable moves: walk a distance, jump, climb a rope up or down, pick up loot, stand up, attack, Lucky Seven, potions (sitting on the chair to get HP back went on 2026-10-26: her pet drinks her potions). They're built on the same engine as the combos.

## Testing in the real game

[gamelab](gamelab/README.md) plays combos in the actual game, records it, and checks every jump and throw. Use it after changing a combo or `[timing]`:

```bash
python -m gamelab combo jump_back_shot --runs 4 --chain 8
```

## Tests

```bash
python -m pytest
```

That's about a minute on 8 workers (pytest-xdist), without the tests marked slow: the long feed runs, the tours end to end, the sweeps over many seeds. Before a commit, run them all (about 3 minutes):

```bash
python -m pytest --slow
```

A file or a test named runs in one process, as starting the workers takes longer than most files; `-n 8` spreads it anyway.

**Test data** (from 2026-10-28). Saved game frames too big for git live in `gamelab/lab/testdata/<set>` (git-ignored
like the rest of the lab), their labels in `tests/fixtures`; never in a scratch folder (a cleanup of
`D:/MapleHelper-scratch` deleted the labelled frames tests read there, and those tests skipped without a word).
`tests/testdata.py` lists the sets and finds them: in `GAMELAB_TESTDATA` (a folder, or several separated by `;`) if
set, else in this checkout's `gamelab/lab/testdata`, then, in a git worktree, the main checkout's. A test whose set
isn't there fails, saying which set and where it looked; on a computer without them `GAMELAB_NO_TESTDATA=1` skips those
tests instead, saying the same. And never in the lab's folders the recorders prune to their newest few GB (`lab/recent`,
`lab/lie_detector`, `lab/alarm_clips`): the rolling recorder's clips the 1366x768 HP bars were labelled on went that
way. `tests/test_testdata.py` fails if a test names a scratch folder or one of those. Every run's summary lists the
skips with their reasons (`-rfEs` in `pyproject.toml`). Lost and to be captured again, their tests skipping with
"NEEDS A NEW CAPTURE": those HP-bar clips (609 frames; the 3 left in `lab/shots` still run). `tests/testdata.py` says
what each set is and what its capture would be. (The tests on the first map's and West Rocky Mountain II's data went on
2026-10-31: the bot plays only Tree Dungeon.)

## Adding a combo

Write a function in [maplehelper/combos.py](maplehelper/combos.py) and add it to `COMBOS`; play it in the game with
`python -m gamelab combo <name>`. A combo is a list of steps:

```python
def my_combo(c):
    c.say(f"Hold {c.back.label} to walk away")  # a new step of the recipe
    c.tap(c.back, 400)                           # hold the away-arrow for 400 ms
    c.say(f"{c.throw_label} ×3")
    c.throw(3)
```

`c.front` / `c.back` are the arrows toward / away from the monsters. `c.keys` holds her bindings and `c.t` the timings.
Also available: `c.down`, `c.up`, `c.wait`, `c.jump_attack`, `c.air_throw`. `c.say` adds a step to the combo's recipe
(`Ctx.recipe`, e.g. `Hold ← to walk away`, `Tap → to turn around`, `SHIFT (Lucky Seven) ×2`).
