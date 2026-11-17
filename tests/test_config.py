from pathlib import Path

import pytest

from maplehelper import config
from maplehelper.combos import COMBOS

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
NAMES = [c.name for c in COMBOS]


def test_shipped_config_is_valid():
    cfg = config.load(DEFAULT_CONFIG, NAMES)
    assert set(cfg.hotkeys) <= set(NAMES)


def test_parses_keys_hotkeys_and_timing(config_data):
    cfg = config.parse(config_data, NAMES)
    assert cfg.keys.jump.name == "alt"
    assert cfg.keys.lucky_seven.name == "shift"
    assert cfg.hotkeys["jump_back_shot"].name == "f5"
    assert cfg.timing.throw_gap == 650
    assert cfg.timing.air_delay == config.Timing().air_delay  # default when not set


def test_empty_skill_means_not_bound(config_data):
    config_data["keys"]["lucky_seven"] = ""
    assert config.parse(config_data, NAMES).keys.lucky_seven is None


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["keys"].update(jump="altt"), "keys.jump: unknown key 'altt'"),
    (lambda d: d["keys"].pop("attack"), "missing ['attack']"),
    (lambda d: d["keys"].update(haste="h"), "unknown action(s) ['haste']"),
    (lambda d: d["hotkeys"].update(back_off="shift"), "already used by keys.lucky_seven"),
    (lambda d: d["hotkeys"].update(back_off="f1"), "already used by hotkeys.jump_throw"),
    (lambda d: d["hotkeys"].update(hop_back="esc"), "already used by control.abort"),
    (lambda d: d["keys"].update(dark_sight="insert"), "unknown action(s) ['dark_sight']"),
    (lambda d: d["hotkeys"].update(panic="f4"), "unknown combo(s) ['panic']"),
    (lambda d: d["hotkeys"].update(fly="f6"), "unknown combo(s) ['fly']"),
    (lambda d: d["hotkeys"].update(back_off=2), "must be a key name in quotes"),
    (lambda d: d["timing"].update(throw_gapp=600), "unknown setting(s) ['throw_gapp']"),
    (lambda d: d["timing"].update(throw_gap=-1), "timing.throw_gap must be"),
    (lambda d: d["timing"].update(throw_gap=True), "timing.throw_gap must be"),
    (lambda d: d.update(game_window_title=""), "game_window_title"),
    (lambda d: d.update(character={"speed": "fast"}), "character.speed must be her SPEED stat"),
    (lambda d: d.update(character={"jump": 0}), "character.jump must be"),
    (lambda d: d.update(character={"jump": True}), "character.jump must be"),
    (lambda d: d.update(character={"luck": 4}), "unknown stat(s) ['luck']"),
])
def test_bad_config_is_explained(config_data, mutate, message):
    mutate(config_data)
    with pytest.raises(config.ConfigError) as err:
        config.parse(config_data, NAMES)
    assert message in str(err.value)


def test_her_stats_default_to_the_measured_ones(config_data, tmp_path):
    assert config.parse(config_data, NAMES).character == config.Character(speed=101, jump=100)  # (his stat window's)
    config_data["character"] = {"speed": 125}  # Haste
    assert config.parse(config_data, NAMES).character == config.Character(speed=125.0, jump=100.0)
    # gamelab's physics reads just this table, before anything else
    path = tmp_path / "config.toml"
    path.write_text("[character]\nspeed = 130\njump = 110\n")
    assert config.character(path) == config.Character(130, 110)
    assert config.character(tmp_path / "nope.toml") == config.Character()


@pytest.mark.parametrize("given", ["hp = 774", "level = 25", "defence = 75", "hp = 774\nlevel = 25"])
def test_her_hp_level_and_def_arent_config_tomls(config_data, tmp_path, given):
    """The user, 2026-10-28: "I thought hp and level will come from perception, please remove them completely from
    config.toml": perception reads them (behavior.bootstrap); a [character] table that gives one is refused, saying
    so, so no stale number lingers there unread. The shipped config.toml has none."""
    path = tmp_path / "config.toml"
    path.write_text(f"[character]\nspeed = 99.2\n{given}\n")
    with pytest.raises(config.ConfigError, match=r"her HP, level and DEF aren't read from config.toml .* delete the "
                                                 r"line"):
        config.character(path)
    import tomllib
    shipped = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text(encoding="utf-8"))
    assert not {"hp", "level", "defence"} & set(shipped["character"])
    assert not any({"hp", "level", "defence"} & set(t.get("stats", {})) for t in shipped.get("characters", {}).values()
                   if isinstance(t, dict))


def test_missing_file_is_explained(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load(tmp_path / "nope.toml", NAMES)
