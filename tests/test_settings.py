"""gamelab.settings: lab/settings.toml as one Features, its reader (`current`: read again when the file changes, the last
good one kept), the agent's look at it (`Watch`: each version that can't be taken told once), its validator, its writer
(`save`: the file's own lines, comments and order kept), the first start's imports (`ensure`) and the map a hunt takes
when none is named (`resolve_map`)."""

import ast
import itertools
import json
import os
import re
import stat
import sys
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import pytest

from gamelab import character, paths, settings
from gamelab.settings import DEFAULT, SettingsError
from gamelab.sim import fakes
from test_sim import _player, model  # noqa: F401 (model: the module's fixture)


def _file(folder: Path, text: str, name: str = "settings.toml") -> Path:
    """`text` as a file, its bytes as given (no line endings translated)."""
    path = folder / name
    path.write_bytes(text.encode("utf-8"))
    return path


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _session(folder: Path, name: str, **record) -> None:
    """A telemetry file whose first line is a session record (record_to's), a log line after it."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [{"t": 1.0, "topic": "session", **record}, {"t": 2.0, "topic": "log", "text": "x"}]
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")


LIVE = {"mode": "live", "physics": {"character": "thief", "class": "thief"}}


# --- the file and its defaults ----------------------------------------------------------------------------------------

def test_the_template_holds_every_setting_once_with_todays_defaults(tmp_path):
    text = settings.template()
    data = tomllib.loads(text)
    assert settings.validate(data) == DEFAULT and data["version"] == settings.VERSION and data["imported"] == {}
    for table, kind in settings.TABLES.items():  # (each key once, in the dataclass's order)
        assert list(data[table]) == [f.name for f in fields(kind)] == list(settings.RULES[table]), table
    assert settings.load(_file(tmp_path, text)) == DEFAULT
    assert settings.load(tmp_path / "none.toml") == DEFAULT  # no file: the defaults
    assert all(len(line) <= 120 for line in text.splitlines())
    # Today's behaviour but where a decision changes it: resume after a Lie Detector (2), the guard on (5), the safety
    # stop paged to the phone too (owner question 61); no map but the last hunt's (8); the alerts as routed today
    assert DEFAULT.hunt == settings.HuntPolicy("", 0, 0, True, 600, 60, "choice", 0, 3, 60)
    from gamelab.agent.session import HuntPolicy as SessionPolicy  # (a session's own defaults the same)
    assert (SessionPolicy(1).focus_losses, SessionPolicy(1).focus_loss_window_s) == (3, 60)
    assert DEFAULT.guard.mode == "on" and DEFAULT.pet == settings.Pet(True, True, False) and DEFAULT.recording.rolling
    assert all(getattr(DEFAULT.checks, f.name) is True for f in fields(settings.Checks))
    assert DEFAULT.alerts.to("lie_detector") == ("pc", "phone", "text") and DEFAULT.alerts.truth_booth == ("phone", "text")
    assert DEFAULT.alerts.lie_detector_gone == ("phone",) and DEFAULT.alerts.safety_stop == ("pc", "phone")
    # ... and the wrong resolution (the owner's answer of 2026-12-01: the client windowed at 1920x1080, or at another
    # size than the game's native 1366x768 that Alt+Enter twice comes back to) a kind of its own, on: the PC's beeps
    # and toast, and the phone
    assert DEFAULT.alerts.resolution == ("pc", "phone")
    # The agent's viewer: the mini-map's page on this computer alone, as the user runs it by hand (owner questions
    # 67, 71)
    assert DEFAULT.agent == settings.AgentSettings("web", "127.0.0.1", 8765)
    lines = text.splitlines()
    assert 'character = ""                     # "": config.toml\'s [characters] default (the thief). Or thief, ' \
           'magician, an id.' in lines
    assert "resume_after_lie_detector = true   # decision 2: on once it's answered (alarm cleared, no Truth Booth)" in lines
    assert '[alerts]                           # channels: "pc" (beeps and a toast), "phone" (Bark), "text" (SMTP)' in lines
    assert ("resolution = [\"pc\", \"phone\"]       # the game's client windowed at 1920x1080, or at another size "
            "than its") in lines


def test_the_templates_shortest_segment_says_what_a_resume_short_of_it_does():
    """[hunt] min_segment_s as the file the agent writes says it: less time left at a resume ends the session with no
    resume and no park of the agent's own, a park wanted, the guard's, unless her retreat got her to a safe place
    (Supervisor._no_resume, owner question 74: test_session's and test_supervisor's no-resume tests), as the README's
    Settings row says. It had said "park and end" (the review of C33)."""
    text = settings.template()
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("min_segment_s = 60 "))
    said = " ".join(line.split("# ", 1)[1] for line in lines[at:at + 2])
    assert said == ("less time left than this at a resume: no resume, the session ends where her retreat left her (a "
                    "park wanted, the guard's, unless she's on a safe place)")
    assert lines[at + 2].startswith("attack = ") and "park and end" not in text


def test_the_templates_head_and_rows_say_when_each_part_is_read_and_what_a_bad_edit_does():
    """The file the person edits says when each part is read (the audit of S1: its head had said the whole file was
    read again whenever it changed and that a change of character relaunched the agent, which nothing does): the
    alerts, the guard's mode, [pet], [checks] window_size_fix and a hunt's policy as they're read again, the guard's
    mode not followed while `run --guard` holds over it (agent.host.GuardOver, until `ctl guard MODE`), and [hunt]
    character and map, [recording] and [agent] at the agent's start, each with a restart, as the README's Settings
    say, perceive's --map and a minimap viewer's reading [hunt] map again at their starts while the agent has none
    (agent.host.SupervisorController.map_id, which agent.children.specs asks at each start: the review of S1W-audit
    found "at the agent's start alone"); what a hand edit that breaks the file does (the owner's answer 4 of
    2026-11-23: paged on the PC whatever [alerts] says, the values read before kept: test_agent_lifecycle; but the
    window fix's switch, agent.care.FixGate's, taken as off, and a start refused on it, `run --restart` keeping the
    agent running: the review of S1X-settings and the audit of S1X found the head saying every value was kept, and
    nothing of a start's refusal beside its advice to restart); [alerts]
    guard naming the agent's own pages it carries (agent.host.PAGE_KIND: its start failed once its controller was
    made, the refusals before it going to the phone alone, agent.main.Agent.page, as the review of S1W-audit found);
    and [hunt] low_hp what a value other than 0 does (the owner's answer 5 of 2026-11-23: kept as it is, said)."""
    from gamelab.agent import host
    text = settings.template()
    lines = text.splitlines()
    head = " ".join(line[2:] for line in lines[:lines.index(f"version = {settings.VERSION}")])
    assert "relaunch" not in text and "again whenever this file changes" in head and "alone" not in head
    assert ("[hunt] character and map, [recording] and [agent] are read at the agent's start: restart it after "
            "changing them (`python -m gamelab run --restart`; one character per process until S7a; perceive's --map, "
            "and a minimap viewer's, read [hunt] map again at their starts while the agent has none)" in head)
    assert "unless `run --guard` set one for that run: then this file's isn't followed until `ctl guard MODE`" in head
    assert head.endswith("Hand edits are fine: one that breaks the file (not TOML, or a value it can't hold) is paged "
                         "on the PC at once while the agent runs, whatever [alerts] says, and the values read before "
                         "are kept until it's mended ([checks] window_size_fix taken as off meanwhile). The agent "
                         "doesn't start on a broken file, and `run --restart` keeps the one running until it's "
                         "mended.")

    def said(key: str) -> str:  # (a key's comment, its lines joined: its own, up to the next that isn't one)
        at = next(i for i, line in enumerate(lines) if line.startswith(f"{key} = "))
        more = list(itertools.takewhile(lambda line: line.startswith(" " * settings.COMMENT_AT + "# "), lines[at + 1:]))
        return " ".join(line.split("# ", 1)[1] for line in [lines[at], *more])
    for key in ("character", "map", "rolling"):
        assert said(key).endswith("restart it after a change"), key
    assert "(`run --map` over it)" in said("map")
    assert said("mode").endswith("`run --guard MODE` holds over it for that run (a change here not followed) until "
                                 "`ctl guard MODE` sets one")
    agent = "[agent]                            # what `run` starts beside perceive and the player (read at its "
    assert agent + "start)" in lines
    assert host.PAGE_KIND == "guard" and said("guard") == (
        "the guard's pushes, and the agent's own: perceive restarting again and again, its control pipe failed, its "
        "start failed once its controller was made, the desktop locked, `ctl stop --quit` or a `run --restart` parking "
        "her first ending it with her not parked, a Lie Detector's pass dialog still up, or not known, 90 s after its "
        "clear, or not known once the agent's own looks at it are spent")
    assert said("hunt_stop") == ("out of darts, out of MP, too strong, HP not read, the Lie Detector's pass dialog "
                                 "seen up as she hunts")  # (the review of S1Z-ld-dialog: both pages left out)
    assert said("low_hp") == (
        "the safety stop. 0: her reserve (her profile's hits of the map's largest touch); 1 or under: a share of her "
        "max HP; over 1: HP. Other than 0 it replaces her reserve (not added to it), turns the too-strong refusal off, "
        "and as a share skips the wait for her max HP (as --low-hp)")


def test_the_imported_table_is_said_written_with_the_file_by_whatever_writes_it_first(tmp_path):
    """[imported] is written once, with the file, by whatever writes it first: the agent's first start (`ensure`), or a
    `ctl guard MODE` or `character use` before it (`save` with no file, the lab's one import with it:
    test_the_first_save_writes_the_template_with_the_imports_first). Its header had said "at the first start" (the
    review of C33, as for the README's)."""
    (tmp_path / "guard_mode.txt").write_text("off", encoding="utf-8")
    got = settings.save({"guard": {"mode": "alert"}}, tmp_path / "settings.toml", log=lambda m: None)
    text = _text(tmp_path / "settings.toml")
    assert got.guard.mode == "alert" and "guard_mode" in tomllib.loads(text)["imported"]
    assert ("[imported]                         # written once, with the file: where the values above came from"
            in text.splitlines()) and "at the first start" not in text


def test_a_file_names_only_what_it_changes(tmp_path):
    got = settings.load(_file(tmp_path, '[hunt]\ncharacter = "magician"\nlow_hp = 0.4\n\n[alerts]\nguard = []\n'))
    assert got == replace(DEFAULT, hunt=replace(DEFAULT.hunt, character="magician", low_hp=0.4),
                          alerts=replace(DEFAULT.alerts, guard=()))


@pytest.mark.parametrize("data, message", [
    ({"hunt": {"mapp": 1}}, "[hunt] has unknown key(s) ['mapp']"),
    ({"hunter": {}}, "unknown table(s) or key(s) ['hunter']"),
    ({"hunt": {"map": "10002073"}}, '[hunt] map must be a map id (e.g. 10002073), or 0 for the last hunt\'s, got "10002073"'),
    ({"hunt": {"map": -1}}, "[hunt] map must be a map id"),
    ({"hunt": {"map": 1.5}}, "[hunt] map must be a map id"),
    ({"hunt": {"minutes": -5}}, "[hunt] minutes must be a number, 0 or more, got -5"),
    ({"hunt": {"low_hp": True}}, "[hunt] low_hp must be a number, 0 or more, got true"),
    ({"hunt": {"lie_detector_wait_s": float("inf")}}, "[hunt] lie_detector_wait_s must be a number"),
    ({"hunt": {"attack": "magic"}}, '[hunt] attack must be one of choice | skill | regular, got "magic"'),
    ({"hunt": {"character": 7}}, "[hunt] character must be text in quotes, got 7"),
    ({"hunt": {"resume_after_lie_detector": 1}}, "[hunt] resume_after_lie_detector must be true or false, got 1"),
    ({"guard": {"mode": "alerting"}}, '[guard] mode must be one of on | alert | off, got "alerting"'),
    ({"alerts": {"guard": ["sms"]}}, '[alerts] guard has ["sms"]: the channels are "pc", "phone", "text"'),
    ({"alerts": {"park": "phone"}}, "[alerts] park must be a list of channels"),
    ({"alerts": {"vitals": ["phone", "phone"]}}, "[alerts] vitals names a channel twice"),
    ({"alerts": {"lie_detector": []}}, "[alerts] lie_detector can't be switched off"),
    ({"alerts": {"truth_booth": []}}, "[alerts] truth_booth can't be switched off"),
    ({"pet": "on"}, '[pet] must be a table, got "on"'),
    ({"checks": {"loot": "yes"}}, '[checks] loot must be true or false, got "yes"'),
    ({"agent": {"viewer": "window"}}, '[agent] viewer must be one of web | minimap | off, got "window"'),
    ({"agent": {"viewer_port": 0}}, "[agent] viewer_port must be a port, 1 to 65535, got 0"),
    ({"agent": {"viewer_port": 8765.0}}, "[agent] viewer_port must be a port"),
    ({"agent": {"viewer_host": 127}}, "[agent] viewer_host must be text in quotes, got 127"),
    ({"hunt": {"focus_losses": 2.5}}, "[hunt] focus_losses must be a whole number, 0 or more, got 2.5"),
    ({"hunt": {"focus_losses": -1}}, "[hunt] focus_losses must be a whole number, 0 or more, got -1"),
    ({"hunt": {"focus_losses": True}}, "[hunt] focus_losses must be a whole number, 0 or more, got true"),
    ({"hunt": {"focus_loss_window_s": -1}}, "[hunt] focus_loss_window_s must be a number over 0, got -1"),
    ({"hunt": {"focus_loss_window_s": 0}}, "[hunt] focus_loss_window_s must be a number over 0, got 0"),
    ({"hunt": {"focus_loss_window_s": "60"}}, '[hunt] focus_loss_window_s must be a number over 0, got "60"'),
    ({"version": 2}, "version must be 1, got 2"),
    ({"imported": {"written": 1}}, "[imported] written must be text"),
    # (a whole number past a float's range, which tomllib reads: math.isfinite's OverflowError had passed `load`, and
    # one past what Python writes, which json and repr refuse: the review of S1X-audit)
    ({"hunt": {"minutes": 10 ** 309}}, "[hunt] minutes is too large: a whole number of 310 digits"),
    ({"hunt": {"low_hp": 10 ** 309}}, "[hunt] low_hp is too large: a whole number of 310 digits"),
    ({"hunt": {"focus_loss_window_s": 10 ** 400}}, "[hunt] focus_loss_window_s is too large: a whole number of 401"),
    ({"hunt": {"focus_losses": 16 ** 4000}}, "[hunt] focus_losses is too large: a whole number of more than 4300 "
                                            "digits"),
    ({"hunt": {"map": -10 ** 400}}, "[hunt] map is too large: a whole number of 401 digits"),
    ({"guard": {"mode": 16 ** 4000}}, "[guard] mode must be one of on | alert | off, got a whole number of more than "
                                      "4300 digits"),
    ({"alerts": {"guard": [16 ** 4000]}}, "[alerts] guard must be a list of channels (\"pc\", \"phone\", \"text\"), "
                                          "got a value holding a whole number of more than 4300 digits"),
])
def test_what_the_file_cant_hold_is_refused_naming_the_table_and_key(data, message):
    with pytest.raises(SettingsError) as e:
        settings.validate(data)
    assert message in str(e.value)


def test_what_isnt_printable_in_a_files_words_is_shown_escaped(tmp_path):
    """A key or a value of the file repeated in load's words (and so in the agent's PC page of it, `run --restart`'s
    refusal, a console) has each character that isn't printable escaped as TOML writes it (SettingsError, `_printable`):
    run G found a key of [imported] holding a NUL (TOML's "\\u0000") repeated as it was, the PC page's toast never
    shown (its command line can't hold one). DEL, a C1 control and a line separator, which JSON writes as they are,
    escaped too; the rest of the words as they were, and escaped words read the same escaped again."""
    f = _file(tmp_path, '[imported]\n"a\\u0000b" = 1\n')
    with pytest.raises(SettingsError) as e:
        settings.load(f)
    assert str(e.value) == f"{f}: [imported] a\\u0000b must be text (where a value came from), got 1"
    _file(tmp_path, '[guard]\nmode = "on\\u007f\\u0085\\u2028\\u0000"\n')
    with pytest.raises(SettingsError) as e:
        settings.load(f)
    assert str(e.value) == f'{f}: [guard] mode must be one of on | alert | off, got "on\\u007f\\u0085\\u2028\\u0000"'
    assert str(SettingsError(str(e.value))) == str(e.value) and str(e.value).isprintable()
    # (a language tag, a format character past U+FFFF, escaped; an accent and a curly quote, printable, as they are)
    assert settings._printable("x\U000e0001\u00e9\u2019") == "x\\U000e0001\u00e9\u2019"


def test_a_bad_file_says_which_and_why(tmp_path):
    with pytest.raises(SettingsError, match=re.escape(f"{tmp_path / 'settings.toml'}: [guard] mode must be one of")):
        settings.load(_file(tmp_path, '[guard]\nmode = "of"\n'))
    with pytest.raises(SettingsError, match="not TOML"):
        settings.load(_file(tmp_path, "[hunt\n"))
    (tmp_path / "settings.toml").write_bytes(b'[hunt]\ncharacter = "\xff"\n')
    with pytest.raises(SettingsError, match="not UTF-8"):
        settings.load(tmp_path / "settings.toml")


# Hand edits whose reading raised past `load` and `save`, not as a SettingsError (the review of S1X-audit), each with
# the start of what's wrong in load's words: a whole number past a float's range (math.isfinite's OverflowError), one
# past what Python reads (4,300 digits: int's ValueError, which tomllib lets out) or writes (taken in hex, its words
# failing its readers), a value nested too deep or a key of too many parts (RecursionError).
RAISED = {
    "past a float's range": ("[hunt]\nminutes = 1" + "0" * 309 + "\n",
                             "[hunt] minutes is too large: a whole number of 310 digits"),
    "past 4,300 digits": ("[hunt]\nminutes = " + "1" * 5000 + "\n",
                          "not TOML (Exceeds the limit (4300 digits) for integer string conversion: value has 5000 "
                          "digits)"),
    "past 4,300 digits in hex": ("[hunt]\nfocus_losses = 0x" + "f" * 4000 + "\n",
                                 "[hunt] focus_losses is too large: a whole number of more than 4300 digits"),
    "past 4,300 digits in hex as a mode": ("[guard]\nmode = 0x" + "f" * 4000 + "\n",
                                           "[guard] mode must be one of on | alert | off, got a whole number of more "
                                           "than 4300 digits"),
    "nested too deep": ("[guard]\nmode = " + "[" * 600 + "\n",
                        "not TOML (nested too deep to read: maximum recursion depth exceeded"),
    "a key of too many parts": (".".join(["a"] * (sys.getrecursionlimit() + 1)) + " = 1\n",
                                "not TOML (nested too deep to read: TOML key has more than the allowed"),
}


def test_the_words_for_a_value_nested_too_deep_or_a_number_past_4300_digits_name_no_place(tmp_path):
    """What the texts that tell of load's words say (agent.main's `_settings_broken` and `_settings_look`, Trouble, the
    README's Settings): the line and column where TOML gives them, the table and key of a value it can't hold, neither
    for a value nested too deep or a whole number past 4,300 digits, which tomllib reads with no place of its own. Run
    G found those texts saying the words always name one or the other: these two edits' words name neither, and say
    what's wrong, as the texts have it now."""
    words = {"past 4,300 digits": "not TOML (Exceeds the limit (4300 digits) for integer string conversion: value has "
                                  "5000 digits)",
             "nested too deep": "not TOML (nested too deep to read: maximum recursion depth exceeded"}
    for edit, wrong in words.items():
        f = _file(tmp_path, RAISED[edit][0])
        with pytest.raises(SettingsError) as e:
            settings.load(f)
        why = str(e.value).removeprefix(f"{f}: ")
        assert why.startswith(wrong) and "line" not in why and "column" not in why and "[" not in why, (edit, why)


@pytest.mark.parametrize("edit", list(RAISED))
def test_a_hand_edit_whose_reading_raised_is_a_settings_error_the_last_good_values_kept(tmp_path, edit):
    """Whatever reading lab/settings.toml raises is a SettingsError and nothing else (`_parsed`: tomllib's own errors
    and what it lets out; `_held`: a whole number past a float's range; `_shown`: one past what Python writes said by
    its size). The review of S1X-audit found three hand edits (a stuck key, a pasted number) raising OverflowError,
    ValueError or RecursionError past `load`: `current` kept no last good values, every reader failed at every read
    (the guard set off read on and parked her), the agent's look paged nothing (Watch), `run --restart` died on a
    traceback, and `save` (`ctl guard`) raised past its refusal. Now `current` keeps the settings read before, says it
    once, the agent's look is told that version once, `load` names the file and what's wrong, and `save` refuses,
    nothing written."""
    text, what = RAISED[edit]
    good = '[guard]\nmode = "off"\n'
    f, said = _file(tmp_path, good), []
    watch = settings.Watch(f)
    assert settings.current(f, said.append).guard.mode == "off" and watch.look() is None
    _file(tmp_path, text)
    assert settings.current(f, said.append).guard.mode == "off"  # (the settings read before)
    assert settings.current(f, said.append).guard.mode == "off" and len(said) == 1  # (said once a version)
    assert said[0].startswith(f"{f}: {what}") and said[0].endswith(": the settings read before kept")
    told = watch.look()
    assert told.why == said[0].removesuffix(": the settings read before kept")
    assert told.kept == "the settings read before" and watch.look() is None
    with pytest.raises(SettingsError) as e:
        settings.load(f)
    assert str(e.value) == told.why
    with pytest.raises(SettingsError) as e:
        settings.save({"guard": {"mode": "alert"}}, f)
    assert str(e.value) == f"{told.why}: nothing written (mend it by hand first)" and _text(f) == text


def test_the_settings_module_imports_the_standard_library_and_paths_alone():
    """Every layer may read it, and nothing outside sim.baseline.PACKAGES may come into a run (tests/test_baseline.py):
    no TOML writer of a package's."""
    tree = ast.parse(Path(settings.__file__).read_text(encoding="utf-8"))
    absolute, relative = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            absolute |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                relative |= {(node.module, a.name) for a in node.names}
            else:
                absolute.add(node.module.split(".")[0])
    assert absolute <= set(sys.stdlib_module_names), absolute - set(sys.stdlib_module_names)
    assert relative == {(None, "paths")}


# --- reading: current -------------------------------------------------------------------------------------------------

def test_current_reads_a_file_again_when_it_changes_and_keeps_the_last_good_one(tmp_path):
    f = tmp_path / "settings.toml"
    said = []
    assert settings.current(f, said.append) is DEFAULT  # none: the defaults
    f.write_bytes(b'[guard]\nmode = "off"\n')
    first = settings.current(f, said.append)
    assert first.guard.mode == "off" and settings.current(f, said.append) is first  # unchanged: not read again
    f.write_bytes(b'[guard]\nmode = "alert"\n')
    assert settings.current(f, said.append).guard.mode == "alert"
    f.write_bytes(b'[guard]\nmode = "of"\n')  # gone bad: said once, the last good kept
    assert settings.current(f, said.append).guard.mode == "alert" == settings.current(f, said.append).guard.mode
    assert said == [f"{f}: [guard] mode must be one of on | alert | off, got \"of\": the settings read before kept"]
    f.write_bytes(b'[guard]\nmode = "on"\n')  # (the same size: its modification time tells)
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    assert settings.current(f, said.append).guard.mode == "on"
    f.unlink()
    assert settings.current(f, said.append) is DEFAULT and len(said) == 1
    never = _file(tmp_path, "not toml", "never.toml")  # bad from the first read: the defaults
    assert settings.current(never, said.append) is DEFAULT and said[-1].endswith(": the defaults kept")


def _version(f: Path, text: str, n: int) -> Path:
    """`text` as `f`'s version `n`, its modification time set n s on from the others' (two saves of one size within one
    tick of the file system's clock read as one version)."""
    f.write_bytes(text.encode("utf-8"))
    ns = 1_700_000_000_000_000_000 + n * 1_000_000_000
    os.utime(f, ns=(ns, ns))
    return f


def test_a_watch_tells_each_version_that_cant_be_taken_once_whichever_reader_reads_it_first(tmp_path, capsys):
    """The owner's answer 4 of 2026-11-23 ("I would do C": the last good values kept as now, plus a PC alert as soon as
    the file breaks): the agent's look at the file (Watch, its main loop's every KEEP_S, which pages it on the PC:
    test_agent_lifecycle) tells a version that can't be taken once, with what's wrong (the line and column where TOML
    gives them, the table and key of a value it can't hold) and what every reader keeps meanwhile (`current`'s last
    good), whichever reader read that version first: a look again, or a reader's read, tells nothing more; another bad
    version, the same text saved again among them, tells its own; the file taken again (mended, or gone: the
    defaults), MENDED once, and a bad version after it was gone keeping the defaults, as after none was taken (the
    review of S1X-settings found that branch untried). What `current` says of a version the look reads first is the
    look's to tell (nothing on stderr); a reader that reads one first says it once through its own log as before (a
    dev command's: on its console, stderr)."""
    f = _version(tmp_path / "settings.toml", '[guard]\nmode = "off"\n\n[pet]\ncare = true\n', 1)
    watch, said = settings.Watch(f), []
    assert watch.look() is None and settings.current(f, said.append).guard.mode == "off"
    _version(f, '[guard]\nmode = "off"\n\n[pet]\ncare = True\n', 2)  # (a hand edit's Python capital: not TOML)
    told = watch.look()
    assert (told.why, told.kept) == (f"{f}: not TOML (Invalid value (at line 5, column 8))", "the settings read before")
    assert watch.look() is None and settings.current(f, said.append).pet.care is True and said == []  # (once)
    # Another bad version, a reader's read first (said through its log): the look tells it all the same, once
    _version(f, '[guard]\nmode = "of"\n', 3)
    assert settings.current(f, said.append).guard.mode == "off"
    why = f"{f}: [guard] mode must be one of on | alert | off, got \"of\""
    assert said == [f"{why}: the settings read before kept"]
    told = watch.look()
    assert (told.why, told.kept) == (why, "the settings read before") and watch.look() is None
    _version(f, '[guard]\nmode = "of"\n', 4)  # (the same text saved again: another version)
    again = watch.look()
    assert again.why == why and again != told and watch.look() is None and len(said) == 1
    _version(f, '[guard]\nmode = "alert"\n', 5)  # mended
    assert watch.look() is settings.MENDED and watch.look() is None and settings.current(f).guard.mode == "alert"
    # Bad from its first read: the defaults kept, and still the defaults for the bad versions after it; gone, the
    # defaults taken
    never = _version(tmp_path / "never.toml", "not toml", 6)
    watch = settings.Watch(never)
    assert watch.look().kept == "the defaults" and watch.look() is None
    _version(never, "[guard]\nmode = 1\n", 7)
    assert watch.look().kept == "the defaults" and settings.current(never) is DEFAULT
    never.unlink()
    assert watch.look() is settings.MENDED and watch.look() is None and settings.current(never) is DEFAULT
    # ... and bad again once it's gone: the defaults kept, what's read since it went (not "the settings read before")
    _version(never, '[pet]\ncare = "yes"\n', 8)
    told = watch.look()
    assert (told.why, told.kept) == (f'{never}: [pet] care must be true or false, got "yes"', "the defaults")
    assert settings.current(never) is DEFAULT and watch.look() is None
    assert capsys.readouterr().err == ""
    # A dev command's read (no log): said on its console, once a version
    _version(f, "[guard]\nmode = on\n", 9)
    assert settings.current(f).guard.mode == "alert" and settings.current(f).guard.mode == "alert"
    assert capsys.readouterr().err == (f"settings: {f}: not TOML (Invalid value (at line 2, column 8)): the settings "
                                       "read before kept\n")


def test_the_readers_file_is_paths_settings_at_the_call(tmp_path, monkeypatch):
    """No read as gamelab.settings is imported: the readers ask for paths.SETTINGS when they read, which conftest has
    made the test's own (and a simulated run its own: test_a_simulated_run_reads_its_own_settings)."""
    assert paths.SETTINGS == tmp_path / "settings.toml"
    assert settings.current() is DEFAULT and character.active_id() == "thief"
    settings.save({"hunt": {"character": "magician"}}, log=lambda m: None)
    assert settings.current().hunt.character == "magician" and settings.load().hunt.character == "magician"
    # Who plays: GAMELAB_FIXED_STATS (the tests', goldens' and harness's) ahead of any read of the settings
    assert character.active_id() == "thief" and character.active_id({}) == "magician"
    assert character.how_chosen({}) == "lab/settings.toml [hunt] character (`gamelab character use`)"
    assert character.active_id({character.ENV: "thief"}) == "thief"


def test_a_simulated_run_reads_its_own_settings(model, tmp_path, monkeypatch):
    """fakes.patched points paths.SETTINGS at the run's own folder, wherever a test pointed it: no file there, so the
    defaults, whatever another file says; put back on the way out."""
    clock, w, player, _ = _player(model)
    elsewhere = _file(tmp_path, '[hunt]\ncharacter = "magician"\n', "elsewhere.toml")
    monkeypatch.setattr(paths, "SETTINGS", elsewhere)
    assert settings.current().hunt.character == "magician"
    run = tmp_path / "run"
    with fakes.patched(clock, player, run):
        assert paths.SETTINGS == run / "settings.toml" and settings.current() is DEFAULT
    assert paths.SETTINGS == elsewhere


# --- writing: save ----------------------------------------------------------------------------------------------------

def test_a_change_rewrites_its_values_alone_comments_and_order_kept(tmp_path):
    f = _file(tmp_path, '# mine\nversion = 1\n\n[hunt]\nminutes = 20   # a hand comment\n  character = "thief" # indented\n'
                        'map = 0\n\n# the pet\n[pet]\ncare = false\n')
    got = settings.save({"hunt": {"character": "magician", "map": 10002073}, "pet": {"care": True}}, f)
    assert (got.hunt.character, got.hunt.map, got.hunt.minutes, got.pet.care) == ("magician", 10002073, 20, True)
    assert _text(f) == ('# mine\nversion = 1\n\n[hunt]\nminutes = 20   # a hand comment\n  character = "magician" # '
                        'indented\nmap = 10002073\n\n# the pet\n[pet]\ncare = true\n')
    assert settings.current(f) == got  # (what it wrote is what the readers have)


def test_a_comment_keeps_its_column_where_the_new_value_leaves_room(tmp_path):
    f = _file(tmp_path, settings.template())
    before = _text(f).splitlines()
    settings.save({"hunt": {"character": "magician", "map": 10002073}, "alerts": {"safety_stop": ("pc",)}}, f)
    after = _text(f).splitlines()
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(before) == len(after) and [b for _, b in changed] == [
        'character = "magician"             # "": config.toml\'s [characters] default (the thief). Or thief, magician, an id.',
        "map = 10002073                     # 0: the last hunt's map (decision 8). Or a map id, e.g. 10002073. Read at",
        'safety_stop = ["pc"]               # until S1 "pc" alone']
    long = "x" * 40
    settings.save({"hunt": {"character": long}}, f)
    assert f'character = "{long}" # "": config.toml\'s' in _text(f)  # (no room: one space)


def test_a_missing_key_or_table_is_added(tmp_path):
    f = _file(tmp_path, '[hunt]\ncharacter = "thief"  # mine\nlow_hp = 0                         # the safety stop\n'
                        '                                   # ... more of its comment\n\n# the next\n[checks]\nloot = true\n')
    settings.save({"hunt": {"map": 5}, "guard": {"mode": "off"}, "checks": {"chat_box": False}}, f)
    assert _text(f) == ('[hunt]\ncharacter = "thief"  # mine\nlow_hp = 0                         # the safety stop\n'
                        '                                   # ... more of its comment\nmap = 5\n\n# the next\n[checks]\n'
                        'loot = true\nchat_box = false\n\n[guard]\nmode = "off"\n')
    g = _file(tmp_path, '[hunt]\ncharacter = "thief"', "g.toml")  # (no line ending at its end)
    settings.save({"hunt": {"map": 5}}, g)
    assert _text(g) == '[hunt]\ncharacter = "thief"\nmap = 5\n'


def test_a_value_over_several_lines_is_refused_and_nothing_written(tmp_path):
    f = _file(tmp_path, '[alerts]\nlie_detector = [\n  "pc",\n  "phone",\n]\n')
    before = f.read_bytes()
    with pytest.raises(SettingsError, match=r"\[alerts\] lie_detector's value goes on past its line: nothing written"):
        settings.save({"alerts": {"lie_detector": ["pc"]}}, f)
    assert f.read_bytes() == before
    settings.save({"alerts": {"guard": []}}, f)  # (another key of its table: under the header, the list left whole)
    assert _text(f) == '[alerts]\nguard = []\nlie_detector = [\n  "pc",\n  "phone",\n]\n'
    assert settings.load(f).alerts == replace(DEFAULT.alerts, lie_detector=("pc", "phone"), guard=())


@pytest.mark.parametrize("change, message", [
    ({"hunt": {"mapp": 5}}, "[hunt] has unknown key(s) ['mapp']"),
    ({"hunt": {"map": "x"}}, "[hunt] map must be a map id"),
    ({"alerts": {"lie_detector": []}}, "[alerts] lie_detector can't be switched off"),
    ({"hunter": {"x": 1}}, "unknown table(s) or key(s) ['hunter']"),
    ({"version": 2}, "changes are {table: {key: value}}"),
])
def test_a_change_that_doesnt_validate_writes_nothing(tmp_path, change, message):
    f = _file(tmp_path, settings.template())
    before = f.read_bytes()
    with pytest.raises(SettingsError) as e:
        settings.save(change, f)
    assert message in str(e.value) and f.read_bytes() == before


def test_a_file_that_doesnt_validate_takes_no_change(tmp_path):
    f = _file(tmp_path, '[hunt]\nmap = "x"\n')
    with pytest.raises(SettingsError, match=r'\[hunt\] map must be a map id .*: nothing written \(mend it by hand first\)'):
        settings.save({"pet": {"care": False}}, f)
    assert _text(f) == '[hunt]\nmap = "x"\n'


def test_nothing_is_written_unless_it_reads_back_as_asked(tmp_path, monkeypatch):
    f = _file(tmp_path, 'version = 1\nhunt.character = "thief"\n')  # (a dotted key: no [hunt] header to patch under)
    assert settings.load(f).hunt.character == "thief"
    with pytest.raises(SettingsError, match="the change wouldn't read back as asked: nothing written"):
        settings.save({"hunt": {"map": 5}}, f)
    assert _text(f) == 'version = 1\nhunt.character = "thief"\n'
    g = _file(tmp_path, settings.template(), "g.toml")
    before = g.read_bytes()
    real = settings._literal
    monkeypatch.setattr(settings, "_literal", lambda v: real(v + " ") if isinstance(v, str) else real(v))
    with pytest.raises(SettingsError, match="wouldn't read back as asked"):
        settings.save({"hunt": {"character": "magician"}}, g)
    assert g.read_bytes() == before


def test_a_value_already_as_asked_isnt_rewritten(tmp_path):
    f = _file(tmp_path, "[hunt]\ncharacter = 'thief'   # a literal string\n")
    st = f.stat()
    assert settings.save({"hunt": {"character": "thief"}}, f).hunt.character == "thief"
    assert _text(f) == "[hunt]\ncharacter = 'thief'   # a literal string\n" and f.stat().st_mtime_ns == st.st_mtime_ns


def test_its_line_endings_and_a_bom_stay(tmp_path):
    f = tmp_path / "settings.toml"
    f.write_bytes(b"\xef\xbb\xbf" + settings.template().replace("\n", "\r\n").encode("utf-8"))
    assert settings.load(f) == DEFAULT  # (a BOM is no part of it)
    got = settings.save({"guard": {"mode": "off"}, "hunt": {"minutes": 30.5}, "imported": {"note": "by hand"}}, f)
    raw = f.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\r\n") == raw.count(b"\n") == settings.template().count(
        "\n") + 1
    assert got.guard.mode == "off" and got.hunt.minutes == 30.5 and settings.load(f) == got


def test_text_round_trips_whatever_it_holds(tmp_path):
    f = _file(tmp_path, "[hunt]\n")
    odd = 'a "quoted" \\ back\tslash \u00e9 \x7f \u2028 \U0001f600'
    settings.save({"hunt": {"character": odd}}, f)
    assert settings.load(f).hunt.character == odd


@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses to replace a read-only file")
def test_a_file_that_cant_be_written_is_refused_as_a_change_is(tmp_path, monkeypatch, capsys):
    """The review of C19: a settings file Windows wouldn't replace (read-only) came out of `save` as PermissionError,
    and `gamelab character use` ended in a traceback. It's a SettingsError like the other refusals now: the file as it
    was, no file of its own left, and the command's "error: ..." (exit 2)."""
    from gamelab import __main__ as cli
    monkeypatch.setattr(settings, "WRITE_RETRY_S", 0.0)  # (refused at once, not tried again for half a second)
    f = paths.SETTINGS  # (the test's own: conftest)
    f.write_text(settings.template(), encoding="utf-8")
    before = f.read_bytes()
    os.chmod(f, stat.S_IREAD)
    try:
        with pytest.raises(SettingsError, match=r"can't be written \(PermissionError: .*\): nothing written$"):
            settings.save({"hunt": {"character": "magician"}})
        assert cli.main(["character", "use", "magician"]) == 2
    finally:
        os.chmod(f, stat.S_IREAD | stat.S_IWRITE)
    said = capsys.readouterr().out
    assert said.startswith(f"error: {f} can't be written (PermissionError: ") and said.endswith("nothing written\n")
    assert f.read_bytes() == before and not list(tmp_path.glob("settings.toml.*.tmp"))


# --- the first start: ensure ------------------------------------------------------------------------------------------

def test_the_first_start_imports_the_old_switches_once(tmp_path):
    lab = tmp_path / "lab"
    lab.mkdir()
    (lab / "guard_mode.txt").write_text("alert", encoding="utf-8")
    (lab / "character.json").write_text(json.dumps({"character": "magician"}), encoding="utf-8")
    _session(lab / "telemetry", "20261105-191441-tour.jsonl", map=10002073, command="tour", **LIVE)
    _session(lab / "telemetry", "20261106-153132-pet.jsonl", map=10000012, command="pet", **LIVE)
    said = []
    f = lab / "settings.toml"
    got = settings.ensure(f, log=said.append)
    assert got == replace(DEFAULT, hunt=replace(DEFAULT.hunt, character="magician"))  # (alert: on; the map stays 0)
    # (said once the file is written, and true as it's said, the review of C19: no guard reads the old file since the
    # pet host went, the agent's goes by [guard] mode, the review of C28)
    assert said[0] == ("lab/guard_mode.txt (alert) imported as [guard] mode on (decision 5: no alert-only phase); "
                       "no guard reads lab/guard_mode.txt any more: [guard] mode is the switch (`ctl guard`)")
    assert said[1].startswith(f"{f} written with the defaults: lab/guard_mode.txt: alert (") and len(said) == 2
    notes = tomllib.loads(_text(f))["imported"]
    assert notes["guard_mode"].startswith("lab/guard_mode.txt: alert (")
    assert notes["guard_mode"].endswith("): [guard] mode on, decision 5 (no alert-only phase)")
    assert re.fullmatch(r"lab/character\.json: magician \(\d{4}-\d\d-\d\d \d\d:\d\d\): \[hunt\] character",
                        notes["character"])
    assert notes["last_hunt"] == ("lab/telemetry/20261105-191441-tour.jsonl: thief on map 10002073 ([hunt] map 0 hunts "
                                  "the last hunt's map)")
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", notes["written"])
    assert _text(f).startswith(settings.template(got).split("[imported]")[0])  # (the template, its values imported)
    # Once: a later start takes the file as it is, imports nothing and says nothing
    (lab / "guard_mode.txt").write_text("off", encoding="utf-8")
    before = f.read_bytes()
    assert settings.ensure(f, log=said.append) == got and f.read_bytes() == before and len(said) == 2
    # ... and a bad one stops it, saying why (the agent doesn't start: settings.ensure at `gamelab run`'s start)
    f.write_bytes(b'[hunt]\nattack = "magic"\n')
    with pytest.raises(SettingsError, match=r"\[hunt\] attack must be one of"):
        settings.ensure(f, log=said.append)


@pytest.mark.parametrize("switch, mode, said", [
    ("off", "off", False), ("off\r\n", "off", False), ("alert\n", "on", True), ("ALERT", "on", True),
    ("bogus", "on", False), (None, "on", False),
])
def test_the_guards_old_switch_off_is_off_and_anything_else_on(tmp_path, switch, mode, said):
    if switch is not None:
        (tmp_path / "guard_mode.txt").write_bytes(switch.encode())
    log = []
    assert settings.ensure(tmp_path / "settings.toml", log=log.append).guard.mode == mode
    assert any("(alert) imported as [guard] mode on" in m for m in log) == said
    assert ("guard_mode" in tomllib.loads(_text(tmp_path / "settings.toml"))["imported"]) == (switch is not None)


def test_who_played_last_and_where_are_noted_not_set(tmp_path):
    """The last hunt's character and map go into [imported] as notes: [hunt] character is lab/character.json's choice
    alone (none here: config.toml's default), and [hunt] map stays 0, the last hunt's at each start (decision 8)."""
    _session(tmp_path / "telemetry", "20261105-191441-tour.jsonl", map=10002073, command="tour",
             mode="live", physics={"character": "magician"})
    got = settings.ensure(tmp_path / "settings.toml", log=lambda m: None)
    assert got.hunt == DEFAULT.hunt and got.guard.mode == "on"
    notes = tomllib.loads(_text(tmp_path / "settings.toml"))["imported"]
    assert set(notes) == {"written", "last_hunt"} and notes["last_hunt"].startswith(
        "lab/telemetry/20261105-191441-tour.jsonl: magician on map 10002073")
    assert settings.resolve_map(got, tmp_path) == 10002073


def test_the_first_save_writes_the_template_with_the_imports_first(tmp_path):
    (tmp_path / "guard_mode.txt").write_text("off", encoding="utf-8")
    said = []
    got = settings.save({"hunt": {"character": "magician"}}, tmp_path / "settings.toml", log=said.append)
    assert (got.hunt.character, got.guard.mode) == ("magician", "off") and len(said) == 1
    text = _text(tmp_path / "settings.toml")
    assert text.startswith(settings._HEAD[0]) and 'character = "magician"             # "": ' in text
    assert "guard_mode" in tomllib.loads(text)["imported"]


def test_a_first_write_refused_says_no_import(tmp_path, monkeypatch):
    """The review of C19: ensure's first write refused (a lab folder that can't be written) is a SettingsError too,
    `character use`'s first save with it, and the imports aren't said, as no file took them; a file another start
    wrote meanwhile is taken as it is, nothing said either."""
    (tmp_path / "guard_mode.txt").write_text("alert", encoding="utf-8")
    f, said = tmp_path / "settings.toml", []

    def refused(path, data, over=True):
        raise PermissionError(13, "Access is denied", str(path))
    monkeypatch.setattr(settings, "_write", refused)
    with pytest.raises(SettingsError, match=r"toml can't be written \(PermissionError: .*\): nothing written$"):
        settings.ensure(f, log=said.append)
    with pytest.raises(SettingsError, match="can't be written"):
        settings.save({"hunt": {"character": "magician"}}, f, log=said.append)
    assert said == [] and not f.exists()

    def raced(path, data, over=True):  # (another start's file there first: os.rename refused)
        path.write_text('[guard]\nmode = "off"\n', encoding="utf-8")
        raise FileExistsError(17, "Cannot create a file when that file already exists", str(path))
    monkeypatch.setattr(settings, "_write", raced)
    assert settings.ensure(f, log=said.append).guard.mode == "off" and said == []


# --- the map a hunt takes ---------------------------------------------------------------------------------------------

def test_the_map_is_the_setting_then_the_last_hunts_then_the_services_else_none(tmp_path):
    lab = tmp_path
    assert settings.map_source(DEFAULT, lab) == (None, "none: [hunt] map is 0, no hunt is recorded and no perception "
                                                       "service names one (set [hunt] map, then restart the agent)")
    # (owner question 62; [hunt] map read at the agent's start alone: owner question 56)
    # The perception service's map only when its start map was named: a `perceive` with no --map (the agent's, with
    # no map resolved) looks at its own default, never a map to fall back on (owner question 62), nor one of a file
    # from before it said so.
    for unnamed in ({"map_named": False}, {}):
        (lab / "perceive.json").write_text(json.dumps({"pid": 1, "map": 10000012, **unnamed}), encoding="utf-8")
        assert settings.map_source(DEFAULT, lab)[0] is None
    (lab / "perceive.json").write_text(json.dumps({"pid": 1, "map": 10000012, "map_named": True}), encoding="utf-8")
    assert settings.map_source(DEFAULT, lab) == (10000012, "the perception service's (lab/perceive.json)")
    tele = lab / "telemetry"
    _session(tele, "20261104-000000-hunt-kill.jsonl", map=3, command="hunt-kill", **LIVE)
    _session(tele, "20261105-191441-tour.jsonl", map=10002073, command="tour", **LIVE)
    _session(tele, "20261106-080824-perceive.jsonl", map=1, command="perceive", mode="watch")  # (not a hunt)
    _session(tele, "20261106-153132-pet.jsonl", map=2, command="pet", **LIVE)
    _session(tele, "20261107-010101-player.jsonl", command="player", mode="live")
    _session(tele, "20261108-000000-nav.jsonl", map=4, command="nav", mode="sim")  # (not live)
    (tele / "20261109-000000-tour.jsonl").write_text("not json\n", encoding="utf-8")  # (unreadable: passed over)
    _session(tele, "20261109-000001-tour.jsonl", map=0, command="tour", **LIVE)  # (no map)
    assert settings.map_source(DEFAULT, lab) == (10002073, "the last hunt's (lab/telemetry/20261105-191441-tour.jsonl)")
    _session(tele, "20261110-000000-nav-park-part2.jsonl", map=5, command="nav-park", continues="x", part=2, **LIVE)
    assert settings.resolve_map(DEFAULT, lab) == 5 and settings.last_hunt(lab)[0]["command"] == "nav-park"
    assert settings.resolve_map(DEFAULT) == 5  # (the lab: the settings file's folder, conftest's here)
    assert settings.map_source(replace(DEFAULT, hunt=replace(DEFAULT.hunt, map=10000012)), lab) == (10000012,
                                                                                                    "[hunt] map")
