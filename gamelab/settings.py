"""gamelab's switches: lab/settings.toml (paths.SETTINGS), read into one frozen Features and written back a value at a
time, the file's own lines, comments and order kept (S1's settings).

What goes in: the hunt policy ([hunt]: who plays, the map, how long, the resume after a Lie Detector and how long it's
waited for, the shortest segment, the attack mix, the safety stop, how often the game may be sent behind while she
hunts before the hunt ends: the owner's answer 2 of 2026-11-19), her pet's care ([pet]), the guard's mode ([guard]),
each alert's channels ([alerts]), the rolling recording ([recording]), the hunt's checks ([checks]) and the viewer the
agent starts beside perceive and the player ([agent]: owner question 71). What stays where
it is: config.toml (her keys, timing, stats and [characters]: maplehelper.config), the secrets (lab/bark.json,
smtp.json), the lab's state and what's learned, and the GAMELAB_* switches; GAMELAB_CHARACTER still names who plays
ahead of [hunt] character (gamelab.character.active_id). The defaults (DEFAULT, the template's values) are today's
behaviour wherever no decision of 2026-11-16 changes it, so a hunt with the defaults is the hunt of today.

- `load` reads a file (none: DEFAULT) and `validate` checks what it holds: unknown tables and keys, wrong types and
  values out of their sets are refused (SettingsError, naming the table and key, as maplehelper.config's ConfigError),
  a whole number past a float's range too (`_held`); whatever reading a file raises is a SettingsError and nothing
  else (`_parsed`: a value nested too deep, a whole number past 4,300 digits), `save`'s reads as `load`'s. A
  SettingsError's words hold no character that isn't printable: each is escaped (`_printable`, a NUL as \\u0000).
- `current` is the readers': a file's last good Features, read again whenever its size or modification time changes (as
  control.alarm.AlarmKeys reads lab/alarm_keys.json); a file gone bad is said once and its last good Features kept
  (none yet: DEFAULT). `Watch` is the agent's look at it (agent.main, every KEEP_S): each version that can't be taken
  told once, whichever reader read it first (the agent pages it on the PC: the owner's answer 4 of 2026-11-23), and
  its mending. This module reads nothing as it's imported; motion.physics resolves who plays at its import
  (character.active), which reads [hunt] character only when neither GAMELAB_CHARACTER nor GAMELAB_FIXED_STATS is
  set: the tests set the latter before gamelab is imported (tests/conftest.py), so none of theirs reads the live lab's;
  the goldens and the harness run their scenarios in a child they restart with it, the process that launches it
  reading the live lab's [hunt] character as it imports physics, to no effect (sim.golden's main before its restart,
  sim.harness at its import); and tests/conftest.py and the simulator's fakes.patched move paths.SETTINGS for the reads
  after it (`python -m gamelab sim`, which sets neither, reads the live lab's [hunt] character as its scenarios import
  physics).
- `save(changes)` patches the file's own lines (no TOML writer is installed, and one outside sim.baseline.PACKAGES
  would fail tests/test_baseline.py): each value changed where it is, its line's indent and comment kept; a key or a
  table that's missing added; a value over several lines refused. Nothing is written unless the file and the change
  validate and what it would write reads back as asked, and the file is put in place whole (os.replace).
- `ensure`, at `python -m gamelab run`'s start and before a first `save`: the file as it is, or, with none, the template
  written once with what the lab's old switch files say (lab/guard_mode.txt: off is off, alert is on and said, as
  decision 5 has no alert-only phase; lab/character.json's choice is [hunt] character), and in [imported] where those
  came from and the last hunt's map and character. [hunt] map stays 0: the last hunt's map (decision 8), which
  `resolve_map` finds at each start.

It imports the standard library and paths alone, so every layer may read it (tests/test_architecture.py: SHARED).
"""

import json
import math
import os
import re
import sys
import threading
import time
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

from . import paths

VERSION = 1
GUARD_MODES = ("on", "alert", "off")  # behavior.guard's: on parks her by itself, with a page (decision 5); alert pages
ATTACKS = ("choice", "skill", "regular")  # the attack mix, as `tour --attack` (and --skill) has it
CHANNELS = ("pc", "phone", "text")  # beeps and a toast (control.alarm.page), Bark (control.notify), a text (SMTP)
VIEWERS = ("web", "minimap", "off")  # what the agent starts beside perceive and the player: the mini-map's page, its
                                     # window too, or none (owner question 67)
NEVER_OFF = ("lie_detector", "truth_booth")  # the alerts that always go somewhere
HUNTS = ("tour", "hunt", "nav")  # a telemetry session's command that hunts, by its first word (hunt-kill, nav-park:
                                 # gamelab.__main__'s commands that hunt, and the agent's `tour` and `nav-park`)
TELEMETRY = "telemetry"          # the lab's folder of runs (paths.TELEMETRY)
SERVICE_INFO = "perceive.json"   # the perception service's file of where it is and its map (localization.service)
OLD_GUARD_MODE = "guard_mode.txt"  # the guard's switch until S1 (`gamelab guard`): imported once (ensure)
OLD_CHARACTER = "character.json"   # `gamelab character use`'s choice until S1: imported once (ensure)
IMPORTED = "imported"            # the table ensure writes once: where the first values came from
WRITE_RETRY_S = 0.5              # s the file's replace is tried again while a reader holds it (as control.alarm._write)
COMMENT_AT = 35                  # the template's comments' column


class SettingsError(ValueError):
    """A settings file that isn't TOML or holds what it can't, or a change it can't take: the message names the table
    and key ("[hunt] map must be a map id ..."), each character in it that isn't printable shown escaped (`_printable`:
    a key or a value of the file's repeated in it, a NUL among them, never goes anywhere as it is)."""

    def __init__(self, message: str):
        super().__init__(_printable(str(message)))


@dataclass(frozen=True)
class HuntPolicy:
    """[hunt]: how the agent hunts (a change applies at the next hunt's ask; `character` and `map` at the agent's next
    start: one character per process until S7a, and owner question 56; perceive's --map and a minimap viewer's read
    `map` again at their starts while the agent has none, agent.host.SupervisorController.map_id)."""
    character: str = ""                    # "": config.toml's [characters] default (the thief)
    map: int = 0                           # 0: the last hunt's map (resolve_map)
    minutes: float = 0                     # wall-clock minutes a hunt lasts; 0: until stopped
    resume_after_lie_detector: bool = True  # decision 2: on once it's answered (cleared, no Truth Booth)
    lie_detector_wait_s: float = 600       # the longest wait for it to be answered; past it, the session ends
    min_segment_s: float = 60              # less time left than this at a resume: no resume, the session ends
                                           # where her retreat left her (a park wanted, the guard's, unless she's safe)
    attack: str = "choice"                 # ATTACKS
    low_hp: float = 0                      # the safety stop: 0 her reserve; 1 or under a share of her max HP; over 1 HP
    focus_losses: int = 3                  # the game sent behind this many times within focus_loss_window_s while she
    focus_loss_window_s: float = 60        # hunts ends the hunt (someone is using the PC); till then it's brought back
                                           # once nobody uses the keyboard or mouse (not at the wrong resolution,
                                           # where her hunt stands still: agent.supervisor's `_hunt_wrong`). 0 losses:
                                           # never (the owner's answer 2 of 2026-11-19). So too in a hunt's wait to
                                           # resume after a Lie Detector, from the agent's own bring-forward to look
                                           # at its pass dialog on (agent.session.FrontWatch.count)


@dataclass(frozen=True)
class Pet:
    """[pet]: her pet's care (never with the Lie Detector alarm up: decision 1), the agent's one PetCare's at each tend
    (behavior.pet.PetCare.switches: between hunts and at a hunt's looks, never on her parks' or retreats' trips;
    agent.care.PetFeature's tick asks `only_when_in_front` too)."""
    care: bool = True                 # follow its fullness and feed it between hunts and at hunt looks
    read_fullness: bool = True        # the Character Info read (a double-click on her: decision 7)
    only_when_in_front: bool = False  # decision 7's switch: nothing brings the game forward for the pet


@dataclass(frozen=True)
class Guard:
    """[guard]: its mode (GUARD_MODES; on by decision 5)."""
    mode: str = "on"


@dataclass(frozen=True)
class Alerts:
    """[alerts]: the channels each kind of alert goes to (CHANNELS), read at each page: the agent's (agent.ports'
    notifier: its own pages and those of every hunt it runs, its backpack's pushes too) and the key player's Lie
    Detector gone push (`lie_detector_gone`: control.notify.Pusher); the Lie Detector's and the Truth Booth's never
    none (NEVER_OFF)."""
    lie_detector: tuple[str, ...] = ("pc", "phone", "text")
    truth_booth: tuple[str, ...] = ("phone", "text")
    lie_detector_gone: tuple[str, ...] = ("phone",)
    safety_stop: tuple[str, ...] = ("pc", "phone")  # until S1 the PC's alone
    hunt_stop: tuple[str, ...] = ("pc",)            # out of darts or MP, too strong, HP not read, the pass dialog up
    key_check: tuple[str, ...] = ("pc",)
    stat_window: tuple[str, ...] = ("pc",)
    pet_food: tuple[str, ...] = ("pc",)
    guard: tuple[str, ...] = ("phone",)
    park: tuple[str, ...] = ("phone",)
    vitals: tuple[str, ...] = ("phone",)
    backpack: tuple[str, ...] = ("phone",)
    # the game's client at the wrong resolution, windowed at 1920x1080 or at another size than its native 1366x768
    # that Alt+Enter twice comes back to (agent.care's window fix: the owner's answer of 2026-12-01), paged once a size
    # seen
    resolution: tuple[str, ...] = ("pc", "phone")

    def to(self, kind: str) -> tuple[str, ...]:
        """The channels alert `kind` goes to."""
        return getattr(self, kind)


@dataclass(frozen=True)
class Recording:
    """[recording]: the perception service's rolling recording (today's `perceive --no-record` turns it off). Off,
    nothing records, the Lie Detector's clips included: they're cut from its frames (control.rolling), the clips of its
    own looks while no key player is up too."""
    rolling: bool = True


@dataclass(frozen=True)
class Checks:
    """[checks]: what a hunt does beside hunting, each on or off (all on: as today), read as the hunt is asked for into
    its policy (agent.host.policy_of) and built into her hunter (agent.build: off, that one off for the hunt); and
    `window_size_fix`, the agent's own Alt+Enter twice outside a hunt's segments (agent.care: its window fix while her
    idle hunter can't be built at the client's size, full screen or windowed at another size than 1366x768, or while
    it waits on a Lie Detector's pass dialog not known with the game in front at such a size, between hunts or in a
    hunt's resume's wait, never at the wrong resolution, windowed at 1920x1080 or at a size Alt+Enter twice comes back
    to; her pet's try; a lab/settings.toml that can't be taken counts as off for it): a hunt's own fix reads no
    switch. None of them turns off or weakens the
    safety stop, the Lie Detector's handling and its recording, the guard, a park, the hard stop, the takeover or the
    quiet rule."""
    loot: bool = True             # picking up her drops
    stat_window: bool = True      # her stat window read at a hunt's start (only once lab/stat_window.json is calibrated)
    chat_box: bool = True         # her chat box collapsed at a hunt's start
    key_check: bool = True        # her regular attack's key doubted, and the key bindings read
    out_of_darts: bool = True     # the out-of-darts and out-of-MP stops
    window_size_fix: bool = True  # the agent's Alt+Enter twice, outside a hunt's segments, for a client of another size


@dataclass(frozen=True)
class AgentSettings:
    """[agent]: what `python -m gamelab run` starts beside perceive and the player (read at its start): the viewer
    (VIEWERS: owner question 67, `web --host 127.0.0.1` as the user runs it by hand today) and where it serves; one whose
    port is taken (a `gamelab web` of the user's own) waits, unstarted, until the port is free."""
    viewer: str = "web"
    viewer_host: str = "127.0.0.1"  # this computer alone; 0.0.0.0 a phone on the network too
    viewer_port: int = 8765


@dataclass(frozen=True)
class Features:
    """lab/settings.toml as the code takes it: `version`, then a frozen dataclass a table."""
    version: int = VERSION
    hunt: HuntPolicy = HuntPolicy()
    pet: Pet = Pet()
    guard: Guard = Guard()
    alerts: Alerts = Alerts()
    recording: Recording = Recording()
    checks: Checks = Checks()
    agent: AgentSettings = AgentSettings()


DEFAULT = Features()
TABLES = {"hunt": HuntPolicy, "pet": Pet, "guard": Guard, "alerts": Alerts, "recording": Recording, "checks": Checks,
          "agent": AgentSettings}


# --- what a value may be ----------------------------------------------------------------------------------------------

def _printable(text: str) -> str:
    """`text` with each character that isn't printable (str.isprintable: a control character, NUL and DEL among them,
    a line or paragraph separator, a format character) written as TOML escapes it (\\u0000; \\U0001d11e past
    U+FFFF), where repr would escape it: a SettingsError's words go to the agent's PC page, whose toast's command line
    can't hold a NUL (subprocess: ValueError, run G found no toast for an [imported] key holding one) and whose
    notification shows no control character, and to consoles. Escaped words read the same escaped again."""
    return "".join(c if c.isprintable() else f"\\u{ord(c):04x}" if ord(c) <= 0xFFFF else f"\\U{ord(c):08x}"
                   for c in text)


def _shown(value) -> str:
    """`value` as the file would write it, near enough (true, "text", [1, 2]), for a message; a whole number past what
    Python writes (sys.get_int_max_str_digits: 4,300 digits, which tomllib reads in hex, octal or binary all the same),
    or a value holding one, said by its size (json and repr refuse to write it: ValueError)."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        pass
    try:
        return repr(value)
    except ValueError:
        if type(value) is int:
            return f"a whole number of {_digits(value)} digits"
        return f"a value holding a whole number of more than {sys.get_int_max_str_digits()} digits"


def _digits(value: int) -> str:
    """How many digits the whole number `value` has, in words ("310"; past what Python writes, "more than 4300")."""
    try:
        return str(len(str(abs(value))))
    except ValueError:
        return f"more than {sys.get_int_max_str_digits()}"


def _held(where: str, value) -> None:
    """(the rules of numbers, first) A whole number past a float's range (about 1.8e308, 309 digits), which tomllib
    reads all the same, refused: its readers' arithmetic raises OverflowError on it, as math.isfinite did in
    the rules here, out of `load` (the review of S1X-audit found a 310-digit [hunt] minutes failing every reader, no
    last good values kept, the guard set off parking her and nothing paged), and Python writes none past 4,300 digits
    (a [hunt] focus_losses of more digits, in hex, had been taken, agent.session.FrontWatch's words of it raising)."""
    if type(value) is int:
        try:
            float(value)
        except OverflowError:
            raise SettingsError(f"{where} is too large: a whole number of {_digits(value)} digits") from None


def _flag(where: str, value):
    if type(value) is not bool:
        raise SettingsError(f"{where} must be true or false, got {_shown(value)}")
    return value


def _text(where: str, value):
    if not isinstance(value, str):
        raise SettingsError(f"{where} must be text in quotes, got {_shown(value)}")
    return value


def _number(where: str, value):
    _held(where, value)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise SettingsError(f"{where} must be a number, 0 or more, got {_shown(value)}")
    return value


def _count(where: str, value):
    _held(where, value)
    if type(value) is not int or value < 0:
        raise SettingsError(f"{where} must be a whole number, 0 or more, got {_shown(value)}")
    return value


def _positive(where: str, value):
    _held(where, value)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise SettingsError(f"{where} must be a number over 0, got {_shown(value)}")
    return value


def _map_id(where: str, value):
    _held(where, value)
    if type(value) is not int or value < 0:
        raise SettingsError(f"{where} must be a map id (e.g. 10002073), or 0 for the last hunt's, got {_shown(value)}")
    return value


def _port(where: str, value):
    if type(value) is not int or not 0 < value < 65536:
        raise SettingsError(f"{where} must be a port, 1 to 65535, got {_shown(value)}")
    return value


def _one_of(*choices: str):
    def check(where: str, value):
        if not isinstance(value, str) or value not in choices:
            raise SettingsError(f"{where} must be one of {' | '.join(choices)}, got {_shown(value)}")
        return value
    return check


def _channels(never_off: bool):
    def check(where: str, value):
        if not isinstance(value, (list, tuple)) or not all(isinstance(c, str) for c in value):
            raise SettingsError(f"{where} must be a list of channels ({', '.join(map(json.dumps, CHANNELS))}), got "
                                f"{_shown(value)}")
        if bad := [c for c in value if c not in CHANNELS]:
            raise SettingsError(f"{where} has {_shown(bad)}: the channels are {', '.join(map(json.dumps, CHANNELS))}")
        if len(set(value)) != len(value):
            raise SettingsError(f"{where} names a channel twice: {_shown(list(value))}")
        if never_off and not value:
            raise SettingsError(f"{where} can't be switched off: give it a channel at least "
                                f"({', '.join(map(json.dumps, CHANNELS))})")
        return tuple(value)
    return check


RULES = {  # each table's keys and what each may be
    "hunt": {"character": _text, "map": _map_id, "minutes": _number, "resume_after_lie_detector": _flag,
             "lie_detector_wait_s": _number, "min_segment_s": _number, "attack": _one_of(*ATTACKS), "low_hp": _number,
             "focus_losses": _count, "focus_loss_window_s": _positive},
    "pet": {f.name: _flag for f in fields(Pet)},
    "guard": {"mode": _one_of(*GUARD_MODES)},
    "alerts": {f.name: _channels(f.name in NEVER_OFF) for f in fields(Alerts)},
    "recording": {f.name: _flag for f in fields(Recording)},
    "checks": {f.name: _flag for f in fields(Checks)},
    "agent": {"viewer": _one_of(*VIEWERS), "viewer_host": _text, "viewer_port": _port},
}


def validate(data) -> Features:
    """What a settings file holds (tomllib's dict) as Features: a missing table or key takes its default; an unknown
    one, a value of the wrong type or out of its set, a version other than VERSION and [imported] notes that aren't
    text are refused (SettingsError, naming the table and key)."""
    if not isinstance(data, dict):
        raise SettingsError(f"the settings must be tables, got {_shown(data)}")
    if unknown := sorted(set(data) - {"version", *TABLES, IMPORTED}):
        raise SettingsError(f"unknown table(s) or key(s) {unknown}: known version, "
                            + ", ".join(f"[{t}]" for t in (*TABLES, IMPORTED)))
    version = data.get("version", VERSION)
    if type(version) is not int or version != VERSION:
        raise SettingsError(f"version must be {VERSION}, got {_shown(version)}")
    parts = {}
    for name, kind in TABLES.items():
        table = data.get(name, {})
        if not isinstance(table, dict):
            raise SettingsError(f"[{name}] must be a table, got {_shown(table)}")
        rules = RULES[name]
        if unknown := sorted(set(table) - set(rules)):
            raise SettingsError(f"[{name}] has unknown key(s) {unknown}: known {list(rules)}")
        parts[name] = kind(**{key: rules[key](f"[{name}] {key}", value) for key, value in table.items()})
    notes = data.get(IMPORTED, {})
    if not isinstance(notes, dict):
        raise SettingsError(f"[{IMPORTED}] must be a table, got {_shown(notes)}")
    for key, value in notes.items():
        if not isinstance(value, str):
            raise SettingsError(f"[{IMPORTED}] {key} must be text (where a value came from), got {_shown(value)}")
    return Features(version, **parts)


# --- reading ----------------------------------------------------------------------------------------------------------

def _path(path) -> Path:
    return paths.SETTINGS if path is None else Path(path)


def _lab(lab) -> Path:
    """The lab whose old files and telemetry are read: the settings file's folder unless named (the live lab's, a
    test's or a simulated run's own)."""
    return paths.SETTINGS.parent if lab is None else Path(lab)


def _say(message: str) -> None:
    print(f"settings: {message}", file=sys.stderr, flush=True)


def _decoded(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")  # (a BOM, as an editor may write one, is no part of it)
    except UnicodeDecodeError as e:
        raise SettingsError(f"not UTF-8 text ({e})") from None


def _parsed(text: str) -> dict:
    """`text` read as TOML (tomllib's dict); whatever reading it raises, a SettingsError, "not TOML (...)": tomllib's
    TOMLDecodeError (with the line and column), and what it lets out as it is (the review of S1X-audit found those
    passing `load` and `save` unchanged: every reader failing, no last good values kept, nothing paged): a whole
    number past what Python reads (4,300 digits: int's ValueError, its advice to raise that limit left out), a value
    nested too deep or a key of too many parts (RecursionError), anything else, each with no line or key of its own
    (tomllib gives none: run G found the texts that tell of these words saying they always name one)."""
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"not TOML ({e})") from None
    except RecursionError as e:
        raise SettingsError(f"not TOML (nested too deep to read: {e})") from None
    except ValueError as e:
        raise SettingsError(f"not TOML ({str(e).partition('; ')[0]})") from None
    except Exception as e:
        raise SettingsError(f"not TOML ({type(e).__name__}: {e})") from None


def load(path=None) -> Features:
    """The settings in `path` (paths.SETTINGS by default) as the file is now: DEFAULT if there's none; SettingsError
    (the file, then the table and key) if it can't be read, isn't TOML or doesn't validate, and nothing else whatever
    the file holds (`_parsed`, `_held`, `_shown`), so its readers keep the last good values for any hand edit
    (`current`)."""
    path = _path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return DEFAULT
    except OSError as e:
        raise SettingsError(f"{path} can't be read ({type(e).__name__}: {e})") from None
    try:
        return validate(_parsed(_decoded(raw)))
    except SettingsError as e:
        raise SettingsError(f"{path}: {e}") from None


@dataclass(frozen=True)
class Trouble:
    """A version of a settings file that can't be taken (`load`'s SettingsError), as `current` read it: `why`, what's
    wrong (the file named first, then the line and column where TOML gives them, the table and key of a value it can't
    hold, neither for a value nested too deep or a whole number past 4,300 digits, which tomllib reads with no place
    of its own: `_parsed`), what its readers keep meanwhile (`kept`: "the settings read before", or "the defaults"
    with none taken before), and which version it is (`stamp`: its modification time and size as read)."""
    why: str
    kept: str
    stamp: object


MENDED = "mended"  # (Watch.look's) the file taken again after a version that couldn't be


# a file (its normcased path) -> (its stamp as read, its last good, the Trouble of that version: None, it was taken)
_HELD: dict[str, tuple[object, Features, Trouble | None]] = {}
_LOCK = threading.Lock()


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _stamp(path: Path):
    """What tells a file changed: (its modification time in ns, its size); None if it isn't there."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        return "error", str(e)
    return st.st_mtime_ns, st.st_size


def current(path=None, log=None) -> Features:
    """The settings as the readers take them (paths.SETTINGS by default, looked up at the call): the file read again
    only when its size or modification time changed since it was last read; none, DEFAULT. A file that can't be read,
    isn't TOML or doesn't validate is said once (`log`; stderr by default), and the last good Features read from it
    kept (none yet, or none there before it: DEFAULT); that version's Trouble held with it (`Watch`)."""
    path = _path(path)
    key, stamp, trouble = _key(path), _stamp(path), None
    with _LOCK:
        held = _HELD.get(key)
        if held is not None and held[0] == stamp:
            return held[1]
        if stamp is None:
            features = DEFAULT
        else:
            try:
                features = load(path)
            except SettingsError as e:
                features = DEFAULT if held is None else held[1]
                kept = ("the defaults" if held is None or held[0] is None else  # (a bad one before kept what it kept)
                        held[2].kept if held[2] is not None else "the settings read before")
                trouble = Trouble(str(e), kept, stamp)
        _HELD[key] = (stamp, features, trouble)
    if trouble is not None:  # (said with the lock let go: a log that reads the settings doesn't wait on itself)
        (log or _say)(f"{trouble.why}: {trouble.kept} kept")
    return features


def _quiet(line: str) -> None:
    pass


class Watch:
    """A settings file (`path`; paths.SETTINGS by default, looked up at each look) watched by a reader that must hear
    at once of a version that can't be taken, whichever reader reads it first (the agent's main loop, every
    agent.main.KEEP_S: its PC page, the owner's answer 4 of 2026-11-23). `look()` reads it as `current` does (what
    `current` would say of a version gone bad, if this look reads it first, is the look's to tell) and tells what's
    new since the last look: that version's Trouble, once a version (a look again at the same one, whoever read it
    since, tells nothing; another bad version tells its own), MENDED once the file is taken again after one (it reads
    well, or it's gone: the defaults), else None."""

    def __init__(self, path=None):
        self.path = path
        self.trouble: Trouble | None = None  # the version last told that can't be taken (None: none since)

    def look(self) -> Trouble | str | None:
        path = _path(self.path)
        current(path, _quiet)
        with _LOCK:
            held = _HELD.get(_key(path))
        trouble = None if held is None else held[2]
        if trouble == self.trouble:
            return None
        self.trouble = trouble
        return MENDED if trouble is None else trouble


# --- the last hunt and the map ----------------------------------------------------------------------------------------

_HUNT_FILE = re.compile(r"\d{8}-\d{6}-(?:" + "|".join(HUNTS) + r")(?:-[A-Za-z0-9_]+)*\.jsonl")


def last_hunt(lab=None) -> tuple[dict, Path] | None:
    """The newest live hunt in the lab's telemetry (its files named by their start, newest first: a command that hunts,
    HUNTS): its session record, the file's first line, and the file; None if there's none."""
    folder = _lab(lab) / TELEMETRY
    try:
        with os.scandir(folder) as entries:
            names = sorted((e.name for e in entries if _HUNT_FILE.fullmatch(e.name)), reverse=True)
    except OSError:
        return None
    for name in names:
        try:
            with open(folder / name, encoding="utf-8") as f:
                record = json.loads(f.readline())
        except (OSError, ValueError):
            continue
        if (isinstance(record, dict) and record.get("topic") == "session" and record.get("mode") == "live"
                and str(record.get("command", "")).split("-")[0] in HUNTS
                and type(record.get("map")) is int and record["map"] > 0):
            return record, folder / name
    return None


def map_source(features: Features, lab=None) -> tuple[int | None, str]:
    """The map a hunt takes when none is named, and where it came from in words: [hunt] map unless it's 0; else the
    last live hunt's (decision 8: `last_hunt`); else the perception service's now (lab/perceive.json), when its start
    map was named (`map_named`: a `perceive` with no --map, as the agent starts it with no map resolved, looks at its
    own default, 10000012, which mustn't come back as the map at the next start); else None, and no hunt until [hunt]
    map is set: there's no map to fall back on (owner question 62)."""
    if features.hunt.map:
        return features.hunt.map, "[hunt] map"
    lab = _lab(lab)
    if (last := last_hunt(lab)) is not None:
        return last[0]["map"], f"the last hunt's (lab/{TELEMETRY}/{last[1].name})"
    try:
        info = json.loads((lab / SERVICE_INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = None
    if (isinstance(info, dict) and type(info.get("map")) is int and info["map"] > 0
            and info.get("map_named") is True):
        return info["map"], f"the perception service's (lab/{SERVICE_INFO})"
    return None, ("none: [hunt] map is 0, no hunt is recorded and no perception service names one (set [hunt] map, "
                  "then restart the agent)")


def resolve_map(features: Features, lab=None) -> int | None:
    """The map a hunt takes when none is named (map_source's): [hunt] map, the last hunt's, the perception service's
    (its start map named); None: hunts are refused until [hunt] map is set."""
    return map_source(features, lab)[0]


# --- the file's text --------------------------------------------------------------------------------------------------

_HEAD = (
    "# gamelab's switches for `python -m gamelab run`. Read when it starts, and again whenever this file changes:",
    "# the alerts at each page, the guard's mode at each pass (unless `run --guard` set one for that run: then this",
    "# file's isn't followed until `ctl guard MODE`), [pet] at each tend, [checks] window_size_fix before each",
    "# Alt+Enter of the agent's own, the rest of [hunt] and [checks] as each hunt is asked for. [hunt] character and",
    "# map, [recording] and [agent] are read at the agent's start: restart it after changing them (`python -m gamelab",
    "# run --restart`; one character per process until S7a; perceive's --map, and a minimap viewer's, read [hunt] map",
    "# again at their starts while the agent has none). Her keys, timing and stats stay in config.toml. `gamelab",
    "# character use`, `gamelab ctl` and the GUI write this file through gamelab.settings.save: only the values they",
    "# change are rewritten, and your comments and order stay. Hand edits are fine: one that breaks the file (not",
    "# TOML, or a value it can't hold) is paged on the PC at once while the agent runs, whatever [alerts] says, and",
    "# the values read before are kept until it's mended ([checks] window_size_fix taken as off meanwhile). The agent",
    "# doesn't start on a broken file, and `run --restart` keeps the one running until it's mended.",
)
# Each table: its name, its header's comment, and its keys in order, each with its comment's lines (none: no comment).
_LAYOUT = (
    ("hunt", None, (
        ("character", "\"\": config.toml's [characters] default (the thief). Or thief, magician, an id.",
         "Read at the agent's start: restart it after a change"),
        ("map", "0: the last hunt's map (decision 8). Or a map id, e.g. 10002073. Read at",
         "the agent's start (`run --map` over it): restart it after a change"),
        ("minutes", "wall-clock minutes a hunt lasts; 0: until stopped (decision 14)"),
        ("resume_after_lie_detector", "decision 2: on once it's answered (alarm cleared, no Truth Booth)"),
        ("lie_detector_wait_s", "the longest wait for it to be answered; past it, the session ends"),
        ("min_segment_s", "less time left than this at a resume: no resume, the session ends where",
         "her retreat left her (a park wanted, the guard's, unless she's on a safe place)"),
        ("attack", "choice | skill | regular (today's --attack)"),
        ("low_hp", "the safety stop. 0: her reserve (her profile's hits of the map's",
         "largest touch); 1 or under: a share of her max HP; over 1: HP. Other",
         "than 0 it replaces her reserve (not added to it), turns the too-strong",
         "refusal off, and as a share skips the wait for her max HP (as --low-hp)"),
        ("focus_losses", "the game sent behind (another window brought to the front, the game",
         "minimized) this many times within focus_loss_window_s while she hunts ends",
         "the hunt: someone is using the PC. Till then it's brought back once nobody",
         "is using the keyboard or mouse (not at the wrong resolution, where her",
         "hunt stands still). So too in a hunt's wait to resume after a",
         "Lie Detector, once the agent has brought the game to the front to look at",
         "its pass dialog. 0: never ended for it"),
        ("focus_loss_window_s", "s those times count within (over 0)"),
    )),
    ("pet", None, (
        ("care", "follow her pet's fullness and feed it between hunts and at hunt looks.",
         "Never with the Lie Detector alarm up (decision 1)"),
        ("read_fullness", "the Character Info read (a double-click on her: decision 7)"),
        ("only_when_in_front", "decision 7's switch: nothing brings the game forward for the pet"),
    )),
    ("guard", None, (
        ("mode", "on | alert | off. on: it parks her by itself, with a page (decision 5);",
         "alert: the page alone. `run --guard MODE` holds over it for that run (a",
         "change here not followed) until `ctl guard MODE` sets one"),
    )),
    ("alerts", 'channels: "pc" (beeps and a toast), "phone" (Bark), "text" (SMTP)', (
        ("lie_detector",), ("truth_booth",), ("lie_detector_gone",),
        ("safety_stop", "until S1 \"pc\" alone"),
        ("hunt_stop", "out of darts, out of MP, too strong, HP not read, the Lie",
         "Detector's pass dialog seen up as she hunts"),
        ("key_check",), ("stat_window",), ("pet_food",),
        ("guard", "the guard's pushes, and the agent's own: perceive restarting again and again, its",
         "control pipe failed, its start failed once its controller was made, the desktop",
         "locked, `ctl stop --quit` or a `run --restart` parking her first ending it with",
         "her not parked, a Lie Detector's pass dialog still up, or not known, 90 s after",
         "its clear, or not known once the agent's own looks at it are spent"),
        ("park",), ("vitals",), ("backpack",),
        ("resolution", "the game's client windowed at 1920x1080, or at another size than its",
         "native 1366x768 that Alt+Enter twice comes back to: the wrong resolution, set in",
         "the game's options. Paged once a size seen, and again once it's set right and",
         "goes wrong again"),
    )),
    ("recording", None, (
        ("rolling", "the perception service's rolling recording; off (perceive --no-record),",
         "nothing records, the Lie Detector's clips included. Read at the agent's",
         "start: restart it after a change"),
    )),
    ("checks", None, (
        ("loot", "picking up her drops"),
        ("stat_window", "her stat window read at a hunt's start (once lab/stat_window.json is calibrated)"),
        ("chat_box", "her chat box collapsed at a hunt's start"),
        ("key_check", "her regular attack's key doubted, and the key bindings read"),
        ("out_of_darts", "the out-of-darts and out-of-MP stops"),
        ("window_size_fix", "the agent's Alt+Enter twice between hunts (and in a Lie Detector's pass dialog's",
         "wait) for a client full screen or windowed at another size (its window fix; her",
         "pet's try, for the game drawn off its client too; none at the wrong resolution,",
         "windowed at 1920x1080 or at a size it comes back to); a hunt's own fix isn't",
         "switched"),
    )),
    ("agent", "what `run` starts beside perceive and the player (read at its start)", (
        ("viewer", "web | minimap | off: the mini-map's page, its window too, or none"),
        ("viewer_host", "127.0.0.1: this computer alone; 0.0.0.0: a phone on the network too"),
        ("viewer_port", "taken (a `gamelab web` of your own): the agent's waits until it's free"),
    )),
)


def _literal(value) -> str:
    """`value` as TOML: true/false, an integer, a finite float (repr), text (JSON's escapes are TOML's, DEL escaped too),
    a list of those on one line."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsError(f"{value!r} can't be written: a number must be finite")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    raise SettingsError(f"{_shown(value)} can't be written: true or false, a number, text, or a list of those")


def _row(text: str, comment: str | None = None, *more: str) -> list[str]:
    if comment is None:
        return [text]
    return [text + " " * max(COMMENT_AT - len(text), 2) + "# " + comment, *(" " * COMMENT_AT + "# " + m for m in more)]


def template(features: Features = DEFAULT, imported: dict | None = None) -> str:
    """The file as it's first written (`ensure`: the agent's first start, or a `save` before it): `features`' values
    (DEFAULT's: today's behaviour), each key with what it means, and [imported] with `imported`'s notes."""
    lines = [*_HEAD, f"version = {features.version}"]
    for table, comment, rows in _LAYOUT:
        part = getattr(features, table)
        lines += ["", *_row(f"[{table}]", comment)]
        for key, *notes in rows:
            lines += _row(f"{key} = {_literal(getattr(part, key))}", *notes)
    lines += ["", *_row(f"[{IMPORTED}]", "written once, with the file: where the values above came from")]
    lines += [f"{key} = {_literal(note)}" for key, note in (imported or {}).items()]
    return "\n".join(lines) + "\n"


# --- writing ----------------------------------------------------------------------------------------------------------

_HEADER = re.compile(r"[ \t]*\[[ \t]*(?P<name>[A-Za-z0-9_-]+|\"(?:[^\"\\]|\\.)*\"|'[^']*')[ \t]*\][ \t]*(?:#.*)?")
_ANY_HEADER = re.compile(r"[ \t]*\[")  # (a table's header of any form: where a table's lines end)
_KEY = re.compile(r"[ \t]*(?P<key>[A-Za-z0-9_-]+|\"(?:[^\"\\]|\\.)*\"|'[^']*')[ \t]*=[ \t]*")
_MORE = re.compile(r"[ \t]+#")  # a comment's own line indented under a key's: still that key's
_MISSING = object()
_SAVING = threading.Lock()


def _name(token: str) -> str:
    """A key or table name as written (bare, or quoted) as TOML reads it."""
    return token if token[0] not in "\"'" else next(iter(tomllib.loads(f"{token} = 0")))


def _lines(text: str) -> list[str]:
    """`text` in lines, each with its line ending (TOML's: \\n, or \\r\\n), split there alone."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _body(line: str) -> tuple[str, str]:
    """A line and its ending apart."""
    for end in ("\r\n", "\n"):
        if line.endswith(end):
            return line[:-len(end)], end
    return line, ""


def _value_end(body: str, i: int) -> int | None:
    """Where the value starting at `i` of a key's line ends: after its closing quote or bracket, or a bare value's last
    character; None if it goes on past the line (a string in triple quotes, a list or table over several lines)."""
    if body.startswith(('"""', "'''"), i):
        return None
    depth, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == '"':
            i += 1
            while i < n and body[i] != '"':
                i += 2 if body[i] == "\\" else 1
            if i >= n:
                return None
            i += 1
        elif c == "'":
            close = body.find("'", i + 1)
            if close < 0:
                return None
            i = close + 1
        elif c in "[{":
            depth, i = depth + 1, i + 1
        elif c in "]}":
            depth, i = depth - 1, i + 1
        elif c == "#" and depth:
            return None  # (a comment inside a list: it goes on on the next line)
        elif c in " \t#" and not depth:
            return i
        else:
            i += 1
        if not depth and c in "\"']}":
            return i
    return None if depth else i


def _patch(lines: list[str], table: str, key: str, value, eol: str, path: Path) -> None:
    """`table`'s `key` set to `value` in `lines` (in place): its value's token replaced, the line's indent and comment
    kept (the comment where it was, as far as the new value leaves room); a key that's missing put after the table's
    last key whose value ends on its line (and that key's comment lines), else right under the table's header; a table
    that's missing put at the end."""
    literal = _literal(value)
    head = next((i for i, line in enumerate(lines)
                 if (m := _HEADER.fullmatch(_body(line)[0])) and _name(m["name"]) == table), None)
    if head is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += eol
        if lines and lines[-1].strip():
            lines.append(eol)
        lines += [f"[{table}]{eol}", f"{key} = {literal}{eol}"]
        return
    end = next((i for i in range(head + 1, len(lines)) if _ANY_HEADER.match(lines[i])), len(lines))
    last = head
    for i in range(head + 1, end):
        body, nl = _body(lines[i])
        m = _KEY.match(body)
        if m is None:
            continue
        stop = _value_end(body, m.end())
        if stop is not None:
            last = i
        if _name(m["key"]) != key:
            continue
        if stop is None:
            raise SettingsError(f"{path}: [{table}] {key}'s value goes on past its line: nothing written (edit it by "
                                f"hand)")
        rest = body[stop:]
        gap, comment = rest[:len(rest) - len(rest.lstrip())], rest.lstrip()
        if comment and not comment.startswith("#"):
            raise SettingsError(f"{path}: [{table}] {key}'s line can't be read: nothing written (edit it by hand)")
        new = body[:m.end()] + literal
        if comment and gap and "\t" not in gap:  # (its comment kept at its column if the value leaves room)
            rest = " " * max(stop + len(gap) - len(new), 1) + comment
        lines[i] = new + rest + nl
        return
    at = last + 1
    while at < end and _MORE.match(lines[at]):
        at += 1
    if not lines[at - 1].endswith("\n"):
        lines[at - 1] += eol
    lines.insert(at, f"{key} = {literal}{eol}")


def _typed(value):
    """`value` with each scalar as (its type, itself): what reads back must be what was asked, true not 1."""
    if isinstance(value, dict):
        return {k: _typed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_typed(v) for v in value]
    return type(value).__name__, value


def _write(path: Path, data: bytes, over: bool = True) -> None:
    """`data` as `path`, whole or not at all: a file of its own, then put in its place (`over`: os.replace; else
    os.rename, which Windows refuses where a file is there already: FileExistsError). A replace Windows refuses while a
    reader has the file open is tried again every 5 ms for WRITE_RETRY_S; the file of its own is gone either way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        deadline = time.monotonic() + WRITE_RETRY_S
        while True:
            try:
                (os.replace if over else os.rename)(tmp, path)
                return
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)
    finally:
        tmp.unlink(missing_ok=True)


def save(changes: dict, path=None, log=None) -> Features:
    """`changes` ({table: {key: value}}) written into the settings file (paths.SETTINGS by default) by its own lines
    (see the top), and the Features it holds then. With no file, `ensure` writes it first (the first start's imports).
    Refused, nothing written (SettingsError): a file that can't be read or written or doesn't validate, a change that
    doesn't, a value over several lines, or a text that wouldn't read back as the file with the changes. A value
    already as asked isn't rewritten."""
    path = _path(path)
    if not isinstance(changes, dict) or not all(isinstance(t, str) and isinstance(kv, dict)
                                                for t, kv in changes.items()):
        raise SettingsError(f"changes are {{table: {{key: value}}}}, got {_shown(changes)}")
    plain = {t: {k: list(v) if isinstance(v, tuple) else v for k, v in kv.items()} for t, kv in changes.items()}
    with _SAVING:
        if not path.exists():
            ensure(path, log=log)
        try:
            raw = path.read_bytes()
            text = _decoded(raw)
            data = _parsed(text)
            validate(data)
        except OSError as e:
            raise SettingsError(f"{path} can't be read ({type(e).__name__}: {e}): nothing written") from None
        except SettingsError as e:
            raise SettingsError(f"{path}: {e}: nothing written (mend it by hand first)") from None
        merged = {**data, **{t: {**data.get(t, {}), **kv} for t, kv in plain.items()}}
        try:
            features = validate(merged)
        except SettingsError as e:
            raise SettingsError(f"{e}: nothing written to {path}") from None
        todo = [(t, k, v) for t, kv in plain.items() for k, v in kv.items()
                if _typed(data.get(t, {}).get(k, _MISSING)) != _typed(v)]
        if not todo:
            return features
        lines, eol = _lines(text), "\r\n" if "\r\n" in text else "\n"
        for table, key, value in todo:
            _patch(lines, table, key, value, eol, path)
        new = "".join(lines)
        try:
            back = _typed(_parsed(new))
        except SettingsError:
            back = None
        if back != _typed(merged):
            raise SettingsError(f"{path}: the change wouldn't read back as asked: nothing written (edit it by hand)")
        try:
            _write(path, (raw[:3] if raw.startswith(b"\xef\xbb\xbf") else b"") + new.encode("utf-8"))
        except OSError as e:  # (a read-only file Windows won't replace, a folder that can't be written: as refused)
            raise SettingsError(f"{path} can't be written ({type(e).__name__}: {e}): nothing written") from None
        with _LOCK:
            _HELD[_key(path)] = (_stamp(path), features, None)
        return features


# --- the first start --------------------------------------------------------------------------------------------------

def _when(path: Path) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
    except OSError:
        return "?"


def imports(lab=None, log=None) -> tuple[Features, dict]:
    """What the first start takes from the lab (the settings file's folder by default): DEFAULT with lab/guard_mode.txt's
    mode (off is off; alert is on, said through `log`: decision 5 has no alert-only phase; anything else is on, as
    behavior.guard.read_mode had it) and lab/character.json's choice as [hunt] character; and the notes of [imported]:
    when it's written, what those two files said, and the last hunt's map and who played it (last_hunt). [hunt] map stays
    0, the last hunt's map at each start (decision 8: resolve_map)."""
    lab, say = _lab(lab), log or _say
    hunt, guard, notes = {}, {}, {"written": time.strftime("%Y-%m-%d %H:%M")}
    switch = lab / OLD_GUARD_MODE
    try:
        mode = switch.read_text(encoding="utf-8").strip().lower()
    except (OSError, ValueError):
        mode = None
    if mode is not None:
        guard["mode"] = "off" if mode == "off" else "on"
        notes["guard_mode"] = (f"lab/{OLD_GUARD_MODE}: {mode[:20]} ({_when(switch)}): [guard] mode {guard['mode']}"
                               + (", decision 5 (no alert-only phase)" if mode == "alert" else ""))
        if mode == "alert":  # (no guard reads the old file since the pet host went: the agent's goes by [guard] mode,
            # which `guard` and `ctl guard` set)
            say(f"lab/{OLD_GUARD_MODE} (alert) imported as [guard] mode on (decision 5: no alert-only phase); "
                f"no guard reads lab/{OLD_GUARD_MODE} any more: [guard] mode is the switch (`ctl guard`)")
    chosen = lab / OLD_CHARACTER
    try:
        which = json.loads(chosen.read_text(encoding="utf-8")).get("character")
    except (OSError, ValueError, AttributeError):
        which = None
    if isinstance(which, str) and which:
        hunt["character"] = which
        notes["character"] = f"lab/{OLD_CHARACTER}: {which} ({_when(chosen)}): [hunt] character"
    if (last := last_hunt(lab)) is not None:
        record, file = last
        physics = record.get("physics")
        who = physics.get("character") if isinstance(physics, dict) else None
        notes["last_hunt"] = (f"lab/{TELEMETRY}/{file.name}: {who if isinstance(who, str) and who else 'someone'} on "
                              f"map {record['map']} ([hunt] map 0 hunts the last hunt's map)")
    features = replace(DEFAULT, hunt=replace(DEFAULT.hunt, **hunt), guard=replace(DEFAULT.guard, **guard))
    return features, notes


def ensure(path=None, lab=None, log=None) -> Features:
    """At `python -m gamelab run`'s start (and before the first `save`): the settings file (paths.SETTINGS by default)
    as it is (`load`: SettingsError if it's bad, and the agent doesn't start), or, if there's none, the template written
    once with the lab's imports (`imports`; `lab` the file's folder by default), said through `log` once it's written
    (SettingsError if it can't be: nothing written, nothing said). A file that appears meanwhile (another start's, or by
    hand) is taken as it is."""
    path = _path(path)
    if path.exists():
        return load(path)
    held = []  # (the imports' lines: said once the file is written, none for a file not written or another's)
    features, notes = imports(lab if lab is not None else path.parent, held.append)
    try:
        _write(path, template(features, notes).encode("utf-8"), over=False)
    except OSError as e:
        if isinstance(e, FileExistsError) and path.exists():  # (another start's, or by hand: taken as it is)
            return load(path)
        raise SettingsError(f"{path} can't be written ({type(e).__name__}: {e}): nothing written") from None
    say = log or _say
    for line in held:
        say(line)
    found = [note for key, note in notes.items() if key != "written"]
    say(f"{path} written with the defaults" + (": " + "; ".join(found) if found else ""))
    return load(path)
