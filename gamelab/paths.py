"""Where gamelab's files are: the repo, config.toml and gamelab's assets (in git), and its working
files under gamelab/lab (git-ignored)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CONFIG = REPO / "config.toml"
ASSETS = ROOT / "assets"          # screenshot cut-outs and Lie Detector templates (in git)
HEADING_SEED = ASSETS / "heading.npz"  # her pictures that tell which way she faces until she has her own (HEADING),
                                       # per window size (calibrated: heading_1366x768.npz): perception.heading

LAB = ROOT / "lab"
SHOTS = LAB / "shots"            # the pictures commands save (snap, act, hunt look, map, ...)
INBOX = LAB / "inbox"            # plans waiting for the player
OUTBOX = LAB / "outbox"          # player results
STOP = LAB / "STOP"              # create this file to stop the player (`stop-player`; the agent writes it as it stops
                                 # its player, and its leash as the agent goes: control.player._leash)
ALARM = LAB / "ALARM.json"       # the Lie Detector was seen; nothing runs until it's cleared
ALARM_KEYS = LAB / "alarm_keys.json"  # her moves' and pet food's keys as the running commands follow them: the player's
                                      # allowance with the alarm up (control.alarm.AlarmKeys)
PLAYER_LOG = LAB / "player.log"
PLAYER_INFO = LAB / "player.json"  # what the running player can do ({"splice": 1, "pid", "started"}: written as it starts,
                                   # removed as it stops; control.client.can_splice)
RECORDINGS = LAB / "recordings"  # saved frames + key events, by name
LIE_RECORDINGS = LAB / "lie_detector"  # each Lie Detector's whole cycle as the player saw it (control.lie_recorder)
RECENT = LAB / "recent"          # the rolling recording's last minutes, saved on demand (control.rolling)
LIE_TARGETS = LAB / "lie_target"  # each mini-game round's target followed live, a file a round (control.lie_tracking)
ALARM_CLIPS = LAB / "alarm_clips"  # each Lie Detector alarm, 10 s before it to 60 s after, the rolling recorder's
                                   # own copy (control.rolling)
RECORDER = LAB / "recorder"      # the rolling recorder's inbox, outbox and status (control.rolling)
BOOTH_UNKNOWN = LAB / "booth_unknown"  # the 5 minutes before each Truth Booth no test was seen before (its cause
                                       # unknown), kept for analysis (control.rolling, control.lie_recorder)
CALIBRATION = LAB / "calibration.json"
TAG_TEMPLATE = LAB / "tag_template.npy"
TAG_FULL = LAB / "tag_template_full.npy"  # her name tag at full resolution (made on first look)
HEADING = LAB / "heading.npz"    # her pictures that tell which way she faces, learnt as she plays (perception.heading)
HEADING_SHOTS = LAB / "heading"  # crops of her where the frame and her keys disagreed on her facing (behavior.hunter)
SHOT_LOG = LAB / "shots2.jsonl"  # every throw: where she, the target and the rest in front were, and whether it hit
OLD_SHOT_LOG = LAB / "shots.jsonl"  # ... as logged until 2026-10-20: a kill made every throw in flight a hit
HIT_LOG = LAB / "hits.jsonl"     # hits taken standing still: how far each pushed her
TOUCHES = LAB / "touches.jsonl"  # her touches as her HP number measured them, exactly (behavior.safety: the safety
                                # stop's touch sizes)
STATS = LAB / "her_stats.json"  # her DEF as her stat window read it or her touches fit it, and her max HP and level as
                                # last read (behavior.bootstrap: perception's, not config.toml's)
STAT_WINDOW = LAB / "stat_window.json"  # what a live capture of her stat window found (perception.stat_window.
                                         # Calibration: whose pictures, where each panel opened): a hunt opens it only
                                         # with this (behavior.statcheck); the client's, not a character's
STAT_TEMPLATES = LAB / "stat_window"    # ... and the panels cut from the live frame where the game data's didn't match
PET = LAB / "pet.json"           # when she last fed her pet (behavior.hunter.feed_pet_if_due)
VITALS = LAB / "vitals.json"     # what the phone has been told of her potions and her death (behavior.vitals)
HUNT = LAB / "hunt.json"         # the command hunting now, as it said at its start (behavior.guard.running_hunt)
STOP_HUNT = LAB / "stop_hunt.json"  # a stop's request, read at a dev command's hunt's next look (Hunter._stop_now):
                                    # nothing writes it since `gamelab stop` is `ctl stop`'s alias (S1's C31 drops it)
PARK_NOTE = LAB / "park_note.json"  # a stop or a park not done (behavior.retreat.told), which the pet host's guard did
                                    # at the game's return; none reads it since (the agent's keeps its park wanted)
PARKED = LAB / "parked.json"     # how the last park or stop's retreat came out (behavior.retreat.told)
GUARD = LAB / "guard.json"       # a Guard's state kept for the next (behavior.guard: Guard(keep=True), the pet feeder's
                                 # across its restarts; the agent's keeps it in memory)
GUARD_MODE = LAB / "guard_mode.txt"  # the pet host's guard's switch: "off" or "alert"; none: on. The first start
                                     # imports it (gamelab.settings.ensure); `gamelab guard` sets [guard] mode since
SETTINGS = LAB / "settings.toml"  # gamelab's switches (gamelab.settings): the hunt policy, her pet's care, the guard's
                                  # mode, the alerts' channels, the recording and the hunt's checks; who plays among them
SESSION = LAB / "session.json"   # the agent's crash marker: what it's doing, written at each of its loop's transitions
                                 # (gamelab.agent.marker: an agent that died hunting or parking leaves an urgent park)
AGENT_LOG = LAB / "agent.log"    # the agent's own log (`python -m gamelab run`: gamelab.agent.main), its stack's lines
                                 # too under pythonw; moved to agent.log.1 as it starts past 5 MB
PLAYER_CONSOLE = LAB / "player-console.log"  # the agent's key player's stdout and stderr (its own log: PLAYER_LOG)
VIEWER_LOG = LAB / "viewer.log"  # the agent's viewer's console (`web` or `minimap`: [agent] viewer)
GROUNDS = LAB / "grounds.json"   # per map and hunting platform: visits, and the EXP they gave
DAMAGE = LAB / "damage.json"     # her attacks' damage as the monsters' bars showed it, learned as she hunts
                                 # (behavior.damage: the reads and each attack's fit)
TELEMETRY = LAB / "telemetry"    # what each run saw and planned, for the mini-map (one file per run)
KEYBINDINGS = "keybindings-{}.json"  # (under LAB) a character's key bindings as the game's window last showed them
                                    # (control.keymap: read by behavior.keycheck, `gamelab keys --read`)
WINDOW_TRIES = LAB / "window_tries.json"  # when Alt+Enter was tried on the client (control.window_size), by any process


# Her own files (`of`): each character's name tag, pictures, pet, grounds and logs. The thief's are the names above,
# as they always were; another character's the same names under lab/characters/<her files>/ (gamelab.character's
# Perception.files: "magician"), her heading seed assets/heading_<her files>.npz.
CHARACTERS = "characters"
MINE = {"calibration": "CALIBRATION", "tag_template": "TAG_TEMPLATE", "tag_full": "TAG_FULL", "heading": "HEADING",
        "heading_seed": "HEADING_SEED", "heading_shots": "HEADING_SHOTS", "shot_log": "SHOT_LOG",
        "hit_log": "HIT_LOG", "touches": "TOUCHES", "stats": "STATS", "pet": "PET",
        "grounds": "GROUNDS", "damage": "DAMAGE"}


class Files:
    """A character's own files (`of`, MINE's names in lower case): `folder` "" the thief's, this module's names as they
    are when asked (a test puts its own in their place); another's under lab/characters/<folder>/."""

    def __init__(self, folder: str = ""):
        self.folder = folder

    def __getattr__(self, name: str) -> Path:
        if name not in MINE:
            raise AttributeError(name)
        path = globals()[MINE[name]]
        if not self.folder:
            return path
        if name == "heading_seed":
            return path.with_name(f"{path.stem}_{self.folder}{path.suffix}")
        return globals()["LAB"] / CHARACTERS / self.folder / path.name

    @property
    def lab(self) -> Path:
        """Her own folder: lab/ for the thief; another's lab/characters/<folder>/, made by what saves there first
        (calibrate, as L0 has it first: analysis.calibration)."""
        return globals()["LAB"] if not self.folder else globals()["LAB"] / CHARACTERS / self.folder

    def __repr__(self) -> str:
        return f"Files({self.folder!r})"


def of(character=None) -> Files:
    """Her own files: `character`'s (a gamelab.character.Character; None: the one this process plays)."""
    if character is None:
        from . import character as profiles  # (a module beside this one: loaded when first asked)
        character = profiles.active()
    return Files(character.perception.files)


def calibrated(path: Path, suffix: str) -> Path:
    """One of the calibration's files (CALIBRATION, TAG_TEMPLATE, TAG_FULL; her pictures HEADING and HEADING_SEED) for a
    game window of another client size than 1920x1080 (screen.Geometry.suffix: "_1366x768"); `suffix` "" is the file
    itself. Her name tag and her picture are drawn at the game's size, so each size has its own."""
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")
