"""The seams between gamelab and the game, faked over a sim.world.World on a fake clock.

- `Clock`: time.monotonic / sleep / time / perf_counter / strftime. Nothing takes time but sleeping and
  the fakes below (a look, a glance, a key plan), so a run is the same every time.
- `FakeEyes`: perception.eyes.Eyes over the world: look() -> an Observation with the screen fields
  filled in as localization (Senses.look, Scene.place, find_loot, pose.refine) inverts them (her name
  tag, the grass under her, the ropes in view, her minimap dot and the other player's), glance() and messages(). Monsters and
  drops are drawn into the frame as data its fake detectors read (Eyes.monsters, monsters_wide, items),
  and hurt monsters' HP bars as pixels, as the game draws them (Eyes.bar reads those); her EXP number as the bar shows
  it (perception.exp_number draws it with the game's glyphs: her level and EXP at the start, World.character, and what
  she has gained), her HP number ("HP [cur/max]": perception.hp_number, her world HP of the character's max HP) and
  her level's digits after "LV." (perception.lv_number, the level her EXP has reached), read as in game: what the
  hunter knows of her max HP and level is what it reads there (behavior.bootstrap), as live.
  world.Noise can round the dot to whole pixels and hide her tag, her dot or her EXP number for a while.
  While a Lie Detector test is on screen, what its window covers isn't seen (her name tag, monsters, drops, ropes;
  not her minimap dot, the other players' or the HUD), and in the Truth Booth every look fails as another map.
- `FakePlayer`: what gamelab.control.client offers (submit, send, done, wait, cancel), running each plan's keys
  on the world: plans run one after another, `end_ms` makes one last longer, every key still held is let
  go at a plan's end, and cancel withdraws a plan not started yet or cuts a running one short. Each Lie Detector cycle
  (`lie_detector`: a Sighting) the player sees at its time, as the real one's watchdog would (client's check_alarm,
  alarm_up, alarm_age and alarm_retreat too, and control.alarm.alarm_info): a plan running stops at it, and after it
  only what control.player.alarm_refusal lets through plays (her retreat's moves, and the Lie Detector cursor's and
  OK's, for her window by the form seen first, alarm.retreat_window_s, cut at its end, or at the test's showing if
  that's sooner; no pet food), until the cycle clears (lie_recorder.END_S after its test was answered, unless it sent
  her to the Truth Booth; or after its first form went, a test the spotter doesn't know maybe still up); from then on
  every plan plays again, until the next cycle. A splice the player never reaches (the plan it's for stopped first)
  or refuses is never taken, and that plan's keys are let go at its end as ever.
- `SimPorts`: the agent's ports over the player (gamelab.agent.ports: its alarm, the game's window there and in front,
  the player up, the fake clock, a page kept as FakePlayer.page keeps one), for the Supervisor a scenario's hunt runs
  by (gamelab.agent.supervisor.Supervisor.run_once).
- `patched`: puts them in place (and points every gamelab path under gamelab/lab at a temporary folder),
  restoring everything afterwards. Anything that would touch the real game, or write anywhere under the
  real gamelab/lab, raises SimViolation.
"""

import builtins
import io
import math
import os
import sys
import time
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from maplehelper.config import GameKeys
from maplehelper.engine import LEFT, RIGHT
from maplehelper.ocr.exp_table import EXP_TO_NEXT

from ..attack.choice import MP_STEPS
from ..behavior.pet import PetCare
from ..control import client
from ..control.alarm import PLAN_KINDS, retreat_over, retreat_window_s
from ..control.lie_recorder import END_S, TRUTH_BOOTH
from ..localization.locate import Located
from ..localization.mapdata import MapModel
from ..localization.monsters import FLINCH_S
from ..localization.pose import GRASS_OVERHANG
from ..localization.pose import CAMERA_OFFSET, Camera, Localizer
from ..paths import LAB
from ..perception import exp_number, hp_number, lv_number
from ..perception.eyes import Eyes, Observation
from ..perception.chatbox import ChatBox
from ..perception.heading import Reading
from ..perception.hud import bar_box, draw_hp_bar
from ..perception.loot import Item
from ..perception.messages import ChatLine
from ..perception.deaths import MEASURED
from ..perception.framecheck import Problem
from ..perception.lie_detector import OVER_PLAY, TEMPLATE_FRAME
from ..perception.match import suppress_overlaps
from ..perception.minimap import OTHER_SHIFT, PICTURE_BASE, Marker
from ..perception.mobs import Mob
from ..perception.terrain import ScreenRope
from ..perception.touches import DAMAGE, MISS, Touch
from ..screen import SCALE
from ..screen import UNITS_PER_HALF_PX
from ..screen import SCREEN_SCALE, STRETCHED, Geometry
from ..perception.kinds import kind_of
from .world import DEATH_SEEN, DIE_LOST_S, HEADING_SPELL_S, LEVEL_19, POPUP_S, POSE_SPELL_S, Noise, World, exp_pixels

START = 10_000.0          # the fake clock's start (monotonic() is never near 0 in real runs)
EPOCH = 1_800_000_000.0   # what time.time() reads at the start (a fixed date, for strftime)
FRAME = (540, 960)        # half-size game frame
SKY = (60, 140, 230)      # the frame's colour: nothing in it reads as an HP bar, a rope or ground
PLAY_BOTTOM = int(FRAME[0] * 0.88)  # the bottom bar starts below (screen.HUD_TOP)
# The minimap window's rows (game px) on a map whose picture is taller than it shows: on Tree Dungeon, Forest Up North
# II 112 of the picture's 183 (the window from y 72 to 184 at 1366x768; the study's frames). It scrolls the picture to
# keep her dot WINDOW_DOT_ROW rows from its top, stopping at the picture's ends. Rows are the picture's as the game draws
# the dots in it (_picture_row: 7.2 rows above the map's own row there, (y + centerY) / 16, as the dot's origin has
# it). On its frames of 2026-10-24 her dot was 49.5 rows down on 19 (first_000: the picture's corner at y 28, her dot
# at picture row 93.5; one frame: the study took the window to keep her dot in its middle, 56), and on 28 the window
# had stopped at the picture's bottom (the corner at y 1, her dot at row 130.5): from 28 the window shows y -998 and
# below (platforms 17 to 33), and nobody higher up is seen (the hour of live telemetry from 28, 2026-10-24: none of
# 137,645 other players' dots read above -1015, 1,902 within that px of -998; the study: -1001 and down). The first
# map's and West Rocky Mountain II's whole pictures show (their corners at y 72 on all their saved frames).
WINDOW_ROWS = {10002073: 112}
WINDOW_DOT_ROW = 49.5
# Where the game's camera keeps her up and down (map units from the screen's top), on a map where it was seen apart
# from pose.CAMERA_OFFSET's 489 (fitted on the first map): on Tree Dungeon, Forest Up North II 529, as on all 19 of the
# study's frames from 28 (screen y = map y + 579, the labelled monsters' feet on their footholds) and in the hour of
# live telemetry there (the view's top at -579 on 29,127 of 29,146 looks, 2026-10-24). On its one frame from 19 it
# was 545 (screen y = map y + 1184): not understood (the camera's lag after a move, or a dead band; not modelled).
# With 489 a look from 28 found the Horny Mushrooms on 31 above the HUD (feet at row 673), which the game hides
# behind the chat bar (rows 701-718 on the study's frames).
CAMERA_DOWN = {10002073: 529.0}
KINDS = ("pig", "slime", "snail", "orange-mushroom")  # what the real detector has templates for (on the first map;
                                                      # on another, the map's kinds too: detector_kinds)
ITEM_SIZE = {"mesos": (13, 13), "leather": (20, 18)}  # half-size px (w, h)
ITEM_HEIGHT = 22          # the loot detector's tallest template
# Seconds each fake takes (the real ones' cost as gamelab documents it; and a look must cost something,
# or a loop that only looks would never see the clock move).
LOOK_S, LOOK_LAG = 0.10, 0.04   # a look, and when in it the frame is taken (Observation.t)
DETECT_S = 0.03                 # monsters around her level
DETECT_WIDE_S = 0.25            # ... on the whole screen: a wide look takes ~0.35 s in all (navigator.LOOK_AHEAD)
LOOT_S = 0.02             # per strip searched
GLANCE_S = 0.035          # with Navigator.follow's 30 ms sleep, ~15 glances a second (as Navigator.follow says)
MESSAGES_S = 0.4
# The message bar (Eyes.chat_line): a frame from the feed and its pink px (a frame's wait, about), and the OCR of a line
# not read before (perception.messages: 0.28 s CPU a read live)
CHAT_S, CHAT_OCR_S = 0.035, 0.28
CAPTURE_S = 0.035         # the client's whole picture (Eyes._capture: the perception service's next frame)
# Her star's MISS popup over a monster (World.misses, Eyes.misses): read for this long after the star lands (live a
# fresh one read 0.87-0.96 in 2-7 frames at 10-15 a second, about half a second, faded past it: perception.misses), its
# bottom this far over the monster's top, rising this fast (units a second)
MISS_SHOWN_S = 0.45
MISS_ABOVE = 10.0
MISS_RISE = 30.0
EXP_START = (LEVEL_19.level, LEVEL_19.exp)  # her level and EXP when a run starts on the first map (World.character's)
START_LATENCY = 0.01      # a plan starts this long after it's handed over (the player polls its inbox)
RESULT_LATENCY = 0.01     # ... and its result is seen this long after it ends
# A splice (client.splice) is seen by the player within its wait step (player.WAIT_STEP_S, 15 ms) and read (~2 ms): it
# takes over at its time, or then if that's sooner; one it sees only once the plan it's for is over is never taken.
SPLICE_SEEN_S = 0.017


_PLAIN: list = []


def _plain_client() -> np.ndarray:
    """A plain 1366x768 picture of the client (no window open on it), made once."""
    if not _PLAIN:
        _PLAIN.append(np.full((768, 1366, 3), (90, 140, 70), np.uint8))
    return _PLAIN[0].copy()


class FakePetCare(PetCare):
    """behavior.pet.PetCare on the simulated world: her Character Info's pet panel read off the world's pet
    (World.pet_fullness, to the whole point, as the panel shows it), no window opened or closed and no click sent; the
    Pet Food itself goes out as in game (Actions.feed_pet), and the fake clock is its clock."""

    def __init__(self, world, actions, eyes, clock: "Clock", log=print):
        super().__init__(actions, eyes, ocr=object(), log=log, clock=clock.time)
        self.world, self.fake_clock = world, clock

    def _open(self) -> int | None:
        self.world.advance(self.fake_clock.now)
        return int(self.world.pet_fullness())

    def _read(self) -> int | None:
        return self._open()

    def _close(self) -> None:
        pass


class SimViolation(RuntimeError):
    """Something tried to reach the real game (a window, a key) during a simulated run."""


class SimTimeout(BaseException):
    """A simulated run went past its time limit. Not an Exception: a loop that recovers from errors
    (`except Exception`) must not catch it and spin on, since every later step raises it again."""


class Clock:
    def __init__(self, start: float = START, limit: float | None = None, pace: float | None = None,
                 think: float = 0.0, reads: bool = False):
        self.start = self.now = start
        self.limit = limit  # s after the start; going past it raises SimTimeout
        self.pace = pace    # if set, simulated time also passes in real time, this many times faster
        # Thinking is free on the fake clock: only looks, glances, plans and sleeps take time. With `think`
        # set, the stack's own computing between two of those (measured with the real perf_counter) is
        # charged too, times `think` (1.0: as fast as this computer). Off by default: it makes runs vary.
        self.think = think
        # ... charged at those calls alone, a read of the clock inside the computing gives the time of the last one: a
        # replan's own computing never made it late (navigator._switch's deadline, SPLICE_LATE_S, couldn't fire: the
        # latency analysis of 2026-11-01). With `reads` too, it's charged as it goes: at every read of the clock
        # (monotonic, perf_counter, time), what was computed since the last charge first, the world and the feed's
        # frames going on meanwhile, as live (the harness's --think-clock). Off: as before, to the digit.
        self.reads = reads
        self._mark: float | None = None
        # (period, fn): fn(t) at every frame the game shows, as time passes it (a continuous feed's frames:
        # localization.feed.SyncFeed.tick); None: no frames
        self.frames: tuple[float, Callable[[float], None]] | None = None
        self._next_frame = start

    def charge(self) -> None:
        """Charge the stack's computing since the last fake call (only with `think` set)."""
        if self.think and self._mark is not None:
            spent = _REAL["perf_counter"]() - self._mark
            self._mark = None
            self.advance_to(self.now + spent * self.think)

    def mark(self) -> None:
        """A fake call is over: the stack's own computing starts here."""
        if self.think:
            self._mark = _REAL["perf_counter"]()

    @property
    def elapsed(self) -> float:
        return self.now - self.start

    def advance_to(self, t: float) -> None:
        if t > self.now:
            if self.frames is not None:
                period, fn = self.frames
                while self._next_frame <= t + 1e-9:
                    frame, self._next_frame = self._next_frame, self._next_frame + period
                    if frame >= self.now:
                        self._to(frame)
                        fn(frame)
            self._to(t)

    def _to(self, t: float) -> None:
        if t > self.now:
            if self.pace:  # to watch a run on the mini-map as it happens
                _REAL["sleep"]((t - self.now) / self.pace)
            self.now = t
            if self.limit is not None and self.now - self.start > self.limit:
                raise SimTimeout(f"simulated run passed its {self.limit:.0f} s limit")

    def _read(self) -> None:
        """A read of the clock (`reads`): the stack's computing since the last charge charged first."""
        if self._mark is not None:
            self.charge()
            self.mark()

    def monotonic(self) -> float:
        if self.reads:
            self._read()
        return self.now

    def sleep(self, seconds: float) -> None:
        self.charge()
        self.advance_to(self.now + max(0.0, seconds))
        self.mark()

    def time(self) -> float:
        if self.reads:
            self._read()
        return EPOCH + self.elapsed

    def strftime(self, fmt: str, t=None) -> str:
        return _REAL["strftime"](fmt, t if t is not None else _REAL["gmtime"](self.time()))


_REAL = {"monotonic": time.monotonic, "sleep": time.sleep, "time": time.time, "perf_counter": time.perf_counter,
         "strftime": time.strftime, "gmtime": time.gmtime}


# --- perception --------------------------------------------------------------------------------------

class Frame(np.ndarray):
    """A half-size frame that knows what's drawn in it (the fakes' detectors read that, not pixels)."""
    screen: "Screen"


@dataclass
class Screen:
    mobs: list[Mob] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    heading: Reading = Reading(None, why="no pictures")  # which way she faces, as her picture shows it
    # the popups over her of the touches within world.POPUP_S: (the touch's number in World.touch_log, MISS or the
    # damage's number), as the game draws its violet MISS and numbers
    popups: list[tuple[int, str]] = field(default_factory=list)


class FakeDetector:
    """Eyes.detector: monsters drawn in a fake frame, found where a template would fit (the real one
    matches whole templates inside the rows searched)."""

    def __init__(self, kinds=KINDS, clock: Clock | None = None):
        self.templates = {k: [] for k in kinds}
        self.clock = clock

    def detect(self, frame: np.ndarray, rows: tuple[int, int] | None = None) -> list[Mob]:
        if self.clock is not None:
            self.clock.sleep(DETECT_S)
        return self._find(frame, rows)

    def _find(self, frame, rows) -> list[Mob]:
        top, bottom = rows or (0, frame.shape[0])
        found = [m for m in getattr(frame, "screen", Screen()).mobs
                 if m.kind in self.templates and top <= m.y - m.h // 2 and m.y + m.h // 2 <= bottom]
        return suppress_overlaps(found)

    def detect_wide(self, frame: np.ndarray, rows: tuple[int, int], band: int = 120, step: int = 90) -> list[Mob]:
        """Every monster drawn wholly inside `rows`. The real one goes band by band (`band` rows every `step`), its bands
        overlapping by its tallest picture and then some (MobDetector.overlap), so a monster wholly inside the rows is
        wholly inside a band. As the bands were drawn here until 2026-10-28, 30 rows apart, one taller than 30 rows
        across a band's edge was missed (an Orange Mushroom 60 above her in fight_step_wall): unseen while her band's
        own search found it, but with the whole screen 10 (now 15) times a second her band is searched with it."""
        if self.clock is not None:
            self.clock.sleep(DETECT_WIDE_S)
        return self._find(frame, rows)


class FakeLoot:
    """Eyes' loot detector: drops drawn in a fake frame, found when wholly inside the box searched."""
    height = ITEM_HEIGHT

    def __init__(self, clock: Clock | None = None):
        self.clock = clock

    def detect(self, frame: np.ndarray, box=None, mesos_only: bool = False) -> list[Item]:
        if self.clock is not None:
            self.clock.sleep(LOOT_S)
        x0, y0, x1, y1 = box or (0, 0, frame.shape[1], frame.shape[0])
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        found = [i for i in getattr(frame, "screen", Screen()).items
                 if (i.mesos or not mesos_only) and x0 <= i.x - i.w // 2 and i.x + i.w // 2 <= int(x1)
                 and y0 <= i.y - i.h // 2 and i.y + i.h // 2 <= int(y1)]
        return suppress_overlaps(found)

    def detect_each(self, frame: np.ndarray, boxes, mesos_only: bool = False) -> list[list[Item]]:
        return [self.detect(frame, box, mesos_only) for box in boxes]  # each charged as a strip of its own


def detector_kinds(model: MapModel) -> tuple[str, ...]:
    """The kinds the fake detector finds on map `model`: KINDS, and the map's own, as the real one at 1920x1080 looks
    for them (sprites.detector_for: the kinds with a hand-made colour gate, and the map's with gates learned against its
    background, perception.gates). Each is found as its kind: the real one, searching kinds of one body as one and
    telling them apart side by side, found all 44 of Tree Dungeon's labelled mushrooms in plain view, none as the other
    kind (Perception)."""
    return KINDS + tuple(sorted({kind_of(s.name) for s in model.spawns if s.name} - set(KINDS)))


def shown_exp(start: tuple[int, int], gained: int) -> tuple[int, int]:
    """Her level and EXP into it, from `start` (level, EXP) with `gained` EXP more: each level's requirement
    (the EXP table) carried into the next."""
    level, exp = start[0], start[1] + gained
    while level in EXP_TO_NEXT and exp >= EXP_TO_NEXT[level]:
        exp -= EXP_TO_NEXT[level]
        level += 1
    return level, exp


class FakeDeaths:
    """The death watch on the world (perception.deaths.DeathWatch's stand-in, the frame step's `deaths` from FakeEyes):
    a killed monster drawn dying where a track's feet are (world.dying_at: its death begun DEATH_SEEN_AFTER ago) is seen
    on DEATH_SEEN of the deaths (drawn once a death, seeded), of the kinds the real one watches (deaths.MEASURED)."""

    def __init__(self, world: World):
        self.world = world
        self.pictures = dict.fromkeys(MEASURED)

    def dying(self, look, kind: str, fx: float, fy: float, refound: float | None) -> bool:
        w = self.world
        m = w.dying_at(kind, look.map_x(fx), look.map_y(fy), 25.0)
        return m is not None and w.chance(f"death:{m.idx}", int(round(m.died_at * 1000))) < DEATH_SEEN


class FakeTouches:
    """The touch watch on the world (perception.touches.TouchWatch's stand-in, the frame step's `touches` from
    FakeEyes): each touch's popup is drawn into the frame as data (Screen.popups, from World.touch_log), and a new one
    is told in the first frame that shows it, a MISS or the damage it took (its number, the HP the world took), as the
    stack's own reads them live (a MISS in the frame it shows, a number as her bar moves, a median 0.04 s later: here at
    once)."""

    def __init__(self):
        self.told = -1  # the last touch told (its number in the world's touch_log)
        self.counts = {"touches": 0, "misses": 0}

    def update(self, frame, tag, tag_seen: bool, hp: float | None, t: float) -> list[Touch]:
        out = []
        for i, said in getattr(getattr(frame, "screen", None), "popups", ()):
            if i > self.told:
                self.told = i
                out.append(Touch(t, MISS if said == MISS else DAMAGE, said))
                self.counts["touches"] += 1
                self.counts["misses"] += said == MISS
        return out


# Her place in every look and frame the world's own (TRUE_PLACE: the user, 2026-10-31, "Or simulation can just assume
# localization is correct"): handed to Senses as live's localizer (localization.locate) hands it, a Located with her
# feet's map x and y, the platform she stands on, her mode (ground, air, rope) and full confidence, by her tag ("tag"),
# or carried where a Noise hides her tag; by her dot alone while the localizer hasn't found her (Noise.unfound: what
# recovers from the dot's errors, nav_tree_rope_top_15). Until then the simulator's eyes have no locator (no name tag to match), and
# every look placed her by her minimap dot (Localizer.where_dot: good to ~11 units, snapped to a platform) refined on
# screen: on Tree Dungeon her dot on 30 snapped her onto 28, 34 above it, and a drop 28 -> 30 that had landed was judged
# missed and done again (loop-grind, seeds 6, 9 and 10). The localizer has its own tests, on the game's frames; what
# runs here is what comes after it. False: by her dot, as before.
TRUE_PLACE = True


class FakeEyes(Eyes):
    def __init__(self, world: World, clock: Clock, model: MapModel, guard: Callable[[], None] | None = None,
                 cycles: Callable[[], tuple] | None = None):
        """`guard`: called before every look; it raises when the fakes aren't in place (sim.scenarios.Sim).
        `cycles`: the Lie Detector's cycles as the player has them at a look (FakePlayer.sightings: sim.scenarios.Sim
        hands its player's over), whose tests' windows and Truth Booth the looks show (`_cover`, `_in_booth`); None:
        none."""
        self.world, self.clock, self.model = world, clock, model
        self.cycles = cycles if cycles is not None else (lambda: ())
        # the game's camera: the default offset, or where it was seen keeping her on this map (CAMERA_DOWN)
        self.camera = Camera(model.bounds, (CAMERA_OFFSET[0], CAMERA_DOWN.get(model.id, CAMERA_OFFSET[1])))
        world.screen = self._screen
        self.loc = Localizer(model)
        self.detector = FakeDetector(detector_kinds(model), clock=clock)
        self._loot = FakeLoot(clock)
        self.want_ropes = False
        self.guard = guard
        self.counts = {"looks": 0, "glances": 0, "tag hidden": 0, "dot hidden": 0}  # for the trace
        self.frame_counts = {"frames": 0, "tag hidden": 0, "dot hidden": 0}  # the feed's frames (observe)
        self._exp_drawn: tuple[int, np.ndarray] | None = None  # her EXP number's box, for the EXP she has gained
        self._hp_drawn: tuple[tuple[int, int], np.ndarray] | None = None  # her HP number's box, for her HP
        self._lv_drawn: tuple[int, np.ndarray] | None = None  # her level's box, for her level
        self._stat_drawn: list = []  # her stat window as last drawn (perception.stat_window.Drawn: `stat_ocr`'s)
        self._bars: dict[tuple, float | None] = {}  # what a bar's box read (`bar`), by its px
        self.deaths = FakeDeaths(world)  # the death watch on the world (perception.deaths' stand-in)
        self.touches = FakeTouches()     # ... and the touch watch (perception.touches')

    @property
    def noise(self) -> Noise:
        return self.world.noise

    @property
    def sightings(self) -> tuple:
        """The Lie Detector's cycles as the player has them now (`cycles`: FakePlayer.sightings, in their order)."""
        return self.cycles()

    def _now(self) -> None:
        if self.guard is not None:
            self.guard()
        self.clock.charge()
        self.world.advance(self.clock.now)

    def _screen(self) -> tuple[float, float, float, float]:
        """What the camera shows now in map units, above the bottom bar: left, top, right, bottom (World._idleness)."""
        cx, cy = self.camera.corner(*self.world.her())
        return cx, cy, cx + FRAME[1] * UNITS_PER_HALF_PX, cy + PLAY_BOTTOM * UNITS_PER_HALF_PX

    def her_on_screen(self) -> tuple[int, int]:
        """Her name tag's centre (half-size px), where the camera puts her."""
        x, y = self.world.her()
        sx, sy = self.camera.to_screen(x, y, (x, y))
        return round(sx / SCALE), round(sy / SCALE) + 8

    def _hp(self) -> float:
        return round(self.world.hp * 147) / 147  # the bar is 147 px long

    def _mp(self) -> float:
        return round(self.world.mp_drawn() * MP_STEPS) / MP_STEPS  # as her MP bar shows it (attack.choice.MP_STEPS)

    def _dot(self, counts: dict | None = None) -> tuple[float, float] | None:
        """Her minimap dot as minimap.her_dot reads it: exact, or (Noise.dot_px) to whole pixels; None
        while something covers the minimap (Noise.dot_hidden), counted in `counts` (her looks' by default)."""
        if Noise.during(self.noise.dot_hidden, self.world.t):
            (self.counts if counts is None else counts)["dot hidden"] += 1
            return None
        dot = self.loc.to_dot(*self.world.her())
        return (float(round(dot[0])), float(round(dot[1]))) if self.noise.dot_px else dot

    def _others(self) -> list[Marker]:
        """Other players' minimap dots as minimap.other_dots reads them: the other players' (World.others_at), each
        drawn OTHER_SHIFT right of and below where her dot would be there, read to whole pixels as hers is
        (Noise.dot_px); none while something covers the minimap (Noise.dot_hidden), none within Noise.dot_under of hers
        (hers is drawn over them), and none outside the minimap window's view (in_window)."""
        if Noise.during(self.noise.dot_hidden, self.world.t):
            return []
        out, hx, hy = [], *self.world.her()
        for at in self.world.others_at():
            if self.noise.dot_under and math.hypot(at[0] - hx, at[1] - hy) < self.noise.dot_under:
                continue
            if not self.in_window(at[1]):
                continue
            x, y = self.loc.to_dot(*at)
            if self.noise.dot_px:
                x, y = float(round(x)), float(round(y))
            out.append(Marker("stranger", x + OTHER_SHIFT, y + OTHER_SHIFT))
        return out

    def in_window(self, y: float) -> bool:
        """Whether map y is in the minimap window's view: everywhere, but on a map whose picture is taller than the
        window shows (WINDOW_ROWS), the rows the window scrolls to with her dot WINDOW_DOT_ROW from its top (stopping at
        the picture's ends)."""
        rows = WINDOW_ROWS.get(self.model.id)
        if rows is None:
            return True
        mm = self.model.minimap
        tall = mm["height"] // 2 ** mm["mag"]
        top = min(max(0.0, self._picture_row(self.world.y) - WINDOW_DOT_ROW), tall - rows)
        return top <= self._picture_row(y) < top + rows

    def _picture_row(self, y: float) -> float:
        """The row of the minimap picture (game px from its top) the game draws a dot in for map y: the dot as it's read
        (Localizer.to_dot, whose origin was fitted with the picture's corner at PICTURE_BASE), 7.2 rows above the map's
        own row in the picture ((y + centerY) / 16): her dot on 28 at 130.2 (130.5 on the study's frames), on 19 93.4
        (93.5)."""
        return self.loc.geo.to_game(self.loc.to_dot(0.0, y)[1]) - PICTURE_BASE[1]

    def _exp_box(self) -> np.ndarray:
        """Her EXP number as the bar shows it, from her level and EXP at the start (World.character) and what she has gained
        (exp_number.draw: the game's glyphs as the game draws them; read only when it changes); with a block of white
        over it while something covers it (Noise.exp_hidden): then it can't be read."""
        gained = self.world.exp
        if self._exp_drawn is None or self._exp_drawn[0] != gained:
            level, exp = shown_exp((self.world.character.level, self.world.character.exp), gained)
            box = exp_number.draw(exp_number.shown(exp, level))
            box.flags.writeable = False
            self._exp_drawn = (gained, box)
        box = self._exp_drawn[1]
        if Noise.during(self.noise.exp_hidden, self.world.t):
            box = box.copy()
            box[:, 20:50] = 255
        return box

    def shown_hp(self) -> tuple[int, int]:
        """Her HP number as the bar shows it: her world HP of the character's max HP, in whole HP."""
        most = int(round(self.world.character.max_hp))
        return max(0, min(most, int(round(self.world.hp * most)))), most

    def shown_level(self) -> int:
        """Her level as the bar's digits show it: the character's at the start and the levels her EXP has gained."""
        return shown_exp((self.world.character.level, self.world.character.exp), self.world.exp)[0]

    def _hp_box(self) -> np.ndarray:
        """Her HP number's box as the bar shows it (hp_number.draw: the reader's own model of the game's glyphs; drawn
        again only when it changes)."""
        cur = self.shown_hp()
        if self._hp_drawn is None or self._hp_drawn[0] != cur:
            box = hp_number.draw(hp_number.shown(*cur), STRETCHED)
            box.flags.writeable = False
            self._hp_drawn = (cur, box)
        return self._hp_drawn[1]

    def _lv_box(self) -> np.ndarray:
        """Her level's box as the bar shows it (lv_number.draw over the status bar's panel; drawn again only when it
        changes)."""
        level = self.shown_level()
        if self._lv_drawn is None or self._lv_drawn[0] != level:
            box = lv_number.draw(level, STRETCHED)
            box.flags.writeable = False
            self._lv_drawn = (level, box)
        return self._lv_drawn[1]

    def hud_now(self) -> tuple[tuple[int, int] | None, int | None]:
        """Her HUD's HP number and level as the perception service, looking at the game before a command starts, has
        them (its newest state's hp_of and level_of, which a hunter starts from: Hunter._given): the boxes drawn now,
        read by the real readers (hp_number, lv_number), with no look's time (the service's own frames)."""
        hp = hp_number.read(self._hp_box(), STRETCHED)
        lv = lv_number.read(self._lv_box(), STRETCHED)
        return hp.of, lv.level
    def misses(self, obs, boxes) -> list:
        """Eyes.misses: her stars' MISS popups (World.misses) showing at the look's time (MISS_SHOWN_S from its star's
        landing, as one reads live: perception.misses), their bottom centre MISS_ABOVE over the monster's top where it
        was then, in look-frame px (by the look's placing of her: Scene.screen_x), inside `boxes`."""
        from ..perception.misses import Popup
        if getattr(obs, "where", None) is None or obs.tag is None:
            return []
        out = []
        for t0, x, feet, height in self.world.misses:
            age = obs.t - (self.world.origin + t0)
            if not 0.0 <= age <= MISS_SHOWN_S:
                continue
            px, py = obs.screen_x(x), obs.screen_y(feet - height - MISS_ABOVE - MISS_RISE * age)
            if any(x0 <= px <= x1 and y0 <= py <= y1 for x0, y0, x1, y1 in boxes):
                out.append(Popup(px, py, 0.95))
        return out

    def bar(self, obs: Observation, mob: Mob) -> float | None:
        """Eyes.bar, off the bar drawn over it as the game draws it (perception.hud.draw_hp_bar); with
        Realism.bars_empty a bar up reads empty, as the stack read them live at 1366x768 until 2026-10-25 (hud.hp_bar
        took the black frame around the fill for the bar). Read as live reads it (hud.hp_bar), once for each picture of
        the box it reads and place of the monster in it (the sky around, the bars drawn as the game draws them: few
        pictures), 1.1 ms a read otherwise: 8 of the 18 s a scenario with the feed took."""
        x, top = mob.x, mob.y - mob.h // 2
        x0, y0, x1, y1 = bar_box(obs.frame.shape, x, top, obs.geo)
        key = (np.asarray(obs.frame[y0:y1, x0:x1]).tobytes(), x1 - x0, x - x0, top - y0, obs.geo.client)
        if key not in self._bars:
            if len(self._bars) > 4096:
                self._bars.clear()
            self._bars[key] = super().bar(obs, mob)
        left = self._bars[key]
        return 0.0 if left is not None and self.world.realism.bars_empty else left

    def look(self) -> Observation:
        self._now()
        self.counts["looks"] += 1
        s = self._observation(self.clock.now + LOOK_LAG, self.want_ropes, self.counts)
        self.clock.sleep(LOOK_S)
        return s

    def observe(self, ropes: bool | None = None) -> Observation:
        """The screen now as a look sees it, without the time a look takes: the continuous feed's frames
        (localization.feed.SyncFeed, whose own process pays for them). Not one of her looks: counted apart
        (`frame_counts`)."""
        if self.guard is not None:
            self.guard()
        self.world.advance(self.clock.now)
        self.frame_counts["frames"] += 1
        return self._observation(self.clock.now, self.want_ropes if ropes is None else ropes, self.frame_counts)

    def _observation(self, t: float, ropes: bool, counts: dict) -> Observation:
        """What the screen shows now (the world advanced to the clock), as taken at `t`: what a Lie Detector test's
        window covers left out while it's on screen (`_cover`), and every look failing as another map in the Truth
        Booth (`_in_booth`), as Sim.fail_frames fails them."""
        w, (x, y) = self.world, self.world.her()
        her = self.her_on_screen()
        cover = self._cover(self.clock.now)
        frame = _BLANK.copy().view(Frame)  # 0.3 ms, against 2.5 to fill a new one with SKY: the same pixels
        frame.screen = self._draw(frame, her, x, y, cover)
        found = self._ropes(her, x, y, cover) if ropes else []
        unfound = Noise.during(self.noise.unfound, w.t)
        seen = not (unfound or Noise.during(self.noise.tag_hidden, w.t) or _inside(her, cover))
        counts["tag hidden"] += not seen
        s = Observation(t=t, frame=frame, tag=her if seen else None, hp=self._hp(), mp=self._mp(),
                        ground=self._ground(her) if seen else None, dot=self._dot(counts), others=self._others(),
                        ropes=found)
        if TRUE_PLACE and not unfound:  # (her tag where her feet put it, hidden or not: Located.tag)
            s.tag, s.located = her, self._located(her, seen)
        s.exp, s.exp_box = exp_pixels(w.exp), self._exp_box()
        s.hp_box, s.lv_box = self._hp_box(), self._lv_box()
        if w.chat_box is not None:  # her chat box as the game shows it (Realism.chat; None: not read, as before)
            s.chat = ChatBox(w.chat_box)
        if Noise.during(self.noise.exp_hidden, w.t):  # the cursor over the number changes its pixels as it comes
            s.exp = s.exp.copy()                       # and goes, as in game (and a kill under it the rest)
            s.exp[:, 20:50] = True
        if self._in_booth(self.clock.now):
            s.bad, s.tag, s.dot, s.others, s.ropes = IN_THE_BOOTH, None, None, [], []
        return s

    def _cover(self, t: float) -> tuple[float, float, float, float] | None:
        """The window of the Lie Detector's test on screen at clock time t (a cycle's: Sighting.shown), in look-frame px
        (lie_window); None: none is."""
        for s in self.sightings:
            if (test := s.shown(t)) is not None:
                return lie_window(test)
        return None

    def _in_booth(self, t: float) -> bool:
        """Whether she's in the Truth Booth at clock time t (a cycle's: Sighting.booth_at), another map."""
        return any(s.booth_at is not None and t >= s.booth_at for s in self.sightings)

    def _located(self, her: tuple[int, int], seen: bool) -> Located:
        """Her place as the world has it, as localization.locate's Located (TRUE_PLACE): her feet's map place, the
        platform she stands on (none in the air or on a rope), her mode, placed by her tag (carried where it's hidden:
        her tag on screen where her feet put it all the same, as the localizer's)."""
        w = self.world
        mode = w.mode if w.mode in ("ground", "air", "rope") else "air"
        return Located(view=(0, 0), view_sure=False, feet=(float(her[0]), float(her[1])), tag=her,
                       x=w.x, y=w.y, platform=w.plat if mode == "ground" else None, mode=mode,
                       how="tag" if seen else None, confidence=1.0)

    def glance(self) -> tuple[tuple[float, float] | None, float]:
        self._now()
        self.counts["glances"] += 1
        dot, hp, self.seen_at = self._dot(), self._hp(), self.clock.now
        self.clock.sleep(GLANCE_S)
        return dot, hp

    def _ground(self, her: tuple[int, int]) -> tuple[int, int]:
        """terrain.ground_extent's answer: the screen x range (half size) of the grass she stands on, which
        ends GRASS_OVERHANG px inside her platform's real ends, and the screen's edges where they're off
        it. Under her feet in the air or on a rope there's no grass: (her x, her x)."""
        w = self.world
        if w.mode != "ground" or w.plat is None:
            return her[0], her[0]
        hx, p = SCALE * her[0], w.plat
        left = (hx + (p.left - w.x) * SCREEN_SCALE - GRASS_OVERHANG) / SCALE
        right = (hx + (p.right - w.x) * SCREEN_SCALE + GRASS_OVERHANG) / SCALE
        return max(0, min(her[0], round(left))), min(FRAME[1] - 1, max(her[0], round(right)))

    def chat_line(self) -> ChatLine:
        """The message bar's game line (World.chat: a refusal of hers on a rope), as Eyes.chat_line reads it: its text
        read anew (CHAT_OCR_S) only when it's another line than the last read."""
        self._now()
        line = ChatLine(self.world.chat[1] if self.world.chat is not None else "", None, self.clock.now)
        new = bool(line.text) and line.text != getattr(self, "_chat_read", "")
        self._chat_read = line.text or getattr(self, "_chat_read", "")
        self.clock.sleep(CHAT_S + (CHAT_OCR_S if new else 0.0))
        return line

    def messages(self) -> str:
        self._now()
        text = "\n".join(self.world.recent_messages())
        self.clock.sleep(MESSAGES_S)
        return text

    def _capture(self) -> np.ndarray:
        """The client's whole picture at 1366x768 (RGB) as far as the simulator draws it (the key check's,
        behavior.keycheck, and her stat window's, behavior.statcheck): a plain scene, the KEY BINDINGS window over it
        while the world has it open (World.key_window), its keys' functions as World.binding_view has them, drawn from
        the game's pictures (perception.keybindings.compose) and read as in game; her stat window over it while that's
        open (World.stat_window, its DETAIL panel with World.stat_detail), her stats drawn in its cells
        (`stat_values`, perception.stat_window.compose), found as in game and its text read by `stat_ocr`."""
        from ..perception import keybindings
        from ..perception import stat_window
        self._now()
        self.counts["captures"] = self.counts.get("captures", 0) + 1
        frame = (keybindings.compose(self.world.binding_view(), preset=1) if self.world.key_window
                 else _plain_client())
        if self.world.stat_window:
            drawn = stat_window.compose(self.stat_values(), base=frame, detail=self.world.stat_detail)
            frame = drawn.frame
            self._stat_drawn = [drawn, *self._stat_drawn[:3]]
        self.clock.sleep(CAPTURE_S)
        return frame

    def stat_values(self) -> dict:
        """Her stats as her stat window shows them in this world: her level and HP as her HUD shows them (shown_level,
        shown_hp), her MP of the character's (its `mp`, else config.toml's 623), her W.DEF the character's DEF
        (World's DEFENCE where it has none), her AVOID its evasion (EVADE_ACC where none), and the rest the thief's of
        2026-10-28 as near as known (not read live yet: the simulator decides nothing by them)."""
        from ..motion import physics
        from .world import DEFENCE, EVADE_ACC
        c = self.world.character
        mp = int(round(c.mp)) if c.mp else int(round(physics.CHARACTER.mp))
        if c.magic is not None:  # (the magician: her stat window as read 40 times on 2026-11-02, her_stats.json)
            return {"name": "RiceBaby", "job": "Wizard (Ice,Lightning)", "level": self.shown_level(),
                    "hp": self.shown_hp(), "mp": (int(round(self.world.mp * mp)), mp), "str": 5, "dex": 5, "int": 143,
                    "luk": 28, "attack": (23, 30), "wdef": int(round(c.defence if c.defence is not None else DEFENCE)),
                    "magic": 126, "mdef": 75, "acc": 70, "eva": int(round(c.avoid if c.avoid is not None else 0)),
                    "speed": int(round(physics.CHARACTER.speed)), "jump": int(round(physics.CHARACTER.jump))}
        return {"name": "BugBaby", "job": "Rogue", "level": self.shown_level(), "hp": self.shown_hp(),
                "mp": (int(round(self.world.mp * mp)), mp), "str": 4, "dex": 25, "int": 4, "luk": 120,
                "attack": (60, 75), "wdef": int(round(c.defence if c.defence is not None else DEFENCE)),
                "magic": 10, "mdef": 50, "acc": 85, "eva": int(round(c.evade or EVADE_ACC)),
                "speed": int(round(physics.CHARACTER.speed)), "jump": int(round(physics.CHARACTER.jump))}

    def stat_ocr(self, crop: np.ndarray, box) -> list:
        """The OCR's rows off a crop of a frame of her stat window (perception.stat_window.read's): the texts drawn in
        it, if the crop is of a frame drawn lately (`_stat_drawn`); else none. The real OCR's reading of the game's
        text is tested apart (tests/test_stat_window.py, --slow)."""
        for drawn in self._stat_drawn:
            rows = drawn.ocr(crop, box)
            if rows:
                return rows
        return []

    # --- drawing ------------------------------------------------------------------------------------

    def _draw(self, frame: np.ndarray, her: tuple[int, int], x: float, y: float, cover=None) -> Screen:
        """The monsters (their HP bars drawn into `frame`) and the drops on screen, none whose middle is under `cover`
        (a Lie Detector test's window: `_cover`, look-frame px), nor a hidden monster's bar; and her popups (never
        covered)."""
        u, floor = UNITS_PER_HALF_PX, her[1] - 8
        screen = Screen(heading=self._heading())
        for m, mx, my, alive in self.world.visible_monsters():
            if self._unseen(m, alive):
                continue
            w, h = round(2 * m.half / u), round(m.height / u)
            cx, feet = round(her[0] + (mx - x) / u), round(floor + (my - y) / u)
            # Where its feet are, which way it faces and what it's doing, as the templates tell (a dying
            # one's frames aren't among them): walking, standing, or flinching after a hit.
            way, walking = m.faces(self.world.t) if alive else (m.facing, False)
            pose = ("hit1" if m.flinch_at is not None and self.world.t - m.flinch_at < FLINCH_S
                    else "move" if walking else "stand") if alive else ""
            if pose in ("move", "stand") and self._pose_wrong(m):
                pose = "stand" if pose == "move" else "move"
            fading = self.world.fading(m) if alive else None   # (fading in at its spawn point: Noise.spawn_found)
            mob = Mob(m.kind, cx, feet - h // 2, w, h, 0.9, float(cx), float(feet), way, pose,
                      fading=None if fading is None else round(fading, 3))
            if not (0 <= cx - w // 2 and cx + w // 2 <= FRAME[1]
                    and 0 <= mob.y - h // 2 and mob.y + h // 2 <= PLAY_BOTTOM) or _inside((cx, mob.y), cover):
                continue
            screen.mobs.append(mob)
            if alive and (bar := self.world.drawn_bar(m)) is not None:  # (read empty with Realism.bars_empty: `bar`)
                draw_hp_bar(frame, cx, mob.y - h // 2, bar, STRETCHED.frame_scale)
        screen.popups = self._popups()
        for d in self.world.live_drops():
            iw, ih = ITEM_SIZE.get(d.kind, (18, 18))
            cx, bottom = round(her[0] + (d.x - x) / u), round(floor + (d.y - y) / u)
            item = Item(d.kind, cx, bottom - ih // 2, iw, ih, 0.9)
            if 0 <= cx - iw // 2 and cx + iw // 2 <= FRAME[1] and 0 <= item.y - ih // 2 and bottom <= PLAY_BOTTOM \
                    and not _inside((cx, item.y), cover):
                screen.items.append(item)
        return screen

    def _popups(self) -> list[tuple[int, str]]:
        """The popups over her now (Screen.popups): the touches of the last POPUP_S, MISS or the HP it took."""
        w, out = self.world, []
        for i in range(len(w.touch_log) - 1, -1, -1):
            t, share = w.touch_log[i]
            if w.t - t >= POPUP_S:
                break
            out.append((i, MISS if share <= 0 else str(max(1, round(share * w.character.max_hp)))))
        return out[::-1]

    def _heading(self) -> Reading:
        """Which way she faces as perception.heading reads her picture now: the world's facing, matched as her
        pictures matched on her own frames (0.6, 0.4 ahead); not told on a rope (only her back shows), nor on
        Noise.heading_unsure's share of frames (drawn per tick); the other way on Noise.heading_wrong's."""
        w = self.world
        if w.mode == "rope":
            return Reading(None, why="rope")
        if self.noise.heading_unsure and w.chance("heading") < self.noise.heading_unsure:
            return Reading(None, 0.5, 0.02, "close")
        if self.noise.heading_wrong:
            share, score, margin, runs = self.noise.heading_wrong
            draw = w.chance(f"heading_wrong:{self._pose()}", int(w.t // HEADING_SPELL_S)) if runs else \
                w.chance("heading_wrong")
            if draw < share:
                return Reading(LEFT if w.facing == RIGHT else RIGHT, score, margin)
        return Reading(w.facing, 0.6, 0.4)

    def _pose(self) -> str:
        """Her pose as her picture shows it (for Noise.heading_wrong's runs): in the air, attacking, lying down,
        walking or standing."""
        w = self.world
        if w.mode != "ground":
            return w.mode
        if w.attack_ms[0] <= w.ms < w.attack_ms[1]:
            return "attack"
        return "prone" if "down" in w.held else "walk" if w.vx else "stand"

    def heading(self, obs: Observation) -> Reading:
        """Eyes.heading over the world: what her picture showed when the look's frame was drawn (_heading); not told
        where her name tag wasn't seen."""
        screen = getattr(obs.frame, "screen", None)
        if screen is None or obs.tag is None or not getattr(obs, "tag_seen", True):
            return Reading(None, why="no tag")
        return screen.heading

    def learn_heading(self, obs: Observation, side: str, reading: Reading | None = None) -> bool:
        return False  # the world's facing needs no pictures

    def keep_heading(self, obs: Observation, path) -> bool:
        return False  # no pixels of her to keep

    @property
    def exact_sees(self) -> bool:
        """Whether the feed's misses count as the exact finder's (Noise.exact: localization.worldstate's `_exact_sees`)."""
        return self.noise.exact

    def _pose_wrong(self, m) -> bool:
        """Whether monster `m`'s pose reads wrong now (Noise.pose_wrong), drawn per monster for each spell."""
        w = self.world
        return bool(self.noise.pose_wrong) and w.chance(f"pose:{m.idx}", int(w.t // POSE_SPELL_S)) < self.noise.pose_wrong

    def _unseen(self, m, alive: bool) -> bool:
        """Whether this look misses monster `m` though it shows: fading in at its spawn point fainter than the alpha
        drawn for it (Noise.spawn_found), hit and hiding under its damage numbers
        (Noise.hit_hidden), on her platform by how near her it is (Noise.near_seen: her body over it, as live) or on
        another (Noise.off_seen), or just not found (Noise.detect_miss). All are drawn per monster from the world's
        seeded chances, the hiding once per hit."""
        noise, w = self.noise, self.world
        if not alive and w.realism.dies_late and m.died_at is not None and w.t - m.died_at > DIE_LOST_S:
            return True  # (its death animation isn't among the detector's pictures: lost once it plays)
        if alive and (a := w.fading(m)) is not None and a < noise.found_at(
                noise.spawn_found, w.chance(f"spawn:{m.idx}", int(round(m.born * 1000)))):
            return True  # (fading in at its spawn point, too faint yet for the looks: Noise.spawn_found)
        if alive and noise.hit_hidden and m.hit_at is not None:
            # (the magician's Magic Claw hides it under its own effect: world.SimMagic.hidden, the star's 1-3 s not)
            lo, hi = noise.hit_hidden if w.character.magic is None else w.character.magic.hidden
            if w.t < m.hit_at + lo + (hi - lo) * w.chance(f"hide:{m.idx}", int(round(m.hit_at * 1000))):
                return True
        if alive and (noise.near_seen or noise.off_seen is not None) and (seen := self._near_seen(m)) is not None:
            return self._seen_draw(m) >= seen
        return bool(noise.detect_miss) and w.chance(f"see:{m.idx}") < noise.detect_miss

    def _seen_draw(self, m) -> float:
        """The draw a look finds monster `m` by against Noise.near_seen and off_seen (after _near_seen): its own a look,
        or one a spell (Noise.near_spell by the same bands on her platform, off_spell on another), the spells' phase
        drawn per monster, as live's misses come in runs (world.NEAR_SPELL_1102)."""
        w, noise = self.world, self.noise
        her = w.plat or w.last_plat
        mx = m.at(w.t)
        spell = noise.off_spell if m.platform.id != her.id else \
            next((s for upto, s in noise.near_spell if abs(mx - w.x) < upto), 0.0)
        if not spell:
            return w.chance(f"see:{m.idx}")
        return w.chance(f"seen:{m.idx}", int(w.t / spell + w.chance(f"seen-phase:{m.idx}", 0)))

    def _near_seen(self, m) -> float | None:
        """The chance a look finds monster `m`: on the platform she's on (or last stood on, in the air) by how near her
        it is (Noise.near_seen's first band that holds it, middle to middle), on another Noise.off_seen; None past the
        bands, or without them (off_seen None)."""
        w = self.world
        her = w.plat or w.last_plat
        if her is None:
            return None
        mx = m.at(w.t)  # (first: a jumper's platform is the one it's on then)
        if m.platform.id != her.id:
            return self.noise.off_seen
        dx = abs(mx - w.x)
        return next((seen for upto, seen in self.noise.near_seen if dx < upto), None)

    def _ropes(self, her: tuple[int, int], x: float, y: float, cover=None) -> list[ScreenRope]:
        """Ropes in view as terrain.find_ropes reports them: full-size px, at least 90 px of them showing (under
        `cover`, a Lie Detector test's window in look-frame px, none: the longer part of a rope out from under it)."""
        out = []
        hx, floor = SCALE * her[0], SCALE * (her[1] - 8)
        for r in self.model.ropes:
            rx = round(hx + (r.x - x) * SCREEN_SCALE)
            top = max(0, round(floor + (r.top - y) * SCREEN_SCALE))
            bottom = min(int(1080 * 0.9), round(floor + (r.bottom - y) * SCREEN_SCALE))
            if cover is not None:
                top, bottom = _uncovered(rx, top, bottom, cover)
            if 0 <= rx < 1920 and bottom - top >= 90:
                out.append(ScreenRope(rx, top, bottom))
        return sorted(out, key=lambda r: (r.x, r.top))


def _inside(point: tuple[float, float], box) -> bool:
    """Whether `point` is in `box` ((x0, y0, x1, y1), the right and bottom ends left out; None: nowhere)."""
    return box is not None and box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def _uncovered(x: int, top: int, bottom: int, box) -> tuple[int, int]:
    """The longer part of a rope's on-screen span (full-size px: at x, from `top` to `bottom`) out from under `box`
    (look-frame px), as (top, bottom): the whole span where the box doesn't cover any of it."""
    x0, y0, x1, y1 = (v * SCALE for v in box)
    if not x0 <= x < x1 or bottom <= y0 or top >= y1:
        return top, bottom
    above, below = (top, min(bottom, math.floor(y0))), (max(top, math.ceil(y1)), bottom)
    return max(above, below, key=lambda part: part[1] - part[0])


_BLANK = np.full(FRAME + (3,), SKY, np.uint8)


# --- control -----------------------------------------------------------------------------------------

@dataclass
class Plan:
    id: str
    index: int
    name: str
    events: list
    lead: float          # s before its first key
    length: float        # s from its start to its end
    sent: float
    start: float = 0.0
    end: float = 0.0
    state: str = "queued"  # queued | withdrawn | cut | spliced (another took over from it) | untaken (a splice never
                           # taken: the plan it was for was over first)
    error: str | None = None
    kind: str | None = None   # client.send's: what it is to the player with the Lie Detector alarm up
    alarm: str | None = None  # the Lie Detector error it's answered with: refused at its start, or stopped by the alarm
    seen: float | None = None  # ... the sighting whose alarm that is (its Sighting.at)
    stops: float = math.inf    # when the Lie Detector stops it whatever its own end (_cutoff: a cycle seen while it
                               # runs, her retreat's window over); a splice taking over then or later is never taken
    window: float | None = None  # the end of her retreat's window its keys stop at (the real player's `cutoff`: the
                                 # plan it took first her retreat let through with the alarm up; a splice's, that
                                 # one's); None: none
    parent: str | None = None  # a splice's: the plan it takes over from (client.splice)
    spliced: dict | None = None  # ... and that plan's: what took over from it, at what ms, how late (its result's)
    held: tuple = ()           # a splice's keys held at its start (client.splice's `held`)


@dataclass
class Trace:
    t0: float
    plans: list = field(default_factory=list)    # [t sent, name, events, end_ms]
    cancels: list = field(default_factory=list)  # [t, plan index, withdrawn (not started yet)]
    splices: list = field(default_factory=list)  # [t, plan index, the index of the plan it takes over from, at_ms, taken]
    log: list = field(default_factory=list)

    def at(self, t: float) -> float:
        return round(t - self.t0, 3)


# --- the Lie Detector as the player's watchdog sees it (FakePlayer.lie_detector) ---------------------

# Each first form of a cycle and the test it comes before, by perception.lie_detector's names and the simulator's own
# "countdown box": the mouse mini-game's notice its board, the image quiz's warning its quiz, the countdown's box (the
# spotter's "countdown" at the second of its PLACES, at the right) the Violetta window with the yellow title. A test
# seen first is its own; the Truth Booth (lie_recorder.TRUTH_BOOTH) seen first comes after none.
TEST_OF = {"mini-game notice": "mini-game", "quiz warning": "quiz", "countdown box": "countdown",
           "mini-game": "mini-game", "quiz": "quiz", "countdown": "countdown"}
# ... and the spotter's name for one the simulator alone tells apart, for now: the countdown's box is "countdown", as
# its window is, and the watchdog names a form by the spotter's best score (Watchdog.tick), not by where it shows. The
# alarm's record names the form so (raise_alarm's `form`), and so do the cycle's forms (the watchdog's cycle_forms).
SPOTTED_AS = {"countdown box": "countdown"}
# How long after the first sight of a form its test shows, on the alarm clips of 2026-10-26 to 11-05 (lab/alarm_clips,
# from the first frame the spotter sees the form to the first its test shows over the play area): about 10 s from the
# notice (18 clips), 15 from the countdown's box (13), 30 from the quiz's warning (the one clip that ran to its quiz).
# A test seen first: 0.
TEST_LEAD_S = {"mini-game notice": 10.0, "countdown box": 15.0, "quiz warning": 30.0}
# Each test's window over the play area (perception.lie_detector.OVER_PLAY's forms), about its place there (its
# template's top-left, TEMPLATE_FRAME px): (left, top, right, bottom) px from that place, the right and bottom ends
# left out, as the fixtures in tests/fixtures/lie_detector show them: the Violetta window about its yellow title
# (2026-10-19 00:47:20, at 1920x1080), the board about its header (2026-10-24 21:02:00) and the quiz's box about its
# title (2026-10-25 00:28:28), these two at 1366x768 brought to 1920x1080. The simulator's own table: the answering
# code's boxes (control.alarm.LIE_CURSOR_BOX and the like) are left alone.
TEST_WINDOWS = {"countdown": (-257, -6, 360, 439), "mini-game": (-6, -6, 1062, 838), "quiz": (-80, -21, 398, 274)}
# What a look fails as in the Truth Booth: another map, as perception.eyes fails one whose minimap shows another's
IN_THE_BOOTH = Problem("picture", "the minimap doesn't show this map's picture: another map (the Truth Booth)")


def lie_window(test: str, geo: Geometry = STRETCHED) -> tuple[float, float, float, float]:
    """Test `test`'s window over the play area (TEST_WINDOWS, about its place in OVER_PLAY) in the look frames of a
    client of geometry `geo` (the simulator's: the 1920x1080 window, half size): (x0, y0, x1, y1), the right and
    bottom ends left out."""
    (px, py), (left, top, right, bottom) = OVER_PLAY[test], TEST_WINDOWS[test]
    sx = geo.client[0] / TEMPLATE_FRAME[0] / geo.look_scale
    sy = geo.client[1] / TEMPLATE_FRAME[1] / geo.look_scale
    return (px + left) * sx, (py + top) * sy, (px + right) * sx, (py + bottom) * sy


@dataclass(frozen=True)
class Sighting:
    """One Lie Detector cycle as the player's watchdog has it (FakePlayer.lie_detector): its first form seen `at`, its
    test on screen from `test_at` until `gone_at`, its alarm up from `at` until `clear_at`. The watchdog ends a cycle
    once nothing of it has shown for lie_recorder.END_S and clears an answered one's alarm itself (control.player's
    AUTO_RESUME), but never one that sent her to the Truth Booth. A test the spotter doesn't know (`unseen`: the
    2026-11-05 "Click all bats" quiz) is nothing of the cycle to it: the cycle ends, and its alarm clears, END_S after
    its first form went as the test took its place, the test maybe still on screen. Its times are the fake clock's;
    one that can't be is refused as it's made (ValueError)."""
    at: float                        # the first form seen (raise_alarm's `at`)
    form: str | None                 # its name (TEST_OF's, or lie_recorder.TRUTH_BOOTH); None: not known, nor its test
    test_s: float | None = None      # s from `at` to its test on screen; None: TEST_LEAD_S[form] (0 for a test form)
    answered_s: float | None = None  # s from its test's start until it's off the screen; None: never answered
    booth: bool = False              # its test sends her to the Truth Booth: the alarm never clears by itself
    unseen: bool = False             # its test isn't one the spotter knows: never among its forms, no sign of the cycle

    def __post_init__(self):
        if not isinstance(self.at, (int, float)) or not math.isfinite(self.at):
            raise ValueError(f"a Lie Detector seen at {self.at!r}: a time on the fake clock")
        if self.form is not None and self.form not in TEST_OF and self.form != TRUTH_BOOTH:
            raise ValueError(f"{self.form!r} isn't a form of the Lie Detector's (TEST_OF's: perception.lie_detector's "
                             "names and the countdown's box; or the Truth Booth)")
        for name in ("test_s", "answered_s"):
            s = getattr(self, name)
            if s is not None and not (isinstance(s, (int, float)) and math.isfinite(s) and s >= 0):
                raise ValueError(f"{name} {s!r}: seconds, 0 or more")
        if self.test is None and (self.test_s is not None or self.answered_s is not None or self.booth or self.unseen):
            raise ValueError("a test's time, its answer, the Truth Booth after it or its going unseen needs a form that "
                             "has a test")
        first = self.test is not None and self.form == self.test  # (its test seen first)
        if first and self.test_s not in (None, 0):
            raise ValueError(f"a test seen first ({self.form}) is on screen from its sighting: test_s 0")
        if self.unseen and (first or self.booth):
            raise ValueError("a test unseen comes after a form the spotter knows, its warning, and its Truth Booth "
                             "would be a cycle of its own (lie_detector(at, TRUTH_BOOTH))")

    @property
    def test(self) -> str | None:
        """Its test's form (TEST_OF); None: not known."""
        return TEST_OF.get(self.form)

    @property
    def test_at(self) -> float | None:
        """When its test shows; None: not known (no form, or the Truth Booth seen first)."""
        if self.test_s is not None:
            return self.at + self.test_s
        return None if self.test is None else self.at + TEST_LEAD_S.get(self.form, 0.0)

    @property
    def gone_at(self) -> float | None:
        """When its test is off the screen; None: never (not answered)."""
        test_at = self.test_at
        return None if test_at is None or self.answered_s is None else test_at + self.answered_s

    @property
    def clear_at(self) -> float | None:
        """When its alarm clears, END_S after its test went, without the Truth Booth; with its test unseen, END_S after
        its first form went (as its test showed); None: never."""
        if self.unseen:
            return self.test_at + END_S
        gone_at = self.gone_at
        return None if gone_at is None or self.booth else gone_at + END_S

    @property
    def booth_at(self) -> float | None:
        """From when she's in the Truth Booth (another map): from the first sight if that was of the booth, else once
        her test is over with `booth`; None: never."""
        return self.at if self.form == TRUTH_BOOTH else self.gone_at if self.booth else None

    @property
    def window_s(self) -> float:
        """Her retreat's window from `at`, as the player opens it by the form seen first (control.alarm.
        retreat_window_s: 9 s for the notice, 14 for the countdown's box, 27 for the quiz's warning; 0 for a test seen
        first or no form known). The simulator's looks always have frames: a sighting is always timed."""
        return retreat_window_s(self.form)

    @property
    def closed_at(self) -> float | None:
        """When the player's watchdog sees a test and closes her window (control.player.Alarm.close): its test's
        showing, at its sighting for the Truth Booth seen first; None for a test the spotter doesn't know (`unseen`), or
        none known."""
        return self.at if self.form == TRUTH_BOOTH else None if self.unseen else self.test_at

    def retreat_left(self, t: float) -> tuple[float, str]:
        """Her window left at t, as the player has it (control.player.Alarm.retreat_left): 0 and why once a test has
        closed it (`closed_at`); else the s left of it, and once there are none their words (control.alarm.
        retreat_over), with some what it is."""
        closes = self.closed_at
        if closes is not None and t >= closes:
            return 0.0, f"the {self.test or self.form} is on screen: nothing goes"
        window = self.window_s
        left = self.at + window - t
        return left, (f"her {window:g} s after the {self.form}" if left > 0 else retreat_over(self.form, window))

    def up(self, t: float) -> bool:
        """Whether its alarm is up at t."""
        clear_at = self.clear_at
        return self.at <= t and (clear_at is None or t < clear_at)

    def shown(self, t: float) -> str | None:
        """Its test on screen at t, by its form; None: none is (or its form isn't known)."""
        test_at, gone_at = self.test_at, self.gone_at
        if self.test is None or test_at is None or t < test_at or (gone_at is not None and t >= gone_at):
            return None
        return self.test

    def forms(self, t: float) -> list[str]:
        """The forms seen in the cycle by t, by the spotter's names (SPOTTED_AS; the watchdog's cycle_forms, sorted: a
        set): its first form, its test's once it has shown (not an unseen one's), the Truth Booth's once she's there."""
        seen = {SPOTTED_AS.get(self.form, self.form)} if self.form is not None and t >= self.at else set()
        test_at, booth_at = self.test_at, self.booth_at
        if self.test is not None and test_at is not None and t >= test_at and not self.unseen:
            seen.add(self.test)
        if booth_at is not None and t >= booth_at:
            seen.add(TRUTH_BOOTH)
        return sorted(seen)


class FakePlayer:
    """gamelab.control.client's submit/send/done/wait/cancel, playing the keys on the world."""

    def __init__(self, world: World, clock: Clock, trace: Trace, keys: GameKeys):
        from ..control.player import allowed_keys
        self.world, self.clock, self.trace = world, clock, trace
        self.keys = keys
        self.allowed = allowed_keys(keys)
        self.plans: dict[str, Plan] = {}
        self.order: list[Plan] = []
        self.free_from = clock.now  # after a cancel: the player takes a moment to notice it and stop
        self._sightings: tuple[Sighting, ...] = ()  # the Lie Detector cycles it sees (`lie_detector`), in time order
        self.played: dict[str, tuple] = {}  # plan id -> (its kind, its key and mouse events at clock times) as played
        self.pages: list[list] = []          # whoever is at the PC paged (control.alarm.page): [s, title, text]
        self.pointer = (683, 384)            # where the plans' mouse moves left the pointer (client px): a click's place
        self.kept: list[list] = []           # the recording's saves asked (control.alarm.keep_recent): [s, s, name]
        # it takes splices (can_splice; False: a player started before them, Realism.splices: the harness's
        # `--world no-splices`)
        self.splices = bool(getattr(getattr(world, "realism", None), "splices", True))

    # --- the Lie Detector (client.check_alarm, alarm_up, alarm_age, alarm_retreat; control.alarm.alarm_info) ---------

    def lie_detector(self, at: float, form: str | None = None, *, test_s: float | None = None,
                     answered_s: float | None = None, booth: bool = False, unseen: bool = False) -> Sighting:
        """The player sees the Lie Detector at clock time `at`: a cycle (Sighting) whose first form is `form` (None: not
        known, nor its test), its test on screen `test_s` s after it (None: as measured, TEST_LEAD_S) and answered
        `answered_s` s after it shows (None: never), with `booth` sending her to the Truth Booth, and with `unseen` its
        test one the spotter doesn't know. A run may see several, each once the one before has cleared: one while
        another's alarm is up would be part of that one (ValueError). Added before the plans it is to stop are handed
        over, as a plan's cut is decided when it's handed over (_schedule): one seen before now, or while a plan handed
        over already plays (or is still to), is refused (ValueError), as is a cycle that can't be (Sighting)."""
        s = Sighting(at, form, test_s=test_s, answered_s=answered_s, booth=booth, unseen=unseen)
        if at < self.clock.now:
            raise ValueError(f"a Lie Detector seen at {self.trace.at(at):.3f} s, before now "
                             f"({self.trace.at(self.clock.now):.3f} s)")
        late = [q.id for q in self.order if q.state not in ("withdrawn", "untaken") and q.end > at]
        if late:
            raise ValueError(f"a Lie Detector seen at {self.trace.at(at):.3f} s while {', '.join(late)}, handed over "
                             "before it, plays or is still to: their cuts are decided already")
        end = math.inf if s.clear_at is None else s.clear_at
        for q in self._sightings:
            if s.at < (math.inf if q.clear_at is None else q.clear_at) and q.at < end:
                raise ValueError(f"a Lie Detector seen at {self.trace.at(at):.3f} s while the one seen at "
                                 f"{self.trace.at(q.at):.3f} s is up")
        self._sightings = tuple(sorted(self._sightings + (s,), key=lambda q: q.at))
        return s

    @property
    def sightings(self) -> tuple[Sighting, ...]:
        """The Lie Detector cycles it sees, in time order (added with `lie_detector` alone)."""
        return self._sightings

    def _current(self, t: float) -> Sighting | None:
        """The cycle whose alarm is up at clock time t, if any."""
        return next((s for s in self._sightings if s.up(t)), None)

    @property
    def alarm_at(self) -> float | None:
        """When the player saw the Lie Detector whose alarm is up now (the fake clock); None: none is. Read only: a
        cycle is added with `lie_detector`."""
        s = self._current(self.clock.now)
        return None if s is None else s.at

    @property
    def alarm_form(self) -> str | None:
        """The first form of the Lie Detector whose alarm is up now, as the simulator tells it apart (Sighting.form: the
        countdown's box "countdown box", which the watchdog and alarm_info name "countdown", SPOTTED_AS); None: none
        is, or its form isn't known."""
        s = self._current(self.clock.now)
        return None if s is None else s.form

    def alarm_up(self) -> bool:
        return self._current(self.clock.now) is not None

    def check_alarm(self) -> None:
        if (s := self._current(self.clock.now)) is not None:
            raise client.LieDetectorAlarm(f"Lie Detector seen at {self.trace.at(s.at):.3f} s")

    def alarm_age(self) -> float | None:
        s = self._current(self.clock.now)
        return None if s is None else self.clock.now - s.at

    def alarm_retreat(self) -> tuple[float, float, str | None] | None:
        """control.client.alarm_retreat in a simulated run: while a cycle's alarm is up, (s since its sighting, her
        retreat's window from it, the form seen first: Sighting.window_s and form, as the player's raise_alarm writes
        `retreat_s` and `seen_first`); None while none is up."""
        s = self._current(self.clock.now)
        return None if s is None else (self.clock.now - s.at, s.window_s, s.form)

    def alarm_info(self) -> dict | None:
        """control.alarm.alarm_info in a simulated run: while a cycle's alarm is up, its record as the player's
        raise_alarm writes it (`reason`, `time`, `at` on time.time()'s clock; when its form is known `form`, by the
        spotter's name: SPOTTED_AS, `seen_first`, the countdown's box told apart, and `retreat_s`, her window: Sighting.
        window_s), with `forms`, the forms seen in the cycle so far (Sighting.forms); None while none is up."""
        now = self.clock.now
        s = self._current(now)
        if s is None:
            return None
        at = EPOCH + (s.at - self.clock.start)  # (what time.time() read then: Clock.time)
        info = {"reason": "lie_detector", "time": self.clock.strftime("%Y-%m-%d %H:%M:%S", _REAL["gmtime"](at)),
                "at": round(at, 3)}
        if s.form is not None:
            info.update(form=SPOTTED_AS.get(s.form, s.form), seen_first=s.form, retreat_s=round(s.window_s, 3))
        info["forms"] = s.forms(now)
        return info

    def page(self, title: str, text: str) -> None:
        """control.alarm.page in a simulated run (the safety stop's, through SimPorts' notifier: gamelab.agent's
        Supervisor.run_once): kept, nobody paged."""
        self.pages.append([self.trace.at(self.clock.now), title, text])

    def keep_recent(self, seconds: float, name: str) -> str:
        """control.alarm.keep_recent in a simulated run (out of darts': gamelab.agent's Supervisor.run_once): kept,
        nothing saved."""
        self.kept.append([self.trace.at(self.clock.now), seconds, name])
        return f"the recording's last {seconds:g} s saved (simulated: nothing written)"

    def keep_recent_after(self, delay: float, seconds: float, name: str, then) -> None:
        """control.alarm.keep_recent_after in a simulated run: asked at once, no thread."""
        then(self.keep_recent(seconds, name))

    # --- plans ---------------------------------------------------------------------------------------------------

    def send(self, events=(), *, fps=0, duration_ms=0, crop=None, scale=1, focus=True, lead_ms=100, name="plan",
             end_ms: int | None = None, kind: str | None = None) -> str:
        from ..control.player import validate
        if kind is None:
            self.check_alarm()  # as client.send: none goes out with the alarm up but the kinds the player takes then
        elif kind not in PLAN_KINDS:  # (as client.send: pet food is no kind since 2026-11-16)
            raise ValueError(f"no plan kind {kind!r}; the kinds are {', '.join(PLAN_KINDS)}")
        client.refuse_stopped()  # (as client.send: none while the agent's hard stop holds every input, stop_all)
        self.clock.charge()
        events = [list(e) for e in events]
        capture = {"fps": fps, "duration_ms": duration_ms, "scale": scale, "lead_ms": lead_ms}
        plan = {"events": events, "capture": capture, "focus": focus}
        if end_ms is not None:
            plan["end_ms"] = end_ms
        last = max((e[0] for e in events), default=0)
        p = Plan(f"{name}_{len(self.order):04d}", len(self.order), name, events, lead_ms / 1000,
                 (lead_ms + max(last, end_ms or 0, duration_ms)) / 1000, self.clock.now, kind=kind)
        try:
            validate(plan, self.allowed)
        except ValueError as e:
            p.error = str(e)
        self.trace.plans.append([self.trace.at(self.clock.now), name, events, end_ms])
        self.plans[p.id] = p
        self.order.append(p)
        self._schedule(p, self._after(p))
        self.clock.mark()
        return p.id

    def submit(self, events=(), *, fps=0, duration_ms=0, crop=None, scale=1, focus=True, lead_ms=100,
               name="plan", timeout=120, kind: str | None = None) -> dict:
        return self.wait(self.send(events, fps=fps, duration_ms=duration_ms, crop=crop, scale=scale, focus=focus,
                                   lead_ms=lead_ms, name=name, kind=kind), timeout)

    def can_splice(self) -> bool:
        """The player in a simulated run takes splices (client.can_splice), unless the run says otherwise
        (`splices`: False, the fallback of a player started before them)."""
        return self.splices

    def splice(self, running_id: str, events=(), at_ms: int = 0, held=(), *, end_ms: int | None = None,
               name: str = "plan", kind: str | None = None) -> str:
        """client.splice: plan `running_id`'s keys from `at_ms` of its clock on withdrawn, and this plan's from then (or
        from when the player sees it, SPLICE_SEEN_S after it's handed over, if that's later), the keys held then that
        `held` doesn't have let go, those it has pressed, a 'down' of a key held then left out. Never taken if the plan
        it's for is over (or withdrawn) by the time the player sees it, or stopped by its time (Plan.stops: a Lie
        Detector seen while it runs, her retreat's window over), or if the player refuses it then (`_refusal`, the alarm
        up): that plan ends as it would have, every key let go at its end, as the real player's does, the splice it
        never reached answered 'cancelled' with nothing pressed. A plan queued after that one would start after it, as
        the real player's inbox has it: there mustn't be one (the navigator withdraws it first)."""
        from ..control.player import validate
        if kind is None:
            self.check_alarm()
        elif kind not in PLAN_KINDS:  # (as client.splice)
            raise ValueError(f"no plan kind {kind!r}; the kinds are {', '.join(PLAN_KINDS)}")
        client.refuse_stopped()  # (as client.splice: none while the agent's hard stop holds every input)
        self.clock.charge()
        now = self.clock.now
        old = self.plans[running_id]
        events = [list(e) for e in events]
        last = max((e[0] for e in events), default=0)
        p = Plan(f"{name}_{len(self.order):04d}", len(self.order), name, events, 0.0, max(last, end_ms or 0) / 1000,
                 now, kind=kind, parent=old.id, held=tuple(held))
        plan = {"events": events, "capture": {"fps": 0, "duration_ms": 0, "scale": 1, "lead_ms": 0}, "focus": False}
        if end_ms is not None:
            plan["end_ms"] = end_ms
        try:
            validate(plan, self.allowed)
        except ValueError as e:
            p.error = str(e)
        self.trace.plans.append([self.trace.at(now), name, events, end_ms])
        self.trace.splices.append([self.trace.at(now), p.index, old.index, at_ms, True])
        self.plans[p.id] = p
        self.order.append(p)
        later = [q.id for q in self.order[old.index + 1:p.index] if q.state == "queued" and q.start > now]
        if later:
            raise RuntimeError(f"splice into {old.id} with {', '.join(later)} queued after it")
        seen = max(now + SPLICE_SEEN_S, old.start)
        at = old.start + old.lead + at_ms / 1000
        take = max(at, seen)
        # Its fate decided before the world is touched: over before the player sees it, stopped before its time (the
        # player's halt or her retreat's window: it lets go of every key and answers this 'cancelled'), or refused
        # then: the plan it's for ends as it was, its keys let go there, and this never starts.
        if (old.state in ("withdrawn", "untaken", "spliced") or seen >= old.end - 1e-9 or p.error
                or take >= old.stops - 1e-9 or self._refused_at(p, take) is not None):
            p.state, p.start, p.end = "untaken", math.inf, math.inf
            self.trace.splices[-1][4] = False
            if p.error is None:
                self.trace.log.append(f"{self.trace.at(now):9.3f} (splice {p.id} into {old.id} never taken)")
            self.clock.mark()
            return p.id
        held_then = self._held_at(old, take)
        self.world.withdraw_from(old.id, take)  # (its keys from then on, and its end's release, don't come)
        want = set(p.held)
        for k in sorted(held_then - want):
            self.world.key(take, k, False, p.id)
        for k in sorted(want - held_then):
            self.world.key(take, k, True, p.id)
        old.end, old.state = take, "spliced"
        self._cut_alarm(old)  # (taken over before a sighting it would have run into: answered SPLICED, as the player's)
        old.spliced = {"to": p.id, "at_ms": at_ms, "late_ms": round(max(0.0, take - at) * 1000, 1)}
        self._schedule(p, take, held=want)
        self.clock.mark()
        return p.id

    def taken(self, plan_id: str) -> bool | None:
        """client.taken: whether splice `plan_id` was taken (None while the plan it's for still runs)."""
        p = self.plans[plan_id]
        if p.parent is None:
            return p.state != "withdrawn"
        old = self.plans[p.parent]
        if p.state != "untaken" and self.clock.now < old.end:
            return None
        return old.state == "spliced" and (old.spliced or {}).get("to") == p.id

    def _held_at(self, p: Plan, t: float) -> set:
        """The keys plan `p` holds at clock time t, as it played them (its held keys at its start too: a splice's)."""
        held = set(p.held)
        for e in self.played.get(p.id, (None, []))[1]:
            if e[0] >= t - 1e-9:
                break
            if len(e) == 3 and e[2] in ("down", "up"):
                (held.add if e[2] == "down" else held.discard)(e[1])
        return held

    def done(self, plan_id: str) -> bool:
        p = self.plans[plan_id]
        return p.state not in ("withdrawn", "untaken") and self.clock.now >= p.end

    def wait(self, plan_id: str, timeout: float = 120) -> dict:
        p = self.plans[plan_id]
        if p.state in ("withdrawn", "untaken"):
            raise client.PlayerError(f"plan {plan_id} was withdrawn: no result will come")
        self.clock.charge()
        self.clock.advance_to(p.end + RESULT_LATENCY)
        self.clock.mark()
        if p.error:
            raise client.PlayerError(p.error)
        if p.alarm:
            raise client.LieDetectorAlarm(p.alarm)
        if p.state == "spliced":
            return {"sent": [[round(e[0]), *e[1:]] for e in p.events], "problems": [client.SPLICED],
                    "spliced": dict(p.spliced or {})}
        return {"sent": [[round(e[0]), *e[1:]] for e in p.events],
                "problems": ["cancelled"] if p.state == "cut" else []}

    def cancel(self, plan_id: str) -> bool:
        """Withdraw plan `plan_id` if it hasn't started (True), else cut it short now (False). A plan due
        to start at this very moment hasn't pressed anything yet (the world at time t has taken the key
        events before t, not those at t): it's withdrawn. One cut before the Lie Detector is seen is answered as cut,
        not with the alarm its run past the sighting would have had (_cutoff's `alarm`: wait raised it at the cut, the
        hunt stopping before the Lie Detector showed; found in the review of the rope hang, 2026-11-02)."""
        p, now = self.plans[plan_id], self.clock.now
        if p.state in ("withdrawn", "untaken"):
            return True
        if p.parent is not None and now <= p.start:  # a splice not taking over yet: it and the plan it's for cut now
            old = self.plans[p.parent]
            if old.state == "spliced" and now < old.end:
                self.world.advance(now)
                self.world.withdraw(old.id)
                self.world.withdraw(p.id)
                self.world.release_all(now, p.id)
                old.end, old.state = now, "cut"
                p.start = p.end = now
                p.state = "cut"
                self._cut_alarm(old), self._cut_alarm(p)
                self.free_from = now + START_LATENCY
                self.trace.cancels.append([self.trace.at(now), p.index, False])
                return False
        if now <= p.start:  # not picked up yet: withdrawn
            self.world.withdraw(p.id)
            p.state = "withdrawn"
            withdrawn = True
        elif now < p.end:  # running: stops pressing, lets go of every key
            self.world.advance(now)
            self.world.withdraw(p.id)  # what the world hasn't taken yet won't come
            self.world.release_all(now, p.id)
            p.end, p.state = now, "cut"
            self._cut_alarm(p)
            self.free_from = now + START_LATENCY  # ... and only then picks up the next plan
            withdrawn = False
        else:
            withdrawn = False
        self.trace.cancels.append([self.trace.at(now), p.index, withdrawn])
        self._requeue(p.index)
        return withdrawn

    def _cut_alarm(self, p: Plan) -> None:
        """Plan `p` cut short (cancel) or taken over from (splice): no Lie Detector answer if it ended before the
        sighting that answered it."""
        if p.alarm and p.seen is not None and p.end < p.seen:
            p.alarm = p.seen = None

    def _after(self, p: Plan) -> float:
        """When plan `p` starts: once handed over, and after the plans before it."""
        before = [q.end for q in self.order[:p.index] if q.state != "withdrawn"]
        return max([p.sent + START_LATENCY, self.free_from] + before)

    def _schedule(self, p: Plan, start: float, held=()) -> None:
        """Plan `p`'s keys on the world from `start` (`held`: the keys held then, a splice's: a 'down' of one held is
        left out, and all let go at once if it's refused, as at any plan's end; `splice` refuses one first)."""
        p.start, p.end, p.stops = start, start + p.length, math.inf
        self.played.pop(p.id, None)
        if p.error:  # the real player refuses it without pressing anything
            p.end = start
            if held:
                self.world.release_all(start, p.id)
            return
        cutoff = p.stops = self._cutoff(p, start)
        if cutoff <= start:  # refused for the Lie Detector, nothing pressed
            p.end = start
            if held:
                self.world.release_all(start, p.id)
            return
        played, down = [], set(held)
        for e in p.events:
            at = start + p.lead + e[0] / 1000
            if at >= cutoff:  # stopped by the alarm (or her retreat's window): nothing after
                continue
            if len(e) == 4 and e[1] == "mouse":
                self.pointer = (int(e[2]), int(e[3]))
            elif len(e) == 3 and e[1] == "lbutton":
                if e[2] == "down":
                    self.world.click(at, *self.pointer, p.id)
            elif len(e) == 3 and e[2] in ("down", "up"):
                if e[2] == "down" and e[1] in down:  # (held already: left down, as the player does)
                    continue
                (down.add if e[2] == "down" else down.discard)(e[1])
                self.world.key(at, e[1], e[2] == "down", p.id)
            played.append([round(at, 4), *e[1:]])
        p.end = min(p.end, cutoff)
        self.world.release_all(p.end, p.id)
        self.played[p.id] = (p.kind, played)

    def _cutoff(self, p: Plan, start: float) -> float:
        """When plan `p`, starting at `start`, stops for the Lie Detector (math.inf: it doesn't), as the real player
        has it, cycle by cycle (`sightings`): one running when a cycle is seen stops then, whatever its kind; one
        starting while a cycle's alarm is up plays only if `_refusal` lets it through, until her window's end
        (Sighting.window_s from that sighting: the player's `cutoff`), or the test's showing if that comes first
        (Sighting.closed_at: the player's halt on Alarm.closed), and so does every splice taking over from it; one
        starting once it has cleared plays as any. Cut at the test's showing, or a Lie Detector cursor's or OK's plan
        at her window's end, it's answered with player.RETREAT_CLOSED, as the real player's (her retreat at its
        window's end with no error, a problem alone). Sets `p.alarm` to the error it's answered with, `p.seen` to the
        sighting that answered it, and `p.window` (her retreat's window, for the splices into it: RETREAT_SPLICE)."""
        from ..control.alarm import LIE_DETECTOR_ERROR, RETREAT
        from ..control.player import RETREAT_CLOSED
        p.alarm = p.seen = None
        p.window = None if p.parent is None else self.plans[p.parent].window
        cutoff, closing, s = math.inf, False, self._current(start)
        if s is not None:  # (started with the alarm up)
            if (why := self._refusal(p, start, s)) is not None:
                p.alarm, p.seen = why, s.at
                return start
            if p.kind == RETREAT and p.parent is None:
                p.window = s.at + s.window_s
            cutoff = s.at + s.window_s  # (what the player lets through stops there)
            closing = p.kind != RETREAT  # (past her window no input of any kind: the cursor's and OK's an error)
            if s.closed_at is not None and s.closed_at < cutoff:  # (the test on screen first: its halt)
                cutoff, closing = s.closed_at, True
        later = min((q.at for q in self._sightings if q.at > start), default=math.inf)  # (the next cycle: it stops it)
        if later < cutoff:
            if p.end > later:
                p.alarm, p.seen = LIE_DETECTOR_ERROR, later
            cutoff = later
        elif closing and p.end > cutoff:
            p.alarm, p.seen = RETREAT_CLOSED, s.at
        return cutoff

    def _refusal(self, p: Plan, start: float, s: Sighting) -> str | None:
        """Why the player refuses plan `p` at `start`, cycle `s`'s alarm up then (the error it's answered with; None: it
        plays), as control.player has it (Player.run, Player._splice_refusal): any but the kinds that go then
        (alarm.PLAN_KINDS), and those as player.alarm_refusal lets them through for her window (Sighting.retreat_left:
        none once it's over or a test is on screen, the gate shut on the Lie Detector cursor's and OK's then:
        player.INPUT_CLOSED), with a splice's keys held as it takes over (`held`) among its presses (her retreat's; the
        Lie Detector cursor's and OK's hold none, player.LIE_SPLICE); and her retreat taking over from a plan held to no
        window of hers (player.RETREAT_SPLICE). A splice is held to it only with a cycle's alarm up as it takes over
        (`_refused_at`), where the real player holds one to it too for a plan let through with the alarm up that still
        plays after its cycle cleared (Player._splice_refusal's `during`): the same answers while every plan let through
        stops before its cycle clears (at her window's end or the test's showing, `_cutoff`; the clear END_S after the
        test was answered), as it does but for a test the spotter doesn't know (`unseen`) shown sooner than END_S before
        her window's end, where a splice with no kind into her retreat after the clear is taken here and refused there
        (LIE_DETECTOR_ERROR): no scenario or test splices then."""
        from ..control.alarm import LIE_CURSOR, LIE_DETECTOR_ERROR, LIE_OK, RETREAT
        from ..control.player import LIE_SPLICE, RETREAT_SPLICE, alarm_refusal
        if p.kind not in PLAN_KINDS:
            return LIE_DETECTOR_ERROR
        if p.parent is not None and p.kind == RETREAT and self.plans[p.parent].window is None:
            return f"{LIE_DETECTOR_ERROR}: {RETREAT_SPLICE}"
        held = sorted({k for k in p.held if k in self.allowed})
        if held and p.kind in (LIE_CURSOR, LIE_OK):
            return f"{LIE_DETECTOR_ERROR}: {LIE_SPLICE} ({', '.join(held)} held)"
        plan = {"kind": p.kind, "events": [[0, k, "down"] for k in held] + p.events,
                "capture": {"lead_ms": round(p.lead * 1000)}}
        left, over = s.retreat_left(start)
        why = alarm_refusal(plan, self.keys, left, over=over, closed=left <= 0)
        return None if why is None else why if why.startswith(LIE_DETECTOR_ERROR) else f"{LIE_DETECTOR_ERROR}: {why}"

    def _refused_at(self, p: Plan, t: float) -> str | None:
        """`_refusal` of plan `p` at clock time t, by the cycle whose alarm is up then (None: none is, or it plays)."""
        s = self._current(t)
        return None if s is None else self._refusal(p, t, s)

    def _requeue(self, index: int) -> None:
        """Plans queued after `index` start as soon as the ones before them are done."""
        for q in self.order[index + 1:]:
            if q.state != "queued" or self.clock.now > q.start:
                continue
            start = self._after(q)
            if abs(start - q.start) > 1e-9:
                self.world.withdraw(q.id)
                self._schedule(q, start)


class SimPorts:
    """The agent's ports (gamelab.agent.ports.Ports) in a simulated run, for the Supervisor that runs a scenario's hunt
    and the parker it may run (behavior.retreat.retreat_to_safety): the game's window there, not minimized and in front;
    the Lie Detector alarm the fake player's (FakePlayer.alarm_info); the player up; the fake clock; and a page kept as
    control.alarm.page's is in a simulated run (FakePlayer.page), at once: no thread, so `flush` has nothing to wait
    for. Duck-typed: the simulator imports nothing of gamelab.agent for them."""

    def __init__(self, player: FakePlayer):
        self.player = player
        self.window = types.SimpleNamespace(present=lambda: True, minimized=lambda: False, in_front=lambda: True)
        self.alarm = types.SimpleNamespace(info=player.alarm_info)
        self.input = types.SimpleNamespace(up=lambda: True)
        self.clock = player.clock
        self.notifier = types.SimpleNamespace(page=self._page, flush=lambda timeout=None: True)

    def _page(self, title: str, text: str, critical: bool = True, kind: str = "hunt_stop") -> None:
        self.player.page(title, text)


# --- putting the fakes in place ----------------------------------------------------------------------

@contextmanager
def patched(clock: Clock, player: FakePlayer, folder: Path) -> Iterator[None]:
    """Fake time and the player, point every gamelab path under gamelab/lab (module globals, and function
    defaults) at `folder`, and make anything that would reach the game, or write under the real
    gamelab/lab, raise SimViolation; all restored on the way out. Only modules already loaded are
    redirected (sim.scenarios loads them all first); the write guard catches whatever that misses."""
    undo: list[tuple[object, str, object]] = []

    def put(obj, name, value):
        undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def refuse(what):
        def fn(*a, **k):
            raise SimViolation(f"{what} called during a simulated run")
        return fn

    def moved(value):
        if isinstance(value, Path) and (value == LAB or LAB in value.parents):
            return folder / value.relative_to(LAB)
        return value

    try:
        for name in ("monotonic", "sleep", "time", "perf_counter", "strftime"):
            put(time, name, getattr(clock, "monotonic" if name == "perf_counter" else name))
        for name in ("submit", "send", "done", "wait", "cancel", "check_alarm", "alarm_up", "alarm_age",
                     "alarm_retreat", "splice", "taken", "can_splice"):
            put(client, name, getattr(player, name))
        from ..control import alarm
        put(alarm, "alarm_info", player.alarm_info)
        put(alarm, "page", player.page)
        put(alarm, "keep_recent", player.keep_recent)
        put(alarm, "keep_recent_after", player.keep_recent_after)
        mods = [m for n, m in list(sys.modules.items()) if n.startswith("gamelab") and not n.startswith("gamelab.sim")]
        for mod in mods:
            for name, value in list(vars(mod).items()):
                if moved(value) is not value:
                    put(mod, name, moved(value))
            for fn in _functions(mod):
                if fn.__defaults__ and any(moved(v) is not v for v in fn.__defaults__):
                    put(fn, "__defaults__", tuple(moved(v) for v in fn.__defaults__))
                if fn.__kwdefaults__ and any(moved(v) is not v for v in fn.__kwdefaults__.values()):
                    put(fn, "__kwdefaults__", {k: moved(v) for k, v in fn.__kwdefaults__.items()})
        from .. import paths
        for name, file in (("TOUCHES", "touches.jsonl"), ("STATS", "her_stats.json"), ("SETTINGS", "settings.toml")):
            if getattr(paths, name).parent != folder:  # (her touches, her stats and the settings: the run's own,
                put(paths, name, folder / file)       # wherever a test pointed them, so no run starts from another's
                                                      # or reads the live lab's: gamelab.settings)
        for obj, name, value in _write_guards(LAB):
            put(obj, name, value)
        from maplehelper import win32
        from .. import window
        for name in ("send_key", "send_mouse_button", "send_mouse_move", "foreground_title"):
            if hasattr(win32, name):
                put(win32, name, refuse(f"maplehelper.win32.{name}"))
        for name in ("bring_to_front", "find_game", "client_rect", "foreground_title", "move_cursor", "send_mouse_move",
                     "shows", "minimized"):
            if hasattr(window, name):
                put(window, name, refuse(f"gamelab.window.{name}"))
        from ..analysis import recordings
        put(recordings, "record", refuse("gamelab.analysis.recordings.record"))
        yield
    finally:
        for obj, name, value in reversed(undo):
            setattr(obj, name, value)


def _functions(mod: types.ModuleType) -> Iterator[types.FunctionType]:
    """The functions a module defines: its own, and its classes' methods."""
    for value in list(vars(mod).values()):
        if getattr(value, "__module__", None) != mod.__name__:
            continue
        if isinstance(value, types.FunctionType):
            yield value
        elif isinstance(value, type):
            for attr in vars(value).values():
                fn = getattr(attr, "__func__", attr)  # staticmethod / classmethod
                if isinstance(fn, types.FunctionType):
                    yield fn


def _write_guards(root: Path) -> list[tuple[object, str, Callable]]:
    """Stand-ins for open() and the os calls that change files, refusing any path under `root`."""
    top = os.path.normcase(os.path.abspath(root))

    def inside(path) -> bool:
        try:
            p = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        except TypeError:  # a file descriptor
            return False
        return p == top or p.startswith(top + os.sep)

    def check(what: str, *paths) -> None:
        for path in paths:
            if inside(path):
                raise SimViolation(f"{what}({os.fsdecode(path)!r}) during a simulated run: nothing may be "
                                   f"written under {root}")

    real_open = builtins.open
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def open_(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            check("open", file)
        return real_open(file, mode, *a, **k)

    def os_open(path, flags, *a, **k):
        if flags & writes:
            check("os.open", path)
        return real["open"](path, flags, *a, **k)

    real = {name: getattr(os, name) for name in ("open", "replace", "rename", "remove", "unlink", "mkdir",
                                                  "rmdir", "utime")}

    def one(name):
        def fn(path, *a, **k):
            check(f"os.{name}", path)
            return real[name](path, *a, **k)
        return fn

    def two(name):
        def fn(src, dst, *a, **k):
            check(f"os.{name}", src, dst)
            return real[name](src, dst, *a, **k)
        return fn

    return ([(builtins, "open", open_), (io, "open", open_), (os, "open", os_open)]
            + [(os, n, two(n)) for n in ("replace", "rename")]
            + [(os, n, one(n)) for n in ("remove", "unlink", "mkdir", "rmdir", "utime")])
