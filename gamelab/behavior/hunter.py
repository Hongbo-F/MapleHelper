"""The hunter: the agent that runs hunting objectives on its own (kill one monster, clear the monsters in
reach, and the tours built on them).

The decider (a person, or Claude) picks objectives; the hunter makes the small decisions in a loop:
look at the game, keep the target at the far end of a star's reach, face it, throw (the regular attack, or with
`attack` 'choice' Lucky Seven but to finish a monster and while her MP is under a cast: behavior.attacks), step away
from monsters that get close, loot each kill straight away when it fell on her platform (drops elsewhere are
remembered for the tour to collect), drink a potion when HP gets low, and hand control back when the target is gone,
nothing is left in reach, or the time is up. Her HP staying low (her pet's potions not keeping her up) ends the hunt:
the safety stop (behavior.safety). Every key goes through the gamelab player, so the Lie Detector watchdog stops
everything the moment the game's anti-bot check appears.

It's made of the layers below: Senses (perception and localization: every look), Actions (control:
her keys), a Looter (what she picks up and remembers), and the fight loops (behavior.fight). After every
look, whoever took it, the hunter keeps count of her EXP and her HP: a kill is her EXP going up, its number read
when it changes (perception.exp_number), and the gain's size says what kind it was, or that it was several kills,
or none (localization.gains). It also reads which way she faces off the look's frame (perception.heading) for her
keys (Actions.see), and logs where that tells the other way from her last arrow. And every look's monsters go into her
memory of them (localization.memory: what she has seen anywhere, kept across looks), her kills marking the ones they
were.
"""

import copy
import dataclasses
import json
import math
import random
import time
from collections import Counter, deque
from collections.abc import Callable

import numpy as np

from maplehelper.config import GameKeys

from .. import character as profiles
from .. import paths, telemetry
from ..attack import danger
from ..attack.choice import Attack
from ..attack import reach
from ..attack.reach import LOOK_DOWN, LOOK_UP
from ..control import alarm, client
from ..control.actions import Actions
from ..control.mover import STILL, Mover
from ..control.navigator import Navigator, TopPrice, fresh_touch, rope_at_top
from ..localization.aggro import Aggro
from ..localization.gains import ExpMeter, Gain
from ..localization.mapdata import MapModel
from ..localization.memory import Memory
from ..localization.monsters import Monster, seen_again
from ..localization.pose import Where
from ..localization.scene import Scene
from ..localization.senses import Senses
from ..localization.spawnclock import SpawnClock
from ..localization.worldstate import HP_GAP_S, TOUCH_SAME_S, reading_of, to_scene
from ..motion import physics
from ..perception import drops, exp_number, hp_number, lv_number
from ..perception.eyes import Eyes
from ..perception.exp_number import ExpReading
from ..perception.heading import Reading
from ..perception.hud import exp_changed
from ..perception.touches import DAMAGE, HP, MISS, POPUP
from . import damage, fight
from .attacks import NO_HIT_CLIPS, NO_HIT_PAD_S, Attacks
from .darts import DartWatch, MpWatch, presses_for
from .fight import Report
from .keycheck import CAST_DOUBT, Doubt, KeyCheck, KeyDoubt, MoveWatch, RegularWatch, regular_reach, unquiet
from .ledger import DropStore, Ledger, Wounds
from .looting import Looter, worth_for
from .pet import PetCare
from .bootstrap import Defence, HerStats, session_of_feed
from .safety import (HP_WAIT_S, HpWatch, StopAsked, TooStrong, Touches, kind_of_touch, mob_touch, page_here,
                     reserve_of)
from .chatcheck import ChatCheck, ChatDue
from .statcheck import StatCheck, StatsDue, speed_doubt
from .safety import kinds_of as map_kinds

EXP_MEMORY = 30     # s her EXP gains are kept (exp_events), for kill() to match to its target
POTION_EVERY = 3    # s at least between two potions
# Her pet (it drinks her potions since 2026-10-23; a hungry pet stops) is fed by its fullness (behavior.pet), read once
# (at a moment no monster is within PET_CLEAR of her: the read takes a few s) and followed in time from there. Until
# 2026-10-24 it was fed blind every 10 minutes, and only while hunting: found at fullness 9.
PET_CLEAR = 250  # map units
HP_ZERO = 0.02        # an HP read this low ...
HP_DOUBT_AFTER = 0.3  # ... right after one this high isn't believed at once (_doubt_hp)
HP_ZERO_SHOTS = 5     # frames of such looks saved, to find out why
HIT_EXACT_S = 1.0     # s: a touch's text has her HP number's drop if it read one this soon before (touches come 1.435 s
                      # apart at the least: perception.touches.INVULNERABLE_S)
HP_NUMBER_WAIT_S = 10.0  # s of looks with her HP number never read: said once (the safety stop on her bar then, under
                         # bootstrap.UNREAD_SHARE of it: the perception service not restarted since 2026-10-28, a client
                         # it can't read at, such as the stretched 1920x1080, where it reads none)
# HP: her HP number rising this much or more from one read to the next is a potion drunk (Report.drinks; her pet drinks
# them for her). Her potions heal 150-160 (Meat 160 by the game data, Orange Potions 150), her regen between two reads a
# few HP, a touch takes HP away: on 2026-11-02 rises of 100 or more counted 15 potions in R1's 5.35 minutes and 92 in the
# hour, as the HP her pets' potions gave and the Meat carried (D:/MapleHelper-scratch/rec-analysis/plans/scripts/
# numbers.py). A Red Potion's 50 wouldn't be counted, nor, from the review of 2026-11-02, a rise to a max HP other than
# the read before's: a level's refill (R1 had none: its 15 rises were +160 each).
POTION_RISE_HP = 100
PLAN_DEF_STEP = 5.0  # her DEF for the positioning model (attack.danger) to this (her fit's middle moves a little with
                     # every touch: the places she stands by made again only when it moves this much)
# The safety stop raised at the look or glance it's due at, whoever took it (Senses.checks and glance_checks:
# Hunter._stop_now, _glanced), not only at the next health_check: a mover's settle, a throw's looks and a chain's
# glances ask none, and in the simulator (the review of 2026-10-28: D:/MapleHelper-scratch/safety3/review-safety,
# stops2.py) it came up to 1.4 s late that way, a touch landing in that time in 3 of 42 runs with her pet out of potions
# (one from 183 HP to 61, dead 0.3 s into her retreat). Now 0 s late in all 82 runs of the review's two sets
# (D:/MapleHelper-scratch/safety3/fix/stops3.py); deaths on her way out after it about as many (18 and 7, against 17 and
# 9): what she has left at the stop is what tells (behavior.safety). From her first health_check (a hunt asking after
# her health: `asked`), and not while she retreats (`retreating`: the Lie Detector's way to a safe place isn't cut short
# by it). False: at health_check only, as until then.
STOP_ON_LOOK = True
STOP_WAIT_S = 60.0  # s a hunt holds `gamelab stop` while a look has nothing to act on (_stop_waiting)
# s a touch's knock may still be moving her after the look that was told of it, a touch that took HP (a MISS doesn't
# move her: 0 units at the median on the frames of 2026-10-24..28, where damage moved her 63, p90 122; README, Touches):
# it carries her through the air (0.22 s in the simulator) and she slides on as she lands (180 units/s braked at 800:
# 0.22 s more). A jump keyed from a look in that time comes while she's in the air (and is lost) or still sliding, from
# where she no longer is.
KNOCK_S = 0.45
# What her time up a rope is worth to her hang under its top (`top_price`: control.navigator.HANG_TAKE, the user's
# "sometimes it may make sense to just take the damage if there are a lot EXP to earn by killing off mobs above"): what
# the grind expects a second on the platform at the rope's top (`ground_rate`: behavior.grind, its stop there: the
# monsters there and the belief's at its points, their EXP, her share, her kill time, net of its touches), the EXP
# above; none where the grind has no stop there (nothing to earn above: no touch is worth taking); her hunt's EXP a
# second (behavior.fight.landing_prices: the grind's loop's, Hunter.exp_rate, within its band) where no grind runs.
# False: the hunt's alone (her time worth the loop's rate wherever she is, as the grind's stays and pulls weigh it: the
# marginal value theorem's bar, behavior.patrol). At work/rec-rope2 (the hunt's rate where more, 24 seeds, the touch
# priced as one touch) it took the touch at 67% of her hangs and lost EXP (-2.4%, t -1.51): its price then took a touch
# where the monster stayed at the top and touched her again. On from 2026-11-02 (the user: "keep the rope rule on"),
# with the touch priced as what follows it (control.navigator._touched_again): at the hunt's rate she never took one in
# her standard world (24 seeds), at the EXP above 0.9 a run (all Horny Mushrooms walking past, at 15.2 EXP a second
# above against her hunt's 8.8), EXP -0.7% (t -0.74) against the hunt's rate: level, so the user's words decide it
# (D:/MapleHelper-scratch/recfix/rope-on: m_onF, m_onFP).
TOP_RATE_ABOVE = True
ROPE_SLACK = 12  # map units: off her platform, within this of a rope's x (her dot is good to 11) she's on it, where
                 # only her back shows and her facing isn't read
HEADING_SHOTS_MAX = 200  # crops of her kept in lab/heading where the frame and her last arrow disagreed, at most
# A throw's way is told to the feed as her keys made it (the stance's side: Actions.throw_listeners), and the feed's
# tracker binds the kill its gain tells of to what her attack took that way (localization.tracking._bind). A look whose
# frame shows her facing the other way from her keys, strongly (Actions.see: 'told otherwise'; heading.Reading.strong:
# none of the frames read the wrong way on 2026-10-24 was, and the 5 below were) tells again that way the throws
# keyed since her last arrow, her last hit and the last look whose frame agreed with her keys, RETELL_S back at most
# (`_retell`): nothing has turned her since that anyone saw, and she threw them the way she faces now (her keys' tap
# swallowed). A turn without her keys (her player's own arrow, the simulator's Noise.turned) comes after a look that
# agreed, so the throws before it aren't told again. On the recording of 2026-10-26 00:20 two of 15 kills were bound to
# a live monster on the side she hadn't thrown at so (review of 2026-10-27, D:/MapleHelper-scratch/kplace/review-truth);
# over the four recordings of 2026-10-25/26, 5 of the 25 frames logged so ('heading') came after throws with no arrow
# nor hit between them (the others after an arrow), 6 throws.
RETELL_S = 2.5
TOLD_KEEP = 12  # her last throws told to the feed, kept for `_retell`
# A throw's last look before its key (`_still`: Actions.still), once her lock has been waited out: an EXP gain naming a
# kind in its way shown since the look it was decided on drops it, and the next look decides again. Live on 2026-10-25
# (the hunt of 23:43) she decided each throw on a look taken 0.2-0.34 s after the key before (190 of 229 back-to-back
# pairs had one look between them), then waited out her lock blind: the look a throw was decided on was a median 0.57
# s old at its key, a kill's gain shows 0.15-0.46 s after the key that made it, and 17 throws went out after a gain
# that showed before their key, 6 more before the hunter had read it (21 casts of Lucky Seven: analysis-1025/
# jumps-perception-skeptic/pair.py, looks_between.py, wasted2.py). False: every throw goes as decided.
LAST_LOOK = True
# Out of darts' stop due in the hunt loop (Hunt.run: `doubts_raise`), the game's key bindings checked first (keycheck:
# her Lucky Seven's key moved in the game does what no stars do, no MP and no kill), the stop raised after it if they
# show Lucky Seven on her key; not when the game itself said she's out (the pickup log, the message bar), nor within a
# check's gap (keycheck.CHECK_GAP_S): then at once, as before. False: at once always.
STARS_CHECKED = True
# What her attack key would pick, asked of the game's search as it goes down, nothing changed in her play (`_key_pick`,
# telemetry 'key_pick': the user, 2026-11-05, on the no-hit recordings, D:/MapleHelper-scratch/nohit/judgement.md): an attack
# picks about this long after its key, and her arrow's tap walks her about this far.
KEY_PICK_S = physics.JUMP_LAG + physics.ATTACK_DECIDE_LAG_MS / 2000
TAP_WALK = 6.0
MISS_SAID_S = 1.5    # her attack's MISS popup said once in this long (a look's and the frame's before her next key)
STARS_WAIT_S = 15.0  # ... that check put off (no quiet moment: keycheck) this long at the most, then the stop (her Lucky
                     # Seven held meanwhile, the regular attack instead)
CLOCK_RECORD_S = 60.0  # s between the map's spawn clock's 'spawn_clock' telemetry records (_births; recording only)
AGGRO_RECORD_S = 30.0  # s between her aggro belief's 'aggro' telemetry records (_aggro; recording only)


def _throws_stars() -> bool:
    """Whether the character this process plays throws stars (her Lucky Seven's reach is her star's: keycheck's casts)."""
    from .. import character
    try:
        return character.active().ammo == "throwing stars"
    except Exception:
        return True


def kinds_of(gains: list[Gain]) -> frozenset | None:
    """The kinds of kill a change of her EXP number can be, by the gains it was (localization.gains): those their sizes
    named, or None (any) where one named none, the number couldn't be read yet (no gain), or no kill of the map's
    explains it (a share of a kill another player hurt too: her throw's target's maybe)."""
    if not gains or any(g.odd or None in g.kinds for g in gains):
        return None
    return frozenset(k for g in gains for k in g.kinds)


def feed_reads(events, meter: ExpMeter) -> list[tuple]:
    """Her EXP number's readings in a feed's `events` (worldstate's 'exp_gain' and 'exp_read'), as `meter` takes them:
    (t, reading, changed) each. A meter that has never read the number (a hunt attaching to the perception service
    after it read it: it then hears only its changes) starts from what the first change says the number was before it
    (worldstate's `before`), so that change's gain counts: until 2026-11-02 the first reading came with her first kill,
    and its EXP was lost (R1 of 2026-11-02: 26, behavior.hunt.HuntReport)."""
    reads = [(e.t, reading_of(e.data), e.kind == "exp_gain") for e in events if e.kind in ("exp_gain", "exp_read")]
    first = next((e for e in events if e.kind == "exp_gain" and e.data.get("before")), None)
    if meter.at is None and first is not None and not any(r[0] < first.t for r in reads):
        level, exp = first.data["before"]
        reads.insert(0, (first.t, ExpReading(exp, None, () if level is None else (level,)), False))
    return reads


class Hunter:
    """The agent: her senses, her keys and her looter, and what she did (`report`); runs the fights."""
    stoppable = False  # a hunting command's or a hunt session's (gamelab.agent's Supervisor): its stop asked is read
    vitals = None      # her potions and her death on the phone (behavior.vitals: the command line's; None: not told)
    # Whether her hunt's stop is asked (StopAsked at the next look: `_stop_asked`, `_stop_waiting`; and no game brought
    # forward meanwhile: Senses.hands_off): never by default (a dev command's hunt ends by Ctrl+C in its console: no lab
    # file asks it since S1); a hunt session's Stop's `asked` (`ctl stop`), its own (gamelab.agent.session.Stop).
    stop_asked: Callable[[], bool] = staticmethod(lambda: False)
    # Why nothing more of the agent's own is sent for her hunt now (None: it may go on): never by default; a hunt
    # session's Stop's `stopping` (a held stop, `tour --loop`'s end, or a hard stop), which ends a retreat the hunt makes
    # for itself at her next look, glance or plan (behavior.retreat.away_till_alarm: a key check's), where
    # `_stop_asked`, not asked while she retreats, would wait for the hunt's next look after it; never again once the
    # session is over and she's the agent's idle hunter (gamelab.agent's Supervisor._adopt).
    stopping: Callable[[], str | None] = staticmethod(lambda: None)
    # Who her pages go to, (title, text, critical, kind): whoever is at the PC at once, on the hunt's own thread, by
    # default (safety.page_here: a dev command's, with no agent); the agent's notifier (gamelab.agent.ports.Notifier,
    # given at her build: gamelab.agent.build), each kind of alert to its [alerts] channels on a thread of its own: her
    # key check's pages ("key_check": keycheck, `_doubted`) and her stat window's ("stat_window": statcheck)
    page: Callable[[str, str, bool, str], None] = staticmethod(page_here)
    # Whether her keys' doubts are acted on (behavior.keycheck: the check of the game's Key Bindings, its pages, her
    # regular presses held, a remembered binding marked); False: a hunt's [checks] key_check off (`checks_off`)
    key_checks = True

    def __init__(self, eyes: Eyes, keys: GameKeys, model: MapModel, *, log: Callable[[str], None] = print,
                 low_hp: float | None = None, potion_hp: float = 0.5, skill: bool = False, feed=None,
                 her: danger.Her | None = None, attack: str | None = None, run: HerStats | None = None):
        """`low_hp`: the safety stop's threshold (behavior.safety: her HP under it ends the hunt; 1 or under a share of
        her max HP, over 1 HP; None: her reserve, her profile's hits of the map's largest touch, under `potion_hp`'s with
        a potion key of her own); `potion_hp`: her potion key's (drink_if_low; none bound, her pet drinks them). `feed`:
        what her looks and glances come from (localization.feed.Feed: the perception service's client live,
        localization.service; SyncFeed in the simulator; None: the step on the eyes' own frames, feed.InlineFeed), told
        of her throws. `her`: her max HP, level and DEF as if perception had read them (tests: attack.danger.Her);
        None, as everywhere else: perception reads them (behavior.bootstrap: the feed's newest state at the start if it
        has her HUD's numbers, then every look). `attack`: which attack each throw is (behavior.attacks.MODES:
        'choice', Lucky Seven but to finish a monster and while her MP is under a cast; 'skill', Lucky Seven while she
        has the MP; 'regular'; None: 'skill' with `skill`, else 'regular'), with her MP and Lucky Seven's level from
        config.toml [character]. `run`: the stats of the hunter it takes over from in the same hunt (a session's resume
        after a Lie Detector: gamelab.agent.build.hunter_again): her stats' run goes on (bootstrap.HerStats's `run`)."""
        self.model, self.log = model, log
        c = physics.CHARACTER
        self.potion_hp = potion_hp
        # The safety stop (behavior.safety): her reserve on this map, her profile's hits of the largest touch of its
        # kinds (and those seen on it: `kinds_seen`) at her level and DEF as perception has them (`stats`), raised by her
        # own touches as her HP number measured them (`touches`, her file), worked out again whenever one of those
        # changes (_reserve_check, every look); every look's HP watched against it (`hp_watch`), in HP: her HP number's,
        # else her bar's at her max HP (the HUD's number's; not read: in shares of her bar).
        profile = profiles.active()
        self.safety_hits, self.pet_warning = profile.safety_hits, profile.pet.hp_warning
        # Her Magic Guard's share of a touch (profile.magic_guard) isn't taken off the reserve: it's a toggle, and
        # nothing reads whether it's up (a cast lost, a press that put it off), so a touch may take all of itself.
        self.guard = 0.0
        self.max_mp = c.mp
        self.touches = Touches(paths.of().touches)  # (hers)
        # her max HP, level and DEF, and where from (a W.DEF kept from before this run judged against the perception
        # service's session it looks through: bootstrap.HerStats.window_doubt)
        self.stats = HerStats(paths.of().stats, self.touches.rows, session=session_of_feed(feed), run=run)
        # Her walk and climb: the client's formula at her stat window's SPEED (motion.physics.set_speed; the user,
        # 2026-11-02: "Just use panel, no need to measure."), as her stats file kept it from her last read, else her
        # profile's, at once (no chain of hers runs yet: _speed_start); a read of her stat window later sets it again
        # (_stats_read: _speed_read). `speed_plan`: the SPEED they're planned at (or will be at the next settle) and why
        # ('panel', 'kept', 'profile')
        self.speed_plan: tuple[float, str] = (float(c.speed), "profile")
        self._speed_start()
        self._notes: list[str] = []      # what changed of them since the reserve was last made (_reserve_check)
        self._given(her, feed, eyes)
        self.kinds_seen: dict[str, tuple[float, str]] = {}  # kinds a look saw that the map's spawn list hasn't
        self._kinds_tried: set[str] = set()                  # ... looked up in the game data already
        self.hp_follow = hp_number.Follow()  # her HP number off her own looks (without a feed: the feed's step reads it)
        self.lv_follow = lv_number.Follow()  # ... and her level's digits
        self._hp_box_t: float | None = None  # ... the last look it was seen on
        self._read_max: int | None = None    # ... and the max HP its last read said (a level's refill isn't a potion)
        self._last_touch: tuple[float, int, int] | None = None  # her HP number's last touch: when, HP before, after
        self._first_look: float | None = None  # her first look's time, and whether her HP number not read since ...
        self._unread_said = False              # ... HP_NUMBER_WAIT_S has been said
        self.asked = False       # a hunt has asked after her health (health_check): the stop raised at any look since
        self.retreating = False  # ... but not while she retreats (behavior.retreat.away)
        self._stop_wait = 0.0  # when a look with nothing to act on first met `gamelab stop` (_stop_waiting)
        self._strong: TooStrong | None = None  # the map too strong for her, found once her max HP read (raised once)
        self._strong_asked = False
        own = potion_hp if keys.hp_potion is not None else None  # (her own potion key's: under it, the stop's lower)
        self.hp_watch = HpWatch(potion_hp=own, low_hp=low_hp, max_hp=self.max_hp)
        self._danger_set = None  # (a danger model set by hand: tests)
        self._her: danger.Her | None = None
        self._reserve_key: tuple | None = None
        self._limit_said = ""  # the reserve's threshold as last said (Reserve.limit)
        self._measured: tuple[tuple, dict] = ((None, -1), {})
        self._reserve_check()  # (the reserve, the positioning model's her, and the start line)
        # (her Shape: which monsters her attacks went at, and when what they did shows; the thief's THIEF_SHAPE)
        self.senses = Senses(eyes, model, band=(LOOK_UP, LOOK_DOWN), feed=feed, shape=profile.shape)
        self.senses.log = eyes.log = log  # looks that failed their checks, said in her log (localization.senses)
        self.senses.waits.append(self._stop_waiting)  # (`gamelab stop` with no look to read it at)
        # (nor the game brought forward or set right for her looks once the agent's hard stop has shut its gate: its
        # start's looks too, before she's stoppable; client.stop_all: none begins once it's shut, a bring-forward's
        # check and its act one step, client.while_open; one already under way is waited for, ACT_WAIT_S at most, and
        # one still under way past that, a window not answering, may yet bring the game forward, said in the agent's
        # log)
        self.senses.hands_off = lambda: (self.retreating or (self.stoppable and self.stop_asked())
                                         or client.stopped() is not None)
        self.senses.checks.append(self._stop_now)  # (the safety stop at the look it's due at: STOP_ON_LOOK) ...
        self.senses.glance_checks.append(self._glanced)  # ... and at a glance (a chain's watch: no look for seconds)
        mode = attack or ("skill" if skill else "regular")
        # Another character than the thief (the magician): her profile's attack mix whatever was asked (Magic Claw
        # whenever her MP pays for a cast: Policy.default_mode), her regular attack never (Policy.finish_with_regular:
        # her wand swings up close, not at range), from the ground only where her skill is (AttackSpec.air)
        spell = profile.attacks.get("skill") if profile.klass != "thief" else None
        if spell is not None and mode != profile.policy.default_mode:
            log(f"her attack: {profile.policy.default_mode} ({spell.name} whenever her MP pays for a cast), not {mode}: "
                f"the {profile.klass}'s")
            mode = profile.policy.default_mode
        self._attack_mode = mode
        self.actions = Actions(keys, skill=mode != "regular")
        self.actions.ground_only = spell is not None and not spell.air
        self.senses.keyed = lambda: self.actions.last_key  # a look sees what came of her keys (Senses.fresh_after)
        self.actions.before_play = self._stop_asked
        self.worth = worth_for(model)  # what drops are worth on this map (looting.Worth)
        if note := drops.unknown_note(model):  # its monsters whose drops aren't known, said once
            log(note)
        self.looter = Looter(self)
        self.report = Report()  # what she did (a tour starts a new one at every stop)
        self.exp_made: tuple[float, float] | None = None  # EXP she has made over the grind so far, and in how many s (fight.made_rate)
        self.exp_rate: float | None = None  # EXP a second her hunting makes, as the hunt has it (the grind's loop's rate:
                                            # the landings' prices, behavior.fight.landing_prices); None: not known
        # platform -> EXP a second the grind expects of her there now (behavior.grind's, for `top_price`); None: no grind
        self.ground_rate: Callable[[int], float | None] | None = None
        # Her kills her EXP told of: when, and the kind its gain's size named (None: not known). The last EXP_MEMORY s
        # of them, for kill() to match to its target (`take_exp`), and the latest few for the fights and the ledger to
        # place (`told`).
        self.exp_events: list[tuple[float, str | None]] = []
        self.told: deque[tuple[float, str | None]] = deque(maxlen=64)
        self.exp_gains = 0  # kills her EXP told of, ever (reports are replaced; this isn't)
        self.exp_rises = 0  # her EXP's gains of any size, ever: a share of a kill with a stranger is no kill's size (Attacks.gains)
        self._no_hit_clips = 0  # recordings of her attacks hitting nothing this run (_no_hit)
        self.meter = ExpMeter(model.mob_exp)  # her EXP as read off its number, and what each gain was
        self._exp: np.ndarray | None = None  # the last look's EXP number (text pixels)
        self._last_hp: float | None = None
        self._hp_doubted = False  # the last look's HP read 0 and wasn't believed (_doubt_hp)
        self._hp_zero_shots = 0
        self._last_where: Where | None = None
        # Her last touch (a monster's, MISS or damage: the feed's 'touch' events, perception.touches; with no feed or no
        # popup of hers, her HP dropping): the look that told it (its frame's time, as a hit's was the look's that saw
        # her HP drop), its kind, and when its popup showed ...
        self.hit_at: float | None = None
        self.hit_kind: str | None = None
        self.touch_at: float | None = None
        self.knock_at: float | None = None  # ... and the look that told her last touch that took HP, which knocks her
                                            # back (`knocked`; a MISS moves her not at all)
        self.knock_waited: float | None = None  # ... the knock_at a jump or step last waited out (fight.knocked_move)
        self.aim = None  # her running attack's target, for her pace's hold (fight.Aim: throw_act's _note_aim, pace_of)
        self._last_potion = 0.0
        self.pet = PetCare(self.actions, eyes, log=log)
        # The hunt's bookkeeping from every look and throw (behavior.ledger): the hunt loop reads the drop store,
        # and the fights and the hunt loop her wounds (the monsters she has hurt, finished before she moves on).
        self.drops = DropStore(self.worth)
        self.ledger = Ledger(self, self.drops)
        self.wounds = Wounds(self.ledger)
        # The monsters she has seen anywhere, kept across looks (localization.memory), her kills (the ledger's) marking
        # the ones they were: after the ledger, so a look's kills are in it.
        self.memory = Memory(model, kills=lambda: self.ledger.kills, dead=lambda: self.ledger.dead,
                             theirs=lambda: self.ledger.theirs, moved=lambda: self.ledger.moved)
        # The map's spawn pass (localization.spawnclock), learned from the births every look's feed saw: when a free
        # spawn point of a monster that hurts is about to fill (the hunt loop's spawn guard: behavior.hunt)
        self.spawn_clock = SpawnClock()
        # The monsters she has hurt that chase her (localization.aggro), from every look's feed and her throws: kept for
        # the 3-4 minutes a hit draws, with where each likeliest is and who touched her. Passive: nothing reads it yet
        # (the planner's, to come)
        shape = getattr(self.senses, "shape", None)
        self.aggro = Aggro(model, reach=None if shape is None else (shape.near, shape.ahead, shape.up, shape.down))
        # Her attack a throw (behavior.attacks): every throw's key is its choice, but in mode 'regular'. Her skill cast
        # only at a body seen that her search picks, not dead, not again where it took no effect, where her profile
        # casts nothing at nothing (Policy.unseen 'none': the magician's Magic Claw; Attacks.picks)
        # Her skill's damage as the monsters' bars show it, learned as she hunts and kept in her own file between runs
        # (behavior.damage: the user, 2026-10-29, "The fitted damage should be dynamically updated as grinding goes,
        # and memorized between runs"): the magician's, whose profile has only the formula's prior; the thief's are as
        # measured.
        book = (damage.Book(paths.of().damage, log=log, level=lambda: self.level)
                if spell is not None and keys.magic_claw is not None else None)
        self.attacks = Attacks(model, keys, mode, max_mp=c.mp, level=c.lucky_seven, log=log,
                               kills=lambda: self.ledger.kills, dead=lambda: self.ledger.dead,
                               **({} if spell is None else dict(
                                   skill=Attack(spell.key, spell.hits, int(spell.lo or 1), int(spell.hi or 1),
                                                spell.mp) if keys.magic_claw is not None else None,
                                   magic=spell.defence == "mdd", no_regular=not profile.policy.finish_with_regular,
                                   picks=profile.policy.unseen == "none", book=book,
                                   her_level=lambda: self.level)))
        if book is not None and (said := book.said(spell.key)):
            log(f"her damage: {said}")
        self.attacks.from_ground = lambda: getattr(self.actions, "keyed_ground", False)
        # (what her throws at monsters no look has go by: behavior.presence)
        self.attacks.next_key = lambda: getattr(self.actions, "lock_until", 0.0)
        self.attacks.rate = lambda: fight.made_rate(self)
        self.attacks.touched = lambda s: fresh_touch(self.senses, s, slack=fight.TOUCH_ROUND_S) is not None
        self.attacks.retap = lambda: self.actions.retap()
        self.attacks.gains = lambda: self.exp_rises
        self.attacks.no_hit = self._no_hit
        if mode != "regular":
            self.actions.choose = self.attacks.key
            self.senses.shows = self.attacks.shown_by  # (the look a throw is decided on has the last one's kill)
        # Out of darts (behavior.darts): her Lucky Seven presses and MP bar (the attack choice's), her kills (_gained)
        self.darts = DartWatch(presses_for(model.mob_hp, getattr(model, "mob_pdd", {})))
        self.attacks.darts = self.darts
        # ... not hers where she throws no stars (the magician): its stop never (her casts always take MP; its message
        # bar reads for the rope's refusal kept), her MP watched instead (darts.MpWatch: out of MP, her pet's potions)
        self.mp_watch: MpWatch | None = None
        if spell is not None and not _throws_stars():
            self.darts.presses = 10 ** 9
            self.mp_watch = MpWatch(spell.mp, c.mp)
        # The doubt that her regular attack's key isn't the game's (behavior.keycheck): her regular presses judged by
        # what her looks see of their targets, every mode's (the attack choice's, and the regular attack's alone); on
        # a rope or at its top not judged. In the hunt loop (`doubts_raise`, Hunt.run) a doubt raises KeyDoubt there
        # and the loop runs the check (check_keys); elsewhere her regular presses are held (`hold_regular`).
        self.attacks.watch = RegularWatch(reach_ok=regular_reach)
        if mode != "regular" and keys.lucky_seven is not None and _throws_stars():  # (the thief's casts: her star)
            self.attacks.casts = RegularWatch(presses=CAST_DOUBT, reach_ok=regular_reach, kind="casts")
        self.attacks.roped = lambda: self.darts.roped or self.darts.at_top
        # ... and that her moves' keys are: her jumps not lifting her, her runs not moving her (keycheck.MoveWatch, fed
        # by her navigators' chains: `navigator`); out of darts' stop due, the check first in the hunt loop (her Lucky
        # Seven's key may be another in the game: health_check)
        self.moves = MoveWatch()
        self._misses_said: list[tuple[float, float, float]] = []  # her attack's MISS popups said lately: (t, x, y)
        self.config_keys = keys  # (config.toml's [keys] as the command has them: remembered beside a read, keymap)
        self.keys_read_at: float | None = None  # when a check's read of the game's window last had her keys (this run)
        self._keys_suspected = False  # the remembered binding marked doubted by this run (keys_doubted)
        self._doubts_paged: set[str] = set()  # the doubts' kinds paged outside the hunt loop (once a run each)
        self._pet_doubt = None  # her pet food doubted (PetCare.on_doubt), for health_check to raise in the hunt loop
        self.pet.trusted = self._pet_key_trusted
        self.pet.on_doubt = self._pet_doubted
        self.doubts_raise = False
        self.key_check: KeyCheck | None = None  # (made at the first check)
        # Her stat window (behavior.statcheck): opened, read and closed at a hunt's start (read_stats, from gamelab.
        # __main__'s _hunter) for her W.DEF; put off there (not quiet), raised again in the hunt loop (StatsDue)
        self.stat_check: StatCheck | None = None
        # Her chat box (behavior.chatcheck): collapsed at a hunt's start if it's expanded (collapse_chat, from gamelab.
        # __main__'s _hunter, before her stat window); put off there (not quiet), raised again in the hunt loop (ChatDue)
        self.chat_check: ChatCheck | None = None
        self.refused_dot = None  # her dot (minimap px) at the game's last refusal of her presses on a rope ...
        self.off_tries = 0       # ... and the tries since to get her off it with her dot there
        if LAST_LOOK:
            self.actions.still = self._still
        self._players: dict[int, object] = {}  # the other players on the map as of the last look, by id
        self.facing_seen = Reading(None, why="no look")  # which way the last look's frame showed her facing
        self.told_throws: deque[list] = deque(maxlen=TOLD_KEEP)  # her throws told to the feed: [key, way] (`_retell`)
        self.facing_agreed = -1e18  # ... and the last look whose frame showed her facing as her keys had her
        # Her facing off the frames: looks, told or not (and why), what her keys made of each (Actions.saw), and those
        # that told the other way from her last arrow ('against')
        self.heading_counts: Counter[str] = Counter()
        # The jump throws her stances chose for what their attack reaches (and from 2026-11-01 those up close: 'close',
        # 'tap first'), by why and the jump's kind (fight.log_jump), and how many were logged (their records' `n`)
        self.jump_counts: Counter[str] = Counter()
        self.jumps_logged = 0
        # What her jump attacks' keys are jittered by (fight.jittered: the user's "a bit jitter", 2026-11-01): the
        # system's randomness live; the simulator seeds its own (sim.scenarios.Sim.hunter)
        self.jitter: random.Random | None = random.Random()
        shots = paths.of().heading_shots  # (hers)
        self._shots = len(list(shots.glob("*.png"))) if shots.exists() else 0
        self.senses.listeners += [self._vitals, self._heading, self._others, self._publish, self.ledger.on_look,
                                  self.drops.on_look, self.looter.on_look, self.wounds.on_look, self.memory.on_look,
                                  self._misses,
                                  self.attacks.on_look, self._chat_seen, self._births, self._aggro]
        self.actions.throw_listeners += [self.ledger.on_throw, self.wounds.on_throw, self.memory.on_throw,
                                         self.aggro.throw,
                                         self.attacks.on_throw,  # (a cast's MP)
                                         self._tell_feed,  # (the feed's: whose kills are whose, tracking)
                                         self._key_pick]
        self._feed_throw = self.senses.feed.throw  # (the feed she was made with, as the listener was before)

    def checks_off(self, *, loot: bool = False, key_check: bool = False, out_of_darts: bool = False) -> None:
        """What a hunt's [checks] (lab/settings.toml, read at its start into its policy: gamelab.agent.build gives them
        here, at her build and at a resume's) turn off for her, each named True off for the rest of that hunt (till
        `checks_on`: the agent's, as the hunt's hunter becomes her idle one, agent.supervisor's Supervisor._adopt):
        `loot`, her pickups (no drop gone for, remembered or swept: her looter and drop store take none,
        looting.Looter.off, ledger.DropStore.off; her pick-up key pressed nowhere, her walks' and her chains' neither,
        control.actions.Actions.picks); `key_check`, her keys' doubts (`key_checks`: no check of the game's Key
        Bindings, no page of them, no press held, no remembered binding marked, and out of darts' stop with no check
        first); `out_of_darts`, the out-of-darts and out-of-MP stops (darts.DartWatch.stops, MpWatch.stops: never due,
        the pickup log not read for them). Never the safety stop, the Lie Detector's handling or her pet's care."""
        if loot:
            self.looter.off = self.drops.off = True
            self.actions.picks = False
        if key_check:
            self.key_checks = False
        if out_of_darts:
            self.darts.stops = False
            if self.mp_watch is not None:
                self.mp_watch.stops = False

    def checks_on(self) -> None:
        """Every check `checks_off` turns off on again, as a hunter built with none off has them, once the hunt they
        were off for is over (agent.supervisor's Supervisor._adopt: the session's hunter her idle one now). Left off on
        her idle hunter, her pet food's doubt between hunts (her pet's care, PetCare.on_doubt: `_pet_doubted`) marked
        no remembered binding, where a fresh idle hunter's did (the review of S1V-settings)."""
        self.looter.off = self.drops.off = False
        self.actions.picks = True
        self.key_checks = True
        self.darts.stops = True
        if self.mp_watch is not None:
            self.mp_watch.stops = True

    def look(self, mobs: bool = True, wide: bool = False, loot: bool = False) -> Scene:
        """A look (Senses.look); drops are looked for as her inventory allows (only mesos when every item tab of hers
        is full: Looter.items_full). Not with
        the Lie Detector alarm up (client.LieDetectorAlarm): a hunt that only looks for a while (waiting, standing by)
        stops there too, as at its next key plan, and retreats (behavior.retreat)."""
        client.check_alarm()
        return self.senses.look(mobs, wide, loot, mesos_only=self.looter.items_full)

    def clear(self, kinds=None, **kw) -> Report:
        """Fight the monsters in reach (behavior.fight.clear)."""
        return fight.clear(self, kinds, **kw)

    def kill(self, target: Monster, seconds: float = 30) -> str:
        """Shoot one monster dead and loot it (behavior.fight.kill)."""
        return fight.kill(self, target, seconds)

    def navigator(self, fighting: bool = False, rng: random.Random | None = None) -> Navigator:
        """A navigator for her: `fighting`, she shoots monsters on the way (hunting tours) instead of
        avoiding them; its fighting trips keep clear of the monsters her memory has too (Navigator.remembered)."""
        return Navigator(self.senses, self.actions, self.model, log=self.log, health=self.health_check,
                         escort=fight.FightOnTheWay(self) if fighting else None, rng=rng, memory=self.memory,
                         moves=self.moves, danger=lambda: self.danger, price=self.top_price)

    def top_price(self, pid: int, kind: str) -> TopPrice | None:
        """What her time on platform `pid` is worth and what a touch by `kind` costs her (control.navigator.TopPrice:
        her hang under the top of a rope up to it, HANG_TAKE), as her landings are priced (behavior.fight.
        landing_prices): her EXP a second, the grind's on that platform (TOP_RATE_ABOVE: `ground_rate`, set by
        behavior.grind; 0 where it has no stop there), the hunt's without a grind (or TOP_RATE_ABOVE off); the
        touch's HP (attack.danger's Danger.taken of her max HP) in potions at the user's prices, times the share of her
        touches that hurt; her HP as last read (the safety stop's watch) over its reserve (HpWatch.threshold; None: not
        read) and when, the touch's HP (the reserve's touch of the kind, else Danger.taken's) and the largest of the
        map's (the reserve's first; else the kind's), for the navigator to weigh against every touch the take is priced
        as (control.navigator._take_now). None until her max HP is read."""
        prices = fight.landing_prices(self, self.danger)
        most = self.max_hp
        if prices is None or most is None:
            return None
        rate, words = prices.rate, "the hunt's"
        above = getattr(self, "ground_rate", None)
        if TOP_RATE_ABOVE and above is not None:  # (no stop there: nothing to earn above, no touch worth taking)
            here = above(pid)
            rate, words = (0.0, f"platform {pid}'s, no stop") if here is None else (here, f"platform {pid}'s")
        w = self.hp_watch
        mine = next((t for t in w.reserve.touches if t.kind == kind), None)
        touch_hp = float(mine.hp) if mine is not None else self.danger.taken(kind) * most
        largest = max(touch_hp, float(w.reserve.touch.hp)) if w.reserve.touch is not None else touch_hp
        margin = None if w.hp is None or w.max_hp is None else w.hp - w.threshold(most, self.max_mp)
        return TopPrice(rate, prices.touch(kind) * prices.hurt, margin, words, touch_hp, largest, w.at)

    def knocked(self, s: Scene) -> bool:
        """Whether a touch's knock may still be moving her at look `s`: a look within KNOCK_S before it (or it) was told
        of one that took HP (a MISS knocks nothing)."""
        return self.knock_at is not None and 0 <= s.t - self.knock_at < KNOCK_S

    def invulnerable_until(self) -> float:
        """When she can be touched again after her last touch (time.monotonic's clock: Senses.invulnerable_until, the
        newest touch any look or glance had, perception.touches.INVULNERABLE_S on); -inf with none."""
        return self.senses.invulnerable_until()

    @property
    def max_hp(self) -> float | None:
        """Her max HP: the HUD's number's, once read (behavior.bootstrap); None until then."""
        return None if self.stats.max_hp is None else float(self.stats.max_hp)

    @property
    def level(self) -> int | None:
        """Her level as perception read it (her HUD's LV. digits, else her EXP number); None until then."""
        return self.stats.level

    @property
    def her(self) -> danger.Her:
        """What the positioning model measures a touch against (attack.danger.Her: behavior.bootstrap.HerStats.her, as
        of the last look: _reserve_check)."""
        if self._her is None:
            self._her = self._plan_her()
        return self._her

    @property
    def danger(self) -> danger.Danger:
        """Where touches would cost her (attack.danger.Danger, the map's, for `her` as of the last look)."""
        if self._danger_set is not None:
            return self._danger_set
        return danger.of_map(self.model, self.her)

    @danger.setter
    def danger(self, d) -> None:
        self._danger_set = d

    def _given(self, her: danger.Her | None, feed, eyes) -> None:
        """Her stats to start from: `her`'s (tests), else the feed's newest state's (her HUD's numbers as the perception
        service read them before this command started: live, it runs before any command), else what eyes that know
        the HUD now say of it (`hud_now`: the simulator's, as the service would have read it), else none yet (the
        first look's)."""
        self._start = (feed, eyes)  # (wait_max_hp's)
        if her is not None:
            self.stats.see_max_hp(int(her.hp))
            self.stats.see_level(her.level, "given")
            self.stats.window = Defence(her.defence, her.defence, her.defence, "stat window", at=time.time())
            self.stats.refit(self.touches.rows)
            return
        hp_of, level, _ = self._hud_state(feed, eyes)
        if hp_of is not None:
            self.stats.see_max_hp(hp_of[1])
        self.stats.see_level(level, HerStats.LV_FROM)

    @staticmethod
    def _hud_state(feed, eyes) -> tuple:
        """Her HUD's numbers as the feed's newest state has them, else as eyes that know the HUD now say (`hud_now`):
        (hp_of, level_of, why: what had none, in words)."""
        newest = getattr(feed, "newest", None)
        try:
            st = newest(float("-inf")) if newest is not None else None
        except Exception:  # (a feed that can't say yet)
            st = None
        if st is not None:
            hp_of = getattr(st, "hp_of", None)
            return hp_of, getattr(st, "level_of", None), (
                "" if hp_of is not None else "the perception service's states carry no HP number: started before this "
                "code, or a client size it reads none at?")
        if (hud := getattr(eyes, "hud_now", None)) is not None:
            hp_of, level = hud()
            return hp_of, level, "" if hp_of is not None else "the eyes' HUD has no HP number"
        return None, None, "no state from the perception service" if feed is not None else "no feed to ask"

    def wait_max_hp(self, seconds: float = HP_WAIT_S, poll: float = 0.1) -> bool:
        """At a hunting command's start (gamelab.__main__'s _hunter), with her max HP not read yet: the feed's newest
        states asked for it every `poll` s, `seconds` at most (the perception service just started, a frame failing its
        checks), her reserve made again with it (said: _reserve_check). Whether it's read; why not in `hp_why`."""
        feed, eyes = getattr(self, "_start", (None, None))
        end = time.monotonic() + seconds
        self.hp_why = ""
        while self.max_hp is None:
            hp_of, level, self.hp_why = self._hud_state(feed, eyes)
            if hp_of is not None:
                self._max_hp_seen(hp_of[1])
                if level is not None:
                    self._level_seen(level, HerStats.LV_FROM)
                break
            if time.monotonic() >= end:
                break
            time.sleep(poll)
        self._reserve_check()
        return self.max_hp is not None

    def _plan_her(self) -> danger.Her:
        """The positioning model's her (bootstrap.HerStats.her): her DEF to PLAN_DEF_STEP, and while her max HP isn't
        read, the map's largest touch at her level and that DEF to take it from."""
        d = self.stats.defence.best
        d = round(d / PLAN_DEF_STEP) * PLAN_DEF_STEP
        largest = max((danger.touch_taken(pad, d, self.stats.touch_level) for pad, _ in self._kinds().values()),
                      default=1)
        her = self.stats.her(largest)
        return danger.Her(her.hp, her.level, d)

    def _kinds(self) -> dict[str, tuple[float, str]]:
        """The kinds her reserve counts: the map's (its spawn list's: safety.kinds_of) and those seen on it."""
        return {**self.kinds_seen, **map_kinds(self.model)}

    def _measured_now(self) -> dict[str, tuple[int, int]]:
        """Her measured touches by kind at her level (Touches.measured), made again only when her level or her touches
        change."""
        at = (self.stats.level, len(self.touches.rows))
        if self._measured[0] != at:
            self._measured = (at, self.touches.measured(self.stats.level))
        return self._measured[1]

    def _reserve_check(self, t: float | None = None) -> None:
        """Her reserve made again if anything it's worked out from has changed since (the map, its kinds and those seen
        on it, her level, her DEF, her max HP, her measured touches, her hits), and the positioning model's her with
        it: said in the log with what changed (`_notes`), and as a telemetry event 'safety'. At the start (none made
        yet) the start line, "safety stop: ...". The map found too strong for her once her max HP is known: kept to be
        raised (`_strong`)."""
        st, kinds = self.stats, self._kinds()
        measured = self._measured_now()
        key = (getattr(self.model, "id", None), tuple(sorted(kinds.items())), st.touch_level,
               (st.defence.low, st.defence.best), tuple(sorted(measured.items())), st.max_hp, self.safety_hits,
               self.guard)
        notes, self._notes = self._notes, []
        if key == self._reserve_key:
            for note in notes:
                self.log(f"  {note}")
            return
        first, old = self._reserve_key is None, self._reserve_key
        was = self._limit_said
        self._reserve_key = key
        self.hp_watch.reserve = reserve_of(kinds, self.safety_hits, st.defence.low, st.touch_level, measured,
                                           self.guard, getattr(self.model, "id", None), frozenset(self.kinds_seen),
                                           st.describe())
        self.hp_watch.max_hp = self.max_hp
        self._her = self._plan_her()
        now = self._limit_said = self.hp_watch.reserve.limit(self.max_hp)
        if first:
            self.log(f"safety stop: {self.hp_watch.describe(self.max_hp, self.max_mp)}")
        else:
            why = "; ".join(notes) or self._changed(old, key)
            if now != was:
                text = f"the safety stop now {now} (was {was.removeprefix('under ')}): {why}"
            elif notes:
                text = f"{why} (the safety stop as it was: {now})"
            else:
                text = None
            if text is not None:
                self.log(f"  {text}")
                telemetry.emit("event", kind="safety", text=text)
        if self.max_hp is not None and not self._strong_asked:
            self._strong_asked = True
            self._strong = self.too_strong()

    def _changed(self, old: tuple, new: tuple) -> str:
        """What changed between two of _reserve_check's keys, in words (where nothing noted it)."""
        parts = ("the map", "the kinds counted", "her level", "her DEF", "her measured touches", "her max HP",
                 "her hits", "Magic Guard's share")
        said = [f"{what} ({self.model.name})" if what == "the map" and getattr(self.model, "name", None) else what
                for what, a, b in zip(parts, old, new) if a != b]
        return ", ".join(said) or "nothing"

    def too_strong(self) -> TooStrong | None:
        """Whether the map's monsters are too strong for her (behavior.safety.TooStrong): with no `--low-hp`, her
        reserve at her max HP (her MP full) at or over her pet's warning there, where her pet keeps her HP: the stop would
        end the hunt at once. Not known while her max HP isn't read (None). A command that hunts raises it before it
        hunts if it's known by then (gamelab.__main__), else the look that reads her max HP does (_stop_now)."""
        w, m = self.hp_watch, self.max_hp
        if w.low_hp is not None or m is None:
            return None
        th = w.threshold(m, self.max_mp)
        if th < self.pet_warning * m:
            return None
        return TooStrong(th, m, self.pet_warning, w.words(m, self.max_mp))

    def health_check(self, s: Scene) -> None:
        """Asked at every look of a fight, a trip and a pass of the hunt loop: her potions and her pet's food
        (drink_if_low), and the safety stop: her HP under her reserve on two looks DEBOUNCE_S apart, or under one touch
        two looks in a row (`hp_watch`, which every look feeds) raises behavior.safety.SafetyStop, once. Until 2026-10-26
        under `low_hp` (30% in a tour) it stopped the fight at once, "HP low", and the tour or the hunt loop sent her to
        rest on the chair; until 2026-10-28 the stop was 65% for 2 s over 3 looks. Then out of
        darts (behavior.darts: `darts`, which her attack choice feeds): her Lucky Seven presses taking no MP and
        killing nothing for long raise OutOfDarts, once, with what the pickup log says then; a stretch of them long
        enough has the log read (DartWatch.asks: if the game says she's out, the stop comes sooner). A stretch of 3
        and more has the message bar read (DartWatch.asks_chat), and the game's refusal there starts it again
        (_hear_chat): on a rope, she's got off it. From the first, the safety stop is raised at any look it's due at
        too (`_stop_now`). A hunt's [checks] (`checks_off`) take out of darts' and out of MP's stops away
        (out_of_darts: DartWatch.stops, MpWatch.stops), and her keys' doubts (key_check: `_doubted` acts on none, and
        out of darts' stop comes with no check of the key bindings first); never the safety stop."""
        self.asked = True
        self.drink_if_low(s)
        if (stop := getattr(self, "_strong", None)) is not None:  # (found at the look that read her max HP)
            self._strong = None
            raise stop
        if (stop := self.hp_watch.due()) is not None:
            raise stop
        if self.darts.asks_chat():
            self._hear_chat(s)
        if self.darts.asks():
            said = self._messages()
            self.darts.hear(said)
            lines = " / ".join(line for line in said.splitlines() if line.strip()) or "nothing"
            self.log(f"  {self.darts.shown} Lucky Seven presses in a row took no MP: the pickup log reads {lines}")
        if (mpw := getattr(self, "mp_watch", None)) is not None and (stop := mpw.due(time.monotonic())) is not None:
            raise stop  # (the magician's: her MP under a floor for long, her pet's MP potions out: darts.OutOfMp)
        if (stop := self.darts.due(time.monotonic())) is not None:
            if stop.said is None:
                stop.heard(self._messages())
            watch = getattr(getattr(self, "attacks", None), "watch", None)
            if (STARS_CHECKED and getattr(self, "doubts_raise", False) and getattr(self, "key_checks", True)
                    and not stop.told and watch is not None and watch.may_check(time.monotonic()) is None):
                self.log(f"  {stop}: the key bindings checked first (her Lucky Seven's key may be another in the game)")
                raise KeyDoubt(Doubt.stars(stop, time.monotonic()))
            raise stop
        watch = getattr(getattr(self, "attacks", None), "watch", None)  # (her regular attack's key: behavior.keycheck)
        if watch is not None and (doubt := watch.due()) is not None:
            self._doubted(doubt)
        casts = getattr(getattr(self, "attacks", None), "casts", None)  # (... her Lucky Seven's)
        if casts is not None and (doubt := casts.due()) is not None:
            self._doubted(doubt)
        moves = getattr(self, "moves", None)  # (her moves' keys: behavior.keycheck.MoveWatch)
        if moves is not None and (doubt := moves.due()) is not None:
            self._doubted(doubt)
        if (doubt := getattr(self, "_pet_doubt", None)) is not None:  # (her pet food's: PetCare.on_doubt)
            self._pet_doubt = None
            self._doubted(doubt)
        if (watch is not None and getattr(watch, "deferred", None) is not None and watch.deferred.kind == "stars"
                and time.monotonic() - watch.deferred.known > STARS_WAIT_S):  # (out of darts' stop waits no longer)
            stop, watch.deferred, watch.skill_held = watch.deferred.stop, None, False
            self.log(f"  the key check put off for {STARS_WAIT_S:.0f} s: out of darts' stop")
            self.keys_doubted("stars", f"the key check put off for {STARS_WAIT_S:.0f} s")
            stop.at = time.monotonic()
            raise stop
        if (watch is not None and watch.deferred is not None and self.doubts_raise and unquiet(self, s) is None
                and (doubt := watch.again(time.monotonic())) is not None):
            self.log("  the key check put off: a quiet moment now")
            raise KeyDoubt(doubt)  # (a check put off: tried again at a quiet look, keycheck.KeyCheck._defer)
        cc = getattr(self, "chat_check", None)  # (her chat box's collapse put off: behavior.chatcheck)
        if (cc is not None and cc.pending and self.doubts_raise and cc.again(time.monotonic(), s)
                and unquiet(self, s) is None):
            self.log("  the chat box's collapse put off: a quiet moment now")
            raise ChatDue(s)  # (the hunt loop collapses it, this look its first: collapse_chat)
        sc = getattr(self, "stat_check", None)  # (her stat window's read put off: behavior.statcheck)
        if (sc is not None and sc.pending and self.doubts_raise and sc.again(time.monotonic())
                and unquiet(self, s) is None):
            self.log("  her stat window put off: a quiet moment now")
            raise StatsDue()  # (the hunt loop reads it: read_stats)

    # --- her chat box (behavior.chatcheck) --------------------------------------------------------------------------

    def _chat_seen(self, st) -> None:
        """Every look's and glance's state while her chat box's collapse is put off (Senses.listeners, `_glanced`): its
        field seen unmarked on them or not (ChatCheck.watch), so ChatDue's quiet look can have the key at once (with
        none watched, in the simulator's crowd a monster came within 250 while the check gathered its own looks, and it
        was put off till 28.7 s; watched, the key at ChatDue's look, 11.4 s in)."""
        cc = getattr(self, "chat_check", None)
        if cc is not None and cc.pending:
            cc.watch(st)

    def collapse_chat(self, at_start: bool = False, look=None, loop: bool | None = None):
        """Her chat box collapsed if it's expanded (chatcheck.ChatCheck.run): at a hunt's start (`at_start`: gamelab.
        __main__'s _hunter, before her stat window's read; `loop`: whether a hunt loop follows, where a collapse put off
        is tried again), and in the hunt loop when a collapse put off there comes due (ChatDue: `look`, the quiet look it
        was raised at). Its outcome. Raises SafetyStop (at every look of it) and client.LieDetectorAlarm."""
        if self.chat_check is None:
            self.chat_check = ChatCheck(self)
        return self.chat_check.run(at_start=at_start, look=look, loop=loop)

    # --- her walk and climb: her stat window's SPEED (motion.physics.set_speed) ----------------------------------------

    def _speed_start(self) -> None:
        """At her hunter's start (no chain of hers runs yet): her walk and climb those of her stat window's SPEED as her
        stats file kept it from her last read ('kept': HerStats.window_read's `speed`, the one her walk and climb were
        set to then), else her profile's ('profile'), at once. A stats file from before 2026-11-02's panel rule keeps
        none: its read's SPEED is judged as a read would be against her profile's (statcheck.speed_doubt), said where
        it isn't taken."""
        profile = float(physics.CHARACTER.speed)
        taken = self.stats.window_read.get("speed")  # (the SPEED taken from her last read ...)
        read = (self.stats.window_read.get("read") or {}).get("speed")  # (... and the one it showed)
        speed = why = None
        if isinstance(taken, (int, float)):
            speed, why = float(taken), speed_doubt(float(taken), float(taken))  # (in the client's range)
        elif isinstance(read, (int, float)):
            speed, why = float(read), speed_doubt(float(read), profile)
        if why is not None:
            self.log(f"her stat window's SPEED {speed:g} as her stats file kept it not taken ({why}): her walk and climb "
                     f"her profile's, SPEED {profile:g}")
        if speed is not None and why is None:
            self._speed_set(speed, "kept")
        else:
            self._speed_set(profile, "profile")
        physics.settle()

    def _speed_read(self, speed) -> list[str]:
        """Her stat window's SPEED `speed` (%; None: not read) to her walk and climb: taken ('panel') unless it's no
        read (statcheck.speed_doubt: outside the client's range, or a jump from what's planned and from her stat
        window's last read kept larger than gear gives; or, other than what's planned, not what a second frame read:
        StatCheck.speed_again), then said and the SPEED planned kept. Taken, her walk and climb are its own from the
        next settle (physics.propose: read_stats settles at once at a hunt's start; in the hunt loop, StatsDue, the
        loop's next pass or a navigator's, where no chain of hers runs). What to say of it."""
        if speed is None:
            return []
        planned = self.speed_plan[0]
        kept = (self.stats.window_read.get("read") or {}).get("speed")
        why = speed_doubt(float(speed), planned, float(kept) if isinstance(kept, (int, float)) else None)
        again = getattr(getattr(self, "stat_check", None), "speed_again", speed)
        if why is None and float(speed) != planned and again != speed:
            why = "a second frame read " + ("none" if again is None else f"{again:g}")
        if why is not None:
            return [f"her stat window's SPEED {speed:g} not taken ({why}; a misread?): her walk and climb as they were, "
                    f"SPEED {planned:g}"]
        self._speed_set(float(speed), "panel")
        return []

    def _speed_set(self, speed: float, why: str) -> None:
        """Her walk and climb to be SPEED `speed`'s by the client's formula from the next settle (physics.propose:
        `why` 'panel', 'kept' or 'profile'), a change said once it's made (_speed_said)."""
        self.speed_plan = (float(speed), why)
        physics.propose(speed, then=lambda old, new: self._speed_said(old, new, why))

    def _speed_said(self, old: tuple[float, float, float], new: tuple[float, float, float], why: str) -> None:
        """Her planner's walk and climb changed (`old`, `new`: (walk, climb, SPEED)): a line in her log and a 'motion'
        record (old, new, the SPEED and why)."""
        src = {"panel": "her stat window's", "kept": "her stat window's as her stats file kept it",
               "profile": f"her profile's ({profiles.stats_from('speed')} speed)"}[why]
        self.log(f"her walk {old[0]:g} -> {new[0]:g} and climb {old[1]:g} -> {new[1]:g} units/s: SPEED {new[2]:g}, "
                 f"{src}, by the client's formula")
        telemetry.emit("motion", old=[round(old[0], 2), round(old[1], 2)], new=[round(new[0], 2), round(new[1], 2)],
                       speed=new[2], was=old[2], why=why)

    # --- her stat window (behavior.statcheck) ----------------------------------------------------------------------

    def read_stats(self, at_start: bool = False, quiet: bool = True, loop: bool | None = None):
        """Her stat window opened, read and closed if it's due (statcheck.StatCheck.run): at a hunt's start
        (`at_start`: gamelab.__main__'s _hunter; `loop`: whether a hunt loop follows, where a read put off is tried
        again), and in the hunt loop when a read put off there comes due (StatsDue); `quiet` False: no quiet moment
        waited for (`gamelab stats --read`). Its outcome; at a hunt's start, her walk and climb its SPEED's at once (no
        chain of hers runs: physics.settle), in the hunt loop from its next pass. Raises StatWindowStop (the window may
        be open), SafetyStop (at every look of it) and client.LieDetectorAlarm."""
        if self.stat_check is None:
            self.stat_check = StatCheck(self)
        out = self.stat_check.run(at_start=at_start, quiet=quiet, loop=loop)
        if at_start:
            physics.settle()
        return out

    def _stats_read(self, reading, out) -> None:
        """What her stat window read (statcheck.StatCheck.run, `reading`: perception.stat_window.StatReading) to her
        stats (behavior.bootstrap), each checked first (the review of 2026-10-28: a misread was taken as read): its
        level and max HP not her HUD's where both are read (statcheck.disagreement), none of it is taken, said. Else
        her W.DEF hers (HerStats.see_window: the reserve and the positioning model take it, unless it's outside 0 to
        DEF_TOP or her touches don't bear it out: HerStats.window_doubt), kept with her level and this session; her max
        HP if her HUD's number hasn't read, where her HUD's as her stats file last kept it or her HP bar bears it out
        (statcheck.borne); her level if nothing has read it; her max MP her casts are reckoned at (config.toml's until
        now; said), where her MP bar bears it out or it's within statcheck.MP_SPAN of theirs; her SPEED her walk and
        climb's by the client's formula (_speed_read: not where it's no read, statcheck.speed_doubt, said), kept with
        the read; her JUMP said where her profile's, which plans her jumps, differs, with the jump each gives
        (statcheck.moves_notes). Her reserve made again (_reserve_check: what changed said with it)."""
        from ..motion import physics
        from .bootstrap import HerStats as Stats
        from .statcheck import MP_SPAN, borne, disagreement, moves_notes
        st, notes = self.stats, []
        level, most = reading.level, reading.max_hp
        scene = getattr(self.stat_check, "scene", None)
        if (off := disagreement(reading, st)) is not None:
            notes.append(f"her stat window's read not taken: it says {off} (a misread?); her DEF as it was, "
                         f"{st.defence.words()}")
            self._notes.extend(notes)
            self._reserve_check()
            return
        if level is not None and st.level is None:
            if (note := st.see_level(level, Stats.WINDOW_FROM)) is not None:
                notes.append(note)
        if most is not None and st.max_hp is None:
            why = borne(reading.get("hp"), getattr(scene, "hp", None), st.kept_max_hp)
            if why is None:
                if (note := st.see_max_hp(most, Stats.WINDOW_FROM)) is not None:
                    notes.append(note)
            else:
                notes.append(f"her stat window's max HP {most} not taken ({why})")
        mp = reading.max_mp
        if mp is not None and mp > 0 and float(mp) != float(self.max_mp):
            why = borne(reading.get("mp"), getattr(scene, "mp", None), self.max_mp, MP_SPAN)
            if why is None:
                notes.append(f"her max MP {mp} by her stat window (was {self.max_mp:g}, config.toml [character] mp): "
                             "her casts reckoned at it")
                self.max_mp = float(mp)
                self.attacks.max_mp = float(mp)
            else:
                notes.append(f"her stat window's max MP {mp} not taken ({why}): her casts reckoned at "
                             f"{self.max_mp:g} as before")
        notes.extend(self._speed_read(reading.get("speed")))
        notes.extend(moves_notes(reading, physics.CHARACTER))
        if reading.wdef is not None:
            session = self.stat_check._session() if self.stat_check is not None else None
            speed, why = self.speed_plan  # (the SPEED her walk and climb are set to from her stat window, if any)
            note = st.see_window(reading.wdef, rows=self.touches.rows, level=level if level is not None else st.level,
                                 session=session, read=reading.values, speed=speed if why != "profile" else None)
            if note is not None:
                notes.append(note)
        self._notes.extend(notes)
        self._reserve_check()

    # --- her regular attack's key (behavior.keycheck) --------------------------------------------------------------

    def _doubted(self, doubt) -> None:
        """Her keys doubted (keycheck: her regular attack took no effect DOUBT_PRESSES times in a row, RegularWatch.due;
        her casts CAST_DOUBT times, the casts' watch; her jumps or runs didn't move her, MoveWatch.due): said in capitals
        and sent as a telemetry event 'key_doubt'; a regular doubt's presses held; in the hunt loop (`doubts_raise`)
        KeyDoubt raised for it to run the check (check_keys), elsewhere whoever is at the PC paged to run `gamelab keys
        --read` (once a run for each kind of doubt: `page`, its alert "key_check") and the remembered binding marked if
        it's the doubt's (keys_doubted). With a hunt's [checks] key_check off (`key_checks`), none of that: said once a
        run for each kind of doubt, and nothing else (no check, no page, no press held, no binding marked)."""
        if not self.key_checks:
            unchecked = self.__dict__.setdefault("_doubts_unchecked", set())
            if doubt.kind not in unchecked:
                unchecked.add(doubt.kind)
                self.log(f"{doubt.text()}: not checked ([checks] key_check is off: no check, no page, nothing held)")
            return
        regular = doubt.kind == "regular"
        text = doubt.text() + (": checking her stars, then the game's key bindings" if regular
                               else ": checking the game's key bindings")
        self.log(text)
        telemetry.emit("event", kind="key_doubt", text=text, presses=len(doubt.presses), number=doubt.number,
                       doubt=doubt.kind)
        if regular:
            self.hold_regular()
        if self.doubts_raise:
            raise KeyDoubt(doubt)
        self.keys_doubted(doubt.kind, "not in the hunt loop: no check")
        if not regular:
            # (paged once a run for each kind: the review of 2026-10-28 had a casts doubt page 8 times in 2.5 minutes,
            # its 3 beeps on the hunter's own thread each time; the regular doubt's hold makes it once already)
            kinds = self.__dict__.setdefault("_doubts_paged", set())
            paged = doubt.kind in kinds
            self.log("  (not in the hunt loop: no check here" + ("; paged already this run)" if paged else ")"))
            if not paged:
                kinds.add(doubt.kind)
                self.page("MapleStory: her keys", f"gamelab: {doubt.text().lower()}. Check the game's Key Bindings "
                          "(\\), or run `python -m gamelab keys --read`.", False, "key_check")
            return
        self.log("  (not in the hunt loop: no check here; her regular presses held, Lucky Seven only, for the rest of "
                 "this run)")
        self.page("MapleStory: the attack key", f"gamelab: {doubt.text().lower()}. Its regular presses are held. "
                  "Check the game's Key Bindings (\\), or run `python -m gamelab keys --read`.", False, "key_check")

    # Each doubt's kind and her keys it's about (keys_doubted): the remembered binding is marked only for a doubt about
    # one it has otherwise than config.toml (None: any of them)
    DOUBTED_KEYS = {"regular": ("attack",), "casts": ("lucky_seven", "left", "right"), "stars": ("lucky_seven",),
                    "moves": ("left", "right", "jump", "up", "down"), "pet": ("pet_food",), "stall": None}

    def keys_doubted(self, kind: str, why: str) -> None:
        """Her keys doubted (a doubt of `kind`) and not checked (`why`: outside the hunt loop, no quiet moment, the
        window not read, none within a check's gap): if her keys in use are a remembered binding's otherwise than
        config.toml's for what the doubt is about (DOUBTED_KEYS; control.keymap.at_start) and no read of the game's
        window this run had them (`keys_read_at`), that binding is marked so (keymap.suspect): the next command starts
        with config.toml's [keys], said (the review of 2026-10-28: a stale MOVE RIGHT remembered on E, never checked in
        12 runs, came back at every start). Once a run."""
        from ..control import keymap
        cfg, actions = getattr(self, "config_keys", None), getattr(self, "actions", None)
        if (getattr(self, "_keys_suspected", False) or getattr(self, "keys_read_at", None) is not None or cfg is None
                or actions is None):
            return
        about = self.DOUBTED_KEYS.get(kind)
        diff = [d for d in keymap.changes(cfg, actions.keys) if about is None or d[0] in about]
        if not diff:
            return
        if keymap.suspect(f"a {kind} doubt not checked ({why}): {keymap.changes_text(diff)}"):
            self._keys_suspected = True
            self.log(f"  her keys are the remembered binding's ({keymap.changes_text(diff)}), not read this run: it's "
                     "marked doubted, and the next command starts with config.toml's [keys] (`gamelab keys --read` "
                     "reads the game's)")

    def _pet_key_trusted(self) -> bool:
        """Whether her pet food key in use is config.toml's, or one a read of the game's window had this run (her pet's
        care feeds by it blind; else it reads her pet's fullness after each food: PetCare.trusted)."""
        cfg = getattr(self, "config_keys", None)
        if cfg is None or getattr(self, "keys_read_at", None) is not None:
            return True
        return getattr(self.actions.keys.pet_food, "name", None) == getattr(cfg.pet_food, "name", None)

    def _pet_doubted(self, text: str) -> None:
        """Her pet food taps took no effect (PetCare.check: her pet's fullness, read after each, didn't rise; paged
        there): in the hunt loop a "pet" doubt for health_check to raise (KeyDoubt: the window read, PET FOOD followed
        where the game has it; a check that doesn't run marks a remembered key itself), elsewhere a remembered key not
        read this run marked (keys_doubted). Neither with a hunt's [checks] key_check off (`key_checks`): her pet's care
        holds that key back itself (PetCare._doubted)."""
        if not self.key_checks:
            return
        if self.doubts_raise:
            self._pet_doubt = Doubt.pet(text, time.monotonic())
        else:
            self.keys_doubted("pet", "her pet food taps took no effect, not in the hunt loop: no check")

    def check_keys(self, doubt):
        """The check after a doubt (keycheck.KeyCheck.run: her stars, a place, the game's key bindings, what then); its
        outcome. Raises OutOfDarts (her stars' test) and client.LieDetectorAlarm as any of her plans."""
        if self.key_check is None:
            self.key_check = KeyCheck(self)
        return self.key_check.run(doubt)

    def hold_regular(self, on: bool = True) -> None:
        """Her regular presses held (keycheck.RegularWatch.held), or let go again (`on` False); every throw's key asked
        of her attack choice from now on (Actions.routed: with the regular attack alone, or no Lucky Seven key, her
        Actions keyed it themselves), which throws Lucky Seven instead, or nothing."""
        self.attacks.watch.held = on
        self._route()

    def hold_at(self, targets) -> None:
        """No more regular attacks at `targets` (keycheck: a check found the key right, or none ran), in every attack
        mode (her attack choice asked at every throw: _route); her regular presses let go elsewhere."""
        self.attacks.watch.no_regular_at.extend(targets)
        self.attacks.watch.held = False
        self._route()

    def regular_off(self, why: str) -> None:
        """No more regular attacks this run (keycheck: the game has Attack on no key, or the window wasn't read):
        Lucky Seven only, or nothing."""
        self.attacks.watch.off = why
        self.attacks.watch.held = False
        self._route()

    def rekey(self, key: str) -> None:
        """Her regular attack on `key` (config.toml's name) from now on (keycheck: the game has Attack there): `follow`
        with it."""
        from maplehelper.keys import parse
        self.follow(dataclasses.replace(self.actions.keys, attack=parse(key)))

    def follow(self, keys: GameKeys) -> None:
        """Her keys as the game has them from now on (keycheck: the window read, control.keymap.follow): her Actions'
        (which her navigators' chains, through their key names, the mover, her pet's care and her retreat's moves read
        as they go: Actions.follow) and her attack choice's; her regular presses let go again (what held them is put
        right, or the check's outcome holds them anew)."""
        self.actions.follow(keys)
        self.attacks.keys = self.actions.keys
        self.attacks.watch.held = False
        self._route()

    def _route(self) -> None:
        """Every throw's key asked of her attack choice once anything holds her regular attack (Actions.routed)."""
        w = self.attacks.watch
        holds = bool(w.held or w.off is not None or w.no_regular_at)
        self.actions.routed = holds
        if holds:
            self.actions.choose = self.attacks.key
        elif self._attack_mode == "regular":  # (as it was: her Actions key the regular attack themselves)
            self.actions.choose = None

    def _stop_waiting(self, problem) -> None:
        """A look with nothing to act on while her hunt's stop is asked (`stop_asked`: `ctl stop`, its session's Stop;
        the game not in front): it goes on waiting, and past STOP_WAIT_S the hunt ends with no park
        (StopAsked(later=True)): a park is wanted then, which the agent's guard makes once the game is back (unless
        it's off or on alert only: on alert it pages and makes no moves). (It ended so for the pet host's sake: its
        babysitter held the pet feeder while a hunt ran, and waiting mustn't starve the pet.)"""
        if not self.stoppable or self.retreating or not self.stop_asked():
            return
        self._stop_wait = self._stop_wait or time.monotonic()
        if time.monotonic() - self._stop_wait >= STOP_WAIT_S:
            raise StopAsked(later=True)

    def _stop_asked(self) -> None:
        """Her hunt's stop asked (`stop_asked`: `gamelab stop`, a session's Stop), for a hunting command's or a
        session's hunter (`stoppable`), not while she retreats (`retreating`)."""
        if self.stoppable and not self.retreating and self.stop_asked():
            raise StopAsked()

    def _stop_now(self, s: Scene) -> None:
        """After every look's listeners (Senses.checks; STOP_ON_LOOK): `gamelab stop` asking (_stop_asked), and the safety
        stop raised there if it's due (the watch saw the look already: _vitals), once a hunt has asked after her health
        (`asked`), not while she retreats."""
        self._stop_asked()
        if not (STOP_ON_LOOK and self.asked and not self.retreating):
            return
        if (stop := getattr(self, "_strong", None)) is not None:
            self._strong = None
            raise stop
        if (stop := self.hp_watch.due()) is not None:
            raise stop

    def _glanced(self, st) -> None:
        """A glance's state (Senses.glance_checks: a chain's watch, glancing at her every 30 ms or so, where no look
        comes for up to seconds: the review of 2026-10-28 had a stop's first look under her reserve come after a
        second touch): her HP to the safety stop's watch as a look's (her HP number's as the state has it, else its
        bar's), and the stop raised there if it's due (`_stop_now`). An HP of HP_ZERO or less right after one of
        HP_DOUBT_AFTER or more isn't taken from a glance (_doubt_hp has the next look tell). Her chat box as it
        shows (`_chat_seen`)."""
        self._chat_seen(st)
        hp, exact = getattr(st, "hp", None), getattr(st, "hp_of", None)
        if hp is None:
            return
        if exact is None and hp <= HP_ZERO and (self.hp_watch.share or 0.0) >= HP_DOUBT_AFTER:
            return
        if exact is not None:
            self._max_hp_seen(exact[1])
        self._level_seen(getattr(st, "level_of", None), HerStats.LV_FROM, st.t)
        if self._notes:
            self._reserve_check(st.t)
        mp = getattr(st, "mp", None)
        self.hp_watch.see(st.t, hp, self.max_hp, None if exact is None else exact[0],
                          None if mp is None else mp * self.max_mp)
        if (mpw := getattr(self, "mp_watch", None)) is not None:
            mpw.see(st.t, mp)
        self._stop_now(st)

    def _births(self, s: Scene) -> None:
        """The births the feed saw since the last look (its 'spawned' events) to the map's spawn clock; its state as a
        'spawn_clock' telemetry record once every CLOCK_RECORD_S (and at each of the spawn guard's holds: its
        'respawn_guard' event's `clock`), for its phase checked against the births (the review of 2026-11-03)."""
        self.spawn_clock.see(s.events)
        if telemetry.recording():
            now = time.monotonic()
            if now - getattr(self, "_clock_said", -math.inf) >= CLOCK_RECORD_S:
                self._clock_said = now
                telemetry.emit("spawn_clock", **self.spawn_clock.record())

    def _aggro(self, s: Scene) -> None:
        """The look to her aggro belief (localization.aggro.Aggro.on_look); its state as an 'aggro' telemetry record once
        every AGGRO_RECORD_S and at every touch it placed (recording only)."""
        aggro = self.aggro
        touched = aggro.counts["touches"]
        aggro.on_look(s)
        if telemetry.recording():
            now = time.monotonic()
            if now - getattr(self, "_aggro_said", -math.inf) >= AGGRO_RECORD_S or aggro.counts["touches"] > touched:
                self._aggro_said = now
                rec = aggro.record(s.t)
                if aggro.touches:
                    rec["touch"] = aggro.touches[-1].record()
                telemetry.emit("aggro", t_look=round(s.t, 3), **rec)

    def _misses(self, s: Scene) -> None:
        """Her attack's MISS popups in look `s`'s frame over the targets of her presses waiting to be judged
        (`_miss_points`), into `s.misses`, for the watches (a MISS over its target: the key works)."""
        if s.searched:
            s.misses = self._miss_points(s)

    def _miss_points(self, s: Scene) -> list[tuple[float, float]]:
        """Her attack's MISS popups (Eyes.misses: perception.misses) in a placed look's or state's frame `s` over the
        targets of her presses (keycheck.RegularWatch.boxes: MISS_FROM_S to MISS_BY_S after their keys; her regular
        presses' and her casts'), as map points; none read with none waiting (keycheck.MISSES_READ off: never)."""
        from . import keycheck
        watch = getattr(self.attacks, "watch", None)
        eyes = self.senses.eyes
        if not hasattr(self, "_misses_said"):
            self._misses_said = []
        if (not keycheck.MISSES_READ or watch is None or s.where is None or s.tag is None
                or getattr(s, "frame", None) is None or not hasattr(eyes, "misses")):
            return []
        casts = getattr(self.attacks, "casts", None)
        targets = watch.boxes(s.t) + ([] if casts is None else casts.boxes(s.t))
        targets += self.attacks.boxes(s.t)  # (her casts judged, her throws at those unseen: a MISS over it, it picked it)
        if not targets:
            return []
        upp = s.geo.units_per_px
        boxes = []
        for m in targets:
            m = seen_again(m, s.monsters) or m
            x, y = s.screen_x(m.x), s.screen_y(m.y)
            boxes.append((x - keycheck.MISS_DX / upp, y - keycheck.MISS_UP / upp, x + keycheck.MISS_DX / upp,
                          y + keycheck.MISS_DOWN / upp))
        try:
            found = eyes.misses(s, boxes)
        except Exception as e:  # (a reader that fails: no MISS read, the watch as before)
            self.log(f"  her attack's MISS not read ({type(e).__name__}: {e})")
            return []
        points = [(s.map_x(p.x), s.map_y(p.y)) for p in found]
        # (said once a popup: one seen again within MISS_SAID_S near where it was isn't)
        new = [(x, y) for x, y in points if not any(s.t - t < MISS_SAID_S and abs(x - ox) < 40 and abs(y - oy) < 60
                                                    for t, ox, oy in self._misses_said)]
        self._misses_said = [m for m in self._misses_said if s.t - m[0] < MISS_SAID_S] + [(s.t, x, y) for x, y in new]
        if new:
            self.log("    her attack's MISS seen over " + ", ".join(f"x {x:.0f}" for x, _ in new))
        return points

    def _hear_chat(self, s: Scene) -> None:
        """The message bar read for out of darts (DartWatch.asks_chat): the game's refusal of her presses on it starts
        the stretch again (DartWatch.hear_chat), logged and sent as a telemetry event 'refused'; on a rope ("That
        cannot be used while you're on a rope or ladder."), she's got off it (_off_rope). Her dot where it was at the
        rope's last (`refused_dot`, STILL: she hangs there yet) has it, still up, start the stretch again and her got
        off again (`off_tries`: down the rope every second time, up the first). A line that says she has no stars:
        logged ('no_darts_said'), the stop to come at READ_EVERY presses."""
        n, top = self.darts.shown, self.darts.top_presses
        if (line := self._chat_line()) is None:
            return
        dot, was = None if s is None or s.where is None else s.where.dot, self.refused_dot
        still = dot is not None and was is not None and abs(dot[0] - was[0]) <= STILL and abs(dot[1] - was[1]) <= STILL
        if (why := self.darts.hear_chat(line, line.t or time.monotonic(), still=still)) is None:
            return
        if why == "darts":
            text = f"the message bar says she's out of throwing stars: \"{line.text}\" ({n} in a row that took no MP)"
            self.log(f"  {text}")
            telemetry.emit("event", kind="no_darts_said", text=text)
            return
        self.off_tries = self.off_tries + 1 if still and why == "rope" else 0
        self.refused_dot = dot if why == "rope" else None
        text = (f"the game refused her presses: \"{line.text}\" ("
                + (f"{n} in a row that took no MP: not counted" if n or not top
                   else f"{top} in a row at a rope's top, the regular attack's or the claw's")
                + ")" + (f"; her dot where it was then: try {self.off_tries + 1}" if self.off_tries else ""))
        self.log(f"  {text}")
        telemetry.emit("event", kind="refused", text=text)
        if why == "rope":
            self._off_rope(s, down=self.off_tries % 2 == 1)

    def _chat_line(self):
        """The message bar as the eyes read it now (Eyes.chat_line); None without it (eyes that don't read it), or if
        the read fails (said)."""
        read = getattr(self.senses.eyes, "chat_line", None)
        if read is None:
            return None
        try:
            return read()
        except Exception as e:  # (the game window gone, the service not answering)
            self.log(f"  the message bar not read ({type(e).__name__}: {e})")
            return None

    def _off_rope(self, s: Scene, down: bool = False) -> None:
        """The game says she's on a rope: off it (control.mover.Mover.off_rope; `down`, down it, the way up having
        done nothing), the rope at the top of which look `s` has her standing (her dot snapped onto the platform:
        control.navigator.rope_at_top), or the one she's on (`s` on no platform). Placed on a platform away from any
        rope's top: nothing (a line left up from before)."""
        if s is None or s.where is None:
            return
        rope, at = None, None
        if s.where.platform is not None:
            rope = rope_at_top(self.model, s.where)
            if rope is None:
                self.log(f"  ... but she's on platform {s.where.platform.id} at x {s.where.x:.0f}, by no rope's top: "
                         "not acted on")
                return
            if s.where.dot is not None:
                at = self.senses.localizer.to_map(s.where.dot)
        self.log(f"  on a rope at x {(rope.x if rope else s.where.x):.0f} by the game's word: getting off"
                 + (" down it" if down else ""))
        Mover(self.senses, self.actions, self.model, log=self.log).off_rope(s, rope, at, down=down)

    def _messages(self) -> str:
        """The pickup log as the eyes read it now (Eyes.messages, OCR: "" without it, or if the read fails)."""
        try:
            return self.senses.eyes.messages()
        except Exception as e:  # (the game window gone, the service not answering)
            self.log(f"  the pickup log not read ({type(e).__name__}: {e})")
            return ""

    def _doubt_hp(self, s: Scene) -> None:
        """An HP of HP_ZERO or less a look after HP_DOUBT_AFTER or more isn't believed until the next look reads it too:
        on Tree Dungeon on 2026-10-24 her HP read 0% three times in two minutes right after 82-87%, the bar's row with
        no red at all, while the game showed 592/752; each sent her off to rest. The look keeps the HP before it, and its
        frame is saved (lab/shots/hp0_<time>.png, the first HP_ZERO_SHOTS) to find out why."""
        if s.hp > HP_ZERO:
            self._hp_doubted = False
            return
        if self._last_hp is None or self._last_hp < HP_DOUBT_AFTER or self._hp_doubted:
            return
        self._hp_doubted = True
        self.log(f"HP read {s.hp:.0%} right after {self._last_hp:.0%}: not believed until the next look reads it too")
        if self._hp_zero_shots < HP_ZERO_SHOTS and s.frame is not None:
            self._hp_zero_shots += 1
            try:
                from PIL import Image
                (paths.LAB / "shots").mkdir(parents=True, exist_ok=True)
                Image.fromarray(s.frame).save(paths.LAB / "shots" / f"hp0_{time.strftime('%H%M%S')}.png")
            except Exception:
                pass
        s.hp = self._last_hp

    def drink_if_low(self, s: Scene) -> None:
        """Drink an HP potion below `potion_hp` (one every POTION_EVERY s at most), and feed her pet when it's due
        (feed_pet_if_due). With no potion key (her pet drinks them since 2026-10-23), nothing: it logged "drinking a
        potion" at every look under `potion_hp` and drank none (in the simulator on West Rocky Mountain II, the hunt
        loop from 40% HP with her pet out of potions: 83 times in 3 minutes)."""
        self.feed_pet_if_due(s)
        if self.actions.keys.hp_potion is None:
            return
        if s.hp < self.potion_hp and time.monotonic() - self._last_potion > POTION_EVERY:
            self.log(f"HP {s.hp:.0%}: drinking a potion")
            if self.actions.drink():
                self._last_potion = time.monotonic()
                self.report.potions += 1
                telemetry.emit("event", kind="potion", text=f"potion at {s.hp:.0%} HP")

    def feed_pet_if_due(self, s: Scene | None = None) -> bool:
        """Follow her pet's fullness and give it a food when it's low (behavior.pet.PetCare.tend); never read yet, it's
        read first, but only with no monster within PET_CLEAR of her in look `s` (the read takes a few s). True if
        its fullness is known. Nothing without a pet food key. Not with the Lie Detector alarm up: her pet's care is the
        hunt's, which stops there (client.LieDetectorAlarm), and nothing feeds it with the alarm up (PetCare.tend). Her
        pet as the agent has it (its one PetCare, which every hunter it builds shares: [pet] care off, nothing; [pet]
        read_fullness off, no read: PetCare.switches), as her care between hunts."""
        client.check_alarm()
        clear = s is None or s.where is None or not any(
            abs(m.x - s.where.x) < PET_CLEAR and abs(m.y - s.where.y) < 120 for m in s.monsters)
        return self.pet.tend(read_ok=clear) is not None

    def take_exp(self, since: float, kind: str | None = None) -> bool:
        """Use up one kill her EXP told of since `since`, if there is one: of `kind`, or of a kind not known (a gain
        whose size named another kind is another monster's death)."""
        for i, (t, k) in enumerate(self.exp_events):
            if t >= since and (kind is None or k is None or k == kind):
                del self.exp_events[i]
                return True
        return False

    def kinds_told(self, n: int) -> list[str | None]:
        """The kinds of the last `n` kills her EXP told of (None where not known), the oldest first."""
        last = list(self.told)[-n:] if n > 0 else []
        return [None] * (n - len(last)) + [k for _, k in last]

    def gains_told(self, n: int) -> list[tuple[float | None, str | None]]:
        """The last `n` kills her EXP told of, the oldest first: when each showed (None where not known) and its kind
        (None where not known)."""
        last = list(self.told)[-n:] if n > 0 else []
        return [(None, None)] * (n - len(last)) + last

    def _still(self, side: str) -> bool:
        """Whether a throw that way still goes, asked by her Actions once her lock has been waited out (LAST_LOOK): not
        if her EXP has gained a kill of a kind in its way since the look it was decided on, nor if perception has its target
        dead by its own track (`_target_dead`, Track.killed: live in 3.86 h, 98 attacks at one so, 69 of them no-hit; the next
        look doesn't have it, so a hit dropped goes that one look later). Read off the feed's newest
        state, if of a frame after her keys' effect (Senses.fresh_after; none, the throw goes: nothing is asked of the
        feed, which takes its frames as it would): its events not drained yet (the next look's), their
        EXP readings told apart as the hunter's meter would (a copy of it: the kinds each gain names; one it can't
        read names none, any kind then). Dropped, it's logged and sent as a telemetry event 'dropped'. Its MP bar goes
        to the attack choice first (Attacks.glance: a pet's drink shown since the look)."""
        feed = self.senses.feed
        st = feed.newest(self.senses.fresh_after())
        if st is None:
            return True
        self.attacks.glance(st.t, getattr(st, "mp", None))  # (her MP too: a drink shown since the look)
        self.attacks.newest(st.t, getattr(st, "tracks", None))  # (and what the feed has of the monsters the look missed)
        self._miss_glance(st)  # (her attack's MISS over a press's target: the frame before her next key)
        events = [e for e in feed.pending_events(st.t) if e.kind in ("exp_gain", "exp_read")]
        if not any(e.kind == "exp_gain" for e in events):
            self.attacks.heard(st.t, [])  # (and her EXP: no kill since the look, Attacks.heard)
            return not self._target_dead(st, side)
        meter, kinds, heard = copy.deepcopy(self.meter), set(), []
        for e in events:
            gains = meter.update(e.t, reading_of(e.data), e.kind == "exp_gain")
            for g in gains:
                kinds.update(g.kinds)
            if e.kind == "exp_gain":
                heard.append((e.t, kinds_of(gains)))
        self.attacks.heard(st.t, heard)
        if not kinds and meter.unread > self.meter.unread:  # a change it couldn't read: a kill of a kind not known
            kinds = {None}
        if (kind := self.attacks.in_way(side, kinds)) is None:
            return not self._target_dead(st, side)
        text = f"a kill came in before the key ({kind}): the throw {side} is dropped, decided again"
        self.log(f"    {text}")
        telemetry.emit("event", kind="dropped", text=text)
        return False

    def _target_dead(self, st, side: str) -> bool:
        """(`_still`) Whether perception has the target of a throw that way dead by its own track in state `st`; said so."""
        dead = {tr.id for tr in getattr(st, "tracks", None) or () if getattr(tr, "killed", False)}
        target = (self.attacks.aimed or self.attacks.target(side)) if dead else None
        if getattr(target, "track", None) not in dead:
            return False
        text = f"its target #{target.track} ({target.kind}) is dead: the throw {side} is dropped, decided again"
        self.log(f"    {text}")
        telemetry.emit("event", kind="dropped", text=text, track=target.track)
        return True

    def _miss_glance(self, st) -> None:
        """Her attack's MISS popups off the feed's newest state `st` before a throw's key (`_still`), for the watches:
        her throws come about 0.85 s apart and a look a throw is decided on comes early in that, so the frame before her
        next key is the one that shows her last star's MISS (it reads for about half a second from 0.5-1.0 s after its
        key: perception.misses); her looks alone missed it in the simulator's runs (every one of loop_tree_attack_misses
        _seen's 26 looks with a press waiting came before the popup or after it had faded)."""
        from . import keycheck
        watch = getattr(self.attacks, "watch", None)
        if not keycheck.MISSES_READ or watch is None or not hasattr(self.senses.feed, "frame_of"):
            return
        casts = getattr(self.attacks, "casts", None)
        if not watch.boxes(st.t) and (casts is None or not casts.boxes(st.t)):
            return
        try:
            s = to_scene(st, self.model, self.senses.band, mobs=False, frame=self.senses.feed.frame_of(st))
        except Exception:
            return
        if points := self._miss_points(s):
            for w in (watch, casts):
                if w is not None:
                    w.misses.extend((st.t, x, y) for x, y in points)

    # --- after every look ---------------------------------------------------------------------

    def _vitals(self, s: Scene) -> None:
        """Her EXP number changed since the last look: read, the kills of hers its gain was (one if it can't be
        read; none if no kill explains it: logged). A monster touched her (_touch_told: MISS or damage, logged with how far
        it pushed her when no key was pressed). With a feed, from what it saw frame by frame (s.events, with the number
        as read then): two gains between two looks are two gains, the HP lost is every drop's, a potion drunk between
        them or not, and her touches are its 'touch' events (perception.touches: her popups; an HP drop no popup of hers
        was told for is one too). Without one (s.events None), her HP dropping is a touch that took HP."""
        self._doubt_hp(s)
        exact = self._hp_number(s)
        self._level_number(s)
        self._kinds_on(s)
        self._unread(s, exact)
        mp = getattr(s, "mp", None)
        if self.vitals is not None:
            self.vitals.see(s.hp, mp, exact)
        self.hp_watch.see(s.t, s.hp, self.max_hp, None if exact is None else exact[0],
                          None if mp is None else mp * self.max_mp)
        self.darts.roped = self.on_rope(s)  # (presses keyed on a rope, which the game refuses, aren't counted)
        if (mpw := getattr(self, "mp_watch", None)) is not None:
            mpw.see(s.t, mp)
        self.darts.at_top = (s.where is not None and s.where.platform is not None  # (her regular presses there watched)
                             and rope_at_top(self.model, s.where) is not None)
        if s.events is None:
            reads = []
            changed = exp_changed(self._exp, s.exp)
            if changed or self.meter.wants_reading(s.t):
                reads.append((s.t, exp_number.read(s.exp_box) if s.exp_box is not None else None, changed))
            lost = 0.0 if self._last_hp is None or s.hp >= self._last_hp else self._last_hp - s.hp
            touched = [{"kind": DAMAGE, "text": "", "at": s.t, "how": HP}] if lost > 0 and self._last_hp is not None \
                else []
        else:
            reads = feed_reads(s.events, self.meter)
            lost = sum(e.data.get("lost", 0.0) for e in s.events if e.kind == "hp_drop")
            touched = [e.data for e in s.events if e.kind == "touch"]
            touched += self._untold(s, touched)
            touched += [e.data for e in s.events if e.kind == "touch_fix"]  # (in order: a fix comes after its MISS)
        heard = []  # her EXP's changes, and the kills each can be: what her throws didn't kill (Attacks.heard)
        for t, reading, changed in reads:
            gains = self.meter.update(t, reading, changed)
            for g in gains:
                self._gained(g, s)
            if changed:
                heard.append((t, kinds_of(gains)))
        self.attacks.heard(s.t, heard)
        for g in self.meter.due(s.t):  # changes it couldn't read that no reading has explained: a kill each
            self._gained(g, s)
        for note in self.meter.notes:
            self.log(f"  {note}")
            telemetry.emit("event", kind="exp", text=note)
        self.meter.notes.clear()
        self.exp_events = [e for e in self.exp_events if s.t - e[0] < EXP_MEMORY]
        self._exp = s.exp
        self._level_check(s.t)
        self._reserve_check(s.t)
        if lost > 0 and self._last_hp is not None:
            self.report.damage_taken += lost
        for touch in touched:
            self._touch_told(s, touch)
        self._last_hp, self._last_where, self.actions.pressed = s.hp, s.where, False

    def _hp_number(self, s: Scene) -> tuple[int, int] | None:
        """Her HP number at look `s`: (cur, max) if it was read at its last change (with a feed, the state's: Scene.hp_of,
        its step reading it at every change; without, read here off the look's box when it changed: `hp_follow`), else
        None. Each read since the last look says her max HP (_max_hp_seen), and each drop from the read before with
        nothing unread between is a touch, exactly (_touched)."""
        reads = []  # (t, cur, max, HP the read before said: None, not known)
        events, box = getattr(s, "events", None), getattr(s, "hp_box", None)
        if events is not None:
            reads = [(e.t, e.data["cur"], e.data["max"], e.data.get("before")) for e in events
                     if e.kind == "hp_read" and "cur" in e.data]
            exact = getattr(s, "hp_of", None)
        elif box is not None:
            if self._hp_box_t is not None and s.t - self._hp_box_t > HP_GAP_S:
                self.hp_follow.see(None)  # (her looks' gap: what it did meanwhile isn't known, as the feed's step has it)
            self._hp_box_t = s.t
            seen = self.hp_follow.see(box, s.geo)
            if seen is not None and seen[0].cur is not None:
                reads.append((s.t, seen[0].cur, seen[0].max, seen[1]))
            exact = self.hp_follow.of
        else:
            exact = getattr(s, "hp_of", None)
        for t, cur, most, before in reads:
            self._max_hp_seen(most)
            if before is not None and cur < before:
                self._touched(t, before, cur, most)
            last_max, self._read_max = getattr(self, "_read_max", None), most
            if before is not None and cur - before >= POTION_RISE_HP and last_max in (None, most):
                self.report.drinks += 1  # (a potion: her pet's, or hers; not a level's refill to a new max)
            self.report.see_hp(cur)
        if exact is not None:
            self._max_hp_seen(exact[1])
        return exact

    def _unread(self, s: Scene, exact: tuple[int, int] | None) -> None:
        """Her HP number not read on any look for HP_NUMBER_WAIT_S since her first: said once (the safety stop goes by
        her bar at her max HP as known then)."""
        if self._unread_said:
            return
        if exact is not None or self.max_hp is not None:
            self._unread_said = True  # (read: nothing to say, ever)
            return
        if self._first_look is None:
            self._first_look = s.t
        if s.t - self._first_look < HP_NUMBER_WAIT_S:
            return
        self._unread_said = True
        self.log(f"  her HP number not read in {HP_NUMBER_WAIT_S:g} s of looks (the perception service not restarted "
                 f"since it reads it? a client size it reads none at?): the safety stop goes by her HP bar, "
                 f"{self.hp_watch.reserve.limit(None)}")

    def _max_hp_seen(self, most: int) -> None:
        """Her HP number said her max HP is `most`: hers from now on (behavior.bootstrap), what changed noted for her
        reserve (_reserve_check)."""
        if (note := self.stats.see_max_hp(most)) is not None:
            self._notes.append(note)

    def _level_seen(self, level: int | None, source: str, t: float | None = None) -> None:
        """Perception read her level `level` (`source`: her HUD's LV. digits, her EXP number; None: not read) at `t`:
        noted for her reserve if it's new (behavior.bootstrap.HerStats.see_level: the digits' over the EXP number's
        while they read)."""
        if (note := self.stats.see_level(level, source, t)) is not None:
            self._notes.append(note)
            if (sc := getattr(self, "stat_check", None)) is not None and self.stats.level is not None:
                sc.level_up(self.stats.level)  # (her W.DEF read at another level: read again, behavior.statcheck)

    def _level_number(self, s: Scene) -> None:
        """Her level's digits at look `s` (perception.lv_number): with a feed, the state's (Scene.level_of, its step
        reading them at every change); without, read here off the look's box when it changed (`lv_follow`)."""
        level = getattr(s, "level_of", None)
        if level is None and getattr(s, "events", None) is None and (box := getattr(s, "lv_box", None)) is not None:
            self.lv_follow.see(box, s.geo)
            level = self.lv_follow.level
        self._level_seen(level, HerStats.LV_FROM, s.t)

    def _kinds_on(self, s: Scene) -> None:
        """The monsters of look `s`: a kind the map's spawn list hasn't, whose touch the game data's monster table
        gives (safety.mob_touch), counts in her reserve from now on (noted: _reserve_check); one it hasn't is said
        once."""
        mine = map_kinds(self.model)
        for m in getattr(s, "monsters", ()) or ():
            k = getattr(m, "kind", None)
            if not k or k in mine or k in self._kinds_tried:
                continue
            self._kinds_tried.add(k)
            if (touch := mob_touch(k)) is None:
                self.log(f"  a {k} seen on the map, not in its spawn list, and the game data has no touch for it: not "
                         "counted in the safety stop")
                continue
            self.kinds_seen[k] = touch
            self._notes.append(f"a {touch[1]} seen on the map at x {m.x:.0f} (not in its spawn list; PADamage "
                               f"{touch[0]:g} by the game data)")

    def _touched(self, t: float, before: int, cur: int, most: int) -> None:
        """Her HP number dropped from `before` to `cur` at t: a touch of that size, its kind told by its size
        (behavior.safety.kind_of_touch, at her DEF's span), kept in her touches (`touches`) at her level as perception
        read it (None until it's read: counted at none) with the PADamage of the map's kinds (her DEF refitted to them:
        behavior.bootstrap). Her reserve is made again at the end of the look (_reserve_check: one that raises its
        kind's touch, MARGIN over it, raises it at once, said); one that fits no kind of the map's is said (counted for
        none)."""
        size = before - cur
        self._last_touch = (t, before, cur)
        kinds, d = self._kinds(), self.stats.defence
        kind = kind_of_touch(size, kinds, (d.low, d.high), self.stats.touch_level)
        self.touches.add({"t": round(time.time(), 3), "map": self.model.id, "level": self.stats.level, "hp": size,
                          "kind": kind, "max": most, "pads": sorted({pad for pad, _ in kinds.values()})})
        if (note := self.stats.refit(self.touches.rows)) is not None:
            self._notes.append(note)
        touch = self.hp_watch.reserve.touch
        if kind is None and touch is not None:
            text = (f"a touch of {size} HP ({before} -> {cur}) fits no kind of the map's: kept, counted for none (the "
                    f"safety stop's {touch.said} touch {touch.hp})")
            self.log(f"  {text}")
            telemetry.emit("event", kind="touch_unfit", text=text)  # ('touch' is a touch told: _touch_told)
        elif kind is not None and self.stats.level is not None:
            most_now = self._measured_now().get(kind, (0, 0))[0]
            mine = next((x for x in self.hp_watch.reserve.touches if x.kind == kind), None)
            if mine is not None and size >= most_now and math.ceil(1.05 * size) > mine.hp:
                self._notes.append(f"a touch of {size} HP ({before} -> {cur}, a {kind}'s) over the formula's")

    def _level_check(self, t: float | None = None) -> None:
        """Her EXP number's level (localization.gains: the EXP table places its number) at `t` to her stats (behavior.
        bootstrap: her level's digits' over it while they read)."""
        level = None if self.meter.at is None else self.meter.at[0]
        self._level_seen(level, HerStats.EXP_FROM, t)

    def _untold(self, s: Scene, touched: list[dict]) -> list[dict]:
        """Look `s`'s new HP drops (its 'hp_drop' events, `new`) that no touch told came with, within TOUCH_SAME_S
        either way, nor her last touch before them: each a touch that took HP, seen by her bar alone. The frame step
        tells those itself (worldstate: its `how` 'hp'), so this is for a feed that tells no touches (a perception
        service started before 2026-10-28's, or with worldstate.TOUCHES off): her HP drops are her touches, as before."""
        out = []
        for e in s.events:
            if e.kind != "hp_drop" or not e.data.get("new"):
                continue
            near = [d.get("at", e.t) for d in touched + out] + ([self.touch_at] if self.touch_at is not None else [])
            if not any(-TOUCH_SAME_S <= e.t - at <= TOUCH_SAME_S for at in near):
                out.append({"kind": DAMAGE, "text": "", "at": e.t, "how": HP})
        return out

    def _touch_told(self, s: Scene, touch: dict) -> None:
        """A monster touched her (a 'touch' event's data, perception.touches.Touch.data: its `kind`, MISS, damage or
        unread, and `at`, when its popup showed), told in look `s`: it's her last touch (`hit_at`, `hit_kind`,
        `touch_at`; one that took HP her last knock too, `knock_at`: a MISS doesn't move her; and her regular presses
        about it not judged, behavior.keycheck's RegularWatch.touched, as her HP dropping was before; any kind, her
        Lucky Seven presses about it not out of darts', DartWatch.touched), counted in the report, sent as a telemetry
        event 'touch' with its kind, and logged with her HP number's drop if it read one
        this soon (HIT_EXACT_S) and how far it pushed her when no key was pressed (_log_hit)."""
        kind, at = touch.get("kind", DAMAGE), touch.get("at", s.t)
        if touch.get("was") == MISS:  # (worldstate's 'touch_fix': told as a MISS, it took HP after all)
            self._touch_fixed(s, touch)
            return
        self.hit_at, self.hit_kind, self.touch_at = s.t, kind, at
        if (darts := getattr(self, "darts", None)) is not None:
            darts.touched(at)  # (her presses about it swipe the one on her: not out of darts', darts.TOUCHED_S)
        if kind == DAMAGE:
            self.knock_at = s.t
            if (watch := getattr(self.attacks, "watch", None)) is not None:
                watch.touched(s.t)  # (her regular presses about it aren't judged: behavior.keycheck)
                if (casts := getattr(self.attacks, "casts", None)) is not None:
                    casts.touched(s.t)  # (nor her casts)
        self.report.touches += 1
        self.report.misses += kind == MISS
        said = "MISS" if kind == MISS else (f"damage {touch['text']}" if touch.get("text") else kind)
        how = " (her HP bar alone)" if touch.get("how") == HP else ""
        ago = f" {s.t - at:.1f} s before this look" if s.t - at >= 0.15 else ""  # (a look after a chain: its touches)
        last = self._last_touch
        hp = (f"HP {last[1]} -> {last[2]} (-{last[1] - last[2]})"
              if kind != MISS and last is not None and 0 <= s.t - last[0] < HIT_EXACT_S else f"HP {s.hp:.0%}")
        text = f"touched: {said}{how}{ago}, {hp}"
        telemetry.emit("event", kind="touch", text=text, touch=kind, at=round(at, 3), how=touch.get("how", POPUP),
                       **({"number": touch["text"]} if kind == DAMAGE and touch.get("text") else {}))
        pushed = self._log_hit(s, kind)
        self.log(f"  {text}" + (f"; standing still: {pushed}" if pushed else ""))

    def _touch_fixed(self, s: Scene, touch: dict) -> None:
        """A touch told as a MISS whose popup's touch took HP after all (worldstate.FIX_MISS: her HP dropped within
        perception.touches.HP_WAIT_S of it; a 'touch_fix' event's data, `was` MISS), told in look `s`: damage, her knock
        from this look (`knock_at`, and her regular presses about it not judged), the report's MISS taken back if it was
        this hunter's last touch, a telemetry event 'touch_fix', said."""
        at = touch.get("at", s.t)
        self.hit_kind, self.knock_at = DAMAGE, s.t
        if (watch := getattr(self.attacks, "watch", None)) is not None:
            watch.touched(s.t)
            if (casts := getattr(self.attacks, "casts", None)) is not None:
                casts.touched(s.t)
        if self.touch_at is not None and abs(self.touch_at - at) < 1e-6 and self.report.misses > 0:
            self.report.misses -= 1
        self.touch_at = at
        last = self._last_touch
        hp = (f"HP {last[1]} -> {last[2]} (-{last[1] - last[2]})"
              if last is not None and 0 <= s.t - last[0] < HIT_EXACT_S else f"HP {s.hp:.0%}")
        text = f"touched: damage after all (its popup read MISS {s.t - at:.1f} s before this look), {hp}"
        telemetry.emit("event", kind="touch_fix", text=text, touch=DAMAGE, was=MISS, at=round(at, 3))
        self.log(f"  {text}")

    def _heading(self, s: Scene) -> None:
        """Which way her look's frame shows her facing (Eyes.heading; not asked on a rope), for her keys (Actions.see:
        where it's sure and new enough it's her heading, which her throws' taps go by; after a hit, not sure makes it
        unknown). Where her keys leave no doubt, the look teaches her pictures (Eyes.learn_heading). A frame telling
        the other way from her last arrow is logged as an event 'heading' with how long after the arrow and the last
        hit, and her crop kept in lab/heading (HEADING_SHOTS_MAX at most): how often a knock or anything else turns her
        without a key."""
        a, eyes = self.actions, self.senses.eyes
        if not hasattr(eyes, "heading"):  # (eyes that don't read her picture: the facing is her keys')
            return
        rope = self.on_rope(s)
        reading = Reading(None, why="rope") if rope else eyes.heading(s)
        self.facing_seen = reading
        c = self.heading_counts
        c["looks"] += 1
        c["told" if reading.side is not None else f"not told ({reading.why})"] += 1
        if (sure := a.keys_say(s.t, self.knock_at)) is not None and not rope:  # (a knock may have turned her)
            eyes.learn_heading(s, sure, reading)
        against = a.see(reading.side, s.t, self.knock_at, reading.strong)
        c[a.saw] += 1
        if a.saw == "told otherwise" and reading.strong:
            self._retell(s, reading.side)
        elif a.saw == "as it was":
            self.facing_agreed = s.t
        if against is None:
            return
        c["against"] += 1
        since_arrow = s.t - a.arrows_at
        since_hit = None if self.knock_at is None else s.t - self.knock_at
        text = (f"the frame shows her facing {reading.side}, her last arrow {against} ({since_arrow:.1f} s after it, "
                + ("no hit before" if since_hit is None else f"{since_hit:.1f} s after a hit")
                + f"; matched {reading.score:.2f}, {reading.margin:.2f} ahead of {against})")
        self.log(f"  {text}")
        shot = None
        if self._shots < HEADING_SHOTS_MAX:
            shot = paths.of().heading_shots / f"{time.strftime('%Y%m%d-%H%M%S')}-{c['against']}-keys-{against}.png"
            if eyes.keep_heading(s, shot):
                self._shots += 1
            else:
                shot = None
        telemetry.emit("event", kind="heading", text=text, seen=reading.record(), keys=against,
                       since_arrow=round(since_arrow, 2), since_hit=None if since_hit is None else round(since_hit, 2),
                       **({"shot": shot.name} if shot is not None else {}))

    def _no_hit(self, s: Scene, thrown: list[tuple], tracks: set[int]) -> None:
        """Her attacks hit nothing (Attacks._watch_hits): said, with each one's key as a telemetry record has its time, and
        the recording of it saved beside the hunt, from NO_HIT_PAD_S before the first attack's key to as long after this
        look (NO_HIT_CLIPS a run at most)."""
        who = ", ".join(f"#{t}" for t in sorted(tracks)) or "no monster"
        text = f"no hit: {len(thrown)} attacks over {thrown[-1][0] - thrown[0][0]:.1f} s hit nothing: {who}"
        self.log(f"  {text}")
        telemetry.emit("event", kind="no_hit", text=text, tracks=sorted(tracks), attacks=len(thrown),
                       keys=[round(time.time() + at - time.monotonic(), 3) for at, _ in thrown],
                       x=None if s.where is None else round(s.where.x, 1),
                       platform=None if s.platform is None else s.platform.id)
        self._no_hit_clips += 1
        if self._no_hit_clips > NO_HIT_CLIPS:
            return
        seconds = NO_HIT_PAD_S + (time.monotonic() - thrown[0][0]) + NO_HIT_PAD_S
        alarm.keep_recent_after(NO_HIT_PAD_S, seconds, "no-hit", self._no_hit_kept)

    def _no_hit_kept(self, said: str) -> None:
        """What came of a no-hit recording (`_no_hit`; a thread's, the recorder's answer)."""
        self.log(f"  no hit: {said}")
        telemetry.emit("event", kind="no_hit_clip", text=said)

    def _tell_feed(self, when: float, side: str) -> None:
        """A throw (Actions.throw_listeners) told to the feed (localization.tracking: whose kills are whose), with the
        monster her attack choice aimed it at (Attacks.thrown, told before this listener: its track, kind, x and
        platform as the look she chose on had it), which her kill goes on first where her search picks it as well as
        any (tracking's band order: the magician's; the thief's stars go by their own order, the aim aside)."""
        self.told_throws.append([when, side])
        thrown = getattr(self.attacks, "thrown", None)
        m = thrown[1] if thrown is not None and thrown[0] == when else None
        aim = None if m is None else (getattr(m, "track", None), m.kind, round(m.x, 1), m.platform)
        self._feed_throw(when, side, None, aim)

    def _key_pick(self, when: float, side: str) -> None:
        """Her attack key about to go down at `when` (Actions.throw_listeners, the thief's): what the game's search would pick
        when its attack starts (reach.key_pick), a telemetry 'key_pick' record that nothing she does reads. By what she knows
        now: the feed's newest state however old (`_still`'s has to be newer than the last look, and says nothing without
        one), monsters and walks as fight.known_at has them, her tap's walk or jump's arc as her Actions keyed it (key_is).
        `answer` 'star', 'stopped', 'claw' or 'nothing' (None: she's on no platform in it, 0.4% of keys live), `on` its `target`
        or 'another', and what it used: her `x` and `feet` then, her `platform`, the state's age at the key, the monsters seen
        and those `known` with the tracks held and the dead out; `cost_ms` by the real clock live (the simulator's is its own,
        0). Whatever goes wrong here is the record's (`error`), never her key's."""
        if not telemetry.recording() or getattr(self.attacks, "picks", False):
            return
        clock = time.perf_counter()
        jump, way, after, tapped = self.actions.key_is
        thrown = getattr(self.attacks, "thrown", None)
        track = getattr(thrown[1], "track", None) if thrown is not None and thrown[0] == when else None
        out = {"key": round(time.time() + when - time.monotonic(), 3), "side": side, "jump": jump, "after_ms": after,
               "tapped": tapped, "target": track, "answer": None}
        try:
            st = self.senses.feed.newest(-math.inf)
            if st is not None and st.where is not None and st.where[2] is not None:
                here, d = self.model.platform(st.where[2]), 1 if side == "right" else -1
                dx, rise = (0.0, 0.0) if jump is None else physics.jump_of(jump, way).arc(after / 1000 + KEY_PICK_S)
                x, feet = st.where[0] + dx + (d * TAP_WALK if tapped else 0.0), here.y_at(here.clamp(st.where[0])) - rise
                rows = fight.known_at(self.model, st, when + KEY_PICK_S)
                answer, picked = reach.key_pick(here, x, feet, d, rows, jump is None)
                at = {id(r[0]): r for r in rows}
                out.update(answer=answer, on=("target" if any(m.track == track for m in picked) else "another") if picked else None,
                           picks=[[m.track, m.kind, round((at[id(m)][1] - x) * d, 1), round(at[id(m)][2] - feet, 1)] for m in picked],
                           x=round(x, 1), feet=round(feet, 1), platform=here.id, age_ms=round((time.monotonic() - st.t) * 1000),
                           seen=len(st.monsters), known=len(rows))
        except Exception as e:
            out["error"] = repr(e)
        telemetry.emit("key_pick", **out, cost_ms=round((time.perf_counter() - clock) * 1000, 2))

    def _retell(self, s: Scene, side: str) -> None:
        """Look `s`'s frame shows her facing `side`, otherwise than her keys had her (Actions.see): the throws told
        the other way keyed since her last arrow, her last hit and the last look that agreed with her keys (and RETELL_S
        before the frame at most) are told to the feed again that way (localization.tracking: their kills bound on that
        side)."""
        since = max(self.actions.arrows_at, -1e18 if self.knock_at is None else self.knock_at, self.facing_agreed,
                    s.t - RETELL_S)
        for th in self.told_throws:
            if since < th[0] <= s.t and th[1] != side:
                th[1] = side
                self._feed_throw(th[0], side)
                self.log(f"  her throw of {s.t - th[0]:.2f} s before this look told again: toward {side}, as the "
                         f"frame shows her")
                telemetry.emit("event", kind="retold", text=f"throw told again toward {side}", key=round(th[0], 3),
                               side=side)

    def on_rope(self, s: Scene) -> bool:
        """Whether look `s` has her on a rope: off the platforms, within ROPE_SLACK of a rope's x, between its ends."""
        return s.where is not None and s.where.platform is None and any(
            abs(r.x - s.where.x) <= ROPE_SLACK and r.top - ROPE_SLACK <= s.where.y <= r.bottom + ROPE_SLACK
            for r in self.model.ropes)

    def _gained(self, g: Gain, s: Scene) -> None:
        """A gain of her EXP: its kills counted (exp_events, told, the report), each at its time, or, if no kill
        explains it, logged; with her EXP as read, for the mini-map and the run's record (telemetry 'exp')."""
        self.exp_rises += 1
        for i, kind in enumerate(g.kinds):
            self.darts.kill(g.when(i))  # (her presses did something: out of darts' stretch starts again)
            self.exp_events.append((g.when(i), kind))
            self.told.append((g.when(i), kind))
            self.report.exp_kills += 1
            self.exp_gains += 1
        if g.odd:
            text = ("EXP read at a level that doesn't follow from the last: not counted" if g.exp is None else
                    f"EXP down {-g.exp} (a death?)" if g.exp < 0 else
                    f"EXP +{g.exp}: no kill of this map's monsters gives that (a party share, a quest?)")
            self.log(f"  {text}")
            telemetry.emit("event", kind="exp", text=text)
        if telemetry.recording() and self.meter.at is not None:
            level, exp = self.meter.at
            rate = self.meter.per_minute(s.t)
            telemetry.emit("exp", exp=exp, level=level, gain=g.exp, kinds=list(g.kinds), total=self.meter.total,
                           per_minute=None if rate is None else round(rate, 1))

    def _others(self, s: Scene) -> None:
        """Other players coming onto the map (their minimap dots, confirmed: localization.players) and leaving it,
        logged and sent to the mini-map."""
        now = {p.id: p for p in s.players}
        for pid, p in now.items():
            if pid not in self._players:
                text = f"another player ({p.kind}) on the map: platform {p.platform} at x {p.x:.0f}"
                self.log(f"  {text}")
                telemetry.emit("event", kind="player", text=text)
        for pid, p in self._players.items():
            if pid not in now:
                text = f"another player ({p.kind}) gone from the minimap (last on platform {p.platform} at x {p.x:.0f})"
                self.log(f"  {text}")
                telemetry.emit("event", kind="player", text=text)
        self._players = now

    def _publish(self, s: Scene) -> None:
        """The look and the drops she remembers, for the mini-map (telemetry); with a feed, the deaths it saw that
        weren't hers ('died', as `watch` publishes them: analysis.respawn reads them as others' kills, a platform
        emptied by someone else; hers are the 'kill' events already). From 2026-11-02 the scene says how old its frame
        was as the hunt got it (`age`, ms: the time since the screen showed it), with the feed's frame number (`seq`),
        so a decision can be matched to the frame it was made on (P28 of the recordings' analysis)."""
        if telemetry.recording():
            record = s.record()
            record["age"] = round((time.monotonic() - s.t) * 1000)
            if record["her"] is not None:  # which way she faces as best known (keys or frame: facing_by), by her keys
                a = self.actions             # alone, and by the frame alone (and whether strongly: only a strong
                # frame takes a throw's tap away, Actions.faces)
                record["her"].update(facing=a.heading, facing_by=a.facing_by, facing_keys=a.facing,
                                     facing_seen=self.facing_seen.side, facing_strong=self.facing_seen.strong)
            telemetry.emit("scene", **record)
            telemetry.emit("drops", inventory_full=self.looter.inventory_full, full_tabs=sorted(self.looter.full),
                           pending=[
                {"x": round(d.x, 1), "y": round(d.y, 1), "platform": d.platform, "mesos": d.mesos}
                for d in self.looter.pending])
            for e in s.events or ():
                if e.kind == "died" and e.data.get("cause") != "hers":
                    telemetry.emit("event", kind="died", text=e.text(), track=e.track)

    def _log_hit(self, s: Scene, kind: str = DAMAGE) -> str | None:
        """A touch (of `kind`: MISS, damage or unread) while no key was pressed since the last look: how far it pushed
        her (knockback: damage alone moves her), kept in lab/hits.jsonl with its kind, and said (None: keys were
        pressed, or she wasn't placed)."""
        before = self._last_where
        if self.actions.pressed or before is None or s.where is None or before.platform is None:
            return None
        pushed = s.where.x - before.x
        same = s.platform is not None and s.platform.id == before.platform.id
        said = f"pushed {pushed:+.0f} units" + ("" if same else
                                                 f", off platform {before.platform.id} onto "
                                                 f"{s.platform.id if s.platform else 'nothing'}")
        try:
            with paths.of().hit_log.open("a", encoding="utf-8") as f:  # (hers)
                f.write(json.dumps({"pushed": round(pushed, 1), "dy": round(s.where.y - before.y, 1),
                                    "hp": round(self._last_hp - s.hp, 4) if self._last_hp is not None else None,
                                    "touch": kind, "how": s.how, "platform": before.platform.id,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        except OSError:
            pass
        return said
