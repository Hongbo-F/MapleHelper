"""On the Lie Detector, away to a safe place while its countdown runs. The user, 2026-10-24, after one failed over
Chrome Remote Desktop's lag while a hunt went on around her: "just stop any in-progress hunt when this happens", then
"On a lie detector you should move to a safe place, within 10s"; and 2026-11-16 (decision 1): she retreats while the
countdown runs, and every input stops when it runs out or the test shows. Her window (`lie_detector_window`) is the
player's, by the form seen first (control.alarm.retreat_window_s): 9 s from the mini-game's notice, 14 from the
Violetta countdown's box, 27 from the image quiz's warning, none from a test seen first. And at the stops that end a
hunt for whoever is at the PC to put right (behavior.safety.HuntStop: the safety stop, her HP staying low, her pet's
potions not keeping her up; out of darts, behavior.darts), the same way, from the stop, whoever is at the PC paged
first (decision 4: "send alert and find safety, then stop"), and out of darts the rolling recording's last minutes
saved after it (the end handler of gamelab.agent's Supervisor, `_after`: run_session's and run_once's, through
`retreat_to_safety`).

Who does it: a running hunt, which has the map, the danger model and the navigator: the agent's hunt sessions (`ctl
hunt`, and `tour --loop` through it: agent.supervisor's run_session, each segment's end through its end handler,
`_after`) and the dev commands' (`hunt kill`, `hunt clear`, `nav`, `tour`: its run_once around them). From the sighting
the player refuses its plans, so its next key plan, or its next look (Hunter.look, a navigator's pass:
client.check_alarm), raises client.LieDetectorAlarm; the retreat runs there, and the alarm goes on: a session waits on
it (resumed once it's answered: decision 2), a dev command stops (exit code 3) as before. With no hunt running, the
agent's own retreat moves her when nobody plays her (agent.supervisor's `_alarm_came`: her idle hunter, the game in
front); with no agent, nothing does: the player only raises the alarm and records, as before (it knows neither the map
nor where she is).

Where to (`choose`; the user, 2026-11-05: "you should have gone to safe platform or rope upon stop, on lie detector, on
hp safety trigger"): of the places she gets to in the time she has (Why.seconds: her window from the sighting on the
Lie Detector; STOP_S from a stop, nothing else limiting it), by the route planner's time (motion.route.
Planner) stretched for her looks and stops on the way (`trip_s`): the quickest of the safe platforms (`wholly_safe`:
no monster can touch her anywhere on it) and the ropes she's safe on (positioning's rope model, attack.ropes: from any
platform she gets to, at its safest height, and no monster of any kind reaches her there, `ROPE_SAFE`: the model says,
so on a map whose ropes aren't safe none qualifies; she regains no HP hanging, her pet's potions still go). Only if
neither is in time: a place the danger model rates safe enough (attack.danger: SAFE_DANGER of her HP at most, with every
spawn point's monster at its point and with the look's monsters), else the safest she gets to in that time, or where
she is if that's it. Where she is counts as those do, so a place "safe enough" is no reason to stay while a safe one is
in time. Every kind that can touch her counts, whatever its share (attack.danger.every_kind): from about level 30 on
a Green Mushroom's touch is under DANGER_MIN, and hunting's measure read 'safe enough' on all 159 scenes of 2026-11-05
11:15-11:18 with one walking up to her. Hanging on a rope she's safe on already, she stays on it (`safe_rope`). A key
check keeps to platforms (Why.ropes): its window opens only with her on one (behavior.keycheck.unquiet).

A park (`park`, `park_place`: the agent's, `ctl park`, `ctl stop`, a hunt's time up, behavior.guard's; `nav --walk`'s at
its end): the same choice with no time limit, from a look sure of her place (`sure_look`), again and again from wherever
a go left her, on whatever map the hunter has; no map's platform or coordinates anywhere. A map where nothing can touch
her, or with no safe place: she stays and it says so.

Both choices are `nearest_safe_place`'s, from the map, her danger model, the route planner and a look alone: nothing
there sends a key or takes a look (`choose` and `park_place` hand it the hunter's and the navigator's). For whoever
drives her from outside a hunt (gamelab.agent: a park, a stop's or the Lie Detector's retreat), `retreat_to_safety`
asks its ports first and sends nothing unless all's well (the alarm, the game window there, not minimized, in front, the
player up), ends at her next look, glance or plan once its `Cancel` is set, and says how it went (`Outcome`): no file.
`park`, a dev command's at its activity's end (`nav --walk`'s), is the same park, ended at the Lie Detector's alarm as
the agent's are, which it raises for the activity's end handler: her retreat from it, then the command stops.

How: her moves alone, as the navigator plans them keeping clear of monsters (navigator.AVOID: never a fight; the
quickest way; a monster in the way of a move waited out where she can stand, or gone round, as on any trip), its plans of
kind alarm.RETREAT, which the player takes for her window after the sighting and cuts there (or once the test
shows): her arrows, jump, up and down (Actions.moves_only: no attack, pick-up or pet food), every key let go by a
plan's end, and no mouse
(whoever is at the PC may be answering the Lie Detector with it: the mover's nudge of the mouse sends nothing). A go
knocked back, or a rope missed, is followed by another from where she is (TRIES) while there's time. No potion or pet
food on the way: her pet's care stops with the hunt, and nothing feeds her pet with the alarm up (behavior.pet). The log
and the telemetry ('retreat' events) say where, why and how long it took.

In the simulator (Tree Dungeon, the hunt loop, the Lie Detector at 40, 75, 110 or 150 s; until 2026-11-16 with 10 s, as
these numbers were measured, since with the notice's 9: tests/test_retreat.py): shooting 23 from 24, as live,
47 of 48 runs (seeds 1-12) are on a safe place 10 s after the sighting (onto 25, 2.3 s at the median); hunting the
whole map, mostly its floor (33) among its Green Mushrooms, with her looks from the feed as `tour --loop` takes them by
default, 24 of 29 (seeds 1-8, 2026-10-25), the rest short of one in the time (the safest place within reach) or off the
rope at its foot. Without the feed (`--no-feed`) the hunt loop's sweep (hunt.SWEEP) has her worse placed when it comes,
and it's 15 of 32 (28 of 29 with the sweep off; 39 of 47 over seeds 1-12 at master's head before the sweep came in, the
rest knocked back on the way up to the rope at 146 or to 28): tests/test_retreat.py;
D:/MapleHelper-scratch/ldpet/sweep.py, D:/MapleHelper-scratch/integ3/rebase/ldsweep.py. Since her jumps' attacks are
weighed (2026-10-25): with the feed 28 of 32, without it 26 of 32, shooting 23 from 24 32 of 32
(D:/MapleHelper-scratch/ov-jump/sweep_count.py). Since every look is the perception service's (2026-10-25: no
`--no-feed`), 27 of 31, and 32 of 32 shooting 23 from 24 (D:/MapleHelper-scratch/perceive/build/ld_halves.py). All that by
the order before 2026-11-05 (25 was a safe place then; now 26 or a rope): the numbers since are in the README, A stop that
parks.
"""

import dataclasses
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

from .. import telemetry
from ..attack import ropes as rope_model  # (the module: `ropes` here says whether a rope will do, Why.ropes)
from ..attack.danger import every_kind
from ..attack.ropes import Refuge
from ..control import alarm, client
from ..control.alarm import retreat_over
from ..control.mover import HANG_TOLERANCE, ON_ROPE_X
from ..control import navigator as navigation
from ..control.navigator import AVOID, Navigator
from ..localization.mapdata import Rope
from ..localization.scene import Scene
from ..motion.bodies import HER_TALL
from ..motion.physics import WALK_SPEED
from ..perception.framecheck import LookLost
from .safety import HuntStop, SafetyStop

SAFE_DANGER = 0.01  # a place whose danger (attack.danger: the share of her HP a touch takes, by how likely and soon) is
                    # at most this is safe enough: 1% of her HP, a Horny Mushroom's walk of 4.7 s off (16% a touch)
ROPE_SAFE = 0.0     # a rope she's safe on: nothing of any kind reaches her there, however soon (a far monster walking
                    # under a rope counts little by how soon, and touches her in the end: she may hang there for hours)
STOP_S = 60.0       # s a stop's retreat has (a stop's, not the Lie Detector's: no player's window to meet; her safe place
                    # however far, her trips watched and retried on the way)
STOP_TRIES = 12     # ... goes at most: from wherever a go left her
KEY_CHECK_S = 10.0  # s a key check's retreat has from the doubt to get her to a platform, and ...
KEY_CHECK_WINDOW_S = 12.0  # ... her trips are cut this long after it: the Lie Detector's 10 and 12 s until 2026-11-16,
                           # Why's defaults, kept for the key check (owner question 41: its four goldens unchanged)
PARK_S = 180.0      # s a park has (`park`, a stop asked for), and ...
PARK_TRIES = 30     # ... goes at most: knocked back or blocked, again from where she is, however far
ROPES = True        # a rope will do, for any retreat or park but a key check's, where she's on one already too (she may hang
                    # for hours: her pet's food on one isn't tried live yet; False: platforms alone)
ROPE_MARGIN = 25.0  # of heights on a rope as safe, she aims at one with nothing in reach this far either way if there's one
                    # (attack.ropes.HANG_SLACK's 15 is how far off the height she ends up: live on the rope at 146 at y 47
                    # and 51, the model's zero from 45): she may hang for hours. From under a rope her grab may keep her
                    # lower (GRAB_CLIMB): from 32, still 62
SURE_S = 3.0        # s a park waits for her place to be sure before she sets off: looks ...
SURE_CONF = 0.9     # ... this sure of it (a carried place, her tag hidden in a fall, 0.32 at 2026-11-05 11:18:45) ...
SURE_DX = 8.0       # ... two in a row within this of each other, on one platform (none: she's still falling)
SLACK = 1.5         # her trips take about this much longer than the planner's time: the looks and stops between
                    # chains, the waits for monsters (the simulator's retreats from Tree Dungeon's floor: 1.0-2.4 times)
TRIP_S = 0.6        # ... and this long more: the look on arrival, a chain sent a moment after its look
PLACE_STEP = 20.0   # map units between the places along a platform weighed
PLACE_IN = 15.0     # ... kept this far in from its ends (her half width: she stands on it)
LOCATE_TRIES = 8    # looks at most for her dot before she sets off (a look every 0.25 s: 2 s)
TRIES = 3           # goes at a safe place at most: from wherever a go left her (knocked back, the rope missed) ...
GO_SLACK_S = 1.5    # ... a go given this long past its trip's time (trip_s), then the next from where she is
ROPE_STILL_LOOKS = 3  # looks in a row with her dot put (on no platform) that have her hanging on a rope, not in the
                      # air: a jump's top keeps it put over one look's gap at most (0.08 s) ...
ROPE_STILL_S = 1.0    # ... looked for this long at most
# Her retreat dodges (from 2026-10-28, the evade work's R7; DODGE): its trips are the navigator's that avoid monsters, so
# the evade step goes with them (control.navigator.EVADE: a refuge where a monster is in the way of a move she can't
# wait for, the contact rule, ways around, the watched mover), and besides: its chains keep clear of the monster that
# touched her last (Navigator.go's `toucher`: TOUCHER_S, a stand-in at her x where the look has none by her); the evade
# step's budget is the time the retreat has left (a stop's: to its window, Why.window; the Lie Detector's
# EVADE_S at most), and after a stop she waits at a refuge rather than go past a monster while one is there (no bound on
# a refuge move's detour, no pass for the trip's deadline: a refuge that stays safe is a safe place); her looks and
# chains keep clear of what her memory has too (the hunter's), and the refuges' ties go by her danger model. `choose`
# weighs each place's way too: a move of it by a monster of the look (WAY_NEAR of where it sets off or lands) costs
# WAY_BLOCKED_S more. False: as before.
DODGE = True
WAY_NEAR = 60.0
WAY_BLOCKED_S = 2.0
# A safe platform with a platform monsters spawn on over it within her height (OVERHEAD; from the evade work's review,
# 2026-10-29): MapModel.safe counts Tree Dungeon's 25 safe, though a Green Mushroom on 24, 50-74 over it from x 176 on,
# reaches her head there (loop_tree_lie_detector_28: her retreat's drop onto 25 landed her under it, and its touches
# knocked her off 25's end and out of the map on 2 seeds of 13). `choose` weighs such a platform as any other, by its
# places' danger (attack.danger counts a monster over her within her height: Danger.walk), not as safe anywhere on it
# (wholly_safe). False: as before.
OVERHEAD = True
# Her retreat's trips wait on the place's platform (Navigator.go's arrive_waits, a look every WAIT_S, within the go's
# time) where the walk on to its x isn't clear of a monster and standing where she is is (control.navigator's
# ARRIVE_STAND), then end short of it (Retreat.result says "short"), the next go from there.
ARRIVE_WAITS = 30
# After a stop (the safety stop, out of darts), her retreat's evade step has the time to the player's window, refuge moves
# without a bound and no pass for the trip's deadline (STOP_REFUGES, as built); False: as the Lie Detector's, which in the
# paired runs after the stop (master's hunt to it, her pet out of potions: D:/MapleHelper-scratch/evade/fix/stops, R*
# against Q*) died 12 of 144 times at 3 hits against 11, its touches that hurt 129 against 122.
STOP_REFUGES = True
# A place on a platform (`choose`'s "safe enough", "the safest within reach") weighed by its danger within PLACE_SLACK of
# its x either way, the worst (OVERHEAD's review too): her walk there stops within the navigator's ARRIVE_TOLERANCE of it
# (from the side she comes from), and the place nearest her was the one at the edge of a monster's reach (on 25, from 24
# at 231: x 219, its danger 0 there and 0.071 at 224). 0: at its x alone, as before.
PLACE_SLACK = 20.0
# The places no monster can touch her at, by why they were chosen (Place.safe): a wholly safe platform, a rope she's
# safe on (nearest_safe_place's, safe_rope's), and where she is on a map where nothing can (a park's)
SAFE_PLACES = ("here: a safe platform", "a safe platform", "a safe rope", "here: a safe rope",
               "here: nothing on this map can touch her")


@dataclass(frozen=True)
class Place:
    """Where a retreat goes: platform `platform`, at map x `x` (None: anywhere on it, a safe platform), or on `rope`
    (got onto from `platform`), or (platform None) the rope at x she hangs on already; why there, the planner's seconds
    to get there, and its danger."""
    platform: int | None
    x: float | None
    why: str
    seconds: float
    danger: float = 0.0
    rope: Refuge | None = None
    way: float = 0.0  # s its way is dearer by monsters of the look on it (DODGE: _way_cost), for choosing among them

    @property
    def safe(self) -> bool:
        """Whether it's a safe place, one a park goes to (nearest_safe_place with `park`): a wholly safe platform, a
        rope she's safe on, where she is on a map where nothing can touch her (SAFE_PLACES), or a place no monster of
        any kind reaches ("safe enough" at danger 0). Not a place merely safe enough, the safest within reach, nor
        "here: no safe place on this map" (whatever its danger: on a map where no kind's touch is known it reads 0)."""
        return self.why in SAFE_PLACES or (self.why.endswith("safe enough") and self.danger == 0.0)

    def text(self) -> str:
        if self.rope is not None:
            return f"the rope at x {self.rope.x:.0f} from platform {self.platform}, feet at y {self.rope.y:.0f}"
        if self.platform is None:
            return f"the rope at x {self.x:.0f}"
        return f"platform {self.platform}" + ("" if self.x is None else f" at x {self.x:.0f}")


@dataclass
class Retreat:
    """How a retreat went: s after the sighting when it began, where it went and why (`place`; None: it didn't
    choose), the trip's result, s after the sighting at her last look, and where that put her (platform, x; platform
    None: on a rope or in the air). `alarmed`: the Lie Detector stopped it (`_away`): a plan of hers the player refused
    or cut on it (client.LieDetectorAlarm: past her window, a test on screen, a chain sent before the sighting; the
    alarm file maybe not written yet), or its alarm found up at a look, glance or plan (retreat_to_safety's
    `alarm_ends`: AlarmUp), for whoever runs it to go on from (`park`: the alarm raised again); `alarm`: her window as
    the player's refusal carried it then (client.LieDetectorAlarm.alarm: the player's own clock, ahead of the alarm
    file; None: none carried, or the alarm found up), raised again with it (`park`)."""
    began: float
    place: Place | None = None
    result: str = ""
    took: float | None = None
    where: tuple[int | None, float] | None = None
    air: bool = False  # ... in the air, that look
    alarmed: bool = False
    alarm: dict | None = None

    def there(self) -> bool:
        """Whether her last look has her where it went: on its platform, or hanging (on no platform, not in the air) for
        a rope."""
        p, w = self.place, self.where
        if p is None or w is None or self.air:
            return False
        return w[0] is None if p.rope is not None or p.platform is None else w[0] == p.platform

    def said(self) -> str:
        """How it came out, as `gamelab stop` says it."""
        p = self.place
        if not self.there():
            return f"not parked: {self.result or 'no retreat'}" + (f", on the way to {p.text()}" if p else "")
        return f"{'stays on' if self.result == 'stayed' else 'parked on'} {p.text()} ({p.why}), {self.took:.1f} s on"

    def record(self) -> dict:
        p = self.place
        return {"began": round(self.began, 3), "to": None if p is None else p.text(),
                "why": None if p is None else p.why, "planned_s": None if p is None else round(p.seconds, 3),
                "danger": None if p is None else round(p.danger, 4), "result": self.result,
                "took": None if self.took is None else round(self.took, 3),
                "where": None if self.where is None else [self.where[0], round(self.where[1], 1)]}


@dataclass(frozen=True)
class Outcome:
    """How a retreat or a park `retreat_to_safety` ran came out, for whoever ran it (gamelab.agent): whether her last
    look has her there (Retreat.there), the place it went for (None: none chosen, or blocked), its result in words
    (Retreat.result; "blocked: <why>" when nothing was sent), s from its start (the sighting, the stop) to her last look
    (0.0 when blocked), and the whole record (None when blocked). Kept by whoever ran it (gamelab.agent's Supervisor:
    its last_outcome, in place of lab/parked.json), with when it came out (`t`, wall time) and for whom (`by`: the Lie
    Detector, the stop); None until then."""
    there: bool
    place: Place | None
    outcome: str
    took_s: float | None
    retreat: Retreat | None = None
    t: float | None = None
    by: str | None = None

    def said(self) -> str:
        """How it came out, as `gamelab stop` says it (Retreat.said), or "not parked: blocked: <why>"."""
        return self.retreat.said() if self.retreat is not None else f"not parked: {self.outcome}"


class Cancelled(Exception):
    """A look, a glance or a plan of a retreat found its Cancel set (`retreat_to_safety`): it ends where she is."""


class AlarmUp(Cancelled):
    """(retreat_to_safety's `alarm_ends`) A look, a glance or a plan of a park or a stop's retreat found the Lie
    Detector's alarm up: it ends where she is, as at its cancel, "stopped: <it>"; her retreat from it is whoever runs
    it's to make next."""


class DialogUp(Cancelled):
    """(retreat_to_safety, the agent's ports: their `dialog`) A look, a glance or a plan of her retreat or park found
    the Lie Detector's pass dialog seen up (one begun on a look from before it, the game just brought to the front,
    say): it ends where she is, as at its cancel, "stopped: <it>", nothing more sent into it (the owner's answer 2 of
    2026-11-24's second round; the review of S1Z-ld-dialog found her park's plans going on with it seen up)."""


class Cancel:
    """Asks, from any thread, that a retreat or a park end where she is (gamelab.agent's: a hunt asked for while she
    parks, a stop): once it's set, `retreat_to_safety` raises Cancelled at her next look or glance (a chain's watch, a
    hang on a rope: no look for up to seconds), or before the next plan her actions hand the player (a move, a chain, a
    watched move: once her attack lock is waited out), whichever comes first, and the retreat ends there ("cancelled")
    with nothing more sent (a chain handed over already is cut at that glance). A threading.Event's, here so the
    behavior layer needs nothing of the agent."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def clear(self) -> None:
        self._event.clear()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


@dataclass(frozen=True)
class Why:
    """What a retreat is for, as its log lines and telemetry events say it (the Lie Detector's, or the safety stop's),
    and what it has for it."""
    label: str  # the log's
    event: str  # the telemetry's
    after: str  # "N s <after>"
    seconds: float = KEY_CHECK_S  # s from `seen` it has to get there, and ...
    window: float = KEY_CHECK_WINDOW_S  # ... her trips are cut this long after it (the player's, on the Lie Detector)
    tries: int = TRIES  # goes at most
    ropes: bool = ROPES  # a rope will do
    park: bool = False  # to `park_place`, with a sure look to set off from
    kind: str = "stop"  # what it is, whatever its numbers: "lie_detector", "key_check", "stop" (a stop's: the safety
                        # stop, out of darts) or "park" (a park's, `park` set)
    form: str | None = None  # the Lie Detector's: the form seen first, its window's (lie_detector_terms), its log's
    closed: bool = False  # the Lie Detector's: her window closed already, its test on screen (none left): its log's


# The Lie Detector's, with the mini-game's notice's 9 s window: for whoever calls it so. Her retreat from a sighting
# takes the player's window instead (lie_detector_terms, lie_detector_window).
LIE_DETECTOR = Why("LIE DETECTOR", "Lie Detector", "after it was seen", alarm.retreat_window_s("mini-game notice"),
                   alarm.retreat_window_s("mini-game notice"), kind="lie_detector")
SAFETY = Why(SafetyStop.label, SafetyStop.title, "after the stop", STOP_S, STOP_S, STOP_TRIES, kind="stop")
# Before the key check that follows a doubt of her regular attack's key (behavior.keycheck: a monster near her, the game's
# KEY BINDINGS window is opened from a safe place)
KEY_CHECK = Why("KEY CHECK", "Key check", "after the doubt", ropes=False, kind="key_check")
PARK = Why("PARK", "Park", "after it began", PARK_S, PARK_S, PARK_TRIES, park=True, kind="park")
WINDOW_POLL_S = 0.05  # (lie_detector_window) the alarm file looked for this often while it isn't written yet
# Why she has no time at all once the player has closed her window, its test on screen (Why.closed: the refusal's), in
# place of alarm.retreat_over's words for a window of 0 s (a test seen first, or a warning seen with its time not known)
CLOSED = "the Lie Detector's test is on screen: no retreat"
# Why nothing is sent with the Lie Detector's pass dialog seen up (`_blocked`: the ports' `dialog`, the perception
# service's look; the owner's answer 2 of 2026-11-24's second round, "you can not move her if the 'successfully passed'
# dialog is still up", for every move of hers, her retreat from a new Lie Detector's among them: keys sent then go to
# the dialog, not her)
DIALOG_UP = "the Lie Detector's pass dialog is up: nothing moves her with it up"


def lie_detector_terms(window_s: float, form: str | None = None, closed: bool = False) -> Why:
    """The Lie Detector's terms with its window: `window_s` s from the sighting (the player's, by the form seen first,
    `form`) to get her there, her trips cut there too; `closed`: none, its test on screen already (its log says so)."""
    window_s = 0.0 if closed else window_s
    return dataclasses.replace(LIE_DETECTOR, seconds=window_s, window=window_s, form=form, closed=closed)


def lie_detector_window(alarm: dict | None = None,
                        poll_s: float = 0.5) -> tuple[float, float, str | None, bool] | None:
    """Her retreat's window on the Lie Detector as the player has it: (when it was seen, on this process's
    time.monotonic; how many s from then the player takes her retreat's moves, 0: none; the form seen first; whether a
    test on screen has closed it already, so none: the refusal's `closed`). The first of: the refusal's (`alarm`:
    client.LieDetectorAlarm.alarm, control.player.Alarm.payload: the player's own clock, there before the alarm file
    is written; 0 once a test is on screen), the alarm file's (client.alarm_retreat), or the file's once it's written
    or can be read whole, looked for every WINDOW_POLL_S for up to `poll_s`. None if none of them says (fail closed: a
    file not there yet, or one Windows won't let be read as it's put in its place, never makes a window of 0 s, nor a
    full one counted from now). Four values, the plan's three and `closed`: her terms are lie_detector_terms(window_s,
    form, closed), as `retreat` builds them, so a retreat with no time left says why (a test on screen, a test seen
    first, a warning whose time isn't known), not only that it's too late."""
    if isinstance(alarm, dict) and isinstance(alarm.get("age"), (int, float)):
        closed = bool(alarm.get("closed"))
        window = alarm.get("retreat_s")
        window = float(window) if isinstance(window, (int, float)) and window > 0 and not closed else 0.0
        form = alarm.get("seen_first")
        return time.monotonic() - alarm["age"], window, form if isinstance(form, str) else None, closed
    end = time.monotonic() + poll_s
    while True:
        got = client.alarm_retreat()
        if got is not None:
            age, window, form = got
            return time.monotonic() - age, window, form, False
        if time.monotonic() >= end:
            return None
        time.sleep(WINDOW_POLL_S)


def why_of(stop: HuntStop) -> Why:
    """A stop's retreat's words (SAFETY for the safety stop's)."""
    if stop.parks:
        return Why(stop.label, stop.title, "after the stop", PARK_S, PARK_S, PARK_TRIES, park=True, kind="park")
    return Why(stop.label, stop.title, "after the stop", STOP_S, STOP_S, STOP_TRIES, kind="stop")


def retreat(h, log: Callable[[str], None] | None = None, rng: random.Random | None = None,
            alarm: dict | None = None) -> Retreat:
    """Her retreat from the Lie Detector, from its sighting, within her window (`lie_detector_window`: from `alarm`,
    the refusal's payload, else the alarm file's): `away`. With no window known she stays where she is, nothing sent
    (fail closed, as the player has it: a countdown whose start isn't known has no known end)."""
    log = log or h.log
    got = lie_detector_window(alarm)
    if got is None:
        log(f"{LIE_DETECTOR.label}: the Lie Detector's window isn't known: she stays where she is")
        return Retreat(0.0, result="its window not known")
    seen, window_s, form, closed = got
    if window_s > 0:  # (none: `away` says so, "too late", and why: a test seen first, or on screen now)
        log(f"{LIE_DETECTOR.label}: her window is {window_s:g} s from the sighting, the {form or 'Lie Detector'} "
            "seen first")
    return away(h, seen, lie_detector_terms(window_s, form, closed), log, rng)


def retreat_to_safety(session, terms: Why, cancel: Cancel | None = None, *, since: float | None = None,
                      alarm_ends: bool = False) -> Outcome:
    """Her retreat or park by `terms` (`away`), for whoever drives her from outside a hunt (gamelab.agent: a park, a
    stop's or the Lie Detector's retreat): `session` is anything with the `hunter` that knows her map (its senses,
    danger model, actions), the `log` and `rng` her trips go by, and the `ports` it asks first (`_blocked`). Unless
    all's well there (the cancel not set, the Lie Detector alarm not up but for its own retreat, its pass dialog not
    seen up, the game window there, not minimized and in front: nothing here brings it forward, the player up),
    nothing is chosen or sent: "blocked:
    <why>", said in the log. While it runs, `cancel` set (from any thread) raises Cancelled at her next look or glance
    (a Senses.checks and glance_checks entry: a chain's watch and a hang on a rope glance for seconds with no look; and
    a Senses.waits one: a look failing its checks takes them again for LOST_S, its window fix not made then, hands off),
    or before the next plan her retreat's actions hand the player, once her attack lock is waited out (a move, a chain,
    a watched move: `_asked_before_plans`), whichever comes first, and she stays where her next look has her
    ("cancelled"). With `alarm_ends` (the agent's), a park or a stop's retreat (any terms but the Lie Detector's own)
    ends there too once the Lie Detector alarm is up (`ports.alarm.info()`, asked after the cancel by the same one
    check: AlarmUp, "stopped: the Lie Detector alarm is up"): the player takes its plans (kind alarm.RETREAT, as her
    retreat from the Lie Detector) all through that retreat's window and the navigator doesn't look at the alarm for
    them, so it would go on for its own place, however far, till the window's end cut it; ended at once, her retreat
    from it, whoever runs it's to make next, has what's left of the window. With ports that have a pass dialog (the
    agent's), any terms end there too, by the same one check, once it's seen up (DialogUp, "stopped: <it>"): one begun
    on a look from before the game came to the front sends nothing more into it. From `since` (time.monotonic: the
    sighting, the stop; by default now), which the Lie Detector's terms can't go without: their time runs from the
    sighting, and from now it would never be too late, so without it nothing is sent ("when the Lie Detector was seen
    isn't known", as control.player.alarm_refusal refuses such a retreat); nor with one that isn't a time of this
    clock's past (one to come, a wall clock's time, not a number), whose window would never close. It writes no file:
    what came of it is the Outcome's."""
    h = session.hunter
    why = _blocked(session.ports, terms, cancel, since)
    if why is not None:
        (session.log or h.log)(f"{terms.label}: nothing sent: {why}")
        return Outcome(False, None, f"blocked: {why}", 0.0)
    alarm_up = session.ports.alarm.info if alarm_ends and terms.kind != "lie_detector" else None
    ports = session.ports
    dialog_up = (lambda: _dialog_up(ports)) if getattr(ports, "dialog", None) is not None else None
    check = (None if cancel is None and alarm_up is None and dialog_up is None else
             _cancel_check(cancel, alarm_up, dialog_up=dialog_up))
    # (a failing look's too, Senses.waits: it loops for seconds, LOST_S, with no look passed to ask it at)
    hooks = () if check is None else tuple(hook for hook in (h.senses.checks, h.senses.glance_checks,
                                                             getattr(h.senses, "waits", None)) if hook is not None)
    for hook in hooks:
        hook.append(check)
    try:
        out = away(h, time.monotonic() if since is None else since, terms, session.log, session.rng,
                   before_play=check)
    finally:
        for hook in hooks:
            if check in hook:
                hook.remove(check)
    return Outcome(out.there(), out.place, out.result, out.took, out)


def _blocked(ports, terms: Why, cancel: Cancel | None, since: float | None = None) -> str | None:
    """Why `retreat_to_safety` sends nothing (None: nothing stands in the way): its cancel set, the Lie Detector's
    terms with no sighting to go from (`since`), a `since` that isn't a time this clock has come to (`_past`: one to
    come, a wall clock's time, not a number: from it her window would never close, nor would it be too late), or by
    `ports` (gamelab.agent's, the simulator's): `alarm.info()` (the Lie Detector alarm's record, None while it isn't
    up), the Lie Detector's pass dialog seen up (`dialog.look()`, the agent's ports' alone: DIALOG_UP, whatever the
    terms; `_dialog_up`), `window.present()`, `window.minimized()`, `window.in_front()` (the game window's),
    `input.up()` (the key player running). Each of those four lets her go only on a plain True (minimized(): False);
    the other bool blocks with its words, and any other answer (None: the port couldn't tell) blocks too, saying it
    isn't known (fail closed: a minimized game can still be the window in front, so in_front() doesn't stand in for an
    unknown minimized())."""
    if cancel is not None and cancel.is_set():
        return "cancelled"
    ld = terms.kind == "lie_detector"
    if (ld and since is None) or (since is not None and not _past(since)):  # (fail closed, as the player: a window
        return "when the Lie Detector was seen isn't known" if ld else "when it began isn't known"  # with no start)
    if terms.kind != "lie_detector" and ports.alarm.info() is not None:  # (`gamelab stop`'s words, as they were)
        return "the Lie Detector alarm is up: nothing moves her"
    if _dialog_up(ports):  # (any terms, the Lie Detector's own too: she can't move with it up)
        return DIALOG_UP
    for ask, well, no, what in (
            (ports.window.present, True, "no game window", "whether the game window is there"),
            (ports.window.minimized, False, "the game is minimized", "whether the game is minimized"),
            (ports.window.in_front, True, "the game isn't in front", "whether the game is in front"),
            (ports.input.up, True, "the player isn't running", "whether the player is running")):
        if (answer := ask()) is not well:  # (asked in turn: none past the first that blocks)
            return no if isinstance(answer, bool) else f"{what} isn't known"
    return None


def _dialog_up(ports) -> bool:
    """Whether the Lie Detector's pass dialog is seen up now (the ports' `dialog.look()`: the perception service's last
    look, agent.ports; ports without it, the simulator's, have none): only a plain True, so a look that can't tell (not
    known, or one that fails) holds nothing here; the agent holds her moves on it after a Lie Detector itself
    (agent.supervisor)."""
    dialog = getattr(ports, "dialog", None)
    if dialog is None:
        return False
    try:
        return dialog.look()[0] is True
    except Exception:
        return False


def _past(t) -> bool:
    """Whether `t` is a time of time.monotonic's that has come: a finite number, now or before."""
    return isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t <= time.monotonic()


def _cancel_check(cancel: Cancel | None, alarm_up: Callable[[], object] | None = None,
                  stopping: Callable[[], str | None] | None = None,
                  dialog_up: Callable[[], bool] | None = None) -> Callable[..., None]:
    """`cancel` as one check, at a look (a Senses.checks entry), at a glance (a Senses.glance_checks entry) and before a
    plan (`_asked_before_plans`): Cancelled at the first of them that finds it set, once (`_away` ends the retreat
    there, and her last look, `_end`'s, which says where she is, goes through; if that look is the first, `_end` says
    "cancelled" and takes it again). `stopping` (away_till_alarm's: the hunt's stop that has nothing more of the
    agent's own sent, Hunter.stopping) as the cancel, once it says why. With `alarm_up` (retreat_to_safety's
    `alarm_ends`: the Lie Detector alarm's record, None while it isn't up), AlarmUp at the first of them that finds it
    up, the cancel not set: once, whichever (at `_end`'s look the first, how her retreat went stands, and the look is
    taken again). With `dialog_up` (retreat_to_safety's, the agent's ports: `_dialog_up`), DialogUp so at the first
    that finds the Lie Detector's pass dialog seen up."""
    raised = False

    def check(*_) -> None:
        nonlocal raised
        if raised:
            return
        if (cancel is not None and cancel.is_set()) or (stopping is not None and stopping() is not None):
            raised = True
            raise Cancelled("the retreat was cancelled")
        if alarm_up is not None and alarm_up() is not None:
            raised = True
            raise AlarmUp("the Lie Detector alarm is up")
        if dialog_up is not None and dialog_up():
            raised = True
            raise DialogUp(DIALOG_UP)
    return check


def _asked_before_plans(actions, check: Callable[[], None]) -> None:
    """Her retreat's `actions` ask `check` (which may raise: then nothing goes) before each plan of theirs goes to the
    player, right after its wait for her attack lock (Actions.hold_back): a plan Actions.play plays (her moves, the
    climb after a hang), a navigator's chain (Navigator.follow) and a watched move (Mover._watched) each go the moment
    hold_back returns. Play asks it as before_play too (the same check: once raised, it's spent), but the chain and the
    move have no such hook, and her retreat begun right after a throw waits there for her locks (Actions.moves_only
    copies them: up to 0.9 s after a jump throw), so with before_play alone a cancel set in that wait let her first
    chain or move go out after it, its keys in the world (the review of C16). The chains a chain's watch queues or
    replans wait for no lock: its glances (Senses.glance_checks) are asked before them."""
    hold_back = actions.hold_back

    def held(events: list) -> None:
        hold_back(events)
        check()
    actions.before_play, actions.hold_back = check, held


def away(h, seen: float, why: Why, log: Callable[[str], None] | None = None,
         rng: random.Random | None = None, *, before_play: Callable[[], None] | None = None) -> Retreat:
    """Her retreat, hunter `h`'s (its senses, map and danger; its actions' keys and locks), from `seen` (time.monotonic:
    the Lie Detector's sighting, or the safety stop): where to (`choose`), then there; and again from wherever she ends
    up if that wasn't it (a touch knocked her back, the rope missed), `why.tries` goes at most while `why.seconds` has
    time for one, all within `why.window` (the Lie Detector's: the player's window, by the form seen first, its trips
    cut there; none, she stays). `why`: what it's for, in its log lines and events. Returns how it went (also logged).
    Meanwhile the hunter's safety stop isn't raised at her looks (Hunter.retreating): the Lie Detector's way isn't cut
    short by it.
    `before_play`: asked before each plan her retreat's actions hand the player, right after its wait for her attack
    lock (`_asked_before_plans`: a move's, the climb after a hang, a navigator's chain, a watched move), and may raise:
    `retreat_to_safety`'s cancel, so none goes once it's set; None: nothing asked, as before."""
    was = getattr(h, "retreating", False)
    h.retreating = True
    try:
        return _away(h, seen, why, log, rng, before_play=before_play)
    finally:
        h.retreating = was


def away_till_alarm(h, why: Why, log: Callable[[str], None] | None = None) -> Retreat:
    """`away` from now by `why` for a retreat a hunt makes for itself (behavior.keycheck's, before the key check: its
    plans her moves alone, the kind the player takes all through the Lie Detector's window, alarm.RETREAT), ended at her
    next look or glance (a Senses.checks, glance_checks and waits entry), or before her next plan, once the Lie
    Detector's alarm is up (client.alarm_up: AlarmUp, "stopped: the Lie Detector alarm is up"), as retreat_to_safety's
    `alarm_ends` ends a park: the navigator doesn't look at the alarm for such plans, nor do her retreat's looks, so it
    went on for its own place under the alarm, and her retreat from the Lie Detector (the hunt's next, at its next look:
    Hunter.look) had only what was left of her window after it (decision 1: she retreats while the countdown runs).
    And at the first of them once the hunt's stop has nothing more of the agent's own sent for it (`h.stopping`, a
    hunt session's Stop.stopping: a held stop, `tour --loop`'s end, or a hard stop; Cancelled, "cancelled"), the
    hunt's next look ending it (StopAsked): Hunter._stop_asked doesn't raise while she retreats and a held stop shuts
    no gate, so her retreat's chains and walks went on after the held stop's cut, for up to KEY_CHECK_WINDOW_S (the
    review of S1T-agent)."""
    check = _cancel_check(None, lambda: True if client.alarm_up() else None, getattr(h, "stopping", None))
    senses = getattr(h, "senses", None)
    hooks = tuple(hook for hook in (getattr(senses, "checks", None), getattr(senses, "glance_checks", None),
                                    getattr(senses, "waits", None)) if hook is not None)
    for hook in hooks:
        hook.append(check)
    try:
        return away(h, time.monotonic(), why, log, before_play=check)
    finally:
        for hook in hooks:
            if check in hook:
                hook.remove(check)


def _away(h, seen: float, why: Why, log: Callable[[str], None] | None = None,
          rng: random.Random | None = None, before_play: Callable[[], None] | None = None) -> Retreat:
    """away's retreat."""
    log = log or h.log
    out = Retreat(time.monotonic() - seen)
    if out.began >= why.seconds:
        out.result = "too late"
        # (the Lie Detector's with none: its test on screen already, a test seen first, a warning's time not known)
        past = (f"past the {why.seconds:g} s a retreat has" + (f" after the {why.form}" if why.form else "")
                if why.seconds > 0 else CLOSED if why.closed else retreat_over(why.form, 0.0))
        log(f"{why.label}: seen {out.began:.1f} s ago, {past}: she stays where she is")
        return _end(out, seen, log, None, why=why)
    actions = h.actions.moves_only()
    if before_play is not None:  # (retreat_to_safety's cancel: none of her plans goes once it's set)
        _asked_before_plans(actions, before_play)
    # no escort: she keeps clear of monsters (DODGE: of her memory's too, refuges' ties by her danger model)
    nav = Navigator(h.senses, actions, h.model, log=log, variety=0, rng=rng,
                    **({"memory": getattr(h, "memory", None), "danger": lambda: every_kind(h.danger)} if DODGE else {}))
    stop = why.kind not in ("lie_detector", "key_check")  # (a stop's: the safety stop, out of darts; a park's)
    s = None
    try:
        for go in range(why.tries):
            s = sure_look(nav) if why.park else nav.mover.locate(tries=LOCATE_TRIES, mobs=True, wide=True)
            if s is None:  # (a long fall, her tag hidden: again from the next look)
                out.result = "her place isn't sure"
                continue
            # On a rope or in the air: a rope as safe as a safe place is one, where she stays; off any other at once
            # (_onto_platform's look until she's still is over), and down from the air.
            if s.where.platform is None and (hung := hanging(nav, s)) is not None:
                still, rope = hung
                if why.ropes and (p := safe_rope(h, rope, still.where.y, s.monsters)) is not None:
                    out.place, out.result = p, "stayed" if go == 0 else "on a safe rope"
                    if go == 0:
                        log(f"{why.label}: retreat: she stays on {p.text()} ({p.why}; danger {p.danger:.3f}), "
                            f"{time.monotonic() - seen:.1f} s {why.after}")
                    return _end(out, seen, log, nav, still, why)
                log(f"  on the rope at x {rope.x:.0f} (danger {rope_risk(h, rope, still.where.y, s.monsters):.3f} "
                    "there): getting off")
                s = nav.mover.off_rope(still)
            if s.where.platform is None:
                s = nav._onto_platform(s)
            if s.where.platform is None:
                out.result = "lost: not on any platform"
                return _end(out, seen, log, nav, why=why)
            left = why.seconds - (time.monotonic() - seen)
            p = park_place(h, nav, s, why.ropes) if why.park else choose(h, nav, s, left, why.ropes)
            if p.seconds <= 0:  # there (or nowhere better to be had in the time left)
                out.place, out.result = p, "stayed" if go == 0 else out.result
                if go == 0:
                    log(f"{why.label}: retreat: she stays ({p.why}; danger {p.danger:.3f}), "
                        f"{time.monotonic() - seen:.1f} s {why.after}")
                return _end(out, seen, log, nav, s, why)
            if go and trip_s(p.seconds) > left:
                break
            out.place = p
            log(f"{why.label}: retreat to {p.text()} ({p.why}; {p.seconds:.1f} s by route, danger {p.danger:.3f}), "
                f"{time.monotonic() - seen:.1f} s {why.after}" + ("; her moves only, no mouse" if go == 0 else
                                                                  f" (go {go + 1})"))
            telemetry.emit("event", kind="retreat", text=f"{why.event}: retreat to {p.text()} ({p.why})")
            deadline = seen + why.window
            seconds = min(deadline - time.monotonic(), trip_s(p.seconds) + GO_SLACK_S)  # longer: from where she is
            dodge = {}
            linger = stop and STOP_REFUGES and not why.park  # (a park has no hurry to be patient for: as the Lie Detector's, it goes past)
            if DODGE:  # (the evade step's budget: the time the retreat has left; after a stop, refuges to the end)
                dodge = dict(toucher=True, evade_s=max(0.0, deadline - time.monotonic()) if linger else
                             min(navigation.EVADE_S, max(0.0, why.seconds - (time.monotonic() - seen))),
                             refuge_s=math.inf if linger else navigation.EVADE_MOVE_S, deadline_pass=not linger,
                             arrive_waits=ARRIVE_WAITS)  # (short of its x where standing is clear: waits there)
            trip = nav.go(p.platform, x=p.rope.x if p.rope else p.x, seconds=max(0.1, seconds), mode=AVOID, scene=s,
                          vary=False, stand_until=deadline, **dodge)
            out.result = trip.result
            if getattr(trip, "short", ""):  # (ARRIVE_STAND: on the place's platform where standing is clear, not at its x)
                out.result = f"{trip.result} short: {trip.short}"
            if p.rope is not None and trip.result == "arrived":
                s = nav.mover.locate(tries=LOCATE_TRIES)
                if s.where.platform is not None and s.where.platform.id == p.platform:
                    s = nav.mover.hang(p.rope.rope, p.rope.y, p.rope.from_top, s)
                if s.where is not None and s.where.platform is None:
                    out.result = "on the rope"
                    return _end(out, seen, log, nav, s, why)
                out.result = f"not on the rope (on {platform_text(s)})"
            if why.seconds - (time.monotonic() - seen) <= TRIP_S:
                break
    except client.LieDetectorAlarm as e:  # a plan past the player's window, or one it refused
        out.result, out.alarmed = f"stopped: {e}", True
        out.alarm = getattr(e, "alarm", None)  # (her window by the player's clock: `park` raises it again with it)
    except Cancelled as e:  # (retreat_to_safety's cancel, at the look, glance or plan after it was set, or the alarm
        # found up then, AlarmUp, or the pass dialog seen up, DialogUp: she stays)
        out.result = f"stopped: {e}" if isinstance(e, (AlarmUp, DialogUp)) else "cancelled"
        out.alarmed = isinstance(e, AlarmUp)
    except client.PlayerError as e:  # (its words can name another window: the log's, not what's said on the phone)
        log(f"{why.label}: retreat: {e}")
        out.result = "stopped: the player refused a plan"
    except (RuntimeError, ValueError, LookLost) as e:  # no dot, a move the mover can't make from where she is, a look
        out.result = f"stopped: {type(e).__name__}: {e}"  # failing, no game
    return _end(out, seen, log, nav, why=why)


def park(h, ports, log: Callable[[str], None] | None = None, rng: random.Random | None = None) -> Outcome:
    """A park as a function, for a dev command's activity that ends parked (`nav --walk`'s at its end), on the agent's
    parks' terms: retreat_to_safety by PARK, `ports` asked first (nothing sent with the Lie Detector alarm up, the game
    gone, minimized or not in front, the player down), then to `park_place` from now, however far, again from wherever
    a go leaves her, ended at her next look, glance or plan once the alarm is up (`alarm_ends`); how it came out (its
    Outcome) returned, no file written. The Lie Detector at it (its alarm up as the park ends: it blocked the park,
    ended it, or came up as it went; or the player's refusal of a plan of hers on it, Retreat.alarmed, its alarm file
    maybe not written yet) raises client.LieDetectorAlarm, as a hunt's next plan or look does, with her window as that
    refusal carried it (Retreat.alarm: the player's clock, its `closed` once a test shows; none from an alarm found up,
    whose file has it): her retreat from it is the activity's end's (gamelab.agent's Supervisor.run_once: within what's
    left of her window), and the command stops on it (exit code 3). The review of C30: it had asked nothing, so with
    the alarm up its moves (kind alarm.RETREAT, which the player takes all through her window) went on for its own
    place, the player's refusal at her window's end was swallowed (`_away`), and her retreat from the Lie Detector was
    never made: `nav --walk` said "walk done" and exited 0; and raised with no window, the end handler read the alarm
    file alone, whose warning's window won over the refusal's closed one (a test shown within a glance of the warning,
    its form not in the file yet), and her retreat was handed to the player with the test on screen (its gate refusing
    it)."""
    out = retreat_to_safety(SimpleNamespace(hunter=h, log=log, rng=rng, ports=ports), PARK, alarm_ends=True)
    if (out.retreat is not None and out.retreat.alarmed) or ports.alarm.info() is not None:
        raise client.LieDetectorAlarm(f"the Lie Detector at her park ({out.said()})",
                                      alarm=None if out.retreat is None else out.retreat.alarm)
    return out


def sure_look(nav: Navigator) -> Scene | None:
    """A look to set off from for a park, which no plan of hers leads up to (behavior.guard: from whatever's become of
    her): her place SURE_CONF sure on two looks in a row within SURE_DX of each other on one platform, or both off any;
    a fall or a knock waited out, SURE_S at most (None then: she doesn't set off). The look's own checks
    (localization.placecheck, perception.framecheck) have passed by then."""
    last, end = None, time.monotonic() + SURE_S
    while True:
        s = nav.mover.locate(tries=LOCATE_TRIES, mobs=True, wide=True)
        sure = s.where is not None and (s.confidence is None or s.confidence >= SURE_CONF)
        if sure and last is not None and abs(s.where.x - last.where.x) <= SURE_DX \
                and (s.where.platform is None) == (last.where.platform is None) \
                and (s.where.platform is None or s.where.platform.id == last.where.platform.id):
            return s
        last = s if sure else None
        if time.monotonic() > end:
            return None
        time.sleep(ROPE_STILL_S / ROPE_STILL_LOOKS)


def platform_text(s: Scene) -> str:
    return "nothing" if s.where is None or s.where.platform is None else f"platform {s.where.platform.id}"


def hanging(nav: Navigator, s: Scene) -> tuple[Scene, Rope] | None:
    """Look `s` has her on no platform: a look of her hanging on a rope, and the rope; None if she's in the air (the
    scene's `mode`: a still hang never read so in the live record's 675 s of still states it read for; landed meanwhile, or
    still moving after ROPE_STILL_S). Hanging: her dot still over ROPE_STILL_LOOKS looks on no platform, by the nearest
    rope reaching her height (Mover.off_rope's), between its ends."""
    model = nav.model
    if not model.ropes:
        return None
    if getattr(s, "mode", None) == "air":
        return None
    last, still, end = s, 1, time.monotonic() + ROPE_STILL_S
    while still < ROPE_STILL_LOOKS:
        if time.monotonic() > end:
            return None
        time.sleep(0.08)
        now = nav.mover.locate()
        if now.where is None or now.where.platform is not None or getattr(now, "mode", None) == "air":  # (landed; still
            return None                                     # by the dot's coarse steps, a jump's top: 2026-11-05 18:14:51)
        still = still + 1 if math.dist(now.where.dot, last.where.dot) < 0.6 else 1
        last = now
    x, y = last.where.x, last.where.y
    rope = min(model.ropes, key=lambda r: abs(r.x - x) + (0 if r.top - 10 <= y <= r.bottom + 10 else 1000))
    if abs(x - rope.x) > ON_ROPE_X or not rope.top - HANG_TOLERANCE <= y <= rope.bottom + HANG_TOLERANCE:
        return None
    return last, rope


def rope_risk(h, rope: Rope, y: float, seen) -> float:
    """The danger to her hanging on `rope` with her feet at map y, as choose has a rope's: the worst within HANG_SLACK
    of y, with every spawn point's monster at its point or with the monsters `seen` (a look's)."""
    d = every_kind(h.danger)
    return max(d.on_rope(rope, y + dy, look) for dy in (-rope_model.HANG_SLACK, 0.0, rope_model.HANG_SLACK)
               for look in (None, seen))


def safe_rope(h, rope: Rope, y: float, seen) -> Place | None:
    """Hanging on `rope`, her feet at map y (`hanging`): staying there (a Place of 0 s, platform None) if she's safe on it
    (`rope_risk` ROPE_SAFE at most), else None; None too on a map where nothing rates it (no kind's touch known), as
    choose has it. Got off first, a rope she waited on safely (the hunt's rule 9) had sent her over 9 s across the map
    (review, 2026-10-24: the simulator, from the rope at -8, its danger 0)."""
    if not every_kind(h.danger).any:
        return None
    risk = rope_risk(h, rope, y, seen)
    return Place(None, rope.x, "here: a safe rope", 0.0, risk) if risk <= ROPE_SAFE else None


def nearest_safe_place(model, danger, routes, sure_look, ropes: bool, budget: float, *, park: bool = False) -> Place:
    """Where her retreat goes from look `sure_look` (a Scene she's sure of: where she is, the monsters it saw), with
    `budget` s to get there (math.inf: a park), on map `model` (MapModel) by her danger model `danger` (the hunter's:
    attack.danger.Danger, every kind counted, every_kind) and the route planner `routes` (motion.route.Planner: times,
    arrive, quickest); see the module's doc. Pure: no key, no look, the same place for the same inputs. Of the places
    she gets to in time (`trip_s` within `budget`): the quickest of the safe platforms and, `ropes`, the ropes she's
    safe on (from any platform she gets to: attack.ropes, each at its safest height); else the nearest place safe
    enough; else the safest she gets to, or where she is. `park` (`park_place`; behavior.guard; the user, 2026-11-05:
    "the platform picking should be dynamically chosen based on the current map"): only a safe place (Place.safe). A
    map where nothing can touch her (a town), or with no safe place on it: she stays, and it says so. A place no monster
    of any kind reaches ("safe enough" at danger 0: Tree Dungeon's 28) will do where neither a safe platform nor a rope
    is to be had."""
    d = every_kind(danger)
    here, x = sure_look.where.platform, sure_look.where.x
    if park and not d.any and not model.spawn_platforms:
        return Place(here.id, x, "here: nothing on this map can touch her", 0.0)
    counts = d.any  # (no kind's touch known, or no kind: nothing rates a place, only a safe platform is one)
    seen = sure_look.monsters

    def risk(pid: int, gx: float) -> float:
        """The danger there with every spawn point's monster at its point, or with the look's, the worse."""
        return max(d.at(pid, gx, None), d.at(pid, gx, seen)) if counts else 0.0

    def in_time(t: float | None) -> bool:
        return t is not None and trip_s(t) <= budget

    def found(p: Place) -> Place:
        """`p`, but for a park a place that isn't safe: she stays, and it says so."""
        return p if not park or p.safe else Place(here.id, x, "here: no safe place on this map", 0.0, p.danger)

    if wholly_safe(model, here.id):
        return found(Place(here.id, x, "here: a safe platform", 0.0))
    now = risk(here.id, x)
    times = routes.times(here.id, x)
    way = _way_cost(routes, here.id, x, seen) if DODGE else (lambda pid: 0.0)
    safe, hangs, enough, safest = [], [], [], [Place(here.id, x, "here: the safest within reach", 0.0, now)]
    if counts and now <= SAFE_DANGER:
        enough.append(Place(here.id, x, "here: safe enough", 0.0, now))
    for p in model.places:
        t = 0.0 if p.id == here.id else times.get(p.id)
        if t is None or not in_time(t):
            continue
        if p.id != here.id and wholly_safe(model, p.id):
            safe.append(Place(p.id, None, "a safe platform", t, way=way(p.id)))
            continue
        if not counts:
            continue
        lo, hi = p.left + PLACE_IN, p.right - PLACE_IN
        for gx in [lo + i * PLACE_STEP for i in range(int(max(0.0, hi - lo) // PLACE_STEP) + 1)] or [(lo + hi) / 2]:
            tt = routes.arrive(here.id, x, p.id, gx)
            if not in_time(tt):
                continue
            r = max(risk(p.id, min(max(gx + dx, p.left), p.right)) for dx in (-PLACE_SLACK, 0.0, PLACE_SLACK)) \
                if PLACE_SLACK else risk(p.id, gx)
            (enough if r <= SAFE_DANGER else safest).append(
                Place(p.id, gx, "safe enough" if r <= SAFE_DANGER else "the safest within reach", tt, r, way=way(p.id)))
        # (each rope at its safest height, every spawn filled)
        for r in rope_model.refuges(model, d, p.id, None, ROPE_MARGIN) if ropes else ():
            tt = routes.arrive(here.id, x, p.id, r.x)
            if tt is None or not in_time(tt + r.on_s):
                continue
            worse = max([r.danger] + [d.on_rope(r.rope, r.y + dy, seen)  # (the look too)
                                      for dy in (-rope_model.HANG_SLACK, 0.0, rope_model.HANG_SLACK)])
            if worse <= ROPE_SAFE:
                hangs.append(Place(p.id, r.x, "a safe rope", tt + r.on_s, worse, r, way=way(p.id)))
    # the quickest (by its way too: a move by a monster of the look dearer, DODGE); a safe platform before a rope
    if safe or hangs:
        return found(min(safe + hangs, key=lambda c: (round(c.seconds + c.way, 3), c.rope is not None)))
    if enough:
        return found(min(enough, key=lambda c: (round(c.seconds + c.way, 3), c.danger)))
    return found(min(safest, key=lambda c: (round(c.danger, 4), c.seconds)))


def choose(h, nav: Navigator, s: Scene, left: float, hang: bool = True) -> Place:
    """Where her retreat goes from look `s`, with `left` s to get there: `nearest_safe_place`, by hunter `h`'s danger
    model and navigator `nav`'s map and route planner."""
    return nearest_safe_place(nav.model, h.danger, nav.planner, s, hang, left)


def park_place(h, nav: Navigator, s: Scene, hang: bool = True) -> Place:
    """Where she parks from look `s`, and why, on whatever map the hunter has (behavior.guard): `nearest_safe_place`
    with no time limit, a safe place or none (`park`)."""
    return nearest_safe_place(nav.model, h.danger, nav.planner, s, hang, math.inf, park=True)


def wholly_safe(model, pid: int) -> bool:
    """Whether no monster can touch her anywhere on platform `pid`: a safe platform (MapModel.safe) with, OVERHEAD, no
    platform monsters spawn on over it within her height (HER_TALL) where they overlap (its ends and middle)."""
    if not model.safe(pid):
        return False
    if not OVERHEAD:
        return True
    p = model.platform(model.place_of(pid))
    for q in model.spawn_platforms:
        o = model.platform(q)
        lo, hi = max(p.left, o.left), min(p.right, o.right)
        if lo < hi and any(0 < p.y_at(gx) - o.y_at(gx) <= HER_TALL for gx in (lo, (lo + hi) / 2, hi)):
            return False
    return True


def _way_cost(routes, src: int, x: float, seen) -> Callable[[int], float]:
    """How much dearer the quickest way from (platform src, x) onto each platform is (s) with a move by a monster of a
    look (`seen`: on the platform it sets off from within WAY_NEAR of its takeoff, or on the one it lands on within
    WAY_NEAR of where it lands) costing WAY_BLOCKED_S more, as the route planner `routes` weighs it (Planner.quickest
    with that penalty), against without (DODGE: `nearest_safe_place`); 0 where it's none dearer or there's no way.
    Worked out per platform once."""
    near: dict[int, list[float]] = {}
    for m in seen or ():
        if m.platform is not None:
            near.setdefault(m.platform, []).append(m.x)

    def blocked(mv) -> float:
        start = mv.takeoff if mv.takeoff is not None else mv.x
        by = any(abs(mx - start) <= WAY_NEAR for mx in near.get(mv.src, ())) \
            or any(abs(mx - mv.land_x) <= WAY_NEAR for mx in near.get(mv.dst, ()))
        return WAY_BLOCKED_S if by else 0.0

    memo: dict[int, float] = {}

    def cost(pid: int) -> float:
        if not near or pid == src:
            return 0.0
        if pid not in memo:
            plain, weighed = routes.quickest(src, x, pid), routes.quickest(src, x, pid, blocked)
            memo[pid] = max(0.0, weighed.cost - plain.cost) if plain is not None and weighed is not None else 0.0
        return memo[pid]
    return cost


def trip_s(route_s: float) -> float:
    """How long a trip the planner times at `route_s` takes her, by SLACK and TRIP_S."""
    return SLACK * route_s + TRIP_S


def _end(out: Retreat, seen: float, log, nav: Navigator | None, s: Scene | None = None,
         why: Why = LIE_DETECTOR) -> Retreat:
    """The retreat over: her last look (`s`, or one taken now), from the sighting (or the stop) to it (`took`), said.
    A look taken now that's the first to find `retreat_to_safety`'s cancel set (set after the last look of the retreat
    before it: Cancelled, once) ends it "cancelled", and is taken again: where she is is still known. One that's the
    first to find the Lie Detector alarm up (AlarmUp: her trips over before it came), or its pass dialog seen up
    (DialogUp), is taken again, how it went standing."""
    try:
        if nav is not None and s is None:
            try:
                s = nav.mover.locate(tries=LOCATE_TRIES)
            except Cancelled as e:  # (the cancel's check is spent by it: the look goes through now)
                if not isinstance(e, (AlarmUp, DialogUp)):
                    out.result = "cancelled"
                s = nav.mover.locate(tries=LOCATE_TRIES)
    except Exception:  # (no dot: where she is isn't known)
        s = None
    out.took = (s.t if s is not None else time.monotonic()) - seen
    if s is not None and s.where is not None:
        out.where = (None if s.where.platform is None else s.where.platform.id, s.where.x)
        out.air = getattr(s, "mode", None) == "air"
    where = ("where she is isn't known" if out.where is None else
             f"on platform {out.where[0]} at x {out.where[1]:.0f}" if out.where[0] is not None else
             f"off any platform at x {out.where[1]:.0f}")
    log(f"{why.label}: retreat over ({out.result}): {where}, {out.took:.1f} s {why.after}"
        + ("" if out.took <= why.seconds else f" (past the {why.seconds:g} s)"))
    telemetry.emit("event", kind="retreat", text=f"{why.event}: retreat over ({out.result}), {where}, "
                                                 f"{out.took:.1f} s {why.after}")
    return out
