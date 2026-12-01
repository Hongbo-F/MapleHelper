"""A hunt as the agent runs it (the plan's S1: HuntSession), by the user's decisions of 2026-11-16 (2: a hunt resumes
after the user answered a Lie Detector; 4: a safety stop has no resume). Its hunter, navigator and tour are built at its
start (`start`: the build it's given, gamelab.agent.build.hunt_stack live, the simulator's stack in a scenario; built
again from scratch once a Lie Detector that stopped that build is answered, `start_again`: the owner's answer 3 of
2026-11-22), then it's hunted in segments, each a Grind for the time left (a Hunt with `grind` off: --camp), each ended
by what escaped it, typed (Segment.end_of: SegmentEnd, so no log is ever grepped for how it ended, as the grind loops
did), and resumed after an answered Lie Detector with its stack built afresh (`rebuild`), until its minutes are over
(wall clock: the time halted counts) or something ends it for good (Over). The Supervisor drives it
(agent.supervisor.Supervisor.run_session): each segment's end through its one end handler (a failure aside, raised
again, and a hard stop, which has none), the wait while the Lie Detector's alarm is up, the resume.

Built afresh at a resume (the owner's answer 5 of 2026-11-19: "after lie detector, the perception should re-run from
scratch"): the segment after an answered Lie Detector hunts with a hunter, navigator and tour of its own, built on the
perception client and eyes of the stack before (`rebuild`: `again`, gamelab.agent.build.hunt_stack's `on` live, the
simulator's on its one feed and eyes; with none, no resume: never the start's whole build, which sends), and no patrol
(its Grind makes its own). Nothing she perceived before reaches it: her memory of the monsters, her drops and kills
(memory, drops, ledger), the meter, the spawn clock, her senses, the navigator's chains and the patrol's belief are new;
what the client holds that nothing drained is dropped first (Feed.drain_events: the wait's events); and the new drop
store takes no strip of drops perception searched before it (DropStore.strips_since). What goes on is what isn't
perception: the session's own (its policy, budget, stop, cancel, GameWatch, rng, segments and records), her keys, her
window fix and her stats' run as the hunter before had them (agent.build.hunter_again), and what her files hold (her
touches, stats, damage book, grounds, pet). Each segment has a Grind of its own, whose making re-points the hooks it
sets on its hunter and navigator, and whose run puts back what it set for its run (Hunt.run's `finally`). The
simulator's loop_tree_lie_detector_age_out shows it rather than assumes it.

Its stop is in memory (Stop: in place of lab/stop_hunt.json and the grind loops' STOP file): the hunter reads it as its
`stop_asked`, StopAsked at its next look; asked `now` (a hard stop), it ends the session with no park and no resume, and
the session's `cancel` ends a retreat or park of its driver's at her next look (so does a held stop's, which asks no
park), its `stopping` one the hunt makes for itself (a key check's: Hunter.stopping) and refuses every whole frame her
eyes would read for the session from then on (Frames), and every bring-forward of the agent's process while the session
runs (Supervisor.front_refused: a read under way as it came too). With the game minimized or behind she stands still
(Senses.regain; her first look too: behavior.hunt.Hunt.run) until her looks bring it back, once nobody has used the
keyboard or mouse for FRONT_QUIET_S (the agent's gate: Supervisor.front_refused), and the game sent behind its policy's
focus_losses times within focus_loss_window_s ends the session (FrontWatch, FrontTaken: taken over, the owner's answer 2
of 2026-11-19), those of a resume's wait after a Lie Detector counted too, from the agent's own bring-forward to look
at its pass dialog on (FrontWatch.count: the call stated to the owner with run J's hand-off, (ii)); with no game window
at all for GAME_GONE_S the session is over (GameWatch, GameGone: no park, after a relaunch she's at login or in town,
and a hunt standing still would go on there).
"""

import enum
import math
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ..behavior.retreat import Cancel
from ..behavior.safety import HuntStop, StopAsked
from ..control import client
from ..settings import Checks
from .control import FRONT_QUIET_S

GAME_GONE_S = 60.0  # s with no game window while she hunts before the segment ends (GameGone: no park)
SEGMENT = "tour"    # a segment's telemetry command (its own file, as `tour --loop`'s: analysis.walkfit picks it)
GONE = "gone"       # the kind of fault that's no game window (perception.framecheck.Problem.kind)
UNSURE = "perception"  # ... and the kind that says nothing of the window (the perception service not reached, no state)
# (the owner's answer 2 of 2026-11-19) The game sent behind this many times within FOCUS_LOSS_WINDOW_S while she hunts
# ends the hunt: someone is using the PC (FrontWatch; HuntPolicy's defaults, lab/settings.toml's [hunt] focus_losses,
# focus_loss_window_s)
FOCUS_LOSSES = 3
FOCUS_LOSS_WINDOW_S = 60.0
# ... and until then her looks bring it back once nobody has used the keyboard or mouse for FRONT_QUIET_S
# (agent.control's, where `ctl`'s words read it with nothing of the stack loaded; a `ctl stop --quit`'s park with the
# game in front already goes by it too, its own bring-forward at once: the owner's answer 3 of 2026-11-25, her hunt's
# stop for one bringing it back at once, its losses said so: FrontWatch's `back`)
TAKEN_BY = "the hunt taken over"  # who asked the session's stop at a takeover (Stop.ask's `by`), and the hold's words
# (the call stated to the owner with run J's hand-off and not objected to, (ii): the takeover rule held in a hunt's
# resume's wait after a Lie Detector too, from the agent's own first bring-forward to look at its pass dialog on, each
# send-behind after it a loss: FrontWatch.count) where a loss counted there comes, in words, and how the game comes back
# after it (the agent's look at that dialog, by the quiet rule: Supervisor._resume_front)
RESUME_WAIT = "in the hunt's wait to resume after the Lie Detector"
RESUME_BACK = (f"brought back by the agent to look at the Lie Detector's pass dialog once nobody has used the keyboard "
               f"or mouse for {FRONT_QUIET_S:g} s")


@dataclass(frozen=True)
class HuntPolicy:
    """How a session hunts (`ctl hunt`'s, as `tour --loop`'s flags had it): on map `map_id` for `minutes` (wall clock,
    the time halted on a Lie Detector counted; None: until stopped); after an answered Lie Detector it resumes
    (`resume`, decision 2) if `shortest_segment_s` are left at least (the grind loop's MIN_LEFT, a minute), waiting
    `alarm_wait_s` for the answer at most (the grind loop's ALARM_WAIT_S); `grind` (False: --camp, a Hunt); her attack
    (behavior.attacks.MODES; "choice" by default, as `tour --loop`'s --attack and lab/settings.toml's [hunt] attack
    have it: what her hunts use today), the safety stop's `low_hp` (None: her reserve), her potion key's `potion_hp`;
    the seed of its navigator's and tour's choices (None: random), the route ways (`--ways`), the grounds' tie
    (`--ground-tie`) and the kinds worth hunting (None: the tour's); the game sent behind `focus_losses` times within
    `focus_loss_window_s` while a segment runs ends it, taken over (FrontWatch; 0: never), and in a hunt's resume's
    wait after a Lie Detector, from the agent's own bring-forward to look at its pass dialog on (FrontWatch.count).
    `checks`: lab/settings.toml's [checks] as its start read them (gamelab.settings.Checks; all on by default, as every
    hunt before them), handed to her hunter's build (agent.build: its loot, her stat window's read and her chat box's
    collapse at its start, the key check, the out-of-darts and out-of-MP stops, each off for the hunt;
    `window_size_fix` isn't a hunt's)."""
    map_id: int
    minutes: float | None = None
    resume: bool = True
    shortest_segment_s: float = 60.0
    alarm_wait_s: float = 600.0
    grind: bool = True
    attack: str = "choice"
    low_hp: float | None = None
    potion_hp: float = 0.45
    seed: int | None = None
    ways: int | None = None
    ground_tie: float | None = None
    kinds: frozenset | None = None
    focus_losses: int = FOCUS_LOSSES
    focus_loss_window_s: float = FOCUS_LOSS_WINDOW_S
    checks: Checks = Checks()


class Over(enum.Enum):
    """Why a session is over (one reason, once: HuntSession.end)."""
    TIME_UP = "time up"                # its minutes over (or under the shortest segment left after a Lie Detector)
    STOPPED = "stopped"                # asked to (StopAsked: `ctl stop`), or while halted
    STOP = "stop"                      # a stop for whoever is at the PC: out of darts or MP, a key check's, the stat
                                       # window's
    SAFETY_STOP = "safety stop"        # her HP stayed low: never resumed (decision 4)
    LIE_DETECTOR = "lie detector"      # answered, with resume off
    TRUTH_BOOTH = "truth booth"        # the Truth Booth seen in the cycle: the map to confirm
    UNANSWERED = "unanswered"          # the alarm still up `alarm_wait_s` into the wait
    ERROR = "error"                    # anything else a segment raised
    GAME_GONE = "game gone"            # no game window for GAME_GONE_S (no park: after a relaunch she's elsewhere)
    BUILD_FAILED = "build failed"      # its stack couldn't be built (too strong, her HP number not read, ...)
    TAKEN_OVER = "taken over"          # the game sent behind focus_losses times within focus_loss_window_s (FrontWatch)


class GameGone(Exception):
    """The game's window gone for GAME_GONE_S while she hunts: the segment ends (Failed, where "game"), with no park."""


class GameWatch:
    """The game window gone while she hunts (the session's hunter's Senses: a `waits` hook and a listener, from its
    start): looks with nothing to act on for no game window (GONE) for GAME_GONE_S in a row while a segment runs
    (`armed`: Segment.run) raise GameGone out of the look; Senses.regain and Hunt.run let it through, so the segment
    ends (Failed, where "game") and the session with it, with no park. A fault of another kind or a look that passes
    starts it afresh (the window there: minimized, behind, another size, stood still for as before), but not one that
    says nothing of the window (UNSURE: the perception service not reached); nor do her retreats and parks, which it
    doesn't watch. `clock`: the session's (monotonic)."""

    def __init__(self, clock=time):
        self.clock = clock
        self.armed = False
        self.since: float | None = None  # when the looks first had no game window, in a row (the clock's monotonic)

    def watch(self, senses) -> None:
        """Its hooks on `senses` (a hunter's: localization.senses.Senses): told of every look with nothing to act on
        (`waits`) and of every look that passed (`listeners`)."""
        senses.waits.append(self.wait)
        senses.listeners.append(self.passed)

    def arm(self, on: bool) -> None:
        """A segment's run starts (`on`) or ends: counted afresh either way."""
        self.armed, self.since = on, None

    def wait(self, problem) -> None:
        """A look with nothing to act on, for `problem` (perception.framecheck.Problem; Senses.waits): GameGone once
        there has been no game window GAME_GONE_S in a row."""
        kind = getattr(problem, "kind", None)
        if not self.armed or kind not in (GONE, UNSURE):
            self.since = None
            return
        if kind != GONE:
            return
        now = self.clock.monotonic()
        if self.since is None:
            self.since = now
        elif now - self.since >= GAME_GONE_S:
            raise GameGone(f"no game window for {now - self.since:.0f} s ({problem.why}): the hunt is over")

    def passed(self, scene) -> None:
        """A look passed its checks (Senses.listeners): the game is there."""
        self.since = None


class PassDialogUp(HuntStop):
    """(the agent's check on a hunt's looks and glances, from its start's steps on: Supervisor._dialog_check) The Lie
    Detector's pass dialog seen up while she hunts, or as her hunt starts (the owner's answer 2 of 2026-11-24's second
    round: "you can not move her if the 'successfully passed' dialog is still up"): a hunt asked with it not known (the
    game behind, a dialog left up before the agent started), its looks having brought the game forward. Nothing more is
    sent into it, and no retreat (nothing moves her with it up). Raised at a segment's look or glance, it's a stop for
    whoever is at the PC to put right, for later: the hunt over there (Over.STOP), said and paged (its `page`), a park
    wanted after it, the guard's (held while the dialog is up). Raised at her start's steps' looks, her start fails
    there: the hunt never starts (Over.BUILD_FAILED; its reply "the hunt didn't start (PassDialogUp: ...)", the agent's
    log the same), nobody paged and no park wanted after it, as for any start that fails."""
    label = "PASS DIALOG"
    title = "Pass dialog"
    event = "pass_dialog_stop"
    ends = "where she is, nothing more sent: close the dialog at the game"
    after = "The hunt ended where she is: the Lie Detector's pass dialog is up."
    later = True

    def page(self) -> tuple[str, str]:
        """Its page, its words (the Supervisor's DIALOG_LEFT: they say to close it at the game) once."""
        return ("MapleStory: the hunt stopped", f"the hunt stopped: {self}")


class FrontTaken(Exception):
    """The game sent behind its policy's focus_losses times within focus_loss_window_s while she hunted (FrontWatch):
    someone is using the PC. Raised at the segment's hunter's next look, glance or look with nothing to act on; the
    segment ends (TakenOver) and the session with it (Over.TAKEN_OVER)."""


class FrontWatch:
    """The game's place in front while she hunts (the owner's answer 2 of 2026-11-19: "if a live run is ongoing, maybe
    we should switch the game window back to top? Only abort after repeated losing focus in a short window, that
    indicates a human is trying to send the game to background"). Told of every change of the foreground (`told`:
    Windows' EVENT_SYSTEM_FOREGROUND, on the agent's desktop thread: one a change, whichever window took it; None, one
    whose window couldn't be read), it counts one loss each time the game goes from in front to behind while a segment
    runs (`arm`), a minimize too, and so in a hunt's resume's wait after a Lie Detector from the agent's own first
    bring-forward to look at its pass dialog on till that wait is over (`count`: Supervisor._resume_front, `_halted`,
    none while the client is at a size that dialog isn't looked at and nothing of the agent's own sets right, the wrong
    resolution say (Supervisor._kept_size: full screen with the window fix on is looked at once it has set it right,
    its look bringing the game back meanwhile, so counted there), where no look of the agent's brings the game back,
    nor while its alarm is read up again, the person answering it at the game, till the agent's next bring-forward
    after its clear; over before its resume is decided, so one told after that is no loss, as between segments;
    the call stated to the owner with run J's hand-off, (ii), its words RESUME_WAIT, the game brought back by that
    look, RESUME_BACK: run J's probe had the game pulled forward 26 times in 5 minutes there, no loss counted); the key
    player's BEHIND, its "game not in front" and the looks that fail for it come of that one change and count nothing
    more. `losses` of them within `window_s` s (a session's: `start`, its policy's focus_losses and
    focus_loss_window_s; 0 losses: never), in a segment and that wait together: taken over (`taken`, in words: where
    they came, or, some while she hunted and some in that wait, where the last came, the review of 43363950 having
    found the last one's place said of them all), told
    once (`on_taken(why)`, on the telling thread), and `check` (a Senses checks, glance_checks and waits entry of the
    segment's hunter) raises FrontTaken from then on (in that wait the Supervisor ends the session itself at its next
    look at the alarm: `_taken_waiting`). Until then it says where the game is for the agent's gate
    (Supervisor.front_refused): her looks bring the game back only while Windows tells the changes (`heard`: nothing
    told yet, no word of them) and where the foreground is is known (`front` not None), and only once nobody has used
    the keyboard or mouse for FRONT_QUIET_S, from the segment's start (no "at once": her first look stands still for
    the game behind as her loop does, behavior.hunt.Hunt.run). `held`: the words of the front held after a takeover
    (`hold`, until `release`: the next `ctl hunt` the agent's loop takes). Neither armed nor counting (her retreats and
    parks, the Lie Detector's wait till the agent's own bring-forward in it, a hunt's start, between hunts) it counts
    nothing, the foreground followed all the same; counting alone (`count`) is no segment for the agent's gate.
    `now()` (monotonic), `in_front()` (where the foreground is as a segment starts: the ports' window; None: not
    known), `say(text)` (each loss said), `back()` (how the game comes back after a loss, in words, where it isn't by
    that quiet rule: the Supervisor's, at once while her hunt's stop for a `ctl stop --quit` waits for it; None, or none
    given: by the rule, RESUME_BACK's in that wait). The agent's own bring-forward that came (`came`: a quit's): the
    game in front from then on by its word, unless Windows has told it leave the front since that began
    (`departures`), so its word of that return, told later, changes nothing, and only a departure it tells after it has
    the game behind again (the Supervisor's at-once gate for her hunt's stop: the review of S1J-restart-park found the
    word from before it, still standing till Windows told the return, letting the game be brought forward again over a
    departure not told yet, the takeover's among them); where Windows told a foreground it couldn't read as it ran,
    that word stands (not known: the gate fails closed on it), but the game is taken for in front by the agent's own
    bring-forward behind it (`_came_unread`), so the next other window Windows tells is a departure, and a loss while
    a segment runs or that wait counts (the audit of run J found that send-behind, None to behind, counted nothing, and
    a third meant as a takeover uncounted). `word()`: where the game is and the takeover's words, read in one hold of
    its lock, as `told` sets them."""

    def __init__(self, now: Callable[[], float], in_front: Callable[[], bool | None] | None = None,
                 on_taken: Callable[[str], None] | None = None, say: Callable[[str], None] = print,
                 back: Callable[[], str | None] | None = None):
        self.now, self.in_front, self.on_taken, self.say, self.back = now, in_front, on_taken, say, back
        self.losses, self.window_s = FOCUS_LOSSES, FOCUS_LOSS_WINDOW_S
        self.front: bool | None = None  # the game the foreground at the last word (None: not known)
        self.heard = False  # Windows has told a change (or the foreground as its hook was set): it tells them
        self.armed = False
        self.counting = False  # (`count`: a hunt's resume's wait, from the agent's own bring-forward in it on)
        self.lost: deque[float] = deque()  # when each loss came, within `window_s` of the newest
        self._waits: deque[bool] = deque()  # ... and whether each came in a resume's wait (`count`), not a segment
        self.taken: str | None = None
        self.held: str | None = None
        self._told = 0  # changes told so far (`told`): one told while `arm` asks where the foreground is wins over it
        # departures told so far (the game from in front to behind, armed or not: `told`): one told while the agent's
        # own bring-forward runs wins over its `came`
        self._left = 0
        # (`came`, Windows having told a foreground it couldn't read as the agent's own bring-forward ran: `front` None
        # standing) the game in front by that bring-forward behind that word, till Windows tells a foreground it can
        # read (`told`, `arm`'s answer): the next other window then a departure, a loss while counted
        self._came_unread = False
        self._lock = threading.Lock()

    def start(self, losses: int, window_s: float) -> None:
        """A session's start: its policy's numbers, no loss counted, not taken."""
        with self._lock:
            self.losses, self.window_s = losses, window_s
            self.lost.clear()
            self._waits.clear()
            self.taken = None

    def arm(self, on: bool) -> None:
        """A segment's run starts (`on`: where the foreground is now asked, `in_front`) or ends. A change told while it
        asks (`told`, the desktop's thread) is newer than its answer and kept: the answer had overwritten it, the game
        come to the front as a segment was armed taken for behind, and the person's next click away not counted as a
        loss (the review of U4)."""
        with self._lock:
            told = self._told
        front = self._asked() if on else None
        with self._lock:
            self.armed = on
            if on and self._told == told:
                self.front = front
                self._came_unread = self._came_unread and front is None  # (known now: that word's, not the return's)

    def _asked(self) -> bool | None:
        try:
            answer = None if self.in_front is None else self.in_front()
        except Exception:
            answer = None
        return answer if isinstance(answer, bool) else None

    def count(self, on: bool) -> None:
        """(a hunt's resume's wait after a Lie Detector: Supervisor._resume_front as its bring-forward to look at the
        pass dialog begins, `_halted` as that wait ends, before its resume is decided and while its alarm is read up
        again) Each loss counted from now (`on`), as while a segment runs, or no more: once this has returned, none is
        counted by it (`told` counts one under the same lock, its takeover set in the same hold); nothing else of a
        segment's (`armed`: the gate's rule, `arm`'s ask) with it."""
        with self._lock:
            self.counting = on

    def told(self, front: bool | None) -> None:
        """(any thread: the desktop's) The foreground now the game's (`front`), another window's, or not known
        (None). Not known since the agent's own bring-forward came behind such a word (`came`: `_came_unread`), the
        game is taken for in front by it: another window told then is a departure, as from in front."""
        said = taken = None
        with self._lock:
            self.heard, self._told = True, self._told + 1
            was, self.front = self.front, front
            if was is None and self._came_unread:  # (in front by the agent's own bring-forward, behind that word)
                was = True
            self._came_unread = self._came_unread and front is None  # (a word it can read: that one's from now)
            if was is True and front is False:
                self._left += 1
            if not ((self.armed or self.counting) and was is True and front is False) or self.taken is not None:
                return
            now = self.now()
            wait = not self.armed  # (a hunt's resume's wait: `count`)
            self.lost.append(now)
            self._waits.append(wait)
            while now - self.lost[0] > self.window_s:
                self.lost.popleft()
                self._waits.popleft()
            n = len(self.lost)
            if self.losses and n >= self.losses:
                times = "once" if n == 1 else f"{n} times in {now - self.lost[0]:.0f} s"
                where = RESUME_WAIT if wait else "while she hunted"
                both = len(set(self._waits)) > 1  # (some while she hunted, some in its wait: the last one's place)
                self.taken = taken = f"the game sent behind {times}" + (f", the last {where}" if both else f" {where}")
            else:
                ends = f"{self.losses} end the hunt" if self.losses else "[hunt] focus_losses 0: never ended for it"
                where = RESUME_WAIT if wait else "while she hunts"
                said = f"the game sent behind {where} ({n} within {self.window_s:g} s; {ends}): "
        if said is not None:
            self.say(said + self._back(wait))
        if taken is not None and self.on_taken is not None:
            self.on_taken(taken)

    def _back(self, wait: bool = False) -> str:
        """(`told`, outside its lock) How the game comes back after a loss, in words: `back()`'s where it says (a
        `ctl stop --quit`'s stop: at once; one that fails says nothing), else once nobody has used the keyboard or mouse
        for FRONT_QUIET_S (`wait`, a hunt's resume's wait: by the agent's look at the pass dialog, RESUME_BACK)."""
        try:
            words = None if self.back is None else self.back()
        except Exception:
            words = None
        if isinstance(words, str) and words:
            return words
        if wait:
            return RESUME_BACK
        return f"brought back once nobody has used the keyboard or mouse for {FRONT_QUIET_S:g} s"

    def departures(self) -> int:
        """How many times Windows has told the game leave the front so far (`came`'s `since`)."""
        with self._lock:
            return self._left

    def came(self, since: int) -> None:
        """(the agent's own bring-forward of the game came: Supervisor._quit_front) The game in front from now, unless
        Windows has told it leave the front since `since` (`departures()` as that bring-forward began: that word is
        newer, and stands), or told a foreground it couldn't read meanwhile (`front` None: a gate that let it begin had
        it known, so that word is newer, and stands, the gate failing closed on it: the review of S1J-restart-park);
        then the game is taken for in front by it behind that word (`_came_unread`), so the next other window Windows
        tells is a departure, and a loss where losses count (`told`: the audit of run J found the third send-behind of a
        takeover uncounted after such a word)."""
        with self._lock:
            if self._left == since:
                if self.front is not None:
                    self.front = True
                else:
                    self._came_unread = True

    def word(self) -> tuple[bool | None, str | None]:
        """Where the game is by the last word (`front`) and the takeover's words (`taken`: None, none), in one hold of
        its lock: `told` counts the loss that takes it over in the same hold as it takes that word, and `on_taken`
        (the Supervisor's hold of the front) comes only after it lets the lock go."""
        with self._lock:
            return self.front, self.taken

    def check(self, *_) -> None:
        """(the segment's hunter's Senses: checks, glance_checks, waits) FrontTaken once taken over."""
        if self.taken is not None:
            raise FrontTaken(self.taken)

    def hold(self, why: str) -> None:
        """Nothing of the agent's process brings the game forward (its gate), for `why`, until `release`."""
        with self._lock:
            self.held = why

    def release(self) -> str | None:
        """The hold lifted: what it was (None: none)."""
        with self._lock:
            held, self.held = self.held, None
        return held


class SegmentEnd:
    """How a segment ended, typed (Segment.end_of): its time up, or what escaped its run. `raised`: what it raised
    (None: nothing, its time up)."""
    raised: BaseException | None = None
    what = "ended"  # in words, for its record


@dataclass(frozen=True)
class TimeUp(SegmentEnd):
    """It ran its time (or its hunt gave up, "stuck") and stood by: its report (behavior.hunt.HuntReport)."""
    report: object = None
    what = "time up"


@dataclass(frozen=True)
class LieDetected(SegmentEnd):
    """The Lie Detector alarm stopped it (client.LieDetectorAlarm, `alarm`: the refusal's payload with it, when it
    carried one)."""
    alarm: client.LieDetectorAlarm
    what = "the Lie Detector"

    @property
    def raised(self) -> BaseException:
        return self.alarm


@dataclass(frozen=True)
class Stopped(SegmentEnd):
    """A stop asked for (behavior.safety.StopAsked: `ctl stop`, the session's Stop; `later`: the game away)."""
    stop: StopAsked
    what = "stopped"

    @property
    def raised(self) -> BaseException:
        return self.stop


@dataclass(frozen=True)
class HuntStopped(SegmentEnd):
    """A stop for whoever is at the PC to put right (behavior.safety.HuntStop: the safety stop, out of darts or MP, a
    key check's, the stat window's)."""
    stop: HuntStop
    what = "a stop"

    @property
    def raised(self) -> BaseException:
        return self.stop


@dataclass(frozen=True)
class TakenOver(SegmentEnd):
    """The game sent behind too often while she hunted (FrontTaken: the Supervisor's FrontWatch): someone is using the
    PC."""
    taken: FrontTaken
    what = "taken over"

    @property
    def raised(self) -> BaseException:
        return self.taken


@dataclass(frozen=True)
class Failed(SegmentEnd):
    """Anything else it raised (`exc`), and where (`where`): "game" (GameGone), "player" (client.PlayerError),
    "perception" (raised in gamelab.localization or gamelab.perception), "navigator" (in gamelab.control.navigator or
    mover), else "other"."""
    exc: BaseException
    where: str = "other"
    what = "failed"

    @property
    def raised(self) -> BaseException:
        return self.exc


def _frameless(exc: BaseException | None) -> None:
    """`exc` and every exception it was raised from or in (`__cause__`, `__context__`) let go of their tracebacks:
    a segment's end kept in its record holds no frame of the stack it ended (HuntSession.rebuild)."""
    todo, seen = [exc], set()
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        e.__traceback__ = None
        todo += [e.__cause__, e.__context__]


def where_raised(exc: BaseException) -> str:
    """Where an exception that isn't the game gone or the player's was raised, by the innermost of gamelab's frames it
    went through: "perception" (gamelab.localization, gamelab.perception), "navigator" (gamelab.control.navigator,
    gamelab.control.mover), else "other"."""
    module, tb = "", exc.__traceback__
    while tb is not None:
        name = tb.tb_frame.f_globals.get("__name__", "")
        if name.startswith("gamelab."):
            module = name
        tb = tb.tb_next
    if module.startswith(("gamelab.localization", "gamelab.perception")):
        return "perception"
    if module.startswith(("gamelab.control.navigator", "gamelab.control.mover")):
        return "navigator"
    return "other"


class Stop:
    """A hunt's stop asked, in memory (in place of lab/stop_hunt.json and the grind loops' STOP file): `ask(by)` from
    any thread (`ctl stop`), `asked()` (the session's hunter's stop_asked: StopAsked at its next look), `clear()`; when
    it was asked (`at`, the clock's wall time) and by whom (`by`); None until it is. `ask(by, now=True)`: a hard stop
    (`ctl stop --now`), every input stopped: the session over with no park and no resume (Supervisor.run_session), and
    `cancel` set (the session's: her retreat or park running ends at her next look); `now` says so, False until then.
    `ask(by, park=False)`: the stop of the command that held the hunt, ended (`tour --loop`'s: Supervisor's held stop):
    the hunt ends with no park of the agent's own, a park wanted, the guard's (Supervisor._segment: StopAsked's
    `held`); `parks` says whether its end parks her, False from the first stop that asks none, whatever's asked after
    it (where the agent can't tell whether someone plays her it sends nothing of its own); `cancel` set too, so a
    retreat or park of the session's, under way or begun after it, ends at her next look or never starts (the review
    of S1T-agent: one asked as her time up's park was about to begin, still HUNTING, let that park run whole);
    `ask(by, park=False, cancel=False)` (`run --restart`'s: Supervisor._stop_posted), the same with the cancel left
    alone, so a retreat or park of the session's moving her, or begun at its end (her retreat from the Lie Detector, a
    safety stop's), goes on to its end. `stopping()`: why nothing more of the agent's own is sent for the hunt, once
    either is asked."""

    def __init__(self, clock=time, cancel: Cancel | None = None):
        self._clock, self._cancel = clock, cancel
        self._event = threading.Event()
        self.at: float | None = None
        self.by: str | None = None
        self.now = False
        self.parks = True

    def ask(self, by: str = "ctl stop", now: bool = False, park: bool = True, cancel: bool = True) -> None:
        self.at, self.by = self._clock.time(), by
        self.parks = self.parks and park  # (before it shows as asked: whoever sees it asked sees whether it parks)
        if now:  # (before the stop shows as asked: whoever sees it asked sees it's now)
            self.now = True
        if (now or (not park and cancel)) and self._cancel is not None:
            self._cancel.set()
        self._event.set()

    def asked(self) -> bool:
        return self._event.is_set()

    def stopping(self) -> str | None:
        """Why nothing more of the agent's own is sent for the hunt now, in words (None: it may go on): a hard stop
        asked (`now`), or a stop that asks no park (`parks` False: the held stop, `tour --loop`'s end); never a plain
        `ctl stop`, whose park at the hunt's end is the agent's own, asked. Its stack's build asks it as it goes
        (agent.build.hunter_for's `stopped`: its start's next step, plan or look isn't taken once it says why), the
        Supervisor builds none and starts no segment once it does (Supervisor.run_session), a retreat the hunt makes
        for itself ends at her next look, glance or plan (its hunter's `stopping`: retreat.away_till_alarm), no whole
        frame of her eyes' is read for the hunt after it (Frames), and nothing of the agent's process brings the game
        forward while the session runs (the agent's gate, Supervisor.front_refused: a read under way as it came too)."""
        if self.now:
            return f"stopped now ({self.by})"
        if self.asked() and not self.parks:
            return f"stopped ({self.by}): nothing more of the agent's own sent for it"
        return None

    def clear(self) -> None:
        self._event.clear()
        self.at = self.by = None
        self.now, self.parks = False, True


class Frames:
    """(a hunt session's hunter's eyes, from its start: HuntSession._take) Her eyes' whole frames (perception.eyes.Eyes
    .full_frames: the perception client's full_frame, which brings the game forward for one it can't take) refused once
    the session's stop has nothing more of the agent's own sent for it (`stopping`, Stop.stopping: a held or a hard
    stop), StopAsked before the read, as her start's are (agent.build.stoppable_start), for the session's whole life:
    a key check's window read, her stat window's put off to the hunt loop, her pet's panels, the pickup log, the message
    bar (Eyes._capture, messages, chat_line). Her looks keep their hands off after a held stop, but these reads went on
    between them and brought the game in front of the console `tour --loop` had ended in (the review of S1T-agent).
    A read under way as the stop comes isn't cut here: its bring-forward for a frame it can't take is the agent's
    gate's to refuse (Supervisor.front_refused asks Stop.stopping too, at the switch and at every look of its wait).
    `own`: the eyes' own, which her idle hunter gets back (Supervisor._adopt)."""

    def __init__(self, own: Callable, stopping: Callable[[], str | None]):
        self.own, self.stopping = own, stopping

    def __call__(self, *args, **kw):
        if self.stopping() is not None:
            raise StopAsked()
        return self.own(*args, **kw)


@dataclass
class SegmentRecord:
    """One segment of a session: when it started (the clock's monotonic), the minutes it was given, when it ended and
    how (None: running)."""
    started: float
    minutes: float
    ended: float | None = None
    end: SegmentEnd | None = None


@dataclass
class SessionReport:
    """What a session did: its segments, its resumes and Lie Detectors, why it's over (None: not yet), and her
    retreats' and parks' records in turn (behavior.retreat.Retreat.record, each with whom it was for: "for"). `str()`:
    `hunt done: <report>` a segment that ran its time (as `tour --loop` printed it), then a line for the whole."""
    segments: list[SegmentRecord]
    resumes: int
    lie_detectors: int
    over: Over | None
    retreats: list[dict]

    def __str__(self) -> str:
        lines = [f"hunt done: {s.end.report}" for s in self.segments if isinstance(s.end, TimeUp)]
        lines.append(f"session: {len(self.segments)} segment(s), {self.resumes} resume(s) after "
                     f"{self.lie_detectors} Lie Detector(s); over: {self.over.value if self.over else 'not yet'}")
        return "\n".join(lines)


class HuntSession:
    """One hunt by policy `policy` (see the top). `build(policy) -> (hunter, nav, tour)` builds its stack at its start;
    `again(policy, hunter) -> (hunter, nav, tour)` builds it afresh at a resume on that hunter's perception client and
    eyes (`rebuild`: the agent and the simulator give one; None: no resume, fail closed, never `build` again for one,
    whose new client, size fit, restore and start reads would go out seconds after the person answered the test: only
    a start the Lie Detector stopped, with no stack to build on, is built so again, `start_again`); `clock`
    (monotonic, time, sleep: the ports') its budget goes by; `log` says its lines; `rng` (None: the navigator's own) is
    what her retreats' and park's trips go by; `telemetry(name, map_id)` starts each segment's own telemetry (`tour`, as
    `tour --loop` recorded; None: none, the simulator's); `freeze`: its start and each resume's build are followed by a
    gc freeze (gcstats.freeze, by the Supervisor's run_session: the agent's process), not in the simulator, whose
    process isn't the session's alone and whose trace would carry a count that depends on what ran before it."""

    def __init__(self, policy: HuntPolicy, build: Callable, *, clock=time, log: Callable[[str], None] = print,
                 rng: random.Random | None = None, telemetry: Callable[[str, int], None] | None = None,
                 freeze: bool = True, again: Callable | None = None):
        self.policy, self.build, self.clock, self.log = policy, build, clock, log
        self.rng, self.telemetry, self.freeze, self.again = rng, telemetry, freeze, again
        self.hunter = self.nav = self.tour = None
        # the grind's loop and belief (behavior.patrol.Patrol), from segment to segment on the same stack (none after a
        # resume's rebuild: its Grind makes its own)
        self.patrol = None
        # Set from any thread (a hard stop: Stop.ask(now=True); a held stop: Stop.ask(park=False)), her retreat or park
        # its driver runs (Supervisor: the Lie Detector's, a stop's, the time-up park) ends at her next look, or never
        # starts (behavior.retreat.retreat_to_safety)
        self.cancel = Cancel()
        self.stop = Stop(clock, self.cancel)
        self.game = GameWatch(clock)  # the game window gone while she hunts (GameGone), on its hunter from its start
        self.segments: list[SegmentRecord] = []
        self.over: Over | None = None
        self.resumes = 0
        self.lie_detectors = 0
        self.retreats: list[dict] = []  # her retreats' and parks' records (Retreat.record), each with its "for"
        self.started: float | None = None   # the clock's monotonic at its start
        self.deadline: float | None = None  # ... and when its minutes are over (None: until stopped)
        # what its start's hunter checks at each look and glance from before its start's steps (Senses.checks and
        # glance_checks: agent.build.hunter_for's `checks`, the agent's host hands them on; the Supervisor's pass
        # dialog's, which may raise: Supervisor._dialog_check)
        self.checks: list[Callable] = []

    def start(self) -> None:
        """Its stack built (`build`), once a session, its budget counted from now, its hunter's stop this session's
        (the hunter reads `stop.asked` at its looks, and `stop.stopping` in a retreat it makes for itself:
        Hunter.stopping, and before each whole frame her eyes read: Frames), and its hunter's looks watched for the
        game gone (`game`: GameWatch): `_take`."""
        if self.started is not None:
            raise RuntimeError("a hunt session starts once")
        self.started = self.clock.monotonic()
        minutes = self.policy.minutes
        self.deadline = None if minutes is None else self.started + minutes * 60.0
        self._take(self.build(self.policy))

    def start_again(self) -> None:
        """Its start built again from scratch, the one before stopped by the Lie Detector's alarm before any stack was
        its own (`hunter` None: the owner's answer 3 of 2026-11-22, a Lie Detector as its start is built is one during
        the hunt, and once it's answered the hunt starts again from scratch): `build` as at its start, the whole of it
        (a new perception client, the client's size set right, a minimized game brought back, her start's reads),
        taken as then (`_take`); its budget as its start counted it (wall clock: the time halted counts, as at any
        resume). RuntimeError before its start, or once a stack is its own (`rebuild` builds afresh then)."""
        if self.started is None or self.hunter is not None:
            raise RuntimeError("a hunt session's start is built again only after the Lie Detector stopped it")
        self._take(self.build(self.policy))

    def _take(self, stack) -> None:
        """`stack` (hunter, nav, tour) its own: its hunter's stop this session's (`stop_asked`, and `stopping` for a
        retreat the hunt makes for itself), its eyes' whole frames refused once that says why (Frames: eyes a resume's
        stack shares with the one before wrapped once), its looks watched for the game gone (GameWatch)."""
        self.hunter, self.nav, self.tour = stack
        self.hunter.stop_asked, self.hunter.stopping = self.stop.asked, self.stop.stopping
        eyes = getattr(self.hunter.senses, "eyes", None)
        frames = getattr(eyes, "full_frames", None)
        if frames is not None:  # (a command's eyes, the perception service's frames; the simulator's read their own)
            eyes.full_frames = Frames(frames.own if isinstance(frames, Frames) else frames, self.stop.stopping)
        self.game.watch(self.hunter.senses)

    def rebuild(self) -> tuple:
        """Its stack built afresh for a resume after an answered Lie Detector (see the top): its hunter's damage book
        closed first (behavior.damage.Book.close: its last reads saved before the new one reads the file, and nothing
        of it saved over that at the process's end), its segments' ends let go of their frames (`_frameless`: they
        hold the stack before, which would live as long as the session), the events its perception client holds that
        nothing drained dropped (Feed.drain_events: the wait's); then `again(policy, hunter)`, taken as at its start
        (`_take`), its drop store taking no strip searched before now (DropStore.strips_since, the session's clock), and
        no patrol (the next Grind makes its own). The stack it replaced, (hunter, nav, tour); nothing else of it is
        closed here (its perception client is the new stack's too). A build that raises leaves the one before the
        session's. Not before its start, nor with no stack of its own yet (a start the Lie Detector stopped: built again
        from scratch, `start_again`), nor with no `again` (RuntimeError, nothing of the stack before touched): the
        start's whole build in its place (`build`, the agent's hunt_stack with no `on`) would make a new perception
        client, set the client's size with Alt+Enter, bring a minimized game forward and send her start's reads seconds
        after the person answered the test (the review of U2)."""
        if self.started is None or self.hunter is None:
            raise RuntimeError("a hunt session's stack is built afresh only once its start has built one")
        if self.again is None:
            raise RuntimeError("no build afresh on its perception client and eyes (`again`): the hunt doesn't resume")
        before = self.hunter, self.nav, self.tour
        book = getattr(getattr(self.hunter, "attacks", None), "book", None)
        if book is not None:
            book.close()
        for record in self.segments:
            _frameless(None if record.end is None else record.end.raised)
        feed = getattr(getattr(self.hunter, "senses", None), "feed", None)
        if (drain := getattr(feed, "drain_events", None)) is not None:
            drain()  # (the wait's events, of frames before the rebuild: none reaches the new stack)
        since = self.clock.monotonic()
        self._take(self.again(self.policy, self.hunter))
        drops = getattr(self.hunter, "drops", None)
        if hasattr(drops, "strips_since"):
            drops.strips_since = since
        self.patrol = None
        return before

    def left_s(self, now: float) -> float:
        """The s of its budget left at `now` (the clock's monotonic): math.inf with no minutes."""
        return math.inf if self.deadline is None else max(0.0, self.deadline - now)

    def can_resume(self, now: float) -> bool:
        """Whether it resumes at `now`: resume on, not over, the shortest segment's time left at least."""
        return (self.policy.resume and self.over is None
                and self.left_s(now) >= self.policy.shortest_segment_s)

    def segment(self) -> "Segment":
        """Its next segment (an Activity: agent.supervisor)."""
        return Segment(self)

    def end(self, over: Over) -> bool:
        """It's over, for `over`: once (True); a later end keeps the first reason (False)."""
        if self.over is not None:
            return False
        self.over = over
        return True

    def report(self) -> SessionReport:
        return SessionReport(list(self.segments), self.resumes, self.lie_detectors, self.over, list(self.retreats))


class Segment:
    """A session's next stretch of hunting, as an Activity of the Supervisor's (agent.supervisor): its run is a Grind
    for the session's time left, given the patrol the one before had on the same stack (none after a resume's rebuild:
    HuntSession.rebuild), or a Hunt with grind off, its own telemetry first (the session's `telemetry`), recorded in
    the session's `segments`, the game gone watched for while it runs (the session's GameWatch); it returns a TimeUp
    with its report and catches nothing. `parks_at_end`: the Supervisor's end handler parks her at its time up
    (Supervisor._after)."""
    name = SEGMENT
    parks_at_end = True

    def __init__(self, session: HuntSession):
        self.session = session
        self.hunter = session.hunter
        self.rng = session.rng
        self.runner = None  # its Grind (or Hunt), once made
        self.record: SegmentRecord | None = None

    def run(self) -> TimeUp:
        from ..behavior.grind import Grind
        from ..behavior.hunt import Hunt
        s = self.session
        if s.telemetry is not None:
            s.telemetry(self.name, s.policy.map_id)
        now = s.clock.monotonic()
        left = s.left_s(now)
        self.record = SegmentRecord(now, left / 60.0)
        s.segments.append(self.record)
        if s.policy.grind:
            self.runner = Grind(s.tour, log=s.log, patrol=s.patrol)
            s.patrol = self.runner.patrol  # (made now: the session's even if this segment ends by an exception)
        else:
            self.runner = Hunt(s.tour, log=s.log)
        s.game.arm(True)
        try:
            return TimeUp(self.runner.run(minutes=left / 60.0))
        finally:
            s.game.arm(False)

    @staticmethod
    def end_of(exc: BaseException) -> SegmentEnd:
        """What escaped a segment's run, typed: the Lie Detector alarm (before client.PlayerError, its base), a stop
        asked for, any other stop, the game gone, the game taken over (FrontTaken), the player's error (a GameBehind
        among them: one that escaped her standing still, past its time), anything else by where it was raised."""
        if isinstance(exc, client.LieDetectorAlarm):
            return LieDetected(exc)
        if isinstance(exc, StopAsked):
            return Stopped(exc)
        if isinstance(exc, HuntStop):
            return HuntStopped(exc)
        if isinstance(exc, GameGone):
            return Failed(exc, "game")
        if isinstance(exc, FrontTaken):
            return TakenOver(exc)
        if isinstance(exc, client.PlayerError):
            return Failed(exc, "player")
        return Failed(exc, where_raised(exc))
