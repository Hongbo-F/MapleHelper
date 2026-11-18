"""Spotting MapleStory's Lie Detector (its anti-bot check) on screen, so gamelab stops at once.

It comes in more than one form, and each is recognized:
- a countdown window titled "LIE DETECTOR" in yellow letters; its title bar is see-through, so the
  yellow letter shapes are matched rather than raw pixels;
- the mouse mini-game's notice, 10 s before it: a box at the bottom right with the Maple
  Administrator's portrait, "The Lie Detector Mini-game", "The mini-game will start soon. Go to a
  safe place before the game begins.";
- "The Lie Detector Mini-game" ("Use the mouse to follow the fading figure"): the board itself, a
  window with the same portrait and a blue header, matched at half size. On 2026-10-18 this one
  wasn't recognized yet, went unanswered, and she was sent to the Truth Booth;
- the image quiz's warning, 30 s before it: a see-through blue box, "Question in N seconds",
  "Answer within 10 seconds";
- the image quiz: "Click all matching images", three pictures and a Confirm button, 10 s to answer;
- the Truth Booth itself (where a failed test sends her), by its "Time Left" clock and the Maple Administrator's
  name tag under it, both at once: the clock alone is every timed map's (2026-10-31 23:58, the Kerning party quest's
  first stage scored 1.02 on it and raised the alarm as the Truth Booth).
The notice, the quiz's warning and the countdown's box (the countdown's yellow title in a box at the right, 15 s before
its window) are matched so that the hunt stops, and she retreats, before the test begins: the warnings (WARNINGS),
measured 10, 30 and 15 s before their tests on the alarm clips of 2026-10-26 to 11-05 (control.alarm.WARNING_LEAD_S).
The spotter names the countdown "countdown" at either of its places; the player's watchdog tells the box from the window
by where its title shows (`countdown_at`, `seen_as`, `test_on`), and the board from the notice, whose portrait and title
the board's template matches at 1 or more on a 1920x1080 frame, by where it shows (`board_at`): her retreat's window
goes by the form seen first, and closes when a test shows. Never try to answer it automatically: a person has to.

Each form has always shown at one place (PLACES), and the player's watchdog looks 4 times a second: most of its looks
match each form only around its places (`near`, 11 ms of CPU at 1366x768), every WHOLE_EVERY-th the whole frame
(`scores`, 151 ms), for a window anywhere else; and every look the whole frame on a frame whose places aren't known (of
another size, or the game's picture drawn off its client: control.player.Watchdog).

The key player, which runs as administrator, loads this module: it imports only gamelab.paths.
"""

import threading

import cv2
import numpy as np
from PIL import Image

from ..paths import ASSETS


TITLE = ASSETS / "lie_detector_title.png"
THRESHOLD = 0.6  # yellow-letter match; the real window scores ~1.0, game scenes stay well below
# The templates were cut from the game stretched to a 1920x1080 window. Since 2026-10-23 the game runs at its own
# 1366x768 (pixel for pixel), where at that size none of them matched (the six saved Lie Detector screens shrunk to
# 1366x768 scored 0.32-0.64 of the threshold, every form): a whole frame of that size is stretched to this size first,
# as the game itself stretched its 1366x768 view before. With the templates' own frames shrunk to 1366x768 and
# stretched back, each scores as it did (tests/test_alarm.py).
TEMPLATE_FRAME = (1920, 1080)
NATIVE_FRAME = (1366, 768)  # (only a whole frame of that size: crops are matched as they are)
# Half-size grey templates and their thresholds. The real screens score 1.0; across ~190 saved game
# screenshots and recordings nothing else scored above 0.53 (mini-game) or 0.69 (timer).
# The notice's and the quiz's were cut on 2026-10-25 from the rolling recorder's frames of that night (their fixtures
# in tests/fixtures/lie_detector), as `scores` sees a 1366x768 frame: stretched, halved, grey. The notice's is its
# portrait, title and first lines (00:55:01); the quiz's two are the line that stays the same, "Answer within 10
# seconds", and the quiz's title, each the median of its frames (the box is see-through: the scene behind averages
# out). On the 12,552 saved frames of 2026-10-19 to 25 (D:/MapleHelper-scratch/report-1025): the notice scored 0.998
# or more on every notice, the 1920x1080 ones of 2026-10-19 and 21 too, 0.80 on the board (the same portrait and
# title) and at most 0.34 on anything else; the warning 0.82 or more on its 296 frames and at most 0.50 elsewhere; the
# quiz 0.89 or more on its 78 frames, SUCCESS over it included, and at most 0.52 elsewhere.
HALF_SIZE = {
    "mini-game notice": (ASSETS / "lie_detector_notice.png", 0.9),
    "mini-game": (ASSETS / "lie_detector_minigame.png", 0.8),
    "quiz warning": (ASSETS / "lie_detector_quiz_warning.png", 0.7),
    "quiz": (ASSETS / "lie_detector_quiz.png", 0.7),
    "truth booth": (ASSETS / "truth_booth_timer.png", 0.85),
}
# Where each form has shown, its template's top-left in TEMPLATE_FRAME px (the countdown's two: its window, then the
# second window with the yellow title): the same pixel on every recording and fixture of 2026-10-18 to 26 that showed
# it (3,758 saved frames, 1,502 with a form: D:/MapleHelper-scratch/cpu/ldwatch/scan.jsonl, locs.py), the 1920x1080
# ones and the 1366x768 ones stretched alike. `near` matches each form within NEAR_MARGIN px of these, on the very
# pictures `scores` matches (the frame stretched, halved, grey): on those frames every form scored within 1e-4 of
# `scores`, none missed, and nothing else scored higher than with `scores` (its boxes are inside the frame).
PLACES = {
    "countdown": ((910, 323), (1648, 589)),
    "mini-game notice": ((1458, 680),),
    "mini-game": ((432, 124),),
    "quiz warning": ((598, 566),),
    "quiz": ((604, 470),),
    "truth booth": ((776, 40),),
}
NEAR_MARGIN = 48  # TEMPLATE_FRAME px around each place (24 at half size)
# The Truth Booth is the clock (HALF_SIZE's "truth booth") and the Maple Administrator's yellow name tag in the room
# below it, both: its score is the lesser of the two. The clock is the game's own for any map with a time limit (the
# Kerning party quest's stages, 2026-10-31 23:58 and 2026-11-01 00:01, scored 1.02 and 1.01 on it: the alarm raised
# as the Truth Booth, its push to the phone too), the Administrator may stand elsewhere; together they're the booth.
# The tag's template, as `scores` sees a 1366x768 frame (stretched, halved, grey), is the median of the 11-03 00:02
# booth's frames (the alarm clip of 00:03:38, a frame in 20 of 560-1546). The booth's room is smaller than the view, so
# the tag shows at one place, BOOTH_TAG_AT: the same pixel on 2026-10-18 (1920x1080), 10-29 and 11-03 (1366x768).
# `near` matches it within NEAR_MARGIN of it, `scores` over the whole frame. On 14,351 saved frames (a frame in 3 of
# the alarm clips, in 5 of the recordings' before/, in 3 of the rolling saves, in 10 of the golden clips, the lab's
# screenshots, the fixtures: D:/MapleHelper-scratch/booth-admin/scan.py): the tag scored 1.0 on all 342 booth frames
# (the 11-03 booth's fade-in too; 0.96 on 10-18's shrunk to 1366x768), and at most 0.52 at its place and 0.59 anywhere
# on the others, the two party quest stages 0.21-0.26 at its place.
BOOTH_TAG = (ASSETS / "truth_booth_admin.png", 0.8)
BOOTH_TAG_AT = (1086, 786)  # its top-left in TEMPLATE_FRAME px
# The clock's time left, read off its digits (`clock_left`): how long the Truth Booth has left, so a sighting of a stay
# already seen isn't taken for a new one (control.player.Watchdog; the user, 2026-11-03: "When you enter the truth
# booth you can see how much count down it has, and block the re-sighting"). Its four digits are drawn in slots of
# their own (minutes' tens and ones, seconds' tens and ones), CLOCK_SLOTS their left edges and CLOCK_TOP their top in
# NATIVE_FRAME px, each CLOCK_DIGIT (w, h); a frame of another size is brought to NATIVE_FRAME first. A digit is its
# cream dots (blue over 100, red over 150: the box behind is dark brown) matched against the ten digits' masks
# (assets/clock_digits.png, 0 to 9 side by side), cut from the 11-03 00:02 booth's clip (its seconds' ones, frames
# 534-1546), within CLOCK_PAD px; a slot with fewer than CLOCK_INK dots is blank (the minutes' tens under 10). On that
# clip's 1,027 booth frames: every frame from the room's 1 s fade-in on read, each the same end within the clock's
# second (334.3 s into the clip, 0.5 s either way), the digits matching at 0.93 or more, the fade-in's 11 read as
# nothing; 4:44 on 2026-10-18's (1920x1080, 0.94), 7:04 on 10-29 09:29:52's (her second stay that day, 10 minutes),
# 29:59 and 27:30 on the Kerning party quest's two (1920x1080, 0.91 or more): D:/MapleHelper-scratch/booth-admin.
CLOCK_DIGITS = ASSETS / "clock_digits.png"
CLOCK_SLOTS = (648, 678, 728, 758)
CLOCK_TOP = 42
CLOCK_DIGIT = (25, 34)
CLOCK_PAD = 3
CLOCK_INK = 20
CLOCK_MATCH = 0.8
# The forms whose window lies over the play area, where she is, each at the one of its PLACES where it does: the
# countdown's window (its yellow title at the first; at the second its box at the right, which comes before it as the
# mini-game's notice does), the mini-game's board and the quiz. Not the boxes that come before them (the mini-game's
# notice, the quiz's warning, the countdown's box: she retreats then, the hunt stopped), nor the Truth Booth's timer
# (another map). For her place by the scene counted "covered" under them (localization.locate.Cover, `over_play`). On
# every 2nd frame of the 15 Lie Detector clips of 2026-10-26 to 30 (lab/alarm_clips, 1366x768): the board on every
# frame `near` saw it on (11 clips), the countdown's window from its window on (4: not its box before it), none of the
# notices; on every 3rd frame of the live clip of 17:54:33, nothing (D:/MapleHelper-scratch/carried/ad/fix/scan_ld.py).
# The box and the window apart (`countdown_at`): on all 13 countdown clips of 2026-10-26 to 11-05 the box came first,
# 14.96-15.07 s before the window's first frame, and its last frame came about 0.06 s before it.
OVER_PLAY = {"countdown": PLACES["countdown"][0], "mini-game": PLACES["mini-game"][0], "quiz": PLACES["quiz"][0]}
# The countdown's box, the form seen first as the player's watchdog names it (`seen_as`), and the warnings: the forms
# that come before their test, the mini-game's notice 10 s before its board, the quiz's warning 30 s before the quiz,
# the countdown's box 15 s before its window (control.alarm.WARNING_LEAD_S, keyed alike). Any other form seen is a test
# (`test_on`): the board, the quiz, the countdown's window, the Truth Booth.
COUNTDOWN_BOX = "countdown box"
WARNINGS = ("mini-game notice", "quiz warning", COUNTDOWN_BOX)
# The watchdog's every this many looks is of the whole frame (`scores`): a form somewhere else is seen within that many
# looks (2 s at 4 a second; the notice comes 10 s before the mini-game, the quiz's warning 30 s before the quiz). At 4
# looks a second on the saved hunt frames, 35 ms of CPU a look against 151 for the whole frame's every time: 0.14 cores
# against 0.61 (D:/MapleHelper-scratch/cpu/ldwatch/roi_eval.py).
WHOLE_EVERY = 8


def to_template(frame: np.ndarray) -> np.ndarray:
    """A whole frame of the game's client (RGB) at the size `scores` matches it at: the game's own (NATIVE_FRAME, which
    `scores` stretches itself) and the templates' (TEMPLATE_FRAME) as they are, any other brought to TEMPLATE_FRAME
    (shrunk by area, stretched with Lanczos): a client full screen at 3840x2160, or resized. As they were, the saved
    screens stretched to such a client scored 0.53-0.78 of their thresholds (D:/MapleHelper-scratch/winfix/
    review-safety/watchdog_sizes.out); brought so, every form but the countdown is seen at every size tried, the
    countdown at 3840x2160, 1600x900 and 1396x1952 (control.window_size.lie_detector_sighting). The player's watchdog
    and the perception service's picture of a client of another size (perception.frames.glimpse) bring it so."""
    size = (frame.shape[1], frame.shape[0])
    if size in (NATIVE_FRAME, TEMPLATE_FRAME):
        return frame
    shrink = size[0] >= TEMPLATE_FRAME[0] and size[1] >= TEMPLATE_FRAME[1]
    return cv2.resize(np.ascontiguousarray(frame), TEMPLATE_FRAME,
                      interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LANCZOS4)


def yellow(rgb: np.ndarray) -> np.ndarray:
    """1.0 where a pixel is the Lie Detector title's yellow, else 0.0: red over 180, green over 140, blue
    under 110, and red over blue by more than 110. Tested in OpenCV (red minus blue saturates at 0, which
    fails as a negative difference would): the same pixels as numpy's int16 tests, 6.9 ms against 11.8."""
    r, _, b = cv2.split(rgb)
    colour = cv2.inRange(rgb, (181, 141, 0), (255, 255, 109))
    out = np.zeros(rgb.shape[:2], np.float32)
    out[cv2.bitwise_and(colour, cv2.inRange(cv2.subtract(r, b), 111, 255)) > 0] = 1.0
    return out


def _box(place: tuple[int, int], size: tuple[int, int], frame: tuple[int, int], margin: int) -> tuple[slice, slice]:
    """The rows and columns of a frame of size `frame` (w, h) within `margin` px of a picture of size `size` (w, h)
    whose top-left is at `place`."""
    (x, y), (w, h) = place, size
    return (slice(max(0, y - margin), min(frame[1], y + h + margin)),
            slice(max(0, x - margin), min(frame[0], x + w + margin)))


class LieDetectorSpotter:
    """Works on full-size (unscaled) RGB frames of the game's client area."""

    def __init__(self):
        self.template = yellow(np.asarray(Image.open(TITLE).convert("RGB")))
        self.template_yellow = cv2.countNonZero(self.template)
        self.half = {name: (cv2.cvtColor(np.asarray(Image.open(png).convert("RGB")), cv2.COLOR_RGB2GRAY), t)
                     for name, (png, t) in HALF_SIZE.items()}
        png, t = BOOTH_TAG
        self.booth_tag = (cv2.cvtColor(np.asarray(Image.open(png).convert("RGB")), cv2.COLOR_RGB2GRAY), t)
        strip = (np.asarray(Image.open(CLOCK_DIGITS).convert("L")) > 127).astype(np.float32)
        w = CLOCK_DIGIT[0]
        self.clock_digits = [np.ascontiguousarray(strip[:, d * w:(d + 1) * w]) for d in range(10)]
        self._pictures = threading.local()  # each thread's pictures a look is made in (`_kept`)

    def scores(self, frame: np.ndarray) -> dict[str, float]:
        """How well each form of the Lie Detector matches, as a fraction of its threshold (>= 1: seen). A frame that
        the game's own size (NATIVE_FRAME) is stretched to TEMPLATE_FRAME first."""
        frame = self._stretched(frame)
        out = {"countdown": self._yellow_title(frame) / THRESHOLD}
        gray = self._halved(frame)
        for name, (template, threshold) in self.half.items():
            if gray.shape[0] >= template.shape[0] and gray.shape[1] >= template.shape[1]:
                score = float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max())
                out[name] = score / threshold
        if "truth booth" in out:
            out["truth booth"] = min(out["truth booth"], self._booth_tag(gray))
        return out

    def near(self, frame: np.ndarray) -> dict[str, float]:
        """`scores`, each form matched only within NEAR_MARGIN of its PLACES (one elsewhere scores low here: the whole
        frame's look, `scores`, sees it). A frame of another size than NATIVE_FRAME and TEMPLATE_FRAME, where the
        places aren't known, is matched whole (`scores`)."""
        if (frame.shape[1], frame.shape[0]) not in (NATIVE_FRAME, TEMPLATE_FRAME):
            return self.scores(frame)
        frame = self._stretched(frame)
        th, tw = self.template.shape
        best = 0.0
        for place in PLACES["countdown"]:
            rows, cols = _box(place, (tw, th), TEMPLATE_FRAME, NEAR_MARGIN)
            best = max(best, self._yellow_title(frame[rows, cols]))
        out = {"countdown": best / THRESHOLD}
        gray = self._halved(frame)
        half = (TEMPLATE_FRAME[0] // 2, TEMPLATE_FRAME[1] // 2)
        for name, (template, threshold) in self.half.items():
            best = 0.0
            for x, y in PLACES[name]:
                rows, cols = _box((x // 2, y // 2), template.shape[::-1], half, NEAR_MARGIN // 2)
                best = max(best, float(cv2.matchTemplate(gray[rows, cols], template, cv2.TM_CCOEFF_NORMED).max()))
            out[name] = best / threshold
        x, y = BOOTH_TAG_AT
        rows, cols = _box((x // 2, y // 2), self.booth_tag[0].shape[::-1], half, NEAR_MARGIN // 2)
        out["truth booth"] = min(out["truth booth"], self._booth_tag(gray[rows, cols]))
        return out

    def clock_left(self, frame: np.ndarray) -> int | None:
        """The seconds left on the game's clock (the Truth Booth's "Time Left", as any timed map's), read off its digits
        (CLOCK_SLOTS); None where it can't be read: no clock, a digit not legible, seconds' tens over 5."""
        if (frame.shape[1], frame.shape[0]) != NATIVE_FRAME:
            frame = cv2.resize(np.ascontiguousarray(to_template(frame)), NATIVE_FRAME, interpolation=cv2.INTER_AREA)
        (w, h), pad = CLOCK_DIGIT, CLOCK_PAD
        read = []
        for x in CLOCK_SLOTS:
            px = frame[CLOCK_TOP - pad:CLOCK_TOP + h + pad, x - pad:x + w + pad]
            ink = cv2.bitwise_and(cv2.inRange(px[..., 2], 101, 255), cv2.inRange(px[..., 0], 151, 255))
            if cv2.countNonZero(ink) < CLOCK_INK:
                read.append(None)
                continue
            ink = (ink > 0).astype(np.float32)
            scores = [float(cv2.matchTemplate(ink, digit, cv2.TM_CCOEFF_NORMED).max()) for digit in self.clock_digits]
            best = int(np.argmax(scores))
            if scores[best] < CLOCK_MATCH:
                return None
            read.append(best)
        tens, ones, s10, s1 = read
        if ones is None or s10 is None or s1 is None or s10 > 5:
            return None
        return ((tens or 0) * 10 + ones) * 60 + s10 * 10 + s1

    def _booth_tag(self, gray: np.ndarray) -> float:
        """How well the Maple Administrator's name tag (BOOTH_TAG) matches anywhere on a half-size grey picture, as a
        fraction of its threshold (0 on one smaller than it)."""
        template, threshold = self.booth_tag
        if gray.shape[0] < template.shape[0] or gray.shape[1] < template.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max()) / threshold

    def over_play(self, frame: np.ndarray) -> str | None:
        """The first form whose window over the play area (OVER_PLAY) is seen at its place on this frame of the game's
        own size (NATIVE_FRAME) or the templates', as `near` matches it there; else None, and None at any other size
        (its places not known there)."""
        if (frame.shape[1], frame.shape[0]) not in (NATIVE_FRAME, TEMPLATE_FRAME):
            return None
        frame = self._stretched(frame)
        th, tw = self.template.shape
        rows, cols = _box(OVER_PLAY["countdown"], (tw, th), TEMPLATE_FRAME, NEAR_MARGIN)
        if self._yellow_title(frame[rows, cols]) >= THRESHOLD:
            return "countdown"
        gray = self._halved(frame)
        half = (TEMPLATE_FRAME[0] // 2, TEMPLATE_FRAME[1] // 2)
        for name in ("mini-game", "quiz"):
            template, threshold = self.half[name]
            x, y = OVER_PLAY[name]
            rows, cols = _box((x // 2, y // 2), template.shape[::-1], half, NEAR_MARGIN // 2)
            if float(cv2.matchTemplate(gray[rows, cols], template, cv2.TM_CCOEFF_NORMED).max()) >= threshold:
                return name
        return None

    def countdown_at(self, frame: np.ndarray) -> str | None:
        """Where the countdown's yellow title shows on this frame of the game's own size (NATIVE_FRAME) or the
        templates', matched within NEAR_MARGIN of each of its PLACES apart (as `near` does, keeping only the better):
        "window" at its window's place (the first: the Violetta test, over the play area), "box" at its box's alone
        (the second, at the right: the warning that comes 15 s before it); None at neither, and at any other size (its
        places not known there). About 3-4 ms: the frame stretched once, two crops' yellow."""
        if (frame.shape[1], frame.shape[0]) not in (NATIVE_FRAME, TEMPLATE_FRAME):
            return None
        frame = self._stretched(frame)
        th, tw = self.template.shape
        for name, place in zip(("window", "box"), PLACES["countdown"]):
            rows, cols = _box(place, (tw, th), TEMPLATE_FRAME, NEAR_MARGIN)
            if self._yellow_title(frame[rows, cols]) >= THRESHOLD:
                return name
        return None

    def seen_as(self, frame: np.ndarray, scores: dict[str, float]) -> str | None:
        """The form a look's `scores` (`scores` or `near` of `frame`) see best, at 1 or more, by its name, the countdown
        at its box's place alone (`countdown_at`) as COUNTDOWN_BOX: the form a cycle was first seen as, which her
        retreat's window goes by (control.alarm.retreat_window_s). None if none is seen. The countdown anywhere else,
        or on a frame of another size, is its window: a test, no window (fail safe)."""
        if not scores or max(scores.values()) < 1:
            return None
        best = max(scores, key=scores.get)
        return COUNTDOWN_BOX if best == "countdown" and self.countdown_at(frame) == "box" else best

    def board_at(self, frame: np.ndarray) -> bool | None:
        """Whether the mini-game's board is seen at its place (PLACES["mini-game"]) on this frame of the game's own size
        (NATIVE_FRAME) or the templates', matched within NEAR_MARGIN of it as `near` matches it there; None on a frame
        of any other size (its place not known there)."""
        if (frame.shape[1], frame.shape[0]) not in (NATIVE_FRAME, TEMPLATE_FRAME):
            return None
        gray = self._halved(self._stretched(frame))
        template, threshold = self.half["mini-game"]
        half = (TEMPLATE_FRAME[0] // 2, TEMPLATE_FRAME[1] // 2)
        for x, y in PLACES["mini-game"]:
            rows, cols = _box((x // 2, y // 2), template.shape[::-1], half, NEAR_MARGIN // 2)
            if float(cv2.matchTemplate(gray[rows, cols], template, cv2.TM_CCOEFF_NORMED).max()) >= threshold:
                return True
        return False

    def test_on(self, frame: np.ndarray, scores: dict[str, float]) -> str | None:
        """The first form a look's `scores` (`scores` or `near` of `frame`) see at 1 or more that's a test, not a
        warning (WARNINGS): the board, the quiz, the Truth Booth, or the countdown unless its title is at its box's
        place alone (`countdown_at`; anywhere else, or on a frame of another size, it counts: fail safe). The board
        counts unless the notice outscores it off the board's place (`board_at`): its template is the portrait and
        title the notice shows too, and the 1920x1080 notices score 1.00-1.01 on it over the whole frame (the notice's
        own 1.11; 0.93 at 1366x768), 0.00-0.23 at the board's place; a board drawn off its place outscores the notice
        (1.16 against 0.89; 1.25 at its place), and on a frame of another size it counts (fail safe). None if no test
        is on screen. The player's watchdog closes her retreat's window at the first look it names one."""
        box = None
        for name, score in scores.items():
            if score < 1 or name in WARNINGS:
                continue
            if name == "countdown":
                if box is None:
                    box = self.countdown_at(frame) == "box"
                if box:
                    continue
            if name == "mini-game" and self._the_notice_s(frame, scores, score):
                continue  # (the notice: its portrait and title)
            return name
        return None

    def forms_on(self, frame: np.ndarray, scores: dict[str, float]) -> list[str]:
        """The forms a look's `scores` (`scores` or `near` of `frame`) see at 1 or more, by their names, but the board
        where it's the notice's portrait and title (the notice outscoring it off the board's place, as `test_on` has
        it): the forms the player's watchdog puts into the alarm file (`forms`), so whoever reads it sees the board only
        once it shows (the second review of C18: the 1920x1080 notices had it there from their first look)."""
        return [name for name, score in scores.items()
                if score >= 1 and not (name == "mini-game" and self._the_notice_s(frame, scores, score))]

    def _the_notice_s(self, frame: np.ndarray, scores: dict[str, float], score: float) -> bool:
        """Whether the board's `score` on `frame` is the notice's portrait and title: the notice outscoring it, and the
        board not at its place (`board_at` False; on a frame of another size, where its place isn't known, it's the
        board)."""
        return scores.get("mini-game notice", 0.0) > score and self.board_at(frame) is False

    def _stretched(self, frame: np.ndarray) -> np.ndarray:
        """A frame of the game's own size (NATIVE_FRAME) stretched to TEMPLATE_FRAME (into `_kept`'s picture); any
        other as it is."""
        if frame.shape[:2] == NATIVE_FRAME[::-1]:
            out = self._kept("stretched", (TEMPLATE_FRAME[1], TEMPLATE_FRAME[0]) + frame.shape[2:], frame.dtype)
            return cv2.resize(np.ascontiguousarray(frame), TEMPLATE_FRAME, dst=out, interpolation=cv2.INTER_LINEAR)
        return frame

    def _halved(self, frame: np.ndarray) -> np.ndarray:
        """The frame at half size, grey: what the half-size templates are matched on (into `_kept`'s pictures)."""
        h, w = frame.shape[:2]
        half = cv2.resize(np.ascontiguousarray(frame), (w // 2, h // 2), interpolation=cv2.INTER_AREA,
                          dst=self._kept("half", (h // 2, w // 2) + frame.shape[2:], frame.dtype))
        return cv2.cvtColor(half, cv2.COLOR_RGB2GRAY, dst=self._kept("grey", (h // 2, w // 2), frame.dtype))

    def _kept(self, name: str, shape: tuple[int, ...], dtype) -> np.ndarray:
        """This thread's picture `name` of that shape, kept from look to look (made anew only when a frame's size
        changes): the stretched frame, its half and its grey were 8 MB of fresh memory a look at 1366x768, 2,000 page
        faults that Windows' kernel zeroes (its System process: about a core for 100,000 a second, D:/MapleHelper-
        scratch/cpu/review-numbers/zerotest.py). What's in it is a look's own: nothing of it is handed out."""
        kept = self._pictures.__dict__
        out = kept.get(name)
        if out is None or out.shape != shape or out.dtype != dtype:
            out = kept[name] = np.empty(shape, dtype)
        return out

    def score(self, frame: np.ndarray) -> float:
        """The best match over all forms, scaled so that THRESHOLD means seen."""
        return max(self.scores(frame).values()) * THRESHOLD

    def _yellow_title(self, frame: np.ndarray) -> float:
        """How well the yellow letters of the countdown window's title match (0 when there's too little yellow)."""
        mask = yellow(np.ascontiguousarray(frame))
        if cv2.countNonZero(mask) < 0.5 * self.template_yellow:  # not even enough yellow for the title (counted:
            return 0.0                                            # 0.26 ms at 1920x1080, the sum 1.3)
        return float(cv2.matchTemplate(mask, self.template, cv2.TM_CCOEFF_NORMED).max())

    def seen(self, frame: np.ndarray) -> bool:
        """Whether any form of the Lie Detector is on screen."""
        return self.score(frame) >= THRESHOLD
