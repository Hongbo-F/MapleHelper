"""The rolling recording: the game's client area FPS times a second (the service's 15: recording.FPS), the last 5
minutes kept in memory losslessly (its pixels zstd-compressed: `pack`; JPEG until 2026-10-25), so what led up to a moment can be saved after it. The user asked for it on 2026-10-24 (21:50): something had popped up in the
game wanting an answer within 10 s, and nothing recorded it (the player's Lie Detector check knew only the countdown,
the mouse mini-game and the Truth Booth, and records only once it has seen one). It was the image quiz: since
2026-10-25 the player knows it and its warning, and the mini-game's notice, so their alarms are saved as any.

`python -m gamelab recorder` ran it (README: The rolling recording), at below-normal priority, kept running by the
babysitter, hunts or not. Since 2026-10-26 the perception service keeps it instead, from its own frames (the user:
"The recording should probably just take frames from within the same perception process to have a rolling window copy
of things in memory, match fps or fps/2"): control.recording feeds a Recorder here from outside (`add`), every
one of its frames (recording.FPS: 15 a second), each kept as its difference from the one before (`pack_diff`; a whole frame every
second: a chain, decoded whole, `decode`), and takes a moment itself (`tick`) while the service has no frame of the
game to give. The service's is the only recording on the PC (one service at a time: localization.service.MUTEX; the
old command, its mutex and its hand-off to the service went in S0). What it keeps is saved:
  - on a Lie Detector alarm (control.alarm's ALARM.json, written by the player's watchdog, whatever form it was seen
    as: its `form`): the 5 minutes before it, and on until the player's own recording of it has begun, go into that
    recording's folder as `before/`
    (control.lie_recorder), so the whole cycle is kept with what led up to it; as one is written, the Lie Detector's
    recordings are pruned to their 10 GB counting those parts (`_prune_lie`), whatever the player's age; and, on its
    own whatever becomes of those, the alarm's clip, from 2 s before the Lie Detector's first frame to 5 s after its
    test's last sight (the cycle's only video since 2026-11-01; 3 minutes after the alarm at most), to
    paths.ALARM_CLIPS/<YYYYmmdd-HHMMSS>-lie-detector[-<form>] (CLIP_BEFORE_S, CLIP_TAIL_S, CLIP_MAX_S), lossless (PNG);
    both written as soon as the cycle is over (Recorder.cycle_end);
  - on the Truth Booth with no test seen before it (the alarm's `cause`, lie_recorder.UNKNOWN_CAUSE: something sent
    her there that the player didn't see): the 5 minutes before it at once, lossless (PNG), to
    paths.BOOTH_UNKNOWN/<YYYYmmdd-HHMMSS>-truth-booth-unknown-cause (UNKNOWN_KEEP_BYTES kept), for analysis (the user,
    2026-11-03); the cycle's `before/` is that part, not written again; its clip as any;
  - on the recording's own sight of the Lie Detector while no key player is up to raise the alarm (a hard stop, a
    crash's backoff, held for the alarm: Recorder.look, the player's spotter 4 times a second, on through a cycle it
    follows; never ALARM.json, no page, nothing sent): its clip as an alarm's, to 5 s after its test's last sight by
    those looks, and its part before in paths.RECENT (no player's recording to put it in); a first sight of the Truth
    Booth alone, none in a stay already seen, else as of unknown cause (its part before in paths.BOOTH_UNKNOWN at once);
    a clip being gathered as they first see its cycle (the player stopped or died in it) goes on until its test is over
    by them too; a cycle they follow is over at the latest once its clip is cut at CLIP_MAX_S with it not seen for
    lie_recorder.END_S, at a sight END_S or more after its last with no clip of it being gathered (its clip cut or
    written while it was still seen, then the game minimized or the desktop locked: that sight a new cycle's), or
    lie_recorder.CAP_S after its first sight (a sight after it is a new cycle's);
  - on an alarm up as the recording starts, raised less than CLIP_MAX_S before (its `at`: the service restarted in its
    cycle): its clip from then on, with no part before it; one older isn't saved;
  - on demand (`python -m gamelab save-recent`, `ask` here): the last N s, to paths.RECENT/<YYYYmmdd-HHMMSS>[-name],
    asked through a file inbox (paths.RECORDER: inbox/<id>.json, taken as <id>.taken, answered in outbox/<id>.json).

A saved part (`write_part`), one folder:
  00000.jpg ...  the frames, as grabbed, encoded as they're written: JPEG (JPEG_PARAMS), or PNG (PNG_PARAMS: the
                 alarm's clip);
  index.jsonl    in time order, a line a frame: `i`, `file`, `t` (s from the part's first moment) and `at` (the clock
                 time), and for one of the perception service's its frame number and run (`seq`, `run`: its state's
                 `seq` and `epoch`, so a frame can be joined to what perception made of it); and a line a gap, the
                 moments in a row with no frame for the same reason: `gap` (why: "no window", "minimized", "no client
                 area", "off the screen", "not in front", "covered", "moved", "capture failed", "not encoded", "no
                 whole frame"), `t` and `until` (its first and last moment), `ticks`;
  summary.json   what it is (`kind`: "save-recent" or "before the Lie Detector", with the alarm and the moment it was
                 seen, `alarm_t`), `from` and `to`, `seconds`, `ticks`, `frames`, their `bytes`, the `gaps` (s by why),
                 `fps`, the `format` ("jpeg" or "png"), `jpeg_quality` (a JPEG part's), the `window`'s size (the
                 last frame's) and the frames' `sources` (how many were the perception service's, how many grabbed).

A frame is kept when the screen shows the game: its window there and not minimized, wholly on the monitors, the
window where it was. Another program's window over part of it (window.overs: every window above it in the z-order,
asked before the grab and again after it) leaves the frame as it was grabbed, and what it covered is noted with it
(Item.over: the boxes of the client it covered; Item.covered: its share); a game wholly under such windows is a gap
("covered"). Until 2026-11-01 any window over any of it, or the game not in front, made the moment a gap. It reads the screen only: no keys, no clicks, and it never brings the game
forward.

Its own moments (`tick`) are captured with mss, not DXGI desktop duplication: duplications of a monitor are limited (on
2026-10-24, with `watch` and `pet` running, two more opened and a third failed: DuplicateOutput 0x887A0022,
DXGI_ERROR_NOT_CURRENTLY_AVAILABLE). One held all the time would leave a hunt's looks and its feed one fewer, and one
that failed to open falls back to mss for capture.RETRY_S (17 ms looks). mss takes none; its grab costs 2-3 ms more
CPU (README: The rolling recording).

Imports: numpy, OpenCV, the shared modules (winsec: whether the key player's mutex is held, `key_player_up`), and
control.alarm and control.lie_recorder (the JPEG settings, the Lie Detector's folders, and pruning a folder of
recordings: `recent/`, and the Lie Detector's when a part goes into one, `_prune_lie`); zstd from the standard library
(Python 3.14's compression.zstd; zlib before it); perception.lie_detector and perception.framecheck only when a clip's
first frame is looked for or the recording looks for the Lie Detector itself (`_first_shown`, `_scores`).
"""

import ctypes
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .. import capture, paths, window, winsec
from . import alarm, lie_recorder

try:
    from compression import zstd  # (Python 3.14)

    def _compress(raw: bytes) -> bytes:
        return zstd.compress(raw, ZSTD_LEVEL)
    _decompress = zstd.decompress
except ImportError:  # (an older Python: zlib, lossless too, slower)
    import zlib

    def _compress(raw: bytes) -> bytes:
        return zlib.compress(raw, 1)
    _decompress = zlib.decompress

FPS = 10.0         # moments a second: a frame or a gap each
SECONDS = 300.0    # the last 5 minutes are kept (3,000 moments at FPS)
# Frames are kept losslessly since 2026-10-25 (the user asked): their BGR pixels zstd-compressed at level 1 (`pack`).
# On six 1366x768 frames saved losslessly (three scenes, a calibration shot, two Lie Detector boards; D:/MapleHelper-
# scratch's lossless.py): 757 KB a frame (381-1163) and 8.4 ms to pack, 2.2 GB for 5 minutes, 3.4 at the busiest.
# PNG at its fastest (level 1) was as big and took 55 ms, too slow for 10 a second; WebP lossless 502 KB in 667 ms;
# zstd level 3, 666 KB in 12.8 ms. They were JPEG (quality 75, full-resolution colour) until then: 253 KB in 4.6 ms on
# the same frames, 33 dB PSNR. A part is encoded as it's written: JPEG (`before/` and `save-recent`'s, as before) or
# PNG (the alarm's clip: lossless on disk too).
ZSTD_LEVEL = 1
# A part's JPEG (`before/`, `save-recent`): quality 75, full-resolution colour (4:4:4), as the player's Lie Detector
# recordings were saved until 2026-11-01. Measured on the three real 1366x768 frames in tests/fixtures/native and the
# six Lie Detector screens in tests/fixtures/lie_detector shrunk to 1366x768 (D:/MapleHelper-scratch/ld/
# jpeg_measure2.py): 297 KB a game frame (197 KB a Lie Detector screen), 4.9 ms to encode. With the usual
# half-resolution colour (4:2:0) the countdown's thin yellow title lost its colour: the spotter scored it 0.36-0.41 of
# its threshold on the decoded frame at every quality from 60 to 90; at 4:4:4 it keeps 1.11 (1.22 on the PNG). Quality
# 85 is 434 KB a frame for 2.4 dB more; 65 was as legible at 238 KB, but its ringing showed round the letters.
JPEG_QUALITY = 75
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY,
               cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
# (813 KB and 55 ms a frame on the six, on ENCODERS threads as it's written.) Without PNG's row filters: on 80 frames
# of the two alarm clips of 2026-10-26, 31.0 ms of CPU a frame against 54.6, 581 KB against 538, the same pixels read
# back: a clip's 700 frames 17 s of CPU less, in the burst after an alarm (D:/MapleHelper-scratch/cpu/apply/
# pngbench.py).
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_NONE]
ENCODERS = 4       # threads encoding a part's frames as it's written (OpenCV and zstd let go of the GIL)
# The saver's and its writers' thread priority by default (Windows' SetThreadPriority; the perception service's
# recording sets its own lower: control.recording.WRITER_PRIORITY).
WRITER_PRIORITY = -1  # THREAD_PRIORITY_BELOW_NORMAL
# The frames kept take at most this much memory: past it the oldest go, younger than SECONDS or not (counted as
# `trimmed` in the status). 5 minutes at 1366x768 always fit (3.4 GB at the busiest); at 1920x1080, twice the pixels,
# about 4 (1 GB, 5 minutes of JPEG, until 2026-10-25). The PC has 32 GB.
MAX_BYTES = 4 * 1024 ** 3
MAX_ITEMS = int(2 * SECONDS * FPS)  # moments kept at most whatever the clock does (it can be set back)
RECENT_KEEP_BYTES = 20 * 1024 ** 3  # save-recent's saves: the oldest go, when one is made, past this (5 GB until the user asked for 20, 2026-10-29)
ALARM_POLL_S = 0.5    # how often it looks for a new Lie Detector alarm
STATUS_S = 5.0        # how often it writes its status file (what `save-recent` and `save-recent --status` read)
STATUS_STALE_S = 30.0  # a status file older than this: no recorder is running
STATUS_TRIES, STATUS_RETRY_S = 5, 0.02  # a status file held open by a reader: tried again this often, this far apart
LOG_EVERY_S = 600.0   # a line in its log this often: what it keeps, its rate and its cost
# On an alarm, how long it waits for the player's recording of it to begin (its folder in paths.LIE_RECORDINGS): the
# player writes the alarm, pages (about 1.2 s of beeps) and then starts it. Without one by then (the player not
# running, or `watch --lie-detector` raised it: it records nothing), the part goes to paths.RECENT, named for it.
FOLDER_WAIT_S = 20.0
FOLDER_SLACK_S = 2.0  # ... a recording counts as the alarm's if its folder is named for no more than this before it
# Each alarm also gets a clip of its own, whatever becomes of the player's recording and the part before it (the user,
# 2026-10-25: "a 2nd line of defense"): from CLIP_BEFORE_S before the Lie Detector's first frame to its test's end, in
# paths.ALARM_CLIPS,
# written once its last moment is past (or, cut short, when the recorder stops). Its moments are
# held by the clip itself as they come, so a ring that loses them first (its cap) loses none of the clip's. Written as
# PNG, lossless: 70 s at 1366x768 is about 560 MB (813 KB a frame on the six frames of PNG_PARAMS' note), in about 14 s
# on ENCODERS threads; the oldest go past CLIPS_KEEP_BYTES, about 55 of them (D: had 27 GB free on 2026-10-25; the
# user is making room).
# Since 2026-11-03 from CLIP_BEFORE_S before the first frame that shows the Lie Detector (the user: "Only include frames
# that are 2s before the bottom right count down"; 10 s before the alarm until then), found as the clip is written
# (Recorder.shows: the spotter's `near`) among its frames from CLIP_LOOK_BACK_S before the alarm (the mini-game's notice
# showed 0.28 s before the alarm of 2026-11-03 00:01:54); with none showing it, CLIP_BEFORE_S before the alarm. The
# frames are held from both before the alarm.
CLIP_BEFORE_S = 2.0
CLIP_LOOK_BACK_S = 3.0
# Since 2026-11-01 the clip is the Lie Detector's only video (the user: "stop keeping the 4fps recording and only use
# the unified recorder's 15fps video saving": the player's recording keeps its looks' scores and summary, no frames).
# It runs while the player's recording of the cycle does (its summary not written: the Lie Detector still up, or gone
# for less than lie_recorder.END_S, 10 s, or its test, every form but the Truth Booth, for lie_recorder.TEST_TAIL_S,
# 5 s), to CLIP_TAIL_S after its test's last sight (the recording's `test_last`; else its last sight), and it and the
# part before are written then (the user, 2026-11-03: "Only include frames of up to 5s once the board disappears": the
# clip of 00:01 had run 85 s into the Truth Booth; until then 10 s after the cycle's last sight, the Truth Booth's too).
# With no recording of the player's, until the alarm is cleared. At most CLIP_MAX_S after the alarm (a minimized game
# keeps a cycle going: its moments are held meanwhile, about 5 MB a second of the service's frames, 0.9 GB at the most).
CLIP_TAIL_S = 5.0
CLIP_MAX_S = 180.0
# Another program's window over part of the game (window.overs: a notification, this app's window over a corner, the
# remote desktop's toolbar) leaves the frame kept as grabbed, with the boxes it covered noted (the user, 2026-11-01:
# "keep the frame if it's only partially covered ... save metadata on what part was covered"; on 2026-10-29 seven Lie
# Detectors' clips, 00:29 to 09:30, kept no frame at all, "covered" 50-70 s each, while the player's 4 a second grabbed
# them). Only a game wholly under such windows is a gap ("covered").
PART_COVERED = "part covered"  # the log's state for frames kept with another window over part of the game: not a gap
CLIPS_KEEP_BYTES = 30 * 1024 ** 3  # (5 GB until the user asked for 30, 2026-10-25)
# The 5 minutes before each Truth Booth of unknown cause (lie_recorder.UNKNOWN_CAUSE), PNG: about 2.6 GB at 15 frames a
# second of 1366x768 (581 KB a frame: PNG_PARAMS' note), so about 7 of them; the oldest go past this.
UNKNOWN_KEEP_BYTES = 20 * 1024 ** 3
UNKNOWN_NAME = "truth-booth-unknown-cause"
# The part before the Lie Detector ends this long after the alarm (the player pages first, about 1.2 s). It's written
# with the clip, once the cycle is over: until 2026-10-25 it was written at once, as the player's recording began, and
# its 3,000 frames' encoding ran beside the grabs while the Lie Detector was up.
BEFORE_TAIL_S = 5.0
SAVES_WAITING = 4     # saves waiting to be written at most; a request past it is answered "busy"
ASK_TAKEN_S = 3.0     # save-recent: the recorder takes a request within this (it looks every tick), or isn't running
ASK_WAIT_S = 180.0    # ... and answers within this (writing 5 minutes of frames takes seconds)
BEFORE = "before"     # the part in a Lie Detector recording's folder
# The recording's own looks for the Lie Detector (Recorder.look, its looks' thread: control.recording), while no key
# player is up to look and raise the alarm a clip is made for: the player's watchdog's interval
# (control.player.Watchdog's)
LOOK_S = 0.25
# The key player's mutex (control.player.MUTEX: that module, the elevated player's, isn't imported here), held while it
# runs: its watchdog looks for the Lie Detector then (`key_player_up`)
PLAYER_MUTEX = "Local\\gamelab-player"
SEEN_BY = "the perception service"  # a clip of the recording's own sight: its record's `seen_by` (no alarm file)
SIGHTED = "lie_detector (seen by the perception service's recording: no key player up)"  # ... and its `reason`
INDEX, SUMMARY = "index.jsonl", "summary.json"
STAMP = lie_recorder.STAMP
BELOW_NORMAL = 0x4000  # Windows' BELOW_NORMAL_PRIORITY_CLASS
NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True, slots=True)
class Item:
    """One moment: a frame (its pixels packed losslessly: `pack`, or as its difference from the frame before it,
    `pack_diff`; its size) or a gap (why there's no frame)."""
    t: float                     # when (time.time's clock): the frame's grab (or showing), the gap's look at the window
    data: bytes | None = None    # the frame's pixels, compressed (`pack`, `pack_diff`); None: a gap
    why: str = ""                # a gap's reason
    size: tuple[int, int] | None = None  # a frame's width, height
    key: bool = True             # a whole frame; False: its difference from the frame just before it (a chain's)
    rgb: bool = False            # its pixels are RGB (the perception service's frames), not BGR (a grab's)
    seq: int | None = None       # the perception service's frame number (its state's `seq`) ...
    run: int | None = None       # ... in its run (`epoch`)
    covered: float = 0.0         # the share of a frame other programs' windows were over (`over`'s boxes, overlaps once)
    over: tuple = ()             # ... those boxes, of the client (its own px: x0, y0, x1, y1), as grabbed

    def raw(self) -> np.ndarray:
        """What's packed, as it was: a whole frame's pixels (BGR, or RGB if `rgb`), or a difference's."""
        w, h = self.size
        return np.frombuffer(_decompress(self.data), np.uint8).reshape(h, w, 3)

    def pixels(self) -> np.ndarray:
        """A whole frame's BGR pixels, as grabbed or shown (a difference's are its chain's: `decode`)."""
        if not self.key:
            raise ValueError("a frame kept as its difference from the one before: decode its chain (rolling.decode)")
        px = self.raw()
        return cv2.cvtColor(px, cv2.COLOR_RGB2BGR) if self.rgb else px


def decode(items: list[Item]):
    """Each frame's BGR pixels in turn, of moments in a row (a part's, a ring's, a chain): a whole frame's as kept, a
    difference added to the frame just before it (uint8, wrapping round: pack_diff's), so exactly as shown. Yields
    (item, pixels); pixels None for a difference with no frame just before it (a gap between, or the first)."""
    before = None
    for it in items:
        if it.data is None:
            before = None  # (a gap breaks a chain: the recording starts a new one after it)
            continue
        if it.key:
            before = it.raw()
        elif before is not None and before.shape == (it.size[1], it.size[0], 3):
            before = np.add(before, it.raw())
        else:
            before = None
            yield it, None
            continue
        yield it, cv2.cvtColor(before, cv2.COLOR_RGB2BGR) if it.rgb else before


def chains(items: list[Item]) -> list[list[Item]]:
    """The frames of moments in a row, in chains: a whole frame and the differences right after it, each chain decoded
    on its own (`decode`); differences with no whole frame before them make a chain that can't be."""
    out: list[list[Item]] = []
    going = False  # the moment before was a frame (of the last chain)
    for it in items:
        if it.data is None:
            going = False
            continue
        if it.key or not going:
            out.append([it])
        else:
            out[-1].append(it)
        going = True
    return out


def share(size: tuple[int, int], boxes) -> float:
    """The share of a frame of `size` (width, height) the boxes (its own px) cover, overlaps counted once."""
    if not boxes:
        return 0.0
    w, h = size
    covered = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        covered[y0:y1, x0:x1] = True
    return float(covered.mean())


def key_player_up() -> bool:
    """Whether a key player is up on the PC: its mutex held (winsec.mutex_held, control.player.running's way), its
    watchdog looking for the Lie Detector. The recording's own looks run while none is (Recorder.look)."""
    return winsec.mutex_held(PLAYER_MUTEX)


@dataclass(slots=True)
class Cycle:
    """A Lie Detector cycle as the recording's own looks follow it (Recorder.look), on the moments' clock (time.time's):
    from its first sight until no form has shown for lie_recorder.END_S, a look with no picture of the game not
    counting (it may be up behind; a game wholly covered counts, as the player's watchdog counts it); its test (any form
    but the Truth Booth, as the player's recording has it) last seen at `test_last`. Its clip ends CLIP_TAIL_S after
    that (after its last sight with no test seen) once the test has been gone lie_recorder.TEST_TAIL_S or the cycle is
    over (`end`), as the player's recording ends. `booth_first`: its first sight of the Truth Booth (its stay, known to
    the recording once the cycle is over: Recorder.booth_until). Over at the latest lie_recorder.CAP_S after its first
    sight, as the player's recording, or once the clip it's followed with is cut at CLIP_MAX_S with it not seen for
    END_S (Recorder.check_clips): with no picture of the game it never ends by its looks (the game minimized for
    minutes, say), and a Lie Detector seen after the game came back was taken for its own, with no clip (the review of
    U1); and with no clip of it being gathered (its clip cut or written while it was still seen), at a sight END_S or
    more after its last, which is a new cycle's (Recorder.look: the review of S1U-io's fixes)."""
    first: float
    form: str
    last: float
    forms: set = field(default_factory=set)
    test_last: float | None = None
    booth_first: float | None = None
    gone_since: float | None = None
    test_gone_since: float | None = None
    test_over: bool = False
    over: bool = False

    def look(self, t: float, scores: dict | None, counts: bool) -> None:
        """A look at `t`: `scores` the spotter's (None: no picture); `counts` whether it counts toward the end."""
        seen = scores is not None and max(scores.values(), default=0.0) >= 1
        tested = seen and any(v >= 1 for k, v in scores.items() if k != lie_recorder.TRUTH_BOOTH)
        if seen:
            self.last, self.gone_since = t, None
            self.forms |= {k for k, v in scores.items() if v >= 1}
            if self.booth_first is None and scores.get(lie_recorder.TRUTH_BOOTH, 0.0) >= 1:
                self.booth_first = t
        elif not counts:
            self.gone_since = None
        elif self.gone_since is None:
            self.gone_since = t
        if tested:
            self.test_last, self.test_gone_since = t, None
        elif not counts:
            self.test_gone_since = None
        elif self.test_gone_since is None:
            self.test_gone_since = t
        if self.test_last is not None and self.test_gone_since is not None and \
                t - self.test_gone_since >= lie_recorder.TEST_TAIL_S:
            self.test_over = True
        if (self.gone_since is not None and t - self.gone_since >= lie_recorder.END_S) or \
                t - self.first >= lie_recorder.CAP_S:  # (the player's recording's most, seen or not)
            self.over = True

    def end(self) -> float | None:
        """When its clip ends (time.time's clock), or None while that can't be told."""
        if not (self.over or self.test_over):
            return None
        return (self.test_last if self.test_last is not None else self.last) + CLIP_TAIL_S


@dataclass(slots=True)
class Clip:
    """An alarm's saves being gathered: the alarm (ALARM.json's), when it was seen (time.time's clock), its clip's
    moments held so far, from CLIP_BEFORE_S before it (Recorder.check_alarm, then each tick's), and what the ring held
    as the alarm was seen, for the part before it; and the player's recording of its cycle, once found (`cycle_end`).
    `sighted`: the recording's own sight's (no alarm: its record SIGHTED's); `late`: an alarm up as the recorder started
    (from then on, no part before); `cycle`: the cycle the recording's own looks followed with it (Cycle)."""
    info: dict
    seen: float
    items: list[Item]
    before: list[Item]
    folder: Path | None = None
    sighted: bool = False
    late: bool = False
    cycle: Cycle | None = None


class Ring:
    """The last `seconds` of moments, oldest first, at most `max_bytes` of frames: past it the oldest go first, younger
    than `seconds` or not (`trimmed` counts those frames). A chain (a whole frame and the differences right after it:
    `chains`) goes whole, once its last moment is out (so the ring holds `seconds` or up to a chain's more), or for the
    cap. Thread-safe: the recorders add, the saver reads."""

    def __init__(self, seconds: float = SECONDS, max_bytes: int = MAX_BYTES, max_items: int = MAX_ITEMS):
        self.seconds, self.max_bytes, self.max_items = seconds, max_bytes, max_items
        self.items: deque[Item] = deque()
        self.bytes = self.frames = self.trimmed = 0
        self.lock = threading.Lock()

    def add(self, item: Item, after: Item | None = None) -> bool:
        """Add `item` (with `after`: only if the newest is that one, the difference's frame before it; False if not)."""
        with self.lock:
            if after is not None and (not self.items or self.items[-1] is not after):
                return False
            self.items.append(item)
            if item.data is not None:
                self.bytes += len(item.data)
                self.frames += 1
            since = item.t - self.seconds + 1e-6  # (a moment exactly `seconds` before the newest is out)
            trimming = False  # frames went for the cap: so do the gaps before the oldest left
            while self.items:
                old = self.items[0]
                n = self._chain()
                if not (self.items[n - 1].t <= since or self.bytes > self.max_bytes or len(self.items) > self.max_items
                        or (trimming and old.data is None)):
                    break
                for _ in range(n):
                    gone = self.items.popleft()
                    if gone.data is not None:
                        self.bytes -= len(gone.data)
                        self.frames -= 1
                        if gone.t > since:
                            self.trimmed += 1
                            trimming = True
            return True

    def _chain(self) -> int:
        """How many moments go with the oldest: 1 (a gap, a frame alone), or a chain's (the lock held)."""
        if self.items[0].data is None:
            return 1
        n, items = 1, self.items
        while n < len(items) and items[n].data is not None and not items[n].key:
            n += 1
        return n

    def newest(self) -> Item | None:
        with self.lock:
            return self.items[-1] if self.items else None

    def last(self, seconds: float) -> list[Item]:
        """The moments of the last `seconds` up to the newest, oldest first (a list of its own), from a whole frame:
        a difference first takes its chain's frames before it too."""
        with self.lock:
            if not self.items:
                return []
            since = self.items[-1].t - seconds + 1e-6
            items = list(self.items)
        return from_key(items, next((i for i, it in enumerate(items) if it.t > since), len(items)))

    def after(self, t: float) -> list[Item]:
        """The moments after `t`, oldest first (from a whole frame, as `last`)."""
        with self.lock:
            items = list(self.items)
        return from_key(items, next((i for i, it in enumerate(items) if it.t > t), len(items)))


    def span(self) -> float:
        """How long the moments kept cover (s): from the oldest to the newest, and the newest's tick."""
        with self.lock:
            return 0.0 if not self.items else self.items[-1].t - self.items[0].t + 1 / FPS

    def gaps(self) -> Counter:
        """The gaps kept: moments by why."""
        with self.lock:
            return Counter(it.why for it in self.items if it.data is None)


def from_key(items: list[Item], i: int) -> list[Item]:
    """items[i:], or from the whole frame of the chain items[i] is in, if it's a difference (so it can be decoded)."""
    while 0 < i < len(items) and items[i].data is not None and not items[i].key and items[i - 1].data is not None:
        i -= 1
    return items[i:]


def starting_at(items: list[Item], i: int) -> list[Item]:
    """items[i:], items[i] made a whole frame if it's a difference, decoded from its chain's whole frame (its pixels
    in its chain's order: RGB, the service's); one that can't be decoded from its chain's (`from_key`)."""
    if i >= len(items) or items[i].data is None or items[i].key:
        return items[i:]
    chain = from_key(items, i)
    px = None
    for _, px in decode(chain[:len(chain) - (len(items) - i) + 1]):
        pass
    if px is None:
        return chain
    raw = cv2.cvtColor(px, cv2.COLOR_BGR2RGB) if items[i].rgb else px
    return [replace(items[i], data=pack(raw), key=True)] + items[i + 1:]


# --- what it looks at and grabs ------------------------------------------------------------------------------------

class GameWindow:
    """The game window as the recorder asks after it (`check`): its client area (screen px, an mss box) when the screen
    shows it, else None and why not, in a few words; `over`, the boxes of that area (its own px) other programs'
    windows are over (none: []), noted with the frame grabbed; all of it under them is "covered". In front or not
    doesn't matter (until 2026-11-01 a frame with any window over any of the game, or the game not in front, was a
    gap). `detail` names a window over it, when one was. `overs`: what lists the windows over it (window.overs by
    default; the perception service's recording passes perception.frames' walk, which keeps Python's lock through its
    calls: its frame loop runs beside it)."""

    def __init__(self, title: str, overs: Callable[[int, dict], list] | None = None):
        self.title, self._overs = title, overs
        self.covering: int | None = None  # another program's window over the game at the last check (window.overs)
        self.over: list[tuple[int, int, int, int]] = []

    def check(self) -> tuple[dict | None, str]:
        self.covering, self.over = None, []
        try:
            hwnd = window.find_game(self.title)
        except RuntimeError:
            return None, "no window"
        if window.minimized(hwnd):  # (its client area is then 432x54 somewhere, not 0x0: window.minimized's note)
            return None, "minimized"
        area = window.client_rect(hwnd)
        if area["width"] <= 0 or area["height"] <= 0:
            return None, "no client area"
        if not window.on_screen(area):
            return None, "off the screen"
        found = list((self._overs or window.overs)(hwnd, area))
        if found:
            self.covering = found[0][0]
            self.over = window.client_boxes(area, [box for _, box in found])
            if share((area["width"], area["height"]), self.over) >= 1.0:
                self.over = []
                return None, "covered"
        return area, ""

    def detail(self) -> str:
        """The window over the game at the last check, as the log names it ("" if none was found by window.over)."""
        if self.covering is None:
            return ""
        try:
            return "by " + window.describe(self.covering)
        except Exception:  # (gone meanwhile)
            return ""


class ScreenGrab:
    """A box of the screen as it shows (BGRA), through mss (capture.Grabber "mss": no duplication of the monitor is
    held; see the module's notes)."""

    def __init__(self):
        self.grabber = capture.Grabber("mss")

    def __call__(self, area: dict) -> np.ndarray:
        return self.grabber.shot(area).crop(0, 0, area["width"], area["height"])

    def close(self) -> None:
        self.grabber.close()


_packing = threading.local()  # pack's BGR picture, a thread's, kept from frame to frame


def pack(frame: np.ndarray) -> bytes:
    """A frame (BGRA as grabbed, or BGR) kept losslessly: its BGR pixels compressed (the alpha is dropped by OpenCV,
    1.7 ms; numpy's slice made contiguous took 6.6 ms); Item.pixels gives them back. 9.5 ms on the six frames. The BGR
    picture is the thread's own, made again only when the size changes: a new one a frame was 3 MB of fresh memory, 770
    page faults that Windows' kernel zeroes (its System process: about a core for 100,000 a second, D:/MapleHelper-
    scratch/cpu/review-numbers/zerotest.py), 7,700 a second at FPS; compressed, nothing of it is kept."""
    if frame.shape[2] != 4:
        return _compress(memoryview(np.ascontiguousarray(frame)).cast("B"))
    bgr = getattr(_packing, "bgr", None)
    if bgr is None or bgr.shape[:2] != frame.shape[:2]:
        bgr = _packing.bgr = np.empty((*frame.shape[:2], 3), np.uint8)
    return _compress(memoryview(cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR, dst=bgr)).cast("B"))


def pack_diff(frame: np.ndarray, before: np.ndarray) -> bytes:
    """A frame (3 channels, as the perception service shows it: RGB) kept as its difference from the frame before it,
    uint8 wrapping round (`decode` adds it back: exactly the frame), compressed as `pack` does. Much of a game frame is
    as it was a frame before (the map, the HUD), so the difference is mostly zeros: on 150 consecutive 1366x768 frames
    of 2026-10-26 01:02, 10 a second (D:/MapleHelper-scratch/pconst/hunt-recorder/rec_bench.py), 332 KB a frame against
    `pack`'s 482, in 7.6 ms against 8.9. The difference is the thread's own picture, made again only when the size
    changes."""
    diff = getattr(_packing, "diff", None)
    if diff is None or diff.shape != frame.shape:
        diff = _packing.diff = np.empty(frame.shape, np.uint8)
    np.subtract(frame, before, out=diff)
    return _compress(memoryview(diff).cast("B"))


def pack_whole(frame: np.ndarray) -> bytes:
    """A frame of 3 channels kept whole, as it is (RGB stays RGB: Item.rgb says which), compressed as `pack` does."""
    return _compress(memoryview(np.ascontiguousarray(frame)).cast("B"))


def encode(frame: np.ndarray, png: bool = False) -> bytes:
    """A frame's pixels (BGR) as a JPEG (JPEG_PARAMS), or a PNG (PNG_PARAMS), to write."""
    ok, buf = cv2.imencode(".png" if png else ".jpg", frame, PNG_PARAMS if png else JPEG_PARAMS)
    if not ok:
        raise ValueError("the encoder refused it")
    return buf.tobytes()


# --- the recorder ----------------------------------------------------------------------------------------------------

class Recorder:
    """The rolling recording: `tick` takes a moment (a frame, or a gap and why), `poll` looks at the inbox, the alarm
    and the status between ticks (control.recording's ticks call them). Saves are written on a thread of their own, one
    after the other (`flush` waits for them). `game` says whether the screen shows the game (GameWindow), `grab`
    grabs a box of the screen (ScreenGrab); tests pass fakes, and their own folders: `box` (the inbox, the outbox and
    the status file: paths.RECORDER), `lie_root` (paths.LIE_RECORDINGS), `recent` (paths.RECENT), `clips`
    (paths.ALARM_CLIPS) and `unknown` (paths.BOOTH_UNKNOWN). Moments made elsewhere come in through `add` (the
    perception service's frames: from another thread than the ticks'). `encoders`: threads a save is encoded on (ENCODERS; or what it says at each save);
    `cpu`: the recording's CPU so far, s (by default the process's: its status's share of a core); `source`: where its
    frames come from, as the status says it; `extra`: more for the status (the service's counts); `apart`: its saves
    written in a process of their own (write_part_apart: the perception service's). `look` is its own look for the Lie
    Detector while no key player is up (control.recording's looks' thread calls it): `spotter`, what it looks with
    (None: perception.lie_detector's, made at its first look), and `player_up`, whether a key player is up (None:
    key_player_up); tests pass fakes."""

    def __init__(self, game, grab: Callable[[dict], np.ndarray], ring: Ring | None = None, *,
                 box: Path | None = None, lie_root: Path | None = None, recent: Path | None = None,
                 clips: Path | None = None, unknown: Path | None = None, clock: Callable[[], float] = time.time,
                 pack_frame: Callable[[np.ndarray], bytes] = pack, fps: float = FPS,
                 log: Callable[[str], None] = print, folder_wait: float = FOLDER_WAIT_S,
                 recent_keep: int = RECENT_KEEP_BYTES, lie_keep: int = lie_recorder.KEEP_BYTES,
                 clips_keep: int = CLIPS_KEEP_BYTES, unknown_keep: int = UNKNOWN_KEEP_BYTES,
                 encoders: int | Callable[[], int] = ENCODERS,
                 cpu: Callable[[], float] = time.process_time, source: str = "its own grabs (mss)",
                 extra: Callable[[], dict] | None = None, writer_priority: int = WRITER_PRIORITY,
                 apart: bool = False, shows: Callable[[np.ndarray], bool] | None = None,
                 spotter=None, player_up: Callable[[], bool] | None = None):
        self.game, self.grab, self.ring = game, grab, ring or Ring()
        box = Path(box or paths.RECORDER)
        self.inbox, self.outbox, self.status_path = box / "inbox", box / "outbox", box / "status.json"
        self.lie_root = Path(lie_root or paths.LIE_RECORDINGS)
        self.recent = Path(recent or paths.RECENT)
        self.clips = Path(clips or paths.ALARM_CLIPS)
        self.unknown, self.unknown_keep = Path(unknown or paths.BOOTH_UNKNOWN), unknown_keep
        self.clock, self.pack, self.fps, self.log = clock, pack_frame, fps, log
        self.folder_wait, self.recent_keep, self.lie_keep = folder_wait, recent_keep, lie_keep
        self.clips_keep = clips_keep
        self.encoders, self.cpu, self.source, self.extra = encoders, cpu, source, extra
        self.writer_priority, self.apart = writer_priority, apart
        self.shows = shows  # whether a frame (BGR) shows the Lie Detector: the clip's start (by default the spotter's)
        self._lock = threading.RLock()  # what a moment changes (the clips, the counts), `add` coming from another thread
        self.pending_clips: list[Clip] = []  # alarms whose clip's last moment isn't past yet
        self.started = self.clock()
        self.state: str | None = None  # the last moment's gap reason ("": a frame), as the log last said it
        self.counts: Counter = Counter()  # moments by what: "frame", or a gap's why
        self.part_covered = 0  # frames kept with another program's window over part of the game (Item.over)
        self.failures = 0
        self.saves, self.last_save = 0, None
        # An alarm up as it starts isn't saved, unless raised less than CLIP_MAX_S before (its `at`): its cycle may be
        # going on (this service restarted in it), so its clip is kept from now on (`late`: no part before it).
        up = alarm.alarm_info() or {}
        at = up.get("at")
        self.late_alarm = up.get("time") if isinstance(at, (int, float)) and 0 <= self.clock() - at < CLIP_MAX_S \
            else None
        self.alarm_handled = None if self.late_alarm is not None else up.get("time")
        # The recording's own looks for the Lie Detector (`look`): the spotter (None: perception.lie_detector's, made at
        # the first look), whether a key player is up (None: key_player_up, asked at each look), the newest moment kept
        # (`add`: its time, its picture or None, RGB or not, a gap's why), the cycle they follow and its first sight not
        # taken yet (check_sighting), whether they run now, their count since they began and the last moment looked at,
        # the looks whose picture the spotter failed on (`look_failures`: said the first time, then every 1000th);
        # and the end of the Truth Booth stay they saw last (BOOTH_UNREAD_S after their first sight of it: its clock
        # isn't read), set as its cycle ends: a first sight of the Truth Booth alone before it is that stay's.
        self.spotter, self.player_up = spotter, player_up
        self.newest: tuple | None = None
        self.cycle: Cycle | None = None
        self._sighted: Cycle | None = None
        self.looking, self._look_n, self._looked = False, 0, None
        self.look_failures = 0
        self.booth_until: float | None = None
        self._next_alarm = self._next_status = self.started
        self._next_log = self.started + LOG_EVERY_S
        self._costs: list[float] = []  # s a frame (look, grab, look, encode) since the last status
        self._cpu, self._wall = self.cpu(), time.monotonic()
        self._rate = {"fps": None, "ms_a_frame": None, "cpu_ms_a_frame": None, "core_share": None}
        self.jobs: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        for folder in (self.inbox, self.outbox):
            folder.mkdir(parents=True, exist_ok=True)
        for stale in self.inbox.glob("*.taken"):  # taken by a recorder that stopped before it answered
            stale.unlink(missing_ok=True)
        self._saver = threading.Thread(target=self._save_loop, name="rolling-saves", daemon=True)
        self._saver.start()

    # --- the moments ---

    def tick(self) -> Item:
        """One moment, added to the ring: the frame grabbed when the screen shows the game before the grab and after
        it, the window where it was; else a gap and why."""
        started = time.perf_counter()
        area, why = self.game.check()
        boxes = list(getattr(self.game, "over", None) or [])  # other programs' windows over it, before the grab ...
        frame = None
        if area is not None:
            try:
                frame = self.grab(area)
            except Exception as e:  # mss failed (the desktop locked, a UAC prompt's secure desktop, ...)
                why = "capture failed"
                self.failures += 1
                if self.failures == 1 or self.failures % 1000 == 0:
                    self._say(f"recorder: a grab failed ({type(e).__name__}: {e}; {self.failures} so far)")
            else:
                after, why = self.game.check()
                boxes += [b for b in getattr(self.game, "over", None) or [] if b not in boxes]  # ... and after it
                if not why and after != area:
                    why = "moved"
        t = self.clock()
        item, cost = Item(t, None, why), None
        if not why:
            try:
                size = (int(frame.shape[1]), int(frame.shape[0]))
                covered = share(size, boxes)
                if covered >= 1.0:
                    item = Item(t, None, "covered")
                else:
                    item = Item(t, self.pack(frame), size=size, covered=covered, over=tuple(boxes))
                    cost = time.perf_counter() - started
            except Exception as e:
                item = Item(t, None, "not encoded")
                self._say(f"recorder: a frame wasn't encoded ({type(e).__name__}: {e})")
        self.add(item, cost=cost, picture=frame)
        return item

    def add(self, item: Item, after: Item | None = None, cost: float | None = None, detail: str = "",
            picture: np.ndarray | None = None) -> bool:
        """A moment into the ring and the clips being gathered, counted (`tick`'s, or the perception service's: from
        another thread). `after`: a difference's frame before it, which must be the ring's newest (False, not added, if
        a moment came between: a whole frame is kept instead); `cost`: s it took, for the status; `detail`: a gap's
        window over the game, for the log (else the last check's: GameWindow.detail); `picture`: a frame's pixels as
        taken (RGB if `item.rgb`, else BGR or BGRA), kept as the newest for the recording's own looks (`look`)."""
        with self._lock:
            if not self.ring.add(item, after):
                return False
            self.newest = (item.t, picture if item.data is not None else None, item.rgb, item.why)
            for clip in self.pending_clips:  # (held there too: the ring may lose them, its cap, before the clip's end)
                clip.items.append(item)
            self.counts[item.why or "frame"] += 1
            if item.covered:
                self.part_covered += 1
            if cost is not None:
                self._costs.append(cost)
            self._said(item.why or (PART_COVERED if item.covered else ""), detail)
        return True

    def _said(self, why: str, detail: str = "") -> None:
        """The log says when the game starts or stops showing, and when another window comes over part of it (a moment
        of the window moving or a grab failing changes nothing: those come and go)."""
        if why in ("moved", "capture failed", "not encoded") or why == self.state:
            return
        self.state = why
        if not detail:
            detail = self.game.detail() if why in ("covered", PART_COVERED) and hasattr(self.game, "detail") else ""
        elif not detail.startswith("by "):
            detail = "by " + detail
        self._say("recorder: the game is on screen: recording" if not why else
                  "recorder: recording, another window over part of the game"
                  + (f" ({detail})" if detail else "") if why == PART_COVERED else
                  f"recorder: not recording: {why}" + (f" ({detail})" if detail else ""))

    # --- between moments ---

    def poll(self) -> None:
        """Between ticks: a request in the inbox (every tick), a new Lie Detector alarm (every ALARM_POLL_S), a cycle
        first seen by the recording's own looks (every tick: check_sighting), an alarm's clip whose last moment is past
        (every tick), the status file (every STATUS_S) and the log's line (every LOG_EVERY_S)."""
        self.read_inbox()
        now = self.clock()
        if now >= self._next_alarm:
            self._next_alarm = now + ALARM_POLL_S
            self.check_alarm()
        self.check_sighting()
        self.check_clips(now)
        if now >= self._next_status:
            self._next_status = now + STATUS_S
            self.write_status()
        if now >= self._next_log:
            self._next_log = now + LOG_EVERY_S
            self._say("recorder: " + self.summary())

    def check_alarm(self) -> None:
        """A Lie Detector alarm not seen before (by its time): what the ring holds now, and what comes in its first
        BEFORE_TAIL_S, goes to the player's recording of it as `before/`, and its clip to `clips`; both are written once
        the clip's last moment is past (check_clips), so nothing heavy runs beside the grabs while the Lie Detector is
        up (the user, 2026-10-25). The Truth Booth with no test seen before it (its `cause`: there's no test to answer
        then) has what the ring holds written at once instead of `before/` (`_save_unknown`). An alarm up as the
        recording started, raised less than CLIP_MAX_S before (`late_alarm`: this service restarted in its cycle), has
        its clip kept from now on, with no part before it (the recording holds nothing of before)."""
        info = alarm.alarm_info()
        key = None if info is None else info.get("time")
        if key is None or key == self.alarm_handled:  # (none, or one read as it was written: looked at again soon)
            return
        self.alarm_handled = key
        seen_as = f", {info['form']}" if info.get("form") else ""
        if key == self.late_alarm:  # (up as it started, raised less than CLIP_MAX_S before: from now on)
            self.late_alarm = None
            at = info.get("at")
            seen = float(at) if isinstance(at, (int, float)) else self.started  # (its `at`; none now: the start)
            self._gather(info, seen, before=False, late=True, folder=self.cycle_folder(seen))
            self._say(f"recorder: Lie Detector alarm ({info.get('reason', '?')}{seen_as}, {key}) up as the recording "
                      f"started, {self.clock() - seen:.0f} s ago: its clip from now on to {CLIP_TAIL_S:g} s after its "
                      f"test's last sight, in {self.clips}; no part before it (the recording holds none of it)")
            return
        try:
            seen = alarm.ALARM.stat().st_mtime
        except OSError:
            seen = self.clock()
        clip = self._gather(info, seen)
        snapshot = clip.before
        if info.get("cause") == lie_recorder.UNKNOWN_CAUSE:
            self.jobs.put(lambda clip=clip: self._save_unknown(clip))
            self._say(f"recorder: Lie Detector alarm ({info.get('reason', '?')}{seen_as}, {key}) with no test seen "
                      f"before it, its cause unknown: saving the {len(snapshot) / self.fps:.0f} s before it now in "
                      f"{self.unknown}, and its own clip in {self.clips} once it's over")
            return
        self._say(f"recorder: Lie Detector alarm ({info.get('reason', '?')}{seen_as}, {key}): saving the "
                  f"{len(snapshot) / self.fps:.0f} s before it with the player's recording of it, and its own clip "
                  f"from {CLIP_BEFORE_S:g} s before its first frame to {CLIP_TAIL_S:g} s after its test's last sight "
                  f"in {self.clips}, once the test is over")

    def _gather(self, info: dict, seen: float, before: bool = True, **flags) -> Clip:
        """A clip gathered from now on: the moments are held from now on (`add` adds each to the clip, the lock keeping
        out a moment between), the ring's from CLIP_BEFORE_S before `seen` first (from a whole frame, and
        CLIP_LOOK_BACK_S more for its first frame showing the Lie Detector), and all it holds now for the part before
        (none: `before` False): the ring may lose them, its cap, before the clip's end."""
        with self._lock:
            snapshot = self.ring.last(self.ring.seconds)
            first = next((i for i, it in enumerate(snapshot) if it.t > seen - CLIP_LOOK_BACK_S - CLIP_BEFORE_S),
                         len(snapshot))
            clip = Clip(info, seen, from_key(snapshot, first), snapshot if before else [], **flags)
            self.pending_clips.append(clip)
        return clip

    def check_sighting(self) -> None:
        """A cycle's first sight by the recording's own looks (`look`), not taken yet: the alarm file read first
        (check_alarm: an alarm the player raised just before it is that cycle's); then the cycle follows the newest
        clip being gathered (an alarm's: a hard stop mid-cycle, a player that died in it: its end the later of the
        two), or, with none, it gets a clip of its own from its first sight, as an alarm's, its record the sight's
        (SIGHTED, `seen_by`): never the alarm file, no page, nothing sent. One clip a cycle. A first sight of the Truth
        Booth alone (no test seen in its cycle yet) gets none in a stay already seen (`stay_until`); else its cause is
        unknown (lie_recorder.UNKNOWN_CAUSE: no test seen before it), and the 5 minutes before it are written at once
        (`_save_unknown`), as for the player's alarm of that cause."""
        with self._lock:  # (the looks' thread adds to the cycle under the lock)
            cycle, self._sighted = self._sighted, None
            booth = cycle is not None and cycle.test_last is None
            forms = None if cycle is None else sorted(cycle.forms)
        if cycle is None:
            return
        self.check_alarm()
        with self._lock:
            clip = self.pending_clips[-1] if self.pending_clips else None
            if clip is not None:
                clip.cycle = cycle
        if clip is not None:
            self._say(f"recorder: the Lie Detector seen by the recording itself ({cycle.form}), the clip of "
                      f"{clip.info.get('form') or 'the Lie Detector'} ({clip.info.get('time')}) being gathered: it "
                      f"goes on until its test is over by the recording's own looks too")
            return
        info = {"reason": SIGHTED, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(cycle.first)),
                "at": round(cycle.first, 3), "form": cycle.form, "forms": forms, "seen_by": SEEN_BY}
        if booth:
            until = self.stay_until()
            if until is not None and cycle.first <= until + lie_recorder.BOOTH_SLACK_S:
                self._say(f"recorder: the Truth Booth seen by the recording itself, in a stay already seen (till "
                          f"{day_time(until)}): no clip of its own")
                return
            info["cause"] = lie_recorder.UNKNOWN_CAUSE
        clip = self._gather(info, cycle.first, sighted=True, cycle=cycle)
        held = len(clip.before) / self.fps  # (read before its save is queued: the saver lets go of the part)
        if booth:
            self.jobs.put(lambda clip=clip: self._save_unknown(clip))
            self._say(f"recorder: the Truth Booth seen by the recording itself with no test seen before it, its cause "
                      f"unknown (no key player up, no alarm): saving the {held:.0f} s before it now in "
                      f"{self.unknown}, and its own clip in {self.clips} once it's over; nothing sent")
            return
        self._say(f"recorder: the Lie Detector seen by the recording itself ({cycle.form}; no key player up, no "
                  f"alarm): its clip from {CLIP_BEFORE_S:g} s before its first frame to {CLIP_TAIL_S:g} s after its "
                  f"test's last sight in {self.clips}, and the {held:.0f} s before it, once its test is over by its "
                  f"own looks; no alarm raised, nothing sent")

    def stay_until(self) -> float | None:
        """The end of the newest Truth Booth stay known (time.time's clock): the player's recordings' (lie_recorder.
        last_booth_until: its clock read, or BOOTH_UNREAD_S after its first sight) or the recording's own looks'
        (`booth_until`), the later; None if neither knows one."""
        try:
            theirs = lie_recorder.last_booth_until(self.lie_root)
        except Exception:  # (their folder unreadable: none known)
            theirs = None
        known = [t for t in (theirs, self.booth_until) if t is not None]
        return max(known) if known else None

    def look(self) -> None:
        """One of the recording's own looks for the Lie Detector (control.recording's looks' thread, every LOOK_S; the
        tests' calls), for its clips alone: only while no key player is up (`player_up`, by default key_player_up: its
        watchdog looks then, and raises the alarm a clip is made for) or a cycle they follow goes on; on the newest
        moment kept (`add`) when it's newer than the last looked at: the spotter's `near` around the forms' places, its
        whole frame (`scores`) at the first look since they began, every WHOLE_EVERY-th, and on a picture of another
        size or drawn off its place (the player's watchdog's rule, but not every look in a cycle). Its sights go into
        `cycle`; a cycle's first sight is taken by the next poll (check_sighting). A sight END_S or more after the last
        of a cycle with no clip of it being gathered (its clip cut or written while it was still seen, then no picture
        of the game: minimized, the desktop locked) ends that cycle (said) and is a new one's, with a clip of its own or
        a stay already seen: a new Lie Detector had been taken for that cycle's, with no clip (the review of S1U-io's
        fixes). It raises no alarm, pages nobody and sends nothing. A picture the spotter fails on is no look
        (`look_failures`: said the first time, then every 1000th, as the looks' thread and the player's watchdog say
        theirs; each said, a spotter that can't be made put 4 lines a second in the log)."""
        going = self.cycle is not None and not self.cycle.over
        try:
            up = not going and bool((self.player_up or key_player_up)())
        except Exception:  # (its mutex can't be asked: looked, as with none up)
            up = False
        if up:
            if self.looking:
                self.looking = False
                self._say("recorder: a key player is up: its watchdog looks for the Lie Detector (the recording's own "
                          "looks stop)")
            return
        if not self.looking:
            self.looking, self._look_n = True, 0
            self._say(f"recorder: no key player is up: the recording looks for the Lie Detector itself, "
                      f"{1 / LOOK_S:g} times a second, for its clips alone (no alarm raised, nothing sent)")
        newest = self.newest
        if newest is None or newest[0] == self._looked:
            return
        t, px, rgb, why = newest
        self._looked = t
        scores = None
        if px is not None:
            try:
                scores = self._scores(px, rgb)
            except Exception as e:  # (a picture the spotter can't take: none looked at, as the watchdog's)
                self.look_failures += 1  # (said the first time, then every 1000th: 4 a second would fill the log)
                if self.look_failures == 1 or self.look_failures % 1000 == 0:
                    self._say(f"recorder: a look for the Lie Detector failed ({type(e).__name__}: {e}; "
                              f"{self.look_failures} so far)")
        seen = scores is not None and max(scores.values(), default=0.0) >= 1
        lapsed = None
        with self._lock:
            c = self.cycle
            if seen and c is not None and not c.over and c is not self._sighted and \
                    t - c.last >= lie_recorder.END_S and all(clip.cycle is not c for clip in self.pending_clips):
                self._cycle_over(c)  # (no clip of it gathered, not seen for END_S, pictures or not: a new one's)
                lapsed = c
            if seen and (c is None or c.over):
                c = self.cycle = self._sighted = Cycle(first=t, form=max(scores, key=scores.get), last=t)
            if c is not None and not c.over:
                c.look(t, scores, px is not None and scores is not None or why == "covered")
                if c.over:
                    self._cycle_over(c)
        if lapsed is not None:
            self._say(f"recorder: the cycle the recording follows ({lapsed.form}, first seen {day_time(lapsed.first)}) "
                      f"not seen since {day_time(lapsed.last)}, with no clip of it being gathered: that cycle is taken "
                      f"as over, the Lie Detector seen now is a new one's")

    def _cycle_over(self, c: Cycle) -> None:
        """A cycle the recording's own looks followed is over (its looks, its cap, its clip cut at CLIP_MAX_S with it
        not seen since: check_clips, or a sight END_S or more after its last with no clip of it being gathered: `look`):
        its Truth Booth's stay known from now on (`booth_until`), a sight of the Truth Booth alone in it no clip's. The
        lock held."""
        c.over = True
        if c.booth_first is not None:
            self.booth_until = max(self.booth_until or 0.0, c.booth_first + lie_recorder.BOOTH_UNREAD_S)

    def _scores(self, px: np.ndarray, rgb: bool) -> dict[str, float]:
        """The spotter's scores of a picture (`look`), brought to its size (lie_detector.to_template)."""
        from ..perception import framecheck, lie_detector
        frame = px if rgb else cv2.cvtColor(px, cv2.COLOR_BGRA2RGB if px.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        frame = lie_detector.to_template(frame)
        if self.spotter is None:
            self.spotter = lie_detector.LieDetectorSpotter()
        self._look_n += 1
        every = lie_detector.WHOLE_EVERY
        whole = self._look_n % every == 1 % every or (frame.shape[1], frame.shape[0]) != lie_detector.NATIVE_FRAME
        if not whole:
            try:
                whole = bool(framecheck.anchors_off(frame))
            except Exception:
                whole = True
        return self.spotter.scores(frame) if whole else self.spotter.near(frame)

    def check_clips(self, now: float, cut_short: bool = False) -> None:
        """Each alarm whose cycle is over (`cycle_end`; `cut_short`: all, as the recorder stops): its clip, the moments
        up to the cycle's end, then its part before, queued to be written. One cut at CLIP_MAX_S whose cycle (the one
        the recording's own looks followed with it) hasn't been seen for lie_recorder.END_S has that cycle over too
        (`_cycle_over`: its looks had no picture of the game since, which end none), so a sight after it is a new
        cycle's, with a clip of its own (or a stay already seen); one still seen goes on (no second clip of it) to its
        end by its looks, CAP_S, or a sight END_S or more after its last (`look`: a new cycle's)."""
        due, closed = [], []
        with self._lock:
            for clip in list(self.pending_clips):
                end = now if cut_short else self.cycle_end(clip, now)
                if end is not None and now >= end:
                    self.pending_clips.remove(clip)
                    due.append((clip, end))
                    c = clip.cycle
                    if not cut_short and c is not None and not c.over and end >= clip.seen + CLIP_MAX_S and \
                            now - c.last >= lie_recorder.END_S:
                        self._cycle_over(c)
                        closed.append(c)
        for c in closed:
            self._say(f"recorder: the clip of the cycle the recording follows ({c.form}, first seen "
                      f"{day_time(c.first)}) is cut at {CLIP_MAX_S / 60:g} minutes, the Lie Detector not seen since "
                      f"{day_time(c.last)}: that cycle is taken as over, a Lie Detector seen from now on is a new "
                      f"one's")
        for clip, end in due:
            items = [it for it in clip.items if it.t <= end]
            if clip.late and not items:  # (its cycle over before the recording held a moment of it)
                self._say(f"recorder: the alarm up as the recording started ({clip.info.get('time')}) is over: "
                          f"nothing of it held, no clip")
                continue
            self.jobs.put(lambda clip=clip, items=items, end=end: self._save_clip(clip, items, cut_short, end))
            # (its part before written as it came: the Truth Booth of unknown cause's at once; a late one has none)
            if clip.info.get("cause") != lie_recorder.UNKNOWN_CAUSE and not clip.late:
                self.jobs.put(lambda clip=clip: self._save_before(clip))

    def cycle_end(self, clip: Clip, now: float) -> float | None:
        """When an alarm's clip ends (time.time's clock), or None while that can't be told yet: by the player's
        recording (`_player_end`) and, for a cycle the recording's own looks followed (`clip.cycle`, Cycle.end: no key
        player up), by those: a clip of their own sight (`sighted`) by them alone; an alarm's whose test they saw at the
        later of the two (the player stopped mid-cycle, the test still up). CLIP_MAX_S after the alarm (the sight) at
        the most."""
        most = clip.seen + CLIP_MAX_S
        if now >= most:
            return most
        own = None if clip.cycle is None else clip.cycle.end()
        if clip.sighted:
            return None if own is None else min(own, most)
        end = self._player_end(clip, now, most)
        if clip.cycle is None or clip.cycle.test_last is None:
            return end
        return None if end is None or own is None else min(max(end, own), most)

    def _player_end(self, clip: Clip, now: float, most: float) -> float | None:
        """When an alarm's clip ends by the player's recording of the cycle, or None while that can't be told yet: once
        it's summed up (the Lie Detector gone for lie_recorder.END_S, or its test for lie_recorder.TEST_TAIL_S),
        CLIP_TAIL_S after its test's last sight (`test_last`; its last sight of any form in a recording of before
        2026-11-03), from its first sight (`first_seen_at`; its folder's name before); while it's going, not yet. With
        no recording of the player's for it within `folder_wait` (the player not running, `watch --lie-detector` raised
        the alarm), when the alarm is cleared."""
        if clip.folder is None and now <= clip.seen + self.folder_wait + 1.0:  # (looked for while it can come)
            clip.folder = self.cycle_folder(clip.seen)
        if clip.folder is None:
            if now < clip.seen + self.folder_wait:
                return None
            info = alarm.alarm_info()
            return now if info is None or info.get("time") != clip.info.get("time") else None
        try:
            done = json.loads((clip.folder / lie_recorder.SUMMARY).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # (the cycle still going: its summary comes as it ends)
        first, last = done.get("first_seen_at"), done.get("test_last")
        first = first if isinstance(first, (int, float)) else stamp_time(clip.folder.name)
        last = last if isinstance(last, (int, float)) else done.get("last_seen")
        if first is None or not isinstance(last, (int, float)):
            return now
        return min(first + last + CLIP_TAIL_S, most)

    def cycle_folder(self, seen: float) -> Path | None:
        """The player's recording of the Lie Detector seen at `seen`, without waiting (`lie_folder` waits): the oldest
        folder in lie_root named from FOLDER_SLACK_S before it to `folder_wait` after it; None if there's none."""
        for folder in lie_recorder.recordings(self.lie_root):
            made = stamp_time(folder.name)
            if made is not None and seen - FOLDER_SLACK_S <= made <= seen + self.folder_wait:
                return folder
        return None

    def read_inbox(self) -> None:
        """Take each request in the inbox (renamed <id>.taken) and queue its save: the last `seconds` as the ring holds
        them now."""
        try:
            asked = sorted(self.inbox.glob("*.json"))
        except OSError:
            return
        for path in asked:
            taken = path.with_suffix(".taken")
            try:
                os.replace(path, taken)
            except OSError:  # (withdrawn meanwhile)
                continue
            try:
                ask = json.loads(taken.read_text(encoding="utf-8"))
                seconds = min(max(float(ask.get("seconds", SECONDS)), 1 / self.fps), self.ring.seconds)
                name = safe_name(ask.get("name"))
                png = bool(ask.get("png", False))
            except (OSError, ValueError, TypeError, AttributeError) as e:
                self._answer(path.stem, taken, {"error": f"the request couldn't be read ({type(e).__name__}: {e})"})
                continue
            if self.jobs.unfinished_tasks >= SAVES_WAITING:
                self._answer(path.stem, taken, {"error": f"busy: {SAVES_WAITING} saves are waiting to be written"})
                continue
            snapshot = self.ring.last(seconds)
            self.jobs.put(lambda rid=path.stem, taken=taken, snapshot=snapshot, seconds=seconds, name=name, png=png:
                          self._save_recent(rid, taken, snapshot, seconds, name, png))

    # --- saving (the saver's thread) ---

    def writers(self) -> int:
        """Threads the next save is encoded on (`encoders`, or what it says now)."""
        return max(1, int(self.encoders() if callable(self.encoders) else self.encoders))

    def _write(self, folder: Path, items: list[Item], info: dict, png: bool = False) -> dict:
        """A part written (write_part), in a process of its own if `apart` (write_part_apart)."""
        if self.apart:
            return write_part_apart(folder, items, info, self.fps, png=png, encoders=self.writers(), log=self._say)
        return write_part(folder, items, info, self.fps, png=png, encoders=self.writers(),
                          priority=self.writer_priority)

    def _save_loop(self) -> None:
        low_priority(self.writer_priority)  # (in the perception service, beside its frame loop: the frames first)
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    return
                job()
            except Exception as e:
                self._say(f"recorder: a save failed ({type(e).__name__}: {e})")
            finally:
                self.jobs.task_done()

    def _save_recent(self, rid: str, taken: Path, snapshot: list[Item], seconds: float, name: str,
                     png: bool = False) -> None:
        """`png`: the frames lossless (PNG_PARAMS), for a dataset (the user, 2026-10-29: "record at the 15fps where
        perception would run, save this as a dataset"); JPEG by default, as ever."""
        try:
            gone = lie_recorder.prune(self.recent, self.recent_keep)
            if gone:
                self._say(f"recorder: deleted the {len(gone)} oldest saves to keep the rest under "
                          f"{self.recent_keep / 1024 ** 3:g} GB")
            folder = new_folder(self.recent, name)
            summary = self._write(folder, snapshot, {"kind": "save-recent", "name": name or None, "asked_s": seconds},
                                  png=png)
            answer = {"folder": str(folder),
                      **{k: summary[k] for k in ("seconds", "frames", "bytes", "gaps", "window")}}
            self._saved(folder, summary)
        except Exception as e:
            answer = {"error": f"{type(e).__name__}: {e}"}
            self._say(f"recorder: save-recent failed ({answer['error']})")
        self._answer(rid, taken, answer)

    def _save_before(self, clip: Clip) -> None:
        info, seen, snapshot = clip.info, clip.seen, clip.before
        clip.before = []  # (not held on while the clip runs on: the ring's 5 minutes)
        # (the recording's own sight's: no recording of the player's to wait for, recent/ at once)
        folder = None if clip.sighted else self.lie_folder(seen)
        since = snapshot[-1].t if snapshot else seen - self.ring.seconds
        items = snapshot + [it for it in clip.items if since < it.t <= seen + BEFORE_TAIL_S]
        if folder is not None:
            dest = folder / BEFORE
            self._prune_lie(folder)
        else:
            lie_recorder.prune(self.recent, self.recent_keep)
            dest = new_folder(self.recent, safe_name(f"lie-detector {info.get('form') or ''}".strip()))
        summary = self._write(dest, items, {
            "kind": "before the Lie Detector", "alarm": info, "alarm_at": day_time(seen),
            "alarm_t": None if not items else round(seen - items[0].t, 3),
            "player_recording": None if folder is None else str(folder)})
        self._saved(dest, summary)
        if clip.sighted:
            self._say(f"recorder: the part before the Lie Detector the recording saw itself is in {dest} (no key "
                      f"player up: no recording of the player's to put it in)")
        elif folder is None:
            self._say(f"recorder: no recording of the player's began within {self.folder_wait:g} s of the alarm "
                      f"(the player not running?): the part before it is in {dest}")

    def _save_unknown(self, clip: Clip) -> None:
        """The 5 minutes before a Truth Booth of unknown cause (lie_recorder.UNKNOWN_CAUSE: no test seen before it),
        as the ring held them at the alarm, written at once, lossless, to `unknown` (the user, 2026-11-03: "immediately
        save a 5min-clip and mark them unknown reason that led to truth booth for later analysis"), the oldest there
        going past `unknown_keep`; the player's recording of the cycle named in it (waited for as `lie_folder`; none for
        the recording's own sight: no player's to wait for)."""
        snapshot, clip.before = clip.before, []  # (not held on while the cycle runs on)
        gone = lie_recorder.prune(self.unknown, self.unknown_keep)
        if gone:
            self._say(f"recorder: deleted the {len(gone)} oldest saves before a Truth Booth of unknown cause to keep "
                      f"the rest under {self.unknown_keep / 1024 ** 3:g} GB")
        folder = None if clip.sighted else self.lie_folder(clip.seen)
        dest = new_folder(self.unknown, UNKNOWN_NAME)
        summary = self._write(dest, snapshot, {
            "kind": "before a Truth Booth of unknown cause", "cause": lie_recorder.UNKNOWN_CAUSE,
            "why": "the Truth Booth seen with no test seen before it in its cycle, and not in a stay seen before "
                   "(its clock): a check missed?",
            "alarm": clip.info, "alarm_at": day_time(clip.seen),
            "alarm_t": None if not snapshot else round(clip.seen - snapshot[0].t, 3),
            "player_recording": None if folder is None else str(folder)}, png=True)
        self._saved(dest, summary)

    def _save_clip(self, clip: Clip, items: list[Item], cut_short: bool, end: float | None = None) -> None:
        gone = lie_recorder.prune(self.clips, self.clips_keep)
        if gone:
            self._say(f"recorder: deleted the {len(gone)} oldest alarm clips to keep the rest under "
                      f"{self.clips_keep / 1024 ** 3:g} GB")
        dest = new_folder(self.clips, safe_name(f"lie-detector {clip.info.get('form') or ''}".strip()))
        after = None if end is None else round(end - clip.seen, 3)
        shown = self._first_shown(items, clip.seen)
        start = (clip.seen if shown is None else shown) - CLIP_BEFORE_S
        items = starting_at(items, next((i for i, it in enumerate(items) if it.t > start), len(items)))
        with self._lock:  # (the cycle the recording's own looks followed with it: their thread adds to it, locked)
            c = clip.cycle
            own = None if c is None else {
                "first": day_time(c.first), "last": day_time(c.last),
                "test_last": None if c.test_last is None else day_time(c.test_last), "forms": sorted(c.forms)}
        summary = self._write(dest, items, {
            "kind": "the alarm's clip", "alarm": clip.info, "alarm_at": day_time(clip.seen),
            "alarm_t": None if not items else round(clip.seen - items[0].t, 3),
            "first_shown": None if shown is None else day_time(shown),
            "asked": [round(start - clip.seen, 3), after], "cut_short": cut_short,
            "player_recording": None if clip.folder is None else str(clip.folder), "late": clip.late,
            "own_looks": own}, png=True)
        self._saved(dest, summary)

    def _first_shown(self, items: list[Item], seen: float) -> float | None:
        """When the first frame from CLIP_LOOK_BACK_S before the alarm (`seen`) to a second after it that shows the Lie
        Detector was (`shows`); None if none does."""
        if self.shows is None:
            from ..perception.lie_detector import LieDetectorSpotter
            spotter = LieDetectorSpotter()
            self.shows = lambda px: max(spotter.near(cv2.cvtColor(px, cv2.COLOR_BGR2RGB)).values()) >= 1.0
        k = next((i for i, it in enumerate(items) if it.t > seen - CLIP_LOOK_BACK_S), len(items))
        for it, px in decode(from_key(items, k)):
            if it.t > seen + 1.0:
                break
            if px is not None and it.t > seen - CLIP_LOOK_BACK_S and self._shows(px):
                return it.t
        return None

    def _shows(self, px: np.ndarray) -> bool:
        try:
            return bool(self.shows(px))
        except Exception:  # (a frame the spotter can't take, as the watchdog's: smaller than its templates)
            return False

    def _prune_lie(self, spare: Path) -> None:
        """The Lie Detector's recordings kept to `lie_keep` (lie_recorder.KEEP_BYTES), their parts before counted, the
        one under way (`spare`) left out, before a part goes into it. The player prunes them too, but only as a
        recording starts, and a player from before 2026-10-24 counts no part before (its size_of counts a folder's
        files, not before/): the 10 GB would then hold some 58 cycles of 0.8 GB, 37 GB (32 GB were free on D: that
        evening). The player runs elevated and is restarted only with the user's click, so it can run old code for days;
        pruned here, the 10 GB hold whichever player wrote the cycles."""
        try:
            gone = lie_recorder.prune(self.lie_root, self.lie_keep, spare=spare)
        except Exception as e:
            self._say(f"recorder: pruning the Lie Detector's recordings failed ({type(e).__name__}: {e})")
            return
        if gone:
            self._say(f"recorder: deleted the {len(gone)} oldest Lie Detector recordings "
                      f"({sum(b for _, b in gone) / 1024 ** 2:.0f} MB) to keep the rest under "
                      f"{self.lie_keep / 1024 ** 3:g} GB")

    def lie_folder(self, seen: float) -> Path | None:
        """The player's recording of the Lie Detector seen at `seen` (time.time's clock): the newest folder in
        lie_root named for no more than FOLDER_SLACK_S before it, with no part before it yet; waited for until
        `folder_wait` s after the alarm (written a minute after it, the part waits no more). None if none comes."""
        deadline = time.monotonic() + max(0.0, seen + self.folder_wait - self.clock())
        while True:
            for folder in reversed(lie_recorder.recordings(self.lie_root)):
                made = stamp_time(folder.name)
                if made is None:
                    continue
                if made < seen - FOLDER_SLACK_S:
                    break
                if not (folder / BEFORE).exists():
                    return folder
            if time.monotonic() >= deadline or self._stop.is_set():
                return None
            time.sleep(0.2)

    def _saved(self, folder: Path, summary: dict) -> None:
        self.saves += 1
        self.last_save = str(folder)
        gaps = ", ".join(f"{why} {s:g} s" for why, s in summary["gaps"].items())
        self._say(f"recorder: saved {summary['seconds']:g} s ({summary['kind']}): {summary['frames']} frames "
                  f"({summary['bytes'] / 1024 ** 2:.1f} MB)" + (f", gaps: {gaps}" if gaps else "") + f": {folder}")

    def _answer(self, rid: str, taken: Path, answer: dict) -> None:
        try:
            tmp = self.outbox / f"{rid}.tmp"
            tmp.write_text(json.dumps(answer, indent=1), encoding="utf-8")
            os.replace(tmp, self.outbox / f"{rid}.json")
        except OSError as e:
            self._say(f"recorder: couldn't answer request {rid} ({e})")
        taken.unlink(missing_ok=True)

    def flush(self, timeout: float = 60.0) -> bool:
        """Wait for the saves queued to be written; whether they are."""
        deadline = time.monotonic() + timeout
        while self.jobs.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self, timeout: float = 120.0) -> None:
        """Write what's queued (a save under way finishes) and the alarms' clips not over yet, cut short (a first sight
        of the recording's own not taken yet among them); say it stopped in the status file, let the grabber go."""
        self.check_sighting()  # (a first sight of its own not taken yet: its clip, cut short with the others)
        self.check_clips(self.clock(), cut_short=True)
        self.flush(timeout)
        self._stop.set()
        self.jobs.put(None)
        self._saver.join(timeout=5)
        self.write_status(stopped=True)
        if hasattr(self.grab, "close"):
            self.grab.close()
        self._say("recorder: stopped; " + self.summary())

    # --- what it says ---

    def status(self, stopped: bool = False) -> dict:
        """What the status file says: whether the game shows, what the ring holds, the rate and cost since the last
        status (frames a second; ms a frame from the first look to the JPEG; the process's CPU a frame, and its share
        of a core, everything counted), the saves, whether it looks for the Lie Detector itself (`looking`)."""
        now = self.clock()
        cpu, wall = self.cpu(), time.monotonic()
        if wall - self._wall >= 1.0 or (stopped and wall > self._wall):  # (else the last's rate)
            frames, d_cpu, d_wall = len(self._costs), cpu - self._cpu, wall - self._wall
            self._rate = {"fps": round(frames / d_wall, 2),
                          "ms_a_frame": round(1000 * sum(self._costs) / frames, 2) if frames else None,
                          "cpu_ms_a_frame": round(1000 * d_cpu / frames, 2) if frames else None,
                          "core_share": round(d_cpu / d_wall, 4)}
            self._costs, self._cpu, self._wall = [], cpu, wall
        return {"pid": os.getpid(), "started": day_time(self.started), "updated": now, "updated_at": day_time(now),
                "stopped": stopped, "showing": self.state == "", "why": self.state,
                "kept_s": round(self.ring.span(), 1), "frames": self.ring.frames, "bytes": self.ring.bytes,
                "trimmed": self.ring.trimmed,
                "gaps_s": {k: round(v / self.fps, 1) for k, v in self.ring.gaps().items()},
                **self._rate, "saves": self.saves, "last_save": self.last_save,
                # (what it still has to write)
                "pending_clips": len(self.pending_clips), "saves_waiting": self.jobs.unfinished_tasks,
                "max_bytes": self.ring.max_bytes, "seconds": self.ring.seconds, "fps_asked": self.fps,
                # (whether it looks for the Lie Detector itself, `look`: no key player up, or a cycle it follows on)
                "source": self.source, "looking": self.looking and not stopped,
                **(self.extra() if self.extra is not None else {})}

    def write_status(self, stopped: bool = False) -> None:
        """The status file, put in place whole. Windows refuses to replace a file another program has open, as
        `save-recent --status` has it for a moment (seen on 2026-10-24: the status saying it stopped was lost so): tried
        again STATUS_TRIES times STATUS_RETRY_S apart."""
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.status(stopped), indent=1), encoding="utf-8")
            for n in range(STATUS_TRIES):
                try:
                    os.replace(tmp, self.status_path)
                    return
                except PermissionError:
                    if n == STATUS_TRIES - 1:
                        raise
                    time.sleep(STATUS_RETRY_S)
        except OSError as e:  # (the disk full: the recording goes on)
            self._say(f"recorder: couldn't write its status ({e})")

    def summary(self) -> str:
        r = self._rate
        rate = "" if r["fps"] is None else (
            f"; {r['fps']:.1f} frames a second" + (f", {r['ms_a_frame']:.1f} ms a frame, CPU {r['cpu_ms_a_frame']:.1f} "
                                                   f"ms a frame" if r["ms_a_frame"] else "")
            + f", {r['core_share']:.3f} of a core")
        gaps = ", ".join(f"{k} {v / self.fps:.0f} s" for k, v in self.ring.gaps().items())
        return (f"kept {self.ring.span():.0f} s: {self.ring.frames} frames ({self.ring.bytes / 1024 ** 2:.0f} MB)"
                + (f", gaps: {gaps}" if gaps else "") + rate + f"; saves {self.saves}")

    def _say(self, msg: str) -> None:
        try:
            self.log(f"{time.strftime('%H:%M:%S')} {msg}")
        except Exception:
            pass  # a log that can't be written stops nothing


# --- a saved part ---------------------------------------------------------------------------------------------------

NO_KEY = "no whole frame"  # a gap's why: a difference whose chain's whole frame the part doesn't have


def write_part(folder: Path, items: list[Item], info: dict, fps: float = FPS, png: bool = False,
               encoders: int = ENCODERS, priority: int = WRITER_PRIORITY) -> dict:
    """Write moments into `folder` (made here; raises if it's there already): the frames, as JPEG (or `png`), on
    `encoders` threads below normal priority, a chain at a time each (a whole frame and its differences: `chains`,
    `decode`), a batch of chains at once; index.jsonl and summary.json (`info`'s fields first, then the counts: the
    module's notes). A difference with no whole frame before it in `items` is a gap (NO_KEY). Returns the summary."""
    folder.mkdir(parents=True)
    groups = chains(items)
    lost = {id(it) for group in groups if not group[0].key for it in group}
    t0 = items[0].t if items else 0.0
    lines, gaps, run = [], Counter(), None
    names: dict[int, str] = {}  # a frame's file, by id(item)
    sources = Counter()
    shape, covered = None, 0
    for it in items:
        t = round(it.t - t0, 3)
        if it.data is None or id(it) in lost:
            why = it.why if it.data is None else NO_KEY
            gaps[why] += 1
            if run is not None and run["gap"] == why:
                run["until"], run["ticks"] = t, run["ticks"] + 1
            else:
                run = {"gap": why, "t": t, "until": t, "ticks": 1}
                lines.append(run)
            continue
        run = None
        name = names[id(it)] = f"{len(names):05d}.{'png' if png else 'jpg'}"
        line = {"i": len(names) - 1, "file": name, "t": t, "at": clock_time(it.t)}
        if it.seq is not None:
            line.update(seq=it.seq, run=it.run)
        if it.covered:  # other programs' windows over part of the game: their boxes, and the share they covered
            line["covered"] = round(it.covered, 3)
            line["over"] = [list(box) for box in it.over]
            covered += 1
        lines.append(line)
        sources["perception service" if it.rgb else "grabbed"] += 1
        shape = it.size

    def encoded(group: list[Item]) -> list[bytes]:
        return [encode(px, png) for _, px in decode(group)]
    size = 0
    groups = [g for g in groups if g[0].key]
    # Chains a batch: about 4 frames a thread (16 whole frames, as before chains), at least a chain a thread.
    per = max(encoders, 4 * encoders // max(1, round(sum(map(len, groups)) / max(1, len(groups)))))
    with ThreadPoolExecutor(encoders, "rolling-writer", low_priority, (priority,)) as pool:
        for k in range(0, len(groups), per):  # (a batch at a time: the frames' pixels aren't all out at once)
            batch = groups[k:k + per]
            for group, datas in zip(batch, pool.map(encoded, batch)):
                for it, data in zip(group, datas):
                    (folder / names[id(it)]).write_bytes(data)
                    size += len(data)
    (folder / INDEX).write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    summary = {**info, "from": day_time(t0) if items else None, "to": day_time(items[-1].t) if items else None,
               "seconds": round(items[-1].t - t0 + 1 / fps, 1) if items else 0.0, "ticks": len(items),
               "frames": len(names), "part_covered_frames": covered, "bytes": size,
               "gaps": {why: round(n / fps, 1) for why, n in gaps.items()},
               "fps": fps, "format": "png" if png else "jpeg", "jpeg_quality": None if png else JPEG_QUALITY,
               "window": None if shape is None else list(shape), "sources": dict(sources)}
    (folder / SUMMARY).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


# A part written apart (`write_part_apart`) takes this long at most: 300 s of frames took 24-31 s written in the
# perception service (the numbers review of 2026-10-26), its process's start about 1 s more.
APART_TIMEOUT_S = 600.0
IDLE_CLASS = 0x40  # Windows' IDLE_PRIORITY_CLASS
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW


def write_part_apart(folder: Path, items: list[Item], info: dict, fps: float = FPS, png: bool = False,
                     encoders: int = ENCODERS, log: Callable[[str], None] = print) -> dict:
    """write_part in a process of its own (`python -m gamelab.control.partwriter`, below normal priority, or Idle if
    this process is), the moments handed down its stdin (pickled, the frames' compressed
    bytes as they are) and the summary back on its stdout: the perception service's saves, so that none shares its
    Python lock with the frame loop. Written in the service itself, a save of 120 s during a hunt replayed made the
    frame loop's steps wait 18-21 ms (median) against 1-2 outside it, 8.4-9.7 frames a second against 13.0-14.3, the
    writers at the lowest thread priority or at normal alike; written apart, 3-4 ms, 9.6-10.7 frames a second (the
    rest the CPU's: the replay keeps both processes to 12 CPUs) (D:/MapleHelper-scratch/pconst/finish/replay: s_p*,
    d_in4-5, d_apart4-5, the machine 16-32% busy). If the process can't be started or fails, written here instead (a
    folder it left half written moved aside first, `<name>.failed-<time>`), said in `log`."""
    import pickle
    import subprocess
    flags = 0
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.GetPriorityClass.argtypes = (ctypes.c_void_p,)
        flags = NO_WINDOW | (IDLE_CLASS if k.GetPriorityClass(k.GetCurrentProcess()) == IDLE_CLASS else BELOW_NORMAL)
    began = time.monotonic()
    proc = None
    try:
        proc = subprocess.Popen([sys.executable, "-m", "gamelab.control.partwriter"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=str(paths.REPO),
                                creationflags=flags)
        pickle.dump({"folder": str(folder), "info": info, "fps": fps, "png": png, "encoders": encoders,
                     "n": len(items)}, proc.stdin, protocol=5)
        for it in items:  # (a frame's bytes go down the pipe as they are: pickle writes a big one straight out)
            pickle.dump((it.t, it.data, it.why, it.size, it.key, it.rgb, it.seq, it.run, it.covered, it.over),
                        proc.stdin, protocol=5)
        proc.stdin.close()
        out, _ = proc.communicate(timeout=max(1.0, APART_TIMEOUT_S - (time.monotonic() - began)))
        answer = json.loads(out.decode("utf-8").strip().splitlines()[-1])
        if "summary" not in answer:
            raise RuntimeError(answer.get("error", "no summary"))
        return answer["summary"]
    except Exception as e:  # (it couldn't start, it failed, the pipe broke, it took too long)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(10)
        log(f"recorder: a part written apart failed ({type(e).__name__}: {e}): written here instead: {folder}")
        if folder.exists():
            folder.rename(folder.with_name(f"{folder.name}.failed-{time.strftime('%H%M%S')}"))
        return write_part(folder, items, info, fps, png, encoders)


def low_priority(priority: int = WRITER_PRIORITY) -> None:
    """The calling thread at `priority` (Windows' thread priority; elsewhere nothing): a save's saver and writers, in
    the perception service beside its frame loop."""
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentThread.restype = ctypes.c_void_p
        k.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
        k.SetThreadPriority(k.GetCurrentThread(), priority)


def new_folder(root: Path, name: str = "") -> Path:
    """A folder in `root` that isn't there yet, named for now, then `name` (a number after it if one is named so
    already). write_part makes it (the saves are written one at a time)."""
    base = time.strftime(STAMP) + (f"-{name}" if name else "")
    for n in range(1, 100):
        folder = root / (base if n == 1 else f"{base}-{n}")
        if not folder.exists():
            return folder
    raise OSError(f"no free folder name for {base} in {root}")


def safe_name(name) -> str:
    """A request's name as a folder name's end: letters, digits, - and _ (others become -), 40 at most."""
    return "" if not name else NAME_CHARS.sub("-", str(name)).strip("-")[:40]


def stamp_time(name: str) -> float | None:
    """When a folder named STAMP[-...] was named (time.time's clock), or None."""
    try:
        return time.mktime(time.strptime(name[:15], STAMP))
    except ValueError:
        return None


def clock_time(t: float) -> str:
    """HH:MM:SS.mmm."""
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


def day_time(t: float) -> str:
    """YYYY-mm-dd HH:MM:SS.mmm."""
    return time.strftime("%Y-%m-%d ", time.localtime(t)) + clock_time(t)


# --- the command line's side: asking the running recorder ------------------------------------------------------------

class NotRunning(RuntimeError):
    """No recorder is running, or it isn't reading its inbox."""


def read_status(box: Path | None = None) -> dict | None:
    """The recorder's status file, or None if there's none (or it can't be read)."""
    try:
        return json.loads((Path(box or paths.RECORDER) / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def running(box: Path | None = None, now: float | None = None) -> dict | None:
    """The running recorder's status: None if its file is missing, says it stopped, or is older than STATUS_STALE_S."""
    st = read_status(box)
    now = time.time() if now is None else now
    if st is None or st.get("stopped") or now - st.get("updated", 0) > STATUS_STALE_S:
        return None
    return st


def ask(seconds: float = SECONDS, name: str | None = None, box: Path | None = None,
        taken_s: float = ASK_TAKEN_S, wait_s: float = ASK_WAIT_S, png: bool = False) -> dict:
    """Ask the running recorder to save its last `seconds` (the folder named for now and `name`; `png`: lossless), and
    wait for its answer: the `folder`, its `seconds`, `frames`, `bytes`, `gaps` and `window`; or `error`. Raises
    NotRunning if no recorder runs or none takes the request within `taken_s` (the request withdrawn)."""
    box = Path(box or paths.RECORDER)
    if running(box) is None:
        raise NotRunning(f"no recorder is running (its status file, {box / 'status.json'}, is missing, says it stopped "
                         f"or is older than {STATUS_STALE_S:g} s): the perception service records (`python -m gamelab "
                         "perceive`, not --no-record, from a checkout whose gamelab/lab is the player's)")
    inbox, outbox = box / "inbox", box / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    rid = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    request, answer = inbox / f"{rid}.json", outbox / f"{rid}.json"
    tmp = inbox / f"{rid}.tmp"
    tmp.write_text(json.dumps({"seconds": seconds, "name": name, "asked": time.time(), "png": png}), encoding="utf-8")
    os.replace(tmp, request)
    start = time.monotonic()
    while True:
        if answer.exists():
            try:
                out = json.loads(answer.read_text(encoding="utf-8"))
            except (OSError, ValueError):  # (written as it was read: it's put there whole, by a rename)
                time.sleep(0.05)
                continue
            answer.unlink(missing_ok=True)
            return out
        waited = time.monotonic() - start
        if waited > taken_s and request.exists():
            try:
                request.unlink()
            except FileNotFoundError:  # taken just now
                continue
            raise NotRunning(f"the recorder didn't take the request within {taken_s:g} s (stopped, or stuck?): see "
                             f"`python -m gamelab save-recent --status`")
        if waited > wait_s:
            raise RuntimeError(f"the recorder took the request but hasn't answered within {wait_s:g} s: its log says "
                               "why (the save may still be written)")
        time.sleep(0.05)


def status_lines(box: Path | None = None, now: float | None = None) -> list[str]:
    """What `save-recent --status` prints."""
    st = read_status(box)
    if st is None:
        return [f"no recorder status in {Path(box or paths.RECORDER)}: it hasn't run here"]
    now = time.time() if now is None else now
    age = now - st.get("updated", 0)
    head = ("stopped" if st.get("stopped") else f"not running (its status is {age:.0f} s old)"
            if age > STATUS_STALE_S else "running")
    gaps = ", ".join(f"{k} {v:g} s" for k, v in st.get("gaps_s", {}).items()) or "none"
    lines = [f"recorder {head}: pid {st.get('pid')}, started {st.get('started')}, status of {st.get('updated_at')}",
             f"  its frames: {st.get('source', 'its own grabs (mss)')}, {st.get('fps_asked', FPS):g} a second asked"
             + (f"; dropped {st['dropped']} (its queue full), late {st.get('late', 0)}, covered "
                f"{st.get('covered', 0)}; its own grabs {st.get('own_moments', 0)} ({st.get('floor_moments', 0)} for "
                f"the floor, the frame loop too slow: taken {st.get('floor_times', 0)} times"
                + ("; now" if st.get("floor") else "") + ")" if "dropped" in st else ""),
             f"  the game {'on screen: recording' if st.get('showing') else 'not recording: ' + str(st.get('why'))}",
             f"  kept {st.get('kept_s', 0):g} s of the last {st.get('seconds', SECONDS):g}: {st.get('frames', 0)} "
             f"frames ({st.get('bytes', 0) / 1024 ** 2:.0f} MB of {st.get('max_bytes', MAX_BYTES) / 1024 ** 2:.0f}); "
             f"gaps: {gaps}" + (f"; {st['trimmed']} frames gone early for the memory cap" if st.get("trimmed") else "")]
    if st.get("looking") and head == "running":  # (a service killed or crashed wrote no `stopped`: its last said so)
        lines.append("  it looks for the Lie Detector itself: no key player is up, or a cycle it follows goes on (for "
                     "its clips alone: no alarm raised, nothing sent)")
    if st.get("fps") is not None:
        lines.append(f"  {st['fps']:g} frames a second; " + (
            f"{st['ms_a_frame']:g} ms a frame (look, grab, look, JPEG), CPU {st['cpu_ms_a_frame']:g} ms a frame, "
            if st.get("ms_a_frame") else "") + f"{st['core_share']:.3f} of a core")
    lines.append(f"  saves: {st.get('saves', 0)}" + (f", the last {st['last_save']}" if st.get("last_save") else "")
                 + (f"; to write: {st.get('saves_waiting', 0)} saves, {st.get('pending_clips', 0)} alarms' clips"
                    if st.get("saves_waiting") or st.get("pending_clips") else ""))
    return lines
