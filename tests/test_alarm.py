"""Lie Detector auto-stop: spotting it, stopping the player, and refusing to run until cleared."""

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from gamelab.control import alarm, client
from gamelab.perception import framecheck, lie_detector
from gamelab.perception.lie_detector import LieDetectorSpotter
from gamelab.__main__ import LIE_DETECTOR_EXIT, main
from gamelab.control.player import (INPUT_CLOSED, LIE_DETECTOR_ERROR, RETREAT_CLOSED, Alarm, Player, Watchdog,
                                    _sleep_until)

FIXTURES = Path(__file__).parent / "fixtures"
REAL_PAGE = alarm.page  # (the real one, before conftest's refusal takes its place: `toasts` fakes what it starts)


def img(name):
    return np.asarray(Image.open(FIXTURES / name).convert("RGB"))


SCENE = img("game_scene.png")            # daffodils and other yellow scenery
WINDOW = img("lie_detector_window.png")  # the real Lie Detector countdown window (top part)
NEAR_MISS = img("near_miss.png")         # the key bindings window's orange CANCEL button


def scene_with_window():
    frame = np.zeros((700, 1100, 3), np.uint8)
    frame[:SCENE.shape[0], :SCENE.shape[1]] = SCENE
    frame[300:300 + WINDOW.shape[0], 600:600 + WINDOW.shape[1]] = WINDOW
    return frame


@pytest.fixture
def alarm_file(tmp_path, monkeypatch):
    from gamelab.control import player
    path = tmp_path / "ALARM.json"
    for mod in (alarm, client, player):
        monkeypatch.setattr(mod, "ALARM", path)
    return path


def test_spots_the_lie_detector_anywhere_on_screen():
    spotter = LieDetectorSpotter()
    assert spotter.seen(scene_with_window())
    assert spotter.score(WINDOW) > 0.95


def test_spots_the_mouse_mini_game_and_the_truth_booth():
    # The mini-game was only captured at half size: enlarge it back to the game's size.
    half = img("lie_detector_minigame_half.png")
    mini_game = np.asarray(Image.fromarray(half).resize((half.shape[1] * 2, half.shape[0] * 2), Image.BILINEAR))
    spotter = LieDetectorSpotter()
    assert spotter.scores(mini_game)["mini-game"] >= 1
    assert spotter.seen(mini_game)
    assert spotter.scores(img("lie_detector/2026-10-18_204759_truth_booth.png"))["truth booth"] >= 1
    # the clock alone is every timed map's: the Truth Booth is the clock and the Maple Administrator under it
    assert spotter.scores(img("truth_booth_timer.png"))["truth booth"] < 1


# <date>_<time>_<form>.png (.jpg: the rolling recorder's frames, as recorded), see its README
SEEN_IN_GAME = sorted((FIXTURES / "lie_detector").glob("*.png")) + sorted((FIXTURES / "lie_detector").glob("*.jpg"))
WITHOUT = sorted((FIXTURES / "lie_detector" / "without").glob("*.jpg"))  # the same scenes just before or after
TIMED = sorted((FIXTURES / "lie_detector" / "timed").glob("*.png"))  # maps with the game's clock, not the Truth Booth
FORMS = {"countdown": "countdown", "mini_game_notice": "mini-game notice", "mini_game": "mini-game",
         "quiz_warning": "quiz warning", "quiz": "quiz", "truth_booth": "truth booth"}


@pytest.mark.parametrize("png", SEEN_IN_GAME, ids=lambda p: p.stem)
def test_spots_every_lie_detector_seen_in_game(png):
    form = FORMS[png.stem.split("_", 2)[2]]
    assert LieDetectorSpotter().scores(img(png))[form] >= 1


@pytest.mark.parametrize("png", SEEN_IN_GAME, ids=lambda p: p.stem)
def test_spots_every_lie_detector_seen_in_game_at_the_game_s_own_size_too(png):
    # Since 2026-10-23 the game's window is 1366x768, pixel for pixel: the 1920x1080 screens shrunk to it.
    form = FORMS[png.stem.split("_", 2)[2]]
    native = np.asarray(Image.fromarray(img(png)).resize((1366, 768), Image.BOX))
    assert LieDetectorSpotter().scores(native)[form] >= 1


def test_the_lie_detectors_seen_in_game_are_all_there():
    assert len(SEEN_IN_GAME) >= 15 and len(WITHOUT) >= 4
    assert {FORMS[png.stem.split("_", 2)[2]] for png in SEEN_IN_GAME} == set(FORMS.values())


@pytest.mark.parametrize("png", SEEN_IN_GAME, ids=lambda p: p.stem)
def test_each_lie_detector_seen_in_game_is_seen_as_its_own_form(png):
    """The notice and the board share the portrait and the title (the notice's template scores the board 0.80 of
    its 0.9): each is told for what it is, as are the quiz's warning and the quiz."""
    scores = LieDetectorSpotter().scores(img(png))
    assert max(scores, key=scores.get) == FORMS[png.stem.split("_", 2)[2]]


@pytest.mark.parametrize("name, left", [
    ("lie_detector/2026-10-18_204759_truth_booth.png", 4 * 60 + 44),
    ("lie_detector/2026-11-03_000250_truth_booth.png", 4 * 60 + 27),
    ("lie_detector/timed/2026-10-31_235840_kerning_pq_first_stage.png", 29 * 60 + 59),
    ("lie_detector/2026-10-25_002828_quiz.jpg", None), ("game_scene.png", None)])
def test_the_clock_s_time_left_is_read_off_its_digits(name, left):
    """The Truth Booth's stay read off its clock (`clock_left`; the user, 2026-11-03: "When you enter the truth booth
    you can see how much count down it has"): 4:44 (1920x1080, the game's stretch), 4:27 (1366x768), the party
    quest's 29:59 (two minutes' digits), at both sizes; none with no clock, nor on a frame smaller than the game's."""
    spotter = LieDetectorSpotter()
    frame = img(name)
    assert spotter.clock_left(frame) == left
    if frame.shape[:2] == (1080, 1920):
        assert spotter.clock_left(native(frame)) == left


@pytest.mark.parametrize("png", TIMED, ids=lambda p: p.stem)
def test_a_timed_map_s_clock_is_not_the_truth_booth(png):
    """The game's "Time Left" clock shows on every map with a time limit, at the Truth Booth's place (2026-10-31 23:58,
    the Kerning party quest's first stage: the alarm raised as the Truth Booth, at 1.02 of the clock's threshold). The
    clock is seen there, at both sizes, and with no Maple Administrator under it the Truth Booth isn't, nor anything."""
    spotter = LieDetectorSpotter()
    clock, threshold = spotter.half["truth booth"]
    for frame in (img(png), native(img(png))):
        grey = spotter._halved(spotter._stretched(frame))
        assert cv2.matchTemplate(grey, clock, cv2.TM_CCOEFF_NORMED).max() >= threshold
        for scores in (spotter.scores(frame), spotter.near(frame)):
            assert scores["truth booth"] < 0.8 and max(scores.values()) < 0.8, scores


def test_the_lie_detectors_timed_maps_are_there():
    assert len(TIMED) >= 1


@pytest.mark.parametrize("frame", [SCENE, NEAR_MISS, np.zeros((540, 960, 3), np.uint8)])
def test_ignores_yellow_scenery_and_other_windows(frame):
    assert not LieDetectorSpotter().seen(frame)


@pytest.mark.parametrize("jpg", WITHOUT, ids=lambda p: p.stem)
def test_sees_nothing_in_the_same_scenes_just_before_the_notice_or_the_quiz_s_warning_or_after_the_quiz(jpg):
    scores = LieDetectorSpotter().scores(img(jpg))
    assert max(scores.values()) < 0.8, scores


def numpy_yellow(rgb):
    """lie_detector.yellow as it was: numpy's tests on int16 copies."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return ((r > 180) & (g > 140) & (b < 110) & (r - b > 110)).astype(np.float32)


def test_the_title_yellow_is_the_same_as_numpys_on_every_colour():
    g, b = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij")
    for r0 in range(0, 256, 16):
        picture = np.empty((16 * 256, 256, 3), np.uint8)
        picture[..., 0] = np.repeat(np.arange(r0, r0 + 16, dtype=np.uint8), 256)[:, None]
        picture[..., 1], picture[..., 2] = np.tile(g, (16, 1)), np.tile(b, (16, 1))
        new = lie_detector.yellow(picture)
        assert new.dtype == np.float32 and np.array_equal(new, numpy_yellow(picture))


def test_spotter_scores_are_the_same_as_with_numpys_yellow(monkeypatch):
    half = img("lie_detector_minigame_half.png")
    mini_game = np.asarray(Image.fromarray(half).resize((half.shape[1] * 2, half.shape[0] * 2), Image.BILINEAR))
    frames = [scene_with_window(), WINDOW, mini_game, img("truth_booth_timer.png"), SCENE, NEAR_MISS,
              np.zeros((540, 960, 3), np.uint8)]
    new = [LieDetectorSpotter().scores(f) for f in frames]
    monkeypatch.setattr(lie_detector, "yellow", numpy_yellow)
    old = LieDetectorSpotter()
    assert new == [old.scores(f) for f in frames]


def native(frame):
    """A 1920x1080 frame shrunk to the game's own 1366x768, as test_spots_every_lie_detector_seen_in_game_at_the_game_s_
    own_size_too shrinks it; a 1366x768 one as it is."""
    return frame if frame.shape[:2] == (768, 1366) else np.asarray(Image.fromarray(frame).resize((1366, 768), Image.BOX))


@pytest.mark.parametrize("png", SEEN_IN_GAME + WITHOUT + TIMED, ids=lambda p: p.stem)
def test_the_look_near_the_forms_places_scores_every_lie_detector_seen_in_game_as_the_whole_frame_does(png):
    """The watchdog's look (`near`): each form matched only around where it has always shown, on the pictures the
    whole frame's look matches, scores it as that look does where it's seen, at both sizes, and nothing higher."""
    spotter = LieDetectorSpotter()
    for frame in (img(png), native(img(png))):
        whole, near = spotter.scores(frame), spotter.near(frame)
        assert near.keys() == whole.keys() and all(near[f] <= whole[f] + 1e-4 for f in whole)
        if png.parent.name not in ("without", "timed"):
            form = FORMS[png.stem.split("_", 2)[2]]
            assert near[form] == pytest.approx(whole[form], abs=1e-4) and near[form] >= 1


@pytest.mark.parametrize("png", SEEN_IN_GAME + WITHOUT + TIMED, ids=lambda p: p.stem)
def test_its_windows_over_the_play_area_are_seen_at_their_places_and_nothing_else(png):
    """`over_play` (her place by the scene counted covered under them: localization.locate.Cover): the countdown's
    window, the mini-game's board and the quiz, at both sizes; the boxes that come before them (the mini-game's notice,
    the quiz's warning), the Truth Booth's timer and the scenes without them: none; another size: none."""
    form = None if png.parent.name in ("without", "timed") else FORMS[png.stem.split("_", 2)[2]]
    want = form if form in lie_detector.OVER_PLAY else None
    spotter = LieDetectorSpotter()
    for frame in (img(png), native(img(png))):
        assert spotter.over_play(frame) == want
    assert spotter.over_play(np.asarray(Image.fromarray(img(png)).resize((1600, 900), Image.BOX))) is None


CLEAN = "lie_detector/without/2026-10-25_005500_before_the_notice.jpg"  # 1366x768, its capture anchors in place


def test_the_spotter_s_kept_pictures_change_no_score():
    """Its stretched frame, its half and its grey are kept from look to look (8 MB of fresh memory a look before, page
    faults the kernel zeroes): a frame's scores are those of a spotter that never looked, whatever size came before."""
    countdown = img("lie_detector/2026-10-19_004720_countdown.png")
    frames = [img(CLEAN), countdown, native(countdown), SCENE, img("lie_detector/2026-10-25_002828_quiz.jpg")]
    spotter = LieDetectorSpotter()
    for frame in frames + frames[::-1]:
        assert spotter.scores(frame) == LieDetectorSpotter().scores(frame)
        assert spotter.near(frame) == LieDetectorSpotter().near(frame)


def pasted(png: str, form: str, to: tuple[int, int], place: int = 0) -> np.ndarray:
    """A clean scene of the game's own size (its capture anchors in place) with `form`'s window, cut around its place
    (the `place`-th of its PLACES) from a saved Lie Detector screen brought to that size (`native`), pasted at `to` (x,
    y, game px): a form somewhere it has never shown."""
    scene = img(CLEAN).copy()
    k = lie_detector.TEMPLATE_FRAME[0] / lie_detector.NATIVE_FRAME[0]
    x, y = lie_detector.PLACES[form][place]
    if form == "countdown":
        h, w = LieDetectorSpotter().template.shape
    else:
        h, w = (2 * n for n in LieDetectorSpotter().half[form][0].shape)
    x0, y0, x1, y1 = (round(v / k) for v in (x - 8, y - 8, x + w + 8, y + h + 8))
    cut = native(img(f"lie_detector/{png}"))[y0:y1, x0:x1]
    scene[to[1]:to[1] + cut.shape[0], to[0]:to[0] + cut.shape[1]] = cut
    return scene


def drawn_off(frame: np.ndarray, dx: int = -18, dy: int = -85) -> np.ndarray:
    """A 1366x768 frame as the game drawing its picture off its client shows it (2026-10-25 23:40: 18 px left and 85
    up, black where nothing is drawn)."""
    out = np.zeros_like(frame)
    out[:frame.shape[0] + dy, :frame.shape[1] + dx] = frame[-dy:, -dx:]
    return out


def watching(tmp_path, frames, spotter=None) -> tuple[Watchdog, int]:
    """A Watchdog on `frames` in turn, looked with until its alarm: (it, how many looks that took)."""
    frames = iter(frames)
    flag = threading.Event()
    dog = Watchdog("MapleStory", flag, spotter=spotter or LieDetectorSpotter(), grab=lambda: next(frames),
                   on_alarm=lambda f: None, folder=tmp_path, log=lambda m: None)
    looks = 0
    while not flag.is_set():
        dog.tick(looks * 0.25)
        looks += 1
    dog.recording.finish("stopped")
    return dog, looks


@pytest.mark.parametrize("png, form, to", [("2026-10-19_004720_countdown.png", "countdown", (200, 480)),
                                           ("2026-10-19_015828_mini_game_notice.png", "mini-game notice", (140, 210))])
def test_a_lie_detector_somewhere_it_never_showed_is_seen_by_the_watchdog_s_whole_frame_look(tmp_path, png, form, to):
    """The look near the forms' places doesn't see a form elsewhere; the whole frame's, every WHOLE_EVERY-th look, does:
    the alarm within that many looks of its first showing (2 s at 4 a second)."""
    frame = pasted(png, form, to)
    spotter = LieDetectorSpotter()
    assert spotter.scores(frame)[form] >= 1 and max(spotter.near(frame).values()) < 1
    assert not framecheck.anchors_off(frame)  # (the picture in its place: `near` is what most looks ask)
    dog, looks = watching(tmp_path, [img(CLEAN)] + [frame] * 20)  # (the first look, of the whole frame, sees none)
    assert looks == 1 + lie_detector.WHOLE_EVERY and dog.form == form  # seen at its 8th look, the 9th in all


@pytest.mark.parametrize("png, form", [("2026-10-25_002828_quiz.jpg", "quiz"),
                                       ("2026-10-25_002758_quiz_warning.jpg", "quiz warning"),
                                       ("2026-10-25_005501_mini_game_notice.jpg", "mini-game notice")])
def test_a_lie_detector_on_a_picture_drawn_off_the_client_is_seen_at_its_first_look(tmp_path, png, form):
    """The game drawing its picture off its client moves every form off its places, where `near` looks: such a frame
    (neither capture anchor in its place) is looked at whole, so the form is seen at the first look of it."""
    frame = drawn_off(img(f"lie_detector/{png}"))
    spotter = LieDetectorSpotter()
    assert spotter.scores(frame)[form] >= 1 and max(spotter.near(frame).values()) < 1
    assert framecheck.anchors_off(frame) and not framecheck.anchors_off(img(f"lie_detector/{png}"))
    dog, looks = watching(tmp_path, [img(CLEAN)] * 3 + [frame] * 20)
    assert looks == 4 and dog.form == form


def test_the_watchdog_looks_at_the_whole_frame_every_whole_every_th_look_and_in_a_cycle_and_off_the_places(tmp_path):
    class Spy:
        def __init__(self):
            self.calls, self.up = [], False

        def scores(self, frame):
            self.calls.append("whole")
            return {"countdown": 1.5 if self.up else 0.1}

        def near(self, frame):
            self.calls.append("near")
            return {"countdown": 1.5 if self.up else 0.1}

    spy, clean = Spy(), img(CLEAN)
    shown = {"frame": clean}
    dog = Watchdog("MapleStory", threading.Event(), spotter=spy, grab=lambda: shown["frame"], on_alarm=lambda f: None,
                   folder=tmp_path, log=lambda m: None)
    looks = iter(range(100))

    def look(n: int, frame) -> list[str]:
        spy.calls.clear()
        shown["frame"] = frame
        for _ in range(n):
            dog.tick(next(looks) * 0.25)
        return spy.calls

    assert look(17, clean) == (["whole"] + ["near"] * 7) * 2 + ["whole"]  # (looks 1-17)
    import cv2
    assert look(2, cv2.resize(clean, lie_detector.TEMPLATE_FRAME)) == ["whole"] * 2  # (no anchors at another size)
    assert look(1, SCENE) == ["whole"]
    assert look(2, drawn_off(clean)) == ["whole"] * 2  # (its picture off the client: neither anchor in its place)
    minimap_closed = clean.copy()
    minimap_closed[:30, :100] = 0  # (one anchor is enough: the HUD's border in its place)
    assert look(2, minimap_closed) == ["near"] * 2  # (looks 23 and 24)
    assert look(2, clean) == ["whole", "near"]
    dog.anchors_off = lambda frame: 1 / 0  # (a check that fails: the whole frame)
    assert look(1, clean) == ["whole"]
    dog.anchors_off = framecheck.anchors_off
    spy.up = True
    assert look(4, clean) == ["near", "whole", "whole", "whole"] and dog.cycle_t0 is not None  # in a cycle: whole
    dog.recording.finish("stopped")


def test_watchdog_grabs_the_game_as_an_rgb_picture_of_its_own(monkeypatch):
    from gamelab.control import player as player_mod
    rng = np.random.default_rng(0)
    bgra = rng.integers(0, 256, (1080, 1920, 4), np.uint8)
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1920, "height": 1080})
    on_top = {"game": True}
    monkeypatch.setattr(player_mod.window, "shows", lambda hwnd, area: on_top["game"])

    class Screen:
        def grab(self, box):
            return bgra

    dog = Watchdog("MapleStory", threading.Event(), spotter=object())
    frame = dog._grab(Screen())
    assert frame.flags.c_contiguous and np.array_equal(frame, bgra[:, :, 2::-1])
    # Another window over some of the game: what's on top is still handed over (checked for the Lie Detector,
    # which may show round it), said to be covered.
    on_top["game"] = False
    frame, why = dog._grab(Screen())
    assert why == "covered" and np.array_equal(frame, bgra[:, :, 2::-1])


@pytest.mark.parametrize("size", [(3840, 2160), (1600, 900)])
def test_watchdog_brings_a_client_of_another_size_to_the_templates_size_and_sees_the_lie_detector_there(monkeypatch,
                                                                                                       size):
    """The game full screen at 3840x2160 (Alt+Enter twice puts it there on purpose: control.window_size), or resized:
    grabbed as it was, no saved Lie Detector screen was seen at such a size (0.53-0.78 of the thresholds), and nothing
    raised the alarm. Brought to 1920x1080 (lie_detector.to_template) it's seen; the game's own size and 1920x1080 are
    handed over as they are."""
    import cv2

    from gamelab.control import player as player_mod
    quiz = img("lie_detector/2026-10-25_002828_quiz.jpg")
    shown = cv2.resize(quiz, size, interpolation=cv2.INTER_LINEAR)
    area = {"left": 0, "top": 0, "width": size[0], "height": size[1]}
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "minimized", lambda hwnd: False)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: dict(area))
    monkeypatch.setattr(player_mod.window, "shows", lambda hwnd, area: True)

    class Screen:
        def grab(self, box):
            return cv2.cvtColor(shown, cv2.COLOR_RGB2BGRA)

    spotter = LieDetectorSpotter()
    assert max(spotter.scores(shown).values()) < 1  # (as it was grabbed before)
    dog = Watchdog("MapleStory", threading.Event(), spotter=spotter)
    frame = dog._grab(Screen())
    assert frame.shape == (1080, 1920, 3) and spotter.seen(frame)
    shown = quiz  # (1366x768: as it is, the spotter stretching it itself)
    area.update(width=1366, height=768)
    assert dog._grab(Screen()).shape == (768, 1366, 3)


def test_watchdog_says_why_it_has_no_picture_the_game_minimized_or_gone(monkeypatch):
    # Minimized, the game's client area isn't 0 x 0 (432x54 on 2026-10-24): Windows is asked.
    from gamelab.control import player as player_mod
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "minimized", lambda hwnd: True)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: {"left": -32000, "top": -32000, "width": 432,
                                                                        "height": 54})
    dog = Watchdog("MapleStory", threading.Event(), spotter=object())
    assert dog._grab(None) == "minimized"

    def no_game(title):
        raise RuntimeError("no window titled 'MapleStory'")

    monkeypatch.setattr(player_mod.window, "find_game", no_game)
    assert dog._grab(None) == "no window"


def test_watchdog_sets_the_alarm_first_then_reports_once(tmp_path):
    frames = iter([SCENE, SCENE, scene_with_window(), scene_with_window(), SCENE])
    flag, reports, said = threading.Event(), [], []
    dog = Watchdog("MapleStory", flag, grab=lambda: next(frames), on_alarm=lambda frame: reports.append(flag.is_set()),
                   folder=tmp_path, log=said.append)
    for t in range(5):
        dog.tick(t * 0.25)
    assert flag.is_set() and reports == [True]  # the alarm was already up when it reported, and once a cycle
    assert dog.recording is not None and dog.recording.grabs == 3  # and the watchdog goes on, recording it
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)


@pytest.mark.parametrize("before, seen, form, title, window", [
    ("2026-10-25_005500_before_the_notice", "2026-10-25_005501_mini_game_notice.jpg", "mini-game notice",
     "MapleStory Lie Detector mini-game in 10 s", 9.0),
    ("2026-10-25_002757_before_the_quiz_warning", "2026-10-25_002758_quiz_warning.jpg", "quiz warning",
     "MapleStory image quiz in 30 s", 27.0),
    ("2026-10-25_002757_before_the_quiz_warning", "2026-10-25_002828_quiz.jpg", "quiz",
     "MapleStory image quiz on screen", 0.0)])
def test_the_notice_and_the_quiz_raise_the_alarm_named_for_what_was_seen(alarm_file, monkeypatch, tmp_path, before,
                                                                         seen, form, title, window):
    """On 2026-10-24 and 25 the alarm went off at the mini-game's board, 10 s after its notice, and not at all for the
    image quiz (30 s of warning, then 10 s to answer): the hunt went on through both. Now the first of them seen is
    the alarm, as the board is: input stopped, paged by name, the cycle recorded; and her retreat's window by it
    (decision 1: the notice's 9 s, the quiz's warning's 27, none for the quiz itself), in the alarm file (`seen_first`,
    `retreat_s`), with 2 s of frames before it (8 looks of the scene), so how long it has been up is known."""
    pages, said = [], []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append(title))
    frames = iter([img(f"lie_detector/without/{before}.jpg")] * 8 + [img(f"lie_detector/{seen}")] * 2)
    flag = threading.Event()
    dog = Watchdog("MapleStory", flag, grab=lambda: next(frames), folder=tmp_path / "lie_detector", log=said.append)
    for look in range(8):
        dog.tick(look * 0.25)
    assert not flag.is_set() and not alarm_file.exists()
    dog.tick(2.0)
    info = json.loads(alarm_file.read_text())
    assert flag.is_set() and info["reason"] == "lie_detector" and info["form"] == form and pages == [title]
    assert info["seen_first"] == form and info["retreat_s"] == window and info["forms"] == [form]
    assert any(m.startswith(f"LIE DETECTOR seen ({form}): input stopped") for m in said)
    dog.tick(2.25)
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10) and dog.recording.forms[form]["frames"] == 2
    Path(info["screenshot"]).unlink()


@pytest.mark.parametrize("seen, form, seen_first, window", [
    ("2026-10-25_005510_mini_game.png", "mini-game", "mini-game", 0.0),
    ("2026-10-19_004720_countdown.png", "countdown", "countdown", 0.0),
    ("2026-11-03_000250_truth_booth.png", "truth booth", "truth booth", 0.0),
    ("box/2026-10-26_002508_countdown_box.png", "countdown", "countdown box", 14.0),
    ("2026-10-19_015828_mini_game_notice.png", "mini-game notice", "mini-game notice", 9.0),
    ("2026-10-21_012504_mini_game_notice.png", "mini-game notice", "mini-game notice", 9.0)])
def test_the_alarm_names_the_form_seen_first_and_her_window(alarm_file, monkeypatch, tmp_path, seen, form, seen_first,
                                                            window):
    """Her retreat's window goes by the form seen first (decision 1, alarm.retreat_window_s): a test seen first (the
    board, the Violetta countdown's window, the Truth Booth) gives none, and the countdown's box, its yellow title at
    the right, 15 s before its window, gives 14 s. The spotter names both the box and the window "countdown" (the
    alarm's `form`); the watchdog tells them apart by where the title shows (`seen_first`). Paged by what was seen
    first: the box as its own form (owner question 39). The mini-game's notice at 1920x1080 (the game full screen, or
    a client brought to that size), whose portrait and title the board's template matches at 1 or more there: its 9 s,
    open at its own sighting and the look after (the review of C18: closed by them, she had no retreat at that size),
    and the notice alone in the alarm's `forms` (the second review of C18: the board was there from its first look, a
    test seen for whoever reads the file)."""
    pages, said = [], []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append(title))
    frames = iter([img(CLEAN)] * 8 + [img(f"lie_detector/{seen}")] * 2)
    flag = Alarm()
    dog = Watchdog("MapleStory", flag, grab=lambda: next(frames), folder=tmp_path / "lie_detector", log=said.append)
    for look in range(10):  # (the sighting's look and the cycle's next, of the whole frame)
        dog.tick(look * 0.25)
    info = json.loads(alarm_file.read_text())
    assert flag.is_set() and (info["form"], info["seen_first"], info["retreat_s"]) == (form, seen_first, window)
    assert info["forms"] == [form] and dog.cycle_forms == {form}
    assert (dog.seen_first, dog.retreat_s, flag.seen_first) == (seen_first, window, seen_first)
    assert pages == ["MapleStory Lie Detector in 15 s" if seen_first == "countdown box" else
                     alarm.PAGED.get(form, alarm.PAGE)[0]]
    left, why = flag.retreat_left()
    if window:  # (a warning: her window open, its test's look still to come)
        assert window - 0.5 < left <= window and not flag.closed.is_set()
        assert any(f"for {window:g} s, the {seen_first} seen first" in m for m in said)
        assert not any("the Lie Detector's test is on screen (" in m for m in said) and flag.why is None
    else:  # (a test seen first: none, and her window closed by the same look)
        assert left == 0 and flag.closed.is_set() and f"the {form} is on screen" in why
        assert any("nothing at all: the " in m and "was seen first: no retreat" in m for m in said)
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)
    Path(info["screenshot"]).unlink()


def test_a_sighting_without_2_s_of_frames_before_it_gives_her_no_window(alarm_file, monkeypatch, tmp_path):
    """A warning seen with less than 2 s of the game's frames before it (the player just started, the game gone or
    minimized until then) may have been up for any part of its lead: no window (owner question 37, fail closed). With
    the frames, the same notice gives its 9 s."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    notice = img("lie_detector/2026-10-25_005501_mini_game_notice.jpg")
    for i, (before, window) in enumerate((([], 0.0), (["minimized"] * 10 + [img(CLEAN)] * 7, 0.0),
                                          ([img(CLEAN)] * 8, 9.0))):
        frames = iter(before + [notice])
        flag = Alarm()
        dog = Watchdog("MapleStory", flag, grab=lambda: next(frames), folder=tmp_path / f"lie_detector{i}",
                       log=lambda m: None)
        for look in range(len(before) + 1):
            dog.tick(look * 0.25)
        info = json.loads(alarm_file.read_text())
        assert flag.is_set() and info["seen_first"] == "mini-game notice" and info["retreat_s"] == window, before
        assert dog.timed(len(before) * 0.25) is (window > 0)
        assert (flag.retreat_left()[0] > 0) is (window > 0)
        dog.recording.finish("stopped")
        assert dog.recording.join(timeout=10)
        Path(info["screenshot"]).unlink()
        alarm_file.unlink()


def _window_after(folder, alarm_file, before: list, seen, step: float = 0.25, times=None,
                  form: str = "mini-game notice") -> float:
    """Her window (the alarm file's `retreat_s`) from a new watchdog's sighting of `form` (by default the mini-game's
    notice) on `seen` (a frame, or a frame and why: "covered"), after the looks `before` it, a look every `step` s (or
    at `times`, the sighting's last); its recording ended, its screenshot and the alarm file gone."""
    frames = iter(before + [seen])
    flag = Alarm()
    dog = Watchdog("MapleStory", flag, grab=lambda: next(frames), folder=folder, log=lambda m: None)
    for t in times if times is not None else [look * step for look in range(len(before) + 1)]:
        dog.tick(t)
    info = json.loads(alarm_file.read_text())
    assert flag.is_set() and info["seen_first"] == form
    assert (flag.retreat_left()[0] > 0) is (info["retreat_s"] > 0)
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)
    Path(info["screenshot"]).unlink()
    alarm_file.unlink()
    return info["retreat_s"]


def test_a_window_over_the_game_breaks_the_run_of_frames_her_window_counts_on(alarm_file, monkeypatch, tmp_path):
    """A look with another window over some of the game (`covered`: its frame is whatever is on top) can't see a warning
    under that window: like a look without a frame, it breaks the run of the game's own frames `timed` counts on (owner
    question 37). A notice seen as such a window goes, after 10 s of covered looks, gets no window, not its 9 s counted
    from that late sighting (the review of C18: it got them); nor does one seen on a covered look. 8 looks of the game
    after the last covered one: the notice's 9 s again."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    notice = img("lie_detector/2026-10-25_005501_mini_game_notice.jpg")
    clean, covered = img(CLEAN), (img(CLEAN), "covered")
    for i, (before, seen, window) in enumerate((([covered] * 40, notice, 0.0),
                                                ([clean] * 8 + [covered] + [clean] * 7, notice, 0.0),
                                                ([clean] * 8 + [covered] + [clean] * 8, notice, 9.0),
                                                ([clean] * 8, (notice, "covered"), 0.0))):
        assert _window_after(tmp_path / f"lie_detector{i}", alarm_file, before, seen) == window, i


def test_her_window_counts_on_looks_as_well_as_seconds(alarm_file, monkeypatch, tmp_path):
    """The run of the game's frames before a sighting is counted in looks as well as seconds: looks slower than
    `interval` (the PC busy; 0.5 s apart here, RUN_GAP looks' time, the most a run has between two) have 2 s of frames
    with too few looks for one of the whole frame among them, the only look that sees the quiz's warning off its places
    (lie_detector.WHOLE_EVERY; the review of C18). 4 looks over 2 s, or 7 over 3.5 s, before the notice: no window; 8:
    its 9 s. Looks further apart than that make no run at all, each starting it again: 8 looks 1 s apart give none (the
    second review of C18: they gave the notice 9 s, though it may have been up a second when it was seen)."""
    from gamelab.control.player import RUN_GAP
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    notice = img("lie_detector/2026-10-25_005501_mini_game_notice.jpg")
    assert RUN_GAP * 0.25 == 0.5
    for i, (looks, step, window) in enumerate(((4, 0.5, 0.0), (7, 0.5, 0.0), (8, 0.5, 9.0), (8, 1.0, 0.0))):
        before = [img(CLEAN)] * looks
        got = _window_after(tmp_path / f"lie_detector{i}", alarm_file, before, notice, step=step)
        assert got == window, (looks, step)


def test_a_gap_in_the_looks_breaks_the_run_her_window_counts_on(alarm_file, monkeypatch, tmp_path):
    """A look more than RUN_GAP looks' time after the one before (none taken between: the watchdog busy, a write it
    waited for, the PC starved) breaks the run of the game's frames as a look without a frame does: the notice seen at
    the first look 4 s after 9 looks of the game may have been up those 4 s, its board 6 s away, and gets no window (the
    second review of C18: its 9 s, counted from then). 8 looks at their pace after the gap: its 9 s again."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    notice = img("lie_detector/2026-10-25_005501_mini_game_notice.jpg")
    clean = img(CLEAN)
    run = [k * 0.25 for k in range(9)]  # (9 looks of the game, 2 s)
    for i, (after, window) in enumerate((([6.0], 0.0), ([6.0 + k * 0.25 for k in range(9)], 9.0))):
        times = run + after
        before = [clean] * (len(times) - 1)
        assert _window_after(tmp_path / f"lie_detector{i}", alarm_file, before, notice, times=times) == window, i


def test_the_quiz_s_warning_s_window_is_less_the_time_since_the_look_of_the_whole_frame_before_it(alarm_file,
                                                                                                    monkeypatch,
                                                                                                    tmp_path):
    """The quiz's warning shows anywhere on the screen (three places on three days), so it's seen by the whole frame's
    look alone, every WHOLE_EVERY-th: its 27 s take 2 s off its 30 for that (alarm.SEEN_LATE_S). With looks slower than
    `interval` (0.45 s apart: no gap, a run all the same), the look of the whole frame before its sighting was 3.6 s
    before it, so it may have been up that long: 30 - 1 - 3.6 = 25.4 s, not 27 counted from that late sighting, which
    would have run past the quiz (the second review of C18). At 4 looks a second: its 27 s. Seen near its own place
    (`near`, every look), the look of the whole frame before it 1.8 s before: 27 s too."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    elsewhere = pasted("2026-10-25_002758_quiz_warning.jpg", "quiz warning", (900, 200))
    spotter = LieDetectorSpotter()
    assert spotter.scores(elsewhere)["quiz warning"] >= 1 and max(spotter.near(elsewhere).values()) < 1
    at_its_place = img("lie_detector/2026-10-25_002758_quiz_warning.jpg")
    assert spotter.near(at_its_place)["quiz warning"] >= 1
    clean = img(CLEAN)
    # (elsewhere: seen at the 9th look, of the whole frame, the 1st the one before it; at its place: at the 13th, of
    # `near`, the 9th of the whole frame 1.8 s before it)
    for i, (seen, looks, step, window) in enumerate(((elsewhere, 8, 0.25, 27.0), (elsewhere, 8, 0.45, 25.4),
                                                     (at_its_place, 12, 0.45, 27.0))):
        got = _window_after(tmp_path / f"lie_detector{i}", alarm_file, [clean] * looks, seen, step=step,
                            form="quiz warning")
        assert got == window, (i, got)
    assert alarm.retreat_window_s("quiz warning", 3.6) == pytest.approx(25.4)
    assert alarm.retreat_window_s("quiz warning", 1.2) == alarm.retreat_window_s("quiz warning") == 27.0
    assert alarm.retreat_window_s("quiz warning", float("inf")) == 0.0


def test_the_countdown_s_box_is_told_from_its_window_by_its_place():
    """The countdown's yellow title at its box's place at the right (PLACES["countdown"]'s second), 15 s before its
    window: a warning (COUNTDOWN_BOX, lie_detector.WARNINGS); at its window's place, the test. Elsewhere, or on a frame
    of another size, where the places aren't known: the window, a test (fail safe). The spotter's own names and
    `over_play` stay as they were (the box is "countdown" to them, and not over the play area)."""
    spotter = LieDetectorSpotter()
    box = img("lie_detector/box/2026-10-26_002508_countdown_box.png")
    window = img("lie_detector/2026-10-19_004720_countdown.png")
    elsewhere = pasted("box/2026-10-26_002508_countdown_box.png", "countdown", (200, 300), place=1)
    for frame, at, first, test in ((box, "box", "countdown box", None),
                                   (window, "window", "countdown", "countdown"),
                                   (native(window), "window", "countdown", "countdown"),
                                   (elsewhere, None, "countdown", "countdown")):
        scores = spotter.scores(frame)
        assert max(scores, key=scores.get) == "countdown" and scores["countdown"] >= 1
        assert spotter.countdown_at(frame) == at
        assert spotter.seen_as(frame, scores) == first and spotter.test_on(frame, scores) == test
        if at is not None:  # (at its places, the look near them sees it as the whole frame's does)
            near = spotter.near(frame)
            assert spotter.seen_as(frame, near) == first and spotter.test_on(frame, near) == test
    resized = np.asarray(Image.fromarray(box).resize((1600, 900), Image.BOX))  # (its places not known at that size)
    seen = {**spotter.scores(resized), "countdown": 1.5}
    assert spotter.countdown_at(resized) is None
    assert spotter.seen_as(resized, seen) == "countdown" and spotter.test_on(resized, seen) == "countdown"
    assert spotter.over_play(box) is None and spotter.over_play(window) == "countdown"
    assert lie_detector.COUNTDOWN_BOX in lie_detector.WARNINGS and "countdown" not in lie_detector.WARNINGS
    clean = img(CLEAN)
    assert spotter.countdown_at(clean) is None and spotter.seen_as(clean, spotter.scores(clean)) is None
    assert spotter.test_on(clean, spotter.scores(clean)) is None
    for name in ("2026-10-25_005501_mini_game_notice.jpg", "2026-10-25_002758_quiz_warning.jpg"):  # (warnings)
        frame = img(f"lie_detector/{name}")
        assert spotter.test_on(frame, spotter.scores(frame)) is None
    for name, test in (("2026-10-25_005510_mini_game.png", "mini-game"), ("2026-10-25_002828_quiz.jpg", "quiz"),
                       ("2026-11-03_000250_truth_booth.png", "truth booth")):
        frame = img(f"lie_detector/{name}")
        assert spotter.test_on(frame, spotter.scores(frame)) == test


def test_the_board_is_told_from_its_notice_whose_portrait_and_title_it_matches():
    """The board's template is the Maple Administrator's portrait and the mini-game's title, which its notice shows too:
    on the 1920x1080 notices it scores 1 or more over the whole frame (the watchdog's every look there, and in a cycle),
    below the notice's own, and far less at the board's place. The board is a test unless the notice outscores it off
    the board's place (`board_at`): the notice is the warning it is there (the review of C18). At its place, drawn off
    it (it outscores the notice there) or on a frame of another size (its place not known) the board is a test (fail
    safe). The forms a look sees (`forms_on`, the alarm file's `forms`) tell them apart alike: the notice alone on the
    notices (the second review of C18: the board too, from their first look)."""
    spotter = LieDetectorSpotter()
    for name in ("2026-10-19_015828_mini_game_notice.png", "2026-10-19_025439_mini_game_notice.png",
                 "2026-10-19_214638_mini_game_notice.png", "2026-10-21_012504_mini_game_notice.png"):
        frame = img(f"lie_detector/{name}")
        scores = spotter.scores(frame)
        assert frame.shape[:2] == (1080, 1920) and 1 <= scores["mini-game"] < scores["mini-game notice"], name
        assert spotter.board_at(frame) is False and spotter.near(frame)["mini-game"] < 1
        assert spotter.seen_as(frame, scores) == "mini-game notice" and spotter.test_on(frame, scores) is None
        assert spotter.test_on(frame, spotter.near(frame)) is None
        assert spotter.forms_on(frame, scores) == ["mini-game notice"]
    board = img("lie_detector/2026-10-25_005510_mini_game.png")
    assert spotter.board_at(board) is True and spotter.board_at(cv2.resize(board, lie_detector.TEMPLATE_FRAME))
    assert spotter.forms_on(board, spotter.scores(board)) == ["mini-game"]
    off = drawn_off(board)
    scores = spotter.scores(off)
    assert spotter.board_at(off) is False and scores["mini-game"] > scores["mini-game notice"]
    assert spotter.test_on(off, scores) == "mini-game" and "mini-game" in spotter.forms_on(off, scores)
    resized = np.asarray(Image.fromarray(board).resize((1600, 900), Image.BOX))
    assert spotter.board_at(resized) is None
    for frame in (board, resized):  # (a notice outscoring it as well: the board at its place, or its place not known)
        both = {**spotter.scores(frame), "mini-game": 1.2, "mini-game notice": 1.3}
        assert spotter.test_on(frame, both) == "mini-game"
        assert set(spotter.forms_on(frame, both)) == {"mini-game", "mini-game notice"}


def test_the_alarm_without_a_form_is_paged_as_before(alarm_file, monkeypatch):
    pages = []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append((title, text)))
    for form in (None, "countdown", "truth booth"):
        info = alarm.raise_alarm(None, form=form)
        assert info.get("form") == form and "cause" not in info
    assert pages == [("MapleStory Lie Detector on screen", "gamelab stopped all input. Answer it in the game "
                                                            "yourself.")] * 3


def test_the_alarm_records_its_cause(alarm_file, monkeypatch):
    """The Truth Booth with no test seen before it (the watchdog's lie_recorder.UNKNOWN_CAUSE): in the alarm file from
    its first write, for the rolling recorder (it saves the 5 minutes before it at once)."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    writes = []
    real = alarm._write
    monkeypatch.setattr(alarm, "_write", lambda info: (writes.append(dict(info)), real(info)))
    info = alarm.raise_alarm(None, form="truth booth", cause="unknown")
    assert info["cause"] == "unknown" and writes[0]["cause"] == "unknown"
    assert alarm.alarm_info()["cause"] == "unknown" and alarm.alarm_info()["form"] == "truth booth"


def test_watchdog_keeps_watching_while_all_is_well(tmp_path):
    flag = threading.Event()
    dog = Watchdog("MapleStory", flag, grab=lambda: SCENE, interval=0.01, on_alarm=lambda f: None, folder=tmp_path,
                   log=lambda m: None)
    dog.start()
    time.sleep(0.1)
    assert dog.is_alive() and not flag.is_set()
    dog.stopped.set()
    dog.join(timeout=2)


def test_player_refuses_plans_once_the_alarm_is_up():
    flag = threading.Event()
    flag.set()
    # Returns before looking for the game window or pressing anything.
    assert Player({}, "no such window", flag).run({"events": [[0, "f", "down"]]}) == {"error": LIE_DETECTOR_ERROR}


def test_waits_end_early_when_the_alarm_goes_off():
    flag = threading.Event()
    threading.Timer(0.05, flag.set).start()
    started = time.perf_counter()
    assert _sleep_until(time.perf_counter() + 5, flag) is False
    assert time.perf_counter() - started < 0.5
    assert _sleep_until(time.perf_counter() + 0.01) is True


def _player_sending(monkeypatch, tmp_path, flag=None):
    from gamelab.control import player as player_mod
    from maplehelper.keys import parse
    monkeypatch.setattr(player_mod, "INBOX", tmp_path)
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: None)
    return Player({"f": parse("f"), "g": parse("g")}, "Game", flag)


def test_a_plan_s_keys_go_out_at_their_times(monkeypatch, tmp_path):
    """The key thread sleeps between its checks and spins only before a key (player.FINAL_S): each key goes out at its
    time, not before, and to within a few ms (here without the 1 ms timer serve asks for: a sleep on the alarm can
    end a tick, 15.6 ms, late)."""
    events = [[0, "f", "down"], [30, "f", "up"], [95, "g", "down"], [160, "g", "up"], [233, "f", "down"],
              [420, "f", "up"]]
    p = _player_sending(monkeypatch, tmp_path)
    result = p.run({"id": "keys", "events": events, "capture": {"lead_ms": 0}})
    late = [sent[0] - due[0] for sent, due in zip(result["sent"], events)]
    assert len(late) == len(events) and min(late) >= 0 and np.median(late) < 5, late


def test_a_wait_for_a_key_ends_at_once_when_the_alarm_goes_off(monkeypatch, tmp_path):
    """Between its checks the key thread sleeps on the alarm itself: the alarm wakes it (it was seen within 10 ms)."""
    from gamelab.control.player import Alarm
    flag = Alarm()
    p = _player_sending(monkeypatch, tmp_path, flag)
    threading.Timer(0.1, flag.set).start()
    result = p.run({"id": "long", "events": [[0, "f", "down"], [3000, "f", "up"]], "capture": {"lead_ms": 0}})
    assert result["error"] == LIE_DETECTOR_ERROR and time.monotonic() - flag.at < 0.05


def test_raised_alarm_blocks_gamelab_until_cleared(alarm_file, monkeypatch, tmp_path):
    from gamelab.control import lie_recorder
    monkeypatch.setattr(lie_recorder, "LIE_RECORDINGS", tmp_path / "lie_detector")  # (clear-alarm reads them)
    pages = []
    monkeypatch.setattr(alarm, "page", lambda title, text: pages.append(title))
    info = alarm.raise_alarm(scene_with_window())
    assert pages == ["MapleStory Lie Detector on screen"]
    assert json.loads(alarm_file.read_text())["reason"] == "lie_detector"
    assert Path(info["screenshot"]).exists()
    Path(info["screenshot"]).unlink()

    with pytest.raises(client.LieDetectorAlarm):
        client.submit([], name="x")
    assert main(["act", "100"]) == LIE_DETECTOR_EXIT  # refused before touching the game
    assert main(["player", "--elevate"]) == LIE_DETECTOR_EXIT  # nor is the player started again

    assert main(["clear-alarm"]) == 0
    assert not alarm_file.exists()
    client.check_alarm()  # no longer raises


def test_a_command_the_lie_detector_stops_says_what_clears_it_now(alarm_file, monkeypatch, tmp_path, capsys):
    """A dev command refused for the Lie Detector says what clears it since the player clears an answered one's alarm
    itself (player.AUTO_RESUME, lie_recorder.END_S after its last sight) and the agent's Keeper starts the player
    again: `clear-alarm` after the Truth Booth alone, then the Keeper (with no agent, `player --elevate`); and
    `clear-alarm`'s last line names the Keeper too. They had said to wait a minute, run `clear-alarm` and start the
    player again after every one, and `player --elevate` alone (the review of C33)."""
    from gamelab.control import lie_recorder
    monkeypatch.setattr(lie_recorder, "LIE_RECORDINGS", tmp_path / "lie_detector")  # (clear-alarm reads them)
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    alarm.raise_alarm(None)
    assert main(["act", "100"]) == LIE_DETECTOR_EXIT
    out = capsys.readouterr().out
    assert "for a minute" not in out and "then start the player again" not in out
    assert ("Answer it in the game yourself: the player clears an answered one's alarm itself once it has been off the "
            f"screen for {lie_recorder.END_S:g} s. After the Truth Booth, run `python -m gamelab clear-alarm` then: the "
            "agent's Keeper starts the player again (then `ctl resume [--map M]`), or with no agent `python -m gamelab "
            "player --elevate`.") in out
    assert main(["clear-alarm"]) == 0
    out = capsys.readouterr().out
    assert not alarm_file.exists() and "gamelab's commands need it started again" not in out
    assert ("the agent's Keeper starts it again (then `ctl resume [--map M]` lifts its halt on the Truth Booth), or "
            "with no agent `python -m gamelab player --elevate`.") in out


def test_every_lie_detector_page_asks_the_person_to_answer_it():
    """Owner question 34, confirmed by the owner's answer 1 of 2026-11-19 ("I will answer them myself"): every input
    stops once a test shows, the tracker's cursor with it (refused at the board, it turns itself off), so each form's
    page asks whoever is at the PC to answer it. The mouse mini-game's said the tracker would follow the figure
    ("watch it"): whoever trusted it left the board unanswered, which sends her to the Truth Booth (the review of
    C33)."""
    for form, (title, text) in {**alarm.PAGED, None: alarm.PAGE}.items():
        assert "yourself" in text and "tracker" not in text and "watch it" not in text, form
    assert alarm.PAGED["mini-game notice"][1] == ("gamelab stopped the hunt (a hunt moves her to a safe place). Follow "
                                                  "the figure with the mouse yourself: gamelab sends no input once "
                                                  "the board shows.")
    assert alarm.PAGED["mini-game"][1] == "gamelab stopped all input. Follow the figure with the mouse yourself."


SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"  # what PowerShell's tokenizer takes for a single quote
TOAST_APP = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe"  # (the toast's app id)


def powershell_read(script: str) -> tuple[list[str], str]:
    """A PowerShell script's single-quoted strings as PowerShell reads them, and its code around them (each string
    there as ''): a string from a single quote (any of SINGLE_QUOTES) to the next one not doubled, a doubled one read
    as its second, as PowerShell's tokenizer does (checked against its own parser, offline, for each of the five); one
    left open raises. (Double-quoted strings aren't read: control.alarm.page's script has none of its own.)"""
    strings, code, i, n = [], [], 0, len(script)
    while i < n:
        if script[i] not in SINGLE_QUOTES:
            code.append(script[i])
            i += 1
            continue
        i, s = i + 1, []
        while True:
            if i >= n:
                raise ValueError(f"a string left open in the script: {''.join(s)!r}")
            if script[i] in SINGLE_QUOTES:
                if i + 1 < n and script[i + 1] in SINGLE_QUOTES:
                    s.append(script[i + 1])
                    i += 2
                    continue
                i += 1
                break
            s.append(script[i])
            i += 1
        strings.append("".join(s))
        code.append("''")
    return strings, "".join(code)


def toasts(monkeypatch, beeps: list | None = None) -> list:
    """control.alarm.page's beeps and the start of its toast's PowerShell faked (nothing sounds, nothing runs): the
    scripts it would start (`powershell ... -Command <script>`), kept in the list returned; one whose arguments hold a
    NUL refused as subprocess.Popen refuses it (ValueError: no command line holds one), nothing started; each beep
    kept in `beeps`, if given."""
    started = []

    def popen(argv, **kw):
        assert argv[:4] == ["powershell", "-NoProfile", "-NonInteractive", "-Command"] and len(argv) == 5, argv
        if any("\0" in arg for arg in argv):
            raise ValueError("embedded null character")
        started.append(argv[4])
    monkeypatch.setitem(sys.modules, "winsound", SimpleNamespace(
        MB_ICONEXCLAMATION=0x30, MessageBeep=lambda kind: None if beeps is None else beeps.append(kind)))
    monkeypatch.setattr(alarm, "BEEP_GAP_S", 0.0)
    monkeypatch.setattr(alarm, "subprocess", SimpleNamespace(CREATE_NO_WINDOW=0x08000000, Popen=popen))
    return started


def test_a_page_reaches_the_toast_whole_whatever_single_quotes_its_words_hold(monkeypatch):
    """control.alarm.page shows its notification through a PowerShell script, its title and text each in a
    single-quoted string, which PowerShell ends at any of five single quotes: the apostrophe and the curly ones
    (U+2018 to U+201B, which an editor or a phone puts in a word pasted from elsewhere). Each is doubled (`_ps`), which
    PowerShell reads as that one character, so the words reach the notification whole and nothing of them runs as
    PowerShell's. The review of S1X-settings found the apostrophe alone doubled: a value of lab/settings.toml with a
    curly one, repeated in the agent's page of it ([guard] mode "alert" and a smart apostrophe pasted after it),
    ended its string, the script didn't parse and no notification showed (the beeps alone), and a crafted one would
    have run what followed it (a curly one, a command, another), in a child of the elevated agent. Read as PowerShell
    reads it, the script holds the title and the text whole, among its own strings, and its code is what it is with
    plain words. Nothing sounds, nothing runs."""
    started = toasts(monkeypatch)
    title = "MapleStory: it\u2019s \u2018quoted\u2019"
    text = ("got \"alert\u2019\", \u201alow\u201b; x\u2019; Start-Process calc; \u2019, it's '' and \u2019\u2019 and "
            "\u2018\u2019\u201a\u201b'")
    REAL_PAGE(title, text)
    REAL_PAGE("MapleStory", "plain words")
    (strings, code), (plain_strings, plain_code) = (powershell_read(script) for script in started)
    assert strings == ["text", title, text, TOAST_APP] and plain_strings == ["text", "MapleStory", "plain words",
                                                                              TOAST_APP]
    assert code == plain_code and "CreateTextNode('')" in code and "Start-Process" not in code
    assert all(alarm._ps(q) == q + q for q in SINGLE_QUOTES) and alarm._ps("a\u201cb\u201dc") == "a\u201cb\u201dc"


def test_a_page_whose_words_its_toast_cant_carry_beeps_and_raises_nothing(monkeypatch):
    """control.alarm.page's toast goes through a command line, which can't hold a NUL: subprocess.Popen raises
    ValueError for one (checked on this PC, with no program started: "embedded null character"), as it raises OSError
    when Windows refuses to start PowerShell. Run G found that ValueError raised out of page (only OSError was
    caught), its caller's notifier saying the send failed. Either way the beeps are made, no toast is started and
    nothing is raised, and what page returns says so for its sender to log (TOAST_NOT_SHOWN and the error: the review
    of 89a66f76 found it said nowhere); a page after it shows its toast as ever, returning None."""
    beeps = []
    started = toasts(monkeypatch, beeps)
    said = REAL_PAGE("MapleStory: lab/settings.toml is broken", "[imported] a\0b must be text")
    assert said == "the PC's toast not shown (ValueError: embedded null character)"
    assert said.startswith(alarm.TOAST_NOT_SHOWN) and beeps == [0x30] * alarm.BEEPS and started == []
    assert REAL_PAGE("MapleStory", "plain words") is None
    assert beeps == [0x30] * 2 * alarm.BEEPS and len(started) == 1


def test_a_toast_that_cant_start_is_said_by_the_pages_senders(monkeypatch):
    """control.alarm.page's words for a toast it couldn't start (a NUL in its words: ValueError; Windows refusing its
    PowerShell: OSError) said by its senders as they page: the agent's notifier's PC channel (agent.ports.routed, the
    page counted as taken: its beeps went) and the Lie Detector gone push's (control.notify._pc, on its thread). The
    review of 89a66f76 found them caught in page and said nowhere, the page counted as sent all the same."""
    from gamelab import settings
    from gamelab.agent import ports
    from gamelab.control import notify
    beeps = []
    toasts(monkeypatch, beeps)
    monkeypatch.setattr(alarm, "page", REAL_PAGE)  # (its senders take it as they're made, or as they page)
    settings.save({"alerts": {"guard": ["pc"]}})
    logged = []
    send = ports.routed(logged.append)
    assert send("MapleStory: she isn't parked", "a\0b", False, "guard") is True
    assert logged == ["page: the PC's toast not shown (ValueError: embedded null character): MapleStory: she isn't "
                      "parked"]
    logged.clear()
    thread = notify._pc("Lie Detector gone", "a\0b", logged.append)
    thread.join(5.0)
    assert not thread.is_alive()
    assert logged == ["the PC's toast not shown (ValueError: embedded null character): Lie Detector gone"]
    assert beeps == [0x30] * 2 * alarm.BEEPS
    logged.clear()
    assert send("MapleStory: she's parked", "plain words", False, "guard") is True and logged == []


def test_a_plan_can_be_cut_short_and_lets_go_of_its_keys(tmp_path, monkeypatch):
    from gamelab.control import player as player_mod
    from maplehelper.keys import parse
    sent = []
    monkeypatch.setattr(player_mod, "INBOX", tmp_path)
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1920, "height": 1080})
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: sent.append((key.name, down)))
    p = Player({"f": parse("f")}, "Game")
    threading.Timer(0.1, lambda: (tmp_path / "plan1.cancel").touch()).start()
    started = time.perf_counter()
    result = p.run({"id": "plan1", "events": [[0, "f", "down"], [3000, "f", "up"]], "capture": {"lead_ms": 0}})
    assert time.perf_counter() - started < 1.0
    assert result["problems"] == ["cancelled"]
    assert sent == [("f", True), ("f", False)]           # pressed, then let go when cut short
    assert not (tmp_path / "plan1.cancel").exists()       # the signal is used up


def test_a_plan_can_last_past_its_last_key(tmp_path, monkeypatch):
    from gamelab.control import player as player_mod
    from maplehelper.keys import parse
    monkeypatch.setattr(player_mod, "INBOX", tmp_path)
    monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
    monkeypatch.setattr(player_mod.window, "client_rect", lambda hwnd: {"left": 0, "top": 0, "width": 1920, "height": 1080})
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
    monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: None)
    p = Player({"f": parse("f")}, "Game")
    started = time.perf_counter()
    p.run({"id": "p2", "events": [[0, "f", "down"], [10, "f", "up"]], "end_ms": 300, "capture": {"lead_ms": 0}})
    assert 0.28 <= time.perf_counter() - started < 0.6
    with pytest.raises(ValueError):
        player_mod.validate({"events": [[0, "f", "down"], [500, "f", "up"]], "end_ms": 100}, {"f": parse("f")})


# --- what still goes with the alarm up: her retreat, for her window (control.alarm.PLAN_KINDS) ------------------------

def _keys(pet="u"):
    from maplehelper.config import GameKeys
    from maplehelper.keys import parse
    return GameKeys(left=parse("left"), right=parse("right"), jump=parse("alt"), attack=parse("ctrl"),
                    lucky_seven=parse("shift"), up=parse("up"), down=parse("down"), pick_up=parse("z"),
                    pet_food=parse(pet) if pet else None)


def _tap(key, t=0):
    return [[t, key, "down"], [t + 40, key, "up"]]


def test_with_the_alarm_up_no_pet_food_goes(alarm_file):
    """Decision 1 (the user, 2026-11-16): no pet food under the Lie Detector alarm. `pet_food` is no kind of plan any
    more: the client refuses to send one (ValueError), with the alarm up or not, and the player refuses it as a kind
    that doesn't go; her pet's food is a plan as any (Actions.feed_pet), refused with the alarm up as any."""
    from gamelab.control.player import alarm_refusal
    assert "pet_food" not in alarm.PLAN_KINDS and alarm.PLAN_KINDS == ("retreat", "lie_cursor", "lie_ok")
    for up in (False, True):
        if up:
            alarm_file.write_text(json.dumps({"reason": "lie_detector", "at": time.time()}), encoding="utf-8")
        with pytest.raises(ValueError, match="no plan kind 'pet_food'"):
            client.send(_tap("u"), name="pet_food", kind="pet_food")
    for left in (5.0, None, -1.0):
        why = alarm_refusal({"kind": "pet_food", "events": _tap("u")}, _keys(), left)
        assert why == "only her retreat, the Lie Detector cursor and the pass's OK go with the alarm up"
    assert alarm_refusal({"events": _tap("u")}, _keys(), 5.0) is not None  # (any plan without a kind, as before)
    assert alarm_refusal({"kind": "throw", "events": _tap("u")}, _keys(), 5.0) is not None


def test_with_the_alarm_up_a_plan_let_through_holds_the_player_no_longer_than_it_has_to():
    """Review, 2026-10-24: a plan let through with a lead of 1.5 s was taken and played from 1.5 s (and `validate`
    bounds a lead only by the frames recorded): her retreat's lead too is within TAP_MAX_MS (its moves end with her
    window)."""
    from gamelab.control.player import TAP_MAX_MS, alarm_refusal
    keys = _keys()
    run = [[0, "left", "down"], [1500, "left", "up"]]
    assert alarm_refusal({"kind": "retreat", "events": run, "end_ms": 3000}, keys, 1.0) is None
    assert alarm_refusal({"kind": "retreat", "events": run, "capture": {"lead_ms": TAP_MAX_MS}}, keys, 1.0) is None
    for lead in (TAP_MAX_MS + 1, 5000, -1, "0"):
        assert "starts within" in alarm_refusal({"kind": "retreat", "events": run, "capture": {"lead_ms": lead}},
                                                keys, 1.0), lead


def test_with_the_alarm_up_a_retreat_is_her_moves_alone_for_its_window_with_every_key_let_go():
    from gamelab.control.player import alarm_refusal
    keys = _keys()
    run = [[0, "left", "down"], [100, "alt", "down"], [140, "alt", "up"], [600, "left", "up"],
           [700, "up", "down"], [1500, "up", "up"], [1600, "down", "down"], [1700, "down", "up"]]

    def retreat(events):
        return {"kind": "retreat", "events": events}
    over = alarm.retreat_over("mini-game notice", 9.0)
    assert alarm_refusal(retreat(run), keys, 0.5, over=over) is None
    assert alarm_refusal(retreat(run), keys, 0.01, over=over) is None
    assert alarm_refusal(retreat(run), keys, -0.01, over=over) == over and "are over" in over
    assert alarm_refusal(retreat(run), keys, 0.0, over=over) == over
    assert "isn't known" in alarm_refusal(retreat(run), keys, None, over=over)
    for other in ("ctrl", "shift", "z", "u", "lbutton"):  # no attack, Lucky Seven, pick-up, pet food or click
        assert alarm_refusal(retreat(run + _tap(other, 1800)), keys, 1.0) is not None, other
    assert "held at its end" in alarm_refusal(retreat(run[:-1]), keys, 1.0)
    assert "no mouse" in alarm_refusal(retreat([[0, "mouse", 10, 10]] + run), keys, 1.0)
    # (the gate is the Lie Detector cursor's and OK's: her retreat goes by her window alone)
    assert alarm_refusal(retreat(run), keys, 1.0, closed=True) is None


def test_with_the_alarm_up_the_lie_cursor_is_one_mouse_move_inside_the_mini_game_board():
    from gamelab.control import alarm as alarm_mod
    from gamelab.control.player import alarm_refusal
    keys = _keys()

    def cursor(events=None, **kw):
        return {"kind": alarm_mod.LIE_CURSOR,
                "events": [[0, "mouse", 309, 182]] if events is None else events,
                "focus": False, "capture": {"lead_ms": 0}, **kw}

    assert alarm_refusal(cursor(), keys, None, [], 100.0) is None
    assert alarm_refusal(cursor([[0, "mouse", 1057, 679]]), keys, None, [], 100.0) is None
    for x, y in ((307, 180), (1058, 180), (308, 179), (308, 680), (10, 10)):
        assert "inside its board" in alarm_refusal(cursor([[0, "mouse", x, y]]), keys, None, [], 100.0)
    for events in ([[10, "mouse", 309, 182]], [[0, "mouse", 309, 182], [0, "mouse", 400, 300]], []):
        assert "one mouse move" in alarm_refusal(cursor(events), keys, None, [], 100.0), events
    for plan in (cursor(focus=True), cursor(capture={"lead_ms": 1}), cursor(end_ms=100),
                 cursor(capture={"lead_ms": 0, "fps": 1}), cursor(window_client=[1366, 768])):
        assert alarm_refusal(plan, keys, None, [], 100.0) is not None, plan

    # Any mouse-button event selects Violetta's strict click form, never the move-only form's board-wide allowance.
    for events in ([[0, "lbutton", "down"]], [[0, "mouse", 309, 182], [10, "lbutton", "down"]],
                   [[0, "mouse", 580, 505], [1000, "lbutton", "down"], [1080, "lbutton", "up"]]):
        assert alarm_refusal(cursor(events), keys, None, [], 100.0) is not None, events
    click = [[0, "mouse", 527, 505], [1000, "lbutton", "down"], [1080, "lbutton", "up"]]
    assert alarm_refusal(cursor(click), keys, None, [], 100.0) is None


def test_her_retreat_s_window_is_the_warning_s_countdown_less_a_second():
    """Decision 1: her window from the sighting is the lead of the form seen first (its countdown, measured on the alarm
    clips: 10 s, 15 s, 30 s) less WINDOW_MARGIN_S (1 s) and, for the quiz's warning, the 2 s the whole frame's look may
    see it late: 9 s for the notice, 14 for the countdown's box, 27 for the quiz's warning; none for a test seen first
    or a form not known. Keyed by the spotter's warnings."""
    warnings = ("mini-game notice", "countdown box", "quiz warning")
    assert [alarm.retreat_window_s(f) for f in warnings] == [9.0, 14.0, 27.0]
    for test in ("countdown", "mini-game", "quiz", "truth booth", None, "the quiz"):
        assert alarm.retreat_window_s(test) == 0.0, test
    assert set(alarm.WARNING_LEAD_S) == set(lie_detector.WARNINGS)
    assert alarm.WINDOW_MARGIN_S == 1.0 and alarm.SEEN_LATE_S == {"quiz warning": 2.0}
    assert alarm.retreat_over("countdown box", 14.0) == "her retreat's 14 s after the countdown box are over"
    assert alarm.retreat_over("mini-game", 0.0) == "the mini-game was seen first: no retreat"
    assert "isn't known" in alarm.retreat_over(None, 0.0) and "isn't known" in alarm.retreat_over("quiz warning", 0.0)


def test_the_alarm_keeps_when_the_lie_detector_was_first_seen_and_her_window():
    flag = Alarm()
    assert flag.at is None and not flag.is_set() and flag.payload() is None
    assert flag.retreat_left() == (None, "when the Lie Detector was seen isn't known")
    before = time.monotonic()
    flag.set()
    first = flag.at
    assert flag.is_set() and before <= first <= time.monotonic()
    flag.set()  # seen again: the sighting it counts from stays the first
    assert flag.at == first
    # No window until it's opened (its file not written yet: no payload either), then her window, once an alarm.
    left, why = flag.retreat_left()
    assert left <= 0 and "isn't known" in why and flag.payload() is None
    assert flag.open("mini-game notice", 9.0) and flag.until == first + 9.0 and flag.seen_first == "mini-game notice"
    assert not flag.open("countdown box", 14.0) and flag.until == first + 9.0  # (a later cycle under it: none)
    left, why = flag.retreat_left()
    assert 8.5 < left <= 9.0 and why == "her 9 s after the mini-game notice"
    left, why = flag.retreat_left(first + 9.5)
    assert left == pytest.approx(-0.5) and why == "her retreat's 9 s after the mini-game notice are over"
    payload = flag.payload()
    assert set(payload) == {"age", "retreat_s", "seen_first", "closed"} and 0 <= payload["age"] < 0.5
    assert (payload["retreat_s"], payload["seen_first"], payload["closed"]) == (9.0, "mini-game notice", False)
    flag.close("the mini-game is on screen: nothing goes")
    flag.close("again")  # (the first why stays)
    assert flag.closed.is_set() and flag.retreat_left() == (0.0, "the mini-game is on screen: nothing goes")
    assert flag.payload()["closed"] is True
    flag.clear()
    assert not flag.is_set() and not flag.closed.is_set() and flag.payload() is None
    assert (flag.at, flag.until, flag.seen_first, flag.why, flag.opened) == (None, None, None, None, False)
    flag.set()
    assert flag.open("quiz warning", 27.0) and 26.5 < flag.retreat_left()[0] <= 27.0  # (a new alarm: a new window)


class _Game:
    """The player's way to the game faked: the window there and in front, the keys it sends kept."""

    def __init__(self, monkeypatch, tmp_path):
        from gamelab.control import player as player_mod
        self.sent, self.fronted = [], []
        monkeypatch.setattr(player_mod, "INBOX", tmp_path)
        monkeypatch.setattr(player_mod.window, "find_game", lambda title: 1)
        monkeypatch.setattr(player_mod.window, "client_rect",
                            lambda hwnd: {"left": 0, "top": 0, "width": 1366, "height": 768})
        monkeypatch.setattr(player_mod.window, "bring_to_front", lambda title: self.fronted.append(title))
        monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game")
        monkeypatch.setattr(player_mod.win32, "send_key", lambda key, down: self.sent.append((key.name, down)))
        monkeypatch.setattr(player_mod.win32, "send_mouse_button", lambda name, down: self.sent.append((name, down)))


def _alarmed_player(seen_ago: float = 1.0, window_s: float = 9.0, seen_first: str = "mini-game notice"):
    """A player whose alarm was set `seen_ago` s ago, her window opened as the watchdog opens it (`window_s` after
    `seen_first`: by default the notice's 9 s, 8 of them left)."""
    from gamelab.control.player import allowed_keys
    flag, said = Alarm(), []
    flag.set()
    flag.at = time.monotonic() - seen_ago
    flag.open(seen_first, window_s)
    keys = _keys()
    return Player(allowed_keys(keys), "Game", flag, keys=keys, log=said.append), said


def _plan(pid, events, kind="retreat"):
    return {"id": pid, "kind": kind, "events": events, "focus": True, "capture": {"lead_ms": 0}}


def test_the_elevated_player_runs_the_lie_cursor_trail_and_reports_windows_failures(monkeypatch, tmp_path):
    from gamelab.control import alarm as alarm_mod
    from gamelab.control import player as player_mod
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player()
    moves = []
    monkeypatch.setattr(player_mod.window, "client_rect",
                        lambda hwnd: {"left": 100, "top": 50, "width": 1366, "height": 768})

    def move(x, y, wait, played):
        moves.append((x, y, wait(time.perf_counter())))
        played.extend([[1700000000.0, 380, 220], [1700000000.008, x, y]])  # (screen px)
        return True

    monkeypatch.setattr(player_mod.window, "move_cursor", move)
    plan = _plan("cursor", [[0, "mouse", 309, 182]], alarm_mod.LIE_CURSOR)
    plan["focus"] = False
    result = p.run(plan)
    assert "error" not in result and result["sent"][0][1:] == ["mouse", 309, 182]
    assert moves == [(409, 232, True)] and game.sent == [] and game.fronted == [] and said == []
    assert result["trail"] == [[1700000000.0, 280, 170], [1700000000.008, 309, 182]]  # where it went, in client px

    def denied(x, y, wait, played):
        played.append([1700000000.0, 380, 220])  # (the start, then SendInput refused)
        raise OSError(5, "blocked")

    monkeypatch.setattr(player_mod.window, "move_cursor", denied)
    plan["id"] = "cursor_denied"
    result = p.run(plan)
    assert result["sent"] == [] and result["trail"] == [[1700000000.0, 280, 170]]
    assert result["problems"] == [f"cursor movement failed (OSError: {OSError(5, 'blocked')})"]
    assert game.sent == [] and game.fronted == []


def test_with_the_alarm_up_the_player_refuses_her_pet_s_food_and_the_rest(monkeypatch, tmp_path):
    """Decision 1: with the alarm up her pet's food goes no more (no kind: refused as any plan), nor a hunt's plan, nor
    a click: nothing pressed. Each refusal carries her window (`alarm`: the alarm file may not be written yet)."""
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player()
    for pid, events, kind in (("food", _tap("u"), None), ("throw", _tap("ctrl"), None),
                              ("click", _tap("lbutton"), "retreat"), ("food2", _tap("u"), "retreat")):
        result = p.run(_plan(pid, events, kind))
        assert result["error"].startswith(LIE_DETECTOR_ERROR), pid
        assert result["alarm"]["seen_first"] == "mini-game notice" and result["alarm"]["retreat_s"] == 9.0, pid
    assert p.run({"id": "throw", "events": _tap("ctrl")})["error"] == LIE_DETECTOR_ERROR  # as before
    assert game.sent == [] and game.fronted == []
    assert [line.split(": ")[1] for line in said] == ["refused click (retreat)", "refused food2 (retreat)"]


@pytest.mark.parametrize("seen_first, window", [("mini-game notice", 9.0), ("countdown box", 14.0),
                                                ("quiz warning", 27.0)])
def test_with_the_alarm_up_her_retreat_is_played_until_its_window_ends_and_refused_after(monkeypatch, tmp_path,
                                                                                      seen_first, window):
    """Her window by the form seen first (the notice's 9 s, the box's 14, the quiz's warning's 27): a retreat let
    through 0.2 s before its end is cut there (RETREAT_OVER, a problem alone: her retreat's own end), every key let go;
    the next is refused ("are over")."""
    from gamelab.control.player import RETREAT_OVER
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player(seen_ago=window - 0.2, window_s=window, seen_first=seen_first)  # 0.2 s of it left
    started = time.perf_counter()
    result = p.run(_plan("flow1", [[0, "left", "down"], [1500, "left", "up"]], "retreat"))
    assert 0.1 < time.perf_counter() - started < 0.6  # cut at the window's end, not played its 1.5 s
    assert "error" not in result and result["problems"] == [RETREAT_OVER]
    assert game.sent == [("left", True), ("left", False)]  # let go of when cut
    assert game.fronted == [] and f"her retreat's plan flow1, " in said[0] and f"{window:g} s after the {seen_first}" \
        in said[0]
    late = p.run(_plan("flow2", _tap("left"), "retreat"))
    assert late["error"] == f"{LIE_DETECTOR_ERROR}: her retreat's {window:g} s after the {seen_first} are over"
    assert game.sent == [("left", True), ("left", False)]


def test_with_a_test_seen_first_her_retreat_is_refused_at_once(monkeypatch, tmp_path):
    """A test seen first (the board, the Violetta countdown's window, the quiz, the Truth Booth): no window at all."""
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player(seen_ago=0.1, window_s=0.0, seen_first="mini-game")
    late = p.run(_plan("flow", _tap("left"), "retreat"))
    assert late["error"] == f"{LIE_DETECTOR_ERROR}: the mini-game was seen first: no retreat" and game.sent == []
    assert late["alarm"]["retreat_s"] == 0.0 and late["alarm"]["seen_first"] == "mini-game"


def test_a_test_on_screen_cuts_her_running_retreat_and_refuses_the_next(monkeypatch, tmp_path):
    """Her window closes at once when a test shows (the watchdog's test_on: Alarm.close), before its time is up: her
    retreat running then stops (`halt`: Alarm.closed), its keys let go, its result's error RETREAT_CLOSED; the next is
    refused, nothing pressed."""
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player()  # (8 s left)
    threading.Timer(0.1, p.alarm.close, ("the mini-game is on screen: nothing goes",)).start()
    started = time.perf_counter()
    result = p.run(_plan("flow1", [[0, "left", "down"], [3000, "left", "up"]], "retreat"))
    assert time.perf_counter() - started < 0.6
    assert result["problems"] == [RETREAT_CLOSED] and result["error"] == RETREAT_CLOSED
    assert result["alarm"]["closed"] is True
    assert game.sent == [("left", True), ("left", False)]  # let go of when halted
    late = p.run(_plan("flow2", _tap("left"), "retreat"))
    assert late["error"] == f"{LIE_DETECTOR_ERROR}: the mini-game is on screen: nothing goes"
    assert game.sent == [("left", True), ("left", False)]


class _NoticeAndBoard(LieDetectorSpotter):
    """The mini-game's notice (1.2) and its board at its place (1.05) at once on a frame marked so (its first pixel's
    green 7): the warning seen first, and a test on screen."""

    def scores(self, frame):
        both = int(frame[0, 0, 1]) == 7
        return {"countdown": 0.3, "mini-game notice": 1.2 if both else 0.3, "mini-game": 1.05 if both else 0.3,
                "quiz warning": 0.3, "quiz": 0.3, "truth booth": 0.3}

    near = scores

    def board_at(self, frame):
        return int(frame[0, 0, 1]) == 7


def test_a_test_on_the_sighting_s_own_frame_closes_her_window_before_the_alarm_is_raised(monkeypatch, tmp_path):
    """The review of C18: the sighting's look opened her window by the form seen first, then raised the alarm (its file
    written, its screenshot saved, the page's three beeps: a second and more), and only then closed the window for a
    test on that same frame: a retreat sent meanwhile went. Closed as soon as it's opened now: her retreat's plan sent
    while the alarm is raised is refused, nothing pressed; said once, after the sighting's own line."""
    from gamelab.control.player import allowed_keys
    game = _Game(monkeypatch, tmp_path)
    clean = np.zeros((768, 1366, 3), np.uint8)
    both = clean.copy()
    both[0, 0, 1] = 7
    frames = iter([clean] * 8 + [both])
    flag, keys, said, raised = Alarm(), _keys(), [], []
    p = Player(allowed_keys(keys), "Game", flag, keys=keys, log=lambda m: None)

    def raising(frame):  # (the alarm's raising, and her retreat's next plan meanwhile)
        raised.append((flag.closed.is_set(), flag.seen_first, flag.until - flag.at))
        raised.append(p.run(_plan("flow", [[0, "left", "down"], [300, "left", "up"]], "retreat")))
        return {"reason": "lie_detector"}

    dog = Watchdog("MapleStory", flag, spotter=_NoticeAndBoard(), grab=lambda: next(frames), on_alarm=raising,
                   folder=tmp_path / "lie_detector", log=said.append)
    for look in range(9):
        dog.tick(look * 0.25)
    (closed, first, window), result = raised
    assert (closed, first, window) == (True, "mini-game notice", 9.0)
    assert result["error"] == f"{LIE_DETECTOR_ERROR}: the mini-game is on screen: nothing goes" and game.sent == []
    told = [i for i, m in enumerate(said) if m.startswith("LIE DETECTOR seen (mini-game notice)")
            or "the Lie Detector's test is on screen (mini-game)" in m]
    assert len(told) == 2 and said[told[0]].startswith("LIE DETECTOR seen")  # (the sighting's line first)
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)


def test_a_test_on_the_sighting_s_own_frame_files_no_window(alarm_file, monkeypatch, tmp_path):
    """Her window closed on the sighting's own frame (a test on it), the alarm file it raises says none (its
    `retreat_s` 0, as one raised again once it's closed: Watchdog._raise_again), and client.alarm_retreat gives none:
    a retreat raised by check_alarm (no refusal's payload) takes its window from the file. It had the window the form
    seen first opened (9 s for the notice, the player giving none), and such a retreat planned for 9 s and said so
    before its first plan was refused (the review of C18). The form seen first is the file's still."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    clean = np.zeros((768, 1366, 3), np.uint8)
    both = clean.copy()
    both[0, 0, 1] = 7
    frames = iter([clean] * 8 + [both])
    flag = Alarm()
    dog = Watchdog("MapleStory", flag, spotter=_NoticeAndBoard(), grab=lambda: next(frames),
                   folder=tmp_path / "lie_detector", log=lambda m: None)
    for look in range(9):
        dog.tick(look * 0.25)
    info = json.loads(alarm_file.read_text())
    assert flag.closed.is_set() and (info["seen_first"], info["retreat_s"]) == ("mini-game notice", 0.0)
    assert client.alarm_retreat()[1:] == (0.0, "mini-game notice")
    dog.recording.finish("stopped")
    assert dog.recording.join(timeout=10)


class _NoticeThenBoard(LieDetectorSpotter):
    """The mini-game's notice alone (1.2) on a frame marked so (its first pixel's green 4), its board at its place
    (1.25) on one marked 2: the warning seen first, then its test."""

    def scores(self, frame):
        mark = int(frame[0, 0, 1])
        return {"countdown": 0.3, "mini-game notice": 1.2 if mark == 4 else 0.3,
                "mini-game": 1.25 if mark == 2 else 0.3, "quiz warning": 0.3, "quiz": 0.3, "truth booth": 0.3}

    near = scores

    def board_at(self, frame):
        return int(frame[0, 0, 1]) == 2

    def countdown_at(self, frame):
        return None


def _marked(mark: int) -> np.ndarray:
    frame = np.zeros((768, 1366, 3), np.uint8)
    frame[0, 0, 1] = mark
    return frame


def test_the_test_s_first_look_closes_her_window_before_it_writes_the_alarm_file(alarm_file, monkeypatch, tmp_path):
    """The second review of C18: the look that first sees the test (a form new to the cycle) wrote it into the alarm
    file's `forms` (alarm.update_alarm: the file read, a file of its own put in its place, tried again for up to half a
    second while a reader holds it) and only then closed her window: 8 keys of her retreat went with the test on
    screen. Closed first now: her window is closed when the forms are written, however long that takes. And with the
    alarm cleared by a person while the test is on screen, raised again by that look: its file says no window left,
    not what was left before the test."""
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    writes, real = [], alarm.update_alarm
    looking = {"flag": None}

    def update(**fields):
        writes.append(looking["flag"].closed.is_set())
        time.sleep(0.2)  # (its replace tried again while a reader holds the file)
        return real(**fields)
    monkeypatch.setattr(alarm, "update_alarm", update)
    for again in (False, True):
        writes.clear()
        shown = {"frame": _marked(0)}
        flag = looking["flag"] = Alarm()
        dog = Watchdog("MapleStory", flag, spotter=_NoticeThenBoard(), grab=lambda: shown["frame"],
                       folder=tmp_path / f"lie_detector{again}", log=lambda m: None)
        for look in range(8):
            dog.tick(look * 0.25)
        shown["frame"] = _marked(4)
        dog.tick(2.0)  # (the sighting: her 9 s, the file written)
        info = json.loads(alarm_file.read_text())
        assert (info["forms"], info["retreat_s"]) == (["mini-game notice"], 9.0) and not flag.closed.is_set()
        if again:
            alarm_file.unlink()  # (a person ran clear-alarm, the test still to come)
        shown["frame"] = _marked(2)
        dog.tick(2.25)  # (the board: its test on screen)
        info = json.loads(alarm_file.read_text())
        assert flag.closed.is_set() and info["forms"] == ["mini-game", "mini-game notice"]
        if again:  # (raised again, its `at` now: no window left in it, its test on screen)
            assert writes == [] and info["retreat_s"] == 0.0
        else:
            assert writes == [True] and info["retreat_s"] == 9.0
        dog.recording.finish("stopped")
        assert dog.recording.join(timeout=10)
        alarm_file.unlink()


def test_a_later_cycle_under_the_same_alarm_says_its_window_was_the_first_s(alarm_file, monkeypatch, tmp_path):
    """An alarm not cleared after its cycle (the Truth Booth's lock, an alarm file that couldn't be written; here
    `auto_resume` off) keeps its window, its first cycle's: a later cycle's sighting opens none of its own (Alarm.open),
    and its line says what the first's still lets through, or that it was the first's, not that how long the warning
    had been up isn't known (the second review of C18). Its file says no window (retreat_s 0)."""
    from gamelab.control.player import FIRST_WINDOW
    monkeypatch.setattr(alarm, "page", lambda title, text: None)
    said, shown, clock = [], {"frame": _marked(0)}, {"t": 0.0}
    flag = Alarm()
    dog = Watchdog("MapleStory", flag, spotter=_NoticeThenBoard(), grab=lambda: shown["frame"],
                   folder=tmp_path / "lie_detector", log=said.append, end_s=1.0, auto_resume=False)

    def looks(mark: int, n: int) -> None:
        shown["frame"] = _marked(mark)
        for _ in range(n):
            dog.tick(clock["t"])
            clock["t"] += 0.25

    def sighted() -> str:
        return [m for m in said if m.startswith("LIE DETECTOR seen")][-1]
    looks(0, 8)
    looks(4, 1)  # (the first cycle's sighting: her 9 s)
    assert flag.retreat_left()[0] > 8.5 and dog.no_window is None
    assert "for 9 s, the mini-game notice seen first" in sighted()
    for later in range(2):
        looks(0, 12)  # (3 s off the screen: its cycle over, its alarm kept)
        assert dog.cycle_t0 is None and flag.is_set() and alarm_file.exists()
        if later:  # (the first's window over: none left of it)
            flag.until = time.monotonic() - 0.1
        looks(4, 1)  # (a later cycle's sighting, under the same alarm)
        line = sighted()
        assert dog.no_window == FIRST_WINDOW and dog.retreat_s == 0.0, line
        assert json.loads(alarm_file.read_text())["retreat_s"] == 0.0
        assert "how long it had been up" not in line and "for 9 s" not in line, line
        if later:
            assert f"nothing at all: {FIRST_WINDOW})" in line, line
        else:
            assert "Lie Detector cursor's and OK's, for the " in line, line
            assert " s left of her 9 s after the mini-game notice, the first Lie Detector's under this alarm" in line
    dog.recording.finish("stopped")
    for rec in [*dog.ended, dog.recording]:
        assert rec.join(timeout=10)


def test_her_window_s_end_is_counted_from_when_its_time_left_was_taken(monkeypatch, tmp_path):
    """The review of C18: Player.run took her window's time left, checked the plan (its log line written, the alarm
    keys file read again), and counted her window's end from after that: a slow log (0.5 s a line here: a busy disk)
    moved it that much later, her keys sent past it. Counted from the instant the time left is from: with 0.2 s left
    nothing goes; with 0.8 s her key goes down within it and is let go at its end, not 0.5 s after."""
    from gamelab.control import player as player_mod
    from gamelab.control.player import RETREAT_OVER, allowed_keys
    _Game(monkeypatch, tmp_path)
    sent = []
    monkeypatch.setattr(player_mod.win32, "send_key",
                        lambda key, down: sent.append((time.monotonic(), key.name, down)))
    keys = _keys()
    for left in (0.2, 0.8):
        sent.clear()
        flag = Alarm()
        flag.set()
        flag.at = time.monotonic() - (9.0 - left)
        flag.open("mini-game notice", 9.0)
        p = Player(allowed_keys(keys), "Game", flag, keys=keys, log=lambda m: time.sleep(0.5))
        result = p.run(_plan("flow", [[0, "left", "down"], [1500, "left", "up"]], "retreat"))
        assert "error" not in result and result["problems"] == [RETREAT_OVER], left
        assert all(t < flag.until for t, name, down in sent if down), (left, sent, flag.until)
        if left == 0.2:
            assert sent == []
        else:
            assert [s[1:] for s in sent] == [("left", True), ("left", False)]
            assert sent[-1][0] - flag.until < 0.3, (sent, flag.until)  # (let go at her window's end, not 0.5 s on)


def test_a_retreat_halted_by_the_test_raises_at_the_client(alarm_file):
    """A plan halted by her window's closing ends with an error, not only a problem (RETREAT_CLOSED, which starts with
    the Lie Detector's error): client.wait raises LieDetectorAlarm on it at once, with her window, so her retreat ends
    there (behavior.retreat._away); her retreat cut at her window's end (RETREAT_OVER) is a problem alone, as before."""
    from gamelab.control.player import RETREAT_OVER
    assert RETREAT_CLOSED.startswith(LIE_DETECTOR_ERROR) and INPUT_CLOSED.startswith(LIE_DETECTOR_ERROR)
    window = {"age": 4.2, "retreat_s": 9.0, "seen_first": "mini-game notice", "closed": True}
    client.OUTBOX.mkdir(parents=True, exist_ok=True)
    pid = client.send(_tap("left"), name="flow", kind="retreat")
    (client.OUTBOX / f"{pid}.json").write_text(json.dumps({"sent": [[0, "left", "down"]], "problems": [RETREAT_CLOSED],
                                                           "error": RETREAT_CLOSED, "alarm": window}))
    with pytest.raises(client.LieDetectorAlarm, match="its countdown has run out") as got:
        client.wait(pid, timeout=1)
    assert got.value.alarm == window
    pid = client.send(_tap("left"), name="flow", kind="retreat")
    (client.OUTBOX / f"{pid}.json").write_text(json.dumps({"sent": [[0, "left", "down"]], "problems": [RETREAT_OVER]}))
    assert client.wait(pid, timeout=1)["problems"] == [RETREAT_OVER]


def _lie_plans():
    """The Lie Detector's three plans as their modules send them (control.lie_tracking, control.violetta_live): the
    cursor's move on the board, Violetta's answer click, the pass's OK click."""
    return [("cursor", alarm.LIE_CURSOR, [[0, "mouse", 309, 182]]),
            ("answer", alarm.LIE_CURSOR, [[0, "mouse", 527, 505], [1000, "lbutton", "down"], [1080, "lbutton", "up"]]),
            ("ok", alarm.LIE_OK, [[0, "mouse", 784, 430], [1000, "lbutton", "down"], [1080, "lbutton", "up"]])]


def _lie_player(monkeypatch, tmp_path, **kw):
    """_alarmed_player, its pointer moves and clicks kept (`game.sent`), the game under the pointer."""
    from gamelab.control import player as player_mod
    game = _Game(monkeypatch, tmp_path)
    monkeypatch.setattr(player_mod.window, "move_cursor",
                        lambda x, y, wait, played: game.sent.append(("move", x, y)) or wait(time.perf_counter()))
    monkeypatch.setattr(player_mod.window, "pointer_on", lambda hwnd: True)
    p, said = _alarmed_player(**kw)
    return game, p


@pytest.mark.parametrize("name, kind, events", _lie_plans(), ids=lambda v: v if isinstance(v, str) else "")
@pytest.mark.parametrize("how", ["closed", "run out"])
def test_with_the_countdown_run_out_a_lie_cursor_plan_is_refused_and_sends_nothing(monkeypatch, tmp_path, alarm_file,
                                                                                    name, kind, events, how):
    """Decision 1 (the user's words, 2026-11-16: "at count down exhaustion, stop every input"; owner question 34): once
    her window is over (the countdown less its second) or a test is on screen (Alarm.closed), the Lie Detector cursor's
    and OK's plans are refused too (alarm_refusal's gate, INPUT_CLOSED, ahead of their kinds' own checks), nothing sent;
    client.wait raises LieDetectorAlarm on it, which their modules take as a failed plan. Within her window they go as
    they did (tests/test_violetta.py)."""
    game, p = _lie_player(monkeypatch, tmp_path, **({"seen_ago": 9.5} if how == "run out" else {}))
    if how == "closed":
        p.alarm.close("the countdown is on screen: nothing goes")
    plan = {"id": name, "kind": kind, "events": events, "focus": False, "capture": {"lead_ms": 0}}
    result = p.run(plan)
    assert result["error"] == INPUT_CLOSED and game.sent == [] and game.fronted == []
    assert result["alarm"]["seen_first"] == "mini-game notice"
    client.OUTBOX.mkdir(parents=True, exist_ok=True)
    pid = client.send(events, name=name, kind=kind, focus=False, lead_ms=0)
    (client.OUTBOX / f"{pid}.json").write_text(json.dumps(result))
    with pytest.raises(client.LieDetectorAlarm, match="no input of any kind"):
        client.wait(pid, timeout=1)
    from gamelab.control.player import alarm_refusal
    assert alarm_refusal(plan, None, 5.0) is None and alarm_refusal(plan, None, 5.0, closed=True) == INPUT_CLOSED


def test_a_lie_cursor_plan_playing_when_the_test_shows_is_halted(monkeypatch, tmp_path):
    """A Lie Detector cursor's click let through within her window (Violetta's answer, its button down 1 s in) is halted
    when a test shows (Alarm.closed set from another thread mid-plan): nothing more is sent, the button never pressed,
    and its result's error is RETREAT_CLOSED (client.wait raises)."""
    game, p = _lie_player(monkeypatch, tmp_path)
    _, kind, events = _lie_plans()[1]
    threading.Timer(0.2, p.alarm.close, ("the countdown is on screen: nothing goes",)).start()
    started = time.perf_counter()
    result = p.run({"id": "answer", "kind": kind, "events": events, "focus": False, "capture": {"lead_ms": 0}})
    assert time.perf_counter() - started < 0.8
    assert result["error"] == RETREAT_CLOSED and result["problems"] == [RETREAT_CLOSED]
    assert game.sent == [("move", 527, 505)]  # (its pointer moved at 0; no click after the close)


def test_a_lie_cursor_plan_playing_when_her_window_ends_is_cut_there(monkeypatch, tmp_path):
    """... and at her window's end with no test seen (the countdown run out: the 2026-11-05 quiz the spotter didn't
    know): cut there, the button never pressed, the error RETREAT_CLOSED (not her retreat's RETREAT_OVER: past it no
    input of any kind goes)."""
    game, p = _lie_player(monkeypatch, tmp_path, seen_ago=8.7)  # (0.3 s left)
    _, kind, events = _lie_plans()[2]
    started = time.perf_counter()
    result = p.run({"id": "ok", "kind": kind, "events": events, "focus": False, "capture": {"lead_ms": 0}})
    assert 0.2 < time.perf_counter() - started < 0.8
    assert result["error"] == RETREAT_CLOSED and result["problems"] == [RETREAT_CLOSED]
    assert game.sent == [("move", 784, 430)]


def test_a_refusal_before_the_alarm_file_exists_carries_the_window(alarm_file, monkeypatch, tmp_path):
    """The watchdog sets the alarm and opens her window a few ms before it writes the alarm file: a plan refused then
    (no ALARM.json yet) carries her window (`alarm`: Alarm.payload, the player's clock), and client.wait's
    LieDetectorAlarm keeps it (`.alarm`), for her retreat to take its window from (behavior.retreat.
    lie_detector_window). A plain Event alarm gives the error alone, as before."""
    game = _Game(monkeypatch, tmp_path)
    p, said = _alarmed_player(seen_ago=0.4)
    result = p.run({"id": "throw", "events": _tap("ctrl"), "capture": {"lead_ms": 0}})
    assert not alarm_file.exists() and game.sent == []
    assert result["error"] == LIE_DETECTOR_ERROR
    assert set(result["alarm"]) == {"age", "retreat_s", "seen_first", "closed"}
    assert 0.4 <= result["alarm"]["age"] < 1.0 and result["alarm"]["retreat_s"] == 9.0
    assert result["alarm"]["seen_first"] == "mini-game notice" and result["alarm"]["closed"] is False
    pid = client.send([], name="x")
    client.OUTBOX.mkdir(parents=True, exist_ok=True)
    (client.OUTBOX / f"{pid}.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(client.LieDetectorAlarm, match="Lie Detector on screen") as got:
        client.wait(pid, timeout=1)
    assert got.value.alarm == result["alarm"]
    plain = threading.Event()
    plain.set()
    assert Player({}, "Game", plain).run({"events": []}) == {"error": LIE_DETECTOR_ERROR}
    unopened = Alarm()
    unopened.set()  # (its window not opened yet: the file not written either)
    assert Player({}, "Game", unopened).run({"events": []}) == {"error": LIE_DETECTOR_ERROR}


def test_an_alarm_file_being_put_in_its_place_is_no_window_of_0_s(alarm_file, monkeypatch):
    """The second review of C18: Windows refuses a read of the alarm file while the watchdog puts a new one in its place
    (alarm._write's os.replace, at the sighting and again with its screenshot), and client.alarm_retreat took such a
    read for an alarm with no window (alarm_info's {"reason": "unknown"}): 0 s, her retreat nowhere, "the form ... isn't
    known: no retreat" (471 of 111,613 reads across two processes). A file there that can't be read whole as an alarm's
    is a window not known yet (None): lie_detector_window looks again, and her 9 s come from the file once it's read.
    One read whole with no `retreat_s` (`watch --lie-detector`'s, the window fix's) is still none (0); no file, None."""
    from gamelab.behavior import retreat
    alarm._write({"reason": "lie_detector", "at": round(time.time() - 0.5, 3), "seen_first": "mini-game notice",
                  "retreat_s": 9.0, "forms": ["mini-game notice"]})
    refused = {"reads": 1}

    class Replaced(type(alarm_file)):  # (its read refused once, as Windows refuses it while it's put in its place)
        def read_text(self, *args, **kwargs):
            if refused["reads"]:
                refused["reads"] -= 1
                raise PermissionError(13, "The process cannot access the file because it is being used by another "
                                          "process")
            return super().read_text(*args, **kwargs)
    for mod in (alarm, client):  # (whoever reads it: alarm_info had)
        monkeypatch.setattr(mod, "ALARM", Replaced(alarm_file))
    real, got = client.alarm_retreat, []
    monkeypatch.setattr(client, "alarm_retreat", lambda: got.append(real()) or got[-1])
    seen, window, form, closed = retreat.lie_detector_window(None)
    assert got[0] is None and len(got) == 2 and (window, form, closed) == (9.0, "mini-game notice", False)
    assert 0.5 <= time.monotonic() - seen < 2.0  # (seen when it was raised, not when its file was read)
    for text in ('{"reason": "lie_detector", "at": 17', "[1, 2]", ""):  # (half a file, not an alarm's, empty)
        alarm_file.write_text(text, encoding="utf-8")
        assert real() is None, text
    alarm_file.write_text(json.dumps({"reason": "lie_detector", "at": round(time.time() - 2.0, 3)}), encoding="utf-8")
    age, window, form = real()
    assert 1.9 < age < 3.0 and (window, form) == (0.0, None)
    alarm_file.unlink()
    assert real() is None


def test_with_the_alarm_file_up_but_unseen_by_the_player_its_kinds_go_by_the_alarm_s_rules(monkeypatch, tmp_path,
                                                                                           alarm_file):
    """Review, 2026-10-24: a plan with a kind gets past the client's check of the alarm file, and a player whose own
    watchdog hadn't seen the Lie Detector (`watch --lie-detector` raised it) played it as any: the game brought to the
    front while the test was answered, no limit, no window, no key check. Her window is the file's (`at`,
    `retreat_s`, `seen_first`); a file without `retreat_s` (`watch --lie-detector`'s, the window fix's) gives none."""
    from gamelab.control import player as player_mod
    from gamelab.control.player import allowed_keys
    game = _Game(monkeypatch, tmp_path)
    keys, said = _keys(), []
    p = Player(allowed_keys(keys), "Game", Alarm(), keys=keys, log=said.append)  # its own alarm not set
    alarm_file.write_text(json.dumps({"reason": "lie_detector", "at": time.time() - 2.0,
                                      "seen_first": "mini-game notice", "retreat_s": 9.0}), encoding="utf-8")
    assert "error" not in p.run(_plan("flow", [[0, "left", "down"], [100, "left", "up"]], "retreat"))
    assert "isn't one of her moves' keys" in p.run(_plan("flow2", _tap("ctrl"), "retreat"))["error"]
    assert "only her retreat" in p.run(_plan("food", _tap("u"), "pet_food"))["error"]
    assert game.fronted == [] and game.sent == [("left", True), ("left", False)]
    assert said[0].startswith("Lie Detector alarm up (its file's; this player hasn't seen it): her retreat's plan "
                              "flow, ")
    assert "of her 9 s after the mini-game notice" in said[0]
    # Seen past the window by the file's `at`; or a file with no window (none written: no retreat); or when isn't known.
    alarm_file.write_text(json.dumps({"at": time.time() - 9.5, "seen_first": "mini-game notice", "retreat_s": 9.0}),
                          encoding="utf-8")
    assert "are over" in p.run(_plan("flow3", _tap("left"), "retreat"))["error"]
    alarm_file.write_text(json.dumps({"reason": "lie_detector (seen by watch)", "at": time.time() - 1.0}),
                          encoding="utf-8")
    assert "no retreat" in p.run(_plan("flow4", _tap("left"), "retreat"))["error"]
    alarm_file.write_text(json.dumps({"reason": "lie_detector"}), encoding="utf-8")
    assert "isn't known" in p.run(_plan("flow5", _tap("left"), "retreat"))["error"]
    assert game.sent == [("left", True), ("left", False)]
    # The file gone, a plan of a kind plays as any (the game brought forward if it asks).
    alarm_file.unlink()
    monkeypatch.setattr(player_mod.win32, "foreground_title", lambda: "Game" if game.fronted else "other")
    assert "error" not in p.run(_plan("flow6", _tap("left"), "retreat"))
    assert game.fronted == ["Game"]


def test_a_plan_running_when_the_alarm_goes_off_is_stopped_whatever_its_kind(monkeypatch, tmp_path):
    from gamelab.control.player import allowed_keys
    game = _Game(monkeypatch, tmp_path)
    flag, keys = Alarm(), _keys()
    p = Player(allowed_keys(keys), "Game", flag, keys=keys, log=lambda m: None)
    threading.Timer(0.1, flag.set).start()
    started = time.perf_counter()
    result = p.run(_plan("flow", [[0, "left", "down"], [3000, "left", "up"]], "retreat"))
    assert time.perf_counter() - started < 1.0 and result["error"] == LIE_DETECTOR_ERROR
    assert game.sent == [("left", True), ("left", False)]


def test_the_client_hands_the_lie_cursor_to_the_player_without_focus_capture_or_input_else(alarm_file, monkeypatch):
    from gamelab.control import alarm as alarm_mod
    alarm_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(client, "done", lambda pid: True)
    monkeypatch.setattr(client, "wait",
                        lambda pid, timeout: {"sent": [[0, "mouse", 309, 182]], "problems": [],
                                              "trail": [[1700000000.0, 300, 170], [1700000000.008, 309, 182]]})
    trail = []
    assert client.move_lie_cursor(309, 182, active=lambda: True, trail=trail) is True
    assert trail == [[1700000000.0, 300, 170], [1700000000.008, 309, 182]]  # the player's, handed back
    path = next(client.INBOX.glob("*lie_cursor*.json"))
    plan = json.loads(path.read_text(encoding="utf-8"))
    assert plan == {"events": [[0, "mouse", 309, 182]],
                    "capture": {"fps": 0, "duration_ms": 0, "scale": 1, "lead_ms": 0},
                    "focus": False, "kind": alarm_mod.LIE_CURSOR}
    assert client.cancel(path.stem)  # test plan only: no player is running


def test_an_inactive_lie_cursor_is_withdrawn_without_waiting_for_a_result(alarm_file, monkeypatch):
    alarm_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(client, "done", lambda pid: False)

    def no_wait(pid, timeout):
        raise AssertionError("a plan never picked up has no result to wait for")

    monkeypatch.setattr(client, "wait", no_wait)
    assert client.move_lie_cursor(309, 182, active=lambda: False) is False
    assert not list(client.INBOX.glob("*lie_cursor*.json"))


def test_an_inactive_lie_cursor_already_running_is_cancelled_and_collected(monkeypatch):
    calls = []
    monkeypatch.setattr(client, "send", lambda *a, **kw: "cursor1")
    monkeypatch.setattr(client, "done", lambda pid: False)
    monkeypatch.setattr(client, "cancel", lambda pid: calls.append(("cancel", pid)) or False)
    monkeypatch.setattr(client, "wait", lambda pid, timeout: calls.append(("wait", pid)) or {
        "problems": ["cancelled"], "trail": [[1700000000.0, 300, 170]]})
    trail = []
    assert client.move_lie_cursor(309, 182, active=lambda: False, trail=trail) is False
    assert calls == [("cancel", "cursor1"), ("wait", "cursor1")]
    assert trail == [[1700000000.0, 300, 170]]  # as far as it went


def test_the_client_sends_only_the_named_kinds_with_the_alarm_up(alarm_file):
    alarm_file.write_text(json.dumps({"reason": "lie_detector", "time": "2026-10-24 21:02:00",
                                      "at": time.time() - 2.0}), encoding="utf-8")
    with pytest.raises(client.LieDetectorAlarm):
        client.send(_tap("ctrl"), name="throw")
    with pytest.raises(ValueError):
        client.send(_tap("u"), name="x", kind="throw")
    with pytest.raises(ValueError, match="no plan kind 'pet_food'"):  # (no pet food under the alarm: decision 1)
        client.send(_tap("u"), name="pet_food", kind="pet_food")
    pid = client.send(_tap("left"), name="flow", kind="retreat")
    plan = json.loads((client.INBOX / f"{pid}.json").read_text(encoding="utf-8"))
    assert plan["kind"] == "retreat" and plan["events"] == _tap("left") and plan["focus"] is False
    assert client.alarm_up() and 1.9 < client.alarm_age() < 5.0
    # Waited for, it isn't withdrawn as a plan without a kind is (the player decides): no player, no answer.
    with pytest.raises(client.PlayerError, match="no result"):
        client.wait(pid, timeout=0.05)
    alarm_file.unlink()
    assert not client.alarm_up() and client.alarm_age() is None


def test_a_plan_refused_for_the_lie_detector_raises_its_alarm_even_before_its_file_is_written(alarm_file):
    for error in (LIE_DETECTOR_ERROR, f"{LIE_DETECTOR_ERROR}: her retreat's 9 s after the mini-game notice are over"):
        pid = client.send([], name="x")
        client.OUTBOX.mkdir(parents=True, exist_ok=True)
        (client.OUTBOX / f"{pid}.json").write_text(json.dumps({"error": error}), encoding="utf-8")
        with pytest.raises(client.LieDetectorAlarm, match="Lie Detector on screen"):
            client.wait(pid, timeout=1)


# --- her keys followed to where the game has them (control.keymap): the alarm's allowance by the file's keys ----------

def _followed_player(tmp_path, names: dict | None, seen_ago: float = 1.0, unsafe=None):
    """A player with the alarm up 1 s ago, her window the notice's 9 s, config.toml's keys (_keys), and an alarm keys
    file holding `names` (None: no file) that it reads again whenever it changes (alarm.AlarmKeys)."""
    from gamelab.control import alarm as alarm_mod
    from gamelab.control.player import allowed_keys
    path = tmp_path / "alarm_keys.json"
    if names is not None:
        path.write_text(json.dumps({"keys": names, "character": "thief", "at": "2026-10-28 16:00:00"}),
                        encoding="utf-8")
    flag, said = Alarm(), []
    flag.set()
    flag.at = time.monotonic() - seen_ago
    flag.open("mini-game notice", 9.0)
    keys = _keys()
    p = Player(allowed_keys(keys), "Game", flag, keys=keys, log=said.append, keys_file=path,
               unsafe=alarm_mod.ALARM_UNSAFE if unsafe is None else unsafe)
    return p, said, path


def test_with_her_keys_followed_the_alarm_still_lets_through_only_her_moves(monkeypatch, tmp_path):
    """Her jump followed onto C and her pet food onto I (the game's Key Bindings read: control.keymap.publish wrote the
    file): with the alarm up the player takes her retreat's moves by C, and nothing else: not her old jump (Alt now does
    something else in the game), not her attack, Lucky Seven, pick-up, no mouse, and no pet food on either key (decision
    1: none with the alarm up; the file keeps its pet_food field until S4)."""
    game = _Game(monkeypatch, tmp_path)
    p, said, _ = _followed_player(tmp_path, {"jump": "c", "pet_food": "i"})
    run = [[0, "left", "down"], [100, "c", "down"], [140, "c", "up"], [600, "left", "up"]]
    assert "error" not in p.run(_plan("flow", run, "retreat"))
    assert game.sent == [("left", True), ("c", True), ("c", False), ("left", False)]
    for pid, events, kind in (("old_jump", _tap("alt"), "retreat"), ("attack", _tap("ctrl"), "retreat"),
                              ("l7", _tap("shift"), "retreat"), ("pick", _tap("z"), "retreat"),
                              ("food", _tap("i"), "pet_food"), ("old_food", _tap("u"), "pet_food"),
                              ("food_tap", _tap("i"), None), ("click", _tap("lbutton"), "retreat"),
                              ("food_jump", _tap("c"), "pet_food"), ("hunt", _tap("c"), None)):
        assert p.run(_plan(pid, events, kind))["error"].startswith(LIE_DETECTOR_ERROR), pid
    assert len(game.sent) == 4
    assert any("from alarm_keys.json: left left, right right, jump c, up up, down down, pet_food i" in line
               for line in said)


@pytest.mark.parametrize("names, why", [
    ({"jump": "c", "attack": "a"}, "not only her moves and pet food"),        # another of her keys: never the file's
    ({"jump": "1"}, "a key not pressed with the alarm up"),                    # a digit (the Violetta quiz's buttons)
    ({"pet_food": "enter"}, "a key not pressed with the alarm up"),            # Enter (a form's)
    ({"jump": "esc"}, "a key not pressed with the alarm up"),
    ({"jump": "f2"}, "a key not pressed with the alarm up"),                   # a reserved key (config.toml [hotkeys])
    ({"jump": "left"}, "two of her moves on one key"),
    ({"pet_food": "alt"}, "her pet food on one of her moves' keys"),
    ({"jump": None}, "her arrows or jump on no key"),
    ({"jump": "lbutton"}, "not a key config.toml can name"),
    ({"jump": 7}, "not a key config.toml can name"),
])
def test_an_alarm_keys_file_not_as_her_keys_can_be_is_left_out(monkeypatch, tmp_path, names, why):
    """A file that doesn't hold only her moves' and pet food's keys as they can be (alarm.alarm_keys_problem) is left
    out, said once, and config.toml's keys stand: what goes with the alarm up never widens."""
    from gamelab.control import alarm as alarm_mod
    game = _Game(monkeypatch, tmp_path)
    p, said, _ = _followed_player(tmp_path, names, unsafe=(*alarm_mod.ALARM_UNSAFE, "f1", "f2", "f3", "f4", "f12"))
    assert p.allowance() == _keys() and why in p.alarm_keys.why
    assert "error" not in p.run(_plan("flow", _tap("alt"), "retreat"))   # (config.toml's moves)
    assert p.run(_plan("x", _tap("a"), "retreat"))["error"].startswith(LIE_DETECTOR_ERROR)
    assert sum("left out" in line for line in said) == 1 and game.sent == [("alt", True), ("alt", False)]


def test_the_player_reads_the_alarm_keys_file_again_when_it_changes(monkeypatch, tmp_path):
    """No file: config.toml's. Written (a hunt followed her jump): the file's, at the next plan, without the player
    started again (its UAC click). Broken or gone: config.toml's again."""
    _Game(monkeypatch, tmp_path)
    p, said, path = _followed_player(tmp_path, None)
    assert p.allowance().jump.name == "alt"
    path.write_text(json.dumps({"keys": {"jump": "c"}}), encoding="utf-8")
    assert p.allowance().jump.name == "c" and p.allowance().left.name == "left"
    path.write_text("{not json", encoding="utf-8")
    assert p.allowance().jump.name == "alt" and "not read" in p.alarm_keys.why
    path.unlink()
    assert p.allowance().jump.name == "alt" and p.alarm_keys.why is None


def test_a_player_without_the_file_takes_config_toml_s_keys_as_before():
    from gamelab.control.player import Alarm, allowed_keys
    keys = _keys()
    p = Player(allowed_keys(keys), "Game", Alarm(), keys=keys)
    assert p.alarm_keys is None and p.allowance() is keys
