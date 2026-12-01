"""Her pet kept fed (behavior.pet): its fullness read off her Character Info, fed while low, the window closed; and a
plan's name as the player keeps it."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from maplehelper import keys

from gamelab import paths
from gamelab.behavior import pet
from gamelab.behavior.pet import PetCare, read_fullness
from gamelab.control import client
from gamelab.screen import geometry

NATIVE = geometry(1366, 768)  # full-size looks at the game's own size


def _row(text, x, y, half=20, height=20):
    return SimpleNamespace(text=text, score=1.0, x=x, y=y, height=height, left=x - half, right=x + half)


def _rows(fullness, level=24, name="BugBaby", shown=True):
    """What the OCR read off the window (nm_pet3, nm_pet7, at the px it gave): its title, the name under its portrait,
    LEVEL; the pet panel with the fullness as given if `shown`, else its SHOW PET INFO button (read garbled, as the OCR
    read it)."""
    rows = [_row("CHARACTER INFO", 299, 190, 40), _row(name, 318, 314, 25),
            _row("LEVEL", 414, 238, 20), _row(str(level), 464, 238, 7)]
    if not shown or fullness is None:
        return rows + [_row("SHO U PET IHFO", 528, 344, 40)]
    return rows + [_row("TYPE", 414, 360, 15), _row("Snail", 470, 360, 15),
                   _row("CLOSENESS", 414, 397, 30), _row("8", 464, 397, 5),
                   _row("FULLNESS", 414, 418, 30), _row(str(fullness), 464, 418, 10)]


class _Game:
    """The window open or not (hers, or another player's: `theirs`), its fullness, and what the stack pressed."""

    def __init__(self, fullness, opens=True, theirs=False, shown=True):
        self.fullness, self.opens, self.theirs, self.shown = fullness, opens, theirs, shown
        self.open, self.plans = False, []

    def read(self, image):
        if image.shape[0] < 60:  # her bottom bar's name box: her job above her name
            return [_row("Rogue", 30, 8), _row("BugBaby", 36, 21)]
        if not self.open:
            return [_row("Quest Helper", 30, 1)]
        if self.theirs:
            return _rows(None, level=20, name="Lioryl", shown=False)
        return _rows(self.fullness, shown=self.shown)


class _Actions:
    def __init__(self, game, pet_food=True):
        self.game = game
        self.keys = SimpleNamespace(pet_food=keys.parse("u") if pet_food else None)

    def feed_pet(self):
        self.game.plans.append("pet_food")
        self.game.fullness = min(100, self.game.fullness + 30)
        return True

    def play(self, events, name):
        self.game.plans.append(name)
        if name == "pet_info" and self.game.opens:
            assert [e[1] for e in events].count("lbutton") == 4  # a double-click
            self.game.open = True
        if name == "pet_close":
            self.game.open = False
        if name == "pet_panel":
            self.game.shown = True


class _Eyes:
    def __init__(self, tag=(922, 540)):
        self.tag = tag

    def look(self):
        return SimpleNamespace(tag=self.tag, geo=NATIVE)

    def _capture(self):
        return np.zeros((768, 1366, 3), np.uint8)


@pytest.fixture
def state(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "PET", tmp_path / "pet.json")
    monkeypatch.setattr(pet, "SETTLE_S", 0)
    monkeypatch.setattr(pet.telemetry, "emit", lambda *a, **k: None)
    return tmp_path / "pet.json"


def test_the_fullness_is_read_off_the_panel_and_nothing_without_it():
    game = _Game(39)
    game.open = True
    assert read_fullness(np.zeros((768, 1366, 3), np.uint8), game) == 39
    game.open = False
    assert read_fullness(np.zeros((768, 1366, 3), np.uint8), game) is None


def test_a_hungry_pet_is_fed_until_it_is_full_enough_and_the_window_closed(state):
    game = _Game(9)
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    assert care.check() == 99
    assert game.plans == ["pet_info", "pet_food", "pet_food", "pet_food", "pet_close"]
    assert not game.open
    saved = json.loads(state.read_text())
    assert saved == {"checked": 1000.0, "fed": 1000.0, "fullness": 99, "level": 99.0, "at": 1000.0, "read_at": 1000.0}


def test_a_fed_pet_gets_no_food_and_its_window_is_closed(state):
    game = _Game(75)
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    assert care.check() == 75
    assert game.plans == ["pet_info", "pet_close"]
    assert "fed" not in json.loads(state.read_text())


def test_esc_is_never_pressed_without_the_window_open_and_food_comes_only_after_a_long_while(state):
    game = _Game(50, opens=False)  # her tag found, but the window doesn't open (someone in the way)
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    state.write_text(json.dumps({"fed": 1000.0 - 60}))
    assert care.check() is None
    assert game.plans == ["pet_info"]  # no Esc: it would open the game menu
    care.clock = lambda: 1000.0 + pet.FALLBACK_S
    assert care.check() is None
    assert game.plans == ["pet_info", "pet_info", "pet_food"]


def test_a_look_that_fails_its_checks_in_a_check_has_nothing_pressed_on_it_and_leaves_it_for_later(state):
    """A look or capture not of the game as expected (perception.framecheck.BadLook) inside a check: before, it escaped
    the hunt's pause (Hunt.run waits out only LookLost) and stopped the hunt. Nothing is pressed on it, not even an
    Esc it can't see a window for, nor the food that's otherwise given once FALLBACK_S passed, and it's tried again
    RETRY_S later."""
    from gamelab.perception.framecheck import BadLook, Problem
    game = _Game(50)

    class Eyes(_Eyes):
        def _capture(self):  # (the window opened by the double-click, then the game window moved)
            if game.open:
                raise BadLook(Problem("moved", "the game window moved while it was captured"))
            return super()._capture()

    said = []
    care = PetCare(_Actions(game), Eyes(), ocr=game, log=said.append, clock=lambda: 1000.0 + pet.FALLBACK_S)
    assert care.check() is None
    assert game.plans == ["pet_info"] and said == ["pet: its fullness couldn't be read: the game window moved while it "
                                                   "was captured"]
    assert json.loads(state.read_text())["retry_at"] == 1000.0 + pet.FALLBACK_S + pet.RETRY_S


def test_another_player_s_window_is_closed_and_the_check_tried_again_soon(state):
    game = _Game(50, theirs=True)  # someone standing on her takes the double-click
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    assert care.check() is None
    assert game.plans == ["pet_info", "pet_close"] and not game.open  # closed, nothing fed
    assert json.loads(state.read_text())["retry_at"] == 1000.0 + pet.RETRY_S
    assert care.check() is None and game.plans == ["pet_info", "pet_close"]  # not again before then
    game.theirs = False
    care.clock = lambda: 1000.0 + pet.RETRY_S
    assert care.check() == 50 + 30 and game.plans[-3:] == ["pet_info", "pet_food", "pet_close"]


def test_her_window_s_collapsed_pet_panel_is_opened_before_it_is_read(state):
    game = _Game(60, shown=False)  # opened by a double-click on her: SHOW PET INFO
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    assert care.check() == 90
    assert game.plans == ["pet_info", "pet_panel", "pet_food", "pet_close"]


def test_a_check_is_due_every_so_often_and_never_without_a_pet_food_key(state):
    game = _Game(99)
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 5000.0)
    assert care.due()
    state.write_text(json.dumps({"checked": 5000.0 - pet.CHECK_EVERY_S + 1}))
    assert not care.due()
    assert not PetCare(_Actions(game, pet_food=False), _Eyes(), ocr=game, clock=lambda: 5000.0).due()


def test_her_body_is_double_clicked_above_her_name_tag(state):
    game = _Game(99)
    seen = []
    actions = _Actions(game)
    actions.play = lambda events, name: seen.append((name, events)) or setattr(game, "open", name == "pet_info")
    PetCare(actions, _Eyes((922, 540)), ocr=game, log=lambda m: None).check()
    name, events = seen[0]
    assert name == "pet_info" and events[0] == [0, "mouse", 922, 540 - pet.BODY_ABOVE_TAG]


def test_a_plan_name_keeps_only_what_the_player_keeps(monkeypatch, tmp_path):
    monkeypatch.setattr(client, "INBOX", tmp_path)
    plan_id = client.send([], name="pet food")
    assert "_petfood_" in plan_id and (tmp_path / f"{plan_id}.json").exists()


def test_read_once_then_followed_in_time_and_fed_when_it_falls_under_the_line(state):
    game = _Game(85)
    now = [10_000.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    assert care.tend() == 85  # never read: read once
    assert game.plans == ["pet_info", "pet_close"]
    now[0] += 10 * pet.TICK_S  # ten ticks out: 75, nothing pressed
    assert care.tend() == pytest.approx(85 - 10 * pet.HUNGRY)
    assert game.plans == ["pet_info", "pet_close"]
    now[0] += 20 * pet.TICK_S  # 55: under the line, one food
    assert care.tend() == pytest.approx(55 + pet.FOOD)
    assert game.plans == ["pet_info", "pet_close", "pet_food"]
    saved = json.loads(state.read_text())
    assert saved["level"] == pytest.approx(85) and saved["fed"] == now[0] and saved["read_at"] == 10_000.0


def test_time_away_from_the_game_does_not_count(state):
    game = _Game(70)
    now = [0.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    care.tend()
    now[0] += 100 * pet.TICK_S
    assert care.tend(present=False) == pytest.approx(70)  # the game closed meanwhile: the pet wasn't out
    now[0] += 5 * pet.TICK_S
    assert care.tend() == pytest.approx(65)


def test_after_a_long_while_unfollowed_it_is_read_before_any_food(state):
    # 2026-10-30 16:29: the feeder waited hours for a closed game, then counted it all (89 -> 0) and fed by blind twice
    game = _Game(96)
    said = []
    now = [10_000.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=said.append, clock=lambda: now[0])
    state.write_text(json.dumps({"level": 89.0, "at": now[0], "read_at": now[0] - 600, "fed": now[0]}))
    now[0] += pet.UNWATCHED_S + 3 * 3600
    assert care.tend() == 96 and game.plans == ["pet_info", "pet_close"]  # read, not fed
    assert any("not followed for" in line for line in said)
    now[0] += pet.TICK_S  # followed again from the read
    assert care.tend() == pytest.approx(96 - pet.HUNGRY) and game.plans == ["pet_info", "pet_close"]


def test_the_time_waited_for_the_game_is_not_the_pets(state):
    game = _Game(70)
    now = [0.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    care.tend()
    now[0] += 5 * 3600  # the game closed, the feeder waiting for it
    care.away()
    now[0] += 5 * pet.TICK_S
    assert care.tend() == pytest.approx(65) and game.plans == ["pet_info", "pet_close"]


def test_a_hunt_reads_it_only_with_no_monster_near_her(state):
    game = _Game(90)
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 0.0)
    assert care.tend(read_ok=False) is None and game.plans == []


# --- with the Lie Detector alarm up: nothing sent, the fullness followed (decision 1, the user, 2026-11-16) -----------

@pytest.fixture
def alarm_up():
    client.ALARM.write_text(json.dumps({"reason": "lie_detector", "time": "2026-10-24 21:02:00"}), encoding="utf-8")
    yield client.ALARM
    client.ALARM.unlink(missing_ok=True)


def test_with_the_alarm_up_her_pet_is_not_fed_and_nothing_is_read(state, alarm_up):
    """Decision 1 (2026-11-16, superseding 2026-10-24's "don't block pet feeding"): with the Lie Detector alarm up no
    food goes and nothing is read (the read double-clicks her), the fullness followed all the same and kept, said once;
    fed by it once the alarm is cleared."""
    game = _Game(85)
    now = [10_000.0]
    said = []
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=said.append, clock=lambda: now[0])
    state.write_text(json.dumps({"level": 85.0, "at": now[0], "read_at": now[0]}))
    now[0] += 30 * pet.TICK_S  # 55: under the line, a food due by time alone
    assert care.tend() == pytest.approx(55.0) and game.plans == []  # nothing sent: no food, no double-click, no Esc
    now[0] += 2 * pet.TICK_S
    assert care.tend() == pytest.approx(53.0) and game.plans == []  # (followed, kept: 2 points more)
    assert json.loads(state.read_text())["level"] == pytest.approx(53.0)
    assert sum("not fed nor read with the Lie Detector alarm up" in m for m in said) == 1  # (said once)
    assert care.check() is None and game.plans == []  # a read asked for: none until the alarm is cleared
    assert "isn't read with the Lie Detector alarm up" in said[-1]
    alarm_up.unlink()  # cleared: fed by the fullness followed, and read again when asked (the panel: 85 and a food)
    assert care.tend() == pytest.approx(53.0 + pet.FOOD) and game.plans == ["pet_food"]
    assert care.check() == 100 and game.plans == ["pet_food", "pet_info", "pet_close"]


def test_never_read_with_the_alarm_up_she_gets_no_food_however_long_it_has_been(state, alarm_up):
    """A pet never read gets no food by blind with the alarm up, however long since the last (FALLBACK_S, as a check
    that can't read the panel had given one): nothing goes with the alarm up."""
    game = _Game(50)
    now = [10_000.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    state.write_text(json.dumps({"fed": now[0] - 60}))
    assert care.tend() is None and game.plans == []  # not read, and fed a minute ago
    now[0] += pet.FALLBACK_S
    assert care.tend() is None and game.plans == []  # still nothing
    now[0] += 10 * pet.FALLBACK_S
    assert care.tend() is None and game.plans == []
    assert json.loads(state.read_text())["fed"] == now[0] - 11 * pet.FALLBACK_S - 60  # (no food recorded)


def test_her_pets_care_goes_by_pet_as_its_switches_have_it_at_each_tend(state):
    """lab/settings.toml's [pet] as PetCare.switches has it at each tend (the agent's one PetCare: agent.care.PetFeature
    gives it, and every hunter the agent builds shares it, so her hunts' looks, Hunter.feed_pet_if_due, go by it too):
    `care` off, nothing (not followed, not fed, not read: None, pet.json as it was); `read_fullness` off, no read (a
    pet never read waits for one; a followed one under the line fed by blind, as between hunts); on, or no switches (a
    dev command's, the simulator's), as before. One whose read fails: as before, said."""
    from gamelab import settings
    game = _Game(85)
    now = [10_000.0]
    said = []
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=said.append, clock=lambda: now[0])
    switched = [settings.Pet(care=False)]
    care.switches = lambda: switched[0]
    assert care.tend() is None and game.plans == [] and not state.exists()
    state.write_text(json.dumps({"level": 50.0, "at": now[0], "read_at": now[0] - 600}))
    assert care.tend() is None and game.plans == []  # (due a food: none with [pet] care off)
    assert json.loads(state.read_text()) == {"level": 50.0, "at": now[0], "read_at": now[0] - 600}
    switched[0] = settings.Pet(read_fullness=False)
    assert care.tend() == pytest.approx(50.0 + pet.FOOD) and game.plans == ["pet_food"]  # (by blind, no read)
    state.unlink()
    game.plans.clear()
    game.fullness = 85
    assert care.tend() is None and game.plans == []  # (never read: no read)
    switched[0] = settings.Pet()
    assert care.tend() == 85 and game.plans == ["pet_info", "pet_close"]  # (on: read, as ever)

    def broken():
        raise RuntimeError("no settings")
    care.switches = broken
    state.unlink()
    game.plans.clear()
    assert care.tend() == 85 and game.plans == ["pet_info", "pet_close"]
    assert "pet: [pet] not read (RuntimeError: no settings): her care as ever" in said


def test_her_pet_food_doubts_page_goes_by_her_pet_cares_page_as_alert_pet_food(state, pages):
    """Her pet food doubted (PetCare._food_doubt) pages through PetCare.page (the agent's one PetCare: its notifier,
    [alerts] pet_food's channels on the notifier's thread), as alert "pet_food", not critical; none at the PC from the
    hunt's thread then. With none given (a dev command's), at once at the PC, as before (`pages`:
    control.alarm.page)."""
    game, paged = _Game(40), []
    care = PetCare(_DeadKey(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    care.page = lambda title, text, critical, kind: paged.append((title, critical, kind))
    assert care.check() == 40 and pages == []
    assert paged == [("MapleStory: her pet food", False, "pet_food")]
    state.unlink()
    assert PetCare(_DeadKey(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0).check() == 40
    assert [p[0] for p in pages] == ["MapleStory: her pet food"] and len(paged) == 1


def test_her_pet_food_goes_out_as_a_plan_of_no_kind(monkeypatch):
    """Her pet's food is a plan as any (decision 1: no pet food with the alarm up): sent with no kind, so the client
    refuses it with the alarm up (client.send's check), and the player too."""
    from gamelab.control.actions import Actions
    sent = []
    monkeypatch.setattr(client, "submit", lambda events, **kw: sent.append((events, kw.get("kind"), kw["name"])))
    a = Actions(SimpleNamespace(pet_food=keys.parse("u"), jump=keys.parse("alt"), attack=keys.parse("ctrl"),
                                lucky_seven=None, left=keys.parse("left"), right=keys.parse("right")))
    assert a.feed_pet()
    assert sent == [([[0, "u", "down"], [40, "u", "up"]], None, "pet_food")]


# --- while the game's client isn't fit to read: the pet waits (PetWait; 2026-10-25 23:21) ---------------------------

class _Window:
    """What her pet's wait reads of the game's window (agent.care.client_fit, behavior.pet.PetWait): its client's size
    and place, full screen or not."""

    def __init__(self, area=None):
        self.area = area or {"left": 2454, "top": 107, "width": 1366, "height": 768}

    def install(self, monkeypatch):
        from gamelab import window
        monkeypatch.setattr(window, "find_game", lambda title: 1)
        monkeypatch.setattr(window, "minimized", lambda hwnd: False)
        monkeypatch.setattr(window, "client_rect", lambda hwnd: dict(self.area))
        monkeypatch.setattr(window, "full_screen", lambda hwnd, area: area["width"] == 3840)
        return self

    def full(self):
        self.area = {"left": 0, "top": 0, "width": 3840, "height": 2160}

    def back(self):
        self.area = {"left": 2454, "top": 107, "width": 1366, "height": 768}


_IN_PLAY: list = []  # (made once: a good frame of the game, as the service's picture of a full-screen client)


def _in_play() -> np.ndarray:
    if not _IN_PLAY:
        import cv2
        from pathlib import Path

        from PIL import Image
        good = np.asarray(Image.open(Path(__file__).parent / "fixtures" / "capture" / "tree_135315.png").convert("RGB"))
        _IN_PLAY.append(cv2.resize(cv2.resize(good, (3840, 2160)), (1920, 1080), interpolation=cv2.INTER_AREA))
    return _IN_PLAY[0]


@pytest.fixture
def waiting(state, monkeypatch):
    """A PetWait on a fake window and clock, its tries (refit's stand-in) in `tries`."""
    from gamelab.control import window_size
    from gamelab.perception.framecheck import BadLook, Problem
    win = _Window().install(monkeypatch)
    now = [10_000.0]
    tries, said = [], []

    def refit(title, want, log, spot, on_try=None):
        tries.append(now[0])
        if on_try is not None:
            on_try()  # (as its first Alt+Enter goes)
        win.back()
        return window_size.Refit(before=(3840, 2160), after=(1366, 768), ok=True, pressed=1, counted=True)
    monkeypatch.setattr(window_size, "refit", refit)

    def unfit():
        return None if win.area["width"] == 1366 else Problem("size", "the game is full screen (3840x2160)")
    pictures = {"frame": _in_play()}

    def picture():
        if pictures["frame"] is None:
            raise BadLook(Problem("perception", "the perception service isn't reached"))
        return pictures["frame"]
    wait = pet.PetWait("MapleStory", unfit, picture, spot=lambda: False, log=said.append, clock=lambda: now[0])
    return SimpleNamespace(wait=wait, win=win, now=now, tries=tries, said=said, pictures=pictures, state=state)


def test_the_pet_waits_while_the_client_is_full_screen_says_so_once_and_keeps_its_fullness(waiting):
    w = waiting
    w.state.write_text(json.dumps({"level": 90.0, "at": w.now[0]}))
    assert not w.wait() and w.said == []  # (right: nothing to wait for)
    w.win.full()
    for _ in range(4):
        w.now[0] += pet.WAIT_POLL_S
        assert w.wait()
    assert w.said == ["pet: waiting: the game is full screen (3840x2160); no food is sent until it's right again (its "
                      "fullness is still followed)"]
    assert w.tries == [] and json.loads(w.state.read_text()) == {"level": 90.0, "at": 10_000.0}  # (not due: untouched)
    w.win.back()
    w.now[0] += pet.WAIT_POLL_S
    assert not w.wait()
    assert w.said[-1] == "pet: the game looks right again (20 s waited): its food goes by the fullness followed"
    # The fullness followed counts the time waited as the game window's: a pet out all along.
    due, level = pet.due_to_feed(w.now[0] + 20 * pet.TICK_S)
    assert not due and level == pytest.approx(90.0 - 20 - 25 / pet.TICK_S)
    assert pet.due_to_feed(w.now[0] + 31 * pet.TICK_S)[0]  # (under FOLLOW_FEED_BELOW: due)


def test_a_pet_due_a_food_while_it_waits_gets_one_alt_enter_twice_try_at_most_every_30_minutes(waiting):
    from gamelab.control import window_size
    w = waiting
    w.state.write_text(json.dumps({"level": 61.0, "at": w.now[0]}))
    w.win.full()
    assert w.wait() and w.tries == []  # not due yet (61), and the fault only now
    w.now[0] += 2 * pet.TICK_S  # 59: due; the fault stood window_size.STEADY_S
    assert w.wait() and w.tries == [w.now[0]]
    assert "one try at Alt+Enter twice" in w.said[-1] and "its fullness about 59" in w.said[-1]
    assert window_size.FIXER.pet_try_at == w.now[0]  # (kept in memory: the agent's, across its hunts)
    assert "window_try" not in json.loads(w.state.read_text())  # (pet.json's one writer, PetCare)
    assert not w.wait()  # set right: following on
    w.win.full()
    for _ in range(20):  # wrong again, the pet still due: no other try for TRY_EVERY_S
        w.now[0] += 60.0
        w.wait()
    assert len(w.tries) == 1
    w.now[0] = w.tries[0] + pet.TRY_EVERY_S
    assert w.wait() and len(w.tries) == 2


def test_no_try_unless_the_game_is_seen_in_play_and_no_alarm_is_up(waiting):
    from gamelab.control import window_size
    w = waiting
    w.state.write_text(json.dumps({"level": 50.0, "at": w.now[0]}))
    w.win.full()
    w.pictures["frame"] = np.zeros((1080, 1920, 3), np.uint8)  # its login screen, say: no HUD
    assert w.wait()
    w.now[0] += 10.0
    assert w.wait() and w.wait() and w.tries == []
    assert sum("the game isn't seen in play" in s for s in w.said) == 1  # (said once)
    w.pictures["frame"] = None  # no picture from the perception service
    assert w.wait() and "no picture of the client" not in w.said[-1]  # (looked at again AGAIN_S on, not each poll)
    w.now[0] += window_size.AGAIN_S
    assert w.wait() and w.tries == [] and "no picture of the client" in w.said[-1]
    w.pictures["frame"] = _in_play()
    w.now[0] += window_size.AGAIN_S
    client.ALARM.write_text("{}", encoding="utf-8")
    assert w.wait() and w.tries == [] and w.said[-1] == "pet: no Alt+Enter: the Lie Detector alarm is up"
    client.ALARM.unlink()
    assert w.wait() and len(w.tries) == 1


def test_no_try_for_a_fault_alt_enter_doesnt_mend_or_with_the_hours_tries_spent(waiting):
    import time

    from gamelab.control import window_size
    from gamelab.perception.framecheck import Problem
    w = waiting
    w.state.write_text(json.dumps({"level": 50.0, "at": w.now[0]}))
    w.wait.unfit = lambda: Problem("offscreen", "the game's client is partly off the screen")
    assert w.wait()
    w.now[0] += 60.0
    assert w.wait() and w.tries == []
    w.win.full()
    w.wait.unfit = lambda: Problem("size", "the game is full screen (3840x2160)")
    for t in reversed(range(window_size.HOURLY)):  # the hunts' tries this hour (the same count, window_size.FIXER)
        window_size.FIXER.book(time.monotonic() - 60 * t)
    assert w.wait()
    w.now[0] += 60.0
    assert w.wait() and w.tries == [] and "tried 4 times in the last hour" in w.said[-1]


def test_the_pets_try_is_counted_as_its_first_alt_enter_goes_and_one_that_sent_none_isnt(waiting, monkeypatch):
    """Saved when the try ended, a try cut short (the babysitter stopped the pet as a hunt started, the hold alone 8 s)
    was counted nowhere, and the pet started again 5 s later could try at once. Counted as its first Alt+Enter goes
    (window_size.FIXER: its last try, and the hour's), a try something ends in its hold is one. One that sent no
    Alt+Enter (no picture for the Lie Detector look) isn't one: the next look AGAIN_S on."""
    import time

    from gamelab.control import window_size
    w = waiting
    w.state.write_text(json.dumps({"level": 50.0, "at": w.now[0]}))
    w.win.full()

    class Killed(BaseException):
        pass

    def killed(title, want, log, spot, on_try=None):
        on_try()
        raise Killed
    monkeypatch.setattr(window_size, "refit", killed)
    assert w.wait()
    w.now[0] += window_size.STEADY_S
    with pytest.raises(Killed):
        w.wait()
    assert w.wait.fixer is window_size.FIXER and window_size.FIXER.pet_try_at == w.now[0]
    assert len(window_size.FIXER.recent(time.monotonic())) == 1
    w.wait.fixer = fixer = window_size.WindowFixer()  # (an agent started again: no try kept)
    asked = []

    def blind(title, want, log, spot, on_try=None):
        asked.append(w.now[0])
        return window_size.Refit(before=(3840, 2160), after=(3840, 2160), full=True,
                                 why="the screen couldn't be looked at for the Lie Detector (no frame)")
    monkeypatch.setattr(window_size, "refit", blind)
    w.wait()
    assert asked == [w.now[0]] and fixer.pet_try_at == -1e18 and fixer.recent(time.monotonic()) == []
    assert w.said[-1] == "pet: no Alt+Enter: the screen couldn't be looked at for the Lie Detector (no frame)"
    w.now[0] += window_size.AGAIN_S - 1
    w.wait()
    assert len(asked) == 1
    w.now[0] += 1
    w.wait()
    assert len(asked) == 2


def test_a_pet_wait_given_may_try_makes_no_try_says_why_once_and_counts_steady_s_afresh(state, monkeypatch):
    """The agent's PetWait (agent.care.PetFeature: its try by the window fix's gate, the owner's answer 4 of
    2026-11-19): while `may_try` says why no try may be made, none is, the why said once a try would otherwise come,
    and the fault's STEADY_S counted afresh; once it says none, STEADY_S counted from that first open poll, every
    check holding (as the window fix's SizeFix after `restart_steady`), so the try goes at the open poll STEADY_S on,
    refit handed `in_front_only` (never bringing the game forward) and no `stopped` (none given). The review of U3:
    counted from its last no, the try went at the first open poll (WAIT_POLL_S is STEADY_S): her pet's Alt+Enter at
    once as the guard's hold after the game's return ended, where the window fix's comes STEADY_S after it."""
    from gamelab.control import window_size
    from gamelab.perception.framecheck import Problem
    now, tries, said, blocked = [10_000.0], [], [], ["someone's playing her"]
    state.write_text(json.dumps({"level": 50.0, "at": now[0]}))  # (due: under FOLLOW_FEED_BELOW)
    _Window().install(monkeypatch).full()  # (the window its try reads for the wrong resolution: full screen, none)

    def refit(title, want, log, spot, on_try=None, **kw):
        tries.append((now[0], kw))
        on_try()
        return window_size.Refit(before=(3840, 2160), after=(1366, 768), ok=True, pressed=1, counted=True)
    monkeypatch.setattr(window_size, "refit", refit)
    wait = pet.PetWait("MapleStory", lambda: Problem("size", "the game is full screen (3840x2160)"), _in_play,
                       spot=lambda: False, log=said.append, clock=lambda: now[0], may_try=lambda: blocked[0],
                       in_front_only=True)
    for _ in range(6):  # (25 s with someone playing her, the fault there all along: no try, said once)
        assert wait()
        now[0] += pet.WAIT_POLL_S
    assert tries == [] and said.count("pet: no Alt+Enter: someone's playing her") == 1
    blocked[0] = None  # (a poll WAIT_POLL_S after its last no: the first it says none, STEADY_S counted from it)
    assert pet.WAIT_POLL_S >= window_size.STEADY_S
    assert wait() and tries == []
    opened = now[0]
    now[0] += window_size.STEADY_S - 1.0
    assert wait() and tries == []
    now[0] = opened + window_size.STEADY_S
    assert wait() and [kw for _, kw in tries] == [{"in_front_only": True}]
    assert window_size.FIXER.pet_try_at == now[0]


def test_a_pet_wait_makes_no_try_at_the_wrong_resolution(waiting, monkeypatch):
    """The review of 87ef7301: her pet's one bounded try (PetWait._try) went at the wrong resolution as at any other
    windowed size, Alt+Enter twice coming back to it (1920x1080, set in the game's options: the owner's answer of
    2026-12-01), where a SizeFix's goes nowhere now. Now none there, its words said once a try would otherwise come; a
    try of its own whose way back is windowed at another size than 1366x768 finds that size the game's own (the
    process's window_size.FIXER, as SizeFix's: `resolution`), so none is made at it after either."""
    from gamelab.control import window_size
    from gamelab.perception.framecheck import Problem
    w = waiting
    w.state.write_text(json.dumps({"level": 50.0, "at": w.now[0]}))  # (due: under FOLLOW_FEED_BELOW)
    w.win.area = {"left": 100, "top": 50, "width": 1920, "height": 1080}
    w.wait.unfit = lambda: (None if w.win.area["width"] == 1366 else Problem(
        "size", f"the game's client is {w.win.area['width']}x{w.win.area['height']}, not 1366x768"))
    for _ in range(8):  # (35 s, the fault standing all along and the pet due: STEADY_S over long since)
        assert w.wait()
        w.now[0] += pet.WAIT_POLL_S
    words = window_size.window.wrong_resolution((1920, 1080))
    assert w.tries == [] and w.said.count(f"pet: no Alt+Enter: {words}") == 1, w.said
    odd = {"left": 100, "top": 50, "width": 1600, "height": 900}

    def refit(title, want, log, spot, on_try=None, **kw):  # (full screen, its way back windowed at 1600x900)
        w.tries.append(w.now[0])
        on_try()
        w.win.area = dict(odd)
        return window_size.Refit(before=(3840, 2160), after=(1600, 900), pressed=1, counted=True, back=True)
    monkeypatch.setattr(window_size, "refit", refit)
    w.win.full()
    w.now[0] += pet.WAIT_POLL_S
    assert w.wait()
    w.now[0] += window_size.STEADY_S
    assert w.wait() and len(w.tries) == 1 and window_size.FIXER.resolution == (1600, 900)
    w.now[0] = w.tries[0] + pet.TRY_EVERY_S  # (its next may come: none at 1600x900, the game's own)
    for _ in range(3):
        assert w.wait()
        w.now[0] += pet.WAIT_POLL_S
    words = window_size.window.wrong_resolution((1600, 900))
    assert len(w.tries) == 1 and w.said.count(f"pet: no Alt+Enter: {words}") == 1, w.said


# --- her pet food doubted (the review of 2026-10-28: a remembered pet food key the game no longer had) ---------------

class _DeadKey(_Actions):
    """Her pet food key tapping something else in the game: the fullness doesn't move."""

    def feed_pet(self):
        self.game.plans.append("pet_food")
        return True


@pytest.fixture
def pages(monkeypatch):
    from gamelab.control import alarm
    got = []
    monkeypatch.setattr(alarm, "page", lambda title, text: got.append((title, text)))
    return got


def test_two_foods_in_a_row_that_don_t_raise_its_fullness_are_a_doubt_no_more_taps(state, pages):
    """At a check her pet's fullness is read after each food: FOOD_DOUBT in a row that didn't raise it are the doubt
    (out of Pet Food, or the key another in the game): no third tap, said, paged, `on_doubt` told; not counted fed."""
    game, told = _Game(40), []
    care = PetCare(_DeadKey(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: 1000.0)
    care.on_doubt = told.append
    assert care.check() == 40
    assert game.plans == ["pet_info", "pet_food", "pet_food", "pet_close"]
    saved = json.loads(state.read_text())
    assert saved["food_doubt"]["key"] == "u" and "fed" not in saved and saved["level"] == 40.0
    assert len(pages) == 1 and pages[0][0] == "MapleStory: her pet food" and "out of pet food" in pages[0][1]
    assert len(told) == 1 and told[0].startswith("HER PET FOOD TOOK NO EFFECT 2 TIMES IN A ROW (its key U; her pet's "
                                                 "fullness 40 -> 40 -> 40")


def test_a_doubted_key_isn_t_tapped_for_a_while_then_its_food_is_checked_by_a_read(state, pages):
    """After the doubt the key isn't tapped for FOOD_DOUBT_WAIT_S (said once); then a food due is a check, not one by
    blind: a food that raises its fullness clears the doubt."""
    game, logs = _Game(40), []
    now = [1000.0]
    actions = _DeadKey(game)
    care = PetCare(actions, _Eyes(), ocr=game, log=logs.append, clock=lambda: now[0])
    care.check()
    game.plans.clear()
    now[0] += 60
    assert care.tend() == pytest.approx(40 - 60 / pet.TICK_S) and game.plans == []
    assert care.tend() is not None and game.plans == []
    assert sum("not fed: her pet food on U took no effect" in line for line in logs) == 1
    now[0] += pet.FOOD_DOUBT_WAIT_S
    care.actions = _Actions(game)  # (Pet Food bought again, or the key put right)
    level = care.tend()
    assert game.plans[0] == "pet_info" and "pet_food" in game.plans and level >= pet.FEED_TO
    assert "food_doubt" not in json.loads(state.read_text())


def test_a_key_not_trusted_is_fed_by_a_check_and_waits_for_a_moment_to_read(state, pages):
    """A pet food key not config.toml's nor read off the game's window this run (`trusted` False: a remembered one)
    isn't fed by blind once read: a food due is a check (her pet's fullness read after each); with no read to be made
    now (`read_ok` False) it waits while the fullness followed is BLIND_BELOW or more, and goes by blind under it. A
    check that saw its food take lets it go by blind for VERIFIED_S (the babysitter beside the user's own play), then
    a check again."""
    game = _Game(85)
    now = [10_000.0]
    care = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    care.trusted = lambda: False
    assert care.tend() == 85
    game.plans.clear()
    now[0] += 30 * pet.TICK_S  # 55: a food due
    game.fullness = 55
    assert care.tend(read_ok=False) == pytest.approx(55) and game.plans == []  # (waited for a moment to read)
    assert care.tend() >= pet.FEED_TO and game.plans[0] == "pet_info" and "pet_food" in game.plans
    game.plans.clear()
    state.write_text(json.dumps({**json.loads(state.read_text()), "level": 50.0, "at": now[0]}))
    assert care.tend() == pytest.approx(80.0) and game.plans == ["pet_food"]  # (its food seen to take: blind a while)
    game.plans.clear()
    now[0] += pet.VERIFIED_S
    state.write_text(json.dumps({**json.loads(state.read_text()), "level": 50.0, "at": now[0]}))
    game.fullness = 50
    care.tend()
    assert game.plans[0] == "pet_info"  # (a check again)
    fresh = PetCare(_Actions(game), _Eyes(), ocr=game, log=lambda m: None, clock=lambda: now[0])
    fresh.trusted = lambda: False
    game.plans.clear()
    state.write_text(json.dumps({**json.loads(state.read_text()), "level": pet.BLIND_BELOW - 5.0, "at": now[0]}))
    assert fresh.tend(read_ok=False) == pytest.approx(pet.BLIND_BELOW - 5.0 + pet.FOOD) and game.plans == ["pet_food"]
