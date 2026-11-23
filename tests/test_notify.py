"""The Lie Detector sent to the user's phone (control.notify; the user, 2026-10-29: "I need a better notification
method, I didn't catch the notification in time to solve this"; later "Bark", and "Let's remove ntfy notification all
along"): a cycle's pushes, Bark's file and alerts, a push that fails, the text's mail, and the player's watchdog sending
them. Nothing here reaches the network but a port nobody listens on."""
import json

from gamelab.control import notify
from gamelab.control.notify import Pusher

from tests.test_lie_recording import Screen, make_dog, play


def pusher():
    sent = []
    return Pusher(lambda title, text, priority, text_too=False: sent.append((title, priority, text) + (("text",)
                                                                                                    if text_too else ())),
                  clock=lambda fmt: "01:35:32"), sent


def test_a_cycle_pushes_at_its_first_sight_and_once_at_its_end_with_no_reminder_between():
    p, sent = pusher()
    p.seen(0.0, "mini-game notice")
    assert sent == [("Lie Detector up", "urgent", "mini-game notice seen at 01:35:32: answer it in the game now",
                     "text")]
    # (the user, 2026-11-04: "let's also remove the 'still up' reminder")
    for t in (0.25, 10.0, 30.0, 45.0, 60.0, 300.0):
        p.seen(t, "mini-game")
    assert len(sent) == 1
    p.ended(75.0)
    assert sent[-1] == ("Lie Detector gone", "default", "off the screen at 01:35:32 after 75 s")
    p.ended(80.0)  # (once)
    p.seen(100.0, "countdown")  # a new cycle: pushed afresh
    assert len(sent) == 3 and sent[-1][:2] == ("Lie Detector up", "urgent")


def test_the_truth_booth_is_pushed_once_as_missed_and_not_repeated():
    p, sent = pusher()
    p.seen(0.0, "mini-game notice")
    p.seen(200.0, "truth booth")
    for t in range(201, 500, 10):
        p.seen(float(t), "truth booth")
    assert [s[:2] for s in sent] == [("Lie Detector up", "urgent"), ("Lie Detector missed", "high")]
    assert [s[3:] for s in sent] == [("text",), ("text",)]  # (a text each: the first sight, the Truth Booth)
    assert sent[1][2] == "the Truth Booth at 01:35:32, 200 s after it was first seen"
    q, sent = pusher()
    q.seen(0.0, "truth booth")  # first seen there (the player started with her in it)
    q.seen(40.0, "truth booth")
    assert sent == [("Lie Detector missed", "urgent", "truth booth seen at 01:35:32: she's in the Truth Booth",
                     "text")]
    r, sent = pusher()
    r.seen(0.0, "truth booth", cause="unknown")  # no test seen before it (the watchdog's lie_recorder.UNKNOWN_CAUSE)
    assert sent == [("Lie Detector missed", "urgent", "truth booth seen at 01:35:32: she's in the Truth Booth with no "
                     "test seen before it: its cause unknown (a check missed?), the 5 minutes before it saved", "text")]


def test_no_file_no_alert_and_barks_file_is_read_at_each_push(tmp_path, monkeypatch):
    path = tmp_path / "bark.json"
    went = []
    monkeypatch.setattr(notify, "send_bark", lambda cfg, title, text, level="critical", call=False:
                        went.append((cfg["key"], level)))
    p = Pusher.from_lab(mail_path=tmp_path / "smtp.json", bark_path=path)
    p.seen(0.0, "countdown")
    assert went == []  # no file yet
    p.ended(5.0)
    notify.setup_bark("k1", path)  # set up with the player running: its next push goes
    p.seen(10.0, "countdown")
    for _ in range(100):
        if went:
            break
        import time
        time.sleep(0.01)
    assert went == [("k1", "critical")]
    path.write_text("{", encoding="utf-8")
    assert notify.load_bark(path) is None


def test_the_tests_never_push_or_text_from_the_labs_own_files(tmp_path, monkeypatch):
    # The suite in the main checkout (2026-10-29 ~05:35, the game closed) texted the user "countdown seen at 05:35:28"
    # from the test above, its mail_path the real lab/smtp.json by default. Under conftest's GAMELAB_NO_PUSH the lab's
    # files, wherever they are, are never read for a push; named ones still are.
    lab_push, lab_mail = tmp_path / "bark.json", tmp_path / "smtp.json"
    lab_push.write_text(json.dumps({"key": "t"}), encoding="utf-8")
    lab_mail.write_text(json.dumps({"host": "h", "user": "u", "password": "p", "to": ["a"]}), encoding="utf-8")
    monkeypatch.setattr(notify, "BARK_CONFIG", lab_push)
    monkeypatch.setattr(notify, "MAIL_CONFIG", lab_mail)
    went = []
    monkeypatch.setattr(notify, "bark", lambda cfg, *a, **k: went.append(("push", cfg)))
    monkeypatch.setattr(notify, "mail", lambda cfg, *a, **k: went.append(("mail", cfg)))
    assert notify.NO_PUSH_ENV == "GAMELAB_NO_PUSH"
    assert notify.load_bark() is None and notify.load_mail() is None
    Pusher.from_lab().seen(0.0, "countdown")
    assert went == [("push", None), ("mail", None)]
    assert notify.load_bark(lab_push) == {"server": "https://api.day.app", "key": "t", "ring": False}  # (named: read)
    monkeypatch.delenv(notify.NO_PUSH_ENV)  # the player's own: the lab's files, looked up at each push
    went.clear()
    Pusher.from_lab().seen(0.0, "countdown")
    assert [w[0] for w in went] == ["push", "mail"] and went[0][1]["key"] == "t" and went[1][1]["to"] == ["a"]


def test_bark_gets_a_critical_alert_at_the_first_sight_critical_repeats_and_an_ordinary_end(tmp_path,
                                                                                                    monkeypatch):
    # The user, 2026-10-29: "switch to something that can actually send urgent alert on iPhone" ("Bark").
    path = tmp_path / "bark.json"
    assert notify.load_bark(path) is None
    assert notify.setup_bark(" abc/def ", path) == {"server": "https://api.day.app", "key": "abc/def"}
    assert notify.load_bark(path)["ring"] is False
    cfg = notify.load_bark(path)
    url = notify.bark_url(cfg, "Lie Detector up", "seen at 01:35:32: answer it", "critical", call=True)
    assert url.startswith("https://api.day.app/abc%2Fdef/Lie%20Detector%20up/seen%20at%2001%3A35%3A32%3A%20answer%20it?")
    assert "level=critical" in url and "volume=10" in url and "call=1" in url and "sound=alarm" in url
    assert "call=" not in notify.bark_url(cfg, "t", "x", "critical") and "volume" not in notify.bark_url(cfg, "t", "x",
                                                                                                          "active")
    went = []
    monkeypatch.setattr(notify, "mail", lambda *a, **k: None)
    monkeypatch.setattr(notify, "bark", lambda cfg, title, text, level="critical", call=False, log=None:
                        went.append((title, level, call)))
    p = Pusher.from_lab(mail_path=tmp_path / "smtp.json", bark_path=path)
    p.seen(0.0, "mini-game notice")
    p.seen(30.0, "mini-game")
    p.seen(60.0, "truth booth")
    p.ended(90.0)
    # (no `call`, Bark's 30 s of ringing: the user, "Don't ring 30s that feels a lot, just 5s is enough")
    assert went == [("Lie Detector up", "critical", False), ("Lie Detector missed", "critical", False),
                    ("Lie Detector gone", "active", False)]


def test_a_bark_push_that_fails_or_is_refused_is_said_and_never_raised(monkeypatch):
    said = []
    t = notify.bark({"server": "http://127.0.0.1:9", "key": "k"}, "t", "x", log=said.append)
    t.join(timeout=notify.SEND_TIMEOUT_S + 5)
    assert len(said) == 1 and said[0].startswith("the Bark push failed")

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"code":400,"message":"failed to get device token"}'
    monkeypatch.setattr(notify.urllib.request, "urlopen", lambda req, timeout: Answer())
    import pytest
    with pytest.raises(RuntimeError, match="Bark answered"):
        notify.send_bark({"server": "https://api.day.app", "key": "k"}, "t", "x")


def test_a_process_about_to_end_waits_for_its_pushes_and_texts_still_going(monkeypatch):
    """`wait_sent` (the agent's shutdown, agent.main: a page's last words may be for someone who has walked away, the
    review of S1X-quit): every push and text this process handed a thread of its own (`bark`, `mail`: daemons, which
    die with the process) waited for, a bound at most in all, and whether none is left; one still going past the bound
    is left to itself, not waited for longer."""
    import threading
    import time
    sent, go = [], threading.Event()

    def slow_bark(cfg, title, text, level="critical", call=False, **kw):
        time.sleep(0.3)
        sent.append(("push", title))

    def slow_mail(cfg, subject, text):
        time.sleep(0.3)
        sent.append(("text", subject))
    monkeypatch.setattr(notify, "send_bark", slow_bark)
    monkeypatch.setattr(notify, "send_mail", slow_mail)
    notify.bark({"server": "https://api.day.app", "key": "k"}, "MapleStory: she isn't parked", "x", "active")
    notify.mail({"to": ["someone"]}, "MapleStory: she isn't parked", "x")
    assert notify.wait_sent(5.0) is True
    assert sorted(sent) == [("push", "MapleStory: she isn't parked"), ("text", "MapleStory: she isn't parked")]
    monkeypatch.setattr(notify, "send_bark", lambda *a, **k: go.wait(5.0))  # (one that outlasts the bound)
    t = notify.bark({"server": "https://api.day.app", "key": "k"}, "t", "x")
    try:
        began = time.monotonic()
        assert notify.wait_sent(0.2) is False and time.monotonic() - began < 2.0
    finally:
        go.set()
        t.join(5.0)
    assert notify.wait_sent(1.0) is True


def test_the_watchdog_pushes_a_cycle_from_its_first_sight_to_its_end(tmp_path):
    screen = Screen()
    p, sent = pusher()
    dog, flag, said, alarms = make_dog(tmp_path, screen, pusher=p)
    t = play(dog, screen, [0, 0])
    assert sent == []
    t = play(dog, screen, [1, 1, 1, 2, 2], t)  # the countdown 0.75 s, then the mini-game's notice
    assert flag.is_set() and [s[0] for s in sent] == ["Lie Detector up"]
    t = play(dog, screen, [0] * 5, t)  # gone 1 s (make_dog's end_s): the cycle's over
    assert dog.cycle_t0 is None and [s[0] for s in sent] == ["Lie Detector up", "Lie Detector gone"]


def test_a_watchdog_without_a_pusher_pushes_nothing_and_a_pusher_that_raises_is_only_said(tmp_path):
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path, screen)
    assert dog.pusher is None
    play(dog, screen, [1, 0, 0, 0, 0, 0])

    class Broken:
        def seen(self, now, form, cause=None):
            raise RuntimeError("no network")

        def ended(self, now):
            raise RuntimeError("no network")
    screen = Screen()
    dog, flag, said, alarms = make_dog(tmp_path / "b", screen, pusher=Broken())
    play(dog, screen, [1, 1, 0, 0, 0, 0, 0])
    assert flag.is_set() and dog.cycle_t0 is None and dog.troubles.get("the phone push failed", 0) >= 2


def test_a_text_is_mailed_through_the_labs_account_at_a_cycles_first_sight_only_once_its_login_is_filled_in(
        tmp_path, monkeypatch):
    """The user, 2026-10-29: "Send lie detector alert to <their email-to-text address> also"; asked how, "My email via
    SMTP": lab/smtp.json made with the address and the login left for them; read at each push; mailed on its own
    thread; a failure said, never raised."""
    sent, logins = [], []

    class SMTP:
        def __init__(self, host, port, timeout):
            self.host, self.port = host, port

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            logins.append("tls")

        def login(self, user, password):
            logins.append((user, password))

        def send_message(self, msg):
            sent.append((self.host, self.port, msg["To"], msg["Subject"], msg.get_content().strip()))
    monkeypatch.setattr(notify.smtplib, "SMTP", SMTP)
    monkeypatch.setattr(notify, "send_bark", lambda *a, **k: None)  # (the alert: not here)
    path = tmp_path / "smtp.json"
    cfg, ready = notify.setup_mail("5550001111@sms.example", path)
    assert not ready and cfg["to"] == ["5550001111@sms.example"] and cfg["user"] == cfg["password"] == ""
    assert notify.load_mail(path) is None  # (no login yet: nothing goes)
    said = []
    p = Pusher.from_lab(log=said.append, mail_path=path, bark_path=tmp_path / "bark.json")
    p.seen(0.0, "countdown")
    p.ended(10.0)
    cfg.update(user="me@example.com", password="app-password")
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert notify.setup_mail("5550001111@sms.example", path)[1]  # (kept, not doubled)
    p.seen(20.0, "mini-game notice")
    p.seen(60.0, "mini-game")  # a repeat: no text
    import time
    for _ in range(200):
        if sent:
            break
        time.sleep(0.01)
    time.sleep(0.05)
    assert sent == [("smtp.gmail.com", 587, "5550001111@sms.example", "Lie Detector up",
                     "mini-game notice seen at " + sent[0][4].split("seen at ")[1])]
    assert logins == ["tls", ("me@example.com", "app-password")] and said == []

    def refused(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(notify, "send_mail", refused)
    t = notify.mail(notify.load_mail(path), "t", "x", log=said.append)
    t.join(timeout=5)
    assert said == ["the text's mail failed: OSError: refused"]


def test_the_cycles_end_goes_to_the_settings_lie_detector_gone_channels(tmp_path, monkeypatch):
    """lab/settings.toml's [alerts] lie_detector_gone, read at the cycle's end (notify.gone_channels, as the agent's
    notifier reads [alerts] at each page): the phone's by default (the ordinary push, as before); "text" a text
    through lab/smtp.json's account; "pc" the PC's beeps and toast (control.alarm.page) on a thread of its own, the
    Watchdog's looks never waiting for them; none, nothing. The cycle's first sight and the Truth Booth read no setting:
    their push and text whatever [alerts] says."""
    import threading
    import time

    from gamelab import settings
    from gamelab.control import alarm
    went = []
    monkeypatch.setattr(notify, "bark", lambda cfg, title, text, level="critical", call=False, log=None:
                        went.append(("phone", title, level)))
    monkeypatch.setattr(notify, "mail", lambda cfg, title, text, log=None: went.append(("text", title)))

    def beeps(title, text):
        time.sleep(0.3)
        went.append(("pc", title, threading.current_thread().name))
    monkeypatch.setattr(alarm, "page", beeps)
    p = Pusher.from_lab(mail_path=tmp_path / "smtp.json", bark_path=tmp_path / "bark.json")
    p.seen(0.0, "countdown")
    p.ended(5.0)
    assert went == [("phone", "Lie Detector up", "critical"), ("text", "Lie Detector up"),
                    ("phone", "Lie Detector gone", "active")]
    both = [("phone", "Lie Detector gone", "active"), ("text", "Lie Detector gone")]
    for channels, gone in (([], []), (["text"], [("text", "Lie Detector gone")]), (["phone", "text"], both)):
        settings.save({"alerts": {"lie_detector_gone": channels}})
        went.clear()
        p.seen(10.0, "countdown")
        p.ended(15.0)
        assert went == [("phone", "Lie Detector up", "critical"), ("text", "Lie Detector up"), *gone], channels
    settings.save({"alerts": {"lie_detector_gone": ["pc"], "lie_detector": ["pc"]}})
    went.clear()
    p.seen(20.0, "countdown")
    t0 = time.monotonic()
    p.ended(25.0)
    assert time.monotonic() - t0 < 0.2  # (the beeps on a thread of their own)
    for _ in range(200):
        if len(went) == 3:
            break
        time.sleep(0.01)
    assert went[:2] == [("phone", "Lie Detector up", "critical"), ("text", "Lie Detector up")]
    assert went[2] == ("pc", "Lie Detector gone", "pc-page")


def test_a_gone_push_whose_text_fails_leaves_no_cycle_open_for_the_players_next_lie_detector(tmp_path, monkeypatch):
    """The review of S1V-settings: the cycle's end went to [alerts] lie_detector_gone's channels with no try round each,
    and the cycle was closed (Pusher.t0, `missed`) only once its push had returned. A "text" channel whose lab/smtp.json
    has a "port" that isn't a whole number (notify.load_mail raises) raised out of it: the channels after it not sent,
    the cycle left open, and every later Lie Detector of the player's run (the same Pusher: an answered one's alarm is
    cleared by the player itself, AUTO_RESUME) had no first-sight push, nor its Truth Booth's: the PC's page alone.
    Each channel goes in its own try now, its failure said and the others still sent (as agent.ports.routed's), and the
    cycle is over before its push (Pusher.ended). Two cycles as the player's Watchdog drives them (the real one: its
    pushes through its _pushed, said, never raised), the second's first sight and its Truth Booth pushed."""
    from gamelab import settings
    went, said = [], []
    monkeypatch.setattr(notify, "bark", lambda cfg, title, text, level="critical", call=False, log=None, sound=None:
                        went.append(title))
    smtp = tmp_path / "smtp.json"
    smtp.write_text(json.dumps({"host": "smtp.example.com", "port": "smtp", "user": "u", "password": "p",
                                "to": ["someone@example.com"]}), encoding="utf-8")
    settings.save({"alerts": {"lie_detector_gone": ["text", "phone"]}})
    p = Pusher.from_lab(log=said.append, mail_path=smtp, bark_path=tmp_path / "bark.json")
    screen = Screen()
    dog, flag, _, _ = make_dog(tmp_path, screen, pusher=p)
    try:
        t = play(dog, screen, [1, 1, 0, 0, 0, 0, 0])  # the countdown, then gone 1 s (make_dog's end_s): its end
        assert dog.cycle_t0 is None and p.t0 is None and not p.missed
        assert went == ["Lie Detector up", "Lie Detector gone"]  # (the phone's gone push, the text's failure before it)
        assert len(said) == 1 and said[0].startswith("the Lie Detector's gone push: not sent to text (ValueError: ")
        play(dog, screen, [1, 1, 3, 3, 0, 0, 0, 0, 0], t)  # the next: the countdown, then the Truth Booth, then gone
        assert went == ["Lie Detector up", "Lie Detector gone", "Lie Detector up", "Lie Detector missed",
                        "Lie Detector gone"]
        assert dog.cycle_t0 is None and p.t0 is None and len(said) == 2
    finally:
        if dog.recording is not None:
            dog._end_recording("test over")
        for rec in dog.ended:
            rec.join(timeout=10)


def test_a_cycles_end_whose_push_raises_leaves_no_cycle_open():
    """Pusher.ended closes its cycle before its push (its `gone_fn`, or push's "default" one): one that raises (the
    Watchdog's _pushed says it) leaves no `t0` or `missed` behind, so the next sight is a new cycle's, its first-sight
    push and its Truth Booth's sent."""
    import pytest
    for gone in (None, "gone_fn"):
        sent = []

        def push(title, text, priority, text_too=False):
            sent.append(title)
            if title == "Lie Detector gone":
                raise OSError("no network")

        def gone_fn(title, text):
            sent.append(title)
            raise OSError("no network")
        p = Pusher(push, clock=lambda fmt: "01:35:32", gone_fn=gone_fn if gone else None)
        p.seen(0.0, "countdown")
        p.seen(30.0, "truth booth")
        with pytest.raises(OSError):
            p.ended(40.0)
        assert p.t0 is None and p.missed is False, gone
        p.seen(100.0, "countdown")
        p.seen(130.0, "truth booth")
        assert sent == ["Lie Detector up", "Lie Detector missed", "Lie Detector gone", "Lie Detector up",
                        "Lie Detector missed"], gone
