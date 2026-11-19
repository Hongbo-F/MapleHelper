"""The key player's leash to the agent that started it (control.player._leash, the plan's S1, [AGT] 7.3): the agent
gone however it went, the player cuts every plan it plays or is yet to take, and touches STOP, so it stops as at
`stop-player` (its plans' `finally` letting go of what they held); started as the player serves when the agent handed
it its handle (AGENT_ENV), and never without one. Its wait is a stand-in: no process is waited on."""

import threading

from gamelab.control import player as player_mod
from test_player_telemetry import _held


def test_the_leash_cuts_the_playing_plan_and_writes_stop_when_the_agent_is_gone(monkeypatch, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    monkeypatch.setattr(player_mod, "INBOX", inbox)
    monkeypatch.setattr(player_mod, "PLAYER_LOG", tmp_path / "player.log")
    for name in ("120000_walk_a1.running", "120001_walk_b2.json", "120002_other.cancel"):
        (inbox / name).write_text("{}", encoding="utf-8")
    gone = threading.Event()
    waited = []

    def wait(handle):  # (the agent's process handle: waited on until the agent's gone)
        waited.append(handle)
        return gone.wait(5.0)
    leash = player_mod._leash(4242, wait=wait)
    try:
        assert leash.name == "player-leash" and leash.daemon
        leash.join(0.2)
        assert leash.is_alive() and not player_mod.STOP.exists()  # (the agent's up: nothing done)
    finally:  # (whatever failed, the leash acts and ends now on the test's paths, never after its teardown on the lab's)
        gone.set()
        leash.join(5.0)
    assert not leash.is_alive() and waited == [4242]
    assert sorted(p.name for p in inbox.glob("*.cancel")) == ["120000_walk_a1.cancel", "120001_walk_b2.cancel",
                                                              "120002_other.cancel"]
    assert player_mod.STOP.exists()
    assert "the agent has gone: stopping" in (tmp_path / "player.log").read_text(encoding="utf-8")


class RacingInbox:
    """The inbox as the serve loop takes a plan while the leash lists it: 0001_walk.json claimed (renamed .running)
    right after the leash's first listing, whichever kind it lists first; and a splice that takes over as the cancel
    files are made (0002_splice.running new once 0001_walk.cancel is there)."""

    def __init__(self, path):
        self.path, self.listings = path, 0

    def glob(self, pattern):
        if (self.path / "0001_walk.cancel").exists() and not (self.path / "0002_splice.running").exists():
            (self.path / "0002_splice.running").write_text("{}", encoding="utf-8")
        found = list(self.path.glob(pattern))
        self.listings += 1
        if self.listings == 1 and (self.path / "0001_walk.json").exists():
            (self.path / "0001_walk.json").replace(self.path / "0001_walk.running")
        return found

    def __truediv__(self, name):
        return self.path / name


def test_the_leash_cuts_a_plan_taken_between_its_listings_and_a_splice_that_took_over(monkeypatch, tmp_path):
    """The leash lists the plans waiting before those playing, and the inbox again until it shows none not cut yet, as
    client.cut_running does: a plan the serve loop claims between its two listings (its .json, then its .running) is
    cut all the same, and a splice that took over as the cancel files were made too; nothing is left to play whole
    after the agent's gone. Then STOP."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "0001_walk.json").write_text("{}", encoding="utf-8")
    racing = RacingInbox(inbox)
    monkeypatch.setattr(player_mod, "INBOX", racing)
    monkeypatch.setattr(player_mod, "PLAYER_LOG", tmp_path / "player.log")
    leash = player_mod._leash(4242, wait=lambda handle: True)  # (the agent gone at once: it waits on nothing)
    leash.join(30.0)  # (over before the test's teardown puts the lab's paths back)
    assert not leash.is_alive()
    assert sorted(p.name for p in inbox.glob("*.cancel")) == ["0001_walk.cancel", "0002_splice.cancel"]
    assert player_mod.STOP.exists() and racing.listings >= 4  # (two rounds at least: the second found the splice)


def test_a_leash_that_cant_wait_says_so_and_does_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(player_mod, "INBOX", tmp_path)
    monkeypatch.setattr(player_mod, "PLAYER_LOG", tmp_path / "player.log")
    player_mod._leash(7, wait=lambda handle: False).join(5.0)
    assert not player_mod.STOP.exists()
    assert "the agent's handle (7) can't be waited on: no leash" in (tmp_path / "player.log").read_text(
        encoding="utf-8")


def test_the_player_is_leashed_only_when_the_agent_handed_it_its_handle(monkeypatch, tmp_path):
    leashed = []
    monkeypatch.setattr(player_mod, "_leash", lambda handle, wait=None: leashed.append(handle))
    _held(tmp_path, monkeypatch)
    monkeypatch.delenv(player_mod.AGENT_ENV, raising=False)
    player_mod._serve_held()
    assert leashed == []  # (started by hand: no agent to follow)
    monkeypatch.setenv(player_mod.AGENT_ENV, "1234")
    player_mod._serve_held()
    assert leashed == [1234]
    monkeypatch.setenv(player_mod.AGENT_ENV, "a handle")
    player_mod._serve_held()
    assert leashed == [1234]
    assert "GAMELAB_AGENT_HANDLE='a handle' isn't a handle: no leash to the agent" in (tmp_path / "player.log") \
        .read_text(encoding="utf-8")


def test_the_agents_player_keeps_a_stop_it_finds_as_it_starts(monkeypatch, tmp_path):
    """A player started by hand deletes the lab/STOP left behind as it starts; the agent's keeps it (the agent deleted
    the one before as it started it: one there was asked since, someone's `stop-player` while it started) and stops
    at once, its serve loop ending at its first look (_serve), so the agent's Keeper finds the STOP at its end."""
    monkeypatch.setattr(player_mod, "_leash", lambda handle, wait=None: None)
    stop_seen = []
    _held(tmp_path, monkeypatch, serve=lambda player, watchdog, idle_since: stop_seen.append(player_mod.STOP.exists()))
    monkeypatch.delenv(player_mod.AGENT_ENV, raising=False)
    player_mod.STOP.touch()
    player_mod._serve_held()
    assert stop_seen == [False]  # (a player started by hand: the STOP left behind deleted)
    monkeypatch.setenv(player_mod.AGENT_ENV, "1234")
    player_mod.STOP.touch()
    player_mod._serve_held()
    assert stop_seen == [False, True] and player_mod.STOP.exists()
