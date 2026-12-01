"""`python -m gamelab ctl ...` (the plan's S1, [AGT] 9.2): the agent's commands, sent over its control pipe
(agent.control: JSON both ways, this user's processes alone) from any of this user's processes, unelevated. It plays
no character and loads nothing of the stack.

- `ctl status [--json]`: how the agent is (`say_status`: halted, its guard's line says it makes no pass then,
  GUARD_HALTED), or its status as JSON; 1 for a reply that carries none (the server busy, a request the agent failed to
  take: its words said).
- `ctl hunt [policy flags] [--no-resume] [--wait]`: a hunt session, by `tour --loop`'s flags (--minutes, --map, --camp,
  --attack or --skill, --low-hp, --potion-hp, --seed, --ways, --ground-tie, --kinds) over lab/settings.toml's [hunt];
  `--wait` follows it (`ctl status` every WAIT_POLL_S, a reply with no status of its controller's asked again) to its
  end, its own session by the number the agent's reply gave it (a hunt whose stack is still being built past the
  reply's time too), and exits as `tour --loop` did: 0, 3 after a Lie Detector that ended it, a stop's own code
  (agent.supervisor.hunt_exit); 1 and no hunt asked if the status before it (how its last hunt ended) isn't given. A
  character named (--character, GAMELAB_CHARACTER) that the agent doesn't play, or one it doesn't say it plays: no
  hunt asked, REFUSED (2), as for `tour --loop`.
- `ctl stop [--now] [--quit] [--no-wait]`: the hunt stops and she parks (with none running she parks; parking or
  retreating, she stops where she is), its reply once her park is over: 0 she's there, or no park is made now
  (waiting: a park wanted, the guard's; halted, or a hunt stopped in its wait on the Lie Detector: nothing moves her),
  1 a park short of a safe place or stopped where she is (the Supervisor's Reply's `ok`). `--now`, the hard stop
  (owner question 73): every plan cut at once (the Lie Detector's alarm up too), she goes nowhere, and the key player
  stopped and held, nothing sent until `ctl resume`; its answer waited for HARD_STOP_ASK_S whatever `--no-wait` says,
  and with none by then (the agent hung, its pipe failing or not the agent's) or one that says it wasn't done, the hard
  stop done here as `stop-player` does (`stop_here`): 0 once it's done; with `--quit`, 1 unless the agent's answer
  says its end was asked (agent.main.quit_taken: the hard stop done here and its end not known to be asked, said, with
  `ctl stop --quit` to ask it once it answers). `--quit`: then the agent's end, she parked first whenever she can be
  (the owner's answers 2 of 2026-11-22, (b) of 2026-11-24's third round and 3 of 2026-11-25): with the game behind or
  minimized (typed here, this console is in front), the agent brings it to the front itself at once and she parks
  (what to do is said at once as the quit reaches the agent, QUIT_ASKED, once it's written, `say_quit_asked`: hands
  off; at the wrong resolution, the client windowed at 1920x1080 or at another size than the game's native 1366x768
  that Alt+Enter twice comes back to, it ends at once, hunting too, not parked, saying so, agent.supervisor's
  `_quit_wrong`, `_quit_hunt`; not with its client at another size where the window fix won't set it right, where no
  look follows the bring-forward: the game the person's to set back or bring there,
  agent.supervisor's `_kept_size`, her park waiting there on such a look all the same where it does, `_park_held`),
  with it in
  front already, or touched before she parks, once nobody has used the keyboard or mouse for
  agent.control.FRONT_QUIET_S, idle or waiting (hunting, her hunt's stop parks her at its next look with the game in
  front, whoever is at it), and again at once after a park the game sent behind cut short,
  agent.control.QUIT_WAIT_S at most from its taking; a Lie Detector come
  meanwhile, or up as it's asked, waited out (the owner's answer 1 of 2026-11-24: the agent and its key player up all
  through it, till its pass dialog is seen gone, the owner's answer 2 of its second round, agent.control.PASS_DIALOG_S
  from its clear at most, or QUIT_WAIT_S from the quit's taking where that's later; then the quiet rule from the
  dialog's close where a park is wanted after it, the agent's own Lie Detector clicks not anyone's input there, its
  option B), its reply waited for agent.control.QUIT_REPLY_S at most; idle or waiting with the guard knowing she's
  parked already (the owner's answer
  1 of 2026-11-24's second round: this agent's last park got her onto a safe place, none known of an agent's before
  it, nobody touching the game since by its looks all along, no park wanted: agent.supervisor's `_known_parked`; the
  switch to this console by hand, a click on it, a mouse move with the game in front, Alt+Tab from it, is touching
  it), no park and no wait, answered at once, "parked: where her last park left her, ...", 0, nobody paged, none kept;
  its reply 0 she's parked (or no game runs: nothing to park), else 1, saying plainly where she is, why (the keyboard
  or mouse in use all through its wait with the game in front, the game not brought to the front and why, sent behind
  again each time it was brought there, her hunt taken over, or what else it waited on) and that
  nothing watches her until the agent starts again (paged; the park kept for its next start, on the same game and map:
  agent.supervisor; and with the Lie Detector's alarm still up as it ends, until it runs with that alarm cleared: it
  stays up and the next start halts on it till `clear-alarm`, watching nothing meanwhile); with `--now`, no park, none
  kept. (`run --restart` asks its own quit: agent.main; RESTART_ASKED, `say_restart_asked`.) A `ctl stop` or `ctl park`
  asked while a quit waits (from another console, say) waits with it, its reply the quit's, but told at once that it
  waits with it while the quit waits out a Lie Detector, and so past its own wait, 1 (agent.supervisor's `_with_quit`:
  its reply would come past this wait, agent.control.STOP_REPLY_S). `--no-wait`: asked, its reply not waited for.
- `ctl park [--no-wait]`: she parks now (or once the game is back).
- `ctl guard [off|alert|on]`: the guard's mode set (lab/settings.toml [guard] mode, through the agent), or said.
- `ctl resume [--map M]`: out of a hard stop (the key player started again), an error's halt, or the Truth Booth's
  once its alarm is cleared (on map M: she may be on another).
- `ctl start`: the logon task run (agent.task: no prompt), then the agent waited for.
- `ctl check`: what an unelevated process may open of the agent's and perceive's (S1's access check, sending no key):
  the control pipe (its reply, its DACL and label), the agent's mutex, perceive's pipe and mutex, and one look frame
  copied out of perceive's ring.
With no agent running, NOT_RUNNING (4), but `ctl start`, and `ctl guard X`, which writes the mode through
gamelab.settings for the agent's next start. With its mutex held but its control pipe not served (its start, or a pipe
that failed), 1, NOT_SERVED said, but `ctl stop --now`, which does the hard stop here as `stop-player` does
(`stop_here`: lab/STOP, a stop by hand for the agent's Keeper, then every plan cut).

`request(verb, args, timeout)`: one request over the pipe and its reply (None: none in time, its connection, its send
and its reply each by the same deadline, or no connection that takes the wire; NoAgent: no pipe to reach);
`status_now`, `hard_stop` and `stop_here` are what `run` (agent.main, agent.elevate) and `stop-player`
(gamelab.__main__) ask of it, and `hunt_held` is `tour --loop`'s: `ctl hunt --wait` whose hunt ends with the command
(Ctrl+C, its console's close, Ctrl+Break: the held stop, which names its hunt alone: she stays where she is; running,
no park of the agent's own, a park wanted, the guard's to make, unless it's off or on alert only; not started yet,
withdrawn, nothing wanted, as HELD_ASKED says; a kill ends nothing: the hunt runs to its minutes, or till `ctl stop`),
none asked for a character the agent doesn't play.
"""

import contextlib
import json
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable
from multiprocessing import connection

from .. import winsec
from . import control
from .control import FRONT_QUIET_S
from .states import Reply

if sys.platform == "win32":
    import _winapi

NOT_RUNNING = 4         # the exit code with no agent running
REFUSED = 2             # no hunt asked: a character named that the agent doesn't play (`ctl hunt`, `tour --loop`), or
                        # for `tour --loop` no agent runs (gamelab.__main__.TOUR_LOOP_NO_AGENT: 4 is a safety stop's,
                        # and NOT_RUNNING)
INTERRUPTED = 130       # the exit code after Ctrl+C (`ctl hunt --wait` no longer following; `tour --loop` its hunt
                        # stopped)
HARD_STOP_ASK_S = 2.0   # s `ctl stop --now` waits for the agent's answer, then does the hard stop here (`stop_here`),
                        # as `stop-player` waits (gamelab.__main__.STOP_PLAYER_ASK_S)
HELD_STOP_S = 2.0       # s `tour --loop` ending before its hunt gives its held stop to reach the agent (Windows ends a
                        # process 5 s into its console's close)
# What `tour --loop` says of its held stop, asked (`_stop_held`), by what's known as it's sent: the hunt running (its
# stack built or being built, its park at its end, the agent's park after its failure), no park of the agent's own and
# the park left to the guard by its mode, which is the agent's to say (`run --guard` may be over lab/settings.toml's: off
# or on alert only, nothing parks her); not started yet (in the agent's queue, waiting for the game, or not come),
# withdrawn, no park wanted for it (Supervisor._held_posted)
HELD_ASKED = ("`ctl stop` asked: the hunt ends with `tour --loop`, where she is (running: no park of the agent's own, "
              "a park wanted, the guard's to make, unless it's off or on alert only; not started yet: withdrawn, "
              "nothing wanted; `ctl status` says how it came out)")
# What `ctl stop --quit` says at once, as it reaches the agent (once the quit is written: `say_quit_asked`; the owner's
# answers (b) of 2026-11-24's third round and 3 of 2026-11-25): the agent brings the game to the front now and parks
# her (agent.supervisor's `_quit_front`, through its gate at once: Windows telling the foreground, a key player up; a
# hunt's stop the same, `_quit_hunt`), so hands off till then; touched before she parks (the review of 11bc6e1f: her
# park held up after it, by her idle build, say, then begun over someone playing at the game), or with the game in
# front already, she parks once nobody has used the keyboard or mouse for FRONT_QUIET_S (`_brought`, `_quit_quiet`),
# and while they're in use it waits, QUIT_WAIT_S at most, then ends
# with her where she is; while she hunts, her hunt's stop parks her at its next look with the game in front, whoever is
# at it (the review of S1J-quit-now found the quiet rule said of it); asked as her hunt's stack is built, that start
# brings the game forward at once as any hunt's
# start does, and she parks at its first look (the review of S1Z-quit-now found it left out); a Lie Detector come
# meanwhile waited out (the owner's answer 1
# of 2026-11-24: the agent and its key player stay up through it, till its pass dialog is seen gone, the game behind
# brought to the front at once to see that, then the quiet rule from the dialog's close where a park is wanted after
# it, the agent's own Lie Detector clicks aside: the owner's answer 2 of its second round and its option B,
# `_quit_waits_out`, `_cleared`, `_quit_lie_over`, so what's asked of whoever is at the PC is said: answer the test,
# close the dialog or leave it for the agent's click, then hands off);
# and none made where the guard knows she's parked
# already, the agent ending at once (the owner's answer 1 of 2026-11-24's second round: agent.supervisor's
# `_known_parked`, agent.care.GuardFeature.known_parked), in the guard's words: a park this agent made (it knows none of
# an agent's before it), and nobody touching the game since by its looks, the switch to this console by hand among it
# (a click on it, a mouse move with the game in front, Alt+Tab from it), so typed by hand at the PC that's seldom so
# (the review of 4b0a388d found it said as if a click on the console didn't count: it does); at the wrong resolution
# (the client windowed at 1920x1080, or at another size than the game's native 1366x768 that Alt+Enter twice comes back
# to, set in the game's options: the owner's answer of 2026-12-01) none, the agent ending at once, not parked, saying
# so, while she hunts too (agent.supervisor's `_quit_wrong`, `_quit_hunt`: the review of 87ef7301 found the hunt's
# answered 30 s on); and none of the agent's own bring-forwards at a client size the Lie Detector's pass dialog isn't
# looked at, where no look follows them, her park after one waiting for it (full screen or windowed at another size
# with the window fix off or given up: agent.supervisor's
# `_kept_size`, QUIT_SIZE; the audit of S1J found the game pulled over the person's window again and again there, her
# park never coming), the game the person's to set back and bring forward, she parking once it's set back (her idle
# hunter isn't built till then: QUIT_SIZE_WAITS; the review of 8b5753a1 found "bring it to the front yourself" said
# there) but where her park waits on such a look all the same (`_park_held`: a minimized game the agent restored to
# read its size, or the agent before having ended with that dialog not seen gone; the review of 994b93f8 found "bring
# it to the front yourself" said of a park that couldn't come) ...
QUIT_ASKED = ("`ctl stop --quit`: she parks, then the agent ends. The agent brings the game to the front now and parks "
              "her: keep your hands off the keyboard and mouse till then (touched before she parks, or with the game "
              f"in front already, she parks once nobody has used either for {FRONT_QUIET_S:g} s; with the game at the "
              "wrong resolution, windowed at 1920x1080 or at another size Alt+Enter twice comes back to, it ends at "
              "once, while she hunts too, not parked, saying so: set it to 1366x768 in the game's options; at another "
              "size with the window fix off or given up, the agent doesn't bring it forward: set it back to 1366x768 "
              "at the game and bring it to the front "
              "yourself, she parking then but where her park waits on a look at the Lie Detector's pass dialog all "
              "the same, which doesn't come at that size (the agent having restored a minimized game to read its "
              "size, or the agent before having ended with that dialog not seen gone: `ctl status` says so); while "
              "the keyboard or mouse is in use it waits, "
              f"{control.QUIT_WAIT_S:g} s at most; past that, or with no park to be made, the agent ends "
              "with her where she is, and says so; while she hunts, her hunt's stop parks her at its next look with "
              "the game in front, whoever is at it, and a hunt's start under way brings the game forward at once, as "
              "a hunt's start does, and she parks at its first look). If the guard knows she's parked already (this "
              "agent's last park got her there and nobody has touched the game since), it ends at once; typed by hand "
              "at the PC that's seldom so, as the switch to this console counts as touching the game (a click on it, a "
              "mouse move with the game in front, Alt+Tab from it). A Lie Detector meanwhile is waited out: answer the "
              "test at the game, close its pass dialog (\"You have successfully passed\") or leave it for the agent's "
              "click about a minute after it shows (with the game behind, the agent brings it to the front at once to "
              "see the dialog closed, but not at the wrong resolution nor at another size with the window fix off or "
              "given up: set it to 1366x768 then), then keep your hands off the "
              f"keyboard and mouse for {FRONT_QUIET_S:g} s: she "
              f"parks then, within {control.QUIT_WAIT_S:g} s of the dialog's close, where a park is wanted after it")
# ... and `run --restart` (`say_restart_asked`; the owner's answer (a) of 2026-11-24's third round: agent.supervisor's
# `_restart_ends`): the agent running ends at once with no park of its own and no wait for the game, but for a park or
# retreat moving her and a Lie Detector under way, till its pass dialog is closed (the agent's own OK click on it kept:
# that answer's words, and the owner's answer 2 of its second round); the park it wants passes to the new agent, whose
# guard makes it by its own rules; but where the new agent won't take it over (the owner's answer 2 of 2026-11-25:
# another map than the one she's on, its guard off or on alert only, by this command's flags or lab/settings.toml as
# that agent will read it, agent.main's `_next_agent`; the review of dae952ff and run I's audit found a park promised
# that the new agent never made, its guard off or its start on another map, nobody paged; and so where another
# `run --restart` asked meanwhile won't, fail closed: the review of S1J-restart-park), the agent running parks her
# first as `ctl stop --quit` does (the game brought to the front now: hands off; hunting, her hunt's stop's at its next
# look, whoever is at the game, the review of S1J-restart-park; QUIT_WAIT_S at most, then not parked, said and paged:
# agent.supervisor's `_first_park`), then ends; none where the guard knows she's parked already (seldom so typed by
# hand, as above); and, as above, none of its bring-forwards, a look's or a park's, at a client size the pass dialog
# isn't looked at (the audit of S1J), her park waiting there on such a look all the same where it does (the review of
# 994b93f8); at the wrong resolution its reply saying so, between hunts and after her hunt's stop alike, and a park
# first answered at once, not parked (the owner's answer of 2026-12-01: agent.supervisor's `_restart_ends`,
# `_said_hunt_restart`, `_quit_wrong`; the review of 87ef7301 found the words left out after her hunt's stop)
RESTART_ASKED = ("`run --restart`: the agent running ends at once, with no park of its own and no wait for the game (a "
                 "park or retreat moving her finishes first, and a Lie Detector under way is waited out till its pass "
                 "dialog is closed: answer the test at the game, then close the dialog or leave it for the agent's "
                 "click; with the game behind, the agent brings it to the front itself to see that once nobody has "
                 f"used the keyboard or mouse for {FRONT_QUIET_S:g} s, but not at the wrong resolution, windowed at "
                 "1920x1080 or at another size Alt+Enter twice comes back to, nor at another size with the window fix "
                 "off or given up: set it to 1366x768 then). The park it wants "
                 "passes to the new agent, whose guard parks her once the game is in front and nobody plays her (with "
                 "the game at the wrong resolution its reply says so: set it to 1366x768 in the game's options). Where "
                 "the new agent "
                 "won't take it over (it will watch another map than the one she's on, or its guard will be off or on "
                 "alert only: by this command's --map, --guard or --no-controller, or by lab/settings.toml; or another "
                 "`run --restart` asked meanwhile won't), the agent running parks her first as `ctl stop --quit` does, "
                 "then ends: it brings the game to the front now and parks her, so keep your hands off the keyboard "
                 "and mouse till then (with the game in front already, or touched before she parks, she parks once "
                 f"nobody has used either for {FRONT_QUIET_S:g} s; at the wrong resolution it ends at once, not "
                 "parked, saying so; at another size with the window fix off or given up it doesn't bring it forward: "
                 "set it back to 1366x768 at the game and bring it to the front yourself, she parking then but where "
                 "her "
                 "park waits on a look at that dialog all the same, `ctl status` saying so; while she hunts, her "
                 "hunt's stop parks her at its next "
                 f"look with the game in front, whoever is at it; {control.QUIT_WAIT_S:g} s at most, then it ends with "
                 "her where she is, says so and pages). None "
                 "passes, and none is made, if the guard knows she's parked already (this agent's last park got her "
                 "there and nobody has touched the game since: typed by hand at the PC that's seldom so, as the switch "
                 "to this console counts as touching the game)")
# (`ctl status` while the agent is halted, its guard on or on alert only) what its guard's line adds: no pass is made
# halted, whatever the mode (agent.care; a Lie Detector's alarm left up as the agent started among it, which nothing
# but `clear-alarm` ends: the audit of S1Y-ld-quit found a bare "the guard: on" said of a start that watched nothing)
GUARD_HALTED = "but it makes no pass while the agent is halted"
CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 0, 1, 2, 5, 6
# (`console_ends`' events, in words; Windows calls no handler for a logoff or a shutdown in a process that has user32
# loaded, as gamelab's have, ending it with the session: theirs are words alone)
CONSOLE_ENDS = {CTRL_BREAK_EVENT: "Ctrl+Break", CTRL_CLOSE_EVENT: "its console closed", CTRL_LOGOFF_EVENT: "a logoff",
                CTRL_SHUTDOWN_EVENT: "a shutdown"}
WAIT_POLL_S = 2.0       # s between `ctl hunt --wait`'s looks at the agent
UP_POLL_S = 2.0         # s a look at whether the agent is up waits for its answer (agent.elevate.wait_until_up's)
PERCEIVE_WAIT_S = 10.0  # s `ctl check` waits for perceive's welcome, and for a state of its
ERROR_FILE_NOT_FOUND = 2
NO_AGENT = "no agent runs (`python -m gamelab run` starts it)"
NOT_SERVED = ("the agent runs (its mutex is held), but its control pipe isn't served: starting, or it failed (see "
              "lab/agent.log); `ctl stop --now` and `stop-player` still stop the key player")


class NoAgent(Exception):
    """No control pipe to reach: no agent runs, or its pipe isn't served (yet)."""


def say_quit_asked(said: str = QUIT_ASKED) -> None:
    """QUIT_ASKED said in this console (`ctl stop --quit`'s `request` `sent`; `run --restart`'s RESTART_ASKED:
    `say_restart_asked`), once the quit is written to the agent: a print that stalls (a QuickEdit selection, Ctrl+S,
    Pause) holds what it says alone, and one that fails (its stdout closed or full) is no matter to the quit. The
    review of S1X-quit found it printed as the connection was made, before the request: a print stalled past
    agent.control.READ_S had the agent drop the connection, no stop delivered, and one that failed was taken for no
    reply ("the agent didn't answer")."""
    try:
        print(said, flush=True)
    except (OSError, ValueError):  # (a closed stdout raises ValueError; a broken one OSError)
        pass


def say_restart_asked() -> None:
    """RESTART_ASKED said in this console, as `say_quit_asked` says the quit's (`run --restart`'s `request` `sent`)."""
    say_quit_asked(RESTART_ASKED)


def _open(address: str, deadline: float):
    """A connection to the pipe `address` (multiprocessing's PipeConnection, as its Client makes one, with a deadline
    of its own: Client's waits 20 s for a busy pipe); None if none could be made by `deadline` (busy all along, or
    refused), or if the pipe there won't read in messages, the wire's (not the agent's: another program's at its name,
    its handle closed); NoAgent if there's no such pipe."""
    while True:
        left_ms = int((deadline - time.monotonic()) * 1000)
        try:
            _winapi.WaitNamedPipe(address, max(1, min(1000, left_ms)))  # (0 is the pipe's own default: for ever)
            handle = _winapi.CreateFile(address, _winapi.GENERIC_READ | _winapi.GENERIC_WRITE, 0, _winapi.NULL,
                                        _winapi.OPEN_EXISTING, _winapi.FILE_FLAG_OVERLAPPED, _winapi.NULL)
        except OSError as e:
            if e.winerror == ERROR_FILE_NOT_FOUND:
                raise NoAgent(address) from None
            if e.winerror in (_winapi.ERROR_SEM_TIMEOUT, _winapi.ERROR_PIPE_BUSY) and time.monotonic() < deadline:
                continue
            return None
        break
    try:
        _winapi.SetNamedPipeHandleState(handle, _winapi.PIPE_READMODE_MESSAGE, None, None)
    except OSError:  # (a byte pipe: ERROR_INVALID_PARAMETER)
        _winapi.CloseHandle(handle)
        return None
    return connection.PipeConnection(handle)


def _send(conn, data: bytes, deadline: float) -> bool:
    """`data` written on `conn` (`_open`'s) as one message by `deadline`: whether it was. Past it, its write cancelled
    and waited for to be over (what was taken of it, if anything, stands). multiprocessing's own send_bytes waits for
    ever for a pipe that holds the write: one with no buffer that never reads (another program's at the agent's
    name: the agent's own instances take a request whole, MAX_REQUEST bytes into BUFSIZE), which kept `stop-player`
    and `ctl stop --now` from their fallback for as long as it held it (the review of S1S-agent)."""
    ov, err = _winapi.WriteFile(conn.fileno(), data, overlapped=True)
    try:
        if err == _winapi.ERROR_IO_PENDING:
            left_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if _winapi.WaitForMultipleObjects([ov.event], False, left_ms) != _winapi.WAIT_OBJECT_0:
                ov.cancel()
    except BaseException:  # (Ctrl+C in the wait: the write cancelled before it goes on)
        ov.cancel()
        raise
    finally:
        written, err = ov.GetOverlappedResult(True)
    return err == 0 and written == len(data)


def request(verb: str, args: dict | None = None, timeout: float = control.REPLY_S, *, address: str | None = None,
            wait: bool = True, seen: Callable[[object], None] | None = None,
            sent: Callable[[], None] | None = None) -> Reply | None:
    """`verb` with `args` asked of the agent over its control pipe (`address`; None: winsec.AGENT_PIPE as it is now),
    its reply waited for `timeout` s at most, the connection's making and the request's send counted (`_open`,
    `_send`: each by the same deadline): None if none came (the agent hung or slow, busy all along, a pipe that took
    no request in that time, or the connection broken: what was asked stands if it took it). `wait` False: sent and
    not waited for (a reply saying so). NoAgent: no pipe to reach. `seen(conn)`: the connection, once made (`ctl
    check` reads its pipe's security there), before the request is sent: nothing of it may take long, the agent
    dropping a connection that sends nothing in agent.control.READ_S. `sent()`: told once the request is written,
    before its reply is waited for, what it raises its own to catch (`say_quit_asked`: a console print that stalls,
    a QuickEdit selection say, delays what it says alone; one that fails is no matter to the request)."""
    deadline = time.monotonic() + timeout
    conn = _open(address or winsec.AGENT_PIPE, deadline)
    if conn is None:
        return None
    try:
        if seen is not None:
            seen(conn)
        if not _send(conn, control.encode_request(verb, args), deadline):
            return None
        if sent is not None:
            sent()
        if not wait:
            return Reply(True, f"asked: `ctl {verb}` (its reply not waited for)")
        if not conn.poll(max(0.0, deadline - time.monotonic())):
            return None
        return control.parse_reply(conn.recv_bytes(control.MAX_REPLY))
    except (OSError, EOFError, control.BadReply):
        return None
    finally:
        try:
            conn.close()
        except OSError:
            pass


def status_now(timeout: float = control.STATUS_S) -> dict | None:
    """The agent's status as its control pipe answers it now (agent.main.Agent.status); None while it doesn't (no
    agent, its pipe not served yet, no answer in `timeout`)."""
    try:
        reply = request("status", {}, timeout)
    except NoAgent:
        return None
    return None if reply is None else reply.status


def hard_stop(timeout: float) -> Reply | None:
    """`ctl stop --now` asked of the agent (`stop-player`'s, while it runs), its reply waited for `timeout` s, its
    connection and send too (`request`): None if none came, whatever kept it (no pipe to reach, the agent silent, a
    pipe that failed, isn't the agent's or takes no request, an ask that raised: said), so the caller stops the
    player itself (`stop_here`), as it does for a reply that says it wasn't done: it never raises but to Ctrl+C."""
    try:
        return request("stop", {"now": True}, timeout)
    except NoAgent:
        return None
    except Exception as e:  # (nothing of the ask keeps the stop from being done)
        print(f"the agent not asked ({type(e).__name__}: {e})")
        return None


def stop_here() -> None:
    """The hard stop done here, with no word from the agent that it did it (its control pipe silent, failing, not the
    agent's or not served, an ask that raised, or its reply that it wasn't done: `stop-player`'s, and `ctl stop
    --now`'s, `_hard_stop`): lab/STOP touched first (the key player reads it inside a plan too, and a cut that fails
    stops nothing), then every plan cut, the Lie Detector's alarm up too. The agent's Keeper takes that STOP as a stop
    by hand: the player held until `ctl resume`, its controller told (HardStop). A cut that fails is said."""
    from .. import paths
    from ..control import client
    paths.STOP.parent.mkdir(parents=True, exist_ok=True)
    paths.STOP.touch()
    try:
        client.cut_running()
    except OSError as e:
        print(f"the plans not cut ({type(e).__name__}: {e}): lab/STOP stops the player all the same")


# --- how it says the agent is -------------------------------------------------------------------------------------

def _span(s: float) -> str:
    s = max(0, int(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def say_status(status: dict | None) -> list[str]:
    """The agent's status (agent.main.Agent.status: itself, its controller's snapshot, its children) in lines."""
    if not isinstance(status, dict):
        return ["the agent said nothing of itself"]
    agent = status.get("agent") if isinstance(status.get("agent"), dict) else {}
    head = (f"the agent: pid {agent.get('pid')}, {agent.get('character') or '?'}, "
            + ("elevated" if agent.get("elevated") else "not elevated"))
    if isinstance(agent.get("started"), int | float):
        head += f", up {_span(time.time() - agent['started'])}"
    if agent.get("no_controller"):
        head += ", no controller (run --no-controller): nothing sends a plan"
    if agent.get("stopping"):
        head += f"; stopping ({agent['stopping']})"
    lines = [head]
    c = status.get("controller") if isinstance(status.get("controller"), dict) else {}
    if c.get("error"):
        lines.append(f"  its controller didn't say: {c['error']}")
    elif c:
        lines.append("  " + _state_line(c))
        session = c.get("session")
        if isinstance(session, dict):
            left = session.get("left_s")
            lines.append(f"  its hunt: map {session.get('map')}, "
                         + ("until stopped" if session.get("minutes") is None else
                            f"{session['minutes']:g} min" + (f" ({_span(left)} left)" if left is not None else ""))
                         + f", {session.get('segments')} segment(s), {session.get('resumes')} resume(s) after "
                           f"{session.get('lie_detectors')} Lie Detector(s)")
        if c.get("hunt_asked"):
            lines.append("  a hunt asked for starts once the game is back")
        if c.get("quit"):  # (a `ctl stop --quit` or `run --restart` taken: what it waits on)
            lines.append(f"  {c['quit']}")
        if c.get("guard_mode"):  # (halted, its mode said with GUARD_HALTED: it makes no pass then)
            halted = c.get("state") == "halted" and c["guard_mode"] != "off"
            lines.append(f"  the guard: {c['guard_mode']}" + (f", {GUARD_HALTED}" if halted else ""))
        if c.get("last_outcome"):
            lines.append(f"  her last park or retreat: {c['last_outcome']}")
        want = c.get("wanted_park")
        if isinstance(want, dict):
            lines.append(f"  a park wanted{' (urgent)' if want.get('urgent') else ''}: {want.get('why')}")
        alarm = c.get("alarm")
        if isinstance(alarm, dict):
            lines.append(f"  the Lie Detector's alarm is up ({alarm.get('seen_first') or alarm.get('form') or '?'})")
        last = c.get("last_hunt")
        if isinstance(last, dict):
            lines.append(f"  its last hunt: over ({last.get('over') or '?'}), exit {last.get('exit')}")
    kids = status.get("children") if isinstance(status.get("children"), dict) else {}
    said = []
    for name, kid in kids.items():
        if not isinstance(kid, dict):
            continue
        how = kid.get("state") or "?"
        if kid.get("pid") is not None:
            how = f"pid {kid['pid']}, {how}" + (f" {_span(kid['up_s'])}" if kid.get("up_s") is not None else "")
        if kid.get("why"):
            how += f": {kid['why']}"
        said.append(f"{name} ({how})")
    lines.append("  its children: " + ("; ".join(said) or "none"))
    return lines


def _state_line(c: dict) -> str:
    """The controller's state, its halt and why, its map, in a line."""
    state = c.get("state") or "?"
    if c.get("halt"):
        state += f" ({c['halt']})"
    return (f"it's {state}" + (f": {c['why']}" if c.get("why") else "")
            + (f" (map {c['map']})" if c.get("map") else ""))


# --- the command --------------------------------------------------------------------------------------------------

def _ask(verb: str, args: dict, timeout: float, wait: bool = True, seen: Callable[[object], None] | None = None,
         sent: Callable[[], None] | None = None) -> tuple[Reply | None, int]:
    """`verb` asked (`request`; `seen`, its connection once made; `sent`, told once the request is written), what can't
    be answered said: (its reply, 0), or (None, the exit code): NOT_RUNNING with no agent, 1 with its pipe not served
    or no reply."""
    try:
        reply = request(verb, args, timeout, wait=wait, seen=seen, sent=sent)
    except NoAgent:
        if winsec.agent_running():
            print(NOT_SERVED)
            return None, 1
        print(NO_AGENT)
        return None, NOT_RUNNING
    if reply is None:
        print(f"the agent didn't answer in {timeout:g} s (see lab/agent.log): what was asked stands if it took it")
        return None, 1
    return reply, 0


def _said(reply: Reply) -> int:
    print(reply.said)
    return 0 if reply.ok else 1


def _hard_stop(quit_: bool) -> int:
    """`ctl stop --now [--quit]` (see the top): the hard stop asked of the agent, its answer waited for HARD_STOP_ASK_S
    (it answers once her activity has ended: the cut, the gate and the player's hold are done as it takes it), and done
    here as `stop-player` does it (`stop_here`: lab/STOP, which the agent's Keeper takes as a stop by hand, then every
    plan cut), said, whenever the agent can't be known to have done it: its mutex held but its control pipe not served
    (its start, before the pipe is; a pipe that failed: paged), no answer by then (the agent hung, its pipe busy all
    along or failing, or not the agent's), or an answer that says it wasn't done (not ok). NOT_RUNNING with no agent
    (nothing done). 0 once it's done, by the agent or here; with `--quit`, 1 unless the agent's answer says its end was
    asked (agent.main.quit_taken)."""
    served = True
    try:
        reply = request("stop", {"now": True, **({"quit": True} if quit_ else {})}, HARD_STOP_ASK_S)
    except NoAgent:
        if not winsec.agent_running():
            print(NO_AGENT)
            return NOT_RUNNING
        print(NOT_SERVED)
        reply, why, served = None, "its control pipe isn't served", False
    except Exception as e:  # (nothing of the ask keeps the stop from being done)
        reply, why = None, f"the agent not asked ({type(e).__name__}: {e})"
    else:
        why = f"the agent didn't answer in {HARD_STOP_ASK_S:g} s" if reply is None else "the agent didn't do it"
    if reply is not None:
        print(reply.said)
        if reply.ok:
            return 0
    print(f"{why}: the hard stop done here: lab/STOP touched and every plan cut (the agent holds the key player until "
          "`ctl resume`)")
    stop_here()
    if not quit_:
        return 0
    from .main import quit_taken
    if reply is not None and quit_taken(reply):
        return 0
    print(("the agent's end not known to be asked" if served and reply is None else "the agent's end not asked")
          + f": {why} (`ctl stop --quit` once it answers)")
    return 1


def hunt_args(args) -> dict:
    """`ctl hunt`'s flags (`tour --loop`'s) as the wire's args (agent.control.HUNT_ARGS): those given alone."""
    out = {}
    for name in ("minutes", "map", "low_hp", "potion_hp", "seed", "ways", "ground_tie"):
        value = getattr(args, name, None)
        if value is not None:
            out[name] = value
    attack = "skill" if getattr(args, "skill", False) else getattr(args, "attack", None)
    if attack is not None:
        out["attack"] = attack
    if getattr(args, "kinds", None):
        out["kinds"] = [kind.strip() for kind in args.kinds.split(",") if kind.strip()]
    for name in ("camp", "no_resume"):
        if getattr(args, name, False):
            out[name] = True
    return out


def cmd_ctl(args, character: str | None = None) -> int:
    """`python -m gamelab ctl <verb>` (see the top): its exit code. `character`: the one named (--character,
    GAMELAB_CHARACTER; None, none), which `ctl hunt` checks the agent plays (`_hunt`)."""
    verb = args.verb
    if verb == "start":
        return _start()
    if verb == "check":
        return _check()
    if verb == "guard" and not winsec.agent_running():
        return _guard_file(args.mode)
    if verb == "status":
        reply, code = _ask("status", {}, control.STATUS_S)
        if reply is None:
            return code
        if not reply.ok:  # (no status in it: the server busy, a request the agent failed to take)
            print(reply.said)
            return 1
        if args.json:
            print(json.dumps(reply.status, indent=1, default=str))
        else:
            print("\n".join(say_status(reply.status)))
        return 0
    if verb == "hunt":
        return _hunt(args, character=character)
    if verb == "stop" and getattr(args, "now", False):
        return _hard_stop(bool(getattr(args, "quit", False)))
    if verb in ("stop", "park"):
        quit_ = verb == "stop" and getattr(args, "quit", False)
        reply, code = _ask(verb, {"quit": True} if quit_ else {}, control.QUIT_REPLY_S if quit_ else
                           control.STOP_REPLY_S, wait=not args.no_wait, sent=say_quit_asked if quit_ else None)
        return code if reply is None else _said(reply)
    if verb == "guard":
        reply, code = _ask("guard", {} if args.mode is None else {"mode": args.mode}, control.STATUS_S)
        return code if reply is None else _said(reply)
    if verb == "resume":
        reply, code = _ask("resume", {} if args.map is None else {"map": args.map}, control.REPLY_S)
        return code if reply is None else _said(reply)
    print(f"no such ctl command: {verb}")
    return 2


def _controller_of(reply: Reply) -> tuple[dict | None, str]:
    """A reply to `status` as its controller's snapshot, or (None, why there's none): a reply that carries no status
    (not ok: the server busy, a request the agent failed to take; its words), or a controller that didn't say (its
    snapshot's error). Never a status read from what isn't one: a hunt that runs isn't over, nor one that never ran."""
    if not reply.ok or not isinstance(reply.status, dict):
        return None, reply.said
    c = reply.status.get("controller")
    if not isinstance(c, dict):
        return None, "no controller in its status"
    if c.get("error"):
        return None, f"its controller didn't say: {c['error']}"
    return c, ""


def _hunt(args, character: str | None = None, held: bool = False) -> int:
    """`ctl hunt`: asked, its reply said (once her stack is built, or once the game is back, or as the Lie Detector
    stops its start: it starts once that's answered, or with resume off, not ok, none follows); `--wait`: then followed
    to its end (`_follow`: its own session, by the number the reply gave it; one whose stack is still being built past
    the reply's time too, the reply not ok but with that number: it stands), how its last hunt ended read before it
    was asked (not given, busy or failed: said, 1, and no hunt asked, as its end couldn't be told from the one before
    by an agent that numbers none). Ctrl+C as it's followed: no longer followed, the hunt goes on (INTERRUPTED); its
    control pipe gone while the agent runs: said, 1 (`_follow`). `character`: the one named (--character,
    GAMELAB_CHARACTER), the agent's status read first, `--wait` or not, and no hunt asked (REFUSED) if it plays another
    or doesn't say whom (`_plays_other`: its hunt plays its own, her keys, attack and physics; the audit of S1 found
    `ctl hunt` hunting so with the name ignored). `held`: `tour --loop`'s (`hunt_held`)."""
    before = 0
    if args.wait or character:
        reply, code = _ask("status", {}, control.STATUS_S)
        if reply is None:  # (`tour --loop`'s with no agent running: REFUSED, as with none at its start)
            return REFUSED if held and code == NOT_RUNNING else code
        c, why = _controller_of(reply)
        if c is None and args.wait:
            print(f"the hunt not asked: the agent didn't say how it is ({why}); `ctl hunt --wait` again")
            return 1
        if character and (other := _plays_other(reply.status, character)) is not None:
            print(other)
            return REFUSED
        last = None if c is None else c.get("last_hunt")
        before = last.get("n", 0) if isinstance(last, dict) else 0
    if held:
        return _held(args, before)
    reply, code = _ask("hunt", hunt_args(args), control.REPLY_S)
    if reply is None:
        return code
    print(reply.said)
    if not args.wait or (not reply.ok and reply.hunt is None):  # (refused or withdrawn: nothing of it stands)
        return 0 if reply.ok else 1
    try:
        return _follow(before, reply.hunt)
    except KeyboardInterrupt:
        print("no longer followed: the hunt goes on (`ctl stop` ends it)")
        return INTERRUPTED
    except NoAgent:  # (its control pipe gone, the agent up: said by `_follow`)
        return 1


def hunt_held(args, character: str | None = None) -> int:
    """`tour --loop` (gamelab.__main__._tour_loop): `ctl hunt --wait` by `args` (a `ctl hunt` namespace) whose hunt is
    this command's, as when `tour --loop` hunted in its own process (the review of C29: Ctrl+C or its console's close
    had left the agent's hunt going): refused, nothing asked (REFUSED), when `character` (named: --character,
    GAMELAB_CHARACTER; None, none) isn't the one the agent plays, whose keys, attack and physics its hunt has
    (`_plays_other`), and with no agent running by its asks (REFUSED too, said: an agent ended since
    `_tour_loop`'s look; 4 is a safety stop's); once asked, ended with this command's end as the command sees it
    (`_held`: Ctrl+C, its console's close, Ctrl+Break, no reply in time, anything raised), with no park of the
    agent's own. A kill ends nothing: the hunt asked names no process of the command's for the agent to watch, so it
    runs on to its minutes (the grind loops pass their time left), until `ctl stop` or `stop-player` ends it. A logoff
    or a shutdown asks nothing either (Windows calls no console handler for them in a process with user32 loaded:
    `console_ends`), but ends the agent, and its hunt, with the session (the agent's own end at Windows' session end:
    agent.main's fast shutdown, no park)."""
    return _hunt(args, character=character, held=True)


def _plays_other(status, character: str) -> str | None:
    """Why `ctl hunt` or `tour --loop`, `character` named, asks no hunt of the agent whose status is `status`: it plays
    another, or doesn't say whom (none asked then: its hunt would play hers, not the one named); None: it plays
    `character`."""
    agent = status.get("agent") if isinstance(status, dict) else None
    plays = agent.get("character") if isinstance(agent, dict) else None
    if plays == character:
        return None
    if not plays:
        return f"refused: the agent didn't say who it plays (`ctl status`): no hunt asked for {character}"
    return (f"refused: the agent plays {plays} (`ctl status`), not {character}: no hunt asked. `python -m gamelab run "
            f"--restart --character {character}` starts it again as {character}")


def _held(args, before: int) -> int:
    """`tour --loop`'s hunt (`hunt_held`): asked and followed as `ctl hunt --wait` does (its own session, by the number
    the reply gave it: one whose stack is still being built past the reply's time too, followed as taken: the review
    of C29 found that reply read as a refusal, and the hunt left to start held by nothing), named for its end's stop
    (`held`: a name of this command's own, a uuid's), and ended with this command once the connection that asks it is
    made (it may have been asked from then): whatever ends the command before the hunt's end is known asks the held
    stop once (`_stop_held`: that hunt alone ends where she is, no park of the agent's own, a park wanted, the
    guard's to make, unless it's off or on alert only; one not started yet withdrawn, one still being built cut short
    or never built, one that reaches the agent after it never started; over, what the agent does after it stopped
    where she is or never begun, the park after its failure among it), Ctrl+C as its reply is awaited or as it's
    followed (INTERRUPTED), no reply in time, anything raised, its control pipe gone while the agent runs (said, 1:
    its end not known), and its console's close or Ctrl+Break (`console_ends`, on Windows' thread); with no
    connection made yet nothing is stopped (no agent running then: REFUSED, said). Its end known (over, never run,
    the agent ended) or the hunt refused (a reply not ok with no number: refused, or withdrawn by the agent past its
    reply's time, so none stands), none is asked."""
    lock, asked, settled = threading.Lock(), [], []
    held = uuid.uuid4().hex

    def end(why: str) -> None:
        with lock:
            if not asked or settled:
                return
            settled.append(why)
        _stop_held(why, held)

    def known() -> None:  # (the hunt's end known, or none taken: nothing of it to stop)
        with lock:
            settled.append(None)

    with console_ends(lambda kind: end(CONSOLE_ENDS.get(kind, f"console event {kind}"))):
        try:
            reply, code = _ask("hunt", {**hunt_args(args), "held": held}, control.REPLY_S,
                               seen=lambda conn: asked.append(True))
            if reply is None:  # (no agent runs since its look: nothing asked, as with none; no reply: stopped below)
                return REFUSED if code == NOT_RUNNING else code
            print(reply.said)
            if not reply.ok and reply.hunt is None:  # (refused, or withdrawn: nothing of it stands)
                known()
                return 1
            code = _follow(before, reply.hunt)
            known()
            return code
        except KeyboardInterrupt:
            if not asked:
                print("Ctrl+C: no hunt asked")
            end("Ctrl+C")
            return INTERRUPTED
        except NoAgent:  # (its control pipe gone, the agent up: said by `_follow`; its stop's ask below says it too)
            return 1
        finally:
            end("`tour --loop` ended before its hunt")


def _stop_held(why: str, held: str) -> bool:
    """`tour --loop` ending before its hunt (`why`): the held stop asked of the agent (`ctl stop` naming the hunt
    `held`: agent.supervisor's held stop), its reply not waited for (HELD_STOP_S to reach it, Ctrl+C held off
    meanwhile: asked whole; the agent's control server takes it however busy, agent.control._taken_busy), so that
    hunt alone ends with it, where she is: no park of the agent's own, whoever ended the command may be at the game (a
    park wanted, the guard's, which it makes once nobody plays her, unless it's off or on alert only: said so, as the
    mode in effect is the agent's to say, `ctl status`); said. Whether it was asked. With its control pipe gone while
    the agent runs, said with the stops that still work (NOT_SERVED)."""
    with _ctrl_c_held():
        try:
            asked = request("stop", {"held": held}, HELD_STOP_S, wait=False) is not None
            said = HELD_ASKED if asked else (f"`ctl stop` not asked: the agent didn't take it in {HELD_STOP_S:g} s "
                                             "(`ctl stop` ends the hunt)")
        except NoAgent:
            asked = False
            said = (f"`ctl stop` not asked: {NOT_SERVED}" if winsec.agent_running() else
                    "no agent runs: its hunt has ended with it")
        except Exception as e:  # (said: nothing of the ask outlives the command)
            asked, said = False, f"`ctl stop` not asked ({type(e).__name__}: {e}): `ctl stop` ends the hunt"
        try:
            print(f"{why}: {said}", flush=True)
        except (OSError, ValueError):  # (its console closing)
            pass
    return asked


@contextlib.contextmanager
def _ctrl_c_held():
    """Ctrl+C held off while the block runs (SIGINT ignored, on the main thread: one pressed meanwhile is lost), so a
    request is asked whole; elsewhere, or with a handler Python didn't set, nothing held."""
    old = signal.getsignal(signal.SIGINT) if threading.current_thread() is threading.main_thread() else None
    if old is None:
        yield
        return
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


def _kernel32():
    """kernel32, for `console_ends` (a WinDLL of its own: its functions' argtypes are its)."""
    import ctypes
    return ctypes.WinDLL("kernel32", use_last_error=True)


@contextlib.contextmanager
def console_ends(fn: Callable[[int], None]):
    """While the block runs, `fn(kind)` on this process's console's close or Ctrl+Break (a CTRL_*_EVENT `kind`), on
    the thread Windows calls its handler on, before the process ends as the event has it (Windows gives a close 5 s);
    Ctrl+C is Python's own (KeyboardInterrupt on the main thread). Not on a logoff or a shutdown: Windows calls no
    handler for those in a process that has user32 loaded (gamelab's have it from their imports: maplehelper.win32),
    and ends it with the session. None with no console (pythonw), or where the handler can't be set (said). Its
    handler let go of as the block ends."""
    import ctypes
    from ctypes import wintypes
    k32 = handler = None
    try:
        k32 = _kernel32()
        k32.GetConsoleWindow.restype = wintypes.HWND
        if k32.GetConsoleWindow():
            routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

            def on_event(kind: int) -> bool:
                if kind != CTRL_C_EVENT:
                    try:
                        fn(kind)
                    except Exception:  # (nothing of it keeps the process from its end)
                        pass
                return False  # (the next handler's: Python's for Ctrl+C, Windows' end of the process for the rest)
            handler = routine(on_event)
            k32.SetConsoleCtrlHandler.argtypes = (routine, wintypes.BOOL)
            if not k32.SetConsoleCtrlHandler(handler, True):
                handler = None
                print(f"no console handler (error {ctypes.get_last_error()}): this console's close doesn't stop the "
                      "hunt (`ctl stop` does)")
    except (OSError, AttributeError) as e:
        handler = None
        print(f"no console handler ({type(e).__name__}: {e}): this console's close doesn't stop the hunt (`ctl stop` "
              "does)")
    try:
        yield
    finally:
        if handler is not None:
            k32.SetConsoleCtrlHandler(handler, False)


def _follow(before: int, hunt: int | None = None) -> int:
    """`ctl hunt --wait`: the agent's state said as it changes (`ctl status` every WAIT_POLL_S) until the hunt asked
    for is over: its own session, by the number the agent's reply gave it (`hunt`: its controller's last hunt's count
    that one; the review of C29 found one asked as the last session parked at its end followed as that session, its
    end and exit code taken for this one's while it hunted on), or, from an agent whose reply gives none, the first
    whose count is past `before`, read before it was asked. Its exit code (agent.supervisor.hunt_exit's, as `tour
    --loop` exited); 1 if another hunt is over since it (its own end not known), if it never ran (withdrawn by a `ctl
    stop` or a `ctl park`, dropped by a halt while it waited for the game) or the agent ended. No answer, or one with no
    status of its controller's (busy, failed: said), is asked again: the hunt goes on. No pipe to reach while the agent
    runs (its mutex held: winsec.agent_running) isn't its end: its control pipe failed (paged) and its hunt may run on,
    so it's said with the stops that still work (NOT_SERVED) and NoAgent raised (the review of C29 found it taken for
    the agent's end, `tour --loop` saying its hunt ended while it ran on)."""
    said = None
    while True:
        try:
            reply = request("status", {}, control.STATUS_S)
        except NoAgent:
            if winsec.agent_running():
                print(f"the hunt can't be followed, and may run on: {NOT_SERVED}")
                raise
            print("the agent has ended: the hunt with it")
            return 1
        c, why = (None, "") if reply is None else _controller_of(reply)
        line = f"the agent didn't say how it is ({why}): asked again" if why else None
        if c is not None:
            last = c.get("last_hunt") if isinstance(c.get("last_hunt"), dict) else {}
            n = last.get("n") if type(last.get("n")) is int else 0
            if n > before if hunt is None else n >= hunt:
                if hunt is not None and n > hunt:
                    print(f"the hunt is over, and another since: how it ended isn't known ({_state_line(c)})")
                    return 1
                print(f"the hunt is over ({last.get('over') or '?'})"
                      + (f"; her last park: {c['last_outcome']}" if c.get("last_outcome") else ""))
                code = last.get("exit")
                return code if isinstance(code, int) else 1
            if c.get("session") is None and not c.get("hunt_asked"):
                print(f"the hunt asked for didn't run: {_state_line(c)}")
                return 1
            line = _state_line(c)
        if line is not None and line != said:
            print(line, flush=True)
            said = line
        time.sleep(WAIT_POLL_S)


def _guard_file(mode: str | None) -> int:
    """`ctl guard [mode]` with no agent: the mode written for its next start (gamelab.settings.save), or said (exit
    NOT_RUNNING)."""
    from .. import settings
    try:
        if mode is None:
            print(f"{NO_AGENT}; the guard is {settings.current().guard.mode} at its start (lab/settings.toml [guard] "
                  "mode)")
            return NOT_RUNNING
        features = settings.save({"guard": {"mode": mode}})
    except settings.SettingsError as e:
        print(f"the guard's mode not set: {e}" if mode is not None else str(e))
        return 1
    print(f"the guard is {features.guard.mode} (lab/settings.toml [guard] mode): set for the agent's next start (no "
          "agent runs)")
    return 0


def _start() -> int:
    """`ctl start`: an agent running said; else its logon task run (agent.task.start: no prompt) and the agent waited
    for (agent.elevate.wait_until_up), its status said."""
    from . import elevate, main, task
    if winsec.agent_running():
        print("an agent runs already:")
        print("\n".join(say_status(status_now())))
        return 0
    rc = task.start()
    if rc != 0:
        print(f"the logon task {task.TASK} didn't run (schtasks: {rc}): `python -m gamelab run --install-task` sets it "
              "up (one prompt, once), or `python -m gamelab run` starts the agent")
        return 1
    print(f"the agent is starting through the logon task {task.TASK} (no prompt)")
    status = elevate.wait_until_up(main.AGENT_UP_WAIT_S)
    if status is None:
        print(main.NOT_UP)
        return 1
    print("\n".join(say_status(status)))
    return 0


def _check() -> int:
    """`ctl check` (see the top): each part opened or not, said; 0 if all were."""
    from ..localization import service
    from ..localization.worldstate import Asks
    ok, sddl = True, []

    def part(what: str, fn: Callable[[], str]) -> None:
        nonlocal ok
        try:
            print(f"{what}: {fn()}")
        except Exception as e:
            ok = False
            print(f"{what}: not read ({type(e).__name__}: {e})")

    def pipe(conn) -> None:  # (its security as the connection is made: a handle of this process's to the pipe)
        try:
            sddl.append(winsec.security_of(conn.fileno()))
        except OSError as e:
            sddl.append(f"not read ({type(e).__name__}: {e})")
    try:
        reply = request("status", {}, control.STATUS_S, seen=pipe)
    except NoAgent:
        print(NOT_SERVED if winsec.agent_running() else NO_AGENT)
        return 1 if winsec.agent_running() else NOT_RUNNING
    if reply is None:
        ok = False
        print(f"the agent's control pipe: opened, but no answer in {control.STATUS_S:g} s")
    else:
        print("\n".join(say_status(reply.status)))
    print("the agent's control pipe: " + (sddl[0] if sddl else "not opened"))
    part("the agent's mutex", lambda: winsec.mutex_security(winsec.AGENT_MUTEX))
    part("perceive's mutex", lambda: winsec.mutex_security(service.MUTEX))
    client = service.ServiceClient("ctl-check", ensure=None, log=lambda line: None)
    try:
        try:
            reached = client.ready(PERCEIVE_WAIT_S)
        except RuntimeError as e:  # (refused)
            reached, client.why = False, str(e)
        if not reached:
            ok = False
            print(f"perceive: not reached ({client.why})")
        else:
            conn = getattr(client, "_conn", None)
            part("perceive's pipe", lambda: "no connection to read it from" if conn is None else
                 winsec.security_of(conn._handle))
            st = client.latest(Asks(time.monotonic()), timeout=PERCEIVE_WAIT_S)
            if st is None:
                problem = client.problem()
                print(f"perceive's look ring: no state to copy a frame of ({problem.why if problem else 'none'})")
            else:
                frame, lost = client.frame_of(st), client.lost
                print("perceive's look ring: " + ("its frame was overwritten before it was copied" if lost else
                                                  f"one frame copied out ({frame.shape[1]}x{frame.shape[0]})"))
    finally:
        client.close()
    return 0 if ok else 1
