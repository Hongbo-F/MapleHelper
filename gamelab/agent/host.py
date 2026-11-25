"""The controller as the agent's process sees it (the plan's S1, [AGT] 10): what runs on the agent-controller thread and
sends every plan, behind an interface that keeps the process's code (agent.main, agent.children) off the stack.

- `Controller`: `run(stop)` (the thread's body: the Supervisor's loop, returning once `shutdown`), `post(cmd)` (a
  command from the control pipe, its reply; agent.control's HuntAsk, `ctl hunt`'s flags, made a Hunt by
  lab/settings.toml's [hunt] as the agent reads it then), `submit(cmd)` and `answer(ticket)` (the same in two steps:
  the hard stop's, whose player is held between them), `hard_stop(by)` (the Keeper's: a player stopped by a lab/STOP
  the agent didn't write; posted, not waited for), `snapshot()`, `notice(event)` and `foreground(front)` (the
  desktop's: the game now the foreground window, another, or not known),
  `perception_heard_at()` (when its perception client last heard from perceive: the Keeper kills a perceive silent too
  long), `map_id()` (perceive's --map at each start), `page(title, text, critical)`, `flush(timeout)` (its pages so
  far handed to their channels: the shutdown's last wait, agent.main.Agent._pages_out) and `shutdown(why)`.
- `AgentPort`: what the controller may ask of the process: `restart(child, why)` (none asked yet: [AGT] 5.3's restart
  of a player whose plans keep timing out isn't wired), `quit(why)`, `children()` and `pid(name)` (its perceive's,
  which its clients' pipe must be: ServiceClient's server_pid).
- `SupervisorController` and `build_controller`: the live one, a Supervisor (agent.supervisor) on LivePorts for the game
  window's title, agent=True, with her idle hunter's `build` (agent.build.hunter_for, sending keys but not hunting, a
  minimized game neither brought back nor waited for: `unminimized` and its eyes' own look, the parts' `waits` False, a
  wait on the game, Supervisor.GameAway), its sessions' (agent.session.HuntSession on agent.build.hunt_stack, its start
  asking the session's stop as it goes: agent.session.Stop.stopping, a held or a hard stop sending nothing more; at a
  resume after a Lie Detector its stack built afresh on the hunter before's client and eyes, nothing sent: hunt_stack's
  `on`, the session's `again`, without which a resume fails closed; its policy's [checks] each built in, agent.build),
  every hunter's pages (her key check's, her stat window's, her backpack's) through its notifier by [alerts] (the
  builds' `page`: LivePorts' Notifier, on a thread of its own), each activity's own telemetry file, the crash
  marker as the process read it before writing its own (`previous`), and the care features (agent.care.install: one
  Vitals, the guard, her pet, and the window fix while her idle hunter can't be built at the client's size, whose
  `viewer` is a perception client of its own, FIT_NAME, that doesn't act: it sends no keys and never brings the game
  forward), and the Lie Detector's pass dialog read off one more such client, DIALOG_NAME (LivePorts' `dialog`, made
  at its first look, the loop's first tick, and let go of at its end: the dialog known whatever hunter the agent
  holds). Every hunter it builds, and those clients, reaches the agent's perceive alone: its client starts no perceive
  (`ensure` None: one started by WMI would be outside the agent's Jobs) and checks the pipe's server is the Keeper's
  perceive before it unpickles a thing (`server_pid`). The parts are gamelab.__main__'s (_MainParts, handed in from the
  top: this layer never imports gamelab.__main__), their window fixer the agent's (control.window_size.FIXER: the hour's
  Alt+Enter tries counted in memory).
- `NullController` (`run --no-controller`, and tests): nothing sends a plan; every command but a status is refused.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from .. import settings as settings_file
from .desktop import SessionEvent

NO_CONTROLLER = "no controller (run --no-controller): nothing sends a plan"
IDLE_NAME = "agent"  # her idle hunter's command name (its perception client's)
FIT_NAME = "agent-fit"  # the window fix's perception client's name, before her idle hunter is built (agent.care)
# ... and the client the Lie Detector's pass dialog is read off (agent.ports' `dialog`: the perception service's look at
# it on every state), the agent's from its loop's start to its end whatever hunter it holds, sending no keys
DIALOG_NAME = "agent-dialog"
PAGE_KIND = "guard"  # the process's pages' kind of alert ([alerts] guard: the phone): perception failing blinds it


class Controller(Protocol):
    def run(self, stop: threading.Event) -> None: ...

    def post(self, cmd): ...

    def submit(self, cmd): ...

    def answer(self, ticket): ...

    def hard_stop(self, by: str) -> None: ...

    def snapshot(self) -> dict: ...

    def notice(self, event: SessionEvent) -> None: ...

    def perception_heard_at(self) -> float | None: ...

    def map_id(self) -> int | None: ...

    def page(self, title: str, text: str, critical: bool) -> None: ...

    def flush(self, timeout: float) -> bool: ...

    def shutdown(self, why: str) -> None: ...

    def foreground(self, front: bool | None) -> None: ...


class AgentPort(Protocol):
    def restart(self, child: str, why: str) -> None: ...

    def quit(self, why: str) -> None: ...

    def children(self) -> dict: ...

    def pid(self, name: str) -> int | None: ...


def policy_of(features, map_id: int | None, minutes: float | None):
    """A hunt session's policy (agent.session.HuntPolicy) by lab/settings.toml's [hunt] (`features`): its resume after a
    Lie Detector, the wait for its answer, the shortest segment, the attack mix, the safety stop's low HP (0: her
    reserve) and how often the game may be sent behind before it's taken over (focus_losses within
    focus_loss_window_s), on `map_id` (None or 0: the agent's) for `minutes` (None or 0: until stopped); and its
    [checks] (its loot, her stat window's read, her chat box's collapse, the key check, the out-of-darts and out-of-MP
    stops: each off for the hunt, agent.build), read as the hunt is asked for, as [hunt] is."""
    from .session import HuntPolicy
    hunt = features.hunt
    return HuntPolicy(map_id or 0, minutes or None, resume=hunt.resume_after_lie_detector,
                      shortest_segment_s=hunt.min_segment_s, alarm_wait_s=hunt.lie_detector_wait_s, attack=hunt.attack,
                      low_hp=hunt.low_hp or None, focus_losses=hunt.focus_losses,
                      focus_loss_window_s=hunt.focus_loss_window_s, checks=features.checks)


def map_of(supervisor) -> int | None:
    """The map the agent watches now: its session's while one runs, else its own between hunts (None: not resolved
    yet, or none)."""
    session = supervisor.session
    return session.policy.map_id if session is not None else supervisor.map_id


class SupervisorController:
    """A Controller over a Supervisor (see the top): its `ports` the Supervisor's, `settings` lab/settings.toml's as
    the agent reads them (a callable), `log` its lines."""

    def __init__(self, supervisor, settings: Callable | None = None, log: Callable[[str], None] = print):
        self.supervisor, self.settings, self.log = supervisor, settings or settings_file.current, log

    def run(self, stop: threading.Event) -> None:
        self.supervisor.loop()

    def post(self, cmd):
        """`cmd`'s reply (Supervisor.post; `ctl hunt`'s flags made a Hunt first: `_command`); a mode `ctl guard` set
        ends `run --guard`'s over lab/settings.toml (GuardOver), so the mode its reply says is the one in effect."""
        from .supervisor import Guard, Reply
        try:
            cmd = self._command(cmd)
        except Exception as e:  # (lab/settings.toml unreadable as the hunt's policy is made: refused, said)
            return Reply(False, f"the hunt's policy not made ({type(e).__name__}: {e})")
        reply = self.supervisor.post(cmd)
        if isinstance(cmd, Guard) and cmd.mode is not None and reply.ok and isinstance(self.settings, GuardOver):
            self.settings.drop()
        return reply

    def submit(self, cmd):
        """`cmd` posted (Supervisor.submit: what can't wait for the loop done at once, a hard stop's cut among them),
        its ticket for `answer`."""
        return self.supervisor.submit(self._command(cmd))

    def answer(self, ticket):
        """A ticket's reply (Supervisor.answer: waited for as `post` waits)."""
        return self.supervisor.answer(ticket)

    def _command(self, cmd):
        """`cmd` as the Supervisor takes it: agent.control's HuntAsk (`ctl hunt`'s flags) a Hunt by lab/settings.toml's
        [hunt] as the agent reads it now (`settings`, `run --guard` aside), named as its command held it (`held`:
        `tour --loop`'s); any other as it is."""
        from .control import HuntAsk
        from .supervisor import Hunt
        return Hunt(cmd.policy(self.settings()), held=cmd.held) if isinstance(cmd, HuntAsk) else cmd

    def hard_stop(self, by: str) -> None:
        from .supervisor import HardStop
        self.supervisor.submit(HardStop(by))

    def snapshot(self) -> dict:
        return self.supervisor.snapshot().as_dict()

    def notice(self, event: SessionEvent) -> None:
        self.log(f"agent: the desktop: {event.kind}")

    def perception_heard_at(self) -> float | None:
        """When the newest of its hunters' perception clients last heard from perceive (ServiceClient.heard): her idle
        hunter's, and a session's while one runs; None while none has."""
        sup = self.supervisor
        session = sup.session
        heard = [getattr(getattr(getattr(h, "senses", None), "feed", None), "heard", None)
                 for h in (sup.hunter, None if session is None else session.hunter)]
        heard = [t for t in heard if t is not None]
        return max(heard) if heard else None

    def map_id(self) -> int | None:
        """perceive's map: the agent's now, else lab/settings.toml's (gamelab.settings.resolve_map) before its loop has
        resolved one."""
        map_id = map_of(self.supervisor)
        if map_id:
            return map_id
        try:
            return settings_file.resolve_map(self.settings())
        except Exception as e:
            self.log(f"agent: no map for perceive ({type(e).__name__}: {e})")
            return None

    def page(self, title: str, text: str, critical: bool) -> None:
        self.supervisor.ports.notifier.page(title, text, critical, PAGE_KIND)

    def flush(self, timeout: float) -> bool:
        """Its notifier's pages so far handed to their channels, `timeout` s at most (Notifier.flush: the agent's
        shutdown waits for them, agent.main.Agent._pages_out): whether each was, with none failing."""
        return self.supervisor.ports.notifier.flush(timeout)

    def shutdown(self, why: str) -> None:
        self.supervisor.shutdown(why)

    def foreground(self, front: bool | None) -> None:
        """(the agent's desktop thread) The foreground changed: the game's now, another window's, or not known (None)
        (Supervisor.foreground)."""
        self.supervisor.foreground(front)


def build_controller(port: AgentPort, settings: Callable, args, parts, *, previous=None,
                     log: Callable[[str], None] = print) -> SupervisorController:
    """The live controller (see the top) for `run`'s `args` (its --map, the map between hunts; --hunt MINUTES, a hunt
    session asked at once, as `ctl hunt` would: it starts once the agent is IDLE) with `parts` (gamelab.__main__'s
    _MainParts) and `settings` (a callable: lab/settings.toml as the agent reads it, `run --guard`'s mode over it until
    `ctl guard` sets one: GuardOver).
    `previous`: the crash marker of the agent before, as the process read it before it wrote its own (None: none)."""
    from ..control import window_size
    from . import care
    from .build import BuildArgs, hunt_stack, hunter_for
    from .ports import LivePorts
    from .session import HuntSession
    from .supervisor import Hunt, Supervisor, telemetry_activity
    title = parts.setup()[0].game_window_title
    parts.fixer = window_size.FIXER
    parts.waits = False  # (her eyes never wait for a minimized game on the loop's thread: GameAway, as `unminimized`)
    perception_kw = {"ensure": None, "server_pid": lambda: port.pid("perceive")}
    fit = unminimized(title)  # (her idle build's: a minimized game fails it, never waited for on the loop's thread)

    def dialog():  # (the pass dialog's looks, the perception service's: a client of their own that sends no keys)
        from ..localization import service
        return service.ServiceClient(DIALOG_NAME, title=title, log=log, **perception_kw)
    ports = LivePorts(title, log=log, dialog=dialog)

    def record(name: str, map_id: int | None):
        return telemetry_activity(name, map_id, log)

    page = ports.notifier.page  # (every hunter's pages through the agent's notifier, by [alerts]: agent.build's `page`)

    def idle(map_id: int):
        return hunter_for(BuildArgs(map_id, IDLE_NAME), parts, throws=False, restore=False, fit=fit,
                          perception_kw=perception_kw, page=page)

    def session_for(policy) -> HuntSession:
        def stack(p):  # (its start sends nothing once its stop has nothing more sent: a held or a hard stop; nor with
            # the pass dialog seen up at a look of its start's steps: the session's `checks`, the Supervisor's)
            return hunt_stack(p, parts, log, perception_kw=perception_kw, stopped=session.stop.stopping, page=page,
                              checks=session.checks)
        # (at a resume after an answered Lie Detector: built afresh on the hunter before's client and eyes, nothing
        # sent: agent.build.hunter_again)
        session = HuntSession(policy, stack, log=log, telemetry=record,
                              again=lambda p, before: hunt_stack(p, parts, log, on=before, page=page))
        return session

    supervisor = Supervisor(ports, settings, agent=True, log=log, build=idle, session_for=session_for,
                            map_id=getattr(args, "map", None) or None, telemetry=record,
                            previous=previous)

    def viewer():  # (the window fix's looks before her idle hunter is built: no keys sent, the agent's perceive alone)
        from ..localization import service
        return service.ServiceClient(FIT_NAME, title=title, log=log, **perception_kw)
    care.install(supervisor, title, calibrated=getattr(parts, "calibrated", None), log=log, viewer=viewer)
    if getattr(args, "hunt", None) is not None:
        supervisor.submit(Hunt(policy_of(settings(), getattr(args, "map", None), args.hunt)))
    return SupervisorController(supervisor, settings, log)


def unminimized(title: str) -> Callable:
    """Her idle hunter's `fit` (agent.build.hunter_for's, right before her eyes are made, its perception client made):
    the game minimized fails the build (Supervisor.GameAway), a wait on the game, not a failure: it's tried again at
    the next tick that finds the game there, with no back-off (Supervisor._idle_hunter). Its eyes (`restore` False:
    never brought back) waited for the person to restore it on the controller's thread: a game minimized after the
    loop's look at it (Supervisor._why_waiting) and before them held the loop until then: no tick, no alarm read, none
    of the commands the loop answers answered (a hard stop still shut the gate and cut every plan, from the pipe's
    thread). The review of C28. An early exit: the eyes' own look raises the same for a game minimized after this one
    (the parts' `waits` False, as build_controller sets them: gamelab.__main__._game_geometry), never waiting."""
    from .. import window
    from .supervisor import GameAway

    def fit(perception) -> None:
        if window.minimized(window.find_game(title)):
            raise GameAway("the game is minimized")
    return fit


class GuardOver:
    """lab/settings.toml as `settings()` reads it, with [guard] mode `mode` over it (`run --guard`, this run only)
    until `ctl guard` sets a mode (`drop`: SupervisorController.post): the file's then, which the Supervisor wrote
    and says."""

    def __init__(self, settings: Callable, mode: str):
        self.settings, self.mode = settings, mode

    def __call__(self):
        features, mode = self.settings(), self.mode
        return features if mode is None else replace(features, guard=replace(features.guard, mode=mode))

    def file(self):
        """lab/settings.toml as `settings()` reads it, no mode over it: what the agent's next start reads (a `ctl stop
        --quit`'s reply says whose park that start wants by it: Supervisor._next_guard_mode)."""
        return self.settings()

    def drop(self) -> None:
        self.mode = None


def guard_over(settings: Callable, mode: str | None) -> Callable:
    """lab/settings.toml as `settings()` reads it, with [guard] mode `mode` over it until `ctl guard` sets one
    (GuardOver: `run --guard`, this run only); None: as it is."""
    return settings if mode is None else GuardOver(settings, mode)


class NullController:
    """No controller (`run --no-controller`; tests): the children and the process alone. Nothing sends a plan: every
    command but a status is refused; pages go to the phone (control.notify.phone); perceive's map is `map_id` or
    lab/settings.toml's."""

    def __init__(self, log: Callable[[str], None] = print, map_id: int | None = None, settings: Callable | None = None):
        self.log, self._map_id, self.settings = log, map_id, settings or settings_file.current
        self._stop = threading.Event()

    def run(self, stop: threading.Event) -> None:
        while not (self._stop.is_set() or stop.is_set()):
            self._stop.wait(1.0)

    def post(self, cmd):
        from .supervisor import Reply, Status
        if isinstance(cmd, Status):
            return Reply(True, NO_CONTROLLER, self.snapshot())
        return Reply(False, NO_CONTROLLER)

    def submit(self, cmd):
        """`cmd`'s ticket, answered at once (`post`'s reply)."""
        from .supervisor import Ticket
        ticket = Ticket(cmd)
        ticket.answer(self.post(cmd))
        return ticket

    def answer(self, ticket):
        return ticket.reply

    def hard_stop(self, by: str) -> None:
        self.log(f"agent: a hard stop ({by}): no controller, nothing to stop")

    def snapshot(self) -> dict:
        return {"state": "no controller", "why": NO_CONTROLLER, "map": self.map_id(), "t": time.time()}

    def notice(self, event: SessionEvent) -> None:
        self.log(f"agent: the desktop: {event.kind}")

    def perception_heard_at(self) -> float | None:
        return None

    def map_id(self) -> int | None:
        if self._map_id:
            return self._map_id
        try:
            return settings_file.resolve_map(self.settings())
        except Exception:
            return None

    def page(self, title: str, text: str, critical: bool) -> None:
        from ..control import notify
        notify.phone(title, text, critical, log=self.log)

    def flush(self, timeout: float) -> bool:
        """No notifier of its own to wait for: its pages are handed to the phone's threads at once (`page`), which the
        agent's shutdown waits for (control.notify.wait_sent)."""
        return True

    def shutdown(self, why: str) -> None:
        self._stop.set()

    def foreground(self, front: bool | None) -> None:
        pass  # (nothing hunts)
