"""The stack before the agent, refused rather than mixed with it (the plan's S1, [AGT] 6.1, 7.4): looked for once at
the agent's start, before any child of its own exists, so anything found isn't the agent's: a key player started by
hand, a perception service, and by their command lines a dev command that drives the game (`driving`: one hunting, or
one that sends keys or brings the game forward) and the babysitter, a grind loop or a pet feeder (`OLD`). The agent
then says each and how to stop it, pages, and doesn't start (`foreign_stack`). This is the one place a pattern still
sees processes, and only to refuse. (The rolling recorder's mutex went with the old recorder in S0: `gamelab recorder`
is matched by its command line instead; so is a dev command hunting since lab/hunt.json, which it claimed, went in S1.)

An agent that died leaves its player running (its leash failed: the Task Scheduler's end, say): that one isn't
refused but adopted (`adopt_orphan_player`): stopped as the agent stops its own (lab/STOP, its plans cut unless the Lie
Detector's alarm is up, a wait), killed as a last resort, and its keys let go of after an unclean end alone (killed,
or no "player stopped" in its log after its last "player started": children.stopped_cleanly), as the Keeper lets go of
its own player's (owner question 75).
"""

import ctypes
import json
import re
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

from .. import paths
from ..control import client
from . import marker

OLD = re.compile(r"babysit\d*\.ps1|idle_sims\d*\.ps1|grind_loop\w*\.py|chain_loop\.sh|"
                 r"-m gamelab (?:--character \S+ )?(?:pet|recorder)\b")
IMAGES = ("powershell.exe", "python.exe", "pythonw.exe")  # whose command lines are matched against OLD and `driving`
# A gamelab command's words follow `-m gamelab` on its command line (`driving`), each word as Python is given it
# (`argv`: the C runtime's rules, so `-m "gamelab"` and `"-m" "gamelab" "tour"`, as a launcher or a script that quotes
# each argument writes them, are `-m gamelab tour`): the m word with the interpreter's own flags before it as Python
# takes them (`-um`, `-Im`: `-u -m`), the module after it in the next word or in the same (`-mgamelab`), and the
# package's __main__ by name (`gamelab.__main__`: the same command). Those of a command that drives the game, as
# gamelab.__main__._drives_game has them (the commands `_agent_refusal` refuses while the agent runs; this layer doesn't
# import gamelab.__main__, and a test holds the two the same, the spellings argparse takes among them: `--` before the
# command's name, `--rea` for --read, `--loo` for --loop): a name of DRIVING, but `hunt look` and `hunt shots` (a
# viewer, and offline) and `tour --loop` (the agent's hunt, asked of it), and one of READ with --read. Not `player`:
# the key player is `foreign_stack`'s own check (its mutex), and an orphan's is adopted.
M_WORD = re.compile(r"-[A-Za-z]*?m(.*)")  # (the module in the same word, if it's there: `-mgamelab`)
PACKAGE = re.compile(r"gamelab(?:\.__main__)?")
DRIVING = frozenset({"calibrate", "window", "snap", "act", "do", "lock", "combo", "hunt", "nav", "tour"})
READ = frozenset({"keys", "stats"})
# The shortest abbreviations of --read (`keys`, `stats`: --re is --record's too) and --loop (`tour`: --lo is
# --low-hp's too) argparse takes for them
READ_FROM, LOOP_FROM = "--rea", "--loo"
PLAYER_STOP_S = 35.0  # s an orphan player is given to stop (its watchdog's join, 30 s, after a Lie Detector's recording)
POLL_S = 0.2
TH32CS_SNAPPROCESS = 0x2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_TERMINATE = 0x0001
PROCESS_COMMAND_LINE = 60  # NtQueryInformationProcess's ProcessCommandLineInformation
STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
INVALID_HANDLE = ctypes.c_void_p(-1).value


@dataclass(frozen=True)
class Found:
    """Something of the old stack running: its pid (None: not known), what it is, and how to stop it."""
    pid: int | None
    what: str
    how: str


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


class UNICODE_STRING(ctypes.Structure):
    _fields_ = [("Length", wintypes.USHORT), ("MaximumLength", wintypes.USHORT), ("Buffer", ctypes.c_void_p)]


def _k32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, res, args in (
            ("CreateToolhelp32Snapshot", wintypes.HANDLE, (wintypes.DWORD, wintypes.DWORD)),
            ("Process32FirstW", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))),
            ("Process32NextW", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))),
            ("OpenProcess", wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)),
            ("TerminateProcess", wintypes.BOOL, (wintypes.HANDLE, wintypes.UINT)),
            ("CloseHandle", wintypes.BOOL, (wintypes.HANDLE,))):
        fn = getattr(k32, name)
        fn.restype, fn.argtypes = res, args
    return k32


def _command_line(nt, k32, pid: int) -> str | None:
    """Process `pid`'s command line (NtQueryInformationProcess, ProcessCommandLineInformation: no WMI); None if
    Windows won't say."""
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        size = wintypes.ULONG(0)
        nt.NtQueryInformationProcess(handle, PROCESS_COMMAND_LINE, None, 0, ctypes.byref(size))
        if not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if nt.NtQueryInformationProcess(handle, PROCESS_COMMAND_LINE, buf, size, ctypes.byref(size)) != 0:
            return None
        text = UNICODE_STRING.from_buffer(buf)
        return ctypes.wstring_at(text.Buffer, text.Length // 2) if text.Buffer else ""
    finally:
        k32.CloseHandle(handle)


def command_lines(images=IMAGES) -> list[tuple[int, str]]:
    """(pid, command line) of each running process whose image is one of `images` (CreateToolhelp32Snapshot, then
    each one's command line: `_command_line`); one whose command line Windows won't give is left out."""
    k32 = _k32()
    nt = ctypes.WinDLL("ntdll")
    nt.NtQueryInformationProcess.restype = ctypes.c_long
    nt.NtQueryInformationProcess.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                             ctypes.POINTER(wintypes.ULONG))
    wanted = {image.lower() for image in images}
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    found = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() in wanted:
                line = _command_line(nt, k32, entry.th32ProcessID)
                if line is not None:
                    found.append((int(entry.th32ProcessID), line))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return found


def argv(line: str) -> list[str]:
    """A command line's words as the Microsoft C runtime hands them to a program's main (python.exe's: what it runs
    by): words between whitespace outside quotes, the quotes not kept (a quoted stretch may be a word's part), 2n
    backslashes before a quote n backslashes and the quote a quote's, 2n+1 of them n and a quote kept, `""` inside
    quotes a quote kept, any other backslash as it is; the first word, the program's name, up to the first whitespace
    outside quotes, its quotes not kept and its backslashes as they are."""
    i, n, name, quoted = 0, len(line), [], False
    while i < n and (quoted or line[i] not in " \t"):
        if line[i] == '"':
            quoted = not quoted
        else:
            name.append(line[i])
        i += 1
    words = ["".join(name)]
    while True:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n:
            return words
        word, quoted = [], False
        while i < n:
            slashes = 0
            while i < n and line[i] == "\\":
                slashes, i = slashes + 1, i + 1
            if i < n and line[i] == '"':
                word.append("\\" * (slashes // 2))
                if slashes % 2:  # (an escaped quote: kept)
                    word.append('"')
                elif quoted and i + 1 < n and line[i + 1] == '"':  # ("" inside quotes: one kept, still quoted)
                    word.append('"')
                    i += 1
                else:
                    quoted = not quoted
                i += 1
                continue
            word.append("\\" * slashes)
            if i >= n or (not quoted and line[i] in " \t"):
                break
            word.append(line[i])
            i += 1
        words.append("".join(word))


def _after_gamelab(words: list[str]) -> list[str] | None:
    """The words after `-m gamelab` among a command line's (`argv`'s: M_WORD and PACKAGE, each a whole word), None if
    there's none; a word with a space or a tab in it (a command line given whole to a shell: `powershell -Command
    "python -m gamelab tour"`) looked into as a command line of its own, as `argv` splits it: one with neither isn't,
    as `argv` gives it back whole, and each word it gives of one that has them is shorter, so the looking ends. Any
    other whitespace splits no word (a newline in a `python -c` script, a PowerShell script's lines, a no-break space):
    the review of S1T-agent found such a word looked into, given back whole and looked into again for ever
    (RecursionError), which failed the agent's start (`foreign_stack`) for as long as any such process ran."""
    for i, word in enumerate(words):
        if (m := M_WORD.fullmatch(word)) is not None:
            if m.group(1):  # (`-mgamelab`)
                if PACKAGE.fullmatch(m.group(1)):
                    return words[i + 1:]
            elif i + 1 < len(words) and PACKAGE.fullmatch(words[i + 1]):
                return words[i + 2:]
        elif (" " in word or "\t" in word) and (inner := _after_gamelab(argv(word))) is not None:
            return inner
    return None


def driving(line: str) -> str | None:
    """The gamelab command a process's command line runs, by its words (`argv`: as Python is given them, quoted or not)
    after `-m gamelab` (or `-um gamelab`, `-mgamelab`, `-m gamelab.__main__`: `_after_gamelab`; an option before the
    command's name, --character and its id, passed over, and a bare `--`, after which the command's name comes), if it
    drives the game (see M_WORD): its name, with `hunt`'s mode (`hunt kill`) or READ's --read (`keys --read`, `keys
    --rea`); None for any other (the agent, `run`; `ctl`; `tour --loop`, `tour --loo`; the key player, perceive and
    the viewers, the agent's children; the offline tools), and for a line that runs none. The review of C31 found `-um
    gamelab tour`, `-m gamelab.__main__ tour`, `-- tour` and `keys --rea` unseen: commands argparse runs as ones that
    drive the game; the review of S1T-agent, `-m "gamelab" tour` and `"-m" "gamelab" "tour"`, which Python runs as
    `-m gamelab tour`."""
    words = _after_gamelab(argv(line))
    if words is None:
        return None
    words = [word.strip("\"'") for word in words]  # (what a shell's quoting left of a command given whole)
    while words and words[0].startswith("-"):  # (--character ID, or --character=ID: the command's name after it)
        if words[0] == "--":  # (the options' end: the command's name next)
            del words[0]
            break
        del words[:1 if "=" in words[0] else 2]
    if not words:
        return None
    name, rest = words[0], words[1:]
    if name == "hunt":
        mode = next((word for word in rest if word in ("look", "kill", "clear", "shots")), None)
        return None if mode in ("look", "shots") else f"hunt {mode}" if mode else name
    if name in READ:
        return f"{name} --read" if _given(rest, "--read", READ_FROM) else None
    return name if name in DRIVING and not (name == "tour" and _given(rest, "--loop", LOOP_FROM)) else None


def _given(words: list[str], option: str, shortest: str) -> bool:
    """Whether `option` is among `words`, itself or as argparse takes an abbreviation of it (`shortest` or longer)."""
    return any(len(word) >= len(shortest) and option.startswith(word) for word in words)


def orphan_player(previous: dict | None) -> dict | None:
    """The key player the agent before started, still running after that agent died: the crash marker before
    (`previous`) not clean, its agent gone, and its `children.player` (pid and when Windows says it started) the same
    process now, which lab/player.json names too where it's there. Its entry ({pid, created}); None otherwise."""
    if not marker.died(previous):
        return None
    entry = (previous.get("children") or {}).get("player")
    if not isinstance(entry, dict):
        return None
    pid, created = entry.get("pid"), entry.get("created")
    if not isinstance(pid, int) or not client._alive(pid) or (created is not None and client.started(pid) != created):
        return None
    try:
        info = json.loads(paths.PLAYER_INFO.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = None
    if isinstance(info, dict) and isinstance(info.get("pid"), int) and info["pid"] != pid:
        return None  # (lab/player.json names another: not the agent's)
    return {"pid": pid, "created": created}


def foreign_stack(previous: dict | None, *, player_running: Callable[[], bool] | None = None,
                  service_running: Callable[[], bool] | None = None,
                  lines: Callable[[], list[tuple[int, str]]] | None = None,
                  log: Callable[[str], None] = print) -> list[Found]:
    """What of the stack before the agent runs now (see the top), each with how to stop it: a key player started by
    hand (control.player.running; not the orphan of an agent that died, `orphan_player`, which is adopted), a perception
    service (localization.service.running), and by their command lines (`command_lines`) a dev command that drives the
    game (`driving`), the babysitter, a grind loop, a pet feeder or an old recorder (OLD). A dev command is seen by its
    process for as long as it runs: one hunting on the orphan player, its own perception service not up (not started
    yet, or between two of its starts: localization.service.ensure), shows in neither check before it, and an agent
    started beside it would have its own player play that command's plans beside the agent's. (No lab file says one
    runs since S1: lab/hunt.json, its claim, went, and behavior.guard.running_hunt answers a Pass's HUNTING hook alone,
    which nothing sets.) A command line `driving` fails on is said (`log`: the agent's, with its pid) and passed over:
    one process's line never fails the whole check, nor the agent's start with it, which lets go of the keys a dead
    agent's player left down after it (the review of S1T-agent: a line `driving` recursed on for ever did). The
    callables stand in for those (tests)."""
    from ..control import player
    from ..localization import service
    found = []
    if (player_running or player.running)() and orphan_player(previous) is None:
        found.append(Found(_pid_of(paths.PLAYER_INFO), "a key player started by hand",
                           "`python -m gamelab stop-player`"))
    if (service_running or service.running)():
        found.append(Found(_pid_of(service.info_path(False)), "a perception service (lab/perceive.json)",
                           "end it (Ctrl+C in its console, or end its python in Task Manager)"))
    for pid, line in (lines or command_lines)():
        if (m := OLD.search(line)) is not None:
            what = m.group(0)
            kind = ("the babysitter" if "babysit" in what or "idle_sims" in what else
                    "a grind loop" if "loop" in what else "a pet feeder" if "pet" in what else "an old recorder")
            found.append(Found(pid, f"{kind} ({what})", "stop it first"))
            continue
        try:
            command = driving(line)
        except Exception as e:  # (said, and passed over: one line read wrong stops nothing of the check's)
            log(f"agent: the command line of pid {pid} not read ({type(e).__name__}: {e}): passed over")
            continue
        if command is not None:
            found.append(Found(pid, f"a command that drives the game (-m gamelab {command})",
                               "end it (Ctrl+C in its console, or end its python in Task Manager)"))
    return found


def _pid_of(info) -> int | None:
    """The pid a running process's file says (lab/player.json, lab/perceive.json), or None."""
    try:
        pid = json.loads(info.read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError, AttributeError):
        return None
    return pid if isinstance(pid, int) else None


def terminate(pid: int, created: int | None) -> bool:
    """Process `pid` killed (TerminateProcess), if it's still the process that started at `created` (Windows' creation
    time: never one given its pid since): whether it was. The elevated agent may kill its own orphan player."""
    k32 = _k32()
    handle = k32.OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        if created is not None and client.started(pid) != created:
            return False
        return bool(k32.TerminateProcess(handle, 1))
    finally:
        k32.CloseHandle(handle)


@dataclass(frozen=True)
class Adopted:
    """An orphan player adopted (`adopt_orphan_player`) and how its keys' release came out: `due`, whether one was (not
    after a clean stop: what's down is the person's), and `released`, what agent.keys.release_held let go of then (its
    Released: `whole`, every key Windows said was down let go of, read on the user's desktop). `handled`: none due, or
    all let go of, so that death's keys are done with (agent.main marks them so: `keys_let_go`); else the next start
    lets go of them again (the review of S1X-quit found a release off the input desktop marked handled all the same,
    and the key left down once that start refused)."""
    released: object = None
    due: bool = False

    @property
    def handled(self) -> bool:
        return not self.due or getattr(self.released, "whole", False) is True


def adopt_orphan_player(previous: dict | None, *, log: Callable[[str], None] = print, wait_s: float = PLAYER_STOP_S,
                        clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                        kill: Callable[[int, int | None], bool] | None = None, release=None,
                        touch: Callable[[], None] | None = None) -> Adopted | None:
    """The orphan player of an agent that died (`orphan_player`) stopped as the agent stops its own ([AGT] 7.1):
    lab/STOP touched (`touch`: the agent's, Agent._touch_stop, which knows the time its touch gave it, so its Keeper
    doesn't take that STOP for one by hand, and leaves one by hand there as it is; None: touched here), which the
    player reads inside a plan too, then its plans cut unless the Lie Detector's alarm is up (they're her retreat's or
    the test's then; a cut that fails is said), and `wait_s` for it to end; still running, killed (`kill`:
    `terminate`). Its keys let go of (`release`: agent.keys.release_held) after an unclean end alone, the alarm up or
    not (owner question 75): killed, or no "player stopped" in its log after its last "player started" (lab/player.log,
    children.stopped_cleanly: a crash, a kill of someone else's, one that couldn't be killed; lines after that one, its
    `finally`'s, are no matter); after a clean stop its own `finally` let go of what it held, and what's down is the
    person's (the mouse button on a Lie Detector's answer, say). Adopted (how its keys' release came out: none due after
    a clean stop), or None with no orphan player."""
    orphan = orphan_player(previous)
    if orphan is None:
        return None
    pid, created = orphan["pid"], orphan["created"]
    log(f"agent: the key player the agent before left (pid {pid}) is stopped")
    if touch is None:
        paths.STOP.parent.mkdir(parents=True, exist_ok=True)
        paths.STOP.touch()
    else:
        touch()
    try:
        if not client.alarm_up():
            client.cut_running()
    except Exception as e:
        log(f"agent: its plans not cut ({type(e).__name__}: {e}): lab/STOP stops it all the same")
    deadline = clock() + wait_s
    while client._alive(pid) and clock() < deadline:
        sleep(POLL_S)
    killed = False
    if client._alive(pid):
        killed = (kill or terminate)(pid, created)
        log(f"agent: it didn't stop in {wait_s:g} s: " + ("killed" if killed else "it couldn't be killed"))
    from .children import stopped_cleanly, tail
    if not killed and stopped_cleanly(tail(paths.PLAYER_LOG)):
        log("agent: its keys not let go of: it stopped cleanly (what's down is the person's)")
        return Adopted()
    if release is None:
        from .keys import release_held as release
    return Adopted(release(log), due=True)
