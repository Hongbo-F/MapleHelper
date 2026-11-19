"""How the agent makes its children (the plan's S1, [AGT] 5.2): each in a Job object of its own, so the child and
everything it starts in turn (perceive's lie tracker and part writer, cl.exe, the player's toast powershell) go
together. `spawn` is the only function that creates one: the Job made unnamed (no other process can open it), the
child created suspended with no window at normal priority, its stdout and stderr appended to its log, the handles it's
to inherit listed alone (a handle list: nothing else of the agent's goes along) and named in its environment, put in
the Job, then let run (NtResumeProcess: Popen keeps no thread handle). Created suspended, it and every descendant are
in the Job from their first instruction; no process of gamelab breaks away from a Job (none uses
CREATE_BREAKAWAY_FROM_JOB).

A Job dies on an unhandled exception (a native crash ends at once, not on a WER dialog the agent can't see past), and
is killed when its last handle closes only if asked (`kill_on_close`: perceive's and the viewer's; never the player's,
whose leash stops it cleanly when the agent goes: control.player._leash). `terminate` kills the child and its
descendants. The helpers make what children inherit: an event the agent sets to stop one (`inheritable_event`:
perceive's, localization.service.STOP_EVENT_ENV), and the agent's own process handle for SYNCHRONIZE alone
(`inheritable_self`: the player's leash, control.player.AGENT_ENV).

NtResumeProcess and Popen's `_handle` are private to Windows and to Python 3.14.9 here: tests/test_agent_jobs.py checks
offline that both still hold (NtResumeProcess looked up in ntdll with its prototype, never called; Popen's Windows
`_execute_child` still keeping the child's process handle as `_handle` and closing its thread's), so an upgrade that
drops either fails there, before an agent's start would.
"""

import ctypes
import os
import subprocess
from collections.abc import Mapping
from ctypes import wintypes
from pathlib import Path

from .. import paths

JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x400
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_BASIC_ACCOUNTING = 1   # JobObjectBasicAccountingInformation (its active processes)
JOB_BASIC_PIDS = 3         # JobObjectBasicProcessIdList
JOB_EXTENDED_LIMITS = 9    # JobObjectExtendedLimitInformation
CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
NORMAL_PRIORITY_CLASS = 0x00000020
SYNCHRONIZE = 0x00100000
MOST_PIDS = 256            # pids a Job is asked for at most


class BASIC_LIMITS(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount",
                                                      "OtherOperationCount", "ReadTransferCount",
                                                      "WriteTransferCount", "OtherTransferCount")]


class EXTENDED_LIMITS(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION: 144 bytes on 64-bit Windows (measured offline, [AGT] 5.2)."""
    _fields_ = [("BasicLimitInformation", BASIC_LIMITS), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class BASIC_ACCOUNTING(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


class PID_LIST(ctypes.Structure):
    _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD), ("NumberOfProcessIdsInList", wintypes.DWORD),
                ("ProcessIdList", ctypes.c_size_t * MOST_PIDS)]


_DLLS: dict[str, object] = {}


def _k32():
    """kernel32, a WinDLL of this module's own with its prototypes (they touch no other module's)."""
    k32 = _DLLS.get("kernel32")
    if k32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, res, args in (
                ("CreateJobObjectW", wintypes.HANDLE, (ctypes.c_void_p, wintypes.LPCWSTR)),
                ("SetInformationJobObject", wintypes.BOOL, (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                            wintypes.DWORD)),
                ("QueryInformationJobObject", wintypes.BOOL, (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                              wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))),
                ("AssignProcessToJobObject", wintypes.BOOL, (wintypes.HANDLE, wintypes.HANDLE)),
                ("TerminateJobObject", wintypes.BOOL, (wintypes.HANDLE, wintypes.UINT)),
                ("CloseHandle", wintypes.BOOL, (wintypes.HANDLE,)),
                ("CreateEventW", wintypes.HANDLE, (ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)),
                ("SetEvent", wintypes.BOOL, (wintypes.HANDLE,)),
                ("GetCurrentProcess", wintypes.HANDLE, ()),
                ("DuplicateHandle", wintypes.BOOL, (wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                                                    ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD, wintypes.BOOL,
                                                    wintypes.DWORD))):
            fn = getattr(k32, name)
            fn.restype, fn.argtypes = res, args
        _DLLS["kernel32"] = k32
    return k32


def _ntdll():
    """ntdll, for NtResumeProcess (its NTSTATUS: 0 is success)."""
    nt = _DLLS.get("ntdll")
    if nt is None:
        nt = ctypes.WinDLL("ntdll")
        nt.NtResumeProcess.restype, nt.NtResumeProcess.argtypes = ctypes.c_long, (wintypes.HANDLE,)
        _DLLS["ntdll"] = nt
    return nt


class Job:
    """A Job object of the agent's own, unnamed: its processes die on an unhandled exception, and are killed when its
    last handle closes if `kill_on_close`."""

    def __init__(self, kill_on_close: bool):
        k32 = _k32()
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = (JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
                                                 | (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE if kill_on_close else 0))
        if not k32.SetInformationJobObject(handle, JOB_EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.get_last_error()
            k32.CloseHandle(handle)
            raise ctypes.WinError(error)
        self.handle, self.kill_on_close = handle, kill_on_close

    def assign(self, process_handle: int) -> None:
        """The process `process_handle` is to put in the Job (WinError if Windows refuses)."""
        if not _k32().AssignProcessToJobObject(self.handle, process_handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate(self, code: int = 1) -> bool:
        """Every process in the Job killed, the child and its descendants (TerminateJobObject); False if it's closed
        or Windows refused."""
        return self.handle is not None and bool(_k32().TerminateJobObject(self.handle, code))

    def pids(self) -> list[int]:
        """The pids of the processes in the Job now ([] once it's closed)."""
        if self.handle is None:
            return []
        info = PID_LIST()
        if not _k32().QueryInformationJobObject(self.handle, JOB_BASIC_PIDS, ctypes.byref(info), ctypes.sizeof(info),
                                                None):
            return []
        return [int(info.ProcessIdList[i]) for i in range(min(info.NumberOfProcessIdsInList, MOST_PIDS))]

    def active(self) -> int:
        """How many of its processes run now (0 once it's closed)."""
        if self.handle is None:
            return 0
        info = BASIC_ACCOUNTING()
        if not _k32().QueryInformationJobObject(self.handle, JOB_BASIC_ACCOUNTING, ctypes.byref(info),
                                                ctypes.sizeof(info), None):
            return 0
        return int(info.ActiveProcesses)

    def close(self) -> None:
        """Its handle closed, once (a kill-on-close Job's processes killed with it)."""
        handle, self.handle = self.handle, None
        if handle is not None:
            _k32().CloseHandle(handle)


def resume(proc: subprocess.Popen) -> None:
    """A child created suspended let run (NtResumeProcess on its process handle: Popen keeps no thread handle)."""
    status = _ntdll().NtResumeProcess(int(proc._handle))
    if status != 0:
        raise OSError(f"NtResumeProcess failed: NTSTATUS {status & 0xFFFFFFFF:#010x}")


def spawn(argv: list[str], env: Mapping[str, str], log_path: Path, kill_on_close: bool,
          inherit: Mapping[str, int] | None = None) -> tuple[subprocess.Popen, Job]:
    """A child of the agent's (see the top): `argv` run in the repo with `env`, its stdout and stderr appended to
    `log_path`, in a Job of its own (`kill_on_close`), inheriting the handles `inherit` names alone (environment
    variable -> handle: each handle's value set in its environment under that name). Created suspended, put in the Job,
    then let run; one that can't be put in the Job is killed and the error raised. (process, Job)."""
    inherit = dict(inherit or {})
    env = {**env, **{name: str(int(handle)) for name, handle in inherit.items()}}
    job = Job(kill_on_close)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log:
            info = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [int(h) for h in inherit.values()]})
            proc = subprocess.Popen(argv, cwd=paths.REPO, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, close_fds=True, startupinfo=info,
                                    creationflags=CREATE_SUSPENDED | CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS)
    except BaseException:
        job.close()
        raise
    try:
        job.assign(int(proc._handle))
    except BaseException:
        proc.kill()
        job.close()
        raise
    try:
        resume(proc)
    except BaseException:
        job.terminate()
        job.close()
        raise
    return proc, job


def inheritable_event() -> int:
    """A manual-reset event, not set, whose handle a child may inherit (CreateEventW, then os.set_handle_inheritable):
    the agent sets it to stop that child (set_event)."""
    handle = _k32().CreateEventW(None, True, False, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    os.set_handle_inheritable(handle, True)
    return handle


def inheritable_self() -> int:
    """This process's own handle, for SYNCHRONIZE alone (a child may wait for it to end, nothing more), inheritable
    (DuplicateHandle)."""
    k32 = _k32()
    me, out = k32.GetCurrentProcess(), wintypes.HANDLE()
    if not k32.DuplicateHandle(me, me, me, ctypes.byref(out), SYNCHRONIZE, True, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return out.value


def set_event(handle: int) -> bool:
    """The event `handle` is to set (SetEvent): whether Windows took it."""
    return bool(_k32().SetEvent(handle))


def close(handle: int | None) -> None:
    """A handle of these helpers' closed (None: nothing)."""
    if handle:
        _k32().CloseHandle(handle)
