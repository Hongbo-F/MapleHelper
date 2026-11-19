"""How the agent makes its children (gamelab.agent.jobs, the plan's S1, [AGT] 5.2): each in a Job object of its own,
created suspended with no window at normal priority, its stdout and stderr in its log, inheriting only the handles it's
given (named in its environment), put in its Job, then let run; a Job dies on an unhandled exception and is killed as
its handle closes only when asked. With a fake kernel32, Popen and ntdll, and one real Job with no process in it; the
real NtResumeProcess looked up (never called) and Popen's Windows source read: no process is started or resumed."""

import ctypes
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gamelab import paths
from gamelab.agent import jobs
from gamelab.agent.jobs import spawn as real_spawn  # (before conftest's refusal takes its place)


class Kernel32:
    """kernel32's Job calls kept: each Job's limit flags as SetInformationJobObject is handed them, and what's closed."""

    def __init__(self):
        self.calls, self.limits, self.handles = [], [], iter(range(70, 80))

    def CreateJobObjectW(self, sa, name):
        self.calls.append(("create", name))
        return next(self.handles)

    def SetInformationJobObject(self, handle, kind, info, size):
        self.limits.append((kind, info._obj.BasicLimitInformation.LimitFlags, size))
        return True

    def CloseHandle(self, handle):
        self.calls.append(("close", handle))
        return True

    def TerminateJobObject(self, handle, code):
        self.calls.append(("terminate", handle, code))
        return True

    def AssignProcessToJobObject(self, job, process):
        self.calls.append(("assign", job, process))
        return True


def test_a_job_kills_on_close_only_when_asked_and_always_dies_on_an_unhandled_exception(monkeypatch):
    k32 = Kernel32()
    monkeypatch.setattr(jobs, "_k32", lambda: k32)
    killing, kept = jobs.Job(True), jobs.Job(False)
    assert ctypes.sizeof(jobs.EXTENDED_LIMITS) == (144 if sys.maxsize > 2 ** 32 else 112)
    size = ctypes.sizeof(jobs.EXTENDED_LIMITS)
    assert k32.limits == [(9, 0x2400, size), (9, 0x400, size)]  # (KILL_ON_JOB_CLOSE | DIE_ON_UNHANDLED_EXCEPTION)
    assert k32.calls == [("create", None), ("create", None)]  # (unnamed: no other process can open them)
    assert killing.kill_on_close and not kept.kill_on_close
    assert killing.terminate() is True and ("terminate", killing.handle, 1) in k32.calls
    handle = killing.handle
    killing.close()
    killing.close()
    assert k32.calls.count(("close", handle)) == 1 and killing.terminate() is False and killing.pids() == []


class Popen:
    """subprocess.Popen's stand-in: what it's asked, its handle, its kill."""

    def __init__(self, events: list, argv, **kw):
        self.argv, self.kw, self.events = argv, kw, events
        self._handle, self.pid = 4321, 1234
        self.log_open = not kw["stdout"].closed
        events.append(("popen", argv[-1]))

    def kill(self):
        self.events.append(("kill",))


def _faked(monkeypatch, assign_fails: bool = False) -> tuple[list, dict]:
    """spawn's world faked: its Job (assign, terminate, close kept), Popen, NtResumeProcess; the events in order and the
    Popen made."""
    events, made = [], {}

    class Job:
        def __init__(self, kill_on_close):
            events.append(("job", kill_on_close))

        def assign(self, handle):
            events.append(("assign", int(handle)))
            if assign_fails:
                raise ctypes.WinError(5)

        def terminate(self, code=1):
            events.append(("terminate",))

        def close(self):
            events.append(("job closed",))

    def popen(argv, **kw):
        made["proc"] = Popen(events, argv, **kw)
        return made["proc"]
    monkeypatch.setattr(jobs, "Job", Job)
    monkeypatch.setattr(jobs, "subprocess", SimpleNamespace(Popen=popen, STARTUPINFO=subprocess.STARTUPINFO,
                                                            DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT))
    nt = SimpleNamespace(NtResumeProcess=lambda handle: events.append(("resume", int(handle))) or 0)
    monkeypatch.setattr(jobs, "_ntdll", lambda: nt)
    return events, made


def test_spawn_creates_suspended_then_assigns_then_resumes(monkeypatch, tmp_path):
    events, made = _faked(monkeypatch)
    log = tmp_path / "logs" / "perceive.log"
    proc, job = real_spawn(["python.exe", "-u", "-X", "utf8", "-m", "gamelab", "perceive"], {"A": "1"}, log, True,
                           {"GAMELAB_STOP_EVENT": 111, "GAMELAB_AGENT_HANDLE": 222})
    assert events == [("job", True), ("popen", "perceive"), ("assign", 4321), ("resume", 4321)]
    kw = made["proc"].kw
    assert kw["creationflags"] == 0x00000004 | 0x08000000 | 0x00000020  # CREATE_SUSPENDED | NO_WINDOW | NORMAL
    assert kw["startupinfo"].lpAttributeList == {"handle_list": [111, 222]} and kw["close_fds"] is True
    assert kw["env"] == {"A": "1", "GAMELAB_STOP_EVENT": "111", "GAMELAB_AGENT_HANDLE": "222"}
    assert kw["cwd"] == paths.REPO and kw["stdin"] == subprocess.DEVNULL and kw["stderr"] == subprocess.STDOUT
    assert made["proc"].log_open and kw["stdout"].mode == "ab" and kw["stdout"].closed  # (appended; closed here after)
    assert log.exists() and proc is made["proc"]


def test_spawn_kills_the_child_when_it_cant_be_assigned(monkeypatch, tmp_path):
    events, _ = _faked(monkeypatch, assign_fails=True)
    with pytest.raises(OSError):
        real_spawn(["python.exe", "-m", "gamelab", "player"], {}, tmp_path / "player.log", False)
    assert events == [("job", False), ("popen", "player"), ("assign", 4321), ("kill",), ("job closed",)]  # (no resume)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' ntdll and Popen")
def test_what_spawn_takes_from_windows_and_python_still_holds():
    """The two private things spawn relies on (the module's top), checked offline so that an upgrade that drops
    either fails here: ntdll's NtResumeProcess resolves (jobs._ntdll looks it up and gives it its prototype; it's never
    called: nothing is created or resumed), and Popen on Windows still keeps the child's process handle as `_handle`
    (what the Job is given and NtResumeProcess resumes) and closes its thread's (so there's no thread to resume)."""
    import inspect
    from ctypes import wintypes
    jobs._DLLS.pop("ntdll", None)  # (looked up afresh here)
    try:
        resume = jobs._ntdll().NtResumeProcess
        assert resume.restype is ctypes.c_long and resume.argtypes == (wintypes.HANDLE,)
        assert ctypes.cast(resume, ctypes.c_void_p).value  # (an address in ntdll: it resolved)
    finally:
        jobs._DLLS.pop("ntdll", None)
    source = inspect.getsource(subprocess.Popen._execute_child)
    assert "_winapi.CreateProcess(" in source  # (the Windows Popen's, the one spawn runs)
    assert "self._handle = Handle(hp)" in source and "_winapi.CloseHandle(ht)" in source


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows Job object")
def test_a_job_with_no_process_is_made_and_closed():
    """A real Job, with nothing in it: no pids, none active, its terminate taken, its handle closed once. And the
    handles a child inherits: an event (not set, then set) and this process's own, both inheritable."""
    job = jobs.Job(True)
    try:
        assert job.handle and job.pids() == [] and job.active() == 0 and job.terminate() is True
    finally:
        job.close()
    assert job.handle is None and job.pids() == [] and job.active() == 0
    event, me = jobs.inheritable_event(), jobs.inheritable_self()
    try:
        assert os.get_handle_inheritable(event) and os.get_handle_inheritable(me)
        assert ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(event), 0) == 0x102  # (WAIT_TIMEOUT)
        assert jobs.set_event(event) is True
        assert ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(event), 0) == 0  # (set)
        assert ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(me), 0) == 0x102  # (this process runs)
    finally:
        jobs.close(event)
        jobs.close(me)
