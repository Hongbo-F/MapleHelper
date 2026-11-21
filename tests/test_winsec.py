"""gamelab.winsec: the security of what gamelab's processes share (the plan's S1). Real pipes, sections and mutexes made
in this process with for_user()'s SDDL (SYSTEM, the administrators and this user, at a Medium label), read back with
security_of; multiprocessing's clients served through SecureListener with the authkey; who's at a pipe's ends; a
denied mutex counted as held (a fake kernel32 for the denial); the agent's mutex and its children's variable. No
elevation and no process started."""

import ctypes
import json
import multiprocessing
import os
import re
import sys
import threading
import time
from multiprocessing import connection
from multiprocessing.shared_memory import SharedMemory

import pytest

from gamelab import paths, winsec

from test_architecture import PKG, gamelab_imports

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows' own security")

MARKER = winsec.MARKER  # (as the module names it, at its import: conftest gives each test its own)
ACE = re.compile(r"\(([^;()]*);([^;()]*);([^;()]*);([^;()]*);([^;()]*);([^;()]*)\)")


def _aces(sddl: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """An SDDL's DACL as (type, trustee) and its label ACEs as (type, flags, level)."""
    dacl, _, sacl = sddl.partition("S:")
    return ([(m.group(1), m.group(6)) for m in ACE.finditer(dacl)],
            [(m.group(1), m.group(3), m.group(6)) for m in ACE.finditer(sacl)])


def _for_user_only(sddl: str) -> None:
    """`sddl` (an object's, read back) is for_user()'s: allowed to SYSTEM, the administrators and this user alone (no
    Everyone, no Anonymous), protected, at the Medium label."""
    allowed, labels = _aces(sddl)
    assert sddl.startswith("D:P"), sddl
    assert sorted(allowed) == sorted([("A", "SY"), ("A", "BA"), ("A", winsec.user_sid())]), sddl
    assert labels == [("ML", "NW", "ME")], sddl
    assert not {"WD", "AN"} & {who for _, who in allowed}


def section_security(name: str) -> str:
    """The SDDL of the section named `name`, read back (opened by name for its security alone, READ_CONTROL, and
    closed): a ring's, as a command opens it."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenFileMappingW.restype = ctypes.c_void_p
    k32.OpenFileMappingW.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p)
    k32.CloseHandle.argtypes = (ctypes.c_void_p,)
    section = k32.OpenFileMappingW(winsec.READ_CONTROL, False, name)
    assert section, f"section {name} not opened (error {ctypes.get_last_error()})"
    try:
        return winsec.security_of(section)
    finally:
        k32.CloseHandle(section)


def _pipe_name(what: str) -> str:
    return rf"\\.\pipe\gamelab-winsec-test-{os.getpid()}-{what}-{time.monotonic_ns()}"


def test_winsec_imports_nothing_of_gamelab_and_its_marker_is_the_agents(monkeypatch):
    """Every layer may import it (the elevated player's process too): it imports nothing of gamelab, and names the
    agent's crash marker (gamelab.paths.SESSION's file) without paths. In a test the marker it names is the test's own,
    as paths.SESSION is (conftest), so agent_child() by default reads that one, never the live lab's."""
    assert gamelab_imports(PKG / "winsec.py") == set()
    assert MARKER == paths.LAB / "session.json"
    assert winsec.MARKER == paths.SESSION and paths.SESSION.parent != paths.LAB
    paths.SESSION.write_text(json.dumps({"pid": 4242}), encoding="utf-8")
    monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "4242")
    assert winsec.agent_child()


def test_for_user_names_this_users_sid_and_a_medium_label():
    sid = winsec.user_sid()
    assert re.fullmatch(r"S-1-\d+(-\d+)+", sid), sid
    assert winsec.for_user() == f"D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;{sid})S:(ML;;NW;;;ME)"
    assert winsec.for_user(admins=False) == f"D:P(A;;GA;;;{sid})S:(ML;;NW;;;ME)"  # (the agent's control pipe)
    for sddl in (winsec.for_user(), winsec.for_user(admins=False)):
        winsec.SecurityAttributes(sddl).close()  # (Windows parses it)
    with pytest.raises(OSError):
        winsec.SecurityAttributes("D:(not an ACE")
    assert isinstance(winsec.is_elevated(), bool)


def test_a_secure_pipe_rejects_remote_clients_and_has_only_its_aces(monkeypatch):
    real, made = winsec._k32(), []

    class Seen:  # (kernel32 as it is, each CreateNamedPipeW's arguments kept)
        def __getattr__(self, name):
            return getattr(real, name)

        def CreateNamedPipeW(self, *args):
            made.append(args)
            return real.CreateNamedPipeW(*args)
    monkeypatch.setattr(winsec, "_k32", lambda: Seen())
    name, key = _pipe_name("aces"), os.urandom(32)
    listener = winsec.SecureListener(name, winsec.for_user(), authkey=key)
    try:
        _for_user_only(winsec.security_of(listener._listener._handle_queue[0]))
        with pytest.raises(PermissionError):  # (its name taken, this process's own: the first instance is refused)
            winsec.SecureListener(name, winsec.for_user(), authkey=key)
        accepted = []
        t = threading.Thread(target=lambda: accepted.append(listener.accept()), daemon=True)
        t.start()
        client = connection.Client(name, family="AF_PIPE", authkey=key)
        t.join(10.0)
        client.close()
        accepted[0].close()
        # Every instance (the first, the one made as a client was accepted) rejects remote clients, has the SDDL, and
        # reads and writes messages, overlapped, as multiprocessing's own
        mine = [args for args in made if args[0] == name]
        assert len(mine) >= 3  # (the first, the refused one, the next instance made by accept)
        for address, flags, mode, instances, out_size, in_size, timeout, sa in mine:
            assert mode & winsec.PIPE_REJECT_REMOTE_CLIENTS
            assert mode & winsec.PIPE_TYPE_MESSAGE and mode & winsec.PIPE_READMODE_MESSAGE
            assert flags & winsec.FILE_FLAG_OVERLAPPED and flags & winsec.PIPE_ACCESS_DUPLEX
            assert sa is not None and (out_size, in_size) == (connection.BUFSIZE, connection.BUFSIZE)
        assert [bool(args[1] & winsec.FILE_FLAG_FIRST_PIPE_INSTANCE) for args in mine] == [True, True, False]
    finally:
        listener.close()


def test_a_secure_listener_serves_multiprocessing_clients_with_the_authkey():
    name, key = _pipe_name("serves"), os.urandom(32)
    listener = winsec.SecureListener(name, winsec.for_user(), authkey=key)
    assert listener.address == name
    got, refused = [], []

    def serve():
        for _ in range(2):
            try:
                c = listener.accept()
            except multiprocessing.AuthenticationError as e:
                refused.append(str(e))
                continue
            got.append(c.recv())
            c.send(("welcome", {"epoch": 1}))
            c.close()
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        client = connection.Client(name, family="AF_PIPE", authkey=key)
        client.send(("hello", {"name": "watch", "pid": os.getpid()}))
        assert client.recv() == ("welcome", {"epoch": 1})
        client.close()
        with pytest.raises(multiprocessing.AuthenticationError):  # (not the authkey: refused both ways)
            connection.Client(name, family="AF_PIPE", authkey=os.urandom(32))
        t.join(10.0)
        assert got == [("hello", {"name": "watch", "pid": os.getpid()})] and len(refused) == 1
    finally:
        listener.close()
    with pytest.raises(TypeError):
        winsec.SecureListener(_pipe_name("key"), winsec.for_user(), authkey="not bytes")


def test_pipe_server_pid_is_the_listeners():
    name, key = _pipe_name("pids"), os.urandom(32)
    listener = winsec.SecureListener(name, winsec.for_user(), authkey=key)
    accepted = []
    t = threading.Thread(target=lambda: accepted.append(listener.accept()), daemon=True)
    t.start()
    try:
        client = connection.Client(name, family="AF_PIPE", authkey=key)
        t.join(10.0)
        assert winsec.pipe_server_pid(client._handle) == os.getpid()  # (the client's end: who made the pipe)
        assert winsec.pipe_client_pid(accepted[0]._handle) == os.getpid()  # (the server's end: who's at the other)
        client.close()
        accepted[0].close()
    finally:
        listener.close()
    assert winsec.pipe_server_pid(0) is None  # (no pipe: Windows won't say)


def test_a_secure_section_opens_by_name_after_its_creator_closes_its_handle():
    sddl = winsec.for_user()
    name = winsec.new_section_name()
    assert re.fullmatch(r"wnsm_[0-9a-f]{16}", name) and name != winsec.new_section_name()
    handle = winsec.create_section(name, 4096, sddl)
    try:
        _for_user_only(winsec.security_of(handle))
        shm = SharedMemory(name=name, create=False)  # (as a Ring opens one: feed._secure_shm)
    finally:
        winsec.close_handle(handle)
    try:
        shm.buf[:3] = b"abc"
        again = SharedMemory(name=name, create=False)  # (a command's side, by name: the creator's handle closed)
        assert bytes(again.buf[:3]) == b"abc" and again.size >= 4096
        with pytest.raises(FileExistsError):  # (a section of that name: none made)
            winsec.create_section(name, 4096, sddl)
        again.close()
    finally:
        shm.close()
    with pytest.raises(FileNotFoundError):  # (its last view gone: so is the section)
        SharedMemory(name=name, create=False)


def test_create_mutex_says_existed_and_mutex_held_counts_access_denied(monkeypatch):
    name = f"Local\\gamelab-winsec-test-{os.getpid()}-{time.monotonic_ns()}"
    assert not winsec.mutex_held(name)
    handle, existed = winsec.create_mutex(name, winsec.for_user())
    try:
        assert handle and not existed and winsec.mutex_held(name)
        _for_user_only(winsec.security_of(handle))
        assert winsec.create_mutex(name, winsec.for_user()) == (None, True)  # (it exists: the handle to it closed)
        assert winsec.create_mutex(name) == (None, True)
    finally:
        winsec.close_handle(handle)
    assert not winsec.mutex_held(name)  # (no handle kept by the tries above: it went with the one that made it)

    class Kernel32:  # Windows refusing each with `error` (an elevated process's mutex, asked from one that isn't: 5)
        def __init__(self, error):
            self.error = error

        def CreateMutexW(self, sa, owned, name):
            ctypes.set_last_error(self.error)
            return None

        def OpenMutexW(self, access, inherit, name):
            ctypes.set_last_error(self.error)
            return None
    monkeypatch.setattr(winsec, "_k32", lambda: Kernel32(winsec.ERROR_ACCESS_DENIED))
    assert winsec.create_mutex("Local\\elevated", None) == (None, True)
    assert winsec.mutex_held("Local\\elevated")
    monkeypatch.setattr(winsec, "_k32", lambda: Kernel32(2))  # (ERROR_FILE_NOT_FOUND: none of that name)
    assert not winsec.mutex_held("Local\\elevated")
    with pytest.raises(OSError):  # (any other failure is one)
        winsec.create_mutex("Local\\elevated", None)


def test_the_agent_runs_while_its_mutex_is_held_and_its_children_name_its_pid(tmp_path, monkeypatch):
    assert winsec.AGENT_MUTEX.startswith("Local\\gamelab-agent-test-")  # (the test's own: conftest)
    assert winsec.AGENT_PIPE.startswith("\\\\.\\pipe\\gamelab-agent-test-")
    assert not winsec.agent_running()
    handle, existed = winsec.create_mutex(winsec.AGENT_MUTEX, winsec.for_user())
    try:
        assert not existed and winsec.agent_running()
    finally:
        winsec.close_handle(handle)
    assert not winsec.agent_running()
    marker = tmp_path / "session.json"
    marker.write_text(json.dumps({"pid": 4242, "state": "idle"}), encoding="utf-8")
    monkeypatch.delenv(winsec.AGENT_CHILD_ENV, raising=False)
    assert not winsec.agent_child(marker)  # (no variable: not a child of the agent's)
    monkeypatch.setenv(winsec.AGENT_CHILD_ENV, "4242")
    assert winsec.agent_child(marker)
    marker.write_text(json.dumps({"pid": 4243}), encoding="utf-8")  # (another agent's: the variable a dead one's)
    assert not winsec.agent_child(marker)
    marker.write_text('{"pid": 42', encoding="utf-8")  # (half written)
    assert not winsec.agent_child(marker) and not winsec.agent_child(tmp_path / "none.json")
