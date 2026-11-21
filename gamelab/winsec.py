"""Windows security for the objects gamelab's processes share (the plan's S1): the perception service's pipe, the rings
of frames in shared memory and the mutexes that keep one of each running, made for this user, SYSTEM and the
administrators alone, and who holds them.

Measured offline before it was built (2026-11-16: the S1 agent spec's probes, an elevated process making each object
and a child under UAC's filtered token opening it): a pipe made with default security, as multiprocessing makes one,
gives Everyone and Anonymous read and takes remote clients, and a section or a mutex made so gives this user, SYSTEM
and the logon session, with no integrity label (Medium, implicitly). An unelevated process of the same user opened all
of them, and the objects made with `for_user()` as well. What this changes is the access nobody meant to give: no one
else's read on the pipe, no remote client (a read-only opener from elsewhere would hold the service's one accepting
thread in its authkey's challenge), and no reliance on Windows' "default owner for objects created by Administrators"
policy.

- `for_user()`: the SDDL of SYSTEM, the administrators and this user alone (GA: opening a section through mmap's tag
  name asks for more than read and write), at a Medium label written out, so the object is the same whoever made it,
  elevated or not; `for_user(admins=False)`: this user alone (the agent's control pipe).
- `SecureListener`: multiprocessing's Listener on a pipe of `create_pipe_instance`'s (that SDDL, remote clients
  rejected): its clients connect with multiprocessing.connection.Client and the authkey, as before.
- `create_section`, `new_section_name`: a section with that SDDL, opened by name with SharedMemory (localization.feed.
  Ring), its creator's handle closed once SharedMemory's mapping holds it.
- `create_mutex`, `mutex_held`: one process of a kind at a time; a mutex whose access is denied (an elevated process's,
  asked from one that isn't) is held by another, never an error.
- `pipe_server_pid`, `pipe_client_pid`: who is at the other end of a pipe, asked of Windows (a client that unpickles
  what the server sends checks it's the server it expects first: localization.service.ServiceClient's server_pid).
- `security_of`, `mutex_security`: an object's DACL and label as SDDL (the tests; `ctl check`).
- The agent (`python -m gamelab run`): its mutex, AGENT_MUTEX (`agent_running`), its control pipe, AGENT_PIPE, and the
  variable it sets in its children's environment, AGENT_CHILD_ENV (`agent_child`), which every layer may ask about.

It imports nothing of gamelab, so every layer may import it, the elevated key player's process too. The pipe's listener
overrides multiprocessing.connection.PipeListener._new_handle, a private method (Python 3.14.9 here): after an upgrade,
tests/test_winsec.py says whether it still holds.
"""

import ctypes
import errno
import functools
import json
import os
import secrets
import sys
from ctypes import wintypes
from multiprocessing import connection
from pathlib import Path

AGENT_MUTEX = "Local\\gamelab-agent"          # held by the agent for as long as it runs (`python -m gamelab run`)
AGENT_PIPE = r"\\.\pipe\gamelab-agent"        # its control pipe (`python -m gamelab ctl`)
AGENT_CHILD_ENV = "GAMELAB_AGENT_CHILD"       # the agent's pid, in each of its children's environment
# The agent's crash marker (gamelab.paths.SESSION, the same file: this module imports nothing of gamelab), whose pid
# says which agent a child's AGENT_CHILD_ENV names
MARKER = Path(__file__).resolve().parent / "lab" / "session.json"

ERROR_ACCESS_DENIED = 5
ERROR_ALREADY_EXISTS = 183
SYNCHRONIZE = 0x00100000
READ_CONTROL = 0x00020000  # (an object's security read: `mutex_security`)
TOKEN_QUERY = 0x0008
TOKEN_USER = 1          # GetTokenInformation's classes: TokenUser ...
TOKEN_ELEVATION = 20    # ... and TokenElevation
SDDL_REVISION_1 = 1
PIPE_ACCESS_DUPLEX = 0x00000003
FILE_FLAG_OVERLAPPED = 0x40000000           # (multiprocessing's PipeConnection reads and writes overlapped)
FILE_FLAG_FIRST_PIPE_INSTANCE = 0x00080000  # the first instance: refused while a pipe of that name exists (any
                                            # process's, this one's too)
PIPE_TYPE_MESSAGE = 0x00000004
PIPE_READMODE_MESSAGE = 0x00000002
PIPE_WAIT = 0x00000000
PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
PIPE_UNLIMITED_INSTANCES = 255
NMPWAIT_WAIT_FOREVER = 0xFFFFFFFF
PAGE_READWRITE = 0x04
SE_KERNEL_OBJECT = 6
DACL_SECURITY_INFORMATION = 0x00000004
LABEL_SECURITY_INFORMATION = 0x00000010
INVALID_HANDLE = ctypes.c_void_p(-1).value  # INVALID_HANDLE_VALUE as a handle comes back from ctypes
MEDIUM = "S:(ML;;NW;;;ME)"  # the mandatory label: Medium, no write up (a Low or AppContainer process can't write it)


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                ("bInheritHandle", wintypes.BOOL)]


_DLLS: dict[str, object] = {}  # kernel32 and advapi32 with this module's prototypes, loaded at their first use


def _k32():
    """kernel32, a WinDLL of this module's own (its prototypes set here touch no other module's)."""
    k32 = _DLLS.get("kernel32")
    if k32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        sa = ctypes.POINTER(SECURITY_ATTRIBUTES)
        for name, res, args in (
                ("GetCurrentProcess", wintypes.HANDLE, ()),
                ("CloseHandle", wintypes.BOOL, (wintypes.HANDLE,)),
                ("LocalFree", ctypes.c_void_p, (ctypes.c_void_p,)),
                ("CreateMutexW", wintypes.HANDLE, (sa, wintypes.BOOL, wintypes.LPCWSTR)),
                ("OpenMutexW", wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)),
                ("CreateNamedPipeW", wintypes.HANDLE, (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                                       wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, sa)),
                ("CreateFileMappingW", wintypes.HANDLE, (wintypes.HANDLE, sa, wintypes.DWORD, wintypes.DWORD,
                                                         wintypes.DWORD, wintypes.LPCWSTR)),
                ("GetNamedPipeServerProcessId", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG))),
                ("GetNamedPipeClientProcessId", wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG)))):
            fn = getattr(k32, name)
            fn.restype, fn.argtypes = res, args
        _DLLS["kernel32"] = k32
    return k32


def _adv():
    """advapi32, a WinDLL of this module's own (as `_k32`)."""
    adv = _DLLS.get("advapi32")
    if adv is None:
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        out = ctypes.POINTER(ctypes.c_void_p)
        for name, res, args in (
                ("OpenProcessToken", wintypes.BOOL, (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE))),
                ("GetTokenInformation", wintypes.BOOL, (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                        ctypes.POINTER(wintypes.DWORD))),
                ("ConvertSidToStringSidW", wintypes.BOOL, (ctypes.c_void_p, out)),
                ("ConvertStringSecurityDescriptorToSecurityDescriptorW", wintypes.BOOL,
                 (wintypes.LPCWSTR, wintypes.DWORD, out, ctypes.POINTER(wintypes.ULONG))),
                ("ConvertSecurityDescriptorToStringSecurityDescriptorW", wintypes.BOOL,
                 (ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, out, ctypes.POINTER(wintypes.ULONG))),
                ("GetSecurityInfo", wintypes.DWORD, (wintypes.HANDLE, ctypes.c_int, wintypes.DWORD, out, out, out, out,
                                                     out))):
            fn = getattr(adv, name)
            fn.restype, fn.argtypes = res, args
        _DLLS["advapi32"] = adv
    return adv


def close_handle(handle) -> None:
    """A handle one of these gave, closed."""
    _k32().CloseHandle(handle)


# --- who this process is ---------------------------------------------------------------------------------------

def _token_info(kind: int) -> ctypes.Array:
    """This process's token's information of class `kind` (GetTokenInformation), in a buffer of its size."""
    k32, adv = _k32(), _adv()
    token = wintypes.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        need = wintypes.DWORD()
        adv.GetTokenInformation(token, kind, None, 0, ctypes.byref(need))  # (its size: fails, saying it)
        buf = ctypes.create_string_buffer(max(need.value, 4))
        if not adv.GetTokenInformation(token, kind, buf, len(buf), ctypes.byref(need)):
            raise ctypes.WinError(ctypes.get_last_error())
        return buf
    finally:
        k32.CloseHandle(token)


@functools.cache
def user_sid() -> str:
    """This process's user as a string SID (its token's TokenUser): an elevated process's is the same user's, not the
    administrators' (measured: an elevated token's owner is the user's SID)."""
    info = _token_info(TOKEN_USER)  # (kept while its SID is read: the SID is in it)
    sid = ctypes.cast(info, ctypes.POINTER(ctypes.c_void_p))[0]  # (TOKEN_USER's User.Sid)
    text = ctypes.c_void_p()
    if not _adv().ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.wstring_at(text.value)
    finally:
        _k32().LocalFree(text)


def is_elevated() -> bool:
    """Whether this process runs elevated (its token's TokenElevation)."""
    return bool(ctypes.cast(_token_info(TOKEN_ELEVATION), ctypes.POINTER(wintypes.DWORD))[0])


def for_user(admins: bool = True) -> str:
    """The SDDL of what gamelab's processes share: SYSTEM, the administrators and this user (GA), nobody else (the DACL
    protected: nothing inherited), at the Medium label written out (MEDIUM), so an object is the same whichever made it.
    `admins` False: this user alone (the agent's control pipe)."""
    aces = ("(A;;GA;;;SY)(A;;GA;;;BA)" if admins else "") + f"(A;;GA;;;{user_sid()})"
    return f"D:P{aces}{MEDIUM}"


class SecurityAttributes:
    """`sddl` as a SECURITY_ATTRIBUTES for an object's creation (ConvertStringSecurityDescriptorToSecurityDescriptorW):
    `.pointer` to hand the Create call, valid until `.close()` (LocalFree) or the with block's end. Not inherited."""

    def __init__(self, sddl: str):
        sd = ctypes.c_void_p()
        if not _adv().ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, ctypes.byref(sd),
                                                                            None):
            raise ctypes.WinError(ctypes.get_last_error())
        self._sd = sd
        self._sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), sd, False)
        self.pointer = ctypes.pointer(self._sa)

    def close(self) -> None:
        sd, self._sd = self._sd, None
        if sd:
            _k32().LocalFree(sd)

    def __enter__(self) -> "SecurityAttributes":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def security_of(handle) -> str:
    """The DACL and the integrity label of the object `handle` is to (one opened with READ_CONTROL at least), as SDDL
    (GetSecurityInfo)."""
    what = DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION
    sd = ctypes.c_void_p()
    error = _adv().GetSecurityInfo(handle, SE_KERNEL_OBJECT, what, None, None, None, None, ctypes.byref(sd))
    if error:
        raise ctypes.WinError(error)
    try:
        text = ctypes.c_void_p()
        if not _adv().ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, SDDL_REVISION_1, what,
                                                                            ctypes.byref(text), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(text.value)
        finally:
            _k32().LocalFree(text)
    finally:
        _k32().LocalFree(sd)


# --- pipes ------------------------------------------------------------------------------------------------------

def create_pipe_instance(address: str, sddl: str, first: bool) -> int:
    """An instance of the named pipe `address` for multiprocessing's PipeListener (duplex, overlapped, messages, its
    buffers and instances as multiprocessing's own), with `sddl`, rejecting remote clients; the first instance
    (`first`) is refused while a pipe of that name exists, any process's, this one's too
    (FILE_FLAG_FIRST_PIPE_INSTANCE). Its handle."""
    flags = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | (FILE_FLAG_FIRST_PIPE_INSTANCE if first else 0)
    mode = PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS
    with SecurityAttributes(sddl) as sa:
        handle = _k32().CreateNamedPipeW(address, flags, mode, PIPE_UNLIMITED_INSTANCES, connection.BUFSIZE,
                                         connection.BUFSIZE, NMPWAIT_WAIT_FOREVER, sa.pointer)
        error = ctypes.get_last_error()
    if handle is None or handle == INVALID_HANDLE:
        raise ctypes.WinError(error)
    return handle


if sys.platform == "win32":
    class SecurePipeListener(connection.PipeListener):
        """multiprocessing's PipeListener, each instance of its pipe made by `create_pipe_instance` with `sddl`."""

        def __init__(self, address: str, sddl: str, backlog=None):
            self._sddl = sddl  # (before PipeListener's __init__, which makes the first instance)
            super().__init__(address, backlog)

        def _new_handle(self, first: bool = False) -> int:
            return create_pipe_instance(self._address, self._sddl, first)

    class SecureListener(connection.Listener):
        """multiprocessing.connection.Listener on a named pipe made with `sddl` (SecurePipeListener): `accept` (the
        authkey's challenge both ways, as Listener's), `close` and `address` as Listener's."""

        def __init__(self, address: str, sddl: str, authkey: bytes | None = None):
            if authkey is not None and not isinstance(authkey, bytes):
                raise TypeError("authkey should be a byte string")
            self._listener = SecurePipeListener(address, sddl)
            self._authkey = authkey


def _pipe_pid(handle, which: str) -> int | None:
    pid = wintypes.ULONG()
    if not getattr(_k32(), which)(handle, ctypes.byref(pid)):
        return None
    return pid.value


def pipe_server_pid(handle) -> int | None:
    """The pid of the process that made the pipe `handle` is connected to (GetNamedPipeServerProcessId); None if
    Windows won't say."""
    return _pipe_pid(handle, "GetNamedPipeServerProcessId")


def pipe_client_pid(handle) -> int | None:
    """The pid of the client at the other end of the server's pipe instance `handle` (GetNamedPipeClientProcessId);
    None if Windows won't say."""
    return _pipe_pid(handle, "GetNamedPipeClientProcessId")


# --- sections ---------------------------------------------------------------------------------------------------

def new_section_name() -> str:
    """A name for a new section: SharedMemory's prefix and 16 random hex digits."""
    return "wnsm_" + secrets.token_hex(8)


def create_section(name: str, size: int, sddl: str) -> int:
    """A section of `size` bytes in the paging file named `name`, with `sddl` (CreateFileMappingW): its handle, which
    its creator closes once something else holds it (SharedMemory(name) maps it). FileExistsError if one of that name
    exists already (none is made then)."""
    with SecurityAttributes(sddl) as sa:
        handle = _k32().CreateFileMappingW(wintypes.HANDLE(INVALID_HANDLE), sa.pointer, PAGE_READWRITE,
                                           (size >> 32) & 0xFFFFFFFF, size & 0xFFFFFFFF, name)
        error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    if error == ERROR_ALREADY_EXISTS:
        _k32().CloseHandle(handle)
        raise FileExistsError(errno.EEXIST, "a section of that name exists already", name)
    return handle


# --- mutexes ----------------------------------------------------------------------------------------------------

def create_mutex(name: str, sddl: str | None = None) -> tuple[int | None, bool]:
    """The named mutex `name` made (with `sddl`; None: default security), held by this process until its handle is
    closed or it ends: (its handle, False). (None, True) if it existed already, any process's, this one's too: the
    handle Windows gave to it here is closed (held, it would keep that mutex alive past its owner's end), or its
    access was denied (an elevated process's, asked from one that isn't: control.player.only_one's way)."""
    k32 = _k32()
    sa = SecurityAttributes(sddl) if sddl is not None else None
    try:
        handle = k32.CreateMutexW(None if sa is None else sa.pointer, False, name)
        error = ctypes.get_last_error()
    finally:
        if sa is not None:
            sa.close()
    if not handle:
        if error == ERROR_ACCESS_DENIED:
            return None, True
        raise ctypes.WinError(error)
    if error == ERROR_ALREADY_EXISTS:
        k32.CloseHandle(handle)
        return None, True
    return handle, False


def mutex_held(name: str) -> bool:
    """Whether a process holds the named mutex `name` now (OpenMutexW for SYNCHRONIZE); one whose access is denied is
    held (control.player.running's way). False off Windows."""
    if sys.platform != "win32":
        return False
    k32 = _k32()
    handle = k32.OpenMutexW(SYNCHRONIZE, False, name)
    if handle:
        k32.CloseHandle(handle)
        return True
    return ctypes.get_last_error() == ERROR_ACCESS_DENIED


def mutex_security(name: str) -> str:
    """The DACL and label of the named mutex `name` as SDDL (`security_of`, the mutex opened for READ_CONTROL: `ctl
    check`'s); OSError if it can't be opened (none of that name, or this process denied it)."""
    k32 = _k32()
    handle = k32.OpenMutexW(READ_CONTROL | SYNCHRONIZE, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return security_of(handle)
    finally:
        k32.CloseHandle(handle)


# --- the agent --------------------------------------------------------------------------------------------------

def agent_running() -> bool:
    """Whether the agent runs (`python -m gamelab run`: it holds AGENT_MUTEX, looked up as this is called)."""
    return mutex_held(AGENT_MUTEX)


def agent_child(marker: str | os.PathLike | None = None) -> bool:
    """Whether this process is one of the agent's children: AGENT_CHILD_ENV in its environment is the pid of the agent
    the crash marker `marker` names (None: MARKER, lab/session.json; a caller that has gamelab.paths passes
    paths.SESSION). False without it, or with a marker that can't be read or names another agent."""
    child_of = os.environ.get(AGENT_CHILD_ENV)
    if not child_of:
        return False
    try:
        record = json.loads(Path(MARKER if marker is None else marker).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    pid = record.get("pid") if isinstance(record, dict) else None
    return isinstance(pid, int) and child_of == str(pid)
