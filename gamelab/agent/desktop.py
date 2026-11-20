"""What the desktop tells the agent (the plan's S1, [AGT] 3, 11): a hidden window of its own on the agent-desktop thread
(`SessionWatch.run`) that Windows sends the session's end to (WM_QUERYENDSESSION, answered yes; WM_ENDSESSION, in which
the agent's fast shutdown runs: it gets about 5 s), the screen locked and unlocked (WTS session notifications) and the
display going off and on (the console display state's power setting). A session end calls `end()`; the rest are told
to `notice(SessionEvent)` (the controller's, which says them: the Supervisor looks at the desktop itself every tick).
With a `foreground` to tell, each change of the foreground window too, by its title (Windows' EVENT_SYSTEM_FOREGROUND,
through a read-only WinEvent hook on the same thread, out of context: nothing injected, nothing sent; the owner's answer
2 of 2026-11-19: the game sent behind while she hunts, agent.session.FrontWatch), and where it is as the hook is set.
The window is never shown; WM_CLOSE (`close`, from the agent's shutdown) ends the thread's loop.
"""

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass

WM_DESTROY, WM_CLOSE, WM_QUERYENDSESSION, WM_ENDSESSION = 0x0002, 0x0010, 0x0011, 0x0016
WM_POWERBROADCAST, WM_WTSSESSION_CHANGE = 0x0218, 0x02B1
WTS_SESSION_LOCK, WTS_SESSION_UNLOCK = 0x7, 0x8
PBT_POWERSETTINGCHANGE = 0x8013
NOTIFY_FOR_THIS_SESSION = 0
DEVICE_NOTIFY_WINDOW_HANDLE = 0
DISPLAY_STATES = {0: "display off", 1: "display on", 2: "display dimmed"}
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
EVENT_SYSTEM_FOREGROUND = 0x0003  # SetWinEventHook: a window became the foreground window (the event's hwnd)
WINEVENT_OUTOFCONTEXT = 0x0000    # ... told on the hooking thread, through its message loop (no DLL injected anywhere)
WINEVENTPROC = ctypes.WINFUNCTYPE(None, wintypes.HANDLE, wintypes.DWORD, wintypes.HWND, wintypes.LONG, wintypes.LONG,
                                  wintypes.DWORD, wintypes.DWORD)


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]


# GUID_CONSOLE_DISPLAY_STATE {6FE69556-704A-47A0-8F24-C28D936FDA47}: the display off, on or dimmed
GUID_CONSOLE_DISPLAY_STATE = GUID(0x6FE69556, 0x704A, 0x47A0, (ctypes.c_ubyte * 8)(0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F,
                                                                                    0xDA, 0x47))


class POWERBROADCAST_SETTING(ctypes.Structure):
    _fields_ = [("PowerSetting", GUID), ("DataLength", wintypes.DWORD), ("Data", ctypes.c_ubyte * 1)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR)]


@dataclass(frozen=True)
class SessionEvent:
    """What the desktop did: "locked", "unlocked", "display off", "display on", "display dimmed" (a session's end goes
    to `end()`, not to `notice`)."""
    kind: str


def _user32():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    for name, res, args in (
            ("RegisterClassW", wintypes.ATOM, (ctypes.POINTER(WNDCLASSW),)),
            ("UnregisterClassW", wintypes.BOOL, (wintypes.LPCWSTR, wintypes.HINSTANCE)),
            ("CreateWindowExW", wintypes.HWND, (wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                                wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p)),
            ("DestroyWindow", wintypes.BOOL, (wintypes.HWND,)),
            ("DefWindowProcW", LRESULT, (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)),
            ("GetMessageW", wintypes.BOOL, (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT,
                                            wintypes.UINT)),
            ("TranslateMessage", wintypes.BOOL, (ctypes.POINTER(wintypes.MSG),)),
            ("DispatchMessageW", LRESULT, (ctypes.POINTER(wintypes.MSG),)),
            ("PostMessageW", wintypes.BOOL, (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)),
            ("PostQuitMessage", None, (ctypes.c_int,)),
            ("RegisterPowerSettingNotification", wintypes.HANDLE, (wintypes.HANDLE, ctypes.POINTER(GUID),
                                                                   wintypes.DWORD)),
            ("UnregisterPowerSettingNotification", wintypes.BOOL, (wintypes.HANDLE,)),
            ("SetWinEventHook", wintypes.HANDLE, (wintypes.DWORD, wintypes.DWORD, wintypes.HMODULE, WINEVENTPROC,
                                                  wintypes.DWORD, wintypes.DWORD, wintypes.DWORD)),
            ("UnhookWinEvent", wintypes.BOOL, (wintypes.HANDLE,)),
            ("GetForegroundWindow", wintypes.HWND, ()),
            ("GetWindowTextLengthW", ctypes.c_int, (wintypes.HWND,)),
            ("GetWindowTextW", ctypes.c_int, (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int))):
        fn = getattr(user32, name)
        fn.restype, fn.argtypes = res, args
    return user32


def _wtsapi32():
    wts = ctypes.WinDLL("wtsapi32", use_last_error=True)
    wts.WTSRegisterSessionNotification.restype = wintypes.BOOL
    wts.WTSRegisterSessionNotification.argtypes = (wintypes.HWND, wintypes.DWORD)
    wts.WTSUnRegisterSessionNotification.restype = wintypes.BOOL
    wts.WTSUnRegisterSessionNotification.argtypes = (wintypes.HWND,)
    return wts


class SessionWatch:
    """The agent's hidden window (see the top): `notice(event)` told of a lock, an unlock and the display's changes,
    `end()` run inside WM_ENDSESSION (the agent's fast shutdown), `log` its lines, `foreground(title)` (None: none)
    told of each change of the foreground window by its title (None: one that couldn't be read). `run` on the
    agent-desktop thread until `close`."""

    def __init__(self, notice: Callable[[SessionEvent], None], end: Callable[[], None],
                 log: Callable[[str], None] = print, foreground: Callable[[str | None], None] | None = None):
        self.notice, self.end, self.log, self.foreground = notice, end, log, foreground
        self.hwnd = None
        self.ready = threading.Event()  # its window made (or not: `hwnd` None), `close` may be asked
        self._closing = False
        self._proc = WNDPROC(self._wndproc)  # (kept: Windows calls it for as long as the window lives)
        self._on_event = WINEVENTPROC(self._event)  # (kept: Windows calls it for as long as the hook lives)
        self._read_said = False  # (a foreground's title not read: said once)
        self._told_said = False  # (its teller failing: said once)

    def run(self) -> None:
        """The window made, the notifications asked for, and its messages handled until WM_CLOSE."""
        user32 = self._user32 = _user32()
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.restype, k32.GetModuleHandleW.argtypes = wintypes.HMODULE, (wintypes.LPCWSTR,)
        hinstance = k32.GetModuleHandleW(None)
        name = f"gamelab-agent-desktop-{id(self)}"
        wc = WNDCLASSW(lpfnWndProc=self._proc, hInstance=hinstance, lpszClassName=name)
        power = None
        wts = None
        hook = None
        try:
            if not user32.RegisterClassW(ctypes.byref(wc)):
                raise ctypes.WinError(ctypes.get_last_error())
            hwnd = user32.CreateWindowExW(0, name, "gamelab agent", 0, 0, 0, 0, 0, None, None, hinstance, None)
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            self.hwnd = hwnd
            self.ready.set()
            if self._closing:  # (closed before its window was made)
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            wts = _wtsapi32()
            if not wts.WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION):
                self.log("agent: the screen's lock and unlock won't be told (WTSRegisterSessionNotification failed)")
                wts = None
            power = user32.RegisterPowerSettingNotification(hwnd, ctypes.byref(GUID_CONSOLE_DISPLAY_STATE),
                                                            DEVICE_NOTIFY_WINDOW_HANDLE)
            if self.foreground is not None:
                hook = user32.SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, None, self._on_event,
                                              0, 0, WINEVENT_OUTOFCONTEXT)
                if not hook:
                    self.log("agent: the foreground's changes won't be told (SetWinEventHook failed): a hunt never "
                             "brings the game back to the front (she stands still till it's back), and isn't ended for "
                             "the game sent behind")
                else:  # (where it is now, as the hook is set: Windows tells only changes)
                    self._event(hook, EVENT_SYSTEM_FOREGROUND, user32.GetForegroundWindow(), 0, 0, 0, 0)
            msg = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            self.ready.set()
            if hook:
                user32.UnhookWinEvent(hook)
            if power:
                user32.UnregisterPowerSettingNotification(power)
            if wts is not None and self.hwnd:
                wts.WTSUnRegisterSessionNotification(self.hwnd)
            self.hwnd = None
            user32.UnregisterClassW(name, hinstance)

    def close(self) -> None:
        """Its window closed (WM_CLOSE, posted: from any thread), so `run` returns."""
        self._closing = True
        hwnd = self.hwnd
        if hwnd:
            self._user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)

    def title_of(self, hwnd) -> str:
        """A window's title ("" for none, or no window)."""
        if not hwnd:
            return ""
        user32 = self._user32
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(max(n, 0) + 1)
        user32.GetWindowTextW(hwnd, buf, len(buf))
        return buf.value

    def _event(self, hook, event, hwnd, obj, child, thread, ms) -> None:
        """(Windows', on this thread: EVENT_SYSTEM_FOREGROUND) The window now in front told by its title
        (`foreground`); one whose title can't be read told as not known (None). What fails is said once and goes no
        further (nothing may cross into Windows)."""
        if event != EVENT_SYSTEM_FOREGROUND or self.foreground is None:
            return
        try:
            title = self.title_of(hwnd)
        except Exception as e:
            title = None
            if not self._read_said:
                self._read_said = True
                self.log(f"agent: a foreground's change not read ({type(e).__name__}: {e}): told as not known")
        try:
            self.foreground(title)
        except Exception as e:
            if not self._told_said:
                self._told_said = True
                self.log(f"agent: a foreground's change not told ({type(e).__name__}: {e})")

    def _wndproc(self, hwnd, msg, wparam, lparam) -> int:
        try:
            handled = self.handle(msg, wparam, lparam)
        except Exception as e:  # (an exception can't cross into Windows: said, and the default done)
            self.log(f"agent: the desktop's message {msg:#x} not handled ({type(e).__name__}: {e})")
            handled = None
        if msg == WM_CLOSE:
            self._user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            self._user32.PostQuitMessage(0)
            return 0
        if handled is not None:
            return handled
        return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def handle(self, msg: int, wparam: int, lparam: int) -> int | None:
        """One message (see the top): what to answer Windows (None: the default's)."""
        if msg == WM_QUERYENDSESSION:
            return 1  # (yes: the agent stops itself in WM_ENDSESSION)
        if msg == WM_ENDSESSION:
            if wparam:
                self.log("agent: Windows' session is ending")
                self.end()
            return 0
        if msg == WM_WTSSESSION_CHANGE and wparam in (WTS_SESSION_LOCK, WTS_SESSION_UNLOCK):
            self.notice(SessionEvent("locked" if wparam == WTS_SESSION_LOCK else "unlocked"))
            return 0
        if msg == WM_POWERBROADCAST and wparam == PBT_POWERSETTINGCHANGE and lparam:
            setting = POWERBROADCAST_SETTING.from_address(lparam)
            if bytes(setting.PowerSetting) == bytes(GUID_CONSOLE_DISPLAY_STATE) and setting.DataLength >= 1:
                state = ctypes.c_uint32.from_address(lparam + POWERBROADCAST_SETTING.Data.offset).value \
                    if setting.DataLength >= 4 else setting.Data[0]
                self.notice(SessionEvent(DISPLAY_STATES.get(state, f"display state {state}")))
            return 1
        return None
