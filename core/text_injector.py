import ctypes
import ctypes.wintypes
import time

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# Set correct return types for 64-bit pointer safety
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalAlloc.restype = ctypes.c_void_p
kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
user32.GetClipboardData.restype = ctypes.c_void_p
user32.SetClipboardData.argtypes = [ctypes.wintypes.UINT, ctypes.c_void_p]

# Clipboard
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

# SendInput
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_V = 0x56
VK_Z = 0x5A
VK_INSERT = 0x2D

# Terminal detection
TERMINAL_CLASSES = {
    "CASCADIA_HOSTING_WINDOW_CLASS",  # Windows Terminal
    "ConsoleWindowClass",              # cmd.exe / legacy console
    "mintty",                          # Git Bash / MinTTY / MSYS2
    "VirtualConsoleClass",             # ConEmu
    "TTYGUI",                          # PuTTY
}


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.wintypes.WORD),
        ("wScan", ctypes.wintypes.WORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.wintypes.DWORD), ("union", _INPUT_UNION)]


class TextInjector:
    """Paste text into the focused window via clipboard + SendInput."""

    def undo_and_replace(self, text: str) -> None:
        """Ctrl+Z to undo previous paste, then inject replacement text."""
        time.sleep(0.25)  # let focus return to target window after dialog hides
        self._send_keys(VK_CONTROL, VK_Z)
        time.sleep(0.15)
        self.inject(text)

    def inject(self, text: str) -> None:
        saved = self._get_clipboard()
        self._set_clipboard(text)
        time.sleep(0.05)
        if self._is_terminal_focused():
            self._send_keys(VK_SHIFT, VK_INSERT)
        else:
            self._send_keys(VK_CONTROL, VK_V)
        time.sleep(0.15)
        if saved is not None:
            self._set_clipboard(saved)
        else:
            self._clear_clipboard()

    # -- clipboard --

    def _get_clipboard(self) -> str | None:
        if not user32.OpenClipboard(0):
            return None
        try:
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                return ctypes.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()

    def _set_clipboard(self, text: str) -> None:
        if not user32.OpenClipboard(0):
            return
        try:
            user32.EmptyClipboard()
            data = text.encode("utf-16-le") + b"\x00\x00"
            h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            if not h:
                return
            ptr = kernel32.GlobalLock(h)
            if not ptr:
                kernel32.GlobalFree(h)
                return
            ctypes.memmove(ptr, data, len(data))
            kernel32.GlobalUnlock(h)
            user32.SetClipboardData(CF_UNICODETEXT, h)
        finally:
            user32.CloseClipboard()

    def _clear_clipboard(self) -> None:
        if user32.OpenClipboard(0):
            user32.EmptyClipboard()
            user32.CloseClipboard()

    # -- keyboard simulation --

    @staticmethod
    def _make_input(vk: int, up: bool = False) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki.wVk = vk
        inp.union.ki.dwFlags = KEYEVENTF_KEYUP if up else 0
        return inp

    def _send_keys(self, *vk_codes: int) -> None:
        inputs = []
        for vk in vk_codes:
            inputs.append(self._make_input(vk, up=False))
        for vk in reversed(vk_codes):
            inputs.append(self._make_input(vk, up=True))
        arr = (INPUT * len(inputs))(*inputs)
        user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    # -- terminal detection --

    @staticmethod
    def _is_terminal_focused() -> bool:
        hwnd = user32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, buf, 256)
        return buf.value in TERMINAL_CLASSES
