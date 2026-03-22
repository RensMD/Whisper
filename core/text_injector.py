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
user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
user32.GetParent.argtypes = [ctypes.wintypes.HWND]
user32.GetParent.restype = ctypes.wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [
    ctypes.wintypes.HWND,
    ctypes.POINTER(ctypes.wintypes.DWORD),
]
user32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD
user32.GetGUIThreadInfo.argtypes = [ctypes.wintypes.DWORD, ctypes.c_void_p]
user32.GetGUIThreadInfo.restype = ctypes.wintypes.BOOL
user32.SendMessageW.argtypes = [
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.c_void_p,
    ctypes.c_void_p,
]
user32.SendMessageW.restype = ctypes.c_ssize_t
user32.SendMessageTimeoutW.argtypes = [
    ctypes.wintypes.HWND,
    ctypes.wintypes.UINT,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
    ctypes.wintypes.UINT,
    ctypes.wintypes.UINT,
    ctypes.c_void_p,
]
user32.SendMessageTimeoutW.restype = ctypes.wintypes.LPARAM
user32.GetAsyncKeyState.argtypes = [ctypes.wintypes.INT]
user32.GetAsyncKeyState.restype = ctypes.wintypes.SHORT

# Clipboard
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

# Messages
WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E
WM_COPY = 0x0301
SMTO_ABORTIFHUNG = 0x0002
EM_GETSEL = 0x00B0

# SendInput
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_C = 0x43
VK_V = 0x56
VK_X = 0x58
VK_Z = 0x5A
VK_INSERT = 0x2D
VK_LWIN = 0x5B
VK_RWIN = 0x5C

# Terminal detection
TERMINAL_CLASSES = {
    "CASCADIA_HOSTING_WINDOW_CLASS",  # Windows Terminal
    "ConsoleWindowClass",              # cmd.exe / legacy console
    "mintty",                          # Git Bash / MinTTY / MSYS2
    "VirtualConsoleClass",             # ConEmu
    "TTYGUI",                          # PuTTY
}


class GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("flags", ctypes.wintypes.DWORD),
        ("hwndActive", ctypes.wintypes.HWND),
        ("hwndFocus", ctypes.wintypes.HWND),
        ("hwndCapture", ctypes.wintypes.HWND),
        ("hwndMenuOwner", ctypes.wintypes.HWND),
        ("hwndMoveSize", ctypes.wintypes.HWND),
        ("hwndCaret", ctypes.wintypes.HWND),
        ("rcCaret", ctypes.wintypes.RECT),
    ]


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

    COPY_POLL_INTERVAL = 0.02
    COPY_TIMEOUT = 0.4
    COPY_MESSAGE_TIMEOUT_MS = 120
    MODIFIER_RELEASE_TIMEOUT = 0.5
    MODIFIER_RELEASE_POLL_INTERVAL = 0.01

    def try_capture_selection_immediate(self) -> str | None:
        """Best-effort selection snapshot without synthesizing keyboard input."""
        direct = self._capture_selection_via_native()
        if direct is not None:
            return direct
        return self._capture_with_clipboard_guard(self._copy_selection_via_message)

    def capture_selection_after_release(self) -> str | None:
        """Fallback selection snapshot after hotkey modifiers are released."""
        if not self._wait_for_modifier_release():
            return None
        direct = self._capture_selection_via_native()
        if direct is not None:
            return direct
        return self._capture_with_clipboard_guard(self._copy_selection_via_keyboard)

    def retry_capture_selection(self) -> str | None:
        """Retry selection capture from a background thread after key release."""
        time.sleep(0.05)
        if not self._wait_for_modifier_release():
            return None
        direct = self._capture_selection_via_native()
        if direct is not None:
            return direct
        return self._capture_with_clipboard_guard(self._copy_selection_via_keyboard)

    def has_selection(self) -> bool:
        return self._has_native_selection()

    def has_selection_after_release(self) -> bool:
        if not self._wait_for_modifier_release():
            return False
        return self._has_native_selection()

    def retry_has_selection(self) -> bool:
        time.sleep(0.05)
        if not self._wait_for_modifier_release():
            return False
        return self._has_native_selection()

    def _capture_with_clipboard_guard(self, capture_action) -> str | None:
        saved = self._get_clipboard()
        marker = f"__whisper_selection__{time.time_ns()}__"
        self._set_clipboard(marker)
        time.sleep(0.03)
        copied = capture_action(marker)
        if saved is not None:
            self._set_clipboard(saved)
        else:
            self._clear_clipboard()

        if not copied:
            return None
        copied = copied.strip()
        return copied or None

    def _capture_selection_via_native(self) -> str | None:
        for hwnd in self._iter_copy_targets():
            text = self._get_native_selection_text(hwnd)
            if text is not None:
                return text
        return None

    def _has_native_selection(self) -> bool:
        for hwnd in self._iter_copy_targets():
            if self._get_native_selection_range(hwnd) is not None:
                return True
        return False

    def send_undo(self, delay: float = 0.0) -> None:
        if delay > 0:
            time.sleep(delay)
        self._send_keys(VK_CONTROL, VK_Z)

    def set_ready_text(self, text: str) -> None:
        self._set_clipboard(text)

    def undo_and_replace(self, text: str, keep_on_clipboard: bool = False) -> None:
        """Ctrl+Z to undo previous paste, then inject replacement text."""
        time.sleep(0.25)  # let focus return to target window after dialog hides
        self.send_undo()
        time.sleep(0.15)
        self.inject(text, keep_on_clipboard=keep_on_clipboard)

    def cut_selection_if_present(self) -> str | None:
        """Cut the current selection and return its text, or None if no selection exists."""
        if self._is_terminal_focused():
            return None

        saved = self._get_clipboard()
        marker = f"__whisper_cut__{time.time_ns()}__"
        self._set_clipboard(marker)
        time.sleep(0.03)
        self._send_keys(VK_CONTROL, VK_X)
        cut_text = self._wait_for_clipboard_change(marker, timeout=0.12)
        if saved is not None:
            self._set_clipboard(saved)
        else:
            self._clear_clipboard()
        return cut_text

    def replace_selection_if_present(
        self, text: str, keep_on_clipboard: bool = False
    ) -> bool:
        """Replace the current OS selection if one exists, without using prior capture."""
        if self.cut_selection_if_present() is None:
            return False
        self.inject(text, keep_on_clipboard=keep_on_clipboard)
        return True

    def inject(self, text: str, keep_on_clipboard: bool = False) -> None:
        saved = self._get_clipboard()
        self._set_clipboard(text)
        time.sleep(0.05)
        if self._is_terminal_focused():
            self._send_keys(VK_SHIFT, VK_INSERT)
        else:
            self._send_keys(VK_CONTROL, VK_V)
        time.sleep(0.15)
        if keep_on_clipboard:
            return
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

    def _wait_for_clipboard_change(
        self, marker: str, timeout: float | None = None
    ) -> str | None:
        deadline = time.time() + (timeout or self.COPY_TIMEOUT)
        while time.time() < deadline:
            current = self._get_clipboard()
            if current is not None and current != marker:
                return current
            time.sleep(self.COPY_POLL_INTERVAL)
        return None

    def _copy_selection_via_message(self, marker: str) -> str | None:
        for hwnd in self._iter_copy_targets():
            self._send_copy_message(hwnd)
            copied = self._wait_for_clipboard_change(marker, timeout=0.12)
            if copied is not None:
                return copied
        return None

    def _copy_selection_via_keyboard(self, marker: str) -> str | None:
        if self._is_terminal_focused():
            self._send_keys(VK_CONTROL, VK_SHIFT, VK_C)
        else:
            self._send_keys(VK_CONTROL, VK_C)
        return self._wait_for_clipboard_change(marker)

    def _get_native_selection_text(self, hwnd: int) -> str | None:
        selection = self._get_native_selection_range(hwnd)
        if selection is None:
            return None
        start, end = selection
        full_text = self._get_window_text(hwnd)
        if full_text is None:
            return None
        if start >= len(full_text):
            return None
        selected = full_text[start : min(end, len(full_text))].strip()
        return selected or None

    def _get_native_selection_range(self, hwnd: int) -> tuple[int, int] | None:
        if not hwnd:
            return None
        start = ctypes.wintypes.DWORD()
        end = ctypes.wintypes.DWORD()
        try:
            user32.SendMessageW(hwnd, EM_GETSEL, ctypes.byref(start), ctypes.byref(end))
        except (OSError, ctypes.ArgumentError):
            return None
        if end.value <= start.value:
            return None
        return int(start.value), int(end.value)

    def _get_window_text(self, hwnd: int) -> str | None:
        if not hwnd:
            return None
        try:
            length = int(user32.SendMessageW(hwnd, WM_GETTEXTLENGTH, 0, 0))
        except (OSError, ctypes.ArgumentError, ValueError):
            return None
        if length <= 0:
            return None
        buffer = ctypes.create_unicode_buffer(length + 1)
        try:
            copied = int(user32.SendMessageW(hwnd, WM_GETTEXT, length + 1, buffer))
        except (OSError, ctypes.ArgumentError, ValueError):
            return None
        if copied <= 0:
            return None
        return buffer.value

    def _iter_copy_targets(self):
        seen: set[int] = set()

        focus = self._get_focused_window()
        hwnd = focus
        while hwnd:
            value = int(hwnd)
            if value not in seen:
                seen.add(value)
                yield hwnd
            hwnd = user32.GetParent(hwnd)

        foreground = user32.GetForegroundWindow()
        if foreground:
            value = int(foreground)
            if value not in seen:
                yield foreground

    def _get_focused_window(self) -> int:
        foreground = user32.GetForegroundWindow()
        if not foreground:
            return 0

        thread_id = user32.GetWindowThreadProcessId(foreground, None)
        if not thread_id:
            return foreground

        info = GUITHREADINFO(cbSize=ctypes.sizeof(GUITHREADINFO))
        if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            return foreground
        return info.hwndFocus or info.hwndActive or foreground

    def _send_copy_message(self, hwnd: int) -> None:
        if not hwnd:
            return
        user32.SendMessageTimeoutW(
            hwnd,
            WM_COPY,
            0,
            0,
            SMTO_ABORTIFHUNG,
            self.COPY_MESSAGE_TIMEOUT_MS,
            None,
        )

    def _wait_for_modifier_release(self) -> bool:
        deadline = time.time() + self.MODIFIER_RELEASE_TIMEOUT
        modifier_keys = (VK_CONTROL, VK_SHIFT, VK_LWIN, VK_RWIN)
        while time.time() < deadline:
            if not any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in modifier_keys):
                return True
            time.sleep(self.MODIFIER_RELEASE_POLL_INTERVAL)
        return False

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
