from main import (
    apply_injected_text,
    PendingResult,
    SessionSnapshot,
    complete_late_selection_capture,
    format_text_for_injection,
    prepare_session_snapshot,
    resolve_edit_target,
    retry_selection_capture_for_editing,
    take_live_selection_for_correction,
    should_replace_previous_output,
    transcription_prompt_for_session,
)
from core.text_injector import TextInjector


class _SpyInjector(TextInjector):
    def __init__(self, native_result: str | None = None):
        self.calls: list[object] = []
        self.native_result = native_result

    def _capture_selection_via_native(self) -> str | None:
        self.calls.append("native")
        return self.native_result

    def _capture_with_clipboard_guard(self, capture_action):
        self.calls.append(("guard", capture_action.__name__))
        return capture_action("marker")

    def _copy_selection_via_message(self, marker: str) -> str | None:
        self.calls.append(("message", marker))
        return "selected now"

    def _copy_selection_via_keyboard(self, marker: str) -> str | None:
        self.calls.append(("keyboard", marker))
        return "selected later"

    def _wait_for_modifier_release(self) -> None:
        self.calls.append("wait")
        return True


class _RetrySpyInjector:
    def __init__(self, result: str | None, selection_present: bool = False):
        self.calls = 0
        self.result = result
        self.selection_present = selection_present
        self.selection_checks = 0

    def retry_capture_selection(self) -> str | None:
        self.calls += 1
        return self.result

    def retry_has_selection(self) -> bool:
        self.selection_checks += 1
        return self.selection_present


class _ApplySpyInjector:
    def __init__(self, selection_replaced: bool = False):
        self.selection_replaced = selection_replaced
        self.calls: list[tuple[str, str]] = []

    def replace_selection_if_present(
        self, text: str, keep_on_clipboard: bool = False
    ) -> bool:
        self.calls.append(("replace_selection_if_present", text))
        return self.selection_replaced

    def undo_and_replace(self, text: str, keep_on_clipboard: bool = False) -> None:
        self.calls.append(("undo_and_replace", text))

    def inject(self, text: str, keep_on_clipboard: bool = False) -> None:
        self.calls.append(("inject", text))


class _CutSpyInjector:
    def __init__(self, cut_text: str | None):
        self.cut_text = cut_text
        self.calls = 0

    def cut_selection_if_present(self) -> str | None:
        self.calls += 1
        return self.cut_text


class TestSelectionCaptureFlow:
    def test_normal_session_uses_immediate_selection_for_transcription_context(self):
        session = prepare_session_snapshot(
            "normal",
            10.0,
            "Acme Roadrunner",
            captured_at=25.0,
            capture_stage="immediate",
        )

        assert session.selection_capture_stage == "immediate"
        assert session.late_capture_pending is False
        assert transcription_prompt_for_session(session) == "Acme Roadrunner"

    def test_normal_session_falls_back_to_late_selection_capture(self):
        session = prepare_session_snapshot(
            "normal",
            10.0,
            "",
            captured_at=25.0,
            capture_stage="immediate",
        )

        assert session.selection_capture_stage == "none"
        assert session.late_capture_pending is True
        assert transcription_prompt_for_session(session) == ""

        complete_late_selection_capture(session, "Late selection", captured_at=40.0)

        assert session.selection_text == "Late selection"
        assert session.selection_capture_stage == "late"
        assert session.late_capture_pending is False
        assert transcription_prompt_for_session(session) == ""

    def test_correction_prefers_selection_over_pending_result(self):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
            selection_text="fresh selection",
            selection_captured_at=50.0,
            selection_capture_stage="late",
        )
        pending = PendingResult(text="clipboard result", updated_at=100.0)

        assert resolve_edit_target(session, pending, "older last text") == (
            "fresh selection",
            "selection",
        )

    def test_spoken_correction_prefers_selection_over_pending_result(self):
        session = SessionSnapshot(
            requested_mode="normal",
            active_mode="normal",
            selection_text="selected paragraph",
            selection_captured_at=50.0,
            selection_capture_stage="late",
        )
        pending = PendingResult(text="clipboard result", updated_at=100.0)

        assert resolve_edit_target(
            session,
            pending,
            "older last text",
            prefer_selection=True,
        ) == ("selected paragraph", "selection")

    def test_redictate_does_not_reuse_selection_as_transcription_context(self):
        session = prepare_session_snapshot(
            "redictate",
            10.0,
            "Old selected text",
            captured_at=25.0,
            capture_stage="immediate",
        )
        session.active_mode = "redictate"

        assert session.late_capture_pending is False
        assert transcription_prompt_for_session(session) == ""

    def test_redictate_without_immediate_selection_falls_back_to_late_capture(self):
        session = prepare_session_snapshot(
            "redictate",
            10.0,
            "",
            captured_at=25.0,
            capture_stage="immediate",
        )

        assert session.selection_capture_stage == "none"
        assert session.late_capture_pending is True
        assert transcription_prompt_for_session(session) == ""

    def test_redictate_replaces_last_dictation_output(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        assert should_replace_previous_output(session, pending, "") is True

    def test_redictate_replaces_full_output_after_correction(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )

        assert (
            should_replace_previous_output(
                session,
                PendingResult(text="fully corrected output", updated_at=100.0),
                "original output",
            )
            is True
        )

    def test_redictate_with_selection_replaces_selection_not_previous_output(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
            selection_text="selected text to replace",
            selection_present=True,
            selection_captured_at=200.0,
            selection_capture_stage="immediate",
        )

        assert (
            should_replace_previous_output(
                session,
                PendingResult(text="previous app output", updated_at=100.0),
                "older output",
            )
            is False
        )

    def test_redictate_does_not_replace_when_no_app_output_exists(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )

        assert should_replace_previous_output(session, None, "") is False

    def test_sentence_ending_text_gets_single_trailing_space_for_injection(self):
        assert format_text_for_injection("Hello world.") == "Hello world. "

    def test_existing_trailing_space_is_not_duplicated(self):
        assert format_text_for_injection("Hello world. ") == "Hello world. "

    def test_newline_text_is_not_changed_for_injection(self):
        assert format_text_for_injection("\n") == "\n"

    def test_retry_is_attempted_for_correction_when_selection_is_empty(self, monkeypatch):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
        )
        injector = _RetrySpyInjector("selected replacement")
        monkeypatch.setattr("main.time.time", lambda: 123.0)

        retry_selection_capture_for_editing(session, injector)

        assert injector.calls == 1
        assert injector.selection_checks == 0
        assert session.selection_text == "selected replacement"
        assert session.selection_present is True
        assert session.selection_captured_at == 123.0
        assert session.selection_capture_stage == "retry"

    def test_retry_is_attempted_for_redictate_when_selection_is_empty(self, monkeypatch):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        injector = _RetrySpyInjector("selected replacement")
        monkeypatch.setattr("main.time.time", lambda: 456.0)

        retry_selection_capture_for_editing(session, injector)

        assert injector.calls == 1
        assert injector.selection_checks == 0
        assert session.selection_text == "selected replacement"
        assert session.selection_present is True
        assert session.selection_captured_at == 456.0
        assert session.selection_capture_stage == "retry"

    def test_retry_is_not_attempted_for_normal_mode(self):
        session = SessionSnapshot(
            requested_mode="normal",
            active_mode="normal",
        )
        injector = _RetrySpyInjector("selected replacement")

        retry_selection_capture_for_editing(session, injector)

        assert injector.calls == 0
        assert injector.selection_checks == 0
        assert session.selection_text == ""
        assert session.selection_capture_stage == "none"

    def test_retry_success_changes_correction_path_to_selection(self):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
        )
        injector = _RetrySpyInjector("selected paragraph")
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        retry_selection_capture_for_editing(session, injector)

        assert resolve_edit_target(
            session,
            pending,
            "older last text",
            prefer_selection=True,
        ) == ("selected paragraph", "selection")

    def test_retry_success_changes_redictate_path_to_selection_replace(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        injector = _RetrySpyInjector("selected paragraph")
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        retry_selection_capture_for_editing(session, injector)

        assert should_replace_previous_output(session, pending, "older last text") is False

    def test_retry_detects_selection_presence_for_redictate_even_without_text(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        injector = _RetrySpyInjector(None, selection_present=True)
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        retry_selection_capture_for_editing(session, injector)

        assert injector.calls == 1
        assert injector.selection_checks == 1
        assert session.selection_text == ""
        assert session.selection_present is True
        assert should_replace_previous_output(session, pending, "older last text") is False

    def test_retry_failure_preserves_correction_fallback_to_pending_result(self):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
        )
        injector = _RetrySpyInjector(None)
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        retry_selection_capture_for_editing(session, injector)

        assert resolve_edit_target(
            session,
            pending,
            "older last text",
            prefer_selection=True,
        ) == ("last dictated output", "pending")
        assert injector.selection_checks == 1

    def test_retry_failure_preserves_redictate_fallback_to_previous_output(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        injector = _RetrySpyInjector(None)
        pending = PendingResult(text="last dictated output", updated_at=100.0)

        retry_selection_capture_for_editing(session, injector)

        assert should_replace_previous_output(session, pending, "older last text") is True
        assert injector.selection_checks == 1


class TestApplyInjectedText:
    def test_injects_directly_when_not_replacing_previous(self):
        injector = _ApplySpyInjector()

        path = apply_injected_text(injector, "new text", replace_previous=False)

        assert path == "inject"
        assert injector.calls == [("inject", "new text")]

    def test_redicte_like_selection_fallback_replaces_selection_before_undo(self):
        injector = _ApplySpyInjector(selection_replaced=True)

        path = apply_injected_text(
            injector,
            "new text",
            replace_previous=True,
            allow_selection_fallback=True,
        )

        assert path == "selection"
        assert injector.calls == [("replace_selection_if_present", "new text")]

    def test_redicte_like_selection_fallback_uses_previous_output_when_no_selection(self):
        injector = _ApplySpyInjector(selection_replaced=False)

        path = apply_injected_text(
            injector,
            "new text",
            replace_previous=True,
            allow_selection_fallback=True,
        )

        assert path == "previous"
        assert injector.calls == [
            ("replace_selection_if_present", "new text"),
            ("undo_and_replace", "new text"),
        ]

    def test_replace_previous_without_selection_fallback_uses_undo_directly(self):
        injector = _ApplySpyInjector(selection_replaced=True)

        path = apply_injected_text(
            injector,
            "new text",
            replace_previous=True,
            allow_selection_fallback=False,
        )

        assert path == "previous"
        assert injector.calls == [("undo_and_replace", "new text")]


class TestTakeLiveSelectionForCorrection:
    def test_live_correction_selection_populates_session(self, monkeypatch):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
        )
        injector = _CutSpyInjector("Selected sentence")
        monkeypatch.setattr("main.time.time", lambda: 789.0)

        live_text, taken = take_live_selection_for_correction(session, injector)

        assert taken is True
        assert live_text == "Selected sentence"
        assert injector.calls == 1
        assert session.selection_text == "Selected sentence"
        assert session.selection_present is True
        assert session.selection_captured_at == 789.0
        assert session.selection_capture_stage == "live"

    def test_live_correction_selection_is_not_taken_for_other_modes(self):
        session = SessionSnapshot(
            requested_mode="redictate",
            active_mode="redictate",
        )
        injector = _CutSpyInjector("Selected sentence")

        live_text, taken = take_live_selection_for_correction(session, injector)

        assert taken is False
        assert live_text is None
        assert injector.calls == 0

    def test_live_correction_selection_preserves_existing_capture(self):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
            selection_text="already captured",
            selection_present=True,
        )
        injector = _CutSpyInjector("Selected sentence")

        live_text, taken = take_live_selection_for_correction(session, injector)

        assert taken is False
        assert live_text is None
        assert injector.calls == 0
        assert session.selection_text == "already captured"

    def test_live_correction_selection_handles_missing_selection(self):
        session = SessionSnapshot(
            requested_mode="correction",
            active_mode="correction",
        )
        injector = _CutSpyInjector(None)

        live_text, taken = take_live_selection_for_correction(session, injector)

        assert taken is False
        assert live_text is None
        assert injector.calls == 1
        assert session.selection_text == ""
        assert session.selection_capture_stage == "none"


class TestTextInjectorCaptureStrategies:
    def test_immediate_capture_uses_message_path(self):
        injector = _SpyInjector()

        assert injector.try_capture_selection_immediate() == "selected now"
        assert injector.calls == [
            "native",
            ("guard", "_copy_selection_via_message"),
            ("message", "marker"),
        ]

    def test_immediate_capture_uses_native_path_when_available(self):
        injector = _SpyInjector(native_result="selected directly")

        assert injector.try_capture_selection_immediate() == "selected directly"
        assert injector.calls == ["native"]

    def test_late_capture_waits_for_modifier_release_before_keyboard_copy(self):
        injector = _SpyInjector()

        assert injector.capture_selection_after_release() == "selected later"
        assert injector.calls == [
            "wait",
            "native",
            ("guard", "_copy_selection_via_keyboard"),
            ("keyboard", "marker"),
        ]

    def test_retry_capture_waits_before_keyboard_copy(self, monkeypatch):
        injector = _SpyInjector()
        sleeps: list[float] = []
        monkeypatch.setattr("core.text_injector.time.sleep", sleeps.append)

        assert injector.retry_capture_selection() == "selected later"
        assert injector.calls == [
            "wait",
            "native",
            ("guard", "_copy_selection_via_keyboard"),
            ("keyboard", "marker"),
        ]
        assert sleeps == [0.05]


class TestTextInjectorSelectionReplacement:
    def test_cut_selection_if_present_restores_clipboard_when_no_selection(self, monkeypatch):
        injector = TextInjector()
        clipboard_history: list[str] = []
        monkeypatch.setattr(injector, "_is_terminal_focused", lambda: False)
        monkeypatch.setattr(injector, "_get_clipboard", lambda: "saved clipboard")
        monkeypatch.setattr(injector, "_set_clipboard", clipboard_history.append)
        monkeypatch.setattr(injector, "_clear_clipboard", lambda: clipboard_history.append("<clear>"))
        monkeypatch.setattr(injector, "_send_keys", lambda *keys: None)
        monkeypatch.setattr(injector, "_wait_for_clipboard_change", lambda marker, timeout=None: None)
        monkeypatch.setattr("core.text_injector.time.sleep", lambda _: None)

        cut_text = injector.cut_selection_if_present()

        assert cut_text is None
        assert clipboard_history == [
            clipboard_history[0],
            "saved clipboard",
        ]

    def test_cut_selection_if_present_returns_cut_text(self, monkeypatch):
        injector = TextInjector()
        clipboard_history: list[str] = []
        sent_keys: list[tuple[int, ...]] = []
        monkeypatch.setattr(injector, "_is_terminal_focused", lambda: False)
        monkeypatch.setattr(injector, "_get_clipboard", lambda: "saved clipboard")
        monkeypatch.setattr(injector, "_set_clipboard", clipboard_history.append)
        monkeypatch.setattr(injector, "_clear_clipboard", lambda: clipboard_history.append("<clear>"))
        monkeypatch.setattr(injector, "_send_keys", lambda *keys: sent_keys.append(keys))
        monkeypatch.setattr(
            injector,
            "_wait_for_clipboard_change",
            lambda marker, timeout=None: "selected text",
        )
        monkeypatch.setattr("core.text_injector.time.sleep", lambda _: None)

        cut_text = injector.cut_selection_if_present()

        assert cut_text == "selected text"
        assert clipboard_history == [
            clipboard_history[0],
            "saved clipboard",
        ]
        assert sent_keys == [(0x11, 0x58)]

    def test_replace_selection_if_present_restores_clipboard_when_no_selection(self, monkeypatch):
        injector = TextInjector()
        clipboard_history: list[str] = []
        monkeypatch.setattr(injector, "_is_terminal_focused", lambda: False)
        monkeypatch.setattr(injector, "_get_clipboard", lambda: "saved clipboard")
        monkeypatch.setattr(injector, "_set_clipboard", clipboard_history.append)
        monkeypatch.setattr(injector, "_clear_clipboard", lambda: clipboard_history.append("<clear>"))
        monkeypatch.setattr(injector, "_send_keys", lambda *keys: None)
        monkeypatch.setattr(injector, "_wait_for_clipboard_change", lambda marker, timeout=None: None)
        monkeypatch.setattr("core.text_injector.time.sleep", lambda _: None)

        replaced = injector.replace_selection_if_present("new text")

        assert replaced is False
        assert clipboard_history == [
            clipboard_history[0],
            "saved clipboard",
        ]

    def test_replace_selection_if_present_cuts_and_pastes_when_selection_exists(self, monkeypatch):
        injector = TextInjector()
        clipboard_history: list[str] = []
        sent_keys: list[tuple[int, ...]] = []
        monkeypatch.setattr(injector, "_is_terminal_focused", lambda: False)
        monkeypatch.setattr(injector, "_get_clipboard", lambda: "saved clipboard")
        monkeypatch.setattr(injector, "_set_clipboard", clipboard_history.append)
        monkeypatch.setattr(injector, "_clear_clipboard", lambda: clipboard_history.append("<clear>"))
        monkeypatch.setattr(injector, "_send_keys", lambda *keys: sent_keys.append(keys))
        monkeypatch.setattr(
            injector,
            "_wait_for_clipboard_change",
            lambda marker, timeout=None: "selected text",
        )
        monkeypatch.setattr("core.text_injector.time.sleep", lambda _: None)

        replaced = injector.replace_selection_if_present("new text", keep_on_clipboard=True)

        assert replaced is True
        assert clipboard_history[1:] == [
            "saved clipboard",
            "new text",
        ]
        assert sent_keys == [
            (0x11, 0x58),
            (0x11, 0x56),
        ]
