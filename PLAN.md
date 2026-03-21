# Whisper - Local Dictation App for Windows

## Context
Wispr Flow is a dictation app with great UX but costs too much for the user's usage level (~5hrs/week). We're building a focused alternative that replicates the core dictation experience using local Whisper for STT (free) and Gemini 2.5 Flash-Lite for text cleanup (~$0.07/month). Local LLM fallback for offline use.

## Architecture Overview

```
┌──────────────────────────────────────────────────┐
│                  Whisper App                      │
│                                                  │
│  Hotkey (keyboard lib)                           │
│    ├─ Hold ALT+Win → push-to-talk               │
│    └─ Double-tap ALT+Win → toggle mode           │
│                                                  │
│  Audio Pipeline                                  │
│    ├─ sounddevice (16kHz mono, WASAPI)            │
│    ├─ Silero VAD (CPU, real-time, 30ms chunks)    │
│    └─ faster-whisper large-v2 int8 (GPU, ~3GB)    │
│                                                  │
│  Text Pipeline                                   │
│    ├─ Gemini 2.5 Flash-Lite (cloud, ~550ms)       │
│    ├─ Local LLM fallback (offline: Qwen3-4B)      │
│    ├─ Custom vocabulary injection (JSON file)     │
│    └─ Clipboard + SendInput Ctrl+V               │
│                                                  │
│  UI (PyQt6)                                      │
│    ├─ Floating bubble (no-focus, always-on-top)   │
│    ├─ Audio level visualizer bars                 │
│    └─ System tray (settings, corrections, quit)   │
└──────────────────────────────────────────────────┘
```

**Processing flow (streaming pipeline for low latency):**

The key to near-instant output: **transcribe segments while the user is still speaking**.

1. User holds Ctrl+Win → bubble activates, mic stream starts
2. Audio streams through Silero VAD → bubble shows audio bars
3. VAD detects pause (end of phrase, ~600ms silence) → that segment is **immediately** sent to faster-whisper on GPU (~300ms) → raw text buffered
4. User continues speaking → next segment records while previous transcribes
5. User releases hotkey → last segment transcribed (~300ms)
6. All raw segments concatenated → Gemini 2.5 Flash-Lite cleanup (~550ms)
7. Save clipboard → paste cleaned text → restore clipboard
8. Correction bubble appears (auto if LLM flagged uncertain words, or on Ctrl+Win+Z / click)

**Estimated latency: ~0.6-0.9s from end of speech to text appearing.**
(Most transcription happens during speech; only the last segment + Gemini call add delay.)

```
Timeline (10s utterance with 2 natural pauses):

Speaking:  [---phrase 1---|--pause--|---phrase 2---|--pause--|--phrase 3--]
Whisper:                  [=300ms=]               [=300ms=]             [=300ms=]
Gemini:                                                                 [=550ms=]
                                                                                ^ text appears
                                                         Only ~0.85s after user stops speaking
```

## Key Technical Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| STT model | faster-whisper **large-v2** int8 | v3 has known Dutch regression; v2 is reliable for Dutch+English |
| LLM (primary) | Gemini 2.5 Flash-Lite | ~550ms, excellent Dutch+English, ~$0.07/month |
| LLM (offline fallback) | Qwen3-4B Q4_K_M local | For when there's no internet; fits in VRAM alongside Whisper |
| VRAM budget | ~3.1GB (Whisper only) or ~6.4GB (Whisper + local LLM fallback) | Cloud LLM frees up VRAM |
| Audio capture | sounddevice + WASAPI | Clean API, NumPy output, low latency |
| VAD | Silero VAD (built into faster-whisper) + standalone for live detection | Handles pauses gracefully |
| UI framework | PyQt6 | Native no-focus windows, system tray, GPU-accelerated painting |
| Text injection | Clipboard save/restore + SendInput Ctrl+V | Universal, handles Unicode/Dutch chars |
| Global hotkey | `keyboard` library | Supports modifier-only combos + press/release events |
| Persistence | JSON config files | Simple, human-editable |

## Project Structure

```
Whisper/
├── main.py                     # Entry point, app lifecycle
├── config.json                 # User settings (mic, model, preferences)
├── vocabulary.json             # Learned corrections {"wrong": "right"}
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── audio_pipeline.py       # Mic capture + Silero VAD + buffer management
│   ├── transcriber.py          # faster-whisper wrapper, model loading
│   ├── text_processor.py       # LLM post-processing (grammar, fillers, vocab)
│   ├── text_injector.py        # Clipboard + SendInput paste
│   └── hotkey_manager.py       # Global hotkey state machine
├── ui/
│   ├── __init__.py
│   ├── bubble.py               # Floating overlay with audio visualizer
│   ├── tray.py                 # System tray icon + context menu
│   └── correction_dialog.py    # Dialog for correcting last dictation
├── utils/
│   ├── __init__.py
│   └── config.py               # Settings load/save
└── models/                     # Downloaded model files (gitignored)
```

## Implementation Phases

### Phase 1: Core Audio + STT (streaming pipeline)
1. **`core/audio_pipeline.py`** — sounddevice InputStream at 16kHz mono. Silero VAD runs on each 30ms chunk (CPU). When VAD detects end-of-phrase (~600ms silence), the completed audio segment is queued for transcription. Maintains a ring buffer per segment.
2. **`core/transcriber.py`** — Load faster-whisper large-v2 int8 on CUDA at startup (stays resident). Runs in a worker thread, pulls segments from queue, transcribes each immediately, appends raw text to results list. This means **transcription happens while the user is still speaking**.
3. **`main.py`** — Minimal CLI test: record from mic, observe segments being transcribed in real-time (print each as it completes), then print final concatenated result
4. **Verify**: Speak Dutch and English, confirm accuracy. Verify segment overlap (transcription timestamps vs speech timestamps)

### Phase 2: LLM Post-Processing
5. **`core/text_processor.py`** — Gemini 2.5 Flash-Lite via `google-genai` SDK. Sends system prompt + vocabulary + raw transcript, receives cleaned text. Falls back to local Qwen3-4B (llama-cpp-python, CUDA) if offline. Local model only loaded on first fallback (lazy init to save VRAM).
6. **Verify**: Feed raw Whisper output through, confirm filler removal, grammar fixes, proper nouns. Measure Gemini round-trip (<600ms target)

### Phase 3: Text Injection + Hotkeys
7. **`core/text_injector.py`** — Save clipboard, set cleaned text, simulate Ctrl+V via ctypes SendInput, restore clipboard after 100ms delay
8. **`core/hotkey_manager.py`** — State machine: IDLE → RECORDING (hold) or RECORDING_TOGGLE (double-tap). Timings: hold threshold 300ms, double-tap window 400ms
9. **Verify**: Open Notepad, use hotkey, speak, see text appear in Notepad

### Phase 4: UI
10. **`ui/bubble.py`** — PyQt6 frameless, transparent, always-on-top, no-focus-steal window. Shows: idle state (small dot), recording state (animated audio bars from RMS level), processing state (spinner/pulse)
11. **`ui/tray.py`** — System tray icon with menu: microphone selection, toggle launch-at-login (winreg), open vocabulary editor, quit
12. **`ui/correction_dialog.py`** — Speech-bubble popup extending from main bubble. Shows last dictation with uncertain words highlighted. Editable. Opens via Ctrl+Win+Z, left-click bubble, or auto when LLM flags uncertain words. Auto-closes on new dictation (accepts edits). Settings gear button.
13. **Verify**: Full end-to-end with UI

### Phase 5: Polish
14. Launch at login via `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` registry key
15. Auto-detect default microphone, handle device changes
16. Terminal detection (Ctrl+Shift+V for Windows Terminal)
17. Error handling: mic disconnected, VRAM OOM fallback to smaller model
18. Package with PyInstaller or similar

## Correction Learning System

### Correction UI
The correction dialog is a **text bubble extending from the floating dictation bubble** (speech-bubble style with a pointer/tail connecting to the main bubble). It includes:
- Editable text field showing the last dictation output
- Uncertain words highlighted (yellow background) for quick editing
- Small settings gear button in the corner
- Accept button (or just click away / start new dictation)

### Triggers
- **Auto-open**: When the LLM flags uncertain words (see confidence marking below)
- **Manual**: Ctrl+Win+Z or left-click on the bubble
- **Auto-close**: Starting a new dictation auto-accepts the current correction and closes the dialog

### Confidence Marking
The LLM prompt instructs the model to wrap uncertain words: `The {{unclear}}Wisper{{/unclear}} Flow app`.
The app parses these markers, strips them from the final output, and highlights those words in the correction bubble. If any uncertain words exist, the correction dialog auto-opens.

### Learning Storage
When the user edits text in the correction dialog:
1. App diffs the original vs edited text, extracts changed segments
2. Stores in `vocabulary.json`:
   ```json
   {
     "corrections": {
       "wisper flow": "Wispr Flow",
       "amsterdam straat": "Amsterdamsestraat"
     }
   }
   ```
3. On every LLM call, the vocabulary is injected into the prompt:
   ```
   Known terms and corrections (always use these exact spellings):
   - "Wispr Flow" (not "wisper flow")
   - "Amsterdamsestraat" (not "amsterdam straat")
   ```

## LLM System Prompt (draft)

```
Clean up this speech transcript. Rules:
- Fix grammar/punctuation, remove fillers (um, uh, eh, hmm)
- Use vocabulary spellings exactly. For uncertain proper nouns NOT in vocabulary, wrap in {{unclear}}word{{/unclear}}
- Code references: format as-is (variable_name, fileName.py, myFunction())
- Preserve meaning exactly. Do not add or remove content.
- Match the input language (Dutch or English)
- Output ONLY the cleaned text, nothing else

Vocabulary:
{vocabulary_entries}

Transcript: {raw_text}
```

Note: Prompt is kept deliberately short to minimize prefill latency (~100 tokens overhead).

## Dependencies

```
# Core
faster-whisper>=1.1.0      # Whisper STT with CTranslate2
google-genai>=1.0.0        # Gemini API client (primary LLM)
sounddevice>=0.5.0         # Audio capture
numpy>=1.24.0              # Audio buffer handling

# Offline fallback (optional, only needed without internet)
llama-cpp-python>=0.3.0    # Local LLM inference (CUDA build)

# UI
PyQt6>=6.6.0               # Floating bubble + system tray

# System integration
keyboard>=0.13.5           # Global hotkeys

# Windows-specific (stdlib)
# ctypes — SendInput, clipboard
# winreg — launch at login
```

## VRAM Budget (RTX 3070, 8GB)

**Normal operation (cloud LLM):**

| Component | VRAM |
|-----------|------|
| faster-whisper large-v2 int8 | ~3.1 GB |
| CUDA overhead | ~0.5 GB |
| **Total** | **~3.6 GB** |
| **Headroom** | **~4.4 GB** |

**Offline fallback (local LLM loaded on demand):**

| Component | VRAM |
|-----------|------|
| faster-whisper large-v2 int8 | ~3.1 GB |
| Qwen3-4B Q4_K_M + KV cache | ~3.3 GB |
| CUDA overhead | ~0.5 GB |
| **Total** | **~6.9 GB** |
| **Headroom** | **~1.1 GB** |

## Cost Estimate

| Component | Cost/month |
|-----------|-----------|
| faster-whisper (local) | $0 |
| Gemini 2.5 Flash-Lite (~1K requests) | ~$0.07 |
| **Total** | **~$0.07/month** |

## Verification Plan

1. **Phase 1 test**: Run `main.py` from terminal, speak 10 sentences in English and Dutch, verify Whisper output accuracy. Verify streaming pipeline: segments transcribe during speech (print timestamps to confirm overlap)
2. **Phase 2 test**: Pipe raw Whisper output through text_processor, verify filler removal, grammar, vocabulary substitution, confidence markers on unknown proper nouns. Measure Gemini round-trip (<600ms target). Test offline fallback with local LLM.
3. **Phase 3 test**: Open Notepad, trigger hotkey, speak, verify text appears in Notepad within ~0.9s of releasing hotkey
4. **Phase 4 test**: Verify bubble appears, shows audio bars during recording, doesn't steal focus. Verify correction bubble auto-opens on uncertain words, highlights them. Verify new dictation auto-closes correction bubble
5. **Full E2E**: Use in real workflow (browser, IDE, chat app) for 10 minutes, check smoothness and perceived latency
6. **VRAM test**: Monitor `nvidia-smi` during operation, verify both models stay loaded, no OOM
7. **Learning test**: Dictate a Dutch address, correct it in the bubble, dictate it again, verify it comes out correctly the second time
