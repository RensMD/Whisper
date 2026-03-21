General NOTICE: Be thoughtfull with your tokens!

# Whisper - Project Guidelines

## What This Is
A local Windows dictation app (Wispr Flow alternative). Win+Alt to talk, text appears in the focused field. Runs entirely on local GPU (RTX 3070, 8GB VRAM).

## Tech Stack
- **Python 3.11+** — all code is Python
- **faster-whisper** (large-v2, int8, CUDA) — speech-to-text (local, free)
- **Gemini 2.5 Flash-Lite** via `google-genai` — text cleanup LLM (cloud, ~$0.07/month, ~550ms)
- **llama-cpp-python** (Qwen3-4B, Q4_K_M, CUDA) — offline LLM fallback (lazy loaded)
- **sounddevice** — microphone capture (16kHz mono, WASAPI)
- **Silero VAD** — voice activity detection (CPU, real-time)
- **PyQt6** — floating bubble UI + system tray
- **keyboard** — global hotkey capture (Win+Alt)
- **ctypes** — Windows SendInput for text injection

## Architecture Principles
- **Speed over everything**: The streaming pipeline transcribes audio segments while the user is still speaking. Only the last segment + Gemini call add latency after release (~0.6-0.9s).
- **Cloud-first, local fallback**: Gemini 2.5 Flash-Lite for speed (~550ms). Local Qwen3-4B only loads if offline (lazy init to save VRAM). Normal operation uses ~3.6GB VRAM (Whisper only).
- **Never steal focus**: The bubble window uses `WindowDoesNotAcceptFocus`. Text injection via clipboard+paste into the already-focused window.
- **Keep prompts short**: The LLM system prompt is minimal to reduce prefill latency.

## Key Files
- `main.py` — entry point, wires everything together
- `core/audio_pipeline.py` — mic → VAD → segment queue
- `core/transcriber.py` — faster-whisper worker thread
- `core/text_processor.py` — LLM cleanup with vocabulary injection
- `core/text_injector.py` — clipboard save/paste/restore via SendInput
- `core/hotkey_manager.py` — Win+Alt state machine (hold vs double-tap)
- `ui/bubble.py` — floating overlay with audio visualizer
- `ui/correction_dialog.py` — speech-bubble correction popup
- `ui/tray.py` — system tray menu
- `utils/config.py` — JSON settings load/save
- `vocabulary.json` — learned corrections (user-editable)
- `config.json` — user preferences

## Coding Conventions
- Windows-only, no cross-platform abstractions needed
- Use threading for the transcription worker, not multiprocessing (shared CUDA context)
- Queue-based communication between audio pipeline and transcriber
- PyQt6 signals/slots for UI updates from worker threads
- Type hints on public function signatures
- No unnecessary abstractions — this is a focused single-purpose app

## VRAM Constraints
- Total budget: 8GB (RTX 3070)
- Normal (cloud LLM): Whisper large-v2 int8 (~3.1GB) + overhead (~0.5GB) = ~3.6GB
- Offline fallback: adds Qwen3-4B Q4_K_M (~3.3GB) = ~6.9GB total
- Local LLM is lazy-loaded only when needed (no internet detected)

## Languages
- Dutch and English only (auto-detected by Whisper and LLM)
- Whisper large-v2 specifically chosen because v3 has Dutch regression issues

## User Preferences
- Speed and smoothness are the top priority
- No unnecessary UI — no word counts, streaks, history
- Correction learning: vocabulary.json stores user corrections, injected into LLM prompt
- LLM post-processing is always on (grammar, fillers, formatting, vocabulary)
- Gemini API key stored in config.json (user provides their own Google AI Studio key)
