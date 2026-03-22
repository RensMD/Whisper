# Windows Installer

Build steps:

1. Install Python 3.11+ and Inno Setup 6.
2. Create a virtual environment and install app dependencies plus `pyinstaller`.
3. Run `powershell -ExecutionPolicy Bypass -File .\installer\build-installer.ps1 -Version 0.1.0`.

What this produces:

- `dist\WhisperDictation\` from PyInstaller.
- `installer\Output\WhisperDictation-<version>-windows-x64.exe` from Inno Setup.

Architecture notes:

- The installer is configured as `x64compatible`, so it can install on standard x64 Windows and on Windows ARM systems that run x64 desktop apps under emulation.
- The app now falls back from CUDA to CPU at startup, which makes the packaged build usable on non-NVIDIA machines.
- This is still an x64 build, not a native ARM64 binary. Native ARM64 packaging is currently blocked by dependency support in the stack.
