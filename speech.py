"""Non-blocking text-to-speech via the OS's built-in synthesiser.

macOS: `say`; Linux: espeak-ng / espeak / spd-say; Windows: System.Speech.
A subprocess (rather than an in-process TTS engine) never blocks the camera
loop, and a new utterance interrupts the previous one.
"""
from __future__ import annotations

import platform
import shutil
import subprocess


class Speaker:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._proc: subprocess.Popen | None = None
        self._system = platform.system()
        self._linux_cmd = next((c for c in ("espeak-ng", "espeak", "spd-say") if shutil.which(c)), None)
        if enabled and self._system == "Linux" and not self._linux_cmd:
            print("[speech] no TTS found (apt install espeak-ng); names will only be displayed")

    def say(self, text: str) -> None:
        print(f"[speech] {text}")
        if not self.enabled:
            return
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        if self._system == "Darwin":
            cmd = ["say", text]
        elif self._system == "Windows":
            safe = text.replace("'", "''")
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Add-Type -AssemblyName System.Speech; "
                   f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"]
        elif self._linux_cmd:
            cmd = [self._linux_cmd, text]
        else:
            return
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
