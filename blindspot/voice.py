"""Speech as MP3, made on the laptop.

Safari's built-in voice can be silent on an iPad (it shares the audio route with
the microphone), so the phone plays these clips and only falls back to its own.
"""
import base64
import subprocess
import sys
import threading
from functools import lru_cache

import lameenc
import numpy as np

# Text travels as base64, so nothing in it can be run as a command.
_PS = """
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 1
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, 'Sixteen', 'Mono')
while ($null -ne ($l = [Console]::In.ReadLine())) {
  $m = New-Object System.IO.MemoryStream; $s.SetOutputToAudioStream($m, $f)
  $s.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($l))); $s.SetOutputToNull()
  [Console]::Out.WriteLine([Convert]::ToBase64String($m.ToArray())); [Console]::Out.Flush() }
"""
_lock, _proc = threading.Lock(), None


@lru_cache(maxsize=64)
def mp3(text):
    """MP3 bytes, about 4 KB per second of speech. Raises if this machine has no Windows voice; the phone then uses its own."""
    global _proc
    if sys.platform != "win32":
        raise RuntimeError("no Windows voice")
    with _lock:
        if _proc is None or _proc.poll() is not None:
            _proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-EncodedCommand", base64.b64encode(_PS.encode("utf-16-le")).decode()],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW)
        _proc.stdin.write(base64.b64encode(text.encode()).decode() + "\n")
        _proc.stdin.flush()
        pcm = base64.b64decode(_proc.stdout.readline())
    if len(pcm) < 1000:
        raise RuntimeError("the Windows voice gave no sound")
    x = np.frombuffer(pcm, np.int16)
    loud = np.flatnonzero(np.abs(x.astype(int)) > 300)
    x = x[max(loud[0] - 400, 0):loud[-1] + 2000]            # Windows pads clips with silence
    e = lameenc.Encoder()
    e.set_bit_rate(32); e.set_in_sample_rate(22050); e.set_channels(1); e.set_quality(5); e.silence()
    return bytes(e.encode(x.tobytes()) + e.flush())
