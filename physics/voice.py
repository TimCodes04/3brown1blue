"""Voice-over helper: narration is synthesised offline with Kokoro TTS, cached by
text, and each animation block is stretched to the length of its narration."""
import hashlib
import os
from contextlib import contextmanager

import soundfile as sf
from manim import Scene, config

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "audio_cache")
MODEL = os.environ.get("KOKORO_MODEL", "/home/user/voices/kokoro.onnx")
VOICES = os.environ.get("KOKORO_VOICES", "/home/user/voices/voices.bin")
VOICE = "am_michael"
SPEED = 1.0
_kokoro = None


def tts(text):
    """Return (wav path, duration in s) for one narration block."""
    global _kokoro
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:16]
    path = os.path.join(CACHE, f"{key}.wav")
    if not os.path.exists(path):
        if _kokoro is None:
            from kokoro_onnx import Kokoro
            _kokoro = Kokoro(MODEL, VOICES)
        samples, sr = _kokoro.create(text, voice=VOICE, speed=SPEED, lang="en-us")
        sf.write(path, samples, sr)
    info = sf.info(path)
    return path, info.frames / info.samplerate


class VoiceScene(Scene):
    """Scene with `with self.say("..."):` blocks.

    Animations inside a block may use `self.t_left()` to size themselves; when the
    block ends, the scene waits until the narration (plus a short pause) is over."""

    pause = 0.35

    @contextmanager
    def say(self, text):
        path, dur = tts(text)
        self.add_sound(path)
        self._t0 = self.renderer.time
        self._dur = dur
        yield dur
        left = self._t0 + dur + self.pause - self.renderer.time
        if left > 0.02:
            self.wait(left)

    def t_left(self, frac=1.0, minimum=0.5):
        """Seconds of narration left in the current block, times frac."""
        return max(minimum, (self._t0 + self._dur - self.renderer.time) * frac)
