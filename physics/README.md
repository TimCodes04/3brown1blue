# Physics explainers (3Blue1Brown style)

Narrated Manim videos for concepts from the winter semester 2026/27 (LMU physics BSc).
Each script follows the matching lesson in `Physik_Semester2627/content`, and the physics
was checked against those lessons.

| Video | Course | Lesson | Script |
|---|---|---|---|
| Phase vs. group velocity, GVD and chirp | E3 Optik | `e3-03-fourier-dispersion` | `e3_group_velocity.py` |
| Why band gaps open | E6 Festkörperphysik | `e6-08c-bloch-nearly-free` | `e6_band_gaps.py` |
| The Legendre transformation | T4 Stat. Physik | `t4-09a-legendre-transformations` | `t4_legendre.py` |

Finished renders are in `videos/`.

## How it works

The hackathon backend in `../backend` asks an LLM to write Manim code and uses paid APIs
(OpenAI/Groq/Anthropic, LMNT for speech, Hume for emotion). These scripts skip that loop:
the scenes are written by hand, and the narration is synthesised offline.

- `voice.py`: `VoiceScene` with `with self.say("..."):` blocks. Each block's narration is
  synthesised with [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) (voice `am_michael`),
  cached in `audio_cache/`, added to the soundtrack, and the block lasts as long as the speech.
  Inside a block, `self.t_left()` gives the remaining narration time to size animations.

## Render

```bash
python3 -m venv ~/.manim-venv && ~/.manim-venv/bin/pip install manim kokoro-onnx soundfile
# system: libpango1.0-dev, texlive-latex-extra, dvisvgm, ffmpeg, espeak-ng
# model files (from the kokoro-onnx GitHub releases, model-files-v1.0):
#   kokoro-v1.0.onnx, voices-v1.0.bin  -> set KOKORO_MODEL / KOKORO_VOICES
cd physics
~/.manim-venv/bin/manim --resolution 1920,1080 --frame_rate 30 e3_group_velocity.py GroupVelocity
```
