"""Voice a two-speaker podcast script with Kokoro TTS.

Script format (podcasts/*.md):  `# Title`, `## n. Section`, lines `ANNA: ...` / `BEN: ...`.
Writes <name>.mp3 (mono) and <name>.chapters.json (section start times in seconds).

    python make_podcast.py e3_optics.md
"""
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "audio_cache")
MODEL = os.environ.get("KOKORO_MODEL", "/home/user/voices/kokoro.onnx")
VOICES_BIN = os.environ.get("KOKORO_VOICES", "/home/user/voices/voices.bin")
VOICES = {"ANNA": "af_heart", "BEN": "am_michael"}
SPEED = {"ANNA": 1.0, "BEN": 1.0}
SR = 24000
GAP_SENT, GAP_TURN, GAP_SECTION = 0.12, 0.45, 1.6

_k = None


def kokoro():
    global _k
    if _k is None:
        from kokoro_onnx import Kokoro
        _k = Kokoro(MODEL, VOICES_BIN)
    return _k


def sentences(text):
    # split after . ? ! followed by a space and a capital/digit; keeps decimals like 1.33 intact
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9])", text.strip())
    out = []
    for p in parts:  # merge very short fragments into the previous sentence
        if out and len(p) < 25:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def say(speaker, text):
    voice, speed = VOICES[speaker], SPEED[speaker]
    key = hashlib.sha1(f"{voice}|{speed}|{text}".encode()).hexdigest()[:16]
    path = os.path.join(CACHE, f"{key}.wav")
    if not os.path.exists(path):
        samples, sr = kokoro().create(text, voice=voice, speed=speed, lang="en-us")
        assert sr == SR
        sf.write(path, samples, sr)
    data, _ = sf.read(path, dtype="float32")
    return data


def silence(s):
    return np.zeros(int(s * SR), dtype="float32")


def main(script):
    os.makedirs(CACHE, exist_ok=True)
    name = os.path.splitext(script)[0]
    lines = open(os.path.join(HERE, script), encoding="utf-8").read().splitlines()
    chunks, chapters, t = [], [], 0.0
    turns = [l for l in lines if re.match(r"^(ANNA|BEN): ", l)]
    done = 0
    for line in lines:
        if line.startswith("## "):
            if chunks:
                chunks.append(silence(GAP_SECTION)); t += GAP_SECTION
            chapters.append({"t": round(t), "title": re.sub(r"^\d+\.\s*", "", line[3:]).strip()})
            continue
        m = re.match(r"^(ANNA|BEN): (.*)$", line)
        if not m:
            continue
        speaker, text = m.groups()
        for i, s in enumerate(sentences(text)):
            a = say(speaker, s)
            chunks.append(a); t += len(a) / SR
            chunks.append(silence(GAP_SENT)); t += GAP_SENT
        chunks.append(silence(GAP_TURN - GAP_SENT)); t += GAP_TURN - GAP_SENT
        done += 1
        if done % 10 == 0:
            print(f"{done}/{len(turns)} turns, {t / 60:.1f} min", flush=True)
    audio = np.concatenate(chunks)
    peak = np.max(np.abs(audio))
    audio = audio / peak * 0.89
    wav = os.path.join(HERE, f"{name}.wav")
    sf.write(wav, audio, SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-af", "loudnorm=I=-18:TP=-1.5:LRA=11",
                    "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "56k",
                    os.path.join(HERE, f"{name}.mp3")], check=True)
    os.remove(wav)
    json.dump(chapters, open(os.path.join(HERE, f"{name}.chapters.json"), "w"), indent=1)
    print(f"done: {t / 60:.1f} min, {len(chapters)} chapters")


if __name__ == "__main__":
    main(sys.argv[1])
