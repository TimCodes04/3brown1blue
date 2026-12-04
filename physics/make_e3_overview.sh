#!/bin/bash
# Render the 11 scenes of "E3 Optik in 20 minutes" at 1080p30 in parallel (4 at a time,
# one media dir per scene so LaTeX caches don't race), then join them into
# videos/e3_overview.mp4 with embedded chapter marks and write videos/e3_overview.chapters.json.
set -euo pipefail
cd "$(dirname "$0")"
MANIM=${MANIM:-$HOME/.manim-venv/bin/manim}
OUT=${OUT:-render_e3}
mkdir -p "$OUT" videos
SCENES="e3_overview_a.py:C01Waves e3_overview_a.py:C02Pulses e3_overview_a.py:C03Coherence e3_overview_a.py:C04Matter
e3_overview_a.py:C05Interfaces e3_overview_b.py:C06Imaging e3_overview_b.py:C07Diffraction e3_overview_b.py:C08Layers
e3_overview_b.py:C09Polarisation e3_overview_b.py:C10Lasers e3_overview_b.py:C11Summary"

render() {
  f=${1%%:*}; c=${1##*:}
  if "$MANIM" --resolution 1920,1080 --frame_rate 30 --media_dir "$OUT/m_$c" "$f" "$c" > "$OUT/$c.log" 2>&1; then
    echo "OK $c"
  else
    echo "FAIL $c"; return 1
  fi
}
export -f render; export MANIM OUT
echo $SCENES | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'render {}'

: > "$OUT/list.txt"
for s in $SCENES; do
  c=${s##*:}
  f=$(find "$OUT/m_$c/videos" -name "$c.mp4" -not -path "*partial*" | head -1)
  echo "file '$(realpath "$f")'" >> "$OUT/list.txt"
done

python3 - "$OUT" <<'EOF'
import json, subprocess, sys
out = sys.argv[1]
titles = ["Light is a wave", "Pulses and group velocity", "Coherence", "Light in matter", "Interfaces",
          "Imaging", "Diffraction", "Interference in layers", "Polarisation", "Beams, lasers and photons",
          "Summary"]
files = [l.split("'")[1] for l in open(f"{out}/list.txt")]
t, marks = 0.0, []
for f, title in zip(files, titles):
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                             capture_output=True, text=True, check=True).stdout)
    marks.append((t, t + d, title)); t += d
meta = [";FFMETADATA1"]
for a, b, title in marks:
    meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(a * 1000)}", f"END={int(b * 1000)}", f"title={title}"]
open(f"{out}/chapters.txt", "w").write("\n".join(meta) + "\n")
json.dump([{"t": round(a), "title": title} for a, _, title in marks], open("videos/e3_overview.chapters.json", "w"), indent=1)
print(f"total {t / 60:.1f} min")
EOF

ffmpeg -y -loglevel error -f concat -safe 0 -i "$OUT/list.txt" -i "$OUT/chapters.txt" -map_metadata 1 -map_chapters 1 \
  -c copy -movflags +faststart videos/e3_overview.mp4
ls -la videos/e3_overview.mp4
