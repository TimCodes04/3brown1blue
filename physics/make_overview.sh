#!/bin/bash
# Render a course overview video: ./make_overview.sh e5 [ql]
# Finds every Chapter subclass in <course>_overview_*.py (scene order = class name order,
# chapter mark = the class's TITLE), renders them 4 at a time (one media dir per scene),
# joins them into videos/<course>_overview.mp4 with embedded chapter marks and writes
# videos/<course>_overview.chapters.json.  Second argument "ql" = quick low-res test into
# render_<course>_ql/ (no join).
set -euo pipefail
cd "$(dirname "$0")"
COURSE=$1
Q=${2:-hq}
MANIM=${MANIM:-/home/user/.manim-venv/bin/manim}
PY=${PY:-/home/user/.manim-venv/bin/python}
PAR=${PAR:-4}
OUT=render_${COURSE}${Q/hq/}
[ "$Q" = ql ] && OUT=render_${COURSE}_ql
mkdir -p "$OUT" videos

# "file:Class:Title" lines in order
$PY - "$COURSE" > "$OUT/scenes.txt" <<'EOF'
import glob, importlib, inspect, sys
sys.path.insert(0, ".")
course = sys.argv[1]
from e3_overview_common import Chapter
rows = []
for f in sorted(glob.glob(f"{course}_overview_*.py")):
    if f.endswith("_common.py"):
        continue
    mod = importlib.import_module(f[:-3])
    for name, cls in inspect.getmembers(mod, inspect.isclass):
        if issubclass(cls, Chapter) and cls is not Chapter and cls.__module__ == mod.__name__:
            rows.append((name, f, getattr(cls, "TITLE", name)))
for name, f, title in sorted(rows):
    print(f"{f}:{name}:{title}")
EOF
cat "$OUT/scenes.txt"

if [ "$Q" = ql ]; then FLAGS="-ql"; else FLAGS="--resolution 1920,1080 --frame_rate 30"; fi
render() {
  IFS=: read -r f c t <<< "$1"
  if $MANIM $FLAGS --media_dir "$OUT/m_$c" "$f" "$c" > "$OUT/$c.log" 2>&1; then echo "OK $c"; else echo "FAIL $c"; return 1; fi
}
export -f render; export MANIM OUT FLAGS
tr '\n' '\0' < "$OUT/scenes.txt" | xargs -0 -P "$PAR" -I{} bash -c 'render "$@"' _ {} || [ "$Q" = ql ]

if [ "$Q" = ql ]; then
  for line in $(cut -d: -f2 "$OUT/scenes.txt"); do
    f=$(find "$OUT/m_$line/videos" -name "$line.mp4" -not -path "*partial*" 2>/dev/null | head -1 || true); [ -z "$f" ] && { echo "$line FAILED (see $OUT/$line.log)"; continue; }
    ffmpeg -y -loglevel error -i "$f" -vf "fps=1/7,scale=427:-1,tile=4x5" -frames:v 1 "$OUT/sheet_$line.png"
    echo "$line $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f") s, sheet $OUT/sheet_$line.png"
  done
  exit 0
fi

$PY - "$OUT" "$COURSE" <<'EOF'
import glob, json, subprocess, sys
out, course = sys.argv[1], sys.argv[2]
t, marks, files = 0.0, [], []
for line in open(f"{out}/scenes.txt").read().splitlines():
    f, c, title = line.split(":", 2)
    mp4 = [p for p in glob.glob(f"{out}/m_{c}/videos/**/{c}.mp4", recursive=True) if "partial" not in p][0]
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                             capture_output=True, text=True, check=True).stdout)
    files.append(mp4); marks.append((t, t + d, title)); t += d
import os
open(f"{out}/list.txt", "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in files))
meta = [";FFMETADATA1"]
for a, b, title in marks:
    meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(a * 1000)}", f"END={int(b * 1000)}", f"title={title}"]
open(f"{out}/chapters.txt", "w").write("\n".join(meta) + "\n")
json.dump([{"t": round(a), "title": title} for a, _, title in marks], open(f"videos/{course}_overview.chapters.json", "w"), indent=1)
print(f"total {t / 60:.1f} min")
EOF
ffmpeg -y -loglevel error -f concat -safe 0 -i "$OUT/list.txt" -i "$OUT/chapters.txt" -map_metadata 1 -map_chapters 1 \
  -c copy -movflags +faststart "videos/${COURSE}_overview.mp4"
ls -la "videos/${COURSE}_overview.mp4"
