#!/bin/bash
# Render the 3-minute chapter videos of a course: ./make_chapters.sh e3 [ql] [c05 c06 ...]
# Finds every ChapterVideo subclass in <course>_chap_*.py and renders each to
# videos/chapters/<course>_<chapter>.mp4 (720p30: enough for a phone, under half the pixels of 1080p), PAR at a time (one media dir per scene),
# then writes videos/chapters/<course>.json (chapter, title, seconds).
# Second argument "ql" = quick low-res test into render_<course>_chap_ql/ with one contact
# sheet per scene.  Further arguments restrict to those chapters.
set -euo pipefail
cd "$(dirname "$0")"
COURSE=$1
Q=${2:-hq}
shift $(( $# >= 2 ? 2 : 1 ))
ONLY="$*"
MANIM=${MANIM:-/home/user/.manim-venv/bin/manim}
PY=${PY:-/home/user/.manim-venv/bin/python}
PAR=${PAR:-4}
OUT=render_${COURSE}_chap; [ "$Q" = ql ] && OUT=render_${COURSE}_chap_ql
SCENES=$OUT/scenes.$$.txt
mkdir -p "$OUT" videos/chapters

# "file:Class:chapter:title" lines
$PY - "$COURSE" "$ONLY" > "$SCENES" <<'EOF'
import glob, importlib, inspect, sys
sys.path.insert(0, ".")
course, only = sys.argv[1], sys.argv[2].split()
from chapter_common import ChapterVideo
rows = []
for f in sorted(glob.glob(f"{course}_chap_*.py")):
    mod = importlib.import_module(f[:-3])
    for name, cls in inspect.getmembers(mod, inspect.isclass):
        if issubclass(cls, ChapterVideo) and cls.__module__ == mod.__name__ and cls.CHAPTER:
            if not only or cls.CHAPTER in only:
                rows.append((cls.CHAPTER, name, f, cls.TITLE))
for ch, name, f, title in sorted(rows):
    print(f"{f}:{name}:{ch}:{title}")
EOF
cat "$SCENES"

if [ "$Q" = ql ]; then FLAGS="-ql"; else FLAGS="--resolution 1280,720 --frame_rate 30"; fi
render() {
  IFS=: read -r f c ch t <<< "$1"
  if $MANIM $FLAGS --media_dir "$OUT/m_$c" "$f" "$c" > "$OUT/$c.log" 2>&1; then echo "OK $c"; else echo "FAIL $c"; return 1; fi
}
export -f render; export MANIM OUT FLAGS
tr '\n' '\0' < "$SCENES" | xargs -0 -P "$PAR" -I{} bash -c 'render "$@"' _ {} || true

$PY - "$OUT" "$COURSE" "$Q" "$SCENES" <<'EOF'
import glob, json, os, shutil, subprocess, sys
out, course, q, scenes = sys.argv[1:5]
index_path = f"videos/chapters/{course}.json"
index = {r["chapter"]: r for r in json.load(open(index_path))} if q != "ql" and os.path.exists(index_path) else {}
for line in open(f"{scenes}").read().splitlines():
    f, c, ch, title = line.split(":", 3)
    mp4 = [p for p in glob.glob(f"{out}/m_{c}/videos/**/{c}.mp4", recursive=True) if "partial" not in p]
    if not mp4:
        print(f"{ch} {c} FAILED (see {out}/{c}.log)")
        continue
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4[0]],
                             capture_output=True, text=True, check=True).stdout)
    if q == "ql":
        sheet = f"{out}/sheet_{c}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4[0], "-vf", "fps=1/7,scale=427:-1,tile=4x7",
                        "-frames:v", "1", sheet], check=True)
        print(f"{ch} {c} {d:.0f} s, sheet {sheet}")
    else:
        dst = f"videos/chapters/{course}_{ch}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4[0], "-c", "copy", "-movflags", "+faststart", dst],
                       check=True)
        index[ch] = {"chapter": ch, "title": title, "seconds": round(d)}
        print(f"{ch} {d:.0f} s -> {dst}")
if q != "ql":
    json.dump(sorted(index.values(), key=lambda r: r["chapter"]), open(index_path, "w"), indent=1)
EOF
