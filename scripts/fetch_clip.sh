#!/usr/bin/env bash
# Fetch a SHORT slice of a YouTube actual-play video as 16kHz mono WAV for LOCAL
# research/eval only (do not redistribute). Also grabs subtitles if available.
#
# Usage:
#   bash scripts/fetch_clip.sh <YOUTUBE_URL_OR_ID> <START> <DURATION> [name]
#   bash scripts/fetch_clip.sh --subtitles-only <YOUTUBE_URL_OR_ID> [name]
# Example (90s starting at 2 minutes):
#   bash scripts/fetch_clip.sh "https://youtu.be/XXXX" 00:02:00 00:01:30 cr_clip
set -euo pipefail
cd "$(dirname "$0")/.."

PY="uv run --locked python -m yt_dlp"

fetch_subtitles() {
    $PY --skip-download --write-subs --sub-langs "$3" --convert-subs srt \
        -o "data/${2}.%(ext)s" "$1"
}

if [[ "${1:-}" == --subtitles-only ]]; then
    mkdir -p data
    fetch_subtitles "${2:?need a YouTube URL or video id}" "${3:-clip}" en
    exit
fi

URL="${1:?need a YouTube URL or video id}"
START="${2:?need a start time, e.g. 00:02:00 or 120}"
DUR="${3:?need a duration, e.g. 00:01:30 or 90}"
NAME="${4:-clip}"
mkdir -p data

# Compute the end time for --download-sections (accepts seconds or hh:mm:ss).
END=$(uv run --locked python - "$START" "$DUR" <<'PY'
import sys
def sec(t):
    if ":" in t:
        p=[float(x) for x in t.split(":")]
        while len(p)<3: p.insert(0,0.0)
        return p[0]*3600+p[1]*60+p[2]
    return float(t)
print(f"{sec(sys.argv[1])+sec(sys.argv[2]):.0f}")
PY
)
START_S=$(uv run --locked python - "$START" <<'PY'
import sys
t=sys.argv[1]
if ":" in t:
    p=[float(x) for x in t.split(":")]
    while len(p)<3: p.insert(0,0.0)
    print(f"{p[0]*3600+p[1]*60+p[2]:.0f}")
else:
    print(f"{float(t):.0f}")
PY
)

echo "Fetching section ${START_S}s-${END}s from $URL ..."
# Prefer directly seekable audio over segmented video streams for range downloads.
$PY --force-overwrites -f 'bestaudio[ext=m4a][protocol=https]/bestaudio[protocol=https]/bestaudio/best' -x --audio-format wav \
    --download-sections "*${START_S}-${END}" \
    --force-keyframes-at-cuts \
    --postprocessor-args "ffmpeg:-ac 1 -ar 16000" \
    -o "data/${NAME}.%(ext)s" \
    "$URL"

# Try to grab manual (human) English subtitles — useful for speaker ground truth.
fetch_subtitles "$URL" "$NAME" "en.*" || echo "(no manual subs available)"

echo "Done. Audio: data/${NAME}.wav"
ls -la data/${NAME}.* 2>/dev/null || true
