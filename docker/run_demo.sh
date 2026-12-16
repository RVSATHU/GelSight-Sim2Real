#!/bin/bash
# Runs the replication demos headless and prints "[demo] RESULT: PASS|FAIL".
# DEMO_PARTS: "depth sim" (default), DEMO_OUT: output directory (default: a new temporary directory).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${DEMO_OUT:-$(mktemp -d)}"
mkdir -p "$OUT"
PARTS="${DEMO_PARTS:-depth sim}"
status=0
for part in $PARTS; do
  case "$part" in
    depth) python3 "$REPO/docker/run_depth_demo.py" "$REPO" "$OUT" || status=1 ;;
    sim)   python3 "$REPO/docker/sim_demo.py" "$REPO" "$OUT" || status=1 ;;
    *) echo "[demo] unknown part: $part"; status=1 ;;
  esac
done
echo "[demo] outputs in $OUT"
if [ "$status" -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$status"
