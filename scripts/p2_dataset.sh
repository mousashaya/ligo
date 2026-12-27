#!/usr/bin/env bash
# One AUTh dataset end to end: generate -> AresGW on fg and bg -> score (contaminated and
# cleaned, with matched thresholds) -> delete the strain files, keep events and scores.
#
# Usage: p2_dataset.sh <events-csv>
#   The AUTh Shifted_Event_Times CSV name carries the settings, e.g.
#   shifted_times_dur2592000_mdur7200_off432000_sb240_seed2371.csv
#   Only sb240 is supported: generate_data.py exposes no slide-buffer option.
set -euo pipefail
CSV="$1"
name=$(basename "$CSV" .csv)
off=$(sed -E 's/.*_off([0-9]+)_.*/\1/' <<<"$name")
sb=$(sed -E 's/.*_sb([0-9]+)_.*/\1/' <<<"$name")
seed=$(sed -E 's/.*_seed([0-9]+)$/\1/' <<<"$name")
[ "$sb" = 240 ] || { echo "slide buffer $sb not supported" >&2; exit 2; }

ROOT="/Volumes/Machine Learning/ligo"
O="$ROOT/p2/off${off}_seed${seed}"
A="$ROOT/repos/gw-detection-deep-learning"
MDC="$ROOT/repos/ml-mock-data-challenge-1"
S="$(cd "$(dirname "$0")" && pwd)"
export PATH="$ROOT/venv/bin:$PATH" PYTHONWARNINGS=ignore
mkdir -p "$O"
log() { echo "$(date '+%F %T') [off$off seed$seed] $*"; }

if [ ! -f "$O/score_cleaned.json" ]; then
  # gen.ok marks a finished generation, so a failed inference resumes without regenerating
  if [ ! -f "$O/gen.ok" ]; then
    log "generate"
    (cd "$MDC" && python generate_data.py --data-set 4 --seed "$seed" --start-offset "$off" \
      --output-injection-file "$O/inj.hdf" --output-foreground-file "$O/fg.hdf" \
      --output-background-file "$O/bg.hdf" --force > "$O/gen.log" 2>&1)
    touch "$O/gen.ok"
  fi
  for f in fg bg; do
    [ -f "$O/ev_$f.hdf" ] && continue
    # one retry: torch's shared-memory manager can time out when two lanes start at once
    for try in 1 2; do
      log "infer $f (try $try)"
      if python "$S/aresgw_infer.py" --ares-dir "$A" --device mps "$O/$f.hdf" "$O/ev_$f.tmp.hdf" 2>&1 | tail -1; then
        mv "$O/ev_$f.tmp.hdf" "$O/ev_$f.hdf"; break
      fi
      rm -f "$O/ev_$f.tmp.hdf"; [ "$try" = 2 ] && exit 1; sleep 120
    done
  done
  log "score"
  python -I "$S/p1_score_auth.py" --fg-data "$O/fg.hdf" --inj "$O/inj.hdf" \
    --fg-events "$O/ev_fg.hdf" --bg-events "$O/ev_bg.hdf" --out "$O/score_contaminated.json" > /dev/null
  python -I "$S/p1_score_auth.py" --fg-data "$O/fg.hdf" --inj "$O/inj.hdf" \
    --fg-events "$O/ev_fg.hdf" --bg-events "$O/ev_bg.hdf" --events-csv "$CSV" \
    --out "$O/score_cleaned.json" > /dev/null
fi
# keep the foreground's segment layout (needed to rescore) before deleting strain
if [ -f "$O/fg.hdf" ]; then
  python -I -c '
import h5py, sys, json
with h5py.File(sys.argv[1], "r") as f:
    d = list(f.keys())[0]
    json.dump([[float(ds.attrs["start_time"]), len(ds), float(ds.attrs["delta_t"])] for ds in f[d].values()], open(sys.argv[2], "w"))
' "$O/fg.hdf" "$O/fg_segments.json"
  rm -f "$O/fg.hdf" "$O/bg.hdf"
fi
log "done"
