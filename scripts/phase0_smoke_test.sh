#!/usr/bin/env bash
#
# Phase 0 — prove the toolchain. Costs nothing.
#
# Generates ONE HOUR of SIMULATED noise (--data-set 1), runs AresGW model 1 inference on it
# (GPU via MPS), evaluates, and plots. No 94 GB download, no real noise, no training.
#
# The whole point: find out whether PyCBC installs and whether AresGW runs, for a few hundred
# megabytes and a day, instead of discovering it after committing to 179 GB.
#
# ============================================================================================
#  PASSED 2026-12-22, stage by stage, natively on macOS arm64 (no container, CPU only).
#  The stages were run by hand; this file was then updated to match what worked. It has
#  not yet been run end-to-end as one script. Details: docs/2026-12-22_phase0_notes.md
# ============================================================================================
#
# Known hazards, in the order you will hit them:
#   1. RESOLVED natively with Python 3.9 + pinned deps (stage 2). Original warning:
#      PyCBC on Apple Silicon is historically painful. The challenge repo pins a specific
#      tested build. If stage 1 fails after a reasonable effort, STOP and move to a Linux
#      container or a rented box rather than fighting it. That is the expected outcome, not
#      a failure of the plan.
#   2. AresGW is CUDA-coded (CUDA_VISIBLE_DEVICES, --train-device cuda:0). On a Mac there is
#      no CUDA. RESOLVED: test.py falls back to CPU by itself and never uses MPS. One hour
#      of data takes ~13 min per file on CPU, fine here but ~300 h for a 30-day dataset.
#   3. GPU: the user cleared the Mac Studio GPU for LIGO work (2026-12-23). Stage 4 uses MPS.

set -euo pipefail

# ---------------------------------------------------------------------------- configuration
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${LIGO_WORK:-/Volumes/Machine Learning/ligo}"   # fast PCIe SSD; override with LIGO_WORK
REPOS="$WORK/repos"
OUT="${PHASE0_OUT:-$WORK/phase0}"
SEED=42
DURATION=3600          # one hour, vs the 2592000 (30 day) default
DATASET=1              # 1 = simulated noise. 4 = real O3a noise, needs the 94 GB file.

echo "project : $PROJECT_DIR"
echo "work    : $WORK"
echo "stage   : ${1:-all}"
echo

stage() { echo; echo "=== STAGE $1 — $2 ==="; }

# ------------------------------------------------------------------- stage 1: repos and env
stage 1 "clone the two upstream repos"
mkdir -p "$REPOS" "$OUT"
[ -d "$REPOS/ml-mock-data-challenge-1" ] || \
  git clone --branch master https://github.com/gwastro/ml-mock-data-challenge-1.git \
    "$REPOS/ml-mock-data-challenge-1"
[ -d "$REPOS/gw-detection-deep-learning" ] || \
  git clone --branch master https://github.com/vivinousi/gw-detection-deep-learning.git \
    "$REPOS/gw-detection-deep-learning"

MDC="$REPOS/ml-mock-data-challenge-1"
ARES="$REPOS/gw-detection-deep-learning"

stage 2 "python environment and PyCBC (recipe that worked 2026-12-22; see docs/2026-12-22_phase0_notes.md)"
# Python 3.9 is REQUIRED: python-ligo-lw 1.7.1 (pinned by the challenge, needed by this PyCBC)
# does not build on 3.10+. Needs `uv` (brew install uv).
C="$PROJECT_DIR/scripts/phase0_constraints.txt"
B="$PROJECT_DIR/scripts/phase0_build_constraints.txt"
export VIRTUAL_ENV="$WORK/venv"
# astropy 4.3.1 builds from source; Apple clang 21 errors on an old C idiom without this.
export CFLAGS="-Wno-error=incompatible-function-pointer-types -Wno-error=int-conversion -Wno-error=implicit-function-declaration"
if [ ! -x "$WORK/venv/bin/python" ]; then
  uv python install 3.9
  uv venv --python 3.9 "$WORK/venv"
fi
uv pip install -c "$C" --build-constraint "$B" \
  numpy scipy astropy h5py matplotlib cython setuptools wheel lalsuite Mako decorator pillow \
  jinja2 mpld3 lscsoft-glue ligo-segments python-ligo-lw tqdm gwdatafind requests \
  beautifulsoup4 six pegasus-wms torch
uv pip install --no-deps --no-build-isolation \
  "pycbc @ git+https://github.com/gwastro/pycbc.git@efeaeb60296e15d842368d4cc9fe038b4b07ebcf"
# generate_data.py shells out to pycbc_create_injections, so the venv must be on PATH.
export PATH="$WORK/venv/bin:$PATH"
export PYTHONWARNINGS=ignore   # 2021 PyCBC emits many SyntaxWarnings on import
(cd /tmp && python -c "import pycbc, lal, torch; print('pycbc', pycbc.__version__, '| lal', lal.__version__, '| torch', torch.__version__)")

# -------------------------------------------------------------- stage 3: generate 1h of data
stage 3 "generate one hour of simulated noise + injections"
# Verified arguments from reading generate_data.py (2026-12-22):
#   -d/--data-set {1,2,3,4}   1-3 simulated noise, 4 real noise
#   -i/-f/-b                  injection / foreground / background output files
#   -s/--seed                 seed
#   --duration                total seconds, default 2592000
#   --generate-duration       chunk size, default 3600
#   --start-offset, --force, --verbose
cd "$MDC"
python generate_data.py \
  --data-set "$DATASET" \
  --output-injection-file  "$OUT/p0_injections.hdf" \
  --output-foreground-file "$OUT/p0_foreground.hdf" \
  --output-background-file "$OUT/p0_background.hdf" \
  --seed "$SEED" \
  --duration "$DURATION" \
  --verbose \
  --force

ls -lh "$OUT"/p0_*.hdf

# ------------------------------------------------------------------- stage 4: AresGW inference
stage 4 "run AresGW model 1 (pretrained weights ship with the repo — no training)"
# Upstream test.py is CUDA-or-CPU only, and its whitening is float64, which MPS lacks.
# scripts/aresgw_infer.py splits the model: float64 whitening on CPU, DAIN + ResNet on the GPU.
# Verified 2026-12-23 against upstream test.py on CPU: identical trigger times, stat within
# 1.4e-6, identical sensitivity curve; 9.8 s vs 764 s per file. Set ARES_DEVICE=cpu for the
# reference path. (Upstream test.py also needs --weights; its default raises UnboundLocalError.)
ARES_DEVICE="${ARES_DEVICE:-mps}"
cd /tmp
python "$PROJECT_DIR/scripts/aresgw_infer.py" --ares-dir "$ARES" --device "$ARES_DEVICE" \
  "$OUT/p0_foreground.hdf" "$OUT/p0_fgevents.hdf"
python "$PROJECT_DIR/scripts/aresgw_infer.py" --ares-dir "$ARES" --device "$ARES_DEVICE" \
  "$OUT/p0_background.hdf" "$OUT/p0_bgevents.hdf"

# --------------------------------------------------------------- stage 5: evaluate and plot
stage 5 "evaluate and plot"
cd "$MDC"
mkdir -p "$PROJECT_DIR/results"
python evaluate.py \
  --injection-file     "$OUT/p0_injections.hdf" \
  --foreground-events  "$OUT/p0_fgevents.hdf" \
  --foreground-files   "$OUT/p0_foreground.hdf" \
  --background-events  "$OUT/p0_bgevents.hdf" \
  --output-file        "$OUT/p0_eval.hdf" \
  --verbose --force

python contributions/sensitivity_plot.py \
  --files  "$OUT/p0_eval.hdf" \
  --output "$PROJECT_DIR/results/phase0_sensitivity.png" \
  --no-tex --force

echo
echo "=== PHASE 0 EXIT TEST ==="
echo "A plot at $PROJECT_DIR/results/phase0_sensitivity.png means the toolchain works."
echo "Do NOT read physics into it — one hour of simulated noise contains almost no signal,"
echo "so the curve will look bad. That is expected. The test is that it RAN."
echo
echo "Record what broke and what you changed in docs/\$(date +%F)_phase0_notes.md"
