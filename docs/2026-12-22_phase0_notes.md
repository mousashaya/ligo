# Phase 0 notes — 2026-12-22

**Result: PASSED.** The whole pipeline ran natively on the Mac Studio (Apple Silicon, no
container, no GPU). The plot is at `results/phase0_sensitivity.png`.

Data: one hour of simulated noise (`--data-set 1`, seed 42). Do not read physics into the
plot. Sensitive distance runs from ~2,900 to ~4,000 Mpc on clean Gaussian noise, the easy case,
versus the AUTh reference of 1,575 Mpc on real O3a noise. The exit test was only that
the pipeline ran.

Everything lives on the fast SSD, `/Volumes/Machine Learning/ligo/`:
`venv/` (814 MB), `repos/` (613 MB), `phase0/` (280 MB, data and logs). Total ≈ 1.7 GB.

## Timings — the main thing Phase 0 bought

| Step | Data | Wall time | Scaled to one 30-day dataset |
|---|---|---|---|
| `generate_data.py` (dataset 1, simulated) | 1 h | **52 s** (bg ~28 s, injection+fg ~24 s) | ~10 h, single process. Real noise (dataset 4) is untested and may differ. |
| AresGW `test.py`, **CPU** | 1 h, one file | **764 s** (12.7 min, ~5 cores busy) | 720 h × 2 files × 12.7 min ≈ **300 h**. **CPU is not viable for Phase 1.** |
| `evaluate.py` + `sensitivity_plot.py` | — | seconds | negligible |

**Consequence for Phase 1:** inference needs a GPU. Options are (a) MPS on the Mac Studio,
which shares the GPU with the other job, needs the user's OK, and needs a one-line device
change since `test.py` only checks for CUDA; or (b) a rented CUDA pod, which runs upstream code
unchanged. Data generation, by contrast, runs fine natively and is parallelisable by chunk.

## What broke, and what fixed it

1. **Homebrew Python is 3.14**, far too new for 2021 PyCBC. Installed `uv` (Homebrew), used
   a uv-managed **Python 3.9.25**.
2. **Python 3.10 does not work.** The challenge pins `python-ligo-lw==1.7.1`, whose C extension
   calls `PyLong_FromUnicode`, which Python 3.10 removed. Moving to 1.8.x breaks PyCBC (`ImportError:
   IDTypes`, removed in 1.8). So **Python ≤ 3.9 is required.**
3. **PyCBC's dependencies are unpinned**, so a fresh install pulls 2026 versions against Dec 2021
   code. Pins that were needed (see `scripts/phase0_constraints.txt`):
   - `astropy<5.0`: PyCBC uses `astropy.cosmology.parameters`, removed in 5.0.
   - `numpy<1.23`: astropy 4.3 uses `np.asscalar`, removed in 1.23.
   - `pegasus-wms<5.1`: omitted at first. `pycbc_create_injections` imports `Pegasus.api`.
4. **astropy 4.3.1 has no arm64 wheel, so it has to build from source**, which needs old build tools
   (`scripts/phase0_build_constraints.txt`: setuptools<60, markupsafe<2.1, jinja2<3.1) and
   `CFLAGS=-Wno-error=incompatible-function-pointer-types` because Apple clang 21 promotes an
   old C idiom to an error.
5. PyCBC installed with `--no-deps --no-build-isolation` from the pinned commit
   `efeaeb6` (2021-12-06). It builds cleanly. Reports version `0.0a8271`.
6. **`generate_data.py` ignores the exit status of `pycbc_create_injections`** (`subprocess.call`).
   When that subprocess failed, the script carried on and died later with a misleading
   "injection file not found". Worth knowing when debugging Phase 1.
7. **`test.py` does NOT load pretrained weights by default.** This corrects CLAUDE.md and the
   plan. The README says it does. The source defines a module-level
   `weights_path = 'trained_models/improved_d4_model/weights.pt'`, but `main()` also assigns
   `weights_path` inside an `if`, which makes it local, so running without `--weights` always
   raises `UnboundLocalError`. The bug has been there since the first commit (fc83421, 2022-11-11).
   **Fix: always pass `--weights trained_models/improved_d4_model/weights.pt`.** That is AresGW
   model 1 (the README's intended default). `trained_models/d4_model/` is the original
   MLGWSC-1 Virgo-AUTH submission, used by `test_challenge_model.py`.
   - Open question for Phase 1: which of the two weights the AUTh robustness paper used.
     The plan assumes model 1 = `improved_d4_model`. Confirm from the paper or their GitLab
     before comparing to 2913 ± 23.
8. `test.py` selects `cuda:0` if present, else CPU. It never uses MPS, so it cannot touch the
   shared GPU by accident.

Environment frozen to `scripts/phase0_freeze.txt` (80 packages). Key versions: Python 3.9.25,
pycbc @efeaeb6, lalsuite 7.26.4 (lal 7.7.1), numpy 1.22.4, scipy 1.9.3, astropy 4.3.1,
h5py 3.8.0, python-ligo-lw 1.7.1, torch 2.8.0.

## Next

- Phase 1 stays gated on the plant-disease work.
- Before Phase 1: decide GPU route (MPS with the user's OK, or rented pod); confirm which weights
  AUTh used; check GWTC-6.0's effect; time one hour of `--data-set 4` generation once the 94 GB
  file is downloaded.

---

## Addendum 2026-12-23 — GPU (MPS) inference, end-to-end run

The user cleared the Mac Studio GPU for LIGO work.

**`scripts/aresgw_infer.py`** runs AresGW model 1 on Apple's GPU without modifying upstream code.
MPS has no float64, and upstream whitening is float64. So the wrapper splits the model:
PSD estimation and whitening stay on **CPU in float64** (upstream `Whiten`, unchanged), and
**DAIN + ResNet-54 run on the GPU** in float32, as they do upstream. All `test.py` parameters
are copied verbatim. `--weights` defaults correctly to `improved_d4_model`.

**Verified against upstream `test.py` on CPU** (same 1 h foreground and background):

| | upstream CPU | MPS wrapper |
|---|---|---|
| foreground clustered triggers | 3136 | 3136 |
| trigger times | — | 100% identical |
| ranking stat | — | max diff 1.4e-6 (float32 rounding) |
| FAR and sensitive-distance arrays | — | **bit-identical** |
| wall time per 1 h file | 764 s | **7–10 s** (~80× faster) |

**End-to-end:** `scripts/phase0_smoke_test.sh` ran as one script, all five stages, exit 0, in
**75 s** total (`PHASE0_OUT=/Volumes/Machine Learning/ligo/phase0_e2e`). It regenerated the
data from seed 42: the strain is bit-identical to the 2026-12-22 run and so is the sensitivity
curve. **Generation is deterministic.** That's good news for regenerating the AUTh datasets from
their published seeds.

Plots: `results/phase0_sensitivity.png`, `results/phase0_sensitivity_cpu_vs_mps.png`.

**Revised Phase 1 cost per 30-day dataset:** inference ≈ 720 h × 2 files × ~9 s ≈ **3.6 h on MPS**,
which is no longer the bottleneck. Generation (~10 h, simulated; real noise unmeasured) is the
bottleneck again, as the plan originally said. No rented GPU needed for inference.
