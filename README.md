# LIGO — Robustness of Gravitational-Wave Search Sensitivity Evaluations

How reliable are the sensitivity numbers that machine-learning gravitational-wave searches are
compared on? One 2025 preprint says: much less than the published figures imply. Varying nothing
but which month of detector noise you drew moves the detection count by a coefficient of
variation of **14.7–39.1%** at a false-alarm rate of 1/month. The same work found the benchmark
background was **contaminated with real gravitational-wave events** — removing a single one moved
the headline number from 2913 to 3471.

That study covers one algorithm, on one noise epoch, with ten dataset draws. This project
reproduces it, then extends it — most importantly to **O4 real noise, which no deep-learning
search has ever been evaluated on**.

Reference: [arXiv:2509.05283](https://arxiv.org/abs/2509.05283), Koloniari, Lazaridis, Paschalidis
and Stergioulas (Aristotle University of Thessaloniki).

| Folder | Contents |
|---|---|
| `docs/` | `plan.md` is the staged plan — read it first. Dated notes alongside it. |
| `docs/explainer/` | Illustrated primer: the pipeline, how the score is computed, glossary, reading list. Open `index.html` in a browser. |
| `scripts/` | Setup and run scripts |
| `results/` | Sensitivity plots (event and metric files are not committed) |

Large files (strain data, the Python environment, the upstream clones) live outside the repo,
under `$LIGO_WORK` (default `/Volumes/Machine Learning/ligo`). Peak working set is ~265 GB;
datasets are generated, evaluated and deleted, since the published seeds regenerate them exactly.

## Status

**Phase 0 passed (2026-12-23). Phase 1 passed (2026-12-24). Phase 2 matched-threshold test done (2026-12-27); O4 next.** The full
pipeline runs natively on Apple Silicon, with no container and no CUDA.

| Phase | What | Cost | Exit test |
|---|---|---|---|
| **0** ✅ | Prove the toolchain on simulated noise, 1 hour of data | Free, no big download | A sensitivity plot comes out without an error |
| **1** ✅ | Reproduce the AUTh reference result on O3a real noise | ~179 GB, ~14 h per dataset | Match the reference dataset: **2892** detections and **1574.94 Mpc** at FAR 1/month (3475 and 1590.60 Mpc once real events are removed) |
| **2** | Extend: matched-threshold test on all ten "both vary" datasets ✅; then **O4 real noise** | ~57 h for the ten; multi-TB for O4 | — |

What Phase 0 found, in brief (full record: [`docs/2026-12-22_phase0_notes.md`](docs/2026-12-22_phase0_notes.md)):

- **PyCBC from Dec 2021 needs Python 3.9** and 2021-era dependencies. Its own dependencies are
  unpinned, so a fresh install breaks. Working pins: `scripts/phase0_constraints.txt`.
- **AresGW's `test.py` does not load its default weights.** A variable-scope bug raises
  `UnboundLocalError` unless `--weights` is passed, contrary to its README.
- **AresGW runs on Apple's GPU** via [`scripts/aresgw_infer.py`](scripts/aresgw_infer.py). The float64
  whitening stays on the CPU, since MPS has no float64, and the network runs on MPS. Output matches
  upstream `test.py` on CPU, giving an identical sensitivity curve, and it runs ~80x faster.
- **Data generation is deterministic per seed:** regenerated strain is bit-identical.

What Phase 1 found (full record: [`docs/2026-12-24_phase1_results.md`](docs/2026-12-24_phase1_results.md)):

- **Every published number for the reference dataset reproduces** to within one injection or
  0.22 Mpc, using the paper's scoring logic ([`scripts/p1_score_auth.py`](scripts/p1_score_auth.py)).
- **The paper's two metrics use different thresholds.** Its detection counts sit at the loudest
  background event (zero false alarms above), its sensitive distances at the next one down (one
  above), although its own equations define both at the same FAR. On the reference month the
  loudest background event is the Livingston copy of the real event GW190511_125545.
- **The event-removal code's silent-skip path had no effect** on this dataset.
- Side test: AresGW gives top scores to chirps present in **one detector only**
  ([`docs/2026-12-23_single_detector_test.md`](docs/2026-12-23_single_detector_test.md)).

What Phase 2 found (full record: [`docs/2026-12-27_phase2_results.md`](docs/2026-12-27_phase2_results.md)):

- **All nine further "both vary" datasets reproduce** the paper's Tables 5, 6 and 9 to within 4
  detections and 0.44 Mpc, and the ten-dataset CV intervals match the paper's to 0.1 point.
- **At matched thresholds, sensitive volume varies as much as detection count** (11.8% vs 10.3%
  at the loudest background event). Distance looks 4.5x more stable in the paper's convention
  because of the cube root (x3) and its gentler threshold (x1.7).
- **The threshold drives the variation:** detection-count CV is 10.3% at the loudest background
  event, 6.6% one event lower, 1.7% at 100 above. Removing real events does not reduce it.
- Literature check: [`docs/2026-12-26_literature_check.md`](docs/2026-12-26_literature_check.md).

![Phase 0 sensitivity curve, CPU vs GPU](results/phase0_sensitivity_cpu_vs_mps.png)

## Quick start

Tested on macOS arm64 (M2 Max). Linux should work but is untested. Requires [`uv`](https://github.com/astral-sh/uv).

```sh
# Phase 0: clones upstream, builds the env, generates 1 h of simulated data,
# runs AresGW model 1, evaluates and plots to results/phase0_sensitivity.png
LIGO_WORK=/path/to/scratch bash scripts/phase0_smoke_test.sh
# ARES_DEVICE=cpu for the upstream-equivalent CPU path; cuda:0 is accepted but untested
```

## The two upstream repositories

| Repo | Purpose |
|---|---|
| [`gwastro/ml-mock-data-challenge-1`](https://github.com/gwastro/ml-mock-data-challenge-1) (branch `master`) | Data generation and evaluation. Apache-2.0. Dormant since 2022-09-23. |
| [`vivinousi/gw-detection-deep-learning`](https://github.com/vivinousi/gw-detection-deep-learning) (branch `master`) | AresGW model 1. Apache-2.0. **Pretrained weights included — no training needed** (`trained_models/improved_d4_model`). |

Plus [`gitlab.com/Alexandra1120/aresgw-variance`](https://gitlab.com/Alexandra1120/aresgw-variance)
for the AUTh seeds, offsets and real-event times, needed from Phase 1 onward.

## Why this is publishable even if the collaboration has done it internally

Independent groups publish on LIGO open data routinely — the OGC catalogs, the IAS pipeline,
61 third-party events absent from GWTC-3, and a "Community Catalogs" section on GWOSC's own
event portal for non-LVK authors. See [`docs/plan.md`](docs/plan.md).

## License

Apache-2.0, matching both upstream projects. `scripts/aresgw_infer.py` adapts code from AresGW
(Nousi et al., Apache-2.0); see its header.
