# LIGO / AresGW sensitivity-robustness project — staged plan

**Status: Phase 0 PASSED 2026-12-22 (`2026-12-22_phase0_notes.md`). Phase 1 PASSED 2026-12-24 (`2026-12-24_phase1_results.md`). Phase 2 authorized 2026-12-24; matched-threshold test DONE 2026-12-27 (`2026-12-27_phase2_results.md`).**
Written 2026-12-22. Everything below was verified on that date unless marked as an estimate.

---

## 1. What the project is

Reproduce, then extend, the one published study of how reliable gravitational-wave
search sensitivity numbers actually are.

The reference paper is **arXiv:2509.05283**, *Robustness of Sensitivity Evaluations for
Gravitational Wave Detection Algorithms* — Koloniari, Lazaridis, Paschalidis and
Stergioulas, Aristotle University of Thessaloniki. Four people, one department, arXiv
preprint only, no journal reference found as of 2026-12-22.

They generated 28 one-month datasets varying noise seeds, injection seeds and time
offsets, then re-ran the AresGW deep-learning search on all of them. Two findings:

1. **Sensitivity numbers move a lot with the data you happened to draw.** At a false-alarm
   rate of 1/month, varying only the injections gives a detection-count coefficient of
   variation of about 0.8–2.0%. Varying the *noise* gives **14.7–39.1%**. Sensitive
   distance is far more stable (under ~4% throughout), so the choice of metric can matter
   more than the choice of model.
2. **The MLGWSC-1 background was contaminated with real gravitational-wave events.**
   GWTC-2 events had been removed but 37 known events remained. Removing all of them moved
   the mean detection count from 2913 ± 23 to 3471 ± 27; GW190511_125545 is named as the main
   driver. For the reference dataset alone: 2892 becomes 3475. (Corrected 2026-12-23; this
   line previously said "± 273" and "that event alone".)

Their own stated limitations are the opening: **one algorithm (AresGW model 1), one noise
epoch (O3a), ten datasets per category.** MLGWSC-1 had multiple submissions. O4 strain is
now public. Aframe (MIT/LIGO Lab) ran online during O4c, but no independent or offline
evaluation of a deep-learning search on public O4 strain, and no robustness study on O4, has
been found (corrected 2026-12-26; see `docs/2026-12-26_literature_check.md`). AresGW model 2
(2024) and the December 2025 search paper (arXiv 2512.04516) are both still on O3.

### Why this is publishable as new

Independent groups publish on LIGO open data as a matter of routine:

- The **OGC series** (1-OGC through 4-OGC) are third-party catalogs from public data.
  3-OGC reported 57 signals, 4 of them new discoveries.
- The **IAS pipeline** reported 14 new binary-black-hole events in O3 with p_astro ≥ 0.5.
- **61 events appear in third-party catalogues that are not in the LVK's own GWTC-3.**
- The **GWOSC Event Portal now hosts "Community Catalogs"** — results published by authors
  outside the collaboration, on the collaboration's own portal.

Caveat: dcc.ligo.org has a public tier, so some internal LVK technical notes are citable
grey literature and a referee could point at one. That does not establish priority the way
a paper does.

---

## 2. Resources

### Code

| Thing | Where | Notes |
|---|---|---|
| AresGW model 1 | `github.com/vivinousi/gw-detection-deep-learning` (branch `master`) | **Pretrained weights ship with the repo** (`trained_models/improved_d4_model`). They do *not* load by default: pass `--weights` (upstream bug, see Phase 0 notes). No training required. |
| AresGW model 2 | `gitlab.com/niksterg/aresgw-o3` | The 2024 enhanced version (arXiv 2407.07820). |
| MLGWSC-1 challenge code | `github.com/gwastro/ml-mock-data-challenge-1` (branch `master`) | Apache-2.0. `generate_data.py`, `evaluate.py`, `contributions/sensitivity_plot.py`. **Dormant since 2022-09-23.** |
| AUTh reproduction metadata | `gitlab.com/Alexandra1120/aresgw-variance` | Noise and injection seeds, noise offsets, real-event times, injection files. |

**There is no MLGWSC-2.** The challenge repo has had no commit in four years and no
successor was announced anywhere searched. MLGWSC-1 has only ~46 citations in four years,
but the field is live: 11 citing papers in 2026, 8 in 2025. The common yardstick was
abandoned while the research continued — which is exactly the condition that makes a
re-evaluation worth doing.

### Data

| Thing | Where | Size |
|---|---|---|
| `real_noise_file.hdf` (O3a real noise) | `atlas.aei.uni-hannover.de/work/marlin.schaefer/MDC/real_noise_file.hdf` | **93.8 GB** (verified live 2026-12-22, HTTP 200, `Content-Length: 93826998797`, last modified Oct 2021) |
| `segments.csv` | same host, `/MDC/segments.csv` | 9.3 kB |
| O4 strain (for the extension) | GWOSC — gwosc.org | multiple TB; O4a, O4b, and an end-of-O4 release (arXiv 2612.24172) |
| O4 auxiliary channels | gwosc.org/O4/auxiliary/ | 14 Hanford + 11 Livingston channels for O4a/b, reportedly 23 for O4c, via OSDF. Not calibrated; can contain missing or corrupt values; not downloadable through the website or API. |

### Pipeline, from the AresGW README

1. `generate_data.py` from the challenge repo, run three times (train / validation / test).
   Each run produces three HDF5 files: background, injection parameters, foreground
   (= background + injections).
2. `utils/waveform_gen.py` — only needed for training.
3. `test.py` on the foreground file, then again on the background file.
4. `evaluate.py --injection-file ... --foreground-events ... --background-events ...`
5. `contributions/sensitivity_plot.py`

Key `generate_data.py` parameters, read from the source:
`sample_rate = 2048`, `duration` default `2592000` s (30 days), `--data-set 4` selects real
noise, `--start-offset`, `--seed`, `--generate-duration` default 3600 s (generates in
one-hour chunks).

---

## 3. Storage — exact

One strain file: `2048 Hz x 2 detectors x 2,592,000 s x 4 bytes = 42.5 GB`.
Each dataset needs a background *and* a foreground file.

| What | Size |
|---|---|
| `real_noise_file.hdf`, one-time prerequisite | 93.8 GB |
| One background or foreground file | 42.5 GB |
| **One complete dataset** (bg + fg) | **84.9 GB** |
| **Phase 1, single reproduction** (noise file + reference dataset) | **≈ 179 GB** |
| Category A — identical noise, varying injections (1 bg + 10 fg) | 467 GB |
| Category B — varying noise, identical injections (10 bg + 10 fg) | 849 GB |
| Category C — both vary (10 bg + 10 fg) | 849 GB |
| Full AUTh replication, 28 datasets, if all kept on disk | ≈ 2.17 TB generated, 2.26 TB with the noise file |

### Peak storage is NOT 2.26 TB — process datasets serially

The 28 datasets never need to be resident at once. The workflow is
**generate → infer → record metrics → delete**, and each dataset's output is a small events
file, not the strain. The AUTh group published their seeds, offsets and event times
precisely so datasets can be regenerated on demand, so keeping them is pointless.

```
 94 GB  real_noise_file.hdf   (keep permanently)
 85 GB  dataset being processed
 85 GB  next dataset, if generation is overlapped with inference
------
≈ 265 GB peak working set
```

### Where it goes (measured 2026-12-22)

| Volume | Interface | Format | Free |
|---|---|---|---|
| **Machine Learning** | **PCI-Express, Solid State: Yes** | APFS | **763 GiB** (80% full) |
| MLBackups | USB | APFS | 931 GiB (effectively empty) |
| Crucial X9 | USB | **ExFAT** | 909 GiB |
| Internal | — | APFS | 342 GiB |

**Use "Machine Learning" — it is the only true fast SSD.** 265 GB against 763 GiB free fits
comfortably; **no need to delete the SAR data.** MLBackups is the natural overflow if
datasets are ever kept resident for faster iteration — slower interface, but already APFS.

**Avoid Crucial X9 for this.** ExFAT has no journaling and poor macOS performance; it is a
bad target for 85 GB HDF5 writes. Reformat to APFS first if it is ever needed.

For reference, if space is ever genuinely needed on the fast SSD: SAR / radar imagery is
≈ 439 GiB (capella_open_data 79, umbra_open_data 78, s1_denmark 68, atrnet 43, ~21
`sar_ship_chips_*` dirs totalling 159, ShipRSImageNet 13); AIS maritime ≈ 126 GiB;
`chip_cache` ≈ 56 GiB. But the largest consumers are biodiversity, not SAR:
`gbif_images` 440 G, `gbif_images_recovered` 412 G, `cnalh_images_full` 250 G,
`from-lichenImages` 245 G, `italic_images` 213 G, `idigbio` 176 G.

---

## 4. Compute

**No training needed for reproduction** — the pretrained weights ship with the repo.

Estimates, not measurements (no published timings found):

- **Inference** is a sliding window over 60 detector-days through a 1-D ResNet-54 with a
  DAIN adaptive-normalisation layer — order 10^6 forward passes on ~8,700-sample
  two-channel inputs. Probably tens of minutes per dataset, and likely **I/O-bound rather
  than GPU-bound**, since it streams 85 GB.
- **Data generation is the real cost.** PyCBC injecting ~95,700 waveforms into 30 days of
  noise, with PSD estimation and 85 GB of HDF5 writes. Probably hours per dataset on one
  machine, CPU-bound.

**Measure generation time on the first dataset before committing to 28 of them.**

### Toolchain friction — budget days for this, not hours

1. **PyCBC on macOS, especially Apple Silicon, is historically painful.** The challenge repo
   pins a specific tested PyCBC build in `requirements.txt`. Plan to do data generation in
   a Linux container or on a rented box rather than natively.
2. **AresGW is CUDA-coded** — `--train-device cuda:0`, `CUDA_VISIBLE_DEVICES="0"`
   throughout. It may port to Apple's MPS backend but expect to debug it. Renting a GPU pod
   for inference-only work sidesteps both problems cheaply.

---

## 5. Staged plan

### Phase 0 — prove the toolchain. Free, and do this first.

Use `--data-set 1` (simulated noise, **no 94 GB download needed**) and `--duration 3600`
to generate one hour of data. Then run `test.py` on foreground and background,
`evaluate.py`, and `sensitivity_plot.py`.

This exercises the whole pipeline for a few hundred megabytes. If PyCBC installs and the
model runs, everything after is logistics. If it doesn't, you have spent a day instead of a
week.

**Exit test:** a sensitivity plot comes out the far end without an error.

### Phase 1 — the reproduction. ≈ 179 GB, a few hours of compute.

1. Download `real_noise_file.hdf` (94 GB, resumable — verify the transfer).
2. Pull the seeds, offsets and real-event times from the AUTh GitLab repo.
3. Generate the reference dataset: offset 0, noise and injection seed **2514409456**,
   dataset 4, ~95,700 injections.
4. Run inference, evaluate, and compare against the AUTh reference figures:

   | Reference dataset, FAR 1/month | As published (contaminated) | All known events removed |
   |---|---|---|
   | Detections | **2892** (of 95,719 injections) | **3475** |
   | Sensitive distance | **1574.94 Mpc** | **1590.60 Mpc** |

   (Paper Tables 1, 2, 7. 2913 ± 23 and 1574.6 ± 6.5 are means over the ten
   identical-noise datasets, not the reference dataset's own values. Corrected 2026-12-23.)

**Exit test:** generation is bit-for-bit deterministic, so aim for an exact match. Small
differences would point to the evaluation code, not the data. If they do, the harness is validated
and everything downstream is mechanical. If they don't, that is itself a finding, obtained
cheaply.

### Phase 2 — extension. The actual contribution.

Three directions, in increasing order of cost and value:

1. **More dataset draws** on O3a, to tighten the confidence intervals the AUTh paper leaves
   at up to 39% wide. Pure compute, no new data.
2. **Other MLGWSC-1 submissions** beyond AresGW. Their robustness analysis covers exactly
   one algorithm; the challenge had several. Needs each submission's code, which the
   challenge did not require participants to release — check availability per entry before
   counting on this.
3. **O4 real noise.** The headline. Note carefully: **the AEI noise file is O3a and cannot
   be reused.** Extending to O4 means building the equivalent yourself from GWOSC O4a/b/c
   strain — downloading, segment-selecting, quality-vetoing and packaging multiple TB into
   the challenge's HDF5 format.

   That is a substantial data-engineering job. It is also the most defensible part of the
   contribution, the part nobody has done, and the part that plays to actual strengths.
   Whoever builds that artefact owns the thing every subsequent O4 search evaluation uses.

---

## 6. Known risks

- **LVK is thousands of people** and detector characterisation is an entire working group.
  Some of what this project would find may already sit in internal technical notes nobody
  outside sees. Real risk, not sizeable from outside.
- **A dormant benchmark has no community momentum.** Reviving MLGWSC-1 for O4 is a service
  contribution and may be cited modestly regardless of its quality.
- **Phase 2 direction 2 may be blocked** — MLGWSC-1 explicitly did not require open source
  from participants.
- **Timing note:** GWTC-6.0 was released 2026-12-16, adding 100 events for a total of 490.
  A large new labelled event set has just landed; worth re-checking what it changes before
  starting.

## 7. Adjacent questions found unanswered, if the main line stalls

- **Cross-detector generalisation in glitch classification.** O3 glitch class rates differ
  enormously between sites — Fast Scattering 0.22/hr at Hanford versus 9.05/hr at
  Livingston; Tomte 0.23 versus 6.44. Authors only *suggest* site-specific classifiers. One
  notes retraining relabelled 42% of Livingston triggers versus 11% at Hanford. No
  quantitative train-on-H1 / test-on-L1 study found, and the Gravity Spy releases are
  already split per detector, so the experiment is a configuration change.
- **O3 to O4 transfer.** The O4 classifier paper says the earlier architecture "suffered
  poor generalization" but reports no cross-run numbers. The 2026 tabular benchmark concedes
  its analysis is "conducted on a single dataset, the Gravity Spy O3 catalog." No
  standardised leaderboard exists.
- Gravity Spy data: per-detector per-run CSVs for O1/O2/O3a/O3b; volunteer classifications
  through 2024-07-20 (Zenodo 13904422, 147 MB); training images (Zenodo 1476551 — **license
  ambiguous**, CC BY 4.0 on one mirror and CC0 on another; check before relying on it).
  No O4 machine-learning label release found.
