# 2026-12-24 — Phase 1 results: reproduction passes; the paper's two metrics use different thresholds

## Run

- Reference dataset: `--data-set 4`, offset 0, seed 2514409456, slide buffer 240 (default).
  Generation 8.0 h (18:57 → 02:56), bg 34 GB, fg 64 GB, exit 0.
- Inference: `scripts/aresgw_infer.py`, improved_d4_model, MPS. fg 29,805 s (8.3 h), bg 15,150 s
  (4.2 h): about 3.5× the Phase 0 estimate. Probably disk contention (the user was moving data
  off the same SSD overnight) plus real-noise slices; re-time before planning many datasets.
- 95,719 injections in the data (paper: 95,719). 2,066,000 fg and 2,065,141 bg clustered events.
- Scored with `scripts/p1_score_auth.py` (AUTh notebook logic, sage@251f6b03 helpers) and with
  MLGWSC-1 `evaluate.py`. The two agree exactly on sensitive distance.

## Comparison with the paper (Tables 1, 2, 7)

"k above" = number of background events scoring above the threshold. Detections use `>`.

| | Paper | Ours, 0 above | Ours, 1 / 10 / 100 above |
|---|---|---|---|
| 1/month detections | 2892 | **2892** | 3474 |
| 1/month distance (Mpc) | 1574.94 | 1479.75 | **1574.87** |
| 10/month detections | 3879 | 3880 (9 above) | 3880 |
| 10/month distance | 1632.87 | 1632.87 (9 above) | **1632.87** |
| 100/month detections | 5436 | 5437 (99 above) | 5442 |
| 100/month distance | 1816.48 | 1815.90 (99 above) | **1816.48** |
| Cleaned, 1/month detections | 3475 | **3474** (3475 with `>=`) | 3590 |
| Cleaned, 1/month distance | 1590.60 | 1574.87 | **1590.38** |

**Phase 1 exit test: PASSED.** Every published number is reproduced to within one injection
or 0.22 Mpc, once the threshold convention is identified. The remaining ±1 differences are
consistent with float differences between MPS and the authors' hardware: near a score of
0.9999 adjacent background thresholds are about 1e-7 apart, below the 1.4e-6 MPS-vs-CPU
difference measured in Phase 0.

Weights: improved_d4_model is confirmed as the paper's "model 1". No d4_model rerun needed.

## Finding: detections at k−1 background events above, distances at k

The paper's **detection counts** match the threshold with 0, 9 and 99 background events above
it (the notebook's printed `far_thresholds`, indices 0/9/99 of the descending background).
Its **sensitive distances** match the threshold with 1, 10 and 100 above (the notebook's `[1:]`
on the FAR-sorted arrays). So within one table row, the two metrics are at different
thresholds.

The paper's own definition says otherwise: Eq. (14) counts N_inj,F "at a FAR of F", and
Eqs. (16)–(17) compute sensitive distance from the same N_inj,F found injections. The paper
never states how the threshold is taken from the background (checked 2026-12-24).

Why this matters, on this dataset:

- At 1/month the loudest background event (score 0.9999876) is **GW190511_125545's Livingston
  copy**, slid to 1241614415.26. The published detection count (2892) uses that real event as
  its threshold. The published distance (1574.94) uses the next event down, so the distance
  is in effect already computed with GW190511 out of the way.
- That explains part of the paper's contrast between the metrics under contamination:
  detections 2892 → 3475 (+20%), distance 1574.94 → 1590.60 (+1%). At matched thresholds:
  - 0 above: detections 2892 → 3474 (+20%), distance 1479.75 → 1574.87 (+6.4%)
  - 1 above: detections 3474 → 3590 (+3.3%), distance 1574.87 → 1590.38 (+1.0%)
- The rest of the contrast is the cube root: S ∝ V^(1/3), so a 20% change in found volume is
  about 6% in distance. The paper does not mention this relation either.

**Implication, not yet tested:** the paper's headline that noise-driven variation is 14.7–39.1%
in detection count but under 4% in sensitive distance compares a loudest-event threshold with a
second-loudest-event threshold, and a volume with a cube root of a volume. With one month of
background, the loudest event is exactly where noise draws differ most. Testing it needs the
varying-noise datasets (fg + bg event lists) scored at matched thresholds.

## Event removal (the silent-skip check)

22 listed times (11 events × 2 detectors). 19 removed (13 in the ±0.5 s window, 6 in a narrow
window), **3 skipped with no trigger** and 0 ambiguous. The three skipped times
(1240302101.93, 1242740487.3, 1243931925.99) had no AresGW trigger (score > 0.5) within
±0.5 s, so there was nothing to remove. **The silent skip has no effect on this dataset.**
Honest negative.

The 11 events all appear as one-detector chirps (the H1 copy at its true time, the L1 copy at
the slid time). Their zeroed scores range from 0.50 to 0.99999, consistent with
`docs/2026-12-23_single_detector_test.md`.

## Files

`/Volumes/Machine Learning/ligo/p1_ref/`: inj.hdf, fg.hdf, bg.hdf (98 GB, regenerable in
8 h), ev_fg.hdf, ev_bg.hdf, score_contaminated.json, score_cleaned.json, eval_mdc.hdf.
Keep the event lists (small); fg/bg can go once no rerun is needed.

## The paper's own tables show the same offset (checked 2026-12-24)

Compare each dataset before cleaning (Tables 3–6) with after (Tables 8–9), at FAR 1/month. If
detections and distance shared a threshold, removing events would move both or neither. Instead:

| Dataset | Detections before → after | Distance before → after (Mpc) |
|---|---|---|
| Both vary, off 0, seed 4 (Table 5/6 → 9) | 2863 → 2863 | 1468.54 → **1599.10** |
| Identical inj, off 20 d, seed 3199 (Table 3/4 → 8) | 2307 → 2307 | 1480.37 → **1515.50** |
| Both vary, off 15 d, seed 12 (Table 5/6 → 9) | 2847 → 2847 | 1534.40 → **1534.12** |

The first two are what the offset predicts when a real event is the *second*-loudest
background event: it sets the distance threshold (1 above) but not the detection threshold (0
above). The third is a decrease, which removing background events cannot cause under any
threshold rule: possibly a transcription slip. Our runs of seeds 4 and 12 will show which.

All other rows are unchanged by cleaning in both metrics, or (the reference row) changed in both.

**Correction 2026-12-25: the seed 4 row is not evidence for the offset.** Our run of seed 4
reproduces the uncleaned numbers (2861 vs 2863; 1468.54 Mpc exact). But none of the listed real
events is among its loudest background events: its two loudest are at 1243288511.79 and
1244477372.07, neither near a listed time. So cleaning changes neither the 0-above nor the
1-above threshold, and our cleaned 1/month numbers equal the uncleaned ones (2861 / 1468.54).
Cleaning does change the 10-above threshold, and our cleaned distance there is **1598.66 Mpc**,
close to Table 9's 1599.10. The likeliest reading is that Table 9's seed 4 distance holds the
10/month value, i.e. a table error, not a threshold effect. The seed 3199 row (identical-injection
category) remains unchecked; we cannot generate that category. Seed 12 is still to run.

## Phase 2 started 2026-12-24 (user go-ahead)

Matched-threshold test on the nine "both vary" datasets (Tables 5, 6, 9; slide buffer 240, so
the stock generator reproduces them). `scripts/p2_dataset.sh` runs each end to end; two lanes in
parallel; outputs in `/Volumes/Machine Learning/ligo/p2/`. The "identical injections" category
needs slide buffer 900, which `generate_data.py` does not expose; the paper says the stock script
was used, so how they set it is undocumented.

### First Phase 2 results (2026-12-25)

Seed 2371's first run failed at start-up (PyTorch shared-memory manager timeout when both lanes
began inference within two minutes); `p2_dataset.sh` now records finished generation (`gen.ok`),
retries inference once, and writes events via a temp file. Rerun OK.

| Dataset | Paper N / S (1/month) | Ours N@0 / S@1 | Ours matched: N, S at 0 above → at 1 above |
|---|---|---|---|
| off 0, seed 4 | 2863 / 1468.54 | 2861 / 1468.54 | 2861, 1464.02 → 2884, 1468.54 |
| off 5 d, seed 2371 | 2618 / 1595.04 | 2617 / 1595.04 | 2617, 1436.49 → 3605, 1595.04 |
| — cleaned, seed 2371 | 2618 / 1595.04 | 2617 / 1595.04 | unchanged (no listed event near the loudest) |

10/ and 100/month also match to within 2 detections and 0.12 Mpc. Seed 2371 shows how much
rides on a single background event: moving the threshold from the loudest to the second-loudest
background event changes detections by 38% (2617 → 3605) and distance by 11%.

### Six datasets done (2026-12-26)

Seeds 4, 2371, 12, 7419, 102 and 1823 all reproduce Tables 5/6 to within 4 detections and 0.44
Mpc at 1/, 10/ and 100/month. Inference now runs ~81 min per file when the GPU is not shared.

**Seed 12 anomaly resolved: reproduction noise, not a typo.** Our seed-12 distance is 1534.09
Mpc both before and after cleaning (no listed event is near its loudest background events). The
paper reports 1534.40 before and 1534.12 after. Both are within our ±0.44 Mpc agreement band, so
the "decrease" is most likely two slightly different runs on the paper's side.

Interim (7 datasets incl. the reference, uncleaned), CV across datasets:
detections at 0 above 6.1%, at 1 above 7.2%; distance at 0 above 2.52%, at 1 above 2.58%.
Detections still vary ~2.5–3× more than distance at matched thresholds, close to the factor 3
the cube root alone predicts. Final numbers when all ten are in.
