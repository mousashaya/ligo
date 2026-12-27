# Phase 2 results: matched-threshold test on the "both vary" datasets (2026-12-27)

## What was run

The ten "both vary" datasets of arXiv 2509.05283 (Tables 5, 6, 9): the Phase 1 reference month
plus nine more, each with its own time offset into O3a and its own injection/slide seed, slide
buffer 240 s. Each was generated with the stock MLGWSC-1 `generate_data.py --data-set 4`,
run through AresGW model 1 (`scripts/aresgw_infer.py`, MPS), and scored with
`scripts/p1_score_auth.py` (the AUTh notebook's scoring, plus both metrics at the same threshold).
Driver: `scripts/p2_dataset.sh`. Wall time 2026-12-24 16:14 to 2026-12-27 01:37 (about 57 h, two
lanes). Strain files were deleted after scoring; events, injections, segment layouts and scores
are kept in `/Volumes/Machine Learning/ligo/p2/`.

"k above" means the detection threshold sits at a background score with k background events
above it. The paper's convention: detections at k=0, distance at k=1 (Phase 1 finding).

## 1. Every dataset reproduces the paper

Differences ours minus paper, at 1/, 10/ and 100/month, in the paper's convention:

| Dataset (offset, seed) | ΔN | ΔS (Mpc) |
|---|---|---|
| 0 d, 4 | −2, 0, −2 | 0.00, 0.10, 0.12 |
| 5 d, 2371 | −1, 0, +1 | 0.00, 0.00, 0.08 |
| 15 d, 12 | 0, −2, 0 | −0.31, 0.07, −0.25 |
| 25 d, 7419 | +1, 0, −1 | 0.00, −0.18, 0.00 |
| 27 d, 1213 | −1, −2, −2 | 0.37, −0.27, −0.14 |
| 30 d, 102 | +2, −1, +3 | −0.16, −0.02, 0.15 |
| 35 d, 1823 | −4, +1, 0 | 0.44, 0.20, −0.21 |
| 41 d, 601 | +1, +1, 0 | 0.28, −0.37, −0.11 |
| 45 d, 1000000 | −3, −4, +4 | −0.25, 0.11, 0.22 |

Largest differences: 4 detections (0.14%) and 0.44 Mpc (0.03%). The ten-dataset CV confidence
intervals match the paper's to 0.1 percentage point: detections [7.1, 18.8]% vs paper
[7.1, 18.9]%; distance [1.58, 4.19]% vs paper [1.6, 4.2]%.

Minor, unexplained: the paper's "±" values (2797 ± 207, 1537.9 ± 25.2) are 0.714 times our
sample standard deviations (289, 35.3) for both metrics, while its CIs match ours. The paper
may report a different spread statistic.

Cleaned (Table 9): all match within the same tolerance except seed 4, whose 1599.10 Mpc is
most likely the 10/month value (ours 1598.66) entered in the 1/month column. The seed 12
"decrease after cleaning" is within reproduction noise (see `2026-12-24_phase1_results.md`).

## 2. Variation across datasets, at matched thresholds

Uncleaned (as published), n = 10, 95% chi-square intervals:

| k above | Detections mean ± sd | CV(N) | Distance mean ± sd (Mpc) | CV(S) | CV(volume ∝ S³) |
|---|---|---|---|---|---|
| 0 | 2796 ± 289 | **10.3%** [7.1, 18.8] | 1464.2 ± 60.2 | **4.11%** [2.83, 7.50] | 11.8% |
| 1 | 3227 ± 213 | **6.6%** [4.5, 12.1] | 1538.0 ± 35.3 | **2.29%** [1.58, 4.19] | 6.8% |
| 9 | 3909 ± 180 | 4.6% | 1638.0 ± 32.2 | 1.96% | 5.7% |
| 10 | 3965 ± 147 | 3.7% | 1645.4 ± 28.1 | 1.71% | 5.0% |
| 99 | 5244 ± 94 | 1.8% | 1796.8 ± 17.5 | 0.97% | 2.9% |
| 100 | 5251 ± 91 | 1.7% | 1797.6 ± 17.0 | 0.94% | 2.8% |

Cleaned: k=0 CV(N) 12.6%, CV(S) 4.73%; k=1 7.1%, 2.43%; deeper thresholds as above within
~0.7 points.

## 3. Findings

**(a) The paper's "distance is ~4–5× more stable than detections" is mostly two artefacts.**
In the paper's convention CV(N) = 10.3% and CV(S) = 2.29%, a ratio of 4.5. Two things produce it:
- *Mismatched thresholds* (factor ~1.6–1.8): distance was measured at the gentler k=1. At the
  same threshold the ratio is 2.5 (k=0) or 2.9 (k=1).
- *The cube root* (factor ~3): distance is the cube root of volume, so its CV is one third of
  the volume's. The physical quantity, sensitive volume, varies about as much as the detection
  count at every threshold (11.8% vs 10.3% at k=0; 6.8% vs 6.6% at k=1).

So "the choice of metric can matter more than the choice of model" does not survive: at the same
threshold, sensitive volume and detection count vary about equally. Distance only looks stable
because of the cube root.

**(b) The threshold's depth drives most of the variation.** Detection-count CV falls from
10.3% (threshold at the loudest background event) to 6.6% (second loudest), 3.7% (10 above),
1.7% (100 above). A 1/month threshold set from one month of background rests on a single extreme
noise event, and that single event is the dominant source of instability. Moving from 0 to 1
above changes detections per dataset by 0.7% to 52.9% (seed 601: 2159 → 3301).

**(c) Contamination does not cause the variation.** Removing the listed real events slightly
*increases* the spread at k=0 (CV 10.3% → 12.6%). In 9 of 10 datasets no listed event is among
the loudest background events at all; the reference month is the exception (GW190511).

## Caveats

- One model (AresGW model 1), one noise epoch (O3a), one category ("both vary"). The paper's
  headline 14.7–39.1% comes from the "identical injections" category (slide buffer 900 s), which
  the stock generator cannot reproduce; not tested here.
- n = 10: CV intervals are wide (roughly ×0.7 to ×1.8).
- The chi-square interval treats the mean as fixed; adequate at these CVs.
- Literature: Nagarajan & Messenger (arXiv 2501.13846) must be read in full before claiming
  novelty for (a) or (b). See `2026-12-26_literature_check.md`.

## Files
- `/Volumes/Machine Learning/ligo/p2/off*_seed*/score_{contaminated,cleaned}.json`
- `/Volumes/Machine Learning/ligo/p1_ref/score_*.json`, rescored 2026-12-27 with the matched output.
  Previous copies in `p1_ref/old/`; numbers unchanged.
