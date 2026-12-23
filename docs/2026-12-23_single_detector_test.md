# 2026-12-23 — Does AresGW require a signal in both detectors?

## Question

Classical searches demand coincidence: in double-detector time, a real signal must appear in
both H1 and L1 (nearly co-aligned, so similar amplitude, within ±10 ms). A time-slid background
containing a leftover real event presents exactly a one-detector chirp. If AresGW scores such
chirps highly, that would explain why one leftover event (GW190511) dominated the paper's
contamination effect.

## Method

`scripts/single_detector_test.py`. `generate_data.py` writes foreground = background noise +
injections (checked: fg − bg is nonzero only where signals are), so one-detector files can be
built exactly:

- `fg_H1only.hdf`: H1 from foreground, L1 from background
- `fg_L1only.hdf`: the reverse

All three foregrounds and the background are run through `scripts/aresgw_infer.py`
(improved_d4_model, MPS). For each injection more than 8 s from the data edges, take the best
clustered event within its tolerance window. "Found" = scores above the loudest background event.

Simulated Gaussian noise (`--data-set 1`), both detectors with the same PSD.

## Results

Run 1: Phase 0 data, 1 h, seed from the smoke test, 132 injections, loudest bg 0.9940.

| Signal in | Found | Loudest 5% of signals |
|---|---|---|
| Both | 26.5% (35) | 6/7 |
| H1 only | 6.1% (8) | 4/7 |
| L1 only | 10.6% (14) | 4/7 |

Run 2: 12 h, seed 7, 1597 injections, loudest bg 0.9998 (FAR 1 per 12 h). Generation 13.6 min,
inference 83 s per 12 h file.

| Signal in | Found |
|---|---|
| Both | 17.0% (271) |
| H1 only | 3.1% (~50) |
| L1 only | 6.0% (~96) |

Of the 271 found with both detectors, 18.1% are still found with H1 only and 35.1% with L1 only.

The `found(stat>0.5)` column in the raw output is not meaningful: AresGW emits ~1 clustered
trigger per second on noise (37k per 12 h), so nearly every injection window holds one by chance.

## Interpretation

- AresGW gives top-of-background scores to one-detector chirps. A coincidence search would
  reject all of them in double-detector time.
- Some loss for one-detector signals is expected in any search (half the network SNR² is gone),
  so the point is not the drop but that any survive.
- Consistent with, but does not prove, the paper's contamination mechanism.
- **Unexplained:** L1-only is found about 2× as often as H1-only (96 vs ~50), well beyond
  binomial noise. Either the network weights the two input channels unequally, or these
  injections are louder in L1 through antenna response. Needs per-detector optimal SNR to
  separate (compute with PyCBC from the injection parameters).

## Caveats

Simulated Gaussian noise; one model; 12 h background rather than a month; amplitude proxy
mchirp^(5/6)/distance ignores sky position and orientation.

## Follow-ups (Phase 2 candidates, need go-ahead)

1. Per-detector SNR for each injection, to explain the H1/L1 asymmetry and plot single-detector
   detection against single-detector SNR.
2. Repeat on real O3a noise (dataset 4) once Phase 1 data exists.
3. Coincidence fix: post-hoc requirement that both detectors carry signal, or training with
   one-detector chirps labelled as noise. Measure whether it reduces the contamination effect.
4. Literature check: whether Aframe or others already train against one-detector signals.

Data: `/Volumes/Machine Learning/ligo/single_det/` (regenerable from seeds; delete when done).
