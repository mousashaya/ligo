# Literature check: ML searches on O4, robustness, coincidence (2026-12-26)

Web search plus reading of the key papers (some only in part; noted). Purpose: test the
project's claim that "nobody has evaluated a deep-learning GW search on O4 real noise".

## Result: that claim was wrong as worded

**Aframe** (MIT / LIGO Lab / Minnesota; Marx, Benoit, Chatterjee, Coughlin, Harris,
Katsavounidis et al.) ran **online during O4c**, 2025-08-28 to 2025-11-18, contributing 23
candidates. GWTC-6.0 (arXiv 2612.29074) notes it was online only: no offline O4 results. Its
published sensitivity work is on **O3** public strain:
- arXiv 2505.21261 (May 2025): full-O3 BBH search, 100 years of time-slide background, H1-L1
  coincident time only.
- arXiv 2607.01372 (Jul 2026): BNS extension; trained and evaluated on O3 strain.

Correct wording: no *independent* or *offline* evaluation of a deep-learning CBC search on public
O4 strain was found, and no robustness/variance study on O4 at all.

## Other O4 machine-learning work found
- DANTE (arXiv 2606.25702, 2608.15166): unsupervised anomaly ranking on O4a; detector
  characterization, not a CBC search.
- GWAK / GWAK2, MLy: unmodelled-burst searches; no O4 sensitivity numbers found.
- AresGW: nothing on O4 found (model 2 and arXiv 2512.04516 are O3).

## Robustness and evaluation papers
- AUTh, arXiv 2509.05283: still the only study of dataset-to-dataset variance.
- **Nagarajan & Messenger (Glasgow), arXiv 2501.13846** ("Identifying and Mitigating ML Biases
  for the GW Detection Problem", v2 Oct 2025, APS DOI 10.1103/zwj9-ycyz). Authors of **Sage**, whose
  MLGWSC-1 scoring code our `p1_score_auth.py` copies. Claims "existing detection sensitivity
  metrics are not reliable for machine-learning (ML) pipelines"; lists 11 biases including the
  chirp-mass weighting. In the portions read: no statement of how the FAR threshold is set, no
  dataset-to-dataset variance study, no time-slide contamination discussion. **Must be read in
  full before claiming novelty for the threshold-offset or cube-root points.**
- Nobody found reporting the threshold rule (0 vs 1 background events above) or detections and
  distance at different thresholds.

## Coincidence (relevant to our one-detector test)
- **Aframe already solves it**: "We enforce coincidence and coherence between detectors", and
  training muting the signal in one detector, labelled as noise (2607.01372).
- Nagarajan & Messenger name single-detector training as a requirement for live use.
- So our one-detector result is a finding about **AresGW and the MLGWSC-1 evaluation** (it
  explains how the contamination happens), not a new method. A "coincidence fix" for AresGW
  would repeat known practice; drop it as a novelty claim.

## Open in the Aframe papers too
Neither O3 Aframe paper says whether catalog events were removed from its time-slide background.
Neither reports the spread of sensitivity across datasets or injection sets.

## Implications
- Phase 3 is still plausible as an **independent robustness evaluation on public O4 strain**.
  Aframe (public code, ML4GW) is now the natural second model alongside AresGW.
- Before any write-up: read 2501.13846 in full (Sections IV-V and appendices not read).
