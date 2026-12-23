# Why this project — the scan that chose it (2026-12-22)

Five candidate areas were scanned in depth on one day. Four were rejected or ranked lower.
This note records the evidence so none of it is re-searched. All findings are from web
searches and repo/API checks on 2026-12-22; most papers were not opened in full.

## Final ranking

**LIGO > soil spectroscopy > batteries > CERN Open Data > infrared small target detection (closed).**

LIGO won for one reason: **it is the only area whose central gap survived checking.** In two
of the others the gap I had proposed turned out to be already filled, by work published
within the last few months.

## 1. Infrared small target detection — CLOSED

Reached by asking whether aircraft/missile data is open. Missile signature data is closed
permanently and structurally — the data *is* the secret. IRSTD is the open civilian proxy.

Already done: **arXiv 2509.16888, NeurIPS 2025** (Pang, Zhao, Zhang, Lu et al., DUT + Yale +
NTU) retrains **14 deep methods** from official codebases under one fixed protocol
(256x256, Adam 5e-4, 400 epochs), runs the full cross-dataset matrix, finds severe
degradation (DNA-Net hIoU 0.817 in-domain on NUDT, 0.383 on IRSTD-1k), proposes the hIoU
metric, and releases github.com/lartpang/PyIRSTDMetrics.

Licensing is also a blocker: SIRST v1 and open-sirst-v2 have **no LICENSE file at all**.
Only IRSTD-1K is explicitly MIT — the NeurIPS paper confirms it was "the only benchmark in
our study with explicit redistribution permissions."

## 2. CERN Open Data — best data, worst fit

Access barrier is gone: **NanoAOD** (2016+) needs no CMSSW or Docker, just `uproot` +
`awkward`. Verified one record via the API: `/JetHT/Run2016G-...-NANOAOD`, **120,688,407
events, 154 GB, license CC0-1.0** — public domain. CERN reports only "more than 70 research
papers" on CMS open data in a decade, for petabytes.

But: arXiv **2611.15274** (Nov 2026, two people at IIT Mandi) already found that JetClass
benchmark AUCs do not predict search performance — taggers with near-identical AUC differ by
**up to a factor of 3 in discovery significance**. And the remaining gap, evaluating on real
collision data, is blocked by the fact that **real jets have no labels**. That is why
everyone uses simulation. Closing it needs data-driven calibration in control regions —
established, expertise-heavy HEP methodology. Needs a collider physicist.

## 3. Batteries — tractable question, competitor 8 days ahead

Leakage framing already published with numbers (Frontiers 2026: R^2 0.88-0.98 -> 0.65-0.83
under leave-one-cell-out). Microsoft's **BatteryML (ICLR 2024) is archived** — last commit
2024-12-18 — but its own README shows PCR beating transformers, and shows that **pooling
chemistries makes most published methods worse than predicting the training mean**.

Then arXiv **2612.22685** (14 Dec 2026, PoliMi + Infineon) appeared: 260 datasets, 441
experiments, **14,436 cells** catalogued, leakage-safe split tooling, and a new leakage mode
(**twin leakage** — cells sharing a test condition; ~78% have one, so leave-one-cell-out is
itself insufficient). They **trained no models** and defer the measurement to a companion
study "in preparation." Do not race Infineon.

## 4. Soil spectroscopy — the runner-up, and still live

OSSL (~91,600 MIR + ~65,000 VisNIR scans, CC BY 4.0), LUCAS, national libraries. Ground
truth is a wet-chemistry lab value. Calibration transfer between instruments is crowded
(IEEE-SA P4005 standards group). **Validation protocol is not:** one VNIR study reports
random K-fold inflating R^2 by **0.73-0.99** versus site-blocked validation.

Genuine complication that makes it a real question rather than a cheap one: **Wadoux et al.**
argue that if calibration data come from a probability sample, random CV is unbiased and
spatial blocking is over-pessimistic — and LUCAS is close to a probability sample.

Unfilled: no spatial-vs-random CV head-to-head in the *spectral* setting; **no test of a
LUCAS-trained model outside Europe**; preprocessing as researcher degrees of freedom.

**Keep this as the fallback if LIGO stalls.** Cheapest test: pull the OSSL golden subset and
reproduce one published result under both random and site-blocked splits.

## 5. LIGO — chosen

See `plan.md`. The short version: the one evaluation-robustness paper that exists is a
four-person preprint covering **one algorithm on one noise epoch**, it publishes its seeds,
AresGW ships pretrained weights, **no MLGWSC-2 exists** (challenge repo dormant since
2022-09-23), and **no deep-learning search has ever been evaluated on O4 real noise**.

Structural reason it beats CERN: GW glitches and injections **have labels**, and the open
questions are about **evaluation protocol** — which is the user's actual expertise. At CERN
the open question is physics calibration, which is not.

## Brainstormed but never checked

Do not present these as vetted: neural PDE surrogates / SciML benchmarks (PDEBench — closest
to another good lead, weak-baseline critiques already exist), clinical physiological signals
(ECG / PhysioNet), distributed acoustic sensing, spike sorting in open electrophysiology,
low-cost air-quality sensor calibration.
