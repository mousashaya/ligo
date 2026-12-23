"""Does AresGW require a signal in BOTH detectors?

build:   python -I single_detector_test.py build <foreground.hdf> <background.hdf> <outdir>
           writes fg_H1only.hdf (H1 from foreground, L1 from background) and fg_L1only.hdf.
           Valid because generate_data.py writes foreground = background noise + injections.
analyse: python -I single_detector_test.py analyse <injections.hdf> <bgevents.hdf> <fg.hdf>
           name=events.hdf [name=events.hdf ...]
           For each injection inside the data, the best clustered event within its tolerance
           window, and the fraction found above (a) the 0.5 trigger threshold and (b) the
           loudest background event (the FAR = 1 per data-duration threshold).
"""
import sys, os
import numpy as np, h5py

def build(fg, bg, out):
    with h5py.File(fg, "r") as F, h5py.File(bg, "r") as B:
        for keep in ("H1", "L1"):
            other = "L1" if keep == "H1" else "H1"
            path = os.path.join(out, f"fg_{keep}only.hdf")
            with h5py.File(path, "w") as O:
                for k, v in F.attrs.items(): O.attrs[k] = v
                for det, src in ((keep, F), (other, B)):
                    g = O.create_group(det)
                    for seg, ds in src[det].items():
                        d = g.create_dataset(seg, data=ds[()])
                        for k, v in ds.attrs.items(): d.attrs[k] = v
            print("wrote", path)

def analyse(inj, bgev, fg, runs):
    with h5py.File(fg, "r") as F:
        segs = [(ds.attrs["start_time"], ds.attrs["start_time"] + len(ds) * ds.attrs["delta_t"])
                for ds in F["H1"].values()]
    with h5py.File(inj, "r") as I:
        tc = I["tc"][()]; mc = I["mchirp"][()]; dist = I["distance"][()]
    # keep injections well inside the data (AresGW cannot see the first/last few seconds)
    m = np.zeros(len(tc), bool)
    for a, b in segs: m |= (tc > a + 8) & (tc < b - 8)
    tc, mc, dist = tc[m], mc[m], dist[m]
    with h5py.File(bgev, "r") as B: bgmax = B["stat"][()].max()
    print(f"{m.sum()} injections inside the data; loudest background event = {bgmax:.4f}\n")
    best = {}
    for name, ev in runs:
        with h5py.File(ev, "r") as E: t, s, v = E["time"][()], E["stat"][()], E["var"][()]
        b = np.zeros(len(tc))
        for i, x in enumerate(tc):
            k = np.abs(t - x) < v
            if k.any(): b[i] = s[k].max()
        best[name] = b
        print(f"{name:10s} found(stat>0.5) {np.mean(b > 0.5):6.1%}   "
              f"found(stat>loudest bg) {np.mean(b > bgmax):6.1%}   median best stat {np.median(b):.3f}")
    names = [n for n, _ in runs]
    if "both" in best:
        print("\nAmong injections found by 'both' above the loudest background event:")
        sel = best["both"] > bgmax
        for n in names:
            if n != "both":
                print(f"  {n:10s} still above it: {np.mean(best[n][sel] > bgmax):6.1%} of {sel.sum()}")
    # by loudness proxy: chirp mass^(5/6) / distance (amplitude scaling)
    amp = mc ** (5 / 6) / dist
    q = np.quantile(amp, [0, 0.5, 0.8, 0.95, 1])
    print("\nFound above loudest background, by amplitude quantile (mchirp^(5/6)/distance):")
    print("  bin         " + "".join(f"{n:>10s}" for n in names) + "      n")
    for lo, hi, lab in zip(q[:-1], q[1:], ["0-50%", "50-80%", "80-95%", "95-100%"]):
        k = (amp >= lo) & (amp <= hi)
        print(f"  {lab:10s}  " + "".join(f"{np.mean(best[n][k] > bgmax):10.1%}" for n in names) + f"   {k.sum():4d}")

if __name__ == "__main__":
    if sys.argv[1] == "build": build(*sys.argv[2:5])
    else: analyse(sys.argv[2], sys.argv[3], sys.argv[4], [a.split("=", 1) for a in sys.argv[5:]])
