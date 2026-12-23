"""Plot GW150914 in H1 (top) and L1 (bottom): raw strain vs whitened + band-passed.

Usage: python -I plot_gw150914.py <dir with GWOSC 32 s 4 kHz HDF5 files> <out.png>
Data: https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/
"""
import sys, glob, os
import numpy as np, h5py
from scipy import signal
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_EVENT = 1126259462.4  # GPS merger time
d, out = sys.argv[1], sys.argv[2]

def load(ifo):
    f = glob.glob(os.path.join(d, f"{ifo[0]}-{ifo}_GWOSC_4KHZ_*.hdf5"))[0]
    with h5py.File(f, "r") as h:
        s = h["strain/Strain"][()]
        t0 = h["meta/GPSstart"][()]; dt = h["strain/Strain"].attrs["Xspacing"]
    return t0 + dt * np.arange(len(s)) - T_EVENT, s, 1 / dt

def whiten_bandpass(s, fs, lo=35, hi=350):
    f, psd = signal.welch(s, fs, nperseg=int(4 * fs))           # noise spectrum
    win = signal.windows.tukey(len(s), 0.1)
    S = np.fft.rfft(s * win); fr = np.fft.rfftfreq(len(s), 1 / fs)
    w = np.fft.irfft(S / np.sqrt(np.interp(fr, f, psd)), len(s))  # flatten spectrum
    b, a = signal.butter(4, [lo, hi], btype="band", fs=fs)
    x = signal.filtfilt(b, a, w)
    edge = int(2 * fs)
    return x / np.std(x[edge:-edge])                            # unit = noise std

data = {ifo: load(ifo) for ifo in ("H1", "L1")}
fig, ax = plt.subplots(4, 2, figsize=(12, 12), gridspec_kw={"height_ratios": [1, 1, 1.1, 1]})
win = (-0.30, 0.08)
col = {"H1": "#c0392b", "L1": "#2471a3"}
filt = {}
for r, ifo in enumerate(("H1", "L1")):
    t, s, fs = data[ifo]
    m = (t > -2) & (t < 2)
    ax[r, 0].plot(t[m], s[m] * 1e19, color=col[ifo], lw=0.7)
    ax[r, 0].set_title(f"{ifo} raw strain (4 s)"); ax[r, 0].set_ylabel("strain ×1e-19")
    w = whiten_bandpass(s, fs); filt[ifo] = (t, w)
    m = (t > win[0]) & (t < win[1])
    ax[r, 1].plot(t[m], w[m], color=col[ifo], lw=1)
    ax[r, 1].set_title(f"{ifo} whitened, 35–350 Hz band-pass (0.38 s)")
    ax[r, 1].set_ylabel("noise std units")
    ax[r, 1].set_xlim(win)

# overlay: L1 shifted by +7 ms and inverted (detector distance and orientation)
tH, wH = filt["H1"]; tL, wL = filt["L1"]
m = (tH > win[0]) & (tH < win[1])
ax[2, 0].remove()
ov = ax[2, 1]; ov.remove()
ov = fig.add_subplot(4, 1, 3)
ov.plot(tH[m], wH[m], color=col["H1"], lw=1.2, label="H1")
mL = (tL + 0.007 > win[0]) & (tL + 0.007 < win[1])
ov.plot(tL[mL] + 0.007, -wL[mL], color=col["L1"], lw=1.2, alpha=0.8, label="L1, shifted 7 ms and inverted")
ov.set_xlim(win); ov.legend(loc="upper left")
ov.set_title("Both detectors, aligned: the same chirp, ~3000 km apart")
ov.set_xlabel("seconds from merger (GPS 1126259462.4)"); ov.set_ylabel("noise std units")
for a in (ax[1, 0], ax[1, 1]): a.set_xlabel("seconds from merger")
# time-frequency: the frequency sweeps upward as the black holes spiral in
for c, ifo in enumerate(("H1", "L1")):
    t, s, fs = data[ifo]
    f0, psd = signal.welch(s, fs, nperseg=int(4 * fs))
    fr = np.fft.rfftfreq(len(s), 1 / fs)
    w = np.fft.irfft(np.fft.rfft(s * signal.windows.tukey(len(s), 0.1)) / np.sqrt(np.interp(fr, f0, psd)), len(s))
    m = (t > -1) & (t < 0.5)
    f, tt, Z = signal.stft(w[m], fs, nperseg=int(fs / 16), noverlap=int(fs / 16) - 16)
    a = ax[3, c]
    P = np.abs(Z) ** 2; band = (f > 25) & (f < 400)               # scale colours in-band only
    a.pcolormesh(tt + t[m][0], f[band], P[band], shading="auto", cmap="viridis",
                 vmax=np.percentile(P[band], 99.5))
    a.set_ylim(20, 400); a.set_xlim(-0.5, 0.1)
    a.set_title(f"{ifo} time-frequency (whitened): frequency rises ~35 → 250 Hz")
    a.set_xlabel("seconds from merger"); a.set_ylabel("Hz")
fig.suptitle("GW150914, the first detection: raw data hides it, whitening reveals it", fontsize=13)
fig.tight_layout(); fig.savefig(out, dpi=130)
print("wrote", out)
