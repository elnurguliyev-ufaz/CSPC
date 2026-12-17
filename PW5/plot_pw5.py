import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, find_peaks
from analyse import analyse, bandpass, envelope

os.makedirs("figures", exist_ok=True)

dA = pd.read_csv("data/seismogram_A.csv")
tA = dA["time_s"].to_numpy(dtype=float)
fs = 1.0 / (tA[1] - tA[0])

zA = dA["Z"].to_numpy(dtype=float)
nA = dA["N"].to_numpy(dtype=float)
eA = dA["E"].to_numpy(dtype=float)

zA_mm, nA_mm, eA_mm = zA * 1000.0, nA * 1000.0, eA * 1000.0

fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
for ax, sig, lbl, col in zip(
    axes, [zA_mm, nA_mm, eA_mm], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"], ["tab:blue", "tab:green", "tab:orange"]
):
    ax.plot(tA, sig, lw=0.6, color=col)
    ax.set_ylabel(lbl)
axes[0].set_title("Seismogram A: Three Channels (mm/s)")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig("figures/step1_channels_full.png", dpi=150)
plt.close()

mask60 = tA <= 60.0
fig, axes = plt.subplots(3, 1, figsize=(10, 6.0), sharex=True)
for ax, sig, lbl, col in zip(
    axes, [zA_mm[mask60], nA_mm[mask60], eA_mm[mask60]], ["Z 0-60s", "N 0-60s", "E 0-60s"], ["tab:blue", "tab:green", "tab:orange"]
):
    ax.plot(tA[mask60], sig, lw=0.7, color=col)
    ax.set_ylabel("mm/s")
    ax.set_title(lbl)
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig("figures/step1_zoom_60s.png", dpi=150)
plt.close()

N = len(zA)
XA = np.fft.fft(zA)
ampA = np.abs(XA) / N * 2.0
freqsA = np.fft.fftfreq(N, d=1.0 / fs)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(np.arange(N), ampA, lw=0.7)
axes[0].set_title("FFT Amplitude vs Array Index")
axes[0].set_xlabel("Index")
axes[0].set_ylabel("Amplitude (m/s)")

axes[1].plot(freqsA, ampA, lw=0.7, color="tab:red")
axes[1].set_title("FFT Amplitude vs fftfreq")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (m/s)")
plt.tight_layout()
plt.savefig("figures/step2a_fft_index_vs_freq.png", dpi=150)
plt.close()

zq = zA[mask60]
Nq = len(zq)
fq = np.fft.rfftfreq(Nq, d=1.0 / fs)
amp_q = np.abs(np.fft.rfft(zq)) / Nq * 2.0

f_full = np.fft.rfftfreq(N, d=1.0 / fs)
amp_full = np.abs(np.fft.rfft(zA)) / N * 2.0

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(fq[1:], amp_q[1:], alpha=0.85, label="Quiet first 60 s")
ax.loglog(f_full[1:], amp_full[1:], alpha=0.75, label="Whole record (300 s)")
ax.set_title("Spectrum (log-log, positive frequencies)")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (m/s)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/step2b_loglog_spectra.png", dpi=150)
plt.close()

zA_clean = bandpass(zA, fs, 0.5, 10.0)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(tA, (zA - zA_clean) * 1000.0, lw=0.6, color="dimgray")
ax.set_title("Removed Z (Raw Z minus 0.5-10 Hz Band-Pass)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("mm/s")
plt.tight_layout()
plt.savefig("figures/step3c_removed_noise.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(10, 4.2))
for w_s, col in [(0.05, "tab:purple"), (0.5, "tab:blue"), (5.0, "tab:red")]:
    ax.plot(tA, envelope(zA_clean, fs, w_s) * 1000.0, lw=1.0, color=col, label=f"window = {w_s} s")
ax.set_title("Filtered Z Envelopes Across Window Lengths")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Envelope (mm/s)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/step4_envelopes_windows.png", dpi=150)
plt.close()

resA = analyse("data/seismogram_A.csv")
tP_A, tS_A = resA["tP_s"], resA["tS_s"]
nA_f = bandpass(nA, fs, 0.5, 10.0)
eA_f = bandpass(eA, fs, 0.5, 10.0)
env_h_A = envelope(np.sqrt(nA_f**2 + eA_f**2), fs, 0.5)
peaks_h, _ = find_peaks(env_h_A)
t_max_h = float(tA[peaks_h[np.argmax(env_h_A[peaks_h])]])

fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
for ax, sig, lbl in zip(axes, [zA_mm, nA_mm, eA_mm], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(tA, sig, lw=0.6, color="dimgray")
    ax.axvline(tP_A, color="tab:blue", ls="--", lw=1.2, label="tP" if lbl == "Z (mm/s)" else None)
    ax.axvline(tS_A, color="tab:red", ls="--", lw=1.2, label="tS" if lbl == "Z (mm/s)" else None)
    ax.axvline(t_max_h, color="black", ls=":", lw=1.2, label="H env max" if lbl == "Z (mm/s)" else None)
    ax.set_ylabel(lbl)
axes[0].legend(loc="upper right")
axes[0].set_title(f"Arrivals on Seismogram A: tP={tP_A} s, tS={tS_A} s (H max at {t_max_h} s)")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig("figures/step5_arrivals.png", dpi=150)
plt.close()

f_sp, ts_sp, S_sp = spectrogram(zA, fs=fs, nperseg=256)
f_mask = f_sp <= 10.0
fig, ax = plt.subplots(figsize=(9.5, 4.5))
pcm = ax.pcolormesh(ts_sp, f_sp[f_mask], 10.0 * np.log10(S_sp[f_mask, :] + 1e-30), shading="auto")
ax.set_title("Spectrogram of Raw Z (0-10 Hz)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
plt.colorbar(pcm, ax=ax, label="Power (dB)")
plt.tight_layout()
plt.savefig("figures/step7_spectrogram_A.png", dpi=150)
plt.close()
