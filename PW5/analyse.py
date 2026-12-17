import os
import numpy as np
import pandas as pd

VP = 6.2
VS = 3.6


def bandpass(x, fs, a, b):
    x = np.asarray(x, dtype=float)
    n = len(x)
    spec = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    spec[(np.abs(freqs) < a) | (np.abs(freqs) > b)] = 0.0
    return np.fft.ifft(spec).real


def envelope(x, fs, win_s):
    x = np.asarray(x, dtype=float)
    w = max(1, int(round(win_s * fs)))
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(np.abs(x), kernel, mode="same")


def analyse(csv_file, a=0.5, b=10.0, win_s=0.5):
    df = pd.read_csv(csv_file)
    t = df["time_s"].to_numpy(dtype=float)
    fs = 1.0 / (t[1] - t[0])

    z = df["Z"].to_numpy(dtype=float)
    n = df["N"].to_numpy(dtype=float)
    e = df["E"].to_numpy(dtype=float)

    z_f = bandpass(z, fs, a, b)
    n_f = bandpass(n, fs, a, b)
    e_f = bandpass(e, fs, a, b)

    env_z = envelope(z_f, fs, win_s)
    h_f = np.sqrt(n_f**2 + e_f**2)
    env_h = envelope(h_f, fs, win_s)

    p_thresh = 0.05 * np.max(env_z)
    idx_p = int(np.argmax(env_z > p_thresh))
    t_p = float(t[idx_p])

    after_p = t >= (t_p + 2.0)
    s_thresh = 0.10 * np.max(env_h)
    rel_idx_s = int(np.argmax(env_h[after_p] > s_thresh))
    idx_s = int(np.flatnonzero(after_p)[rel_idx_s])
    t_s = float(t[idx_s])

    r_km = float((t_s - t_p) / (1.0 / VS - 1.0 / VP))
    origin_time = float(t_p - r_km / VP)

    pgv_ms = float(np.max(np.sqrt(n**2 + e**2)))
    pgv_cms = float(pgv_ms * 100.0)
    mag = float((np.log10(pgv_cms) + np.log10(r_km) + 1.0) / 0.55)

    return {
        "event": os.path.basename(csv_file),
        "tP_s": round(t_p, 2),
        "tS_s": round(t_s, 2),
        "dt_s": round(t_s - t_p, 2),
        "R_km": round(r_km, 2),
        "origin_time_s": round(origin_time, 2),
        "PGV_cms": round(pgv_cms, 6),
        "M": round(mag, 3),
    }


def main():
    os.makedirs("results", exist_ok=True)
    rows = [
        analyse("data/seismogram_A.csv"),
        analyse("data/seismogram_B.csv"),
    ]
    pd.DataFrame(rows).to_csv("results/events.csv", index=False)


if __name__ == "__main__":
    main()
