# Practical Work 5 — Signal Processing: Where Was the Earthquake, and How Strong?

## Overview
This practical work analyses three-channel broadband seismic recordings (`Z`, `N`, `E` in `m/s`, sampled at $f_s = 100\text{ Hz}$, $\Delta t = 0.01\text{ s}$) for two regional earthquakes (`data/seismogram_A.csv` and `data/seismogram_B.csv`) using P-wave speed $v_P = 6.2\text{ km/s}$ and S-wave speed $v_S = 3.6\text{ km/s}$. The workflow is automated with `analyse.py`, `report.py`, and `Snakefile`.

---

## Summary of Earthquakes (`results/events.csv` and `results/report.txt`)

| Event | $t_P$ (s) | $t_S$ (s) | $\Delta t = t_S - t_P$ (s) | Distance $R$ (km) | Origin Time $t_0$ (s) | PGV (cm/s) | Magnitude $M$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `seismogram_A.csv` | 108.42 | 144.08 | 35.66 | 306.13 | 59.04 | 1.510491 | 6.664 |
| `seismogram_B.csv` | 84.25 | 102.43 | 18.18 | 156.07 | 59.08 | 0.571129 | 5.364 |

- **Closer earthquake:** `seismogram_B.csv` ($R \approx 156.07\text{ km}$ vs. $306.13\text{ km}$).
- **Stronger earthquake:** `seismogram_A.csv` ($M \approx 6.664$ vs. $5.364$).

---

## Step-by-Step Analysis and Figures

### 1. Look at the Record
![Seismogram A Three Channels](figures/step1_channels_full.png)
![Seismogram A First 60s Zoom](figures/step1_zoom_60s.png)

- On `seismogram_A.csv`, the first, weaker P-wave arrival appears most clearly on the vertical channel `Z`, while the later, stronger S-wave arrival is largest on the horizontal channels `N` and `E`.
- In the first `60 s` zoom, the station is not completely dead-flat zero: low-amplitude background oscillations and small high-frequency jitter are present before the earthquake arrives.

### 2. The Spectrum: What Frequencies Are in the Record?
![FFT Amplitude vs Index and fftfreq](figures/step2a_fft_index_vs_freq.png)
![Log-Log Spectra Quiet vs Whole Record](figures/step2b_loglog_spectra.png)

- **What `fftfreq` adds & why the spectrum is mirrored around 0 Hz:** `np.fft.fftfreq(N, d=1/fs)` maps array indices to physical frequencies in Hz (positive frequencies up to $+f_s/2 = +50\text{ Hz}$ and negative frequencies down to $-50\text{ Hz}$). Because the input signal is real-valued, the discrete Fourier transform is conjugate-symmetric, so its magnitude (`np.abs(X)`) is mirrored around $0\text{ Hz}$.
- **Background noise & earthquake energy band:** The quiet first `60 s` shows background microseism/low-frequency energy and a high-frequency noise floor, whereas the whole record adds strong energy across the seismic band (roughly `0.5–10 Hz`, with P-wave energy extending higher than slower/later waves).

### 3. The Inverse Transform and a Manual Band-Pass Filter
![Removed Signal on Z](figures/step3c_removed_noise.png)

- **Why `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` matters:** Frequency-domain filtering only makes sense if transforming to frequency and back via `ifft` reconstructs the original time-domain signal without loss (up to floating-point precision); otherwise modifying spectrum bins would not correspond cleanly to modifying the time signal.
- **Justification of $a = 0.5\text{ Hz}$ and $b = 10\text{ Hz}$:** Setting $a = 0.5\text{ Hz}$ removes very slow baseline drift/microseism below the seismic signal band, while $b = 10\text{ Hz}$ suppresses higher-frequency noise above the main P/S seismic band.
- **What is in `Z_raw - Z_clean` ("what was removed"):** It contains the out-of-band components outside `0.5–10 Hz`—slow baseline drift/low-frequency motion and higher-frequency jitter/noise removed by the band-pass filter.

### 4. The Envelope: How Strong Is the Shaking at Each Moment?
![Filtered Z Envelopes Across Windows](figures/step4_envelopes_windows.png)

- **Too short window (`0.05 s`):** Too jagged/spiky, keeping rapid oscillation ripples that can trigger false threshold crossings or noisy peaks.
- **Too long window (`5.0 s`):** Over-smooths and smears the envelope forward/backward in time, shifting and broadening the arrival bumps so onset timing loses sharpness. A `0.5 s` window gives a clean envelope while preserving arrival timing.

### 5. Arrival Times: The Start of the Shaking, Not Its Maximum
![Detected Arrivals on Seismogram A](figures/step5_arrivals.png)

- For `seismogram_A.csv`, $t_P = 108.42\text{ s}$ and $t_S = 144.08\text{ s}$, whereas the horizontal envelope reaches its maximum at `152.03 s`.
- **Why using the maximum gives a wrong distance:** Seismic wave packets build up over time and peak well after the wave front first arrives (especially for stronger/longer-duration arrivals). Using the peak time instead of the onset time overestimates $\Delta t = t_S - t_P$, which directly inflates the computed distance $R$.

### 6. How Far Away Was the Earthquake?
- Using $R = \frac{t_S - t_P}{\frac{1}{v_S} - \frac{1}{v_P}}$ with $v_P = 6.2\text{ km/s}$ and $v_S = 3.6\text{ km/s}$:
  - `seismogram_A.csv`: $\Delta t = 35.66\text{ s} \Rightarrow R = 306.13\text{ km}$, origin time $t_0 = t_P - R/v_P = 59.04\text{ s}$.
  - `seismogram_B.csv`: $\Delta t = 18.18\text{ s} \Rightarrow R = 156.07\text{ km}$, origin time $t_0 = t_P - R/v_P = 59.08\text{ s}$.
- **Effect of a `1 s` uncertainty in $t_S$:** Since $\frac{1}{3.6} - \frac{1}{6.2} \approx 0.116487\text{ s/km}$, a $+1.0\text{ s}$ change in $t_S$ increases $R$ by $\frac{1.0}{0.116487} \approx 8.58\text{ km}$ (from `306.13 km` to `314.71 km` for Event A).

### 7. The Spectrogram: Which Frequencies, and When
![Spectrogram of Raw Z up to 10 Hz](figures/step7_spectrogram_A.png)

- **Wave arrival frequencies:** The earlier P-wave arrives with higher frequencies, while later S and surface waves carry stronger energy at lower frequencies.
- **What the spectrogram shows that a single full-record spectrum cannot:** A single FFT averages across the entire time series and loses *when* each frequency occurs; the spectrogram shows *both* frequency and time simultaneously, confirming the arrival order and frequency shift from P to S and later surface waves.

### 8. The Magnitude
- Using $\text{PGV} = \max\sqrt{N^2 + E^2}$ (in $\text{cm/s}$) over the raw record and $M = \frac{\log_{10}(\text{PGV}) + \log_{10}(R) + 1.0}{0.55}$:
  - `seismogram_A.csv`: $\text{PGV} = 1.510491\text{ cm/s}$, $M = 6.664$.
  - `seismogram_B.csv`: $\text{PGV} = 0.571129\text{ cm/s}$, $M = 5.364$.
- **Role of $\log_{10} R$ and effect of $+1$ magnitude unit:** $\log_{10} R$ corrects for geometric spreading/attenuation with distance; ignoring it when the same earthquake is recorded twice as far away would lower $\text{PGV}$ and produce a falsely smaller magnitude estimate. For a $+1.0$ increase in $M$ at the same distance $R$, $\log_{10}(\text{PGV})$ increases by $0.55$, so $\text{PGV}$ increases by a factor of $10^{0.55} \approx 3.55$.

### 9–10. Pipeline Scripts and Snakemake Automation
- `analyse.py` defines `analyse(csv_file)` (steps 3–8) and writes `results/events.csv`; `report.py` reads `results/events.csv` and writes `results/report.txt`; `Snakefile` defines `all`, `analyse`, and `report`.
- **(a) Delete `results/` and run `snakemake --cores 1`:** Both `analyse` and `report` run to generate `results/events.csv` and `results/report.txt`.
- **(b) Run `snakemake --cores 1` again:** Snakemake reports nothing to be done because all target outputs exist and are newer than their inputs.
- **(c) Change only wording in `report.py` and run again:** Only `report` (and `all`) reruns; `analyse` is skipped because its inputs and `results/events.csv` are unchanged.
- **(d) Change cut-off `b` in `analyse.py` and run again:** `analyse` reruns because `analyse.py` is newer than `results/events.csv`, and because `results/events.csv` is updated, `report` automatically reruns too. This is the exact dependency behaviour desired in a pipeline: downstream outputs refresh whenever upstream calculations change, while editing only formatting in `report.py` avoids recomputing the analysis unnecessarily.
