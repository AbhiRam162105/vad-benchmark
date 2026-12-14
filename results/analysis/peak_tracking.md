# Peak-frequency tracking as a VAD feature


## 1. How precise can the peak frequency be?

A 440.1234567891 Hz tone, 2 s, Hann window, parabolic interpolation on log magnitude.

| SNR dB | mean estimate Hz | bias Hz | spread (std) Hz | mean |error| Hz |
|---|---:|---:|---:|---:|
| 60 | 440.3317438271 | 0.2083 | 0.0015 | 0.2083 |
| 40 | 440.3317595885 | 0.2083 | 0.0166 | 0.2083 |
| 20 | 440.3312703091 | 0.2078 | 0.1566 | 0.2217 |
| 10 | 440.3250124594 | 0.2016 | 0.4919 | 0.4288 |
| 0 | 440.3095894622 | 0.1861 | 1.6539 | 1.3552 |


## 2. What the 1 ms trajectories look like

![Strongest peak every 1 ms, 3 s of each label](../figures/peak_tracking/trajectories.png)

1,800,000 frames from 20 movies.


## 3. Features

![Trajectory features by label](../figures/peak_tracking/features.png)

Single-feature frame-level AUC (speech vs non-speech), sign-flipped so it is ≥ 0.5:

|  | ROC-AUC | higher means |
|---|---:|---:|
| pk_db | 0.616 | speech |
| pk_hz | 0.584 | speech |
| pk_jitter_rel | 0.559 | non-speech |
| pk_jumps | 0.538 | non-speech |
| pk_jitter_hz | 0.519 | non-speech |
| pk_db_change | 0.511 | non-speech |
| pk_slope_hz_per_ms | 0.506 | non-speech |
| pk_range_hz | 0.502 | non-speech |


## 4. Classifiers at 10 ms

|  | latency ms | ROC-AUC | AUC Clean | AUC +Music | AUC +Noise | FPR used | onset ms (median) | onset ms (p90) | first 200 ms clipped | segments missed | hangover ms | false triggers/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| silero (benchmark VAD) | 32 | 0.920 | 0.950 | 0.871 | 0.918 | 5.0% | 160 | 280 | 73.5% | 3.3% | 100 | 11.0 |
| GB: MFCC + peak tracking | 10 | 0.867 | 0.906 | 0.848 | 0.844 | 5.0% | 230 | 440 | 90.5% | 3.9% | 80 | 35.6 |
| GB: MFCC only | 10 | 0.863 | 0.902 | 0.844 | 0.838 | 5.0% | 230 | 450 | 90.9% | 4.7% | 80 | 35.2 |
| GB: peak tracking only | 10 | 0.834 | 0.866 | 0.797 | 0.824 | 5.0% | 230 | 430 | 92.4% | 4.9% | 50 | 48.6 |
| energy (benchmark VAD) | 10 | 0.730 | 0.790 | 0.664 | 0.712 | 5.0% | 170 | 330 | 84.4% | 13.5% | 20 | 40.5 |
| webrtc_3 (benchmark VAD) | 30 | 0.666 | 0.680 | 0.665 | 0.655 | 44.6% | 180 | 290 | 70.9% | 0.5% | 110 | 45.8 |

![Peak tracking vs MFCC classifiers](../figures/peak_tracking/classifiers.png)

Combined model, held-out fold AUC 0.845. AUC lost when a whole family is shuffled:

|  | AUC lost |
|---|---:|
| MFCC | 0.293 |
| peak tracking | 0.014 |
