# Spectral-peak constellations as speech cues

271,989 peaks from 20 clips (every 8th full-length clip).


## 8.1 What the maps look like

![Five seconds of peaks for each label](../figures/constellation/maps.png)


## 8.2 Peak density and frequency placement

![Peak density and frequency](../figures/constellation/density.png)

| label | peaks_per_s | median_hz |
|---|---:|---:|
| NO_SPEECH | 6.6 | 656.2 |
| CLEAN_SPEECH | 16.1 | 1750.0 |
| SPEECH_WITH_MUSIC | 19.5 | 1789.1 |
| SPEECH_WITH_NOISE | 17.6 | 1781.2 |


## 8.3 Pair patterns (Δt, Δf)

![Pair geometry by label](../figures/constellation/pairs.png)

| label | pairs | flat share (|Δf|<63 Hz) | median |Δf| Hz | median Δt ms | rising share (Δf>0) |
|---|---:|---:|---:|---:|---:|
| NO_SPEECH | 664,562 | 0.143 | 750.000 | 200.000 | 0.423 |
| CLEAN_SPEECH | 223,618 | 0.083 | 875.000 | 200.000 | 0.451 |
| SPEECH_WITH_MUSIC | 167,130 | 0.096 | 843.750 | 190.000 | 0.446 |
| SPEECH_WITH_NOISE | 302,675 | 0.082 | 875.000 | 200.000 | 0.454 |

![Same-pitch pairs by time gap](../figures/constellation/tonal_persistence.png)


## 8.4 Do constellation patterns alone detect speech?

|  | ROC-AUC | higher means | AUC Clean | AUC +Music | AUC +Noise |
|---|---:|---:|---:|---:|---:|
| peaks/s | 0.668 | speech | 0.635 | 0.715 | 0.674 |
| median peak Hz | 0.722 | speech | 0.721 | 0.724 | 0.721 |
| share 200–3500 Hz | 0.547 | speech | 0.548 | 0.557 | 0.541 |
| flat-pair share | 0.626 | non-speech | 0.629 | 0.602 | 0.636 |


## 8.5 Combining the features: a per-second probe

18,000 seconds from 20 movies, 45.2% speech. 5-fold, grouped by movie.

|  | ROC-AUC | AUC Clean | AUC +Music | AUC +Noise |
|---|---:|---:|---:|---:|
| best single feature (median peak Hz) | 0.722 | 0.721 | 0.724 | 0.721 |
| Logistic regression | 0.715 | 0.724 | 0.695 | 0.718 |
| Gradient boosting | 0.791 | 0.804 | 0.759 | 0.795 |
| Gradient boosting + context | 0.820 | 0.848 | 0.770 | 0.819 |
| MFCC only + context (GB) | 0.918 | 0.959 | 0.887 | 0.897 |
| Constellation + MFCC + context (GB) | 0.920 | 0.959 | 0.893 | 0.901 |
| silero (benchmark VAD) | 0.949 | 0.987 | 0.888 | 0.947 |
| webrtc_3 (benchmark VAD) | 0.672 | 0.687 | 0.678 | 0.658 |
| energy (benchmark VAD) | 0.824 | 0.908 | 0.731 | 0.796 |

![Per-second probe vs benchmark VADs](../figures/constellation/probe.png)

AUC lost when each constellation feature is shuffled (one held-out fold):

|  | AUC lost |
|---|---:|
| peaks/s | 0.120 |
| flat-pair share | 0.083 |
| median peak Hz | 0.071 |
| share 200–3500 Hz | 0.012 |

Combined model, held-out fold AUC 0.914. AUC lost when a whole family is shuffled:

|  | AUC lost |
|---|---:|
| constellation (+context) | 0.005 |
| MFCC (+context) | 0.394 |
