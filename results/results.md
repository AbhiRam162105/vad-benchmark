# AVA-Speech VAD results (160 clips)

## Overall (10 ms frames)

| model | latency ms | ROC-AUC | F1@0.5 | best F1 | P@0.5 | R@0.5 | FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| energy | 10 | 0.723 | 0.509 | 0.693 | 0.846 | 0.364 | 0.073 |
| webrtc_1 | 30 | 0.626 | 0.725 | 0.725 | 0.592 | 0.934 | 0.708 |
| webrtc_3 | 30 | 0.692 | 0.727 | 0.738 | 0.663 | 0.804 | 0.450 |
| silero | 32 | 0.921 | 0.830 | 0.854 | 0.950 | 0.738 | 0.043 |
| mfcc_stream | 32 | 0.912 | 0.837 | 0.840 | 0.854 | 0.821 | 0.154 |
| gru | 32 | 0.932 | 0.862 | 0.863 | 0.874 | 0.851 | 0.135 |
| silero+hmm | 32 | 0.923 | 0.834 | 0.860 | 0.935 | 0.752 | 0.057 |
| mfcc_stream+hmm | 32 | 0.910 | 0.834 | 0.837 | 0.827 | 0.840 | 0.193 |
| gru+hmm | 32 | 0.928 | 0.852 | 0.853 | 0.840 | 0.864 | 0.181 |

## Boundaries (each model at <= 5% frame false-positive rate, or its strictest point if it cannot reach that)

| model | FPR used | onset latency median ms | onset latency p90 ms | first 200 ms clipped | segments missed | hangover median ms | false triggers / min |
|---|---:|---:|---:|---:|---:|---:|---:|
| energy | 5.0% | 170 | 410 | 83.8% | 12.9% | 20 | 41.2 |
| webrtc_1 | 66.8% | 0 | 230 | 39.3% | 0.0% | 300 | 29.2 |
| webrtc_3 | 39.7% | 160 | 290 | 66.9% | 0.5% | 110 | 43.3 |
| silero | 5.0% | 150 | 280 | 72.3% | 3.3% | 90 | 10.2 |
| mfcc_stream | 5.0% | 200 | 420 | 84.5% | 4.5% | 90 | 18.6 |
| gru | 5.0% | 190 | 420 | 83.2% | 5.2% | 100 | 9.8 |
| silero+hmm | 5.0% | 210 | 390 | 87.2% | 5.8% | 130 | 1.9 |
| mfcc_stream+hmm | 5.0% | 300 | 610 | 95.0% | 7.7% | 110 | 9.4 |
| gru+hmm | 5.0% | 280 | 560 | 94.4% | 7.1% | 120 | 4.9 |

## ROC-AUC by condition (speech type vs. NO_SPEECH)

| model | Clean | +Music | +Noise |
|---|---:|---:|---:|
| energy | 0.790 | 0.680 | 0.708 |
| webrtc_1 | 0.615 | 0.637 | 0.625 |
| webrtc_3 | 0.704 | 0.689 | 0.686 |
| silero | 0.943 | 0.903 | 0.919 |
| mfcc_stream | 0.940 | 0.896 | 0.905 |
| gru | 0.956 | 0.920 | 0.926 |
| silero+hmm | 0.945 | 0.903 | 0.920 |
| mfcc_stream+hmm | 0.939 | 0.894 | 0.902 |
| gru+hmm | 0.952 | 0.915 | 0.921 |

## TPR at FPR = 0.315 (AVA-Speech paper metric)

| model | Clean | +Music | +Noise |
|---|---:|---:|---:|
| energy | 0.768 | 0.610 | 0.651 |
| webrtc_1 | 0.420 | 0.442 | 0.430 |
| webrtc_3 | 0.613 | 0.583 | 0.577 |
| silero | 0.929 | 0.890 | 0.910 |
| mfcc_stream | 0.941 | 0.895 | 0.904 |
| gru | 0.960 | 0.924 | 0.926 |
| silero+hmm | 0.935 | 0.893 | 0.913 |
| mfcc_stream+hmm | 0.948 | 0.897 | 0.905 |
| gru+hmm | 0.962 | 0.923 | 0.925 |

## Recall at threshold 0.5

| model | Clean | +Music | +Noise |
|---|---:|---:|---:|
| energy | 0.542 | 0.251 | 0.324 |
| webrtc_1 | 0.915 | 0.953 | 0.935 |
| webrtc_3 | 0.826 | 0.800 | 0.794 |
| silero | 0.830 | 0.673 | 0.720 |
| mfcc_stream | 0.880 | 0.788 | 0.806 |
| gru | 0.900 | 0.823 | 0.838 |
| silero+hmm | 0.840 | 0.688 | 0.737 |
| mfcc_stream+hmm | 0.898 | 0.807 | 0.825 |
| gru+hmm | 0.914 | 0.835 | 0.851 |
