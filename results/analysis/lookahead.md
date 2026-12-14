# A streaming classifier at 10 ms, and what look-ahead buys

20 movies × 90,000 frames × 58 features.


## Results (same movies, 10 ms frames, benchmark metrics)

|  | latency ms | ROC-AUC | AUC Clean | AUC +Music | AUC +Noise | FPR used | onset ms (median) | onset ms (p90) | first 200 ms clipped | segments missed | hangover ms | false triggers/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frame GB, lookahead 0 ms | 10 | 0.869 | 0.911 | 0.847 | 0.844 | 5.0% | 230 | 450 | 90.8% | 4.8% | 80 | 34.9 |
| frame GB, lookahead 50 ms | 60 | 0.883 | 0.924 | 0.861 | 0.860 | 5.0% | 180 | 400 | 81.1% | 4.5% | 80 | 33.3 |
| frame GB, lookahead 200 ms | 210 | 0.913 | 0.952 | 0.887 | 0.892 | 5.0% | 70 | 330 | 50.8% | 5.1% | 70 | 27.6 |
| silero (benchmark VAD) | 32 | 0.920 | 0.950 | 0.871 | 0.918 | 5.0% | 160 | 280 | 73.5% | 3.3% | 100 | 11.0 |
| webrtc_3 (benchmark VAD) | 30 | 0.666 | 0.680 | 0.665 | 0.655 | 44.6% | 180 | 290 | 70.9% | 0.5% | 110 | 45.8 |
| energy (benchmark VAD) | 10 | 0.730 | 0.790 | 0.664 | 0.712 | 5.0% | 170 | 330 | 84.4% | 13.5% | 20 | 40.5 |

![Accuracy and clipped onsets vs latency](../figures/lookahead/tradeoff.png)

![Reference labels and P(speech) on a held-out movie](../figures/lookahead/example.png)
