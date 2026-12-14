# AVA-Speech: the dataset


## 1. Overview

|  | value |
|---|---:|
| movies | 160 |
| labelled segments | 39,874 |
| total hours | 40.0 |
| clip window (s) | 900–1800 |
| unlabelled seconds (all clips) | 1.8 |

| label | segments | hours | median_seg_s | mean_seg_s | share_of_time |
|---|---:|---:|---:|---:|---:|
| NO_SPEECH | 17,624 | 19.01 | 1.48 | 3.88 | 47.5% |
| CLEAN_SPEECH | 6,433 | 5.65 | 1.84 | 3.16 | 14.1% |
| SPEECH_WITH_MUSIC | 5,311 | 5.31 | 1.93 | 3.60 | 13.3% |
| SPEECH_WITH_NOISE | 10,506 | 10.03 | 1.62 | 3.44 | 25.1% |

![Share of labelled time](../figures/dataset/label_share.png)


## 1b. Data source: the Hugging Face mirror

Mirror clips: 160 (4.57 GB). In official labels: 160. Missing from mirror: 0.

Clips shorter than the 15-minute window: `xO4ABy2iOQA` (5 min), `y7ncweROe9U` (5 min)

Frame agreement with the official CSV (binarised): median 100.00%, worst 100.00%. Segments: JSON 22,051 vs CSV speech 22,051. One-to-one: the JSON is the official CSV binarised, with the speech type dropped.


## 2. Segment durations

![Segment durations by label](../figures/dataset/segment_durations.png)

| label | count | mean | std | min | 10% | 25% | 50% | 75% | 90% | max | frac <0.5s | frac <1s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NO_SPEECH | 17624 | 3.88 | 10.00 | 0.00 | 0.81 | 1.01 | 1.48 | 2.83 | 7.22 | 251.38 | 0.01 | 0.23 |
| CLEAN_SPEECH | 6433 | 3.16 | 3.78 | 0.01 | 0.63 | 1.00 | 1.84 | 3.74 | 7.13 | 36.21 | 0.05 | 0.25 |
| SPEECH_WITH_MUSIC | 5311 | 3.60 | 5.38 | 0.02 | 0.64 | 1.04 | 1.93 | 4.00 | 7.82 | 108.94 | 0.05 | 0.23 |
| SPEECH_WITH_NOISE | 10506 | 3.44 | 5.74 | 0.02 | 0.52 | 0.84 | 1.62 | 3.68 | 7.91 | 132.58 | 0.09 | 0.31 |


## 3. Per-movie composition

![Label mix per movie](../figures/dataset/per_movie_mix.png)

|  | count | mean | std | min | 10% | 50% | 90% | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| speech share per movie | 160 | 0.525 | 0.161 | 0.144 | 0.302 | 0.549 | 0.716 | 0.870 |

|  | movies where this speech type dominates |
|---|---:|
| +Noise | 101 |
| Clean | 33 |
| +Music | 26 |


## 4. Transitions

![Transition probabilities](../figures/dataset/transitions.png)

Speech/non-speech boundaries per minute: median 15.0, range 5.9–25.6.


## 5. Speech across the clip timeline

![Speech by position in clip](../figures/dataset/timeline.png)


## 6. What the benchmark actually scores (10 ms frames)

|  | frames | share |
|---|---:|---:|
| NO_SPEECH | 6,842,599 | 47.5% |
| CLEAN_SPEECH | 2,035,163 | 14.1% |
| SPEECH_WITH_MUSIC | 1,910,729 | 13.3% |
| SPEECH_WITH_NOISE | 3,611,330 | 25.1% |
| IGNORED (unlabelled) | 179 | 0.0% |

Binary target: 7,557,222 speech vs 6,842,599 non-speech frames, positive rate 52.5%. An always-speech classifier scores F1 = 0.688 (the trivial floor).
