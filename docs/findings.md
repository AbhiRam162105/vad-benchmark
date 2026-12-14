# Findings

What each study found, in plain terms. Reproduce any of them with `vadbench analyze <study>`; the full tables and figures land in `results/analysis/` and `results/figures/`.

## Dataset, acoustics, constellations and the 10 ms classifier

Studies: `dataset, acoustics, constellation, lookahead`

*All studies use the full dataset: 160 movies, ≈39.7 h of audio from the Hugging Face mirror. The spectrum and constellation studies sample 20 clips, every 8th, spread across the set.*

**Data source**
- The mirror has all 160 clips. 158 are the full 15 min; 2 (`xO4ABy2iOQA`, `y7ncweROe9U`) are only the first 5 min, and the benchmark ignores their missing frames.
- The mirror's JSON labels agree with the official CSV on **100% of frames**, segment for segment. They're the CSV binarised. The CSV stays the ground truth because only it has the clean/music/noise split.

**Dataset shape**
- 40 h, 39,874 segments, fully labelled. At 10 ms frames the binary task is nearly balanced: **52.5% speech**. An always-say-speech classifier already scores **F1 ≈ 0.69**, so ROC-AUC is the more honest headline.
- Speech is mostly *not* clean. Noisy speech (25% of time) is nearly twice clean speech (14%), and noise is the dominant speech type in 101 of 160 movies.
- Movies vary widely (speech share 14%–87%). Pooled frame metrics lean toward talky films, so check the per-clip AUCs in `results.json`.

**Temporal structure**
- Segments are short: median 1.5–1.9 s, with ~25–30% of speech segments under 1 s. The binary label flips about **15 times a minute**. Heavy hangover or smoothing will blur these boundaries.
- Speech share is flat across the 15-minute window, so there's no positional bias.

**Acoustics**
- Loudness barely separates the classes. Median frame level is −36 dB for no-speech vs −32 (clean), −29 (noise) and −27 dB (music) for speech, with widely overlapping distributions. That's why the `energy` baseline is weak.
- Speech over music is the *loudest* speech condition. A loudness-driven detector gets it "right" for the wrong reason, and fires on music-only passages too.

**Constellation patterns**
- **Density:** non-speech gives about **6.6 peaks/s**, while speech gives **16–20 peaks/s**. Speech is a steady stream of new spectral events (syllables at ~4–5 Hz, each with several formants).
- **Placement:** non-speech peaks cluster low (median ≈ 660 Hz: rumble, hum, low score). Speech peaks sit higher (median ≈ 1.75–1.8 kHz) across 500–4000 Hz.
- **Pair geometry:** non-speech has a much larger share of *same-pitch* pairs (14% vs 8–10%), and that share grows with the time gap. Its energy sits on long stationary ridges, while speech formants keep moving. Speech over music sits in between (it inherits sustained notes).
- **As detectors:** each single pattern feature reaches only **AUC 0.55–0.72** per second (best: median peak frequency).

**Classifiers (`constellation` study, per second, scored on held-out movies)**
- **Constellation features combined:** logistic regression (0.715) does *no better* than the best single feature, because the cues interact rather than add. Gradient boosting learns those interactions (0.791), and the neighbouring seconds as context lift it to **0.820**. That's well above WebRTC (0.672) on the same seconds.
- **MFCCs are far stronger:** MFCCs + context alone reach **0.918**. Adding the constellation features on top barely moves it (**0.920**). Shuffling the constellation family in the combined model costs only 0.005 AUC, against 0.39 for the MFCC family. The peak skeleton is a *subset* of what MFCCs already describe (spectral shape), so it adds little once MFCCs are present.
- **Against Silero (0.949 on the same seconds):** a 20-movie gradient-boosted model on hand-crafted features gets within 0.03. The gap is mostly clean speech (0.959 vs 0.987) and noisy speech (0.901 vs 0.947). On **speech over music** it actually matches Silero (0.893 vs 0.888).

**Streaming classifier at 10 ms (`lookahead` study: causal features, same 20 movies, benchmark metrics)**
- Moving from 1-second to 10 ms decisions with past-only context costs accuracy: the MFCC classifier drops from 0.92 (per-second probe) to **0.869** frame AUC with no lookahead.
- **Lookahead buys accuracy and onsets:** at 50 ms lookahead (60 ms latency) it reaches 0.883 and misses 81% of each segment's first 200 ms. At 200 ms lookahead (210 ms latency) it reaches **0.913** and misses only 51%, with a median onset delay of 70 ms. That beats Silero on onsets (74% missed, 160 ms), but at 6× Silero's latency.
- **Silero (32 ms latency, 0.920) dominates the causal classifier** on every boundary metric: 160 vs 230 ms onset delay, 74% vs 91% of first 200 ms missed, and **11 vs 35 false triggers per minute**. Matching Silero's frame AUC needs about 200 ms of lookahead, and even then it fires 2.5× more false triggers.
- Onset clipping is large for *every* model at a 5% false-alarm budget. For a voice agent, a ~300 ms pre-roll buffer is needed whichever detector you choose. Some of this may be annotation boundaries starting slightly before audible speech (not verified).

**Benchmark (all 160 movies, causal, 10 ms frames; see `results/results.md`)**
- ROC-AUC: Silero **0.921** ≫ energy 0.723 > WebRTC-3 0.692 > WebRTC-1 0.626. With causal processing, a running-noise-floor energy detector beats WebRTC on movie audio.
- WebRTC can't get its false alarms down here: even its strictest setting flags 40% of non-speech frames.
- Silero at threshold 0.5 is **conservative**: precision 0.95, false-positive rate 4%, but recall 0.74, and only 0.67 for speech over music.

## Peak-frequency tracking

Studies: `peak_tracking`

*20 held-out movies (1.8 M frames), 10 ms decisions, causal features, scored with the benchmark's own metrics.*

**Precision**
- Sub-bin peak frequency is repeatable to ~0.002 Hz on a clean tone but biased by ~0.21 Hz (parabolic interpolation with a Hann window). The error grows to ~0.4 Hz at 10 dB SNR and ~1.4 Hz at 0 dB. **About one decimal place is real.** More digits measure the estimator, not the sound.

**What the trajectories show**
- In speech, the strongest peak draws **smooth gliding curves**: pitch harmonics and formants moving with the mouth. In non-speech it's a **scatter of disconnected points**, mostly below 500 Hz. Speech over music keeps the glides but adds long flat stretches (held notes).

**As a detector**
- Single trajectory features are weak on their own (frame AUC 0.50–0.62). The best is simply the peak's level (0.62) and frequency (0.58). Slope, jitter and jumps alone are near chance at 10 ms.
- Combined in a classifier, **peak tracking alone reaches AUC 0.834**, well above energy (0.730) and WebRTC (0.666), from one number per millisecond. The motion features only work *together*.
- **On top of MFCCs it adds very little:** 0.863 → 0.867. In the combined model, shuffling the peak features costs 0.014 AUC against 0.293 for MFCCs. Most of what the peak motion knows is already in the MFCCs' frame-to-frame changes.

**Against Silero (same frames)**
- Silero 0.920 vs MFCC + peak tracking 0.867. The gap is biggest on noisy speech (0.918 vs 0.844). On speech over music the gap is smallest (0.871 vs 0.848).
- **Boundaries are where the hand-built models fall short.** At 5% false alarms they detect onsets later (230 ms vs 160 ms median), miss more of each segment's first 200 ms (90% vs 74%), and fire 3× more false triggers per minute (35 vs 11). Frame AUC alone hides this.

**Verdict:** peak tracking is a genuinely informative, cheap, interpretable feature. It's the strongest non-learned-spectrum feature tried here, but it doesn't beat or meaningfully add to MFCCs, and neither closes the gap to Silero at the boundaries.
