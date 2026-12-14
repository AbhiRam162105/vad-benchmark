"""How the labels sound: an example clip, loudness by label, and average spectrum by label."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import paths
from ..data import CONDITIONS, N_FRAMES, SR, Dataset
from .common import COLORS, SHORT, SPEECH, Report
from .dataset import load_label_table


def frame_spectra(a: np.ndarray, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    """(frames, bins) power spectrum in dB, Hann window, centred on nothing (frame k starts at hop * k)."""
    n = (len(a) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    X = np.abs(np.fft.rfft(a[idx] * np.hanning(n_fft), axis=1)) ** 2
    return 10 * np.log10(X + 1e-10)


def example_clip(r: Report, ds: Dataset, labels: pd.DataFrame):
    """One minute of the clip with the most balanced mix of speech conditions."""
    comp = labels.pivot_table(index="video", columns="label", values="dur", aggfunc="sum", fill_value=0)
    comp = comp.reindex(columns=CONDITIONS, fill_value=0)
    comp = comp.div(comp.sum(1), axis=0)
    pick = max(ds.videos, key=lambda v: comp.loc[v, SPEECH].min())
    t0, t1 = 60, 120
    seg = ds.read(pick)[t0 * SR:t1 * SR]
    cwin = ds.labels(pick)[0][t0 * 100:t1 * 100]

    fig, axes = plt.subplots(3, 1, figsize=(13, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 2, 0.35]})
    tt = np.arange(len(seg)) / SR + t0
    axes[0].plot(tt[::40], seg[::40], color="#52514e", lw=0.4); axes[0].set_ylabel("amplitude")
    axes[0].set_title(f"{pick} · {t0}–{t1}s into the clip")
    axes[1].specgram(seg, NFFT=512, Fs=SR, noverlap=352, cmap="magma", xextent=(t0, t1))
    axes[1].set_ylabel("Hz"); axes[1].set_ylim(0, 8000); axes[1].grid(False)
    ax = axes[2]
    for i, lab in enumerate(CONDITIONS):
        ax.fill_between(np.arange(len(cwin)) / 100 + t0, 0, 1, where=cwin == i, color=COLORS[lab],
                        label=SHORT[lab], step="post", linewidth=0)
    ax.set_yticks([]); ax.grid(False); ax.set_xlabel("seconds"); ax.set_xlim(t0, t1)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.9), frameon=False)
    fig.tight_layout()
    r.fig(fig, "example_clip", "Waveform, spectrogram and labels for one minute")


def loudness(r: Report, ds: Dataset):
    r.h("Loudness by label")
    rng = np.random.default_rng(0)
    levels = {lab: [] for lab in CONDITIONS}
    for v in ds.videos:
        fr = ds.read(v)[: N_FRAMES * 160]
        fr = fr[: len(fr) // 160 * 160].reshape(-1, 160)
        db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
        c = ds.labels(v, len(db))[0]
        for i, lab in enumerate(CONDITIONS):
            x = db[c == i]
            if len(x):
                levels[lab].append(rng.choice(x, min(len(x), 5000), replace=False))
    levels = {k: np.concatenate(v) for k, v in levels.items() if v}

    fig, ax = plt.subplots(figsize=(9, 3.2))
    bins = np.linspace(-90, 0, 80)
    for lab, x in levels.items():
        ax.hist(x, bins=bins, density=True, histtype="step", lw=2, color=COLORS[lab], label=SHORT[lab])
    ax.set_xlabel("frame level (dBFS, 10 ms)"); ax.set_ylabel("density")
    ax.legend(frameon=False); ax.set_title(f"Loudness distribution by label · {len(ds.videos)} clips")
    r.fig(fig, "loudness", "Loudness by label")
    r.table(pd.DataFrame({SHORT[k]: pd.Series(v).describe(percentiles=[.1, .5, .9]) for k, v in levels.items()}),
            default="{:.1f}")


def spectra(r: Report, ds: Dataset):
    r.h("Spectral shape by label")
    clips = ds.videos[::8]
    spec = {lab: [] for lab in CONDITIONS}
    for v in clips:
        S = frame_spectra(ds.read(v))
        c = ds.labels(v, len(S))[0]
        for i, lab in enumerate(CONDITIONS):
            if (c == i).any():
                spec[lab].append(S[c == i].mean(0))
    freqs = np.fft.rfftfreq(512, 1 / SR)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for lab in CONDITIONS:
        if spec[lab]:
            ax.plot(freqs, np.mean(spec[lab], 0), color=COLORS[lab], lw=2, label=SHORT[lab])
    ax.set_xscale("log"); ax.set_xlim(60, 8000); ax.set_xlabel("Hz"); ax.set_ylabel("mean power (dB)")
    ax.legend(frameon=False); ax.set_title(f"Average spectrum by label · {len(clips)} clips")
    r.fig(fig, "spectra", "Average spectrum by label")


def main():
    r = Report("acoustics", "How the labels sound")
    ds = Dataset(paths.DATA)
    labels = load_label_table(paths.DATA / "labels.csv")
    example_clip(r, ds, labels)
    loudness(r, ds)
    spectra(r, ds)
    r.write()
