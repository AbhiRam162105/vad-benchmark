"""Train the streaming MFCC + context VAD (vadbench/stream.py).

Cross-validated so it can sit in the benchmark fairly: 5 folds grouped by movie, and every movie's
predictions come from a model that never saw it. Held-out predictions are written to
results/probs/mfcc_stream/ (where the benchmark picks them up). A final model trained on all movies is
saved to results/models/mfcc_stream.joblib for live use.

  vadbench train mfcc_stream
"""
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .. import paths
from ..data import HOP, N_FRAMES, Dataset
from ..models import _to_grid
from ..stream import CHUNK, CHUNK_S, chunk_features


def new_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)


def main():
    ds = Dataset(paths.DATA)
    vids = np.array(ds.videos)
    out = paths.CACHE / "mfcc_stream"
    X, y = {}, {}
    for i, v in enumerate(vids, 1):
        X[v] = chunk_features(ds.read(v))
        _, target = ds.labels(v)
        centre = ((np.arange(len(X[v])) * CHUNK + CHUNK // 2) / (HOP * 16000)).astype(int)
        y[v] = target[np.minimum(centre, N_FRAMES - 1)]
        print(f"\rfeatures {i}/{len(vids)}", end="", flush=True)
    print()

    def stack(vs, step):
        rows = [(X[v][np.flatnonzero(y[v] >= 0)[::step]], y[v][np.flatnonzero(y[v] >= 0)[::step]]) for v in vs]
        return np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])

    out.mkdir(parents=True, exist_ok=True)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(vids, groups=vids), 1):
        Xtr, ytr = stack(vids[tr], step=2)
        clf = new_model().fit(Xtr, ytr)
        for v in vids[te]:
            p = clf.predict_proba(X[v])[:, 1]
            np.save(out / f"{v}.npy", _to_grid(p, CHUNK_S, N_FRAMES))
        print(f"fold {k}/5 trained on {len(ytr):,} chunks, wrote {len(te)} held-out movies")

    Xall, yall = stack(vids, step=2)
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(new_model().fit(Xall, yall), paths.MODELS / "mfcc_stream.joblib")
    print("saved final model to results/models/mfcc_stream.joblib")

