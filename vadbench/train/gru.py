"""Train the causal CRNN VAD (vadbench/gru.py) with 5-fold cross-validation by movie.

Same folds as train_mfcc_stream.py. In each fold, ~10% of the training movies are held out to pick the
best checkpoint (the fold's test movies are never used for any decision). Held-out test predictions go to
results/probs/gru/ for the benchmark; a final model on all movies goes to results/models/gru.pt.

  vadbench train gru
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .. import paths
from ..data import HOP, N_FRAMES, Dataset, frame_labels
from ..gru import CausalCRNN, gru_inputs
from ..models import _to_grid
from ..stream import CHUNK, CHUNK_S
CROP, BATCH, STEPS, EVAL_EVERY, LR = 312, 32, 1500, 250, 2e-3     # 312 chunks ≈ 10 s


def chunk_labels(segments, n_chunks):
    _, target = frame_labels(segments, N_FRAMES)
    centre = ((np.arange(n_chunks) * CHUNK + CHUNK // 2) / (HOP * 16000)).astype(int)
    return target[np.minimum(centre, N_FRAMES - 1)]


@torch.no_grad()
def predict(model, X, vs):
    model.eval()
    L = max(len(X[v]) for v in vs)
    xb = torch.zeros(len(vs), L, X[vs[0]].shape[1])
    for i, v in enumerate(vs):
        xb[i, : len(X[v])] = torch.from_numpy(X[v])
    logits, _ = model(xb)
    p = torch.sigmoid(logits).numpy()
    return {v: p[i, : len(X[v])] for i, v in enumerate(vs)}


def val_auc(model, X, y, vs):
    p = predict(model, X, vs)
    yy = np.concatenate([y[v] for v in vs]); pp = np.concatenate([p[v] for v in vs])
    return roc_auc_score(yy[yy >= 0], pp[yy >= 0])


def train(X, y, train_vs, val_vs, rng, log):
    model = CausalCRNN()
    allx = np.vstack([X[v] for v in train_vs])
    model.mu.copy_(torch.from_numpy(allx.mean(0))); model.sd.copy_(torch.from_numpy(allx.std(0) + 1e-5))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    best, best_state = -1, None
    for step in range(1, STEPS + 1):
        model.train()
        vs = rng.choice(train_vs, BATCH)
        starts = [rng.integers(0, len(X[v]) - CROP) for v in vs]
        xb = torch.from_numpy(np.stack([X[v][s:s + CROP] for v, s in zip(vs, starts)]))
        yb = torch.from_numpy(np.stack([y[v][s:s + CROP] for v, s in zip(vs, starts)]).astype(np.float32))
        logits, _ = model(xb)
        mask = yb >= 0
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], yb[mask])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % EVAL_EVERY == 0:
            auc = val_auc(model, X, y, val_vs) if len(val_vs) else 0
            log(f"  step {step}: loss {loss.item():.3f}  val AUC {auc:.3f}")
            if auc > best:
                best, best_state = auc, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    log = lambda s: print(s, flush=True)
    ds = Dataset(paths.DATA)
    vids = np.array(ds.videos)
    out = paths.CACHE / "gru"
    X, y = {}, {}
    for i, v in enumerate(vids, 1):
        X[v] = gru_inputs(ds.read(v))
        y[v] = chunk_labels(ds.segments[v], len(X[v]))
    log(f"inputs ready: {len(vids)} movies")

    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(vids, groups=vids), 1):
        tr_v = rng.permutation(vids[tr])
        n_val = max(1, len(tr_v) // 10)
        model, best = train(X, y, tr_v[n_val:], tr_v[:n_val], rng, log)
        p = predict(model, X, list(vids[te]))
        for v in vids[te]:
            np.save(out / f"{v}.npy", _to_grid(p[v], CHUNK_S, N_FRAMES))
        log(f"fold {k}/5: best val AUC {best:.3f}, wrote {len(te)} held-out movies")

    # Final model for live use: all movies, same recipe, 10% held out for checkpoint choice.
    all_v = rng.permutation(vids)
    n_val = len(all_v) // 10
    model, best = train(X, y, all_v[n_val:], all_v[:n_val], rng, log)
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), paths.MODELS / "gru.pt")
    log(f"final model saved (val AUC {best:.3f})")

