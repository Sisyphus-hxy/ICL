"""Shared loading + metric helpers for the probe evals."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

FEAT_ROOT = pathlib.Path(__file__).resolve().parent / "outputs" / "features"


def load_index() -> pd.DataFrame:
    return pd.read_csv(FEAT_ROOT / "features_index.csv")


def feature_file(name: str) -> pathlib.Path:
    return FEAT_ROOT / f"{name}.npz"


def load_episode(name: str) -> dict:
    z = np.load(feature_file(name), allow_pickle=False)
    return {
        "pooled": z["pooled"].astype(np.float32),      # (n,768)
        "patch": z["patch"].astype(np.float32),        # (n,36,768)
        "px": z["px"].astype(np.float32),              # (n,768)
        "eef": z["eef"].astype(np.float32),            # (T,3)
        "phase": z["phase"].astype(np.int64),          # (n,)
        "init_obj_xyz": z["init_obj_xyz"].astype(np.float32),
        "meta": json.loads(z["meta"].item()),
    }


def l2n(x: np.ndarray, axis=-1, eps=1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ------------------------------------------------------------ features -----


def smooth(x: np.ndarray, w: int = 2) -> np.ndarray:
    """Temporal mean filter over tubelet axis (temporal aggregation variant)."""
    if w <= 0 or x.shape[0] < 2 * w + 1:
        return x
    c = np.cumsum(np.pad(x, ((w + 1, w), (0, 0)), mode="edge"), axis=0)
    return (c[2 * w + 1:] - c[: -(2 * w + 1)]) / (2 * w + 1)


def tprofile(pooled: np.ndarray, k: int = 10) -> np.ndarray:
    """Duration-invariant clip embedding: mean pooled per normalized-time bin."""
    n = pooled.shape[0]
    idx = np.clip((np.arange(n) / n * k).astype(int), 0, k - 1)
    return np.stack([pooled[idx == b].mean(0) for b in range(k)]).reshape(-1)


def clip_embed(pooled: np.ndarray) -> np.ndarray:
    return np.concatenate([pooled.mean(0), pooled.std(0)])


def retrieve(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """argmax-cosine support index for each query row."""
    return np.argmax(l2n(q) @ l2n(s).T, axis=1)


def retrieve_patchmatch(qp: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """Spatial-token matching on (n,36,768) grids: symmetric Chamfer cosine.
    For each query tubelet, score every support tubelet; return argmax."""
    qn = l2n(qp)                       # (q,36,768)
    sn = l2n(sp)                       # (s,36,768)
    # pairwise patch sims: (q,s,36,36) via einsum, then chamfer mean
    sim = np.einsum("qid,sjd->qsij", qn, sn)
    cham = sim.max(axis=3).mean(axis=2) + sim.max(axis=2).mean(axis=2)
    return np.argmax(cham, axis=1)


# ---------------------------------------------------------------- DTW ------


def dtw_path(a: np.ndarray, b: np.ndarray, band: float = 0.3) -> np.ndarray:
    """Sakoe-Chiba DTW on (n,d),(m,d); returns (L,2) index path."""
    n, m = len(a), len(b)
    w = max(int(band * max(n, m)), abs(n - m) + 2)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    aa = a[:, None, :] - b[None, :, :]
    cost = np.sqrt((aa * aa).sum(-1))
    for i in range(n):
        lo = max(0, int(i * m / n) - w)
        hi = min(m, int(i * m / n) + w + 1)
        for j in range(lo, hi):
            D[i + 1, j + 1] = cost[i, j] + min(D[i, j + 1], D[i + 1, j], D[i, j])
    i, j, path = n - 1, m - 1, []
    while i >= 0 and j >= 0:
        path.append((i, j))
        step = np.argmin([D[i, j + 1], D[i + 1, j], D[i, j]])
        i, j = [(i - 1, j), (i, j - 1), (i - 1, j - 1)][step]
    return np.array(path[::-1])


def eef_tub(eef: np.ndarray, n_tub: int) -> np.ndarray:
    """(T,3) -> (n_tub,3): mean of each 2-frame block."""
    e = eef[: 2 * n_tub].reshape(n_tub, 2, 3).mean(1)
    return e
