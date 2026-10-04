"""How close is the synthetic table to the real one, and how far does it stay from individual real rows?

Fidelity (lower is closer):
  Wasserstein distance per numeric column, divided by the real column's standard deviation
  Jensen-Shannon distance per column on the binned distributions (0 = identical, 1 = disjoint)
  correlation preservation: mean absolute difference between the real and synthetic Pearson / mutual-information matrices
Usefulness for ML (when a target column is named): train on synthetic, test on real held-out rows (TSTR).
Privacy, measured (not a guarantee): share of synthetic rows identical to a training row, and distance to the closest
training record, both compared with what real held-out rows show against the same training rows.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .profile import mutual_information


def _numeric(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def histogram(real: pd.Series, synth: pd.Series, bins: int = 20) -> dict[str, Any]:
    """Shares of both tables on a common set of bins (for the side-by-side chart and the JS distance)."""
    if pd.api.types.is_numeric_dtype(real) and real.nunique() > bins:
        lo, hi = float(real.min()), float(real.quantile(0.995))          # the long tail goes into the last bin
        edges = np.linspace(lo, hi if hi > lo else lo + 1, bins + 1)
        cut = lambda s: np.histogram(np.clip(s.dropna().astype(float), edges[0], edges[-1]), edges)[0]  # noqa: E731
        r, s = cut(real), cut(synth)
        labels = [f"{edges[i]:.4g} to {edges[i + 1]:.4g}" for i in range(bins)]
    else:
        rt, st = (x.astype("string").fillna("(missing)").astype(str) for x in (real, synth))
        order = list(rt.value_counts().index[:bins])
        extra = [c for c in st.value_counts().index if c not in order][: max(0, bins - len(order))]
        labels = [*order, *extra]
        r, s = (np.asarray([(x == c).sum() for c in labels]) for x in (rt, st))
        if len(rt) - r.sum() > 0 or len(st) - s.sum() > 0:
            labels.append("(all others)")
            r, s = np.append(r, len(rt) - r.sum()), np.append(s, len(st) - s.sum())
    rp, sp = r / max(r.sum(), 1), s / max(s.sum(), 1)
    return {"labels": labels, "real": [round(float(x), 5) for x in rp], "synthetic": [round(float(x), 5) for x in sp]}


def _ordinal(frames: list[pd.DataFrame]) -> list[np.ndarray]:
    """Rows as numbers on a common scale: numeric columns as ranks in [0, 1], categories as integer codes."""
    both = pd.concat(frames, keys=range(len(frames)))
    out = []
    for c in both.columns:
        if pd.api.types.is_numeric_dtype(both[c]):
            out.append(both[c].astype(float).rank(pct=True).fillna(-1.0).to_numpy())
        else:
            out.append(pd.factorize(both[c].astype("string").fillna("(missing)"))[0].astype(float))
    m = np.column_stack(out)
    sizes = np.cumsum([0, *map(len, frames)])
    return [m[a:b] for a, b in zip(sizes, sizes[1:])]


def closest_record(queries: np.ndarray, train: np.ndarray, categorical: np.ndarray, sample: int = 2000, seed: int = 0) -> np.ndarray:
    """Gower-style distance from each query row to its nearest training row: mean over columns of
    |rank difference| (numeric) or 0/1 mismatch (categorical)."""
    rng = np.random.default_rng(seed)
    q = queries[rng.choice(len(queries), min(sample, len(queries)), replace=False)]
    best = np.full(len(q), np.inf)
    for start in range(0, len(train), 4000):                                 # chunks keep memory small
        t = train[start:start + 4000]
        diff = np.abs(q[:, None, :] - t[None, :, :])
        diff[:, :, categorical] = (diff[:, :, categorical] > 0).astype(float)
        best = np.minimum(best, diff.mean(axis=2).min(axis=1))
    return best


def tstr(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame, target: str) -> dict[str, Any]:
    """Train on synthetic, test on real: AUC of the same classifier trained on each table, scored on held-out real rows."""
    classes = sorted(train[target].astype("string").dropna().unique())
    synth = synth[synth[target].astype("string").isin(classes)]          # e.g. a private "(other)" label has no real counterpart
    frames = [train, synth, holdout]
    code = {c: i for i, c in enumerate(classes)}
    ys = [f[target].astype("string").map(code).fillna(0).astype(int).to_numpy() for f in frames]
    xs = _ordinal([f.drop(columns=[target]) for f in frames])
    if len(classes) != 2 or len(set(ys[1])) != 2:
        return {"target": target, "note": "TSTR needs a two-class target present in both tables"}
    auc = {}
    for name, x, labels in (("real", xs[0], ys[0]), ("synthetic", xs[1], ys[1])):
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(x, labels)
        auc[name] = round(float(roc_auc_score(ys[2], clf.predict_proba(xs[2])[:, 1])), 4)
    return {"target": target, "auc_trained_on_real": auc["real"], "auc_trained_on_synthetic": auc["synthetic"],
            "auc_gap": round(auc["real"] - auc["synthetic"], 4)}


def evaluate(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    numeric = _numeric(train)
    columns = []
    for c in train.columns:
        h = histogram(train[c], synth[c])
        row: dict[str, Any] = {"name": c, "js_distance": round(float(jensenshannon(h["real"], h["synthetic"], base=2)), 4), "histogram": h}
        if c in numeric:
            sd = float(train[c].std()) or 1.0
            row["wasserstein_over_std"] = round(float(wasserstein_distance(train[c].dropna().astype(float), synth[c].dropna().astype(float))) / sd, 4)
        columns.append(row)
    corr_r = train[numeric].astype(float).corr().fillna(0).to_numpy()
    corr_s = synth[numeric].astype(float).corr().fillna(0).to_numpy()
    mi_r, mi_s = np.asarray(mutual_information(train)), np.asarray(mutual_information(synth[train.columns]))
    off = ~np.eye(len(train.columns), dtype=bool)
    tr, sy, ho = _ordinal([train, synth, holdout])
    categorical = np.asarray([c not in numeric for c in train.columns])
    keys = set(map(tuple, tr.round(9)))
    exact = lambda rows: float(np.mean([tuple(r) in keys for r in rows.round(9)]))  # noqa: E731
    dcr_s, dcr_h = closest_record(sy, tr, categorical), closest_record(ho, tr, categorical)
    return {
        "columns": columns,
        "summary": {
            "mean_js_distance": round(float(np.mean([c["js_distance"] for c in columns])), 4),
            "mean_wasserstein_over_std": round(float(np.mean([c["wasserstein_over_std"] for c in columns if "wasserstein_over_std" in c])), 4) if numeric else None,
            "pearson_mean_abs_diff": round(float(np.abs(corr_r - corr_s)[~np.eye(len(numeric), dtype=bool)].mean()), 4) if len(numeric) > 1 else None,
            "mutual_information_mean_abs_diff": round(float(np.abs(mi_r - mi_s)[off].mean()), 4),
        },
        "pearson": {"columns": numeric, "real": corr_r.round(3).tolist(), "synthetic": corr_s.round(3).tolist()},
        "mutual_information": {"columns": list(train.columns), "real": mi_r.round(3).tolist(), "synthetic": mi_s.round(3).tolist()},
        "privacy_checks": {
            "exact_copies_of_training_rows": {"synthetic": round(exact(sy), 5), "real_holdout_baseline": round(exact(ho), 5)},
            "distance_to_closest_training_row": {
                "synthetic_median": round(float(np.median(dcr_s)), 4), "holdout_median": round(float(np.median(dcr_h)), 4),
                "synthetic_5th_percentile": round(float(np.quantile(dcr_s, 0.05)), 4), "holdout_5th_percentile": round(float(np.quantile(dcr_h, 0.05)), 4)},
        },
        "ml_utility": tstr(train, synth, holdout, target) if target else None,
    }
