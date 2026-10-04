"""Structural profiler: what is in the table, column by column, and how the columns depend on each other."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

from .pii import detect_column

MAX_ROWS_FOR_MI = 20_000


def kind_of(s: pd.Series) -> str:
    """integer | float | categorical | text | id"""
    values = s.dropna()
    if values.empty:
        return "categorical"
    unique = values.nunique() == len(values) and len(values) > 20
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_numeric_dtype(s):
        whole = bool(np.all(np.mod(values.to_numpy(dtype=float), 1) == 0))
        return "id" if unique and whole else "integer" if whole else "float"
    text = values.astype(str)
    if unique:
        return "id" if text.str.len().mean() < 24 and not text.str.contains(" ").any() else "text"
    return "text" if values.nunique() > 0.5 * len(values) and text.str.len().mean() > 25 else "categorical"


def codes_for(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Every column as small integer codes (numeric columns cut into quantile bins): the common ground for
    comparing columns of different types."""
    out: dict[Any, Any] = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > bins:
            out[c] = pd.qcut(s, bins, labels=False, duplicates="drop").fillna(-1).astype(int)
        else:
            out[c] = pd.factorize(s.astype("string").fillna("(missing)"))[0]
    return pd.DataFrame(out)


def entropy(codes: pd.Series) -> float:
    p = codes.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log(p)).sum())


def mutual_information(df: pd.DataFrame) -> list[list[float]]:
    """Normalised mutual information between every pair of columns: 0 = unrelated, 1 = one determines the other."""
    codes = codes_for(df.sample(min(len(df), MAX_ROWS_FOR_MI), random_state=0))
    cols = list(codes.columns)
    h = {c: entropy(codes[c]) for c in cols}
    m = np.eye(len(cols))
    for i, a in enumerate(cols):
        for j in range(i + 1, len(cols)):
            b = cols[j]
            denom = min(h[a], h[b])
            m[i, j] = m[j, i] = mutual_info_score(codes[a], codes[b]) / denom if denom > 0 else 0.0
    return [[round(float(x), 4) for x in row] for row in m]


def functional_dependencies(df: pd.DataFrame, columns: list[str]) -> list[dict[str, str]]:
    """Pairs where each value of one column always comes with the same value of another (education -> education_num)."""
    found = []
    small = [c for c in columns if 1 < df[c].nunique() <= 200]
    for a in small:
        for b in small:
            if a != b and df[a].nunique() >= df[b].nunique() and len(df[[a, b]].drop_duplicates()) == df[a].nunique(dropna=False):
                found.append({"determinant": a, "dependent": b})
    return found


def profile(df: pd.DataFrame) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for name in df.columns:
        s = df[name]
        kind = kind_of(s)
        pii = detect_column(str(name), s) if kind in ("text", "id", "categorical") or not pd.api.types.is_numeric_dtype(s) else None
        col: dict[str, Any] = {"name": str(name), "kind": kind, "null_rate": round(float(s.isna().mean()), 4),
                               "distinct": int(s.nunique()), "unique": bool(s.nunique() == s.notna().sum() and len(s) > 1), "pii": pii}
        if kind in ("integer", "float"):
            v = s.dropna().astype(float)
            col.update(min=float(v.min()), max=float(v.max()), mean=round(float(v.mean()), 4), std=round(float(v.std()), 4),
                       quantiles=[round(float(q), 4) for q in v.quantile([0.05, 0.25, 0.5, 0.75, 0.95])])
        if kind == "categorical":
            top = s.astype("string").fillna("(missing)").value_counts(normalize=True).head(12)
            col["top"] = [[str(k), round(float(p), 4)] for k, p in top.items()]
        col["suggested_role"] = "pii" if pii else "drop" if kind == "text" else "id" if kind == "id" else "model"
        columns.append(col)
    modeled = [c["name"] for c in columns if c["suggested_role"] == "model"]
    numeric = [c["name"] for c in columns if c["suggested_role"] == "model" and c["kind"] in ("integer", "float")]
    constraints: list[dict[str, Any]] = [{"type": "unique", "column": c["name"]} for c in columns if c["unique"]]
    constraints += [{"type": "non_negative", "column": c["name"]} for c in columns if c.get("min", -1) >= 0]
    constraints += [{"type": "functional_dependency", **fd} for fd in functional_dependencies(df, modeled)]
    return {
        "rows": int(len(df)), "columns": columns, "constraints": constraints,
        "pearson": {"columns": numeric, "matrix": [[round(float(x), 4) for x in row] for row in df[numeric].corr().fillna(0).to_numpy()]} if len(numeric) > 1 else None,
        "mutual_information": {"columns": modeled, "matrix": mutual_information(df[modeled])} if len(modeled) > 1 else None,
    }
