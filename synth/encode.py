"""Turn a table into small integer codes and back.

Every modeled column becomes one categorical variable:
  categorical column -> one code per category (+ "(missing)")
  numeric column     -> frequent exact values ("spikes", such as 0 or 40) + quantile bins for the rest (+ missing)
Decoding draws a value uniformly inside the bin. This keeps the model simple (all outputs are categories) and
makes clear which facts about the data live OUTSIDE the model: the category lists and the bin edges.

Those lists and edges are normally read straight from the data, which is not covered by differential privacy.
For a column flagged force_dp they are derived privately instead:
  categorical: Laplace-noised counts; a category is kept only if its noisy count clears a threshold, the rest
               are merged into "(other)". This costs part of the privacy budget.
  numeric:     the user declares public bounds [lo, hi]; bins are an even grid inside them. Costs nothing.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MISSING, OTHER = "(missing)", "(other)"
MAX_BINS, MAX_SPIKES, SPIKE_SHARE, MAX_EXACT = 20, 30, 0.02, 100


@dataclass
class ColumnSpec:
    name: str
    kind: str                                   # "numeric" | "categorical"
    source: str                                 # "data" (not private) | "dp" | "declared"
    categories: list[str] = field(default_factory=list)
    spikes: list[float] = field(default_factory=list)
    edges: list[float] = field(default_factory=list)
    integer: bool = False
    has_missing: bool = False

    @property
    def size(self) -> int:
        if self.kind == "categorical":
            return len(self.categories)
        return len(self.spikes) + max(len(self.edges) - 1, 0) + int(self.has_missing)


def dp_categories(values: pd.Series, epsilon: float, delta: float, rng: np.random.Generator) -> list[str]:
    """Categories whose Laplace-noised count clears the threshold 1 + ln(1/(2 delta)) / epsilon. One person changes
    one count by one, so the released list is (epsilon, delta)-differentially private."""
    counts = values.value_counts()
    noisy = counts.to_numpy() + rng.laplace(0.0, 1.0 / epsilon, len(counts))
    threshold = 1 + math.log(1 / (2 * delta)) / epsilon
    return sorted(str(c) for c, n in zip(counts.index, noisy) if n > threshold)


def fit_column(s: pd.Series, numeric: bool, force_dp: bool, lo: float | None, hi: float | None, epsilon: float, delta: float,
               rng: np.random.Generator) -> ColumnSpec:
    name = str(s.name)
    if not numeric:
        text = s.astype("string").fillna(MISSING).astype(str)
        if force_dp:
            return ColumnSpec(name, "categorical", "dp", categories=[*dp_categories(text, epsilon, delta, rng), OTHER])
        return ColumnSpec(name, "categorical", "data", categories=sorted(text.unique()))
    v = s.dropna().astype(float)
    integer = bool(np.all(np.mod(v, 1) == 0))
    if force_dp:
        if lo is None or hi is None or hi <= lo:
            raise ValueError(f"{name}: a numeric column with force_dp needs public bounds lo < hi")
        if integer and hi - lo <= 100:                      # one bin per whole number: nothing is read from the data
            return ColumnSpec(name, "numeric", "declared", spikes=[float(x) for x in range(int(lo), int(hi) + 1)], integer=True, has_missing=True)
        return ColumnSpec(name, "numeric", "declared", edges=[float(x) for x in np.linspace(lo, hi, MAX_BINS + 1)], integer=integer, has_missing=True)
    shares = v.value_counts(normalize=True)
    if integer and len(shares) <= MAX_EXACT:                # few distinct whole numbers (age, hours): keep each exactly
        return ColumnSpec(name, "numeric", "data", spikes=sorted(float(x) for x in shares.index), integer=True, has_missing=bool(s.isna().any()))
    spikes = sorted(float(x) for x in shares[shares >= SPIKE_SHARE].index[:MAX_SPIKES])
    rest = v[~v.isin(spikes)]
    edges = [float(e) for e in np.unique(np.quantile(rest, np.linspace(0, 1, MAX_BINS + 1)))] if len(rest) else []
    if len(edges) == 1:                                     # one remaining value: treat it as a spike
        spikes, edges = sorted([*spikes, edges[0]]), []
    return ColumnSpec(name, "numeric", "data", spikes=spikes, edges=edges, integer=integer, has_missing=bool(s.isna().any()))


class Encoder:
    def __init__(self, specs: list[ColumnSpec]) -> None:
        self.specs = specs

    @property
    def cards(self) -> list[int]:
        return [s.size for s in self.specs]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), len(self.specs)), dtype=np.int64)
        for j, spec in enumerate(self.specs):
            s = df[spec.name]
            if spec.kind == "categorical":
                text = s.astype("string").fillna(MISSING).astype(str)
                index = {c: i for i, c in enumerate(spec.categories)}
                fallback = index.get(OTHER, index.get(MISSING, 0))
                out[:, j] = text.map(lambda x, index=index, fallback=fallback: index.get(x, fallback)).to_numpy()
                continue
            v = s.astype(float).to_numpy()
            n_spikes, n_bins = len(spec.spikes), max(len(spec.edges) - 1, 0)
            if n_bins:
                clipped = np.clip(np.nan_to_num(v, nan=spec.edges[0]), spec.edges[0], spec.edges[-1])
                codes = n_spikes + np.clip(np.searchsorted(spec.edges, clipped, side="right") - 1, 0, n_bins - 1)
            else:                                           # spikes only: nearest declared value
                grid = np.asarray(spec.spikes)
                codes = np.abs(np.nan_to_num(v, nan=grid[0])[:, None] - grid[None, :]).argmin(axis=1)
            for i, spike in enumerate(spec.spikes):
                codes = np.where(v == spike, i, codes)
            missing = np.isnan(v)
            if spec.has_missing:
                codes = np.where(missing, n_spikes + n_bins, codes)
            out[:, j] = codes
        return out

    def inverse(self, codes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for j, spec in enumerate(self.specs):
            c = codes[:, j]
            if spec.kind == "categorical":
                values = np.asarray(spec.categories, dtype=object)[c]
                data[spec.name] = pd.Series(values).replace({MISSING: None})
                continue
            n_spikes, n_bins = len(spec.spikes), max(len(spec.edges) - 1, 0)
            v = np.full(len(c), np.nan)
            for i, spike in enumerate(spec.spikes):
                v[c == i] = spike
            in_bin = (c >= n_spikes) & (c < n_spikes + n_bins)
            if in_bin.any():
                b = c[in_bin] - n_spikes
                lo, hi = np.asarray(spec.edges)[b], np.asarray(spec.edges)[b + 1]
                wide = (lo > 0) & (hi > 4 * lo)                 # a long-tail bin: spread draws evenly on a log scale
                draw = np.where(wide, np.exp(rng.uniform(np.log(np.where(wide, lo, 1.0)), np.log(np.where(wide, hi, 1.0)))), rng.uniform(lo, hi))
                if spec.integer:
                    draw = np.clip(np.round(draw), np.ceil(lo), np.floor(hi))
                    for spike in spec.spikes:           # a rounded draw must not land on a spike value by accident
                        draw = np.where(draw == spike, np.clip(draw + 1, np.ceil(lo), np.floor(hi)), draw)
                v[in_bin] = draw
            series = pd.Series(v)
            data[spec.name] = series.astype("Int64") if spec.integer else series.round(4)
        return pd.DataFrame(data)

    def describe(self) -> list[dict[str, Any]]:
        return [{**asdict(s), "size": s.size} for s in self.specs]
