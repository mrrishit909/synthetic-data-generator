from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from synth.encode import MISSING, OTHER, Encoder, dp_categories, fit_column
from synth.model import train

RNG = np.random.default_rng(0)


def spec(s: pd.Series, **kw: object):  # type: ignore[no-untyped-def]
    args = {"numeric": pd.api.types.is_numeric_dtype(s), "force_dp": False, "lo": None, "hi": None, "epsilon": 1.0, "delta": 1e-6, "rng": RNG, **kw}
    return fit_column(s, **args)  # type: ignore[arg-type]


def test_round_trip_keeps_categories_spikes_missing_and_bins(people: pd.DataFrame) -> None:
    cols = ["job", "city", "salary", "age", "bonus"]
    enc = Encoder([spec(people[c]) for c in cols])
    codes = enc.transform(people)
    assert codes.shape == (2000, 5) and (codes >= 0).all() and all((codes[:, j] < n).all() for j, n in enumerate(enc.cards))
    back = enc.inverse(codes, np.random.default_rng(1))
    assert (back["job"] == people["job"]).all()
    assert back["city"].isna().equals(people["city"].isna()) and (back["city"].dropna() == people["city"].dropna()).all()
    assert (back["age"] == people["age"]).all()                                  # few distinct whole numbers: kept exactly
    assert ((back["bonus"] == 0) == (people["bonus"] == 0)).all()                # the spike at 0 is exact
    edges = np.asarray(enc.specs[2].edges)                                       # salary lands in its own quantile bin
    assert (np.searchsorted(edges, back["salary"], "right") - 1 == np.clip(np.searchsorted(edges, people["salary"], "right") - 1, 0, len(edges) - 2)).mean() > 0.99
    assert abs(back["salary"].median() / people["salary"].median() - 1) < 0.02
    assert abs(back["salary"].mean() / people["salary"].mean() - 1) < 0.08          # the widest (top) bin is drawn evenly: the mean drifts up
    assert enc.describe()[0]["source"] == "data" and enc.describe()[0]["size"] == 5


def test_unseen_values_map_to_other_or_missing() -> None:
    enc = Encoder([spec(pd.Series(["a", "b", None] * 50, name="x"))])
    later = pd.DataFrame({"x": ["a", "zzz", None]})
    assert enc.specs[0].categories == [MISSING, "a", "b"]
    assert enc.transform(later)[:, 0].tolist() == [1, 0, 0]


def test_forced_numeric_column_uses_only_declared_bounds() -> None:
    a, b = pd.Series([30.5, 40.25, 50.0] * 100, name="x"), pd.Series([1.5, 99.25] * 150, name="x")
    with pytest.raises(ValueError, match="public bounds"):
        spec(a, force_dp=True)
    sa, sb = spec(a, force_dp=True, lo=0.0, hi=100.0), spec(b, force_dp=True, lo=0.0, hi=100.0)
    assert sa == sb and sa.source == "declared" and len(sa.edges) == 21         # identical for different data: nothing was read from it
    whole = spec(pd.Series([25, 30, 35] * 100, name="age"), force_dp=True, lo=18.0, hi=90.0)
    assert whole.spikes == [float(x) for x in range(18, 91)] and whole.edges == []
    enc = Encoder([whole])
    out = enc.inverse(enc.transform(pd.DataFrame({"age": [17, 25, 95, None]})), RNG)["age"]
    assert out.tolist()[:3] == [18, 25, 90] and pd.isna(out[3])                  # clipped to the bounds; missing kept


def test_private_category_list_never_releases_a_rare_category() -> None:
    values = pd.Series(["common"] * 500 + ["usual"] * 300 + ["only one person"] + ["a few"] * 3)
    released = [dp_categories(values, epsilon=0.5, delta=1e-6, rng=np.random.default_rng(seed)) for seed in range(300)]
    assert all("only one person" not in r and "a few" not in r for r in released)
    assert all({"common", "usual"} <= set(r) for r in released)
    forced = spec(values.rename("job"), force_dp=True)
    assert forced.source == "dp" and forced.categories[-1] == OTHER and "only one person" not in forced.categories
    enc = Encoder([forced])
    assert enc.transform(pd.DataFrame({"job": ["only one person", "common"]}))[:, 0].tolist() == [forced.categories.index(OTHER), forced.categories.index("common")]


def make_codes(n: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, n)
    b = np.where(rng.random(n) < 0.9, a, rng.integers(0, 4, n))                  # b follows a 90% of the time
    return np.column_stack([a, b, rng.integers(0, 3, n)])


def test_model_learns_marginals_and_a_dependency() -> None:
    codes = make_codes()
    seen: list[float] = []
    model, privacy = train(codes, [4, 4, 3], epochs=25, seed=0, progress=lambda e, n, loss: seen.append(loss))
    assert seen[-1] < seen[0] and privacy == {"dp_training": False, "epochs": 25, "batch_size": 256, "rows": 3000}
    out = model.sample(4000, torch.Generator().manual_seed(1))
    assert out.shape == (4000, 3) and out.max(axis=0).tolist() <= [3, 3, 2]
    assert np.abs(np.bincount(out[:, 0], minlength=4) / 4000 - 0.25).max() < 0.06
    assert (out[:, 0] == out[:, 1]).mean() > 0.6                                  # independent columns would agree 25% of the time
    again = train(codes, [4, 4, 3], epochs=2, seed=0)[0].sample(50, torch.Generator().manual_seed(1))
    assert (again == train(codes, [4, 4, 3], epochs=2, seed=0)[0].sample(50, torch.Generator().manual_seed(1))).all()


def test_dp_training_stays_inside_the_budget_and_more_privacy_means_more_noise() -> None:
    codes = make_codes(1500)
    _, loose = train(codes, [4, 4, 3], epochs=3, epsilon=8.0, delta=1e-5, seed=0)
    model, tight = train(codes, [4, 4, 3], epochs=3, epsilon=1.0, delta=1e-5, seed=0)
    assert loose["dp_training"] and loose["epsilon_spent"] <= 8.0 and tight["epsilon_spent"] <= 1.0
    assert tight["noise_multiplier"] > loose["noise_multiplier"] > 0 and tight["max_grad_norm"] == 1.0 and tight["delta"] == 1e-5
    assert model.sample(10, torch.Generator().manual_seed(0)).shape == (10, 3)
