from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from synth.fidelity import evaluate, histogram
from synth.pipeline import ColumnConfig, RunConfig, run, suggest_config
from synth.profile import profile
from synth.report import to_pdf

MODELED = ["job", "grade", "salary", "age", "bonus", "city", "senior"]


def test_identical_tables_score_zero_and_broken_links_are_measured(people: pd.DataFrame) -> None:
    t = people[MODELED]
    train, holdout = t.iloc[:1500].reset_index(drop=True), t.iloc[1500:].reset_index(drop=True)
    same = evaluate(train, train.copy(), holdout, target="senior")
    assert same["summary"] == {"mean_js_distance": 0.0, "mean_wasserstein_over_std": 0.0, "pearson_mean_abs_diff": 0.0, "mutual_information_mean_abs_diff": 0.0}
    assert same["privacy_checks"]["exact_copies_of_training_rows"]["synthetic"] == 1.0          # a copy is caught as a copy
    assert same["privacy_checks"]["distance_to_closest_training_row"]["synthetic_median"] == 0.0
    assert same["privacy_checks"]["exact_copies_of_training_rows"]["real_holdout_baseline"] < 0.05
    assert same["ml_utility"]["auc_gap"] == 0.0 and same["ml_utility"]["auc_trained_on_real"] > 0.95

    rng = np.random.default_rng(0)                                   # same columns, each shuffled on its own: margins kept, links gone
    shuffled = pd.DataFrame({c: rng.permutation(train[c].to_numpy()) for c in train.columns})
    broken = evaluate(train, shuffled, holdout, target="senior")
    assert broken["summary"]["mean_js_distance"] < 0.01 and broken["summary"]["mutual_information_mean_abs_diff"] > 0.05
    assert broken["summary"]["pearson_mean_abs_diff"] > 0.1 and broken["ml_utility"]["auc_trained_on_synthetic"] < 0.7
    assert broken["privacy_checks"]["distance_to_closest_training_row"]["synthetic_median"] > 0

    shifted = train.assign(salary=train["salary"] * 2, job="analyst")
    worse = {c["name"]: c for c in evaluate(train, shifted, holdout)["columns"]}
    assert worse["salary"]["wasserstein_over_std"] > 1 and worse["job"]["js_distance"] > 0.5 and worse["age"]["js_distance"] == 0.0
    assert evaluate(train, shifted, holdout)["ml_utility"] is None
    assert "two-class" in evaluate(train, shuffled, holdout, target="job")["ml_utility"]["note"]


def test_histogram_shares_sum_to_one(people: pd.DataFrame) -> None:
    for c in ("salary", "job", "city"):
        h = histogram(people[c], people[c].sample(frac=1, random_state=1))
        assert abs(sum(h["real"]) - 1) < 1e-3 and h["real"] == h["synthetic"] and len(h["labels"]) == len(h["real"])


def test_config_validation(people: pd.DataFrame) -> None:
    cfg = suggest_config(profile(people))
    assert {n: c.role for n, c in cfg.columns.items()}["ssn"] == "pii" and cfg.epsilon is None
    with pytest.raises(ValidationError, match="force_dp needs"):
        RunConfig(columns={"a": ColumnConfig(force_dp=True), "b": ColumnConfig()})
    with pytest.raises(ValidationError, match="at least two"):
        RunConfig(columns={"a": ColumnConfig(), "b": ColumnConfig(role="drop")})
    with pytest.raises(ValidationError, match="target must be"):
        RunConfig(columns={"a": ColumnConfig(), "b": ColumnConfig()}, target="zzz")
    with pytest.raises(ValueError, match="not in the table"):
        run(people, RunConfig(columns={"nope": ColumnConfig(), "job": ColumnConfig()}), Path("/nonexistent"))
    with pytest.raises(ValueError, match="at least 200"):
        run(people.head(100), cfg, Path("/nonexistent"))


def test_full_run_without_dp_masks_identifiers_and_keeps_structure(people: pd.DataFrame, tmp_path: Path) -> None:
    # distinctive "real" identifiers, so that any carry-over into the output is unmistakable
    people = people.assign(full_name=[f"Realname Person{i}" for i in range(len(people))], email=[f"real{i}@secret-corp.test" for i in range(len(people))])
    cfg = suggest_config(profile(people))
    cfg.epochs, cfg.target, cfg.rows = 20, "senior", 1200
    stages: list[str] = []
    report = run(people, cfg, tmp_path, lambda stage, share: stages.append(stage))
    out = pd.read_csv(tmp_path / "synthetic.csv")
    assert stages[0] == "profiling" and stages[-1] == "done" and len(out) == 1200 and list(out.columns) == list(people.columns)
    # no real identifier survives, and the mock ones are in the reserved fake ranges
    blob = (tmp_path / "synthetic.csv").read_text()
    assert not any(v in blob for v in people["ssn"]) and "Realname" not in blob and "secret-corp" not in blob
    assert out["ssn"].str.startswith("900-").all() and out["email"].str.endswith("@example.com").all()
    assert out["customer_id"].str.startswith("SYN-").all() and out["customer_id"].is_unique
    assert not set(out["customer_id"]) & set(people["customer_id"].astype(str))
    # the functional dependency job -> grade holds in every generated row
    real = people.drop_duplicates("job").set_index("job")["grade"]
    assert (out["grade"] == out["job"].map(real)).all() and report["derived_columns"][0]["determinant"] == "job"
    assert out["age"].between(21, 64).all() and (out["bonus"] >= 0).all() and 0.6 < (out["bonus"] == 0).mean() < 0.95
    assert out.groupby("job")["salary"].median()["manager"] > out.groupby("job")["salary"].median()["analyst"]      # the dependency was learned
    assert report["privacy"] == {"dp_training": False, "epochs": 20, "batch_size": 256, "rows": report["dataset"]["training_rows"]}
    assert report["dataset"]["training_rows"] + report["dataset"]["holdout_rows"] == 2000
    assert report["fidelity"]["summary"]["mean_js_distance"] < 0.25 and report["fidelity"]["ml_utility"]["auc_trained_on_synthetic"] > 0.8
    assert report["roles"] == {"modeled": MODELED, "pii_replaced": ["full_name", "ssn", "email"], "ids_regenerated": ["customer_id"], "dropped": []}
    page = (tmp_path / "report.html").read_text()
    assert "No formal guarantee" in page and "<script" not in page and page.count("<svg") >= len(MODELED) + 3
    assert json.loads((tmp_path / "report.json").read_text())["fidelity"]["summary"] == report["fidelity"]["summary"]
    assert to_pdf(tmp_path / "report.html", tmp_path / "report.pdf") in (True, False)


def test_dp_run_with_forced_columns_reports_what_is_and_is_not_covered(people: pd.DataFrame, tmp_path: Path) -> None:
    cfg = suggest_config(profile(people))
    cfg.epsilon, cfg.epochs = 4.0, 2
    cfg.columns["job"].force_dp = True
    cfg.columns["age"] = ColumnConfig(force_dp=True, lo=18, hi=70)
    cfg.columns["salary"] = ColumnConfig(force_dp=True, lo=0, hi=500_000)
    cfg.columns["full_name"].role = "drop"
    report = run(people, RunConfig.model_validate(cfg.model_dump()), tmp_path)
    p = report["privacy"]
    assert p["dp_training"] and p["epsilon_metadata"] == 0.4 and p["epsilon_spent"] <= 3.6 and p["epsilon_total"] <= 4.0
    assert p["columns_with_private_metadata"] == ["job", "salary", "age"]
    assert p["columns_with_metadata_read_from_data"] == ["grade", "bonus", "city", "senior"] and p["delta_total"] <= 1e-5
    # job is forced, so job -> grade is NOT looked up from the data; grade -> senior (neither forced) is, and is disclosed
    assert p["lookups_read_from_data"] == [{"type": "functional_dependency", "determinant": "grade", "dependent": "senior"}]
    out = pd.read_csv(tmp_path / "synthetic.csv")
    assert "chief astronaut" not in set(out["job"]) and "full_name" not in out.columns
    assert out["age"].dropna().between(18, 70).all() and out["salary"].dropna().between(0, 500_000).all()
    page = (tmp_path / "report.html").read_text()
    assert "Guarantee." in page and "Outside the guarantee." in page and "grade, bonus, city, senior" in page
