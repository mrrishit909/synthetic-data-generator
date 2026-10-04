"""Record the three demonstration runs on data/customers.csv (see prepare.py) for the static demo and the README.

    python prepare.py && python demo.py      (about 5 minutes on a laptop CPU)
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import pandas as pd

from synth.pipeline import ColumnConfig, RunConfig, run, suggest_config
from synth.profile import profile

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
BOUNDS = {"age": (17, 90), "fnlwgt": (10_000, 1_500_000), "education_num": (1, 16), "capital_gain": (0, 100_000),
          "capital_loss": (0, 5_000), "hours_per_week": (1, 99)}       # public knowledge about census fields, not read from the rows


def main() -> None:
    df = pd.read_csv(HERE / "data" / "customers.csv")
    prof = profile(df)
    base = suggest_config(prof)
    base.target = "income"
    strict = base.model_copy(deep=True)
    for name, col in strict.columns.items():
        if col.role == "model":
            strict.columns[name] = ColumnConfig(force_dp=True, lo=BOUNDS.get(name, (None, None))[0], hi=BOUNDS.get(name, (None, None))[1])
    plans = [("No differential privacy", "none", base.model_copy(update={"epsilon": None})),
             ("Epsilon 8, default metadata", "eps8", base.model_copy(update={"epsilon": 8.0})),
             ("Epsilon 1, every column forced", "eps1-strict", strict.model_copy(update={"epsilon": 1.0}))]
    runs = []
    for label, slug, cfg in plans:
        started = time.time()
        out = HERE / "runs" / slug
        report = run(df, RunConfig.model_validate(cfg.model_dump()), out, lambda stage, share: None)
        report.pop("profile")
        sample = pd.read_csv(out / "synthetic.csv", nrows=12).astype(object).where(lambda d: d.notna(), None)
        runs.append({"label": label, "slug": slug, "seconds": round(time.time() - started), "report": report,
                     "sample": {"columns": list(sample.columns), "rows": sample.to_numpy().tolist()}})
        s, m, p = report["fidelity"]["summary"], report["fidelity"]["ml_utility"], report["privacy"]
        print(f"{label}: {runs[-1]['seconds']} s  JS {s['mean_js_distance']}  MI diff {s['mutual_information_mean_abs_diff']}  "
              f"AUC synth {m.get('auc_trained_on_synthetic')} vs real {m.get('auc_trained_on_real')}  eps {p.get('epsilon_total')}  "
              f"copies {report['fidelity']['privacy_checks']['exact_copies_of_training_rows']}  "
              f"DCR {report['fidelity']['privacy_checks']['distance_to_closest_training_row']}", flush=True)
    web = HERE / "web" / "public" / "data"
    web.mkdir(parents=True, exist_ok=True)
    (web / "demo.json").write_text(json.dumps({"filename": "customers.csv", "profile": prof, "runs": runs}))
    for r in runs:
        (web / f"report-{r['slug']}.html").write_text((HERE / "runs" / r["slug"] / "report.html").read_text())
    print("wrote", web / "demo.json", (web / "demo.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
