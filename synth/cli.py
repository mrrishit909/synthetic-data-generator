"""Command line:  python -m synth.cli data.csv --out runs/demo [--epsilon 3] [--target income] [--force-dp col ...]
                  python -m synth.cli --sqlite shop.db --table customers --out runs/x
                  python -m synth.cli --scrub notes.txt        (mask PII in a text file, print the result)"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from .pii import Mocker, scrub_text
from .pipeline import run, suggest_config
from .profile import profile
from .report import to_pdf


def main() -> None:  # pragma: no cover - thin wrapper over run()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--sqlite")
    ap.add_argument("--table")
    ap.add_argument("--scrub")
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--epsilon", type=float)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--target")
    ap.add_argument("--force-dp", nargs="*", default=[], help="column[:lo:hi] ...; numeric columns need bounds")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    if a.scrub:
        text, counts = scrub_text(Path(a.scrub).read_text(), Mocker())
        print(text)
        print(counts)
        return
    if a.sqlite:
        if not a.table or not a.table.replace("_", "").isalnum():
            raise SystemExit("--table must be a plain table name")
        with sqlite3.connect(a.sqlite) as conn:
            df = pd.read_sql_query(f'SELECT * FROM "{a.table}"', conn)
    else:
        df = pd.read_csv(a.csv)
    config = suggest_config(profile(df))
    config.epsilon, config.rows, config.epochs, config.target = a.epsilon, a.rows, a.epochs, a.target
    for item in a.force_dp:
        name, *bounds = item.split(":")
        config.columns[name].force_dp = True
        if bounds:
            config.columns[name].lo, config.columns[name].hi = float(bounds[0]), float(bounds[1])
    config = type(config).model_validate(config.model_dump())
    report = run(df, config, Path(a.out), lambda stage, share: print(f"{share:5.0%} {stage}", flush=True))
    print(report["fidelity"]["summary"], report["privacy"])
    if a.pdf:
        print("pdf:", to_pdf(Path(a.out) / "report.html", Path(a.out) / "report.pdf"))


if __name__ == "__main__":  # pragma: no cover
    main()
