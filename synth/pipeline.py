"""The whole run: roles -> mask PII -> hold out -> encode -> train -> sample -> decode -> score -> report."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field, model_validator

from .encode import Encoder, fit_column
from .fidelity import evaluate
from .model import train
from .pii import Mocker
from .profile import profile
from .report import render_html

META_SHARE = 0.1        # share of epsilon (and delta) spent on private category lists when columns are forced


class ColumnConfig(BaseModel):
    role: Literal["model", "pii", "id", "drop"] = "model"
    pii_kind: str | None = None           # what kind of mock value replaces a "pii" column
    force_dp: bool = False                # derive this column's category list / bins privately (see encode.py)
    lo: float | None = None               # public bounds, required for a numeric column with force_dp
    hi: float | None = None


class RunConfig(BaseModel):
    columns: dict[str, ColumnConfig]
    epsilon: float | None = Field(default=None, gt=0, le=100)     # None = ordinary training, no privacy guarantee
    delta: float | None = Field(default=None, gt=0, lt=1)
    rows: int | None = Field(default=None, gt=0, le=5_000_000)
    epochs: int = Field(default=30, ge=1, le=500)
    holdout: float = Field(default=0.2, gt=0, lt=0.5)
    target: str | None = None             # optional label column for the train-on-synthetic-test-on-real check
    seed: int = 0

    @model_validator(mode="after")
    def _consistent(self) -> RunConfig:
        modeled = [n for n, c in self.columns.items() if c.role == "model"]
        if len(modeled) < 2:
            raise ValueError("at least two columns must have the role 'model'")
        if self.epsilon is None and any(c.force_dp for c in self.columns.values()):
            raise ValueError("force_dp needs differential privacy to be on: set epsilon")
        if self.target is not None and self.target not in modeled:
            raise ValueError("target must be a modeled column")
        return self


def suggest_config(prof: dict[str, Any]) -> RunConfig:
    """The wizard's starting point: roles from the profiler, no differential privacy."""
    return RunConfig(columns={c["name"]: ColumnConfig(role=c["suggested_role"], pii_kind=c["pii"]) for c in prof["columns"]})


def run(df: pd.DataFrame, config: RunConfig, out_dir: Path, progress: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    say = progress or (lambda stage, share: None)
    unknown = set(config.columns) - set(map(str, df.columns))
    if unknown:
        raise ValueError(f"columns not in the table: {sorted(unknown)}")
    rng = np.random.default_rng(config.seed)
    modeled = [c for c in df.columns if config.columns.get(c, ColumnConfig(role="drop")).role == "model"]
    say("profiling", 0.02)
    prof = profile(df)

    # 1. rows the model never sees: the yardstick for the fidelity and privacy checks
    table = df[modeled].reset_index(drop=True)
    held = rng.random(len(table)) < config.holdout
    train_df, holdout_df = table[~held].reset_index(drop=True), table[held].reset_index(drop=True)
    if len(train_df) < 200:
        raise ValueError("need at least 200 training rows")

    # 2. privacy budget
    delta = config.delta or min(1e-5, 1 / (10 * len(train_df)))
    forced_cat = [c for c in modeled if config.columns[c].force_dp and not pd.api.types.is_numeric_dtype(train_df[c])]
    eps_meta = (config.epsilon or 0) * META_SHARE if forced_cat else 0.0
    delta_meta = delta * META_SHARE if forced_cat else 0.0
    eps_train = config.epsilon - eps_meta if config.epsilon else None

    # 3. encode
    say("encoding", 0.05)
    specs = []
    for c in modeled:
        cc = config.columns[c]
        numeric = bool(pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c]))
        specs.append(fit_column(train_df[c], numeric, cc.force_dp, cc.lo, cc.hi, eps_meta / max(len(forced_cat), 1),
                                delta_meta / max(len(forced_cat), 1), rng))
    encoder = Encoder(specs)

    # 4. train and sample
    model, privacy = train(encoder.transform(train_df), encoder.cards, epochs=config.epochs, epsilon=eps_train, delta=delta - delta_meta,
                           seed=config.seed, progress=lambda e, n, loss: say(f"training (epoch {e}/{n})", 0.05 + 0.75 * e / n))
    n_out = config.rows or len(df)
    say("sampling", 0.82)
    synth = encoder.inverse(model.sample(n_out, torch.Generator().manual_seed(config.seed + 1)), rng)

    # 5. structural constraints: a column fully determined by another is looked up, not sampled
    derived: list[dict[str, str]] = []
    done: set[str] = set()
    for fd in (c for c in prof["constraints"] if c["type"] == "functional_dependency"):
        a, b = fd["determinant"], fd["dependent"]
        if a in modeled and b in modeled and b not in done and a not in done and not (config.columns[a].force_dp or config.columns[b].force_dp):
            lookup = train_df.drop_duplicates(a).set_index(a)[b]
            synth[b] = synth[a].map(lookup).astype(synth[b].dtype)
            derived.append(fd)
            done |= {a, b}

    # 6. score against the real training rows and the held-out rows
    say("scoring", 0.88)
    fidelity = evaluate(train_df, synth[modeled], holdout_df, config.target)

    # 7. the output table: mock identifiers and fresh ids around the generated columns
    mocker = Mocker(config.seed)
    out = pd.DataFrame(index=range(n_out))
    for c in df.columns:
        role = config.columns.get(str(c), ColumnConfig(role="drop")).role
        if role == "model":
            out[c] = synth[c]
        elif role == "pii":
            out[c] = mocker.column(config.columns[c].pii_kind or "name", n_out)
        elif role == "id":
            out[c] = [f"SYN-{i:07d}" for i in range(1, n_out + 1)]

    not_private = [s.name for s in specs if s.source == "data"]
    if config.epsilon:
        privacy.update(epsilon_total=round(privacy["epsilon_spent"] + eps_meta, 4), epsilon_metadata=round(eps_meta, 4),
                       delta_total=delta, columns_with_private_metadata=[s.name for s in specs if s.source != "data"],
                       columns_with_metadata_read_from_data=not_private, lookups_read_from_data=derived)
    report = {
        "dataset": {"rows": int(len(df)), "training_rows": int(len(train_df)), "holdout_rows": int(len(holdout_df)), "synthetic_rows": int(n_out)},
        "config": config.model_dump(), "profile": prof, "encoding": encoder.describe(), "privacy": privacy, "fidelity": fidelity,
        "roles": {"modeled": modeled, "pii_replaced": [c for c, v in config.columns.items() if v.role == "pii"],
                  "ids_regenerated": [c for c, v in config.columns.items() if v.role == "id"],
                  "dropped": [str(c) for c in df.columns if config.columns.get(str(c), ColumnConfig(role="drop")).role == "drop"]},
        "derived_columns": derived,
    }
    say("writing", 0.97)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "synthetic.csv", index=False)
    (out_dir / "report.json").write_text(json.dumps(report))
    (out_dir / "report.html").write_text(render_html(report))
    say("done", 1.0)
    return report
