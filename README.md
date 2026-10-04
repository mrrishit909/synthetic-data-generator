# Synthetic dataset generator

Reads a table of private records, replaces identifiers with mock values, learns how the remaining columns relate,
and generates a new table of invented rows with the same statistical shape. Training can be differentially private,
and every run produces a report that scores how faithful the copy is and states what the privacy guarantee does and
does not cover.

Built from the "Synthetic Dataset Generator for Enterprise ML" blueprint as an MVP.
**Live demo (three recorded runs):** https://mrrishit909.github.io/projects/synthetic-data-generator/demo/
One thing the blueprint asked for that this does not claim: synthetic data does **not** "bypass" GDPR or HIPAA. See
[docs/PRIVACY.md](docs/PRIVACY.md) for exactly what is protected and how.

## Run it

```bash
printf 'SYNTH_API_TOKEN=%s\n' "$(openssl rand -hex 24)" > .env      # never committed
docker compose up --build -d            # studio on http://localhost:8000
docker compose run --rm test            # 19 tests, 96% coverage

# or without Docker
python3 -m venv venv && venv/bin/pip install -e ".[dev]" && venv/bin/python -m spacy download en_core_web_sm
venv/bin/python prepare.py              # builds data/customers.csv (downloads UCI Adult, adds invented PII columns)
venv/bin/python -m synth.cli data/customers.csv --out runs/x --epsilon 3 --target income --pdf
venv/bin/python -m synth.cli --sqlite shop.db --table customers --out runs/y       # a SQL table instead of a CSV
venv/bin/python -m synth.cli --scrub notes.txt                                     # mask PII in free text
venv/bin/python demo.py                 # re-records the three demo runs (about 4 minutes)
```

## Pipeline

| Step | File | What it does |
|---|---|---|
| Profile | `synth/profile.py` | Per column: type, share missing, distinct values, top categories, range and quantiles, unique keys. Between columns: Pearson correlation, normalised mutual information for every pair (numbers and categories alike), and functional dependencies ("education determines education_num"). |
| Mask PII | `synth/pii.py` | Regex patterns (SSN, e-mail, phone, card number with checksum, IP, street address) plus spaCy named-entity recognition for people, places and organisations. Identifier columns are replaced by mock values in reserved fake ranges and never reach the model; `scrub_text` does the same inside free text. |
| Encode | `synth/encode.py` | Every modeled column becomes one categorical variable: categories, or exact frequent values plus quantile bins for numbers. Columns flagged "Force DP" get their category list from a private noisy histogram, or an even grid inside user-declared public bounds. |
| Model | `synth/model.py` | A variational autoencoder in PyTorch (one softmax head per column). With epsilon set it trains by DP-SGD via Opacus: per-row gradient clipping, Gaussian noise, RDP accounting. |
| Score | `synth/fidelity.py` | Wasserstein distance and Jensen-Shannon distance per column, correlation and mutual-information preservation, a train-on-synthetic-test-on-real check, and two measured privacy checks against real held-out rows. |
| Report | `synth/report.py` | One self-contained HTML file (no scripts): privacy statement, side-by-side histograms, dependency heatmaps. Hover for values; prints to PDF (`--pdf`). |
| API + studio | `synth/api.py`, `web/` | FastAPI and a React + TypeScript studio: drop a CSV, review the schema table (role, Force DP, bounds per column), choose epsilon, generate, read the fidelity and audit dashboard, download. |

## Results on the demonstration table

`data/customers.csv`: the 32,561 rows of the UCI Adult census extract (real, public, de-identified; CC BY 4.0) with five
invented identifier columns added by `prepare.py`. 26,051 rows train the model, 6,510 are held out. 30 epochs, laptop CPU.
"AUC" is a gradient-boosting classifier predicting income > $50K, tested on the real held-out rows; trained on the real
training rows it scores **0.929**.

| Run | Privacy | Time | JS distance | Wasserstein / std | MI change | AUC trained on synthetic | Closest-record distance (real held-out: 0.025) |
|---|---|---|---|---|---|---|---|
| No DP | none | 26 s | 0.046 | 0.079 | 0.014 | 0.880 | 0.047 |
| ε = 8, default metadata | ε 7.99, δ 3.8e-6; 15 columns' metadata outside it | 106 s | 0.044 | 0.081 | 0.024 | 0.870 | 0.071 |
| ε = 1, every column forced | ε 1.00, δ 3.8e-6; nothing outside it | 96 s | 0.228 | 0.152 | 0.051 | 0.845 | 0.170 |

(JS and Wasserstein: mean over columns, lower is closer. MI change: mean absolute change in mutual information over all column pairs.)

- In all three runs **no synthetic row was identical to a training row** (0.15% of real held-out rows are), and synthetic
  rows sit farther from the training data than fresh real rows do.
- All four identifier columns were replaced with mock values and the key was regenerated.
- DP at ε = 8 costs about one AUC point and weakens the dependencies between columns; the single-column distributions hold.
- The strict ε = 1 run is where the price shows: with only 0.1 of epsilon shared by nine private category lists, a
  category needs roughly 1,500 rows to be kept, so `education` keeps 3 of its 16 values and `native_country` only
  "United-States"; the rest become "(other)". Declared-bounds grids also blur `capital_gain` (the 92% of zeros land in
  a 0 to 5,000 bin). The classifier still reaches 0.845.

These are single runs with one seed; differences of a few thousandths between runs are noise.

## Not done, and caveats

- **No text generation.** Free-text columns are dropped; unstructured text can only be masked (`--scrub`), not synthesised.
- **One table at a time.** No foreign keys or multi-table (relational) synthesis; SQL input is a single SQLite table through the CLI.
- **The VAE is a simple baseline**, not CTGAN, and was tuned on one data set. Numbers inside a quantile bin are drawn
  evenly, so heavy tails are approximate (synthetic `capital_gain` has a higher mean than the real one).
- **The privacy accounting has edges**: see docs/PRIVACY.md (metadata outside the guarantee by default, basic
  composition for forced columns, hyper-parameter tuning not accounted, Opacus not in secure mode, one row = one person).
- PII detection was tested on clean synthetic identifiers. Real data is messier; a person must review the schema step.
- The studio keeps uploads on the server's disk until deleted, run status in memory, and has one shared API token.
- Not a legal opinion: a privacy guarantee is evidence for an anonymisation assessment, not the assessment.

Data: Becker, B. & Kohavi, R. (1996). Adult. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 (CC BY 4.0).
