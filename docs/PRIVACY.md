# What protects the people in the source table, and what does not

Short version: three separate mechanisms, with different strengths. Only one of them is a mathematical guarantee,
and it only holds for the columns and settings stated in each run's report.

## 1. Identifier columns never reach the model

Columns recognised as personal identifiers (names, SSNs, phone numbers, e-mail addresses, card numbers; by header,
by pattern, or by named-entity recognition) and unique keys are **not encoded and not trained on**. The output's
identifier columns are filled from a mock generator that is never shown the real values (`synth/pii.py`,
`Mocker.column`), using ranges reserved for fiction (SSNs starting 900, phones 555-01xx, `example.com`).
A test checks that no real identifier value appears in the output file.

Limit: detection can miss a column (a name column with an odd header and values the entity model does not
recognise). The schema step shows what was found; a person must look at it. Free-text columns are dropped, not
synthesised: this tool has no text generator.

## 2. Differential privacy for the model (when epsilon is set)

Training uses DP-SGD through Opacus: Poisson-sampled batches, every row's gradient clipped to norm 1.0, Gaussian
noise added to the summed gradient, and an RDP accountant that converts the noise level and number of steps into
(epsilon, delta). The reported pair bounds how much the trained model, and therefore anything sampled from it, can
change when any single training row is added or removed. Sampling more rows costs nothing extra. Smaller epsilon
means more noise and a stronger bound. delta defaults to min(1e-5, 1 / (10 x training rows)).

What that bound does **not** cover unless you act:

- **Category lists and bin edges ("metadata").** To turn a table into model inputs the encoder needs each column's
  list of categories and, for numbers, bin edges. By default these are read from the data, with no noise. A category
  held by one person, or a column's exact maximum, can then appear in the output. Flag a column **Force DP** and:
  - a categorical column gets its list from a Laplace-noised count per category, keeping only categories above the
    threshold 1 + ln(1/(2 delta)) / epsilon; the rest become "(other)". This spends 10% of the run's epsilon and delta,
    shared equally among the forced categorical columns, and is added to the reported total (basic composition);
  - a numeric column must be given public bounds; bins are an even grid inside them, so nothing is read from the data.
  With every modeled column forced, the report states "Nothing outside it".
- **Lookup tables for determined columns** (education -> education_num) are read from the data unless either column is forced.
- **Choices made by looking at the data**: the number of epochs, the architecture, which columns to keep. Tuning these on the
  private table and re-running spends privacy that the accountant does not see. Each run's epsilon is for that run alone.
- **Implementation-level attacks.** Opacus is used in its default mode, not `secure_mode` (floating-point noise and a
  non-cryptographic random generator). The table is processed in plain memory on the server.
- **Group privacy.** The unit is one row. A person with several rows, or a household, gets a weaker bound.

How strong is a given epsilon? There is no universal line. Epsilon around 1 is commonly treated as strong, 8 to 10 as
weak but meaningful; without epsilon there is no bound at all.

## 3. Measurements on every run (evidence, not proof)

20% of rows are held out before training. The report compares synthetic rows with those real held-out rows on two
things: how many are identical to a training row, and how close each sits to its nearest training row. Synthetic rows
that are closer to the training data than fresh real rows are would be a warning sign of memorisation. Passing these
checks does not prove safety (they cannot see a rare attribute combination leaking through), which is why they are
labelled "measured".

## What this is not

Synthetic data is not automatically outside GDPR, HIPAA or any other law. Whether a generated table counts as
anonymous is a legal judgement about re-identification risk in context; a differential-privacy bound with a stated
epsilon is strong evidence for that judgement, not a substitute for it. A run without epsilon gives a regulator
nothing but the measurements above.
