# CENG 463 Take-Home Midterm

Classification study (Q1, Q2, Q4, Q5) on UCI Bank Marketing (`bank-additional-full.csv`, dataset id 222).
Regression study (Q3) on Ames House Prices (OpenML data id 42165).

## Verify the submitted results

Install the dependencies in `requirements.txt` using the environment commands below, then run `.venv/bin/python src/final_test.py` from the project root. With the supplied lock and done records, this checks the saved hashes without scoring TEST again. Do not overwrite the submitted results or frozen inputs.

## Fresh reproduction (separate copy only)

Use a separate working copy. Remove the `results` directory in that copy before running the development scripts, so the original frozen records and outputs remain intact in the submitted archive. A fresh reproduction creates a new evaluation record; timing and environment metadata may differ. The submitted results remain the official results. Install Python 3.12, uv, and a TeX distribution with XeLaTeX and the packages listed in `report/main.tex`.

```bash
uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/get_data.py       # downloads both datasets, writes data/raw/MANIFEST.json (SHA-256)
.venv/bin/python src/environment.py    # hardware and package versions
.venv/bin/python src/q1_data_prep.py   # Q1: audit, split, sampling study, leakage demo, protocol diagram
.venv/bin/python src/q2_classification.py  # Q2: LR / NB / kNN / dummy tuning, validation metrics, errors
.venv/bin/python src/q3_regression.py  # Q3: Ames regression (own split, log1p target)
.venv/bin/python src/q4_trees_ensembles.py  # Q4: trees, random forest, boosting, importances
.venv/bin/python src/q5_model_selection.py  # Q5a-d: repeated CV, robustness, bootstrap, frozen selection
.venv/bin/python src/final_test.py     # Q5e, last: the single TEST evaluation (locked, see below)
cd report && xelatex main.tex && xelatex main.tex         # report/main.pdf
```

`./run_all.sh` runs every step up to Q5 (not the final test) and writes the logs to `results/logs/`.
`final_test.py` first checks the frozen inputs (candidates equal to the tuned configurations, selected model equal to
the best weighted total, complete Q3 parameters, package versions, valid splits), then creates
`results/final_test_lock.json` exclusively (SHA-256 of the frozen parameters, the Q5 decision tables, the splits, the
raw data, `results/environment.json` and every `src/*.py`), scores TEST once, writes the outputs and finally publishes
`results/final_test_done.json` atomically with the hashes of the outputs. After that, a run only verifies that nothing
changed and prints the saved tables; it never scores TEST again. A lock without a done record is refused.

Outputs: `results/tables/*.csv|.tex`, `results/figures/*.pdf`, `results/logs/*.log`, `results/splits_bank.json`
and `results/splits_ames.json` (the fixed train/validation/test row positions, created once with seed 463
and reused by every script).

## Protocol

- Seed 463 everywhere. Stratified 60/20/20 split: 24,705 / 8,235 / 8,236 rows after dropping 12 exact duplicates.
- Every fitted transformation sits inside an sklearn `Pipeline`, so it is fitted on training rows only
  (on the training fold inside cross-validation).
- Test labels are used for scoring only by `src/final_test.py` (Q5e). The Q1a class distribution and the Q1b split
  prevalences and sampling study use the labels of all rows, because the exam asks for them; the other target-based
  audits use TRAIN rows only. Input-only counts (missing values, rare levels, shared input vectors, large Ames houses)
  are reported for the whole file or per split.
- `duration` is excluded from all valid models (known only after the call); it appears only in the
  labelled-INVALID leakage demonstration.

## LLM usage

See the LLM usage disclosure (Section 8) in `report/main.pdf` and the prompts in `report/LLM_USAGE_LOG.md`.
