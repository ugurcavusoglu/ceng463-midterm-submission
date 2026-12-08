# LLM Usage Log

**Course:** CENG 463 — Take-Home Midterm  
**Period:** 6–8 December 2026  
**Primary tool:** Claude Code (Anthropic)

## 1. Scope of Assistance

LLMs were used for software implementation, debugging, environment setup, experimental workflows, and technical verification. The student authored the final report, including the scientific interpretations, discussion, and conclusions. All reported numerical results originate from executed experiment scripts.

## 2. Step-by-Step Prompt Log

The following prompts document the question-by-question technical assistance.

### Step 1 — Q1: Data Preparation and Experimental Protocol

**Student prompt**

> I have reviewed Question 1 and its requirements. Use the UCI Bank Marketing and Ames House Prices datasets as applicable. Help me configure the Python environment and implement the data preparation, reproducible partitioning, preprocessing, data audits, sampling experiments, and leakage demonstration. Follow the experimental protocol and keep the code organized and reproducible.

**Technical assistance:** Environment configuration, dataset acquisition, shared preprocessing utilities, data partitioning, audit tables, and implementation of `src/q1_data_prep.py`.

### Step 2 — Q2: Classification

**Student prompt**

> I have reviewed the implementation and outputs for Question 1. You can proceed with Question 2. Implement the required classification experiments, including cross-validation, hyperparameter selection, evaluation metrics, ROC and precision-recall curves, and class imbalance experiments. Ensure that preprocessing and threshold selection follow the specified data-use protocol.

**Technical assistance:** Classification pipelines, model configurations, parameter searches, validation metrics, visualizations, imbalance handling, and training-only threshold selection in `src/q2_classification.py` and `src/models.py`.

### Step 3 — Q3: Regression

**Student prompt**

> I have reviewed the work for Question 2. Continue with Question 3 using the Ames House Prices dataset. Help implement the required regression experiments, preprocessing pipelines, model selection, and evaluation procedures. Generate the required tables and figures from the experimental outputs.

**Technical assistance:** Regression experiment implementation, model fitting, evaluation, and output generation in `src/q3_regression.py`.

### Step 4 — Q4: Trees and Ensembles

**Student prompt**

> I have reviewed the implementation and results for Question 3. Proceed with Question 4. Implement the required decision tree and ensemble experiments using the specified evaluation protocol. Check model compatibility, metric computation, and consistency across the experiments.

**Technical assistance:** Tree and ensemble implementations, cross-validation, model comparisons, and debugging of classifier compatibility and scoring errors in `src/q4_trees_ensembles.py`.

### Step 5 — Q5: Model Selection and Final Evaluation

**Student prompt**

> I have reviewed Question 4 and its outputs. Continue with Question 5. Implement the required model selection and robustness experiments. Prepare the final evaluation procedure so that the selected configurations are fixed before accessing the held-out test set. Ensure that the evaluation can be verified and reproduced.

**Technical assistance:** Model selection, robustness experiments, configuration verification, and the controlled final-test procedure in `src/q5_model_selection.py` and `src/final_test.py`.

### Step 6 — Technical Verification

**Student prompt**

> I have reviewed the implementation of all five questions. Perform a technical consistency check of the code, experimental protocol, generated results, and reproducibility procedures. Identify implementation errors and address confirmed technical issues without writing scientific interpretations for the report.

**Technical assistance:** Read-only technical reviews (including supplementary OpenAI Codex assistance), debugging, consistency checks, and regeneration of affected experimental outputs. Final-test safeguards and configuration checks were also reviewed.

### Step 7 — Final Report Preparation

**Student prompt**

> Use my final report text, including my scientific interpretations and discussion, without rewriting or paraphrasing it. Help with LaTeX formatting, table and figure references, numerical consistency checks, and PDF compilation.

**Technical assistance:** Integration of student-authored text, LaTeX formatting, reference checks, and verification of reported numerical values against saved experimental outputs.

### Step 8 — Pre-submission Check (8 December 2026)

**Student prompt** (translated from Turkish and condensed)

> Check my submission against the exam instructions before I submit it. Fix the technical issues, and show me where the report needs more evidence-based analysis; I will write that text myself.

**Technical assistance:** Check of the report, code and outputs against the exam instructions (data leakage, test-set use, saved hashes, links); LaTeX fixes (float placement, cross-references); a list of places where the analysis was too short, with the relevant numbers from the saved tables; correction of numbers that were copied wrongly into my text. Claude Code did not write the interpretations; I wrote the added text myself.

## 3. Additional assistance

ChatGPT (8 December 2026): final checks of the finished report only — formatting, fonts, spelling errors, file paths, archive cleanup and PDF compilation. It did not write or rewrite the report text. These document-related checks are listed separately from coding, debugging, and environment setup.

OpenAI Codex: supplementary read-only technical code review (Step 6). It was also asked to look at the finished report and fix font and formatting issues; the original prompt text is no longer available, so this entry describes it in my own words. It did not write or rewrite the report text.

## 4. Authorship Statement

The student personally wrote the scientific interpretations, discussion, and conclusions, reviewed the experimental outputs, and made the final scientific judgments. LLM assistance covered the technical and document-related activities described above. Reported numerical results were generated by executing the experiment scripts.
