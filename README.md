# How Much Explanation Agreement Is Signal?

**A Null-Baseline and Expert-Rule Evaluation of SHAP and Permutation Importance in Diagnosing Bipolar and Depressive Disorders across Multiple Models**

Habiba Ayma, Toka Moustafa, Leqaa Hani, Prof. Sarah El-Metwally
Computer Science Department, Faculty of Computer and Information Science, Mansoura University, Egypt

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-green)
![Dataset](https://img.shields.io/badge/data-CC0-lightgrey)

This repository holds the full code for the experiments in the paper. Running it from scratch regenerates every number, table and figure in the paper.

---

## Overview

Papers often take agreement between feature-importance explanations as a sign that the explanations can be trusted. For example, two models might both rank the same symptoms as most important. This raw agreement is rarely compared with the agreement you would get when the model has learned **nothing**.

This study measures how much of the agreement between SHAP and permutation importance (PI), across two models, is real diagnostic signal. Each agreement value is compared with an **empirical null**, built by retraining the whole pipeline on shuffled labels.

### Research questions

| # | Question | Script |
|---|----------|--------|
| RQ1 | Do explanations agree **across models** (LR vs RF) and **across methods** (SHAP vs PI), and how **stable** are they across folds? | `01` |
| RQ2 | How much of that agreement lies **above a shuffled-label null**? | `02` |
| RQ3 | Does agreement follow **predictive performance** when label signal is removed step by step? | `03` |
| RQ4 | Is agreement lower for the **classes the models confuse**? | `04` |
| RQ5 | Do the **directions** of class-specific SHAP effects match a published **expert rule system**? | `05` |

---

## Dataset

**Mental disorder symptom dataset**, Karbalaeipour et al. (2023), Harvard Dataverse, [doi:10.7910/DVN/0FNET5](https://doi.org/10.7910/DVN/0FNET5), license CC0.

| | |
|---|---|
| Patients | 120 |
| Classes | Normal (30), Bipolar Type-1 (28), Bipolar Type-2 (31), Depression (31) |
| Features | 17 symptoms: 4 frequency scales (coded 0–3), 3 scores out of 10, 10 yes/no answers (coded 1/0) |

A copy is in `data/Dataset-Mental-Disorders.csv`. Column names keep the original spelling (e.g. `Optimisim`, `Anorxia`). The spelling is fixed only in the labels of the paper's tables and figures.

The expert rules in script `05` come from Zolfagharnasab et al. (2025), a rule-based expert system for the same four diagnoses. The models never see the rules as input. They are used only as a reference to compare SHAP directions against.

---

## Methods

```
                 ┌──────────────── repeated stratified 5-fold CV (10 repeats = 50 folds) ────────────────┐
  dataset  ──►   │ preprocessing (fit on train only) ─► LR / RF ─► SHAP + permutation importance (test) │ ──► agreement
                 └───────────────────────────────────────────────────────────────────────────────────────┘
                         same pipeline, labels shuffled (20 permutations × 10 folds)  ──►  null agreement
```

| Component | Setting |
|-----------|---------|
| Preprocessing | `StandardScaler` on the 7 numeric scales; yes/no features passed through as 0/1; fitted on the training part of each fold only |
| Logistic regression | `class_weight="balanced"`, `max_iter=5000` (L2, multinomial) |
| Random forest | 200 trees, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=0` |
| Validation | Repeated stratified 5-fold CV, 10 repeats (50 folds) |
| SHAP | `LinearExplainer` (LR, training data as background), `TreeExplainer` (RF); importance = mean \|SHAP\| on the test fold |
| Permutation importance | Drop in balanced accuracy, 5 repeats per feature (per class: drop in one-vs-rest AUC) |
| Agreement metrics | Spearman ρ of the full 17-feature ranking; Jaccard overlap of the top-5 (and top-10) features, ties broken at random |
| Stability | The same explanation compared between folds (400 sampled fold pairs) |
| Null | Labels shuffled (seeds 100–119), whole pipeline retrained, 20 permutations × 10 folds; permutation *p* = (1 + #null ≥ real) / (N + 1) |
| Label noise | 20 / 40 / 60 / 80 / 100 % of the labels re-shuffled |
| Expert rules | Sign of (mean SHAP with symptom − mean SHAP without) compared with the rule direction for 37 (class, symptom) pairs; shuffled-label control |

All random steps use fixed seeds (see `config.py`).

---

## Main results

| Comparison | Real ρ | Null mean ρ [min, max] | Excess |
|------------|:------:|:----------------------:|:------:|
| SHAP: LR vs RF | 0.85 | 0.65 [0.51, 0.78] | **+0.20** |
| PI: LR vs RF | 0.54 | 0.17 [−0.04, 0.27] | **+0.37** |
| LR: SHAP vs PI | 0.61 | −0.01 [−0.16, 0.16] | **+0.62** |
| RF: SHAP vs PI | 0.61 | 0.01 [−0.15, 0.19] | **+0.60** |

- Both models reach a balanced accuracy of about **0.88** (chance = 0.25).
- Cross-model SHAP agreement looks high (ρ = 0.85). However, models trained on **shuffled labels already agree at ρ = 0.65**, so only 0.20 of it reflects diagnostic signal.
- Cross-model SHAP agreement stays between 0.62 and 0.69 as labels are re-shuffled, even when accuracy falls to chance.
- SHAP directions match the expert rules in **78 % (LR)** and **80 % (RF)** of rule pairs, against about 50 % under shuffled labels.

The full results are in the paper and in `paper_outputs/` after running the code.

---

## Repository structure

```
├── config.py                          all settings: paths, seeds, CV sizes, model hyperparameters
├── data.py                            loads the CSV, encodes the answers, defines the preprocessing
├── explain.py                         models, SHAP, permutation importance, the CV loop
├── agreement.py                       Spearman, top-k Jaccard, stability, chance level
├── utils.py                           logging and saving CSV files
│
├── 01_main_agreement.py               performance + agreement of the 4 explanations       (RQ1)
├── 02_null_excess.py                  shuffled-label null and excess agreement            (RQ2)
├── 03_performance_vs_consistency.py   within-data correlation + label-noise experiment    (RQ3)
├── 04_per_class_agreement.py          per-class agreement vs class confusion              (RQ4)
├── 05_rules_vs_explanations.py        SHAP directions vs expert-rule directions           (RQ5)
│
├── run_all.py                         runs 01–05 and make_paper_outputs.py in order
├── make_paper_outputs.py              builds the paper's tables (.tex/.csv) and figures (.pdf/.png)
│
├── data/Dataset-Mental-Disorders.csv
├── results/                           raw results and a log for each script (created by the scripts)
├── paper_outputs/                     tables/, figures/, data/ for the paper (created by make_paper_outputs.py)
└── requirements.txt
```

---

## Installation

Python 3.12 or 3.13 is required.

```bash
git clone https://github.com/YattaHab/XAI-Agreement-Mood-Disorders.git
cd XAI-Agreement-Mood-Disorders
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact library versions used for the paper (numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, shap 0.54.1, matplotlib 3.11.2).

---

## Reproducing the paper

```bash
python run_all.py
```

This command runs the five experiment scripts and then builds the tables and figures. It takes about **1–1.5 hours** on a 4-core laptop.

| Script | Approx. time | Main outputs in `results/` |
|--------|:------------:|----------------------------|
| `01_main_agreement.py` | 5–8 min | `performance_summary.csv`, `confusion_LR.csv`, `confusion_RF.csv`, `harvard_agreement_results.csv`, `average_feature_ranks.csv` |
| `02_null_excess.py` | 20–30 min | `null_per_permutation.csv`, `excess_with_range.csv` |
| `03_performance_vs_consistency.py` | 10–16 min | `within_data_correlations.csv`, `performance_vs_consistency.csv` |
| `04_per_class_agreement.py` | 25–30 min | `per_class_agreement.csv`, `per_class_confusion_vs_agreement.csv` |
| `05_rules_vs_explanations.py` | < 1 min | `rules_summary.csv`, `rules_direction_pairs.csv` |
| `make_paper_outputs.py` | < 1 min | `paper_outputs/tables/*.tex, *.csv`, `paper_outputs/figures/*.pdf, *.png` |

Each script can also be run on its own (`python 01_main_agreement.py`, ...). Script `02` reads the output of `01`, so `01` must run first. `make_paper_outputs.py` can be re-run alone, in seconds, to rebuild the tables and figures from `results/`.

**Note on reproducibility.** With the pinned versions, the numbers match the paper. The random forest trains on all CPU cores (`n_jobs=-1`), so a few per-class permutation-importance values can change in the third decimal between runs. This can move a rounded value by 0.01. No conclusion depends on it.

---

## Citation

If you use this code, please cite the paper:

```bibtex
@article{ayma_explanation_agreement,
  title   = {How Much Explanation Agreement Is Signal? A Null-Baseline and Expert-Rule Evaluation
             of SHAP and Permutation in Diagnosing Bipolar and Depressive Disorders across Multiple Models},
  author  = {Ayma, Habiba and Moustafa, Toka and Hani, Leqaa and El-Metwally, Sarah},
  journal = {(to be added)},
  year    = {(to be added)}
}
```

Please also cite the dataset:

> Karbalaeipour et al. (2023). Mental disorder symptom dataset. Harvard Dataverse. https://doi.org/10.7910/DVN/0FNET5

## License

The dataset is released under CC0 by its authors. Add a `LICENSE` file to state the license of the code (for example MIT).
