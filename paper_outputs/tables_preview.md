# Results tables (preview)

LaTeX versions are in `tables/*.tex` (need `\usepackage{booktabs}`). Values come unchanged from the result files in all.txt unless a note says they were derived.


## Table 1. Model performance (mean ± SD over 50 folds)

| Model               | Accuracy      | Balanced accuracy   | Macro F1      | AUC (OvR)     |
|:--------------------|:--------------|:--------------------|:--------------|:--------------|
| Logistic regression | 0.882 ± 0.056 | 0.883 ± 0.057       | 0.881 ± 0.057 | 0.977 ± 0.017 |
| Random forest       | 0.877 ± 0.048 | 0.876 ± 0.050       | 0.875 ± 0.049 | 0.986 ± 0.011 |
| Chance level        | 0.250         | 0.250               | --            | 0.500         |

## Table 2. Explanation agreement vs the shuffled-label null

| Type            | Comparison           | Spearman real [2.5–97.5%]   | Spearman null mean [min, max]   | Spearman excess   |   Top-5 real | Top-5 null mean [min, max]   | Top-5 excess   |
|:----------------|:---------------------|:----------------------------|:--------------------------------|:------------------|-------------:|:-----------------------------|:---------------|
| Across models   | SHAP: LR vs RF       | 0.85 [0.75, 0.91]           | 0.65 [0.51, 0.78]               | +0.20 †           |         0.68 | 0.48 [0.34, 0.67]            | +0.20 †        |
|                 | PI: LR vs RF         | 0.54 [0.28, 0.81]           | 0.17 [-0.04, 0.27]              | +0.37 †           |         0.57 | 0.25 [0.18, 0.36]            | +0.32 †        |
| Across methods  | LR: SHAP vs PI       | 0.61 [0.23, 0.84]           | -0.01 [-0.16, 0.16]             | +0.62 †           |         0.58 | 0.22 [0.10, 0.32]            | +0.36 †        |
|                 | RF: SHAP vs PI       | 0.61 [0.27, 0.86]           | 0.01 [-0.15, 0.19]              | +0.60 †           |         0.64 | 0.23 [0.16, 0.44]            | +0.41 †        |
| Stability       | LR-SHAP              | 0.85 [0.72, 0.95]           | 0.44 [0.18, 0.66]               | +0.41 †           |         0.73 | 0.40 [0.25, 0.57]            | +0.33 †        |
|                 | RF-SHAP              | 0.92 [0.83, 0.98]           | 0.55 [0.41, 0.70]               | +0.37 †           |         0.83 | 0.44 [0.35, 0.61]            | +0.39 †        |
|                 | LR-PI                | 0.52 [0.17, 0.82]           | 0.04 [-0.03, 0.16]              | +0.47 †           |         0.51 | 0.21 [0.17, 0.28]            | +0.30 †        |
|                 | RF-PI                | 0.54 [0.10, 0.84]           | 0.06 [-0.01, 0.20]              | +0.48 †           |         0.52 | 0.22 [0.18, 0.28]            | +0.30 †        |
| Random rankings | chance (17 features) | 0.00                        | --                              | --                |         0.19 | --                           | --             |


_† real value above all 20 null permutations (p ≤ 0.048). Brackets on real values are fold-to-fold spread, not CIs._


## Table 3. Label-noise degradation

| Labels re-shuffled   |   Balanced accuracy |   SHAP: LR vs RF |   PI: LR vs RF |   SHAP vs PI |   Stability SHAP |   Stability PI |
|:---------------------|--------------------:|-----------------:|---------------:|-------------:|-----------------:|---------------:|
| 0%                   |                0.88 |             0.85 |           0.54 |         0.61 |             0.89 |           0.54 |
| 20%                  |                0.71 |             0.72 |           0.39 |         0.45 |             0.75 |           0.46 |
| 40%                  |                0.55 |             0.62 |           0.35 |         0.41 |             0.68 |           0.36 |
| 60%                  |                0.38 |             0.68 |           0.36 |         0.17 |             0.7  |           0.11 |
| 80%                  |                0.34 |             0.69 |           0.3  |         0.13 |             0.67 |           0.09 |
| 100%                 |                0.23 |             0.65 |           0.3  |        -0.14 |             0.43 |           0.02 |

## Table 3b. Within-data correlation: fold performance vs fold consistency

| Type           | Consistency measure   | Balanced accuracy of   |   Spearman r |   Folds |
|:---------------|:----------------------|:-----------------------|-------------:|--------:|
| Across models  | SHAP: LR vs RF        | Mean of LR and RF      |       -0.066 |      50 |
| Across models  | PI: LR vs RF          | Mean of LR and RF      |       -0.006 |      50 |
| Across methods | LR: SHAP vs PI        | LR                     |        0.321 |      50 |
| Across methods | RF: SHAP vs PI        | RF                     |        0.325 |      50 |
| Stability      | LR-SHAP               | LR                     |        0.377 |      50 |
| Stability      | RF-SHAP               | RF                     |        0.109 |      50 |
| Stability      | LR-PI                 | LR                     |        0.412 |      50 |
| Stability      | RF-PI                 | RF                     |        0.095 |      50 |


_Fold balanced accuracy ranges only 0.79–0.98. Folds are not independent, so no p-values._


## Table 4. Expert-rule direction alignment (summary)

| Measure                                |   Real labels | Real range   |   Shuffled labels | Shuffled range   |
|:---------------------------------------|--------------:|:-------------|------------------:|:-----------------|
| SHAP direction matches expert rule, LR |          0.78 | 0.68–0.84    |              0.49 | 0.37–0.58        |
| SHAP direction matches expert rule, RF |          0.8  | 0.74–0.89    |              0.52 | 0.40–0.66        |
| LR and RF SHAP directions agree        |          0.84 | 0.71–0.95    |              0.86 | 0.76–0.93        |


_37 pairs with an explicit rule. Rules match raw data in 22/22 pairs with a clear difference. Both models ≥90% match: 19/37; at least one model <50%: 12/37._


## Table S1. Expert-rule alignment per (class, symptom) pair

| Class          | Symptom             | Rule direction   |   Raw prevalence difference |   LR match (% of folds) |   RF match (% of folds) |
|:---------------|:--------------------|:-----------------|----------------------------:|------------------------:|------------------------:|
| Normal         | Mood Swing          | absent           |                       -0.59 |                     100 |                     100 |
| Normal         | Suicidal thoughts   | absent           |                       -0.54 |                     100 |                     100 |
| Normal         | Anorexia            | absent           |                       -0.2  |                      88 |                     100 |
| Normal         | Authority Respect   | present          |                        0.37 |                     100 |                     100 |
| Normal         | Try-Explanation     | present          |                       -0.01 |                      96 |                      78 |
| Normal         | Aggressive Response | absent           |                       -0.16 |                     100 |                     100 |
| Normal         | Ignore & Move-On    | present          |                        0.16 |                     100 |                     100 |
| Normal         | Nervous Break-down  | absent           |                       -0.42 |                     100 |                     100 |
| Normal         | Admit Mistakes      | present          |                        0.19 |                      18 |                      90 |
| Normal         | Overthinking        | absent           |                       -0.28 |                     100 |                     100 |
| Bipolar Type-1 | Mood Swing          | present          |                        0.55 |                     100 |                     100 |
| Bipolar Type-1 | Suicidal thoughts   | present          |                       -0.11 |                      42 |                      40 |
| Bipolar Type-1 | Anorexia            | present          |                        0.2  |                      38 |                     100 |
| Bipolar Type-1 | Authority Respect   | absent           |                       -0.23 |                     100 |                     100 |
| Bipolar Type-1 | Try-Explanation     | present          |                        0.08 |                      50 |                      48 |
| Bipolar Type-1 | Aggressive Response | present          |                        0.49 |                     100 |                     100 |
| Bipolar Type-1 | Ignore & Move-On    | absent           |                       -0.31 |                     100 |                     100 |
| Bipolar Type-1 | Nervous Break-down  | present          |                        0.07 |                      98 |                      94 |
| Bipolar Type-1 | Admit Mistakes      | absent           |                       -0.22 |                     100 |                     100 |
| Bipolar Type-1 | Overthinking        | absent           |                       -0.01 |                      58 |                      18 |
| Bipolar Type-2 | Mood Swing          | present          |                        0.71 |                     100 |                     100 |
| Bipolar Type-2 | Suicidal thoughts   | present          |                        0.36 |                     100 |                     100 |
| Bipolar Type-2 | Anorexia            | present          |                        0.09 |                      58 |                      80 |
| Bipolar Type-2 | Authority Respect   | absent           |                        0.12 |                       0 |                       0 |
| Bipolar Type-2 | Try-Explanation     | present          |                        0.01 |                      68 |                      72 |
| Bipolar Type-2 | Aggressive Response | present          |                       -0.04 |                      66 |                      20 |
| Bipolar Type-2 | Ignore & Move-On    | present          |                        0.05 |                      44 |                      90 |
| Bipolar Type-2 | Nervous Break-down  | present          |                        0.26 |                     100 |                     100 |
| Bipolar Type-2 | Admit Mistakes      | absent           |                       -0.01 |                       0 |                       0 |
| Bipolar Type-2 | Overthinking        | present          |                        0.01 |                      62 |                      32 |
| Depression     | Mood Swing          | absent           |                       -0.64 |                     100 |                     100 |
| Depression     | Suicidal thoughts   | present          |                        0.27 |                     100 |                     100 |
| Depression     | Anorexia            | present          |                       -0.08 |                      98 |                      36 |
| Depression     | Aggressive Response | absent           |                       -0.26 |                      88 |                     100 |
| Depression     | Ignore & Move-On    | present          |                        0.09 |                      64 |                      66 |
| Depression     | Nervous Break-down  | present          |                        0.09 |                      36 |                      96 |
| Depression     | Overthinking        | present          |                        0.27 |                     100 |                     100 |

## Table 5. Per-class results

| Class          |   n |   LR precision |   LR recall |   LR F1 |   RF precision |   RF recall |   RF F1 |   Confusion rate | Most confused with   |   Mean excess agreement (Spearman) |
|:---------------|----:|---------------:|------------:|--------:|---------------:|------------:|--------:|-----------------:|:---------------------|-----------------------------------:|
| Normal         |  30 |          0.86  |       0.857 |   0.858 |          0.791 |       0.883 |   0.835 |            0.13  | Depression           |                              0.296 |
| Bipolar Type-1 |  28 |          0.831 |       0.893 |   0.861 |          0.882 |       0.829 |   0.855 |            0.139 | Normal               |                              0.446 |
| Bipolar Type-2 |  31 |          0.957 |       0.929 |   0.943 |          0.921 |       0.935 |   0.928 |            0.068 | Bipolar Type-1       |                              0.49  |
| Depression     |  31 |          0.883 |       0.852 |   0.867 |          0.923 |       0.855 |   0.888 |            0.147 | Normal               |                              0.325 |


_Precision and F1 derived here from the pooled confusion matrices; recall matches the saved per-class file._


## Table 6. Per-class agreement: real Spearman (excess over null)

| Comparison     | Normal         | Bipolar Type-1   | Bipolar Type-2   | Depression     |
|:---------------|:---------------|:-----------------|:-----------------|:---------------|
| SHAP: LR vs RF | 0.63 (+0.04) * | 0.85 (+0.25)     | 0.85 (+0.26)     | 0.71 (+0.11) * |
| PI: LR vs RF   | 0.58 (+0.18)   | 0.64 (+0.27)     | 0.67 (+0.29)     | 0.57 (+0.17)   |
| LR: SHAP vs PI | 0.45 (+0.45)   | 0.58 (+0.61)     | 0.66 (+0.71)     | 0.46 (+0.46)   |
| RF: SHAP vs PI | 0.52 (+0.51)   | 0.64 (+0.66)     | 0.66 (+0.70)     | 0.58 (+0.55)   |
| LR-SHAP        | 0.73 (+0.35)   | 0.87 (+0.47)     | 0.88 (+0.51)     | 0.75 (+0.37)   |
| RF-SHAP        | 0.85 (+0.38)   | 0.89 (+0.39)     | 0.88 (+0.40)     | 0.92 (+0.41)   |
| LR-PI          | 0.47 (+0.36)   | 0.53 (+0.42)     | 0.63 (+0.53)     | 0.47 (+0.33)   |
| RF-PI          | 0.51 (+0.37)   | 0.61 (+0.47)     | 0.73 (+0.62)     | 0.54 (+0.40)   |


_* real value not above all 20 nulls._


## Table S2. Average feature rank

| Feature             |   LR-SHAP |   RF-SHAP |   LR-PI |   RF-PI |
|:--------------------|----------:|----------:|--------:|--------:|
| Mood Swing          |       1   |       1   |     1   |     1   |
| Sadness             |       2   |       3.3 |     3.3 |     4.9 |
| Optimism            |       3.3 |       2.2 |     4.2 |     3.9 |
| Euphoric            |       4.2 |       5.9 |     6.3 |     6.6 |
| Suicidal thoughts   |       5.4 |       5.4 |     7.5 |     7.6 |
| Sexual Activity     |       6   |       3.5 |     6.5 |     3.8 |
| Concentration       |       7.9 |      11.8 |     9   |    12.2 |
| Authority Respect   |       9   |       8   |     9.6 |    12.1 |
| Aggressive Response |      10   |       8.4 |    10.8 |    11.3 |
| Nervous Break-down  |      10.4 |      10.5 |    11.4 |    10.7 |
| Admit Mistakes      |      11.5 |      14.9 |    10.7 |    10.7 |
| Overthinking        |      11.6 |      11.5 |    12.2 |    10.7 |
| Sleep disorder      |      11.8 |      12.9 |    11.5 |    11.5 |
| Ignore & Move-On    |      13.2 |      13.1 |    10.7 |    11.8 |
| Exhausted           |      14   |       8.6 |    12.4 |    11.2 |
| Anorexia            |      15.8 |      14.9 |    12.9 |    11.4 |
| Try-Explanation     |      16   |      16.9 |    13   |    11.5 |
