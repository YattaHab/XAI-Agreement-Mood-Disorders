import numpy as np
import pandas as pd
from sklearn.base import clone

import config
from data import load_data, make_preprocessor, shuffled_labels
from explain import MODELS, make_cv, shap_values
from utils import save_csv, setup

# expert rule direction of each symptom for [Normal, Bipolar Type-1, Bipolar Type-2, Depression]
# +1 = symptom supports the class, -1 = against it, 0 = no rule
EXPERT_RULES = {
    "Mood Swing":          [-1, +1, +1, -1],
    "Suicidal thoughts":   [-1, +1, +1, +1],
    "Anorxia":             [-1, +1, +1, +1],
    "Authority Respect":   [+1, -1, -1,  0],
    "Try-Explanation":     [+1, +1, +1,  0],
    "Aggressive Response": [-1, +1, +1, -1],
    "Ignore & Move-On":    [+1, -1, +1, +1],
    "Nervous Break-down":  [-1, +1, +1, +1],
    "Admit Mistakes":      [+1, -1, -1,  0],
    "Overthinking":        [-1, -1, +1, +1],
}
SYMPTOMS = list(EXPERT_RULES)
RULE = np.array([EXPERT_RULES[s] for s in SYMPTOMS]).T   # (4 classes, 10 symptoms)
HAS_RULE = RULE != 0


def shap_directions(X, y, n_repeats, seed):
    # for each round: mean SHAP of patients with the symptom - mean SHAP of patients without it
    directions = {m: [] for m in MODELS}
    for train_idx, test_idx in make_cv(n_repeats, seed).split(X, y):
        prep = make_preprocessor(X).fit(X.iloc[train_idx])
        X_train, X_test = prep.transform(X.iloc[train_idx]), prep.transform(X.iloc[test_idx])
        for name, prototype in MODELS.items():
            model = clone(prototype).fit(X_train, y.iloc[train_idx])
            sv = shap_values(name, model, X_train, X_test)   # (patients, features, classes)
            effect = np.full((len(config.CLASSES), len(SYMPTOMS)), np.nan)
            for j, symptom in enumerate(SYMPTOMS):
                has = X_test[symptom].values > 0.5   # YES/NO columns are still 0/1
                col = list(X_test.columns).index(symptom)
                if has.any() and (~has).any():
                    effect[:, j] = sv[has, col, :].mean(axis=0) - sv[~has, col, :].mean(axis=0)
            directions[name].append(effect)
    return {m: np.array(v) for m, v in directions.items()}   # (rounds, classes, symptoms)


def share_matching_rules(effects):
    # share of rule pairs where the SHAP sign = rule sign (zeros skipped)
    shares = []
    for e in effects:
        usable = HAS_RULE & ~np.isnan(e) & (e != 0)
        shares.append((np.sign(e)[usable] == RULE[usable]).mean())
    return np.array(shares)


def share_same_direction(effects_a, effects_b):
    shares = []
    for a, b in zip(effects_a, effects_b):
        usable = HAS_RULE & ~np.isnan(a) & ~np.isnan(b)
        shares.append((np.sign(a)[usable] == np.sign(b)[usable]).mean())
    return np.array(shares)


def mean_and_range(values):
    return f"{np.mean(values):.2f}  (range over rounds {np.percentile(values, 2.5):.2f}-{np.percentile(values, 97.5):.2f})"


def summary_row(label, values_real, values_ctrl):
    return {"measure": label,
            "real_mean": np.mean(values_real), "real_lo": np.percentile(values_real, 2.5), "real_hi": np.percentile(values_real, 97.5),
            "shuffled_mean": np.mean(values_ctrl), "shuffled_lo": np.percentile(values_ctrl, 2.5), "shuffled_hi": np.percentile(values_ctrl, 97.5)}


if __name__ == "__main__":
    setup("rules_run.log")
    X, y = load_data()
    n_rules = int(HAS_RULE.sum())
    print(f"{n_rules} (class, symptom) pairs have an explicit expert rule direction ({RULE.size - n_rules} pairs have no rule)\n")

    # (a) raw data: how common the symptom is in the class minus in the other classes
    raw = np.array([[X.loc[y == c, s].mean() - X.loc[y != c, s].mean() for s in SYMPTOMS]
                    for c in range(len(config.CLASSES))])
    clear = np.abs(raw) >= config.CLEAR_PREVALENCE_DIFFERENCE
    raw_matches = (np.sign(raw) == RULE) & HAS_RULE
    print("(a) Do the expert rules match the RAW DATA direction? (full data, descriptive)")
    print(f"    match: {raw_matches[clear & HAS_RULE].sum()} of {(clear & HAS_RULE).sum()} pairs with a clear difference "
          f"(>={config.CLEAR_PREVALENCE_DIFFERENCE} in prevalence); {(HAS_RULE & ~clear).sum()} pairs have no clear difference in the data")

    # (b, c) SHAP directions with real labels and with shuffled labels
    real = shap_directions(X, y, config.N_REPEATS, seed=config.SEED)
    controls = [shap_directions(X, shuffled_labels(y, config.NULL_LABEL_SEED_START + s), config.N_REPEATS_NULL, s)
                for s in range(config.N_SHUFFLED_CONTROLS)]
    control = {m: np.concatenate([c[m] for c in controls]) for m in MODELS}

    summary = []
    print("\n(b) SHAP direction agreement with the expert rules (share of pairs, per CV round; 0.5 = coin flip)")
    for m in MODELS:
        r, c = share_matching_rules(real[m]), share_matching_rules(control[m])
        print(f"    {m}  real labels: {mean_and_range(r)}   |  shuffled-labels control: {mean_and_range(c)}")
        summary.append(summary_row(f"SHAP direction matches rule, {m}", r, c))
    print("\n(c) LR vs RF agree on direction (same pairs)")
    r, c = share_same_direction(real["LR"], real["RF"]), share_same_direction(control["LR"], control["RF"])
    print(f"    real labels: {mean_and_range(r)}   |  shuffled: {mean_and_range(c)}")
    summary.append(summary_row("LR and RF SHAP directions agree", r, c))
    save_csv(pd.DataFrame(summary), "rules_summary.csv", decimals=3)

    # (d) every rule pair separately
    rows = []
    for c in range(len(config.CLASSES)):
        for j, symptom in enumerate(SYMPTOMS):
            if not HAS_RULE[c, j]:
                continue
            row = {"class": config.CLASSES[c], "symptom": symptom, "expert_sign": int(RULE[c, j]),
                   "raw_data_diff": round(raw[c, j], 2)}
            for m in MODELS:
                signs = np.sign(real[m][:, c, j])
                signs = signs[~np.isnan(signs)]
                row[f"{m}_matches_rule_%"] = int(round(100 * np.mean(signs == RULE[c, j])))
            rows.append(row)
    pairs = pd.DataFrame(rows)
    save_csv(pairs, "rules_direction_pairs.csv")

    contradicted = pairs[(pairs["LR_matches_rule_%"] < 50) | (pairs["RF_matches_rule_%"] < 50)]
    print(f"\n(d) Pairs where a model mostly CONTRADICTS the rule ({len(contradicted)} of {n_rules}); "
          "raw_data_diff<0 means the symptom is LESS common in that class:")
    print(contradicted.to_string(index=False) if len(contradicted) else "    none")
    both_90 = int(((pairs["LR_matches_rule_%"] >= 90) & (pairs["RF_matches_rule_%"] >= 90)).sum())
    print(f"\nPairs where both models match the rule in >=90% of rounds: {both_90} of {n_rules}")
