import numpy as np
import pandas as pd

import config
from agreement import spearman
from data import load_data
from explain import EXPLANATIONS, run_cv
from utils import save_csv, setup

AGREEMENT_PAIRS = {
    "LRvsRF_SHAP": (("LR", "SHAP"), ("RF", "SHAP")),
    "LRvsRF_Perm": (("LR", "Perm"), ("RF", "Perm")),
    "SHAPvsPerm_LR": (("LR", "SHAP"), ("LR", "Perm")),
    "SHAPvsPerm_RF": (("RF", "SHAP"), ("RF", "Perm")),
}
# performance measure used for each consistency measure in part 1
PERFORMANCE_FOR = {
    "LRvsRF_SHAP": "mean_balacc", "LRvsRF_Perm": "mean_balacc",
    "SHAPvsPerm_LR": "LR_balacc", "SHAPvsPerm_RF": "RF_balacc",
    "stability_LR_SHAP": "LR_balacc", "stability_RF_SHAP": "RF_balacc",
    "stability_LR_Perm": "LR_balacc", "stability_RF_Perm": "RF_balacc",
}


def consistency_per_round(importances):
    n = len(importances[EXPLANATIONS[0]])
    table = pd.DataFrame({
        name: [spearman(importances[a][i], importances[b][i]) for i in range(n)]
        for name, (a, b) in AGREEMENT_PAIRS.items()
    })
    for key in EXPLANATIONS:
        # stability of round i = mean spearman with all the other rounds
        M = np.array([[spearman(importances[key][i], importances[key][j]) if i != j else np.nan
                       for j in range(n)] for i in range(n)])
        table[f"stability_{key[0]}_{key[1]}"] = np.nanmean(M, axis=1)
    return table


def mean_balanced_accuracy(perf):
    return (perf["LR_balacc"] + perf["RF_balacc"]) / 2


def add_label_noise(y, fraction, seed):
    # pick a fraction of the patients and shuffle their labels between them
    rng = np.random.RandomState(seed)
    y_noisy = y.copy()
    chosen = rng.choice(len(y), int(round(fraction * len(y))), replace=False)
    y_noisy.iloc[chosen] = rng.permutation(y.iloc[chosen].values)
    return y_noisy


def summary_row(noise, labels_changed, perf, consistency):
    row = {"label_noise": noise, "labels_changed": labels_changed,
           "balanced_acc": mean_balanced_accuracy(perf).mean(), **consistency.mean().to_dict()}
    # average of the two models
    row["SHAPvsPerm"] = (row["SHAPvsPerm_LR"] + row["SHAPvsPerm_RF"]) / 2
    row["stability_SHAP"] = (row["stability_LR_SHAP"] + row["stability_RF_SHAP"]) / 2
    row["stability_Perm"] = (row["stability_LR_Perm"] + row["stability_RF_Perm"]) / 2
    return row


if __name__ == "__main__":
    setup("label_noise_run.log")
    X, y = load_data()

    # Part 1: within the real data
    importances, perf, _, _ = run_cv(X, y, config.N_REPEATS, seed=config.SEED)
    consistency = consistency_per_round(importances)
    perf["mean_balacc"] = mean_balanced_accuracy(perf)
    print(f"1) WITHIN REAL DATA ({len(perf)} CV rounds): Spearman correlation between round performance and round consistency")
    print(f"   (balanced accuracy of the rounds only varies between {perf['mean_balacc'].min():.2f} and {perf['mean_balacc'].max():.2f})")
    within = []
    for measure, perf_measure in PERFORMANCE_FOR.items():
        r = spearman(consistency[measure], perf[perf_measure])
        within.append({"consistency_measure": measure, "performance_measure": perf_measure,
                       "spearman_r": round(r, 3), "n_rounds": len(perf)})
        print(f"   {measure:20s} vs {perf_measure:12s}: r = {r:+.2f}")
    save_csv(pd.DataFrame(within), "within_data_correlations.csv")

    # Part 2: labels made noisy on purpose
    rows = [summary_row(0.0, 0.0, perf, consistency)]
    for fraction in config.LABEL_NOISE_LEVELS:
        seed = int(round(fraction * 100))   # 20, 40, 60, 80, 100
        y_noisy = add_label_noise(y, fraction, seed)
        imps_noisy, perf_noisy, _, _ = run_cv(X, y_noisy, config.N_REPEATS_NULL, seed=seed)
        changed = float((y_noisy != y).mean())
        rows.append(summary_row(fraction, changed, perf_noisy, consistency_per_round(imps_noisy)))
    table = pd.DataFrame(rows)

    columns = ["label_noise", "balanced_acc", "LRvsRF_SHAP", "LRvsRF_Perm", "SHAPvsPerm", "stability_SHAP", "stability_Perm"]
    save_csv(table[columns], "performance_vs_consistency.csv", decimals=2)
    save_csv(table, "performance_vs_consistency_full.csv")
    print("\n2) SIGNAL WEAKENED ON PURPOSE (Spearman between rankings, mean over rounds; label_noise 1.0 = fully shuffled)")
    print(table[["label_noise", "labels_changed"] + columns[1:]].round(2).to_string(index=False))
    print("   Note: the real-label row uses 50 CV rounds, each noisy row 10 rounds and ONE random noise draw.")
