import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from agreement import mean_pairwise_spearman, similarity
from data import load_data, shuffled_labels
from explain import EXPLANATIONS, MODELS, run_cv
from utils import save_csv, setup

COMPARISONS = {
    "SHAP: LR vs RF": (("LR", "SHAP"), ("RF", "SHAP")),
    "Perm: LR vs RF": (("LR", "Perm"), ("RF", "Perm")),
    "LR: SHAP vs Perm": (("LR", "SHAP"), ("LR", "Perm")),
    "RF: SHAP vs Perm": (("RF", "SHAP"), ("RF", "Perm")),
}


def class_metrics(importances):
    # rows = classes, columns = agreement and stability (mean over rounds)
    n = len(importances[EXPLANATIONS[0]])
    result = {}
    for c in range(len(config.CLASSES)):
        row = {}
        for name, (a, b) in COMPARISONS.items():
            sims = [similarity(importances[a][i][:, c], importances[b][i][:, c]) for i in range(n)]
            row[f"{name} | spearman"] = np.nanmean([s["spearman"] for s in sims])
            row[f"{name} | top5"] = np.mean([s["jaccard_top5"] for s in sims])
        for key in EXPLANATIONS:
            vectors = np.array([importances[key][i][:, c] for i in range(n)])
            row[f"stability {key[0]}-{key[1]} | spearman"] = mean_pairwise_spearman(vectors)
        result[c] = row
    return pd.DataFrame(result).T


def real_vs_null_long(real, null):
    # one row per (class, metric)
    rows = []
    for ci, class_name in enumerate(config.CLASSES):
        for mi, metric in enumerate(real.columns):
            r, v = real.iloc[ci, mi], null[:, ci, mi]
            rows.append({"class": class_name, "metric": metric, "real": r,
                         "null_mean": np.nanmean(v), "null_min": np.nanmin(v), "null_max": np.nanmax(v),
                         "excess": r - np.nanmean(v), "real_above_all_nulls": bool(r > np.nanmax(v))})
    return pd.DataFrame(rows)


def confusion_vs_agreement(confusion, long):
    rows = []
    for ci, class_name in enumerate(config.CLASSES):
        row = {"class": class_name}
        for m in MODELS:
            row[f"{m}_recall"] = confusion[m][ci, ci] / confusion[m][ci].sum()
        row["confusion_rate"] = 1 - np.mean([row["LR_recall"], row["RF_recall"]])
        errors = confusion["LR"][ci] + confusion["RF"][ci]
        errors[ci] = 0   # ignore the correct predictions
        row["most_confused_with"] = config.CLASSES[int(errors.argmax())]
        # mean excess spearman of the 4 agreement comparisons (without stability)
        is_agreement = long["metric"].str.endswith("| spearman") & ~long["metric"].str.startswith("stability")
        row["mean_excess_agreement_spearman"] = long.loc[(long["class"] == class_name) & is_agreement, "excess"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    setup("per_class_run.log")
    start = time.time()
    X, y = load_data()

    importances, _, _, confusion = run_cv(X, y, config.N_REPEATS, seed=config.SEED, per_class=True)
    real = class_metrics(importances)
    print(f"real run done ({time.time() - start:.0f}s)", flush=True)

    null = []
    for s in range(config.N_NULL_PERMUTATIONS):
        y_null = shuffled_labels(y, config.NULL_LABEL_SEED_START + s)
        null.append(class_metrics(run_cv(X, y_null, config.N_REPEATS_NULL, seed=s, per_class=True)[0]).values)
        print(f"null permutation {s + 1}/{config.N_NULL_PERMUTATIONS} ({time.time() - start:.0f}s)", flush=True)
    null = np.array(null)   # (permutations, classes, metrics)

    long = real_vs_null_long(real, null)
    save_csv(long, "per_class_agreement.csv", decimals=3)
    summary = confusion_vs_agreement(confusion, long)
    save_csv(summary, "per_class_confusion_vs_agreement.csv", decimals=3)

    print("\n=== CONFUSION (pooled over all test rounds, LR+RF) vs EXCESS AGREEMENT per class ===")
    print(summary.round(2).to_string(index=False))
    r = spearmanr(summary["confusion_rate"], summary["mean_excess_agreement_spearman"])[0]
    print(f"\nRank correlation across the 4 classes (confusion rate vs mean excess agreement): {r:+.2f}"
          "   (only 4 points: descriptive, not a test)")
    print("\n=== SPEARMAN AGREEMENT per class: real | null mean | excess ===")
    spearman_rows = long[long["metric"].str.endswith("| spearman")]
    print(spearman_rows.pivot(index="metric", columns="class", values=["real", "null_mean", "excess"]).round(2).to_string())
    print(f"\nSaved to {config.RESULTS_DIR}  ({time.time() - start:.0f}s)")
