import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from agreement import chance_level, spearman, summarize
from data import describe, load_data
from explain import EXPLANATIONS, MODELS, run_cv
from utils import save_csv, setup


def performance_table(perf):
    print(f"\n=== MODEL PERFORMANCE ({len(perf)} rounds; chance: accuracy 0.25, balanced acc 0.25, AUC 0.50) ===")
    print(perf.mean().round(3).to_string())
    save_csv(perf, "performance_per_round.csv", decimals=4)
    summary = pd.DataFrame({"mean": perf.mean(), "sd_over_rounds": perf.std()})
    save_csv(summary, "performance_summary.csv", decimals=4, index=True)


def confusion_tables(confusion):
    for name in MODELS:
        table = pd.DataFrame(confusion[name],
                             index=[f"true {c}" for c in config.CLASSES],
                             columns=[f"pred {c}" for c in config.CLASSES])
        print(f"\nConfusion matrix, {name} (all test rounds pooled; rows = true class):")
        print(table.to_string())
        save_csv(table, f"confusion_{name}.csv", index=True)


def agreement_table(importances, n_features):
    real = summarize(importances, "REAL labels")
    chance = pd.DataFrame([{"data": "random rankings",
                            "comparison": f"pure chance ({n_features} features)",
                            **chance_level(n_features)}])
    result = pd.concat([real, chance], ignore_index=True)
    columns = ["data", "comparison"] + [f"{m}{s}" for m in ["spearman", "jaccard_top5", "jaccard_top10"]
                                        for s in ["", "_lo", "_hi"]]
    save_csv(result[columns], "harvard_agreement_results.csv", decimals=2)
    save_csv(result[columns], "harvard_agreement_results_full.csv")
    print("\n=== AGREEMENT / STABILITY with the real labels (1 = identical, 0 = unrelated; null baseline: run 02_null_excess.py) ===")
    print(result[["comparison", "spearman", "jaccard_top5", "jaccard_top10"]].round(2).to_string(index=False))


def feature_rank_table(importances, feature_names):
    # average rank of each feature over the rounds (1 = most important)
    avg_rank = pd.DataFrame({
        f"{m}-{e}": pd.DataFrame(vectors, columns=feature_names).rank(axis=1, ascending=False).mean()
        for (m, e), vectors in importances.items()
    })
    avg_rank = avg_rank.sort_values(avg_rank.columns[0])
    save_csv(avg_rank, "average_feature_ranks.csv", decimals=1, index=True)
    print("\n=== TOP 6 FEATURES per explanation (average rank over rounds, lower = more important) ===")
    for column in avg_rank:
        print(column, "->", ", ".join(avg_rank[column].nsmallest(6).index))


def agreement_heatmap(importances, n_rounds):
    labels = [f"{m}-{e}" for m, e in EXPLANATIONS]
    M = np.array([[np.mean([spearman(importances[a][i], importances[b][i]) for i in range(n_rounds)])
                   for b in EXPLANATIONS] for a in EXPLANATIONS])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(M, vmin=-0.2, vmax=1, cmap="viridis")
    ax.set_xticks(range(4), labels, rotation=30)
    ax.set_yticks(range(4), labels)
    for i, j in itertools.product(range(4), range(4)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="white" if M[i, j] < 0.6 else "black")
    ax.set_title("Average Spearman agreement between explanations")
    fig.colorbar(image)
    fig.tight_layout()
    fig.savefig(config.result_path("agreement_heatmap.png"), dpi=200)


if __name__ == "__main__":
    setup("main_run.log")
    X, y = load_data()
    print(describe(X, y))

    importances, perf, feature_names, confusion = run_cv(X, y, config.N_REPEATS, seed=config.SEED)

    # don't change the order of these calls: top_k uses one random generator for the ties
    performance_table(perf)
    confusion_tables(confusion)
    agreement_table(importances, len(feature_names))
    feature_rank_table(importances, feature_names)
    agreement_heatmap(importances, len(perf))
    print(f"\nSaved results to {config.RESULTS_DIR}")
