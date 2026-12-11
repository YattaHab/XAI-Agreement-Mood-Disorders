import time

import pandas as pd

import config
from agreement import summarize
from data import load_data, shuffled_labels
from explain import run_cv
from utils import save_csv, setup

METRICS = ["spearman", "jaccard_top5"]


def run_null(X, y, n_permutations):
    rows, start = [], time.time()
    for s in range(n_permutations):
        y_null = shuffled_labels(y, config.NULL_LABEL_SEED_START + s)
        importances = run_cv(X, y_null, config.N_REPEATS_NULL, seed=s)[0]
        rows.append(summarize(importances, f"perm {s}").assign(perm=s))
        print(f"permutation {s + 1}/{n_permutations} done ({time.time() - start:.0f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)


def excess_table(per_perm, real):
    table = []
    for comparison, null in per_perm.groupby("comparison", sort=False):
        row = {"comparison": comparison}
        for m in METRICS:
            r, v = real.loc[comparison, m], null[m]
            row.update({
                f"{m}_real": r,
                f"{m}_null_mean": v.mean(),
                f"{m}_null_min": v.min(),
                f"{m}_null_max": v.max(),
                f"{m}_excess": r - v.mean(),
                f"{m}_excess_vs_worst": r - v.max(),
                f"{m}_real_above_all_nulls": bool(r > v.max()),
            })
        for m in METRICS:
            # permutation p-value = (1 + nulls >= real) / (N + 1)
            row[f"{m}_p_perm"] = (1 + (null[m] >= real.loc[comparison, m]).sum()) / (len(null) + 1)
        table.append(row)
    return pd.DataFrame(table)


if __name__ == "__main__":
    setup("null_run.log")
    n_permutations = config.N_NULL_PERMUTATIONS
    X, y = load_data()

    per_perm = run_null(X, y, n_permutations)
    save_csv(per_perm, "null_per_permutation.csv", decimals=3)

    real = pd.read_csv(config.result_path("harvard_agreement_results_full.csv"))
    real = real[real["data"] == "REAL labels"].set_index("comparison")
    table = excess_table(per_perm, real)
    save_csv(table, "excess_with_range.csv", decimals=2)
    save_csv(table, "excess_with_range_full.csv")

    print(f"\n=== EXCESS AGREEMENT over {n_permutations} shuffled-label permutations (Spearman) ===")
    print(table[["comparison", "spearman_real", "spearman_null_mean", "spearman_null_min", "spearman_null_max",
                 "spearman_excess", "spearman_real_above_all_nulls", "spearman_p_perm"]].round(3).to_string(index=False))
