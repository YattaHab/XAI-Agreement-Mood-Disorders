import itertools

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import config
from explain import EXPLANATIONS

COMPARISONS = {
    "Models differ, same method: SHAP  LR vs RF": (("LR", "SHAP"), ("RF", "SHAP")),
    "Models differ, same method: Perm  LR vs RF": (("LR", "Perm"), ("RF", "Perm")),
    "Methods differ, same model: LR  SHAP vs Perm": (("LR", "SHAP"), ("LR", "Perm")),
    "Methods differ, same model: RF  SHAP vs Perm": (("RF", "SHAP"), ("RF", "Perm")),
}

tie_rng = np.random.RandomState(config.SEED)


def spearman(a, b):
    return spearmanr(a, b)[0]


def top_k(values, k):
    # ties are broken randomly, so many zeros do not give fake agreement
    random_tiebreak = tie_rng.rand(len(values))
    order = np.lexsort((random_tiebreak, -values))
    return set(order[:k])


def similarity(a, b):
    result = {"spearman": spearman(a, b)}
    for k in config.TOP_K:
        A, B = top_k(a, k), top_k(b, k)
        result[f"jaccard_top{k}"] = len(A & B) / len(A | B)
    return result


def summary_row(label, comparison, sims):
    # mean and 2.5 / 97.5 percentiles over the CV rounds
    row = {"data": label, "comparison": comparison}
    for metric in sims.columns:
        row[metric] = sims[metric].mean()
        row[f"{metric}_lo"] = sims[metric].quantile(0.025)
        row[f"{metric}_hi"] = sims[metric].quantile(0.975)
    return row


def stability_pairs(n_rounds):
    # random sample of 400 pairs of rounds for the stability
    pairs = list(itertools.combinations(range(n_rounds), 2))
    n_pairs = min(config.MAX_STABILITY_PAIRS, len(pairs))
    chosen = np.random.RandomState(config.STABILITY_PAIR_SEED).choice(len(pairs), n_pairs, replace=False)
    return [pairs[i] for i in chosen]


def summarize(importances, label):
    n_rounds = len(importances[EXPLANATIONS[0]])
    rows = []
    for comparison, (a, b) in COMPARISONS.items():
        sims = pd.DataFrame([similarity(importances[a][i], importances[b][i]) for i in range(n_rounds)])
        rows.append(summary_row(label, comparison, sims))
    for key in EXPLANATIONS:
        sims = pd.DataFrame([similarity(importances[key][i], importances[key][j]) for i, j in stability_pairs(n_rounds)])
        rows.append(summary_row(label, f"Stability across rounds: {key[0]} {key[1]}", sims))
    return pd.DataFrame(rows)


def chance_level(n_features):
    # agreement of two random rankings
    result = {"spearman": 0.0}
    for k in config.TOP_K:
        overlaps = []
        for _ in range(config.N_CHANCE_SAMPLES):
            A = set(tie_rng.choice(n_features, k, replace=False))
            B = set(tie_rng.choice(n_features, k, replace=False))
            overlaps.append(len(A & B) / len(A | B))
        result[f"jaccard_top{k}"] = np.mean(overlaps)
    return result


def mean_pairwise_spearman(vectors):
    # mean spearman over all pairs of rows
    ranks = np.apply_along_axis(rankdata, 1, vectors)   # spearman = pearson on the ranks
    corr = np.corrcoef(ranks)
    return np.nanmean(corr[np.triu_indices(len(vectors), 1)])
