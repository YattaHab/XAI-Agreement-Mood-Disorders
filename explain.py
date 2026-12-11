import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

import config
from data import make_preprocessor

N_CLASSES = len(config.CLASSES)
CLASS_IDS = list(range(N_CLASSES))

MODELS = {
    "LR": LogisticRegression(**config.LR_PARAMS),
    "RF": RandomForestClassifier(**config.RF_PARAMS),
}

# "Perm" = permutation importance
EXPLANATIONS = [("LR", "SHAP"), ("RF", "SHAP"), ("LR", "Perm"), ("RF", "Perm")]


def make_cv(n_repeats, seed):
    return RepeatedStratifiedKFold(n_splits=config.N_FOLDS, n_repeats=n_repeats, random_state=seed)


def shap_values(model_name, model, X_train, X_test):
    if model_name == "LR":
        values = shap.LinearExplainer(model, X_train).shap_values(X_test)
    else:
        values = shap.TreeExplainer(model).shap_values(X_test)
    if isinstance(values, list):   # old shap versions return a list (one array per class)
        values = np.stack(values, axis=-1)
    return values


def permutation_importance_overall(model, X_test, y_test):
    result = permutation_importance(model, X_test, y_test, scoring="balanced_accuracy",
                                    n_repeats=config.PERMUTATION_REPEATS, random_state=config.SEED)
    return result.importances_mean


def permutation_importance_per_class(model, X_test, y_test):
    # same idea but the score is the one-vs-rest AUC of each class
    rng = np.random.RandomState(config.SEED)
    y_test = np.asarray(y_test)
    columns = X_test.columns

    def auc_per_class(X_values):
        proba = model.predict_proba(pd.DataFrame(X_values, columns=columns))
        return np.array([roc_auc_score((y_test == c).astype(int), proba[:, c]) for c in CLASS_IDS])

    X_values = X_test.values.astype(float)
    baseline = auc_per_class(X_values)
    drops = np.zeros((X_values.shape[1], N_CLASSES))
    for j in range(X_values.shape[1]):
        for _ in range(config.PERMUTATION_REPEATS):
            X_shuffled = X_values.copy()
            X_shuffled[:, j] = rng.permutation(X_shuffled[:, j])
            drops[j] += baseline - auc_per_class(X_shuffled)
    return drops / config.PERMUTATION_REPEATS


def run_cv(X, y, n_repeats, seed, per_class=False):
    importances = {key: [] for key in EXPLANATIONS}
    performance = []
    confusion = {m: np.zeros((N_CLASSES, N_CLASSES), int) for m in MODELS}
    feature_names = None

    for train_idx, test_idx in make_cv(n_repeats, seed).split(X, y):
        prep = make_preprocessor(X).fit(X.iloc[train_idx])   # fit on train only
        X_train, X_test = prep.transform(X.iloc[train_idx]), prep.transform(X.iloc[test_idx])
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        feature_names = list(X_train.columns)

        round_scores = {}
        for name, prototype in MODELS.items():
            model = clone(prototype).fit(X_train, y_train)
            pred, proba = model.predict(X_test), model.predict_proba(X_test)
            round_scores[f"{name}_acc"] = accuracy_score(y_test, pred)
            round_scores[f"{name}_balacc"] = balanced_accuracy_score(y_test, pred)
            round_scores[f"{name}_f1"] = f1_score(y_test, pred, average="macro")
            round_scores[f"{name}_auc"] = roc_auc_score(y_test, proba, multi_class="ovr", labels=CLASS_IDS)
            confusion[name] += confusion_matrix(y_test, pred, labels=CLASS_IDS)

            abs_shap = np.abs(shap_values(name, model, X_train, X_test))
            if per_class:
                importances[(name, "SHAP")].append(abs_shap.mean(axis=0))
                importances[(name, "Perm")].append(permutation_importance_per_class(model, X_test, y_test))
            else:
                importances[(name, "SHAP")].append(abs_shap.mean(axis=(0, 2)))
                importances[(name, "Perm")].append(permutation_importance_overall(model, X_test, y_test))
        performance.append(round_scores)

    return importances, pd.DataFrame(performance), feature_names, confusion
