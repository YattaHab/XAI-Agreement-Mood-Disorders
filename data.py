import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

import config


def load_data(path=config.DATA_FILE):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()   # some column names have extra spaces

    class_number = {name: i for i, name in enumerate(config.CLASSES)}
    y = df.pop(config.TARGET_COLUMN).str.strip().map(class_number).astype(int)

    X = df.drop(columns=[config.ID_COLUMN])

    for col in config.FREQUENCY_COLUMNS:
        X[col] = X[col].str.strip().map(config.FREQUENCY_SCALE)

    for col in config.SCORE_COLUMNS:
        X[col] = X[col].str.extract(r"(\d+)")[0].astype(float)

    yes_no_columns = [c for c in X.columns if c not in config.FREQUENCY_COLUMNS + config.SCORE_COLUMNS]
    for col in yes_no_columns:
        X[col] = X[col].str.strip().str.upper().map({"YES": 1, "NO": 0})

    return X, y


def make_preprocessor(X):
    # scale the numeric columns, keep YES/NO as 0/1
    # (it is fitted on the training part of each fold only, in explain.py)
    numeric = config.FREQUENCY_COLUMNS + config.SCORE_COLUMNS
    binary = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [("num", StandardScaler(), numeric),
         ("bin", "passthrough", binary)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def shuffled_labels(y, seed):
    return pd.Series(np.random.RandomState(seed).permutation(y.values), index=y.index)


def describe(X, y):
    counts = ", ".join(f"{name}: {(y == i).sum()}" for i, name in enumerate(config.CLASSES))
    return f"{X.shape[0]} patients, {X.shape[1]} features | {counts}"
