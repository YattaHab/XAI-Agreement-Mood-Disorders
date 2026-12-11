import sys
import warnings

import pandas as pd

import config


class Logger:
    # prints to the screen and also saves the output in a log file
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def setup(log_name):
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    # spearman gives nan (with a warning) when all importances are equal, e.g. all zeros with shuffled labels
    warnings.filterwarnings("ignore", message=".*constant.*")
    warnings.filterwarnings("ignore", message="invalid value encountered in divide")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    sys.stdout = Logger(config.result_path(log_name))


def save_csv(table, filename, decimals=None, index=False):
    if decimals is not None:
        table = table.round(decimals)
    table.to_csv(config.result_path(filename), index=index)
