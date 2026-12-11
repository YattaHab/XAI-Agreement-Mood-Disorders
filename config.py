from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "Dataset-Mental-Disorders.csv"
RESULTS_DIR = PROJECT_DIR / "results"


def result_path(filename):
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR / filename


# dataset columns
TARGET_COLUMN = "Expert Diagnose"
ID_COLUMN = "Patient Number"
CLASSES = ["Normal", "Bipolar Type-1", "Bipolar Type-2", "Depression"]   # class 0, 1, 2, 3

FREQUENCY_SCALE = {"Seldom": 0, "Sometimes": 1, "Usually": 2, "Most-Often": 3}
FREQUENCY_COLUMNS = ["Sadness", "Euphoric", "Exhausted", "Sleep dissorder"]
SCORE_COLUMNS = ["Sexual Activity", "Concentration", "Optimisim"]   # "3 From 10" -> 3
# the other columns are YES/NO -> 1/0

# seeds
SEED = 0
NULL_LABEL_SEED_START = 100
STABILITY_PAIR_SEED = 1

# cross validation
N_FOLDS = 5
N_REPEATS = 10        # 5 folds x 10 repeats = 50 rounds
N_REPEATS_NULL = 2    # shuffled / noisy labels: 5 x 2 = 10 rounds

# models
LR_PARAMS = dict(class_weight="balanced", max_iter=5000)
RF_PARAMS = dict(n_estimators=200, class_weight="balanced", min_samples_leaf=2, random_state=SEED, n_jobs=-1)

# explanations and agreement
PERMUTATION_REPEATS = 5
TOP_K = [5, 10]
MAX_STABILITY_PAIRS = 400
N_CHANCE_SAMPLES = 3000

N_NULL_PERMUTATIONS = 20                       # scripts 02 and 04
LABEL_NOISE_LEVELS = [0.2, 0.4, 0.6, 0.8, 1.0]  # script 03
N_SHUFFLED_CONTROLS = 3                         # script 05
CLEAR_PREVALENCE_DIFFERENCE = 0.15              # script 05
