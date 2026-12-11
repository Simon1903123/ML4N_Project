"""
Shared data code of the project.

Everything that more than one section needs lives here, defined once: the paths of
the data files, the classes, the loading of the cleaned dataset, the fixed rules
decided in Section 1 (port -> IANA range, -1 -> indicator), the pre-processing
pipeline (one-hot, log1p + standard scaling) and the train/test splits.
Each notebook imports only what it uses, e.g.

    from src.preprocessing import CLEAN_CSV, LABELS, build_preprocessor

The figures are not here: they are in the `visualization` package.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, OneHotEncoder, StandardScaler

# -----------------------------------------------------------------------------
# Paths (independent of the folder the notebook is started from)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]      # the project/ folder
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "ddos_dataset.csv"                  # input of Section 1
CLEAN_CSV = DATA_DIR / "ddos_pulito.csv"                 # output of Section 1, input of every other section

# -----------------------------------------------------------------------------
# Constants shared by all sections
# -----------------------------------------------------------------------------
RANDOM_STATE = 42                                        # the same everywhere

# fixed order of the classes in tables and figures: benign first, then the attacks A-Z
LABELS = ["benign", "ddos_dns", "ddos_ldap", "ddos_mssql", "ddos_netbios", "ddos_ntp", "ddos_snmp",
          "ddos_ssdp", "ddos_syn", "ddos_tftp", "ddos_udp", "ddos_udp_lag"]

# identifiers kept in ddos_pulito.csv: never features
SERVICE_COLUMNS = ["Timestamp", "Source IP", "Destination IP"]

# columns where -1 is a legitimate value ("TCP window not available", Section 1 §6.6)
MINUS_ONE_ALLOWED = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]
COLONNE_CON_MENO_UNO_VALIDO = MINUS_ONE_ALLOWED          # name used in Section 3

# column groups of the pre-processing (Section 1 §11), after prepare_features()
CATEGORICAL_COLS = ["Protocol", "Destination Port"]                          # -> one-hot
BINARY_COLS = [                                                              # -> unchanged
    "Fwd PSH Flags", "ACK Flag Count", "URG Flag Count", "CWE Flag Count",
    "SimillarHTTP", "Inbound",
    "Init_Win_bytes_forward_missing", "Init_Win_bytes_backward_missing",
]
# every other feature is continuous -> log1p + standard scaling


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def load_clean(path=CLEAN_CSV):
    """ddos_pulito.csv split into features (X), target (y) and service columns."""
    df = pd.read_csv(path)
    service = df[SERVICE_COLUMNS].copy()
    y = df["label"].copy()
    X = df.drop(columns=SERVICE_COLUMNS + ["label"])
    return X, y, service


# -----------------------------------------------------------------------------
# Fixed rules of Section 1 (§10.2-§10.3): they learn nothing from the data
# -----------------------------------------------------------------------------
def port_range(port):
    """IANA range of a port number (array): well_known (< 1,024), registered (< 49,152) or dynamic."""
    return np.select([port < 1024, port < 49152], ["well_known", "registered"], "dynamic")


def prepare_features(X):
    """Stateless preparation: Destination Port -> IANA range; Init_Win_bytes_* -1 -> 0 plus a 0/1 indicator column.
    It can be applied before or after any split."""
    X = X.copy()
    if "Destination Port" in X.columns:
        X["Destination Port"] = port_range(X["Destination Port"].to_numpy())
    for col in MINUS_ONE_ALLOWED:
        if col in X.columns:
            X[f"{col}_missing"] = (X[col] == -1).astype(int)
            X[col] = X[col].clip(lower=0)
    return X


# -----------------------------------------------------------------------------
# Pre-processing pipeline (Section 1 §12)
# -----------------------------------------------------------------------------
def column_groups(columns):
    """Categorical, binary and continuous columns produced by prepare_features() from the given input columns."""
    prepared = list(columns) + [f"{c}_missing" for c in MINUS_ONE_ALLOWED if c in columns]
    categorical = [c for c in CATEGORICAL_COLS if c in prepared]
    binary = [c for c in BINARY_COLS if c in prepared]
    continuous = [c for c in prepared if c not in categorical + binary]
    return categorical, binary, continuous


def build_preprocessor(columns):
    """Pipeline, not fitted yet: prepare_features(), then log1p + StandardScaler on the continuous columns,
    one-hot on the categorical ones, binary ones unchanged. Input columns not in `columns` (e.g. Inbound,
    if left out) are dropped. Fit it on the training flows only."""
    categorical, binary, continuous = column_groups(columns)
    columns_step = ColumnTransformer([
        ("continuous", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                 ("scale", StandardScaler())]), continuous),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("binary", "passthrough", binary),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("prepare", FunctionTransformer(prepare_features)), ("columns", columns_step)])


def prepare_clustering_matrices(X, n_components=11, random_state=RANDOM_STATE):
    """Section 3: X_scaled (pre-processed, 45 columns), X_pca (first n_components, for the Euclidean distance),
    X_pca_cos (X_pca normalised to length 1, for the cosine distance), the fitted PCA and the column names."""
    preprocessor = build_preprocessor(X.columns)
    X_scaled = preprocessor.fit_transform(X)
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    X_pca_cos = Normalizer(norm="l2").fit_transform(X_pca)
    feature_names = list(preprocessor.named_steps["columns"].get_feature_names_out())
    return X_scaled, X_pca, X_pca_cos, pca, feature_names


# -----------------------------------------------------------------------------
# Splits (deterministic: they are recomputed, never saved to file)
# -----------------------------------------------------------------------------
def temporal_stratified_split(X, y, timestamps, test_size=0.2):
    """Section 2.1b. For each class: flows sorted by time, the first (1 - test_size) to train, the last
    test_size (rounded up) to test. Returns X_train, X_test, y_train, y_test in the order of the file."""
    train_idx, test_idx = [], []
    for label in LABELS:
        rows = timestamps[y == label].sort_values(kind="stable").index   # flows of the class, oldest first
        n_test = int(np.ceil(len(rows) * test_size))
        train_idx.extend(rows[:len(rows) - n_test])                        # the earlier flows
        test_idx.extend(rows[len(rows) - n_test:])                         # the later flows
    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)           # back to the order of the file
    return X.loc[train_idx], X.loc[test_idx], y.loc[train_idx], y.loc[test_idx]


def anomaly_split(labels, timestamps, val_size=0.2, test_size=0.2):
    """Section 4.2. Benign flows sorted by time: the oldest to train, the next ones to validation, the latest
    to test (sizes rounded up). Every attack goes to test. Returns the part (train/val/test) of each flow."""
    benign = timestamps[labels == "benign"].sort_values(kind="stable").index     # oldest first
    n_test = int(np.ceil(len(benign) * test_size))
    n_val = int(np.ceil(len(benign) * val_size))
    n_train = len(benign) - n_val - n_test
    part = pd.Series("test", index=labels.index, name="part")                    # attacks: test only
    part.loc[benign[:n_train]] = "train"
    part.loc[benign[n_train:n_train + n_val]] = "val"
    return part
