
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")

OUTPUT_DIR = Path(
    "output/sensor_experiments/weak_idv_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

REMOVED_FEATURES = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES = [
    f for f in ALL_FEATURES
    if f not in REMOVED_FEATURES
]

THRESHOLD = 0.45
GAP_SIZE = 40

# Training end positions for three expanding windows.
NORMAL_TRAIN_ENDS = [250, 300, 350]
FAULT_TRAIN_ENDS = [240, 288, 336]

# Each validation window contains approximately 20% of its class.
NORMAL_VAL_SIZE = 100
FAULT_VAL_SIZE = 96

# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(
    DATA_DIR / "tep_train.csv"
)

normal_df = train_df[
    train_df["fault_id"] == 0
].reset_index(drop=True)

fault_df = train_df[
    train_df["fault_id"] == 21
].reset_index(drop=True)

print("Normal samples:", len(normal_df))
print("IDV21 fault samples:", len(fault_df))
print("Features:", len(FEATURES))
print("Threshold:", THRESHOLD)

# ============================================================
# ROLLING-ORIGIN VALIDATION
# ============================================================

results = []

for fold_index in range(3):

    fold_name = f"fold_{fold_index + 1}"

    normal_train_end = NORMAL_TRAIN_ENDS[fold_index]
    fault_train_end = FAULT_TRAIN_ENDS[fold_index]

    normal_val_start = normal_train_end + GAP_SIZE
    fault_val_start = fault_train_end + GAP_SIZE

    normal_val_end = min(
        normal_val_start + NORMAL_VAL_SIZE,
        len(normal_df)
    )

    fault_val_end = min(
        fault_val_start + FAULT_VAL_SIZE,
        len(fault_df)
    )

    # --------------------------------------------------------
    # TRAINING DATA: ONLY PAST SAMPLES
    # --------------------------------------------------------

    normal_train = normal_df.iloc[:normal_train_end]
    fault_train = fault_df.iloc[:fault_train_end]

    # --------------------------------------------------------
    # VALIDATION DATA: FUTURE SAMPLES
    # --------------------------------------------------------

    normal_val = normal_df.iloc[
        normal_val_start:normal_val_end
    ]

    fault_val = fault_df.iloc[
        fault_val_start:fault_val_end
    ]

    train_pair = pd.concat(
        [normal_train, fault_train],
        ignore_index=True
    )

    val_pair = pd.concat(
        [normal_val, fault_val],
        ignore_index=True
    )

    X_train = train_pair[FEATURES]

    y_train = (
        train_pair["fault_id"] == 21
    ).astype(int)

    X_val = val_pair[FEATURES]

    y_val = (
        val_pair["fault_id"] == 21
    ).astype(int)

    print("\n" + "=" * 70)
    print(f"RUNNING {fold_name.upper()}")
    print("=" * 70)

    print("Training normal:", len(normal_train))
    print("Training fault:", len(fault_train))
    print("Validation normal:", len(normal_val))
    print("Validation fault:", len(fault_val))

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    normal_recall = tn / (tn + fp)
    fault_recall = tp / (tp + fn)

    auc = roc_auc_score(
        y_val,
        probabilities
    )

    metrics = {
        "fold": fold_name,
        "normal_train": len(normal_train),
        "fault_train": len(fault_train),
        "normal_validation": len(normal_val),
        "fault_validation": len(fault_val),
        "threshold": THRESHOLD,
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "normal_recall": normal_recall,
        "fault_recall": fault_recall,
        "false_positive_rate": fp / (fp + tn),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "auc": auc,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }

    results.append(metrics)

    print("\nFOLD METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

# ============================================================
# RESULTS
# ============================================================

result_df = pd.DataFrame(results)

numeric_columns = [
    "balanced_accuracy",
    "precision",
    "normal_recall",
    "fault_recall",
    "false_positive_rate",
    "f1",
    "auc"
]

summary = result_df[numeric_columns].agg(
    ["mean", "std", "min", "max"]
)

# ============================================================
# SAVE RESULTS
# ============================================================

result_file = (
    OUTPUT_DIR /
    "idv21_rolling_origin_results.csv"
)

summary_file = (
    OUTPUT_DIR /
    "idv21_rolling_origin_summary.csv"
)

result_df.to_csv(result_file, index=False)
summary.to_csv(summary_file)

# ============================================================
# PRINT
# ============================================================

print("\n\nROLLING-ORIGIN RESULTS")
print("=" * 120)

print(
    result_df.round(4).to_string(index=False)
)

print("\nROLLING-ORIGIN SUMMARY")
print("=" * 120)

print(summary.round(4).to_string())

print("\nSaved:")
print(result_file)
print(summary_file)
