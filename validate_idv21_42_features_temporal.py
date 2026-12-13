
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
    feature for feature in ALL_FEATURES
    if feature not in REMOVED_FEATURES
]

TRAIN_RATIO = 0.60
GAP_SIZE = 40

THRESHOLDS = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65,
    0.70
]

# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(
    DATA_DIR / "tep_train.csv"
)

normal_df = train_df[
    train_df["fault_id"] == 0
].copy()

fault_df = train_df[
    train_df["fault_id"] == 21
].copy()

# Preserve original temporal order.
normal_df = normal_df.reset_index(drop=True)
fault_df = fault_df.reset_index(drop=True)

print("NORMAL samples:", len(normal_df))
print("IDV21 fault samples:", len(fault_df))

# ============================================================
# TEMPORAL SPLIT
# First 60% -> training
# Next 40 samples -> gap
# Remaining samples -> validation
# ============================================================

def temporal_split(df, name):

    train_end = int(len(df) * TRAIN_RATIO)
    validation_start = train_end + GAP_SIZE

    training = df.iloc[:train_end].copy()
    validation = df.iloc[validation_start:].copy()

    print(f"\n{name}")
    print("Training samples:", len(training))
    print("Gap samples:", validation_start - train_end)
    print("Validation samples:", len(validation))

    return training, validation


normal_train, normal_val = temporal_split(
    normal_df, "NORMAL"
)

fault_train, fault_val = temporal_split(
    fault_df, "IDV21"
)

# ============================================================
# BUILD TRAINING AND VALIDATION SETS
# ============================================================

train_pair = pd.concat(
    [normal_train, fault_train],
    ignore_index=True
)

validation_pair = pd.concat(
    [normal_val, fault_val],
    ignore_index=True
)

X_train = train_pair[FEATURES]

y_train = (
    train_pair["fault_id"] == 21
).astype(int)

X_val = validation_pair[FEATURES]

y_val = (
    validation_pair["fault_id"] == 21
).astype(int)

print("\nDATASET SUMMARY")
print("=" * 60)
print("Training normal:", (y_train == 0).sum())
print("Training fault:", (y_train == 1).sum())
print("Validation normal:", (y_val == 0).sum())
print("Validation fault:", (y_val == 1).sum())
print("Remaining features:", len(FEATURES))

# ============================================================
# TRAIN MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining temporal validation model...")

model.fit(X_train, y_train)

# ============================================================
# PREDICT PROBABILITIES
# ============================================================

probabilities = model.predict_proba(X_val)[:, 1]

auc = roc_auc_score(
    y_val,
    probabilities
)

# ============================================================
# EVALUATE THRESHOLDS
# ============================================================

results = []

for threshold in THRESHOLDS:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    normal_recall = tn / (tn + fp)

    fault_recall = tp / (tp + fn)

    results.append({
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "normal_recall": normal_recall,
        "fault_recall": fault_recall,
        "false_positive_rate": fp / (fp + tn),
        "f1": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "auc": auc
    })

result_df = pd.DataFrame(results)

# Sort by balanced accuracy for inspection.
result_df = result_df.sort_values(
    "balanced_accuracy",
    ascending=False
)

# ============================================================
# SAVE RESULTS
# ============================================================

output_file = (
    OUTPUT_DIR /
    "idv21_42_features_temporal_validation.csv"
)

result_df.to_csv(
    output_file,
    index=False
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\nTEMPORAL VALIDATION RESULTS")
print("=" * 130)

print(
    result_df.round(4).to_string(index=False)
)

print("\nBest validation threshold:")
print(
    result_df.iloc[0][
        ["threshold", "balanced_accuracy",
         "precision", "normal_recall",
         "fault_recall", "f1", "auc"]
    ]
)

print("\nSaved:")
print(output_file)
