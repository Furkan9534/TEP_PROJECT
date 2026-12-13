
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

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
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

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_train = train_df[train_df["fault_id"] == 0]
fault_train = train_df[train_df["fault_id"] == 21]

normal_test = test_df[test_df["fault_id"] == 0]
fault_test = test_df[test_df["fault_id"] == 21]

train_pair = pd.concat([normal_train, fault_train])
test_pair = pd.concat([normal_test, fault_test])

X_train = train_pair[FEATURES]
y_train = (train_pair["fault_id"] == 21).astype(int)

X_test = test_pair[FEATURES]
y_test = (test_pair["fault_id"] == 21).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("Training 42-feature model...")
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90
]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "normal_recall": tn / (tn + fp),
        "fault_recall": recall_score(y_test, predictions),
        "false_positive_rate": fp / (fp + tn),
        "f1": f1_score(y_test, predictions),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "auc": roc_auc_score(y_test, probabilities)
    })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv21_42_features_thresholds.csv",
    index=False
)

print("\nTHRESHOLD EVALUATION")
print("=" * 130)
print(result_df.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "idv21_42_features_thresholds.csv")
