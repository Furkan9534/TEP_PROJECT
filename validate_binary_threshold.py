
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    f1_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/two_stage")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "tep_train.csv")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

df["binary_target"] = (df["fault_id"] != 0).astype(int)

train_parts = []
validation_parts = []

# Preserve row order within each scenario.
for scenario_id, group in df.groupby("scenario_id", sort=True):

    split_index = int(len(group) * 0.80)

    train_parts.append(group.iloc[:split_index])
    validation_parts.append(group.iloc[split_index:])

train_df = pd.concat(train_parts)
validation_df = pd.concat(validation_parts)

X_train = train_df[FEATURES]
y_train = train_df["binary_target"]

X_val = validation_df[FEATURES]
y_val = validation_df["binary_target"]

print("Training samples:", len(train_df))
print("Validation samples:", len(validation_df))

print("\nValidation class distribution:")
print(y_val.value_counts().sort_index())

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

fault_probability = model.predict_proba(X_val)[:, 1]

thresholds = [
    0.50, 0.60, 0.70, 0.80,
    0.90, 0.95, 0.99
]

results = []

for threshold in thresholds:

    predictions = (
        fault_probability >= threshold
    ).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_val, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "normal_recall": recall_score(
            y_val, predictions, pos_label=0
        ),
        "fault_recall": recall_score(
            y_val, predictions, pos_label=1
        ),
        "macro_f1": f1_score(
            y_val, predictions, average="macro"
        )
    })

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("VALIDATION THRESHOLD RESULTS")
print("=" * 70)

print(results_df.to_string(index=False))

best_index = results_df["balanced_accuracy"].idxmax()
best_result = results_df.loc[best_index]

print("\nBest validation threshold:")
print(best_result.to_string())

results_df.to_csv(
    OUTPUT_DIR / "validation_threshold_results.csv",
    index=False
)

print("\nSaved validation_threshold_results.csv")
