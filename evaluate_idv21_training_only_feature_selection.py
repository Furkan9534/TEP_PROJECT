
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path(
    "output/sensor_experiments/weak_idv_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATES = [21, 42, 100, 123, 2026]

TRAIN_END = 300
VALIDATION_START = 340
VALIDATION_SIZE = 100
THRESHOLD = 0.45
TOP_K = 42

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0].reset_index(drop=True)
fault = df[df["fault_id"] == 21].reset_index(drop=True)

features = [f"X{i:02d}" for i in range(1, 53)]

# Training: first 300 samples per class
train = pd.concat([
    normal.iloc[:TRAIN_END],
    fault.iloc[:TRAIN_END]
], ignore_index=True)

y_train = (train["fault_id"] == 21).astype(int)

# Validation: fixed temporal interval
validation_end = VALIDATION_START + VALIDATION_SIZE

validation = pd.concat([
    normal.iloc[VALIDATION_START:validation_end],
    fault.iloc[VALIDATION_START:validation_end]
], ignore_index=True)

y_val = (validation["fault_id"] == 21).astype(int)

# Feature selection uses training data only.
selector = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

selector.fit(train[features], y_train)

importance = permutation_importance(
    selector,
    train[features],
    y_train,
    n_repeats=5,
    random_state=42,
    scoring="balanced_accuracy",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": features,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
}).sort_values(
    "importance_mean",
    ascending=False
)

selected_features = importance_df.head(TOP_K)["feature"].tolist()

# Previous exploratory feature set for comparison
previous_removed = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

previous_features = [
    f for f in features if f not in previous_removed
]

feature_sets = {
    "all_52_features": features,
    "previous_42_features": previous_features,
    "training_selected_42_features": selected_features
}

results = []

for set_name, selected in feature_sets.items():

    print(f"\nEvaluating: {set_name}")
    print("Number of features:", len(selected))

    for random_state in RANDOM_STATES:

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(train[selected], y_train)

        probabilities = model.predict_proba(
            validation[selected]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        results.append({
            "feature_set": set_name,
            "random_state": random_state,
            "feature_count": len(selected),
            "balanced_accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "normal_recall": recall_score(
                y_val, predictions, pos_label=0
            ),
            "fault_recall": recall_score(
                y_val, predictions, pos_label=1
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "auc": roc_auc_score(
                y_val, probabilities
            )
        })

        print(
            f"Random state {random_state}: "
            f"BA={balanced_accuracy_score(y_val, predictions):.4f}"
        )

importance_df.to_csv(
    OUTPUT_DIR / "idv21_training_feature_importance.csv",
    index=False
)

pd.DataFrame({
    "selected_feature": selected_features
}).to_csv(
    OUTPUT_DIR / "idv21_training_selected_42_features.csv",
    index=False
)

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv21_training_only_feature_selection.csv",
    index=False
)

metrics = [
    "balanced_accuracy",
    "precision",
    "normal_recall",
    "fault_recall",
    "f1",
    "auc"
]

print("\nAVERAGE RESULTS")
print(
    result_df.groupby("feature_set")[metrics]
    .mean()
    .round(4)
)

print("\nSTANDARD DEVIATION")
print(
    result_df.groupby("feature_set")[metrics]
    .std()
    .round(4)
)

print("\nTRAINING-SELECTED FEATURES")
print(selected_features)

print("\nSAVED RESULTS:", OUTPUT_DIR)
