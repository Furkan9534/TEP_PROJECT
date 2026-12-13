
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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
THRESHOLD = 0.45

# Load data
df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0].reset_index(drop=True)
fault = df[df["fault_id"] == 21].reset_index(drop=True)

all_features = [f"X{i:02d}" for i in range(1, 53)]

# Previous exploratory 42-feature set
removed = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

previous_42 = [
    f for f in all_features if f not in removed
]

# Features selected using training data only
selected_file = (
    OUTPUT_DIR / "idv21_training_selected_42_features.csv"
)

selected_df = pd.read_csv(selected_file)
training_selected_42 = selected_df[
    "selected_feature"
].tolist()

feature_sets = {
    "all_52_features": all_features,
    "previous_42_features": previous_42,
    "training_selected_42": training_selected_42
}

# Training: first 300 samples per class
train = pd.concat([
    normal.iloc[:300],
    fault.iloc[:300]
], ignore_index=True)

X_train = train[all_features]
y_train = (train["fault_id"] == 21).astype(int)

# Final temporal evaluation window
validation = pd.concat([
    normal.iloc[440:480],
    fault.iloc[440:480]
], ignore_index=True)

X_validation = validation[all_features]
y_validation = (
    validation["fault_id"] == 21
).astype(int)

print("TRAINING: samples 0-299 per class")
print("GAP: samples 300-439")
print("EVALUATION: samples 440-479 per class")
print("Threshold:", THRESHOLD)

results = []

for set_name, features in feature_sets.items():

    print(f"\nMODEL: {set_name}")
    print("Feature count:", len(features))

    for random_state in RANDOM_STATES:

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(X_train[features], y_train)

        probabilities = model.predict_proba(
            X_validation[features]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        ba = balanced_accuracy_score(
            y_validation, predictions
        )

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        normal_recall = recall_score(
            y_validation,
            predictions,
            pos_label=0
        )

        fault_recall = recall_score(
            y_validation,
            predictions,
            pos_label=1
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        auc = roc_auc_score(
            y_validation,
            probabilities
        )

        results.append({
            "feature_set": set_name,
            "random_state": random_state,
            "balanced_accuracy": ba,
            "precision": precision,
            "normal_recall": normal_recall,
            "fault_recall": fault_recall,
            "f1": f1,
            "auc": auc
        })

        print(
            f"State {random_state}: "
            f"BA={ba:.4f}, "
            f"Fault Recall={fault_recall:.4f}, "
            f"AUC={auc:.4f}"
        )

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "final_idv21_temporal_comparison.csv",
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

print("\nFINAL AVERAGE RESULTS")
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

print("\nSAVED: final_idv21_temporal_comparison.csv")
