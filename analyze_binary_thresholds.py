
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/two_stage")

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = (train_df["fault_id"] != 0).astype(int)
y_test = (test_df["fault_id"] != 0).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

fault_probability = model.predict_proba(X_test)[:, 1]

thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]

results = []

print("\n" + "=" * 75)
print("BINARY CLASSIFICATION: THRESHOLD ANALYSIS")
print("=" * 75)

for threshold in thresholds:

    predictions = (
        fault_probability >= threshold
    ).astype(int)

    normal_recall = recall_score(
        y_test, predictions, pos_label=0
    )

    fault_recall = recall_score(
        y_test, predictions, pos_label=1
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "normal_recall": normal_recall,
        "fault_recall": fault_recall,
        "normal_precision": precision_score(
            y_test, predictions, pos_label=0,
            zero_division=0
        ),
        "fault_precision": precision_score(
            y_test, predictions, pos_label=1,
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_test, predictions, average="macro"
        )
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "binary_threshold_analysis.csv",
    index=False
)

# Probability distribution for actual normal/fault samples
probability_results = pd.DataFrame({
    "actual": y_test,
    "fault_probability": fault_probability,
    "scenario_id": test_df["scenario_id"].values
})

print("\n" + "=" * 75)
print("FAULT PROBABILITY DISTRIBUTION")
print("=" * 75)

print(
    probability_results.groupby("actual")[
        "fault_probability"
    ].describe().to_string()
)

probability_results.to_csv(
    OUTPUT_DIR / "binary_fault_probabilities.csv",
    index=False
)

print("\nResults saved successfully.")
