
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/two_stage")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df["fault_id"]
y_test = test_df["fault_id"]


# --------------------------------------------------
# EXPERIMENT 1: BINARY FAULT DETECTION
# --------------------------------------------------

print("\n" + "=" * 65)
print("EXPERIMENT 1: NORMAL VS FAULT DETECTION")
print("=" * 65)

y_train_binary = (y_train != 0).astype(int)
y_test_binary = (y_test != 0).astype(int)

binary_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

binary_model.fit(X_train, y_train_binary)

binary_predictions = binary_model.predict(X_test)

binary_accuracy = accuracy_score(
    y_test_binary, binary_predictions
)

binary_balanced_accuracy = balanced_accuracy_score(
    y_test_binary, binary_predictions
)

binary_macro_f1 = f1_score(
    y_test_binary,
    binary_predictions,
    average="macro"
)

print(f"Accuracy:          {binary_accuracy:.4f}")
print(f"Balanced Accuracy: {binary_balanced_accuracy:.4f}")
print(f"Macro F1:          {binary_macro_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test_binary,
        binary_predictions,
        labels=[0, 1],
        target_names=["Normal", "Fault"],
        zero_division=0
    )
)

binary_cm = confusion_matrix(
    y_test_binary,
    binary_predictions,
    labels=[0, 1]
)

print("Confusion Matrix:")
print(binary_cm)

binary_results = pd.DataFrame({
    "actual": y_test_binary,
    "predicted": binary_predictions
})

binary_results.to_csv(
    OUTPUT_DIR / "binary_fault_detection_predictions.csv",
    index=False
)

pd.DataFrame(
    binary_cm,
    index=["Actual_Normal", "Actual_Fault"],
    columns=["Predicted_Normal", "Predicted_Fault"]
).to_csv(OUTPUT_DIR / "binary_confusion_matrix.csv")


# --------------------------------------------------
# EXPERIMENT 2: FAULT IDENTIFICATION
# Fault samples only; normal class excluded.
# --------------------------------------------------

print("\n" + "=" * 65)
print("EXPERIMENT 2: FAULT IDENTIFICATION (IDV1-IDV21)")
print("=" * 65)

train_fault_mask = y_train != 0
test_fault_mask = y_test != 0

X_train_fault = X_train.loc[train_fault_mask]
y_train_fault = y_train.loc[train_fault_mask]

X_test_fault = X_test.loc[test_fault_mask]
y_test_fault = y_test.loc[test_fault_mask]

fault_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

fault_model.fit(X_train_fault, y_train_fault)

fault_predictions = fault_model.predict(X_test_fault)

fault_accuracy = accuracy_score(
    y_test_fault, fault_predictions
)

fault_balanced_accuracy = balanced_accuracy_score(
    y_test_fault, fault_predictions
)

fault_macro_f1 = f1_score(
    y_test_fault,
    fault_predictions,
    average="macro"
)

print(f"Accuracy:          {fault_accuracy:.4f}")
print(f"Balanced Accuracy: {fault_balanced_accuracy:.4f}")
print(f"Macro F1:          {fault_macro_f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test_fault,
        fault_predictions,
        labels=list(range(1, 22)),
        zero_division=0
    )
)

fault_cm = confusion_matrix(
    y_test_fault,
    fault_predictions,
    labels=list(range(1, 22))
)

print("Confusion Matrix:")
print(fault_cm)

fault_results = pd.DataFrame({
    "actual_fault_id": y_test_fault.values,
    "predicted_fault_id": fault_predictions
})

fault_results["correct"] = (
    fault_results["actual_fault_id"]
    == fault_results["predicted_fault_id"]
)

fault_results.to_csv(
    OUTPUT_DIR / "fault_identification_predictions.csv",
    index=False
)

pd.DataFrame(
    fault_cm,
    index=[f"Actual_{i}" for i in range(1, 22)],
    columns=[f"Predicted_{i}" for i in range(1, 22)]
).to_csv(OUTPUT_DIR / "fault_identification_confusion_matrix.csv")


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "experiment": "binary_fault_detection",
        "accuracy": binary_accuracy,
        "balanced_accuracy": binary_balanced_accuracy,
        "macro_f1": binary_macro_f1
    },
    {
        "experiment": "fault_identification",
        "accuracy": fault_accuracy,
        "balanced_accuracy": fault_balanced_accuracy,
        "macro_f1": fault_macro_f1
    }
])

summary.to_csv(
    OUTPUT_DIR / "two_stage_experiment_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("EXPERIMENT SUMMARY")
print("=" * 65)
print(summary.to_string(index=False))

print("\nAll results saved to:", OUTPUT_DIR)
