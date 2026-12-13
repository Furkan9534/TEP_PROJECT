
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = Path(__file__).resolve().parent

TRAIN_FILE = ROOT / "data" / "processed" / "tep_train.csv"
TEST_FILE = ROOT / "data" / "processed" / "tep_test.csv"

OUTPUT_DIR = ROOT / "output" / "sensor_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

features = [f"X{i:02d}" for i in range(1, 53)]

X_train = train[features]
y_train = train["fault_id"]

X_test = test[features]
y_test = test["fault_id"]

print("=" * 65)
print("TENNESSEE EASTMAN PROCESS - RANDOM FOREST")
print("=" * 65)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("Number of features:", len(features))
print("Number of classes:", y_train.nunique())

# --------------------------------------------------
# 2. TRAIN MODEL
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# --------------------------------------------------
# 3. PREDICTION
# --------------------------------------------------

print("Predicting test data...")
predictions = model.predict(X_test)

# --------------------------------------------------
# 4. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 65)
print("OVERALL RESULTS")
print("=" * 65)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1:          {macro_f1:.4f}")
print(f"Weighted F1:       {weighted_f1:.4f}")

# --------------------------------------------------
# 5. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_test,
    predictions,
    labels=list(range(22)),
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_path = OUTPUT_DIR / "random_forest_classification_report.csv"
report_df.to_csv(report_path)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(22)),
        zero_division=0
    )
)

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=list(range(22))
)

matrix_df = pd.DataFrame(
    matrix,
    index=[f"Actual_{i}" for i in range(22)],
    columns=[f"Predicted_{i}" for i in range(22)]
)

matrix_path = OUTPUT_DIR / "random_forest_confusion_matrix.csv"
matrix_df.to_csv(matrix_path)

# --------------------------------------------------
# 7. SAVE PREDICTIONS
# --------------------------------------------------

results = test[["fault_id", "scenario_id", "condition"]].copy()
results["predicted_fault_id"] = predictions
results["correct"] = (
    results["fault_id"] == results["predicted_fault_id"]
)

results_path = OUTPUT_DIR / "random_forest_predictions.csv"
results.to_csv(results_path, index=False)

# --------------------------------------------------
# 8. SAVE SUMMARY
# --------------------------------------------------

summary = pd.DataFrame([{
    "model": "RandomForest",
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "features": len(features),
    "classes": y_train.nunique(),
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1
}])

summary_path = OUTPUT_DIR / "random_forest_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nSaved experiment results to:")
print(OUTPUT_DIR)
print("\nExperiment completed successfully.")
