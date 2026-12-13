
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

ROOT = "output/sensor_experiments/"

pred = pd.read_csv(ROOT + "random_forest_predictions.csv")

# 1. Actual vs predicted fault classes
print("=" * 65)
print("CONFUSION MATRIX")
print("=" * 65)

labels = list(range(22))

cm = confusion_matrix(
    pred["fault_id"],
    pred["predicted_fault_id"],
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{i}" for i in labels],
    columns=[f"Predicted_{i}" for i in labels]
)

print(cm_df.to_string())

# 2. Most frequent classification errors
errors = pred[pred["correct"] == False].copy()

print("\n" + "=" * 65)
print("MOST FREQUENT CLASSIFICATION ERRORS")
print("=" * 65)

error_pairs = (
    errors.groupby(["fault_id", "predicted_fault_id"])
    .size()
    .sort_values(ascending=False)
)

print(error_pairs.head(20).to_string())

# 3. Performance by normal/fault condition
print("\n" + "=" * 65)
print("PERFORMANCE BY CONDITION")
print("=" * 65)

print(
    pred.groupby("condition")["correct"]
    .agg(["count", "sum", "mean"])
    .to_string()
)

# 4. Save error analysis
cm_df.to_csv(ROOT + "random_forest_confusion_matrix_detailed.csv")
error_pairs.to_csv(ROOT + "random_forest_error_pairs.csv")

print("\nSaved confusion matrix and error analysis.")
