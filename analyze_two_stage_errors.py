
import pandas as pd
from pathlib import Path
from sklearn.metrics import recall_score, precision_score

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/two_stage")

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

predictions = pd.read_csv(
    OUTPUT_DIR / "binary_fault_detection_predictions.csv"
)

# Add test metadata to predictions.
predictions["scenario_id"] = test_df["scenario_id"].values
predictions["condition"] = test_df["condition"].values

# --------------------------------------------------
# 1. TRAINING DATA DISTRIBUTION
# --------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING DATA DISTRIBUTION")
print("=" * 65)

print(
    train_df.groupby(["scenario_id", "condition"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

# --------------------------------------------------
# 2. TEST PERFORMANCE BY SCENARIO
# --------------------------------------------------

print("\n" + "=" * 65)
print("BINARY DETECTION PERFORMANCE BY SCENARIO")
print("=" * 65)

rows = []

for scenario, group in predictions.groupby("scenario_id"):
    actual = group["actual"]
    predicted = group["predicted"]

    normal_mask = actual == 0
    fault_mask = actual == 1

    normal_count = int(normal_mask.sum())
    fault_count = int(fault_mask.sum())

    normal_correct = int(
        ((actual == 0) & (predicted == 0)).sum()
    )

    normal_false_alarms = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    fault_correct = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    rows.append({
        "scenario_id": scenario,
        "normal_count": normal_count,
        "normal_correct": normal_correct,
        "normal_recall": (
            normal_correct / normal_count
            if normal_count else None
        ),
        "normal_false_alarms": normal_false_alarms,
        "fault_count": fault_count,
        "fault_correct": fault_correct,
        "fault_recall": (
            fault_correct / fault_count
            if fault_count else None
        )
    })

scenario_results = pd.DataFrame(rows).sort_values("scenario_id")

print(scenario_results.to_string(index=False))

scenario_results.to_csv(
    OUTPUT_DIR / "binary_detection_by_scenario.csv",
    index=False
)

# --------------------------------------------------
# 3. OVERALL NORMAL AND FAULT RECALL
# --------------------------------------------------

print("\n" + "=" * 65)
print("OVERALL CLASS RECALL")
print("=" * 65)

print(
    "Normal recall:",
    round(
        recall_score(
            predictions["actual"],
            predictions["predicted"],
            pos_label=0
        ),
        4
    )
)

print(
    "Fault recall:",
    round(
        recall_score(
            predictions["actual"],
            predictions["predicted"],
            pos_label=1
        ),
        4
    )
)

print("\nSaved: binary_detection_by_scenario.csv")
