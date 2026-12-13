
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

train_fault = train_df[train_df["fault_id"] == 21]
test_fault = test_df[test_df["fault_id"] == 21].copy()

train_mean = train_fault[FEATURES].mean()
train_std = train_fault[FEATURES].std()

first_window = test_fault.iloc[:40]
last_window = test_fault.iloc[-40:]

results = []

for feature in FEATURES:

    mean = train_mean[feature]
    std = train_std[feature]

    if std == 0:
        continue

    first_mean = first_window[feature].mean()
    last_mean = last_window[feature].mean()

    results.append({
        "feature": feature,
        "train_mean": mean,
        "train_std": std,
        "first_test_mean": first_mean,
        "last_test_mean": last_mean,
        "first_z_difference": (first_mean - mean) / std,
        "last_z_difference": (last_mean - mean) / std,
        "absolute_drift_in_std": abs(
            (last_mean - first_mean) / std
        )
    })

result_df = pd.DataFrame(results)

result_df["absolute_final_z"] = (
    result_df["last_z_difference"].abs()
)

result_df = result_df.sort_values(
    "absolute_drift_in_std",
    ascending=False
)

result_df.to_csv(
    OUTPUT_DIR / "idv21_all52_drift.csv",
    index=False
)

print("\nTOP 20 SENSORS BY TEMPORAL DRIFT")
print("=" * 110)

print(
    result_df[
        [
            "feature",
            "first_z_difference",
            "last_z_difference",
            "absolute_drift_in_std"
        ]
    ].head(20).round(4).to_string(index=False)
)

print("\nTOP 20 SENSORS BY FINAL DISTRIBUTION DIFFERENCE")
print("=" * 110)

print(
    result_df.sort_values(
        "absolute_final_z",
        ascending=False
    )[
        [
            "feature",
            "first_z_difference",
            "last_z_difference",
            "absolute_final_z"
        ]
    ].head(20).round(4).to_string(index=False)
)

print("\nSaved:")
print(OUTPUT_DIR / "idv21_all52_drift.csv")
