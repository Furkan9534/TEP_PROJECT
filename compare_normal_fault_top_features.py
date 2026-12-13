
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X50", "X18", "X19"]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

# Use training data for the comparison.
# Training normal samples come from scenario 0.
normal = train_df[train_df["fault_id"] == 0]
fault = train_df[train_df["fault_id"] != 0]

results = []

for feature in FEATURES:
    normal_values = normal[feature]
    fault_values = fault[feature]

    normal_mean = normal_values.mean()
    fault_mean = fault_values.mean()

    pooled_std = np.sqrt(
        (normal_values.var() + fault_values.var()) / 2
    )

    standardized_difference = (
        (fault_mean - normal_mean) / pooled_std
        if pooled_std != 0 else np.nan
    )

    results.append({
        "feature": feature,
        "normal_mean": normal_mean,
        "fault_mean": fault_mean,
        "normal_std": normal_values.std(),
        "fault_std": fault_values.std(),
        "mean_difference": fault_mean - normal_mean,
        "standardized_difference": standardized_difference,
        "normal_min": normal_values.min(),
        "normal_max": normal_values.max(),
        "fault_min": fault_values.min(),
        "fault_max": fault_values.max()
    })

result_df = pd.DataFrame(results)

result_df["absolute_difference"] = (
    result_df["standardized_difference"].abs()
)

result_df = result_df.sort_values(
    "absolute_difference",
    ascending=False
)

result_df.to_csv(
    OUTPUT_DIR / "normal_fault_top_feature_comparison.csv",
    index=False
)

print("\nNORMAL VS FAULT FEATURE COMPARISON")
print("=" * 110)
print(result_df.to_string(index=False))

print("\nSaved:")
print("normal_fault_top_feature_comparison.csv")
