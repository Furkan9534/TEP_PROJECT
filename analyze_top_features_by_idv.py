
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X50", "X18", "X19"]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = train_df[train_df["fault_id"] == 0]

results = []

for fault_id in sorted(train_df["fault_id"].unique()):
    if fault_id == 0:
        continue

    fault = train_df[train_df["fault_id"] == fault_id]

    for feature in FEATURES:
        normal_values = normal[feature]
        fault_values = fault[feature]

        normal_mean = normal_values.mean()
        fault_mean = fault_values.mean()

        pooled_std = np.sqrt(
            (normal_values.var() + fault_values.var()) / 2
        )

        effect = (
            (fault_mean - normal_mean) / pooled_std
            if pooled_std != 0 else np.nan
        )

        results.append({
            "fault_id": fault_id,
            "feature": feature,
            "normal_mean": normal_mean,
            "fault_mean": fault_mean,
            "normal_std": normal_values.std(),
            "fault_std": fault_values.std(),
            "standardized_difference": effect,
            "absolute_difference": abs(effect)
        })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "top_features_by_idv.csv",
    index=False
)

summary = (
    result_df.groupby("fault_id")["absolute_difference"]
    .mean()
    .sort_values()
)

print("\nIDV SIMILARITY TO NORMAL - TOP 6 FEATURES")
print("=" * 75)
print(summary.to_string())

print("\nFEATURE-LEVEL RESULTS")
print("=" * 75)
print(
    result_df.sort_values(
        ["fault_id", "absolute_difference"]
    ).to_string(index=False)
)

print("\nSaved: top_features_by_idv.csv")
