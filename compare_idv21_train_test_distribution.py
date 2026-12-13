
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X18", "X19", "X50"]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

train_fault = train_df[
    train_df["fault_id"] == 21
]

test_fault = test_df[
    test_df["fault_id"] == 21
].copy()

# Training fault statistics
train_stats = train_fault[FEATURES].agg(["mean", "std"]).T
train_stats.columns = ["train_mean", "train_std"]

results = []

# Test fault windows: 40 samples each
for window_id, start in enumerate(range(0, len(test_fault), 40)):

    group = test_fault.iloc[start:start + 40]

    for feature in FEATURES:

        values = group[feature]

        train_mean = train_stats.loc[feature, "train_mean"]
        train_std = train_stats.loc[feature, "train_std"]

        results.append({
            "window_id": window_id,
            "start_sample": start + 160,
            "end_sample": start + 159 + len(group),
            "feature": feature,
            "test_mean": values.mean(),
            "test_std": values.std(),
            "train_mean": train_mean,
            "train_std": train_std,
            "standardized_mean_difference": (
                (values.mean() - train_mean) / train_std
                if train_std > 0 else np.nan
            )
        })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv21_train_test_distribution.csv",
    index=False
)

print("\nIDV21 TRAINING DISTRIBUTION")
print("=" * 90)
print(train_stats.round(4).to_string())

print("\nIDV21 TEST VS TRAINING")
print("=" * 110)

for feature in FEATURES:

    subset = result_df[result_df["feature"] == feature]

    print(f"\n{feature}")
    print(
        subset[
            [
                "start_sample",
                "test_mean",
                "train_mean",
                "standardized_mean_difference"
            ]
        ].round(4).to_string(index=False)
    )

print("\nSaved:")
print(OUTPUT_DIR / "idv21_train_test_distribution.csv")
