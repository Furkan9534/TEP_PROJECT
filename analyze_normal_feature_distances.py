
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DATA_DIR = Path("data")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

def load_file(filename):
    data = np.loadtxt(DATA_DIR / filename)

    if data.shape[0] == 52 and data.shape[1] > 52:
        data = data.T

    return pd.DataFrame(data, columns=FEATURES)


train_normal = load_file("d00.dat")

test_normal_frames = []

for scenario_id in range(22):
    test_data = load_file(f"d{scenario_id:02d}_te.dat")
    test_normal_frames.append(test_data.iloc[:160])

test_normal = pd.concat(test_normal_frames, ignore_index=True)

results = []

for feature in FEATURES:

    train_values = train_normal[feature]
    test_values = test_normal[feature]

    ks_stat, p_value = ks_2samp(
        train_values,
        test_values
    )

    train_std = train_values.std()

    standardized_mean_difference = (
        abs(train_values.mean() - test_values.mean())
        / train_std
        if train_std > 0 else np.nan
    )

    results.append({
        "feature": feature,
        "train_mean": train_values.mean(),
        "test_mean": test_values.mean(),
        "train_std": train_std,
        "test_std": test_values.std(),
        "mean_difference_std": standardized_mean_difference,
        "ks_statistic": ks_stat,
        "p_value": p_value
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "ks_statistic",
    ascending=False
)

print("\nNORMAL TRAIN VS TEST FEATURE ANALYSIS")
print("=" * 100)

print(result_df.head(20).to_string(index=False))

output_dir = Path("output/sensor_experiments")
output_dir.mkdir(parents=True, exist_ok=True)

result_df.to_csv(
    output_dir / "normal_feature_distances.csv",
    index=False
)

print("\nSaved normal_feature_distances.csv")

