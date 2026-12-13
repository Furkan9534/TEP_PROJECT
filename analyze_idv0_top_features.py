
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X50", "X18", "X19"]
WINDOW_SIZE = 40

test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_data = test_df[
    (test_df["scenario_id"] == 0) &
    (test_df["fault_id"] == 0)
].copy().reset_index(drop=True)

print("IDV0 normal samples:", len(normal_data))

# Calculate window statistics
results = []

for window_id, start in enumerate(
    range(0, len(normal_data), WINDOW_SIZE)
):
    window = normal_data.iloc[start:start + WINDOW_SIZE]

    row = {
        "window_id": window_id,
        "start_sample": start,
        "end_sample": start + len(window)
    }

    for feature in FEATURES:
        row[f"{feature}_mean"] = window[feature].mean()
        row[f"{feature}_std"] = window[feature].std()

    results.append(row)

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv0_top_feature_temporal_statistics.csv",
    index=False
)

print("\nTEMPORAL FEATURE STATISTICS")
print("=" * 90)
print(result_df.to_string(index=False))

# Create one time-series plot per feature
for feature in FEATURES:
    plt.figure(figsize=(12, 4))

    plt.plot(
        normal_data.index,
        normal_data[feature],
        linewidth=1
    )

    plt.title(f"IDV0 Normal - {feature} Over Time")
    plt.xlabel("Sample index")
    plt.ylabel(feature)
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"idv0_{feature}_timeseries.png",
        dpi=150
    )

    plt.close()

# Create combined normalized comparison
normalized = normal_data[FEATURES].copy()

for feature in FEATURES:
    std = normalized[feature].std()
    if std != 0:
        normalized[feature] = (
            normalized[feature] - normalized[feature].mean()
        ) / std

plt.figure(figsize=(14, 6))

for feature in FEATURES:
    plt.plot(
        normalized.index,
        normalized[feature],
        label=feature,
        linewidth=1
    )

plt.title("IDV0 Normal - Standardized Top Feature Comparison")
plt.xlabel("Sample index")
plt.ylabel("Standardized value")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "idv0_top_features_comparison.png",
    dpi=150
)

plt.close()

print("\nSaved:")
print("- idv0_top_feature_temporal_statistics.csv")
print("- Six individual feature plots")
print("- idv0_top_features_comparison.png")
