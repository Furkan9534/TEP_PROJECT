
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/two_stage")

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

# Normal samples only
train_normal = train_df[train_df["fault_id"] == 0]
test_normal = test_df[test_df["fault_id"] == 0]

# Test normal samples from scenario 0 only
test_normal_scenario0 = test_normal[
    test_normal["scenario_id"] == 0
]

comparisons = {
    "all_test_normal": test_normal,
    "scenario0_test_normal": test_normal_scenario0
}

results = []

for comparison_name, comparison_df in comparisons.items():

    print("\n" + "=" * 70)
    print("COMPARISON:", comparison_name)
    print("=" * 70)

    print("Training normal samples:", len(train_normal))
    print("Test normal samples:", len(comparison_df))

    for feature in FEATURES:

        train_values = train_normal[feature].dropna()
        test_values = comparison_df[feature].dropna()

        ks_statistic, p_value = ks_2samp(
            train_values,
            test_values
        )

        train_mean = train_values.mean()
        test_mean = test_values.mean()

        train_std = train_values.std()
        test_std = test_values.std()

        pooled_std = (
            (train_std ** 2 + test_std ** 2) / 2
        ) ** 0.5

        if pooled_std > 0:
            standardized_difference = (
                test_mean - train_mean
            ) / pooled_std
        else:
            standardized_difference = 0

        results.append({
            "comparison": comparison_name,
            "feature": feature,
            "train_mean": train_mean,
            "test_mean": test_mean,
            "train_std": train_std,
            "test_std": test_std,
            "ks_statistic": ks_statistic,
            "p_value": p_value,
            "standardized_mean_difference":
                standardized_difference
        })

    current = pd.DataFrame([
        row for row in results
        if row["comparison"] == comparison_name
    ])

    print("\nTop 10 features by KS statistic:")
    print(
        current.sort_values(
            "ks_statistic",
            ascending=False
        ).head(10)[
            [
                "feature",
                "ks_statistic",
                "p_value",
                "standardized_mean_difference"
            ]
        ].to_string(index=False)
    )

results_df = pd.DataFrame(results)

output_file = (
    OUTPUT_DIR / "normal_distribution_shift.csv"
)

results_df.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nDistribution shift analysis completed.")
