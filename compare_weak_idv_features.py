
from pathlib import Path
import numpy as np
import pandas as pd

INPUT_FILE = Path(
    "output/sensor_experiments/weak_idv_analysis/"
    "weak_idv_feature_error_statistics.csv"
)

OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")

df = pd.read_csv(INPUT_FILE)

comparisons = [
    ("false_positive_normal", "correct_normal",
     "False positive vs correct normal"),

    ("false_negative_fault", "correct_fault",
     "False negative vs correct fault")
]

results = []

for fault_id in [3, 9, 15, 21]:

    idv_df = df[df["fault_id"] == fault_id]

    for error_group, correct_group, comparison_name in comparisons:

        error_df = idv_df[idv_df["group"] == error_group]
        correct_df = idv_df[idv_df["group"] == correct_group]

        if error_df.empty or correct_df.empty:
            continue

        for _, error_row in error_df.iterrows():

            feature = error_row["feature"]

            correct_row = correct_df[
                correct_df["feature"] == feature
            ]

            if correct_row.empty:
                continue

            correct_row = correct_row.iloc[0]

            n1 = error_row["sample_count"]
            n2 = correct_row["sample_count"]

            mean1 = error_row["mean"]
            mean2 = correct_row["mean"]

            std1 = error_row["std"]
            std2 = correct_row["std"]

            pooled_variance = (
                ((n1 - 1) * std1**2) +
                ((n2 - 1) * std2**2)
            ) / (n1 + n2 - 2)

            pooled_std = np.sqrt(pooled_variance)

            if pooled_std == 0 or np.isnan(pooled_std):
                effect = np.nan
            else:
                effect = (mean1 - mean2) / pooled_std

            results.append({
                "fault_id": fault_id,
                "comparison": comparison_name,
                "feature": feature,
                "error_group_mean": mean1,
                "correct_group_mean": mean2,
                "mean_difference": mean1 - mean2,
                "standardized_difference": effect,
                "absolute_difference": abs(effect)
                if not np.isnan(effect) else np.nan,
                "error_samples": n1,
                "correct_samples": n2
            })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "weak_idv_feature_comparison.csv",
    index=False
)

for fault_id in [3, 9, 15, 21]:

    print("\n" + "=" * 75)
    print(f"IDV{fault_id}")
    print("=" * 75)

    for comparison_name in [
        "False positive vs correct normal",
        "False negative vs correct fault"
    ]:

        subset = result_df[
            (result_df["fault_id"] == fault_id) &
            (result_df["comparison"] == comparison_name)
        ]

        print("\n" + comparison_name)

        if subset.empty:
            print("No data")
            continue

        print(
            subset.nlargest(10, "absolute_difference")[
                [
                    "feature",
                    "mean_difference",
                    "standardized_difference",
                    "absolute_difference"
                ]
            ].to_string(index=False)
        )

print("\nSaved:")
print(OUTPUT_DIR / "weak_idv_feature_comparison.csv")
