
from pathlib import Path
import pandas as pd
import numpy as np

from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X50", "X18", "X19"]

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0]

results = []

for fault_id in sorted(df["fault_id"].unique()):
    if fault_id == 0:
        continue

    fault = df[df["fault_id"] == fault_id]

    for feature in FEATURES:
        normal_values = normal[feature].to_numpy()
        fault_values = fault[feature].to_numpy()

        ks_result = ks_2samp(
            normal_values,
            fault_values
        )

        y_true = np.concatenate([
            np.zeros(len(normal_values)),
            np.ones(len(fault_values))
        ])

        scores = np.concatenate([
            normal_values,
            fault_values
        ])

        auc = roc_auc_score(y_true, scores)
        separability_auc = max(auc, 1 - auc)

        distance = wasserstein_distance(
            normal_values,
            fault_values
        )

        results.append({
            "fault_id": fault_id,
            "feature": feature,
            "ks_statistic": ks_result.statistic,
            "ks_p_value": ks_result.pvalue,
            "wasserstein_distance": distance,
            "raw_auc": auc,
            "separability_auc": separability_auc
        })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv_feature_distribution_overlap.csv",
    index=False
)

summary = (
    result_df.groupby("fault_id")
    .agg(
        mean_ks=("ks_statistic", "mean"),
        mean_auc=("separability_auc", "mean"),
        min_auc=("separability_auc", "min"),
        max_auc=("separability_auc", "max")
    )
    .sort_values("mean_auc")
)

print("\nIDV DISTRIBUTION SEPARABILITY")
print("=" * 90)
print(summary.to_string())

print("\nFEATURE-LEVEL RESULTS")
print("=" * 90)
print(
    result_df.sort_values(
        ["fault_id", "separability_auc"]
    ).to_string(index=False)
)

print("\nSaved:")
print("idv_feature_distribution_overlap.csv")
