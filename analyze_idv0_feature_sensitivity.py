
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

WINDOW_SIZE = 40
N_PERMUTATIONS = 20
RANDOM_STATE = 42

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

X_train = train_df[FEATURES]
y_train = (train_df["fault_id"] != 0).astype(int)

# --------------------------------------------------
# 2. TRAIN RANDOM FOREST
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# --------------------------------------------------
# 3. SELECT IDV0 NORMAL TEST DATA
# --------------------------------------------------

normal_data = test_df[
    (test_df["scenario_id"] == 0) &
    (test_df["fault_id"] == 0)
].copy().reset_index(drop=True)

X_normal = normal_data[FEATURES]

probabilities = model.predict_proba(X_normal)[:, 1]

# --------------------------------------------------
# 4. WINDOW-BASED PERMUTATION SENSITIVITY
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

window_results = []
feature_results = []

for window_id, start in enumerate(
    range(0, len(normal_data), WINDOW_SIZE)
):

    end = min(start + WINDOW_SIZE, len(normal_data))

    X_window = X_normal.iloc[start:end].copy()

    baseline_probability = model.predict_proba(
        X_window
    )[:, 1].mean()

    for feature in FEATURES:

        changes = []

        for _ in range(N_PERMUTATIONS):

            X_permuted = X_window.copy()

            shuffled_values = rng.permutation(
                X_permuted[feature].to_numpy()
            )

            X_permuted[feature] = shuffled_values

            permuted_probability = model.predict_proba(
                X_permuted
            )[:, 1].mean()

            changes.append(
                permuted_probability - baseline_probability
            )

        mean_change = float(np.mean(changes))
        mean_absolute_change = float(
            np.mean(np.abs(changes))
        )

        feature_results.append({
            "window_id": window_id,
            "start_sample": start,
            "end_sample": end,
            "feature": feature,
            "baseline_fault_probability": baseline_probability,
            "mean_probability_change": mean_change,
            "mean_absolute_probability_change":
                mean_absolute_change
        })

    window_results.append({
        "window_id": window_id,
        "start_sample": start,
        "end_sample": end,
        "baseline_fault_probability": baseline_probability
    })

# --------------------------------------------------
# 5. SAVE DETAILED RESULTS
# --------------------------------------------------

feature_df = pd.DataFrame(feature_results)
window_df = pd.DataFrame(window_results)

feature_df.to_csv(
    OUTPUT_DIR / "idv0_window_feature_sensitivity.csv",
    index=False
)

window_df.to_csv(
    OUTPUT_DIR / "idv0_window_probability_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. GLOBAL FEATURE SUMMARY
# --------------------------------------------------

summary_df = (
    feature_df
    .groupby("feature")
    .agg(
        mean_absolute_sensitivity=(
            "mean_absolute_probability_change", "mean"
        ),
        mean_signed_change=(
            "mean_probability_change", "mean"
        ),
        max_absolute_sensitivity=(
            "mean_absolute_probability_change", "max"
        )
    )
    .sort_values(
        "mean_absolute_sensitivity",
        ascending=False
    )
    .reset_index()
)

summary_df.to_csv(
    OUTPUT_DIR / "idv0_global_feature_sensitivity.csv",
    index=False
)

# --------------------------------------------------
# 7. PRINT RESULTS
# --------------------------------------------------

print("\nIDV0 GLOBAL FEATURE SENSITIVITY")
print("=" * 75)

print(summary_df.head(20).to_string(index=False))

print("\nWINDOW-LEVEL TOP FEATURES")
print("=" * 75)

for window_id in sorted(feature_df["window_id"].unique()):

    current = feature_df[
        feature_df["window_id"] == window_id
    ]

    current = current.sort_values(
        "mean_absolute_probability_change",
        ascending=False
    )

    top_features = current.head(5)

    print(
        f"\nWindow {window_id} "
        f"({top_features.iloc[0]['start_sample']}-"
        f"{top_features.iloc[0]['end_sample']})"
    )

    print(
        top_features[
            [
                "feature",
                "mean_probability_change",
                "mean_absolute_probability_change"
            ]
        ].to_string(index=False)
    )

print("\nSaved:")
print("- idv0_window_feature_sensitivity.csv")
print("- idv0_window_probability_summary.csv")
print("- idv0_global_feature_sensitivity.csv")
