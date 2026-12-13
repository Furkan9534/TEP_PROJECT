
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]
WEAK_IDVS = [3, 9, 15, 21]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

# Preserve the original sample position within each scenario
test_df["sample_index"] = (
    test_df.groupby("scenario_id").cumcount()
)

normal_train = train_df[train_df["fault_id"] == 0]
normal_test = test_df[test_df["fault_id"] == 0]

scenario_results = []
temporal_results = []

for fault_id in WEAK_IDVS:

    fault_train = train_df[
        train_df["fault_id"] == fault_id
    ]

    fault_test = test_df[
        test_df["fault_id"] == fault_id
    ]

    train_pair = pd.concat([
        normal_train,
        fault_train
    ])

    test_pair = pd.concat([
        normal_test,
        fault_test
    ]).copy()

    X_train = train_pair[FEATURES]
    y_train = (
        train_pair["fault_id"] == fault_id
    ).astype(int)

    X_test = test_pair[FEATURES]
    y_test = (
        test_pair["fault_id"] == fault_id
    ).astype(int)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    test_pair["actual"] = y_test.to_numpy()
    test_pair["predicted"] = predictions

    # False positives among normal samples, by scenario
    normal_rows = test_pair[
        test_pair["actual"] == 0
    ].copy()

    normal_rows["false_positive"] = (
        normal_rows["predicted"] == 1
    )

    for scenario_id, group in normal_rows.groupby("scenario_id"):

        fp_count = int(group["false_positive"].sum())

        scenario_results.append({
            "fault_id": fault_id,
            "scenario_id": scenario_id,
            "normal_samples": len(group),
            "false_positives": fp_count,
            "false_positive_rate": fp_count / len(group)
        })

    # False negatives among target fault samples, by 40-sample window
    fault_rows = test_pair[
        test_pair["actual"] == 1
    ].copy()

    fault_rows["false_negative"] = (
        fault_rows["predicted"] == 0
    )

    fault_rows["fault_window"] = (
        (fault_rows["sample_index"] - 160) // 40
    )

    for window_id, group in fault_rows.groupby("fault_window"):

        fn_count = int(group["false_negative"].sum())

        temporal_results.append({
            "fault_id": fault_id,
            "window_id": int(window_id),
            "start_sample": 160 + int(window_id) * 40,
            "end_sample": 160 + (int(window_id) + 1) * 40 - 1,
            "fault_samples": len(group),
            "false_negatives": fn_count,
            "false_negative_rate": fn_count / len(group),
            "mean_fault_probability": probabilities[
                fault_rows.index.get_indexer(group.index)
            ].mean()
        })

    print(f"\nIDV{fault_id}: analysis completed")

scenario_df = pd.DataFrame(scenario_results)
temporal_df = pd.DataFrame(temporal_results)

scenario_df.to_csv(
    OUTPUT_DIR / "weak_idv_false_positives_by_scenario.csv",
    index=False
)

temporal_df.to_csv(
    OUTPUT_DIR / "weak_idv_false_negatives_over_time.csv",
    index=False
)

print("\nFALSE POSITIVE RATES BY SCENARIO")
print("=" * 90)

for fault_id in WEAK_IDVS:
    print(f"\nIDV{fault_id}")
    subset = scenario_df[
        scenario_df["fault_id"] == fault_id
    ].sort_values("false_positive_rate", ascending=False)

    print(subset.head(10).to_string(index=False))

print("\nFALSE NEGATIVES OVER TIME")
print("=" * 90)
print(temporal_df.to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "weak_idv_false_positives_by_scenario.csv")
print(OUTPUT_DIR / "weak_idv_false_negatives_over_time.csv")
