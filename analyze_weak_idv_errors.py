
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]
WEAK_IDVS = [3, 9, 15, 21]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_train = train_df[train_df["fault_id"] == 0]
normal_test = test_df[test_df["fault_id"] == 0]

all_results = []

for fault_id in WEAK_IDVS:

    fault_train = train_df[train_df["fault_id"] == fault_id]
    fault_test = test_df[test_df["fault_id"] == fault_id]

    train_pair = pd.concat([normal_train, fault_train])
    test_pair = pd.concat([normal_test, fault_test]).copy()

    X_train = train_pair[FEATURES]
    y_train = (train_pair["fault_id"] == fault_id).astype(int)

    X_test = test_pair[FEATURES]
    y_test = (test_pair["fault_id"] == fault_id).astype(int)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    test_pair["fault_probability"] = probabilities
    test_pair["actual"] = y_test.to_numpy()
    test_pair["predicted"] = predictions

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    print("\n" + "=" * 70)
    print(f"IDV{fault_id}")
    print("=" * 70)

    print("True normal:", tn)
    print("False positive:", fp)
    print("False negative:", fn)
    print("True fault:", tp)

    false_positive = test_pair[
        (test_pair["actual"] == 0) &
        (test_pair["predicted"] == 1)
    ].copy()

    false_negative = test_pair[
        (test_pair["actual"] == 1) &
        (test_pair["predicted"] == 0)
    ].copy()

    correct_normal = test_pair[
        (test_pair["actual"] == 0) &
        (test_pair["predicted"] == 0)
    ].copy()

    correct_fault = test_pair[
        (test_pair["actual"] == 1) &
        (test_pair["predicted"] == 1)
    ].copy()

    groups = [
        ("correct_normal", correct_normal),
        ("false_positive_normal", false_positive),
        ("correct_fault", correct_fault),
        ("false_negative_fault", false_negative)
    ]

    for group_name, group in groups:

        if group.empty:
            continue

        stats = group[FEATURES].agg(["mean", "std"]).T

        stats["fault_id"] = fault_id
        stats["group"] = group_name
        stats["sample_count"] = len(group)

        all_results.append(stats.reset_index(names="feature"))

    print("\nFalse positive samples:", len(false_positive))
    print("False negative samples:", len(false_negative))

    print("\nTop false positive scenarios:")

    if not false_positive.empty:
        print(
            false_positive["scenario_id"]
            .value_counts()
            .head(10)
            .to_string()
        )

    print("\nFalse negative probability statistics:")

    if not false_negative.empty:
        print(
            false_negative["fault_probability"]
            .describe()
            .to_string()
        )

if all_results:

    final_df = pd.concat(all_results, ignore_index=True)

    final_df.to_csv(
        OUTPUT_DIR / "weak_idv_feature_error_statistics.csv",
        index=False
    )

print("\nSaved:")
print(OUTPUT_DIR / "weak_idv_feature_error_statistics.csv")
