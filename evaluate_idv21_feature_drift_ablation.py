
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

DRIFT_FEATURES = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURE_GROUPS = {
    "all_52_features": ALL_FEATURES,
    "without_top10_drift": [
        f for f in ALL_FEATURES if f not in DRIFT_FEATURES
    ],
    "top10_drift_only": DRIFT_FEATURES
}

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_train = train_df[train_df["fault_id"] == 0]
fault_train = train_df[train_df["fault_id"] == 21]

normal_test = test_df[test_df["fault_id"] == 0]
fault_test = test_df[test_df["fault_id"] == 21]

train_pair = pd.concat([normal_train, fault_train])
test_pair = pd.concat([normal_test, fault_test])

y_train = (train_pair["fault_id"] == 21).astype(int)
y_test = (test_pair["fault_id"] == 21).astype(int)

results = []

for group_name, features in FEATURE_GROUPS.items():

    print(f"\nRunning: {group_name}")
    print(f"Feature count: {len(features)}")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(train_pair[features], y_train)

    probabilities = model.predict_proba(test_pair[features])[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    results.append({
        "feature_group": group_name,
        "feature_count": len(features),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "fault_recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "auc": roc_auc_score(y_test, probabilities)
    })

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv21_feature_ablation.csv",
    index=False
)

print("\nIDV21 FEATURE ABLATION RESULTS")
print("=" * 100)
print(result_df.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "idv21_feature_ablation.csv")
