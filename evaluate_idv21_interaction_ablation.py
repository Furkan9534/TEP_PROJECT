
from pathlib import Path
from itertools import combinations

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

BASE_REMOVED = [
    "X16", "X07", "X13", "X19", "X50", "X08"
]

INTERACTION_FEATURES = [
    "X18", "X11", "X35", "X46"
]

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

experiments = {
    "base_first6_removed": []
}

# Test all combinations of the remaining four sensors.
for count in range(1, len(INTERACTION_FEATURES) + 1):
    for combo in combinations(INTERACTION_FEATURES, count):
        name = "remove_" + "_".join(combo)
        experiments[name] = list(combo)

results = []

for experiment_name, extra_removed in experiments.items():

    removed = BASE_REMOVED + extra_removed

    features = [
        f for f in ALL_FEATURES
        if f not in removed
    ]

    print("Running:", experiment_name)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(train_pair[features], y_train)

    probabilities = model.predict_proba(
        test_pair[features]
    )[:, 1]

    predictions = (probabilities >= 0.50).astype(int)

    results.append({
        "experiment": experiment_name,
        "removed_features": ",".join(removed),
        "remaining_features": len(features),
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

result_df = result_df.sort_values(
    "balanced_accuracy",
    ascending=False
)

result_df.to_csv(
    OUTPUT_DIR / "idv21_interaction_ablation.csv",
    index=False
)

print("\nIDV21 INTERACTION ABLATION")
print("=" * 120)
print(result_df.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "idv21_interaction_ablation.csv")
