
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

DATA_DIR = Path("data/processed")

OUTPUT_DIR = Path(
    "output/sensor_experiments/weak_idv_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_52 = [
    f"X{i:02d}" for i in range(1, 53)
]

REMOVED = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES_42 = [
    f for f in FEATURES_52 if f not in REMOVED
]

THRESHOLD = 0.45
GAP_SIZE = 40
VALIDATION_SIZE = 60

TRAIN_ENDS = [180, 260, 340]

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0].reset_index(drop=True)
fault = df[df["fault_id"] == 21].reset_index(drop=True)

feature_sets = {
    "all_52_features": FEATURES_52,
    "selected_42_features": FEATURES_42
}

results = []

for fold, train_end in enumerate(TRAIN_ENDS, start=1):

    val_start = train_end + GAP_SIZE
    val_end = val_start + VALIDATION_SIZE

    normal_train = normal.iloc[:train_end]
    fault_train = fault.iloc[:train_end]

    normal_val = normal.iloc[val_start:val_end]
    fault_val = fault.iloc[val_start:val_end]

    train = pd.concat(
        [normal_train, fault_train],
        ignore_index=True
    )

    validation = pd.concat(
        [normal_val, fault_val],
        ignore_index=True
    )

    y_train = (train["fault_id"] == 21).astype(int)
    y_val = (validation["fault_id"] == 21).astype(int)

    print(f"\nFOLD {fold}")

    for model_name, features in feature_sets.items():

        print("Running:", model_name)

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(train[features], y_train)

        probabilities = model.predict_proba(
            validation[features]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        results.append({
            "fold": fold,
            "model": model_name,
            "feature_count": len(features),
            "threshold": THRESHOLD,
            "balanced_accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "normal_recall": recall_score(
                y_val, predictions, pos_label=0
            ),
            "fault_recall": recall_score(
                y_val, predictions, pos_label=1
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "auc": roc_auc_score(
                y_val, probabilities
            )
        })

result = pd.DataFrame(results)

output_file = (
    OUTPUT_DIR /
    "idv21_42_vs_52_temporal.csv"
)

result.to_csv(output_file, index=False)

print("\n42 VS 52 FEATURES")
print("=" * 110)
print(result.round(4).to_string(index=False))

print("\nAVERAGE PERFORMANCE")
print(
    result.groupby("model")[
        [
            "balanced_accuracy",
            "precision",
            "normal_recall",
            "fault_recall",
            "f1",
            "auc"
        ]
    ].mean().round(4)
)

print("\nSaved:", output_file)
