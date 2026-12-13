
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

REMOVED = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES = [
    f"X{i:02d}" for i in range(1, 53)
    if f"X{i:02d}" not in REMOVED
]

RANDOM_STATES = [21, 42, 100, 123, 2026]
TRAIN_ENDS = [180, 300, 420]

GAP_SIZE = 40
VALIDATION_SIZE = 100
THRESHOLD = 0.45

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0].reset_index(drop=True)
fault = df[df["fault_id"] == 21].reset_index(drop=True)

results = []

for random_state in RANDOM_STATES:

    for fold, train_end in enumerate(TRAIN_ENDS, start=1):

        val_start = train_end + GAP_SIZE
        val_end = val_start + VALIDATION_SIZE

        if val_end > min(len(normal), len(fault)):
            print("Skipping fold:", fold)
            continue

        train = pd.concat([
            normal.iloc[:train_end],
            fault.iloc[:train_end]
        ], ignore_index=True)

        validation = pd.concat([
            normal.iloc[val_start:val_end],
            fault.iloc[val_start:val_end]
        ], ignore_index=True)

        y_train = (train["fault_id"] == 21).astype(int)
        y_val = (validation["fault_id"] == 21).astype(int)

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(train[FEATURES], y_train)

        probabilities = model.predict_proba(
            validation[FEATURES]
        )[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        results.append({
            "random_state": random_state,
            "fold": fold,
            "train_samples_per_class": train_end,
            "validation_start": val_start,
            "validation_end": val_end - 1,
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

        print(
            f"Random state {random_state}, Fold {fold}: "
            f"BA={balanced_accuracy_score(y_val, predictions):.4f}"
        )

result = pd.DataFrame(results)

result.to_csv(
    OUTPUT_DIR / "idv21_longer_rolling_windows.csv",
    index=False
)

metrics = [
    "balanced_accuracy",
    "precision",
    "normal_recall",
    "fault_recall",
    "f1",
    "auc"
]

print("\nALL RESULTS")
print(result.round(4).to_string(index=False))

print("\nOVERALL METRICS")
print(
    result[metrics].agg(["mean", "std", "min", "max"])
    .round(4)
)

print("\nBY FOLD")
print(
    result.groupby("fold")[metrics]
    .mean()
    .round(4)
)

print("\nSAVED: idv21_longer_rolling_windows.csv")
