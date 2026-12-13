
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

TRAIN_SIZES = [100, 150, 200, 250, 300]
RANDOM_STATES = [21, 42, 100, 123, 2026]

GAP_SIZE = 40
VALIDATION_SIZE = 100
THRESHOLD = 0.45

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0].reset_index(drop=True)
fault = df[df["fault_id"] == 21].reset_index(drop=True)

results = []

for train_size in TRAIN_SIZES:

    val_start = train_size + GAP_SIZE
    val_end = val_start + VALIDATION_SIZE

    if val_end > min(len(normal), len(fault)):
        print("Skipping:", train_size)
        continue

    train = pd.concat([
        normal.iloc[:train_size],
        fault.iloc[:train_size]
    ], ignore_index=True)

    validation = pd.concat([
        normal.iloc[val_start:val_end],
        fault.iloc[val_start:val_end]
    ], ignore_index=True)

    y_train = (train["fault_id"] == 21).astype(int)
    y_val = (validation["fault_id"] == 21).astype(int)

    for random_state in RANDOM_STATES:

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
            "train_samples_per_class": train_size,
            "random_state": random_state,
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
            f"Train size {train_size}, "
            f"random state {random_state}: "
            f"BA={balanced_accuracy_score(y_val, predictions):.4f}"
        )

result = pd.DataFrame(results)

result.to_csv(
    OUTPUT_DIR / "idv21_training_size.csv",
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

print("\nAVERAGE BY TRAINING SIZE")
print(
    result.groupby("train_samples_per_class")[metrics]
    .mean()
    .round(4)
)

print("\nSTANDARD DEVIATION BY TRAINING SIZE")
print(
    result.groupby("train_samples_per_class")[metrics]
    .std()
    .round(4)
)

print("\nSAVED: idv21_training_size.csv")
