
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path(
    "output/sensor_experiments/weak_idv_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

REMOVED_FEATURES = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES = [
    f for f in ALL_FEATURES
    if f not in REMOVED_FEATURES
]

THRESHOLD = 0.45
GAP_SIZE = 40
VALIDATION_SIZE = 60

TRAIN_ENDS = [180, 260, 340]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal_df = train_df[
    train_df["fault_id"] == 0
].reset_index(drop=True)

fault_df = train_df[
    train_df["fault_id"] == 21
].reset_index(drop=True)

results = []

for fold, train_end in enumerate(TRAIN_ENDS, start=1):

    val_start = train_end + GAP_SIZE
    val_end = val_start + VALIDATION_SIZE

    if val_end > len(normal_df) or val_end > len(fault_df):
        raise ValueError("Validation range exceeds dataset size.")

    normal_train = normal_df.iloc[:train_end]
    fault_train = fault_df.iloc[:train_end]

    normal_val = normal_df.iloc[val_start:val_end]
    fault_val = fault_df.iloc[val_start:val_end]

    train_pair = pd.concat(
        [normal_train, fault_train],
        ignore_index=True
    )

    val_pair = pd.concat(
        [normal_val, fault_val],
        ignore_index=True
    )

    X_train = train_pair[FEATURES]
    y_train = (train_pair["fault_id"] == 21).astype(int)

    X_val = val_pair[FEATURES]
    y_val = (val_pair["fault_id"] == 21).astype(int)

    print(f"\nFOLD {fold}")
    print("Training range: 0 to", train_end - 1)
    print("Gap:", train_end, "to", val_start - 1)
    print("Validation range:", val_start, "to", val_end - 1)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "fold": fold,
        "train_samples_per_class": train_end,
        "validation_samples_per_class": VALIDATION_SIZE,
        "validation_start": val_start,
        "validation_end": val_end - 1,
        "threshold": THRESHOLD,
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "normal_recall": tn / (tn + fp),
        "fault_recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "auc": roc_auc_score(y_val, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    })

result_df = pd.DataFrame(results)

result_file = OUTPUT_DIR / "idv21_rolling_origin_v2.csv"
result_df.to_csv(result_file, index=False)

print("\nROLLING ORIGIN V2 RESULTS")
print("=" * 110)
print(result_df.round(4).to_string(index=False))

print("\nMEAN METRICS")
print(
    result_df[
        ["balanced_accuracy", "precision",
         "normal_recall", "fault_recall",
         "false_positive_rate", "f1", "auc"]
    ].mean().round(4)
)

print("\nSaved:", result_file)
