
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

TRAIN_RATIO = 0.60
GAP = 40

df = pd.read_csv(DATA_DIR / "tep_train.csv")

normal = df[df["fault_id"] == 0]
results = []

for fault_id in range(1, 22):

    fault = df[df["fault_id"] == fault_id]

    normal_split = int(len(normal) * TRAIN_RATIO)
    fault_split = int(len(fault) * TRAIN_RATIO)

    normal_train = normal.iloc[:normal_split]
    normal_val = normal.iloc[normal_split + GAP:]

    fault_train = fault.iloc[:fault_split]
    fault_val = fault.iloc[fault_split + GAP:]

    train_pair = pd.concat([normal_train, fault_train])
    val_pair = pd.concat([normal_val, fault_val])

    y_train = (train_pair["fault_id"] == fault_id).astype(int)
    y_val = (val_pair["fault_id"] == fault_id).astype(int)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(train_pair[FEATURES], y_train)

    predictions = model.predict(val_pair[FEATURES])
    probabilities = model.predict_proba(val_pair[FEATURES])[:, 1]

    results.append({
        "fault_id": fault_id,
        "normal_train": len(normal_train),
        "fault_train": len(fault_train),
        "normal_validation": len(normal_val),
        "fault_validation": len(fault_val),
        "auc": roc_auc_score(y_val, probabilities),
        "balanced_accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        )
    })

    print(
        f"IDV{fault_id:02d} | "
        f"AUC: {results[-1]['auc']:.4f} | "
        f"Balanced Accuracy: "
        f"{results[-1]['balanced_accuracy']:.4f}"
    )

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "all52_temporal_gap_results.csv",
    index=False
)

print("\nTEMPORAL GAP VALIDATION")
print("=" * 90)
print(result_df.to_string(index=False))

print("\nMEAN METRICS")
print(
    result_df[
        ["auc", "balanced_accuracy", "precision", "recall", "f1"]
    ].mean()
)

print("\nSaved: all52_temporal_gap_results.csv")
