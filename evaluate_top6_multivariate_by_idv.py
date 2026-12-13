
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

FEATURES = ["X07", "X13", "X16", "X50", "X18", "X19"]
SPLIT_RATIO = 0.80

df = pd.read_csv(DATA_DIR / "tep_train.csv")
df["_original_order"] = range(len(df))

normal = df[df["fault_id"] == 0].sort_values("_original_order")

results = []

for fault_id in range(1, 22):

    fault = df[df["fault_id"] == fault_id].sort_values(
        "_original_order"
    )

    normal_split = int(len(normal) * SPLIT_RATIO)
    fault_split = int(len(fault) * SPLIT_RATIO)

    train_pair = pd.concat([
        normal.iloc[:normal_split],
        fault.iloc[:fault_split]
    ])

    validation_pair = pd.concat([
        normal.iloc[normal_split:],
        fault.iloc[fault_split:]
    ])

    X_train = train_pair[FEATURES]
    y_train = (train_pair["fault_id"] == fault_id).astype(int)

    X_val = validation_pair[FEATURES]
    y_val = (validation_pair["fault_id"] == fault_id).astype(int)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "fault_id": fault_id,
        "normal_validation_samples": int((y_val == 0).sum()),
        "fault_validation_samples": int((y_val == 1).sum()),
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
    OUTPUT_DIR / "top6_multivariate_by_idv.csv",
    index=False
)

print("\nTOP 6 MULTIVARIATE RESULTS")
print("=" * 90)
print(result_df.to_string(index=False))

print("\nMEAN METRICS")
print(
    result_df[
        ["auc", "balanced_accuracy", "precision", "recall", "f1"]
    ].mean()
)

print("\nSaved: top6_multivariate_by_idv.csv")
