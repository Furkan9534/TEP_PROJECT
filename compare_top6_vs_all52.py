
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

TOP6 = ["X07", "X13", "X16", "X50", "X18", "X19"]
ALL52 = [f"X{i:02d}" for i in range(1, 53)]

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

    y_train = (train_pair["fault_id"] == fault_id).astype(int)
    y_val = (validation_pair["fault_id"] == fault_id).astype(int)

    for model_name, features in [
        ("TOP6", TOP6),
        ("ALL52", ALL52)
    ]:

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        )

        model.fit(train_pair[features], y_train)

        predictions = model.predict(validation_pair[features])
        probabilities = model.predict_proba(
            validation_pair[features]
        )[:, 1]

        results.append({
            "fault_id": fault_id,
            "model": model_name,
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

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "top6_vs_all52_comparison.csv",
    index=False
)

print("\nTOP 6 VS ALL 52 FEATURES")
print("=" * 100)

for metric in ["auc", "balanced_accuracy", "f1"]:
    pivot = result_df.pivot(
        index="fault_id",
        columns="model",
        values=metric
    )

    pivot["TOP6_minus_ALL52"] = (
        pivot["TOP6"] - pivot["ALL52"]
    )

    print(f"\n{metric.upper()}")
    print(pivot.to_string())

print("\nOVERALL MEAN")
print(
    result_df.groupby("model")[
        ["auc", "balanced_accuracy", "precision", "recall", "f1"]
    ].mean().to_string()
)

print("\nSaved: top6_vs_all52_comparison.csv")
