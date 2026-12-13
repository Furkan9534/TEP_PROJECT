
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

train_normal = train_df[train_df["fault_id"] == 0]
test_normal = test_df[test_df["fault_id"] == 0]

results = []

for fault_id in range(1, 22):

    train_fault = train_df[
        train_df["fault_id"] == fault_id
    ]

    test_fault = test_df[
        test_df["fault_id"] == fault_id
    ]

    train_pair = pd.concat([
        train_normal,
        train_fault
    ])

    test_pair = pd.concat([
        test_normal,
        test_fault
    ])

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

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "fault_id": fault_id,
        "normal_test_samples": len(test_normal),
        "fault_test_samples": len(test_fault),
        "auc": roc_auc_score(y_test, probabilities),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "normal_recall": tn / (tn + fp),
        "fault_recall": tp / (tp + fn),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "true_normal": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_fault": tp
    })

    print(
        f"IDV{fault_id:02d} | "
        f"AUC: {results[-1]['auc']:.4f} | "
        f"Normal Recall: {results[-1]['normal_recall']:.4f} | "
        f"Fault Recall: {results[-1]['fault_recall']:.4f}"
    )

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "all52_pairwise_test_results.csv",
    index=False
)

print("\nPAIRWISE TEST RESULTS")
print("=" * 110)
print(result_df.to_string(index=False))

print("\nMEAN METRICS")
print(
    result_df[
        [
            "auc",
            "balanced_accuracy",
            "normal_recall",
            "fault_recall",
            "precision",
            "f1"
        ]
    ].mean()
)

print("\nSaved: all52_pairwise_test_results.csv")
