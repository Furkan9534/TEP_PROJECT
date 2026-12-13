
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

DRIFT_FEATURES = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES = [
    f for f in ALL_FEATURES if f not in DRIFT_FEATURES
]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_train = train_df[train_df["fault_id"] == 0]
fault_train = train_df[train_df["fault_id"] == 21]

train_pair = pd.concat([normal_train, fault_train])

X_train = train_pair[FEATURES]
y_train = (train_pair["fault_id"] == 21).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Normal test samples
normal_test = test_df[test_df["fault_id"] == 0]

normal_probabilities = model.predict_proba(
    normal_test[FEATURES]
)[:, 1]

normal_predictions = (normal_probabilities >= 0.50).astype(int)

normal_false_positive_rate = normal_predictions.mean()

# IDV21 fault samples
fault_test = test_df[
    test_df["fault_id"] == 21
].copy()

probabilities = model.predict_proba(
    fault_test[FEATURES]
)[:, 1]

predictions = (probabilities >= 0.50).astype(int)

fault_test["predicted"] = predictions
fault_test["probability"] = probabilities

results = []

for window_id, start in enumerate(range(0, len(fault_test), 40)):

    group = fault_test.iloc[start:start + 40]

    results.append({
        "window_id": window_id,
        "start_sample": start + 160,
        "end_sample": start + 159 + len(group),
        "sample_count": len(group),
        "detected_faults": int(group["predicted"].sum()),
        "missed_faults": int((group["predicted"] == 0).sum()),
        "fault_recall": group["predicted"].mean(),
        "mean_fault_probability": group["probability"].mean()
    })

result_df = pd.DataFrame(results)

result_df["normal_false_positive_rate"] = (
    normal_false_positive_rate
)

result_df.to_csv(
    OUTPUT_DIR / "idv21_42_features_timeline.csv",
    index=False
)

print("\nIDV21 - 42 FEATURE TEMPORAL EVALUATION")
print("=" * 110)
print(result_df.round(4).to_string(index=False))

print("\nOverall normal false positive rate:")
print(round(normal_false_positive_rate, 4))

print("\nSaved:")
print(OUTPUT_DIR / "idv21_42_features_timeline.csv")
