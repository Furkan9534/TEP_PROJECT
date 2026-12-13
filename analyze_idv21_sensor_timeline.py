
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments/weak_idv_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["X07", "X13", "X16", "X18", "X19", "X50"]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

normal_train = train_df[train_df["fault_id"] == 0]
fault_train = train_df[train_df["fault_id"] == 21]

train_pair = pd.concat([normal_train, fault_train])

X_train = train_pair[[f"X{i:02d}" for i in range(1, 53)]]
y_train = (train_pair["fault_id"] == 21).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Select IDV21 test fault samples
fault_test = test_df[test_df["fault_id"] == 21].copy()

X_test = fault_test[[f"X{i:02d}" for i in range(1, 53)]]

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.50).astype(int)

fault_test["fault_probability"] = probabilities
fault_test["predicted"] = predictions

fault_test["window_id"] = (
    (fault_test.groupby("scenario_id").cumcount() + 160) // 40
    - 4
)

# Actual original sample position in the test scenario
fault_test["sample_index"] = (
    fault_test.groupby("scenario_id").cumcount() + 160
)

results = []

for window_id, group in fault_test.groupby("window_id"):

    row = {
        "window_id": window_id,
        "start_sample": 160 + window_id * 40,
        "end_sample": 199 + window_id * 40,
        "sample_count": len(group),
        "detected_faults": int((group["predicted"] == 1).sum()),
        "missed_faults": int((group["predicted"] == 0).sum()),
        "fault_recall": (group["predicted"] == 1).mean(),
        "mean_fault_probability": group["fault_probability"].mean()
    }

    for feature in FEATURES:
        row[f"{feature}_mean"] = group[feature].mean()
        row[f"{feature}_std"] = group[feature].std()

    results.append(row)

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "idv21_sensor_timeline.csv",
    index=False
)

print("\nIDV21 SENSOR TIMELINE")
print("=" * 120)

print(result_df.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "idv21_sensor_timeline.csv")
