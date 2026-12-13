
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

X_train = train_df[FEATURES]
y_train = (train_df["fault_id"] != 0).astype(int)

X_test = test_df[FEATURES]
y_test = (test_df["fault_id"] != 0).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

test_df["true_binary"] = y_test
test_df["predicted_binary"] = predictions

results = []

for scenario_id, group in test_df.groupby("scenario_id"):

    normal_rows = group[group["true_binary"] == 0]

    if len(normal_rows) == 0:
        continue

    normal_predictions = normal_rows["predicted_binary"]

    correct = (normal_predictions == 0).sum()
    false_positive = (normal_predictions == 1).sum()

    results.append({
        "scenario_id": scenario_id,
        "normal_samples": len(normal_rows),
        "correct_normal": correct,
        "false_positive": false_positive,
        "normal_recall": recall_score(
            [0] * len(normal_predictions),
            normal_predictions,
            pos_label=0
        )
    })

result_df = pd.DataFrame(results)

print("\nNORMAL CLASSIFICATION BY SCENARIO")
print("=" * 80)
print(result_df.to_string(index=False))

print("\nOverall normal recall:",
      result_df["correct_normal"].sum() /
      result_df["normal_samples"].sum())

result_df.to_csv(
    OUTPUT_DIR / "normal_false_positives_by_scenario.csv",
    index=False
)

print("\nSaved normal_false_positives_by_scenario.csv")
