
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]
WINDOW_SIZE = 40
THRESHOLD = 0.50

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")
test_df = pd.read_csv(DATA_DIR / "tep_test.csv")

X_train = train_df[FEATURES]
y_train = (train_df["fault_id"] != 0).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

X_test = test_df[FEATURES]
fault_probabilities = model.predict_proba(X_test)[:, 1]

test_df["fault_probability"] = fault_probabilities
test_df["predicted_fault"] = (
    test_df["fault_probability"] >= THRESHOLD
).astype(int)

results = []

for scenario_id, group in test_df.groupby("scenario_id", sort=True):

    normal_rows = group[group["fault_id"] == 0].copy()

    normal_rows = normal_rows.reset_index(drop=True)

    normal_rows["time_window"] = (
        normal_rows.index // WINDOW_SIZE
    )

    for window_id, window in normal_rows.groupby("time_window"):

        results.append({
            "scenario_id": scenario_id,
            "window_id": int(window_id),
            "start_sample": int(window_id * WINDOW_SIZE),
            "end_sample": int(
                min((window_id + 1) * WINDOW_SIZE, len(normal_rows))
            ),
            "sample_count": len(window),
            "mean_fault_probability":
                window["fault_probability"].mean(),
            "false_positive_rate":
                window["predicted_fault"].mean()
        })

result_df = pd.DataFrame(results)

print("\nNORMAL FALSE POSITIVE ANALYSIS OVER TIME")
print("=" * 90)

print(result_df.to_string(index=False))

print("\nOVERALL WINDOW SUMMARY")
print("=" * 90)

print(
    result_df.groupby("window_id")[
        ["mean_fault_probability", "false_positive_rate"]
    ].mean().to_string()
)

result_df.to_csv(
    OUTPUT_DIR / "normal_false_positives_over_time.csv",
    index=False
)

print("\nSaved normal_false_positives_over_time.csv")
