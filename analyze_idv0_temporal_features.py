
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]
WINDOW_SIZE = 40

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

normal_data = test_df[
    (test_df["scenario_id"] == 0) &
    (test_df["fault_id"] == 0)
].copy().reset_index(drop=True)

normal_data["fault_probability"] = (
    model.predict_proba(normal_data[FEATURES])[:, 1]
)

results = []

for window_id, start in enumerate(
    range(0, len(normal_data), WINDOW_SIZE)
):
    window = normal_data.iloc[start:start + WINDOW_SIZE]

    row = {
        "window_id": window_id,
        "start_sample": start,
        "end_sample": start + len(window),
        "mean_fault_probability":
            window["fault_probability"].mean()
    }

    for feature in FEATURES:
        row[f"{feature}_mean"] = window[feature].mean()
        row[f"{feature}_std"] = window[feature].std()

    results.append(row)

result_df = pd.DataFrame(results)

print("\nIDV0 TEMPORAL FEATURE ANALYSIS")
print("=" * 90)

print(result_df.to_string(index=False))

result_df.to_csv(
    OUTPUT_DIR / "idv0_temporal_features.csv",
    index=False
)

print("\nSaved idv0_temporal_features.csv")
