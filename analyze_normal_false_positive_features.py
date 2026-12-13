
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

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

normal_correct = X_test[
    (y_test == 0) & (predictions == 0)
]

normal_false_positive = X_test[
    (y_test == 0) & (predictions == 1)
]

print("Correctly classified normal:", len(normal_correct))
print("False positive normal:", len(normal_false_positive))

results = []

for feature in FEATURES:

    correct_mean = normal_correct[feature].mean()
    false_positive_mean = normal_false_positive[feature].mean()

    correct_std = normal_correct[feature].std()

    standardized_difference = (
        abs(false_positive_mean - correct_mean) / correct_std
        if correct_std > 0 else 0
    )

    results.append({
        "feature": feature,
        "correct_normal_mean": correct_mean,
        "false_positive_mean": false_positive_mean,
        "correct_normal_std": correct_std,
        "false_positive_std": normal_false_positive[feature].std(),
        "standardized_difference": standardized_difference
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "standardized_difference",
    ascending=False
)

print("\nNORMAL FALSE POSITIVE FEATURE ANALYSIS")
print("=" * 90)
print(result_df.head(20).to_string(index=False))

result_df.to_csv(
    OUTPUT_DIR / "normal_false_positive_features.csv",
    index=False
)

print("\nSaved normal_false_positive_features.csv")
