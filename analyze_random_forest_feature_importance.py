
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("output/sensor_experiments")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

train_df = pd.read_csv(DATA_DIR / "tep_train.csv")

X_train = train_df[FEATURES]
y_train = (train_df["fault_id"] != 0).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print("\nBINARY RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 65)
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    OUTPUT_DIR / "binary_feature_importance.csv",
    index=False
)

print("\nSaved binary_feature_importance.csv")
