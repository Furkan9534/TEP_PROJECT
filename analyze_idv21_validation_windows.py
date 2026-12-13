
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

DATA_DIR = Path("data/processed")

OUTPUT_DIR = Path(
    "output/sensor_experiments/weak_idv_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_FEATURES = [f"X{i:02d}" for i in range(1, 53)]

REMOVED_FEATURES = [
    "X16", "X07", "X13", "X19", "X50",
    "X08", "X18", "X11", "X35", "X46"
]

FEATURES = [
    f for f in ALL_FEATURES
    if f not in REMOVED_FEATURES
]

THRESHOLD = 0.45
TRAIN_RATIO = 0.60
GAP_SIZE = 40
WINDOW_SIZE = 20

train_df = pd.read_csv(
    DATA_DIR / "tep_train.csv"
)

normal_df = train_df[
    train_df["fault_id"] == 0
].reset_index(drop=True)

fault_df = train_df[
    train_df["fault_id"] == 21
].reset_index(drop=True)

normal_train_end = int(len(normal_df) * TRAIN_RATIO)
fault_train_end = int(len(fault_df) * TRAIN_RATIO)

normal_train = normal_df.iloc[:normal_train_end]

fault_train = fault_df.iloc[:fault_train_end]

normal_val = normal_df.iloc[
    normal_train_end + GAP_SIZE:
].copy()

fault_val = fault_df.iloc[
    fault_train_end + GAP_SIZE:
].copy()

train_pair = pd.concat(
    [normal_train, fault_train],
    ignore_index=True
)

X_train = train_pair[FEATURES]

y_train = (
    train_pair["fault_id"] == 21
).astype(int)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

print("Training model...")
model.fit(X_train, y_train)

# ============================================================
# FAULT VALIDATION WINDOWS
# ============================================================

fault_probabilities = model.predict_proba(
    fault_val[FEATURES]
)[:, 1]

fault_predictions = (
    fault_probabilities >= THRESHOLD
).astype(int)

fault_results = []

for start in range(0, len(fault_val), WINDOW_SIZE):

    end = min(start + WINDOW_SIZE, len(fault_val))

    window_y = [
        1
    ] * (end - start)

    window_pred = fault_predictions[start:end]

    recall = recall_score(
        window_y,
        window_pred,
        zero_division=0
    )

    fault_results.append({
        "window_start": start + fault_train_end + GAP_SIZE,
        "window_end": end - 1 + fault_train_end + GAP_SIZE,
        "samples": end - start,
        "fault_recall": recall,
        "missed_faults": int(
            len(window_pred) - window_pred.sum()
        ),
        "mean_fault_probability": fault_probabilities[
            start:end
        ].mean()
    })

fault_window_df = pd.DataFrame(fault_results)

# ============================================================
# NORMAL VALIDATION WINDOWS
# ============================================================

normal_probabilities = model.predict_proba(
    normal_val[FEATURES]
)[:, 1]

normal_predictions = (
    normal_probabilities >= THRESHOLD
).astype(int)

normal_results = []

for start in range(0, len(normal_val), WINDOW_SIZE):

    end = min(start + WINDOW_SIZE, len(normal_val))

    window_pred = normal_predictions[start:end]

    normal_results.append({
        "window_start": start + normal_train_end + GAP_SIZE,
        "window_end": end - 1 + normal_train_end + GAP_SIZE,
        "samples": end - start,
        "false_positive_rate": window_pred.mean(),
        "false_positives": int(window_pred.sum()),
        "mean_fault_probability": normal_probabilities[
            start:end
        ].mean()
    })

normal_window_df = pd.DataFrame(normal_results)

# ============================================================
# SAVE
# ============================================================

fault_file = OUTPUT_DIR / "idv21_validation_fault_windows.csv"
normal_file = OUTPUT_DIR / "idv21_validation_normal_windows.csv"

fault_window_df.to_csv(fault_file, index=False)
normal_window_df.to_csv(normal_file, index=False)

print("\nFAULT VALIDATION WINDOWS")
print("=" * 90)
print(fault_window_df.round(4).to_string(index=False))

print("\nNORMAL VALIDATION WINDOWS")
print("=" * 90)
print(normal_window_df.round(4).to_string(index=False))

print("\nSaved:")
print(fault_file)
print(normal_file)
