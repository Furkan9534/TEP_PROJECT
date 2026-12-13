
import pandas as pd

train = pd.read_csv("data/processed/tep_train.csv")
test = pd.read_csv("data/processed/tep_test.csv")

features = [f"X{i:02d}" for i in range(1, 53)]

# Compare complete sensor measurement rows
train_rows = set(map(tuple, train[features].to_numpy()))
test_rows = set(map(tuple, test[features].to_numpy()))

overlap = train_rows.intersection(test_rows)

print("=" * 60)
print("TRAIN / TEST DATA LEAKAGE CHECK")
print("=" * 60)

print("Train unique sensor rows:", len(train_rows))
print("Test unique sensor rows:", len(test_rows))
print("Exact overlapping sensor rows:", len(overlap))

print("\nTRAIN SCENARIO DISTRIBUTION")
print(train.groupby(["scenario_id", "fault_id"]).size().to_string())

print("\nTEST SCENARIO DISTRIBUTION")
print(test.groupby(["scenario_id", "fault_id"]).size().to_string())

print("\nFEATURE DATA TYPES")
print(train[features].dtypes.value_counts())

print("\nINFINITE VALUES")
print("Train:", (~train[features].apply(
    lambda col: col.abs() != float("inf")
)).sum().sum())

print("Test:", (~test[features].apply(
    lambda col: col.abs() != float("inf")
)).sum().sum())
