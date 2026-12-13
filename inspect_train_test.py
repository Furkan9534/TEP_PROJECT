
import pandas as pd
from pathlib import Path

files = [
    "data/processed/tep_train.csv",
    "data/processed/tep_test.csv"
]

for file in files:
    path = Path(file)

    print("\n" + "=" * 60)
    print("FILE:", file)
    print("=" * 60)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)

    print("\nFault distribution:")
    print(df.groupby(["fault_id", "condition"]).size().to_string())

    print("\nMissing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

    print("\nUnique fault IDs:")
    print(sorted(df["fault_id"].unique()))

    print("\nUnique scenarios:")
    print(df["scenario_id"].nunique())
