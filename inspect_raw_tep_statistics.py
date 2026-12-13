
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

for scenario_id in range(22):

    filename = f"d{scenario_id:02d}.dat"
    data = np.loadtxt(DATA_DIR / filename)

    if data.shape[0] == 52 and data.shape[1] > 52:
        data = data.T

    df = pd.DataFrame(data, columns=FEATURES)

    print("\n" + "=" * 65)
    print(f"SCENARIO {scenario_id} - {filename}")

    for start, end in [(0, 100), (100, 200), (200, 300), (300, 400), (400, len(df))]:

        section = df.iloc[start:end]

        print(
            f"Samples {start}-{end}: "
            f"X01 mean={section['X01'].mean():.5f}, "
            f"X01 std={section['X01'].std():.5f}, "
            f"X02 mean={section['X02'].mean():.5f}, "
            f"X02 std={section['X02'].std():.5f}"
        )

