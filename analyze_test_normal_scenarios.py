
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")

FEATURES = [f"X{i:02d}" for i in range(1, 53)]

def load_file(filename):
    data = np.loadtxt(DATA_DIR / filename)

    if data.shape[0] == 52 and data.shape[1] > 52:
        data = data.T

    return pd.DataFrame(data, columns=FEATURES)


normal_train = load_file("d00.dat")

normal_mean = normal_train.mean()
normal_std = normal_train.std().replace(0, 1)

results = []

for scenario_id in range(22):

    filename = f"d{scenario_id:02d}_te.dat"
    test_data = load_file(filename)

    # First 160 samples are labeled normal in the TEP test protocol
    normal_test = test_data.iloc[:160]

    distance = (
        (normal_test.mean() - normal_mean) / normal_std
    ).abs().mean()

    results.append({
        "scenario_id": scenario_id,
        "normal_samples": len(normal_test),
        "normal_distance": distance
    })

result_df = pd.DataFrame(results)

print("\nTEST NORMAL SCENARIO COMPARISON")
print("=" * 65)
print(
    result_df.sort_values("normal_distance").to_string(index=False)
)

output_dir = Path("output/sensor_experiments")
output_dir.mkdir(parents=True, exist_ok=True)

result_df.to_csv(
    output_dir / "test_normal_scenario_comparison.csv",
    index=False
)

print("\nSaved test_normal_scenario_comparison.csv")
