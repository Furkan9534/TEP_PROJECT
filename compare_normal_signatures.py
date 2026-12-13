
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


normal = load_file("d00.dat")

normal_mean = normal.mean()
normal_std = normal.std().replace(0, 1)

results = []

for scenario_id in range(1, 22):

    filename = f"d{scenario_id:02d}.dat"
    fault_data = load_file(filename)

    # Compare first 100 samples with normal training data
    first_100 = fault_data.iloc[:100]

    # Standardized mean distance across all 52 variables
    distance = (
        (first_100.mean() - normal_mean) / normal_std
    ).abs().mean()

    # Compare later samples
    last_100 = fault_data.iloc[-100:]

    later_distance = (
        (last_100.mean() - normal_mean) / normal_std
    ).abs().mean()

    results.append({
        "scenario_id": scenario_id,
        "first_100_distance": distance,
        "last_100_distance": later_distance
    })

result_df = pd.DataFrame(results)

print("\nNORMAL SIGNATURE COMPARISON")
print("=" * 65)
print(result_df.to_string(index=False))

result_df.to_csv(
    "output/sensor_experiments/normal_signature_comparison.csv",
    index=False
)

print("\nSaved normal_signature_comparison.csv")
