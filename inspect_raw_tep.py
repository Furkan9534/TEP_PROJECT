
from pathlib import Path
import numpy as np

DATA_DIR = Path("data")

def inspect_file(filename):
    path = DATA_DIR / filename

    data = np.loadtxt(path)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("Original shape:", data.shape)

    if data.shape[0] == 52 and data.shape[1] > 52:
        data = data.T

    print("Adjusted shape:", data.shape)
    print("First 3 rows, first 5 columns:")
    print(data[:3, :5])

for i in range(22):
    inspect_file(f"d{i:02d}.dat")
