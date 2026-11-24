import csv
import json
from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]

MAPPING = ROOT / "cgs_net/data/patch_mapping.csv"
RASTERS = ROOT / "rasters"
OUTPUT = ROOT / "cgs_net/data/raw_train_stats.json"

BANDS = [3, 4, 5, 6, 7, 8, 9]

with open(MAPPING, newline="") as f:
    rows = list(csv.DictReader(f))

train_dates = sorted({
    row["data"]
    for row in rows
    if row["split"] == "train"
})

print(f"Datas de treinamento: {len(train_dates)}")

count = np.zeros(len(BANDS), dtype=np.int64)
total = np.zeros(len(BANDS), dtype=np.float64)
total_sq = np.zeros(len(BANDS), dtype=np.float64)

for i, date in enumerate(train_dates, 1):
    path = RASTERS / f"{date}.tif"

    with rasterio.open(path) as src:
        data = src.read(BANDS).astype(np.float64)
        valid = src.read(14) == 1
        nodata = src.nodata

        for channel in range(len(BANDS)):
            values = data[channel]

            mask = valid & np.isfinite(values)

            if nodata is not None:
                mask &= values != nodata

            selected = values[mask]

            if selected.size == 0:
                continue

            count[channel] += selected.size
            total[channel] += selected.sum()
            total_sq[channel] += np.square(selected).sum()

    print(f"[{i}/{len(train_dates)}] {date}", flush=True)

mean = total / np.maximum(count, 1)

variance = total_sq / np.maximum(count, 1) - mean**2
std = np.sqrt(np.maximum(variance, 0))

std = np.where(std < 1e-6, 1.0, std)

result = {
    "bands": BANDS,
    "mean": mean.tolist(),
    "std": std.tolist(),
    "count": count.tolist(),
    "source": "raw_training_rasters",
}

OUTPUT.write_text(json.dumps(result, indent=2))

print("\nESTATÍSTICAS")
for band, m, s, n in zip(BANDS, mean, std, count):
    print(
        f"Banda {band}: "
        f"mean={m:.6f}, "
        f"std={s:.6f}, "
        f"pixels={n}"
    )

print(f"\nSalvo em: {OUTPUT}")
