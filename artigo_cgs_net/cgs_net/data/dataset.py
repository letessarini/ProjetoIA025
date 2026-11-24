from pathlib import Path
import csv
import json

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset
from rasterio.windows import Window


class CGSDataset(Dataset):
    def __init__(
        self,
        mapping_csv,
        rasters_dir,
        split="train",
        detail_size=128,
        context_size=256,
        input_bands=(3, 4, 5, 6, 7, 8, 9),
        stats_path=None,
    ):
        self.rasters_dir = Path(rasters_dir)
        self.detail_size = detail_size
        self.context_size = context_size
        self.input_bands = list(input_bands)

        if stats_path is None:
            stats_path = (
                Path(__file__).resolve().parent
                / "raw_train_stats.json"
            )

        with open(stats_path) as f:
            stats = json.load(f)

        if stats["bands"] != self.input_bands:
            raise ValueError(
                "As bandas do arquivo de estatísticas "
                "não correspondem às bandas do dataset."
            )

        self.mean = np.array(
            stats["mean"], dtype=np.float32
        )[:, None, None]

        self.std = np.array(
            stats["std"], dtype=np.float32
        )[:, None, None]

        if not np.all(np.isfinite(self.mean)):
            raise ValueError("Médias inválidas.")

        if not np.all(np.isfinite(self.std)) or np.any(self.std <= 0):
            raise ValueError("Desvios-padrão inválidos.")

        self.samples = []

        with open(mapping_csv, newline="") as f:
            rows = list(csv.DictReader(f))

        for row in rows:
            if row["split"] != split:
                continue

            date = row["data"]
            base_y = int(row["y"])
            base_x = int(row["x"])

            raster_path = self.rasters_dir / f"{date}.tif"

            if not raster_path.exists():
                raise FileNotFoundError(raster_path)

            with rasterio.open(raster_path) as src:
                height, width = src.height, src.width

            for dy in (0, 128):
                for dx in (0, 128):
                    y = base_y + dy
                    x = base_x + dx

                    margin = (
                        context_size - detail_size
                    ) // 2

                    context_y = y - margin
                    context_x = x - margin

                    if (
                        context_y < 0
                        or context_x < 0
                        or context_y + context_size > height
                        or context_x + context_size > width
                    ):
                        continue

                    self.samples.append({
                        "raster": raster_path,
                        "y": y,
                        "x": x,
                        "context_y": context_y,
                        "context_x": context_x,
                        "case_id": row["case_id"],
                    })

        print(
            f"[{split}] {len(self.samples)} amostras",
            flush=True,
        )

    def __len__(self):
        return len(self.samples)

    def normalize(self, array, nodata):
        array = array.astype(np.float32, copy=True)

        invalid = ~np.isfinite(array)

        if nodata is not None:
            invalid |= array == nodata

        # Cada banda inválida é preenchida com
        # sua própria média do treinamento.
        array = np.where(
            invalid,
            self.mean,
            array,
        )

        array = (array - self.mean) / self.std

        return np.ascontiguousarray(array, dtype=np.float32)

    def __getitem__(self, index):
        sample = self.samples[index]

        with rasterio.open(sample["raster"]) as src:
            detail_window = Window(
                sample["x"],
                sample["y"],
                self.detail_size,
                self.detail_size,
            )

            context_window = Window(
                sample["context_x"],
                sample["context_y"],
                self.context_size,
                self.context_size,
            )

            detail = src.read(
                self.input_bands,
                window=detail_window,
                out_dtype="float32",
            )

            context_full = src.read(
                self.input_bands,
                window=context_window,
                out_dtype="float32",
            )

            nodata = src.nodata

            label = src.read(
                10,
                window=detail_window,
            ).astype(np.int64)

            valid = src.read(
                14,
                window=detail_window,
            )

        label[valid != 1] = 2
        label[(label != 0) & (label != 1)] = 2

        detail = self.normalize(detail, nodata)
        context_full = self.normalize(context_full, nodata)

        context = F.interpolate(
            torch.from_numpy(context_full).unsqueeze(0),
            size=(self.detail_size, self.detail_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        return {
            "detail": torch.from_numpy(detail),
            "context": context,
            "mask": torch.from_numpy(label.copy()),
        }
