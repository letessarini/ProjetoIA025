import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cgs_net.data.dataset import CGSDataset
from cgs_net.models.cgs_net import CGSNet


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = CGSDataset(
    mapping_csv=ROOT / "cgs_net/data/patch_mapping.csv",
    rasters_dir=ROOT / "rasters",
    split="val",
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=2,
)

model = CGSNet(
    in_channels=7,
    num_classes=2,
).to(device)

checkpoint = torch.load(
    ROOT / "cgs_net/results/best_model.pth",
    map_location=device,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

counts = {
    t: {"tp": 0, "fp": 0, "fn": 0}
    for t in thresholds
}

with torch.inference_mode():
    for i, batch in enumerate(loader):
        detail = batch["detail"].to(device)
        context = batch["context"].to(device)
        mask = batch["mask"].to(device)

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            output = model(detail, context)

        probabilities = torch.softmax(
            output.float(), dim=1
        )[:, 1]

        valid = mask != 2
        actual = (mask == 1) & valid

        for threshold in thresholds:
            predicted = (
                (probabilities >= threshold) & valid
            )

            counts[threshold]["tp"] += (
                predicted & actual
            ).sum().item()

            counts[threshold]["fp"] += (
                predicted & (mask == 0)
            ).sum().item()

            counts[threshold]["fn"] += (
                (~predicted) & actual
            ).sum().item()

        if (i + 1) % 200 == 0:
            print(
                f"Avaliadas {i + 1}/{len(loader)}",
                flush=True,
            )

print("\nTHRESHOLD | PRECISION | RECALL | DICE")
print("-" * 43)

best_threshold = None
best_dice = -1

for threshold, values in counts.items():
    tp = values["tp"]
    fp = values["fp"]
    fn = values["fn"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0

    print(
        f"{threshold:9.2f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{dice:.4f}"
    )

    if dice > best_dice:
        best_dice = dice
        best_threshold = threshold

print(
    f"\nMelhor threshold na validação: "
    f"{best_threshold:.2f}"
)
print(f"Melhor Dice: {best_dice:.4f}")
