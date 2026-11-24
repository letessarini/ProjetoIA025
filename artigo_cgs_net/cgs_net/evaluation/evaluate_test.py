import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cgs_net.data.dataset import CGSDataset
from cgs_net.models.cgs_net import CGSNet


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", device)

    dataset = CGSDataset(
        mapping_csv=ROOT / "cgs_net/data/patch_mapping.csv",
        rasters_dir=ROOT / "rasters",
        split="test",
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

    checkpoint_path = ROOT / "cgs_net/results/best_model.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint:", checkpoint_path)
    print("Época:", checkpoint["epoch"])
    print("Melhor Dice salvo:", checkpoint["best_val_dice"])

    tp = fp = fn = tn = 0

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

            prediction = (probabilities >= 0.40).long()

            valid = mask != 2

            tp += (
                (prediction == 1)
                & (mask == 1)
                & valid
            ).sum().item()

            fp += (
                (prediction == 1)
                & (mask == 0)
                & valid
            ).sum().item()

            fn += (
                (prediction == 0)
                & (mask == 1)
                & valid
            ).sum().item()

            tn += (
                (prediction == 0)
                & (mask == 0)
                & valid
            ).sum().item()

            if (i + 1) % 200 == 0:
                print(
                    f"Avaliadas {i + 1}/{len(loader)} amostras",
                    flush=True,
                )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    dice = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 0
    )

    total = tp + fp + fn + tn

    print("\n===== RESULTADOS DO TESTE - THRESHOLD 0.40 =====")
    print(f"TP: {tp:,}")
    print(f"FP: {fp:,}")
    print(f"FN: {fn:,}")
    print(f"TN: {tn:,}")

    print(f"\nPixels válidos: {total:,}")
    print(f"Pixels reais de inundação: {tp + fn:,}")
    print(f"Pixels previstos como inundação: {tp + fp:,}")

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Dice: {dice:.4f}")


if __name__ == "__main__":
    main()
