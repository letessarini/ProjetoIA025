import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cgs_net.data.dataset import CGSDataset
from cgs_net.models.cgs_net import CGSNet
from cgs_net.training.losses import FocalDiceLoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_dice(logits, target):
    prediction = logits.argmax(dim=1)
    valid = target != 2

    predicted_flood = (prediction == 1) & valid
    actual_flood = (target == 1) & valid

    intersection = (predicted_flood & actual_flood).sum().item()

    denominator = (
        predicted_flood.sum().item()
        + actual_flood.sum().item()
    )

    return intersection, denominator


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    accumulation_steps=4,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_intersection = 0
    total_denominator = 0

    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        detail = batch["detail"].to(
            device, non_blocking=True
        )
        context = batch["context"].to(
            device, non_blocking=True
        )
        mask = batch["mask"].to(
            device, non_blocking=True
        )

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                output = model(detail, context)
                loss = criterion(output, mask)

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    f"Loss inválida no batch {step + 1}: "
                    f"{loss.item()}"
                )

            if training:
                # Corrige também o último grupo incompleto
                group_start = (
                    step // accumulation_steps
                ) * accumulation_steps

                group_size = min(
                    accumulation_steps,
                    len(loader) - group_start,
                )

                scaler.scale(
                    loss / group_size
                ).backward()

                should_step = (
                    (step + 1) % accumulation_steps == 0
                    or step + 1 == len(loader)
                )

                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

        intersection, denominator = calculate_dice(
            output.detach(),
            mask,
        )

        total_intersection += intersection
        total_denominator += denominator

        if (step + 1) % 200 == 0:
            print(
                f"  Batch {step + 1}/{len(loader)}",
                flush=True,
            )

    average_loss = total_loss / len(loader)

    dice = (
        2 * total_intersection / total_denominator
        if total_denominator > 0
        else 1.0
    )

    return average_loss, dice


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Quantidade de épocas a executar nesta chamada",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--accumulation",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continuar a partir do último checkpoint",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs deve ser maior que zero")

    if args.accumulation < 1:
        parser.error("--accumulation deve ser maior que zero")

    set_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", device, flush=True)

    train_dataset = CGSDataset(
        mapping_csv=ROOT / "cgs_net/data/patch_mapping.csv",
        rasters_dir=ROOT / "rasters",
        split="train",
    )

    val_dataset = CGSDataset(
        mapping_csv=ROOT / "cgs_net/data/patch_mapping.csv",
        rasters_dir=ROOT / "rasters",
        split="val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = CGSNet(
        in_channels=7,
        num_classes=2,
    ).to(device)

    criterion = FocalDiceLoss(
        focal_weight=0.50,
        dice_weight=0.50,
        ignore_index=2,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    output_dir = ROOT / "cgs_net/results"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = output_dir / "training_history.csv"
    best_path = output_dir / "best_model.pth"
    last_path = output_dir / "last_model.pth"

    best_dice = -1.0
    start_epoch = 1

    # =========================================
    # RETOMAR TREINAMENTO
    # =========================================

    if args.resume:
        # Compatibilidade com o checkpoint antigo,
        # que só salvava best_model.pth.
        checkpoint_path = (
            last_path if last_path.exists() else best_path
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "Nenhum checkpoint encontrado para --resume"
            )

        print(
            f"Carregando checkpoint: {checkpoint_path}",
            flush=True,
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        start_epoch = checkpoint["epoch"] + 1

        best_dice = checkpoint.get(
            "best_val_dice",
            -1.0,
        )

        print(
            f"Retomando da época {start_epoch}",
            flush=True,
        )

        print(
            f"Melhor Dice anterior: {best_dice:.4f}",
            flush=True,
        )

    # =========================================
    # HISTÓRICO
    # =========================================

    if args.resume:
        if not history_path.exists():
            raise FileNotFoundError(
                "training_history.csv não encontrado. "
                "Histórico anterior deve ser preservado."
            )
    else:
        with open(
            history_path,
            "w",
            newline="",
        ) as file:
            writer = csv.writer(file)

            writer.writerow([
                "epoch",
                "train_loss",
                "train_dice",
                "val_loss",
                "val_dice",
            ])

    final_epoch = start_epoch + args.epochs - 1

    print(
        f"\nTreinando da época {start_epoch} "
        f"até a época {final_epoch}",
        flush=True,
    )

    # =========================================
    # TREINAMENTO
    # =========================================

    for epoch in range(
        start_epoch,
        final_epoch + 1,
    ):
        print(
            f"\nEpoch {epoch}/{final_epoch}",
            flush=True,
        )

        train_loss, train_dice = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            accumulation_steps=args.accumulation,
        )

        val_loss, val_dice = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Dice: {train_dice:.4f}",
            flush=True,
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f}",
            flush=True,
        )

        # =====================================
        # SALVAR MELHOR MODELO
        # =====================================

        if val_dice > best_dice:
            best_dice = val_dice

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_dice": best_dice,
            }, best_path)

            print(
                f"Melhor modelo salvo! "
                f"Dice={best_dice:.4f}",
                flush=True,
            )

        # =====================================
        # SALVAR ÚLTIMA ÉPOCA
        # =====================================

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_dice": best_dice,
        }, last_path)

        # =====================================
        # REGISTRAR HISTÓRICO
        # =====================================

        with open(
            history_path,
            "a",
            newline="",
        ) as file:
            writer = csv.writer(file)

            writer.writerow([
                epoch,
                train_loss,
                train_dice,
                val_loss,
                val_dice,
            ])

        print(
            f"Época {epoch} finalizada.",
            flush=True,
        )

    print("\nTreinamento finalizado!")
    print(f"Melhor Dice: {best_dice:.4f}")
    print(f"Melhor modelo: {best_path}")
    print(f"Último modelo: {last_path}")
    print(f"Histórico: {history_path}")


if __name__ == "__main__":
    main()
