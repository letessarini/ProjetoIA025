import csv
from pathlib import Path

TP = 70678
FP = 178458
FN = 122467
TN = 9045237

precision = TP / (TP + FP)
recall = TP / (TP + FN)
dice = (2 * TP) / (2 * TP + FP + FN)
iou = TP / (TP + FP + FN)

output = Path("cgs_net/results/test_metrics.csv")

with open(output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "model",
        "split",
        "epoch",
        "threshold",
        "precision",
        "recall",
        "dice",
        "iou",
        "tp",
        "fp",
        "fn",
        "tn",
    ])

    writer.writerow([
        "CGS-Net",
        "test",
        8,
        0.40,
        precision,
        recall,
        dice,
        iou,
        TP,
        FP,
        FN,
        TN,
    ])

print("\nRESULTADOS CGS-NET - TESTE")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Dice:      {dice:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"\nCSV salvo em: {output}")
