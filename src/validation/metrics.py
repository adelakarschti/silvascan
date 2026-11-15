""""
metrics.py  (SilvaScan, task P3-01)

Calculeaza precizie, recall, F1, IoU si matricea de confuzie pentru clasa
"clear-cut" (1), pe un anumit split (train / val / test) definit in
config/split_blocks.csv.

Reguli din contract.yaml pe care le respecta:
  - pixelii cu eticheta 255 sunt exclusi din ORICE metrica;
  - evaluarea se face doar pe blocurile splitului cerut;
  - predictiile au 1 = clear-cut, 0 = nu, 255 = invalid.

Folosire (din radacina repo-ului):
    python src/validation/metrics.py --pred outputs/predictions/pred_threshold_42.tif --split val
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

# Aceeasi conventie ca in verify_rasters.py: fisierul sta la ROOT/<folder>/<folder>/fisier.py
ROOT_DIR = Path(__file__).resolve().parents[2]

LABELS_PATH = ROOT_DIR / "data" / "labels" / "silvascan_label_2020_2024_min05ha.tif"
SPLIT_CSV = ROOT_DIR / "config" / "split_blocks.csv"
BLOCK_PX = 200
IGNORE = 255

# ---------------------------------------------------------------------------
# 1. Masca unui split
# ---------------------------------------------------------------------------
def split_mask(shape, split, split_csv=SPLIT_CSV, block_px=BLOCK_PX):
    """Matrice booleana (height, width): True in blocurile care apartin splitului."""
    blocks = pd.read_csv(split_csv)
    blocks = blocks[blocks["split"] == split]
    if blocks.empty:
        raise ValueError(f"Niciun bloc cu split='{split}' in {split_csv}")

    mask = np.zeros(shape, dtype=bool)
    for r, c in zip(blocks["row"], blocks["col"]):
        # slicing-ul se opreste singur la marginea rasterului (blocurile de la margine sunt mai mici)
        mask[r:r + block_px, c:c + block_px] = True
    return mask


# ---------------------------------------------------------------------------
# 2. Matricea de confuzie
# ---------------------------------------------------------------------------
def confusion_counts(y_true, y_pred, region=None):
    """
    Numara TP, FP, FN, TN pentru clasa clear-cut (1).
    Exclude pixelii unde eticheta SAU predictia sunt 255, si pe cei din afara 'region'.
    Returneaza si cati pixeli cu eticheta valida au predictie invalida (255),
    ca sa observam daca o metoda nu acopera toata zona.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Forme diferite: etichete {y_true.shape} vs predictie {y_pred.shape}")
    if region is None:
        region = np.ones(y_true.shape, dtype=bool)

    label_ok = (y_true != IGNORE) & region
    valid = label_ok & (y_pred != IGNORE)

    t = y_true[valid] == 1
    p = y_pred[valid] == 1

    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    pred_invalid = int(np.sum(label_ok & (y_pred == IGNORE)))
    return tp, fp, fn, tn, pred_invalid


def _safe_div(a, b):
    return float(a / b) if b > 0 else float("nan")


def metrics_from_counts(tp, fp, fn, tn):
    """Formulele pentru clasa pozitiva (clear-cut)."""
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
        # format sklearn: [[TN, FP], [FN, TP]], randuri = real, coloane = prezis
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pixels_evaluated": tp + fp + fn + tn,
    }
# ---------------------------------------------------------------------------
# 3. Functia principala
# ---------------------------------------------------------------------------
def evaluate_arrays(y_true, y_pred, split, split_csv=SPLIT_CSV, block_px=BLOCK_PX):
    region = split_mask(y_true.shape, split, split_csv, block_px)
    tp, fp, fn, tn, pred_invalid = confusion_counts(y_true, y_pred, region)
    out = metrics_from_counts(tp, fp, fn, tn)
    out["split"] = split
    out["n_label_valid_but_pred_invalid"] = pred_invalid
    return out


def evaluate(pred_path, split, labels_path=LABELS_PATH, split_csv=SPLIT_CSV):
    """Citeste rasterele de pe disc, verifica ca sunt pe aceeasi grila, apoi calculeaza metricile."""
    import rasterio  # import tarziu, ca restul fisierului sa se poata testa fara rasterio

    with rasterio.open(labels_path) as lab, rasterio.open(pred_path) as pred:
        if lab.crs != pred.crs or lab.transform != pred.transform or lab.shape != pred.shape:
            raise ValueError("Predictia nu e pe aceeasi grila ca etichetele (CRS/transform/dimensiuni).")
        y_true = lab.read(1)
        y_pred = pred.read(1)

    return evaluate_arrays(y_true, y_pred, split, split_csv)


# ---------------------------------------------------------------------------
# 4. Linia de comanda
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Metrici clear-cut pe un split")
    ap.add_argument("--pred", required=True, help="GeoTIFF uint8 cu predictia")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--json", help="optional: salveaza rezultatul intr-un fisier JSON")
    args = ap.parse_args()

    if args.split == "test":
        print("ATENTIE: blocurile de test se folosesc O SINGURA DATA, la evaluarea finala.\n")

    res = evaluate(args.pred, args.split)

    print(f"Split: {res['split']}  |  pixeli evaluati: {res['n_pixels_evaluated']:,}")
    print(f"Precision: {res['precision']:.4f}")
    print(f"Recall:    {res['recall']:.4f}")
    print(f"F1:        {res['f1']:.4f}")
    print(f"IoU:       {res['iou']:.4f}")
    print(f"Accuracy:  {res['accuracy']:.4f}  (inselatoare: clasele sunt dezechilibrate)")
    (tn, fp), (fn, tp) = res["confusion_matrix"]
    print("\nMatrice de confuzie (rand = real, coloana = prezis)")
    print(f"              prezis 0    prezis 1")
    print(f"real 0   {tn:>12,} {fp:>11,}")
    print(f"real 1   {fn:>12,} {tp:>11,}")
    if res["n_label_valid_but_pred_invalid"] > 0:
        print(f"\nAvertisment: {res['n_label_valid_but_pred_invalid']:,} pixeli cu eticheta valida "
              f"au predictia 255 (nu sunt numarati in metrici).")

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
        print(f"\nSalvat in {args.json}")


if __name__ == "__main__":
    main()


