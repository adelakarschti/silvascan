"""Alege pragul dNBR pe train și exportă predicția pe grila comună.

Rulare din rădăcina proiectului: python -m src.models.threshold
"""
import json

import numpy as np
from sklearn.metrics import precision_recall_curve

from .common import (
    BAND_NAMES, IGNORE, ROOT, SPLIT_CODES,
    load_data, save_prediction, split_raster, valid_mask,
)


def choose_threshold(dnbr, labels):
    """Maximizează F1 pentru clasa 1; la egalitate alege pragul cel mai mic."""
    if dnbr.size == 0 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Train trebuie să conțină pixeli din ambele clase: 0 și 1.")
    if not np.isfinite(dnbr).all():
        raise ValueError("Valorile dNBR de antrenare trebuie să fie finite.")

    # Pragurile sunt valorile distincte din train, în ordine crescătoare.
    precision, recall, thresholds = precision_recall_curve(labels, dnbr)
    # Ultimul punct al curbei nu are un prag asociat.
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def main():
    X, y, profile = load_data()
    if not np.isin(y, [0, 1, IGNORE]).all():
        raise ValueError("Etichetele trebuie să fie 0, 1 sau 255.")
    valid = valid_mask(X, y)
    split = split_raster(y.shape)
    train = valid & (split == SPLIT_CODES["train"])
    dnbr = X[:, :, BAND_NAMES.index("dNBR")]

    threshold, train_f1 = choose_threshold(dnbr[train], y[train])

    # Inferență pe toți pixelii eligibili, inclusiv în afara blocurilor train.
    # Etichetele sunt folosite aici numai pentru masca de eligibilitate.
    prediction = np.full(y.shape, IGNORE, dtype="uint8")
    prediction[valid] = (dnbr[valid] >= threshold).astype("uint8")
    prediction_path = ROOT / "outputs/predictions/pred_threshold_42.tif"
    save_prediction(prediction, profile, prediction_path)

    # 42 identifică split-ul existent; metoda pragului este deterministă.
    metadata = {
        "method": "threshold", "split_seed": 42,
        "band": "dNBR", "rule": "dNBR >= threshold",
        "threshold": threshold,
        "selection_split": "train", "selection_metric": "F1_class_1",
        "candidate_thresholds": "all distinct train dNBR values",
        "tie_break": "lowest threshold",
        "train_f1_for_selection_only": train_f1,
        "train_pixels": int(train.sum()),
        "train_positive_pixels": int((y[train] == 1).sum()),
        "prediction_mask": "all features finite and label in {0, 1}",
        "test_evaluated": False,
    }
    metadata_path = ROOT / "outputs/models/threshold_42.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prag dNBR: {threshold:.8f}")
    print(f"F1 pe train (folosit la alegere, nu evaluare independentă): {train_f1:.4f}")
    print(f"Predicție: {prediction_path}")
    print(f"Configurație: {metadata_path}")
    print("Nu au fost calculate metrici pe test.")


if __name__ == "__main__":
    main()
