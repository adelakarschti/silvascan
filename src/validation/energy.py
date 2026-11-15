"""
energy.py  (SilvaScan, task P3-04)

Wrapper subtire peste CodeCarbon. Foloseste-l asa:

    from energy import energy

    with energy("rf_train", method="random_forest", phase="training", seed=42, repeat=1):
        rf.fit(X_train, y_train)

La iesirea din blocul `with`, o linie e adaugata in outputs/energy/energy_log.csv
(energie in kWh, durata, hardware detectat). Daca blocul da eroare, linia se scrie
oricum (cu status=error), iar eroarea se propaga mai departe.

Contract (contract.yaml):
  - phases:  training | tuning | inference  (raportate separat)
  - methods: threshold | random_forest | unet
  - repeats: 5 rulari per metoda -> medie si dispersie
  - toate metodele pe ACEEASI masina de referinta (machine_label)

Idle: pentru a vedea consumul de baza al masinii, masoara si "nimic":
    with energy("idle", phase="idle"):
        time.sleep(60)
"""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import csv
import os
import tempfile
import time

from codecarbon import EmissionsTracker

ROOT_DIR = Path(__file__).resolve().parents[2]
ENERGY_CSV = ROOT_DIR / "outputs" / "energy" / "energy_log.csv"

VALID_PHASES = {"training", "tuning", "inference", "idle"}
VALID_METHODS = {"threshold", "random_forest", "unet", None}

FIELDS = [
    "timestamp", "name", "method", "phase", "seed", "repeat", "status",
    "duration_s", "energy_kwh", "cpu_energy_kwh", "gpu_energy_kwh", "ram_energy_kwh",
    "emissions_kg", "tracking_mode", "machine_label",
    "cpu_model", "cpu_count", "gpu_model", "gpu_count", "ram_gb", "os", "python_version",
    "codecarbon_version",
]


def _get(data, attr):
    """Citeste un camp din rezultatul CodeCarbon, tolerant la diferente de versiune."""
    return getattr(data, attr, "") if data is not None else ""


@contextmanager
def energy(name, method=None, phase=None, seed=None, repeat=None,
           machine_label=None, out_csv=ENERGY_CSV, measure_power_secs=1):
    """
    Masoara energia consumata de codul din interiorul blocului `with`.

    name           : eticheta libera a masuratorii (ex. "rf_train")
    method         : threshold | random_forest | unet
    phase          : training | tuning | inference | idle
    seed, repeat   : pentru cele 5 repetari din contract
    machine_label  : numele masinii de referinta; implicit variabila de mediu SILVASCAN_MACHINE
    measure_power_secs : cat de des citeste puterea (1 s; valoarea implicita CodeCarbon e 15 s,
                         prea rara pentru pasi de cateva secunde, cum e pragul dNBR)
    """
    if phase not in VALID_PHASES:
        raise ValueError(f"phase trebuie sa fie una din {sorted(VALID_PHASES)}, nu {phase!r}")
    if method not in VALID_METHODS:
        raise ValueError(f"method trebuie sa fie una din {sorted(m for m in VALID_METHODS if m)}, nu {method!r}")

    machine_label = machine_label or os.environ.get("SILVASCAN_MACHINE", "UNSET")
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # fisierul brut CodeCarbon il punem in tmp: nu vrem sa umplem repo-ul cu emissions.csv
    tmp_dir = tempfile.mkdtemp(prefix="codecarbon_")
    tracker = EmissionsTracker(
        project_name=name,
        output_dir=tmp_dir,
        measure_power_secs=measure_power_secs,
        log_level=os.environ.get("SILVASCAN_CC_LOG", "error"),
        save_to_file=False,
    )

    status = "ok"
    t0 = time.perf_counter()
    tracker.start()
    try:
        yield tracker
    except BaseException:
        status = "error"
        raise
    finally:
        wall = time.perf_counter() - t0
        emissions_kg = tracker.stop()
        d = getattr(tracker, "final_emissions_data", None)

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "name": name, "method": method or "", "phase": phase or "",
            "seed": "" if seed is None else seed,
            "repeat": "" if repeat is None else repeat,
            "status": status,
            "duration_s": round(_get(d, "duration") or wall, 3),
            "energy_kwh": _get(d, "energy_consumed"),
            "cpu_energy_kwh": _get(d, "cpu_energy"),
            "gpu_energy_kwh": _get(d, "gpu_energy"),
            "ram_energy_kwh": _get(d, "ram_energy"),
            "emissions_kg": emissions_kg if emissions_kg is not None else _get(d, "emissions"),
            "tracking_mode": _get(d, "tracking_mode"),
            "machine_label": machine_label,
            "cpu_model": _get(d, "cpu_model"), "cpu_count": _get(d, "cpu_count"),
            "gpu_model": _get(d, "gpu_model"), "gpu_count": _get(d, "gpu_count"),
            "ram_gb": _get(d, "ram_total_size"),
            "os": _get(d, "os"), "python_version": _get(d, "python_version"),
            "codecarbon_version": _get(d, "codecarbon_version"),
        }
        new_file = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)