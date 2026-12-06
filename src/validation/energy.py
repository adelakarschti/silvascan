"""
energy.py  (SilvaScan, task P3-04)

Thin wrapper around CodeCarbon (the legacy energy backend; the paper's energy
figures come from macOS powermetrics, see src/validation/power_metrics.py).
Use it like this:

    from src.validation.energy import energy

    with energy("rf_train", method="random_forest", phase="training", seed=42, repeat=1):
        rf.fit(X_train, y_train)

When the `with` block ends, one row is appended to outputs/energy/energy_log.csv
(energy in kWh, duration, detected hardware). If the block raises an error, the row
is still written (with status=error) and the error is raised again.

Contract (contract.yaml):
  - phases:  training | tuning | inference  (reported separately)
  - methods: threshold | random_forest | unet
  - repeats: 5 runs per method -> mean and spread
  - all methods on the SAME reference machine (machine_label)

Idle: to see the baseline consumption of the machine, also measure "nothing":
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
    """Reads one field of the CodeCarbon result, tolerant of version differences."""
    return getattr(data, attr, "") if data is not None else ""


@contextmanager
def energy(name, method=None, phase=None, seed=None, repeat=None,
           machine_label=None, out_csv=ENERGY_CSV, measure_power_secs=1):
    """
    Measures the energy used by the code inside the `with` block.

    name           : free label of the measurement (e.g. "rf_train")
    method         : threshold | random_forest | unet
    phase          : training | tuning | inference | idle
    seed, repeat   : for the 5 repeats of the contract
    machine_label  : name of the reference machine; defaults to the SILVASCAN_MACHINE environment variable
    measure_power_secs : how often power is read (1 s; the CodeCarbon default of 15 s is
                         too coarse for steps of a few seconds, such as the dNBR threshold)
    """
    if phase not in VALID_PHASES:
        raise ValueError(f"phase must be one of {sorted(VALID_PHASES)}, not {phase!r}")
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {sorted(m for m in VALID_METHODS if m)}, not {method!r}")

    machine_label = machine_label or os.environ.get("SILVASCAN_MACHINE", "UNSET")
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # the raw CodeCarbon file goes to a temporary folder, so the repository does not fill up with emissions.csv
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