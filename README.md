# SilvaScan

Compararea acurateței și a consumului energetic pentru detectarea tăierilor rase
(dNBR prag vs Random Forest vs U-Net) în Carpați, cu Sentinel-2.

## Echipa

Anastasia Hutanu, David Hora, Adela Karschti (UBB CS)

## Zona de studiu

TBD

## Setup

pip install -r requirements.txt
earthengine authenticate

## Structura repo

(vezi foldere)

## Date

Datele mari nu sunt în git. Link Drive: TBD

## P2 models integrated with P3 validation

Run from the repository root with the project environment activated:

```bash
python -m src.models.threshold
python -m src.models.random_forest
```

Both models now depend on `src.validation.metrics` through `src.models.common`:
P3 supplies split masks, confusion counts, metric definitions and missing-prediction
coverage. The threshold search retains its efficient precision-recall sweep;
the selected threshold's reported F1 and all validation metrics use P3's functions.
Undefined metrics follow P3's `NaN` convention. Neither script evaluates test.

Energy tracking is optional and delegates to P3's unchanged `energy.py`:

```bash
python -m src.models.threshold --measure-energy --machine-label reference-machine --repeat 1 --output-dir outputs/energy_runs/repeat_1
python -m src.models.random_forest --measure-energy --machine-label reference-machine --repeat 1 --output-dir outputs/energy_runs/repeat_1
```

Replace `reference-machine` with the agreed machine identifier. Repeat is an
experiment label, not a loop: run repeats 1 through 5 separately for the contract's
five repetitions, using a distinct output directory for each. Keep the RF seed
fixed when measuring repeat variability; seed experiments are separate.

Measured boundaries:

- Threshold: tuning (threshold selection on train) and inference. There is no
  separate training operation for this method.
- RF: tuning (candidate fits and validation), training (a separate final fit of
  the selected configuration on the same train sample), and inference.
- Data loading/preparation, RF's threshold comparison, and file export are outside
  these measurement blocks. Trackers never overlap. The final RF fit does not add
  validation samples. Confirm these measurement boundaries with P3 before formal runs.

The energy CSV is written under the selected output directory as
`energy/energy_log.csv`. A JSON field indicating tracking was requested is not proof
of a valid energy measurement: inspect P3's CSV and hardware coverage. Default runs
perform no energy measurement. `--output-dir` also controls raster/model/report
locations; running again in the same directory overwrites those artifacts.

