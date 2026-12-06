# SilvaScan

**How much energy does a better clear-cut map cost? Threshold, Random Forest and
U-Net on Sentinel-2 data from the Romanian Carpathians**

Code, data description and results for the SilvaScan paper
(Satellite Data Processing Masterclass 2026, Ideathon, Scientific Research track).
Team: Anastasia Hutanu, David Hora, Adela Karschti (Babeș-Bolyai University, Computer Science).

We map clear-cuts between summer 2019 and summer 2024 in a ~20 x 20 km area of the
Romanian Carpathians with three methods of increasing complexity: a dNBR threshold,
a Random Forest (RF) and a U-Net. All three are trained on Hansen Global Forest
Change labels, checked against 300 manually labelled points, and the CPU and GPU
energy of every step (tuning, training, inference) is measured on one laptop.

## Main results

| Method | F1 vs manual reference (300 points) | One-off energy (tuning + training), Wh | Inference, Wh per km² of forest |
|---|---|---|---|
| Threshold (dNBR) | 0.355 | 0.0003 | 4.6e-8 |
| Random Forest | 0.423 | 0.215 | 1.0e-4 |
| U-Net | 0.529 | 0.498 | 6.2e-6 |

F1 of RF and U-Net: mean of five seeds. Energy: system CPU + GPU energy measured
with macOS `powermetrics` on an Apple M2 Max, in repeated runs with seed 42 (see
[Energy comparison](#energy-comparison-including-model-selection)).

- U-Net is more accurate than the threshold: paired F1 difference +0.17
  (95% bootstrap interval +0.09 to +0.28). With 300 points the differences
  RF - threshold and U-Net - RF are not significant.
- The Hansen labels themselves reach F1 0.58 against the manual reference.
- The threshold is the cheapest method at every scale. U-Net costs about twice as
  much as RF in the study area (its tuning), but its inference is about 16 times
  cheaper per km², so above about 3 000 km² of forest per map U-Net costs less in total.

Details: [Accuracy against the manual reference](#accuracy-against-the-manual-reference)
and [Energy table and scenarios](#energy-table-and-scenarios-p3-09).

## Data sources

| Data | Source | Used for |
|---|---|---|
| Sentinel-2 L2A | `COPERNICUS/S2_SR_HARMONIZED` in Google Earth Engine, masked with Cloud Score+ (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`) | 17 feature bands, summer 2019 and summer 2024 |
| Hansen Global Forest Change v1.12 | `UMD/hansen/global_forest_change_2024_v1_12` in Google Earth Engine | training labels (loss 2020-2024) |
| Manual reference | 300 stratified points split between two annotators (60 labelled by both), on dated high-resolution imagery (Google Earth Pro, Esri World Imagery Wayback, ANCPI orthophotos), see `docs/labeling_protocol.md` | accuracy assessment |
| Country outlines | Natural Earth 1:50m admin-0 countries, v5.1.1 (`data/aoi/countries_ne50m.geojson`) | locator map in Figure 1 |
| Forest area of Romania and the EU-27 | European Parliament fact sheet [The European Union and forests](https://www.europarl.europa.eu/factsheets/en/sheet/105/the-european-union-and-forests) (2020, Eurostat) | energy scenarios |

The two rasters are exported by `earth_engine/silvascan_export.js` (run in the
Earth Engine Code Editor). They are too large for git; download them from the
[project Drive folder](https://drive.google.com/drive/folders/1JjetIHvXB9cnrASRDTAsK4-a1Pq_ajMS?usp=sharing)
and place them at:

```
data/raw/silvascan_features_2019_2024.tif        17 bands, float32
data/labels/silvascan_label_2020_2024_min05ha.tif 0 stable forest, 1 clear-cut, 255 ignored
```

The 11 prediction maps used in the paper (`*.tif`) are not in git either. They
are in the same Drive folder, under `silvascan_predictions/predictions_export/`
(one subfolder per method: `threshold`, `random_forest`, `unet`). Download
`predictions_export` and copy each map to the path listed in
`outputs/comparison_fixedseed_20261201_192448_387691/per_model.csv`:

```bash
EXPORT=~/Downloads/predictions_export   # where you saved the downloaded folder
tail -n +2 outputs/comparison_fixedseed_20261201_192448_387691/per_model.csv | tr -d '\r' | cut -d, -f1,3 |
while IFS=, read -r method dest; do mkdir -p "$(dirname "$dest")"; cp "$EXPORT/$method/$(basename "$dest")" "$dest"; done
```

`assess_accuracy` checks the SHA-256 of every map before using it. The trained
models (`*.joblib`, `*.pt`) are neither in git nor on Drive; the maps are enough
to reproduce the paper's results.

## Setup

Python 3.13. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/data/verify_rasters.py      # checks the two rasters against config/contract.yaml
.venv/bin/python -m unittest discover -s tests   # unit tests
```

`earthengine authenticate` is needed only to export the rasters again.
The energy runs need macOS on Apple silicon: `powermetrics` runs through `sudo`,
so start them from a Terminal after `sudo -v`.

## Reproduce the paper

These commands need only the two rasters and the prediction maps. Each writes a
new folder; the folder used in the paper is the one in the last column, already in git.

| Paper item | Command | Result in the paper |
|---|---|---|
| Figure 1, study area | `.venv/bin/python -m src.figures.study_area` | `paper/figures/fig_study_area.pdf` |
| Figure 2, before/after example | `.venv/bin/python -m src.figures.before_after` | `paper/figures/fig_before_after.pdf` |
| Energy per phase, F1 vs Hansen labels (test blocks) | `.venv/bin/python scripts/update_unet_energy_comparison.py` | `outputs/comparison_fixedseed_20261201_192448_387691/` |
| Accuracy vs manual reference, paired F1 differences | `.venv/bin/python -m src.validation.assess_accuracy` | `outputs/accuracy_assessment_20261203_204438_255994/` |
| Energy table and area scenarios | `.venv/bin/python -m src.validation.energy_scenarios` | `outputs/energy_scenarios_20261203_211540_878055/` |

## Full pipeline

How the results above were produced, in order. Each step is described in detail
further down.

1. **Rasters:** run `earth_engine/silvascan_export.js` in Earth Engine, download
   the two GeoTIFFs, check them with `src/data/verify_rasters.py`.
2. **Split:** `src/data/make_split.py` assigns 2 x 2 km blocks to train / val / test
   (`config/split_blocks.csv`).
3. **U-Net patches:** `src/data/make_patches.py`.
4. **Threshold and RF (seed 42), five energy repeats:**
   `scripts/measure_simple_models.py --method threshold`, then `--method random_forest`.
5. **RF seeds 43-46:** `python -m src.models.final_rf --measure-energy`.
6. **U-Net tuning, four trials on the validation blocks:**
   `python -m src.models.tune_unet` (5 or 15 epochs, learning rate 0.001 or 0.0003,
   16 or 32 base channels; folders `outputs/unet_tuning_trial0{1,2,3,4}_seed42`).
7. **Final U-Net, seeds 42-46, and five energy repeats of seed 42:**
   `python -m src.models.final_unet --device mps --measure-energy`, and the same with
   `--seeds 42 --energy-repeats 5`.
8. **Test evaluation against the Hansen labels and energy comparison:**
   `scripts/evaluate_final_test.py`, `scripts/compare_results.py`,
   `scripts/update_rf_seed_comparison.py`, `scripts/update_unet_energy_comparison.py`.
   These scripts read frozen output folders named inside them.
9. **Manual reference:** `python -m src.validation.sample_points` draws the 300
   stratified points (`docs/sampling_design.md`); two annotators label them
   (`docs/labeling_protocol.md`, `config/validation_labels_*.csv`).
10. **Accuracy, energy scenarios and figures:** the commands in
    [Reproduce the paper](#reproduce-the-paper).

## Repository structure

```
config/          grid contract, block split, validation points, strata and labels
data/aoi/        study-area polygon, country outlines for Figure 1
data/raw/        Sentinel-2 feature raster (not in git)
data/labels/     Hansen label raster (not in git)
data/processed/  U-Net patches (not in git)
docs/            sampling design and labelling protocol of the manual reference
earth_engine/    Earth Engine export script
paper/figures/   figures of the paper (PDF and PNG)
scripts/         energy measurement runs and the test / energy comparison
src/data/        raster check, block split, patches, augmentation
src/models/      threshold, Random Forest, U-Net (training, tuning, final runs)
src/validation/  metrics, energy measurement, point sampling, accuracy assessment, scenarios
src/figures/     scripts for the paper figures
tests/           unit tests
outputs/         reports, metrics and energy logs of every run (maps and models not in git)
```

## Study area

A ~20 x 20 km bounding box in the Carpathians
(lon 25.00-25.26, lat 47.20-47.38; see `data/aoi/silvascan_t01.geojson`).
All rasters share one grid: EPSG:32635 (UTM 35N), 10 m resolution, 2015 x 2049 px.
The full grid definition is in `config/contract.yaml`.

## Data and labels

| Item               | Definition                                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------------------------ |
| Imagery            | Sentinel-2 L2A (harmonized), summer median composites (1 Jun - 15 Sep), Cloud Score+ cloud masking (cs_cdf >= 0.6) |
| "Before" / "after" | Summer 2019 / summer 2024                                                                                          |
| Features           | 17 bands: B2, B3, B4, B8, B11, B12, NBR, NDVI (before), the same 8 (after), dNBR                                   |
| Labels             | Hansen Global Forest Change v1.12, loss years 2020-2024, tree cover 2000 >= 30%                                    |
| Clear-cut          | 8-connected loss patch >= 0.5 ha (counted on the native Hansen grid)                                               |
| Label codes        | `0` stable forest, `1` clear-cut, `255` ignored (outside AOI, non-forest, old loss, small patches)                 |

Clear-cuts are rare (~3% of labelled pixels), so F1 is used instead of accuracy.

## Train / validation / test split

The area is divided into 200 x 200 px blocks (2 x 2 km). Whole blocks are assigned to
train / val / test (60 / 20 / 20, seed 42, stratified by clear-cut count). Only full
blocks with at least 20% labelled pixels (0 or 1) are assigned: 95 blocks, of which
57 train, 18 val and 20 test. The assignment is stored in `config/split_blocks.csv`
(`config/split_blocks.geojson` can be opened in QGIS).

Rules:

- The threshold is chosen on train, hyperparameters on val, and the test set is used once at the end.
- Pixels labelled `255` are excluded from training and from all metrics.
- No patch or prediction window crosses a block border (no spatial leakage).

## U-Net patches

The U-Net is trained on small image crops (patches) cut inside the train and val blocks.

```bash
python src/data/make_patches.py                       # default: 128 px patches, stride 36
python src/data/make_patches.py --patch 64 --stride 34  # fallback
```

| Parameter               | Value                                                                   |
| ----------------------- | ----------------------------------------------------------------------- |
| Patch size              | 128 x 128 px (1.28 x 1.28 km)                                           |
| Stride                  | 36 px (patch positions 0, 36, 72 inside a block -> 9 patches per block) |
| Minimum labelled pixels | 50% of a patch                                                          |
| Splits generated        | train and val only                                                      |

Output in `data/processed/patches_p128_s36/`:

- `X_{train,val}.npy` - float32, shape `N x 17 x 128 x 128` (raw feature values)
- `y_{train,val}.npy` - uint8, shape `N x 128 x 128` (labels `0` / `1` / `255`)
- `meta_{train,val}.csv` - source block, position, class counts, `has_clear` flag
- `norm_stats.json` - per-band mean/std, computed from train blocks only
- `params.json` - parameters used

Current result: train 372 patches (262 with clear-cut), val 153 patches (93 with clear-cut).
Missing feature values are preserved as NaN in the raw patches and replaced with
zero only after normalization in the P2 loader.

Notes:

- There is no class balancing: every train patch is used once per epoch, in shuffled order, so
  clear-cuts stay a small share of the labelled pixels (3.3% in the train patches; "262 with clear-cut"
  counts patches with at least one clear-cut pixel). The loss, 0.5 binary cross-entropy + 0.5 soft Dice
  on the clear-cut class, keeps the rare class from being ignored (`src/models/unet_loss.py`).
  The Random Forest, in contrast, is trained on a balanced sample (equal pixels of both classes).
- Augmentation (flips, 90-degree rotations) is applied to train patches only, at training time.
- There are no test patches. The test set is evaluated by sliding-window prediction over the test blocks,
  stitched back together, with pixel-level F1.

## Paper figures

```bash
.venv/bin/python -m src.figures.study_area
.venv/bin/python -m src.figures.before_after
```

Both write a PDF (for LaTeX) and a 300 dpi PNG to `paper/figures/`.

- `fig_study_area`: (a) Sentinel-2 true colour, summer 2024, with a locator map
  of Romania and the window of the before/after figure; (b) the label map
  (stable forest, clear-cut 2020-2024, excluded), the train / val / test blocks
  and the 300 validation points.
- `fig_before_after`: one 1.5 x 1.5 km window of the test blocks: Sentinel-2 in
  summer 2019 and 2024, the Hansen labels, and the threshold, RF and U-Net maps
  (seed 42). The window is not picked by eye: it is the 150 x 150 px window fully
  inside the test blocks with the most Hansen clear-cut pixels, so it shows an
  easy case, not typical errors.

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

Energy tracking is optional. With the default `--energy-backend codecarbon` it uses
the legacy CodeCarbon wrapper `src/validation/energy.py`:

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
  validation samples. The powermetrics campaign below uses the same boundaries.

The energy CSV is written under the selected output directory as
`energy/energy_log.csv`. A JSON field indicating tracking was requested is not proof
of a valid energy measurement: inspect P3's CSV and hardware coverage. Default runs
perform no energy measurement. `--output-dir` also controls raster/model/report
locations; running again in the same directory overwrites those artifacts.

## Current CPU/GPU energy campaign: powermetrics

The selected source in the contract is now macOS `powermetrics`. The older
CodeCarbon commands above remain available but are a different measurement
method; do not merge their totals with this campaign. Run from a normal Mac
Terminal with the project environment (Python itself must not run under sudo):

```bash
sudo -v
.venv/bin/python scripts/measure_simple_models.py --method threshold
# After inspecting threshold results:
.venv/bin/python scripts/measure_simple_models.py --method random_forest
```

Each command uses five repetitions, seed 42, and a fresh timestamped directory
under `outputs/powermetrics_*`. RF uses two workers and the existing three
candidate configurations. `--method both` runs all threshold repetitions first,
then all RF repetitions. The launcher may renew sudo authorization in Terminal.
Only the sampler and the command that stops that specific sampler use sudo.

`all_measurements.csv` contains separate `cpu_energy_wh` and `gpu_energy_wh`
for every phase and repeat, plus separate `cpu_wh_per_execution` and
`gpu_wh_per_execution`. Raw sampler text, timestamped samples, phase JSON,
model outputs, and run logs are retained. These are system-wide macOS power
estimates, not process-isolated measurements and not whole-laptop electricity.
No RAM estimate is added and no idle baseline is subtracted. Background GPU
energy during CPU methods is retained as system activity, not attributed to RF
or threshold. Keep other applications quiet and power/thermal conditions stable.

Threshold phases are repeated in batches of at least 10 seconds. The batch
energy is divided by completed executions; this measures repeated in-memory
operations, not cold-start latency. The five independent batches are distinct
from executions inside each batch. Threshold has tuning and inference only;
RF has tuning (including validation), a separate final training fit, and
inference. Data loading and output file saving remain outside measured phases.
Inference covers the same eligible finite-feature, label-0/1 pixels in both
models; test metrics are not computed.

Sampling uses one-second intervals. A complete CPU/GPU sample is required
before the phase starts and a sample covering its end is collected afterward.
Header receipt times approximate interval ends; boundary energy is prorated
assuming constant power within the sample. The saved `coverage_fraction` must
be at least 0.95; missing GPU values are errors, never silently filled with zero.
Check `status=ok` and coverage before using a row. The monitor itself and other
system processes contribute to system-wide power. No claim of external meter
calibration is made.

## U-Net input normalization (P2)

`src.models.unet_data.UNetPatchDataset('train')` (or `'val'`) loads P1's
saved patches and train-only statistics. Each item contains `image` (17,H,W),
`target` (1,H,W), and a boolean `valid_mask` (1,H,W). Both Dice and BCE in `MaskedDiceBCELoss` use this mask.

P1 exports raw patches with missing values preserved as NaN (including masked
source values and infinities). P2 uses these locations directly: finite values
are standardized, and missing entries are set to zero afterward. Genuine zeros
are standardized normally. Pixels with any missing band or label 255 are excluded
from the loss mask. Finite features with label 255 remain as image context.
Loading patches no longer reads the original feature GeoTIFF.

`params.json` identifies this format with `format_version: 2` and
`missing_values: "nan"`. Old zero-filled exports are rejected: regenerate them
with `python src/data/make_patches.py` rather than reusing the old patch arrays.

Normalization uses `(raw - train_mean) / train_std`. The existing statistics are
in raw units, so do not independently divide features by 10000 first. The same
helper, `normalize_patch`, normalizes the inference windows in `train_unet.py`
and `final_unet.py`.
This module does not train a model or measure energy.


## U-Net architecture and loss (P2-04)

`src.models.unet.UNet` accepts `(N,17,H,W)` normalized input and returns
`(N,1,H,W)` logits. Four encoder/decoder levels use 16,32,64,128 channels and
an additional 256-channel bottleneck; `base_channels=32` doubles these widths.
Two padded 3x3 convolutions and ReLU activations form each block. Max pooling
reduces resolution; transposed convolutions and concatenated skip connections
restore it. Heights and widths must be multiples of 16 (64/128px patches work).
The default model has 1,943,121 trainable parameters and no pretrained weights.

`src.models.unet_loss.MaskedDiceBCELoss` defaults to
`0.5 * BCEWithLogits + 0.5 * (1 - soft Dice)`, with Dice smoothing 1.
BCE is averaged over valid pixels; Dice pools valid pixels across the batch.
Both exclude the loader's invalid mask and raw target 255. Missing features must
already be replaced with zero after normalization by the loader. Do not apply
sigmoid before passing logits to the loss. For inference, use `logits.sigmoid()`.
This soft training objective is separate from P3's binary evaluation metrics.
An entirely ignored batch returns differentiable zero; `train_one_epoch` skips the
optimizer step for such a batch, so momentum and weight decay do not change the weights.

```python
from src.models.unet import UNet
from src.models.unet_loss import MaskedDiceBCELoss
from src.models.unet_data import UNetPatchDataset

sample = UNetPatchDataset('train')[0]
model = UNet()
logits = model(sample['image'].unsqueeze(0))
loss = MaskedDiceBCELoss()(
    logits, sample['target'].unsqueeze(0), sample['valid_mask'].unsqueeze(0)
)
```

Checks: `python -m unittest discover -s tests -p 'test_unet.py' -v`.
These components do not run training epochs, export predictions or track energy.
The one-epoch training/validation runner is described below.


## Additional final RF seeds (fixed configuration)

```bash
sudo -v
.venv/bin/python -m src.models.final_rf --measure-energy
```

This separate runner adds seeds 43–46 to the existing seed-42 model. It reads
the previously selected parameters from the RF repeat-1 JSON under
`outputs/powermetrics_20261130_063150_379811/`: 200 trees, depth 12, leaf minimum
5, sqrt features, bootstrap and two workers. Only `random_state` changes;
the same seed also drives balanced train-only sampling, as in the original RF.
No tuning, validation scoring, test scoring, or manual labels are involved.
The original threshold/RF runners and all previous outputs are preserved.

Each new seed is fitted once and predicts the same full eligible raster once,
with unchanged phase boundaries: clone+fit for training, batched pixel prediction
for inference; input preparation and file I/O are excluded. CPU/GPU are separate
system-wide powermetrics estimates. A fresh `outputs/rf_final_<timestamp>/`
contains per-seed models, maps, reports and raw energy, plus an eight-row
`all_measurements.csv` and a manifest identifying the existing seed-42 artifact.
These are seed-variability experiments, not additional fixed-seed energy repeats.

## Final U-Net training and inference (fixed configuration)

For five energy repetitions of the same seed, in a separate timestamped campaign:

```bash
sudo -v
.venv/bin/python -m src.models.final_unet --seeds 42 --energy-repeats 5 --device mps --measure-energy
```

This resets Python/NumPy/PyTorch RNGs and initializes a fresh model and optimizer
for each repetition. All settings and phase boundaries match the final U-Net
seed experiment. Results are stored under `outputs/unet_energy_repeats_*/`,
with `seed_42/repeat_1/` through `repeat_5/` and a ten-row `all_measurements.csv`.
CSV repeat numbers are 1–5, all with seed 42. Metadata labels the experiment as
fixed-seed energy repetition. Existing seed-variability results are untouched.
One training occurs per repetition; inference still uses >=10s batches and
per-execution energy. No tuning or additional validation/test scoring is done.
Fixed RNG seeds do not guarantee bitwise determinism on every GPU/backend;
check saved predictions after the campaign.

```bash
sudo -v
.venv/bin/python -m src.models.final_unet --device mps --measure-energy
```

Run once: seeds 42–46 are processed sequentially. Every seed starts from new
random weights and trains for exactly 11 epochs, base channels 16, Adam learning
rate 0.001, batch size 4, train-only rotations/flips. These settings were fixed
using tuning validation results; final training never adds val/test patches or
selects another checkpoint. The epoch-11 checkpoint is saved and reloaded before
inference. There is no test scoring or selection among seeds in this command.

Each seed has separate powermetrics `training` and `inference` intervals, with
CPU and GPU in separate columns, synchronized MPS boundaries, and file I/O
outside the intervals. Final training does not include validation. Inference
covers precisely the eligible mask used by threshold/RF (finite features and
label 0/1) over the whole raster, including unassigned blocks and partial edge
blocks. Windows stay within the 200px block grid. Partial blocks are padded with
missing values, normalized to zero, then cropped. Overlapping probabilities are
averaged before applying threshold 0.5. Output eligibility is checked exactly.
Measured inference repeats complete predictions until at least 10 seconds have
elapsed, as for threshold. Use `cpu_wh_per_execution`/`gpu_wh_per_execution` for
one-map comparisons; batch totals and execution counts are retained. The final
prediction from the batch is exported. Training is performed once per seed.

A fresh `outputs/unet_final_<timestamp>/` contains `manifest.json`, combined
`all_measurements.csv` (10 rows), and `seed_42/` … `seed_46/`. Each seed directory
contains `unet_<seed>.pt`, `pred_unet_<seed>.tif`, `report.json`, and raw/parsed
energy samples under `energy/`. Interrupted campaigns are marked incomplete;
existing output directories are never overwritten and no resume is implemented.
`--seeds` can specify a subset explicitly; the default is all five. Repeat is 1
for each seed: this is seed variability, not five fixed-seed energy repetitions.
The system-wide GPU values during CPU work can include other applications.

## Energy comparison including model selection

The corrected [comparison table](outputs/comparison_fixedseed_20261201_192448_387691/comparison.csv)
includes tuning, final training and single-map inference (CPU + GPU, Wh):

| Method | Tuning | Final training | Inference | Total |
| --- | ---: | ---: | ---: | ---: |
| Threshold | 0.00032133 | 0 (no training phase) | 0.00001125 | 0.00033258 |
| Random Forest | 0.17187384 | 0.04291679 | 0.02457130 | 0.23936192 |
| U-Net | 0.46622971 | 0.03194196 | 0.00151004 | 0.49968171 |

Total means one complete search + one final fit + one full-map prediction.
Training and inference use means of five fixed-seed-42 repetitions, with
inference normalized per execution. RF/threshold tuning uses the mean cost of
five complete searches. U-Net tuning is the **sum of all four measured trials**
(`unet_tuning_trial01_seed42` through `unet_tuning_trial04_seed42`, including the
pilot), representing one observed search. Different configurations are not
statistical repetitions: no U-Net search SD or combined total SD is reported.
In `energy_by_phase.csv`, this cumulative row uses `*_total`, leaves `*_mean`
and `*_sd` empty, and records `n_runs=1`, `n_trials=4` and every source CSV.

Including search increases U-Net's reported lifecycle energy from 0.03345200
Wh to 0.49968171 Wh (14.94 times). For these measured search budgets, its total
is 2.09 times RF's total, although its inference energy remains lower and its
Hansen-labelled test F1 remains higher (0.7582 versus 0.5097). Thus the results
support an inference-energy advantage over RF, not a lower total cost for
search, training and one prediction. Search budgets and measurement sessions
differ; this is the observed experiment cost, not a universal model ranking.
CPU/GPU estimates exclude RAM and other components and have no idle subtraction.

The five fixed-seed repetitions describe **within-session repeatability**, not
total measurement uncertainty. RF inference averaged 0.024571 Wh in the
fixed-seed session (sample SD / mean = 0.68%), versus 0.016540 Wh in the
separate seeds-43–46 campaign, a 32.7% decrease. U-Net inference averaged
0.002058 Wh in the seeds-42–46 campaign versus 0.001510 Wh in the fixed-seed
session, a 26.6% decrease. Both session conditions and seed populations changed,
so these differences cannot isolate a session effect or provide a numerical
estimate of total uncertainty. Small within-session SDs do not establish
comparable reproducibility across sessions; the campaigns remain separate.

Power estimates cover CPU and GPU activity across the system, including other
processes, **not the entire laptop's electrical consumption**. No idle baseline
is subtracted, so longer measurement intervals also accumulate more baseline
energy. Results describe gross CPU/GPU energy during each phase, not energy
attributable exclusively to the model.

RF used `n_jobs=2` (two parallel workers) in the measured campaigns. This is a
parallelism setting, not a guarantee of two reserved physical CPU cores. The
reported runtime and energy depend on that setting; RF was not benchmarked
across alternative worker counts, so the comparison does not establish its
best achievable runtime or energy efficiency.

Regenerate a new timestamped comparison from the saved measurements without
training or scoring models again:

```bash
.venv/bin/python scripts/update_unet_energy_comparison.py
```

## U-Net tuning and one-epoch integration runs

For the first multi-epoch tuning experiment, use the separate runner:

```bash
sudo -v
.venv/bin/python -m src.models.tune_unet --epochs 5 --device mps --measure-energy
```

This is one configuration and one tuning trial, not five independent runs.
Defaults are seed 42, batch size 4, Adam lr 0.001, base channels 16, train-only
augmentation, and a fixed probability threshold of 0.5. Weights and optimizer
state continue between epochs. Every epoch is scored on reconstructed validation
blocks (unique pixels); the earliest maximum validation F1 selects the checkpoint.
Test blocks are never read for prediction or scoring. No early stopping is used
in this first five-epoch trial.

Results go to `outputs/unet_tuning_trial01_seed42/` (must not already exist):
`report.json` contains each epoch's losses, validation metrics and timings;
`unet_best.pt` holds an independent CPU copy of the selected weights and
normalization; `pred_unet_val_best.tif` contains validation-only predictions.
`energy/power_metrics.csv` records separate CPU/GPU energy for the entire
`unet/tuning` phase, including all five epochs, validation and in-memory model
selection. Energy is not measured separately per epoch in this experiment.
Data loading/model construction and artifact writes are outside measurement.
MPS is synchronized at measurement boundaries. Reports mark interrupted trials
incomplete; no resume is implemented. No final refit or full-raster inference
is performed by this runner.

The original one-epoch integration runner remains available:

```bash
python -m src.models.train_unet --device mps
```

This command runs **exactly one epoch** over the saved train patches, with
train-only random rotations/flips. Use `--no-augment` to disable them. There is
no hyperparameter search or test evaluation, and energy is optional. It
uses batch size 4, seed 42, Adam (lr 0.001), 16 base channels, and gradient norm
clipping at 1.0. Every training patch is visited once, including a final partial
batch. Empty loss masks skip optimizer updates. Use `--device cpu` if necessary.

After training, the saved checkpoint is reloaded, validation patch loss is
computed without gradients, and predictions are reconstructed over all validation
blocks. Windows stay inside each 200px block; overlapping probabilities are
averaged before applying a fixed 0.5 threshold. Unlike diagnostic patch losses,
P3's raster metrics count each valid validation pixel only once. No threshold
selection is performed, and no features from test blocks are used for inference.

Default output directory: `outputs/unet_smoke_seed42/`:

- `unet_epoch1.pt`: CPU-portable weights, architecture, normalization and seed.
- `pred_unet_val_epoch1.tif`: original raster grid, validation predictions only;
  all other pixels (including train and test) have value 255.
- `report.json`: batch losses, optimizer step count, device, timings and P3 metrics.
  Undefined metrics are JSON null. Scores describe an initial smoke run, not a
  tuned U-Net or final comparison with RF.

The runner refuses to overwrite an existing output directory. Rerunning with a
new `--output-dir` starts a new randomly initialized one-epoch experiment; it does
not continue the previous checkpoint. There is still no multi-epoch tuning or
full-raster inference in this diagnostic runner.

To check the connected powermetrics monitor from a normal Mac Terminal:

```bash
sudo -v
.venv/bin/python -m src.models.train_unet --device mps --measure-energy \
  --machine-label 'Adela Apple M2 Max 32GB' --repeat 1 \
  --output-dir outputs/unet_integration_energy_1
```

This produces separate CPU/GPU readings under `energy_smoke/`, method
`unet_smoke`, for `training`, `validation_loss`, and `validation_inference`.
These are diagnostic phases, not the final tuning/training/full-raster
inference experiment. In particular, validation-only energy must not be compared
with RF's or threshold's full eligible-raster inference energy. The `--repeat`
argument identifies this run; it does not run a loop.

Raw train/val arrays are loaded into RAM before training, and validation raster
windows are loaded before measured prediction. Normalization, train augmentation,
batch preparation and device transfers remain inside computation phases. Model
construction and file saves are outside; validation loss is a separate phase,
and raster scoring is outside the measured inference. MPS is synchronized before
opening each phase and before closing it, including error paths. Checkpoints and
reports record augmentation, device, seed, repeat and energy source. Validation
and test are never augmented; the dataset rejects `augment=True` for validation.

## Accuracy against the manual reference

```bash
.venv/bin/python -m src.validation.assess_accuracy
```

It needs the label and feature rasters in `data/` and the 11 prediction maps
listed in `outputs/comparison_fixedseed_20261201_192448_387691/per_model.csv`
(their SHA-256 must match). It takes about 10 seconds and writes
`outputs/accuracy_assessment_<timestamp>/`:

- `per_map.csv`: one row per map, with standard errors and bootstrap 95% intervals;
- `summary.csv`: mean, SD, min and max over the five seeds of RF and U-Net;
- `per_map_without_low.csv`, `summary_without_low.csv`: the same two tables for
  the sensitivity check described below;
- `f1_differences.csv`: paired F1 differences between every two methods (below);
- `points.csv`: the reference label and the class of every map at each point;
- `report.json`: all of the above, plus inputs, annotator agreement and notes.

The reference label of a point is the label of its annotator, or the agreed label
from `config/validation_labels_agreed.csv` where the two annotators disagreed.
Estimates follow Olofsson et al. (2014) (`src/validation/olofsson.py`, design in
`docs/sampling_design.md`). Each point stands for N_h / n_h pixels of its
stratum, so a stable point (about 2,567 pixels) weighs about 13 times more than a
clear-cut point (about 202 pixels). Results describe the test blocks only. The
Hansen label raster is evaluated as a map too.

Results from `outputs/accuracy_assessment_20261203_204438_255994` (300 points,
64 reference clear-cuts, no point labelled 9; annotators agree on 56 of 60
double-labelled points, kappa 0.83):

| Map | Maps | F1 mean (SD) | User's | Producer's | Overall | Mapped area (ha) |
|---|---|---|---|---|---|---|
| Hansen labels | 1 | 0.576 | 0.743 | 0.470 | 0.965 | 141 |
| Threshold | 1 | 0.355 | 0.835 | 0.226 | 0.959 | 90 |
| Random Forest | 5 | 0.423 (0.020) | 0.320 | 0.627 | 0.913 | 350 |
| U-Net | 5 | 0.529 (0.028) | 0.720 | 0.420 | 0.962 | 129 |

The estimated clear-cut area of the test blocks is 223 ± 101 ha (95%).

Read these numbers with two caveats:

- Twelve of the 64 reference clear-cuts are outside the Hansen clear-cut stratum
  (8 edge and 4 stable points), and 9 of these 12 have confidence `low`. The 4
  stable points alone account for about 103 ha of the area estimate and lower the
  producer's accuracy of every map.
- Intervals are wide. For seed 42, F1 is 0.528 [0.382, 0.726] for U-Net and
  0.413 [0.291, 0.563] for RF. Two separate intervals that overlap do not settle
  a comparison; the paired comparison below does.

### Sensitivity check without low-confidence labels

The script repeats every estimate without the 31 points whose reference label has
confidence `low` (23 clear-cuts and 8 non-clear-cuts), which leaves 269 points
and 41 clear-cuts. Leaving points out is not part of the sampling design, so
these numbers do not replace the main ones. They show how much the conclusions
depend on the uncertain labels.

| Map | F1 mean, all points | F1 mean, without `low` | User's | Producer's |
|---|---|---|---|---|
| Hansen labels | 0.576 | 0.750 | 0.731 | 0.770 |
| Threshold | 0.355 | 0.517 | 0.801 | 0.382 |
| Random Forest | 0.423 | 0.478 (SD 0.031) | 0.319 | 0.959 |
| U-Net | 0.529 | 0.695 (SD 0.055) | 0.723 | 0.674 |

User's and producer's accuracy in this table are without `low` points. Without
them, the estimated clear-cut area of the test blocks is 134 ± 55 ha.

U-Net has the highest F1 in both cases. RF and the threshold change places: with
all points RF is second, and without `low` points the threshold is second.
Report the order of these two methods as uncertain.

### Paired comparison of the methods

Both methods of a pair are scored on the same bootstrap resamples of the points,
so each resample judges them on the same points. The F1 of RF and U-Net is the
mean over the five seeds. The interval shows the uncertainty that comes from
using 300 points, not from training randomness (see the SD over seeds above).

| Difference in F1 | All points | Without `low` | Resamples where the first is higher (all / without `low`) |
|---|---|---|---|
| U-Net − threshold | +0.174 [+0.087, +0.282] | +0.178 [+0.042, +0.318] | 100% / 99% |
| U-Net − RF | +0.106 [−0.090, +0.311] | +0.217 [−0.074, +0.439] | 87% / 94% |
| RF − threshold | +0.068 [−0.145, +0.257] | −0.039 [−0.305, +0.257] | 72% / 39% |
| U-Net − Hansen labels | −0.047 [−0.114, +0.018] | −0.055 [−0.151, +0.042] | 9% / 13% |

- U-Net is better than the threshold: the interval is above 0 in both cases.
- 300 points do not settle U-Net against RF, or RF against the threshold: those
  intervals include 0. U-Net still has the higher F1 in most resamples against
  RF, and every U-Net seed scores above every RF seed.
- U-Net cannot be told apart from the Hansen labels it was trained on.
- The same conclusions hold with bootstrap seed 1 and 5,000 resamples.

## Energy table and scenarios (P3-09)

```bash
.venv/bin/python -m src.validation.energy_scenarios
```

It reads the energy comparison (`outputs/comparison_fixedseed_20261201_192448_387691`)
and the accuracy assessment (`outputs/accuracy_assessment_20261203_204438_255994`)
and writes `outputs/energy_scenarios_<timestamp>/`:

- `methods.csv`: the final table, one row per method;
- `scenarios.csv`: energy per method, forest area and number of maps;
- `crossover.csv`: the forest area at which two methods cost the same;
- `report.json`: all of the above, plus inputs, area sources and notes.

Tuning and training are one-off costs: the model trained in the study area is
reused. Inference grows with the forest area and the number of maps. Forest
areas for Romania (6 981.62 thousand ha) and the EU-27 (159 558.29 thousand ha)
are 2020 values from the European Parliament fact sheet
[The European Union and forests](https://www.europarl.europa.eu/factsheets/en/sheet/105/the-european-union-and-forests)
(table "Basic data on EU forests", source Eurostat and DG AGRI).

Results from `outputs/energy_scenarios_20261203_211540_878055` (system CPU+GPU
energy, Apple M2 Max):

| Method | F1 vs Hansen | F1 vs manual reference | One-off (tuning + training), Wh | Inference, Wh per km² of forest |
|---|---|---|---|---|
| Threshold | 0.504 | 0.355 | 0.0003 | 4.6e-8 |
| Random Forest | 0.510 | 0.423 | 0.215 | 1.0e-4 |
| U-Net | 0.758 | 0.529 | 0.498 | 6.2e-6 |

Total energy for one map, in Wh:

| Forest area | Threshold | Random Forest | U-Net |
|---|---|---|---|
| Study area (243 km²) | 0.0003 | 0.239 | 0.500 |
| Romania (69 816 km²) | 0.004 | 7.27 | 0.93 |
| EU-27 (1 595 583 km²) | 0.074 | 161 | 10.4 |

With ten yearly maps from one trained model, Romania costs 0.033 Wh with the
threshold, 70.8 Wh with RF and 4.8 Wh with U-Net.

- The threshold is the cheapest method at every scale.
- In the study area U-Net costs about twice as much as RF, because of its tuning.
  But RF inference costs about 16 times more per km² than U-Net inference, so
  above about 3 000 km² of forest per map U-Net costs less in total (4 800 km²
  with the inference energy of the other measurement campaign).
- Even for all forests of Romania, one map costs less than 10 Wh of computing
  with any method.

Limits of these numbers:

- Building the Sentinel-2 composites in Google Earth Engine and downloading them
  are not measured; over large areas they may cost more than the models.
- Inference is assumed to grow in proportion to the forest area, on the same
  hardware and settings (RF with `n_jobs=2` on the CPU, U-Net on the GPU).
  The RF/U-Net crossover depends on this hardware.
- Reusing the study-area model elsewhere is not tested; other regions may need
  retraining, which would repeat the one-off cost.
- National forest statistics use a different definition of forest than the
  Hansen tree cover >= 30% mask of the study area.
