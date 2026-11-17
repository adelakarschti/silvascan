# SilvaScan

Comparing accuracy and energy consumption for clear-cut detection
(dNBR threshold vs Random Forest vs U-Net) in a small area of the Romanian Carpathians, using Sentinel-2.

Research question: _how much energy does a better detection cost?_

## Team

Anastasia Hutanu, David Hora, Adela Karschti (UBB CS)

## Study area

A ~20 x 20 km bounding box in the Carpathians
(lon 25.00-25.26, lat 47.20-47.38; see `data/aoi/silvascan_t01.geojson`).
All rasters share one grid: EPSG:32635 (UTM 35N), 10 m resolution, 2015 x 2049 px.
The full grid definition is in `config/contract.yaml`.

## Data and labels

| Item               | Definition                                                                                         |
| ------------------ | -------------------------------------------------------------------------------------------------- |
| Imagery            | Sentinel-2 L2A (harmonized), summer median composites (1 Jun - 16 Sep), Cloud Score+ cloud masking |
| "Before" / "after" | Summer 2019 / summer 2024                                                                          |
| Features           | 17 bands: B2, B3, B4, B8, B11, B12, NBR, NDVI (before), the same 8 (after), dNBR                   |
| Labels             | Hansen Global Forest Change v1.12, loss years 2020-2024, tree cover 2000 >= 30%                    |
| Clear-cut          | 8-connected loss patch >= 0.5 ha (counted on the native Hansen grid)                               |
| Label codes        | `0` stable forest, `1` clear-cut, `255` ignored (outside AOI, non-forest, old loss, small patches) |

Clear-cuts are rare (~3% of labelled pixels), so F1 is used instead of accuracy.

## Train / validation / test split

The area is divided into 200 x 200 px blocks (2 x 2 km). Whole blocks are assigned to
train / val / test (60 / 20 / 20, seed 42, stratified by clear-cut count).
The assignment is stored in `config/split_blocks.csv`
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

- Class balancing and augmentation (flips, 90-degree rotations, train only) are applied at training time.
- There are no test patches. The test set is evaluated by sliding-window prediction over the test blocks,
  stitched back together, with pixel-level F1.

## Repository structure

```
config/          shared contract (contract.yaml) and block split (split_blocks.csv / .geojson)
data/aoi/        study-area polygon
data/labels/     label raster (not in git)
data/raw/        Sentinel-2 feature raster (not in git)
data/processed/  patches (not in git)
earth_engine/    Google Earth Engine export script
src/data/        data scripts (verify_rasters.py, make_split.py, make_patches.py)
outputs/         predictions and results
```

## Setup

```bash
pip install -r requirements.txt
earthengine authenticate
```

Rasters are exported from Google Earth Engine (`earth_engine/silvascan_export.js`) to Google Drive.
Run `python src/data/verify_rasters.py` after downloading to check that features and labels share the same grid.

## Data

Large files are not stored in git.
Drive link: https://drive.google.com/drive/folders/1JjetIHvXB9cnrASRDTAsK4-a1Pq_ajMS?usp=sharing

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
normalization helper must also be used for future U-Net inference windows.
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
An entirely ignored batch returns differentiable zero; a future training loop
must skip its optimizer step to avoid momentum/weight-decay updates.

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


## One-epoch U-Net smoke run (P2-05)

```bash
python -m src.models.train_unet --device mps
```

This command runs **exactly one epoch** over the saved train patches, without
augmentation, energy tracking, hyperparameter search, or test evaluation. It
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
not continue the previous checkpoint. There is deliberately no epochs or energy
option in this initial runner. Augmentations remain coordinated with P1.
