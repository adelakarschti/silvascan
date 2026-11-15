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
NaN values (only outside the AOI) are replaced by 0; no labelled pixel has missing features.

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

## Random Forest baseline

From the repository root, with the project environment activated:

```bash
python -m src.models.random_forest
```

The script samples equal class counts from train only (seed 42), scales the
12 reflectance bands by 1/10000, and trains three 200-tree configurations.
It selects the highest class-1 F1 on the original, unbalanced validation set;
exact ties keep the first configuration. The dNBR baseline is selected on train
and scored on the same validation pixels. Test metrics are not computed.

Outputs:

- `outputs/predictions/pred_random_forest_42.tif`: full-grid prediction, with 255
  for ignored or invalid pixels.
- `outputs/models/random_forest_42.json`: configuration trials, validation
  precision/recall/F1/IoU, confusion matrices, package versions, and wall times.
- `outputs/models/random_forest_42.joblib`: selected estimator, band order, and
  feature scale vector. Apply the saved scale vector before estimator inference.
  This binary artifact is excluded from Git.

Optional flags: `--seed 42 --n-jobs 2 --batch-size 100000`. The seed affects
sampling and the forest, not the existing spatial split. Re-running with the
same seed overwrites that seed's outputs. Validation scores are used for model
selection, not final evaluation. Energy measurement and final test evaluation
remain separate steps.
