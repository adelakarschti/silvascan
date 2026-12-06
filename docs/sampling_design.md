# Validation sample design (P3-02)

This document fixes how the manual validation points are chosen. The labelling
rules are in [labeling_protocol.md](labeling_protocol.md). The estimators are in
`src/validation/olofsson.py`.

## 1. Why a manual sample

Our labels come from Hansen Global Forest Change, which is itself a map with
errors (30 m pixels, missed or extra loss, non-harvest loss). F1 against Hansen
measures how well a method copies Hansen, not how well it finds real clear-cuts.

We therefore label a random sample of points by eye on independent imagery and
use them as the reference. Following Olofsson et al. (2014), the sample gives,
for each method, accuracy (overall, user's, producer's), F1, IoU and the
clear-cut area, each with a standard error.

## 2. Population (sampling frame)

All 10 m pixels that are:

- inside a **test** block (`config/split_blocks.csv`),
- labelled 0 or 1 (label 255 is excluded, as in every other metric),
- finite in all 17 feature bands.

Size: **443,303 pixels**. Every labelled test pixel has finite features, so the
last condition removes nothing at the moment.

Train blocks are excluded because the models learned from them. Validation
blocks are excluded because thresholds and hyperparameters were chosen on them.

## 3. Strata

Strata are built from the Hansen label raster only, so they do not favour any of
the three methods and can be drawn before the final U-Net exists.
`olofsson.py` supports strata that differ from the map classes (see `_ratio`).

| Stratum | Definition | Pixels | Share |
|---|---|---:|---:|
| `clearcut` | label 1 | 14,146 | 3.2% |
| `edge` | label 0 within 3 pixels (30 m, diagonal steps included) of a label-1 pixel | 13,377 | 3.0% |
| `stable` | all other label-0 pixels | 415,780 | 93.8% |
| **Total** | | **443,303** | 100% |

The `edge` stratum is computed with an 8-connected binary dilation of
`label == 1` over the whole raster (3 iterations), then restricted to the frame.
Hansen pixels are 30 m and ours are 10 m, so cut boundaries are where Hansen
and the models disagree most. Keeping those pixels in a small stratum of their
own lowers the variance of the producer's accuracy (recall). Without it, one
missed clear-cut found among the stable points would carry the weight of the
whole 94% stratum.

The test frame contains 78 separate clear-cut patches (8-connected).

## 4. Sample size

**300 points**, as in the original plan, labelled by two annotators with 150
points each. At about 1 minute per point, each annotator needs about 3 hours
for their own points and the second labels (section 7).

Precision check with Olofsson et al. (2014), equation 13 (`sample_size`), using
the assumed share of the majority class in each stratum (`U`):

| Assumed U (clearcut, edge, stable) | SE of overall accuracy with this allocation |
|---|---|
| 0.80, 0.85, 0.98 | about 1.1 percentage points |
| 0.85, 0.90, 0.99 | about 0.8 percentage points |

## 5. Allocation

```python
allocate([14146, 13377, 415780], 300, U=[0.80, 0.85, 0.98], n_min=60)
# -> clearcut 70, edge 68, stable 162
```

A fixed minimum of 60 points per stratum keeps the rare strata usable. The rest
follows Neyman allocation (proportional to `W_h * sqrt(U_h * (1 - U_h))`).
The `U` values are assumptions: about 80% of Hansen clear-cut pixels are real
clear-cuts, about 85% of edge pixels and 98% of stable pixels are really stable.

## 6. Selection

- Simple random sampling without replacement inside each stratum,
  `numpy.random.default_rng(42)`.
- A point is the centre of its 10 m pixel. Coordinates are stored in
  EPSG:32635 (x, y) and EPSG:4326 (lon, lat), plus the raster row and column.
- No minimum distance between points. A minimum distance would change the
  inclusion probabilities that the estimators assume. Two points may fall in
  the same clear-cut patch.
- Each stratum is split at random into two equal halves, one per annotator
  (35 clearcut, 34 edge and 81 stable points each). Both annotators therefore
  label the same mix of points, so a difference between annotators cannot be
  mistaken for a difference between strata.
- Annotator A (David) labels `V001`-`V150`, annotator B (Adela) `V151`-`V300`.
  Inside each half the ids are shuffled across strata, so the stratum cannot be
  guessed from the id or from the order of the points.

## 7. Extra point sets

| Set | Size | Drawn from | Used for |
|---|---:|---|---|
| Practice | 10 | validation blocks, labels 0 or 1 | both annotators label them to agree on the rules; never used in estimates |
| Double-labelled subset | 60 (20%) | 30 points of each annotator (9 clearcut, 9 edge, 12 stable), labelled a second time by the other annotator | agreement between the two annotators |

## 8. Files

Created by `python -m src.validation.sample_points` (P3-06). All files are small
and kept in Git. Main points are `V001`-`V300`, practice points `P01`-`P10`.

| File | Content | Open while labelling? |
|---|---|---|
| `config/validation_points.csv` | the 300 points: `point_id`, x, y (EPSG:32635), lon, lat, row, col, `assigned_to` (A or B), `second_label_by` (the other annotator, or empty) | yes |
| `config/validation_practice.csv` | the 10 practice points: `point_id` and the same coordinate columns | yes |
| `config/validation_points.kml` | all points for Google Earth Pro, one folder per annotator and task | yes |
| `config/validation_points.geojson` | all points for QGIS, with `set`, `assigned_to` and `second_label_by` | yes |
| `config/validation_labels_template_A.csv`, `..._B.csv` | empty labelling sheet of each annotator (190 rows: 10 practice, 150 own, 30 second labels); copy it to `validation_labels_<annotator>.csv` | copy only |
| `config/validation_strata.csv` | `point_id`, set, stratum, block, Hansen label | **no** (answer key) |

The script recomputes the stratum sizes and the allocation and stops if they
differ from sections 3 and 5. With the same seed it always writes the same
points, and it refuses to overwrite existing point files unless `--overwrite`
is given.

## 9. Analysis

The reference label of a point is the label of its assigned annotator. For a
double-labelled point where the two annotators disagree, it is the label they
agree on after discussion (protocol, section 7).

`python -m src.validation.assess_accuracy` does the steps below. For each method
and seed, it reads the map class at each point from the prediction listed in
`outputs/comparison_fixedseed_20261201_192448_387691/per_model.csv` (the file's
SHA-256 must match the one recorded there). Then:

- `estimate(map_label, ref_label, stratum, N_h)`: accuracies, F1, IoU and the
  adjusted clear-cut area with standard errors;
- `bootstrap(...)`: confidence intervals for user's and producer's accuracy,
  F1 and IoU.

The Hansen label raster is evaluated the same way, so the paper can also
report how accurate the training labels are. Points labelled 9 ("cannot
decide") are left out of the estimates, and their number is reported.

As a sensitivity check, every estimate is repeated without the points whose
reference label has confidence `low`. This is not part of the design (the points
left out are not a random subset), so it does not replace the main estimates. It
shows whether the ranking of the methods depends on the uncertain labels.

Two methods are compared with a paired bootstrap. Both are scored on the same
resamples of the points, and the 95% interval of the difference in F1 (mean over
seeds) shows whether one method is better on these points.

## 10. Limitations

- Each point has one main annotator; agreement between the two annotators is
  measured on 60 points only.
- With 300 points, intervals for producer's accuracy and area will still be wide.
- Reference imagery dates differ from point to point.
- Estimates describe the test blocks, not the whole study area.

## Reference

Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., and
Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy
of land change. *Remote Sensing of Environment*, 148, 42-57.
