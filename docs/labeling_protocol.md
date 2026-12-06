# Labelling protocol for validation points (P3-03)

How to give each validation point its reference label. The points themselves
and why they were chosen this way are described in
[sampling_design.md](sampling_design.md).

## 1. Blind labelling

While labelling, do **not** open or load:

- the Hansen label raster (`data/labels/...tif`),
- any prediction map (`pred_*.tif` under `outputs/`),
- `config/validation_strata.csv` (it tells which stratum each point is in),
- the `dNBR` band of the features file (the threshold method uses it directly).

Seeing any of these pushes the annotator towards one answer and makes the
reference less independent.

## 2. What is labelled

- **Unit:** the 10 m pixel whose centre is the point.
- **Context:** judge it inside an area of about 0.5 ha around it
  (a square of about 70 x 70 m, or 7 x 7 pixels).
- **Period:** from the summer 2019 composite ("before") to the summer 2024
  composite ("after").

## 3. Codes (`ref_label`)

| Code | Meaning |
|---|---|
| **1** clear-cut | In summer 2019 the pixel is under forest canopy. By summer 2024 the canopy over it has been removed (bare soil, slash, stumps, skid trails, or regrowth clearly younger than the surrounding forest), and the pixel lies inside an opening of at least 0.5 ha. |
| **0** not clear-cut | Forest canopy is still there in 2024 (including thinning or selective cuts where most of the canopy remains), **or** the opening is smaller than 0.5 ha, **or** the pixel was not forest already in summer 2019. |
| **9** cannot decide | No usable image for one of the two dates (clouds, shadow, missing coverage). Kept in the file, left out of the estimates, and counted in the paper. |

Further rules:

- **Cause does not matter.** Harvest, windthrow and salvage logging after
  bark beetle all count as 1 if the canopy is gone over at least 0.5 ha.
  Write the likely cause in `loss_type`.
- **Pixel on a boundary:** label by what covers most of the 10 m pixel. If it
  is really half and half, choose one and set `confidence` to `low`. Write
  `forest at margin of deforestation` in `notes` for any point close to the edge
  of an opening, whatever its label.
- **Timing:** a cut already visible in the summer 2019 image is not a change in
  our period, so it is 0 (the pixel was not forest in summer 2019).
- **Cut after summer 2024:** an opening that appears only after the summer 2024
  composite is outside our period, so it is 0 (see the table in section 4.1).
- **Not forest in 2019:** 0, with `no trees before and after` in `notes` if
  there was no forest at either date.
- **Standing dead trees** (grey or red crowns, for example after bark beetle)
  still form a canopy, so they are 0, with `standing dead trees` in `notes`.
  They become 1 only once the trees are cut or have fallen over at least 0.5 ha.
- **Roads and landings** inside forest count as 1 only if the opening reaches
  0.5 ha.

## 4. Imagery

Use the sources in this order and write down which one decided the label.

1. **Project composites** (local file `data/raw/silvascan_features_2019_2024.tif`,
   10 m, reflectance x 10000). Useful for timing and context. They are the same
   data the models use, so they must not be the only evidence for a label.

   | View | Bands (1-based) |
   |---|---|
   | True colour 2019 | R 3, G 2, B 1 (B4, B3, B2 pre) |
   | True colour 2024 | R 11, G 10, B 9 (B4, B3, B2 post) |
   | False colour 2019 | R 5, G 4, B 3 (B11, B8, B4 pre) |
   | False colour 2024 | R 13, G 12, B 11 (B11, B8, B4 post) |

   A stretch of about 0 to 3000 works for all bands. In the false-colour view
   forest is green and bare ground is pink or brown.

2. **High-resolution imagery with a date** (main evidence):
   - Google Earth Pro, historical imagery slider;
   - Esri World Imagery Wayback (dated versions of World Imagery);
   - ANCPI orthophotos through the ANCPI geoportal, if the year falls between
     2019 and 2024.

3. **Single Sentinel-2 scenes** in the Copernicus Browser, to date a cut when
   the high-resolution images are too far apart.

If no high-resolution image exists after the cut, decide from the composites
and the latest high-resolution image, and set `confidence` to `low`.

In Esri Wayback, the date of a map version is not the date of the image: click
the map to see when the image was taken. At practice point `P01`, all versions
from 2021 to 2026 used the same image from October 2016.

### 4.1 Deciding with the images available

For much of the study area, Google Earth Pro has no high-resolution image after
September 2019, and for many points the newest one is from 2025, after our
period. The two kinds of imagery answer different questions:

- **high-resolution images** show *what* is there: a clear-cut or a thinning,
  whether the opening reaches 0.5 ha, fallen trunks;
- **the project composites** show *when*, because they are exactly summer 2019
  and summer 2024.

**Before (summer 2019).** Use the Google Earth Pro image closest to summer 2019
(in most of the area, 16 September 2019). If there is none from 2019, use the
latest earlier one (for example 2017) together with the 2019 composite, and
write `GEP 2017` in `source`.

**After (summer 2024).** First check in the before image that the point was
forest. Then look at the newest high-resolution image after 2019:

| Newest image after 2019 shows | Label |
|---|---|
| 2025 or later, **forest** | **0**. If there was forest in 2025, there was forest in 2024: a clear-cut does not grow back into forest within a year. |
| 2025 or later, **an opening** | Look at the 2024 composite. Opening already visible: **1**. Not yet visible: **0**, because the cut came after summer 2024; say so in `notes`. |
| 2020 to summer 2024, **an opening** | **1** (if it reaches 0.5 ha). |
| 2020 to summer 2024, **forest**, nothing newer | Decide from the 2024 composite, because the cut may have come after that image. |
| **nothing** after 2019 | Decide from the 2024 composite alone (rules below). |

**Deciding from the 2024 composite.** Toggle the 2019 and 2024 true-colour
layers and look for a light (brown or grey) patch at the point where 2019 was
dark green; the false-colour view (section 4) shows bare ground more clearly. An
opening of 0.5 ha is about 7 x 7 pixels, large enough to see at 10 m. A smaller
patch is 0.

**Confidence rule.** A label **1** for which no high-resolution image after 2019
exists always has `confidence` = `low`, whatever the composite shows. A label 0
in the same situation may be `high` or `medium` if the forest is clearly intact
in the composite.

Because the composites are the data the models learn from, a label decided from
them alone is weaker evidence. The paper must say how many points were labelled
this way (section 9).

**Licences:** these images are used only to interpret the points. Do not put
Google or Esri screenshots in the paper or the presentation unless their
attribution rules are followed. For figures, prefer Sentinel-2 (Copernicus data,
free with attribution).

## 5. What to record

Two annotators share the 300 points:

| Annotator | Own points | Second labels | Sheet to copy |
|---|---|---|---|
| A (David) | `V001`-`V150` | 30 points of B | `config/validation_labels_template_A.csv` |
| B (Adela) | `V151`-`V300` | 30 points of A | `config/validation_labels_template_B.csv` |

One file per annotator: copy your template to
`config/validation_labels_<annotator>_<first name>.csv`
(`validation_labels_A_david.csv`, `validation_labels_B_adela.csv`) and fill it
in. It has 190 rows, in this order: the practice points `P01`-`P10`, your 150
own points, then the 30 points you label a second time.

| Column | Values |
|---|---|
| `point_id` | as in `validation_points.csv` |
| `ref_label` | 0, 1 or 9 |
| `confidence` | `high`, `medium`, `low` (below) |
| `loss_type` | `harvest`, `windthrow`, `other`, `unknown`, `none` (below) |
| `source` | every image used, before then after, joined with ` + `, for example `GEP 2019 + GEP 2025 + S2 composites` or `GEP 2019 + S2 composites` |
| `image_date` | date of the newest high-resolution image used, as YYYY-MM-DD |
| `annotator` | first name |
| `notes` | in English (the file goes to GitHub); use the standard phrases below where they fit |

**`confidence`:**

- `high`: the evidence is clear (intact forest, or a large, clear opening);
- `medium`: a change is visible but small, or judged mainly from the composites;
- `low`: you cannot tell clearly, the pixel is on the edge of an opening, or the
  label is 1 with no high-resolution image after 2019 (always, section 4.1).

**`loss_type`** only describes a label 1. It does not change any result, so do
not spend more than a few seconds on it.

| What you see | `loss_type` |
|---|---|
| no high-resolution image after 2019 (composites only) | `unknown`: the cause cannot be seen at 10 m |
| clear image with fallen trunks lying in one direction | `windthrow` |
| clear image with stumps, skid trails, log piles, straight edges | `harvest` |
| fallen trunks and signs of logging together | `windthrow`, with `salvage logging` in `notes` |
| label 0 | `none` |

**Standard phrases for `notes`:** `no high-res image after 2019`,
`no photo from 2019` (before image older than 2019),
`forest at margin of deforestation`, `no trees before and after`,
`salvage logging`, `standing dead trees`, `cut after summer 2024`.

## 6. Workflow

1. **Practice first, both annotators.** Each annotator labels the 10 points
   `P01`-`P10` (validation blocks) alone. Then compare the two sets of answers
   and, only for these 10, the `hansen_label` in `validation_strata.csv`. Look
   again where they differ, to understand the rules (not to copy Hansen), and
   write any clarified rule into this protocol before the real points.
   Practice labels are never used in the results.
2. Open `config/validation_points.kml` in Google Earth Pro and
   `config/validation_points.geojson` in QGIS, together with the composites.
   In Google Earth Pro, untick the other annotator's folders so only your
   points are shown. Do not load the files listed in section 1.
3. Label your own points in `point_id` order, then your 30 second labels. For
   each point: look at 2019, then 2024, then the high-resolution images; record
   the row.
4. Take a short break every 50 points. Expect about 1 minute per point.
5. Do not open the other annotator's labels file until both of you have
   finished.

## 7. Double labelling

60 points (column `second_label_by` in `validation_points.csv`) are labelled a
second time by the other annotator: 30 of A's points by B and 30 of B's points
by A. Neither annotator sees the other's labels before both have finished.
Report the percentage agreement and Cohen's kappa. Disagreements are settled by
discussion. Both original labels stay unchanged in the annotators' files, and
the agreed label goes into `config/validation_labels_agreed.csv`, one row per
disagreement:

| Column | Values |
|---|---|
| `point_id` | the double-labelled point |
| `label_david`, `label_adela` | the two original labels |
| `ref_label`, `confidence`, `loss_type`, `source`, `image_date` | the agreed values |
| `taken_from` | whose label was kept |
| `notes` | anything unusual |

The final reference label of a point is its own annotator's label, replaced by
the agreed label where there is one. `src/validation/assess_accuracy.py` builds
it this way and refuses to run if a disagreement has no agreed label, or if the
original labels in the agreed file do not match the annotators' files.

## 8. Checks after labelling

- Each labels file has the same 190 `point_id` values as its template, in the
  same order, with no duplicates.
- `ref_label` is only 0, 1 or 9, and `confidence`, `source` and `image_date`
  are filled in.
- Every label 0 has `loss_type` = `none`, and every label 1 has another value.
- Every label 1 whose `source` has no high-resolution image after 2019 has
  `confidence` = `low`.
- Dates are written YYYY-MM-DD (spreadsheet programs may change them; check
  after exporting to CSV).
- Fewer than 5% of the points are 9. If there are more, review them together.
- Look again at 10 of the `low` confidence points before closing the file.

## 9. How the labelling went

A record of how these rules were applied, for the paper.

- **Rules added during practice.** The decision table of section 4.1, the
  `loss_type` table and the rule for standing dead trees were set out during the
  practice points and given to both annotators before the main points. They were
  written into this protocol only after labelling.
- **Imagery used.** All 300 points used Google Earth Pro images and the project
  composites. Esri Wayback, ANCPI orthophotos and the Copernicus Browser were not
  used. For 118 of the 300 points (39%) the annotator found no high-resolution
  image after 2019, so the state in 2024 was judged from the composites alone.
  For 21 points the before image was from 2017. In the final reference, 12% of
  the points judged from the composites alone are 1, against 27% of those with
  a 2025 image.
- **Confidence rule.** Both annotators first gave `high` or `medium` to some
  labels 1 without a high-resolution image after 2019. The rule of section 4.1
  was applied when the files were checked: 8 labels of A and 11 of B were
  changed to `low`. In the final reference, 31 points are `low` (23 labelled 1,
  8 labelled 0); `src/validation/assess_accuracy.py` repeats every estimate
  without them as a sensitivity check.
- **`loss_type`.** The annotators applied the table of section 5 differently:
  for labels 1 decided from the composites alone, A wrote `unknown` in 9 of 10
  rows of their file and B wrote `harvest` or `windthrow` in 13 of 13. Do not
  report shares of `loss_type` as results.
- **Codes 9 and dead trees.** No point was labelled 9, and no point was noted
  as `standing dead trees`.
- **Agreement.** On the 60 double-labelled points the annotators agreed on 56
  (93.3%; Cohen's kappa 0.83, with 60.8% agreement expected by chance). The 4
  disagreements (V086, V157, V184, V214) were settled by discussion and recorded
  in `config/validation_labels_agreed.csv`.
