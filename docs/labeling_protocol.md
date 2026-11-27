# Labelling protocol for validation points (P3-03)

How to give each validation point its reference label. The points themselves
and why they were chosen this way are described in
[sampling_design.md](sampling_design.md).

## 1. Blind labelling

While labelling, do **not** open or load:

- the Hansen label raster (`data/labels/...tif`),
- any prediction raster (`outputs/predictions/...`),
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
  is really half and half, choose one and set `confidence` to `low`.
- **Timing:** a cut already visible in the summer 2019 image is not a change in
  our period, so it is 0 (the pixel was not forest in summer 2019).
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
`config/validation_labels_<first name>.csv` (for example
`validation_labels_david.csv`) and fill it in. It has 190 rows, in this order:
the practice points `P01`-`P10`, your 150 own points, then the 30 points you
label a second time.

| Column | Values |
|---|---|
| `point_id` | as in `validation_points.csv` |
| `ref_label` | 0, 1 or 9 |
| `confidence` | `high`, `medium`, `low` |
| `loss_type` | `harvest`, `windthrow`, `other`, `unknown`, `none` |
| `source` | e.g. `GEP`, `Esri Wayback`, `ANCPI`, `S2 composites`, `Copernicus Browser` |
| `image_date` | date of the image that decided the label (YYYY-MM or YYYY-MM-DD) |
| `annotator` | first name |
| `notes` | anything unusual |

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
discussion. The agreed label goes into the final file, and both original labels
are kept.

## 8. Checks after labelling

- Each labels file has the same 190 `point_id` values as its template, in the
  same order, with no duplicates.
- `ref_label` is only 0, 1 or 9, and `confidence`, `source` and `image_date`
  are filled in.
- Fewer than 5% of the points are 9. If there are more, review them together.
- Look again at 10 of the `low` confidence points before closing the file.
