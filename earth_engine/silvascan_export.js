// SilvaScan T-01: labels (0 stable, 1 clear-cut >= 0.5 ha, 255 ignored)
// Label pixels in the exported GeoTIFF (checked by src/data/verify_rasters.py):
//   0 = 2,357,047 | 1 = 74,819 | 255 = 1,696,869
// The histogram printed in section 3 can differ slightly for 0 and 255.
// Features (17 bands) were exported earlier with EXPORT_FEATURES = true.

// ==========================================
// 1. ZONE AND EXPORT GRID
// ==========================================
var roi = ee.Geometry.BBox(25.0, 47.2, 25.26, 47.38);

var CRS = 'EPSG:32635';
// [pixel, 0, x_left, 0, -pixel, y_top] = grid of the feature raster
var GRID = [10, 0, 348510, 0, -10, 5249340];
// UTM rectangle covering the whole raster (2015 x 2049 px), shrunk by 1 m on each side
var exportRegion = ee.Geometry.Rectangle([348511, 5228851, 368659, 5249339], CRS, false);

// ==========================================
// 2. HANSEN AND DEFINITIONS
// ==========================================
var hansen = ee.Image('UMD/hansen/global_forest_change_2024_v1_12');
var treeCover2000 = hansen.select('treecover2000');
var lossYear = hansen.select('lossyear');
var hProj = lossYear.projection();   // native Hansen grid (~30 m)

// At this latitude 10 Hansen pixels ~ 0.52 ha (9 pixels ~ 0.47 ha), so >= 10 pixels means >= 0.5 ha
var MIN_PIXELS = 10;

// 1 = loss in 2020-2024 where tree cover in 2000 was >= 30%
var lossBin = lossYear.gte(20).and(lossYear.lte(24))
  .and(treeCover2000.gte(30)).unmask(0);

// size of each loss patch (8-connected, diagonals included), counted on the native Hansen grid
var patchSize = lossBin.connectedPixelCount(128, true).reproject(hProj);
var bigLoss = lossBin.and(patchSize.gte(MIN_PIXELS));

// stable forest: tree cover in 2000 >= 30% and no loss in 2001-2024
var stable = treeCover2000.unmask(0).gte(30).and(lossYear.unmask(0).eq(0));

// ==========================================
// 3. LABEL: 0 = stable forest, 1 = clear-cut >= 0.5 ha, 255 = ignored
// ==========================================
var ll = ee.Image.pixelLonLat();
var insideRoi = ll.select('longitude').gte(25.0).and(ll.select('longitude').lt(25.26))
  .and(ll.select('latitude').gte(47.2)).and(ll.select('latitude').lt(47.38));

var label = ee.Image(255)
  .where(stable, 0)
  .where(bigLoss, 1)
  .where(insideRoi.not(), 255)     // pixels outside the AOI = ignored
  .rename('label')
  .toUint8();

// Check: expect about 75,000 pixels of 1, millions of 0, and 255 for the margins (~190,000) and ignored pixels
var hist = label.reduceRegion({
  reducer: ee.Reducer.frequencyHistogram(),
  geometry: exportRegion,
  crs: CRS,
  crsTransform: GRID,
  maxPixels: 1e9
});
print('Label pixels (export grid):', hist);

// ==========================================
// 4. SENTINEL-2 COMPOSITES (features, and layers for visual checks)
// ==========================================
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'];

function composite(year) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate(year + '-06-01', year + '-09-16')
    .linkCollection(csPlus, ['cs_cdf'])
    .map(function (img) {
      return img.updateMask(img.select('cs_cdf').gte(0.6));
    })
    .select(BANDS)
    .median()
    .clip(roi);
}

function addIndices(img) {
  return img.addBands([
    img.normalizedDifference(['B8', 'B12']).rename('NBR'),
    img.normalizedDifference(['B8', 'B4']).rename('NDVI')
  ]);
}

var before = addIndices(composite(2019));
var after = addIndices(composite(2024));
var dnbr = before.select('NBR').subtract(after.select('NBR')).rename('dNBR');

// ==========================================
// 5. VISUAL VERIFICATION
// ==========================================
Map.setOptions('SATELLITE');
Map.centerObject(roi, 11);
var rgb = {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000};
Map.addLayer(before, rgb, 'Sentinel-2 summer 2019', false);
Map.addLayer(after, rgb, 'Sentinel-2 summer 2024', false);
Map.addLayer(dnbr, {min: -0.2, max: 0.8, palette: ['white', 'yellow', 'red']}, 'dNBR', false);
Map.addLayer(label.updateMask(label.neq(255)), {min: 0, max: 1, palette: ['004D1A', '00FFFF']},
  'Label (green = stable, cyan = clear-cut)', true);
Map.addLayer(roi, {color: 'white'}, 'SilvaScan AOI T-01', true, 0.3);

// ==========================================
// 6. EXPORT
// ==========================================
// Label raster
Export.image.toDrive({
  image: label,
  description: 'silvascan_label_2020_2024_min05ha',
  folder: 'silvascan',
  region: exportRegion,
  crs: CRS,
  crsTransform: GRID,
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});

// Features were exported once; set EXPORT_FEATURES = true to export them again
var EXPORT_FEATURES = false;
if (EXPORT_FEATURES) {
  var features = before.regexpRename('$', '_pre')
    .addBands(after.regexpRename('$', '_post'))
    .addBands(dnbr)
    .toFloat();
  Export.image.toDrive({
    image: features,
    description: 'silvascan_features_2019_2024',
    folder: 'silvascan',
    region: exportRegion,
    crs: CRS,
    crsTransform: GRID,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
}