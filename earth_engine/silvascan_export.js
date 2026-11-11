// ==========================================
// 1. ZONA DE STUDIU SILVASCAN (T-01)
// ==========================================
var roi = ee.Geometry.BBox(25.0, 47.2, 25.26, 47.38);

// ==========================================
// 2. DATE HANSEN SI DEFINITII
// ==========================================
var hansen = ee.Image('UMD/hansen/global_forest_change_2024_v1_12');
var treeCover2000 = hansen.select(['treecover2000']);
var lossYear = hansen.select(['lossyear']);

var MIN_HA = 0.5;  // suprafata minima a unui clear-cut (ha)

// Pierdere 2020-2024 pe teren cu >=30% acoperire in 2000
var lossMask = lossYear.gte(20).and(lossYear.lte(24))
  .and(treeCover2000.gte(30)).selfMask();

// Padure stabila: >=30% acoperire in 2000 si nicio pierdere pana in 2024
var stable = treeCover2000.gte(30).and(lossYear.eq(0));

// ==========================================
// 3. PETE DE PIERDERE (aceeasi metoda ca in tabelul de praguri)
// ==========================================
var patches = lossMask.reduceToVectors({
  geometry: roi,
  scale: 30,
  crs: hansen.select('lossyear').projection(),
  geometryType: 'polygon',
  eightConnected: true,
  maxPixels: 1e9
});

patches = patches.map(function (f) {
  return f.set('ha', f.geometry().area(1).divide(10000));
});

var bigPatches = patches.filter(ee.Filter.gte('ha', MIN_HA));
var smallPatches = patches.filter(ee.Filter.lt('ha', MIN_HA));

// Verificare: asteptam ~346 pete / ~754.2 ha si ~568 pete / ~118.4 ha
print('Pete >= 0.5 ha (nr, ha):', bigPatches.size(), bigPatches.aggregate_sum('ha'));
print('Pete < 0.5 ha (nr, ha):', smallPatches.size(), smallPatches.aggregate_sum('ha'));

// ==========================================
// 4. ETICHETE: 1 = clear-cut (>=0.5 ha), 0 = padure stabila, rest = ignorat
// ==========================================
var clearcut = ee.Image().byte().paint(bigPatches, 1).unmask(0).eq(1);
var label = ee.Image(0).where(clearcut, 1)
  .updateMask(clearcut.or(stable)).rename('label').clip(roi);

// ==========================================
// 5. COMPOZITE SENTINEL-2 (mediana de vara, masca de nori Cloud Score+)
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
// 6. VERIFICARE VIZUALA
// ==========================================
Map.setOptions('SATELLITE');
Map.centerObject(roi, 11);

var rgb = {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000};
Map.addLayer(before, rgb, 'Sentinel-2 vara 2019', false);
Map.addLayer(after, rgb, 'Sentinel-2 vara 2024', false);
Map.addLayer(dnbr, {min: -0.2, max: 0.8, palette: ['white', 'yellow', 'red']}, 'dNBR', false);
Map.addLayer(label.eq(0).selfMask(), {palette: ['004D1A']}, 'Eticheta 0: padure stabila', false);
Map.addLayer(label.updateMask(label), {palette: ['00FFFF']}, 'Eticheta 1: clear-cut >= 0.5 ha', true);
Map.addLayer(smallPatches, {color: 'yellow'}, 'Pete < 0.5 ha (ignorate)', false);
Map.addLayer(roi, {color: 'white'}, 'Zona SilvaScan T-01', true, 0.3);

// ==========================================
// 7. EXPORT (o singura persoana, o singura data, din fila Tasks)
// ==========================================
var features = before.regexpRename('$', '_pre')
  .addBands(after.regexpRename('$', '_post'))
  .addBands(dnbr)
  .toFloat();

var exportParams = {
  region: roi,
  scale: 10,
  crs: 'EPSG:32635',
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF',
  folder: 'silvascan'
};

Export.image.toDrive(Object.assign({
  image: features,
  description: 'silvascan_features_2019_2024'
}, exportParams));

// 1 = clear-cut, 0 = padure stabila, 255 = ignorat
Export.image.toDrive(Object.assign({
  image: label.unmask(255).toUint8(),
  description: 'silvascan_label_2020_2024_min05ha'
}, exportParams));