# for verifying if the raw data and labels correspond.
from pathlib import Path
import rasterio
import numpy as np

# goes up in the parent directory
ROOT_DIR = Path(__file__).resolve().parents[2]

features_path = ROOT_DIR / "data" / "raw" / "silvascan_features_2019_2024.tif"
labels_path = ROOT_DIR / "data" / "labels" / "silvascan_label_2020_2024_min05ha_v2.tif"

with rasterio.open(features_path) as a, rasterio.open(labels_path) as b:
    print("crs:", a.crs == b.crs) # should show true
    print("transform:", a.transform == b.transform) # should show true
    print("dimensions:", (a.width, a.height) == (b.width, b.height)) # should show true
    print("transform features:\n", a.transform)
    print("transform labels:\n", b.transform)
    
    #verifying classes and no. of pixels in labels
    # should have values 0,1 and 255(ignored) and around 75k values of 1
    lab = b.read(1)
    values, number_pixels = np.unique(lab, return_counts=True)
    print("unique values labels:", dict(zip(values, number_pixels)))