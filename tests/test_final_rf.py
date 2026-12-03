import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import joblib
import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.models.final_rf import SOURCE, frozen_parameters, run_seed
from src.models.random_forest import FEATURE_SCALE, balanced_indices


class FinalRFTests(unittest.TestCase):
    def test_existing_configuration_and_seed_sampling(self):
        p=frozen_parameters(SOURCE)
        self.assertEqual((p['n_estimators'],p['max_depth'],p['min_samples_leaf'],p['n_jobs']),(200,12,5,2))
        y=np.zeros((10,10),dtype='uint8');y[:1,:5]=1
        train=np.zeros_like(y,dtype=bool);train[:8]=True
        a=balanced_indices(y,train,43);b=balanced_indices(y,train,44)
        self.assertTrue(train.ravel()[a].all())
        self.assertEqual(int((y.ravel()[a]==1).sum()),5)
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(a,balanced_indices(y,train,43))

    def test_fit_export_and_checkpoint_roundtrip(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(10,10,17)).astype('float32')
        y=np.zeros((10,10),dtype='uint8');y[:2]=1;y[-1,-1]=255
        valid=y!=255; train=np.zeros_like(valid);train[:8]=True
        profile=dict(driver='GTiff',height=10,width=10,count=17,dtype='float32',
                     crs='EPSG:32635',transform=from_origin(348510,5249340,10,10))
        args=SimpleNamespace(measure_energy=False,machine_label='test',profile=profile)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'seed_43'
            report=run_seed(args,out,43,frozen_parameters(SOURCE),X,y,valid,train)
            self.assertEqual(report['status'],'complete')
            self.assertFalse(report['selection_during_run'])
            self.assertFalse(report['test_evaluated'])
            model=joblib.load(out/'random_forest_43.joblib')['model']
            self.assertEqual(model.random_state,43)
            self.assertEqual(len(model.estimators_),200)
            with rasterio.open(out/'pred_random_forest_43.tif') as f:
                pred=f.read(1)
                self.assertEqual(f.transform,profile['transform'])
            np.testing.assert_array_equal(pred!=255,valid)
            np.testing.assert_array_equal(pred[valid],model.predict(X[valid]*FEATURE_SCALE))


if __name__=='__main__': unittest.main()
