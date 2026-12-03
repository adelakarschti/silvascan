"""Final inference coverage, boundaries, checkpoint roundtrip and fixed training."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
import torch
from torch import nn
from torch.utils.data import Dataset

from src.models.final_unet import CONFIG, predict_full_raster, run_seed
from src.models.common import valid_mask


class Identity(nn.Module):
    def forward(self, image): return image[:,:1]


class TinyModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.head=nn.Conv2d(17,1,1)
    def forward(self, image): return self.head(image)


class TinyDataset(Dataset):
    mean=[0.0]*17
    std=[1.0]*17
    def __len__(self): return 2
    def __getitem__(self,index):
        return dict(image=torch.ones(17,16,16)*(index+1),
                    target=torch.ones(1,16,16)*index,
                    valid_mask=torch.ones(1,16,16,dtype=torch.bool))


class FinalTests(unittest.TestCase):
    def test_partial_edges_unassigned_blocks_and_invalid_mask(self):
        X=np.ones((203,207,17),dtype='float32')
        X[:,200:,0]=-2
        X[202,206,1]=np.nan
        y=np.zeros((203,207),dtype='uint8'); y[2,3]=255
        eligible=valid_mask(X,y)
        result=predict_full_raster(Identity(),X,eligible,[0]*17,[1]*17,'cpu')
        expected=(X[:,:,0]>=0).astype('uint8');expected[~eligible]=255
        np.testing.assert_array_equal(result,expected)
        np.testing.assert_array_equal(result!=255,eligible)

    def test_full_fixed_fit_checkpoint_reload_and_two_phase_boundaries(self):
        events=[]
        measured_repeats=[]
        class Tracker:
            def __init__(self,out,method,phase,seed,repeat,machine):
                self.phase=phase
                measured_repeats.append((seed,repeat,phase))
            def __enter__(self): events.append(('start',self.phase))
            def __exit__(self,*args): events.append(('stop',self.phase))
        X=np.ones((17,19,17),dtype='float32')
        y=np.zeros((17,19),dtype='uint8'); y[0,0]=255
        eligible=valid_mask(X,y)
        profile=dict(driver='GTiff',height=17,width=19,count=17,dtype='float32',
                     crs='EPSG:32635',transform=from_origin(348510,5249340,10,10))
        args=SimpleNamespace(device='cpu',measure_energy=True,machine_label='test',energy_repeats=5)
        real_save=torch.save
        def save(*args,**kwargs):
            self.assertEqual(events[-1],('stop','training'))
            return real_save(*args,**kwargs)
        with tempfile.TemporaryDirectory() as folder, \
             patch('src.models.final_unet.UNet',TinyModel), \
             patch('src.models.final_unet.INFERENCE_BATCH_SECONDS',0), \
             patch('src.models.final_unet.PowerMetrics',Tracker), \
             patch('src.models.final_unet.torch.save',side_effect=save):
            out=Path(folder)/'seed_42'
            report=run_seed(args,out,42,TinyDataset(),X,eligible,profile)
            self.assertEqual([h['epoch'] for h in report['history']],list(range(1,12)))
            self.assertEqual(report['configuration'],CONFIG)
            self.assertFalse(report['test_evaluated'])
            self.assertEqual(report['status'],'complete')
            checkpoint=torch.load(out/'unet_42.pt',weights_only=True)
            self.assertEqual(checkpoint['epoch'],11)
            restored=TinyModel(); restored.load_state_dict(checkpoint['model_state_dict'])
            expected=predict_full_raster(restored,X,eligible,[0]*17,[1]*17,'cpu')
            with rasterio.open(out/'pred_unet_42.tif') as raster:
                np.testing.assert_array_equal(raster.read(1),expected)
                self.assertEqual(raster.transform,profile['transform'])
                self.assertEqual(raster.nodata,255)
            self.assertTrue((out/'report.json').exists())
            self.assertEqual(events,[('start','training'),('stop','training'),
                                     ('start','inference'),('stop','inference')])
            second=Path(folder)/'repeat_2'
            report2=run_seed(args,second,42,TinyDataset(),X,eligible,profile,repeat=2)
            self.assertEqual(report2['repeat'],2)
            self.assertIn('Fixed-seed',report2['seed_experiment'])
            checkpoint2=torch.load(second/'unet_42.pt',weights_only=True)
            for key in checkpoint['model_state_dict']:
                torch.testing.assert_close(checkpoint['model_state_dict'][key],checkpoint2['model_state_dict'][key],rtol=0,atol=0)
            self.assertEqual(measured_repeats,[(42,1,'training'),(42,1,'inference'),
                                               (42,2,'training'),(42,2,'inference')])


if __name__=='__main__': unittest.main()
