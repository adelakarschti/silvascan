"""Small synthetic checks for the one-epoch runner and overlap reconstruction."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.train_unet import predict_block, window_offsets, train_one_epoch, validation_patch_loss, json_safe, smoke_phase, predict_validation
from src.models.unet_data import UNetPatchDataset
from src.data.augment import apply_variant
from src.models.unet_loss import MaskedDiceBCELoss


class IdentityLogits(nn.Module):
    def forward(self, x):
        return x[:, :1]


class RunnerTests(unittest.TestCase):
    def test_loader_augmentation_moves_image_target_and_mask_together(self):
        dataset = UNetPatchDataset.__new__(UNetPatchDataset)
        dataset.mean, dataset.std = [0] * 17, [1] * 17
        dataset.features = np.arange(17*16*16, dtype='float32').reshape(1,17,16,16)
        dataset.labels = np.zeros((1,16,16), dtype='uint8')
        dataset.labels[0,2,3] = 1
        dataset.labels[0,7,8] = 255
        dataset.features[0,0,5,6] = np.nan
        dataset.augment = False
        original = dataset[0]
        dataset.augment = True
        with patch('src.data.augment.torch.randint', return_value=torch.tensor([5])):
            augmented = dataset[0]
        for key in original:
            torch.testing.assert_close(augmented[key], apply_variant(original[key], 5))
        dataset.augment = False
        for key in original:
            torch.testing.assert_close(dataset[0][key], original[key])
        with self.assertRaisesRegex(ValueError, 'only for train'):
            UNetPatchDataset('val', augment=True)

    def test_mps_measurement_boundaries_and_failure_propagation(self):
        events = []
        class Tracker:
            def __enter__(self): events.append('start'); return self
            def __exit__(self, typ, exc, tb): events.append(('stop', typ)); return False
        args = SimpleNamespace(output_dir=Path('/tmp/test'), seed=42, repeat=1,
                               machine_label='test', measure_energy=True)
        with patch('src.models.train_unet.PowerMetrics', return_value=Tracker()) as factory, \
             patch('src.models.train_unet.torch.mps.synchronize', side_effect=lambda: events.append('sync')):
            with self.assertRaisesRegex(ValueError, 'failed'):
                with smoke_phase(args, 'training', 'mps'):
                    events.append('work')
                    raise ValueError('failed')
        self.assertEqual(events, ['sync','start','work','sync',('stop',ValueError)])
        self.assertEqual(factory.call_args.args[1], 'unet_smoke')
        args.measure_energy = False
        with patch('src.models.train_unet.PowerMetrics') as factory, \
             patch('src.models.train_unet.torch.mps.synchronize') as sync:
            with smoke_phase(args, 'training', 'cpu'): pass
            factory.assert_not_called()
            sync.assert_not_called()

    def test_in_memory_validation_keeps_mask_and_other_blocks_ignored(self):
        raw = np.zeros((17,200,200), dtype='float32')
        raw[0] = 2
        raw[0,4,5] = np.nan
        truth = np.zeros((200,200),dtype='uint8')
        truth[6,7] = 255
        dataset = SimpleNamespace(features=np.empty((0,17,128,128)), mean=[0]*17, std=[1]*17)
        with patch('src.models.train_unet.save_prediction') as save:
            result = predict_validation(IdentityLogits(), dataset, [(0,0,raw,truth)],
                                        dict(height=400,width=200), 36, 4, 'cpu')
            save.assert_not_called()
        self.assertEqual(result[0,0],1)
        self.assertEqual(result[4,5],255)
        self.assertEqual(result[6,7],255)
        self.assertTrue((result[200:]==255).all())

    def test_overlaps_and_edges_reconstruct_every_pixel(self):
        image=np.zeros((17,200,200),dtype='float32')
        image[0]=np.linspace(-3,3,40000,dtype='float32').reshape(200,200)
        actual=predict_block(IdentityLogits(),image,128,36,4,'cpu')
        expected=1/(1+np.exp(-image[0]))
        np.testing.assert_allclose(actual,expected,atol=2e-7)
        self.assertEqual(window_offsets(200,128,36),[0,36,72])
        with self.assertRaises(ValueError): window_offsets(200,64,100)

    def test_one_pass_skips_empty_masks_and_validation_keeps_weights(self):
        model=nn.Conv2d(17,1,1)
        optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.1)
        original_step=optimizer.step
        optimizer.step=Mock(wraps=original_step)
        batch={'image':torch.ones(1,17,16,16),'target':torch.ones(1,1,16,16),
               'valid_mask':torch.ones(1,1,16,16,dtype=torch.bool)}
        ignored={**batch,'valid_mask':torch.zeros_like(batch['valid_mask'])}
        result=train_one_epoch(model,[ignored,batch],optimizer,MaskedDiceBCELoss(),'cpu')
        self.assertEqual(result['patches_seen'],2)
        self.assertEqual(result['optimizer_steps'],1)
        self.assertEqual(result['skipped_batches'],1)
        self.assertEqual(optimizer.step.call_count,1)
        before={k:v.clone() for k,v in model.state_dict().items()}
        validation_patch_loss(model,[batch],MaskedDiceBCELoss(),'cpu')
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,before[k])

    def test_nan_metrics_are_serializable(self):
        self.assertEqual(json_safe({'precision':float('nan'),'f1':0.}),{'precision':None,'f1':0.})


if __name__=='__main__': unittest.main()
