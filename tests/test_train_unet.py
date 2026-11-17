"""Small synthetic checks for the one-epoch runner and overlap reconstruction."""
import unittest
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn

from src.models.train_unet import predict_block, window_offsets, train_one_epoch, validation_patch_loss, json_safe
from src.models.unet_loss import MaskedDiceBCELoss


class IdentityLogits(nn.Module):
    def forward(self, x):
        return x[:, :1]


class RunnerTests(unittest.TestCase):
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
