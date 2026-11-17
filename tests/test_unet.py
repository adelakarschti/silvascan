"""Architecture and loss checks, without model training or energy tracking."""
import unittest

import torch

from src.models.unet import UNet
from src.models.unet_loss import MaskedDiceBCELoss


class UNetTests(unittest.TestCase):
    def test_output_shape_and_backward(self):
        torch.manual_seed(42)
        model = UNet()
        image = torch.randn(1, 17, 64, 64)
        logits = model(image)
        self.assertEqual(logits.shape, (1, 1, 64, 64))
        target = torch.zeros_like(logits)
        target[:, :, 10:20, 10:20] = 1
        loss = MaskedDiceBCELoss()(logits, target, torch.ones_like(target, dtype=torch.bool))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_alternative_width_and_invalid_shape(self):
        model = UNet(base_channels=32)
        with torch.no_grad():
            self.assertEqual(model(torch.zeros(1,17,128,128)).shape, (1,1,128,128))
        with self.assertRaises(ValueError):
            model(torch.zeros(1,17,127,128))

    def test_hand_calculated_loss(self):
        logits = torch.zeros(1,1,1,2)
        target = torch.tensor([[[[0.,1.]]]])
        loss = MaskedDiceBCELoss()(logits, target, torch.ones_like(target,dtype=torch.bool))
        expected = 0.5 * torch.log(torch.tensor(2.)) + 0.5 * (1 - 2/3)
        torch.testing.assert_close(loss, expected)

    def test_masked_entries_do_not_change_loss_or_gradient(self):
        logits = torch.tensor([[[[0.,1.,float('nan'),100.]]]],requires_grad=True)
        target = torch.tensor([[[[0.,1.,float('nan'),255.]]]])
        mask = torch.tensor([[[[True,True,False,True]]]])
        criterion = MaskedDiceBCELoss()
        loss = criterion(logits,target,mask)
        reference = criterion(logits[:,:,:,:2],target[:,:,:,:2],mask[:,:,:,:2])
        torch.testing.assert_close(loss,reference)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0,0,0,2:].tolist(),[0.,0.])

    def test_all_ignored_and_no_positive_labels(self):
        logits = torch.full((1,1,2,2),float('nan'),requires_grad=True)
        target = torch.full_like(logits,255)
        loss = MaskedDiceBCELoss()(logits,target,torch.zeros_like(logits,dtype=torch.bool))
        self.assertEqual(loss.item(),0)
        loss.backward()
        self.assertTrue((logits.grad==0).all())
        scores=torch.zeros(1,1,2,2,requires_grad=True)
        loss=MaskedDiceBCELoss()(scores,torch.zeros_like(scores),torch.ones_like(scores,dtype=torch.bool))
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(scores.grad).all())

    def test_correct_predictions_have_lower_loss(self):
        target=torch.tensor([[[[0.,1.]]]])
        good=torch.tensor([[[[-12.,12.]]]])
        mask=torch.ones_like(target,dtype=torch.bool)
        criterion=MaskedDiceBCELoss()
        self.assertLess(criterion(good,target,mask).item(),criterion(-good,target,mask).item())


if __name__ == '__main__':
    unittest.main()
