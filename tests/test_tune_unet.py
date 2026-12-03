"""Selection across epochs uses validation and preserves best CPU weights."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.models.tune_unet import fit_trial


class TuningTests(unittest.TestCase):
    def test_best_epoch_is_preserved_when_later_epochs_worsen_or_tie(self):
        model = torch.nn.Linear(1, 1, bias=False)
        truth = np.zeros((200,200), dtype='uint8')
        truth[:100] = 1
        loaded = [(0,0,np.zeros((17,200,200)),truth)]
        predictions = [1-truth, truth, truth, 1-truth, 1-truth]
        epochs = []

        def train(*args, epoch, epochs):
            with torch.no_grad(): model.weight.fill_(epoch)
            return {'epoch':epoch}

        with patch('src.models.tune_unet.train_one_epoch', side_effect=train) as train_mock, \
             patch('src.models.tune_unet.validation_patch_loss', return_value=0.5), \
             patch('src.models.tune_unet.predict_validation', side_effect=predictions):
            history, best, state, pred = fit_trial(model, [], [], None, loaded, {},
                                                  None, None, 'cpu', 5, 4)
        self.assertEqual(len(history),5)
        self.assertEqual(best,2)
        self.assertEqual(state['weight'].item(),2)
        self.assertEqual(model.weight.item(),5)
        self.assertEqual(history[1]['validation']['n_pixels_evaluated'],40000)
        np.testing.assert_array_equal(pred,truth)
        self.assertEqual([call.kwargs['epoch'] for call in train_mock.call_args_list], [1,2,3,4,5])
        # A saved checkpoint can actually restore the selected state.
        model.load_state_dict(state)
        self.assertEqual(model.weight.item(),2)


if __name__ == '__main__':
    unittest.main()
