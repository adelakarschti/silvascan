"""P2 loading and normalization of P1's raw U-Net patches.

P1 preserves missing feature values as NaN in X_*.npy. Normalize finite
values and fill missing entries with zero afterward, without reading GeoTIFFs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import BAND_NAMES, BLOCK, IGNORE, ROOT, SPLIT_CSV
from src.data.augment import random_flip_rotate


def normalize_patch(values, mean, std):
    """Standardize raw (C,H,W) features; replace missing entries with zero.

    Statistics must use the same raw units as values. Do not divide reflectance
    by 10000 separately unless the corresponding means/stds are also scaled.
    """
    values = np.asarray(values, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    if values.ndim != 3 or mean.shape[0] != values.shape[0] or std.shape != mean.shape:
        raise ValueError('Expected matching channel counts for values, mean and std.')
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Normalization statistics must be finite, with positive std.')
    valid = np.isfinite(values)
    normalized = np.zeros_like(values)
    np.subtract(values, mean, out=normalized, where=valid)
    np.divide(normalized, std, out=normalized, where=valid)
    if not np.isfinite(normalized).all():
        raise ValueError('Nonfinite normalized values; check input units and statistics.')
    return normalized, valid.all(axis=0)


class UNetPatchDataset(Dataset):
    """Return image, binary target and loss mask; optional train-only augmentation.

    Both Dice and BCE in MaskedDiceBCELoss use valid_mask. Replacing
    ignored targets with zero alone does not exclude them from the loss.
    """

    def __init__(self, split, patch_dir=None, *, augment=False, preload=False):
        if split not in ('train', 'val'):
            raise ValueError('This training dataset supports train and val only.')
        if augment and split != 'train':
            raise ValueError('Augmentation is allowed only for train.')
        self.augment = augment
        patch_dir = Path(patch_dir or ROOT / 'data/processed/patches_p128_s36')
        params = json.loads((patch_dir / 'params.json').read_text())
        if params.get('format_version') != 2 or params.get('missing_values') != 'nan':
            raise ValueError(
                'Legacy patches replaced missing values with zero. '
                'Regenerate them with: python src/data/make_patches.py'
            )
        mmap_mode = None if preload else 'r'
        self.features = np.load(patch_dir / f'X_{split}.npy', mmap_mode=mmap_mode)
        self.labels = np.load(patch_dir / f'y_{split}.npy', mmap_mode=mmap_mode)
        self.meta = pd.read_csv(patch_dir / f'meta_{split}.csv')
        stats = json.loads((patch_dir / 'norm_stats.json').read_text())
        if stats['bands'] != BAND_NAMES:
            raise ValueError('Normalization band order does not match the data contract.')
        self.mean, self.std = stats['mean'], stats['std']
        if self.features.ndim != 4 or self.features.shape[1] != len(BAND_NAMES):
            raise ValueError('Expected patches shaped (N,17,H,W).')
        n, _, h, w = self.features.shape
        if self.labels.shape != (n, h, w) or len(self.meta) != n:
            raise ValueError('Patch arrays and metadata do not align.')
        blocks = pd.read_csv(SPLIT_CSV).set_index('block_id')
        for row in self.meta.itertuples():
            block = blocks.loc[row.block_id]
            if (row.split != split or block.split != split or
                    not (block.row <= row.row and row.row + h <= block.row + BLOCK and
                         block.col <= row.col and row.col + w <= block.col + BLOCK)):
                raise ValueError('Patch crosses a block boundary or belongs to another split.')

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, index):
        values = np.array(self.features[index], copy=True)
        labels = np.array(self.labels[index], copy=True)
        image, feature_valid = normalize_patch(values, self.mean, self.std)
        if not np.isin(labels, [0, 1, IGNORE]).all():
            raise ValueError('Unexpected label code.')
        valid = np.isin(labels, [0, 1]) & feature_valid
        target = np.where(valid, labels, 0).astype(np.float32)
        sample = {
            'image': torch.from_numpy(image),
            'target': torch.from_numpy(target[None]),
            'valid_mask': torch.from_numpy(valid[None]),
        }
        return random_flip_rotate(sample) if self.augment else sample
