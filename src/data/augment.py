"""P1-06: random flips and 90-degree rotations for U-Net training patches.

A satellite image is taken from above, so it has no natural "up". Rotating a
patch by 90 degrees or mirroring it gives another realistic example of the
same forest. A square has 8 such symmetries (4 rotations, each with or without
a mirror). Each training sample gets one of them at random, with equal odds,
so the unchanged patch is one of the 8.

The same transform is applied to the image, the target and the valid mask, so
every label stays on its pixel. Use this on train patches only: validation and
test patches must stay unchanged.

Randomness comes from PyTorch. train_unet.py calls torch.manual_seed(seed), so
the same seed gives the same sequence of transforms.
"""

import torch

N_VARIANTS = 8
SAMPLE_KEYS = ('image', 'target', 'valid_mask')
# Only the last two dimensions (height, width) move. The first dimension
# (the 17 bands of the image, or the single channel of target and mask)
# is never touched, so the band order is kept.
SPATIAL_DIMS = (-2, -1)


def apply_variant(tensor, variant):
    """Return variant 0-7 of a (..., H, W) tensor whose H x W is square.

    0-3: rotate by 0, 90, 180 or 270 degrees (counter-clockwise).
    4-7: mirror left-right, then rotate by 0, 90, 180 or 270 degrees.
    Always returns a new tensor; the input is not changed.
    """
    if not 0 <= variant < N_VARIANTS:
        raise ValueError(f'variant must be 0-{N_VARIANTS - 1}, got {variant}.')
    if tensor.ndim < 2 or tensor.shape[-1] != tensor.shape[-2]:
        raise ValueError(f'Expected a square (..., H, W) tensor, got shape {tuple(tensor.shape)}.')
    if variant >= 4:
        tensor = torch.flip(tensor, dims=(-1,))
    return torch.rot90(tensor, k=variant % 4, dims=SPATIAL_DIMS).contiguous()


def random_flip_rotate(sample, generator=None):
    """Apply one random variant to a sample from UNetPatchDataset.

    sample: dict with 'image' (C,H,W), 'target' (1,H,W) and 'valid_mask'
        (1,H,W). All three get the same variant. Other keys are copied as-is.
    generator: optional torch.Generator. None uses the global PyTorch random
        generator, which train_unet.py seeds with torch.manual_seed.
    Returns a new dict; the input tensors are not changed.
    """
    missing = [key for key in SAMPLE_KEYS if key not in sample]
    if missing:
        raise KeyError(f'Sample is missing {missing}.')
    sizes = {tuple(sample[key].shape[-2:]) for key in SAMPLE_KEYS}
    if len(sizes) != 1:
        raise ValueError(f'Image, target and valid_mask must have the same H x W, got {sorted(sizes)}.')

    # One draw per sample, shared by all three tensors.
    variant = int(torch.randint(N_VARIANTS, (1,), generator=generator))
    augmented = dict(sample)
    for key in SAMPLE_KEYS:
        augmented[key] = apply_variant(sample[key], variant)
    return augmented
