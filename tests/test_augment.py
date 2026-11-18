"""Checks for P1-06 augmentation: one shared transform, no band mixing, reproducible."""
import unittest

import torch

from src.data.augment import N_VARIANTS, apply_variant, random_flip_rotate

SIZE = 8
BANDS = 17
CLEARCUT_PIXEL = (1, 5)   # off-centre, so every variant moves it somewhere else
IGNORED_PIXEL = (6, 2)


def make_sample():
    """Small sample where each image value encodes its band and its pixel."""
    pixel_id = torch.arange(SIZE * SIZE, dtype=torch.float32).reshape(SIZE, SIZE)
    image = torch.stack([band * 1000 + pixel_id for band in range(BANDS)])
    target = torch.zeros(1, SIZE, SIZE)
    target[0, CLEARCUT_PIXEL[0], CLEARCUT_PIXEL[1]] = 1
    valid_mask = torch.ones(1, SIZE, SIZE, dtype=torch.bool)
    valid_mask[0, IGNORED_PIXEL[0], IGNORED_PIXEL[1]] = False
    return {'image': image, 'target': target, 'valid_mask': valid_mask}


def pixel_id(row, col):
    return row * SIZE + col


def which_variant(augmented_image, original_image):
    matches = [v for v in range(N_VARIANTS)
               if torch.equal(augmented_image, apply_variant(original_image, v))]
    assert len(matches) == 1, matches
    return matches[0]


class ApplyVariantTests(unittest.TestCase):
    def test_variant_0_is_unchanged_and_all_8_differ(self):
        image = make_sample()['image']
        variants = [apply_variant(image, v) for v in range(N_VARIANTS)]
        self.assertTrue(torch.equal(variants[0], image))
        for a in range(N_VARIANTS):
            for b in range(a + 1, N_VARIANTS):
                self.assertFalse(torch.equal(variants[a], variants[b]), (a, b))

    def test_rotation_direction_and_mirror(self):
        grid = torch.tensor([[1, 2], [3, 4]])
        self.assertEqual(apply_variant(grid, 1).tolist(), [[2, 4], [1, 3]])  # 90 deg counter-clockwise
        self.assertEqual(apply_variant(grid, 4).tolist(), [[2, 1], [4, 3]])  # mirror left-right

    def test_undoing_a_variant_returns_the_original(self):
        image = make_sample()['image']
        quarter = image
        for _ in range(4):
            quarter = apply_variant(quarter, 1)
        self.assertTrue(torch.equal(quarter, image))
        self.assertTrue(torch.equal(apply_variant(apply_variant(image, 4), 4), image))

    def test_bands_are_never_mixed(self):
        image = make_sample()['image']
        expected_offsets = (torch.arange(BANDS, dtype=torch.float32) * 1000)[:, None, None]
        for v in range(N_VARIANTS):
            out = apply_variant(image, v)
            # Band c still holds only band-c values, and every pixel keeps its
            # 17 values together (same pixel id in every band).
            self.assertTrue(torch.equal(out - out[0:1], expected_offsets.expand_as(out)), v)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            apply_variant(torch.zeros(17, 8, 9), 1)
        with self.assertRaises(ValueError):
            apply_variant(torch.zeros(17, 8, 8), N_VARIANTS)
        with self.assertRaises(ValueError):
            apply_variant(torch.zeros(17, 8, 8), -1)


class RandomFlipRotateTests(unittest.TestCase):
    def test_labels_and_mask_follow_their_pixels(self):
        sample = make_sample()
        generator = torch.Generator().manual_seed(0)
        seen = set()
        for _ in range(200):
            out = random_flip_rotate(sample, generator)
            band0 = out['image'][0]
            # Where did the clear-cut pixel and the ignored pixel land in the image?
            clearcut_at = (band0 == pixel_id(*CLEARCUT_PIXEL)).nonzero().tolist()
            ignored_at = (band0 == pixel_id(*IGNORED_PIXEL)).nonzero().tolist()
            self.assertEqual(out['target'][0].nonzero().tolist(), clearcut_at)
            self.assertEqual((~out['valid_mask'][0]).nonzero().tolist(), ignored_at)
            seen.add(which_variant(out['image'], sample['image']))
        self.assertEqual(seen, set(range(N_VARIANTS)))

    def test_shapes_dtypes_and_input_unchanged(self):
        sample = make_sample()
        before = {key: value.clone() for key, value in sample.items()}
        out = random_flip_rotate(sample, torch.Generator().manual_seed(1))
        for key in before:
            self.assertTrue(torch.equal(sample[key], before[key]), key)
            self.assertEqual(out[key].shape, before[key].shape, key)
            self.assertEqual(out[key].dtype, before[key].dtype, key)

    def test_same_seed_gives_same_transforms(self):
        sample = make_sample()

        def sequence(seed):
            torch.manual_seed(seed)   # what train_unet.py does
            return [which_variant(random_flip_rotate(sample)['image'], sample['image'])
                    for _ in range(40)]

        self.assertEqual(sequence(42), sequence(42))
        self.assertNotEqual(sequence(42), sequence(7))

    def test_variants_are_drawn_evenly(self):
        sample = {'image': torch.zeros(1, 2, 2), 'target': torch.zeros(1, 2, 2),
                  'valid_mask': torch.ones(1, 2, 2, dtype=torch.bool)}
        generator = torch.Generator().manual_seed(0)
        draws = torch.randint(N_VARIANTS, (800,), generator=generator)
        counts = torch.bincount(draws, minlength=N_VARIANTS).tolist()
        self.assertTrue(all(70 <= c <= 130 for c in counts), counts)
        # random_flip_rotate draws exactly like this, one number per call.
        generator = torch.Generator().manual_seed(0)
        expected_first = int(torch.randint(N_VARIANTS, (1,), generator=generator))
        grid = torch.arange(4.).reshape(1, 2, 2)
        out = random_flip_rotate(dict(sample, image=grid), torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(out['image'], apply_variant(grid, expected_first)))

    def test_extra_keys_are_kept(self):
        sample = dict(make_sample(), patch_index=3)
        out = random_flip_rotate(sample, torch.Generator().manual_seed(0))
        self.assertEqual(out['patch_index'], 3)

    def test_rejects_bad_samples(self):
        sample = make_sample()
        with self.assertRaises(KeyError):
            random_flip_rotate({'image': sample['image'], 'target': sample['target']})
        with self.assertRaises(ValueError):
            random_flip_rotate(dict(sample, target=torch.zeros(1, SIZE - 1, SIZE - 1)))


if __name__ == '__main__':
    unittest.main()
