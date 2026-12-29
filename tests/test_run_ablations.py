import unittest

import numpy as np

from config import ABLATIONS, Config
from run_ablations import BATCH, LENGTH, VAL_BATCHES, batches


class AblationTests(unittest.TestCase):
    def test_paired_training_and_fixed_holdout(self):
        data = np.arange(100_000)
        train, val = batches(data, 20, 7)
        same, _ = batches(data, 20, 7)
        other, held_out = batches(data, 20, 8)
        np.testing.assert_array_equal(same, train)
        self.assertFalse(np.array_equal(train, other))
        np.testing.assert_array_equal(held_out, val)
        self.assertEqual(val.shape, (VAL_BATCHES, BATCH * LENGTH + 1))
        self.assertLess(train.max(), 90_000)
        self.assertGreaterEqual(val.min(), 90_000)
        self.assertEqual(np.unique(train[:, 1:]).size, 20 * BATCH * LENGTH)
        for steps in (0, 1000):
            with self.assertRaises(ValueError):
                batches(data, steps, 7)

    def test_presets_change_one_setting(self):
        default = Config()
        self.assertEqual(Config(**ABLATIONS["baseline"]), default)
        for name, overrides in ABLATIONS.items():
            if name != "baseline":
                changed = vars(Config(**overrides)).items() - vars(default).items()
                self.assertEqual(len(changed), 1, name)

    def test_invalid_settings(self):
        for changes in (
            {"load_balance_loss_coeff": -1},
            {"z_loss_coeff": float("nan")},
            {"aux_loss_reduction": "max"},
            {"value_residual_mode": "invalid"},
            {"value_residual_mode": "interpolate", "value_residual_init": 2},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Config(**changes)
