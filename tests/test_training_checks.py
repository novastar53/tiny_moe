import math
import unittest

from training_checks import checked_losses


class LossChecksTests(unittest.TestCase):
    def test_nonfinite_losses_identify_phase_metric_and_step(self):
        names = ("loss", "logits_loss", "load_balance_loss", "z_loss")
        for phase, metrics in (("training", names), ("validation", names[:2])):
            losses = (1.0,) * len(metrics)
            self.assertEqual(checked_losses(42, phase, losses), losses)
            for i, metric in enumerate(metrics):
                for invalid in (math.nan, math.inf, -math.inf):
                    with self.subTest(phase=phase, metric=metric, invalid=invalid):
                        bad = losses[:i] + (invalid,) + losses[i + 1 :]
                        with self.assertRaisesRegex(
                            FloatingPointError, f"{phase} {metric} at step 42"
                        ):
                            checked_losses(42, phase, bad)
