import unittest
from unittest.mock import Mock, call

from training_timing import TrainingTimer


class TrainingTimingTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.timer = TrainingTimer(initial_step=0, clock=lambda: self.now)

    def test_validation_and_checkpoint_count_only_toward_wall_time(self):
        self.now += 10
        first = self.timer.report(100, 500, 32768)
        self.assertEqual(first.eta_seconds, 40)
        record = Mock()
        with self.timer.exclude():
            with self.timer.measure(100, "validation", record):
                self.now += 5
            with self.timer.measure(100, "checkpoint", record):
                self.now += 15
        self.assertEqual(
            record.call_args_list,
            [call(100, "validation", 5), call(100, "checkpoint", 15)],
        )
        self.now += 10
        second = self.timer.report(200, 500, 32768)
        self.assertEqual(second.seconds_per_step, 0.1)
        self.assertEqual(second.tokens_per_second, 327680)
        self.assertEqual(second.elapsed_seconds, 40)
        self.assertEqual(second.eta_seconds, 60)

        self.now += 10
        third = self.timer.report(300, 500, 32768)
        self.assertEqual(third.tokens_per_second, first.tokens_per_second)
        self.assertAlmostEqual(third.eta_seconds, 200 * 50 / 300)

    def test_pauses_between_logs_preserve_partial_training_time(self):
        self.now += 2
        with self.timer.exclude():
            self.now += 5
        self.now += 3
        with self.timer.exclude():
            self.now += 15
        self.now += 5
        progress = self.timer.report(100, 200, 1000)
        self.assertEqual(progress.tokens_per_second, 10000)
        self.assertEqual(progress.elapsed_seconds, 30)
        self.assertEqual(progress.eta_seconds, 30)

    def test_resumed_partial_interval_and_completion(self):
        timer = TrainingTimer(initial_step=975, clock=lambda: self.now)
        self.now += 5
        progress = timer.report(1000, 1100, 1000)
        self.assertEqual(progress.seconds_per_step, 0.2)
        self.assertEqual(progress.tokens_per_second, 5000)
        self.assertEqual(progress.eta_seconds, 20)
        self.now += 10
        final = timer.report(1100, 1100, 1000)
        self.assertEqual(final.seconds_per_step, 0.1)
        self.assertEqual(final.elapsed_seconds, 15)
        self.assertEqual(final.eta_seconds, 0)
