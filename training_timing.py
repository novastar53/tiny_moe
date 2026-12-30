"""Training throughput and wall-clock progress for one training process."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class Progress:
    seconds_per_step: float
    tokens_per_second: float
    elapsed_seconds: float
    eta_seconds: float


class TrainingTimer:
    def __init__(self, initial_step: int, clock: Callable[[], float] = perf_counter):
        self._clock = clock
        self._initial_step = self._last_step = initial_step
        self._started = self._interval_start = clock()

    @contextmanager
    def exclude(self) -> Iterator[None]:
        """Exclude a pause from training throughput but keep it in elapsed time."""
        start = self._clock()
        try:
            yield
        finally:
            self._interval_start += self._clock() - start

    @contextmanager
    def measure(
        self, step: int, event: str, record: Callable[[int, str, float], None]
    ) -> Iterator[None]:
        """Record the duration of a completed validation or checkpoint."""
        start = self._clock()
        yield
        record(step, event, self._clock() - start)

    def report(self, step: int, max_steps: int, tokens_per_step: int) -> Progress:
        now = self._clock()
        steps = step - self._last_step
        seconds = now - self._interval_start
        elapsed = now - self._started
        if steps <= 0:
            raise ValueError("A timing interval must contain at least one update")
        self._last_step = step
        self._interval_start = now
        return Progress(
            seconds_per_step=seconds / steps,
            tokens_per_second=steps * tokens_per_step / seconds if seconds > 0 else 0.0,
            elapsed_seconds=elapsed,
            eta_seconds=(max_steps - step) * elapsed / (step - self._initial_step),
        )
