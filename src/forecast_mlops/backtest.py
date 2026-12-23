"""Time-ordered folds for rolling-origin evaluation."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Fold:
    index: int
    test_origins: list[date]
    last_train_origin: date


def make_folds(
    weeks: list[date], n_folds: int, test_len: int, max_horizon: int = 4
) -> list[Fold]:
    """Split the most recent weeks into consecutive blocks of test origins.

    An origin needs actuals up to ``max_horizon`` weeks ahead, so the last
    ``max_horizon`` weeks are never origins. A training row at origin ``T`` has
    a target as late as ``T + max_horizon``, so the last training origin sits
    ``max_horizon`` weeks before the first test origin (the purge).
    """
    weeks = sorted(set(weeks))
    origins = weeks[: len(weeks) - max_horizon]
    needed = n_folds * test_len
    if needed > len(origins):
        raise ValueError(f"Need {needed} test origins but only {len(origins)} exist")
    start = len(origins) - needed
    folds = []
    for k in range(n_folds):
        first = start + k * test_len
        if first - max_horizon < 0:
            raise ValueError("Not enough weeks before the first fold for the purge")
        folds.append(
            Fold(
                index=k,
                test_origins=origins[first : first + test_len],
                last_train_origin=weeks[first - max_horizon],
            )
        )
    return folds
