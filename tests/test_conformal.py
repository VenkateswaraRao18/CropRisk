import numpy as np

from croprisk.models.conformal import _empirical_coverage


def test_empirical_coverage_all_covered() -> None:
    y_true = np.array([0, 1, 0, 1])
    predicted_sets = np.ones((4, 2, 1), dtype=bool)
    assert _empirical_coverage(y_true, predicted_sets) == 1.0


def test_empirical_coverage_partial() -> None:
    y_true = np.array([0, 1])
    predicted_sets = np.array(
        [
            [[True], [False]],  # covers class 0 only
            [[False], [False]],  # covers neither class
        ]
    )
    assert _empirical_coverage(y_true, predicted_sets) == 0.5
