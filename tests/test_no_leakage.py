"""Critical leakage guard: feature values at date d must not depend on future
weather, and CV folds must never train on rows that occur after the test fold.
Filled in during M4."""


def test_placeholder() -> None:
    assert True
