"""Contract tests for the reliability evaluation scaffold."""

import pytest

from core.evaluation import (
    AblationTest,
    AttentionRolloutTest,
    GradientCorrelationTest,
    ReliabilityResult,
)


@pytest.mark.parametrize(
    "test",
    [AblationTest(), GradientCorrelationTest(), AttentionRolloutTest()],
)
def test_reliability_tests_are_explicit_stubs(test: object) -> None:
    """Each research protocol fails loudly until its math is implemented."""
    with pytest.raises(NotImplementedError):
        test.run(model=None, tokenizer=None, text="example")  # type: ignore[attr-defined]


def test_reliability_result_has_comparable_shape() -> None:
    """Results expose shared fields for future visualization and comparison."""
    result = ReliabilityResult(test_name="ablation")
    assert result.score is None
    assert result.supporting_data == {}
