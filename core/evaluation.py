"""Reliability evaluation protocols for attention-based explanations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReliabilityResult:
    """Comparable output from one reliability test.

    Attributes:
        test_name: Human-readable identifier for the protocol.
        score: The test score once the test is implemented.
        threshold: Pass/fail threshold selected by the researcher.
        passed: Whether ``score`` meets the selected threshold.
        supporting_data: Plain data for visualization and later analysis.
    """

    test_name: str
    score: float | None = None
    threshold: float | None = None
    passed: bool | None = None
    supporting_data: Mapping[str, Any] = field(default_factory=dict)


class ReliabilityTest(ABC):
    """Interface for experiments that assess attention faithfulness."""

    @abstractmethod
    def run(self, model: Any, tokenizer: Any, text: str) -> ReliabilityResult:
        """Run the test and return a comparable result."""
        raise NotImplementedError


class AblationTest(ReliabilityTest):
    """Measure prediction or logit shift after masking high-attention tokens."""

    def run(self, model: Any, tokenizer: Any, text: str) -> ReliabilityResult:
        """Return a placeholder for attention-guided ablation."""
        raise NotImplementedError


class GradientCorrelationTest(ReliabilityTest):
    """Compare attention with Integrated Gradients or another saliency method."""

    def run(self, model: Any, tokenizer: Any, text: str) -> ReliabilityResult:
        """Return a placeholder for attention and saliency correlation."""
        # TODO: pick pass/fail threshold for GradientCorrelationTest.
        raise NotImplementedError


class AttentionRolloutTest(ReliabilityTest):
    """Compare last-layer attention with attention rollout across layers."""

    def run(self, model: Any, tokenizer: Any, text: str) -> ReliabilityResult:
        """Return a placeholder for cross-layer rollout comparison."""
        raise NotImplementedError


class ReliabilitySuite:
    """Run a selected collection of reliability tests."""

    def __init__(self, tests: Sequence[ReliabilityTest]) -> None:
        """Store tests in the order they should be displayed and evaluated."""
        self.tests = tuple(tests)

    def run_all(
        self, model: Any, tokenizer: Any, text: str
    ) -> list[ReliabilityResult]:
        """Run every configured test."""
        return [test.run(model, tokenizer, text) for test in self.tests]
