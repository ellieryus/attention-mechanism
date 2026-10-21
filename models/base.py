"""Model provider interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class LoadedModel:
    """A model and tokenizer pair ready for downstream analysis."""

    model: Any
    tokenizer: Any
    model_name: str


class ModelProvider(ABC):
    """Interface for loading models without coupling core code to a library."""

    @abstractmethod
    def load(self, model_name: str) -> LoadedModel:
        """Load or retrieve a model by registry name."""
        raise NotImplementedError
