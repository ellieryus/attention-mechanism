"""HuggingFace model provider with a small caching seam."""

from __future__ import annotations

from models.base import LoadedModel, ModelProvider


class HuggingFaceModelProvider(ModelProvider):
    """Load Transformer models and tokenizers from HuggingFace."""

    def __init__(self) -> None:
        """Create an empty provider cache."""
        self._cache: dict[str, LoadedModel] = {}

    def load(self, model_name: str) -> LoadedModel:
        """Return a cached model or load one from the configured registry."""
        if model_name in self._cache:
            return self._cache[model_name]
        # TODO: load AutoModel/AutoTokenizer with attentions enabled.
        raise NotImplementedError

    def _load_from_huggingface(self, model_name: str) -> LoadedModel:
        """Encapsulate library-specific loading for easy replacement in tests."""
        raise NotImplementedError
