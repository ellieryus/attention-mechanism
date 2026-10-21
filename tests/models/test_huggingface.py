"""Contract tests for the model provider scaffold."""

import pytest

from models.huggingface import HuggingFaceModelProvider


def test_provider_load_is_an_explicit_stub() -> None:
    """Loading remains unimplemented until model choices are studied."""
    with pytest.raises(NotImplementedError):
        HuggingFaceModelProvider().load("bert-base-uncased")
