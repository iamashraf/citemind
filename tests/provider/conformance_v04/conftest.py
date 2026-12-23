import pytest

from .bank import Bank


@pytest.fixture
def bank(make_store, embedder):
    return Bank(make_store(), embedder)
