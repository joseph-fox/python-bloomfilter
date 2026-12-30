"""Shared pytest fixtures for the public filter classes."""

import pytest

from pybloom_live import BloomFilter, ScalableBloomFilter


@pytest.fixture(params=[BloomFilter, ScalableBloomFilter], ids=["fixed", "scalable"])
def factory(request):
    """Provide both public constructors for tests of shared behavior."""
    return request.param
