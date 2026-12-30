"""Membership invariants using generated inputs and overlapping sets."""

import io

from hypothesis import given, settings
from hypothesis import strategies as st

from pybloom_live import BloomFilter, ScalableBloomFilter

keys = st.lists(st.one_of(st.integers(), st.text(), st.binary()), max_size=60)


@settings(max_examples=50, deadline=None)
@given(left=keys, right=keys)
def test_combined_membership(left, right):
    """Exercise arbitrary duplicate and overlapping keys through set operations.

    Copying and serialization must preserve members and remaining capacity.
    """
    a, b = BloomFilter(64), BloomFilter(64)
    for item in left:
        a.add(item)
    for item in right:
        b.add(item)
    for result, expected in [
        (a.copy(), left),
        (a | b, left + right),
        (a & b, set(left) & set(right)),
    ]:
        stream = io.BytesIO()
        result.tofile(stream)
        stream.seek(0)
        restored = BloomFilter.fromfile(stream)
        assert restored.remaining_capacity == result.remaining_capacity
        assert all(item in restored for item in expected)
        if expected:
            assert restored


@settings(max_examples=35, deadline=None)
@given(items=keys, growth=st.integers(2, 5))
def test_scalable_growth(items, growth):
    """Repeated keys across growth boundaries cannot consume extra slots.

    Retrying every item must succeed without changing the filter size.
    """
    bloom = ScalableBloomFilter(2, mode=growth)
    for item in items:
        bloom.add(item)
    before = len(bloom)
    assert all(bloom.add(item) for item in items)
    assert len(bloom) == before
    assert bloom.estimated_cardinality() <= len(bloom)
