"""Membership invariants using generated inputs and overlapping sets."""

import io

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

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


class FilterMachine(RuleBasedStateMachine):
    """Model guaranteed members separately from probable matches."""

    def __init__(self):
        """Start two compatible filters with empty membership histories."""
        super().__init__()
        self.filters = [BloomFilter(8), BloomFilter(8)]
        self.members = [set(), set()]

    @rule(index=st.integers(0, 1), key=st.integers(-12, 12), unchecked=st.booleans())
    def insert(self, index, key, unchecked):
        """Spend exactly one slot per accepted write and preserve failed writes."""
        bloom = self.filters[index]
        before = bloom.to_bytes()
        remaining = bloom.remaining_capacity
        if bloom.is_full and (unchecked or key not in bloom):
            with pytest.raises(IndexError):
                bloom.add(key, skip_check=unchecked)
            assert bloom.to_bytes() == before
            return
        duplicate = bloom.add(key, skip_check=unchecked)
        assert bloom.remaining_capacity == remaining - int(not duplicate)
        self.members[index].add(key)
        assert bloom.add(key)

    @rule(
        index=st.integers(0, 1),
        operation=st.sampled_from(["copy", "restore", "union", "intersection"]),
    )
    def replace(self, index, operation):
        """Combine or round-trip one operand while keeping the other independent."""
        bloom, other = self.filters[index], self.filters[1 - index]
        if operation == "copy":
            result = bloom.copy()
        elif operation == "restore":
            result = BloomFilter.from_bytes(bloom.to_bytes())
        elif operation == "union":
            result = bloom | other
            self.members[index].update(self.members[1 - index])
        else:
            result = bloom & other
            self.members[index].intersection_update(self.members[1 - index])
        self.filters[index] = result

    @invariant()
    def membership(self):
        """Keep guaranteed members discoverable and budgets valid after every step."""
        for bloom, expected in zip(self.filters, self.members, strict=True):
            assert all(item in bloom for item in expected)
            assert 0 <= bloom.remaining_capacity <= bloom.capacity
            assert 0 <= bloom.estimated_cardinality() <= len(bloom)


def test_operation_sequences():
    """Generate sequences of merges, copies, restores and later writes.

    Exercise membership and budgeting across operation boundaries.
    """
    run_state_machine_as_test(
        FilterMachine, settings=settings(max_examples=40, stateful_step_count=40, deadline=None)
    )
