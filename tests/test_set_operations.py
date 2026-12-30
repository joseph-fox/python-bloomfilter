"""Set membership, cardinality and independence after merging filters."""

import io
import operator

import pytest

from pybloom_live import BloomFilter, ScalableBloomFilter


@pytest.fixture
def overlapping_filters():
    """Create independent filters with 150 shared keys and 150 unique keys each."""
    left, right = BloomFilter(1000), BloomFilter(1000)
    for key in range(300):
        left.add(key)
        right.add(key + 150)
    return left, right


@pytest.mark.parametrize(
    "operation, expected",
    [
        pytest.param(operator.or_, range(450), id="union"),
        pytest.param(operator.and_, range(150, 300), id="intersection"),
    ],
)
def test_combine(overlapping_filters, operation, expected):
    """Combining overlapping filters should retain the expected members.

    Preserve identity counts and estimate overlap consistently in either order.
    """
    left, right = overlapping_filters
    result = operation(left, right)
    assert len(operation(left, left)) == len(left)
    assert all(key in result for key in expected)
    assert len(result) == pytest.approx(len(expected), abs=25)
    assert len(result) == len(operation(right, left))


@pytest.mark.parametrize("operation", [BloomFilter.union, BloomFilter.intersection])
def test_independent_result(overlapping_filters, operation):
    """Mutating the combined filter must leave both operands untouched.

    Exercise the named methods as well as the operator tests.
    """
    left, right = overlapping_filters
    before = left.bitarray.copy(), right.bitarray.copy()
    result = operation(left, right)
    assert not result.add("new")
    assert (left.bitarray, right.bitarray) == before


@pytest.mark.parametrize("operation", [BloomFilter.union, BloomFilter.intersection])
@pytest.mark.parametrize("capacity, rate", [(500, 0.001), (1000, 0.1)], ids=["capacity", "rate"])
def test_incompatible_filters(operation, capacity, rate):
    """Fixed filters require matching capacities and error rates.

    Each incompatible configuration should fail before producing a result.
    """
    with pytest.raises(ValueError):
        operation(BloomFilter(1000), BloomFilter(capacity, rate))


@pytest.mark.parametrize("reverse", [False, True], ids=["longer-first", "shorter-first"])
def test_scalable_union(reverse):
    """Merge unequal layer counts without sharing mutable arrays.

    Both input orders should keep the unmatched tail and all inserted keys.
    """
    longer, shorter = ScalableBloomFilter(10), ScalableBloomFilter(10)
    for key in range(200):
        longer.add(key)
    shorter.add(300)
    result = shorter | longer if reverse else longer | shorter
    assert all(key in result for key in range(200))
    assert 300 in result
    assert len(result) >= len(longer)
    assert len(longer | longer) == len(longer)
    before = len(longer), len(shorter)
    assert not result.add(400)
    assert (len(longer), len(shorter)) == before
    assert longer.add(400) is False
    assert shorter.add(400) is False


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"initial_capacity": 1}, id="capacity"),
        pytest.param({"error_rate": 0.1}, id="rate"),
        pytest.param({"mode": 2}, id="growth"),
    ],
)
def test_incompatible_scalable_filters(options):
    """A scalable union requires matching parameters even before insertion.

    Changing any one setting should cause the named union method to reject it.
    """
    with pytest.raises(ValueError):
        ScalableBloomFilter().union(ScalableBloomFilter(**options))


def test_scalable_union_disjoint_ranges():
    """Merge two independently grown filters containing disjoint ranges.

    Every key must remain discoverable across the combined small-growth layers.
    """
    left = ScalableBloomFilter(mode=ScalableBloomFilter.SMALL_SET_GROWTH)
    right = ScalableBloomFilter(mode=ScalableBloomFilter.SMALL_SET_GROWTH)
    for key in range(1, 10000):
        target = left if key < 5000 else right
        target.add(key)
    merged = left.union(right)
    assert all(key in merged for key in range(1, 10000))


def test_overfull_union():
    """Retain all members of a saturated union and block further unchecked writes.

    The union may exceed capacity even though each operand fits.
    """
    a, b = BloomFilter(100), BloomFilter(100)
    for i in range(100):
        a.add(i, True)
        b.add(i + 100, True)
    c = a | b
    assert all(i in c for i in range(200)) and len(c) >= 100
    with pytest.raises(IndexError):
        c.add(201, True)


def test_overfull_intersection():
    """Intersect an over-capacity union with itself and an equivalent copy.

    Both results must preserve the estimated count and exhausted write budget.
    """
    left, right = BloomFilter(100), BloomFilter(100)
    for key in range(100):
        left.add(key, skip_check=True)
        right.add(key + 100, skip_check=True)
    merged = left | right
    assert len(merged) > merged.capacity
    for result in (merged & merged, merged.intersection(merged.copy())):
        assert result is not merged
        assert len(result) == len(merged)
        assert result.remaining_capacity == 0
        assert result.to_bytes() == merged.to_bytes()


@pytest.mark.parametrize("operation", [operator.or_, operator.and_])
def test_mixed_filter_types(operation):
    """Reject incompatible filter types even when capacities and rates match.

    Both operand orders should report a type error without accessing missing fields.
    """
    fixed = BloomFilter(100)
    scalable = ScalableBloomFilter(100)
    scalable.add(1)
    for left, right in ((fixed, scalable), (scalable, fixed)):
        with pytest.raises(TypeError):
            operation(left, right)


def test_subset():
    """Merging empty and populated filters in either order preserves known counts.

    Empty intersections must remain empty.
    """
    a, b = BloomFilter(10), BloomFilter(10)
    a.add(1)
    assert len(a | b) == len(b | a) == 1
    assert len(a & b) == len(b & a) == 0


def test_intersection_excludes_known_misses(overlapping_filters):
    """An intersection cannot match a key that either operand rules out.

    Use confirmed misses because a Bloom filter may report false positives.
    """
    left, right = overlapping_filters
    result = left.intersection(right)
    misses = [key for key in range(450) if key not in left or key not in right]
    assert misses
    assert all(key not in result for key in misses)


def test_sparse_intersection():
    """A shared key must never disappear behind a zero cardinality estimate.

    Truthiness must stay consistent with possible membership.
    """
    left, right = BloomFilter(7), BloomFilter(7)
    for i in range(3):
        left.add(i)
        right.add(i + 2)
    common = left & right
    assert 2 in common
    assert common and len(common) >= 1
    assert common.estimated_cardinality() == len(common)


@pytest.mark.parametrize("factory", [BloomFilter, ScalableBloomFilter])
def test_union_insertion_budget(factory):
    """Two half-full filters exhaust the insertion budget even when the estimate is low.

    Serialization must retain the limit and scalable insertion must allocate a layer.
    """
    left, right = factory(500), factory(500)
    for i in range(250):
        left.add(i)
        right.add(i + 250)
    merged = left | right
    stream = io.BytesIO()
    merged.tofile(stream)
    stream.seek(0)
    restored = factory.fromfile(stream)
    assert restored.remaining_capacity == 0
    if factory is BloomFilter:
        with pytest.raises(IndexError):
            restored.add(500, skip_check=True)
    else:
        assert not restored.add(500)
        assert len(restored.filters) == 2


def test_equal_bits_different_counts():
    """Unchecked duplicate writes can create equal layouts with distinct counts.

    The union keeps the larger budget usage and the intersection the smaller.
    """
    a = BloomFilter(10)
    a.add(1)
    b = a.copy()
    b.add(1, skip_check=True)
    assert (a | b).remaining_capacity == 8
    assert (a & b).remaining_capacity == 9
    assert (a | a).remaining_capacity == 9


def test_saturated_union():
    """A completely occupied filter has no finite occupancy estimate.

    Use the recorded upper bound and refuse more writes.
    """
    a, b = BloomFilter(1, 0.9), BloomFilter(1, 0.9)
    a.add(0)
    for i in range(1, 100):
        if i not in a:
            b.add(i)
            break
    result = a | b
    assert result.bitarray.all()
    assert result.estimated_cardinality() == 2
    assert result.remaining_capacity == 0


def test_unchecked_duplicate_estimate():
    """Repeated unchecked insertions spend slots without adding distinct keys.

    Occupancy estimates should reflect one key while the counter records writes.
    """
    f = BloomFilter(100)
    for _ in range(10):
        f.add("duplicate", skip_check=True)
    assert len(f) == 10
    assert f.estimated_cardinality() == 1
    assert f.remaining_capacity == 90
