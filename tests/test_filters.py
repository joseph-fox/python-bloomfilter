import math

import pytest

from pybloom_live import BloomFilter, ScalableBloomFilter


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True, "2", 2**64])
def test_bad_capacity(factory, capacity):
    """Reject invalid capacities at construction so failure never waits for insertion.

    Both implementations should raise ValueError immediately.
    """
    with pytest.raises(ValueError):
        factory(capacity)


@pytest.mark.parametrize("rate", [0, 1, -0.5, math.inf, math.nan, 1.2, None, "0.1"])
def test_bad_rate(factory, rate):
    """Reject rates outside the open unit interval for both filter types.

    This includes non-finite inputs that would otherwise fail during sizing.
    """
    with pytest.raises(ValueError):
        factory(10, rate)


@pytest.mark.parametrize("mode", [0, 1, 2.0, -1, True, 2**31])
def test_bad_scale(mode):
    """Reject growth factors that cannot generate increasing integer capacities.

    An invalid mode must fail before a layer is created.
    """
    with pytest.raises(ValueError):
        ScalableBloomFilter(mode=mode)


@pytest.mark.parametrize("key, skip", [(1, False), (0, True)], ids=["new-key", "unchecked"])
def test_full_filter(key, skip):
    """A full filter should recognize duplicates and reject writes without mutation.

    Exercise both ordinary and unchecked calls at the boundary.
    """
    f = BloomFilter(1)
    assert not f.add(0)
    before = f.bitarray.copy()
    assert f.add(0)
    with pytest.raises(IndexError):
        f.add(key, skip_check=skip)
    assert f.bitarray == before
    assert len(f) == 1


def test_skip_check():
    """Unchecked additions count each request, even for a probable duplicate.

    A later checked duplicate must leave the counter alone.
    """
    f = BloomFilter(3)
    assert not f.add("a")
    assert not f.add("a", skip_check=True)
    assert f.add("a") and len(f) == 2


def test_keys(factory):
    """Preserve Unicode and long keys while distinguishing key types.

    Bytes and integers must no longer alias their string representations.
    """
    f = factory(100)
    keys = ["", "☃", b"bytes", 12, "x" * 100000]
    for key in keys:
        assert not f.add(key)
    assert all(f.add(key) for key in keys)
    assert not f.add("12")
    assert not f.add("b'bytes'")
    assert len(f) == len(keys) + 2


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_growth(scale):
    """Allocate the global error budget across layers and preserve earlier keys.

    At the second boundary the first three rates must follow the geometric series.
    """
    f = ScalableBloomFilter(5, mode=scale)
    assert len(f) == f.capacity == 0
    for key in range(5 * (1 + scale) + 1):
        f.add(key)
    assert [x.capacity for x in f.filters] == [5, 5 * scale, 5 * scale**2]
    assert f.capacity == 5 * (1 + scale + scale**2)
    assert [x.error_rate for x in f.filters] == pytest.approx([0.0001, 0.00009, 0.000081])
    assert all(i in f for i in range(5 * (1 + scale) + 1))


@pytest.mark.parametrize(
    "factory,rate", [(BloomFilter, 0.9), (BloomFilter, 0.01), (ScalableBloomFilter, 0.001)]
)
def test_false_positives(factory, rate):
    """Probe disjoint keys after filling and allow six binomial standard deviations.

    False matches on new queries measure lookup error independently of insertion counts.
    """
    f = factory(100 if factory is ScalableBloomFilter else 10000, rate)
    for i in range(10000):
        if factory is BloomFilter:
            f.add(i, skip_check=True)
        else:
            f.add(i)
    trials = 100000
    hits = sum(i in f for i in range(10000, 10000 + trials))
    assert hits <= trials * rate + 6 * math.sqrt(trials * rate * (1 - rate))


def test_tiny_rate():
    """A subnormal rate must allow insertion without overflowing a reciprocal.

    The inserted key must still be discoverable across multiple digests.
    """
    f = BloomFilter(2, 1e-320)
    f.add(1)
    assert 1 in f


def test_copy():
    """A copy preserves metadata and owns its bits independently.

    Writing to the copy must leave the original count and bits unchanged.
    """
    f = BloomFilter(100)
    f.add(1)
    g = f.copy()
    assert len(g) == 1 and 1 in g and g.capacity == f.capacity
    g.add(2)
    assert len(f) == 1 and g.bitarray != f.bitarray


def test_uneven_hash_buckets():
    """Account for uneven modulo buckets when sizing a 16-bit slice.

    A random lookup must meet the expected rate even when some bits are more likely.
    """
    f = BloomFilter(18000)
    assert f.bits_per_slice < 32768
    probabilities = [0] * f.bits_per_slice
    for value in range(65536):
        probabilities[value % f.bits_per_slice] += 1 / 65536
    occupied = sum(p * (1 - (1 - p) ** f.capacity) for p in probabilities)
    assert occupied**f.num_slices <= f.error_rate


def test_older_layer_duplicate():
    """An older match must leave the newest layer unchanged.

    Retrying a key must not consume space after a growth boundary.
    """
    f = ScalableBloomFilter(2)
    for key in range(3):
        f.add(key)
    before = f.filters[-1].bitarray.copy()
    assert f.add(0)
    assert f.filters[-1].bitarray == before and f.count == 3


def test_full_layer_duplicate():
    """Retrying a key at a growth boundary should preserve the existing layers.

    A duplicate must not trigger allocation or change the count.
    """
    f = ScalableBloomFilter(1)
    assert not f.add(1)
    assert f.add(1) and f.capacity == len(f) == 1


def test_unrepresentable_budget():
    """A subnormal global rate may underflow before the first scalable layer.

    Reject it immediately instead of failing on the first add.
    """
    with pytest.raises(ValueError):
        ScalableBloomFilter(error_rate=5e-324)


def test_public_api(factory):
    """Verify the package exports usable constructors in source and wheel installs.

    A first insertion should be reported as new and immediately discoverable.
    """
    bloom = factory(100)
    assert not bloom.add("example")
    assert "example" in bloom


def test_budget_underflow_does_not_mutate():
    """Exhaust the floating-point budget after several growth boundaries.

    The next layer must fail explicitly and leave existing keys intact.
    """
    f = ScalableBloomFilter(1, 3e-323, mode=2)
    with pytest.raises(OverflowError):
        for key in range(1000):
            f.add(key)
    assert all(i in f for i in range(len(f)))


@pytest.mark.parametrize("capacity", [1, 3, 99, 22000, 23000, 100000])
@pytest.mark.parametrize("rate", [0.95, 0.1, 0.001, 1e-12])
def test_slice_probabilities(capacity, rate):
    """Check the exact expected error under uniform integer digest chunks.

    Both bucket sizes must be weighted by their probability of being queried.
    """
    f = BloomFilter(capacity, rate)
    width = f.bits_per_slice
    space = 2**16 if width < 2**15 else 2**32
    q, extra = divmod(space, width)
    probability = 0.0
    for buckets, values in [(extra, q + 1), (width - extra, q)]:
        p = values / space
        probability += buckets * p * (-math.expm1(capacity * math.log1p(-p)))
    assert probability**f.num_slices <= rate * (1 + 1e-10)


@pytest.mark.parametrize("rate", [0.001, 0.5])
def test_unaddressable_width(rate):
    """A capacity outside the digest address space should fail before allocation.

    This request fits a 64-bit header but needs more positions than a chunk provides.
    """
    with pytest.raises(OverflowError):
        BloomFilter(2**64 - 1, rate)
