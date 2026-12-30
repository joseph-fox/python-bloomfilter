"""Public contracts for version 5 capacity, keys and persistence."""

import io
import os
import struct
import subprocess
import sys

import pytest

from pybloom_live import BloomFilter, ScalableBloomFilter


@pytest.mark.parametrize("rate", [0.5, 0.7, 0.9])
def test_high_rate_capacity(rate):
    """Checked writes must reach the advertised limit without saturation.

    Exercise the one-slice layout with enough unique attempts to fill it.
    """
    bloom = BloomFilter(10000, rate)
    for i in range(100000):
        if not bloom.remaining_capacity:
            break
        bloom.add(i)
    assert len(bloom) == 10000 and bloom.is_full
    assert bloom.fill_ratio < 1
    assert bloom.estimated_error_rate <= rate
    before = bloom.to_bytes()
    assert bloom.add(0)
    miss = next(key for key in range(i, i + 1000) if key not in bloom)
    with pytest.raises(IndexError):
        bloom.add(miss)
    assert bloom.to_bytes() == before


def test_metrics(factory):
    """Check empty and populated metrics without changing the filter.

    A full active layer requires growth on the next distinct insertion.
    """
    bloom = factory(1)
    assert not bloom.is_full
    assert bloom.fill_ratio == bloom.estimated_error_rate == 0
    bloom.add(1)
    assert bloom.is_full
    assert 0 < bloom.fill_ratio < 1
    assert 0 < bloom.estimated_error_rate <= bloom.error_rate


def test_repeat_union(factory):
    """Replaying an incorporated input must preserve the insertion budget.

    Check both operand orders and grouping after serialization.
    """
    a, b = factory(100), factory(100)
    for i in range(40):
        a.add(i)
        b.add(i + 40)
    merged = a | b
    assert merged.remaining_capacity == 20
    for result in [merged | b, b | merged, a | (b | b), factory.from_bytes(merged.to_bytes()) | a]:
        assert result.to_bytes() == merged.to_bytes()


def test_torn_fixed_overwrite():
    """An interrupted header update must invalidate the stale payload.

    Both pieces separately carry valid checksums from different saves.
    """
    bloom = BloomFilter(100)
    bloom.add(1)
    stream = io.BytesIO()
    bloom.tofile(stream)
    bloom.add(2)
    new = io.BytesIO()
    bloom.tofile(new)
    stream.seek(0)
    stream.write(new.getvalue()[: struct.calcsize("<4sBBdQQQQQ") + 4])
    stream.seek(0)
    with pytest.raises(ValueError):
        BloomFilter.fromfile(stream)


def test_torn_scalable_overwrite():
    """Reject a mixture of complete layers from two different saves.

    The envelope must bind every layer to the same ordered frame.
    """
    a, b = ScalableBloomFilter(1), ScalableBloomFilter(1)
    for i in range(3):
        a.add(i)
        b.add(i + 10)
    stream = io.BytesIO()
    a.tofile(stream)
    stream.seek(struct.calcsize("<4sBBdQII") + 4)
    b.filters[0].tofile(stream)
    stream.seek(0)
    with pytest.raises(ValueError):
        ScalableBloomFilter.fromfile(stream)


def test_durable_keys(factory):
    """Large signed integers must survive across hash seeds and processes.

    Reject extraneous bytes when loading a complete frame.
    """
    bloom = factory(3)
    for key in [10**5000, -(10**5000), 0, "☃", b"abc"]:
        if factory is BloomFilter and bloom.is_full:
            break
        bloom.add(key)
    frame = bloom.to_bytes()
    with pytest.raises(ValueError):
        factory.from_bytes(frame + b"x")
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""import sys, pybloom_live
f = pybloom_live.{factory.__name__}.from_bytes(sys.stdin.buffer.read())
assert all(x in f for x in (10**5000,-10**5000,0))
""",
        ],
        input=frame,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": "123"},
    )


@pytest.mark.parametrize("key", [True, 1.0, object(), None])
def test_unsupported_keys(factory, key):
    """Unstable implicit text conversion must never enter a filter.

    Insertion and lookup must enforce the same key contract.
    """
    bloom = factory(10)
    with pytest.raises(TypeError):
        bloom.add(key)
    with pytest.raises(TypeError):
        _ = key in bloom
    assert not bloom


def test_read_only(factory):
    """Prevent mutation of configuration or state through public attributes.

    Subclass state cannot be silently discarded by copying or persistence.
    """
    bloom = factory(10)
    bloom.add(1)
    for field in ("capacity", "error_rate", "count", "remaining_capacity"):
        with pytest.raises(AttributeError):
            setattr(bloom, field, 0)
    with pytest.raises(TypeError):
        type("Child", (factory,), {})
    if factory is ScalableBloomFilter:
        bloom.filters[0].add(2)
        assert len(bloom) == 1
    else:
        bloom.bitarray.setall(False)
        assert 1 in bloom
