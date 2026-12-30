import io
import pickle
import struct
from pathlib import Path
from zlib import crc32

import pytest

from pybloom_live import BloomFilter, ScalableBloomFilter


@pytest.fixture(params=["memory", "disk"])
def stream(request, tmp_path):
    """Open a fresh binary stream and close it after the test."""
    with (
        io.BytesIO() if request.param == "memory" else (tmp_path / "filter.bin").open("w+b")
    ) as handle:
        yield handle


@pytest.mark.parametrize("size", [0, 47, 12345], ids=["empty", "small", "large"])
def test_stream(factory, stream, size):
    """Check stream position, padding, merging and further writes after a round trip.

    An empty or populated filter must be usable after reading from disk or memory.
    """
    f = factory(max(1000, size + 1) if factory is BloomFilter else 10)
    for i in range(size):
        f.add(i)
    f.tofile(stream)
    end = stream.tell()
    assert stream.seek(0, 2) == end
    stream.seek(0)
    g = factory.fromfile(stream)
    assert len(g) == len(f) and g.capacity == f.capacity
    assert len(g | f) == len(f)
    assert all(i in g for i in range(size))
    assert not g.add("next")
    if factory is BloomFilter:
        assert len(g.bitarray) == g.num_bits


def test_pickle(factory):
    """Pickle restores hashing and growth so keys survive subsequent additions.

    The restored object must accept a new key and retain its original count before insertion.
    """
    f = factory(100, 0.01)
    for i in range(70):
        f.add(i)
    g = pickle.loads(pickle.dumps(f))
    assert all(i in g for i in range(70)) and len(f) == len(g)
    assert not g.add(101)


@pytest.mark.parametrize("cut", [0, 5, 32, -1], ids=["empty", "header", "metadata", "payload"])
def test_truncated(factory, cut):
    """Truncated headers and payloads must produce predictable format errors.

    Exercise both partial fields and an incomplete final byte array.
    """
    f = factory(100)
    f.add("item")
    buf = io.BytesIO()
    f.tofile(buf)
    with pytest.raises(ValueError):
        factory.fromfile(io.BytesIO(buf.getvalue()[:cut]))


@pytest.fixture
def frame():
    """Serialize one byte-aligned filter for bounded-read tests."""
    buf = io.BytesIO()
    BloomFilter(100).tofile(buf)
    return buf.getvalue()


def test_frame(frame):
    """Respect explicit frame lengths and reject extra bytes on aligned payloads.

    A bounded read must leave the next frame untouched.
    """
    stream = io.BytesIO(frame + b"x")
    BloomFilter.fromfile(stream, len(frame))
    assert stream.read() == b"x"


@pytest.mark.parametrize("limit", [-1, 2, None], ids=["unbounded", "short-header", "extra-byte"])
def test_invalid_frame(frame, limit):
    """Reject inconsistent frame lengths.

    Both a short header and a trailing byte should raise a format error.
    """
    data = frame + b"x"
    with pytest.raises(ValueError):
        BloomFilter.fromfile(io.BytesIO(data), len(data) if limit is None else limit)


@pytest.mark.parametrize("name", ["fixed", "xxh", "scalable"])
def test_reject_legacy(name):
    """Reject unversioned files instead of guessing how to interpret 4.x bits.

    Historical files must be rebuilt from their original keys.
    """
    cls = ScalableBloomFilter if name == "scalable" else BloomFilter
    with (Path(__file__).parent / "fixtures" / (name + ".bin")).open("rb") as stream:
        with pytest.raises(ValueError):
            cls.fromfile(stream)


def test_non_seekable():
    """Write a multi-layer filter through a pipe-like stream.

    A reader must recover all layers without any seek calls.
    """

    class Sink(io.BytesIO):
        def seek(self, *args):
            """Fail the test on any backward header rewrite."""
            raise io.UnsupportedOperation

    f = ScalableBloomFilter(2)
    for i in range(20):
        f.add(i)
    stream = Sink()
    f.tofile(stream)
    g = ScalableBloomFilter.fromfile(io.BytesIO(stream.getvalue()))
    assert all(i in g for i in range(20))


class Fragmented(io.BytesIO):
    def read(self, size=-1):
        """Return short chunks even when the stream still contains data."""
        return super().read(min(size, 7))

    def write(self, data):
        """Accept only part of each field."""
        return super().write(data[:5])


def test_fragmented_io(factory):
    """Readers and writers must make progress through short operations.

    An entire multi-layer filter should survive fragmented transport.
    """
    f = factory(100 if factory is BloomFilter else 5)
    for i in range(50):
        f.add(i)
    stream = Fragmented()
    f.tofile(stream)
    stream.seek(0)
    result = factory.fromfile(stream)
    assert all(i in result for i in range(50))


@pytest.mark.parametrize("progress", [0, None])
def test_stalled_write(progress, factory):
    """A stalled stream must report failure.

    Returning successfully would leave an incomplete filter on disk.
    """

    class Stalled(io.BytesIO):
        def write(self, data):
            """Simulate an output stream that cannot make progress."""
            return progress

    with pytest.raises(OSError):
        factory(10).tofile(Stalled())


@pytest.mark.parametrize("offset", [0, 4, 5, 8, 18, -5, -1])
def test_corrupt_frame(factory, offset):
    """Reject corrupt headers, payloads and trailers.

    Neither filter type may silently accept altered membership data.
    """
    f = factory(10)
    f.add("key")
    stream = io.BytesIO()
    f.tofile(stream)
    data = bytearray(stream.getvalue())
    data[offset] ^= 1
    with pytest.raises(ValueError):
        factory.fromfile(io.BytesIO(data))


def test_swapped_dimensions(frame):
    """Preserving total bit length must not make arbitrary dimensions valid.

    Recalculate the header checksum to exercise independent layout validation.
    """
    header = struct.Struct("<4sBBdQQQQQ")
    data = bytearray(frame)
    values = list(header.unpack_from(data))
    values[5], values[6] = values[6], values[5]
    header.pack_into(data, 0, *values)
    struct.pack_into("<I", data, header.size, crc32(data[: header.size]))
    with pytest.raises(ValueError):
        BloomFilter.fromfile(io.BytesIO(data))


def test_layer_mismatch():
    """A valid layer cannot be substituted at another growth level.

    Even with both checksums intact, the outer configuration must win.
    """
    f = ScalableBloomFilter(5)
    f.add(1)
    stream = io.BytesIO()
    f.tofile(stream)
    stream.seek(struct.calcsize("<4sBBdQII") + 4)
    BloomFilter(10).tofile(stream)
    stream.seek(0)
    with pytest.raises(ValueError):
        ScalableBloomFilter.fromfile(stream)


def test_stalled_read():
    """No available input is distinct from end of file.

    A nonblocking stream that returns None should report it cannot progress.
    """

    class Stalled(io.BytesIO):
        def read(self, size):
            """Indicate that a read would block."""
            return None

    with pytest.raises(BlockingIOError):
        BloomFilter.fromfile(Stalled())


@pytest.mark.parametrize("field,value", [(7, 0), (8, 101)])
def test_invalid_counters(field, value):
    """The header count and insertion budget must be internally consistent.

    Recompute the header checksum so mismatches reach semantic validation.
    """
    bloom = BloomFilter(100)
    bloom.add(1)
    stream = io.BytesIO()
    bloom.tofile(stream)
    data = bytearray(stream.getvalue())
    header = struct.Struct("<4sBBdQQQQQ")
    values = list(header.unpack_from(data))
    values[field] = value
    header.pack_into(data, 0, *values)
    struct.pack_into("<I", data, header.size, crc32(data[: header.size]))
    struct.pack_into(
        "<I", data, len(data) - 4, crc32(data[header.size + 4 : -4], crc32(data[: header.size]))
    )
    with pytest.raises(ValueError):
        BloomFilter.fromfile(io.BytesIO(data))


def test_nonzero_padding():
    """A reader must reject set bits outside the logical array.

    Fix the checksum after altering the final byte to isolate padding validation.
    """
    bloom = BloomFilter(100)
    assert bloom.num_bits % 8
    stream = io.BytesIO()
    bloom.tofile(stream)
    data = bytearray(stream.getvalue())
    data[-5] |= 0x80
    offset = struct.calcsize("<4sBBdQQQQQ") + 4
    struct.pack_into("<I", data, len(data) - 4, crc32(data[offset:-4], crc32(data[: offset - 4])))
    with pytest.raises(ValueError):
        BloomFilter.fromfile(io.BytesIO(data))


@pytest.mark.parametrize("factory", [BloomFilter, ScalableBloomFilter])
def test_reject_old_pickle_state(factory):
    """Pre-5 pickle state cannot safely address the new bit layout.

    Loading the historical dictionary representation must fail explicitly.
    """

    class OldFilter:
        def __reduce__(self):
            """Supply the old dictionary state to a public constructor."""
            return factory, (10,), {"count": 0}

    with pytest.raises(ValueError):
        pickle.loads(pickle.dumps(OldFilter()))


def test_multiple_chunks():
    """The checksum must cover all chunks in filters larger than one MiB.

    The final partial chunk must survive an ordinary file round trip.
    """
    bloom = BloomFilter(1_000_000)
    bloom.add("large")
    stream = io.BytesIO()
    bloom.tofile(stream)
    stream.seek(0)
    assert "large" in BloomFilter.fromfile(stream)


def test_impossible_layer_count():
    """The serialized growth factor cannot yield 65 unsigned 64-bit capacities.

    Reject that header before waiting for any payloads.
    """
    header = struct.pack("<4sBBdQII", b"PYSF", 5, 2, 0.01, 1, 2, 65)
    stream = io.BytesIO(header + struct.pack("<I", crc32(header)))
    with pytest.raises(ValueError):
        ScalableBloomFilter.fromfile(stream)


@pytest.mark.parametrize("name", ["empty", "fixed", "scalable", "union", "intersection"])
def test_version_five_vectors(name):
    """Verify the exact wire format on every supported interpreter.

    Load frozen frames and compare fresh output with the same canonical bytes.
    """
    a, b = BloomFilter(8), BloomFilter(8)
    growing = ScalableBloomFilter(1)
    for key in [-1, "☃", b"abc"]:
        a.add(key)
        growing.add(key)
    b.add(-1)
    b.add(0)
    expected = {
        "empty": BloomFilter(8),
        "fixed": a,
        "scalable": growing,
        "union": a | b,
        "intersection": a & b,
    }[name]
    data = (Path(__file__).parent / "fixtures" / f"v5-{name}.bin").read_bytes()
    assert expected.to_bytes() == data
    loaded = type(expected).from_bytes(data)
    assert loaded.to_bytes() == data
    if name != "empty":
        assert -1 in loaded
