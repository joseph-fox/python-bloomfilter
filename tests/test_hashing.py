"""Golden vectors for the version 5 key and hash layout."""

import pytest

from pybloom_live import ScalableBloomFilter
from pybloom_live._hashing import encode_key, positions


@pytest.mark.parametrize(
    "width, expected",
    [
        (101, [72, 24, 47, 58, 66, 21]),
        (32768, [10734, 29192, 7395, 13469, 29769, 28819]),
        (2**31, [534882798, 597138659, 591000649, 1509652333, 796827443, 740600004]),
    ],
)
def test_hash_vectors(width, expected):
    """Verify the byte order and seed sequence used by stored filters.

    Each chunk width must reproduce the same positions on every platform.
    """
    actual = list(positions(encode_key("abc"), len(expected), width))
    assert actual == [i * width + x for i, x in enumerate(expected)]


def test_encode_once():
    """A multi-layer operation should normalize an object only once.

    Repeated conversion is expensive and can change stateful key representations.
    """

    class Key:
        calls = 0

        def __str__(self):
            """Count conversions while returning a stable representation."""
            self.calls += 1
            return "large key"

    f = ScalableBloomFilter(2)
    for i in range(40):
        f.add(i)
    key = Key()
    f.add(key)
    assert key.calls == 1
    assert key in f
    assert key.calls == 2
