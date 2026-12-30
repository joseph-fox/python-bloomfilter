"""Golden vectors for the version 5 key and hash layout."""

from unittest.mock import patch

import pytest

from pybloom_live import ScalableBloomFilter
from pybloom_live._hashing import HashLayout, encode_key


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
    actual = list(HashLayout(len(expected), width).positions(encode_key("abc")))
    assert actual == [i * width + x for i, x in enumerate(expected)]


def test_encode_once():
    """A multi-layer operation should normalize an object only once.

    Repeated conversion is expensive for large keys.
    """

    f = ScalableBloomFilter(2)
    for i in range(40):
        f.add(i)
    with patch("pybloom_live.pybloom.encode_key", wraps=encode_key) as encode:
        f.add("large key")
        assert encode.call_count == 1
        assert "large key" in f
        assert encode.call_count == 2
