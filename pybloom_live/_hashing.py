"""Version 5 typed key encoding and seeded XXH3-128 positions."""

from collections.abc import Iterator
from struct import Struct

from xxhash import xxh3_128_digest

_CHUNKS = {2: Struct("<8H"), 4: Struct("<4I"), 8: Struct("<2Q")}


Key = str | bytes | int


def encode_key(key: object) -> bytes:
    """Encode built-in keys without process-specific text representations."""
    if type(key) is str:
        return b"s" + key.encode()
    if type(key) is bytes:
        return b"b" + key
    if type(key) is int:
        sign = b"i-" if key < 0 else b"i+"
        return sign + abs(key).to_bytes(max(1, (key.bit_length() + 7) // 8), "little")
    raise TypeError("Keys must be built-in str, bytes or int")


def chunk_size(width: int) -> int:
    """Keep at least two digest values per bucket at each width transition."""
    if width >= 1 << 31:
        return 8
    if width >= 1 << 15:
        return 4
    return 2


class HashLayout:
    """Cache the digest unpacker and bounds for a single layout."""

    __slots__ = ("slices", "width", "_unpack", "_end")

    def __init__(self, slices: int, width: int) -> None:
        """Select a chunk size once for all probes on this layout."""
        self.slices = slices
        self.width = width
        self._unpack = _CHUNKS[chunk_size(width)].unpack
        self._end = slices * width

    def positions(self, data: bytes) -> Iterator[int]:
        """Yield absolute positions lazily from little-endian digest chunks."""
        unpack, width, end = self._unpack, self.width, self._end
        offset = seed = 0
        while True:
            for value in unpack(xxh3_128_digest(data, seed=seed)):
                yield offset + value % width
                offset += width
                if offset == end:
                    return
            seed += 1
