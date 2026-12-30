"""Version 5 typed key encoding and seeded XXH3-128 positions."""

from collections.abc import Iterator
from struct import Struct

from xxhash import xxh3_128_digest

_CHUNKS = {2: Struct("<8H"), 4: Struct("<4I"), 8: Struct("<2Q")}


def encode_key(key: object) -> bytes:
    """Tag common key types and encode other objects by qualified type and text."""
    if isinstance(key, str):
        return b"s" + key.encode()
    if isinstance(key, bytes):
        return b"b" + key
    if type(key) is int:
        return b"i" + str(key).encode()
    cls = type(key)
    return f"o{cls.__module__}.{cls.__qualname__}\0{key!s}".encode()


def chunk_size(width: int) -> int:
    """Keep at least two digest values per bucket at each width transition."""
    if width >= 1 << 31:
        return 8
    if width >= 1 << 15:
        return 4
    return 2


def positions(data: bytes, slices: int, width: int) -> Iterator[int]:
    """Yield absolute bit positions lazily from little-endian digest chunks."""
    unpack = _CHUNKS[chunk_size(width)].unpack
    end = slices * width
    offset = seed = 0
    while True:
        for value in unpack(xxh3_128_digest(data, seed=seed)):
            yield offset + value % width
            offset += width
            if offset == end:
                return
        seed += 1
