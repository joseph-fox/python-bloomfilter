"""Framing for binary version 5. CRC32 detects accidental corruption."""

from __future__ import annotations

from struct import Struct
from typing import BinaryIO
from zlib import crc32

from bitarray import bitarray

FIXED = Struct("<4sBBdQQQQQ")
SCALABLE = Struct("<4sBBdQII")
CHECKSUM = Struct("<I")
VERSION = 5
LAYOUT = 2  # Typed keys, seeded XXH3-128, little-endian chunks and bits.
_CHUNK_BYTES = 1 << 20


def read_exact(stream: BinaryIO, size: int) -> bytes:
    """Read one field from a blocking stream, retrying short reads."""
    data = None
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if chunk is None:
            raise BlockingIOError("Stream is not ready for reading")
        if not chunk:
            raise ValueError("Truncated Bloom filter")
        if len(chunk) == size:
            return chunk
        if data is None:
            data = bytearray()
        data.extend(chunk)
        remaining -= len(chunk)
    return bytes(data or b"")


def write_all(stream: BinaryIO, data: bytes | memoryview) -> None:
    """Write the complete buffer or raise if the output stops making progress."""
    pending = memoryview(data)
    while pending:
        written = stream.write(pending)
        if not written:
            raise BlockingIOError("Bloom filter write made no progress")
        pending = pending[written:]


def write_header(stream: BinaryIO, header: bytes) -> None:
    """Protect metadata separately so readers can validate it before allocation."""
    write_all(stream, header + CHECKSUM.pack(crc32(header)))


def read_header(stream: BinaryIO, layout: Struct, magic: bytes) -> bytes:
    """Verify the filter kind, format, hash layout and header checksum."""
    header = read_exact(stream, layout.size)
    if header[:6] != magic + bytes((VERSION, LAYOUT)):
        raise ValueError("Expected a version 5 filter of the requested kind and layout")
    if read_exact(stream, CHECKSUM.size) != CHECKSUM.pack(crc32(header)):
        raise ValueError("Invalid Bloom filter header checksum")
    return header


def write_bits(stream: BinaryIO, bits: bitarray, *, header: bytes) -> bytes:
    """Return the frame checksum after writing the bits and checksum."""
    data = memoryview(bits)
    write_all(stream, data)
    checksum = CHECKSUM.pack(crc32(data, crc32(header)))
    write_all(stream, checksum)
    return checksum


def read_bits(stream: BinaryIO, length: int, *, header: bytes) -> tuple[bitarray, bytes]:
    """Validate a packed payload in bounded chunks and discard byte padding."""
    bits = bitarray(endian="little")
    remaining = (length + 7) // 8
    checksum = crc32(header)
    while remaining:
        chunk = read_exact(stream, min(remaining, _CHUNK_BYTES))
        bits.frombytes(chunk)
        checksum = crc32(chunk, checksum)
        remaining -= len(chunk)
    if read_exact(stream, CHECKSUM.size) != CHECKSUM.pack(checksum):
        raise ValueError("Invalid Bloom filter payload checksum")
    if bits[length:].any():
        raise ValueError("Invalid Bloom filter padding")
    del bits[length:]
    return bits, CHECKSUM.pack(checksum)


def envelope_checksum(header: bytes, layers: bytes) -> bytes:
    """Bind ordered layer checksums to the scalable header, excluding CRC trailers."""
    return CHECKSUM.pack(crc32(layers, crc32(header)))
