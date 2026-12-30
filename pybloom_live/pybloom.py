"""Partitioned Bloom filters with fixed or geometrically increasing capacity."""

from __future__ import annotations

import math
from collections.abc import Iterator
from io import BytesIO
from itertools import chain
from typing import BinaryIO, Self

from bitarray import bitarray
from bitarray.util import count_or

from . import _binary as binary
from ._hashing import chunk_size, encode_key, positions

_TIGHTENING_RATIO = 0.9
_MAX_LAYERS = 64  # Each layer at least doubles an unsigned 64-bit capacity.


def _validate(capacity: int, error_rate: float) -> None:
    """Reject invalid sizing inputs before allocating a filter."""
    if type(capacity) is not int or not 0 < capacity < 2**64:
        raise ValueError("capacity must be a positive unsigned 64-bit integer")
    if not isinstance(error_rate, (int, float)) or not 0 < error_rate < 1:
        raise ValueError("error_rate must be between 0 and 1, exclusive")


def _dimensions(capacity: int, error_rate: float) -> tuple[int, int]:
    """Size each slice accounting for the unequal probabilities of modulo buckets.

    Invert the target occupancy to find the largest allowable collision
    probability. Then widen the slice if some bits receive more values.
    """
    _validate(capacity, error_rate)
    slices = math.ceil(-math.log2(error_rate))
    occupancy = error_rate ** (1 / slices)
    limit = -math.expm1(math.log1p(-occupancy) / capacity)
    width = math.ceil(1 / limit)
    space = 1 << (8 * chunk_size(width))
    if width > space:
        raise OverflowError("Slice exceeds the available hash positions")
    # Each bit receives q or q+1 values. Solve sum(p_bit**2) <= limit
    # for the width. Occupancy is concave, so bounding the mean suffices.
    q = space // width
    corrected = math.ceil(space * (2 * q + 1 - space * limit) / (q * (q + 1)))
    return slices, max(width, corrected)


class BloomFilter:
    """A fixed filter with a conservative insertion budget after set operations."""

    def __init__(self, capacity: int, error_rate: float = 0.001) -> None:
        """Allocate one independently addressed slice per hash position."""
        slices, width = _dimensions(capacity, error_rate)
        bits = bitarray(slices * width, endian="little")
        bits.setall(False)
        self._setup(capacity, error_rate, slices, width, bits, 0, capacity)

    def _setup(
        self,
        capacity: int,
        rate: float,
        slices: int,
        width: int,
        bits: bitarray,
        count: int,
        remaining: int,
    ) -> None:
        """Attach validated layout, storage, estimated count and write budget."""
        self.capacity = capacity
        self.error_rate = rate
        self.num_slices = slices
        self.bits_per_slice = width
        self.num_bits = slices * width
        self.bitarray = bits
        self.count = count
        self.remaining_capacity = remaining

    def __contains__(self, key: object) -> bool:
        """Return False for a definite miss and True for a possible match."""
        return self._contains(encode_key(key))

    def _contains(self, data: bytes) -> bool:
        """Probe a normalized key, stopping at the first unset bit."""
        bits = self.bitarray
        for index in positions(data, self.num_slices, self.bits_per_slice):
            if not bits[index]:
                return False
        return True

    def __len__(self) -> int:
        """Count accepted writes, using estimated overlap for merged filters."""
        return self.count

    def _missing(self, data: bytes) -> Iterator[int] | None:
        """Return positions from the first missing bit onward, or None on a hit."""
        indices = positions(data, self.num_slices, self.bits_per_slice)
        for index in indices:
            if not self.bitarray[index]:
                return chain((index,), indices)
        return None

    def _insert(self, indices: Iterator[int], *, check: bool = False) -> bool:
        """Set bits in one pass and spend a slot only on an accepted write."""
        bits = self.bitarray
        found = check
        for index in indices:
            if found and not bits[index]:
                found = False
            bits[index] = True
        if not found:
            self.count += 1
            self.remaining_capacity -= 1
        return found

    def add(self, key: object, skip_check: bool = False) -> bool:
        """Report probable duplicates. Each accepted write consumes one slot."""
        data = encode_key(key)
        if not self.remaining_capacity:
            if not skip_check and self._contains(data):
                return True
            raise IndexError("BloomFilter is at capacity")
        indices = positions(data, self.num_slices, self.bits_per_slice)
        return self._insert(indices, check=not skip_check)

    def _with_bits(self, bits: bitarray, count: int, remaining: int) -> Self:
        """Build an independent result without allocating a redundant array."""
        result = type(self).__new__(type(self))
        result._setup(
            self.capacity,
            self.error_rate,
            self.num_slices,
            self.bits_per_slice,
            bits,
            count,
            remaining,
        )
        return result

    def copy(self) -> Self:
        """Copy the filter and its remaining insertion budget."""
        return self._with_bits(self.bitarray.copy(), self.count, self.remaining_capacity)

    def _estimate(self, occupied: int, upper: int) -> int:
        """Invert bit occupancy, using the recorded bound when fully saturated."""
        if occupied == self.num_bits:
            return upper
        estimate = round(
            math.log1p(-occupied / self.num_bits) / math.log1p(-1 / self.bits_per_slice)
        )
        return min(upper, max(1, estimate)) if occupied else 0

    def estimated_cardinality(self) -> int:
        """Estimate distinct insertions, discounting repeated unchecked writes."""
        return self._estimate(self.bitarray.count(), self.count)

    def _merge_count(self, other: BloomFilter, bits: bitarray, union: bool) -> int:
        """Estimate overlap from union occupancy rather than coincident set bits."""
        if bits == self.bitarray:
            return self.count
        if bits == other.bitarray:
            return other.count
        total = self.count + other.count
        occupied = bits.count() if union else count_or(self.bitarray, other.bitarray)
        combined = max(self.count, other.count, self._estimate(occupied, total))
        # A possible intersection must remain truthy even when rounding
        # erases a small overlap. Empty slices were handled before this call.
        return combined if union else max(1, total - combined)

    def _combine(self, other: BloomFilter, *, union: bool) -> Self:
        """Combine matching layouts with a budget independent of the estimate."""
        if self is other:
            return self.copy()
        if self.capacity != other.capacity or self.error_rate != other.error_rate:
            raise ValueError("Bloom filters must have matching capacities and rates")
        left, right = self.bitarray, other.bitarray
        if left == right:
            select = max if union else min
            select_remaining = min if union else max
            return self._with_bits(
                left.copy(),
                select(self.count, other.count),
                select_remaining(self.remaining_capacity, other.remaining_capacity),
            )
        if union:
            bits = left | right
            remaining = max(0, self.remaining_capacity + other.remaining_capacity - self.capacity)
        else:
            bits = left & right
            width = self.bits_per_slice
            if any(
                bits.find(1, start, start + width) < 0 for start in range(0, self.num_bits, width)
            ):
                bits.setall(False)
                return self._with_bits(bits, 0, self.capacity)
            remaining = max(self.remaining_capacity, other.remaining_capacity)
        count = self._merge_count(other, bits, union)
        if not union:
            count = min(count, self.capacity - remaining)
        return self._with_bits(bits, count, remaining)

    def union(self, other: BloomFilter) -> Self:
        """Return an independent union, charging both operands' used slots."""
        return self._combine(other, union=True)

    def __or__(self, other: BloomFilter) -> Self:
        """Combine compatible filters by union."""
        return self.union(other)

    def intersection(self, other: BloomFilter) -> Self:
        """Keep common bits and at most the smaller insertion budget usage."""
        return self._combine(other, union=False)

    def __and__(self, other: BloomFilter) -> Self:
        """Combine compatible filters by intersection."""
        return self.intersection(other)

    def tofile(self, f: BinaryIO) -> None:
        """Write a self-describing version 5 frame to a blocking binary stream."""
        header = binary.FIXED.pack(
            b"PYBF",
            binary.VERSION,
            binary.LAYOUT,
            self.error_rate,
            self.capacity,
            self.num_slices,
            self.bits_per_slice,
            self.count,
            self.remaining_capacity,
        )
        binary.write_header(f, header)
        binary.write_bits(f, self.bitarray)

    @classmethod
    def _read_layer(
        cls, f: BinaryIO, *, length: int | None = None, expected: tuple[int, float] | None = None
    ) -> Self:
        """Check a complete layer header before reading its bounded payload."""
        header = binary.read_header(f, binary.FIXED, b"PYBF")
        _, _, _, rate, capacity, slices, width, count, remaining = binary.FIXED.unpack(header)
        if expected is not None and (capacity, rate) != expected:
            raise ValueError("Unexpected layer capacity or rate")
        if (slices, width) != _dimensions(capacity, rate):
            raise ValueError("Invalid Bloom filter dimensions")
        size = binary.FIXED.size + 2 * binary.CHECKSUM.size + (slices * width + 7) // 8
        if length is not None and length != size:
            raise ValueError("Unexpected Bloom filter frame length")
        if remaining > capacity or (remaining and count > capacity - remaining):
            raise ValueError("Invalid insertion budget")
        bits = binary.read_bits(f, slices * width)
        if bool(count) != bits.any():
            raise ValueError("Inconsistent Bloom filter count")
        result = cls.__new__(cls)
        result._setup(capacity, rate, slices, width, bits, count, remaining)
        return result

    @classmethod
    def fromfile(cls, f: BinaryIO, n: int = -1) -> Self:
        """Read exactly n bytes or consume the entire fixed-filter stream."""
        if 0 <= n < binary.FIXED.size + binary.CHECKSUM.size:
            raise ValueError("Byte limit is smaller than the filter header")
        result = cls._read_layer(f, length=n if n >= 0 else None)
        if n < 0 and f.read(1):
            raise ValueError("Unexpected trailing Bloom filter data")
        return result

    def __getstate__(self) -> bytes:
        """Use the same versioned frame for pickle and binary storage."""
        stream = BytesIO()
        self.tofile(stream)
        return stream.getvalue()

    def __setstate__(self, state: bytes) -> None:
        """Validate a pickled frame before restoring the object."""
        if not isinstance(state, bytes):
            raise ValueError("Rebuild pre-5 filters from their original keys")
        vars(self).update(vars(type(self).fromfile(BytesIO(state))))


class ScalableBloomFilter:
    """Geometrically growing layers that share a global false-positive target."""

    SMALL_SET_GROWTH = 2
    LARGE_SET_GROWTH = 4

    def __init__(
        self, initial_capacity: int = 100, error_rate: float = 0.001, mode: int = LARGE_SET_GROWTH
    ) -> None:
        """Choose the first capacity, global target and integer growth factor."""
        _validate(initial_capacity, error_rate)
        if type(mode) is not int or not 2 <= mode < 2**31:
            raise ValueError("mode must be a signed 32-bit integer of at least 2")
        if error_rate * (1 - _TIGHTENING_RATIO) == 0:
            raise ValueError("error_rate is too small to allocate a layer")
        self.scale = mode
        self.initial_capacity = initial_capacity
        self.error_rate = error_rate
        self.filters: list[BloomFilter] = []

    def _next_layout(self) -> tuple[int, float]:
        """Allocate the next geometric term or fail before changing any layers."""
        index = len(self.filters)
        capacity = self.initial_capacity * self.scale**index
        rate = self.error_rate * (1 - _TIGHTENING_RATIO) * _TIGHTENING_RATIO**index
        if rate == 0 or capacity >= 2**64:
            raise OverflowError("Next layer exceeds the representable capacity or error budget")
        return capacity, rate

    def __contains__(self, key: object) -> bool:
        """Normalize once and probe the newest layers first."""
        data = encode_key(key)
        for layer in reversed(self.filters):
            if layer._contains(data):
                return True
        return False

    def add(self, key: object) -> bool:
        """Check all layers before committing a write or allocating a new layer."""
        data = encode_key(key)
        layers = reversed(self.filters)
        active = next(layers, None)
        if active is not None:
            missing = active._missing(data)
            if missing is None or any(layer._contains(data) for layer in layers):
                return True
            if active.remaining_capacity:
                return active._insert(missing)
        layer = BloomFilter(*self._next_layout())
        layer._insert(positions(data, layer.num_slices, layer.bits_per_slice))
        self.filters.append(layer)
        return False

    def union(self, other: ScalableBloomFilter) -> Self:
        """Merge matching layers and independently copy any remaining layers."""
        if (self.scale, self.initial_capacity, self.error_rate) != (
            other.scale,
            other.initial_capacity,
            other.error_rate,
        ):
            raise ValueError("Scalable filters must have matching growth, capacity and error rate")
        result = type(self)(self.initial_capacity, self.error_rate, self.scale)
        result.filters = [a | b for a, b in zip(self.filters, other.filters, strict=False)]
        longer = max(self.filters, other.filters, key=len)
        result.filters.extend(layer.copy() for layer in longer[len(result.filters) :])
        return result

    def __or__(self, other: ScalableBloomFilter) -> Self:
        """Return an independent scalable union."""
        return self.union(other)

    @property
    def capacity(self) -> int:
        """Sum the capacities of all allocated layers."""
        return sum(layer.capacity for layer in self.filters)

    @property
    def remaining_capacity(self) -> int:
        """Return writes available before another layer must be allocated."""
        return self.filters[-1].remaining_capacity if self.filters else 0

    @property
    def count(self) -> int:
        """Return the recorded or estimated count across layers."""
        return len(self)

    def __len__(self) -> int:
        """Sum layer counts, which may include cross-layer duplicates after union."""
        return sum(layer.count for layer in self.filters)

    def estimated_cardinality(self) -> int:
        """Sum occupancy estimates across layers without deduplicating between layers."""
        return sum(layer.estimated_cardinality() for layer in self.filters)

    def tofile(self, f: BinaryIO) -> None:
        """Write a checksummed header followed by complete versioned layers."""
        header = binary.SCALABLE.pack(
            b"PYSF",
            binary.VERSION,
            binary.LAYOUT,
            self.error_rate,
            self.initial_capacity,
            self.scale,
            len(self.filters),
        )
        binary.write_header(f, header)
        for layer in self.filters:
            layer.tofile(f)

    @classmethod
    def fromfile(cls, f: BinaryIO) -> Self:
        """Read one scalable frame and validate every layer against its growth policy."""
        header = binary.read_header(f, binary.SCALABLE, b"PYSF")
        _, _, _, rate, initial, scale, count = binary.SCALABLE.unpack(header)
        result = cls(initial, rate, scale)
        if count > _MAX_LAYERS:
            raise ValueError("Invalid layer count")
        for _ in range(count):
            result.filters.append(BloomFilter._read_layer(f, expected=result._next_layout()))
        return result

    def __getstate__(self) -> bytes:
        """Store a versioned scalable filter frame in pickles."""
        stream = BytesIO()
        self.tofile(stream)
        return stream.getvalue()

    def __setstate__(self, state: bytes) -> None:
        """Reject obsolete pickle layouts and restore validated layers."""
        if not isinstance(state, bytes):
            raise ValueError("Rebuild pre-5 filters from their original keys")
        vars(self).update(vars(type(self).fromfile(BytesIO(state))))
