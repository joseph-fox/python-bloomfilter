"""Partitioned Bloom filters with fixed or geometrically increasing capacity."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from io import BytesIO
from itertools import chain
from typing import BinaryIO, Self, final

from bitarray import bitarray as BitArray
from bitarray.util import count_or

from . import _binary as binary
from ._hashing import HashLayout, Key, chunk_size, encode_key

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
    # Every accepted one-slice write sets exactly one new bit. Bound the
    # query mass of the capacity hottest buckets, even with modulo bias.
    if slices == 1:
        width = math.ceil(capacity / error_rate)
        space = 1 << (8 * chunk_size(width))
        if width > space:
            raise OverflowError("Slice exceeds the available hash positions")
        quotient, extra = divmod(space, width)
        budget = math.floor(error_rate * space)
        excess = capacity * quotient + min(capacity, extra) - budget
        if excess > 0:
            # Widen until the remainder fits or the quotient decreases.
            width = capacity + (space - budget + quotient - 1) // quotient
        return slices, width
    # Probable matches do not spend slots. Allow for up to p skipped
    # attempts in expectation when sizing for capacity accepted writes.
    limit = -math.expm1(math.log1p(-occupancy) * (1 - error_rate) / capacity)
    width = math.ceil(1 / limit)
    space = 1 << (8 * chunk_size(width))
    if width > space:
        raise OverflowError("Slice exceeds the available hash positions")
    # Each bit receives q or q+1 values. Solve sum(p_bit**2) <= limit
    # for the width. Occupancy is concave, so bounding the mean suffices.
    q = space // width
    corrected = math.ceil(space * (2 * q + 1 - space * limit) / (q * (q + 1)))
    return slices, max(width, corrected)


class _Serializable(ABC):
    """Share the binary representation between streams, bytes and pickles."""

    @abstractmethod
    def tofile(self, stream: BinaryIO) -> None:
        """Write one complete frame."""

    @classmethod
    @abstractmethod
    def fromfile(cls, stream: BinaryIO) -> Self:
        """Read a filter from a binary stream."""

    def to_bytes(self) -> bytes:
        """Return a complete versioned frame."""
        stream = BytesIO()
        self.tofile(stream)
        return stream.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Read exactly one frame with no trailing data."""
        stream = BytesIO(data)
        result = cls.fromfile(stream)
        if stream.read(1):
            raise ValueError("Unexpected trailing data")
        return result

    def __getstate__(self) -> bytes:
        """Store the versioned frame in pickles."""
        return self.to_bytes()

    def __setstate__(self, state: bytes) -> None:
        """Validate the frame before restoring pickled state."""
        if not isinstance(state, bytes):
            raise ValueError("Rebuild pre-5 filters from their original keys")
        vars(self).update(vars(type(self).from_bytes(state)))


@final
class BloomFilter(_Serializable):
    """A fixed filter with a conservative insertion budget after set operations."""

    def __init__(self, capacity: int, error_rate: float = 0.001) -> None:
        """Allocate one independently addressed slice per hash position."""
        slices, width = _dimensions(capacity, error_rate)
        bits = BitArray(slices * width, endian="little")
        bits.setall(False)
        self._setup(
            capacity=capacity,
            error_rate=error_rate,
            num_slices=slices,
            bits_per_slice=width,
            bits=bits,
            count=0,
            remaining_capacity=capacity,
        )

    def __init_subclass__(cls) -> None:
        """Prevent subclass state from being dropped during copying or loading."""
        raise TypeError("BloomFilter does not support subclasses")

    def _setup(
        self,
        *,
        capacity: int,
        error_rate: float,
        num_slices: int,
        bits_per_slice: int,
        bits: BitArray,
        count: int,
        remaining_capacity: int,
    ) -> None:
        """Attach a validated layout, storage and write budget."""
        self._capacity = capacity
        self._error_rate = error_rate
        self._layout = HashLayout(num_slices, bits_per_slice)
        self._bits = bits
        self._count = count
        self._remaining_capacity = remaining_capacity

    @property
    def bitarray(self) -> BitArray:
        """Return an independent snapshot of the packed bits."""
        return self._bits.copy()

    @property
    def num_slices(self) -> int:
        """Return the number of independent probes per key."""
        return self._layout.slices

    @property
    def bits_per_slice(self) -> int:
        """Return the number of positions addressed by each probe."""
        return self._layout.width

    @property
    def num_bits(self) -> int:
        """Return the logical bit length without padding."""
        return len(self._bits)

    @property
    def capacity(self) -> int:
        """Return the maximum accepted writes before merging."""
        return self._capacity

    @property
    def error_rate(self) -> float:
        """Return the requested false-positive target."""
        return self._error_rate

    @property
    def count(self) -> int:
        """Return accepted writes or the merged count estimate."""
        return self._count

    @property
    def remaining_capacity(self) -> int:
        """Return available write slots."""
        return self._remaining_capacity

    @property
    def is_full(self) -> bool:
        """Report whether the next new insertion would fail."""
        return not self._remaining_capacity

    @property
    def fill_ratio(self) -> float:
        """Return the fraction of logical bits set."""
        return self._bits.count() / self.num_bits

    @property
    def estimated_error_rate(self) -> float:
        """Multiply occupied bucket probabilities for independent uniform chunks."""
        width = self.bits_per_slice
        space = 1 << (8 * chunk_size(width))
        quotient, extra = divmod(space, width)
        probability = 1.0
        for start in range(0, self.num_bits, width):
            occupied = self._bits.count(1, start, start + width)
            heavier = self._bits.count(1, start, start + extra)
            probability *= (occupied * quotient + heavier) / space
        return probability

    def __contains__(self, key: object) -> bool:
        """Return False for a definite miss and True for a possible match."""
        return self._contains(encode_key(key))

    def _contains(self, data: bytes) -> bool:
        """Probe a normalized key, stopping at the first unset bit."""
        bits = self._bits
        for index in self._layout.positions(data):
            if not bits[index]:
                return False
        return True

    def __len__(self) -> int:
        """Count accepted writes, using estimated overlap for merged filters."""
        return self.count

    def _probe_for_insert(self, data: bytes) -> Iterator[int] | None:
        """Return positions from the first missing bit onward, or None on a hit."""
        indices = self._layout.positions(data)
        for index in indices:
            if not self._bits[index]:
                return chain((index,), indices)
        return None

    def _insert(self, indices: Iterator[int], *, check: bool = False) -> bool:
        """Set bits in one pass and spend a slot only on an accepted write."""
        bits = self._bits
        found = check
        for index in indices:
            if found and not bits[index]:
                found = False
            bits[index] = True
        if not found:
            self._count += 1
            self._remaining_capacity -= 1
        return found

    def add(self, key: Key, skip_check: bool = False) -> bool:
        """Report probable duplicates. Each accepted write consumes one slot."""
        data = encode_key(key)
        if not self.remaining_capacity:
            if not skip_check and self._contains(data):
                return True
            raise IndexError("BloomFilter is at capacity")
        indices = self._layout.positions(data)
        return self._insert(indices, check=not skip_check)

    def _with_bits(self, bits: BitArray, count: int, remaining: int) -> Self:
        """Build an independent result without allocating a redundant array."""
        result = type(self).__new__(type(self))
        result._setup(
            capacity=self.capacity,
            error_rate=self.error_rate,
            num_slices=self.num_slices,
            bits_per_slice=self.bits_per_slice,
            bits=bits,
            count=count,
            remaining_capacity=remaining,
        )
        return result

    def copy(self) -> Self:
        """Copy the filter and its remaining insertion budget."""
        return self._with_bits(self._bits.copy(), self.count, self.remaining_capacity)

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
        return self._estimate(self._bits.count(), self.count)

    def _validate_compatibility(self, other: BloomFilter) -> None:
        """Reject filters whose bit positions have different meanings."""
        if not isinstance(other, BloomFilter):
            raise TypeError("Fixed filter operations require two BloomFilter instances")
        if self.capacity != other.capacity or self.error_rate != other.error_rate:
            raise ValueError("Bloom filters must have matching capacities and rates")

    def _union_count(self, other: BloomFilter, occupied: int) -> int:
        """Bound the union estimate between the larger count and their sum."""
        return max(self.count, other.count, self._estimate(occupied, self.count + other.count))

    def union(self, other: BloomFilter) -> Self:
        """Charge both budgets only when each input contributes new bits."""
        self._validate_compatibility(other)
        bits = self._bits | other._bits
        if bits == self._bits or bits == other._bits:
            return self._with_bits(
                bits,
                max(self.count, other.count),
                min(self.remaining_capacity, other.remaining_capacity),
            )
        remaining = max(0, self.remaining_capacity + other.remaining_capacity - self.capacity)
        return self._with_bits(bits, self._union_count(other, bits.count()), remaining)

    def __or__(self, other: BloomFilter) -> Self:
        """Combine compatible filters by union."""
        return self.union(other)

    def intersection(self, other: BloomFilter) -> Self:
        """Keep common bits and at most the smaller insertion budget usage."""
        self._validate_compatibility(other)
        bits = self._bits & other._bits
        width = self.bits_per_slice
        if any(bits.find(1, start, start + width) < 0 for start in range(0, self.num_bits, width)):
            bits.setall(False)
            return self._with_bits(bits, 0, self.capacity)
        remaining = max(self.remaining_capacity, other.remaining_capacity)
        count = min(self.count, other.count)
        if bits != self._bits and bits != other._bits:
            combined = self._union_count(other, count_or(self._bits, other._bits))
            # A shared bit in each slice leaves a possible match even if
            # inclusion-exclusion rounds the estimated overlap to zero.
            count = max(1, self.count + other.count - combined)
        # Both inputs may be over-capacity unions. Their counts can exceed
        # the write limit even though neither has any slots remaining.
        return self._with_bits(bits, count, remaining)

    def __and__(self, other: BloomFilter) -> Self:
        """Combine compatible filters by intersection."""
        return self.intersection(other)

    def tofile(self, stream: BinaryIO) -> None:
        """Write a self-describing version 5 frame to a blocking binary stream."""
        self._write_layer(stream)

    def _write_layer(self, stream: BinaryIO) -> bytes:
        """Write a layer and return its checksum for scalable framing."""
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
        binary.write_header(stream, header)
        return binary.write_bits(stream, self._bits, header=header)

    @classmethod
    def _read_layer(
        cls,
        stream: BinaryIO,
        *,
        length: int | None = None,
        expected: tuple[int, float] | None = None,
    ) -> tuple[Self, bytes]:
        """Check a complete layer header before reading its bounded payload."""
        header = binary.read_header(stream, binary.FIXED, b"PYBF")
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
        bits, checksum = binary.read_bits(stream, slices * width, header=header)
        if bool(count) != bits.any():
            raise ValueError("Inconsistent Bloom filter count")
        result = cls.__new__(cls)
        result._setup(
            capacity=capacity,
            error_rate=rate,
            num_slices=slices,
            bits_per_slice=width,
            bits=bits,
            count=count,
            remaining_capacity=remaining,
        )
        return result, checksum

    @classmethod
    def fromfile(cls, stream: BinaryIO, byte_length: int = -1) -> Self:
        """Read exactly byte_length bytes or consume the entire fixed-filter stream."""
        if 0 <= byte_length < binary.FIXED.size + binary.CHECKSUM.size:
            raise ValueError("Byte limit is smaller than the filter header")
        result, _ = cls._read_layer(stream, length=byte_length if byte_length >= 0 else None)
        if byte_length < 0 and stream.read(1):
            raise ValueError("Unexpected trailing Bloom filter data")
        return result


@final
class ScalableBloomFilter(_Serializable):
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
        self._scale = mode
        self._initial_capacity = initial_capacity
        self._error_rate = error_rate
        self._layers: list[BloomFilter] = []

    def __init_subclass__(cls) -> None:
        """Prevent subclass state from being dropped by serialization."""
        raise TypeError("ScalableBloomFilter does not support subclasses")

    @property
    def filters(self) -> tuple[BloomFilter, ...]:
        """Return independent snapshots of the allocated layers."""
        return tuple(layer.copy() for layer in self._layers)

    @property
    def initial_capacity(self) -> int:
        """Return the first layer's maximum write count."""
        return self._initial_capacity

    @property
    def scale(self) -> int:
        """Return the capacity multiplier."""
        return self._scale

    @property
    def error_rate(self) -> float:
        """Return the global false-positive target."""
        return self._error_rate

    @property
    def is_full(self) -> bool:
        """Report whether a new insertion would grow an existing filter."""
        return bool(self._layers) and self._layers[-1].is_full

    @property
    def fill_ratio(self) -> float:
        """Return the fraction of all allocated bits set."""
        total = sum(layer.num_bits for layer in self._layers)
        return sum(layer._bits.count() for layer in self._layers) / total if total else 0.0

    @property
    def estimated_error_rate(self) -> float:
        """Bound the combined risk without assuming independence across layers."""
        return min(1.0, sum(layer.estimated_error_rate for layer in self._layers))

    def _next_layout(self) -> tuple[int, float]:
        """Allocate the next geometric term or fail before changing any layers."""
        index = len(self._layers)
        capacity = self.initial_capacity * self.scale**index
        rate = self.error_rate * (1 - _TIGHTENING_RATIO) * _TIGHTENING_RATIO**index
        if rate == 0 or capacity >= 2**64:
            raise OverflowError("Next layer exceeds the representable capacity or error budget")
        return capacity, rate

    def __contains__(self, key: object) -> bool:
        """Normalize once and probe the newest layers first."""
        data = encode_key(key)
        for layer in reversed(self._layers):
            if layer._contains(data):
                return True
        return False

    def add(self, key: Key) -> bool:
        """Check all layers before committing a write or allocating a new layer."""
        data = encode_key(key)
        layers = reversed(self._layers)
        newest = next(layers, None)
        if newest is not None:
            missing = newest._probe_for_insert(data)
            if missing is None or any(layer._contains(data) for layer in layers):
                return True
            if newest.remaining_capacity:
                return newest._insert(missing)
        layer = BloomFilter(*self._next_layout())
        layer._insert(layer._layout.positions(data))
        self._layers.append(layer)
        return False

    def union(self, other: ScalableBloomFilter) -> Self:
        """Merge matching layers and independently copy any remaining layers."""
        if not isinstance(other, ScalableBloomFilter):
            raise TypeError("Scalable union requires two ScalableBloomFilter instances")
        if (self.scale, self.initial_capacity, self.error_rate) != (
            other.scale,
            other.initial_capacity,
            other.error_rate,
        ):
            raise ValueError("Scalable filters must have matching growth, capacity and error rate")
        result = type(self)(self.initial_capacity, self.error_rate, self.scale)
        result._layers = [a | b for a, b in zip(self._layers, other._layers, strict=False)]
        longer = max(self._layers, other._layers, key=len)
        result._layers.extend(layer.copy() for layer in longer[len(result._layers) :])
        return result

    def __or__(self, other: ScalableBloomFilter) -> Self:
        """Return an independent scalable union."""
        return self.union(other)

    @property
    def capacity(self) -> int:
        """Sum the capacities of all allocated layers."""
        return sum(layer.capacity for layer in self._layers)

    @property
    def remaining_capacity(self) -> int:
        """Return writes available before another layer must be allocated."""
        return self._layers[-1].remaining_capacity if self._layers else 0

    @property
    def count(self) -> int:
        """Return the recorded or estimated count across layers."""
        return len(self)

    def __len__(self) -> int:
        """Sum layer counts, which may include cross-layer duplicates after union."""
        return sum(layer.count for layer in self._layers)

    def estimated_cardinality(self) -> int:
        """Sum occupancy estimates across layers without deduplicating between layers."""
        return sum(layer.estimated_cardinality() for layer in self._layers)

    def tofile(self, stream: BinaryIO) -> None:
        """Write a checksummed header followed by complete versioned layers."""
        header = binary.SCALABLE.pack(
            b"PYSF",
            binary.VERSION,
            binary.LAYOUT,
            self.error_rate,
            self.initial_capacity,
            self.scale,
            len(self._layers),
        )
        binary.write_header(stream, header)
        checksums = b"".join(layer._write_layer(stream) for layer in self._layers)
        binary.write_all(stream, binary.envelope_checksum(header, checksums))

    @classmethod
    def fromfile(cls, stream: BinaryIO) -> Self:
        """Read one scalable frame and validate every layer against its growth policy."""
        header = binary.read_header(stream, binary.SCALABLE, b"PYSF")
        _, _, _, rate, initial, scale, count = binary.SCALABLE.unpack(header)
        result = cls(initial, rate, scale)
        if count > _MAX_LAYERS:
            raise ValueError("Invalid layer count")
        checksums = []
        for _ in range(count):
            layer, checksum = BloomFilter._read_layer(stream, expected=result._next_layout())
            checksums.append(checksum)
            result._layers.append(layer)
        if binary.read_exact(stream, binary.CHECKSUM.size) != binary.envelope_checksum(
            header, b"".join(checksums)
        ):
            raise ValueError("Invalid scalable filter checksum")
        return result
