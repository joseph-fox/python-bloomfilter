"""Compare construction, prepared inputs and set operations with controlled overlap."""

from __future__ import annotations

import argparse
import io
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from importlib.metadata import version

from pybloom_live import BloomFilter, ScalableBloomFilter

Filter = BloomFilter | ScalableBloomFilter
Key = Callable[[int], object]


def measure(name: str, operation: Callable[[], object], repeats: int, units: int = 1) -> None:
    """Print the median, best time and throughput without tracing overhead."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        times.append(time.perf_counter() - start)
        del result
    median = statistics.median(times)
    print(f"{name:24} median {median:.7f}s  min {min(times):.7f}s  {units / median:14,.0f} ops/s")


def run(size: int, rate: float, key: Key, repeats: int, scalable: bool, samples: int) -> None:
    """Time prepared batches separately from end-to-end key generation."""

    def empty() -> Filter:
        """Create a fresh filter with the requested workload settings."""
        return ScalableBloomFilter(100, rate) if scalable else BloomFilter(size, rate)

    def populate(start: int = 0, count: int = size) -> Filter:
        """Generate a contiguous range and insert every key."""
        bloom = empty()
        for i in range(start, start + count):
            bloom.add(key(i))
        return bloom

    def report(label: str, current: Filter) -> None:
        """Compare disjoint queries after the same number of distinct attempts."""
        trials = 100_000
        errors = sum(key(i) in current for i in range(size, size + trials))
        print(
            f"{label} attempts={size:,} accepted={len(current):,} "
            f"remaining={current.remaining_capacity:,} fill={current.fill_ratio:.4%} "
            f"target={rate:.6%} estimated={current.estimated_error_rate:.6%} "
            f"observed={errors / trials:.6%} ({errors}/{trials})"
        )

    hits = [key(i) for i in range(samples)]
    misses = [key(i) for i in range(size, size + samples)]

    def prepared(unchecked: bool = False) -> Filter:
        """Time construction and insertion with key creation outside the clock."""
        bloom = empty()
        if unchecked and isinstance(bloom, BloomFilter):
            for item in hits:
                bloom.add(item, skip_check=True)
        else:
            for item in hits:
                bloom.add(item)
        return bloom

    print(
        f"\n{'scalable' if scalable else 'fixed'}  n={size:,}  target={rate:g}  batch={samples:,}"
    )
    measure("generate + build", populate, repeats, size)
    measure("prepared build", prepared, repeats, samples)
    if not scalable:
        measure("prepared unchecked", lambda: prepared(True), repeats, samples)
    bloom = populate()
    layers = bloom.filters if isinstance(bloom, ScalableBloomFilter) else [bloom]
    print(f"Layers {len(layers)}  logical bits {sum(layer.num_bits for layer in layers):,}")
    measure("duplicate", lambda: sum(bloom.add(x) for x in hits), repeats, samples)
    batch = min(samples, max(1, size // 4))
    for label, indices in [
        ("earliest", range(batch)),
        ("latest", range(size - batch, size)),
        ("uniform", (i * size // batch for i in range(batch))),
    ]:
        queries = [key(i) for i in indices]
        measure(
            f"present {label}",
            lambda queries=queries: sum(x in bloom for x in queries),
            repeats,
            batch,
        )
    measure("absent", lambda: sum(x in bloom for x in misses), repeats, samples)
    report("checked", bloom)
    if isinstance(bloom, BloomFilter):
        unchecked = BloomFilter(size, rate)
        for i in range(size):
            unchecked.add(key(i), skip_check=True)
        report("unchecked", unchecked)
        del unchecked
    for percent in (100, 75, 50, 0):
        other = populate(size - size * percent // 100)
        measure(f"union {percent}% overlap", lambda other=other: bloom | other, repeats)
        if isinstance(bloom, BloomFilter):
            measure(f"intersection {percent}%", lambda other=other: bloom & other, repeats)
    tracemalloc.start()
    merged = bloom | other
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del merged
    print(f"Peak traced disjoint union allocation {peak:,} bytes")
    if isinstance(bloom, BloomFilter):
        measure("copy", bloom.copy, repeats)
    elif len(layers) > 1:
        shorter = populate(0, 100)
        measure("unequal layers", lambda: bloom | shorter, repeats)
    measure("serialize", lambda: bloom.tofile(io.BytesIO()), repeats)
    stream = io.BytesIO()
    bloom.tofile(stream)
    data = stream.getvalue()
    print(f"Serialized size {len(data):,} bytes")
    measure("deserialize", lambda: type(bloom).fromfile(io.BytesIO(data)), repeats)


def main() -> None:
    """Validate workload dimensions and record each run's environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=10000)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--key", choices=["int", "str", "bytes"], default="int")
    parser.add_argument("--key-length", type=int, default=0, help="Minimum text or bytes length")
    args = parser.parse_args()
    if args.size < 1 or args.repeat < 1 or not 0 < args.rate < 1:
        parser.error("use positive sizes and repeats and a rate strictly between 0 and 1")
    if args.key_length < 0 or (args.key_length and args.key == "int"):
        parser.error("--key-length requires str or bytes keys and a nonnegative length")

    def key(i: int) -> object:
        """Create deterministic integer or zero-padded decimal keys."""
        if args.key == "int":
            return i
        value = str(i).zfill(args.key_length)
        return value.encode() if args.key == "bytes" else value

    print(
        platform.platform(),
        platform.machine(),
        "Python",
        platform.python_version(),
        "bitarray",
        version("bitarray"),
        "xxhash",
        version("xxhash"),
    )
    print(f"Repeats {args.repeat}  key {args.key}  minimum length {args.key_length}")
    samples = min(args.size, 100_000, max(1, (16 << 20) // max(1, args.key_length)))
    for scalable in (False, True):
        run(args.size, args.rate, key, args.repeat, scalable, samples)


if __name__ == "__main__":
    main()
