# pybloom-live

Use a Bloom filter to check whether you've seen a key without storing every
key in memory. A fixed filter for one million keys at a 0.1% false-positive
target uses about **1.8 MB** of bit storage.

- **A negative lookup is definitive.** The key is absent from the filter.
- **A positive lookup is a possible match.** If skipping a new key could
  lose data, confirm the match against your source of truth.

## Installation

```sh
python -m pip install pybloom-live
```

This README describes **version 5.0**. The command above installs the latest
published release. Version 5 requires Python 3.11+, bitarray 3.0+ and xxhash
3.5+. To work with the code in this checkout, see [Development with Docker](#development-with-docker).

**Upgrading an existing filter?** Version 5 changes the file format and key
encoding. [Rebuild from the original keys](#upgrading-to-50) before switching readers.

## Quick start

Use `BloomFilter` when you know how many keys to expect.

```python
from pybloom_live import BloomFilter

seen = BloomFilter(capacity=1_000_000, error_rate=0.001)

print(seen.add("first"))  # False — inserted
print(seen.add("first"))  # True — already present
print("first" in seen)  # True
print(len(seen))  # 1
```

**`add(key)` reports whether the key appeared to be present before the call.**
It returns `False` after inserting a new key. A probable match returns `True`
and consumes no capacity.

Both filters accept built-in `str`, `bytes` and `int` keys. They distinguish
`1`, `"1"` and `b"1"`. Booleans, subclasses of supported types and other
objects raise `TypeError`. For custom objects, choose a stable identifier
and use it consistently for insertion and lookup.

## Choose a filter

| | `BloomFilter` | `ScalableBloomFilter` |
| --- | --- | --- |
| Best for | A known upper bound | An input stream of unknown size |
| Allocation | One bit array up front | New layers as needed |
| When full | Raises `IndexError` on a new insertion | Allocates another layer on a new insertion |
| Set operations | Union and intersection | Union |

A full fixed filter still recognizes probable duplicates. To skip duplicate
checks, use `add(key, skip_check=True)` on a fixed filter. Each successful
call returns `False` and consumes one slot, even for a repeated key.

### Grow as keys arrive

```python
from pybloom_live import ScalableBloomFilter

seen = ScalableBloomFilter(initial_capacity=100, error_rate=0.001)
for key in range(10_000):
    seen.add(key)

print(all(key in seen for key in range(10_000)))  # True
print(seen.remaining_capacity)  # Slots left in the newest layer
```

The first insertion allocates the first layer. Lookups check newer layers
first. The default `LARGE_SET_GROWTH` quadruples each new layer's capacity.
Pass `mode=ScalableBloomFilter.SMALL_SET_GROWTH` to double it instead.
Smaller layers can reduce unused space but may require more lookups.

If multiple threads share a filter and any thread can modify it, synchronize
all access, including lookups, merges and serialization.

## Inspect a filter

| Expression | Meaning |
| --- | --- |
| `len(f)` or `f.count` | Accepted writes, or an estimated count after a set operation |
| `f.capacity` | Fixed write limit or total capacity of allocated layers |
| `f.remaining_capacity` | Writes available before the filter refuses an insertion or grows |
| `f.is_full` | Whether the fixed filter or newest allocated layer has exhausted its slots |
| `f.estimated_cardinality()` | Estimated number of distinct keys based on occupied bits |
| `f.fill_ratio` | Fraction of allocated bits set |
| `f.estimated_error_rate` | Estimated false-positive probability based on the current bits |

Use `remaining_capacity` to decide how many writes are available after a
merge. Subtracting `len(f)` from `f.capacity` can give a different answer.
A new scalable filter has zero allocated slots and reports `is_full=False`.

Checking fullness and remaining capacity takes constant time. Cardinality,
fill and error estimates scan the bit storage. Cardinality is capped by the
recorded count and can discount repeated unchecked writes. Scalable filters
sum layer estimates, so a key present in several layers can be counted more
than once. The combined error estimate sums layer probabilities up to 100%.

Configuration and counters are read-only. Accessing `f.bitarray` on a fixed
filter or `f.filters` on a scalable filter copies the underlying storage.
Both classes are final. To store application metadata, wrap the filter in
your own class.

## Combine filters

```python
from pybloom_live import BloomFilter

left = BloomFilter(capacity=100)
right = BloomFilter(capacity=100)

for key in ("apple", "pear"):
    left.add(key)
for key in ("pear", "plum"):
    right.add(key)

combined = left | right
common = left & right

print("plum" in combined)  # True
print("pear" in common)  # True
```

Mixing fixed and scalable filters raises `TypeError`. Match the capacity
and error rate for fixed filters. For scalable unions, match the initial
capacity, error rate and growth factor. Incompatible settings raise
`ValueError`. Results are independent of both inputs. Use `f.copy()`
to duplicate a fixed filter.

**Union.** When both inputs contribute new bits, the result charges both
inputs' used slots. Two fixed filters with 250 writes each can exhaust a
capacity of 500 even if the estimated count is lower. If one bit array
contains the other, the larger slot usage applies. Repeating a union with
the same input preserves the budget. With partial overlap, grouping can
affect counts and budgets. A union can exceed the target error rate.

**Intersection.** The result uses the smaller slot usage. If any slice has
no shared bits, the result is empty. Otherwise the count is at least one.
Even disjoint inputs can produce a nonempty intersection, so verify any
overlap that matters against the original keys.

## Save and restore

Use `to_bytes()` and `from_bytes()` for a single filter in memory. Restore
it with the same class that wrote it.

```python
from pybloom_live import BloomFilter

seen = BloomFilter(capacity=100)
seen.add("first")

data = seen.to_bytes()
restored = BloomFilter.from_bytes(data)

print("first" in restored)  # True
print(restored.remaining_capacity)  # 99
```

For files and other blocking binary streams, use `tofile()` and `fromfile()`.
This example uses a temporary file that closes automatically.

```python
from tempfile import TemporaryFile

from pybloom_live import ScalableBloomFilter

seen = ScalableBloomFilter()
seen.add(42)

with TemporaryFile() as stream:
    seen.tofile(stream)
    stream.seek(0)
    restored = ScalableBloomFilter.fromfile(stream)

print(42 in restored)  # True
```

- `from_bytes()` rejects trailing bytes. `BloomFilter.fromfile(stream)`
  reads through EOF. Use `byte_length=n` to read an exact frame length.
  `ScalableBloomFilter.fromfile(stream)` consumes one frame.
- The reader and writer retry short transfers and work on non-seekable
  streams. Truncation raises `ValueError`. A stalled write raises
  `BlockingIOError`.
- CRC32 checks cover the header, the header and payload together, and the
  ordered layers of a scalable filter. They detect accidental corruption
  but provide no authentication. Only unpickle trusted data.

**Replacing a saved filter.** Write a temporary file in the destination
directory, flush it, call `os.fsync(stream.fileno())`, close it and then
call `os.replace(temp, path)`. Clean up the temporary file on failure.
Writing directly over a live file risks leaving a partial update.

## Upgrading to 5.0

Version 5 uses layout 2. Earlier files and pickles, including pre-release
version 5 layout 1, must be rebuilt. A Bloom filter cannot enumerate its keys.

1. Keep the original key source and the old reader available.
2. Create a new filter and insert the original keys using supported types.
3. Save it separately, reload it and verify known members.
4. Switch readers and writers together.

Version 5 encodes each key once per operation and hashes it with seeded
XXH3-128 using little-endian digest chunks. Type tags distinguish UTF-8
strings, raw bytes and integers encoded as a sign and little-endian magnitude.

## Sizing and performance

Choose an `error_rate` strictly between zero and one. For example,
`0.001` targets about one false positive per 1,000 absent queries.
Lower targets require more memory and more probes per lookup.

The following sizes are for a fixed filter with capacity 1,000,000.
They exclude Python object overhead and use decimal megabytes.

| Target error rate | Bits per key | Bit storage |
| ---: | ---: | ---: |
| 10% | 5.38 | 0.67 MB |
| 1% | 9.69 | 1.21 MB |
| 0.1% | 14.39 | 1.80 MB |
| 0.01% | 19.19 | 2.40 MB |
| 0.001% | 23.97 | 3.00 MB |

### Measure false positives

Query keys you know were never inserted. Counting skipped insertions can
include real duplicates and measures the filter while it is still filling.

```python
from pybloom_live import BloomFilter

seen = BloomFilter(capacity=10_000, error_rate=0.001)
for key in range(10_000):
    seen.add(key)

queries = range(10_000, 110_000)
matches = sum(key in seen for key in queries)
print(f"Observed false-positive rate: {matches / len(queries):.3%}")
```

### How sizing works

A fixed filter uses `ceil(-log2(error_rate))` slices. Insertion and lookup
probe at most one bit per slice after encoding and hashing. A miss can
stop at the first unset bit. A scalable lookup may visit every layer.
Copying, combining and saving scale with the amount of bit storage.

Sizing accounts for uneven probabilities when digest values map to bit
positions. At targets of 50% or higher, each accepted checked write sets
one new bit. The single slice accommodates the full write budget even for
the most likely positions. With multiple slices, sizing allows for
`capacity / (1 - error_rate)` attempts to account for skipped matches.

Scalable layer `i`, starting at zero, receives a target of
`error_rate * (1 - r) * r**i`, where `r = 0.9`. These targets sum to the
global target over infinitely many layers. Observed rates vary with the keys.

Capacities must be positive unsigned 64-bit integers. Growth factors range
from 2 through 2³¹ − 1. Each layer's rate must be representable as a positive
float. Growth raises `OverflowError` before allocating a layer if its rate
underflows to zero or its capacity exceeds the format limit.

## Development with Docker

Install Docker and GNU Make, start Docker and run the following command
from the repository root.

```sh
make check
```

Run all development tools and tests in Docker. Make builds the image,
mounts the checkout at `/workspace` and runs as your user. Edits persist
on the host. The default image uses Python 3.12 and `uv.lock`.

| Command | Purpose |
| --- | --- |
| `make check` | Run pytest, Ruff lint and format checks, and strict mypy |
| `make test` | Run pytest on `tests/` with a 95% coverage threshold |
| `make test COVERAGE=false ARGS="-k legacy -q"` | Run selected tests without the coverage threshold |
| `make lint` | Check linting, formatting and types |
| `make format` | Apply Ruff formatting |
| `make benchmark` | Measure fixed and scalable filters |
| `make build` | Validate the source distribution and wheel, test the installed wheel and save both in `dist/` |
| `make lock` | Refresh the lockfile after dependency changes |
| `make lock ARGS=--upgrade` | Upgrade locked dependencies |
| `make shell` | Open an interactive development container |

### Test configurations

```sh
make test PYTHON_VERSION=3.15
make test PYTHON_VERSION=3.11 DEPENDENCIES=minimum
make test PYTHON_VERSION=3.15 DEPENDENCIES=latest
make check DOCKER_BUILD_ARGS=--progress=plain
```

The `v5-*.bin` fixtures verify exact bytes across Python versions.
Historical 4.0.0 fixtures verify rejection of old layouts. Pytest collects
tests from `tests/` only. README examples are excluded.

### Benchmarks

```sh
make benchmark ARGS="--size 10000 --rate 0.001 --key bytes --key-length 128 --repeat 3"
```

Choose `int`, `str` or `bytes` keys. Use `--key-length` for text or bytes.
Compare runs on the same interpreter and machine. Prepared batches exclude
key generation, while end-to-end builds include it.

The benchmark reports timing, throughput, storage, layer counts and
allocations. It samples early, late and uniformly spaced hits, measures
100,000 absent queries and compares checked and unchecked fixed writes
after equal numbers of attempts. Set operations cover 100%, 75%, 50% and
0% input overlap and unequal layer counts when available.

### Release process

CI runs on Python 3.11–3.15, includes minimum and latest dependency checks
and runs weekly. The release build pins the Python image by digest using
`PYTHON_IMAGE`. It installs the wheel in a fresh environment, checks runtime
dependencies with `pip check` and runs pytest with that environment's Python.

1. Configure a PyPI trusted publisher for `ci.yml` and the `pypi` GitHub
   environment. Ensure the workflow exists on the default branch.
2. Update the changelog and create a reviewed tag matching the package version.
3. Manually run the workflow against that tag. For version 5.0.0, use
   `gh workflow run ci.yml --ref v5.0.0`.

Only a manual run against a matching version tag publishes to PyPI and
creates the GitHub release.

## Background and license

This fork of pybloom implements the approach described in “Scalable
Bloom Filters” by P. S. Almeida, C. Baquero, N. Preguiça and D. Hutchison
(GLOBECOM 2007). See [LICENSE.txt](LICENSE.txt) for the MIT license.
