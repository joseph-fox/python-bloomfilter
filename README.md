# pybloom-live

A Bloom filter answers “Have I seen this key?” using a compact bit array.
A negative lookup means the key is absent. A positive lookup can be a false
positive. If skipping a new key would lose data, confirm positive matches
against your source of truth.

Install with `python -m pip install pybloom-live`. Version 5 requires
Python 3.11 or later, bitarray 3.0 or later and xxhash 3.5 or later.

**Upgrading from 4.x or earlier?** Rebuild from the original keys before
switching readers. Version 5 rejects old files and pickles. See
[Upgrading to 5.0](#upgrading-to-50).

## Choose a filter

Use `BloomFilter` when you know the maximum number of keys. A capacity of
one million at a 0.1% target uses about 1.8 MB of bit storage.

```pycon
>>> from pybloom_live import BloomFilter, ScalableBloomFilter
>>> seen = BloomFilter(capacity=1_000_000, error_rate=0.001)
>>> seen.add("first")
False
>>> seen.add("first")
True
>>> "first" in seen
True
>>> len(seen)
1

```

`add(key)` returns `False` when it inserts a key and `True` for a probable
duplicate. A full fixed filter still recognizes probable duplicates. It
raises `IndexError` for an additional insertion. Fixed filters also accept
`add(key, skip_check=True)`, which counts every write and returns `False`.
Use it only when you can tolerate counting duplicates.

Use `ScalableBloomFilter` for unknown input sizes. It allocates its first
layer on demand and checks newer layers first.

```pycon
>>> growing = ScalableBloomFilter(initial_capacity=100, error_rate=0.001)
>>> for key in range(10_000):
...     _ = growing.add(key)
>>> all(key in growing for key in range(10_000))
True
>>> trials = 100_000
>>> false_matches = sum(key in growing for key in range(10_000, 10_000 + trials))
>>> observed_rate = false_matches / trials

```

Use disjoint queries to measure the false-positive rate. The difference
between input size and `len(growing)` measures skipped insertions during
growth and can include actual duplicates.

The default `LARGE_SET_GROWTH` multiplies capacity by four. Choose
`mode=ScalableBloomFilter.SMALL_SET_GROWTH` to double capacity and reduce
unused space at the cost of more layer checks. Growth factors from 2 through 2³¹ − 1 fit
the file format. Both classes require a positive capacity that fits an
unsigned 64-bit integer and a target strictly between zero and one.
The per-layer rate must be representable as a positive float.

A scalable filter raises `OverflowError` before allocating a layer whose
rate underflows to zero or whose capacity no longer fits the file format.
Synchronize access externally when sharing a filter across threads that
can modify it, including during lookups, merges and serialization.

### Sizing and performance

Each fixed filter uses `ceil(-log2(error_rate))` slices. Sizing accounts
for the chosen integer slice count and the uneven distribution that can
result from mapping a digest chunk into a slice with modulo. Scalable layer
`i`, starting at zero, receives `error_rate * (1 - r) * r**i` with
`r = 0.9`. These targets sum to the requested global rate. Actual results
vary with the keys and hash distribution.

For a fixed filter storing one million keys, the ideal bit-storage
requirements are approximately as follows. Integer slice counts, modulo
compensation and byte alignment can increase the actual size.

| Target | Ideal bits/key | Decimal MB |
| --- | ---: | ---: |
| 10% | 4.79 | 0.60 |
| 1% | 9.59 | 1.20 |
| 0.1% | 14.38 | 1.80 |
| 0.01% | 19.17 | 2.40 |
| 0.001% | 23.96 | 3.00 |

Fixed insertion and lookup take at most one bit probe per slice plus key
encoding and hashing. A miss can stop at the first unset bit. A scalable
lookup may visit every layer. Growth is geometric, and later layers use
more slices. Copying, combining and saving filters scale with bit storage.

## Combine filters

`a.copy()` gives an independent fixed filter. Fixed filters support
`a | b` (union) and `a & b` (intersection). Scalable filters support union.
Use matching capacities, error rates and layouts. Scalable filters must
also have matching growth factors. Incompatible inputs raise `ValueError`.
Results own their bit arrays.

### Counts and insertion limits

* `len(f)` and `f.count` record accepted writes. Set operations estimate
  overlap from occupancy and inclusion-exclusion. These counts are approximate.
* `f.estimated_cardinality()` estimates distinct keys from occupied bits,
  capped by the recorded count. This can discount unchecked duplicates.
  Scalable filters sum layer estimates and may double-count keys across layers.
* `f.remaining_capacity` gives the number of writes available before a
  fixed filter refuses more insertions or a scalable filter needs another
  layer. A new scalable filter reports zero until its first allocation.

For example, a union of two filters with capacity 500 and 250 accepted
writes each can report fewer than 500 keys while having zero slots left.
Union charges both operands' used slots unless their bit arrays are
identical, in which case the greater usage applies. A union can exceed
the target error rate. Rebuild with more capacity if the target matters.

An intersection uses the smaller slot usage. If any slice has no shared
bits, no key can match and the result is reset to empty. Otherwise the
estimated count is at least one, so a possible match remains truthy.
This example has exactly one shared input, but its estimated size can
differ from one.

```python
left, right = BloomFilter(7), BloomFilter(7)
for i in range(3):
    left.add(i)
    right.add(i + 2)
common = left & right
assert 2 in common
print(common.estimated_cardinality())
```

## Save and restore

```pycon
>>> from io import BytesIO
>>> stream = BytesIO()
>>> growing.tofile(stream)
>>> _ = stream.seek(0)
>>> restored = ScalableBloomFilter.fromfile(stream)
>>> 42 in restored
True

```

Use blocking binary streams. Short reads and writes are retried. A
truncated frame raises `ValueError`, and a stalled write raises
`BlockingIOError`. No seeking is required. A fixed filter reads through
EOF unless given an exact byte length as `BloomFilter.fromfile(stream, n)`.
A scalable filter consumes its header and declared layers.

Version 5 records the filter kind, format and hash layout. Headers and
packed bits have separate CRC32 checksums to catch accidental corruption.
These checks provide no authentication. Only unpickle trusted data.

### Upgrading to 5.0

1. Retain the original key source and the old reader until migration is
   complete. A Bloom filter cannot enumerate the original keys.
2. Construct a fresh version 5 filter and insert the original keys again.
   Save it to a separate file, reload it, and check known members.
3. Switch all readers and writers together. Earlier files and pickles,
   including old copies and unions with unreliable counts, are unsupported.

Version 5 uses seeded XXH3-128 and little-endian digest chunks for all
filter sizes. It encodes a key once per operation. Strings use UTF-8,
bytes use their raw contents, and integers use decimal text. Type tags
distinguish `1`, `"1"` and `b"1"`. Other objects use their qualified
type name and string representation. For durable keys, choose a stable
representation that stays the same across processes and releases.

## Development with Docker

Install Docker and GNU Make, start Docker, then run `make check` from the
repository root. Docker builds the development image on the first run.
Python, package dependencies and development tools live in the container.
The same Make targets run locally and in GitHub Actions.

| Command | What it does |
| --- | --- |
| `make check` | Run tests, lint, formatting checks and strict type checks |
| `make test` | Run pytest on `tests/` with branch coverage |
| `make test ARGS="-k legacy -q"` | Run only pytest cases matching `legacy` |
| `make lint` | Check Ruff linting, formatting and mypy |
| `make format` | Apply Ruff formatting to the checkout |
| `make benchmark` | Benchmark fixed and scalable filters |
| `make build` | Validate distributions, run pytest against the installed wheel and save both files in `dist/` |
| `make lock` | Refresh the development lockfile after changing project dependencies |
| `make shell` | Open an interactive container for other development commands |

Each command mounts your checkout at `/workspace` and runs as your user.
File edits persist on the host. Containers are removed on exit. Docker
reuses cached dependencies until the Python version, dependency settings
or dependency files change. The default image uses Python 3.12 and
`uv.lock`. Use `make lock ARGS=--upgrade` to update the pinned tools.
Full test runs enforce 95% coverage. Passing pytest arguments runs a
focused test selection without the full-suite threshold.

```sh
make test PYTHON_VERSION=3.15
make test PYTHON_VERSION=3.11 DEPENDENCIES=minimum
make test PYTHON_VERSION=3.15 DEPENDENCIES=latest
make check DOCKER_BUILD_ARGS=--progress=plain
make benchmark ARGS="--size 10000 --rate 0.001 --key bytes --key-length 128 --repeat 3"
```

Use `make shell` for an interactive Python session or to run individual
tools. Run all development commands and tests in Docker.

The benchmark accepts `int`, `str` and `bytes` keys. Use `--key-length`
for text and bytes, for example 8, 32, 128, 1024 or 16384. It reports
environment versions, median and minimum times, throughput, layer counts,
logical bits, serialized size, disjoint union allocations and the observed
error over 100,000 disjoint queries. Prepared batches exclude key generation
and are bounded in size. End-to-end builds include generation. Set-operation
measurements use 100%, 75%, 50% and 0% input overlap and unequal layer
counts when available. Compare runs on the same interpreter and machine.

The files in `tests/fixtures/` are from the 4.0.0 release. They verify
that old layouts are rejected. The version 5 tests also cover hash vectors,
fragmented streams, checksum errors and randomized membership invariants.

### Release process

CI checks Python 3.11–3.15, minimum and latest dependencies, and the built
wheel. The build installs the wheel in a fresh environment with its declared
dependencies and runs `pip check` before testing it. Tests also run weekly.
Configure a PyPI trusted publisher for `ci.yml` and the `pypi`
GitHub environment before publishing. Update the changelog, create a
reviewed tag matching the package version, then manually run the workflow
against that tag with `gh workflow run ci.yml --ref v5.0.0`. The workflow
must exist on the default branch. Only a manual run against a matching
version tag publishes to PyPI and creates the GitHub release.

## Background

This fork of pybloom implements the approach described in “Scalable
Bloom Filters” by P. S. Almeida, C. Baquero, N. Preguiça and D. Hutchison
(GLOBECOM 2007). See [LICENSE.txt](LICENSE.txt) for the MIT license.
