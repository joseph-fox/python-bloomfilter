# Agent Operating Guide (pybloom-live)

## Baseline Context Sync

- Before writing code, read `README.md` and `CHANGES.txt` end to end. Review the affected implementation and tests for the current behaviour.
- Check the active branch and working tree. Preserve unrelated changes.
- Check `pyproject.toml` and `.github/workflows/ci.yml` before changing dependencies, Python support, or release metadata. Verify that the package version, Git tag, GitHub release, and PyPI distribution correspond to the same source.

## Project Architecture

- `pybloom_live/__init__.py` exports the public classes `BloomFilter` and `ScalableBloomFilter`. Exercise these imports in public API tests and examples.
- `pybloom_live/pybloom.py` owns filter sizing, membership, insertion, set operations, and persistence. Keep bit placement in `BloomFilter` and growth policy in `ScalableBloomFilter`.
- `pybloom_live/_hashing.py` owns version 5 key encoding and lazy hash generation. `pybloom_live/_binary.py` owns binary framing, checksums and complete stream reads and writes.
- `tests/` contains the pytest suite and historical rejection fixtures. Keep performance measurements in `benchmarks/benchmark.py`.
- Edit the package sources directly. Leave generated copies in `build/`, `dist/`, and `*.egg-info/` alone.

## Engineering Discipline

- Write clear, idiomatic Python with explicit names and focused functions. Choose the smallest change that solves the problem. Avoid pass-through wrappers, speculative configuration, and unrelated refactoring.
- Give each new or changed function and method a concise docstring describing intent, inputs, and outputs. Explain non-obvious calculations and compatibility constraints where they arise.
- Use ordinary module-level imports. Avoid dynamic imports, manual `sys.modules` changes, and new `ImportError` handlers that hide missing dependencies. Preserve existing compatibility paths when working on unrelated code.
- Fail early on missing requirements. Get explicit user approval before adding fallback behaviour.
- Prefer keyword arguments for clarity in internal calls. Use keyword-only parameters where supported by the project's Python versions. Preserve public calling conventions.
- Keep documentation, examples, fixtures, and expectations aligned with behaviour. Record release-impacting changes in `CHANGES.txt` and explain migration steps in `README.md`.

## Testing and Validation

- Validate every change. For behaviour changes and bug fixes, first write a failing test that captures the requirement. Confirm the failure, implement the change, then run the focused tests and the full suite. For documentation-only edits, verify the affected instructions, examples, and paths.
- Cover each public operation through the caller's full path. Add focused tests for the component that owns the rule. Assert observable results and exceptions. Avoid coupling tests to private helpers, call order, or exact prose unless these are part of the contract.
- Use pytest functions, fixtures and parametrization for all tests. Keep test collection limited to `tests/` for both source and wheel runs. Give each new or modified test a multi-line docstring explaining the scenario, purpose, and expected outcome. Put the closing triple quotes on their own line.
- Use real filters and streams for integration tests. Isolate collaborators at clear boundaries when useful. Use `unittest.mock.patch`, `patch.object`, or `patch.dict` where available. Avoid `pytest.MonkeyPatch`.
- Run all development tools, Python commands, builds and tests in Docker. From the repository root use `make check`, `make test COVERAGE=false ARGS="-k legacy"`, `make format`, `make benchmark` and `make build`. Use `make shell` for other commands and `make lock` after dependency changes. Do not install project dependencies or run tests on the host.
- For compatibility changes, check the Python 3.11–3.15 CI matrix and minimum/latest dependencies where available. Report the interpreter, tests run, failures, and any environments you could not verify.

## Bloom Filter Guardrails

- An inserted key must remain discoverable. A positive lookup means possible membership. Explain this distinction in user-facing examples. With normal duplicate checking, `add()` returns `True` for a probable match and `False` for a new insertion.
- Test known insertions deterministically. For false-positive measurements, use reproducible, disjoint input sets and a statistically justified tolerance. A single absent key can legitimately match.
- Check capacity boundaries, duplicate handling, and counts when changing insertion. For scalable filters, exercise growth across multiple layers and verify that earlier keys remain discoverable. The named growth factors are 2 and 4, with 4 as the default and a tightening ratio of 0.9.
- For set operations, check compatible and incompatible configurations, membership of the result, and independence from both operands. Distinct key counts cannot generally be recovered exactly from combined bit arrays.
- Treat key encoding, hash selection, salts, slice offsets, byte order, and file headers as persistence concerns. A file can load successfully yet lose membership if bit placement changes. Keep v5 vectors stable and reject earlier formats. Preserve the remaining insertion budget independently of approximate counts.
- For persistence changes, round-trip both filter types through real files and `io.BytesIO`. Check membership, metadata, and subsequent insertions. Cover pickle separately when changing object state.
- Keep insertion and lookup efficient. Preserve lazy hash generation and early exits where possible. For performance-sensitive changes, compare throughput, memory use, and false-positive rates under equivalent workloads.

## Git Commit Style

- Follow cbeams style. Use a capitalized, imperative subject of at most 50 characters with no trailing period.
- Leave a blank line before the body and wrap it at 72 characters. Explain why the change matters in paragraphs beginning “Prior to this commit…” and “This commit…”. Put relevant issue references at the bottom.
