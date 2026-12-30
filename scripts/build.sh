#!/bin/sh
# Build in a fresh container directory so stale host artifacts cannot enter the wheel.
set -eu
root=$PWD
stage=$(mktemp -d)
cp -R pyproject.toml MANIFEST.in README.md CHANGES.txt LICENSE.txt pybloom_live tests benchmarks "$stage/"
cd "$stage"
python -m build --no-isolation
twine check --strict dist/*

uv export --locked --extra test --no-emit-project --project "$root" > test-requirements.txt
# Resolve only the wheel's declared runtime dependencies in a clean environment.
uv venv "$stage/installed"
uv pip install --python "$stage/installed/bin/python" dist/*.whl
cd "$stage/installed"
python -m pip --python "$PWD/bin/python" check
bin/python -c 'import pybloom_live'
# Run pytest with the installed interpreter and locked test dependencies.
uv pip install --python bin/python -r ../test-requirements.txt
bin/python -m pytest -q ../tests/wheel.py
bin/python -m pytest -q ../tests
if [ "${GITHUB_REF_TYPE:-}" = tag ]; then
    version=$(bin/python -c 'from importlib.metadata import version; print(version("pybloom-live"))')
    if [ "$GITHUB_REF_NAME" != "v$version" ]; then
        echo "Release tag $GITHUB_REF_NAME does not match wheel version $version" >&2
        exit 1
    fi
fi
mkdir -p "$root/dist"
cp "$stage"/dist/* "$root/dist/"
