ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim AS resolver

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    COVERAGE_FILE=/tmp/.coverage \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis \
    MYPY_CACHE_DIR=/tmp/mypy \
    RUFF_CACHE_DIR=/tmp/ruff \
    PYTEST_ADDOPTS="-o cache_dir=/tmp/pytest" \
    UV_PROJECT_ENVIRONMENT=/opt/dev \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1

WORKDIR /workspace
RUN python -m pip install --no-cache-dir uv==0.14.0

FROM resolver AS development
COPY pyproject.toml uv.lock ./
ARG DEPENDENCIES=locked
# Keep build and development tools locked. Resolve only runtime and test
# dependencies afresh in the minimum and latest matrix jobs.
RUN uv sync --locked --no-install-project --all-extras --group build && \
    case "$DEPENDENCIES" in \
      locked) ;; \
      minimum|latest) resolution=highest; \
        if [ "$DEPENDENCIES" = minimum ]; then resolution=lowest-direct; fi; \
        uv pip install --python /opt/dev/bin/python --upgrade --resolution "$resolution" -r pyproject.toml --extra test ;; \
      *) exit 2 ;; \
    esac && uv pip check --python /opt/dev/bin/python
ENV PATH="/opt/dev/bin:${PATH}"
COPY . .
USER 1000:1000
CMD ["python", "-m", "pytest", "--cov"]
