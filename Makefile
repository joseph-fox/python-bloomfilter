PYTHON_VERSION ?= 3.12
DEPENDENCIES ?= locked
COVERAGE ?= true
PYTHON_IMAGE ?= python:$(PYTHON_VERSION)-slim
DOCKER_BUILD_ARGS ?= --quiet
IMAGE := pybloom-live-dev:$(PYTHON_VERSION)$(if $(filter-out locked,$(DEPENDENCIES)),-$(DEPENDENCIES))
RUN := docker run --rm --user "$(shell id -u):$(shell id -g)" --volume "$(CURDIR):/workspace"

.PHONY: check image test lint format benchmark shell build lock

check: test lint

image:
	docker build $(DOCKER_BUILD_ARGS) --build-arg PYTHON_IMAGE=$(PYTHON_IMAGE) --build-arg DEPENDENCIES=$(DEPENDENCIES) -t $(IMAGE) .

lock:
	docker build $(DOCKER_BUILD_ARGS) --target resolver --build-arg PYTHON_IMAGE=$(PYTHON_IMAGE) -t pybloom-live-resolver .
	$(RUN) pybloom-live-resolver uv lock $(ARGS)

test: image
	$(RUN) $(IMAGE) python -m pytest $(if $(filter true,$(COVERAGE)),--cov) $(ARGS)

lint: image
	$(RUN) $(IMAGE) sh -ec 'ruff check . && ruff format --check . && mypy'

format: image
	$(RUN) $(IMAGE) ruff format .

benchmark: image
	$(RUN) $(IMAGE) python -m benchmarks.benchmark $(ARGS)

shell: image
	$(RUN) -it $(IMAGE) sh

build: image
	$(RUN) --env GITHUB_REF_TYPE --env GITHUB_REF_NAME $(IMAGE) sh scripts/build.sh
