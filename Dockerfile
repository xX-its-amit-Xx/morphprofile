# syntax=docker/dockerfile:1
#
# Container image for morphprofile.
#
# Builds on the slim Python 3.11 base (the package's target runtime). The
# `build-essential` toolchain and `libgomp1` (OpenMP runtime) are installed so
# the optional `lightgbm` wheel can compile/run; everything else is pure-Python
# or ships manylinux wheels. We copy the dependency-defining files first so the
# (expensive) `pip install` layer is cached and only re-run when dependencies
# change, not on every source edit.
FROM python:3.11-slim AS runtime

# Keep Python predictable and quiet inside the container.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System libraries needed to build/run the optional heavy extras (lightgbm).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# --- Dependency layer (cached) -------------------------------------------------
# Copy only the files needed to resolve and install dependencies first, so the
# install layer is reused as long as these do not change.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# Install morphprofile with the full + dev extras (lightgbm/shap/umap/pycytominer
# and the test tooling). `--no-cache-dir` keeps the image small.
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir ".[full,dev]"

# --- Source layer --------------------------------------------------------------
# Now copy the rest of the project (examples, docs, tests, configs). Changes here
# do not bust the dependency cache above.
COPY . .

# Show the CLI help by default; override with e.g.
#   docker run --rm morphprofile run examples/example_config.yaml
CMD ["morphprofile", "--help"]
