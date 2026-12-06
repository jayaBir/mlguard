# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
FROM ${PYTHON_IMAGE} AS builder
WORKDIR /build
COPY pyproject.toml README.md LICENSE constraints*.txt ./
RUN python -c 'import subprocess, sys, tomllib; from pathlib import Path; p=tomllib.loads(Path("pyproject.toml").read_text())["project"]; subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefix=/install", "-c", "constraints-serving.txt", *p["dependencies"], *p["optional-dependencies"]["serving"]])'
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps --prefix=/install .

FROM ${PYTHON_IMAGE} AS runtime
ARG SOURCE_COMMIT=""
ARG SOURCE_BRANCH=""
ARG SOURCE_DIRTY=unknown
ARG SOURCE_METHOD=operator_supplied
ARG IMAGE_CREATED=""
ARG APP_VERSION=0.1.0
LABEL org.opencontainers.image.source="https://github.com/jayaBir/mlguard" \
      org.opencontainers.image.revision="${SOURCE_COMMIT}" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.created="${IMAGE_CREATED}"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true \
    MLGUARD_BUILD_PROVENANCE=/app/build-provenance.json
WORKDIR /app
COPY --from=builder /install/ /usr/local/
COPY configs ./configs
COPY scripts ./scripts
RUN groupadd --gid 10001 mlguard && useradd --uid 10001 --gid mlguard --create-home mlguard \
    && install -d -o mlguard -g mlguard /state/tracking /state/governance /state/training /state/drift \
    && python -c 'import importlib.metadata as m, json, os; from pathlib import Path; Path("build-provenance.json").write_text(json.dumps(dict(commit=os.environ["SOURCE_COMMIT"], branch=os.environ["SOURCE_BRANCH"], dirty=os.environ["SOURCE_DIRTY"], method=os.environ["SOURCE_METHOD"], created=os.environ["IMAGE_CREATED"], version=m.version("mlguard"))),encoding="utf-8")'
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "mlguard.serving"]

FROM runtime AS test
USER root
COPY pyproject.toml README.md LICENSE constraints*.txt ./
COPY src ./src
COPY tests ./tests
RUN python -m pip install --no-cache-dir -c constraints-serving.txt '.[dev,serving-test]'
USER 10001:10001
ENTRYPOINT ["python", "-m", "pytest", "-q"]

FROM runtime AS final

FROM ${PYTHON_IMAGE} AS source-verification
ARG SOURCE_COMMIT
ARG SOURCE_BRANCH
COPY . /context/
RUN python /context/scripts/verify_build_context.py /context /committed-source.json "${SOURCE_COMMIT}" "${SOURCE_BRANCH}"

FROM runtime AS committed
COPY --from=source-verification --chmod=0444 /committed-source.json /app/committed-source.json
