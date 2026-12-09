# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable
RUN pip install --no-cache-dir "maturin>=1.9,<2"

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY rust ./rust
COPY python ./python
RUN maturin build --profile dist --compatibility linux --out /dist

FROM python:3.12-slim

COPY --from=builder /dist /tmp/dist
RUN pip install --no-cache-dir /tmp/dist/*.whl \
    && rm -rf /tmp/dist \
    && useradd --create-home --uid 1000 preembed

USER preembed
WORKDIR /data
ENTRYPOINT ["preembed"]
CMD ["--help"]
