# syntax=docker/dockerfile:1.7
# One disposable Linux ARM64 worker per session for #211: Codex CLI, the
# installed Chatty CLI and the bundled demo corpus, with no checkout.
FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
ARG CHATTY_COMMIT=7433f1c97e606248e98e614f644c3d82b0e8ed84
ADD --checksum=sha256:191243322a421a9d6004051abae7258438566b726ac748d91a10c6aaf01bfeff \
    https://github.com/openai/codex/releases/download/rust-v0.177.4/codex-aarch64-unknown-linux-musl.tar.gz /tmp/codex.tar.gz
ADD --checksum=sha256:e7ff6d4a2f1b8487e50945ff5db6092a553110694c5af5888e3a4ae2db4fe28b \
    https://github.com/openai/codex/releases/download/rust-v0.177.4/bwrap-aarch64-unknown-linux-musl.tar.gz /tmp/bwrap.tar.gz
RUN tar -xzf /tmp/codex.tar.gz -C /tmp && tar -xzf /tmp/bwrap.tar.gz -C /tmp && \
    install -m 755 /tmp/codex-aarch64-unknown-linux-musl /usr/local/bin/codex && \
    install -D -m 755 /tmp/bwrap-aarch64-unknown-linux-musl /usr/local/bin/codex-resources/bwrap && \
    rm /tmp/codex* /tmp/bwrap*
RUN python -m venv /opt/chatty-suite/venv && \
    /opt/chatty-suite/venv/bin/pip install --no-cache-dir \
        "chatty @ https://github.com/lanl/chatty/archive/${CHATTY_COMMIT}.tar.gz" && \
    ln -s venv/bin /opt/chatty-suite/current
ENV PATH="/opt/chatty-suite/current:${PATH}"
RUN useradd --create-home worker && \
    HOME=/home/worker chatty corpus create demo --example --json >/dev/null && \
    mkdir -p /home/worker/work/sources && \
    cp /opt/chatty-suite/venv/lib/python3.13/site-packages/chatty/examples/los-alamos/*.pdf \
        /home/worker/work/sources/ && \
    chown -R worker:worker /home/worker && chown -R root:root /home/worker/Chatty && \
    chmod -R a+rX,go-w /home/worker/Chatty
USER worker
WORKDIR /home/worker/work
