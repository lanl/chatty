# syntax=docker/dockerfile:1.7
# One disposable Linux ARM64 worker per session for #211: Codex CLI, the
# installed Chatty CLI and the bundled demo corpus, with no checkout.
FROM --platform=linux/arm64 python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
ARG CHATTY_COMMIT=7433f1c97e606248e98e614f644c3d82b0e8ed84
ADD --checksum=sha256:708fa553af00bb0ced3695b4d461517a27274aa95bb0d4431061e71f962c0f94 \
    https://github.com/openai/codex/releases/download/rust-v0.177.4/codex-package-aarch64-unknown-linux-musl.tar.gz /tmp/codex.tar.gz
RUN mkdir /opt/codex && tar -xzf /tmp/codex.tar.gz -C /opt/codex && rm /tmp/codex.tar.gz
RUN python -m venv /opt/chatty-suite/venv && \
    /opt/chatty-suite/venv/bin/pip install --no-cache-dir \
        "chatty @ https://github.com/lanl/chatty/archive/${CHATTY_COMMIT}.tar.gz" && \
    ln -s venv/bin /opt/chatty-suite/current && \
    ln -s /opt/chatty-suite/current/chatty /usr/local/bin/chatty
# Codex runs commands in a login shell, which resets PATH from /etc/profile.
ENV PATH="/opt/codex/bin:/opt/codex/codex-path:${PATH}"
RUN useradd --create-home worker && \
    HOME=/home/worker chatty corpus create demo --example --json >/dev/null && \
    mkdir -p /home/worker/work/sources && \
    cp /opt/chatty-suite/venv/lib/python3.13/site-packages/chatty/examples/los-alamos/*.pdf \
        /home/worker/work/sources/ && \
    chown -R worker:worker /home/worker && chown -R root:root /home/worker/Chatty && \
    chmod -R a+rX,go-w /home/worker/Chatty
USER worker
WORKDIR /home/worker/work
