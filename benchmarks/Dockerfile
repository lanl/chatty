FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS raw
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl perl poppler-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /work
FROM raw AS suite
COPY install.sh /tmp/chatty-install.sh
RUN sh /tmp/chatty-install.sh --prefix /opt/chatty-suite --bin-dir /usr/local/bin --no-modify-path && chmod -R a+rX /opt/chatty-suite
