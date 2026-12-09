# The registered base image supplies Chatty, LitKit, the CLI trace and raw-file tools.
FROM chatty-agent-benchmark:discovery-126
RUN set -eu; py=$(dirname "$(readlink -f /usr/local/bin/chatty)")/python; \
    "$py" -m pip install --no-cache-dir "mcp==1.30.0"; \
    "$py" -m pip check
