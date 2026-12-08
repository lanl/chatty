# The December native pilot's Linux ARM64 suite image. Verify its image ID
# against the registration before building. The context contains three wheels.
FROM chatty-agent-benchmark:suite
COPY *.whl /tmp/wheels/
RUN set -eu; py=$(dirname "$(readlink -f /usr/local/bin/chatty)")/python; \
    "$py" -m pip install --no-index --no-deps --force-reinstall /tmp/wheels/*.whl; \
    "$py" -m pip check; rm -r /tmp/wheels
COPY record_cli.py /opt/bench/record_cli.py
RUN mkdir /opt/bench/bin && chmod 755 /opt/bench/record_cli.py && \
    for tool in chatty litkit text-fetch; do ln -s ../record_cli.py /opt/bench/bin/$tool; done
ENV PATH="/opt/bench/bin:${PATH}"
