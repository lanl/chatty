FROM chatty-agent-benchmark:raw AS installed
COPY install.sh /tmp/release-install.sh
RUN sh /tmp/release-install.sh --prefix /opt/chatty-suite --bin-dir /usr/local/bin --no-modify-path && chmod -R a+rX /opt/chatty-suite
COPY record_cli.py /opt/bench/record_cli.py
RUN mkdir /opt/bench/bin && chmod 755 /opt/bench/record_cli.py && for tool in chatty litkit text-fetch; do ln -s ../record_cli.py /opt/bench/bin/$tool; done
ENV PATH="/opt/bench/bin:${PATH}"

FROM installed AS mcp
RUN set -eu; python_dir=$(dirname "$(readlink -f /usr/local/bin/chatty)"); "$python_dir/python" -m pip install --no-cache-dir 'mcp==1.30.0'; "$python_dir/python" -m pip check
