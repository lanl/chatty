#!/usr/local/bin/python
"""Record completion of the three benchmark CLI entry points, including in pipelines."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    tool = Path(sys.argv[0]).name
    args = sys.argv[1:]
    if tool not in {"chatty", "litkit", "text-fetch"}:
        sys.exit("Unknown suite command")
    status = subprocess.run([f"/opt/chatty-suite/current/{tool}", *args]).returncode
    trace = os.environ.get("CHATTY_BENCH_TRACE")
    if trace:
        event = {"tool": tool, "args": args, "exit": status, "clock": time.monotonic()}
        with open(trace, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
    sys.exit(status if status >= 0 else 128 - status)
