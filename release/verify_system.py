"""Install a published Python 3.14 lock into Ubuntu's own python3, then use the suite offline.

This is the path a container image takes: the README's commands install the suite into
the image's system Python, the embedding models are downloaded while the container still
has a network, and then the network is removed before the bundled example is searched.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

from suite_version import check_manifest_version
from verify import checked_download

HERE = Path(__file__).resolve().parent
IMAGE = "ubuntu:26.04"
CONTAINER = "chatty-system-python"
SUITE = "/opt/chatty-suite"
CHECKS = "/tmp/chatty-checks"
MODELS = "/opt/chatty-models"
MACHINES = {"linux-x86_64": "x86_64", "linux-arm64": "aarch64"}


def system_command(readme: str, target: str) -> str:
    for block in re.finditer(r"<!-- system-python-([\w -]+) -->\n```\w+\n(.*?)\n```", readme, re.S):
        if target in block[1].split():
            return block[2]
    raise ValueError(f"No published system-Python command for {target}")


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+ docker", shlex.join(args), flush=True)
    return subprocess.run(["docker", *args], check=check, text=True, stdout=subprocess.PIPE)


def run_in(script: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a POSIX shell script as root in the container, with the suite first on PATH."""
    env = ["-e", f"PATH={SUITE}/bin:/usr/sbin:/usr/bin:/sbin:/bin", "-e", "HOME=/root"]
    # The models go where the README tells an image build to put them.
    env += ["-e", f"HF_HOME={MODELS}"]
    result = docker("exec", *env, CONTAINER, "/bin/sh", "-euc", script, check=False)
    print(result.stdout, end="", flush=True)
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, script, result.stdout)
    return result


def verify(target: str, evidence: Path) -> None:
    assert platform.system() == "Linux" and platform.machine() == MACHINES[target]
    readme = (HERE.parent / "README.md").read_text(encoding="utf-8")
    command = system_command(readme, target)
    sources = json.loads((HERE / "sources.json").read_text())
    base = f"https://github.com/lanl/chatty/releases/download/{sources['tag']}"
    manifest_sha = (HERE / "manifest.sha256").read_text().split()[0]
    manifest = json.loads(checked_download(f"{base}/manifest.json", manifest_sha))
    check_manifest_version(manifest, sources["tag"])
    system = manifest["system_python"]
    lock = system["platforms"][target]
    requirements = lock["requirements"]
    urls = re.findall(r"https?://[^\s'\x22)]+", command)
    assert urls == [requirements["url"]], f"README must install {requirements['url']}"
    checked_download(requirements["url"], requirements["sha256"])
    minor = ".".join(system["python"].split(".")[:2])

    docker("pull", "--quiet", IMAGE)
    image = docker("image", "inspect", "--format", "{{index .RepoDigests 0}}", IMAGE).stdout.strip()
    docker("rm", "--force", CONTAINER, check=False)
    docker("run", "--detach", "--name", CONTAINER, image, "sleep", "infinity")
    try:
        run_in(
            "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; "
            "apt-get install -y -qq --no-install-recommends python3 python3-venv ca-certificates"
        )
        python = run_in("python3 -c 'import platform; print(platform.python_version())'")
        python_version = python.stdout.strip()
        assert python_version.startswith(minor + "."), f"{IMAGE} ships Python {python_version}"
        print(command, flush=True)
        run_in(command)

        listed = json.loads(run_in(f"{SUITE}/bin/python -m pip list --format json").stdout)
        installed = {
            re.sub(r"[-_.]+", "-", row["name"]).lower(): row["version"]
            for row in listed
            if row["name"] != "pip"
        }
        expected = {name: row["version"] for name, row in lock["packages"].items()}
        assert installed == expected, "pip installed packages outside the lock"
        run_in(f"{SUITE}/bin/python -m pip check")
        versions = {}
        for name, source in sources["projects"].items():
            result = run_in(f"{name} --version").stdout.strip()
            assert result.split()[-1] == source["version"], result
            versions[name] = result
        # Bake the embedding models in, as an image build would, then remove the network.
        run_in("chatty models --download --json")
        models = json.loads(run_in("chatty models --json").stdout)
        assert models["hf_cache"] == MODELS and models["all_ready"], models
        docker("network", "disconnect", "bridge", CONTAINER)
        reach = run_in(
            "python3 -c \"import socket; socket.create_connection(('github.com', 443), timeout=10)\"",
            check=False,
        )
        assert reach.returncode, "The container still reaches the network"

        run_in(f"mkdir -p {CHECKS}")
        for path in (HERE / "probe.py", HERE.parent / "ci/check_example_corpus.py"):
            docker("cp", str(path), f"{CONTAINER}:{CHECKS}/{path.name}")
        probe = run_in(f"cd /tmp && {SUITE}/bin/python -I {CHECKS}/probe.py").stdout
        runtime = json.loads(probe.splitlines()[-1])
        assert runtime["python"] == python_version and runtime["machine"] == MACHINES[target]
        assert runtime["base_prefix"] == "/usr", runtime
        assert runtime["faiss_cpu_distribution"] == expected["faiss-cpu"]
        run_in(f"cd /tmp && {SUITE}/bin/python {CHECKS}/check_example_corpus.py")
    finally:
        docker("rm", "--force", CONTAINER, check=False)

    context = HERE / "runner.json"
    runner = json.loads(context.read_bytes()) if context.exists() else os.environ
    run_id = runner.get("GITHUB_RUN_ID")
    record = {
        "run": f"https://github.com/{runner['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
        if run_id
        else None,
        "attempt": runner.get("GITHUB_RUN_ATTEMPT"),
        "workflow_revision": runner.get("GITHUB_SHA"),
        "runner_image": runner.get("ImageVersion", platform.platform()),
        "platform": target,
        "lock": Path(requirements["url"]).stem,
        "image": image,
        "python": python_version,
        "commands": command.splitlines(),
        "manifest_sha256": manifest_sha,
        "requirements_sha256": requirements["sha256"],
        "verified_wheels": len(installed),
        "pip_check": "passed",
        "cli": versions,
        "runtime": runtime,
        "offline_example": "passed",
        "offline_checks": "network removed after model download; bundled example exact and "
        "semantic retrieval, quotation check and index update",
    }
    print(json.dumps(record, indent=2), flush=True)
    record["packages"] = lock["packages"]
    evidence.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]).resolve())
