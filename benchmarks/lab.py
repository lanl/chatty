"""Disposable Docker workspaces and a shared, isolated catalog for the paired pilot."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

Record = dict[str, Any]
HERE = Path(__file__).resolve().parent
SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
MODEL_DIRS = ("models--allenai--specter2_base", "models--sentence-transformers--all-mpnet-base-v2")


def docker(*args: str, timeout: float = 60) -> bytes:
    return subprocess.run(
        ["docker", *args], capture_output=True, check=True, timeout=timeout
    ).stdout


def mount(path: Path, dest: str) -> list[str]:
    return ["--mount", f"type=bind,src={path.resolve()},dst={dest},readonly"]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode() + b"\0" + bytes.fromhex(digest(p)))
    return h.hexdigest()


@contextmanager
def laboratory(raw_image: str, sources: Record, catalog: list[str]) -> Iterator[tuple[str, Path]]:
    """Only the replay container sees the catalog files and its transient TLS key."""
    network = "chatty-pilot-" + uuid.uuid4().hex
    service = network + "-catalog"
    with tempfile.TemporaryDirectory(prefix="chatty-catalog-") as temp:
        root = Path(temp)
        originals = root / "originals"
        originals.mkdir()
        for ident in catalog:
            shutil.copyfile(sources[ident]["path"], originals / (ident + ".xml"))
        cert = root / "replay.pem"
        key = root / "replay.key"
        cfg = root / "tls.cnf"
        cfg.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n[dn]\nCN=Benchmark replay\n[ext]\nsubjectAltName=DNS:www.ebi.ac.uk,DNS:eutils.ncbi.nlm.nih.gov\nbasicConstraints=critical,CA:TRUE\n"
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-nodes",
                "-newkey",
                "rsa:2048",
                "-days",
                "2",
                "-config",
                str(cfg),
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            capture_output=True,
            check=True,
        )
        docker("network", "create", "--internal", network)
        try:
            docker(
                "run",
                "--detach",
                "--name",
                service,
                "--network",
                network,
                "--network-alias",
                "www.ebi.ac.uk",
                "--network-alias",
                "eutils.ncbi.nlm.nih.gov",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "32",
                *mount(originals, "/catalog"),
                *mount(cert, "/tls/ca.pem"),
                *mount(key, "/tls/key.pem"),
                *mount(HERE / "replay.py", "/replay.py"),
                raw_image,
                "python",
                "/replay.py",
                "/catalog",
                "--cert",
                "/tls/ca.pem",
                "--key",
                "/tls/key.pem",
            )
            probe = [
                "python",
                "-c",
                "import socket; socket.create_connection(('127.0.0.1',443),1).close()",
            ]
            for attempt in range(20):
                try:
                    docker("exec", service, *probe)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 19:
                        raise
                    time.sleep(0.2)
            yield network, cert
        finally:
            subprocess.run(["docker", "rm", "-f", service], capture_output=True)
            docker("network", "rm", network)


@contextmanager
def workspace(
    arm: str,
    image: str,
    lab: tuple[str, Path],
    inputs: Path,
    index: Path,
    models: Path,
    collection: bool,
    *,
    trace_cli: bool = False,
) -> Iterator[str]:
    name = "chatty-job-" + uuid.uuid4().hex
    network, cert = lab
    options = [
        "--network",
        network if collection else "none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        "--pids-limit",
        "128",
        "--cpus",
        "2",
        "--memory",
        "4g",
        "--tmpfs",
        "/tmp:rw,nosuid,size=128m,mode=1777",
        "--tmpfs",
        "/work:rw,nosuid,size=128m,mode=1777",
        "-w",
        "/work",
        "-e",
        "HOME=/work",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "PYTHONIOENCODING=utf-8",
    ]
    volume = name + "-files"
    if trace_cli:
        options.extend(["-e", "CHATTY_BENCH_TRACE=/tmp/bench-cli.jsonl"])
    if collection:
        docker(
            "volume",
            "create",
            "--driver",
            "local",
            "--opt",
            "type=tmpfs",
            "--opt",
            "device=tmpfs",
            "--opt",
            "o=size=32m,mode=1777",
            volume,
        )
        options.extend(
            ["--mount", "type=volume,src=" + volume + ",dst=/work/collected,volume-nocopy"]
        )
        options.extend(
            [
                *mount(cert, "/etc/pilot-replay.pem"),
                "-e",
                "REQUESTS_CA_BUNDLE=/etc/pilot-replay.pem",
                "-e",
                "CURL_CA_BUNDLE=/etc/pilot-replay.pem",
                "-e",
                "SSL_CERT_FILE=/etc/pilot-replay.pem",
                "-e",
                "NCBI_EMAIL=replay@example.invalid",
            ]
        )
    else:
        options += mount(inputs, "/inputs")
        if arm == "suite":
            options.extend(
                [
                    *mount(index, "/index"),
                    "-e",
                    "CHATTY_RAG_WORKSPACE=/index",
                    "-e",
                    "LITKIT_WORKSPACE=/index",
                    "-e",
                    "HF_HOME=/models",
                    "-e",
                    "HF_HUB_OFFLINE=1",
                    "-e",
                    "LITKIT_FORCE_DEVICE=cpu",
                ]
            )
            for folder in MODEL_DIRS:
                options += mount(models / "hub" / folder, "/models/hub/" + folder)
    try:
        docker("run", "--detach", "--name", name, *options, image, "sleep", "infinity")

        yield name
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        if collection:
            docker("volume", "rm", volume)


def shell(
    container: str,
    command: str,
    seconds: float,
    *,
    cwd: str = "/work",
    output_bytes: int | None = None,
) -> str:
    # The model's shell runs only inside the disposable job container. Limit captured
    # output inside Docker so a long command cannot fill the controller's memory.
    capture = "import subprocess,sys; p=subprocess.Popen(['/bin/sh','-c',sys.argv[1]],stdout=subprocess.PIPE,stderr=subprocess.STDOUT); b=p.stdout.read(8001); sys.stdout.buffer.write(b[:8000]); p.kill() if len(b)>8000 else None; sys.exit(p.wait())"
    if output_bytes is not None:
        # Drain long guides so truncating model-visible text doesn't kill a
        # successful CLI invocation before it can log its exit status.
        capture = """
import subprocess, sys
p = subprocess.Popen(["/bin/sh", "-c", sys.argv[1]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
limit = int(sys.argv[2])
data = p.stdout.read(limit + 1)
if len(data) > limit:
    marker = b"\\n[output truncated]"
    data = data[:limit-len(marker)] + marker
    while p.stdout.read(65536):
        pass
sys.stdout.buffer.write(data)
sys.exit(p.wait())
"""
    p = subprocess.run(
        [
            "docker",
            "exec",
            "--workdir",
            cwd,
            container,
            "python",
            "-c",
            capture,
            command,
            str(output_bytes or 8000),
        ],
        capture_output=True,
        timeout=max(0.01, seconds),
    )
    return f"exit {p.returncode}\n" + (p.stdout + p.stderr)[:8000].decode(errors="replace")


def snapshot(container: str, task: Record) -> list[Record]:
    """Freeze files from the stopped job filesystem using the host Docker client."""
    root = task["output_root"]
    if root != "collected":
        raise ValueError("Unsupported collection output root")
    docker("pause", container)
    try:
        image = docker("inspect", "--format", "{{.Image}}", container).decode().strip()
        archive = docker(
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--mount",
            "type=volume,src=" + container + "-files,dst=/collected,readonly",
            image,
            "tar",
            "-cf",
            "-",
            "-C",
            "/collected",
            ".",
        )
    finally:
        docker("unpause", container)
    files = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for info in tar:
            name = PurePosixPath(info.name)
            if not info.isfile() or name.suffix.lower() not in task["eligible_extensions"]:
                continue
            f = tar.extractfile(info)
            if f is not None:
                files.append({"name": str(name), "sha256": hashlib.sha256(f.read()).hexdigest()})
    return sorted(files, key=lambda f: f["name"])


def preflight(
    images: Record,
    lab: tuple[str, Path],
    inputs: Path,
    index: Path,
    models: Path,
    task: Record,
    sources: Record,
) -> Record:
    expected = {sources[i]["sha256"] for i in task["catalog"]}
    receipts: Record = {}
    for arm, image in images.items():
        with workspace(arm, image, lab, inputs, index, models, True) as c:
            if arm == "suite":
                cmd = "text-fetch europepmc fetch --query 'rain gauge' --max-results 4 --email replay@example.invalid --out /work/collected --json --yes"
                instructions = shell(c, cmd, 60)
                if not instructions.startswith("exit 0\n"):
                    raise ValueError(instructions)
            else:
                script = (
                    "import json,subprocess\nfrom pathlib import Path\nfrom urllib.request import urlopen\nrows=json.load(urlopen('"
                    + SEARCH
                    + "/search?query=rain%20gauge'))['resultList']['result']\nfor r in rows:\n p=r['pmcid']; Path('/work/collected',p+'.xml').write_bytes(urlopen('"
                    + EFETCH
                    + "?db=pmc&id='+p[3:]).read())"
                )
                docker("exec", c, "python", "-c", script)
            files = snapshot(c, task)
            if {f["sha256"] for f in files} != expected:
                raise ValueError(f"{arm} failed to fetch the registered catalog")
            receipts[arm] = {"collection_files": files}
        with workspace(arm, image, lab, inputs, index, models, False) as c:
            count = docker(
                "exec",
                c,
                "python",
                "-c",
                "from pathlib import Path; print(sum(1 for p in Path('/inputs').iterdir() if p.is_file() and p.read_bytes()))",
            )
            if int(count) != len(sources):
                raise ValueError(f"{arm} cannot read every public original")
            receipts[arm]["readable_sources"] = int(count)
            if arm == "suite":
                probe = json.loads(
                    docker(
                        "exec", c, "chatty", "retrieve", "calibration", "--mode", "exact", "--json"
                    )
                )
                if not probe.get("results"):
                    raise ValueError("The registered index is not searchable")
                receipts[arm]["retrieval_probe_results"] = len(probe["results"])
    return receipts
