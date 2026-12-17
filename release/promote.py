"""Promote the exact prerelease tested by the native jobs in this workflow run."""

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from suite_version import PREFIX, check_manifest_version, suite_version

HERE = Path(__file__).resolve().parent


def promote(evidence_dir: Path) -> None:
    sources = json.loads((HERE / "sources.json").read_bytes())
    repo = os.environ["GITHUB_REPOSITORY"]
    revision = os.environ["GITHUB_SHA"]
    run = f"https://github.com/{repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    tag = sources["tag"]
    version = suite_version(tag)
    semver = tag.startswith(PREFIX)
    release = ["gh", "release"]
    metadata = json.loads(
        subprocess.check_output(
            [*release, "view", tag, "-R", repo, "--json", "isDraft,isPrerelease,body,assets"]
        )
    )
    if metadata["isDraft"] or not metadata["isPrerelease"]:
        raise ValueError(f"Expected a published prerelease for {tag}")

    # Check the actual public asset identities again immediately before promotion.
    public = {asset["name"]: asset["digest"] for asset in metadata["assets"]}
    base = f"https://github.com/{repo}/releases/download/{tag}"
    with urlopen(f"{base}/manifest.json", timeout=60) as response:
        raw = response.read()
    manifest_sha = (HERE / "manifest.sha256").read_text().split()[0]
    manifest = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != manifest_sha:
        raise ValueError(f"Manifest mismatch for {tag}")
    check_manifest_version(manifest, tag)
    locked = {"manifest.json": manifest_sha}
    for installer in ("install.sh", "install.ps1"):
        locked[installer] = hashlib.sha256((HERE / installer).read_bytes()).hexdigest()
    evidence = []
    for name, expected in sources["projects"].items():
        source = manifest["projects"][name]
        if any(source[key] != value for key, value in expected.items()):
            raise ValueError(f"Unexpected {name} source in {tag}")
        locked[source["url"].rsplit("/", 1)[1]] = source["sha256"]
    baseline = sources["upgrade_from"]
    prior_url = f"https://github.com/{repo}/releases/download/{baseline['tag']}/manifest.json"
    with urlopen(prior_url, timeout=60) as response:
        prior = response.read()
    if hashlib.sha256(prior).hexdigest() != baseline["manifest_sha256"]:
        raise ValueError("Upgrade baseline manifest digest mismatch")
    prior_platforms = json.loads(prior)["platforms"]
    for target in ("macos-arm64", "windows-x64", "linux-x86_64", "linux-arm64"):
        platform = manifest["platforms"][target]
        req = platform["requirements"]
        locked[req["url"].rsplit("/", 1)[1]] = req["sha256"]
        path = evidence_dir / f"{target}.evidence.json"
        record = json.loads(path.read_bytes())
        expected_record = {
            "run": run,
            "workflow_revision": revision,
            "platform": target,
            "manifest_sha256": manifest_sha,
            "packages": platform["packages"],
            "requirements_sha256": req["sha256"],
        }
        for key, value in expected_record.items():
            if record[key] != value:
                raise ValueError(f"{target} evidence has the wrong {key}")
        upgrade = record["upgrade"]
        fixture = target.startswith("linux-") and target not in prior_platforms
        if (
            upgrade["baseline"] != ("first-platform fixture" if fixture else "published release")
            or upgrade["from_manifest_sha256"] != (None if fixture else baseline["manifest_sha256"])
            or upgrade["from"] != (None if fixture else baseline["tag"])
            or upgrade["retrieved_before_and_after"] is not True
            or upgrade["ivfpq_retrieval"] != "passed"
            or (semver and upgrade.get("named_corpora") != "passed")
        ):
            raise ValueError(
                f"Missing verified upgrade from {sources['upgrade_from']['tag']} on {target}"
            )
        evidence.append(path)
        if semver and record.get("runtime", {}).get("mcp_stdio") != "passed":
            raise ValueError(f"Missing installed MCP evidence for {path.name}")
    # Requirements for an existing CPython, verified in Ubuntu's own Python with no network.
    system = manifest["system_python"]
    minor = ".".join(system["python"].split(".")[:2])
    if sorted(system["platforms"]) != ["linux-arm64", "linux-x86_64"]:
        raise ValueError("Expected system-Python locks for Linux x86_64 and arm64")
    for target, platform in system["platforms"].items():
        req = platform["requirements"]
        lock = req["url"].rsplit("/", 1)[1]
        if lock != f"{target}-cp{minor.replace('.', '')}.txt":
            raise ValueError(f"Unexpected system-Python lock name for {target}: {lock}")
        locked[lock] = req["sha256"]
        path = evidence_dir / f"{lock.removesuffix('.txt')}.evidence.json"
        record = json.loads(path.read_bytes())
        expected_record = {
            "run": run,
            "workflow_revision": revision,
            "platform": target,
            "manifest_sha256": manifest_sha,
            "packages": platform["packages"],
            "requirements_sha256": req["sha256"],
            "offline_example": "passed",
        }
        for key, value in expected_record.items():
            if record[key] != value:
                raise ValueError(f"{path.name} has the wrong {key}")
        if not record["python"].startswith(minor + "."):
            raise ValueError(f"{path.name} did not run Python {minor}")
        if semver and record.get("runtime", {}).get("mcp_stdio") != "passed":
            raise ValueError(f"Missing installed MCP evidence for {path.name}")
        evidence.append(path)
    for filename, digest in locked.items():
        if public.get(filename) != f"sha256:{digest}":
            raise ValueError(f"Public release asset differs from the tested release: {filename}")

    commit = json.loads(
        subprocess.check_output(["gh", "api", f"repos/{repo}/commits/refs/tags/{tag}"])
    )
    if commit["sha"] != manifest["projects"]["chatty"]["revision"]:
        raise ValueError(f"{tag} tag points to the wrong Chatty source commit")

    subprocess.run(
        [*release, "upload", tag, *map(str, evidence), "--clobber", "-R", repo], check=True
    )
    assets = json.loads(
        subprocess.check_output([*release, "view", tag, "-R", repo, "--json", "assets"])
    )
    attached = {asset["name"]: asset["digest"] for asset in assets["assets"]}
    for path in evidence:
        locked[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if attached != {name: f"sha256:{sha}" for name, sha in locked.items()}:
        raise ValueError(
            "Release assets do not match the verified wheels, locks, manifest, installers and evidence"
        )
    with TemporaryDirectory() as temp:
        notes = Path(temp) / "notes.md"
        projects = sources["projects"]
        notes.write_text(
            metadata["body"].rstrip()
            + "\n\n"
            + f"Released {datetime.now(UTC).date()} (UTC) with Chatty {projects['chatty']['version']}, "
            + f"text-fetch {projects['text-fetch']['version']} and LitKit {projects['litkit']['version']}.\n\n"
            + f"[Native installer verification on macOS, Windows and Linux]({run}) · "
            + " · ".join(f"[{p.name.split('.')[0]} evidence]({base}/{p.name})" for p in evidence)
            + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                *release,
                "edit",
                tag,
                "-R",
                repo,
                "--prerelease=false",
                "--latest",
                "--title",
                f"Chatty Suite {version}",
                "--notes-file",
                str(notes),
            ],
            check=True,
        )
    latest = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/releases/latest"]))
    if latest["tag_name"] != tag:
        raise RuntimeError(f"Promoted {tag}, but GitHub reports {latest['tag_name']} as latest")


if __name__ == "__main__":
    promote(Path(sys.argv[1]))
