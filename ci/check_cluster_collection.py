"""Drive a queued collection through an emulated scheduler and the installed engines."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from chatty.corpora.collection import Request
from chatty.rag.models import MODELS, model_cache


def stage_site_cache(cache: Path) -> None:
    """Build the test site's safe-only cache from the installed laptop models."""
    source = model_cache()
    for model in MODELS:
        snapshot = model.snapshot(source)
        repo = cache / "hub" / ("models--" + model.repo.replace("/", "--"))
        staged = repo / "snapshots" / snapshot.name
        shutil.copytree(snapshot, staged, ignore=shutil.ignore_patterns("*.bin"))
        (repo / "refs").mkdir()
        (repo / "refs/main").write_text(snapshot.name, encoding="ascii")
        if (
            model.repo != "allenai/specter2_base"
            or (staged / "model.safetensors").is_file()
            or (staged / "model.safetensors.index.json").is_file()
        ):
            continue

        # LitKit's site image converts this published checkpoint during staging.
        import torch
        from safetensors.torch import save_file

        checkpoint = snapshot / "pytorch_model.bin"
        with checkpoint.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != "801eda968fad1752fe846a8e572bfdc25202be85544680dda4c99f4589646ebc":
            raise ValueError(f"Unrecognized SPECTER2 checkpoint for site staging: {checksum}")
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        save_file(weights.get("state_dict", weights), str(staged / "model.safetensors"))


def check(root: Path) -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    catalog = root / "corpora"
    commands = root / "commands"
    commands.mkdir()
    scratch = root / "scratch"
    scratch.mkdir()
    cache = root / "site-models"
    stage_site_cache(cache)
    captured = root / "batch.sh"
    conf = root / "site.toml"
    conf.write_text(
        "\n".join(
            [
                'executor = "slurm"',
                'partition = "test"',
                "gpus_per_node = 1",
                f'hf_cache = "{cache}"',
                f'local_ssd = "{scratch}"',
                *(
                    f'{key} = "{root / key}"'
                    for key in ("container_image", "cdi_spec_dir", "cuda_lib_a", "cuda_lib_b")
                ),
            ]
        ),
        encoding="utf-8",
    )
    programs = {
        "sbatch": 'case " $* " in *" --hold "*) ;; *) exit 13 ;; esac\ncat > "$CAPTURE"\necho 231',
        "scontrol": 'test "$1 $2" = "release 231" || exit 13\ncat "$CHATTY_CORPORA_DIR/weather/sources/slurm-index.json" > "$RELEASE"',
        "squeue": 'echo "231|PENDING"',
        "sacct": 'echo "231|COMPLETED"',
    }
    for name, body in programs.items():
        path = commands / name
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(0o700)
    ch_run = commands / "ch-run"
    ch_run.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "env = dict(os.environ)\n"
        "for arg in sys.argv[1:sys.argv.index('--')]:\n"
        "    if arg.startswith('--set-env='):\n"
        "        key, value = arg[10:].split('=', 1)\n"
        "        if key not in ('PATH', 'HOME', 'TMPDIR', 'CHATTY_INDEX_SCRATCH'): env[key] = value\n"
        "env['HF_HUB_OFFLINE'] = '1'\n"
        "args = sys.argv[sys.argv.index('--')+1:]\n"
        f"os.execve({str(scripts / 'chatty')!r}, args, env)\n",
        encoding="utf-8",
    )
    ch_run.chmod(0o700)
    env = {
        **os.environ,
        "CHATTY_CORPORA_DIR": str(catalog),
        "CHATTY_HPC_CONFIG": str(conf),
        "XDG_STATE_HOME": str(root / "state"),
        "PATH": str(commands) + os.pathsep + os.environ["PATH"],
        "CAPTURE": str(captured),
        "RELEASE": str(root / "released.json"),
    }
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TEXT_FETCH_OFFLINE"):
        env.pop(key, None)

    def run(*args: str, code: int = 0) -> dict[str, Any]:
        proc = subprocess.run(
            [scripts / "chatty", *args, "--json"], env=env, capture_output=True, text=True
        )
        assert proc.returncode == code, (proc.stdout, proc.stderr)
        data: dict[str, Any] = json.loads(
            proc.stdout if code == 0 else proc.stderr.splitlines()[-1]
        )
        return data

    workspace = Path(run("corpus", "create", "weather")["path"])
    request = Request("", ("PMC101",), ("europepmc",), (), 1, 1)
    paper = {"id": "PMC101", "source": "europepmc", "pmcid": "PMC101"}
    area = workspace / "sources"
    for sub in ("valid", "plans", "receipts"):
        (area / sub).mkdir()
    filename = hashlib.sha256(b"europepmc:PMC101").hexdigest() + ".xml"
    (area / "valid" / filename).write_text(
        '<article><front><article-meta><article-id pub-id-type="pmcid">PMC101</article-id><title-group><article-title>Gauge calibration</article-title></title-group></article-meta></front><body><sec><title>Procedure</title><p>Level the gauge before each measurement.</p></sec></body></article>'
    )
    (area / "receipts" / "one.json").write_text(json.dumps({"paper": paper, "filename": filename}))
    (area / "plans" / f"{request.fingerprint}.json").write_text(
        json.dumps(
            {
                "request": asdict(request),
                "selected": 1,
                "complete": False,
                "run_id": "one",
                "matched_by_source": {"europepmc": 1},
                "from_expansion": 0,
                "papers": [paper],
                "edges": [],
            }
        )
    )
    argv = ("corpus", "add", "weather", "--seed", "PMC101", "--max-papers", "1")
    preview = run(*argv, "--dry-run")
    assert preview["index_plan"]["resources"]["nodes"] == 1 and not captured.exists()
    submitted = run(*argv, "--yes")
    assert submitted["index_job"]["job_id"] == "231" and submitted["papers"] == 0
    assert json.loads((root / "released.json").read_bytes())["released"] is False
    assert run(*argv, "--yes")["index_job"]["job_id"] == "231"
    assert (
        run("corpus", "delete", "weather", "--yes", code=5)["error"]["code"] == "index_in_progress"
    )
    subprocess.run(["bash", str(captured)], env=env, check=True)
    assert not list(scratch.iterdir())
    assert run("job", "status", "231")["state"] == "PENDING"
    status = run("corpus", "status", "weather")
    assert status["modes"]["exact"]["state"] == "ready", status
    assert run("retrieve", "gauge", "--mode", "exact", "--corpus", "weather")["results"]
    assert json.loads((workspace / "job_status.json").read_bytes())["state"] == "complete"


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
