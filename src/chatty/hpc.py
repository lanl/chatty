"""Read site settings, submit a document build, and report SLURM job progress."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chatty.cli_json import EXIT_NOT_FOUND, StructuredCLIError
from chatty.corpora.registry import _mkdir_private, _write_json_atomic

_JOB_ID = re.compile(r"[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?")


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    executor: Literal["local", "slurm"] = "local"
    offline: bool = False
    container_image: str = ""
    ch_run: str = "ch-run"
    cdi_spec_dir: str = ""
    cuda_lib_a: str = ""
    cuda_lib_b: str = ""
    hf_cache: str = ""
    local_ssd: str = ""
    partition: str = ""
    account: str = ""
    gpus_per_node: int = Field(default=1, ge=1)

    @field_validator("partition", "account")
    @classmethod
    def scheduler_name(cls, value: str) -> str:
        if value and not re.fullmatch(r"[0-9A-Za-z_][0-9A-Za-z_.-]*", value):
            raise ValueError("Expected a SLURM identifier.")
        return value

    @model_validator(mode="after")
    def check_slurm_paths(self) -> Profile:
        if self.executor == "slurm":
            if self.ch_run != "ch-run" and not Path(self.ch_run).is_absolute():
                raise ValueError(
                    "ch_run must name an absolute path to the compute node executable."
                )
            for key in (
                "container_image",
                "cdi_spec_dir",
                "cuda_lib_a",
                "cuda_lib_b",
                "hf_cache",
                "local_ssd",
            ):
                path = Path(getattr(self, key))
                if (
                    not path.is_absolute()
                    or path == Path("/")
                    or any(c in str(path) for c in ":\r\n\0")
                ):
                    raise ValueError(
                        f"{key} requires an absolute cluster path without colon or newline."
                    )
            if not self.partition:
                raise ValueError("A SLURM partition is required.")
        return self


def profile() -> Profile:
    explicit = os.environ.get("CHATTY_HPC_CONFIG")
    if explicit:
        paths = [Path(explicit).expanduser()]
    else:
        paths = [Path.home() / ".config/chatty/hpc.toml", Path("/etc/chatty/hpc.toml")]
    for path in paths:
        if explicit or path.is_file():
            try:
                with path.open("rb") as stream:
                    return Profile.model_validate(tomllib.load(stream))
            except (ValueError, OSError) as exc:
                raise StructuredCLIError("invalid_config", f"Could not read {path}: {exc}") from exc
    return Profile()


def _state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "chatty/jobs"


def script_and_args(
    site: Profile,
    workspace: Path,
    source: Path | None,
    options: list[str],
    *,
    planned_input: bool = False,
) -> tuple[str, list[str]]:
    for path in (workspace, source):
        if path == Path("/"):
            raise ValueError("Choose a corpus workspace and input below the filesystem root.")
        if path and any(c in str(path) for c in ":\r\n\0"):
            raise ValueError("Charliecloud bind paths cannot contain a colon, newline or NUL.")
    if source and not planned_input and not (source.is_dir() or source.is_file()):
        raise ValueError(f"Document source does not exist: {source}")
    if source and workspace.is_relative_to(source):
        raise ValueError("Choose a source outside the workspace.")
    # Keep persistent paths identical inside and outside the container. LitKit
    # checkpoints and Chatty's update inventory include canonical filesystem paths.
    binds = [workspace, Path(site.hf_cache), Path(site.cuda_lib_a), Path(site.cuda_lib_b)]
    if source and not source.is_relative_to(workspace):
        binds.append(source)
    # A bind hides the tree beneath it. Pick a private mountpoint that cannot
    # shadow a source, workspace, cache, or site library (including under /tmp).
    scratch_mount = Path("/tmp")
    while any(
        path.is_relative_to(scratch_mount) or scratch_mount.is_relative_to(path) for path in binds
    ):
        scratch_mount = (
            Path("/chatty-scratch")
            if scratch_mount == Path("/tmp")
            else Path(str(scratch_mount) + "-tmp")
        )
    flags = [
        f"--cd={scratch_mount}",
        "--unset-env=*",
        f"--set-env=HOME={scratch_mount}",
        f"--set-env=TMPDIR={scratch_mount}",
        f"--set-env=CHATTY_INDEX_SCRATCH={scratch_mount}",
        f"--set-env=CHATTY_SLURM_GPUS={site.gpus_per_node}",
        "--set-env=CHATTY_HPC_CONFIG=/dev/null",
        "--set-env=CHATTY_CONFIG=/dev/null",
        f"--set-env=CHATTY_RAG_WORKSPACE={workspace}",
        f"--set-env=HF_HOME={site.hf_cache}",
        "--set-env=TRANSFORMERS_USE_SAFE_TENSORS=1",
        "--set-env=TOKENIZERS_PARALLELISM=false",
        "--set-env=PATH=/root/.local/bin:/usr/local/bin:/usr/bin:/bin",
        f"--set-env=LD_LIBRARY_PATH={site.cuda_lib_a}:{site.cuda_lib_b}",
        f"--cdi-dirs={site.cdi_spec_dir}",
        "--cdi=nvidia.com/gpu=all",
    ]
    from chatty.rag.models import is_offline_mode

    if site.offline or is_offline_mode():
        flags += ["--set-env=HF_HUB_OFFLINE=1", "--set-env=TRANSFORMERS_OFFLINE=1"]
    # Break depth ties consistently across separate preview and submission processes.
    for path in sorted(set(binds), key=lambda entry: (len(entry.parts), entry)):
        if not any(parent in binds for parent in path.parents):
            flags.extend(["--bind", f"{path}:{path}"])
    invocation = [
        site.container_image,
        "--",
        "chatty",
        "index",
        *([str(source)] if source else ["--example"]),
        *options,
        "--json",
    ]
    script = "\n".join(
        [
            "#!/bin/bash",
            "set -euo pipefail",
            "umask 077",
            f"scratch=$(mktemp -d -- {shlex.quote(site.local_ssd.rstrip('/') + '/chatty.XXXXXXXX')})",
            """trap 'rm -rf -- "$scratch"' EXIT""",
            "trap 'exit 129' HUP",
            "trap 'exit 130' INT",
            "trap 'exit 143' TERM",
            'cd -- "$scratch"',
            "set --",
            'if [ "${CUDA_VISIBLE_DEVICES+x}" = x ]; then set -- "--set-env=CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; fi',
            shlex.quote(site.ch_run)
            + " "
            + shlex.join(flags)
            + f' --bind "$scratch:{scratch_mount}" "$@" '
            + shlex.join(invocation),
            "",
        ]
    )
    args = [
        "sbatch",
        "--parsable",
        "--export=NIL",
        "--nodes=1",
        "--ntasks=1",
        f"--partition={site.partition}",
        f"--gpus-per-node={site.gpus_per_node}",
        "--output=" + str(workspace).replace("%", "%%") + "/slurm-%j.log",
    ]
    if site.account:
        args.append(f"--account={site.account}")
    return script, args


def _command(args: list[str], script: str | None = None) -> str:
    try:
        result = subprocess.run(
            args,
            input=script,
            capture_output=True,
            text=True,
            timeout=40,
            env={**os.environ, "SLURM_UMASK": "0077"} if script is not None else None,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StructuredCLIError(
            "scheduler_unavailable", f"Could not run {args[0]}: {exc}"
        ) from exc
    if result.returncode:
        raise StructuredCLIError(
            "scheduler_error", f"{args[0]}: {result.stderr.strip() or result.returncode}"
        )
    return result.stdout.strip()


def submit(
    site: Profile, workspace: Path, source: Path | None, options: list[str], *, dry_run: bool
) -> dict[str, Any]:
    script, args = script_and_args(site, workspace, source, options)
    data: dict[str, Any] = {
        "executor": "slurm",
        "workspace": str(workspace),
        "dry_run": dry_run,
        "command": args,
        "script": script,
        "resources": {
            "nodes": 1,
            "partition": site.partition,
            "account": site.account,
            "gpus_per_node": site.gpus_per_node,
        },
    }
    if dry_run:
        return data
    _mkdir_private(workspace)
    state_dir = _state_dir()
    _mkdir_private(state_dir)
    job = _command(args, script)
    if not _JOB_ID.fullmatch(job):
        raise StructuredCLIError("scheduler_error", f"Unexpected sbatch job identifier: {job!r}")
    data.update(job_id=job, state="submitted")
    try:
        _write_json_atomic(state_dir / f"{job}.json", {"workspace": str(workspace), "job_id": job})
    except OSError as exc:
        raise StructuredCLIError(
            "job_record_failed",
            f"Job {job} was submitted, but its local record could not be saved: {exc}",
            details={"job_id": job},
        ) from exc
    return data


def job_status(identifier: str) -> dict[str, Any]:
    if not _JOB_ID.fullmatch(identifier):
        raise ValueError("Expected a numeric SLURM job ID, optionally followed by ;cluster.")
    path = _state_dir() / f"{identifier}.json"
    try:
        record = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise StructuredCLIError(
            "not_found", f"No Chatty job record for {identifier}.", exit_code=EXIT_NOT_FOUND
        ) from exc
    except (OSError, ValueError) as exc:
        raise StructuredCLIError(
            "corrupt_job_record", f"Could not read the job record for {identifier}: {exc}"
        ) from exc
    if (
        not isinstance(record, dict)
        or record.get("job_id") != identifier
        or not isinstance(record.get("workspace"), str)
        or not Path(record["workspace"]).is_absolute()
    ):
        raise StructuredCLIError(
            "corrupt_job_record", f"Invalid local job record for {identifier}."
        )
    state = scheduler_state(identifier)
    workspace = Path(record["workspace"])
    ckpt = workspace / "sqlite/build_checkpoint.json"
    try:
        checkpoint = json.loads(ckpt.read_bytes())
    except FileNotFoundError:
        checkpoint = None
    except (ValueError, OSError) as exc:
        raise StructuredCLIError(
            "checkpoint_unreadable",
            f"Job {identifier} is {state}; could not read {ckpt}: {exc}",
            details={"state": state, "job_id": identifier},
        ) from exc
    return {
        "executor": "slurm",
        "job_id": identifier,
        "workspace": str(workspace),
        "state": state,
        "workspace_checkpoint": checkpoint,
    }


def scheduler_state(identifier: str) -> str:
    if not _JOB_ID.fullmatch(identifier):
        raise ValueError("Invalid SLURM job identifier.")
    number, _, cluster = identifier.partition(";")
    flags = ["--clusters", cluster] if cluster else []
    # Listing by user also returns an empty result on SLURM versions where
    # squeue --jobs=... fails for completed IDs.
    queued = _command(["squeue", *flags, "--me", "--noheader", "--format=%i|%T"])
    state = next(
        (
            line.split("|", 1)[1].strip()
            for line in queued.splitlines()
            if line.split("|", 1)[0].strip() == number and "|" in line
        ),
        "",
    )
    if not state:
        accounting = _command(
            [
                "sacct",
                *flags,
                "--jobs",
                number,
                "--noheader",
                "--parsable2",
                "--format=JobIDRaw,State",
            ]
        )
        state = next(
            (
                line.split("|", 1)[1].strip()
                for line in accounting.splitlines()
                if line.startswith(number + "|")
            ),
            "UNKNOWN",
        )
    return state


def collection_ticket(workspace: Path) -> dict[str, Any]:
    path = workspace / "sources/slurm-index.json"
    try:
        record = json.loads(path.read_bytes())
        if (
            not isinstance(record, dict)
            or not _JOB_ID.fullmatch(record["job_id"])
            or not all(isinstance(record.get(k), str) and record[k] for k in ("run", "operation"))
            or not isinstance(record.get("released"), bool)
        ):
            raise ValueError
        return record
    except FileNotFoundError:
        return {}
    except (KeyError, TypeError, ValueError) as exc:
        raise StructuredCLIError(
            "corrupt_job_record", f"Invalid collection job record at {path}."
        ) from exc


def collection_state(workspace: Path, progress: dict[str, Any]) -> dict[str, Any]:
    ticket = collection_ticket(workspace)
    if not ticket:
        return progress
    if progress.get("job_id") == ticket["run"] and progress.get("state") in {"complete", "failed"}:
        return {
            **progress,
            "executor": "slurm",
            "job_id": ticket["job_id"],
            "operation": ticket["operation"],
        }
    try:
        state = scheduler_state(ticket["job_id"]).split()[0].rstrip("+").upper()
    except (StructuredCLIError, ValueError, IndexError):
        state = "UNKNOWN"
    complete = state == "COMPLETED"
    failed = state in {
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "NODE_FAIL",
        "BOOT_FAIL",
        "DEADLINE",
        "REVOKED",
        "SPECIAL_EXIT",
    }
    own = progress if progress.get("job_id") == ticket["run"] else {}
    if (complete or failed) and not own and progress:
        # A terminal scheduler ticket describes the preceding generation. A later
        # local job owns its own progress, including its completion or diagnostics.
        status_file = workspace / "job_status.json"
        ticket_file = workspace / "sources/slurm-index.json"
        if (
            progress.get("state") in {"importing", "building"}
            or status_file.stat().st_mtime_ns >= ticket_file.stat().st_mtime_ns
        ):
            return progress
    return {
        **own,
        "job_id": ticket["job_id"],
        "executor": "slurm",
        "operation": ticket["operation"],
        "scheduler_state": state,
        "state": "failed"
        if failed
        else "interrupted"
        if complete
        else own.get("state", "importing"),
    }


def collection_submission(
    site: Profile, workspace: Path, operation: str, *, dry_run: bool
) -> dict[str, Any]:
    """Serialize ownership with local writers before publishing a held scheduler job."""
    if dry_run:
        return _submit_collection(site, workspace, operation, dry_run=True)
    from filelock import FileLock, Timeout

    from chatty.rag.background import read_job

    directory = workspace / "tars/chatty"
    _mkdir_private(directory)
    try:
        with FileLock(directory / ".chatty-index.lock", timeout=0):
            current = read_job(workspace)
            if current.get("state") in {"importing", "building"} and (
                current.get("executor") != "slurm" or current.get("operation") != operation
            ):
                raise StructuredCLIError(
                    "index_in_progress", "An index job already owns this workspace.", exit_code=5
                )
            return _submit_collection(site, workspace, operation, dry_run=False)
    except Timeout as exc:
        raise StructuredCLIError(
            "index_in_progress", "Another worker holds the workspace index lock.", exit_code=5
        ) from exc


def _submit_collection(
    site: Profile, workspace: Path, operation: str, *, dry_run: bool
) -> dict[str, Any]:
    """Persist the held job before release so it can only write its own corpus."""
    from uuid import uuid4

    source = workspace / "sources/valid"
    previous = collection_ticket(workspace)
    from chatty.rag.background import read_job

    state = read_job(workspace).get("state") if previous and not dry_run else None
    reuse_hold = (
        not dry_run
        and previous
        and previous.get("released") is False
        and state not in {"failed", "interrupted"}
    )
    if reuse_hold:
        if previous["operation"] != operation:
            raise StructuredCLIError(
                "index_in_progress",
                "Resume the held collection before starting another.",
                exit_code=5,
            )
        job = previous["job_id"]
        run = previous["run"]
    else:
        # A confirmed job receives its own generation. Previews show the stable
        # operation name and the argument substituted at submission.
        run = str(uuid4()) if not dry_run else "RUN_ID"
        opts = ["--collection-run", run, "--update"]
        script, args = script_and_args(site, workspace, source, opts, planned_input=dry_run)
        args.append("--hold")
        if dry_run:
            return {
                "executor": "slurm",
                "command": args,
                "script": script,
                "source": str(source),
                "run_id_placeholder": run,
                "resources": {
                    "nodes": 1,
                    "partition": site.partition,
                    "account": site.account,
                    "gpus_per_node": site.gpus_per_node,
                },
            }
        job = _command(args, script)
        if not _JOB_ID.fullmatch(job):
            raise StructuredCLIError(
                "scheduler_error", f"Unexpected sbatch job identifier: {job!r}"
            )
        previous = {"job_id": job, "run": run, "operation": operation, "released": False}
        try:
            _write_json_atomic(workspace / "sources/slurm-index.json", previous)
        except OSError as exc:
            raise StructuredCLIError(
                "job_record_failed",
                f"Job {job} is held. Check its records before releasing it.",
                details={"job_id": job},
            ) from exc
    try:
        # A prior interruption can leave just the workspace ticket. Repair the
        # submitter's job-status record before releasing a recovered hold.
        _write_json_atomic(
            _state_dir() / f"{job}.json", {"workspace": str(workspace), "job_id": job}
        )
    except OSError as exc:
        raise StructuredCLIError(
            "job_record_failed",
            f"Job {job} is held. Resume this collection to record and release it.",
            details={"job_id": job},
        ) from exc
    if not (reuse_hold and state == "complete"):
        number, _, cluster = job.partition(";")
        flags = ["--clusters", cluster] if cluster else []
        try:
            _command(["scontrol", *flags, "release", number])
        except StructuredCLIError:
            # A retry after an acknowledged release can find the job already running.
            if scheduler_state(job).split()[0] not in {"RUNNING", "COMPLETING", "COMPLETED"}:
                raise
    _write_json_atomic(workspace / "sources/slurm-index.json", {**previous, "released": True})
    return {
        "executor": "slurm",
        "state": "complete" if reuse_hold and state == "complete" else "submitted",
        "job_id": job,
        "operation": operation,
    }
