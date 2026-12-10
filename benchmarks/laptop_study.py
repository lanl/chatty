"""Shared registration, local accounting and immutable job receipts for the laptop studies."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import httpx
from lab import tree_digest

Record = dict[str, Any]
BENCH = Path(__file__).resolve().parent
SERIES = BENCH / "series/2026-12-08-laptop-followups"
PREVIOUS = BENCH / "series/2026-12-08-gemma-direct-search/run"
ENDPOINT = "http://127.0.0.1:1234"
SPEC = json.loads((SERIES / "spec.json").read_bytes())
QUESTIONS = json.loads((SERIES / "questions.json").read_bytes())
HANDLES = json.loads((PREVIOUS / "handles.json").read_bytes())
SOURCES = {r["id"]: r for r in json.loads((BENCH / "v1/sources.json").read_bytes())}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_private_text(path: Path, text: str) -> None:
    """Replace an output with an owner-only file without changing the process umask."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    pending = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def verify_inputs(index: Path, references: Path) -> Record:
    if digest((SERIES / "questions.json").read_bytes()) != SPEC["questions_sha256"]:
        raise ValueError("Question commitment mismatch")
    manifest = json.loads((PREVIOUS / "manifest.json").read_bytes())
    if tree_digest(index) != manifest["index_sha256"]:
        raise ValueError("Index differs from the registration")
    if digest((PREVIOUS / "handles.json").read_bytes()) != manifest["handles_sha256"]:
        raise ValueError("Passage map differs from the registration")
    if digest(references.read_bytes()) != SPEC["references_sha256"]:
        raise ValueError("Reference commitment mismatch")
    refs: Record = json.loads(references.read_bytes())
    if set(refs) != {q["id"] for q in QUESTIONS}:
        raise ValueError("References do not cover the registered questions")
    return refs


def verify_model(identity: str, weights: Path) -> Record:
    with urlopen(ENDPOINT + "/api/v1/models", timeout=10) as response:
        catalog = json.load(response)
    model = next(name for name, key in SPEC["models"].items() if key == identity)
    for row in catalog["models"]:
        if row.get("selected_variant") != SPEC["variants"][model]:
            continue
        for instance in row.get("loaded_instances", []):
            if (
                instance["id"] == identity
                and instance["config"]["context_length"] == SPEC["context"]
            ):
                with weights.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != SPEC["weights_sha256"][model]:
                    raise ValueError("GGUF weights do not match the selected model")
                receipt = {
                    "model": identity,
                    "variant": row["selected_variant"],
                    "config": instance["config"],
                    "weights_sha256": actual,
                }
                expected = SPEC.get("registered_deployments", {}).get(model)
                if expected is None:
                    return {**receipt, "provider_revision": SPEC["provider_revision"]}
                observed = {
                    "engine": instance.get("engine"),
                    "capabilities": row.get("capabilities"),
                    "config": instance["config"],
                }
                if (
                    row["key"] != identity
                    or observed["config"].get("parallel") != expected["parallel"]
                    or any(observed[key] != expected[key] for key in observed if key in expected)
                ):
                    raise ValueError("Loaded deployment differs from the registered configuration")
                # The model catalog reports the engine family and configuration.
                # Binary versions come from a separate control-plane measurement.
                return {
                    **receipt,
                    "registered_provider_revision": expected["registered_provider_revision"],
                    "observed_engine": observed["engine"],
                    "observed_capabilities": observed["capabilities"],
                }
    raise ValueError("Load the registered model at the registered context before sampling")


def plan(study: str, model: str) -> list[Record]:
    arms = {"fixed": ("stock", "candidate"), "choice": ("shell", "mcp")}[study]
    pairs = [(q, rep) for q in QUESTIONS for rep in range(1, SPEC["repetitions"] + 1)]
    generator = random.Random(f"{SPEC['order_seed']} {study} {model}")
    generator.shuffle(pairs)
    jobs = []
    for question, rep in pairs:
        for arm in generator.sample(arms, k=2):
            jobs.append(
                {
                    "id": f"{study}-{model}-{question['id']}-{rep}-{arm}",
                    "study": study,
                    "model": model,
                    "task": question["id"],
                    "question": question["question"],
                    "rep": rep,
                    "arm": arm,
                }
            )
    return jobs


@contextmanager
def new_job(out: Path, job: Record) -> Iterator[Record | None]:
    """A started job is never resampled, including after a controller interruption."""
    folder = out / job["id"]
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError:
        if not (folder / "result.json").exists():
            previous = dict(job, status="interrupted", elapsed=None)
            if (folder / "provider.jsonl").exists():
                previous.update(usage_from_log(folder / "provider.jsonl"))
            pending = folder / "result.tmp"
            pending.write_text(json.dumps(previous, ensure_ascii=False))
            pending.replace(folder / "result.json")
        yield None
        return
    start = time.monotonic()
    record = dict(job, status="started", elapsed=0.0, start_monotonic=start)
    (folder / "job.json").write_text(json.dumps(record))
    try:
        yield record
        if record["status"] == "started":
            record["status"] = "completed"
    except Exception as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
    except BaseException:
        record["status"] = "interrupted"
        raise
    finally:
        record["elapsed"] = time.monotonic() - start
        if (folder / "provider.jsonl").exists():
            record.update(usage_from_log(folder / "provider.jsonl"))
        pending = folder / "result.tmp"
        pending.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
        pending.replace(folder / "result.json")
        print(job["id"], record["status"], round(record["elapsed"], 1), flush=True)


def usage_from_log(path: Path) -> Record:
    calls = inputs = outputs = reported = failures = 0
    lines = path.read_bytes().splitlines(keepends=True)
    for n, line in enumerate(lines):
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if n == len(lines) - 1 and not line.endswith(b"\n"):
                break
            raise
        calls += int("request" in event)
        failures += int("transport_error" in event or event.get("http", 200) >= 400)
        response = event.get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
        if (
            isinstance(usage, dict)
            and isinstance(usage.get("prompt_tokens"), int)
            and isinstance(usage.get("completion_tokens"), int)
        ):
            reported += 1
            inputs += usage["prompt_tokens"]
            outputs += usage["completion_tokens"]
    return {
        "provider_requests": calls,
        "requests_with_reported_usage": reported,
        "http_or_transport_errors": failures,
        "input_tokens": inputs,
        "output_tokens": outputs,
    }


def prepare(
    parser: argparse.ArgumentParser, *, model: bool = True
) -> tuple[argparse.Namespace, Record]:
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    if model:
        parser.add_argument("--model", choices=SPEC["models"], required=True)
        parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if model:
        checked = verify_model(SPEC["models"][args.model], args.weights)
        receipt = args.out / f"model-{args.model}.json"
        if receipt.exists():
            if json.loads(receipt.read_text()) != checked:
                raise ValueError("Model deployment changed within the run")
        else:
            with receipt.open("x") as stream:
                json.dump(checked, stream, indent=2)
    return args, verify_inputs(args.index, args.references)


def verify_revision(module_path: str, revision: str) -> None:
    path = Path(module_path).resolve()
    root = Path(
        subprocess.check_output(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    unchanged = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", revision, "--", "src/chatty"]
    )
    if unchanged.returncode:
        raise ValueError("Production source differs from the expected revision")


def request_input_bound(body: Record) -> int:
    parts = [body["messages"], body.get("tools", [])]
    if "response_format" in body:
        parts.append(body["response_format"])
    return len(json.dumps(parts, ensure_ascii=True).encode()) + 512


class ProviderTokenLimit(TimeoutError):
    """A request would exceed the job or model token limit."""


class Provider:
    """Time, input and generated tokens are capped across all requests in a single job."""

    def __init__(self, study: str, model: str, log_path: Path):
        self.budget = SPEC[study]
        self.model = SPEC["models"][model]
        self.deadline = time.monotonic() + self.budget["seconds"]
        self.inputs = self.outputs = self.calls = 0
        self.unreported_inputs = self.unreported_outputs = 0
        self.log_path = log_path

    def log(self, event: Record) -> None:
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(dict(event, monotonic=time.monotonic()), ensure_ascii=False) + "\n"
            )

    async def post(
        self, body: Record, *, reserve_seconds: int = 0, reserve_output: int = 0
    ) -> httpx.Response:
        remaining = self.deadline - time.monotonic() - reserve_seconds
        output_name = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
        output = min(
            body.get(output_name, self.budget["per_call_output"]),
            self.budget["per_call_output"],
            self.budget["output_tokens"] - self.outputs - self.unreported_outputs - reserve_output,
        )
        input_bound = request_input_bound(body)
        if remaining <= 0:
            raise TimeoutError("Insufficient time for a provider request")
        if (
            output < 1
            or input_bound > self.budget["input_tokens"] - self.inputs - self.unreported_inputs
            or input_bound + output > SPEC["context"]
        ):
            raise ProviderTokenLimit("Insufficient input, output or context token budget")
        body = dict(body, model=self.model, temperature=SPEC["temperature"], stream=False)
        body[output_name] = output
        self.log({"request": body, "input_bound": input_bound})
        self.calls += 1
        try:
            async with asyncio.timeout(remaining), httpx.AsyncClient(trust_env=False) as client:
                response = await client.post(
                    ENDPOINT + "/v1/chat/completions", json=body, timeout=remaining
                )
        except (TimeoutError, httpx.HTTPError, asyncio.CancelledError) as exc:
            self.unreported_inputs += input_bound
            self.unreported_outputs += output
            self.log(
                {
                    "transport_error": type(exc).__name__,
                    "reserved_unreported_input": input_bound,
                    "reserved_unreported_output": output,
                }
            )
            raise
        try:
            raw = response.json()
        except ValueError:
            raw = response.text
        self.log({"http": response.status_code, "response": raw})
        if response.is_success:
            usage = raw["usage"]
            if raw["model"] != self.model or not (
                0 <= usage["prompt_tokens"] <= input_bound
                and 0 <= usage["completion_tokens"] <= output
            ):
                raise ValueError("Provider returned unexpected model or token accounting")
            self.inputs += usage["prompt_tokens"]
            self.outputs += usage["completion_tokens"]
        if time.monotonic() > self.deadline - reserve_seconds:
            raise TimeoutError("Provider reply arrived after the allowed deadline")
        return response
