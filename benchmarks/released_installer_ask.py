"""Run the published chatty ask binary and retain the evidence it actually sends to the model."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
from lab import MODEL_DIRS, mount, tree_digest
from laptop_coverage import verify_embeddings
from laptop_study import ENDPOINT, SPEC, Record, new_job, plan, verify_model
from pilot import active_run
from released_installer_choice import REGISTRATION


def ask_plan(model: str) -> Iterator[Record]:
    for pair in plan("choice", model):
        if pair["arm"] == "shell":
            yield {
                **pair,
                "study": "ask",
                "arm": "installed",
                "id": f"ask-{model}-{pair['task']}-{pair['rep']}",
            }


@contextmanager
def observe(model: str, log: Path, deadline: float) -> Iterator[tuple[int, str]]:
    token = secrets.token_urlsafe()

    def record(event: Record) -> None:
        with log.open("a", encoding="utf-8") as out:
            print(json.dumps(event, ensure_ascii=False), file=out)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != (
                "Bearer " + token
            ):
                self.send_error(403)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("model") != model or body.get("stream"):
                self.send_error(400)
                return
            record({"request": body})
            try:
                with httpx.Client(trust_env=False) as client:
                    reply = client.post(
                        ENDPOINT + self.path,
                        json=body,
                        timeout=max(0.1, deadline - time.monotonic()),
                    )
                record({"http": reply.status_code, "response": reply.json()})
                self.send_response(reply.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply.content)))
                self.end_headers()
                self.wfile.write(reply.content)
            except (httpx.HTTPError, ValueError, OSError) as error:
                record({"transport_error": type(error).__name__})
                self.send_error(502)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, token
        finally:
            server.shutdown()
            thread.join()


def run_ask(
    job: Record,
    folder: Path,
    index: Path,
    models: Path,
    image: str,
    seconds: int,
    *,
    extractive: bool = False,
) -> None:
    name = "chatty-ask-" + uuid.uuid4().hex
    deadline = job["start_monotonic"] + seconds
    model = SPEC["models"][job["model"]]
    options = [
        "--rm",
        "--name",
        name,
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        "--cpus",
        "2",
        "--memory",
        "4g",
        "--tmpfs",
        "/work:rw,nosuid,size=128m,mode=1777",
        "--tmpfs",
        "/tmp:rw,nosuid,size=128m,mode=1777",
        "-w",
        "/work",
        *mount(index, "/index"),
    ]
    for directory in MODEL_DIRS:
        options.extend(mount(models / "hub" / directory, "/models/hub/" + directory))
    with observe(model, folder / "provider.jsonl", deadline) as (port, token):
        env = {
            "HOME": "/work",
            "HF_HOME": "/models",
            "HF_HUB_OFFLINE": "1",
            "LITKIT_FORCE_DEVICE": "cpu",
            "OMP_NUM_THREADS": "1",
            "CHATTY_RAG_WORKSPACE": "/index",
            "CHATTY_MODEL": model,
            "CHATTY_CONTEXT_WINDOW": str(SPEC["context"]),
            "CHATTY_TEMPERATURE": str(SPEC["temperature"]),
            "CHATTY_TIMEOUT_S": str(seconds),
            "OPENAI_API_KEY": token,
            "OPENAI_BASE_URL": f"http://host.docker.internal:{port}/v1",
        }
        for key in env:
            options.extend(["-e", key])
        try:
            command = ["chatty", "ask", job["question"], "--json"]
            if extractive:
                command.append("--extractive")
            proc = subprocess.run(
                ["docker", "run", *options, image, *command],
                env={**os.environ, **env},
                capture_output=True,
                timeout=max(0.1, deadline - time.monotonic()),
            )
            job["receipt_seconds"] = time.monotonic() - job["start_monotonic"]
            (folder / "stdout").write_bytes(proc.stdout)
            (folder / "stderr").write_bytes(proc.stderr)
            job["exit"] = proc.returncode
            # A reported abstention or unsupported claim has a nonzero exit.
            # Grade every answer the CLI actually presented to the caller.
            answer = json.loads(proc.stdout) if proc.stdout.strip() else None
            if (
                isinstance(answer, dict)
                and {"answer", "citations", "verification"} <= answer.keys()
            ):
                job["answer"] = answer
            else:
                job["status"] = "cli_error"
        except subprocess.TimeoutExpired:
            job["status"] = "timeout"
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--model", choices=SPEC["models"], required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(REGISTRATION.read_bytes())
    if tree_digest(args.index) != reg["index_sha256"]:
        raise ValueError("Release-built index differs from registration")
    with active_run(args.out):
        verify_embeddings(args.models, args.out)
        model = verify_model(SPEC["models"][args.model], args.weights)
        receipt = args.out / f"model-{args.model}.json"
        if receipt.exists() and json.loads(receipt.read_bytes()) != model:
            raise ValueError("Loaded model changed within the run")
        receipt.write_text(json.dumps(model, indent=2))
        for job in ask_plan(args.model):
            with new_job(args.out, job) as result:
                if result is not None:
                    run_ask(
                        result,
                        args.out / job["id"],
                        args.index,
                        args.models,
                        reg["installed_image"],
                        150,
                    )


if __name__ == "__main__":
    main()
