"""Replay a metadata search, partial download and retry against the installed suite."""

import json
import os
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qs, urlparse

from typer.testing import CliRunner

from chatty.cli import app
from chatty.rag.background import read_job


def wait_for_vectors(workspace: Path, stage: str, *, timeout: float = 240) -> None:
    deadline = time.monotonic() + timeout
    while True:
        job = read_job(workspace)
        if job.get("state") == "interrupted":
            # The terminal write could have landed between reading the old
            # record and observing the supervisor exit.
            job = read_job(workspace)
        state = job.get("state")
        if state == "complete":
            return
        if state in ("failed", "interrupted") or time.monotonic() >= deadline:
            if state not in ("importing", "building", "failed", "interrupted"):
                state = "unknown"
            progress = " ".join(
                f"{key}={job[key]}"
                for key in ("exact_ready", "papers", "chunks", "done", "total")
                if isinstance(job.get(key), int)
            )
            reason = "stopped" if state in ("failed", "interrupted") else "timed out"
            raise AssertionError(f"{stage} vector build {reason} (state={state} {progress})")
        time.sleep(0.2)


def check(root: Path) -> None:
    from text_fetch.europepmc import EuropePMCClient

    cli = CliRunner()
    papers = {"PMC101": "Rain gauge calibration", "PMC102": "Precipitation records"}
    calls: Counter[str] = Counter()
    body = "Level the gauge base before the first reading and inspect the funnel for debris. " * 12

    class Catalog(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            calls[url.path] += 1
            if url.path == "/search":
                query = parse_qs(url.query)["query"][0]
                ids = [i for i in papers if i in query] or list(papers)
                if 'DOI:"10.123/gauge"' in query or "EXT_ID:303" in query:
                    ids = ["PMC103"]
                if 'DOI:"10.123/ambiguous"' in query:
                    ids = ["PMC104", "PMC105"]
                payload: Any = {
                    "hitCount": len(ids),
                    "resultList": {
                        "result": [
                            {
                                "id": i,
                                "source": "PMC",
                                "pmcid": i,
                                "title": papers.get(i, "Reference"),
                                "doi": {
                                    "PMC103": "10.123/gauge",
                                    "PMC104": "10.123/ambiguous",
                                    "PMC105": "10.123/ambiguous",
                                }.get(i),
                                "pmid": "303" if i == "PMC103" else None,
                                "isOpenAccess": "Y",
                            }
                            for i in ids
                        ]
                    },
                }
            elif url.path.endswith("/references"):
                payload = {
                    "hitCount": 1,
                    "referenceList": {
                        "reference": [{"id": "PMC102", "source": "PMC", "title": papers["PMC102"]}]
                    },
                }
            else:
                identifier = url.path.split("/")[1]
                if identifier not in papers or (identifier == "PMC102" and calls[url.path] == 1):
                    self.send_error(404)
                    return
                payload = f'<article><front><article-meta><article-id pub-id-type="pmcid">{identifier}</article-id><title-group><article-title>{papers[identifier]}</article-title></title-group><abstract><p>{body}</p></abstract></article-meta></front><body><sec><title>Procedure</title><p>{body}</p></sec></body></article>'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                (payload if isinstance(payload, str) else json.dumps(payload)).encode()
            )

    def run(*args: str, code: int = 0) -> dict[str, Any]:
        result = cli.invoke(app, [*args, "--json"])
        assert result.exit_code == code, (result.stdout, result.stderr, result.exception)
        data = (
            json.loads(result.stdout)
            if not code
            else json.loads(result.stderr.strip().splitlines()[-1])
        )
        assert isinstance(data, dict)
        return data

    with ThreadingHTTPServer(("127.0.0.1", 0), Catalog) as server:
        EuropePMCClient.BASE_URL = f"http://127.0.0.1:{server.server_port}"
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        os.environ["CHATTY_CORPORA_DIR"] = str(root / "corpora")
        args = [
            "corpus",
            "create",
            "weather",
            "--seed",
            "PMC101",
            "--expand",
            "references",
            "--max-papers",
            "2",
        ]
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            assert run(*args, "--dry-run", code=6)["error"]["code"] == "offline_mode"
            del os.environ["HF_HUB_OFFLINE"]
            assert run(*args, code=8)["error"]["code"] == "confirmation_required"
            assert not calls
            preview = run(*args, "--dry-run")
            assert preview["would_download"] == 2 and preview["from_expansion"] == 1
            assert not (root / "corpora").exists() and not any(p.endswith("XML") for p in calls)
            assert run(*args, "--yes", code=1)["error"]["code"] == "collection_failed"
            resumed_preview = run(*args, "--dry-run")
            assert (
                resumed_preview["would_download"] == 1
                and resumed_preview["samples"][0]["id"] == "PMC102"
            )
            result = run(*args, "--yes")
            assert (
                result["papers"] == 2
                and result["downloaded"] == 1
                and result["modes"]["exact"]["state"] == "ready"
            )
            assert calls["/PMC101/fullTextXML"] == 1 and calls["/PMC102/fullTextXML"] == 2
            workspace = Path(result["workspace"])
            history = next((workspace / "sources/history").glob("*.json"))
            assert json.loads(history.read_bytes())["edges"] == [
                {"citing": "PMC101", "cited": "PMC102"}
            ]
            assert run("retrieve", "gauge", "--mode", "exact", "--corpus", "weather")["results"]
            previous = calls.copy()
            assert run(*args, "--yes")["downloaded"] == 0 and calls == previous
            wait_for_vectors(workspace, "Collection")
            added = run(
                "corpus", "add", "weather", "--topic", "gauge", "--max-papers", "2", "--yes"
            )
            assert added["downloaded"] == 0 and added["papers"] == 2
            # Emulate the bibliography columns from the companion LitKit revision.
            # This installed quickstart also runs against older suite engines.
            with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
                if "references_json" not in {r[1] for r in db.execute("PRAGMA table_info(papers)")}:
                    db.execute("ALTER TABLE papers ADD COLUMN references_json TEXT")
                references = [
                    {"id": "one", "doi": "10.123/ambiguous"},
                    {"id": "two", "citation": "Unreadable reference"},
                    {"id": "three", "doi": "10.123/gauge", "pmid": "303"},
                    {"id": "four", "pmcid": "PMC999"},
                ]
                db.execute(
                    "UPDATE papers SET references_json=? WHERE pmcid='PMC101'",
                    (json.dumps(references),),
                )
                db.commit()
            fetch_args = [
                "refs",
                "pmcid:PMC101",
                "--corpus",
                "weather",
                "--missing",
                "--fetch",
                "--max-papers",
                "1",
            ]
            previous = calls.copy()
            os.environ["TEXT_FETCH_OFFLINE"] = "1"
            assert run(*fetch_args, "--dry-run", code=6)["error"]["code"] == "offline_mode"
            del os.environ["TEXT_FETCH_OFFLINE"]
            assert run(*fetch_args, code=8)["error"]["code"] == "confirmation_required"
            assert calls == previous
            preview = run(*fetch_args, "--dry-run")
            assert preview["would_download"] == 1, preview
            assert preview["samples"][0]["pmcid"] == "PMC103", preview
            assert preview["reference_summary"]["skipped"] == {
                "ambiguous": 1,
                "unresolved": 1,
                "in_corpus": 1,
                "over_budget": 1,
            }, preview
            assert calls.get("/PMC103/fullTextXML", 0) == 0
            papers["PMC103"] = "Gauge follow-up"
            collected = run(*fetch_args, "--yes")
            assert collected["papers"] == 3 and collected["downloaded"] == 1
            assert calls["/PMC103/fullTextXML"] == 1
            wait_for_vectors(workspace, "Missing-reference")
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory).resolve())
