"""Check a local index build starting at the PDF-to-JATS handoff, with cached models."""

import io
import json
import os
import sqlite3
import subprocess
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def check(workspace: Path) -> None:
    # Resume a converted batch so this checks the actual LitKit writer without
    # depending on how a particular PDF model recognizes the table.
    batch = workspace / "tars/chatty/batch-00000000"
    batch.mkdir(parents=True)
    article = b"""<article><front><article-meta>
      <article-id pub-id-type="publisher-id" specific-use="corpus-source">gauge.pdf</article-id>
      <title-group><article-title>Gauge calibration</article-title></title-group>
      <abstract><p>Measurements from the gauge calibration.</p></abstract>
      </article-meta></front><body><sec sec-type="page"><label>2</label>
      <table-wrap><label>Table 1</label><table><thead><tr><th>Volume</th></tr></thead>
      <tbody><tr><td>17 mL</td></tr></tbody></table></table-wrap></sec></body></article>"""
    with tarfile.open(batch / "documents.tar", "w") as archive:
        member = tarfile.TarInfo("gauge.pdf.xml")
        member.size = len(article)
        archive.addfile(member, io.BytesIO(article))
    (batch / "sources.json").write_text("{}", encoding="utf-8")
    note = workspace.parent / "field-notes.txt"
    note.write_text("The gauge was calibrated indoors.", encoding="utf-8")
    env = {**os.environ, "CHATTY_RAG_WORKSPACE": str(workspace), "HF_HUB_OFFLINE": "1"}
    env.pop("LITKIT_INCLUDE_TABLES", None)
    subprocess.run(["chatty", "index", str(note), "--update"], env=env, check=True, timeout=300)

    for args, key in [
        (["paper", "file:gauge.pdf", "--tables"], "tables"),
        (["retrieve", '"17 mL"', "--mode", "exact"], "results"),
    ]:
        output = subprocess.check_output(["chatty", *args, "--json"], env=env, timeout=60)
        rows = json.loads(output)[key]
        assert any(
            row["handle"] == "file:gauge.pdf#p:2"
            and "Volume" in row["text"]
            and "17 mL" in row["text"]
            for row in rows
        ), (args, rows)

    def read(*args: str) -> dict[str, Any]:
        output = subprocess.check_output([*args, "--json"], env=env, timeout=60)
        payload = json.loads(output)
        assert isinstance(payload, dict), (args, payload)
        return payload

    # Both installed commands must return evidence that the other can reopen.
    suite = read("chatty", "retrieve", '"17 mL"', "--mode", "exact")["results"]
    engine = read(
        "litkit", "search-passages", '"17 mL"', "--mode", "exact", "--workspace", str(workspace)
    )["results"]
    for hits, handle_key, other in (
        (suite, "handle", "litkit"),
        (engine, "citation_handle", "chatty"),
    ):
        hit = next(
            row
            for row in hits
            if row[handle_key] == "file:gauge.pdf#p:2" and "17 mL" in row["text"]
        )
        handle = hit[handle_key]
        ordinal = str(hit["chunk_ord"] if other == "litkit" else hit["ord"])
        if other == "litkit":
            context = read(
                "litkit",
                "chunk-context",
                handle,
                ordinal,
                "--window",
                "0",
                "--workspace",
                str(workspace),
            )
            paper_id = context["paper_id"]
        else:
            context = read("chatty", "context", handle, ordinal, "--window", "0")
            paper_id = context["paper"]["paper_id"]
        assert paper_id == hit["paper_id"], (hit, context)
        [chunk] = context["chunks"]
        assert (chunk["text"], chunk["page"]) == (hit["text"], 2), (hit, context)

    # The second paper is outside this query's hits but now owns the same path.
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE papers SET source_path='gauge.pdf', doi='10.1234/shared'")
        db.commit()
    hits = read("chatty", "retrieve", '"17 mL"', "--mode", "exact")["results"]
    hit = next(row for row in hits if "17 mL" in row["text"])
    assert hit["handle"] == f"paper:{hit['paper_id']}#chunk:{hit['chunk_ord']}"
    reopened = read(
        "litkit",
        "chunk-context",
        hit["handle"],
        str(hit["chunk_ord"]),
        "--window",
        "0",
        "--workspace",
        str(workspace),
    )
    assert reopened["paper_id"] == hit["paper_id"] and reopened["chunks"][0]["text"] == hit["text"]

    saved = hit["evidence_handle"]
    actual = read("chatty", "context", saved, str(hit["chunk_ord"]), "--window", "0")
    assert actual["chunks"][0]["text"] == hit["text"]
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute(
            "UPDATE chunks SET text='Changed after the citation was saved.' WHERE id=?",
            (hit["chunk_id"],),
        )
        db.commit()
    for args in (
        ["chatty", "paper", saved],
        ["litkit", "get-paper", saved, "--workspace", str(workspace)],
    ):
        checked = subprocess.run([*args, "--json"], env=env, capture_output=True, timeout=60)
        assert checked.returncode != 0 and not checked.stdout, (args, checked)
        error = json.loads(checked.stderr)["error"]["code"]
        assert error in (
            {"stale_handle"} if args[0] == "chatty" else {"stale_handle", "not_found"}
        ), error


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        check(Path(temp).resolve() / "workspace")
