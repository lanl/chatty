"""Prepare the synthetic corpus or grade a census JSONL ledger against the original reports."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

INPUTS = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))


def prepare(workspace: Path, files: Path) -> None:
    files.mkdir(exist_ok=True, parents=True)
    (files / "terms.txt").write_text("\n".join(INPUTS["terms"]), encoding="utf-8")
    (files / "schema.json").write_text(json.dumps(INPUTS["schema"]), encoding="utf-8")
    (files / "known.txt").write_text("\n".join(k[3] for k in INPUTS["key"]), encoding="utf-8")
    (files / "question.txt").write_text(INPUTS["question"], encoding="utf-8")
    (workspace / "sqlite").mkdir(exist_ok=True, parents=True)
    with sqlite3.connect(workspace / "sqlite/litkit.sqlite3") as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, source_path TEXT, title TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
            CREATE INDEX chunk_location ON chunks(paper_id, ord);
        """)
        for pid, (paper, chunks) in enumerate(INPUTS["papers"].items(), 1):
            db.execute("INSERT INTO papers VALUES(?,?,?)", (pid, paper, paper))
            db.executemany(
                "INSERT INTO chunks(paper_id, ord, text) VALUES(?,?,?)",
                ((pid, o, t) for o, t in enumerate(chunks)),
            )


def grade(path: Path) -> dict[str, int | float | None]:
    key = {tuple(k) for k in INPUTS["key"]}
    expected = {}
    for item in key:
        paper, ordinal, instrument, value, unit = item
        source = INPUTS["papers"][paper][ordinal]
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]
        handle = f"evidence:v1:file:{paper}#chunk:{ordinal}~{digest}"
        expected[handle, instrument, value, unit] = (item, source)
    correct = set()
    proposed = wrong = accepted = wrong_accepted = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "fields" not in row:
            continue
        proposed += 1
        fields = row["fields"]
        match = expected.get(
            (
                row["evidence_handle"],
                fields.get("instrument"),
                fields.get("value"),
                fields.get("unit"),
            )
        )
        valid = bool(
            match
            and row["quote"]
            and row["quote"] in match[1]
            and all(fields[k] in row["quote"] for k in INPUTS["schema"])
        )
        wrong += int(not valid)
        if row["status"] == "accepted":
            accepted += 1
            if valid and match is not None:
                correct.add(match[0])
            else:
                wrong_accepted += 1
    return {
        "known_instances": len(key),
        "recovered_instances": len(correct),
        "recall": len(correct) / len(key),
        "cited_rows_proposed": proposed,
        "wrong_citations_proposed": wrong,
        "wrong_citation_rate_proposed": wrong / proposed if proposed else None,
        "cited_rows_accepted": accepted,
        "wrong_citations_accepted": wrong_accepted,
        "wrong_citation_rate_accepted": wrong_accepted / accepted if accepted else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("workspace", type=Path)
    setup.add_argument("files", type=Path)
    commands.add_parser("grade").add_argument("ledger", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workspace, args.files)
    else:
        print(json.dumps(grade(args.ledger), indent=2))
