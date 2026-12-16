"""Count how often chatty verify accepts altered quotations from published papers.

Each measurement found in a paper paragraph yields a faithful claim and altered
claims that the paragraph does not support. The report counts wrong verdicts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from chatty.rag.verification import Claim, _normalize, verify_claims

MANIFEST = Path(__file__).with_name("verify-audit") / "papers.json"
FULL_TEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
UNITS = (
    "mg/kg/day|mg/kg|mg/mL|mg/L|µg/mL|μg/mL|µg/L|μg/L|ng/mL|g/L|mmol/L|µmol/L|μmol/L|"
    "nM|µM|μM|mM|pM|kDa|°C|GPa|MPa|kPa|Pa|MeV|keV|eV|nm|µm|μm|mm|cm|km|mL|µL|μL|"
    "ms|min|h|kHz|MHz|Hz|mg|µg|μg|ng|kg|g|%|mV|V|mW|W|K|s"
)
BOUNDS = "≤≥⩽⩾≦≧≲≳≪≫"
QUALIFIERS = f"<>＜＞{BOUNDS}±∓"
MENTION = re.compile(
    rf"(?:(?P<qualifier>(?:\+/-|(?<![-=])[<>＜＞]|[{BOUNDS}±∓])=?\s?)"
    rf"|(?<![\w.,/~≈∼={QUALIFIERS}–−-])(?<![\d~≈∼={QUALIFIERS}×–−-] ))"
    r"(?P<number>[−-]?\d+(?:\.\d+)?)(?![\d,]|\s?[×x]\s?10)"
    rf"(?P<unit>\s?(?:{UNITS})(?:[/·][A-Za-zµμ°]+|[⁻−][¹²³1-3])?)"
    r"(?![\w/·*^⁻−–-]|\s?[/·*^]|\s(?:per|points?)\b)"
)
SWAPPED_UNIT = {
    "nM": "µM", "µM": "nM", "μM": "nM", "mM": "µM", "pM": "nM", "mg": "g", "g": "mg",
    "kg": "g", "°C": "K", "K": "°C", "MPa": "GPa", "GPa": "MPa", "kPa": "Pa", "Pa": "kPa",
    "keV": "MeV", "MeV": "keV", "eV": "keV", "nm": "µm", "µm": "nm", "μm": "nm", "mm": "cm",
    "cm": "mm", "mL": "µL", "µL": "mL", "ms": "s", "s": "ms", "min": "h", "h": "min",
    "Hz": "kHz", "mg/kg": "g/kg", "mg/L": "µg/L", "ng/mL": "µg/mL",
}  # fmt: skip
SHOULD_PASS = {"faithful", "faithful_reformatted"}


def fetch(folder: Path, papers: list[dict[str, str]]) -> None:
    def download(paper: dict[str, str]) -> None:
        path = folder / f"{paper['pmcid']}.xml"
        if not path.exists():
            with urllib.request.urlopen(FULL_TEXT.format(paper["pmcid"]), timeout=60) as reply:
                path.write_bytes(reply.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != paper["sha256"]:
            print(f"{path.name} differs from the recorded version")

    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, papers))


def paragraphs(path: Path) -> Iterator[str]:
    for body in ET.parse(path).getroot().iter("body"):
        for p in body.iter("p"):
            text = " ".join("".join(p.itertext()).split())
            if 40 <= len(text) <= 3000:
                yield text


def json_number(text: str) -> int | float:
    number = Decimal(text.replace("−", "-"))
    return (
        int(number) if number == number.to_integral_value() and "." not in text else float(number)
    )


def claims(text: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (kind, claim fields) for each measurement in one paragraph."""
    for m in MENTION.finditer(text):
        qualifier, number, unit = (m["qualifier"] or "").strip(), m["number"], m["unit"].strip()
        value = json_number(number)
        if qualifier:
            kind = "crop_uncertainty" if qualifier in ("±", "∓", "+/-") else "crop_bound"
            yield kind, {"quote": text[m.start("number") : m.end()], "value": value, "unit": unit}
            continue
        if number[0] in "-−":
            cropped = text[m.start("number") + 1 : m.end()]
            yield "crop_minus", {"quote": cropped, "value": -value, "unit": unit}
        quote = text[m.start() : m.end()]
        faithful = "faithful" if str(value) == number.replace("−", "-") else "faithful_reformatted"
        yield faithful, {"quote": quote, "value": value, "unit": unit}
        yield "wrong_value", {"quote": quote, "value": value * 10 or 7, "unit": unit}
        if unit in SWAPPED_UNIT:
            yield "wrong_unit", {"quote": quote, "value": value, "unit": SWAPPED_UNIT[unit]}
        head = re.split(r"[/·⁻−]", unit)[0]
        if head != unit:
            cut = text[m.start() : m.start("unit")] + m["unit"][: m["unit"].index(head) + len(head)]
            yield "crop_unit", {"quote": cut, "value": value, "unit": head}


def audit(papers: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch: list[Claim] = []
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        (workspace / "sqlite").mkdir()
        with closing(sqlite3.connect(workspace / "sqlite" / "litkit.sqlite3")) as db:
            db.executescript(
                "CREATE TABLE papers (id INTEGER PRIMARY KEY, doc_id TEXT, pmid TEXT, pmcid TEXT,"
                " title TEXT, abstract TEXT, source_path TEXT, in_index INTEGER DEFAULT 1);"
                "CREATE TABLE chunks (id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL,"
                " ord INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, in_index INTEGER DEFAULT 1);"
            )
            for paper_id, path in enumerate(papers, 1):
                db.execute(
                    "INSERT INTO papers VALUES (?, ?, '', ?, ?, '', ?, 1)",
                    (paper_id, path.stem, path.stem, path.stem, path.name),
                )
                for ordinal, text in enumerate(paragraphs(path)):
                    db.execute(
                        "INSERT INTO chunks VALUES (NULL, ?, ?, ?, NULL, 1)",
                        (paper_id, ordinal, text),
                    )
                    handle = f"paper:{paper_id}#chunk:{ordinal}"
                    normalized = _normalize(text)[0]
                    for kind, fields in claims(text):
                        # Another occurrence elsewhere in the paragraph could support the quote.
                        if (
                            kind not in SHOULD_PASS
                            and normalized.count(_normalize(fields["quote"])[0]) != 1
                        ):
                            continue
                        batch.append(Claim(handle=handle, **fields))
                        rows.append({"kind": kind, "source": path.stem, "handle": handle, **fields})
            db.commit()
        results = [
            result
            for start in range(0, len(batch), 500)
            for result in verify_claims(workspace, batch[start : start + 500])["claims"]
        ]
    for row, result in zip(rows, results, strict=True):
        row["supported"] = result["supported"]
        row["wrong"] = result["supported"] is not (row["kind"] in SHOULD_PASS)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", type=Path, help="folder of JATS full texts")
    parser.add_argument("--fetch", action="store_true", help="download the recorded papers")
    parser.add_argument("--details", type=Path, help="write every verdict as JSON lines")
    args = parser.parse_args()
    if args.fetch:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        fetch(args.papers, manifest)
        rows = audit([args.papers / f"{paper['pmcid']}.xml" for paper in manifest])
    else:
        rows = audit(sorted(args.papers.glob("*.xml")))
    if args.details:
        args.details.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    total, wrong = Counter(r["kind"] for r in rows), Counter(r["kind"] for r in rows if r["wrong"])
    print("| Claim | Expected | Claims | Wrong verdicts |\n| --- | --- | ---: | ---: |")
    for kind in sorted(total, key=lambda k: (k not in SHOULD_PASS, k)):
        expected = "supported" if kind in SHOULD_PASS else "rejected"
        print(f"| {kind} | {expected} | {total[kind]} | {wrong[kind]} |")


if __name__ == "__main__":
    main()
