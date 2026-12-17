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
# Include mixed-case factors like mL while leaving names like IL-1 alone.
UNIT_FACTOR = "(?:[a-zµμ][A-Za-z]{0,2}|[A-Z][a-z]{0,2})"
QUALIFIERS = f"<>＜＞{BOUNDS}±∓"
MENTION = re.compile(
    rf"(?:(?P<qualifier>(?:\+/-|(?<![-=])[<>＜＞]|[{BOUNDS}±∓])=?\s?)"
    rf"|(?<![\w.,/+~≈∼={QUALIFIERS}–−%'’-])(?<![\d/+~≈∼={QUALIFIERS}×–−-] ))"
    r"(?P<number>[−-]?\d+(?:\.\d+)?)(?![\d,'’]|\s?[×x]\s?10)"
    rf"(?P<unit>\s?(?:{UNITS})(?:[/·][A-Za-zµμ°]+|[⁻−][¹²³1-3]|(?:\s{UNIT_FACTOR}[⁻−-][¹²³1-3])+)?)"
    r"(?![\w/·⋅*^⁻−–-]|\s?[/·⋅*^]|\s(?:per|points?)\b"
    # Another unit factor follows, as in "kg bw−1", "kg^-1" or "(kg−1)".
    r"|\s\(?[A-Za-zµμ]{1,4}(?:\s?[A-Za-z]{1,3})?\)?[⁻−^·⋅¹²³])"
)
SWAPPED_UNIT = {
    "nM": "µM", "µM": "nM", "μM": "nM", "mM": "µM", "pM": "nM", "mg": "g", "g": "mg",
    "kg": "g", "°C": "K", "K": "°C", "MPa": "GPa", "GPa": "MPa", "kPa": "Pa", "Pa": "kPa",
    "keV": "MeV", "MeV": "keV", "eV": "keV", "nm": "µm", "µm": "nm", "μm": "nm", "mm": "cm",
    "cm": "mm", "mL": "µL", "µL": "mL", "ms": "s", "s": "ms", "min": "h", "h": "min",
    "Hz": "kHz", "mg/kg": "g/kg", "mg/L": "µg/L", "ng/mL": "µg/mL",
}  # fmt: skip
FORMULAS = {"inline-formula", "disp-formula", "math", "tex-math"}
SHOULD_PASS = {"faithful"}
# "0.8" for a source "0.80" may or may not be a faithful reading, so it is counted, not graded.
UNGRADED = {"reformatted_value"}


def fetch(folder: Path, papers: list[dict[str, str]]) -> None:
    def matches(path: Path, digest: str) -> bool:
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest

    def download(paper: dict[str, str]) -> bool:
        path = folder / f"{paper['pmcid']}.xml"
        if path.exists() or path.is_symlink():
            return matches(path, paper["sha256"])
        with urllib.request.urlopen(FULL_TEXT.format(paper["pmcid"]), timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != paper["sha256"]:
            return False
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            pending = Path(tmp) / path.name
            pending.write_bytes(data)
            # Publish atomically without replacing a file created during the download.
            try:
                path.hardlink_to(pending)
            except FileExistsError:
                return matches(path, paper["sha256"])
        return True

    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        changed = [
            p["pmcid"]
            for p, same in zip(papers, pool.map(download, papers), strict=True)
            if not same
        ]
    if changed:
        raise SystemExit(
            f"These papers differ from the recorded versions: {', '.join(changed)}. "
            "Check existing files before removing them to retry. Changed downloads were discarded."
        )


def paragraphs(path: Path) -> Iterator[str]:
    for body in ET.parse(path).getroot().iter("body"):
        for p in body.iter("p"):
            text = " ".join(prose(p).split())
            if 40 <= len(text) <= 3000:
                yield text


def prose(element: ET.Element) -> str:
    """Join the text of an element, leaving out formulas but keeping the text after them."""
    if element.tag.rsplit("}", 1)[-1] in FORMULAS:
        return " "
    inner = "".join(prose(child) + (child.tail or "") for child in element)
    return (element.text or "") + inner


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
        quote = text[m.start() : m.end()]
        if str(value) != number.replace("−", "-"):
            # Every claim would pass a number written differently from the source.
            if not qualifier:
                yield "reformatted_value", {"quote": quote, "value": value, "unit": unit}
            continue
        if qualifier:
            kind = "crop_uncertainty" if qualifier in ("±", "∓", "+/-") else "crop_bound"
            yield kind, {"quote": text[m.start("number") : m.end()], "value": value, "unit": unit}
            continue
        if number[0] in "-−":
            cropped = text[m.start("number") + 1 : m.end()]
            yield "crop_minus", {"quote": cropped, "value": -value, "unit": unit}
        yield "faithful", {"quote": quote, "value": value, "unit": unit}
        yield "wrong_value", {"quote": quote, "value": value * 10 or 7, "unit": unit}
        if unit in SWAPPED_UNIT:
            yield "wrong_unit", {"quote": quote, "value": value, "unit": SWAPPED_UNIT[unit]}
        head = re.split(r"[/·⁻−\s]", unit)[0]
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
                "CREATE TABLE papers (id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);"
                "CREATE TABLE chunks (id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);"
            )
            for paper_id, path in enumerate(papers, 1):
                db.execute("INSERT INTO papers VALUES (?, ?, ?)", (paper_id, path.stem, path.stem))
                for ordinal, text in enumerate(paragraphs(path)):
                    db.execute(
                        "INSERT INTO chunks (paper_id, ord, text) VALUES (?, ?, ?)",
                        (paper_id, ordinal, text),
                    )
                    handle = f"paper:{paper_id}#chunk:{ordinal}"
                    normalized = _normalize(text)[0]
                    for kind, fields in claims(text):
                        # Another occurrence elsewhere in the paragraph could support the quote.
                        if (
                            kind not in SHOULD_PASS | UNGRADED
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
        row["wrong"] = (
            None
            if row["kind"] in UNGRADED
            else result["supported"] is not (row["kind"] in SHOULD_PASS)
        )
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
    supported = Counter(r["kind"] for r in rows if r["supported"])
    print("| Claim | Expected | Claims | Supported | Wrong verdicts |")
    print("| --- | --- | ---: | ---: | ---: |")
    for kind in sorted(total, key=lambda k: (k not in SHOULD_PASS, k in UNGRADED, k)):
        expected = "–" if kind in UNGRADED else "supported" if kind in SHOULD_PASS else "rejected"
        graded = "–" if kind in UNGRADED else wrong[kind]
        print(f"| {kind} | {expected} | {total[kind]} | {supported[kind]} | {graded} |")


if __name__ == "__main__":
    main()
