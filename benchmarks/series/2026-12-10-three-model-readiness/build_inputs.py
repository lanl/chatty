"""Recreate the four local-folder benchmark fixtures from PubMed and PMC XML."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

ARTICLES = {
    "10460816": None,
    "12213942": None,
    "28045890": "PMC5207642",
    "29522529": "PMC5844512",
}
BLOCKS = {
    "p",
    "title",
    "sec",
    "label",
    "caption",
    "ref",
    "list-item",
    "tr",
    "table-wrap",
    "supplementary-material",
}


def article_text(node: ET.Element) -> str:
    """Keep block boundaries and table cells when converting the stored JATS text."""
    pieces = [node.text or ""]
    for child in node:
        pieces.extend([article_text(child), child.tail or ""])
    text = "".join(pieces)
    tag = node.tag.rsplit("}", 1)[-1]
    if tag in BLOCKS:
        return "\n" + text + "\n"
    return text + (" | " if tag in {"td", "th"} else "")


def text_of(node: ET.Element) -> str:
    return " ".join("".join(node.itertext()).split())


def build(pubmed: Path, pmc_dir: Path, registration: Path, out: Path) -> None:
    expected = json.loads(registration.read_bytes())["documents_sha256"]
    outputs = {}
    for article in ET.parse(pubmed).findall("PubmedArticle"):
        pmid = article.findtext(".//PMID")
        if pmid not in ARTICLES or pmid is None:
            raise ValueError(f"Unexpected PMID {pmid!r}")
        filename = f"PMID-{pmid}.txt"
        title = article.find(".//ArticleTitle")
        if filename in outputs or title is None:
            raise ValueError(f"Duplicate record or missing title for {pmid}")
        paras = article.findall(".//Article/Abstract/AbstractText")
        abstract = "\n\n".join((p.get("Label", "") + " " + text_of(p)).strip() for p in paras)
        sections = [text_of(title), f"PMID {pmid}", "PubMed abstract", abstract]
        pmc = ARTICLES[pmid]
        if pmc:
            root = ET.parse(pmc_dir / (pmc + ".xml")).getroot()
            if pmid not in [n.text for n in root.findall("./front/article-meta/article-id")]:
                raise ValueError(f"Wrong full text for {pmid}")
            sections.append("PMC open-access full text " + pmc)
            sections.extend(article_text(n) for n in root if n.tag in {"body", "back"})
        lines = [" ".join(line.split()) for section in sections for line in section.splitlines()]
        outputs[filename] = ("\n\n".join(line for line in lines if line) + "\n").encode("utf-8")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()}
    if hashes != expected:
        raise ValueError("Source files differ from the registered four-document fixtures.")
    out.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        (out / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pubmed", type=Path, required=True, help="NCBI EFetch PubMed XML")
    parser.add_argument(
        "--pmc-dir", type=Path, required=True, help="Folder of PMCID.xml full texts"
    )
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New four-file input directory")
    args = parser.parse_args()
    build(args.pubmed, args.pmc_dir, args.registration, args.out)
