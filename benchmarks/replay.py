"""Serve a frozen research catalog to the two benchmark arms on an internal network."""

from __future__ import annotations

import argparse
import json
import re
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

Record = dict[str, Any]


def catalog(directory: Path) -> tuple[dict[str, Record], dict[str, list[str]]]:
    rows = {}
    edges = {}
    for path in sorted(directory.glob("*.xml")):
        tree = ET.parse(path)
        meta = tree.find("./front/article-meta")
        if meta is None:
            raise ValueError("Missing article metadata")
        pmc = meta.findtext("article-id[@pub-id-type='pmcid']")
        if not pmc or pmc in rows:
            raise ValueError("Missing or duplicate PMCID")
        title = meta.findtext("title-group/article-title")
        rows[pmc] = {
            "id": pmc,
            "source": "PMC",
            "pmcid": pmc,
            "doi": meta.findtext("article-id[@pub-id-type='doi']"),
            "title": title,
            "abstractText": " ".join(meta.findtext("abstract/p", "").split()),
            "isOpenAccess": "Y",
            "inEPMC": "Y",
            "inPMC": "Y",
            "hasPDF": "N",
            "pubYear": "2026",
            "pubTypeList": {"pubType": [tree.getroot().get("article-type")]},
            "file": path,
        }
        edges[pmc] = [
            str(e.text)
            for e in tree.findall(".//back/ref-list/ref//pub-id[@pub-id-type='pmcid']")
            if e.text
        ]
    return rows, edges


def handler(directory: Path) -> type[BaseHTTPRequestHandler]:
    rows, edges = catalog(directory)
    public = {k: {f: v for f, v in r.items() if f != "file"} for k, r in rows.items()}

    class Replay(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            args = parse_qs(parsed.query)
            path = parsed.path
            body: Any
            if path in ("/catalog", "/"):
                body = list(public.values())
            elif path.endswith("/search"):
                term = args.get("query", [""])[0]
                ids = set(re.findall(r"PMC[0-9]+", term.upper()))
                found = [v for k, v in public.items() if not ids or k in ids]
                try:
                    start = (
                        0 if args.get("cursorMark", ["*"])[0] == "*" else int(args["cursorMark"][0])
                    )
                    size = max(1, min(1000, int(args.get("pageSize", ["100"])[0])))
                except ValueError:
                    self.send_error(400)
                    return
                body = {
                    "hitCount": len(found),
                    "resultList": {"result": found[start : start + size]},
                    "nextCursorMark": str(start + size) if start + size < len(found) else None,
                }
            elif path.endswith(("/references", "/citations")):
                _, ident, kind = path.rsplit("/", 2)
                linked = (
                    edges.get(ident, [])
                    if kind == "references"
                    else [k for k, v in edges.items() if ident in v]
                )
                singular = kind[:-1]
                body = {
                    "hitCount": len(linked),
                    singular + "List": {singular: [public[k] for k in linked if k in public]},
                }
            elif path.endswith("/efetch.fcgi") or path.endswith("/fullTextXML"):
                ident = (
                    "PMC" + args.get("id", [""])[0].removeprefix("PMC")
                    if path.endswith(".fcgi")
                    else path.split("/")[-2]
                )
                if ident not in rows:
                    self.send_error(404)
                    return
                self.respond(rows[ident]["file"].read_bytes(), "application/xml")
                return
            else:
                self.send_error(404)
                return
            self.respond(json.dumps(body).encode(), "application/json")

        def respond(self, data: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--port", type=int, default=443)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("", args.port), handler(args.sources))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(args.cert, args.key)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    server.serve_forever()
