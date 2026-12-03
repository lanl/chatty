"""Check a local index build starting at the PDF-to-JATS handoff, with cached models."""

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory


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


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        check(Path(temp).resolve() / "workspace")
