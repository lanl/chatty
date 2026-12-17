"""Exercise the installed Chatty provider and session format with the upgrade fixture."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from chatty.client.openai_client import Message
from chatty.config import load_config
from chatty.core.session import Session, SessionMetadata, load_session, save_session
from chatty.rag.litkit_provider import LitkitProvider

QUERY = "How much rain did the copper gauge collect?"
TITLE = "Rainfall at the cedar grove"
PASSAGE = (
    "The copper rain gauge collected seventeen millimeters of rain during the overnight storm."
)


def check_ivfpq(workspace: Path) -> None:
    # The two-chunk example is too small to train LitKit's production-size codebook.
    # Use its real vectors/IDs and a one-bit codebook in a separate workspace to
    # exercise the nonempty (ranked IDs, search settings) contract from issue #5.
    import faiss
    from litkit.retrieval.search import faiss_search

    copy = Path("ivfpq")
    shutil.copytree(workspace / "sqlite", copy / "sqlite")
    shutil.copytree(workspace / "indices", copy / "indices")
    path = copy / "indices/chunks.faiss"
    flat = faiss.read_index(str(path))
    ids = faiss.vector_to_array(flat.id_map)
    vectors = flat.index.reconstruct_n(0, flat.ntotal)
    quantizer = faiss.IndexFlatIP(flat.d)
    index = faiss.IndexIVFPQ(quantizer, flat.d, 1, 1, 1, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add_with_ids(vectors, ids)
    faiss.write_index(index, str(path))
    hits, _, settings = faiss_search(path, vectors[:1], 2)
    assert hits and settings["nlist"] == 1 and settings["nprobe"] > 0, settings
    chunks = LitkitProvider(copy).retrieve(QUERY)
    assert any(c.paper_title == TITLE and PASSAGE in c.text for c in chunks), chunks
    print("IVF-PQ retrieval returned the source and passage with search settings", settings)


def check_corpora(create: bool) -> None:
    """Use the same saved handles and registry before and after upgrade."""

    def cli(*args: str, exit_code: int = 0) -> dict[str, Any]:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "chatty.cli", *args, "--json"],
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == exit_code, result
        report = json.loads(result.stderr if exit_code else result.stdout)
        assert isinstance(report, dict), report
        return report

    snapshot = Path("named-corpora.json")
    if create:
        cli("corpus", "create", "History", "--example")
        cli("corpus", "attach", "Rain", "--path", str(Path("workspace").resolve()), "--read-only")
    records = {}
    for name, term, attached in (("History", "hotplates", False), ("Rain", "copper", True)):
        status = cli("corpus", "status", name)
        assert status["managed"] is not attached and status["read_only"] is attached
        result = cli("retrieve", term, "--corpus", name, "--mode", "exact")
        hit = next(item for item in result["results"] if term in item["text"])
        records[name] = {
            "path": status["path"],
            "handle": hit["handle"],
            "papers": status["papers_indexed"],
        }
        assert cli("verify", hit["handle"], "--corpus", name, "--quote", term)["ok"]
    if create:
        snapshot.write_text(json.dumps(records), encoding="utf-8")
    else:
        assert records == json.loads(snapshot.read_bytes())
        for name in records:
            wrong_case = cli("corpus", "status", name.lower(), exit_code=3)
            assert wrong_case["error"]["code"] == "not_found"
        refused = cli("index", "--example", "--corpus", "Rain", exit_code=5)
        assert refused["error"]["code"] == "read_only"


def probe(mode: str) -> None:
    config = load_config().config
    workspace = config.get_rag_workspace()
    assert workspace == Path("workspace") and config.rag_provider == "litkit"
    sessions = config.get_session_path()
    assert sessions == Path("saved sessions")
    if mode == "create":
        session = Session(
            SessionMetadata.create("Before upgrade", "model", 1),
            "",
            [Message(role="user", content=QUERY)],
        )
        save_session(session, sessions)
        check_corpora(create=True)
        print(TITLE, PASSAGE, sep="\n")
    elif mode == "read":
        check_corpora(create=False)
        (file,) = sessions.glob("*.json")
        session = load_session(file)
        assert session.metadata.name == "Before upgrade" and session.messages[0].content == QUERY
    elif mode == "ivfpq":
        check_ivfpq(workspace)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    probe(sys.argv[1])
