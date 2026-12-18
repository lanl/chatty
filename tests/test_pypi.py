"""Exercise the first-release gates with synthetic package files and no network."""

import hashlib
import importlib.util
import json
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import ModuleType
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def publisher(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("publish", ROOT / "packages/publish.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def not_found(url: str, *, timeout: int) -> None:
        assert timeout > 0
        raise HTTPError(url, 404, "missing", Message(), None)

    monkeypatch.setattr(module, "urlopen", not_found)
    return module


@pytest.fixture
def archive(publisher: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "candidates.zip"
    with ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", "never upload this")
        for name, version in publisher.VERSIONS.items():
            for suffix in ("-py3-none-any.whl", ".tar.gz"):
                filename = f"{name.replace('-', '_')}-{version}{suffix}"
                bundle.writestr(filename, filename)
    monkeypatch.setattr(publisher, "ARCHIVE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", "out")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", "summary")
    return path


def test_components(publisher: ModuleType, archive: Path) -> None:
    publisher.main("stage", "components")
    assert Path("out").read_text().splitlines() == [
        'libraries=["chatty-text-fetch", "chatty-litkit"]',
        "last=chatty-cli",
    ]
    assert len(list(Path("staged").glob("*/*"))) == 6
    assert not Path("staged/chatty-suite").exists()
    for path in Path("staged").glob("*/*"):
        assert path.name.startswith(path.parent.name.replace("-", "_") + "-")
        assert path.read_text() == path.name
    archive.write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="SHA-256"):
        publisher.main("stage", "components")


def test_suite_requires_components(
    publisher: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = publisher.candidates(archive)
    with pytest.raises(ValueError, match="before the suite"):
        publisher.main("stage", "suite")
    with pytest.raises(ValueError, match="Unknown publication"):
        publisher.main("stage", "other")
    assert not Path("staged").exists()

    def published(name: str) -> dict[str, str]:
        if name == publisher.SUITE:
            return {}
        return {file: hashlib.sha256(data).hexdigest() for file, data in packages[name].items()}

    monkeypatch.setattr(publisher, "published", published)
    publisher.verify("components", packages)
    publisher.main("stage", "suite")
    assert Path("out").read_text().splitlines() == ["libraries=[]", "last=chatty-suite"]
    assert list(Path("staged").iterdir()) == [Path("staged/chatty-suite")]


def test_resume_only_matching_files(
    publisher: ModuleType, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packages = publisher.candidates(archive)
    app = packages[publisher.APP]
    wheel, source = app
    row = {
        "filename": wheel,
        "digests": {"sha256": hashlib.sha256(app[wheel]).hexdigest()},
        "yanked": False,
    }
    data = {"releases": {"0.10.0": [row]}}
    monkeypatch.setattr(publisher, "urlopen", lambda *_a, **_kw: BytesIO(json.dumps(data).encode()))
    assert publisher.missing(publisher.APP, app) == {source}
    row["yanked"] = True
    with pytest.raises(ValueError, match="Yanked"):
        publisher.missing(publisher.APP, app)
    row.update(yanked=False, digests={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="digest"):
        publisher.missing(publisher.APP, app)
    row["filename"] = "other.whl"
    with pytest.raises(ValueError, match="Unexpected file"):
        publisher.missing(publisher.APP, app)


def test_rehearsal(publisher: ModuleType, archive: Path) -> None:
    publisher.main("stage", "rehearse")
    assert Path("out").read_text().splitlines() == ["libraries=[]", "last="]
    assert len(list(Path("staged").glob("*/*"))) == 8
    assert "manifest.json" not in Path("summary").read_text()
    assert archive.exists()
