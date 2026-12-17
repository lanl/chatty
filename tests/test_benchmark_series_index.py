"""Keep each benchmark series labelled with the release it measured."""

import json
from pathlib import Path
from types import ModuleType

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
SERIES = sorted(p.name for p in (BENCH / "series").iterdir() if p.is_dir())


@pytest.fixture
def index(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(BENCH))
    import series_index

    return series_index


@pytest.mark.parametrize("name", SERIES)
def test_every_series_records_the_versions_it_measured(name: str) -> None:
    spec = json.loads((BENCH / "series" / name / "spec.json").read_text(encoding="utf-8"))
    assert isinstance(spec.get("versions"), dict), f"{name}/spec.json lacks a versions object"
    assert spec["versions"]["annotation"].startswith("Post-hoc annotation")


def test_annotations_are_consistent_with_registrations_and_the_latest_release(
    index: ModuleType,
) -> None:
    series = index.load_series()
    assert sorted(series) == SERIES
    features = json.loads(index.FEATURES.read_text(encoding="utf-8"))
    assert index.problems(series, features, index.latest_release()) == []


def test_problems_flag_missing_versions_and_unknown_successors(index: ModuleType) -> None:
    series = index.load_series()
    features = json.loads(index.FEATURES.read_text(encoding="utf-8"))
    latest = index.latest_release()
    first, second = sorted(series)[:2]
    broken = {**series, first: {k: v for k, v in series[first].items() if k != "versions"}}
    summary = {**series[second]["post_hoc_summary"], "status": "superseded by nowhere"}
    broken[second] = {**series[second], "post_hoc_summary": summary}
    found = index.problems(broken, features, latest)
    assert f"{first}: spec.json has no versions object" in found
    assert f"{second}: unknown status 'superseded by nowhere'" in found
    stale = index.problems(series, {**features, "release": "laptop-2000.1.1"}, latest)
    assert any("latest release" in p for p in stale)


def test_generated_index_and_banners_match_the_committed_readmes(index: ModuleType) -> None:
    for path, text in index.outputs().items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.relative_to(BENCH.parent)} is out of date; "
            "run python benchmarks/series_index.py"
        )


def test_superseded_studies_only_appear_as_rows_in_the_historical_table(index: ModuleType) -> None:
    series = index.load_series()
    features = json.loads(index.FEATURES.read_text(encoding="utf-8"))
    rendered = index.render_index(series, features, index.latest_release())
    current, historical = rendered.split("### Historical pilots")
    for name, spec in series.items():
        row = f"| [{name}](series/{name}/) |"
        superseded = spec["post_hoc_summary"]["status"].startswith("superseded by ")
        assert (row in historical, row in current) == (superseded, not superseded)


@pytest.mark.parametrize(
    ("tag", "title"),
    [
        ("laptop-2026.12.6", "Chatty Suite 2026.12.6"),
        ("suite-2026.12.6", "Chatty Suite 2026.12.6"),
        ("chatty-suite-1.0.0", "Chatty Suite 1.0.0"),
    ],
)
def test_release_tags_share_one_suite_name(index: ModuleType, tag: str, title: str) -> None:
    series = index.load_series()
    spec = next(s for s in series.values() if s["versions"]["released"])
    spec["versions"]["suite"] = tag
    dev = next(s for s in series.values() if not s["versions"]["released"])
    dev["versions"]["shipped_in"] = {"suite": tag, "chatty": "0.9.0"}
    features = json.loads(index.FEATURES.read_text(encoding="utf-8"))
    latest = {**index.latest_release(), "tag": tag}
    features["release"] = tag
    assert index.problems(series, features, latest) == []
    assert title in index.describe(spec["versions"])
    assert title in index.describe(dev["versions"])
    assert f"The latest release is {title}" in index.render_index(series, features, latest)
