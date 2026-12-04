"""Offline model readiness and verified downloads for laptop indexing."""

from __future__ import annotations

import json
import os
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_HF_CACHE = "~/.cache/chatty-suite/hf_cache"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


class OfflineModeError(OSError):
    """Raised when a network model download is attempted in offline mode."""


def is_offline_mode() -> bool:
    """Return True when HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE disables network access."""
    from chatty.hpc import profile

    return (
        any(
            os.environ.get(var, "").strip().lower() in _TRUTHY_ENV
            for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )
        or profile().offline
    )


def _safe_weights_only() -> bool:
    return os.environ.get("TRANSFORMERS_USE_SAFE_TENSORS", "").strip().lower() in _TRUTHY_ENV


def default_hf_cache() -> Path:
    """Return the shared global Hugging Face cache directory."""
    return Path(DEFAULT_HF_CACHE).expanduser().resolve()


@dataclass(frozen=True)
class HubModel(ABC):
    repo: str
    download_mb: int

    @property
    @abstractmethod
    def files(self) -> tuple[str, ...]: ...

    def snapshot(self, cache: Path) -> Path:
        from litkit.embeddings.hf_local import local_snapshot_dir

        return Path(local_snapshot_dir(self.repo, hf_home=cache))

    def valid_snapshot(self, snapshot: Path) -> bool:
        return all(_usable(snapshot / name) for name in self.files)

    def ready(self, cache: Path) -> bool:
        try:
            return self.valid_snapshot(self.snapshot(cache))
        except FileNotFoundError:
            return False

    def download(self, cache: Path) -> None:
        strict = isinstance(self, EmbeddingModel) and _safe_weights_only()
        if is_offline_mode():
            remedy = (
                f"Stage a vetted safetensors snapshot of {self.repo} in {cache}."
                if strict
                else "Prefetch the missing model while online."
            )
            raise OfflineModeError(
                f"Offline mode is enabled (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE). {remedy}"
            )
        from huggingface_hub import hf_hub_download, snapshot_download

        # The Hub maintains refs/main and resumes incomplete downloads. Select
        # the runtime files to avoid alternate ONNX/OpenVINO/duplicate weights.
        files = list(self.files)
        index_name = "model.safetensors.index.json"
        patterns = [*files, index_name] if strict else files
        snapshot = Path(
            snapshot_download(self.repo, cache_dir=cache / "hub", allow_patterns=patterns)
        )
        if self.ready(cache):
            return

        # Stage replacements so a failed transfer cannot overwrite a usable file.
        with TemporaryDirectory(dir=cache) as staging:

            def replace(name: str, tensors: set[str] | None = None) -> None:
                fresh = Path(
                    hf_hub_download(
                        self.repo,
                        name,
                        revision=snapshot.name,
                        local_dir=staging,
                        force_download=True,
                    )
                )
                if name == index_name and not _shard_layout(fresh):
                    raise OSError(f"Invalid safetensors shard index from {self.repo}")
                if not _usable(fresh) or (
                    tensors is not None and not _shard_matches(fresh, tensors)
                ):
                    raise OSError(f"Invalid model file from {self.repo}: {name}")
                target = snapshot / name
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(fresh, target)

            if strict and not (snapshot / "model.safetensors").exists():
                index = snapshot / index_name
                if not index.exists():
                    raise OSError(
                        f"{self.repo} has no safetensors weights in {snapshot}. "
                        "Stage a vetted safetensors snapshot before using safe-only mode."
                    )
                shards = _shard_layout(index)
                if not shards or any(
                    (snapshot / name).is_file() and not _shard_matches(snapshot / name, keys)
                    for name, keys in shards.items()
                ):
                    # The cached index itself may assign tensors to the wrong shard.
                    replace(index_name)
                    shards = _shard_layout(index)
                if not shards:
                    raise OSError(f"Invalid safetensors shard index: {index}")
                files.remove("model.safetensors")
                for shard, tensors in shards.items():
                    if not _shard_matches(snapshot / shard, tensors):
                        replace(shard, tensors)

            for name in files:
                if not _usable(snapshot / name):
                    replace(name)
        if not self.ready(cache):
            raise OSError(
                f"Could not load the model files in {snapshot}. Check for an invalid local model.safetensors override."
            )


@dataclass(frozen=True)
class EmbeddingModel(HubModel):
    weights: str
    extra_files: tuple[str, ...] = ()

    @property
    def files(self) -> tuple[str, ...]:
        return (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "model.safetensors" if _safe_weights_only() else self.weights,
            *self.extra_files,
        )

    def valid_snapshot(self, snapshot: Path) -> bool:
        # Both loaders accept local safetensors or the original PyTorch weights.
        # Check the model inputs as well: an interrupted Hub download can leave
        # a valid ref and snapshot directory before the weights arrive.
        tokenizer = snapshot / "tokenizer.json"
        if not tokenizer.exists():
            tokenizer = snapshot / "vocab.txt"
        # LitKit can use snapshots prepared outside Chatty. The fast tokenizer
        # contains the vocabulary. SentenceTransformer also accepts snapshots
        # without the optional training metadata used by the published model.
        required = ["config.json"]
        optional = ["tokenizer_config.json", "special_tokens_map.json"]
        if self.extra_files:
            required.extend(("modules.json", "1_Pooling/config.json"))
            optional.extend(("sentence_bert_config.json", "config_sentence_transformers.json"))
        return (
            _embedding_weights_ready(snapshot)
            and _usable(tokenizer)
            and all(_usable(snapshot / name) for name in required)
            and all(_usable(snapshot / name) for name in optional if (snapshot / name).exists())
        )


def _shard_layout(index: Path) -> dict[str, set[str]]:
    try:
        record = json.loads(index.read_bytes())
    except (ValueError, OSError):
        return {}
    if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
        return {}
    weights = record.get("weight_map")
    if not isinstance(weights, dict):
        return {}
    result: dict[str, set[str]] = {}
    for tensor, name in weights.items():
        if (
            not tensor
            or not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".safetensors")
        ):
            return {}
        result.setdefault(name, set()).add(tensor)
    return result


def _shard_matches(path: Path, expected: set[str]) -> bool:
    if not path.is_file():
        return False
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="np") as tensors:
            return set(tensors.keys()) == expected
    except (OSError, SafetensorError):
        return False


def _embedding_weights_ready(snapshot: Path) -> bool:
    single = snapshot / "model.safetensors"
    if single.exists():
        return _usable(single)
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        shards = _shard_layout(index)
        return bool(shards) and all(
            _shard_matches(snapshot / name, keys) for name, keys in shards.items()
        )
    return not _safe_weights_only() and _usable(snapshot / "pytorch_model.bin")


@dataclass(frozen=True)
class GraniteModel(HubModel):
    @property
    def files(self) -> tuple[str, ...]:
        return (
            "config.json",
            "model.safetensors",
            "generation_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "merges.txt",
            "vocab.json",
        )


PDF_MODEL = GraniteModel("ibm-granite/granite-docling-258M", 516)


def _usable(path: Path) -> bool:
    """Detect incomplete configs, weight archives and Git LFS pointer files offline."""
    if not path.is_file() or not path.stat().st_size:
        return False
    if path.suffix == ".json":
        try:
            return bool(json.loads(path.read_bytes()))
        except (ValueError, UnicodeError):
            return False
    if path.suffix == ".safetensors":
        from safetensors import SafetensorError, safe_open

        try:
            # Validates the header and tensor offsets without loading the weights.
            with safe_open(path, framework="np") as tensors:
                return bool(tensors.keys())
        except SafetensorError:
            return False
    if path.suffix == ".bin":
        try:
            with zipfile.ZipFile(path) as weights:
                return any(name.endswith("/data.pkl") for name in weights.namelist())
        except zipfile.BadZipFile:
            return False
    with path.open("rb") as stream:
        return not stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


MODELS = (
    EmbeddingModel("allenai/specter2_base", 441, "pytorch_model.bin"),
    EmbeddingModel(
        "sentence-transformers/all-mpnet-base-v2",
        439,
        "model.safetensors",
        (
            "modules.json",
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
        ),
    ),
)


def model_cache(workspace: Path | None = None) -> Path:
    """Return the Hugging Face cache directory shared across corpora.

    Honors an explicit HF_HOME environment variable; otherwise defaults to
    ~/.cache/chatty-suite/hf_cache so models are downloaded once for all corpora.
    Earlier releases kept models in <workspace>/hf_cache. Until the shared cache
    exists, such a workspace keeps using its own cache, so an upgrade neither
    downloads the models again nor breaks offline retrieval.
    """
    explicit = os.environ.get("HF_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    from chatty.hpc import profile

    site_cache = profile().hf_cache
    if site_cache:
        return Path(site_cache).expanduser().resolve()
    shared = default_hf_cache()
    if workspace is not None and not shared.is_dir():
        legacy = workspace.expanduser() / "hf_cache"
        if legacy.is_dir():
            return legacy.resolve()
    return shared


def required_models(with_pdf: bool) -> tuple[HubModel, ...]:
    return (*MODELS, PDF_MODEL) if with_pdf else MODELS


def prepare_models(workspace: Path | None = None, *, with_pdf: bool) -> Iterator[str]:
    yield from prepare_assets(model_cache(workspace), required_models(with_pdf))


def prepare_assets(cache: Path, models: tuple[HubModel, ...]) -> Iterator[str]:
    for model in models:
        try:
            if not model.ready(cache):
                yield f"Preparing {model.repo} (~{model.download_mb} MB)..."
                model.download(cache)
                yield f"{model.repo}: ready"
        except Exception as exc:
            raise RuntimeError(f"Could not prepare {model.repo} in {cache}: {exc}") from exc
