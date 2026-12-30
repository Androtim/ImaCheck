"""Swappable dataset abstraction and Hugging Face streaming loader for OpenFake."""

from __future__ import annotations

import hashlib
import io
import json
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from PIL import Image

from imacheck_ml.config import MEDIA_TYPE_TO_INDEX

try:
    import datasets as hf_datasets  # type: ignore[import-not-found]
except ImportError:
    hf_datasets = None

try:
    import torch
    from torch.utils.data import IterableDataset as TorchIterableDataset
except ImportError:
    torch = None
    TorchIterableDataset = object  # type: ignore[misc,assignment]


OPENFAKE_REPO_ID = "ComplexDataLab/OpenFake"
OPENFAKE_SUBSETS: tuple[str, ...] = ("core", "reddit", "supplement")

GENERATOR_FAMILIES: tuple[str, ...] = (
    "real",
    "flux",
    "midjourney",
    "sdxl",
    "sd3",
    "dalle",
    "gpt_image",
    "ideogram",
    "imagen",
    "grok_aurora",
    "recraft",
    "other_ai",
)

GENERATOR_FAMILY_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(GENERATOR_FAMILIES)
}

_GENERATOR_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("real", "real"),
    ("authentic", "real"),
    ("human", "real"),
    ("flux", "flux"),
    ("midjourney", "midjourney"),
    ("mj", "midjourney"),
    ("sdxl", "sdxl"),
    ("stable-diffusion-xl", "sdxl"),
    ("sd3", "sd3"),
    ("sd-3", "sd3"),
    ("stable-diffusion-3", "sd3"),
    ("dalle", "dalle"),
    ("dall-e", "dalle"),
    ("gpt-image", "gpt_image"),
    ("gpt_image", "gpt_image"),
    ("gpt4o", "gpt_image"),
    ("ideogram", "ideogram"),
    ("imagen", "imagen"),
    ("grok", "grok_aurora"),
    ("aurora", "grok_aurora"),
    ("recraft", "recraft"),
)


def normalize_generator_family(raw_model_name: str | None, is_fake: bool = True) -> str:
    """Map raw OpenFake generator/model identifiers into canonical generator families."""
    if not is_fake:
        return "real"
    if not raw_model_name:
        return "other_ai"
    cleaned = raw_model_name.strip().lower().replace(" ", "-")
    for prefix, family in _GENERATOR_PREFIX_RULES:
        if prefix in cleaned:
            return family
    return "other_ai"


def _coerce_pil_image(raw_image: Any) -> Image.Image:
    """Convert Hugging Face image field (PIL Image, bytes, or dict) to RGB PIL.Image."""
    if isinstance(raw_image, Image.Image):
        return raw_image.convert("RGB")
    if isinstance(raw_image, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw_image)).convert("RGB")
    if isinstance(raw_image, dict):
        if raw_image.get("bytes") is not None:
            return Image.open(io.BytesIO(raw_image["bytes"])).convert("RGB")
        if raw_image.get("path"):
            return Image.open(raw_image["path"]).convert("RGB")
    raise TypeError(f"Unsupported image payload type: {type(raw_image)!r}")


def _parse_binary_label(raw_label: Any) -> int:
    """Parse real (0) vs AI-generated/fake (1) label across dataset schema variants."""
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) != 0 else 0
    if isinstance(raw_label, str):
        token = raw_label.strip().lower()
        if token in {"real", "authentic", "human", "0", "false"}:
            return 0
        if token in {"fake", "ai", "synthetic", "generated", "1", "true"}:
            return 1
    raise ValueError(f"Unable to interpret binary label: {raw_label!r}")


@dataclass
class DatasetSample:
    """Canonical sample yielded by any DatasetSource implementation."""

    sample_id: str
    image: Image.Image
    label: int  # 0 = real, 1 = AI-generated
    media_type: int = 0  # Index into MEDIA_TYPES
    generator_family: str = "real"
    source_split: str = "train"
    subset: str = "core"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def generator_index(self) -> int:
        return GENERATOR_FAMILY_TO_INDEX.get(
            self.generator_family, GENERATOR_FAMILY_TO_INDEX["other_ai"]
        )


class DatasetSource(ABC):
    """Abstract dataset source interface enabling clean commercial-license swaps.

    OpenFake is licensed CC-BY-NC-4.0. Any future commercial-clean training corpus
    can implement this exact interface and plug into the training, distillation,
    and replay pipelines without changing model or trainer code.
    """

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable dataset identifier."""

    @property
    @abstractmethod
    def license_spdx(self) -> str:
        """SPDX license string (e.g. 'CC-BY-NC-4.0', 'CC-BY-4.0', 'Proprietary')."""

    @property
    @abstractmethod
    def commercial_safe(self) -> bool:
        """Whether models trained on this source are cleared for commercial release."""

    @abstractmethod
    def iter_samples(
        self,
        split: str = "train",
        limit: int | None = None,
        balanced: bool = True,
        seed: int = 42,
    ) -> Iterator[DatasetSample]:
        """Yield canonical DatasetSample instances lazily."""

    def get_generator_families(self) -> tuple[str, ...]:
        """Return ordered tuple of generator family labels."""
        return GENERATOR_FAMILIES


StreamFactory = Callable[[str, str, str], Iterable[dict[str, Any]]]


class OpenFakeStreamingDataset(DatasetSource):
    """Zero-full-download streaming wrapper for `ComplexDataLab/OpenFake`.

    Supports `core`, `reddit`, and `supplement` subsets via Hugging Face
    `datasets.load_dataset(..., streaming=True)` with balanced real/fake sampling,
    generator-family normalization, and Google Drive shard cache export.
    """

    def __init__(
        self,
        subsets: Sequence[str] = ("core",),
        repo_id: str = OPENFAKE_REPO_ID,
        shuffle_buffer_size: int = 2048,
        hf_token: str | None = None,
        stream_factory: StreamFactory | None = None,
    ) -> None:
        invalid = [s for s in subsets if s not in OPENFAKE_SUBSETS]
        if invalid:
            raise ValueError(
                f"Invalid OpenFake subset(s): {invalid}. Valid subsets: {OPENFAKE_SUBSETS}"
            )
        if not subsets:
            raise ValueError("At least one OpenFake subset must be specified.")
        self.subsets = tuple(subsets)
        self.repo_id = repo_id
        self.shuffle_buffer_size = shuffle_buffer_size
        self.hf_token = hf_token
        self._stream_factory = stream_factory

    @property
    def source_name(self) -> str:
        return f"{self.repo_id}:{','.join(self.subsets)}"

    @property
    def license_spdx(self) -> str:
        return "CC-BY-NC-4.0"

    @property
    def commercial_safe(self) -> bool:
        return False

    def _open_subset_stream(
        self, subset: str, split: str, seed: int
    ) -> Iterable[dict[str, Any]]:
        if self._stream_factory is not None:
            return self._stream_factory(self.repo_id, subset, split)

        if hf_datasets is None:
            raise ImportError(
                "Hugging Face `datasets` is required for live OpenFake streaming. "
                "Install with `pip install datasets` or pass a custom `stream_factory`."
            )

        kwargs: dict[str, Any] = {
            "path": self.repo_id,
            "name": subset,
            "split": split,
            "streaming": True,
        }
        if self.hf_token:
            kwargs["token"] = self.hf_token

        stream = hf_datasets.load_dataset(**kwargs)
        if self.shuffle_buffer_size > 1 and hasattr(stream, "shuffle"):
            stream = stream.shuffle(seed=seed, buffer_size=self.shuffle_buffer_size)
        return stream

    def _record_to_sample(
        self, record: dict[str, Any], subset: str, split: str, seq_idx: int
    ) -> DatasetSample | None:
        raw_image = record.get("image")
        if raw_image is None:
            return None
        try:
            image = _coerce_pil_image(raw_image)
        except Exception:
            return None

        raw_label = record.get("label", record.get("is_fake", 0))
        label = _parse_binary_label(raw_label)

        raw_model = (
            record.get("model")
            or record.get("generator")
            or record.get("generator_name")
            or ("real" if label == 0 else "other_ai")
        )
        family = normalize_generator_family(str(raw_model), is_fake=bool(label))

        raw_media_type = str(record.get("media_type", "photo")).strip().lower()
        media_type_idx = MEDIA_TYPE_TO_INDEX.get(raw_media_type, 0)

        raw_id = record.get("id") or record.get("sample_id")
        if raw_id is None:
            digest = hashlib.sha1(
                f"{self.repo_id}:{subset}:{split}:{seq_idx}:{raw_model}".encode("utf-8")
            ).hexdigest()[:16]
            sample_id = f"openfake_{subset}_{digest}"
        else:
            sample_id = str(raw_id)

        meta = {
            "raw_model": str(raw_model),
            "prompt": record.get("prompt"),
            "subreddit": record.get("subreddit"),
        }
        return DatasetSample(
            sample_id=sample_id,
            image=image,
            label=label,
            media_type=media_type_idx,
            generator_family=family,
            source_split=split,
            subset=subset,
            metadata={k: v for k, v in meta.items() if v is not None},
        )

    def iter_samples(
        self,
        split: str = "train",
        limit: int | None = None,
        balanced: bool = True,
        seed: int = 42,
    ) -> Iterator[DatasetSample]:
        """Stream OpenFake samples with optional strict 50/50 real/fake balancing."""
        iterators: list[tuple[str, Iterator[dict[str, Any]]]] = [
            (subset, iter(self._open_subset_stream(subset, split, seed + idx)))
            for idx, subset in enumerate(self.subsets)
        ]

        yielded = 0
        seq_idx = 0
        real_queue: deque[DatasetSample] = deque()
        fake_queue: deque[DatasetSample] = deque()
        max_queue_size = 512

        def _round_robin_raw() -> Iterator[DatasetSample]:
            nonlocal seq_idx
            active = list(iterators)
            while active:
                next_active: list[tuple[str, Iterator[dict[str, Any]]]] = []
                for subset, it in active:
                    try:
                        record = next(it)
                    except StopIteration:
                        continue
                    next_active.append((subset, it))
                    sample = self._record_to_sample(record, subset, split, seq_idx)
                    seq_idx += 1
                    if sample is not None:
                        yield sample
                active = next_active

        raw_stream = _round_robin_raw()

        if not balanced:
            for sample in raw_stream:
                yield sample
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            return

        # Balanced real/fake emission using bounded class queues (strict 1:1 pairs)
        for sample in raw_stream:
            if sample.label == 0:
                if len(real_queue) < max_queue_size:
                    real_queue.append(sample)
            else:
                if len(fake_queue) < max_queue_size:
                    fake_queue.append(sample)

            while real_queue and fake_queue:
                yield real_queue.popleft()
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
                yield fake_queue.popleft()
                yielded += 1
                if limit is not None and yielded >= limit:
                    return

        # Drain any matched pairs left at stream end
        while real_queue and fake_queue:
            yield real_queue.popleft()
            yielded += 1
            if limit is not None and yielded >= limit:
                return
            yield fake_queue.popleft()
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def build_drive_subset(
        self,
        output_dir: str | Path,
        max_samples: int = 10_000,
        split: str = "train",
        balanced: bool = True,
        seed: int = 42,
        shard_size: int = 1000,
        image_format: str = "JPEG",
        quality: int = 92,
    ) -> Path:
        """Materialize a bounded, sharded subset + `manifest.jsonl` onto Google Drive.

        This avoids downloading the entire multi-TB corpus while allowing fast repeated
        epochs or deterministic validation/replay slices in Colab.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        manifest_path = out_path / "manifest.jsonl"
        ext = "jpg" if image_format.upper() == "JPEG" else image_format.lower()

        written = 0
        with manifest_path.open("w", encoding="utf-8") as mf:
            for sample in self.iter_samples(
                split=split, limit=max_samples, balanced=balanced, seed=seed
            ):
                shard_idx = written // max(1, shard_size)
                shard_dir = out_path / f"shard_{shard_idx:04d}"
                shard_dir.mkdir(parents=True, exist_ok=True)

                safe_name = "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "_"
                    for ch in sample.sample_id
                )
                rel_img_path = f"shard_{shard_idx:04d}/{safe_name}.{ext}"
                abs_img_path = out_path / rel_img_path

                save_kwargs: dict[str, Any] = {}
                if image_format.upper() in {"JPEG", "WEBP"}:
                    save_kwargs["quality"] = quality
                sample.image.convert("RGB").save(abs_img_path, format=image_format, **save_kwargs)

                entry = {
                    "sample_id": sample.sample_id,
                    "image_relpath": rel_img_path,
                    "label": sample.label,
                    "media_type": sample.media_type,
                    "generator_family": sample.generator_family,
                    "generator_index": sample.generator_index,
                    "subset": sample.subset,
                    "split": sample.source_split,
                    "source": self.source_name,
                    "license": self.license_spdx,
                    "metadata": sample.metadata,
                }
                mf.write(json.dumps(entry) + "\n")
                written += 1

        summary_path = out_path / "subset_info.json"
        summary_path.write_text(
            json.dumps(
                {
                    "source": self.source_name,
                    "license_spdx": self.license_spdx,
                    "commercial_safe": self.commercial_safe,
                    "split": split,
                    "balanced": balanced,
                    "seed": seed,
                    "num_samples": written,
                    "manifest": "manifest.jsonl",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_path


class TorchStreamingAdapter(TorchIterableDataset):
    """PyTorch IterableDataset adapter around any DatasetSource + transform callable."""

    def __init__(
        self,
        source: DatasetSource,
        transform: Callable[[DatasetSample], Any] | None = None,
        split: str = "train",
        limit: int | None = None,
        balanced: bool = True,
        seed: int = 42,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required to instantiate TorchStreamingAdapter.")
        super().__init__()
        self.source = source
        self.transform = transform
        self.split = split
        self.limit = limit
        self.balanced = balanced
        self.seed = seed

    def __iter__(self) -> Iterator[Any]:
        worker_seed = self.seed
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_seed = self.seed + worker_info.id * 9973
        for sample in self.source.iter_samples(
            split=self.split,
            limit=self.limit,
            balanced=self.balanced,
            seed=worker_seed,
        ):
            yield self.transform(sample) if self.transform is not None else sample
