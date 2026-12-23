#!/usr/bin/env python3
import argparse
import csv
import json
import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DOCCI_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_DESCRIPTIONS = DOCCI_ROOT / "docci_descriptions.jsonlines"
DEFAULT_IMAGES_DIR = DOCCI_ROOT / "images"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"


@dataclass
class Record:
    example_id: str
    split: str
    image_file: str
    image_path: Path
    description: str


@dataclass
class SkipRecord:
    example_id: str
    image_file: str
    reason: str
    detail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select 500 DOCCI base images by CLIP image/text filtering, fused embedding UMAP, "
            "and K-Means center sampling."
        )
    )
    parser.add_argument("--descriptions", type=Path, default=DEFAULT_DESCRIPTIONS)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument(
        "--clip-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load CLIP only from the local Hugging Face cache; pass --no-clip-local-files-only to allow downloads.",
    )
    parser.add_argument(
        "--text-encoding",
        choices=["chunked", "truncate"],
        default="chunked",
        help="Text encoding: chunked splits a long description into 77-token CLIP windows; truncate keeps the default truncation.",
    )
    parser.add_argument(
        "--text-chunk-content-tokens",
        type=int,
        default=75,
        help="Maximum text tokens per window in chunked mode; the 77-token limit also holds BOS and EOS.",
    )
    parser.add_argument("--text-chunk-overlap", type=int, default=15, help="Token overlap between adjacent text chunks.")
    parser.add_argument(
        "--text-chunk-similarity-pool",
        choices=["max", "mean", "topk-mean"],
        default="topk-mean",
        help="Pooling of chunk-image similarities for filtering.",
    )
    parser.add_argument(
        "--text-chunk-aggregation",
        choices=["softmax", "mean", "topk-mean"],
        default="softmax",
        help="Pooling of chunk vectors into text_vec for fusion clustering.",
    )
    parser.add_argument(
        "--text-chunk-temperature",
        type=float,
        default=0.07,
        help="Softmax temperature for pooling chunk vectors (default 0.07).",
    )
    parser.add_argument("--text-chunk-top-k", type=int, default=2, help="Number of chunks used by topk-mean pooling.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, cuda:0, or cpu.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-records", type=int, default=0, help="Debug limit; 0 means use all records.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--k", type=int, default=500, help="K-Means cluster count; final selected image count.")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.2,
        help="CLIP image-text cosine threshold; pairs below it are removed before fusion.",
    )
    parser.add_argument("--umap-n-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--umap-metric", type=str, default="cosine")
    parser.add_argument("--kmeans-n-init", type=int, default=20)
    parser.add_argument(
        "--image-export",
        choices=["copy", "hardlink", "symlink", "none"],
        default="copy",
        help="How to export the selected 500 images into output-dir/base_images.",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Skip visualization PNG/JPG generation.")
    parser.add_argument("--plots-dir", type=Path, default=None, help="Visualization output dir; defaults to output-dir/visualizations.")
    parser.add_argument("--max-thumbnails", type=int, default=500, help="Max selected images in the contact sheet.")
    parser.add_argument("--thumbnail-size", type=int, default=112, help="Selected image contact sheet thumbnail size.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs only; do not load models.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()


def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("select_base_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    file_handler = logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be > 0")
    if args.num_records < 0:
        raise SystemExit("--num-records must be >= 0")
    if args.k <= 0:
        raise SystemExit("--k must be > 0")
    if args.umap_n_neighbors <= 1:
        raise SystemExit("--umap-n-neighbors must be > 1")
    if not 0.0 <= args.umap_min_dist <= 1.0:
        raise SystemExit("--umap-min-dist must be between 0 and 1")
    if args.text_chunk_content_tokens <= 0:
        raise SystemExit("--text-chunk-content-tokens must be > 0")
    if args.text_chunk_overlap < 0:
        raise SystemExit("--text-chunk-overlap must be >= 0")
    if args.text_chunk_overlap >= args.text_chunk_content_tokens:
        raise SystemExit("--text-chunk-overlap must be smaller than --text-chunk-content-tokens")
    if args.text_chunk_top_k <= 0:
        raise SystemExit("--text-chunk-top-k must be > 0")
    if args.text_chunk_temperature <= 0:
        raise SystemExit("--text-chunk-temperature must be > 0")
    if not args.descriptions.is_file():
        raise SystemExit(f"Descriptions JSONL not found: {args.descriptions}")
    if not args.images_dir.is_dir():
        raise SystemExit(f"Images dir not found: {args.images_dir}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_writable_outputs(output_dir: Path, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [
        "00_run_config.json",
        "01_all_records.csv",
        "01_skip_records.csv",
        "02_clip_embeddings.npz",
        "03_similarity_scores.csv",
        "03_low_similarity_records.csv",
        "04_filtered_records.csv",
        "04_filtered_fused_embeddings.npz",
        "05_umap_2d.csv",
        "05_umap_2d.npz",
        "06_kmeans_clusters.csv",
        "06_kmeans_centers.npz",
        "07_selected_base_data.csv",
        "07_selected_base_data.jsonl",
    ]
    existing = [name for name in expected if (output_dir / name).exists()]
    if (output_dir / "base_images").exists():
        existing.append("base_images")
    if existing and not force:
        joined = ", ".join(existing[:5])
        more = "" if len(existing) <= 5 else f", ... (+{len(existing) - 5})"
        raise SystemExit(f"Output files already exist in {output_dir}: {joined}{more}. Use --force to overwrite.")


def write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp_path.replace(path)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_path.replace(path)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False)
            f.write("\n")
    tmp_path.replace(path)


def read_docci_records(
    descriptions_path: Path,
    images_dir: Path,
    limit: int,
) -> Tuple[List[Record], List[SkipRecord]]:
    records: List[Record] = []
    skipped: List[SkipRecord] = []

    with descriptions_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if limit and len(records) >= limit:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                skipped.append(SkipRecord("", "", "invalid_json", f"line={line_no}; {exc}"))
                continue

            example_id = str(obj.get("example_id", "")).strip()
            image_file = str(obj.get("image_file", "")).strip()
            split = str(obj.get("split", "")).strip()
            description = str(obj.get("description", "")).strip()

            if not example_id:
                skipped.append(SkipRecord(example_id, image_file, "missing_example_id", f"line={line_no}"))
                continue
            if not image_file:
                skipped.append(SkipRecord(example_id, image_file, "missing_image_file", f"line={line_no}"))
                continue
            if not description:
                skipped.append(SkipRecord(example_id, image_file, "empty_description", f"line={line_no}"))
                continue

            image_path = images_dir / image_file
            if not image_path.is_file():
                skipped.append(SkipRecord(example_id, image_file, "missing_image", str(image_path)))
                continue

            records.append(
                Record(
                    example_id=example_id,
                    split=split,
                    image_file=image_file,
                    image_path=image_path,
                    description=description,
                )
            )

    return records, skipped


def record_rows(records: Sequence[Record]) -> List[Dict[str, Any]]:
    return [
        {
            "example_id": r.example_id,
            "split": r.split,
            "image_file": r.image_file,
            "image_path": str(r.image_path),
            "description": r.description,
        }
        for r in records
    ]


def skip_rows(skipped: Sequence[SkipRecord]) -> List[Dict[str, str]]:
    return [
        {
            "example_id": s.example_id,
            "image_file": s.image_file,
            "reason": s.reason,
            "detail": s.detail,
        }
        for s in skipped
    ]


def batched(seq: Sequence[Record], batch_size: int) -> Iterable[Sequence[Record]]:
    for start in range(0, len(seq), batch_size):
        yield seq[start : start + batch_size]


def load_rgb(path: Path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def choose_device(device_arg: str):
    import torch

    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_feature_tensor(output: object):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "image_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    value = getattr(output, "last_hidden_state", None)
    if isinstance(value, torch.Tensor):
        return value[:, 0, :]
    raise TypeError(f"Unsupported model output type: {type(output)}")


class ClipEmbedder:
    def __init__(
        self,
        model_name: str,
        device_arg: str,
        fp16: bool,
        local_files_only: bool,
        text_encoding: str,
        chunk_content_tokens: int,
        chunk_overlap: int,
        chunk_similarity_pool: str,
        chunk_aggregation: str,
        chunk_temperature: float,
        chunk_top_k: int,
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = choose_device(device_arg)
        self.fp16 = fp16
        self.text_encoding = text_encoding
        self.chunk_content_tokens = chunk_content_tokens
        self.chunk_overlap = chunk_overlap
        self.chunk_similarity_pool = chunk_similarity_pool
        self.chunk_aggregation = chunk_aggregation
        self.chunk_temperature = chunk_temperature
        self.chunk_top_k = chunk_top_k
        dtype = torch.float16 if fp16 and self.device.type == "cuda" else torch.float32
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_files_only)
        self.tokenizer = self.processor.tokenizer
        self.context_length = int(getattr(self.tokenizer, "model_max_length", 77) or 77)
        self.content_tokens_per_chunk = min(self.chunk_content_tokens, self.context_length - 2)
        if self.chunk_overlap >= self.content_tokens_per_chunk:
            raise ValueError(
                "--text-chunk-overlap must be smaller than the effective chunk content length "
                f"({self.content_tokens_per_chunk})"
            )
        self.model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()

    def _description_chunks(self, text: str) -> List[List[int]]:
        token_ids = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        if not token_ids:
            return [[]]

        step = self.content_tokens_per_chunk - self.chunk_overlap
        chunks: List[List[int]] = []
        for start in range(0, len(token_ids), step):
            chunk = token_ids[start : start + self.content_tokens_per_chunk]
            if chunk:
                chunks.append(chunk)
            if start + self.content_tokens_per_chunk >= len(token_ids):
                break
        return chunks or [[]]

    def _with_special_tokens(self, chunk: List[int]) -> List[int]:
        ids: List[int] = []
        if self.tokenizer.bos_token_id is not None:
            ids.append(int(self.tokenizer.bos_token_id))
        ids.extend(chunk)
        if self.tokenizer.eos_token_id is not None:
            ids.append(int(self.tokenizer.eos_token_id))
        return ids

    def _chunk_text_inputs(self, records: Sequence[Record]) -> Tuple[Dict[str, Any], List[int]]:
        input_rows: List[List[int]] = []
        attention_rows: List[List[int]] = []
        chunk_counts: List[int] = []
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        for record in records:
            chunks = self._description_chunks(record.description)
            chunk_counts.append(len(chunks))
            for chunk in chunks:
                ids = self._with_special_tokens(chunk)
                ids = ids[: self.context_length]
                attention = [1] * len(ids)
                padding = self.context_length - len(ids)
                if padding > 0:
                    ids = ids + [pad_id] * padding
                    attention = attention + [0] * padding
                input_rows.append(ids)
                attention_rows.append(attention)

        return (
            {
                "input_ids": self.torch.tensor(input_rows, dtype=self.torch.long, device=self.device),
                "attention_mask": self.torch.tensor(attention_rows, dtype=self.torch.long, device=self.device),
            },
            chunk_counts,
        )

    def _pool_similarity(self, similarities: Any) -> Any:
        if self.chunk_similarity_pool == "max":
            return similarities.max()
        if self.chunk_similarity_pool == "mean":
            return similarities.mean()
        top_k = min(self.chunk_top_k, int(similarities.numel()))
        return similarities.topk(top_k).values.mean()

    def _aggregate_text_features(self, chunk_features: Any, similarities: Any) -> Any:
        import torch.nn.functional as F

        if self.chunk_aggregation == "softmax":
            weights = self.torch.softmax(similarities / self.chunk_temperature, dim=0)
            return F.normalize((weights.unsqueeze(-1) * chunk_features).sum(dim=0), dim=-1)
        if self.chunk_aggregation == "topk-mean":
            top_k = min(self.chunk_top_k, int(similarities.numel()))
            indices = similarities.topk(top_k).indices
            return F.normalize(chunk_features[indices].mean(dim=0), dim=-1)
        return F.normalize(chunk_features.mean(dim=0), dim=-1)

    def _encode_text_truncated(self, records: Sequence[Record]) -> Tuple[Any, Any, List[int]]:
        import torch.nn.functional as F

        text_inputs = self.processor(
            text=[record.description for record in records],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        text_inputs = {key: value.to(self.device) for key, value in text_inputs.items()}
        text_features = self.model.get_text_features(**text_inputs)
        text_features = F.normalize(ensure_feature_tensor(text_features).float(), dim=-1)
        chunk_counts = [1 for _ in records]
        return text_features, None, chunk_counts

    def _encode_text_chunked(self, records: Sequence[Record], image_features: Any) -> Tuple[Any, Any, List[int]]:
        import torch.nn.functional as F

        text_inputs, chunk_counts = self._chunk_text_inputs(records)
        chunk_features = self.model.get_text_features(**text_inputs)
        chunk_features = F.normalize(ensure_feature_tensor(chunk_features).float(), dim=-1)

        text_features = []
        similarities = []
        cursor = 0
        for image_feature, count in zip(image_features, chunk_counts):
            current = chunk_features[cursor : cursor + count]
            cursor += count
            chunk_sims = (current * image_feature.unsqueeze(0)).sum(dim=-1)
            similarities.append(self._pool_similarity(chunk_sims))
            text_features.append(self._aggregate_text_features(current, chunk_sims))

        return self.torch.stack(text_features, dim=0), self.torch.stack(similarities, dim=0), chunk_counts

    def encode(self, records: Sequence[Record]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[SkipRecord]]:
        import torch.nn.functional as F

        loaded_records: List[Record] = []
        images: List[Any] = []
        skipped: List[SkipRecord] = []
        for record in records:
            try:
                images.append(load_rgb(record.image_path))
                loaded_records.append(record)
            except Exception as exc:
                skipped.append(SkipRecord(record.example_id, record.image_file, "image_load_error", f"{type(exc).__name__}: {exc}"))

        if not loaded_records:
            dim = int(getattr(self.model.config, "projection_dim", 0) or 0)
            return (
                np.empty((0, dim), dtype=np.float32),
                np.empty((0, dim), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                skipped,
            )

        image_inputs = self.processor(images=images, return_tensors="pt")
        image_inputs = {key: value.to(self.device) for key, value in image_inputs.items()}

        with self.torch.inference_mode():
            autocast_enabled = self.fp16 and self.device.type == "cuda"
            with self.torch.autocast(device_type=self.device.type, dtype=self.torch.float16, enabled=autocast_enabled):
                image_features = self.model.get_image_features(**image_inputs)

            image_features = F.normalize(ensure_feature_tensor(image_features).float(), dim=-1)
            with self.torch.autocast(device_type=self.device.type, dtype=self.torch.float16, enabled=autocast_enabled):
                if self.text_encoding == "truncate":
                    text_features, similarities, chunk_counts = self._encode_text_truncated(loaded_records)
                    similarities = (image_features * text_features).sum(dim=-1)
                else:
                    text_features, similarities, chunk_counts = self._encode_text_chunked(loaded_records, image_features)

        return (
            image_features.detach().cpu().numpy().astype(np.float32),
            text_features.detach().cpu().numpy().astype(np.float32),
            similarities.detach().cpu().numpy().astype(np.float32),
            np.array(chunk_counts, dtype=np.int32),
            skipped,
        )


def compute_clip_embeddings(
    records: Sequence[Record],
    args: argparse.Namespace,
    logger: logging.Logger,
) -> Tuple[List[Record], np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[SkipRecord]]:
    embedder = ClipEmbedder(
        args.clip_model,
        args.device,
        args.fp16,
        args.clip_local_files_only,
        args.text_encoding,
        args.text_chunk_content_tokens,
        args.text_chunk_overlap,
        args.text_chunk_similarity_pool,
        args.text_chunk_aggregation,
        args.text_chunk_temperature,
        args.text_chunk_top_k,
    )
    logger.info("CLIP device: %s", embedder.device)
    logger.info("Text encoding mode: %s", args.text_encoding)

    kept_records: List[Record] = []
    image_chunks: List[np.ndarray] = []
    text_chunks: List[np.ndarray] = []
    similarity_chunks: List[np.ndarray] = []
    text_chunk_count_chunks: List[np.ndarray] = []
    skipped: List[SkipRecord] = []

    total = len(records)
    for batch_idx, batch in enumerate(batched(records, args.batch_size), start=1):
        batch_image_vecs, batch_text_vecs, batch_sims, batch_text_chunk_counts, batch_skipped = embedder.encode(batch)
        skipped.extend(batch_skipped)
        skipped_ids = {item.example_id for item in batch_skipped}
        successful = [record for record in batch if record.example_id not in skipped_ids]

        if successful:
            kept_records.extend(successful)
            image_chunks.append(batch_image_vecs)
            text_chunks.append(batch_text_vecs)
            similarity_chunks.append(batch_sims)
            text_chunk_count_chunks.append(batch_text_chunk_counts)

        processed = min(batch_idx * args.batch_size, total)
        logger.info("CLIP batch %d done: %d/%d records", batch_idx, processed, total)

    if not kept_records:
        raise SystemExit("No records could be embedded.")

    return (
        kept_records,
        np.concatenate(image_chunks, axis=0),
        np.concatenate(text_chunks, axis=0),
        np.concatenate(similarity_chunks, axis=0),
        np.concatenate(text_chunk_count_chunks, axis=0),
        skipped,
    )


def save_embeddings_npz(
    path: Path,
    records: Sequence[Record],
    image_vecs: np.ndarray,
    text_vecs: np.ndarray,
    similarities: np.ndarray,
    text_chunk_counts: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        example_ids=np.array([r.example_id for r in records]),
        splits=np.array([r.split for r in records]),
        image_files=np.array([r.image_file for r in records]),
        image_paths=np.array([str(r.image_path) for r in records]),
        image_vecs=image_vecs.astype(np.float32),
        text_vecs=text_vecs.astype(np.float32),
        similarities=similarities.astype(np.float32),
        text_chunk_counts=text_chunk_counts.astype(np.int32),
    )


def l2_normalize(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def run_umap(fused_vecs: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    try:
        import umap
    except ImportError as exc:
        raise SystemExit("Missing dependency: install umap-learn in the active Python environment.") from exc

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=args.umap_n_neighbors,
        min_dist=args.umap_min_dist,
        metric=args.umap_metric,
        random_state=args.seed,
    )
    return reducer.fit_transform(fused_vecs).astype(np.float32)


def run_kmeans(points_2d: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise SystemExit("Missing dependency: install scikit-learn in the active Python environment.") from exc

    if len(points_2d) < args.k:
        raise SystemExit(f"Filtered records ({len(points_2d)}) are fewer than K ({args.k}). Lower K or threshold.")

    kmeans = KMeans(n_clusters=args.k, random_state=args.seed, n_init=args.kmeans_n_init)
    labels = kmeans.fit_predict(points_2d)
    centers = kmeans.cluster_centers_.astype(np.float32)
    distances = np.linalg.norm(points_2d - centers[labels], axis=1).astype(np.float32)
    return labels.astype(np.int32), centers, distances


def select_cluster_centers(
    records: Sequence[Record],
    labels: np.ndarray,
    distances: np.ndarray,
) -> List[int]:
    selected_indices: List[int] = []
    for cluster_id in sorted(set(labels.tolist())):
        cluster_indices = np.where(labels == cluster_id)[0]
        best_local = cluster_indices[np.argmin(distances[cluster_indices])]
        selected_indices.append(int(best_local))
    selected_indices.sort(key=lambda idx: int(labels[idx]))
    return selected_indices


def add_base_image_paths(selected_rows: Sequence[Dict[str, Any]], output_dir: Path, mode: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in selected_rows:
        out_row = dict(row)
        out_row["base_image_path"] = "" if mode == "none" else str(output_dir / "base_images" / str(row["image_file"]))
        rows.append(out_row)
    return rows


def export_selected_images(selected_rows: Sequence[Dict[str, Any]], output_dir: Path, mode: str, logger: logging.Logger) -> None:
    if mode == "none":
        return

    images_out = output_dir / "base_images"
    if images_out.exists():
        shutil.rmtree(images_out)
    images_out.mkdir(parents=True, exist_ok=True)

    for row in selected_rows:
        src = Path(row["image_path"])
        dst = images_out / row["image_file"]
        if mode == "copy":
            shutil.copy2(src, dst)
        elif mode == "hardlink":
            dst.hardlink_to(src)
        elif mode == "symlink":
            dst.symlink_to(src)
        else:
            raise ValueError(f"Unsupported image export mode: {mode}")

    logger.info("Exported %d selected images to %s via %s", len(selected_rows), images_out, mode)


def main() -> int:
    args = parse_args()
    validate_args(args)
    ensure_writable_outputs(args.output_dir, args.force)
    logger = setup_logging(args.output_dir)
    set_seed(args.seed)

    write_json(
        args.output_dir / "00_run_config.json",
        {
            "descriptions": str(args.descriptions.resolve()),
            "images_dir": str(args.images_dir.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "clip_model": args.clip_model,
            "clip_local_files_only": args.clip_local_files_only,
            "text_encoding": args.text_encoding,
            "text_chunk_content_tokens": args.text_chunk_content_tokens,
            "text_chunk_overlap": args.text_chunk_overlap,
            "text_chunk_similarity_pool": args.text_chunk_similarity_pool,
            "text_chunk_aggregation": args.text_chunk_aggregation,
            "text_chunk_temperature": args.text_chunk_temperature,
            "text_chunk_top_k": args.text_chunk_top_k,
            "batch_size": args.batch_size,
            "device": args.device,
            "fp16": args.fp16,
            "num_records": args.num_records,
            "seed": args.seed,
            "k": args.k,
            "similarity_threshold": args.similarity_threshold,
            "umap_n_neighbors": args.umap_n_neighbors,
            "umap_min_dist": args.umap_min_dist,
            "umap_metric": args.umap_metric,
            "kmeans_n_init": args.kmeans_n_init,
            "image_export": args.image_export,
            "skip_plots": args.skip_plots,
            "plots_dir": str(args.plots_dir.resolve()) if args.plots_dir else "",
            "max_thumbnails": args.max_thumbnails,
            "thumbnail_size": args.thumbnail_size,
        },
    )

    logger.info("Reading DOCCI records from %s", args.descriptions.resolve())
    records, skipped = read_docci_records(args.descriptions.resolve(), args.images_dir.resolve(), args.num_records)
    write_csv(
        args.output_dir / "01_all_records.csv",
        ["example_id", "split", "image_file", "image_path", "description"],
        record_rows(records),
    )
    write_csv(
        args.output_dir / "01_skip_records.csv",
        ["example_id", "image_file", "reason", "detail"],
        skip_rows(skipped),
    )
    logger.info("Valid manifest records: %d; skipped during manifest read: %d", len(records), len(skipped))

    if args.dry_run:
        logger.info("Dry run complete; no model was loaded and no embeddings were computed.")
        return 0

    logger.info("Loading CLIP model: %s", args.clip_model)
    embedded_records, image_vecs, text_vecs, similarities, text_chunk_counts, embedding_skips = compute_clip_embeddings(records, args, logger)
    skipped.extend(embedding_skips)
    write_csv(
        args.output_dir / "01_skip_records.csv",
        ["example_id", "image_file", "reason", "detail"],
        skip_rows(skipped),
    )
    save_embeddings_npz(
        args.output_dir / "02_clip_embeddings.npz",
        embedded_records,
        image_vecs,
        text_vecs,
        similarities,
        text_chunk_counts,
    )

    similarity_rows = []
    for record, sim, chunk_count in zip(embedded_records, similarities, text_chunk_counts):
        similarity_rows.append(
            {
                "example_id": record.example_id,
                "split": record.split,
                "image_file": record.image_file,
                "image_path": str(record.image_path),
                "clip_image_text_similarity": f"{float(sim):.8f}",
                "text_chunk_count": int(chunk_count),
                "description": record.description,
            }
        )
    write_csv(
        args.output_dir / "03_similarity_scores.csv",
        ["example_id", "split", "image_file", "image_path", "clip_image_text_similarity", "text_chunk_count", "description"],
        similarity_rows,
    )

    keep_mask = similarities >= args.similarity_threshold
    low_rows = [row for row, keep in zip(similarity_rows, keep_mask) if not keep]
    write_csv(
        args.output_dir / "03_low_similarity_records.csv",
        ["example_id", "split", "image_file", "image_path", "clip_image_text_similarity", "text_chunk_count", "description"],
        low_rows,
    )

    filtered_records = [record for record, keep in zip(embedded_records, keep_mask) if keep]
    filtered_image_vecs = image_vecs[keep_mask]
    filtered_text_vecs = text_vecs[keep_mask]
    filtered_similarities = similarities[keep_mask]
    filtered_text_chunk_counts = text_chunk_counts[keep_mask]
    logger.info(
        "Similarity filter threshold %.4f kept %d/%d records; filtered out %d",
        args.similarity_threshold,
        len(filtered_records),
        len(embedded_records),
        len(low_rows),
    )
    if len(filtered_records) < args.k:
        raise SystemExit(f"Only {len(filtered_records)} records remain after filtering; need at least K={args.k}.")

    fused_vecs = l2_normalize((filtered_image_vecs + filtered_text_vecs) / 2.0).astype(np.float32)
    filtered_rows = []
    for record, sim, chunk_count in zip(filtered_records, filtered_similarities, filtered_text_chunk_counts):
        filtered_rows.append(
            {
                "example_id": record.example_id,
                "split": record.split,
                "image_file": record.image_file,
                "image_path": str(record.image_path),
                "clip_image_text_similarity": f"{float(sim):.8f}",
                "text_chunk_count": int(chunk_count),
                "description": record.description,
            }
        )
    write_csv(
        args.output_dir / "04_filtered_records.csv",
        ["example_id", "split", "image_file", "image_path", "clip_image_text_similarity", "text_chunk_count", "description"],
        filtered_rows,
    )
    np.savez_compressed(
        args.output_dir / "04_filtered_fused_embeddings.npz",
        example_ids=np.array([r.example_id for r in filtered_records]),
        splits=np.array([r.split for r in filtered_records]),
        image_files=np.array([r.image_file for r in filtered_records]),
        image_paths=np.array([str(r.image_path) for r in filtered_records]),
        similarities=filtered_similarities.astype(np.float32),
        text_chunk_counts=filtered_text_chunk_counts.astype(np.int32),
        fused_vecs=fused_vecs,
    )

    logger.info("Running UMAP to 2D on fused embeddings")
    points_2d = run_umap(fused_vecs, args)
    umap_rows = []
    for record, sim, chunk_count, point in zip(filtered_records, filtered_similarities, filtered_text_chunk_counts, points_2d):
        umap_rows.append(
            {
                "example_id": record.example_id,
                "split": record.split,
                "image_file": record.image_file,
                "image_path": str(record.image_path),
                "clip_image_text_similarity": f"{float(sim):.8f}",
                "text_chunk_count": int(chunk_count),
                "umap_x": f"{float(point[0]):.8f}",
                "umap_y": f"{float(point[1]):.8f}",
                "description": record.description,
            }
        )
    write_csv(
        args.output_dir / "05_umap_2d.csv",
        ["example_id", "split", "image_file", "image_path", "clip_image_text_similarity", "text_chunk_count", "umap_x", "umap_y", "description"],
        umap_rows,
    )
    np.savez_compressed(
        args.output_dir / "05_umap_2d.npz",
        example_ids=np.array([r.example_id for r in filtered_records]),
        points_2d=points_2d,
    )

    logger.info("Running K-Means with K=%d", args.k)
    labels, centers, distances = run_kmeans(points_2d, args)
    cluster_rows = []
    for record, sim, chunk_count, point, label, distance in zip(
        filtered_records,
        filtered_similarities,
        filtered_text_chunk_counts,
        points_2d,
        labels,
        distances,
    ):
        cluster_rows.append(
            {
                "example_id": record.example_id,
                "split": record.split,
                "image_file": record.image_file,
                "image_path": str(record.image_path),
                "clip_image_text_similarity": f"{float(sim):.8f}",
                "text_chunk_count": int(chunk_count),
                "umap_x": f"{float(point[0]):.8f}",
                "umap_y": f"{float(point[1]):.8f}",
                "cluster_id": int(label),
                "distance_to_center": f"{float(distance):.8f}",
                "description": record.description,
            }
        )
    write_csv(
        args.output_dir / "06_kmeans_clusters.csv",
        [
            "example_id",
            "split",
            "image_file",
            "image_path",
            "clip_image_text_similarity",
            "text_chunk_count",
            "umap_x",
            "umap_y",
            "cluster_id",
            "distance_to_center",
            "description",
        ],
        cluster_rows,
    )
    np.savez_compressed(
        args.output_dir / "06_kmeans_centers.npz",
        centers=centers,
    )

    selected_indices = select_cluster_centers(filtered_records, labels, distances)
    selected_rows = add_base_image_paths([cluster_rows[idx] for idx in selected_indices], args.output_dir, args.image_export)
    write_csv(
        args.output_dir / "07_selected_base_data.csv",
        [
            "example_id",
            "split",
            "image_file",
            "image_path",
            "clip_image_text_similarity",
            "text_chunk_count",
            "umap_x",
            "umap_y",
            "cluster_id",
            "distance_to_center",
            "base_image_path",
            "description",
        ],
        selected_rows,
    )
    write_jsonl(args.output_dir / "07_selected_base_data.jsonl", selected_rows)
    export_selected_images(selected_rows, args.output_dir, args.image_export, logger)

    if not args.skip_plots:
        try:
            from visualize_intermediates import create_visualizations

            plot_paths = create_visualizations(
                output_dir=args.output_dir,
                plots_dir=args.plots_dir,
                similarity_threshold=args.similarity_threshold,
                max_thumbnails=args.max_thumbnails,
                thumbnail_size=args.thumbnail_size,
                logger=logger,
            )
            logger.info("Generated %d visualization files", len(plot_paths))
        except Exception as exc:
            logger.warning("Visualization generation failed: %s: %s", type(exc).__name__, exc)

    logger.info("Selected %d base records", len(selected_rows))
    logger.info("Output directory: %s", args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
