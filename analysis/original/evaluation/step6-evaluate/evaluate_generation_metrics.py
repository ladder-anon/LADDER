#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_EXP_ROOT = Path("external_refs/1c713314a10849fada0eb27c")
DEFAULT_STEP1_IMAGE_DIR = DEFAULT_EXP_ROOT / "step1-choicePic" / "outputs" / "base_images"
DEFAULT_STEP2_ROOT = DEFAULT_EXP_ROOT / "step2-getPrompt" / "outputs"
DEFAULT_STEP4_ROOT = DEFAULT_EXP_ROOT / "step4-samOrigin" / "outputs"
DEFAULT_STEP5_ROOT = DEFAULT_EXP_ROOT / "step5-samGenPic" / "outputs"
DEFAULT_OUTPUT_CSV = DEFAULT_EXP_ROOT / "step6-evaluate" / "outputs" / "evaluation_results.csv"

FIELDNAMES = [
    "record_id",
    "image_id",
    "encoder_model",
    "prompt_level",
    "decoder_model",
    "original_image_path",
    "generated_image_path",
    "original_instance_mask_path",
    "generated_instance_mask_path",
    "original_background_mask_path",
    "generated_background_mask_path",
    "step3_prompt_id",
    "step3_prompt_text",
    "object_prompt",
    "bg_prompt",
    "clip_I_G_global",
    "clip_T_G_global",
    "clip_T_I_global",
    "dino_I_G_global",
    "lpips_I_G_global",
    "clip_I_G_inst",
    "clip_T_G_inst",
    "clip_T_I_inst",
    "dino_I_G_inst",
    "lpips_I_G_inst",
    "clip_I_G_bg",
    "clip_T_G_bg",
    "clip_T_I_bg",
    "dino_I_G_bg",
    "lpips_I_G_bg",
    "status",
    "error",
]

OLD_FIELD_MAP = {
    "clip_i": "clip_I_G_global",
    "clip_t": "clip_T_G_global",
    "clip_p": "clip_T_I_global",
    "dino_sim": "dino_I_G_global",
    "lpips": "lpips_I_G_global",
    "prompt_text": "step3_prompt_text",
}

DECODER_ORDER = {"zimage": 0, "flux": 1, "qwen": 2, "ernie": 3}
LEVEL_ORDER = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}


@dataclass
class EvalRecord:
    row: dict[str, str]
    global_prompt: str
    object_prompt: str
    bg_prompt: str
    original_path: Path
    generated_path: Path
    original_instance_mask_path: Path
    generated_instance_mask_path: Path
    original_background_mask_path: Path
    generated_background_mask_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate generated images with CLIP, DINOv2, and LPIPS."
    )
    parser.add_argument("--step1-image-dir", type=Path, default=DEFAULT_STEP1_IMAGE_DIR)
    parser.add_argument("--step2-root", type=Path, default=DEFAULT_STEP2_ROOT)
    parser.add_argument("--step4-root", type=Path, default=DEFAULT_STEP4_ROOT)
    parser.add_argument("--step5-root", type=Path, default=DEFAULT_STEP5_ROOT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--encoder", action="append", default=None, help="Filter encoder model. Can be repeated.")
    parser.add_argument("--level", action="append", default=None, help="Filter prompt level. Can be repeated.")
    parser.add_argument("--decoder", action="append", default=None, help="Filter decoder model. Can be repeated.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-records", type=int, default=0, help="Maximum number of pending records to evaluate; 0 means no limit.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda or cpu.")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image-size", type=int, default=224, help="Resize size for DINOv2 and LPIPS.")
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--dino-model", type=str, default="facebook/dinov2-base")
    parser.add_argument(
        "--hf-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load CLIP and DINOv2 only from the local Hugging Face cache (default); pass --no-hf-local-files-only to allow downloads.",
    )
    parser.add_argument("--dino-local-files-only", action="store_true", dest="hf_local_files_only", help=argparse.SUPPRESS)
    parser.add_argument("--hf-timeout", type=int, default=20, help="Timeout in seconds for Hugging Face requests.")
    parser.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--skip-dino", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Recompute complete results.")
    parser.add_argument("--dry-run", action="store_true", help="List pending records without loading models or computing metrics.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON at {path}:{line_number}") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def read_existing_results(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    rows_by_id: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            record_id = row.get("record_id", "").strip()
            if record_id:
                normalized = {field: row.get(field, "") for field in FIELDNAMES}
                for old_field, new_field in OLD_FIELD_MAP.items():
                    if not normalized.get(new_field) and row.get(old_field):
                        normalized[new_field] = row.get(old_field, "")
                rows_by_id[record_id] = normalized
    return rows_by_id


def write_results(path: Path, rows_by_id: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(
        rows_by_id.values(),
        key=lambda row: (
            row.get("encoder_model", ""),
            LEVEL_ORDER.get(row.get("prompt_level", ""), 999),
            DECODER_ORDER.get(row.get("decoder_model", ""), 999),
            row.get("decoder_model", ""),
            row.get("image_id", ""),
        ),
    )
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in FIELDNAMES} for row in rows])
    tmp_path.replace(path)


def record_id(encoder: str, level: str, decoder: str, image_id: str) -> str:
    return f"{encoder}__{level}__{decoder}__{image_id}"


def existing_complete(row: dict[str, str], need_clip: bool, need_dino: bool, need_lpips: bool) -> bool:
    if row.get("status") != "success":
        return False
    required: list[str] = []
    if need_clip:
        required.extend(
            [
                "clip_I_G_global",
                "clip_T_G_global",
                "clip_T_I_global",
                "clip_I_G_inst",
                "clip_T_G_inst",
                "clip_T_I_inst",
                "clip_I_G_bg",
                "clip_T_G_bg",
                "clip_T_I_bg",
            ]
        )
    if need_dino:
        required.extend(["dino_I_G_global", "dino_I_G_inst", "dino_I_G_bg"])
    if need_lpips:
        required.extend(["lpips_I_G_global", "lpips_I_G_inst", "lpips_I_G_bg"])
    if any(not row.get(field) for field in required):
        return False
    return True


def resolve_original_image(image_id: str, step4_root: Path, step1_image_dir: Path) -> Path | None:
    metadata_path = step4_root / "masks" / image_id / "metadata.json"
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        image_path = metadata.get("image_path")
        if image_path and Path(str(image_path)).is_file():
            return Path(str(image_path))

    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = step1_image_dir / f"{image_id}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def metadata_by_image_id(metadata_path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(metadata_path)
    return {str(row.get("image_id")): row for row in rows if row.get("image_id")}


def caption_prompt_by_image_id(caption_path: Path, cache: dict[Path, dict[str, str]]) -> dict[str, str]:
    caption_path = caption_path.resolve()
    if caption_path not in cache:
        prompts: dict[str, str] = {}
        for row in read_jsonl(caption_path):
            image_id = str(row.get("example_id") or row.get("image_id") or "").strip()
            bg_prompt = str(row.get("bgPrompt") or "").strip()
            if image_id and bg_prompt:
                prompts[image_id] = bg_prompt
        cache[caption_path] = prompts
    return cache[caption_path]


def bg_prompt_from_step2(
    image_id: str,
    preferred_caption_path: Path | None,
    step2_root: Path,
    cache: dict[Path, dict[str, str]],
) -> str:
    if preferred_caption_path is not None:
        prompt = caption_prompt_by_image_id(preferred_caption_path, cache).get(image_id, "")
        if prompt:
            return prompt
    for caption_path in sorted(step2_root.glob("*/captions.jsonl")):
        if preferred_caption_path is not None and caption_path.resolve() == preferred_caption_path.resolve():
            continue
        prompt = caption_prompt_by_image_id(caption_path, cache).get(image_id, "")
        if prompt:
            return prompt
    return ""


def resolve_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_file() else None


def original_mask_paths(image_id: str, step4_root: Path) -> tuple[Path | None, Path | None]:
    mask_dir = step4_root / "masks" / image_id
    instance_path = mask_dir / "instance.png"
    background_path = mask_dir / "background.png"
    if instance_path.is_file() and background_path.is_file():
        return instance_path, background_path

    metadata_path = mask_dir / "metadata.json"
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        return resolve_path(metadata.get("instance_mask_path")), resolve_path(metadata.get("background_mask_path"))
    return None, None


def generated_mask_paths(success: dict[str, Any], metadata: dict[str, Any]) -> tuple[Path | None, Path | None]:
    instance_path = resolve_path(metadata.get("instance_mask_path")) or resolve_path(success.get("instance_mask_path"))
    background_path = resolve_path(metadata.get("background_mask_path")) or resolve_path(success.get("background_mask_path"))
    return instance_path, background_path


def join_prompt_values(values: Any) -> str:
    if isinstance(values, list):
        return ". ".join(str(value).strip().rstrip(".") for value in values if str(value).strip())
    return str(values or "").strip()


def discover_step5_records(
    step5_root: Path,
    step2_root: Path,
    step4_root: Path,
    step1_image_dir: Path,
    encoders: set[str] | None,
    levels: set[str] | None,
    decoders: set[str] | None,
) -> list[EvalRecord]:
    records: list[EvalRecord] = []
    bg_prompt_cache: dict[Path, dict[str, str]] = {}
    for success_path in sorted(step5_root.glob("*/*/*/success.jsonl")):
        rel = success_path.relative_to(step5_root)
        encoder, level, decoder = rel.parts[:3]
        if encoders is not None and encoder not in encoders:
            continue
        if levels is not None and level not in levels:
            continue
        if decoders is not None and decoder not in decoders:
            continue

        metadata_rows = metadata_by_image_id(success_path.parent / "metadata.jsonl")
        for success in read_jsonl(success_path):
            if str(success.get("status", "success")) != "success":
                continue
            image_id = str(success.get("image_id", "")).strip()
            if not image_id:
                continue

            generated_path = Path(str(success.get("generated_image_path", "")))
            if not generated_path.is_file():
                continue
            original_path = resolve_original_image(image_id, step4_root, step1_image_dir)
            if original_path is None or not original_path.is_file():
                continue

            metadata = metadata_rows.get(image_id, {})
            prompt_text = str(metadata.get("step3_prompt_text") or "").strip()
            prompt_id = str(metadata.get("step3_prompt_id") or "")
            if not prompt_text:
                prompt_text = str(success.get("prompt_text") or "").strip()

            object_prompt = str(metadata.get("grounding_prompt") or "").strip()
            if not object_prompt:
                object_prompt = join_prompt_values(metadata.get("objects"))

            source_caption_path = resolve_path(metadata.get("source_caption_path"))
            bg_prompt = bg_prompt_from_step2(image_id, source_caption_path, step2_root, bg_prompt_cache)

            original_instance_mask_path, original_background_mask_path = original_mask_paths(image_id, step4_root)
            generated_instance_mask_path, generated_background_mask_path = generated_mask_paths(success, metadata)
            if not all(
                [
                    original_instance_mask_path,
                    original_background_mask_path,
                    generated_instance_mask_path,
                    generated_background_mask_path,
                ]
            ):
                continue

            row = {
                "record_id": record_id(encoder, level, decoder, image_id),
                "image_id": image_id,
                "encoder_model": encoder,
                "prompt_level": level,
                "decoder_model": decoder,
                "original_image_path": str(original_path),
                "generated_image_path": str(generated_path),
                "original_instance_mask_path": str(original_instance_mask_path),
                "generated_instance_mask_path": str(generated_instance_mask_path),
                "original_background_mask_path": str(original_background_mask_path),
                "generated_background_mask_path": str(generated_background_mask_path),
                "step3_prompt_id": prompt_id,
                "step3_prompt_text": prompt_text,
                "object_prompt": object_prompt,
                "bg_prompt": bg_prompt,
                "clip_I_G_global": "",
                "clip_T_G_global": "",
                "clip_T_I_global": "",
                "dino_I_G_global": "",
                "lpips_I_G_global": "",
                "clip_I_G_inst": "",
                "clip_T_G_inst": "",
                "clip_T_I_inst": "",
                "dino_I_G_inst": "",
                "lpips_I_G_inst": "",
                "clip_I_G_bg": "",
                "clip_T_G_bg": "",
                "clip_T_I_bg": "",
                "dino_I_G_bg": "",
                "lpips_I_G_bg": "",
                "status": "",
                "error": "",
            }
            records.append(
                EvalRecord(
                    row=row,
                    global_prompt=prompt_text,
                    object_prompt=object_prompt,
                    bg_prompt=bg_prompt,
                    original_path=original_path,
                    generated_path=generated_path,
                    original_instance_mask_path=original_instance_mask_path,
                    generated_instance_mask_path=generated_instance_mask_path,
                    original_background_mask_path=original_background_mask_path,
                    generated_background_mask_path=generated_background_mask_path,
                )
            )
    return records


def batched(items: list[EvalRecord], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_rgb(path: Path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def load_masked_rgb(image_path: Path, mask_path: Path):
    from PIL import Image

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
    with Image.open(mask_path) as mask_image:
        mask = mask_image.convert("L")
    if mask.size != rgb.size:
        mask = mask.resize(rgb.size, Image.Resampling.NEAREST)
    empty = Image.new("RGB", rgb.size, (0, 0, 0))
    return Image.composite(rgb, empty, mask)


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


class ClipMetric:
    def __init__(self, model_name: str, device_arg: str, fp16: bool, local_files_only: bool, hf_timeout: int) -> None:
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", str(hf_timeout))
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", str(hf_timeout))
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        if local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = choose_device(device_arg)
        self.fp16 = fp16
        dtype = torch.float16 if fp16 and self.device.type == "cuda" else torch.float32
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()

    def compute(self, prompts: list[str], originals: list[Any], generated: list[Any]) -> tuple[list[float], list[float], list[float]]:
        import torch.nn.functional as F

        original_inputs = self.processor(images=originals, return_tensors="pt")
        generated_inputs = self.processor(images=generated, return_tensors="pt")
        text_inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        original_inputs = {key: value.to(self.device) for key, value in original_inputs.items()}
        generated_inputs = {key: value.to(self.device) for key, value in generated_inputs.items()}
        text_inputs = {key: value.to(self.device) for key, value in text_inputs.items()}

        with self.torch.inference_mode():
            autocast_enabled = self.fp16 and self.device.type == "cuda"
            with self.torch.autocast(device_type=self.device.type, dtype=self.torch.float16, enabled=autocast_enabled):
                original_features = self.model.get_image_features(**original_inputs)
                generated_features = self.model.get_image_features(**generated_inputs)
                text_features = self.model.get_text_features(**text_inputs)

            original_features = F.normalize(ensure_feature_tensor(original_features).float(), dim=-1)
            generated_features = F.normalize(ensure_feature_tensor(generated_features).float(), dim=-1)
            text_features = F.normalize(ensure_feature_tensor(text_features).float(), dim=-1)
            clip_i = (original_features * generated_features).sum(dim=-1)
            clip_t = (text_features * generated_features).sum(dim=-1)
            clip_p = (original_features * text_features).sum(dim=-1)

        return clip_i.detach().cpu().tolist(), clip_t.detach().cpu().tolist(), clip_p.detach().cpu().tolist()


class DinoMetric:
    def __init__(
        self,
        model_name: str,
        device_arg: str,
        fp16: bool,
        image_size: int,
        local_files_only: bool,
        hf_timeout: int,
    ) -> None:
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", str(hf_timeout))
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", str(hf_timeout))
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        if local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = choose_device(device_arg)
        self.fp16 = fp16
        self.image_size = image_size
        dtype = torch.float16 if fp16 and self.device.type == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()

    def compute(self, originals: list[Any], generated: list[Any]) -> list[float]:
        import torch.nn.functional as F

        originals = [image.resize((self.image_size, self.image_size)) for image in originals]
        generated = [image.resize((self.image_size, self.image_size)) for image in generated]
        original_inputs = self.processor(images=originals, return_tensors="pt")
        generated_inputs = self.processor(images=generated, return_tensors="pt")
        original_inputs = {key: value.to(self.device) for key, value in original_inputs.items()}
        generated_inputs = {key: value.to(self.device) for key, value in generated_inputs.items()}

        with self.torch.inference_mode():
            autocast_enabled = self.fp16 and self.device.type == "cuda"
            with self.torch.autocast(device_type=self.device.type, dtype=self.torch.float16, enabled=autocast_enabled):
                original_output = self.model(**original_inputs)
                generated_output = self.model(**generated_inputs)

            original_features = F.normalize(ensure_feature_tensor(original_output).float(), dim=-1)
            generated_features = F.normalize(ensure_feature_tensor(generated_output).float(), dim=-1)
            scores = (original_features * generated_features).sum(dim=-1)

        return scores.detach().cpu().tolist()


class LpipsMetric:
    def __init__(self, net: str, device_arg: str, image_size: int) -> None:
        import lpips
        import torch

        self.torch = torch
        self.device = choose_device(device_arg)
        self.image_size = image_size
        self.model = lpips.LPIPS(net=net)
        self.model.to(self.device)
        self.model.eval()

    def _to_tensor(self, image: Any):
        import numpy as np

        image = image.resize((self.image_size, self.image_size))
        arr = np.asarray(image).astype("float32") / 127.5 - 1.0
        tensor = self.torch.from_numpy(arr).permute(2, 0, 1)
        return tensor

    def compute(self, originals: list[Any], generated: list[Any]) -> list[float]:
        original_batch = self.torch.stack([self._to_tensor(image) for image in originals]).to(self.device)
        generated_batch = self.torch.stack([self._to_tensor(image) for image in generated]).to(self.device)
        with self.torch.inference_mode():
            scores = self.model(original_batch, generated_batch)
        return scores.detach().flatten().cpu().tolist()


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be > 0")
    if args.num_records < 0:
        raise SystemExit("--num-records must be >= 0")
    if args.image_size <= 0:
        raise SystemExit("--image-size must be > 0")

    encoders = set(args.encoder) if args.encoder else None
    levels = set(args.level) if args.level else None
    decoders = set(args.decoder) if args.decoder else None
    need_clip = not args.skip_clip
    need_dino = not args.skip_dino
    need_lpips = not args.skip_lpips

    candidates = discover_step5_records(
        step5_root=args.step5_root.resolve(),
        step2_root=args.step2_root.resolve(),
        step4_root=args.step4_root.resolve(),
        step1_image_dir=args.step1_image_dir.resolve(),
        encoders=encoders,
        levels=levels,
        decoders=decoders,
    )
    existing_results = read_existing_results(args.output_csv.resolve())

    todo: list[EvalRecord] = []
    for candidate in candidates:
        record = candidate.row
        existing = existing_results.get(record["record_id"])
        if existing and not args.overwrite and existing_complete(existing, need_clip, need_dino, need_lpips):
            continue
        if existing and not args.overwrite:
            for field in FIELDNAMES:
                if existing.get(field):
                    record[field] = existing[field]
        existing_results[record["record_id"]] = record
        todo.append(candidate)

    if args.num_records:
        todo = todo[: args.num_records]

    write_results(args.output_csv.resolve(), existing_results)

    print("=== Step6 Global/Instance/Background Evaluation Start ===")
    print(f"Step5 root     : {args.step5_root.resolve()}")
    print(f"Step2 root     : {args.step2_root.resolve()}")
    print(f"Step4 root     : {args.step4_root.resolve()}")
    print(f"Step1 image dir: {args.step1_image_dir.resolve()}")
    print(f"Output CSV     : {args.output_csv.resolve()}")
    print(f"Candidates     : {len(candidates)}")
    print(f"To evaluate    : {len(todo)}")
    print(f"Batch size     : {args.batch_size}")
    print(f"Image size     : {args.image_size}")
    print(f"Metrics        : clip={need_clip}, dino={need_dino}, lpips={need_lpips}")
    print("Regions        : global, inst, bg")

    if args.dry_run:
        print("Dry run enabled; no models were loaded and no metrics were computed.")
        return 0

    clip_metric: ClipMetric | None = None
    dino_metric: DinoMetric | None = None
    lpips_metric: LpipsMetric | None = None

    if need_clip:
        print(f"Loading CLIP model: {args.clip_model} (local_files_only={args.hf_local_files_only})")
        clip_metric = ClipMetric(args.clip_model, args.device, args.fp16, args.hf_local_files_only, args.hf_timeout)
    if need_dino:
        print(f"Loading DINOv2 model: {args.dino_model} (local_files_only={args.hf_local_files_only})")
        dino_metric = DinoMetric(
            args.dino_model,
            args.device,
            args.fp16,
            args.image_size,
            args.hf_local_files_only,
            args.hf_timeout,
        )
    if need_lpips:
        print(f"Loading LPIPS model: {args.lpips_net}")
        lpips_metric = LpipsMetric(args.lpips_net, args.device, args.image_size)

    processed = 0
    failed = 0
    for batch_idx, batch in enumerate(batched(todo, args.batch_size), start=1):
        try:
            originals_global = [load_rgb(item.original_path) for item in batch]
            generated_global = [load_rgb(item.generated_path) for item in batch]
            originals_inst = [load_masked_rgb(item.original_path, item.original_instance_mask_path) for item in batch]
            generated_inst = [load_masked_rgb(item.generated_path, item.generated_instance_mask_path) for item in batch]
            originals_bg = [load_masked_rgb(item.original_path, item.original_background_mask_path) for item in batch]
            generated_bg = [load_masked_rgb(item.generated_path, item.generated_background_mask_path) for item in batch]
            global_prompts = [item.global_prompt or "generated image" for item in batch]
            object_prompts = [item.object_prompt or "object" for item in batch]
            bg_prompts = [item.bg_prompt or "background scene" for item in batch]

            if clip_metric is not None:
                clip_i, clip_t, clip_p = clip_metric.compute(global_prompts, originals_global, generated_global)
                for item, score_i, score_t, score_p in zip(batch, clip_i, clip_t, clip_p):
                    item.row["clip_I_G_global"] = f"{score_i:.8f}"
                    item.row["clip_T_G_global"] = f"{score_t:.8f}"
                    item.row["clip_T_I_global"] = f"{score_p:.8f}"

                clip_i, clip_t, clip_p = clip_metric.compute(object_prompts, originals_inst, generated_inst)
                for item, score_i, score_t, score_p in zip(batch, clip_i, clip_t, clip_p):
                    item.row["clip_I_G_inst"] = f"{score_i:.8f}"
                    item.row["clip_T_G_inst"] = f"{score_t:.8f}"
                    item.row["clip_T_I_inst"] = f"{score_p:.8f}"

                clip_i, clip_t, clip_p = clip_metric.compute(bg_prompts, originals_bg, generated_bg)
                for item, score_i, score_t, score_p in zip(batch, clip_i, clip_t, clip_p):
                    item.row["clip_I_G_bg"] = f"{score_i:.8f}"
                    item.row["clip_T_G_bg"] = f"{score_t:.8f}"
                    item.row["clip_T_I_bg"] = f"{score_p:.8f}"

            if dino_metric is not None:
                dino_scores = dino_metric.compute(originals_global, generated_global)
                for item, score in zip(batch, dino_scores):
                    item.row["dino_I_G_global"] = f"{score:.8f}"
                dino_scores = dino_metric.compute(originals_inst, generated_inst)
                for item, score in zip(batch, dino_scores):
                    item.row["dino_I_G_inst"] = f"{score:.8f}"
                dino_scores = dino_metric.compute(originals_bg, generated_bg)
                for item, score in zip(batch, dino_scores):
                    item.row["dino_I_G_bg"] = f"{score:.8f}"

            if lpips_metric is not None:
                lpips_scores = lpips_metric.compute(originals_global, generated_global)
                for item, score in zip(batch, lpips_scores):
                    item.row["lpips_I_G_global"] = f"{score:.8f}"
                lpips_scores = lpips_metric.compute(originals_inst, generated_inst)
                for item, score in zip(batch, lpips_scores):
                    item.row["lpips_I_G_inst"] = f"{score:.8f}"
                lpips_scores = lpips_metric.compute(originals_bg, generated_bg)
                for item, score in zip(batch, lpips_scores):
                    item.row["lpips_I_G_bg"] = f"{score:.8f}"

            for item in batch:
                item.row["status"] = "success"
                item.row["error"] = ""
                existing_results[item.row["record_id"]] = item.row
            write_results(args.output_csv.resolve(), existing_results)
            processed += len(batch)
            print(f"[batch {batch_idx}] OK {processed}/{len(todo)}")
        except Exception as exc:
            failed += len(batch)
            error = f"{type(exc).__name__}: {exc}"
            for item in batch:
                item.row["status"] = "failed"
                item.row["error"] = error
                existing_results[item.row["record_id"]] = item.row
            write_results(args.output_csv.resolve(), existing_results)
            print(f"[batch {batch_idx}] FAIL {error}")

    print("=== Step6 Global/Instance/Background Evaluation Finished ===")
    print(f"Processed : {processed}")
    print(f"Failed    : {failed}")
    print(f"Output    : {args.output_csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
