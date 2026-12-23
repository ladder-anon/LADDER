#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_GROUNDINGDINO_REPO = Path("external_refs/4658dcdb30f47944360d1865")
DEFAULT_GROUNDINGDINO_PACKAGE = DEFAULT_GROUNDINGDINO_REPO / "groundingdino"

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_convert, nms

from segment_anything import SamPredictor, sam_model_registry


DEFAULT_STEP2_ROOT = Path("external_refs/fd6435994cedb3f2872b0bd9")
DEFAULT_IMAGE_DIR = Path("external_refs/fb1f8bff88e874e4f5fc3e5b")
DEFAULT_OUTPUT_DIR = Path("external_refs/0cd2a445f415524648ec9112")
DEFAULT_GROUNDINGDINO_CONFIG = DEFAULT_GROUNDINGDINO_PACKAGE / "config" / "GroundingDINO_SwinT_OGC.py"
DEFAULT_GROUNDINGDINO_CHECKPOINT = DEFAULT_GROUNDINGDINO_REPO / "weights" / "groundingdino_swint_ogc.pth"
DEFAULT_SAM_CHECKPOINT = DEFAULT_GROUNDINGDINO_REPO / "weights" / "sam_vit_h_4b8939.pth"
DEFAULT_GDINO_MODEL = "IDEA-Research/grounding-dino-base"

DEFAULT_CAPTION_SOURCES = (
    "internvl__chat__internvl",
    "openai__responses__gpt-5.4-mini",
    "doubao__chat__doubao-seed-2-0-mini-260428",
    "qwen-vl__chat__qwen-vl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vote OBJECTS from step2 captions and run GroundingDINO + SAM."
    )
    parser.add_argument("--step2-root", type=Path, default=DEFAULT_STEP2_ROOT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--caption-source",
        action="append",
        default=None,
        help=(
            "Step2 output subdir name. Can be repeated. "
            "Default: the four full encoder outputs used by step3."
        ),
    )
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-threshold", type=float, default=0.80)
    parser.add_argument("--max-objects-per-image", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--groundingdino-repo",
        type=Path,
        default=DEFAULT_GROUNDINGDINO_REPO,
        help=(
            "Legacy local GroundingDINO repo path. Kept for compatibility; "
            "the default detector follows date0522/step4 and uses --gdino-model."
        ),
    )
    parser.add_argument(
        "--gdino-model",
        type=str,
        default=DEFAULT_GDINO_MODEL,
        help="HuggingFace GroundingDINO model id or local model directory.",
    )
    parser.add_argument(
        "--groundingdino-config",
        default=DEFAULT_GROUNDINGDINO_CONFIG,
        type=Path,
        help="Legacy local GroundingDINO config path. Not used by the default HuggingFace detector.",
    )
    parser.add_argument(
        "--groundingdino-checkpoint",
        default=DEFAULT_GROUNDINGDINO_CHECKPOINT,
        type=Path,
        help="Legacy local GroundingDINO checkpoint path. Not used by the default HuggingFace detector.",
    )
    parser.add_argument(
        "--sam-type",
        default="vit_h",
        choices=("vit_h", "vit_l", "vit_b"),
        help="SAM model type matching the checkpoint.",
    )
    parser.add_argument(
        "--sam-checkpoint",
        default=DEFAULT_SAM_CHECKPOINT,
        type=Path,
        help="Path to SAM checkpoint, e.g. sam_vit_h_4b8939.pth.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images whose metadata.json already exists.",
    )
    return parser.parse_args()


def normalize_object_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"['\"`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = []
    for word in text.split():
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return " ".join(words)


def sanitize_filename(value: Any) -> str:
    text = normalize_object_name(value)
    text = re.sub(r"[^a-z0-9._-]+", "_", text)
    text = text.strip("._-")
    return text or "object"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"JSONL not found: {path}")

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


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def record_id(row: dict[str, Any]) -> str:
    value = row.get("example_id") or row.get("image_id")
    if value:
        return str(value)
    image_file = row.get("image_file")
    if image_file:
        return Path(str(image_file)).stem
    image_path = row.get("image_path")
    if image_path:
        return Path(str(image_path)).stem
    raise ValueError(f"Cannot determine record id from row keys: {sorted(row)}")


def image_file_for_row(row: dict[str, Any], rid: str) -> str:
    image_file = row.get("image_file")
    if image_file:
        return str(image_file)
    image_path = row.get("image_path")
    if image_path:
        return Path(str(image_path)).name
    return f"{rid}.jpg"


def load_caption_tables(step2_root: Path, sources: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    tables: dict[str, dict[str, dict[str, Any]]] = {}
    for source in sources:
        path = step2_root / source / "captions.jsonl"
        rows = read_jsonl(path)
        table: dict[str, dict[str, Any]] = {}
        for row in rows:
            table[record_id(row)] = row
        tables[source] = table
        print(f"[captions] {source}: {len(table)} rows")
    return tables


def choose_display_name(raw_names: list[str]) -> str:
    candidates = [str(x).strip() for x in raw_names if str(x).strip()]
    if not candidates:
        return ""
    candidates.sort(key=lambda x: (len(x.split()), len(x), x.lower()))
    return candidates[0]


def vote_objects_for_record(
    rid: str,
    tables: dict[str, dict[str, dict[str, Any]]],
    min_votes: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    counts: Counter[str] = Counter()
    raw_names_by_norm: dict[str, list[str]] = defaultdict(list)
    voters_by_norm: dict[str, list[str]] = defaultdict(list)
    first_row: dict[str, Any] | None = None

    for source, table in tables.items():
        row = table.get(rid)
        if row is None:
            continue
        if first_row is None:
            first_row = row

        objects = row.get("OBJECTS") or row.get("objects") or []
        if not isinstance(objects, list):
            continue

        source_seen: set[str] = set()
        for raw_obj in objects:
            norm = normalize_object_name(raw_obj)
            if not norm or norm in source_seen:
                continue
            source_seen.add(norm)
            counts[norm] += 1
            raw_names_by_norm[norm].append(str(raw_obj))
            voters_by_norm[norm].append(source)

    voted: list[dict[str, Any]] = []
    for norm, count in counts.most_common():
        if count < min_votes:
            continue
        display = choose_display_name(raw_names_by_norm[norm]) or norm
        voted.append(
            {
                "object": display,
                "normalized_object": norm,
                "votes": count,
                "voters": voters_by_norm[norm],
                "raw_variants": sorted(set(raw_names_by_norm[norm])),
            }
        )

    return voted, first_row


def build_grounding_prompt(voted_objects: list[dict[str, Any]], max_objects: int) -> str:
    objects = [item["object"] for item in voted_objects[:max_objects]]
    return ". ".join(objects) + "." if objects else ""


def load_models(args: argparse.Namespace):
    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {args.sam_checkpoint}")

    print("[model] loading GroundingDINO")
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    torch_device = torch.device(args.device)
    dtype = torch.float16 if torch_device.type == "cuda" else torch.float32
    dino_processor = AutoProcessor.from_pretrained(args.gdino_model)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_model, torch_dtype=dtype)
    dino_model.to(torch_device)
    dino_model.eval()

    print("[model] loading SAM")
    sam = sam_model_registry[args.sam_type](checkpoint=str(args.sam_checkpoint))
    sam.to(device=args.device)
    sam_predictor = SamPredictor(sam)

    return {"processor": dino_processor, "model": dino_model}, sam_predictor


def boxes_cxcywh_norm_to_xyxy_pixels(boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)

    boxes_xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")
    scale = torch.tensor([width, height, width, height], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
    boxes_xyxy = boxes_xyxy * scale
    boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2].clamp(0, width - 1)
    boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2].clamp(0, height - 1)
    return boxes_xyxy


def filter_boxes_with_nms(
    boxes_xyxy: torch.Tensor,
    logits: torch.Tensor,
    phrases: list[str],
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.reshape(0, 4), logits.reshape(0), []

    keep = nms(boxes_xyxy, logits, threshold)
    return boxes_xyxy[keep], logits[keep], [phrases[i] for i in keep.tolist()]


def run_groundingdino(
    image_path: Path,
    prompt: str,
    dino,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, list[str]]:
    image = Image.open(image_path).convert("RGB")
    image_source = np.array(image)
    processor = dino["processor"]
    model = dino["model"]
    torch_device = torch.device(device)

    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = inputs.to(torch_device) if hasattr(inputs, "to") else {
        key: value.to(torch_device) if hasattr(value, "to") else value for key, value in inputs.items()
    }

    with torch.inference_mode():
        autocast_enabled = torch_device.type == "cuda"
        with torch.autocast(device_type=torch_device.type, dtype=torch.float16, enabled=autocast_enabled):
            outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]], device=torch_device)
    input_ids = getattr(inputs, "input_ids", None)
    post_process = processor.post_process_grounded_object_detection
    attempts = []
    if input_ids is not None:
        attempts.append(
            lambda: post_process(
                outputs,
                input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=target_sizes,
            )
        )
        attempts.append(
            lambda: post_process(
                outputs,
                input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=target_sizes,
            )
        )
    attempts.append(
        lambda: post_process(
            outputs,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )
    )
    attempts.append(
        lambda: post_process(
            outputs,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )
    )

    last_error: Exception | None = None
    results = None
    for attempt in attempts:
        try:
            results = attempt()
            break
        except Exception as exc:
            last_error = exc
    if results is None:
        raise RuntimeError(f"GroundingDINO post-processing failed: {type(last_error).__name__}: {last_error}")

    result = results[0]
    boxes_xyxy = result.get("boxes", torch.empty((0, 4), device=torch_device)).detach().to(torch_device)
    logits = result.get("scores", torch.empty((0,), device=torch_device)).detach().to(torch_device)
    raw_labels = result.get("text_labels", result.get("labels", []))
    phrases = [str(label) for label in raw_labels]

    boxes_xyxy, logits, phrases = filter_boxes_with_nms(
        boxes_xyxy=boxes_xyxy,
        logits=logits,
        phrases=phrases,
        threshold=nms_threshold,
    )
    return image_source, boxes_xyxy, logits, phrases


def run_sam(
    image_rgb: np.ndarray,
    boxes_xyxy: torch.Tensor,
    sam_predictor: SamPredictor,
    device: str,
) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    if boxes_xyxy.numel() == 0:
        return np.zeros((0, height, width), dtype=bool)

    sam_predictor.set_image(image_rgb)
    transformed_boxes = sam_predictor.transform.apply_boxes_torch(
        boxes_xyxy.to(device),
        image_rgb.shape[:2],
    )

    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )

    return masks[:, 0].detach().cpu().numpy().astype(bool)


def make_overlay(image_rgb: np.ndarray, masks: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = image_rgb.copy()
    if masks.size == 0:
        return overlay

    rng = np.random.default_rng(12345)
    for mask in masks:
        color = rng.integers(40, 230, size=3, dtype=np.uint8)
        colored = np.zeros_like(overlay)
        colored[:, :] = color
        overlay = np.where(
            mask[..., None],
            (overlay * (1 - alpha) + colored * alpha).astype(np.uint8),
            overlay,
        )
    return overlay


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def process_one(
    rid: str,
    row: dict[str, Any],
    voted_objects: list[dict[str, Any]],
    args: argparse.Namespace,
    dino_model,
    sam_predictor: SamPredictor,
) -> dict[str, Any]:
    image_file = image_file_for_row(row, rid)
    image_path = args.image_dir / image_file
    if not image_path.exists():
        candidate = Path(str(row.get("image_path", "")))
        if candidate.exists():
            image_path = candidate
        else:
            raise FileNotFoundError(f"Image not found for {rid}: {args.image_dir / image_file}")

    prompt = build_grounding_prompt(voted_objects, args.max_objects_per_image)
    out_dir = args.output_dir / "masks" / rid
    metadata_path = out_dir / "metadata.json"

    if args.skip_existing and metadata_path.exists():
        return {"example_id": rid, "status": "skipped", "metadata_path": str(metadata_path)}

    if not prompt:
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        height, width = image_rgb.shape[:2]
        masks = np.zeros((0, height, width), dtype=bool)
        boxes_xyxy = torch.empty((0, 4))
        logits = torch.empty((0,))
        phrases: list[str] = []
    else:
        image_rgb, boxes_xyxy, logits, phrases = run_groundingdino(
            image_path=image_path,
            prompt=prompt,
            dino=dino_model,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_threshold,
            device=args.device,
        )
        masks = run_sam(
            image_rgb=image_rgb,
            boxes_xyxy=boxes_xyxy,
            sam_predictor=sam_predictor,
            device=args.device,
        )

    height, width = image_rgb.shape[:2]
    instance_union = masks.any(axis=0) if masks.size else np.zeros((height, width), dtype=bool)
    background = ~instance_union

    out_dir.mkdir(parents=True, exist_ok=True)
    save_mask(out_dir / "instance.png", instance_union)
    save_mask(out_dir / "background.png", background)

    instance_dir = out_dir / "instances"
    instance_dir.mkdir(parents=True, exist_ok=True)
    for i, mask in enumerate(masks):
        phrase = phrases[i] if i < len(phrases) else "object"
        save_mask(instance_dir / f"{i:03d}_{sanitize_filename(phrase)}.png", mask)

    overlay = make_overlay(image_rgb, masks)
    Image.fromarray(overlay).save(out_dir / "overlay.jpg", quality=95)

    detections = []
    boxes_list = boxes_xyxy.detach().cpu().numpy().tolist() if boxes_xyxy.numel() else []
    scores_list = logits.detach().cpu().numpy().tolist() if logits.numel() else []
    for i, box in enumerate(boxes_list):
        phrase = phrases[i] if i < len(phrases) else "object"
        detections.append(
            {
                "index": i,
                "phrase": phrase,
                "score": float(scores_list[i]) if i < len(scores_list) else None,
                "box_xyxy": [float(x) for x in box],
                "mask_path": str(instance_dir / f"{i:03d}_{sanitize_filename(phrase)}.png"),
            }
        )

    metadata = {
        "example_id": rid,
        "image_file": image_file,
        "image_path": str(image_path),
        "prompt": prompt,
        "voted_objects": voted_objects,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "nms_threshold": args.nms_threshold,
        "image_size": {"width": width, "height": height},
        "num_detections": len(detections),
        "detections": detections,
        "instance_mask_path": str(out_dir / "instance.png"),
        "background_mask_path": str(out_dir / "background.png"),
        "overlay_path": str(out_dir / "overlay.jpg"),
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return {
        "example_id": rid,
        "image_file": image_file,
        "prompt": prompt,
        "num_voted_objects": len(voted_objects),
        "num_detections": len(detections),
        "metadata_path": str(metadata_path),
    }


def main() -> int:
    args = parse_args()
    sources = args.caption_source or list(DEFAULT_CAPTION_SOURCES)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vote_log = args.output_dir / "object_votes.jsonl"
    success_log = args.output_dir / "success.jsonl"
    failed_log = args.output_dir / "failed.jsonl"

    print(f"[config] sources: {sources}")
    print(f"[config] image_dir: {args.image_dir}")
    print(f"[config] output_dir: {args.output_dir}")
    print(f"[config] device: {args.device}")

    tables = load_caption_tables(args.step2_root, sources)
    common_ids = set.intersection(*(set(table.keys()) for table in tables.values()))
    ordered_ids = sorted(common_ids)

    if args.limit is not None:
        ordered_ids = ordered_ids[: args.limit]

    print(f"[data] common records: {len(common_ids)}")
    print(f"[data] records to process: {len(ordered_ids)}")

    dino_model, sam_predictor = load_models(args)

    for idx, rid in enumerate(ordered_ids, start=1):
        try:
            voted_objects, row = vote_objects_for_record(rid, tables, min_votes=args.min_votes)
            if row is None:
                raise RuntimeError(f"No caption row found for {rid}")

            vote_record = {
                "example_id": rid,
                "image_file": image_file_for_row(row, rid),
                "min_votes": args.min_votes,
                "voted_objects": voted_objects,
                "prompt": build_grounding_prompt(voted_objects, args.max_objects_per_image),
            }
            append_jsonl(vote_log, vote_record)

            result = process_one(
                rid=rid,
                row=row,
                voted_objects=voted_objects,
                args=args,
                dino_model=dino_model,
                sam_predictor=sam_predictor,
            )
            result["status"] = "success"
            append_jsonl(success_log, result)
            print(f"[{idx}/{len(ordered_ids)}] ok {rid}: detections={result.get('num_detections')}")

        except Exception as exc:
            error = {
                "example_id": rid,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            append_jsonl(failed_log, error)
            print(f"[{idx}/{len(ordered_ids)}] failed {rid}: {type(exc).__name__}: {exc}")

    print("[done]")
    print(f"[done] votes: {vote_log}")
    print(f"[done] success: {success_log}")
    print(f"[done] failed: {failed_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
