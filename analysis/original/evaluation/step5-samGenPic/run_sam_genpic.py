#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import traceback
from pathlib import Path
from typing import Any


DEFAULT_EXP_ROOT = Path("external_refs/1c713314a10849fada0eb27c")
DEFAULT_STEP2_ROOT = DEFAULT_EXP_ROOT / "step2-getPrompt" / "outputs"
DEFAULT_STEP3_ROOT = DEFAULT_EXP_ROOT / "step3-generate" / "outputs"
DEFAULT_OUTPUT_DIR = DEFAULT_EXP_ROOT / "step5-samGenPic" / "outputs"
DEFAULT_GROUNDINGDINO_REPO = Path("external_refs/4658dcdb30f47944360d1865")
DEFAULT_SAM_CHECKPOINT = DEFAULT_GROUNDINGDINO_REPO / "weights" / "sam_vit_h_4b8939.pth"
DEFAULT_GDINO_MODEL = "IDEA-Research/grounding-dino-base"


def default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GroundingDINO + SAM on step3 generated images using step2 OBJECTS."
    )
    parser.add_argument("--step2-root", type=Path, default=DEFAULT_STEP2_ROOT)
    parser.add_argument("--step3-root", type=Path, default=DEFAULT_STEP3_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--encoder",
        action="append",
        default=None,
        help="Process only this step3 encoder model directory. Can be repeated.",
    )
    parser.add_argument(
        "--level",
        action="append",
        default=None,
        help="Process only this prompt level, e.g. L1. Can be repeated.",
    )
    parser.add_argument(
        "--decoder",
        action="append",
        default=None,
        help="Process only this decoder/workflow directory, e.g. flux. Can be repeated.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-threshold", type=float, default=0.80)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of images to batch for GroundingDINO inference. SAM still runs per image. Default: 4.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit total records after filtering.")
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--gdino-model",
        type=str,
        default=DEFAULT_GDINO_MODEL,
        help="HuggingFace GroundingDINO model id or local model directory.",
    )
    parser.add_argument(
        "--sam-type",
        default="vit_h",
        choices=("vit_h", "vit_l", "vit_b"),
        help="SAM model type matching the checkpoint.",
    )
    parser.add_argument("--sam-checkpoint", default=DEFAULT_SAM_CHECKPOINT, type=Path)
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip records whose success log and expected output masks already exist. Default: enabled.",
    )
    parser.add_argument(
        "--rebuild-prompt-cache",
        action="store_true",
        help="Rebuild encoder-level OBJECTS prompt caches from step2 captions.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build prompt caches and enumerate work without loading GroundingDINO/SAM.",
    )
    return parser.parse_args()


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


def sanitize_filename(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"['\"`]", "", text)
    text = re.sub(r"[^a-z0-9._-]+", "_", text)
    text = text.strip("._-")
    return text or "object"


def canonical_model_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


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


def build_grounding_prompt(objects: list[Any]) -> str:
    parts = [str(obj).strip() for obj in objects if str(obj).strip()]
    return ". ".join(parts) + "." if parts else ""


def discover_step2_sources(step2_root: Path) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for captions_path in sorted(step2_root.glob("*/captions.jsonl")):
        source_name = captions_path.parent.name
        sources[canonical_model_name(source_name)] = captions_path
        sources[canonical_model_name(source_name.replace("__", "_"))] = captions_path
    return sources


def step2_caption_path_for_encoder(encoder: str, step2_sources: dict[str, Path]) -> Path:
    key = canonical_model_name(encoder)
    path = step2_sources.get(key)
    if path is None:
        raise FileNotFoundError(f"No matching step2 captions.jsonl found for encoder: {encoder}")
    return path


def load_existing_prompt_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.exists():
        return {}

    cache: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(cache_path):
        image_id = row.get("image_id")
        if image_id:
            cache[str(image_id)] = row
    return cache


def build_prompt_cache(
    encoder: str,
    captions_path: Path,
    cache_path: Path,
    rebuild: bool,
) -> dict[str, dict[str, Any]]:
    if cache_path.exists() and not rebuild:
        cache = load_existing_prompt_cache(cache_path)
        print(f"[cache] {encoder}: loaded {len(cache)} prompts from {cache_path}")
        return cache

    rows = read_jsonl(captions_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict[str, Any]] = {}
    with cache_path.open("w", encoding="utf-8") as f:
        for row in rows:
            image_id = record_id(row)
            objects = row.get("OBJECTS") or row.get("objects") or []
            if not isinstance(objects, list):
                objects = []
            cache_row = {
                "encoder_model": encoder,
                "image_id": image_id,
                "objects": objects,
                "grounding_prompt": build_grounding_prompt(objects),
                "source_caption_path": str(captions_path),
            }
            cache[image_id] = cache_row
            f.write(json.dumps(cache_row, ensure_ascii=False) + "\n")
    print(f"[cache] {encoder}: rebuilt {len(cache)} prompts at {cache_path}")
    return cache


def discover_step3_runs(
    step3_root: Path,
    encoders: set[str] | None,
    levels: set[str] | None,
    decoders: set[str] | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for success_path in sorted(step3_root.glob("*/*/*/success.jsonl")):
        rel = success_path.relative_to(step3_root)
        encoder, level, decoder = rel.parts[:3]
        if encoders is not None and encoder not in encoders:
            continue
        if levels is not None and level not in levels:
            continue
        if decoders is not None and decoder not in decoders:
            continue

        rows = read_jsonl(success_path)
        image_dir = success_path.parent
        for row in rows:
            image_id = str(row.get("image_id") or Path(str(row.get("output_file", ""))).stem)
            output_file = row.get("output_file")
            if not output_file:
                raise ValueError(f"Missing output_file in {success_path}: {row}")
            records.append(
                {
                    "encoder_model": encoder,
                    "prompt_level": level,
                    "decoder_model": decoder,
                    "image_id": image_id,
                    "generated_image_path": image_dir / str(output_file),
                    "step3_success_path": success_path,
                    "step3_record": row,
                }
            )
    return records


def output_paths(base_dir: Path, image_id: str, detections: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    paths: dict[str, Any] = {
        "instance": base_dir / "masks" / "instance" / f"{image_id}.png",
        "background": base_dir / "masks" / "background" / f"{image_id}.png",
        "overlay": base_dir / "masks" / "overlay" / f"{image_id}.jpg",
    }
    if detections is not None:
        instance_paths = []
        for det in detections:
            phrase = det.get("phrase", "object")
            index = int(det.get("index", len(instance_paths)))
            instance_paths.append(
                base_dir
                / "masks"
                / "instances"
                / f"{image_id}__{index:03d}__{sanitize_filename(phrase)}.png"
            )
        paths["instances"] = instance_paths
    return paths


def expected_outputs_exist(base_dir: Path, image_id: str) -> bool:
    paths = output_paths(base_dir, image_id)
    return paths["instance"].exists() and paths["background"].exists() and paths["overlay"].exists()


def load_done_ids(success_log: Path) -> set[str]:
    if not success_log.exists():
        return set()
    done: set[str] = set()
    for row in read_jsonl(success_log):
        image_id = row.get("image_id")
        if image_id:
            done.add(str(image_id))
    return done


def load_models(args: argparse.Namespace):
    import torch

    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {args.sam_checkpoint}")

    print("[model] loading GroundingDINO")
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from segment_anything import SamPredictor
    from segment_anything import sam_model_registry

    torch_device = torch.device(args.device)
    dtype = torch.float16 if torch_device.type == "cuda" else torch.float32
    try:
        dino_processor = AutoProcessor.from_pretrained(args.gdino_model, local_files_only=True)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.gdino_model,
            torch_dtype=dtype,
            local_files_only=True,
        )
    except Exception:
        dino_processor = AutoProcessor.from_pretrained(args.gdino_model)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_model, torch_dtype=dtype)
    dino_model.to(torch_device)
    dino_model.eval()

    print("[model] loading SAM")
    sam = sam_model_registry[args.sam_type](checkpoint=str(args.sam_checkpoint))
    sam.to(device=args.device)
    sam_predictor = SamPredictor(sam)

    return {"processor": dino_processor, "model": dino_model}, sam_predictor


def filter_boxes_with_nms(
    boxes_xyxy: torch.Tensor,
    logits: torch.Tensor,
    phrases: list[str],
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    from torchvision.ops import nms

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
    import numpy as np
    import torch
    from PIL import Image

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


def run_groundingdino_batch(
    image_paths: list[Path],
    prompts: list[str],
    dino,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
) -> list[tuple[np.ndarray, torch.Tensor, torch.Tensor, list[str]]]:
    import numpy as np
    import torch
    from PIL import Image

    if len(image_paths) != len(prompts):
        raise ValueError("image_paths and prompts must have the same length.")
    if not image_paths:
        return []

    pil_images = [Image.open(path).convert("RGB") for path in image_paths]
    image_sources = [np.array(image) for image in pil_images]
    processor = dino["processor"]
    model = dino["model"]
    torch_device = torch.device(device)

    inputs = processor(images=pil_images, text=prompts, padding=True, return_tensors="pt")
    inputs = inputs.to(torch_device) if hasattr(inputs, "to") else {
        key: value.to(torch_device) if hasattr(value, "to") else value for key, value in inputs.items()
    }

    with torch.inference_mode():
        autocast_enabled = torch_device.type == "cuda"
        with torch.autocast(device_type=torch_device.type, dtype=torch.float16, enabled=autocast_enabled):
            outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1] for image in pil_images], device=torch_device)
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
        raise RuntimeError(f"GroundingDINO batch post-processing failed: {type(last_error).__name__}: {last_error}")
    if len(results) != len(image_paths):
        raise RuntimeError(f"GroundingDINO returned {len(results)} results for {len(image_paths)} images.")

    batch_results = []
    for image_source, result in zip(image_sources, results):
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
        batch_results.append((image_source, boxes_xyxy, logits, phrases))
    return batch_results


def run_sam(
    image_rgb: np.ndarray,
    boxes_xyxy: torch.Tensor,
    sam_predictor,
    device: str,
) -> np.ndarray:
    import numpy as np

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
    import numpy as np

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
    import numpy as np
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def save_overlay(path: Path, overlay_rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay_rgb).save(path, quality=95)


def remove_stale_instance_masks(base_dir: Path, image_id: str) -> None:
    instance_dir = base_dir / "masks" / "instances"
    if not instance_dir.exists():
        return
    for path in instance_dir.glob(f"{image_id}__*.png"):
        path.unlink()


def process_one(
    work: dict[str, Any],
    prompt_row: dict[str, Any],
    base_dir: Path,
    args: argparse.Namespace,
    dino_model,
    sam_predictor,
    dino_result: tuple[np.ndarray, torch.Tensor, torch.Tensor, list[str]] | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image

    image_path = Path(work["generated_image_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"Generated image not found: {image_path}")

    prompt = str(prompt_row.get("grounding_prompt") or "")
    if not prompt:
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        height, width = image_rgb.shape[:2]
        masks = np.zeros((0, height, width), dtype=bool)
        boxes_xyxy = torch.empty((0, 4))
        logits = torch.empty((0,))
        phrases: list[str] = []
    elif dino_result is not None:
        image_rgb, boxes_xyxy, logits, phrases = dino_result
        masks = run_sam(
            image_rgb=image_rgb,
            boxes_xyxy=boxes_xyxy,
            sam_predictor=sam_predictor,
            device=args.device,
        )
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

    boxes_list = boxes_xyxy.detach().cpu().numpy().tolist() if boxes_xyxy.numel() else []
    scores_list = logits.detach().cpu().numpy().tolist() if logits.numel() else []
    detections = []
    for i, box in enumerate(boxes_list):
        phrase = phrases[i] if i < len(phrases) else "object"
        detections.append(
            {
                "index": i,
                "phrase": phrase,
                "score": float(scores_list[i]) if i < len(scores_list) else None,
                "box_xyxy": [float(x) for x in box],
            }
        )

    paths = output_paths(base_dir, str(work["image_id"]), detections=detections)
    remove_stale_instance_masks(base_dir, str(work["image_id"]))
    save_mask(paths["instance"], instance_union)
    save_mask(paths["background"], background)

    instance_paths = paths.get("instances", [])
    for mask, path in zip(masks, instance_paths):
        save_mask(path, mask)

    overlay = make_overlay(image_rgb, masks)
    save_overlay(paths["overlay"], overlay)

    for det, path in zip(detections, instance_paths):
        det["mask_path"] = str(path)

    step3_record = work["step3_record"]
    metadata = {
        "image_id": work["image_id"],
        "encoder_model": work["encoder_model"],
        "prompt_level": work["prompt_level"],
        "decoder_model": work["decoder_model"],
        "generated_image_path": str(image_path),
        "step3_success_path": str(work["step3_success_path"]),
        "step3_prompt_text": step3_record.get("prompt_text"),
        "step3_prompt_id": step3_record.get("prompt_id"),
        "objects": prompt_row.get("objects", []),
        "grounding_prompt": prompt,
        "source_caption_path": prompt_row.get("source_caption_path"),
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "nms_threshold": args.nms_threshold,
        "image_size": {"width": width, "height": height},
        "num_detections": len(detections),
        "detections": detections,
        "instance_mask_path": str(paths["instance"]),
        "background_mask_path": str(paths["background"]),
        "overlay_path": str(paths["overlay"]),
    }
    return metadata


def main() -> int:
    args = parse_args()
    encoders = set(args.encoder) if args.encoder else None
    levels = set(args.level) if args.level else None
    decoders = set(args.decoder) if args.decoder else None

    print(f"[config] step2_root: {args.step2_root}")
    print(f"[config] step3_root: {args.step3_root}")
    print(f"[config] output_dir: {args.output_dir}")
    print(f"[config] device: {args.device}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    print(f"[config] batch_size: {args.batch_size}")

    step2_sources = discover_step2_sources(args.step2_root)
    work_items = discover_step3_runs(args.step3_root, encoders, levels, decoders)
    if args.limit is not None:
        work_items = work_items[: args.limit]
    print(f"[data] work items: {len(work_items)}")

    prompt_caches: dict[str, dict[str, dict[str, Any]]] = {}
    for encoder in sorted({str(item["encoder_model"]) for item in work_items}):
        captions_path = step2_caption_path_for_encoder(encoder, step2_sources)
        cache_path = args.output_dir / encoder / "object_prompt_cache.jsonl"
        prompt_caches[encoder] = build_prompt_cache(
            encoder=encoder,
            captions_path=captions_path,
            cache_path=cache_path,
            rebuild=args.rebuild_prompt_cache,
        )

    if args.prepare_only:
        print("[done] prepare-only finished")
        return 0

    done_by_run: dict[Path, set[str]] = {}
    processed = 0
    skipped = 0
    failed = 0

    if args.skip_existing:
        remaining_items = []
        for work in work_items:
            encoder = str(work["encoder_model"])
            level = str(work["prompt_level"])
            decoder = str(work["decoder_model"])
            image_id = str(work["image_id"])
            base_dir = args.output_dir / encoder / level / decoder
            success_log = base_dir / "success.jsonl"
            skipped_log = base_dir / "skipped.jsonl"

            if success_log not in done_by_run:
                done_by_run[success_log] = load_done_ids(success_log)

            if image_id in done_by_run[success_log] and expected_outputs_exist(base_dir, image_id):
                skipped_record = {
                    "image_id": image_id,
                    "encoder_model": encoder,
                    "prompt_level": level,
                    "decoder_model": decoder,
                    "status": "skipped",
                    "reason": "existing_success_and_outputs",
                }
                append_jsonl(skipped_log, skipped_record)
                skipped += 1
                print(f"[skip] {encoder}/{level}/{decoder}/{image_id}")
            else:
                remaining_items.append(work)
        work_items = remaining_items
        print(f"[data] remaining after skip-existing: {len(work_items)}")

    if not work_items:
        print("[done]")
        print(f"[done] processed: {processed}")
        print(f"[done] skipped: {skipped}")
        print(f"[done] failed: {failed}")
        return 0

    dino_model, sam_predictor = load_models(args)

    for batch_start in range(0, len(work_items), args.batch_size):
        batch = work_items[batch_start : batch_start + args.batch_size]
        prepared = []

        for offset, work in enumerate(batch):
            idx = batch_start + offset + 1
            encoder = str(work["encoder_model"])
            level = str(work["prompt_level"])
            decoder = str(work["decoder_model"])
            image_id = str(work["image_id"])
            base_dir = args.output_dir / encoder / level / decoder
            success_log = base_dir / "success.jsonl"
            failed_log = base_dir / "failed.jsonl"
            metadata_log = base_dir / "metadata.jsonl"
            prompt_cache_log = base_dir / "prompt_cache.jsonl"

            if success_log not in done_by_run:
                done_by_run[success_log] = load_done_ids(success_log)

            try:
                prompt_row = prompt_caches[encoder].get(image_id)
                if prompt_row is None:
                    raise KeyError(f"No OBJECTS prompt cache row for {encoder}/{image_id}")

                append_jsonl(
                    prompt_cache_log,
                    {
                        "image_id": image_id,
                        "encoder_model": encoder,
                        "prompt_level": level,
                        "decoder_model": decoder,
                        "objects": prompt_row.get("objects", []),
                        "grounding_prompt": prompt_row.get("grounding_prompt", ""),
                        "source_caption_path": prompt_row.get("source_caption_path"),
                    },
                )
                prepared.append(
                    {
                        "idx": idx,
                        "work": work,
                        "prompt_row": prompt_row,
                        "base_dir": base_dir,
                        "success_log": success_log,
                        "failed_log": failed_log,
                        "metadata_log": metadata_log,
                    }
                )
            except Exception as exc:
                error = {
                    "image_id": image_id,
                    "encoder_model": encoder,
                    "prompt_level": level,
                    "decoder_model": decoder,
                    "generated_image_path": str(work.get("generated_image_path")),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                append_jsonl(failed_log, error)
                failed += 1
                print(
                    f"[{idx}/{len(work_items)}] failed {encoder}/{level}/{decoder}/{image_id}: "
                    f"{type(exc).__name__}: {exc}"
                )

        dino_results: dict[int, tuple[np.ndarray, torch.Tensor, torch.Tensor, list[str]]] = {}
        dino_entries = [
            entry for entry in prepared
            if str(entry["prompt_row"].get("grounding_prompt") or "")
        ]
        if dino_entries:
            try:
                batch_results = run_groundingdino_batch(
                    image_paths=[Path(entry["work"]["generated_image_path"]) for entry in dino_entries],
                    prompts=[str(entry["prompt_row"].get("grounding_prompt") or "") for entry in dino_entries],
                    dino=dino_model,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    nms_threshold=args.nms_threshold,
                    device=args.device,
                )
                dino_results = {id(entry): result for entry, result in zip(dino_entries, batch_results)}
            except Exception as exc:
                print(
                    f"[batch] GroundingDINO batch failed at records "
                    f"{batch_start + 1}-{batch_start + len(batch)}; falling back to single-image inference: "
                    f"{type(exc).__name__}: {exc}"
                )

        for entry in prepared:
            idx = int(entry["idx"])
            work = entry["work"]
            prompt_row = entry["prompt_row"]
            encoder = str(work["encoder_model"])
            level = str(work["prompt_level"])
            decoder = str(work["decoder_model"])
            image_id = str(work["image_id"])
            success_log = entry["success_log"]
            failed_log = entry["failed_log"]
            metadata_log = entry["metadata_log"]

            try:
                metadata = process_one(
                    work=work,
                    prompt_row=prompt_row,
                    base_dir=entry["base_dir"],
                    args=args,
                    dino_model=dino_model,
                    sam_predictor=sam_predictor,
                    dino_result=dino_results.get(id(entry)),
                )
                append_jsonl(metadata_log, metadata)
                success_record = {
                    "image_id": image_id,
                    "encoder_model": encoder,
                    "prompt_level": level,
                    "decoder_model": decoder,
                    "status": "success",
                    "num_detections": metadata["num_detections"],
                    "generated_image_path": metadata["generated_image_path"],
                    "instance_mask_path": metadata["instance_mask_path"],
                    "background_mask_path": metadata["background_mask_path"],
                    "overlay_path": metadata["overlay_path"],
                }
                append_jsonl(success_log, success_record)
                done_by_run[success_log].add(image_id)
                processed += 1
                print(
                    f"[{idx}/{len(work_items)}] ok {encoder}/{level}/{decoder}/{image_id}: "
                    f"detections={metadata['num_detections']}"
                )

            except Exception as exc:
                error = {
                    "image_id": image_id,
                    "encoder_model": encoder,
                    "prompt_level": level,
                    "decoder_model": decoder,
                    "generated_image_path": str(work.get("generated_image_path")),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                append_jsonl(failed_log, error)
                failed += 1
                print(
                    f"[{idx}/{len(work_items)}] failed {encoder}/{level}/{decoder}/{image_id}: "
                    f"{type(exc).__name__}: {exc}"
                )

    print("[done]")
    print(f"[done] processed: {processed}")
    print(f"[done] skipped: {skipped}")
    print(f"[done] failed: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
