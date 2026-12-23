#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PROMPT_LEVELS = ("L1", "L2", "L3", "L4")
WORKFLOW_MAP = {
    "zimage": "../../../text2Image/t2i.json",
    "flux": "../../../text2Image/t2I_flux.json",
    "ernie": "ernie.json",
    "qwen": "qwen.json",
}
DEFAULT_CAPTION_SOURCES = (
    {
        "name": "internvl__chat__internvl",
        "path": "../step2-getPrompt/outputs/internvl__chat__internvl/captions.jsonl",
    },
    {
        "name": "openai__responses__gpt-5.4-mini",
        "path": "../step2-getPrompt/outputs/openai__responses__gpt-5.4-mini/captions.jsonl",
    },
    {
        "name": "doubao__chat__doubao-seed-2-0-mini-260428",
        "path": "../step2-getPrompt/outputs/doubao__chat__doubao-seed-2-0-mini-260428/captions.jsonl",
    },
    {
        "name": "qwen-vl__chat__qwen-vl",
        "path": "../step2-getPrompt/outputs/qwen-vl__chat__qwen-vl/captions.jsonl",
    },
)


def load_env_file(path: Path, overwrite: bool = False) -> None:
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if overwrite:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def sanitize_path_component(value: Any) -> str:
    text = str(value or "").strip()
    for ch in "/\\:;\"'|?*<>":
        text = text.replace(ch, "_")
    text = text.replace(" ", "_")
    while "__" in text:
        text = text.replace("__", "_")
    text = text.strip("._-")
    return text or "default"


def resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return base_dir / path


def read_done_ids(*paths: Path) -> set[str]:
    done: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                for key in ("example_id", "image_id"):
                    value = row.get(key)
                    if isinstance(value, str) and value:
                        done.add(value)
                        break
    return done


def choose_text_node(workflow: dict[str, Any], preferred: str = "") -> str:
    if preferred and preferred in workflow:
        node = workflow.get(preferred, {})
        if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode":
            inputs = node.get("inputs", {})
            if isinstance(inputs, dict) and "text" in inputs:
                return preferred
    candidates: list[str] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") != "CLIPTextEncode":
            continue
        inputs = node.get("inputs", {})
        if isinstance(inputs, dict) and "text" in inputs:
            candidates.append(node_id)
    if not candidates:
        raise ValueError("No CLIPTextEncode node with text input found in workflow.")
    candidates.sort()
    return candidates[0]


def choose_output_node(workflow: dict[str, Any], preferred: str = "") -> str:
    if preferred and preferred in workflow:
        node = workflow.get(preferred, {})
        if isinstance(node, dict) and node.get("class_type") in {"SaveImage", "PreviewImage"}:
            return preferred
    save_candidates: list[str] = []
    preview_candidates: list[str] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        if class_type == "SaveImage":
            save_candidates.append(node_id)
        elif class_type == "PreviewImage":
            preview_candidates.append(node_id)
    candidates = save_candidates or preview_candidates
    if not candidates:
        raise ValueError("No SaveImage or PreviewImage node found in workflow.")
    candidates.sort()
    return candidates[0]


def disable_comfy_persistent_save(workflow: dict[str, Any]) -> None:
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") != "SaveImage":
            continue
        node["class_type"] = "PreviewImage"
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            inputs.pop("filename_prefix", None)


def http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(f"Unexpected response type from {url}: {type(obj).__name__}")
    return obj


def http_get_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url=url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def queue_prompt(comfy_base: str, workflow: dict[str, Any], client_id: str, timeout: int) -> str:
    url = f"{comfy_base}/prompt"
    resp = http_json(
        url,
        method="POST",
        payload={"prompt": workflow, "client_id": client_id},
        timeout=timeout,
    )
    prompt_id = resp.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ValueError(f"No prompt_id in response: {resp}")
    return prompt_id


def wait_history(comfy_base: str, prompt_id: str, timeout_sec: int, poll_sec: float) -> dict[str, Any]:
    deadline = time.time() + timeout_sec
    url = f"{comfy_base}/history/{prompt_id}"
    last_nonempty: dict[str, Any] | None = None
    while time.time() < deadline:
        try:
            resp = http_json(url, timeout=max(5, int(poll_sec * 4)))
        except Exception:
            time.sleep(poll_sec)
            continue
        if resp:
            last_nonempty = resp
        if prompt_id in resp:
            task = resp[prompt_id]
            if isinstance(task, dict) and task.get("outputs"):
                return task
        time.sleep(poll_sec)
    raise TimeoutError(f"Timeout waiting history for prompt_id={prompt_id}, last={last_nonempty}")


def extract_first_image_info(task: dict[str, Any], save_node_id: str) -> dict[str, Any]:
    outputs = task.get("outputs", {})
    if not isinstance(outputs, dict):
        raise ValueError(f"Invalid outputs field: {outputs}")

    preferred = outputs.get(save_node_id)
    candidates: list[dict[str, Any]] = []
    if isinstance(preferred, dict):
        imgs = preferred.get("images")
        if isinstance(imgs, list):
            for item in imgs:
                if isinstance(item, dict):
                    candidates.append(item)

    if not candidates:
        for v in outputs.values():
            if not isinstance(v, dict):
                continue
            imgs = v.get("images")
            if not isinstance(imgs, list):
                continue
            for item in imgs:
                if isinstance(item, dict):
                    candidates.append(item)

    if not candidates:
        raise ValueError(f"No images in task outputs: {task}")

    first = candidates[0]
    if not isinstance(first.get("filename"), str):
        raise ValueError(f"Image output missing filename: {first}")
    return first


def download_generated_image(comfy_base: str, image_info: dict[str, Any], timeout: int = 120) -> bytes:
    filename = image_info.get("filename", "")
    subfolder = image_info.get("subfolder", "")
    folder_type = image_info.get("type", "output")
    query = urllib.parse.urlencode(
        {"filename": filename, "subfolder": subfolder, "type": folder_type}
    )
    url = f"{comfy_base}/view?{query}"
    return http_get_bytes(url, timeout=timeout)


def output_path_for_image(output_dir: Path, image_id: str, default_ext: str = ".png") -> Path:
    return output_dir / f"{image_id}{default_ext}"


def load_image_ids(path: Path) -> set[str]:
    image_ids: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        image_id = raw_line.strip()
        if not image_id or image_id.startswith("#"):
            continue
        image_ids.add(image_id)
    if not image_ids:
        raise ValueError(f"No image IDs found in {path}")
    return image_ids


def set_workflow_seed(workflow: dict[str, Any], seed: int) -> list[str]:
    changed: list[str] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key in ("seed", "noise_seed"):
            if key in inputs and isinstance(inputs[key], int):
                inputs[key] = seed
                changed.append(f"{node_id}:{key}")
    if not changed:
        raise ValueError("Workflow has no integer seed or noise_seed input")
    return changed


def load_caption_rows(captions_path: Path, prompt_level: str) -> list[dict[str, Any]]:
    rows = read_jsonl(captions_path)
    filtered: list[dict[str, Any]] = []
    for row in rows:
        image_id = row.get("example_id") or row.get("image_file")
        if not isinstance(image_id, str) or not image_id:
            continue
        prompt = row.get(prompt_level)
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        row["_image_id"] = image_id
        filtered.append(row)
    return filtered


def parse_args(default_workflow_name: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch T2I generation from step2 captions with resumable logs."
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to JSON config. Default: config.json",
    )
    parser.add_argument(
        "--workflow-name",
        choices=tuple(WORKFLOW_MAP.keys()),
        default=default_workflow_name or os.getenv("STEP3_WORKFLOW", "zimage"),
        help="Which workflow to run. Default: zimage",
    )
    parser.add_argument(
        "--prompt-levels",
        nargs="+",
        default=None,
        help="Prompt levels to use. Default: L1 L2 L3 L4",
    )
    parser.add_argument(
        "--caption-models",
        nargs="+",
        default=None,
        help="Caption model names to process. Default: all configured models.",
    )
    parser.add_argument(
        "--image-ids-file",
        type=Path,
        default=None,
        help="Optional UTF-8 file containing one image ID per line.",
    )
    parser.add_argument(
        "--generation-seed",
        type=int,
        default=None,
        help="Override the diffusion seed and store outputs in a seed-specific repeat directory.",
    )
    parser.add_argument(
        "--repeat-group",
        default="seed_repeats",
        help="Directory name placed below each decoder for explicit-seed runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N pending images per combination.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config and inputs, then print planned work without calling ComfyUI.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry rows that previously landed in failed.jsonl. By default both success and failed rows are skipped.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore resume logs and rerun everything for the selected combinations.",
    )
    return parser.parse_args()


def build_caption_sources(config: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    raw_sources = config.get("caption_sources", DEFAULT_CAPTION_SOURCES)
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("caption_sources must be a non-empty list.")
    sources: list[dict[str, Any]] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        path_value = str(item.get("path") or "").strip()
        if not name or not path_value:
            continue
        sources.append(
            {
                "name": sanitize_path_component(name),
                "path": resolve_path(path_value, base_dir),
            }
        )
    if not sources:
        raise ValueError("No usable caption_sources configured.")
    return sources


def build_workflow_path(config: dict[str, Any], base_dir: Path, workflow_name: str) -> Path:
    workflow_paths = config.get("workflow_paths", WORKFLOW_MAP)
    if not isinstance(workflow_paths, dict):
        raise ValueError("workflow_paths must be a JSON object.")
    path_value = workflow_paths.get(workflow_name) or WORKFLOW_MAP[workflow_name]
    return resolve_path(str(path_value), base_dir)


def build_output_dir(
    base_dir: Path,
    output_root: str,
    caption_name: str,
    prompt_level: str,
    workflow_name: str,
    repeat_group: str | None = None,
    generation_seed: int | None = None,
) -> Path:
    output_dir = (
        resolve_path(output_root, base_dir)
        / sanitize_path_component(caption_name)
        / sanitize_path_component(prompt_level)
        / sanitize_path_component(workflow_name)
    )
    if generation_seed is not None:
        output_dir = (
            output_dir
            / sanitize_path_component(repeat_group or "seed_repeats")
            / f"seed_{generation_seed}"
        )
    return output_dir


def process_combo(
    *,
    caption_name: str,
    captions_path: Path,
    prompt_level: str,
    workflow_name: str,
    workflow_path: Path,
    output_dir: Path,
    comfy_base_url: str,
    request_timeout: int,
    wait_timeout: int,
    poll_seconds: float,
    max_retries: int,
    seed_mode: str,
    limit: int | None,
    dry_run: bool,
    overwrite: bool,
    retry_failed: bool,
    fixed_seed: int | None,
    image_ids: set[str] | None,
    repeat_group: str | None,
) -> tuple[int, int]:
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    success_log = output_dir / "success.jsonl"
    failed_log = output_dir / "failed.jsonl"

    workflow_obj = load_json(workflow_path)
    disable_comfy_persistent_save(workflow_obj)
    text_node_id = choose_text_node(workflow_obj)
    output_node_id = choose_output_node(workflow_obj)
    seed_fields: list[str] = []
    if fixed_seed is not None:
        seed_fields = set_workflow_seed(workflow_obj, fixed_seed)

    rows = load_caption_rows(captions_path, prompt_level)
    if image_ids is not None:
        available_ids = {str(row["_image_id"]) for row in rows}
        missing_ids = image_ids - available_ids
        if missing_ids:
            preview = ", ".join(sorted(missing_ids)[:5])
            raise ValueError(
                f"{len(missing_ids)} selected image IDs are missing from "
                f"{captions_path} at {prompt_level}: {preview}"
            )
        rows = [row for row in rows if str(row["_image_id"]) in image_ids]
    processed_ids = set()
    if not overwrite:
        if retry_failed:
            processed_ids = read_done_ids(success_log)
        else:
            processed_ids = read_done_ids(success_log, failed_log)

    pending: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        image_id = str(row["_image_id"])
        if image_id in processed_ids:
            skipped += 1
            continue
        pending.append(row)

    if limit is not None:
        pending = pending[:limit]

    print(
        f"[{caption_name} | {prompt_level} | {workflow_name}] "
        f"rows={len(rows)} skipped={skipped} pending={len(pending)}"
    )
    print(f"  captions: {captions_path}")
    print(f"  workflow: {workflow_path}")
    print(f"  output  : {output_dir}")
    if fixed_seed is not None:
        print(f"  seed    : {fixed_seed} via {', '.join(seed_fields)}")

    if fixed_seed is not None and repeat_group is not None and not dry_run:
        manifest = {
            "caption_model": caption_name,
            "prompt_level": prompt_level,
            "workflow_name": workflow_name,
            "workflow_path": str(workflow_path.resolve()),
            "workflow_sha256": sha256_file(workflow_path),
            "generation_seed": fixed_seed,
            "seed_fields": seed_fields,
            "repeat_group": repeat_group or "seed_repeats",
            "selected_image_count": len(rows),
            "selected_image_ids_sha256": sha256_text(
                "\n".join(sorted(str(row["_image_id"]) for row in rows))
            ),
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if dry_run:
        for row in pending[:5]:
            print(
                f"  DRY {row['_image_id']} -> prompt_len={len(str(row.get(prompt_level, '')).strip())}"
            )
        return 0, 0

    try:
        _ = http_json(
            f"{comfy_base_url.rstrip('/')}/system_stats",
            timeout=max(10, request_timeout),
        )
    except Exception as exc:
        raise RuntimeError(
            f"ComfyUI not reachable at {comfy_base_url}: {type(exc).__name__}: {exc}"
        ) from exc

    success = 0
    failed = 0

    for idx, row in enumerate(pending, start=1):
        image_id = str(row["_image_id"])
        prompt_text = str(row.get(prompt_level, "")).strip()
        out_path = output_path_for_image(output_dir, image_id)
        if not prompt_text:
            failed += 1
            append_jsonl(
                failed_log,
                {
                    "image_id": image_id,
                    "caption_model": caption_name,
                    "prompt_level": prompt_level,
                    "workflow_name": workflow_name,
                    "generation_seed": fixed_seed if fixed_seed is not None else "",
                    "output_file": out_path.name,
                    "error": "empty_prompt",
                },
            )
            print(f"  [{idx}/{len(pending)}] FAIL {image_id} empty_prompt")
            continue

        last_error = ""
        ok = False

        for attempt in range(1, max_retries + 2):
            try:
                wf = copy.deepcopy(workflow_obj)
                wf[text_node_id]["inputs"]["text"] = prompt_text

                if fixed_seed is None and seed_mode == "random":
                    for node in wf.values():
                        if not isinstance(node, dict):
                            continue
                        inputs = node.get("inputs")
                        if not isinstance(inputs, dict):
                            continue
                        if "seed" in inputs and isinstance(inputs["seed"], int):
                            inputs["seed"] = random.randint(0, 2**63 - 1)
                        if "noise_seed" in inputs and isinstance(inputs["noise_seed"], int):
                            inputs["noise_seed"] = random.randint(0, 2**63 - 1)

                client_id = f"step3-{workflow_name}-{caption_name}-{prompt_level}-{image_id}-{int(time.time()*1000)}"
                prompt_id = queue_prompt(
                    comfy_base_url.rstrip("/"),
                    wf,
                    client_id,
                    timeout=request_timeout,
                )
                task = wait_history(
                    comfy_base_url.rstrip("/"),
                    prompt_id,
                    timeout_sec=wait_timeout,
                    poll_sec=poll_seconds,
                )
                image_info = extract_first_image_info(task, output_node_id)
                img_bytes = download_generated_image(
                    comfy_base_url.rstrip("/"),
                    image_info,
                    timeout=request_timeout,
                )
                out_path.write_bytes(img_bytes)

                append_jsonl(
                    success_log,
                    {
                        "image_id": image_id,
                        "caption_model": caption_name,
                        "prompt_level": prompt_level,
                        "workflow_name": workflow_name,
                        "generation_seed": fixed_seed if fixed_seed is not None else "",
                        "output_file": out_path.name,
                        "prompt_id": prompt_id,
                        "prompt_text": prompt_text,
                        "prompt_len": len(prompt_text),
                        "prompt_sha256": sha256_text(prompt_text),
                        "saved_from": image_info,
                    },
                )
                success += 1
                ok = True
                print(f"  [{idx}/{len(pending)}] OK   {image_id} -> {out_path.name}")
                break
            except Exception as exc:
                last_error = f"attempt={attempt}/{max_retries + 1}, error={type(exc).__name__}: {exc}"
                if attempt <= max_retries:
                    time.sleep(min(2 ** (attempt - 1), 4))

        if not ok:
            failed += 1
            append_jsonl(
                failed_log,
                {
                    "image_id": image_id,
                    "caption_model": caption_name,
                    "prompt_level": prompt_level,
                    "workflow_name": workflow_name,
                    "generation_seed": fixed_seed if fixed_seed is not None else "",
                    "output_file": out_path.name,
                    "error": last_error or "unknown_error",
                },
            )
            print(f"  [{idx}/{len(pending)}] FAIL {image_id} {last_error}")

    return success, failed


def main(default_workflow_name: str | None = None) -> int:
    args = parse_args(default_workflow_name=default_workflow_name)
    script_dir = Path(__file__).resolve().parent
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = resolve_path(str(config_path), script_dir)
    config_path = config_path.resolve()
    config = load_json(config_path)
    base_dir = config_path.parent

    if args.generation_seed is not None and args.generation_seed < 0:
        raise ValueError("--generation-seed must be nonnegative")
    image_ids: set[str] | None = None
    if args.image_ids_file is not None:
        image_ids_path = args.image_ids_file.expanduser().resolve()
        if not image_ids_path.is_file():
            raise FileNotFoundError(image_ids_path)
        image_ids = load_image_ids(image_ids_path)

    load_env_file(base_dir.parent / ".env")
    load_env_file(base_dir / ".env", overwrite=True)

    comfy_base_url = str(config.get("comfy_base_url") or os.getenv("COMFY_BASE_URL") or "http://local-runtime.invalid")
    output_root = str(config.get("output_root") or "outputs")
    max_retries = int(config.get("max_retries", 2))
    request_timeout = int(config.get("request_timeout", 120))
    wait_timeout = int(config.get("wait_timeout", 600))
    poll_seconds = float(config.get("poll_seconds", 1.0))
    seed_mode = str(config.get("seed_mode") or "keep")
    run_mode = str(config.get("run_mode") or "all")
    config_num_images = config.get("num_images")
    if args.limit is not None:
        limit = args.limit
    elif isinstance(config_num_images, int) and config_num_images > 0:
        limit = config_num_images
    elif run_mode == "test":
        limit = 20
    else:
        limit = None

    prompt_levels = tuple(args.prompt_levels or config.get("prompt_levels", PROMPT_LEVELS))
    for level in prompt_levels:
        if level not in PROMPT_LEVELS:
            raise ValueError(f"Unsupported prompt level: {level}")

    if args.caption_models is None:
        caption_sources = build_caption_sources(config, base_dir)
    else:
        configured_sources = {src["name"]: src["path"] for src in build_caption_sources(config, base_dir)}
        caption_sources = []
        for name in args.caption_models:
            if name not in configured_sources:
                raise ValueError(f"Unknown caption model: {name}")
            caption_sources.append({"name": name, "path": configured_sources[name]})

    workflow_name = args.workflow_name
    fixed_seed = args.generation_seed
    if fixed_seed is None and seed_mode != "random" and workflow_name in {"ernie", "qwen"}:
        fixed_seed = 2026
    workflow_path = build_workflow_path(config, base_dir, workflow_name)
    if not workflow_path.exists():
        raise FileNotFoundError(workflow_path)

    print("=== Step3 Generate Start ===")
    print(f"Comfy URL    : {comfy_base_url}")
    print(f"Workflow     : {workflow_name}")
    print(f"Workflow file: {workflow_path}")
    print(f"Prompt levels: {', '.join(prompt_levels)}")
    print(f"Caption srcs : {', '.join(src['name'] for src in caption_sources)}")
    print(f"Output root  : {resolve_path(output_root, base_dir)}")
    print(f"Run mode     : {run_mode}")
    print(f"Limit        : {limit if limit is not None else 'all'}")
    print(f"Dry run      : {args.dry_run}")
    print(f"Retry failed : {args.retry_failed}")
    if args.generation_seed is not None:
        print(f"Repeat group : {args.repeat_group}")
        print(f"Explicit seed: {args.generation_seed}")
    if image_ids is not None:
        print(f"Image subset : {len(image_ids)} IDs from {image_ids_path}")

    total_success = 0
    total_failed = 0

    for source in caption_sources:
        caption_name = str(source["name"])
        captions_path = Path(source["path"])
        if not captions_path.exists():
            raise FileNotFoundError(captions_path)
        for prompt_level in prompt_levels:
            output_dir = build_output_dir(
                base_dir,
                output_root,
                caption_name,
                prompt_level,
                workflow_name,
                repeat_group=args.repeat_group,
                generation_seed=args.generation_seed,
            )
            success, failed = process_combo(
                caption_name=caption_name,
                captions_path=captions_path,
                prompt_level=prompt_level,
                workflow_name=workflow_name,
                workflow_path=workflow_path,
                output_dir=output_dir,
                comfy_base_url=comfy_base_url,
                request_timeout=request_timeout,
                wait_timeout=wait_timeout,
                poll_seconds=poll_seconds,
                max_retries=max_retries,
                seed_mode=seed_mode,
                limit=limit,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                retry_failed=args.retry_failed,
                fixed_seed=fixed_seed,
                image_ids=image_ids,
                repeat_group=args.repeat_group if args.generation_seed is not None else None,
            )
            total_success += success
            total_failed += failed

    print("=== Step3 Generate Finished ===")
    print(f"Success      : {total_success}")
    print(f"Failed       : {total_failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
