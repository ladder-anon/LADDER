#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import requests


BG_PROMPT_INSTRUCTION = """You are a background-description assistant.

Given:
1. L4: the full image description
2. OBJECTS: the foreground objects that should be removed from the description

Write a new background prompt that describes only the background and scene context
remaining after excluding the foreground objects. Keep stable visual details such
as setting, layout, lighting, materials, colors, textures, weather, and camera
view when they are not foreground objects.

Rules:
- Do not mention any object listed in OBJECTS, including close synonyms.
- Do not describe the removed foreground subject.
- Keep the prompt natural, concrete, and useful for image generation.
- Prefer one concise paragraph.
- Return valid JSON only, exactly in this format:
{"bgPrompt": "..."}
"""


class BgPromptError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append bgPrompt to outputs/*/captions.jsonl using config3."
    )
    parser.add_argument(
        "--config",
        default="config3.json",
        help="Path to config JSON. Default: config3.json",
    )
    parser.add_argument(
        "--outputs-root",
        default=None,
        help="Root containing model output directories. Default: config.output_root",
    )
    parser.add_argument(
        "--pattern",
        default="*/captions.jsonl",
        help="Glob under outputs root. Default: */captions.jsonl",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate bgPrompt even when a row already has it.",
    )
    parser.add_argument(
        "--include-config-output",
        action="store_true",
        help="Also process the captions file that config3 itself would write.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N rows across all files, useful for testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned work without calling the API or writing files.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Override config.request_timeout for each API request.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return base_dir / path


def sanitize_path_component(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "default"


def load_config(config_path: Path) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    config = load_json(config_path)
    config["_config_path"] = str(config_path)
    config["_base_dir"] = str(config_path.parent)
    return config


def resolve_config_output_path(config: dict[str, Any]) -> Path | None:
    base_dir = Path(config["_base_dir"])
    if config.get("separate_outputs_by_model", True):
        output_root = resolve_path(str(config.get("output_root", "outputs")), base_dir)
        run_name = str(config.get("run_name") or "").strip()
        if run_name:
            output_dir_name = sanitize_path_component(run_name)
        else:
            output_dir_name = "__".join(
                [
                    sanitize_path_component(config.get("provider", "openai")),
                    sanitize_path_component(config.get("api_type", "responses")),
                    sanitize_path_component(config.get("model", "model")),
                ]
            )
        return output_root / output_dir_name / "captions.jsonl"

    output_jsonl = config.get("output_jsonl")
    if not output_jsonl:
        return None
    return resolve_path(str(output_jsonl), base_dir)


def get_api_key(config: dict[str, Any]) -> str:
    env_name = str(config.get("api_key_env") or "").strip()
    if env_name:
        env_key = os.environ.get(env_name)
        if env_key:
            return env_key

    api_key = str(config.get("api_key") or "").strip()
    if api_key:
        return api_key

    raise BgPromptError(
        "Missing API key. Set the configured environment variable or config.api_key."
    )


def endpoint_url(base_url: str, endpoint: str) -> str:
    normalized_base = base_url.strip().rstrip("/")
    normalized_endpoint = endpoint.strip("/")
    endpoint_parts = normalized_endpoint.split("/")
    base_parts = normalized_base.split("/")
    if base_parts[-len(endpoint_parts) :] == endpoint_parts:
        return normalized_base
    return f"{normalized_base}/{normalized_endpoint}"


def build_prompt(row: dict[str, Any]) -> str:
    l4 = str(row.get("L4") or "").strip()
    objects = row.get("OBJECTS")
    if not l4:
        raise BgPromptError("Row is missing non-empty L4.")
    if not isinstance(objects, list):
        raise BgPromptError("Row OBJECTS must be a list.")

    return (
        f"{BG_PROMPT_INSTRUCTION}\n\n"
        f"L4:\n{l4}\n\n"
        f"OBJECTS:\n{json.dumps(objects, ensure_ascii=False)}"
    )


def build_responses_payload(config: dict[str, Any], prompt: str) -> dict[str, Any]:
    return {
        "model": config["model"],
        "stream": False,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
    }


def build_chat_payload(config: dict[str, Any], prompt: str) -> dict[str, Any]:
    return {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
    }


def parse_sse_to_json(text: str) -> dict[str, Any]:
    last_obj: dict[str, Any] | None = None
    text_deltas: list[str] = []
    done_text: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        last_obj = obj
        if isinstance(obj.get("delta"), str):
            text_deltas.append(obj["delta"])
        if isinstance(obj.get("text"), str) and str(obj.get("type", "")).endswith(".done"):
            done_text = obj["text"]
        if isinstance(obj.get("response"), dict):
            last_obj = obj["response"]

    if done_text is not None:
        return {"output_text": done_text}
    if text_deltas:
        return {"output_text": "".join(text_deltas)}
    if last_obj is not None:
        return last_obj
    raise BgPromptError("SSE response contains no JSON data event.")


def parse_response_json(response: requests.Response) -> dict[str, Any]:
    content_type = (response.headers.get("Content-Type") or "").lower()
    body_text = response.text
    if "text/event-stream" in content_type or body_text.lstrip().startswith("data:"):
        return parse_sse_to_json(body_text)

    try:
        data = response.json()
    except json.JSONDecodeError as exc:
        raise BgPromptError(
            f"API returned non-JSON response: {body_text[:1000]}"
        ) from exc

    if not isinstance(data, dict):
        raise BgPromptError(f"API returned JSON but not an object: {data!r}")
    return data


def extract_responses_text(response_json: dict[str, Any]) -> str:
    output_text = response_json.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    parts: list[str] = []
    for item in response_json.get("output", []):
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
    if parts:
        return "".join(parts).strip()

    raise BgPromptError(f"Could not extract text from Responses result: {response_json}")


def extract_chat_text(response_json: dict[str, Any]) -> str:
    try:
        content = response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise BgPromptError("Could not extract text from Chat result.") from exc

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
    raise BgPromptError("Unsupported Chat message content format.")


def call_api_once(config: dict[str, Any], prompt: str, api_key: str) -> str:
    api_type = str(config.get("api_type", "responses")).lower()
    if api_type == "responses":
        url = endpoint_url(str(config["base_url"]), "responses")
        payload = build_responses_payload(config, prompt)
    elif api_type == "chat":
        url = endpoint_url(str(config["base_url"]), "chat/completions")
        payload = build_chat_payload(config, prompt)
    else:
        raise BgPromptError(f"Unsupported api_type: {api_type}")

    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=float(config.get("_request_timeout_override", config.get("request_timeout", 120))),
    )
    if not response.ok:
        raise BgPromptError(
            f"API request failed with HTTP {response.status_code}: {response.text[:1000]}"
        )

    response_json = parse_response_json(response)
    if api_type == "responses":
        return extract_responses_text(response_json)
    return extract_chat_text(response_json)


def call_api_with_retries(config: dict[str, Any], prompt: str, api_key: str) -> str:
    max_retries = int(config.get("max_retries", 3))
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            print(f"  API attempt {attempt}/{max_retries}", flush=True)
            return call_api_once(config, prompt, api_key)
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            time.sleep(min(2 ** (attempt - 1), 20))

    raise BgPromptError(str(last_error))


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    fence_match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def parse_bg_prompt(raw_output: str) -> str:
    cleaned = strip_markdown_fence(raw_output)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            text = cleaned.strip().strip('"')
            if text:
                return text
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if isinstance(parsed, dict) and isinstance(parsed.get("bgPrompt"), str):
        bg_prompt = parsed["bgPrompt"].strip()
        if bg_prompt:
            return bg_prompt
    raise BgPromptError(f"Model output missing non-empty bgPrompt: {raw_output[:1000]}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise BgPromptError(f"{path}:{line_number} is not valid JSON.") from exc
            if not isinstance(row, dict):
                raise BgPromptError(f"{path}:{line_number} JSON line is not an object.")
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        for row in rows:
            output_row = dict(row)
            output_row.pop("_line_number", None)
            tmp.write(json.dumps(output_row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def append_error(path: Path, error_row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(error_row, ensure_ascii=False) + "\n")


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("example_id") or row.get("image_file") or row.get("_line_number"))


def generate_for_row(row: dict[str, Any], config: dict[str, Any], api_key: str) -> str:
    prompt = build_prompt(row)
    raw_output = call_api_with_retries(config, prompt, api_key)
    return parse_bg_prompt(raw_output)


def iter_caption_paths(
    outputs_root: Path,
    pattern: str,
    config_output_path: Path | None,
    include_config_output: bool,
) -> list[Path]:
    paths = sorted(path.resolve() for path in outputs_root.glob(pattern) if path.is_file())
    if include_config_output or config_output_path is None:
        return paths
    resolved_config_output = config_output_path.resolve()
    return [path for path in paths if path != resolved_config_output]


def main() -> int:
    args = parse_args()
    config = load_config(Path(args.config))
    if args.request_timeout is not None:
        config["_request_timeout_override"] = args.request_timeout
    base_dir = Path(config["_base_dir"])
    outputs_root = resolve_path(
        str(args.outputs_root or config.get("output_root", "outputs")), base_dir
    )
    config_output_path = resolve_config_output_path(config)
    caption_paths = iter_caption_paths(
        outputs_root,
        args.pattern,
        config_output_path,
        args.include_config_output,
    )

    total_pending = 0
    file_rows: dict[Path, list[dict[str, Any]]] = {}
    for path in caption_paths:
        rows = read_jsonl(path)
        file_rows[path] = rows
        total_pending += sum(
            1 for row in rows if args.overwrite or not str(row.get("bgPrompt") or "").strip()
        )

    if args.limit is not None:
        total_to_process = min(total_pending, args.limit)
    else:
        total_to_process = total_pending

    print(f"Caption files: {len(caption_paths)}", flush=True)
    print(f"Rows needing bgPrompt: {total_pending}", flush=True)
    print(f"Rows to process this run: {total_to_process}", flush=True)
    if config_output_path and not args.include_config_output:
        print(f"Skipped config3 output path: {config_output_path}", flush=True)

    if args.dry_run:
        for path in caption_paths[:5]:
            pending_in_file = sum(
                1
                for row in file_rows[path]
                if args.overwrite or not str(row.get("bgPrompt") or "").strip()
            )
            print(f"DRY RUN {path}: pending={pending_in_file}", flush=True)
        return 0

    api_key = get_api_key(config)
    max_workers = max(1, int(config.get("max_workers", 1)))
    sleep_seconds = float(config.get("sleep_seconds", 0))
    processed = 0
    success = 0
    errors = 0
    started = 0
    counter_lock = threading.Lock()

    for path in caption_paths:
        rows = file_rows[path]
        pending_indices = [
            index
            for index, row in enumerate(rows)
            if args.overwrite or not str(row.get("bgPrompt") or "").strip()
        ]
        if args.limit is not None:
            remaining = args.limit - processed
            if remaining <= 0:
                break
            pending_indices = pending_indices[:remaining]
        if not pending_indices:
            continue

        error_path = path.with_name("bgprompt_errors.jsonl")
        print(f"Processing {path} ({len(pending_indices)} rows)", flush=True)

        def worker(index: int) -> tuple[int, str | None, str | None]:
            nonlocal started
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
            row = rows[index]
            try:
                with counter_lock:
                    started += 1
                    start_number = started
                print(
                    f"[{start_number}/{total_to_process}] START {row_id(row)}",
                    flush=True,
                )
                return index, generate_for_row(row, config, api_key), None
            except Exception as exc:
                return index, None, str(exc)

        def handle_result(index: int, bg_prompt: str | None, error: str | None) -> None:
            nonlocal processed, success, errors
            row = rows[index]
            processed += 1
            if error is None and bg_prompt is not None:
                row.pop("bgPrompt", None)
                row["bgPrompt"] = bg_prompt
                success += 1
                print(f"[{processed}/{total_to_process}] OK {row_id(row)}", flush=True)
            else:
                errors += 1
                append_error(
                    error_path,
                    {
                        "example_id": row.get("example_id"),
                        "image_file": row.get("image_file"),
                        "line_number": row.get("_line_number"),
                        "model": config.get("model"),
                        "api_type": config.get("api_type"),
                        "provider": config.get("provider"),
                        "error": error,
                        "time": int(time.time()),
                    },
                )
                print(
                    f"[{processed}/{total_to_process}] ERR {row_id(row)}: {error}",
                    flush=True,
                )

            write_jsonl_atomic(path, rows)

        if max_workers == 1:
            for pending_index in pending_indices:
                handle_result(*worker(pending_index))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(worker, pending_index): pending_index
                    for pending_index in pending_indices
                }
                for future in concurrent.futures.as_completed(future_to_index):
                    handle_result(*future.result())

    print(f"Finished. success={success}, errors={errors}", flush=True)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
