#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import mimetypes
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests


REQUIRED_OUTPUT_KEYS = ("L1", "L2", "L3", "L4", "OBJECTS")
FINAL_JSON_INSTRUCTION = """

Return valid JSON only. Use double-quoted keys and strings. Use exactly these keys:
"L1", "L2", "L3", "L4", "OBJECTS".
Do not wrap the JSON in markdown code fences.
"""


class CaptionError(RuntimeError):
    pass


class ModelOutputParseError(CaptionError):

    def __init__(self, message: str, raw_output: str) -> None:
        super().__init__(message)
        self.raw_output = raw_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caption selected images and append valid results to JSONL."
    )
    parser.add_argument(
        "--config",
        default="config3.json",
        help="Path to JSON config. Default: config.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N pending images, useful for testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config and inputs, then print planned work without calling the API.",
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


def resolve_output_paths(config: dict[str, Any]) -> tuple[Path, Path]:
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
        output_dir = output_root / output_dir_name
        return output_dir / "captions.jsonl", output_dir / "errors.jsonl"

    output_path = resolve_path(str(config["output_jsonl"]), base_dir)
    error_path = resolve_path(str(config["error_jsonl"]), base_dir)
    return output_path, error_path


def load_config(config_path: Path) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    config = load_json(config_path)
    config["_config_path"] = str(config_path)
    config["_base_dir"] = str(config_path.parent)
    return config


def get_api_key(config: dict[str, Any]) -> str:
    env_name = str(config.get("api_key_env") or "").strip()
    if env_name:
        env_key = os.environ.get(env_name)
        if env_key:
            return env_key

    api_key = str(config.get("api_key") or "").strip()
    if api_key:
        return api_key

    raise CaptionError(
        "Missing API key. Set the configured environment variable or config.api_key."
    )


def read_prompt(config: dict[str, Any]) -> str:
    base_dir = Path(config["_base_dir"])
    prompt_path = resolve_path(str(config["prompt_path"]), base_dir)
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    return prompt + FINAL_JSON_INSTRUCTION


def iter_manifest_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    base_dir = Path(config["_base_dir"])
    manifest_path = resolve_path(str(config["input_manifest"]), base_dir)
    image_dir = resolve_path(str(config["image_dir"]), base_dir)

    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            image_file = raw.get("image_file")
            if not image_file:
                raise CaptionError(
                    f"Manifest line {line_number} has no image_file: {manifest_path}"
                )
            actual_image_path = image_dir / str(image_file)
            record = dict(raw)
            record["_actual_image_path"] = str(actual_image_path)
            record["_record_id"] = str(
                raw.get("example_id") or raw.get("image_file") or actual_image_path
            )
            records.append(record)

    return records


def read_done_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()

    done: set[str] = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = row.get("example_id") or row.get("image_file") or row.get("image_path")
            if record_id:
                done.add(str(record_id))
    return done


def image_to_data_url(path: Path) -> str:
    if not path.exists():
        raise CaptionError(f"Image not found: {path}")
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


def endpoint_url(base_url: str, endpoint: str) -> str:
    normalized_base = base_url.strip().rstrip("/")
    normalized_endpoint = endpoint.strip("/")
    endpoint_parts = normalized_endpoint.split("/")
    base_parts = normalized_base.split("/")
    if base_parts[-len(endpoint_parts) :] == endpoint_parts:
        return normalized_base
    return f"{normalized_base}/{normalized_endpoint}"


def build_responses_payload(
    config: dict[str, Any], prompt: str, image_data_url: str
) -> dict[str, Any]:
    return {
        "model": config["model"],
        "stream": False,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                        "detail": config.get("image_detail", "auto"),
                    },
                ],
            }
        ],
    }


def build_chat_payload(
    config: dict[str, Any], prompt: str, image_data_url: str
) -> dict[str, Any]:
    return {
        "model": config["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url,
                            "detail": config.get("image_detail", "auto"),
                        },
                    },
                ],
            }
        ],
    }


def parse_sse_to_json(text: str) -> dict[str, Any]:
    last_obj: dict[str, Any] | None = None
    last_response: dict[str, Any] | None = None
    done_text: str | None = None
    text_deltas: list[str] = []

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
        response = obj.get("response")
        if isinstance(response, dict):
            last_response = response
        event_type = obj.get("type")
        text_value = obj.get("text")
        delta_value = obj.get("delta")
        if isinstance(event_type, str) and event_type.endswith(".done"):
            if isinstance(text_value, str):
                done_text = text_value
        elif isinstance(delta_value, str):
            text_deltas.append(delta_value)

    if last_response is not None:
        return last_response
    if done_text is not None:
        return {"output_text": done_text}
    if text_deltas:
        return {"output_text": "".join(text_deltas)}
    if last_obj is not None:
        return last_obj
    raise CaptionError("SSE response contains no JSON data event.")


def parse_response_json(response: requests.Response) -> dict[str, Any]:
    content_type = (response.headers.get("Content-Type") or "").lower()
    body_text = response.text
    if "text/event-stream" in content_type or body_text.lstrip().startswith("data:"):
        return parse_sse_to_json(body_text)

    try:
        data = response.json()
    except json.JSONDecodeError as exc:
        body_preview = body_text[:1000]
        raise CaptionError(
            f"API returned non-JSON response ({content_type or 'unknown content type'}): "
            f"{body_preview}"
        ) from exc

    if not isinstance(data, dict):
        raise CaptionError(f"API returned JSON but not an object: {data!r}")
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
            if not isinstance(part, dict):
                continue
            if part.get("type") not in {"output_text", "text"}:
                continue
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    if parts:
        return "".join(parts).strip()

    raise CaptionError(f"Could not extract text from Responses API result: {response_json}")


def extract_chat_text(response_json: dict[str, Any]) -> str:
    try:
        content = response_json["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise CaptionError("Could not extract text from Chat Completions result.") from exc

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(parts).strip()
    raise CaptionError("Unsupported Chat Completions message content format.")


def call_api_once(
    config: dict[str, Any], prompt: str, image_path: Path, api_key: str
) -> tuple[str, dict[str, Any]]:
    api_type = str(config.get("api_type", "responses")).lower()
    image_data_url = image_to_data_url(image_path)

    if api_type == "responses":
        url = endpoint_url(str(config["base_url"]), "responses")
        payload = build_responses_payload(config, prompt, image_data_url)
    elif api_type == "chat":
        url = endpoint_url(str(config["base_url"]), "chat/completions")
        payload = build_chat_payload(config, prompt, image_data_url)
    else:
        raise CaptionError(f"Unsupported api_type: {api_type}")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=float(config.get("request_timeout", 120)),
    )
    if not response.ok:
        raise CaptionError(
            f"API request failed with HTTP {response.status_code}: {response.text[:1000]}"
        )

    response_json = parse_response_json(response)
    if api_type == "responses":
        return extract_responses_text(response_json), response_json
    return extract_chat_text(response_json), response_json


def call_api_with_retries(
    config: dict[str, Any], prompt: str, image_path: Path, api_key: str
) -> tuple[str, dict[str, Any]]:
    max_retries = int(config.get("max_retries", 3))
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return call_api_once(config, prompt, image_path, api_key)
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            sleep_seconds = min(2 ** (attempt - 1), 20)
            time.sleep(sleep_seconds)

    raise CaptionError(str(last_error))


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    fence_match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def parse_model_json(text: str) -> dict[str, Any]:
    cleaned = strip_markdown_fence(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise CaptionError("Model output JSON is not an object.")

    missing = [key for key in REQUIRED_OUTPUT_KEYS if key not in parsed]
    if missing:
        raise CaptionError(f"Model output missing keys: {', '.join(missing)}")

    for key in ("L1", "L2", "L3", "L4"):
        if not isinstance(parsed[key], str):
            raise CaptionError(f"Model output key {key} must be a string.")

    objects = parsed["OBJECTS"]
    if not isinstance(objects, list):
        raise CaptionError("Model output key OBJECTS must be a list.")
    if len(objects) > 10:
        objects = objects[:10]
    parsed["OBJECTS"] = [str(obj).strip() for obj in objects if str(obj).strip()]

    return {key: parsed[key] for key in REQUIRED_OUTPUT_KEYS}


def build_success_row(
    source_record: dict[str, Any],
    caption: dict[str, Any],
    config: dict[str, Any],
    raw_output: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    keep_keys = [
        "example_id",
        "split",
        "image_file",
        "clip_image_text_similarity",
        "text_chunk_count",
        "umap_x",
        "umap_y",
        "cluster_id",
        "distance_to_center",
    ]
    for key in keep_keys:
        if key in source_record:
            row[key] = source_record[key]

    if "image_path" in source_record:
        row["source_image_path"] = source_record["image_path"]
    if "description" in source_record:
        row["source_description"] = source_record["description"]
    if "base_image_path" in source_record:
        row["source_base_image_path"] = source_record["base_image_path"]

    row["image_path"] = source_record["_actual_image_path"]
    row.update(caption)
    row["model"] = config["model"]
    row["api_type"] = config.get("api_type", "responses")
    row["provider"] = config.get("provider", "openai")
    row["raw_output"] = raw_output
    return row


def build_error_row(
    source_record: dict[str, Any],
    config: dict[str, Any],
    error: Exception,
    raw_output: str | None = None,
) -> dict[str, Any]:
    row = {
        "example_id": source_record.get("example_id"),
        "image_file": source_record.get("image_file"),
        "image_path": source_record.get("_actual_image_path"),
        "model": config.get("model"),
        "api_type": config.get("api_type"),
        "provider": config.get("provider"),
        "error": str(error),
        "time": int(time.time()),
    }
    if raw_output is not None:
        row["raw_output"] = raw_output
    return row


def append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def process_one(
    source_record: dict[str, Any],
    config: dict[str, Any],
    prompt: str,
    api_key: str,
) -> dict[str, Any]:
    image_path = Path(source_record["_actual_image_path"])
    raw_output, _response_json = call_api_with_retries(config, prompt, image_path, api_key)
    try:
        caption = parse_model_json(raw_output)
    except Exception as exc:
        raise ModelOutputParseError(str(exc), raw_output) from exc
    return build_success_row(source_record, caption, config, raw_output)


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    base_dir = Path(config["_base_dir"])

    output_path, error_path = resolve_output_paths(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path.parent.mkdir(parents=True, exist_ok=True)

    records = iter_manifest_records(config)
    done_ids = set() if config.get("overwrite") else read_done_ids(output_path)
    pending = [
        record
        for record in records
        if str(record.get("example_id") or record.get("image_file") or record["_actual_image_path"])
        not in done_ids
    ]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Loaded records: {len(records)}")
    print(f"Already done: {len(done_ids)}")
    print(f"Pending: {len(pending)}")
    print(f"Output: {output_path}")
    print(f"Errors: {error_path}")

    if args.dry_run:
        for record in pending[:5]:
            print(f"DRY RUN {record.get('example_id')} -> {record['_actual_image_path']}")
        return 0

    api_key = get_api_key(config)
    prompt = read_prompt(config)
    max_workers = max(1, int(config.get("max_workers", 1)))
    sleep_seconds = float(config.get("sleep_seconds", 0))
    write_lock = threading.Lock()

    success_count = 0
    error_count = 0

    def worker(record: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
        try:
            return True, process_one(record, config, prompt, api_key)
        except Exception as exc:
            raw_output = exc.raw_output if isinstance(exc, ModelOutputParseError) else None
            return False, build_error_row(record, config, exc, raw_output)

    if max_workers == 1:
        for index, record in enumerate(pending, start=1):
            ok, row = worker(record)
            append_jsonl(output_path if ok else error_path, row, write_lock)
            success_count += int(ok)
            error_count += int(not ok)
            print(
                f"[{index}/{len(pending)}] {'OK' if ok else 'ERR'} "
                f"{record.get('example_id') or record.get('image_file')}"
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_record = {executor.submit(worker, record): record for record in pending}
            for index, future in enumerate(
                concurrent.futures.as_completed(future_to_record), start=1
            ):
                record = future_to_record[future]
                ok, row = future.result()
                append_jsonl(output_path if ok else error_path, row, write_lock)
                success_count += int(ok)
                error_count += int(not ok)
                print(
                    f"[{index}/{len(pending)}] {'OK' if ok else 'ERR'} "
                    f"{record.get('example_id') or record.get('image_file')}"
                )

    print(f"Finished. success={success_count}, errors={error_count}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
