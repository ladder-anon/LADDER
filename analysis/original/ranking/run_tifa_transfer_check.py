#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import time
import urllib.error
from pathlib import Path

import common
import run_mllm_auxiliary_judge as judge


DEFAULT_TASKS = (
    common.VERSION_DIR / "experiments" / "prompt_level_trends" / "human_sanity_tasks.csv"
)
DEFAULT_OUTPUT = (
    common.VERSION_DIR
    / "experiments"
    / "prior_metric_transfers"
    / "tifa_transfer_results.csv"
)
DEFAULT_QUESTION_CONFIG = (
    common.VERSION_DIR / "configs" / "mllm_judge_config.longcat.tifa.local.json"
)
DEFAULT_VQA_CONFIG = common.VERSION_DIR / "configs" / "mllm_judge_config.minimax_m3.local.json"
STEP5_DIR = common.PROJECT_DIR / "step5-samGenPic" / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a TIFA-style two-stage transfer check on existing human-sanity image-text pairs. "
            "Questions are generated from text only; a separate visual model answers them."
        )
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--question-config", type=Path, default=DEFAULT_QUESTION_CONFIG)
    parser.add_argument(
        "--question-cache-dir",
        type=Path,
        default=None,
        help="Optional raw-result directory from which valid LongCat responses may be reused.",
    )
    parser.add_argument("--vqa-config", type=Path, default=DEFAULT_VQA_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--questions-per-image", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N remaining tasks.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--question-workers",
        type=int,
        default=1,
        help="Number of LongCat question-generation requests to run concurrently.",
    )
    parser.add_argument(
        "--questions-only",
        action="store_true",
        help="Generate and cache LongCat questions without running MiniMax VQA.",
    )
    parser.add_argument(
        "--vqa-workers",
        type=int,
        default=1,
        help="Number of MiniMax single-image requests to run concurrently within each task.",
    )
    parser.add_argument(
        "--vqa-timeout-seconds",
        type=int,
        default=None,
        help="Optional MiniMax request-timeout override for this run.",
    )
    parser.add_argument(
        "--vqa-max-retries",
        type=int,
        default=None,
        help="Optional MiniMax retry-count override for this run.",
    )
    parser.add_argument(
        "--vqa-chunk-size",
        type=int,
        default=None,
        help="Optionally answer each image's questions in smaller cached chunks.",
    )
    parser.add_argument("--progress-every", type=int, default=5)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def metadata_path(row: dict[str, str]) -> Path:
    return (
        STEP5_DIR
        / row["encoder_name"]
        / row["hidden_prompt_level"]
        / row["decoder_name"]
        / "metadata.jsonl"
    )


def attach_source_descriptions(rows: list[dict[str, str]]) -> None:
    metadata_cache: dict[Path, dict[str, dict[str, object]]] = {}
    caption_cache: dict[Path, dict[str, str]] = {}
    for row in rows:
        path = metadata_path(row)
        if path not in metadata_cache:
            metadata_cache[path] = {
                str(item["image_id"]): item for item in read_jsonl(path)
            }
        metadata = metadata_cache[path].get(row["image_id"])
        if metadata is None:
            raise RuntimeError(f"Missing metadata for {row['task_id']} {row['display_label']}")
        caption_path = Path(str(metadata.get("source_caption_path", "")))
        if caption_path not in caption_cache:
            caption_cache[caption_path] = {
                str(item["example_id"]): str(item.get("source_description", ""))
                for item in read_jsonl(caption_path)
            }
        row["source_description"] = caption_cache[caption_path].get(row["image_id"], "")
        if not row["source_description"]:
            raise RuntimeError(
                f"Missing source description for {row['task_id']} {row['display_label']}"
            )


def active_config(path: Path, *, max_tokens: int, response_format_json: bool) -> dict[str, object]:
    config = common.read_json(path)
    if not isinstance(config, dict):
        raise RuntimeError(f"Config must be a JSON object: {path}")
    endpoints = judge.endpoint_configs(config)
    resolved = dict(endpoints[0])
    resolved["max_tokens"] = max_tokens
    resolved["response_format_json"] = response_format_json
    return resolved


def call_with_retries(config: dict[str, object], messages: list[dict[str, object]]) -> dict[str, object]:
    retries = int(config.get("max_retries", 3))
    sleep_seconds = float(config.get("retry_sleep_seconds", 2.0))
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            return judge.chat_completion(config, messages)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()
            detail = body[:1000] if body else str(exc)
            last_error = f"attempt_{attempt}: HTTP {exc.code}: {detail}"
            if attempt < retries:
                time.sleep(sleep_seconds)
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            last_error = f"attempt_{attempt}: {exc}"
            if attempt < retries:
                time.sleep(sleep_seconds)
    raise RuntimeError(last_error)


def question_messages(
    task_id: str, source_description: str, questions_per_image: int
) -> list[dict[str, object]]:
    system = (
        "Generate TIFA-style visual question-answer items from descriptions only. "
        "Do not assume access to any image. Questions must test explicit, visually verifiable claims. "
        "Prefer objects, attributes, counts, materials, and spatial relations that the description states. "
        "Avoid subjective quality, identity guessing, and facts not visible in an image. "
        "Return the final JSON immediately without analysis or explanation."
    )
    user = {
        "instruction": (
            f"Produce exactly {questions_per_image} multiple-choice questions for this description. "
            "Each question must have four distinct choices, exactly one correct choice, and a category. "
            "Vary the correct-answer position across questions. "
            "Return JSON only as {\"task_id\":...,\"questions\":["
            "{\"question\":...,\"choices\":[...],\"answer_index\":0-3,\"category\":...}]}."
        ),
        "task_id": task_id,
        "description": source_description,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def normalize_questions(
    data: dict[str, object], questions_per_image: int
) -> list[dict[str, object]]:
    questions = data.get("questions")
    if not isinstance(questions, list):
        raise ValueError("missing_questions")
    normalized: list[dict[str, object]] = []
    for question in questions:
        if not isinstance(question, dict):
            continue
        choices = question.get("choices")
        try:
            answer_index = int(question.get("answer_index", -1))
        except (TypeError, ValueError):
            answer_index = -1
        if (
            not isinstance(question.get("question"), str)
            or not isinstance(choices, list)
            or len(choices) != 4
            or not all(isinstance(choice, str) and choice.strip() for choice in choices)
            or answer_index not in range(4)
        ):
            continue
        normalized.append(
            {
                "question": str(question["question"]).strip(),
                "choices": [str(choice).strip() for choice in choices],
                "answer_index": answer_index,
                "category": str(question.get("category", "other")).strip() or "other",
            }
        )
    if len(normalized) != questions_per_image:
        raise ValueError(f"invalid_question_count:{len(normalized)}")
    return normalized


def balance_question_options(
    task_id: str, questions: list[dict[str, object]]
) -> list[dict[str, object]]:
    seed = int.from_bytes(hashlib.sha256(task_id.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    offset = seed % 4
    targets = [(offset + index) % 4 for index in range(len(questions))]
    rng.shuffle(targets)
    balanced: list[dict[str, object]] = []
    for question, target in zip(questions, targets):
        choices = list(question["choices"])
        answer_index = int(question["answer_index"])
        correct = choices.pop(answer_index)
        rng.shuffle(choices)
        choices.insert(target, correct)
        balanced.append(
            {
                **question,
                "choices": choices,
                "answer_index": target,
            }
        )
    return balanced


def vqa_messages(
    row: dict[str, str], questions: list[dict[str, object]], config: dict[str, object]
) -> list[dict[str, object]]:
    candidate_id = row["candidate_id"]
    visible_questions = [
        {
            "question_index": index,
            "question": question["question"],
            "choices": question["choices"],
        }
        for index, question in enumerate(questions)
    ]
    content: list[dict[str, object]] = [
        {
            "type": "text",
            "text": (
                "Answer each multiple-choice question using only the following image. "
                "Return the zero-based choice index. Do not skip any question and do not explain."
            ),
        },
        judge.image_url_content(row["generated_path"], config),
        {
            "type": "text",
            "text": json.dumps(visible_questions, ensure_ascii=False),
        },
        {
            "type": "text",
            "text": json.dumps(
                {
                    "instruction": (
                        f"Return JSON only. The selections array must contain exactly "
                        f"{len(questions)} integers in question_index order, one for every "
                        "question from 0 through "
                        f"{len(questions) - 1}. Verify the count before answering."
                    ),
                    "schema": {
                        "candidate_id": candidate_id,
                        "selections": [0 for _ in questions],
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]
    return [
        {
            "role": "system",
            "content": "You are a visual multiple-choice question answering system.",
        },
        {"role": "user", "content": content},
    ]


def normalize_answer(
    data: dict[str, object], expected_id: str, questions_per_image: int
) -> list[int]:
    candidate_id = str(data.get("candidate_id", ""))
    selections = data.get("selections")
    if (candidate_id and candidate_id != expected_id) or not isinstance(selections, list):
        raise ValueError(f"invalid_answer_candidate:{candidate_id}")
    try:
        values = [int(value) for value in selections]
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_answer_values") from exc
    if len(values) != questions_per_image or not all(value in range(4) for value in values):
        raise ValueError(f"invalid_answer_count_or_range:{len(values)}")
    return values


def load_answer_json(text: str) -> tuple[dict[str, object] | None, str]:
    data, error = judge.load_json_object(text)
    if data is not None:
        return data, ""
    try:
        selections = json.loads(text)
    except json.JSONDecodeError:
        selections = None
    if isinstance(selections, list):
        return {"selections": selections}, ""
    decoder = json.JSONDecoder()
    recovered: list[object] | None = None
    for index, char in enumerate(text):
        if char != "[":
            continue
        try:
            selections, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(selections, list):
            recovered = selections
    if recovered is not None:
        return {"selections": recovered}, ""
    return None, error


def load_answer_response(
    response: dict[str, object],
) -> tuple[dict[str, object] | None, str]:
    texts = [judge.response_text(response)]
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("reasoning"), str):
            texts.append(str(message["reasoning"]))
    last_error = "missing_answer"
    for text in texts:
        data, error = load_answer_json(text)
        if data is not None:
            return data, ""
        last_error = error
    return None, last_error


def normalize_answer_response(
    response: dict[str, object], expected_id: str, questions_per_image: int
) -> list[int]:
    texts = [judge.response_text(response)]
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("reasoning"), str):
            texts.append(str(message["reasoning"]))
    last_error = "missing_answer"
    for text in texts:
        data, error = load_answer_json(text)
        if data is None:
            last_error = error
            continue
        try:
            return normalize_answer(data, expected_id, questions_per_image)
        except ValueError as exc:
            last_error = str(exc)
    raise ValueError(last_error)


def run_vqa_candidate(
    row: dict[str, str],
    questions: list[dict[str, object]],
    config: dict[str, object],
    raw_dir: Path,
    chunk_size: int | None,
) -> tuple[str, dict[str, object] | None, str]:
    candidate_id = row["candidate_id"]
    try:
        if chunk_size is None or chunk_size >= len(questions):
            response = call_with_retries(config, vqa_messages(row, questions, config))
        else:
            selections: list[int] = []
            chunk_files: list[str] = []
            for start in range(0, len(questions), chunk_size):
                chunk = questions[start : start + chunk_size]
                chunk_path = raw_dir / (
                    f"{candidate_id}_vqa_chunk_{start:02d}_{start + len(chunk) - 1:02d}.json"
                )
                chunk_response: dict[str, object] | None = None
                if chunk_path.exists():
                    cached = common.read_json(chunk_path)
                    if isinstance(cached, dict):
                        try:
                            chunk_selections = normalize_answer_response(
                                cached, candidate_id, len(chunk)
                            )
                            selections.extend(chunk_selections)
                            chunk_files.append(chunk_path.name)
                            continue
                        except ValueError:
                            pass
                chunk_response = call_with_retries(
                    config, vqa_messages(row, chunk, config)
                )
                common.write_json(chunk_path, chunk_response)
                selections.extend(
                    normalize_answer_response(chunk_response, candidate_id, len(chunk))
                )
                chunk_files.append(chunk_path.name)
            response = {
                "model": config.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "candidate_id": candidate_id,
                                    "selections": selections,
                                }
                            ),
                        },
                    }
                ],
                "tifa_chunk_files": chunk_files,
            }
    except Exception as exc:
        return candidate_id, None, f"{type(exc).__name__}: {exc}"
    return candidate_id, response, ""


def task_source_description(task_id: str, task_rows: list[dict[str, str]]) -> str:
    if len(task_rows) != 4:
        raise ValueError(f"expected_4_candidates_got_{len(task_rows)}")
    image_ids = {row["image_id"] for row in task_rows}
    source_descriptions = {row["source_description"] for row in task_rows}
    if len(image_ids) != 1 or len(source_descriptions) != 1:
        raise ValueError(f"{task_id}:task_candidates_do_not_share_one_reference")
    return next(iter(source_descriptions))


def questions_from_response(
    response: dict[str, object], task_id: str, questions_per_image: int
) -> list[dict[str, object]]:
    data, error = judge.load_json_object(judge.response_text(response))
    if data is None:
        raise ValueError(error)
    return balance_question_options(
        task_id, normalize_questions(data, questions_per_image)
    )


def prepare_task_questions(
    task_id: str,
    task_rows: list[dict[str, str]],
    config: dict[str, object],
    raw_dir: Path,
    question_cache_dir: Path | None,
    questions_per_image: int,
    resume: bool,
    dry_run: bool,
) -> tuple[str, list[dict[str, object]], str]:
    try:
        source_description = task_source_description(task_id, task_rows)
        raw_path = raw_dir / f"{task_id}_questions.json"
        messages = question_messages(task_id, source_description, questions_per_image)
        if dry_run:
            common.write_json(raw_path, {"messages": messages})
            return task_id, [], "dry_run_no_api_call"
        cache_paths: list[Path] = []
        if resume:
            cache_paths.append(raw_path)
        if question_cache_dir is not None:
            cache_paths.append(question_cache_dir / raw_path.name)
        for cache_path in cache_paths:
            if not cache_path.exists():
                continue
            try:
                cached = common.read_json(cache_path)
                if isinstance(cached, dict):
                    questions = questions_from_response(
                        cached, task_id, questions_per_image
                    )
                    if cache_path != raw_path:
                        common.write_json(raw_path, cached)
                    return task_id, questions, ""
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        response = call_with_retries(config, messages)
        common.write_json(raw_path, response)
        return task_id, questions_from_response(
            response, task_id, questions_per_image
        ), ""
    except Exception as exc:
        return task_id, [], f"{type(exc).__name__}: {exc}"


def completed_tasks(path: Path) -> set[str]:
    if not path.exists():
        return set()
    by_task: dict[str, dict[str, dict[str, str]]] = {}
    for row in read_csv(path):
        by_task.setdefault(row["task_id"], {})[row["candidate_id"]] = row
    return {
        task_id
        for task_id, candidates in by_task.items()
        if len(candidates) == 4
        and all(
            not row.get("parse_error") and row.get("tifa_transfer_score")
            for row in candidates.values()
        )
    }


def main() -> None:
    args = parse_args()
    if args.questions_per_image < 1:
        raise SystemExit("--questions-per-image must be >= 1")
    if args.question_workers < 1:
        raise SystemExit("--question-workers must be >= 1")
    if args.vqa_workers < 1:
        raise SystemExit("--vqa-workers must be >= 1")
    if args.vqa_timeout_seconds is not None and args.vqa_timeout_seconds < 1:
        raise SystemExit("--vqa-timeout-seconds must be >= 1")
    if args.vqa_max_retries is not None and args.vqa_max_retries < 1:
        raise SystemExit("--vqa-max-retries must be >= 1")
    if args.vqa_chunk_size is not None and args.vqa_chunk_size < 1:
        raise SystemExit("--vqa-chunk-size must be >= 1")
    rows = read_csv(args.tasks)
    for row in rows:
        row["candidate_id"] = f"{row['task_id']}__{row['display_label']}"
    attach_source_descriptions(rows)
    by_task: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    completed = completed_tasks(args.output) if args.resume else set()
    task_items = [item for item in sorted(by_task.items()) if item[0] not in completed]
    if args.limit is not None:
        task_items = task_items[: args.limit]

    question_config = active_config(args.question_config, max_tokens=8000, response_format_json=False)
    vqa_config = active_config(args.vqa_config, max_tokens=1800, response_format_json=False)
    if args.vqa_timeout_seconds is not None:
        vqa_config["timeout_seconds"] = args.vqa_timeout_seconds
    if args.vqa_max_retries is not None:
        vqa_config["max_retries"] = args.vqa_max_retries
    vqa_config["reencode_images_as_jpeg"] = True
    vqa_config["jpeg_quality"] = 72
    common.ensure_dir(args.output.parent)
    raw_dir = common.ensure_dir(args.output.with_suffix(""))
    question_results: dict[str, tuple[list[dict[str, object]], str]] = {}
    question_worker_count = min(args.question_workers, max(1, len(task_items)))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=question_worker_count
    ) as executor:
        prepared_questions = executor.map(
            lambda item: prepare_task_questions(
                item[0],
                item[1],
                question_config,
                raw_dir,
                args.question_cache_dir,
                args.questions_per_image,
                args.resume,
                args.dry_run,
            ),
            task_items,
        )
        for question_index, (task_id, questions, error) in enumerate(
            prepared_questions, 1
        ):
            question_results[task_id] = (questions, error)
            if args.progress_every > 0 and (
                question_index % args.progress_every == 0
                or question_index == len(task_items)
            ):
                print(
                    f"[questions {question_index}/{len(task_items)}] task={task_id} "
                    f"status={error or 'ok'}",
                    flush=True,
                )
    if args.questions_only:
        return

    fieldnames = [
        "task_id",
        "candidate_id",
        "image_id",
        "encoder_name",
        "decoder_name",
        "prompt_level",
        "generated_path",
        "question_source",
        "reference_description",
        "question_model",
        "vqa_model",
        "question_count",
        "correct_count",
        "tifa_transfer_score",
        "questions_json",
        "selections_json",
        "parse_error",
    ]
    mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(mode, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        for task_index, (task_id, task_rows) in enumerate(task_items, 1):
            questions, parse_error = question_results[task_id]
            selections: dict[str, list[int]] = {}
            candidate_errors: dict[str, str] = {}
            try:
                if not parse_error:
                    sorted_rows = sorted(task_rows, key=lambda item: item["candidate_id"])
                    pending_rows: list[dict[str, str]] = []
                    for row in sorted_rows:
                        candidate_id = row["candidate_id"]
                        raw_path = raw_dir / f"{candidate_id}_vqa.json"
                        if args.resume and raw_path.exists():
                            try:
                                cached = common.read_json(raw_path)
                                if isinstance(cached, dict):
                                    selections[candidate_id] = normalize_answer_response(
                                        cached,
                                        candidate_id,
                                        args.questions_per_image,
                                    )
                                    continue
                            except (OSError, ValueError, json.JSONDecodeError):
                                pass
                        pending_rows.append(row)

                    worker_count = min(args.vqa_workers, max(1, len(pending_rows)))
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=worker_count
                    ) as executor:
                        vqa_results = executor.map(
                            lambda row: run_vqa_candidate(
                                row,
                                questions,
                                vqa_config,
                                raw_dir,
                                args.vqa_chunk_size,
                            ),
                            pending_rows,
                        )
                        for candidate_id, vqa_response, vqa_error in vqa_results:
                            if vqa_response is None:
                                candidate_errors[candidate_id] = vqa_error
                                continue
                            common.write_json(
                                raw_dir / f"{candidate_id}_vqa.json", vqa_response
                            )
                            try:
                                selections[candidate_id] = normalize_answer_response(
                                    vqa_response,
                                    candidate_id,
                                    args.questions_per_image,
                                )
                            except ValueError as exc:
                                candidate_errors[candidate_id] = f"ValueError: {exc}"
            except Exception as exc:
                parse_error = f"{type(exc).__name__}: {exc}"

            for row in task_rows:
                candidate_id = row["candidate_id"]
                candidate_selections = selections.get(candidate_id, [])
                row_error = parse_error or candidate_errors.get(candidate_id, "")
                correct = sum(
                    selected == int(question["answer_index"])
                    for selected, question in zip(candidate_selections, questions)
                )
                total = len(questions) if candidate_selections else 0
                writer.writerow(
                    {
                        "task_id": task_id,
                        "candidate_id": candidate_id,
                        "image_id": row["image_id"],
                        "encoder_name": row["encoder_name"],
                        "decoder_name": row["decoder_name"],
                        "prompt_level": row["hidden_prompt_level"],
                        "generated_path": row["generated_path"],
                        "question_source": "original_docci_source_description",
                        "reference_description": row["source_description"],
                        "question_model": question_config.get("model", ""),
                        "vqa_model": vqa_config.get("model", ""),
                        "question_count": total,
                        "correct_count": correct,
                        "tifa_transfer_score": f"{correct / total:.8f}" if total else "",
                        "questions_json": json.dumps(questions, ensure_ascii=False),
                        "selections_json": json.dumps(candidate_selections),
                        "parse_error": row_error,
                    }
                )
            handle.flush()
            if args.progress_every > 0 and (
                task_index % args.progress_every == 0 or task_index == len(task_items)
            ):
                print(
                    f"[{task_index}/{len(task_items)}] task={task_id} "
                    f"status={parse_error or (f'{len(candidate_errors)} candidate failures' if candidate_errors else 'ok')}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
