#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create randomized four-way tasks for MLLM auxiliary judging."
    )
    parser.add_argument("--mode", choices=["l4_validation", "l1_l4_auxiliary"], required=True)
    parser.add_argument("--human-rankings", type=Path, default=common.DEFAULT_HUMAN_RANKINGS)
    parser.add_argument("--scores", type=Path, default=common.DEFAULT_TABLE_DIR / "full_benchmark_diagnostic_scores.csv")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-tasks", type=int, default=0, help="0 means keep all available tasks.")
    parser.add_argument(
        "--exclude-image-ids-from",
        type=Path,
        default=None,
        help="Optional task CSV whose image_id values should be excluded from l1_l4_auxiliary tasks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def default_output(mode: str) -> Path:
    if mode == "l4_validation":
        return common.DEFAULT_RESULTS_DIR / "prompt_level_trends" / "mllm_l4_validation_tasks.csv"
    return common.DEFAULT_RESULTS_DIR / "prompt_level_trends" / "mllm_l1_l4_auxiliary_tasks.csv"


def read_image_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    rows = read_csv(path)
    return {row["image_id"] for row in rows if row.get("image_id")}


def make_l4_validation_rows(path: Path, seed: int, max_tasks: int) -> list[dict[str, object]]:
    rows = read_csv(path)
    by_task: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("prompt_level") == "L4" and row.get("metric_status", "success") == "success":
            by_task.setdefault(row["task_id"], []).append(row)

    rng = random.Random(seed)
    task_ids = sorted(task_id for task_id, task_rows in by_task.items() if len(task_rows) == 4)
    rng.shuffle(task_ids)
    if max_tasks > 0:
        task_ids = task_ids[:max_tasks]

    out: list[dict[str, object]] = []
    for task_id in task_ids:
        task_rows = by_task[task_id][:]
        rng.shuffle(task_rows)
        for idx, row in enumerate(task_rows, 1):
            out.append(
                {
                    "task_id": task_id,
                    "judge_mode": "l4_validation",
                    "image_id": row["image_id"],
                    "display_label": chr(ord("A") + idx - 1),
                    "candidate_id": row.get("candidate_img_id", ""),
                    "hidden_prompt_level": "L4",
                    "human_rank": row.get("human_rank", ""),
                    "encoder_name": row.get("encoder_name", ""),
                    "decoder_name": row.get("decoder_name", ""),
                    "generated_path": row.get("generated_path", ""),
                    "original_path": row.get("original_path", ""),
                }
            )
    return out


def make_l1_l4_rows(path: Path, seed: int, max_tasks: int, exclude_image_ids: set[str] | None = None) -> list[dict[str, object]]:
    exclude_image_ids = exclude_image_ids or set()
    rows = read_csv(path)
    by_group: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        level = row.get("prompt_level")
        if level in common.LEVEL_ORDER and row.get("image_id") not in exclude_image_ids:
            key = (row["image_id"], row["encoder_name"], row["decoder_name"])
            by_group.setdefault(key, {})[level] = row

    rng = random.Random(seed)
    groups = [key for key, by_level in by_group.items() if all(level in by_level for level in common.LEVEL_ORDER)]
    rng.shuffle(groups)
    if max_tasks > 0:
        groups = groups[:max_tasks]

    out: list[dict[str, object]] = []
    for task_index, key in enumerate(groups, 1):
        image_id, encoder_name, decoder_name = key
        task_id = f"MLLML{task_index:05d}"
        items = [(level, by_group[key][level]) for level in common.LEVEL_ORDER]
        rng.shuffle(items)
        for idx, (level, row) in enumerate(items, 1):
            out.append(
                {
                    "task_id": task_id,
                    "judge_mode": "l1_l4_auxiliary",
                    "image_id": image_id,
                    "display_label": chr(ord("A") + idx - 1),
                    "candidate_id": row.get("row_id", ""),
                    "hidden_prompt_level": level,
                    "human_rank": "",
                    "encoder_name": encoder_name,
                    "decoder_name": decoder_name,
                    "generated_path": row.get("generated_path", ""),
                    "original_path": row.get("original_path", ""),
                }
            )
    return out


def main() -> None:
    args = parse_args()
    output = args.output or default_output(args.mode)
    if args.mode == "l4_validation":
        rows = make_l4_validation_rows(args.human_rankings, args.seed, args.max_tasks)
        source = str(args.human_rankings)
        exclude_image_ids: set[str] = set()
    else:
        exclude_image_ids = read_image_ids(args.exclude_image_ids_from)
        rows = make_l1_l4_rows(args.scores, args.seed, args.max_tasks, exclude_image_ids=exclude_image_ids)
        source = str(args.scores)
    common.write_csv_rows(
        output,
        [
            "task_id",
            "judge_mode",
            "image_id",
            "display_label",
            "candidate_id",
            "hidden_prompt_level",
            "human_rank",
            "encoder_name",
            "decoder_name",
            "generated_path",
            "original_path",
        ],
        rows,
    )
    common.write_json(
        output.with_suffix(".manifest.json"),
        {
            "mode": args.mode,
            "source": source,
            "output": str(output),
            "seed": args.seed,
            "task_count": len({row["task_id"] for row in rows}),
            "candidate_count": len(rows),
            "excluded_image_id_count": len(exclude_image_ids),
            "exclude_image_ids_from": str(args.exclude_image_ids_from) if args.exclude_image_ids_from else "",
            "boundary": "MLLM results are auxiliary judgments, not human labels.",
        },
    )


if __name__ == "__main__":
    main()
