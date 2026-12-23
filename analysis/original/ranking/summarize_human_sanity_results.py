#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize L1-L4 human sanity-check rankings."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="CSV with task_id, display_label, hidden_prompt_level, and human_rank columns.",
    )
    parser.add_argument("--table-dir", type=Path, default=common.DEFAULT_TABLE_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=common.DEFAULT_RESULTS_DIR / "prompt_level_trends",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    rows = read_rows(args.annotations)
    if not rows:
        raise SystemExit(f"No annotation rows found in {args.annotations}")
    required = {"task_id", "hidden_prompt_level", "human_rank"}
    missing_cols = required - set(rows[0])
    if missing_cols:
        raise SystemExit(f"Missing required columns: {sorted(missing_cols)}")

    by_task: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)

    valid_tasks: list[list[dict[str, str]]] = []
    skipped: list[str] = []
    for task_id, task_rows in sorted(by_task.items()):
        levels = {row["hidden_prompt_level"] for row in task_rows}
        if set(common.LEVEL_ORDER) - levels:
            skipped.append(f"{task_id}: missing levels {sorted(set(common.LEVEL_ORDER) - levels)}")
            continue
        if any(row.get("human_rank", "") == "" for row in task_rows):
            skipped.append(f"{task_id}: missing human_rank")
            continue
        valid_tasks.append(task_rows)

    level_ranks: dict[str, list[float]] = {level: [] for level in common.LEVEL_ORDER}
    l4_top1 = 0
    l1_last = 0
    monotonic = 0
    level_pairs = [
        (lower, higher)
        for lower_idx, lower in enumerate(common.LEVEL_ORDER)
        for higher in common.LEVEL_ORDER[lower_idx + 1 :]
    ]
    pairwise_counts = {(lo, hi): [0, 0] for lo, hi in level_pairs}
    per_task_rows: list[dict[str, object]] = []

    for task_rows in valid_tasks:
        ranks = {row["hidden_prompt_level"]: float(row["human_rank"]) for row in task_rows}
        for level, rank in ranks.items():
            level_ranks[level].append(rank)
        if ranks["L4"] == 1:
            l4_top1 += 1
        if ranks["L1"] == 4:
            l1_last += 1
        is_monotonic = ranks["L1"] >= ranks["L2"] >= ranks["L3"] >= ranks["L4"]
        if is_monotonic:
            monotonic += 1
        for lo, hi in level_pairs:
            pairwise_counts[(lo, hi)][1] += 1
            if ranks[hi] < ranks[lo]:
                pairwise_counts[(lo, hi)][0] += 1
        per_task_rows.append(
            {
                "task_id": task_rows[0]["task_id"],
                "image_id": task_rows[0].get("image_id", ""),
                "encoder_name": task_rows[0].get("encoder_name", ""),
                "decoder_name": task_rows[0].get("decoder_name", ""),
                "L1_rank": ranks["L1"],
                "L2_rank": ranks["L2"],
                "L3_rank": ranks["L3"],
                "L4_rank": ranks["L4"],
                "is_monotonic_L1_to_L4": int(is_monotonic),
            }
        )

    task_count = len(valid_tasks)
    summary_rows: list[dict[str, object]] = []
    for level in common.LEVEL_ORDER:
        values = level_ranks[level]
        summary_rows.append(
            {
                "evidence_source": "small_human_sanity_check",
                "prompt_level": level,
                "task_count": task_count,
                "mean_rank": f"{common.mean(values):.8f}",
                "median_rank": f"{common.median(values):.8f}",
                "std_rank": f"{common.stddev(values):.8f}",
                "L4_top1_rate": f"{l4_top1 / task_count:.8f}" if task_count else "0.00000000",
                "L1_last_place_rate": f"{l1_last / task_count:.8f}" if task_count else "0.00000000",
                "monotonicity_rate": f"{monotonic / task_count:.8f}" if task_count else "0.00000000",
            }
        )

    pairwise_rows: list[dict[str, object]] = []
    for (lo, hi), (wins, total) in pairwise_counts.items():
        pairwise_rows.append(
            {
                "comparison": f"{hi}>{lo}",
                "win_count": wins,
                "pair_count": total,
                "win_rate": f"{wins / total:.8f}" if total else "0.00000000",
            }
        )

    common.write_csv_rows(
        args.table_dir / "human_sanity_l1_l4_summary.csv",
        [
            "evidence_source",
            "prompt_level",
            "task_count",
            "mean_rank",
            "median_rank",
            "std_rank",
            "L4_top1_rate",
            "L1_last_place_rate",
            "monotonicity_rate",
        ],
        summary_rows,
    )
    common.write_csv_rows(
        args.output_dir / "human_sanity_pairwise_win_rates.csv",
        ["comparison", "win_count", "pair_count", "win_rate"],
        pairwise_rows,
    )
    common.write_csv_rows(
        args.output_dir / "human_sanity_per_task.csv",
        ["task_id", "image_id", "encoder_name", "decoder_name", "L1_rank", "L2_rank", "L3_rank", "L4_rank", "is_monotonic_L1_to_L4"],
        per_task_rows,
    )
    common.write_json(
        args.output_dir / "human_sanity_summary_manifest.json",
        {
            "input_annotations": str(args.annotations),
            "valid_task_count": task_count,
            "skipped": skipped,
            "claim_boundary": "This is a small human sanity check, not a full L1-L4 human benchmark.",
        },
    )


if __name__ == "__main__":
    main()
