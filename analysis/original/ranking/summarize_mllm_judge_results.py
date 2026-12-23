#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import common


VALID_RANKING_LABELS = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize MLLM auxiliary judge rankings.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, default=common.DEFAULT_TABLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.DEFAULT_RESULTS_DIR / "prompt_level_trends")
    parser.add_argument(
        "--output-prefix",
        default="mllm",
        help=(
            "Prefix for summary/per-task output files. Use a model-specific prefix "
            "such as 'minimax_m3' to avoid overwriting the default Qwen-VL MLLM tables."
        ),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def mean_rank_by_level(task_rows: list[dict[str, str]], ranking: list[str]) -> dict[str, float]:
    label_to_level = {row["display_label"]: row.get("hidden_prompt_level", "") for row in task_rows}
    return {label_to_level[label]: float(pos + 1) for pos, label in enumerate(ranking) if label in label_to_level}


def is_valid_abcd_ranking(ranking: object) -> bool:
    return (
        isinstance(ranking, list)
        and len(ranking) == len(VALID_RANKING_LABELS)
        and sorted(str(label).strip().upper() for label in ranking) == VALID_RANKING_LABELS
    )


def summarize_l1_l4(
    tasks_by_id: dict[str, list[dict[str, str]]],
    result_rows: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    level_ranks: dict[str, list[float]] = {level: [] for level in common.LEVEL_ORDER}
    level_pairs = [
        (lower, higher)
        for lower_idx, lower in enumerate(common.LEVEL_ORDER)
        for higher in common.LEVEL_ORDER[lower_idx + 1 :]
    ]
    pairwise_counts = {(lo, hi): [0, 0] for lo, hi in level_pairs}
    l4_top1 = 0
    l1_last = 0
    monotonic = 0
    valid_count = 0
    per_task: list[dict[str, object]] = []
    for result in result_rows:
        if result.get("parse_error"):
            continue
        ranking = json.loads(result["ranking_json"])
        if not is_valid_abcd_ranking(ranking):
            continue
        task_rows = tasks_by_id.get(result["task_id"], [])
        ranks = mean_rank_by_level(task_rows, ranking)
        if set(common.LEVEL_ORDER) - set(ranks):
            continue
        valid_count += 1
        for level in common.LEVEL_ORDER:
            level_ranks[level].append(ranks[level])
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
        per_task.append(
            {
                "task_id": result["task_id"],
                "image_id": result.get("image_id", ""),
                "L1_rank": ranks["L1"],
                "L2_rank": ranks["L2"],
                "L3_rank": ranks["L3"],
                "L4_rank": ranks["L4"],
                "is_monotonic_L1_to_L4": int(is_monotonic),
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

    summary: list[dict[str, object]] = []
    for level in common.LEVEL_ORDER:
        values = level_ranks[level]
        summary.append(
            {
                "evidence_source": "mllm_auxiliary_judge",
                "prompt_level": level,
                "task_count": valid_count,
                "mean_rank": f"{common.mean(values):.8f}",
                "median_rank": f"{common.median(values):.8f}",
                "std_rank": f"{common.stddev(values):.8f}",
                "L4_top1_rate": f"{l4_top1 / valid_count:.8f}" if valid_count else "0.00000000",
                "L1_last_place_rate": f"{l1_last / valid_count:.8f}" if valid_count else "0.00000000",
                "monotonicity_rate": f"{monotonic / valid_count:.8f}" if valid_count else "0.00000000",
            }
        )
    return summary, per_task, pairwise_rows


def summarize_l4_validation(tasks_by_id: dict[str, list[dict[str, str]]], result_rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    pair_count = 0
    correct = 0.0
    top1_hits = 0
    srcc_values: list[float] = []
    kendall_values: list[float] = []
    per_task: list[dict[str, object]] = []
    for result in result_rows:
        if result.get("parse_error"):
            continue
        ranking = json.loads(result["ranking_json"])
        if not is_valid_abcd_ranking(ranking):
            continue
        task_rows = tasks_by_id.get(result["task_id"], [])
        label_to_human_rank = {
            row["display_label"]: float(row["human_rank"])
            for row in task_rows
            if row.get("human_rank", "") != ""
        }
        if len(label_to_human_rank) != 4 or sorted(str(label).strip().upper() for label in ranking) != sorted(label_to_human_rank):
            continue
        mllm_ranks = {label: float(pos + 1) for pos, label in enumerate(ranking)}
        labels = sorted(label_to_human_rank)
        human = [label_to_human_rank[label] for label in labels]
        predicted = [mllm_ranks[label] for label in labels]
        srcc_values.append(common.pearson(human, predicted))

        concordant = 0.0
        discordant = 0.0
        labels_by_human = sorted(labels, key=lambda label: label_to_human_rank[label])
        for i in range(len(labels_by_human)):
            for j in range(i + 1, len(labels_by_human)):
                better = labels_by_human[i]
                worse = labels_by_human[j]
                pair_count += 1
                if mllm_ranks[better] < mllm_ranks[worse]:
                    concordant += 1.0
                    correct += 1.0
                elif mllm_ranks[better] == mllm_ranks[worse]:
                    correct += 0.5
                else:
                    discordant += 1.0
        denom = concordant + discordant
        kendall_values.append((concordant - discordant) / denom if denom else 0.0)
        human_best = min(label_to_human_rank, key=label_to_human_rank.get)
        mllm_best = ranking[0]
        if human_best == mllm_best:
            top1_hits += 1
        per_task.append(
            {
                "task_id": result["task_id"],
                "image_id": result.get("image_id", ""),
                "human_best_label": human_best,
                "mllm_best_label": mllm_best,
                "top1_agreement": int(human_best == mllm_best),
                "srcc": f"{srcc_values[-1]:.8f}",
                "kendall_tau": f"{kendall_values[-1]:.8f}",
            }
        )
    task_count = len(per_task)
    summary = [
        {
            "evidence_source": "mllm_l4_validation",
            "task_count": task_count,
            "pair_count": pair_count,
            "pairwise_accuracy": f"{correct / pair_count:.8f}" if pair_count else "0.00000000",
            "mean_srcc": f"{common.mean(srcc_values):.8f}",
            "median_srcc": f"{common.median(srcc_values):.8f}",
            "mean_kendall_tau": f"{common.mean(kendall_values):.8f}",
            "median_kendall_tau": f"{common.median(kendall_values):.8f}",
            "top1_agreement": f"{top1_hits / task_count:.8f}" if task_count else "0.00000000",
        }
    ]
    return summary, per_task


def main() -> None:
    args = parse_args()
    output_prefix = str(args.output_prefix).strip() or "mllm"
    task_rows = read_csv(args.tasks)
    result_rows = read_csv(args.results)
    if not task_rows or not result_rows:
        raise SystemExit("Task and result CSV files must both contain rows.")
    tasks_by_id: dict[str, list[dict[str, str]]] = {}
    for row in task_rows:
        tasks_by_id.setdefault(row["task_id"], []).append(row)
    mode = task_rows[0].get("judge_mode", "")
    if mode == "l4_validation":
        summary, per_task = summarize_l4_validation(tasks_by_id, result_rows)
        common.write_csv_rows(
            args.table_dir / f"{output_prefix}_l4_validation_summary.csv",
            ["evidence_source", "task_count", "pair_count", "pairwise_accuracy", "mean_srcc", "median_srcc", "mean_kendall_tau", "median_kendall_tau", "top1_agreement"],
            summary,
        )
        common.write_csv_rows(
            args.output_dir / f"{output_prefix}_l4_validation_per_task.csv",
            ["task_id", "image_id", "human_best_label", "mllm_best_label", "top1_agreement", "srcc", "kendall_tau"],
            per_task,
        )
    else:
        summary, per_task, pairwise_rows = summarize_l1_l4(tasks_by_id, result_rows)
        common.write_csv_rows(
            args.table_dir / f"{output_prefix}_l1_l4_auxiliary_summary.csv",
            ["evidence_source", "prompt_level", "task_count", "mean_rank", "median_rank", "std_rank", "L4_top1_rate", "L1_last_place_rate", "monotonicity_rate"],
            summary,
        )
        common.write_csv_rows(
            args.output_dir / f"{output_prefix}_l1_l4_auxiliary_pairwise_win_rates.csv",
            ["comparison", "win_count", "pair_count", "win_rate"],
            pairwise_rows,
        )
        common.write_csv_rows(
            args.output_dir / f"{output_prefix}_l1_l4_auxiliary_per_task.csv",
            ["task_id", "image_id", "L1_rank", "L2_rank", "L3_rank", "L4_rank", "is_monotonic_L1_to_L4"],
            per_task,
        )
    common.write_json(
        args.output_dir / f"{output_prefix}_summary_manifest.json",
        {
            "tasks": str(args.tasks),
            "results": str(args.results),
            "mode": mode,
            "output_prefix": output_prefix,
            "claim_boundary": "MLLM ranking is auxiliary evidence and must not be described as human labels.",
        },
    )


if __name__ == "__main__":
    main()
