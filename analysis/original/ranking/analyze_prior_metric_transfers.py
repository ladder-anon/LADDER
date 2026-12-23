#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import common


DEFAULT_TASKS = (
    common.VERSION_DIR / "experiments" / "prompt_level_trends" / "human_sanity_tasks.csv"
)
DEFAULT_ANNOTATIONS = (
    common.VERSION_DIR
    / "experiments"
    / "prompt_level_trends"
    / "human_sanity_annotations.csv"
)
DEFAULT_SCORES = common.DEFAULT_TABLE_DIR / "full_benchmark_diagnostic_scores.csv"
DEFAULT_TIFA = (
    common.VERSION_DIR
    / "experiments"
    / "prior_metric_transfers"
    / "tifa_transfer_balanced_results.csv"
)
DEFAULT_OUTPUT_DIR = common.VERSION_DIR / "experiments" / "prior_metric_transfers"
STEP5_DIR = common.PROJECT_DIR / "step5-samGenPic" / "outputs"

METRIC_SPECS = [
    ("text_image_clip", "Text-image CLIP", "clip_T_G_global"),
    ("reference_clip", "Reference CLIP", "clip_I_G_global"),
    ("reference_dino", "Reference DINO", "dino_I_G_global"),
    ("lpips_quality", "LPIPS quality", "lpips_I_G_global_quality"),
    ("tifa_style_qa", "TIFA-style QA", "tifa_transfer_score"),
    (
        "geneval_style_object_presence",
        "GenEval-style object presence",
        "geneval_style_object_presence",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze same-sample transfers of TIFA, GenEval, and Image Regeneration protocols."
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--tifa", type=Path, default=DEFAULT_TIFA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260724)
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


def optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def phrase_tokens(value: object) -> tuple[str, ...]:
    stop = {"a", "an", "the", "of", "on", "in", "at", "to", "with"}
    tokens = [
        normalize_token(token)
        for token in re.findall(r"[a-z0-9]+", str(value).lower())
        if token not in stop
    ]
    return tuple(tokens)


def phrases_match(requested: tuple[str, ...], detected: tuple[str, ...]) -> bool:
    if not requested or not detected:
        return False
    requested_set = set(requested)
    detected_set = set(detected)
    if requested_set == detected_set:
        return True
    if requested_set <= detected_set or detected_set <= requested_set:
        return True
    union = requested_set | detected_set
    return len(requested_set & detected_set) / len(union) >= 0.5


def metadata_path(row: dict[str, str]) -> Path:
    return (
        STEP5_DIR
        / row["encoder_name"]
        / row["hidden_prompt_level"]
        / row["decoder_name"]
        / "metadata.jsonl"
    )


def object_presence_scores(rows: list[dict[str, str]]) -> tuple[dict[str, float], int]:
    metadata_cache: dict[Path, dict[str, dict[str, object]]] = {}
    scores: dict[str, float] = {}
    inconsistent_object_sets = 0
    objects_by_task: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for row in rows:
        path = metadata_path(row)
        if path not in metadata_cache:
            metadata_cache[path] = {
                str(item["image_id"]): item for item in read_jsonl(path)
            }
        metadata = metadata_cache[path].get(row["image_id"])
        if metadata is None:
            raise RuntimeError(f"Missing Step-5 metadata for {row['candidate_id']}")
        requested = []
        seen_requested: set[tuple[str, ...]] = set()
        for value in metadata.get("objects", []):
            tokens = phrase_tokens(value)
            if tokens and tokens not in seen_requested:
                requested.append(tokens)
                seen_requested.add(tokens)
        detected = [
            phrase_tokens(item.get("phrase", ""))
            for item in metadata.get("detections", [])
            if isinstance(item, dict)
        ]
        matched = sum(
            any(phrases_match(requested_phrase, detected_phrase) for detected_phrase in detected)
            for requested_phrase in requested
        )
        scores[row["candidate_id"]] = matched / len(requested) if requested else 0.0
        objects_by_task[row["task_id"]].add(tuple(sorted(seen_requested)))
    inconsistent_object_sets = sum(len(values) > 1 for values in objects_by_task.values())
    return scores, inconsistent_object_sets


def latest_tifa_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    latest: dict[str, dict[str, str]] = {}
    for row in read_csv(path):
        latest[row["candidate_id"]] = row
    return {
        candidate_id: float(row["tifa_transfer_score"])
        for candidate_id, row in latest.items()
        if not row.get("parse_error") and row.get("tifa_transfer_score")
    }


def quantile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_tasks(task_rows: list[list[dict[str, object]]], metric: str) -> dict[str, float]:
    pair_count = 0
    pair_credit = 0.0
    tied_pair_count = 0
    untied_pair_correct = 0
    srcc_values: list[float] = []
    kendall_values: list[float] = []
    top1_credit = 0.0
    for rows in task_rows:
        ordered = sorted(rows, key=lambda row: int(row["human_rank"]))
        scores = [float(row[metric]) for row in ordered]
        predicted_ranks = common.average_ranks_from_scores(scores)
        human_ranks = [float(row["human_rank"]) for row in ordered]
        srcc_values.append(common.pearson(human_ranks, predicted_ranks))
        concordant = 0.0
        discordant = 0.0
        ties = 0.0
        for better in range(len(ordered)):
            for worse in range(better + 1, len(ordered)):
                pair_count += 1
                if scores[better] > scores[worse]:
                    concordant += 1.0
                    pair_credit += 1.0
                    untied_pair_correct += 1
                elif scores[better] < scores[worse]:
                    discordant += 1.0
                else:
                    ties += 1.0
                    pair_credit += 0.5
                    tied_pair_count += 1
        denominator = concordant + discordant + ties
        kendall_values.append(
            (concordant - discordant) / denominator if denominator else 0.0
        )
        best = max(scores)
        predicted_best = [index for index, score in enumerate(scores) if score == best]
        if 0 in predicted_best:
            top1_credit += 1.0 / len(predicted_best)
    return {
        "task_count": float(len(task_rows)),
        "pair_count": float(pair_count),
        "pairwise_accuracy": pair_credit / pair_count if pair_count else 0.0,
        "tied_pair_count": float(tied_pair_count),
        "tied_pair_rate": tied_pair_count / pair_count if pair_count else 0.0,
        "untied_pair_count": float(pair_count - tied_pair_count),
        "untied_pairwise_accuracy": (
            untied_pair_correct / (pair_count - tied_pair_count)
            if pair_count > tied_pair_count
            else 0.0
        ),
        "mean_srcc": common.mean(srcc_values),
        "mean_kendall_tau": common.mean(kendall_values),
        "top1_agreement": top1_credit / len(task_rows) if task_rows else 0.0,
    }


def bootstrap_intervals(
    task_rows: list[list[dict[str, object]]],
    metric: str,
    samples: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    if samples <= 0 or not task_rows:
        return {}
    by_image: dict[str, list[list[dict[str, object]]]] = defaultdict(list)
    for rows in task_rows:
        by_image[str(rows[0]["image_id"])].append(rows)
    image_ids = sorted(by_image)
    rng = random.Random(seed)
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sampled_tasks: list[list[dict[str, object]]] = []
        for image_id in rng.choices(image_ids, k=len(image_ids)):
            sampled_tasks.extend(by_image[image_id])
        summary = summarize_tasks(sampled_tasks, metric)
        for key in ["pairwise_accuracy", "mean_srcc", "top1_agreement"]:
            distributions[key].append(summary[key])
    return {
        key: (quantile(values, 0.025), quantile(values, 0.975))
        for key, values in distributions.items()
    }


def bootstrap_pairwise_difference(
    task_rows: list[list[dict[str, object]]],
    metric_a: str,
    metric_b: str,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    by_image: dict[str, list[list[dict[str, object]]]] = defaultdict(list)
    for rows in task_rows:
        by_image[str(rows[0]["image_id"])].append(rows)
    image_ids = sorted(by_image)
    rng = random.Random(seed)
    differences: list[float] = []
    for _ in range(samples):
        sampled_tasks: list[list[dict[str, object]]] = []
        for image_id in rng.choices(image_ids, k=len(image_ids)):
            sampled_tasks.extend(by_image[image_id])
        differences.append(
            summarize_tasks(sampled_tasks, metric_a)["pairwise_accuracy"]
            - summarize_tasks(sampled_tasks, metric_b)["pairwise_accuracy"]
        )
    return quantile(differences, 0.025), quantile(differences, 0.975)


def main() -> None:
    args = parse_args()
    task_rows = read_csv(args.tasks)
    for row in task_rows:
        row["candidate_id"] = f"{row['task_id']}__{row['display_label']}"
    annotations = {row["candidate_id"]: row for row in read_csv(args.annotations)}
    score_rows = {row["generated_path"]: row for row in read_csv(args.scores)}
    tifa_scores = latest_tifa_scores(args.tifa)
    tifa_rows = read_csv(args.tifa) if args.tifa.exists() else []
    tifa_tasks: set[str] = set()
    answer_position_counts = {index: 0 for index in range(4)}
    for row in tifa_rows:
        if row["task_id"] in tifa_tasks or row.get("parse_error"):
            continue
        questions = json.loads(row["questions_json"])
        for question in questions:
            answer_position_counts[int(question["answer_index"])] += 1
        tifa_tasks.add(row["task_id"])
    object_scores, inconsistent_object_sets = object_presence_scores(task_rows)

    joined: list[dict[str, object]] = []
    missing_score_paths: list[str] = []
    missing_annotations: list[str] = []
    for row in task_rows:
        candidate_id = row["candidate_id"]
        annotation = annotations.get(candidate_id)
        score_row = score_rows.get(row["generated_path"])
        if annotation is None:
            missing_annotations.append(candidate_id)
            continue
        if score_row is None:
            missing_score_paths.append(row["generated_path"])
            continue
        joined_row: dict[str, object] = {
            "task_id": row["task_id"],
            "candidate_id": candidate_id,
            "image_id": row["image_id"],
            "encoder_name": row["encoder_name"],
            "decoder_name": row["decoder_name"],
            "prompt_level": row["hidden_prompt_level"],
            "human_rank": int(float(annotation["human_rank"])),
            "generated_path": row["generated_path"],
            "text_image_clip": float(score_row["clip_T_G_global"]),
            "reference_clip": float(score_row["clip_I_G_global"]),
            "reference_dino": float(score_row["dino_I_G_global"]),
            "lpips_quality": float(score_row["lpips_I_G_global_quality"]),
            "geneval_style_object_presence": object_scores[candidate_id],
        }
        if candidate_id in tifa_scores:
            joined_row["tifa_style_qa"] = tifa_scores[candidate_id]
        joined.append(joined_row)

    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in joined:
        by_task[str(row["task_id"])].append(row)

    agreement_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    level_rows: list[dict[str, object]] = []
    trend_rows: list[dict[str, object]] = []
    metric_keys = [spec for spec in METRIC_SPECS if any(spec[0] in row for row in joined)]
    for metric_index, (metric, label, _) in enumerate(metric_keys):
        complete_tasks = [
            rows
            for rows in by_task.values()
            if len(rows) == 4 and all(metric in row for row in rows)
        ]
        summary = summarize_tasks(complete_tasks, metric)
        intervals = bootstrap_intervals(
            complete_tasks,
            metric,
            args.bootstrap_samples,
            args.seed + metric_index,
        )
        agreement_rows.append(
            {
                "metric": metric,
                "label": label,
                "task_count": int(summary["task_count"]),
                "pair_count": int(summary["pair_count"]),
                "pairwise_accuracy": f"{summary['pairwise_accuracy']:.8f}",
                "pairwise_ci_low": f"{intervals.get('pairwise_accuracy', (0.0, 0.0))[0]:.8f}",
                "pairwise_ci_high": f"{intervals.get('pairwise_accuracy', (0.0, 0.0))[1]:.8f}",
                "tied_pair_count": int(summary["tied_pair_count"]),
                "tied_pair_rate": f"{summary['tied_pair_rate']:.8f}",
                "untied_pair_count": int(summary["untied_pair_count"]),
                "untied_pairwise_accuracy": f"{summary['untied_pairwise_accuracy']:.8f}",
                "mean_srcc": f"{summary['mean_srcc']:.8f}",
                "srcc_ci_low": f"{intervals.get('mean_srcc', (0.0, 0.0))[0]:.8f}",
                "srcc_ci_high": f"{intervals.get('mean_srcc', (0.0, 0.0))[1]:.8f}",
                "mean_kendall_tau": f"{summary['mean_kendall_tau']:.8f}",
                "top1_agreement": f"{summary['top1_agreement']:.8f}",
            }
        )
        for level in common.LEVEL_ORDER:
            values = [
                float(row[metric])
                for row in joined
                if row["prompt_level"] == level and metric in row
            ]
            level_rows.append(
                {
                    "metric": metric,
                    "label": label,
                    "prompt_level": level,
                    "count": len(values),
                    "mean": f"{common.mean(values):.8f}",
                    "median": f"{common.median(values):.8f}",
                    "std": f"{common.stddev(values):.8f}",
                }
            )
        differences: list[float] = []
        monotonic: list[float] = []
        for rows in complete_tasks:
            by_level = {str(row["prompt_level"]): float(row[metric]) for row in rows}
            differences.append(by_level["L4"] - by_level["L1"])
            monotonic.append(
                1.0
                if by_level["L1"] <= by_level["L2"] <= by_level["L3"] <= by_level["L4"]
                else 0.0
            )
        trend_rows.append(
            {
                "metric": metric,
                "label": label,
                "task_count": len(complete_tasks),
                "mean_L4_minus_L1": f"{common.mean(differences):.8f}",
                "positive_L4_minus_L1_rate": f"{common.mean([float(v > 0) for v in differences]):.8f}",
                "tie_L4_L1_rate": f"{common.mean([float(v == 0) for v in differences]):.8f}",
                "strict_monotonicity_rate": f"{common.mean(monotonic):.8f}",
            }
        )

    planned_comparisons = [
        (source_metric, comparator)
        for source_metric in ["reference_clip", "reference_dino", "lpips_quality"]
        for comparator in [
            "text_image_clip",
            "tifa_style_qa",
            "geneval_style_object_presence",
        ]
    ]
    label_by_metric = {metric: label for metric, label, _ in metric_keys}
    for comparison_index, (metric_a, metric_b) in enumerate(planned_comparisons):
        complete_tasks = [
            rows
            for rows in by_task.values()
            if len(rows) == 4
            and all(metric_a in row and metric_b in row for row in rows)
        ]
        summary_a = summarize_tasks(complete_tasks, metric_a)
        summary_b = summarize_tasks(complete_tasks, metric_b)
        ci_low, ci_high = bootstrap_pairwise_difference(
            complete_tasks,
            metric_a,
            metric_b,
            args.bootstrap_samples,
            args.seed + 100 + comparison_index,
        )
        difference_rows.append(
            {
                "metric_a": metric_a,
                "label_a": label_by_metric[metric_a],
                "metric_b": metric_b,
                "label_b": label_by_metric[metric_b],
                "task_count": len(complete_tasks),
                "reference_count": len(
                    {str(rows[0]["image_id"]) for rows in complete_tasks}
                ),
                "pairwise_accuracy_difference": (
                    f"{summary_a['pairwise_accuracy'] - summary_b['pairwise_accuracy']:.8f}"
                ),
                "difference_ci_low": f"{ci_low:.8f}",
                "difference_ci_high": f"{ci_high:.8f}",
            }
        )

    common.ensure_dir(args.output_dir)
    joined_fieldnames = [
        "task_id",
        "candidate_id",
        "image_id",
        "encoder_name",
        "decoder_name",
        "prompt_level",
        "human_rank",
        "generated_path",
        "text_image_clip",
        "reference_clip",
        "reference_dino",
        "lpips_quality",
        "tifa_style_qa",
        "geneval_style_object_presence",
    ]
    common.write_csv_rows(
        args.output_dir / "prior_metric_transfer_rows.csv",
        joined_fieldnames,
        joined,
    )
    common.write_csv_rows(
        common.DEFAULT_TABLE_DIR / "prior_metric_transfer_human_agreement.csv",
        [
            "metric",
            "label",
            "task_count",
            "pair_count",
            "pairwise_accuracy",
            "pairwise_ci_low",
            "pairwise_ci_high",
            "tied_pair_count",
            "tied_pair_rate",
            "untied_pair_count",
            "untied_pairwise_accuracy",
            "mean_srcc",
            "srcc_ci_low",
            "srcc_ci_high",
            "mean_kendall_tau",
            "top1_agreement",
        ],
        agreement_rows,
    )
    common.write_csv_rows(
        common.DEFAULT_TABLE_DIR / "prior_metric_transfer_pairwise_differences.csv",
        [
            "metric_a",
            "label_a",
            "metric_b",
            "label_b",
            "task_count",
            "reference_count",
            "pairwise_accuracy_difference",
            "difference_ci_low",
            "difference_ci_high",
        ],
        difference_rows,
    )
    common.write_csv_rows(
        common.DEFAULT_TABLE_DIR / "prior_metric_transfer_level_summary.csv",
        ["metric", "label", "prompt_level", "count", "mean", "median", "std"],
        level_rows,
    )
    common.write_csv_rows(
        common.DEFAULT_TABLE_DIR / "prior_metric_transfer_trends.csv",
        [
            "metric",
            "label",
            "task_count",
            "mean_L4_minus_L1",
            "positive_L4_minus_L1_rate",
            "tie_L4_L1_rate",
            "strict_monotonicity_rate",
        ],
        trend_rows,
    )
    common.write_json(
        args.output_dir / "prior_metric_transfer_manifest.json",
        {
            "tasks": str(args.tasks),
            "annotations": str(args.annotations),
            "scores": str(args.scores),
            "tifa": str(args.tifa),
            "joined_candidate_count": len(joined),
            "human_task_count": len(by_task),
            "tifa_candidate_count": len(tifa_scores),
            "tifa_protocol": {
                "question_models": sorted({row["question_model"] for row in tifa_rows}),
                "vqa_models": sorted({row["vqa_model"] for row in tifa_rows}),
                "task_count": len(tifa_tasks),
                "questions_per_task": 10,
                "valid_candidate_rows": sum(
                    not row.get("parse_error") and bool(row.get("tifa_transfer_score"))
                    for row in tifa_rows
                ),
                "answer_position_counts": answer_position_counts,
            },
            "missing_score_paths": missing_score_paths,
            "missing_annotations": missing_annotations,
            "inconsistent_object_set_task_count": inconsistent_object_sets,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.seed,
            "pairwise_accuracy_tie_rule": "Metric ties against a strict human ordering receive 0.5 credit; tied maxima receive fractional top-one credit.",
            "paired_difference_table": str(
                common.DEFAULT_TABLE_DIR
                / "prior_metric_transfer_pairwise_differences.csv"
            ),
            "direct_task_selection": "Thirty seed-42 references crossed with encoder-decoder pairs at the highest, one-third, two-thirds, and lowest positions of the descending mean-L4 calibrated-score ranking.",
            "geneval_style_detector": {
                "model": "IDEA-Research/grounding-dino-base",
                "box_threshold": 0.30,
                "text_threshold": 0.25,
                "nms_threshold": 0.80,
                "inventory": "De-duplicated Step-2 OBJECTS list for the task's source image and encoder.",
            },
            "claim_boundaries": {
                "tifa": "Task-specific description-fact recovery from DOCCI text without manual source-image answerability audit; not an official TIFA-v1.0 leaderboard score.",
                "geneval": "Prompt-conditioned Grounding-DINO object-presence coverage only; excludes hallucination precision and official GenEval count, color, position, and attribution tasks.",
                "image_regeneration": "Same-sample comparison of text-image and reference-image metrics on scorer-informed model pairs; absolute values are not compared across datasets or generators, and no general metric superiority is claimed.",
            },
        },
    )


if __name__ == "__main__":
    main()
