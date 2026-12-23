#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an L4 human-calibrated reconstruction scorer from four-way human rankings."
    )
    parser.add_argument("--human-rankings", type=Path, default=common.DEFAULT_HUMAN_RANKINGS)
    parser.add_argument("--user-id", default="1")
    parser.add_argument("--prompt-level", default="L4")
    parser.add_argument(
        "--feature-set",
        default="all",
        choices=[
            "all",
            "no_global",
            "no_dino",
            "no_lpips",
            "no_dino_lpips",
            "clip_only",
            "without_clip_T_I",
            "semantic_code_only",
            "reconstruction_only",
            "global_only",
            "instance_only",
            "background_only",
        ],
    )
    parser.add_argument("--output-model", type=Path, default=common.DEFAULT_MODEL_DIR / "scorer_weights.json")
    parser.add_argument("--output-dir", type=Path, default=common.DEFAULT_RESULTS_DIR / "cv_results" / "main_scorer")
    parser.add_argument("--table-dir", type=Path, default=common.DEFAULT_TABLE_DIR)
    parser.add_argument("--model-name", default="l4_regularized_pairwise_scorer")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--learning-rate", type=float, default=0.35)
    parser.add_argument("--l2-to-equal", type=float, default=0.002)
    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument(
        "--entropy-weight",
        type=float,
        default=0.0,
        help="Set >0 to encourage dispersed nonnegative weights. Keep 0 for the main regularized scorer.",
    )
    parser.add_argument(
        "--cv-seeds",
        default="",
        help=(
            "Optional comma-separated outer-CV seeds. When provided, run a "
            "non-destructive robustness audit and write one summary row per seed; "
            "the final model and canonical tables are not overwritten."
        ),
    )
    return parser.parse_args()


def task_candidates(tasks: list[common.RankingTask]) -> list[common.Candidate]:
    return [candidate for task in tasks for candidate in task.candidates]


def row_from_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, object]:
    return {
        f"{prefix}_task_count": int(metrics["task_count"]),
        f"{prefix}_pair_count": int(metrics["pair_count"]),
        f"{prefix}_pairwise_accuracy": f"{metrics['pairwise_accuracy']:.8f}",
        f"{prefix}_mean_margin": f"{metrics['mean_margin']:.8f}",
        f"{prefix}_mean_srcc": f"{metrics['mean_srcc']:.8f}",
        f"{prefix}_median_srcc": f"{metrics['median_srcc']:.8f}",
        f"{prefix}_mean_kendall_tau": f"{metrics['mean_kendall_tau']:.8f}",
        f"{prefix}_median_kendall_tau": f"{metrics['median_kendall_tau']:.8f}",
        f"{prefix}_top1_agreement": f"{metrics['top1_agreement']:.8f}",
    }


def parse_cv_seeds(value: str) -> list[int]:
    if not value.strip():
        return []
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("--cv-seeds must contain at least one integer")
    return seeds


def cross_validate_scorer(
    tasks: list[common.RankingTask],
    feature_names: list[str],
    folds: int,
    seed: int,
    epochs: int,
    learning_rate: float,
    l2_to_equal: float,
    min_weight: float,
    entropy_weight: float,
) -> dict[str, object]:
    fold_by_image = common.split_tasks_by_image(tasks, folds=folds, seed=seed)
    fold_metrics: list[dict[str, float]] = []
    fold_weights: list[list[float]] = []
    for fold in range(folds):
        train_tasks = [task for task in tasks if fold_by_image[task.image_id] != fold]
        test_tasks = [task for task in tasks if fold_by_image[task.image_id] == fold]
        train_means, train_stds = common.standardization_stats(
            task_candidates(train_tasks), feature_names
        )
        train_pairs = common.task_pairs(train_tasks, feature_names, train_means, train_stds)
        weights, _ = common.train_pairwise_simplex(
            pairs=train_pairs,
            dim=len(feature_names),
            epochs=epochs,
            learning_rate=learning_rate,
            l2_to_equal=l2_to_equal,
            min_weight=min_weight,
            entropy_weight=entropy_weight,
        )
        fold_weights.append(weights)
        fold_metrics.append(
            common.task_metric_summary(
                test_tasks, feature_names, train_means, train_stds, weights
            )
        )

    return {
        "seed": seed,
        "pairwise_accuracy": common.mean(
            [metrics["pairwise_accuracy"] for metrics in fold_metrics]
        ),
        "mean_srcc": common.mean([metrics["mean_srcc"] for metrics in fold_metrics]),
        "mean_kendall_tau": common.mean(
            [metrics["mean_kendall_tau"] for metrics in fold_metrics]
        ),
        "top1_agreement": common.mean(
            [metrics["top1_agreement"] for metrics in fold_metrics]
        ),
        "mean_weights": [
            common.mean([weights[idx] for weights in fold_weights])
            for idx in range(len(feature_names))
        ],
        "nonzero_frequency": [
            sum(weights[idx] > 1e-8 for weights in fold_weights) / len(fold_weights)
            for idx in range(len(feature_names))
        ],
    }


def run_cv_seed_audit(args: argparse.Namespace, seeds: list[int]) -> None:
    tasks = common.read_human_ranking_csv(
        args.human_rankings, user_id=args.user_id, prompt_level=args.prompt_level
    )
    if not tasks:
        raise SystemExit(f"No valid ranking tasks found in {args.human_rankings}")
    feature_names = common.feature_names_for_set(args.feature_set)
    output_dir = common.ensure_dir(args.output_dir)
    results = [
        cross_validate_scorer(
            tasks=tasks,
            feature_names=feature_names,
            folds=args.folds,
            seed=seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2_to_equal=args.l2_to_equal,
            min_weight=args.min_weight,
            entropy_weight=args.entropy_weight,
        )
        for seed in seeds
    ]

    metric_rows = [
        {
            "seed": result["seed"],
            "pairwise_accuracy": f"{float(result['pairwise_accuracy']):.8f}",
            "mean_srcc": f"{float(result['mean_srcc']):.8f}",
            "mean_kendall_tau": f"{float(result['mean_kendall_tau']):.8f}",
            "top1_agreement": f"{float(result['top1_agreement']):.8f}",
        }
        for result in results
    ]
    common.write_csv_rows(
        output_dir / "cv_seed_metrics.csv", list(metric_rows[0]), metric_rows
    )

    weight_rows: list[dict[str, object]] = []
    for result in results:
        for name, weight, frequency in zip(
            feature_names, result["mean_weights"], result["nonzero_frequency"]
        ):
            weight_rows.append(
                {
                    "seed": result["seed"],
                    "feature": name,
                    "mean_fold_weight": f"{float(weight):.12f}",
                    "nonzero_fold_frequency": f"{float(frequency):.8f}",
                }
            )
    common.write_csv_rows(
        output_dir / "cv_seed_weights.csv",
        ["seed", "feature", "mean_fold_weight", "nonzero_fold_frequency"],
        weight_rows,
    )

    aggregate_rows = []
    for idx, name in enumerate(feature_names):
        weights = [float(result["mean_weights"][idx]) for result in results]
        frequencies = [float(result["nonzero_frequency"][idx]) for result in results]
        aggregate_rows.append(
            {
                "feature": name,
                "mean_weight_across_seeds": f"{common.mean(weights):.12f}",
                "std_weight_across_seeds": f"{common.stddev(weights):.12f}",
                "min_weight_across_seeds": f"{min(weights):.12f}",
                "max_weight_across_seeds": f"{max(weights):.12f}",
                "mean_nonzero_fold_frequency": f"{common.mean(frequencies):.8f}",
            }
        )
    common.write_csv_rows(
        output_dir / "cv_seed_weight_stability.csv",
        list(aggregate_rows[0]),
        aggregate_rows,
    )
    common.write_json(
        output_dir / "cv_seed_audit.json",
        {
            "mode": "cv_seed_audit",
            "seeds": seeds,
            "folds": args.folds,
            "feature_set": args.feature_set,
            "task_count": len(tasks),
            "image_count": len({task.image_id for task in tasks}),
            "hyperparameters": {
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "l2_to_equal": args.l2_to_equal,
                "min_weight": args.min_weight,
                "entropy_weight": args.entropy_weight,
            },
            "results": results,
        },
    )


def train_scorer(
    human_rankings: Path,
    user_id: str,
    prompt_level: str,
    feature_set: str,
    output_model: Path,
    output_dir: Path,
    table_dir: Path,
    model_name: str,
    folds: int,
    seed: int,
    epochs: int,
    learning_rate: float,
    l2_to_equal: float,
    min_weight: float,
    entropy_weight: float,
) -> dict[str, object]:
    common.ensure_dir(output_dir)
    common.ensure_dir(table_dir)
    common.ensure_dir(output_model.parent)

    tasks = common.read_human_ranking_csv(human_rankings, user_id=user_id, prompt_level=prompt_level)
    if not tasks:
        raise SystemExit(f"No valid ranking tasks found in {human_rankings}")

    feature_names = common.feature_names_for_set(feature_set)
    fold_by_image = common.split_tasks_by_image(tasks, folds=folds, seed=seed)
    equal_weights = [1.0 / len(feature_names)] * len(feature_names)

    fold_rows: list[dict[str, object]] = []
    fold_weight_rows: list[dict[str, object]] = []
    fold_history_rows: list[dict[str, object]] = []

    for fold in range(folds):
        train_tasks = [task for task in tasks if fold_by_image[task.image_id] != fold]
        test_tasks = [task for task in tasks if fold_by_image[task.image_id] == fold]
        train_means, train_stds = common.standardization_stats(task_candidates(train_tasks), feature_names)
        train_pairs = common.task_pairs(train_tasks, feature_names, train_means, train_stds)

        learned_weights, history = common.train_pairwise_simplex(
            pairs=train_pairs,
            dim=len(feature_names),
            epochs=epochs,
            learning_rate=learning_rate,
            l2_to_equal=l2_to_equal,
            min_weight=min_weight,
            entropy_weight=entropy_weight,
        )

        equal_train = common.task_metric_summary(train_tasks, feature_names, train_means, train_stds, equal_weights)
        learned_train = common.task_metric_summary(train_tasks, feature_names, train_means, train_stds, learned_weights)
        equal_test = common.task_metric_summary(test_tasks, feature_names, train_means, train_stds, equal_weights)
        learned_test = common.task_metric_summary(test_tasks, feature_names, train_means, train_stds, learned_weights)

        row: dict[str, object] = {
            "fold": fold,
            "train_image_count": len({task.image_id for task in train_tasks}),
            "test_image_count": len({task.image_id for task in test_tasks}),
            "feature_set": feature_set,
            "feature_count": len(feature_names),
        }
        row.update(row_from_metrics("equal_train", equal_train))
        row.update(row_from_metrics("equal_test", equal_test))
        row.update(row_from_metrics("learned_train", learned_train))
        row.update(row_from_metrics("learned_test", learned_test))
        fold_rows.append(row)

        for name, weight in zip(feature_names, learned_weights):
            spec = common.FEATURE_BY_NAME[name]
            fold_weight_rows.append(
                {
                    "fold": fold,
                    "feature_set": feature_set,
                    "feature": name,
                    "raw_metric": spec["raw_metric"],
                    "region": spec["region"],
                    "family": spec["family"],
                    "role": spec["role"],
                    "weight": f"{weight:.12f}",
                }
            )

        for event in history:
            fold_history_rows.append({"fold": fold, "feature_set": feature_set, **event})

    all_means, all_stds = common.standardization_stats(task_candidates(tasks), feature_names)
    all_pairs = common.task_pairs(tasks, feature_names, all_means, all_stds)
    final_weights, final_history = common.train_pairwise_simplex(
        pairs=all_pairs,
        dim=len(feature_names),
        epochs=epochs,
        learning_rate=learning_rate,
        l2_to_equal=l2_to_equal,
        min_weight=min_weight,
        entropy_weight=entropy_weight,
    )
    final_metrics = common.task_metric_summary(tasks, feature_names, all_means, all_stds, final_weights)
    equal_metrics = common.task_metric_summary(tasks, feature_names, all_means, all_stds, equal_weights)

    common.write_csv_rows(output_dir / "fold_metrics.csv", list(fold_rows[0]), fold_rows)
    common.write_csv_rows(
        output_dir / "fold_weights.csv",
        ["fold", "feature_set", "feature", "raw_metric", "region", "family", "role", "weight"],
        fold_weight_rows,
    )
    if fold_history_rows:
        common.write_csv_rows(
            output_dir / "training_history.csv",
            ["fold", "feature_set", "epoch", "loss", "step", "entropy"],
            fold_history_rows,
        )
    common.write_csv_rows(
        output_dir / "fold_assignments.csv",
        ["image_id", "fold"],
        [{"image_id": image_id, "fold": fold} for image_id, fold in sorted(fold_by_image.items())],
    )

    weight_rows: list[dict[str, object]] = []
    for name, weight in zip(feature_names, final_weights):
        spec = common.FEATURE_BY_NAME[name]
        weight_rows.append(
            {
                "feature_set": feature_set,
                "feature": name,
                "raw_metric": spec["raw_metric"],
                "transform": spec["transform"],
                "region": spec["region"],
                "family": spec["family"],
                "role": spec["role"],
                "feature_mean": f"{all_means[name]:.12f}",
                "feature_std": f"{all_stds[name]:.12f}",
                "equal_weight": f"{1.0 / len(feature_names):.12f}",
                "learned_weight": f"{weight:.12f}",
            }
        )
    common.write_csv_rows(
        table_dir / "scorer_weights.csv",
        [
            "feature_set",
            "feature",
            "raw_metric",
            "transform",
            "region",
            "family",
            "role",
            "feature_mean",
            "feature_std",
            "equal_weight",
            "learned_weight",
        ],
        weight_rows,
    )

    final_history_rows = [{"epoch": item["epoch"], "loss": item["loss"], "step": item["step"], "entropy": item["entropy"]} for item in final_history]
    if final_history_rows:
        common.write_csv_rows(
            output_dir / "final_training_history.csv",
            ["epoch", "loss", "step", "entropy"],
            final_history_rows,
        )

    model = {
        "model_name": model_name,
        "model_type": "nonnegative_regularized_linear_pairwise_scorer",
        "direct_calibration_scope": "L4 high-semantic-bandwidth human four-way rankings",
        "extrapolation_warning": "Scores on L1-L3 are diagnostic extrapolations, not directly human-calibrated labels.",
        "feature_set": feature_set,
        "feature_names": feature_names,
        "feature_specs": [common.FEATURE_BY_NAME[name] for name in feature_names],
        "feature_means": all_means,
        "feature_stds": all_stds,
        "weights": final_weights,
        "hyperparameters": {
            "folds": folds,
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2_to_equal": l2_to_equal,
            "min_weight": min_weight,
            "entropy_weight": entropy_weight,
        },
        "training_data": {
            "human_rankings": str(human_rankings),
            "user_id": user_id,
            "prompt_level": prompt_level,
            "task_count": len(tasks),
            "image_count": len({task.image_id for task in tasks}),
            "pairwise_preference_count": len(all_pairs),
        },
        "training_metrics": final_metrics,
        "equal_weight_metrics_on_training_set": equal_metrics,
    }
    common.write_json(output_model, model)

    summary_row = {
        "model_name": model_name,
        "feature_set": feature_set,
        "feature_count": len(feature_names),
        "task_count": len(tasks),
        "image_count": len({task.image_id for task in tasks}),
        "pairwise_preference_count": len(all_pairs),
        "cv_mean_learned_test_pairwise_accuracy": f"{common.mean([float(row['learned_test_pairwise_accuracy']) for row in fold_rows]):.8f}",
        "cv_mean_learned_test_srcc": f"{common.mean([float(row['learned_test_mean_srcc']) for row in fold_rows]):.8f}",
        "cv_mean_learned_test_kendall_tau": f"{common.mean([float(row['learned_test_mean_kendall_tau']) for row in fold_rows]):.8f}",
        "cv_mean_learned_test_top1": f"{common.mean([float(row['learned_test_top1_agreement']) for row in fold_rows]):.8f}",
        "train_pairwise_accuracy": f"{final_metrics['pairwise_accuracy']:.8f}",
        "train_mean_srcc": f"{final_metrics['mean_srcc']:.8f}",
        "train_mean_kendall_tau": f"{final_metrics['mean_kendall_tau']:.8f}",
        "train_top1_agreement": f"{final_metrics['top1_agreement']:.8f}",
        "output_model": str(output_model),
    }
    common.write_csv_rows(table_dir / "l4_scorer_cv_summary.csv", list(summary_row), [summary_row])
    common.write_json(output_dir / "training_summary.json", {"summary": summary_row, "model": model})
    return summary_row


def main() -> None:
    args = parse_args()
    cv_seeds = parse_cv_seeds(args.cv_seeds)
    if cv_seeds:
        run_cv_seed_audit(args, cv_seeds)
        return
    train_scorer(
        human_rankings=args.human_rankings,
        user_id=args.user_id,
        prompt_level=args.prompt_level,
        feature_set=args.feature_set,
        output_model=args.output_model,
        output_dir=args.output_dir,
        table_dir=args.table_dir,
        model_name=args.model_name,
        folds=args.folds,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2_to_equal=args.l2_to_equal,
        min_weight=args.min_weight,
        entropy_weight=args.entropy_weight,
    )


if __name__ == "__main__":
    main()
