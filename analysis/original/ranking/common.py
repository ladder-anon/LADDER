#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[2]
VERSION_DIR = SCRIPT_DIR.parent

DEFAULT_METRICS = PROJECT_DIR / "step6-evaluate" / "outputs" / "evaluation_results.csv"
DEFAULT_HUMAN_RANKINGS = (
    PROJECT_DIR / "step7-ranking-service" / "outputs" / "human_ranking_with_15_metrics_user_id_1.csv"
)
DEFAULT_RESULTS_DIR = VERSION_DIR / "experiments"
DEFAULT_TABLE_DIR = VERSION_DIR / "data_tables"
DEFAULT_MODEL_DIR = VERSION_DIR / "model"
DEFAULT_FIGURE_DIR = VERSION_DIR / "figures"

LEVEL_ORDER = ["L1", "L2", "L3", "L4"]

FEATURE_SPECS = [
    {
        "name": "clip_I_G_global",
        "raw_metric": "clip_I_G_global",
        "transform": "identity",
        "region": "global",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_G_global",
        "raw_metric": "clip_T_G_global",
        "transform": "identity",
        "region": "global",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_I_global",
        "raw_metric": "clip_T_I_global",
        "transform": "identity",
        "region": "global",
        "family": "clip",
        "role": "semantic_code",
    },
    {
        "name": "dino_I_G_global",
        "raw_metric": "dino_I_G_global",
        "transform": "identity",
        "region": "global",
        "family": "dino",
        "role": "reconstruction",
    },
    {
        "name": "lpips_I_G_global_quality",
        "raw_metric": "lpips_I_G_global",
        "transform": "one_minus",
        "region": "global",
        "family": "lpips_quality",
        "role": "reconstruction",
    },
    {
        "name": "clip_I_G_inst",
        "raw_metric": "clip_I_G_inst",
        "transform": "identity",
        "region": "instance",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_G_inst",
        "raw_metric": "clip_T_G_inst",
        "transform": "identity",
        "region": "instance",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_I_inst",
        "raw_metric": "clip_T_I_inst",
        "transform": "identity",
        "region": "instance",
        "family": "clip",
        "role": "semantic_code",
    },
    {
        "name": "dino_I_G_inst",
        "raw_metric": "dino_I_G_inst",
        "transform": "identity",
        "region": "instance",
        "family": "dino",
        "role": "reconstruction",
    },
    {
        "name": "lpips_I_G_inst_quality",
        "raw_metric": "lpips_I_G_inst",
        "transform": "one_minus",
        "region": "instance",
        "family": "lpips_quality",
        "role": "reconstruction",
    },
    {
        "name": "clip_I_G_bg",
        "raw_metric": "clip_I_G_bg",
        "transform": "identity",
        "region": "background",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_G_bg",
        "raw_metric": "clip_T_G_bg",
        "transform": "identity",
        "region": "background",
        "family": "clip",
        "role": "reconstruction",
    },
    {
        "name": "clip_T_I_bg",
        "raw_metric": "clip_T_I_bg",
        "transform": "identity",
        "region": "background",
        "family": "clip",
        "role": "semantic_code",
    },
    {
        "name": "dino_I_G_bg",
        "raw_metric": "dino_I_G_bg",
        "transform": "identity",
        "region": "background",
        "family": "dino",
        "role": "reconstruction",
    },
    {
        "name": "lpips_I_G_bg_quality",
        "raw_metric": "lpips_I_G_bg",
        "transform": "one_minus",
        "region": "background",
        "family": "lpips_quality",
        "role": "reconstruction",
    },
]

FEATURE_NAMES = [spec["name"] for spec in FEATURE_SPECS]
FEATURE_BY_NAME = {spec["name"]: spec for spec in FEATURE_SPECS}


@dataclass(frozen=True)
class Candidate:
    task_id: str
    image_id: str
    prompt_level: str
    config_id: str
    encoder_id: str
    encoder_name: str
    decoder_id: str
    decoder_name: str
    features: dict[str, float]
    human_rank: int | None = None
    generated_path: str = ""
    original_path: str = ""
    row_id: str = ""


@dataclass(frozen=True)
class RankingTask:
    task_id: str
    image_id: str
    prompt_level: str
    candidates: tuple[Candidate, ...]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    with path.open("w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_json(path: Path) -> object:
    with path.open() as f:
        return json.load(f)


def optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def component_value(row: dict[str, str], spec: dict[str, str]) -> float | None:
    raw_value = optional_float(row.get(spec["raw_metric"]))
    if raw_value is None:
        return None
    if spec["transform"] == "one_minus":
        return 1.0 - raw_value
    return raw_value


def row_features(row: dict[str, str], feature_names: list[str] | None = None) -> dict[str, float] | None:
    selected = feature_names or FEATURE_NAMES
    values: dict[str, float] = {}
    for name in selected:
        value = component_value(row, FEATURE_BY_NAME[name])
        if value is None:
            return None
        values[name] = value
    return values


def feature_names_for_set(feature_set: str) -> list[str]:
    if feature_set == "all":
        return FEATURE_NAMES[:]
    if feature_set == "no_global":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["region"] != "global"]
    if feature_set == "no_dino":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["family"] != "dino"]
    if feature_set == "no_lpips":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["family"] != "lpips_quality"]
    if feature_set == "no_dino_lpips":
        return [
            name
            for name in FEATURE_NAMES
            if FEATURE_BY_NAME[name]["family"] not in {"dino", "lpips_quality"}
        ]
    if feature_set == "clip_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["family"] == "clip"]
    if feature_set == "without_clip_T_I":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["role"] != "semantic_code"]
    if feature_set == "semantic_code_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["role"] == "semantic_code"]
    if feature_set == "reconstruction_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["role"] == "reconstruction"]
    if feature_set == "global_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["region"] == "global"]
    if feature_set == "instance_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["region"] == "instance"]
    if feature_set == "background_only":
        return [name for name in FEATURE_NAMES if FEATURE_BY_NAME[name]["region"] == "background"]
    raise ValueError(f"unknown feature set: {feature_set}")


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def standardization_stats(candidates: Iterable[Candidate], feature_names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    rows = list(candidates)
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for name in feature_names:
        values = [candidate.features[name] for candidate in rows]
        means[name] = mean(values)
        std = stddev(values)
        stds[name] = std if std > 1e-12 else 1.0
    return means, stds


def z_vector(candidate: Candidate, feature_names: list[str], means: dict[str, float], stds: dict[str, float]) -> list[float]:
    return [(candidate.features[name] - means[name]) / stds[name] for name in feature_names]


def dot(xs: Iterable[float], ys: Iterable[float]) -> float:
    return sum(x * y for x, y in zip(xs, ys))


def score_candidate(
    candidate: Candidate,
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    weights: list[float],
) -> float:
    return dot(weights, z_vector(candidate, feature_names, means, stds))


def read_human_ranking_csv(
    path: Path,
    user_id: str | None = None,
    prompt_level: str | None = "L4",
) -> list[RankingTask]:
    rows = read_csv_rows(path)
    grouped: dict[str, list[Candidate]] = {}
    for row in rows:
        if user_id is not None and row.get("user_id") not in {user_id, str(user_id)}:
            continue
        if prompt_level is not None and row.get("prompt_level") != prompt_level:
            continue
        if row.get("metric_status") and row["metric_status"] != "success":
            continue
        features = row_features(row)
        rank_value = row.get("human_rank")
        if features is None or not rank_value:
            continue
        task_id = row.get("task_id") or row.get("result_id") or ""
        candidate = Candidate(
            task_id=task_id,
            image_id=row.get("image_id", ""),
            prompt_level=row.get("prompt_level", ""),
            config_id=row.get("config_id") or row.get("candidate_img_id", ""),
            encoder_id=row.get("encoder_id", ""),
            encoder_name=row.get("encoder_name") or row.get("encoder_model", ""),
            decoder_id=row.get("decoder_id", ""),
            decoder_name=row.get("decoder_name") or row.get("decoder_model", ""),
            features=features,
            human_rank=int(float(rank_value)),
            generated_path=row.get("generated_path") or row.get("generated_image_path", ""),
            original_path=row.get("original_path") or row.get("original_image_path", ""),
            row_id=row.get("candidate_img_id") or row.get("record_id") or row.get("result_id", ""),
        )
        grouped.setdefault(task_id, []).append(candidate)

    tasks: list[RankingTask] = []
    for task_id, candidates in grouped.items():
        valid = [candidate for candidate in candidates if candidate.human_rank is not None]
        if len(valid) < 2:
            continue
        valid = sorted(valid, key=lambda candidate: int(candidate.human_rank or 999))
        tasks.append(
            RankingTask(
                task_id=task_id,
                image_id=valid[0].image_id,
                prompt_level=valid[0].prompt_level,
                candidates=tuple(valid),
            )
        )
    return tasks


def read_metric_candidates(path: Path, prompt_level: str | None = None) -> list[Candidate]:
    rows = read_csv_rows(path)
    candidates: list[Candidate] = []
    for idx, row in enumerate(rows, 1):
        if row.get("status") and row["status"] != "success":
            continue
        if prompt_level is not None and row.get("prompt_level") != prompt_level:
            continue
        features = row_features(row)
        if features is None:
            continue
        encoder_name = row.get("encoder_model", "")
        decoder_name = row.get("decoder_model", "")
        level = row.get("prompt_level", "")
        image_id = row.get("image_id", "")
        config_id = f"{encoder_name}__{decoder_name}"
        candidates.append(
            Candidate(
                task_id=f"{image_id}__{encoder_name}__{decoder_name}",
                image_id=image_id,
                prompt_level=level,
                config_id=config_id,
                encoder_id=encoder_name,
                encoder_name=encoder_name,
                decoder_id=decoder_name,
                decoder_name=decoder_name,
                features=features,
                generated_path=row.get("generated_image_path", ""),
                original_path=row.get("original_image_path", ""),
                row_id=row.get("record_id", str(idx)),
            )
        )
    return candidates


def split_tasks_by_image(tasks: list[RankingTask], folds: int, seed: int) -> dict[str, int]:
    image_ids = sorted({task.image_id for task in tasks})
    if folds <= 1 or folds > len(image_ids):
        raise ValueError(f"folds must be in [2, {len(image_ids)}], got {folds}")
    rng = random.Random(seed)
    rng.shuffle(image_ids)
    return {image_id: idx % folds for idx, image_id in enumerate(image_ids)}


def task_pairs(
    tasks: Iterable[RankingTask],
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> list[tuple[list[float], str, str, str]]:
    pairs: list[tuple[list[float], str, str, str]] = []
    for task in tasks:
        ordered = sorted(task.candidates, key=lambda candidate: int(candidate.human_rank or 999))
        vectors = {
            candidate.row_id or candidate.config_id: z_vector(candidate, feature_names, means, stds)
            for candidate in ordered
        }
        for winner_pos in range(len(ordered)):
            for loser_pos in range(winner_pos + 1, len(ordered)):
                winner = ordered[winner_pos]
                loser = ordered[loser_pos]
                winner_key = winner.row_id or winner.config_id
                loser_key = loser.row_id or loser.config_id
                delta = [w - l for w, l in zip(vectors[winner_key], vectors[loser_key])]
                pairs.append((delta, task.task_id, winner.config_id, loser.config_id))
    return pairs


def stable_logistic_loss(margin: float) -> float:
    if margin >= 0:
        return math.log1p(math.exp(-margin))
    return -margin + math.log1p(math.exp(margin))


def sigmoid_negative(margin: float) -> float:
    if margin >= 0:
        exp_neg = math.exp(-margin)
        return exp_neg / (1.0 + exp_neg)
    return 1.0 / (1.0 + math.exp(margin))


def project_to_simplex(values: list[float], target_sum: float = 1.0) -> list[float]:
    if not values:
        return []
    ordered = sorted(values, reverse=True)
    cumulative = 0.0
    theta = 0.0
    for idx, value in enumerate(ordered, 1):
        cumulative += value
        candidate_theta = (cumulative - target_sum) / idx
        if idx == len(ordered) or ordered[idx] <= candidate_theta:
            theta = candidate_theta
            break
    projected = [max(value - theta, 0.0) for value in values]
    total = sum(projected)
    if total <= 0:
        return [target_sum / len(values)] * len(values)
    return [value * target_sum / total for value in projected]


def project_to_bounded_simplex(values: list[float], min_weight: float) -> list[float]:
    dim = len(values)
    if min_weight < 0:
        raise ValueError("min_weight must be non-negative")
    if min_weight * dim > 1.0:
        raise ValueError(f"min_weight={min_weight} is too large for {dim} features")
    free_mass = 1.0 - min_weight * dim
    shifted = [value - min_weight for value in values]
    projected = project_to_simplex(shifted, free_mass)
    return [min_weight + value for value in projected]


def normalized_entropy(weights: list[float]) -> float:
    if not weights:
        return 0.0
    max_entropy = math.log(len(weights))
    if max_entropy <= 0:
        return 0.0
    eps = 1e-12
    return -sum(weight * math.log(weight + eps) for weight in weights if weight > 0) / max_entropy


def pairwise_loss(
    pairs: list[tuple[list[float], str, str, str]],
    weights: list[float],
    l2_to_equal: float,
    entropy_weight: float,
) -> float:
    if not pairs:
        return 0.0
    equal = [1.0 / len(weights)] * len(weights)
    ranking_loss = sum(stable_logistic_loss(dot(weights, pair[0])) for pair in pairs) / len(pairs)
    l2_penalty = 0.5 * l2_to_equal * sum((w - e) ** 2 for w, e in zip(weights, equal))
    entropy_bonus = entropy_weight * normalized_entropy(weights)
    return ranking_loss + l2_penalty - entropy_bonus


def train_pairwise_simplex(
    pairs: list[tuple[list[float], str, str, str]],
    dim: int,
    epochs: int,
    learning_rate: float,
    l2_to_equal: float,
    min_weight: float,
    entropy_weight: float,
) -> tuple[list[float], list[dict[str, float]]]:
    if not pairs:
        raise ValueError("no training pairs")
    weights = [1.0 / dim] * dim
    equal = weights[:]
    history: list[dict[str, float]] = []
    previous_loss = pairwise_loss(pairs, weights, l2_to_equal, entropy_weight)

    for epoch in range(1, epochs + 1):
        grad = [0.0] * dim
        for delta, _, _, _ in pairs:
            factor = -sigmoid_negative(dot(weights, delta))
            for idx, value in enumerate(delta):
                grad[idx] += factor * value
        inv_n = 1.0 / len(pairs)
        max_entropy = math.log(dim) if dim > 1 else 1.0
        for idx in range(dim):
            grad[idx] = grad[idx] * inv_n + l2_to_equal * (weights[idx] - equal[idx])
            if entropy_weight:
                grad[idx] += entropy_weight * (math.log(weights[idx] + 1e-12) + 1.0) / max_entropy

        step = learning_rate
        accepted = False
        for _ in range(25):
            candidate = project_to_bounded_simplex(
                [weight - step * grad_value for weight, grad_value in zip(weights, grad)],
                min_weight,
            )
            candidate_loss = pairwise_loss(pairs, candidate, l2_to_equal, entropy_weight)
            if candidate_loss <= previous_loss + 1e-12:
                weights = candidate
                previous_loss = candidate_loss
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            history.append(
                {
                    "epoch": epoch,
                    "loss": previous_loss,
                    "step": step,
                    "entropy": normalized_entropy(weights),
                }
            )
    return weights, history


def average_ranks_from_scores(scores: list[float]) -> list[float]:
    indexed = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    ranks = [0.0] * len(scores)
    pos = 0
    while pos < len(indexed):
        end = pos + 1
        while end < len(indexed) and indexed[end][1] == indexed[pos][1]:
            end += 1
        avg_rank = (pos + 1 + end) / 2.0
        for idx in range(pos, end):
            ranks[indexed[idx][0]] = avg_rank
        pos = end
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denom == 0:
        return 0.0
    return sum(x * y for x, y in zip(dx, dy)) / denom


def task_metric_summary(
    tasks: list[RankingTask],
    feature_names: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    weights: list[float],
) -> dict[str, float]:
    pair_count = 0
    correct = 0.0
    margins: list[float] = []
    spearman_values: list[float] = []
    kendall_values: list[float] = []
    top1_hits = 0

    for task in tasks:
        ordered = sorted(task.candidates, key=lambda candidate: int(candidate.human_rank or 999))
        if len(ordered) < 2:
            continue
        scores = [score_candidate(candidate, feature_names, means, stds, weights) for candidate in ordered]
        predicted_ranks = average_ranks_from_scores(scores)
        human_ranks = [float(idx + 1) for idx in range(len(ordered))]
        spearman_values.append(pearson(human_ranks, predicted_ranks))

        concordant = 0.0
        discordant = 0.0
        ties = 0.0
        for winner_pos in range(len(ordered)):
            for loser_pos in range(winner_pos + 1, len(ordered)):
                margin = scores[winner_pos] - scores[loser_pos]
                margins.append(margin)
                pair_count += 1
                if margin > 0:
                    concordant += 1.0
                    correct += 1.0
                elif margin < 0:
                    discordant += 1.0
                else:
                    ties += 1.0
                    correct += 0.5
        denom = concordant + discordant + ties
        kendall_values.append((concordant - discordant) / denom if denom else 0.0)
        max_score = max(scores)
        predicted_best = {idx for idx, score in enumerate(scores) if score == max_score}
        if 0 in predicted_best:
            top1_hits += 1

    task_count = len(tasks)
    return {
        "task_count": float(task_count),
        "pair_count": float(pair_count),
        "pairwise_accuracy": correct / pair_count if pair_count else 0.0,
        "mean_margin": mean(margins),
        "mean_srcc": mean(spearman_values),
        "median_srcc": median(spearman_values),
        "mean_kendall_tau": mean(kendall_values),
        "median_kendall_tau": median(kendall_values),
        "top1_agreement": top1_hits / task_count if task_count else 0.0,
    }


def candidate_dict_for_output(candidate: Candidate) -> dict[str, object]:
    row: dict[str, object] = {
        "row_id": candidate.row_id,
        "image_id": candidate.image_id,
        "prompt_level": candidate.prompt_level,
        "config_id": candidate.config_id,
        "encoder_id": candidate.encoder_id,
        "encoder_name": candidate.encoder_name,
        "decoder_id": candidate.decoder_id,
        "decoder_name": candidate.decoder_name,
        "generated_path": candidate.generated_path,
        "original_path": candidate.original_path,
    }
    for name in FEATURE_NAMES:
        row[name] = candidate.features.get(name, "")
    return row


def load_scorer(path: Path) -> dict[str, object]:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"model file must be a JSON object: {path}")
    for key in ["feature_names", "feature_means", "feature_stds", "weights"]:
        if key not in data:
            raise ValueError(f"model file missing key {key}: {path}")
    return data


def scorer_parts(model: dict[str, object]) -> tuple[list[str], dict[str, float], dict[str, float], list[float]]:
    feature_names = [str(value) for value in model["feature_names"]]
    feature_means = {str(k): float(v) for k, v in dict(model["feature_means"]).items()}
    feature_stds = {str(k): float(v) for k, v in dict(model["feature_stds"]).items()}
    weights = [float(value) for value in model["weights"]]
    return feature_names, feature_means, feature_stds, weights
