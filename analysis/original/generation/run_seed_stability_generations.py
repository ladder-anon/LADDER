#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
from pathlib import Path

import run_generate as generation


WORKFLOW_SCRIPTS = {
    "zimage": "zimage.py",
    "flux": "flux.py",
    "qwen": "qwen.py",
    "ernie": "ernie.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a shared reference subset and sequentially generate explicit-seed "
            "L1/L4 repeats for all four decoders."
        )
    )
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--subset-size", type=int, default=50)
    parser.add_argument("--subset-seed", type=int, default=20260725)
    parser.add_argument(
        "--subset-file",
        type=Path,
        default=None,
        help="Default: seed_stability_subset_<size>.txt beside this script.",
    )
    parser.add_argument(
        "--refresh-subset",
        action="store_true",
        help="Replace an existing subset file using the configured subset seed.",
    )
    parser.add_argument(
        "--prompt-levels",
        nargs="+",
        choices=generation.PROMPT_LEVELS,
        default=["L1", "L4"],
    )
    parser.add_argument(
        "--generation-seeds",
        nargs="+",
        type=int,
        default=[2027, 2028],
    )
    parser.add_argument(
        "--decoders",
        nargs="+",
        choices=tuple(WORKFLOW_SCRIPTS),
        default=list(WORKFLOW_SCRIPTS),
    )
    parser.add_argument("--repeat-group", default="seed_repeats")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write and validate the subset files without launching decoder scripts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pass --dry-run to every decoder command after preparing the subset.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry failed records while retaining completed records.",
    )
    return parser.parse_args()


def resolve_from(path: Path, base_dir: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def common_prompt_ids(
    caption_sources: list[dict[str, object]],
    prompt_levels: list[str],
) -> tuple[set[str], list[dict[str, object]]]:
    id_sets: list[set[str]] = []
    source_records: list[dict[str, object]] = []
    for source in caption_sources:
        source_name = str(source["name"])
        source_path = Path(source["path"])
        level_counts: dict[str, int] = {}
        for level in prompt_levels:
            ids = {
                str(row["_image_id"])
                for row in generation.load_caption_rows(source_path, level)
            }
            id_sets.append(ids)
            level_counts[level] = len(ids)
        source_records.append(
            {
                "name": source_name,
                "path": str(source_path.resolve()),
                "sha256": generation.sha256_file(source_path),
                "level_counts": level_counts,
            }
        )
    if not id_sets:
        raise ValueError("No caption sources were configured")
    return set.intersection(*id_sets), source_records


def prepare_subset(
    *,
    subset_path: Path,
    subset_size: int,
    subset_seed: int,
    common_ids: set[str],
    refresh: bool,
) -> list[str]:
    if subset_size <= 0:
        raise ValueError("--subset-size must be positive")
    if subset_size > len(common_ids):
        raise ValueError(
            f"Requested {subset_size} images, but only {len(common_ids)} IDs are "
            "complete across the selected caption sources and levels"
        )

    if subset_path.exists() and not refresh:
        selected = sorted(generation.load_image_ids(subset_path))
        if len(selected) != subset_size:
            raise ValueError(
                f"Existing subset has {len(selected)} IDs, expected {subset_size}: "
                f"{subset_path}"
            )
        missing = set(selected) - common_ids
        if missing:
            preview = ", ".join(sorted(missing)[:5])
            raise ValueError(
                f"Existing subset contains {len(missing)} IDs without complete prompts: "
                f"{preview}"
            )
        return selected

    selected = sorted(
        random.Random(subset_seed).sample(sorted(common_ids), subset_size)
    )
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    subset_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return selected


def build_commands(
    *,
    script_dir: Path,
    config_path: Path,
    subset_path: Path,
    prompt_levels: list[str],
    decoders: list[str],
    generation_seeds: list[int],
    repeat_group: str,
    dry_run: bool,
    retry_failed: bool,
) -> list[list[str]]:
    commands: list[list[str]] = []
    for decoder in decoders:
        for seed in generation_seeds:
            command = [
                sys.executable,
                "-u",
                str(script_dir / WORKFLOW_SCRIPTS[decoder]),
                "--config",
                str(config_path),
                "--prompt-levels",
                *prompt_levels,
                "--image-ids-file",
                str(subset_path),
                "--generation-seed",
                str(seed),
                "--repeat-group",
                repeat_group,
            ]
            if retry_failed:
                command.append("--retry-failed")
            if dry_run:
                command.append("--dry-run")
            commands.append(command)
    return commands


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    config_path = resolve_from(Path(args.config), script_dir)
    config = generation.load_json(config_path)
    config_dir = config_path.parent

    if any(seed < 0 for seed in args.generation_seeds):
        raise ValueError("All --generation-seeds must be nonnegative")
    if len(set(args.generation_seeds)) != len(args.generation_seeds):
        raise ValueError("--generation-seeds contains duplicates")

    subset_path = args.subset_file
    if subset_path is None:
        subset_path = script_dir / f"seed_stability_subset_{args.subset_size}.txt"
    else:
        subset_path = resolve_from(subset_path, script_dir)

    caption_sources = generation.build_caption_sources(config, config_dir)
    common_ids, source_records = common_prompt_ids(
        caption_sources,
        list(args.prompt_levels),
    )
    selected = prepare_subset(
        subset_path=subset_path,
        subset_size=args.subset_size,
        subset_seed=args.subset_seed,
        common_ids=common_ids,
        refresh=args.refresh_subset,
    )

    manifest = {
        "experiment": "l1_l4_seed_stability",
        "original_generation_seed": 2026,
        "new_generation_seeds": args.generation_seeds,
        "prompt_levels": args.prompt_levels,
        "decoders": args.decoders,
        "repeat_group": args.repeat_group,
        "subset_selection": "random_without_replacement_from_complete_prompt_intersection",
        "subset_seed": args.subset_seed,
        "subset_size": len(selected),
        "common_pool_size": len(common_ids),
        "subset_file": str(subset_path),
        "subset_sha256": generation.sha256_text("\n".join(selected)),
        "selected_image_ids": selected,
        "config_path": str(config_path),
        "config_sha256": generation.sha256_file(config_path),
        "caption_sources": source_records,
    }
    manifest_path = subset_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    commands = build_commands(
        script_dir=script_dir,
        config_path=config_path,
        subset_path=subset_path,
        prompt_levels=list(args.prompt_levels),
        decoders=list(args.decoders),
        generation_seeds=list(args.generation_seeds),
        repeat_group=args.repeat_group,
        dry_run=args.dry_run,
        retry_failed=args.retry_failed,
    )

    per_decoder_seed = len(selected) * len(args.prompt_levels) * len(caption_sources)
    total_new_images = per_decoder_seed * len(args.decoders) * len(args.generation_seeds)
    print(f"Subset file      : {subset_path}")
    print(f"Subset manifest  : {manifest_path}")
    print(f"Common prompt IDs: {len(common_ids)}")
    print(f"Selected IDs     : {len(selected)}")
    print(f"Images per decoder/seed: {per_decoder_seed}")
    print(f"Planned new images     : {total_new_images}")
    print("Commands:")
    for command in commands:
        print(f"  {shlex.join(command)}")

    if args.prepare_only:
        return 0

    for index, command in enumerate(commands, start=1):
        print(f"\n=== [{index}/{len(commands)}] {shlex.join(command)} ===", flush=True)
        subprocess.run(command, cwd=script_dir, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
