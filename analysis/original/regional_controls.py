from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_versions/02_i2t2i_semantic_reconstruction/paper_rewriting_output/final_paper/manuscript_revision_02/source_data"
SCORES = SOURCE / "reconstruction_metrics.csv"
EVAL = ROOT / "step6-evaluate/outputs/evaluation_results.csv"
MASKS = ROOT / "step4-samOrigin/outputs/masks"
CACHE = ROOT / "analysis/.regional_controls_cache"
OUTPUT = ROOT / "analysis/regional_controls_results.md"
STAGE2 = CACHE / "borrowed_mask_scores.csv"
STAGE3 = CACHE / "consensus_crop_scores.csv"
TIMINGS = CACHE / "timings.json"
KEY = ["image_id", "encoder_name", "decoder_name", "prompt_level"]
TRAJECTORY = KEY[:-1]
METRICS = ["clip", "dino", "lpips_q"]
REGIONS = ["fg", "bg"]
COLS = {
    ("clip", "fg"): "clip_I_G_inst",
    ("dino", "fg"): "dino_I_G_inst",
    ("lpips_q", "fg"): "lpips_I_G_inst_quality",
    ("clip", "bg"): "clip_I_G_bg",
    ("dino", "bg"): "dino_I_G_bg",
    ("lpips_q", "bg"): "lpips_I_G_bg_quality",
}
EXPECTED = {
    ("clip", "fg"): 0.023, ("dino", "fg"): 0.075, ("lpips_q", "fg"): 0.017,
    ("clip", "bg"): 0.036, ("dino", "bg"): 0.097, ("lpips_q", "bg"): 0.051,
}
BOOTSTRAPS = 2000
SEED = 20260724


def load_data():
    a = pd.read_csv(SCORES)
    a = a[a.prompt_level.isin(["L1", "L4"])].copy()
    e = pd.read_csv(EVAL, usecols=[
        "image_id", "encoder_model", "decoder_model", "prompt_level",
        "original_image_path", "generated_image_path", "status",
    ]).rename(columns={"encoder_model": "encoder_name", "decoder_model": "decoder_name"})
    e = e[e.prompt_level.isin(["L1", "L4"])]
    if len(a) != 16000 or a.duplicated(KEY).any() or len(e) != 16000 or e.duplicated(KEY).any():
        raise ValueError("Expected unique 16,000-row L1/L4 score and image manifests")
    frame = a.merge(e, on=KEY, how="left", validate="one_to_one")
    if frame.status.isna().any() or (frame.status != "success").any():
        raise ValueError("Missing or unsuccessful L1/L4 reconstruction")
    for path_col in ["original_image_path", "generated_image_path"]:
        if not frame[path_col].map(lambda p: Path(p).is_file()).all():
            raise FileNotFoundError(f"Missing {path_col}")
    return frame.sort_values(KEY).reset_index(drop=True)


def endpoint_deltas(frame, columns):
    wide = frame.pivot(index=TRAJECTORY, columns="prompt_level", values=columns)
    if len(wide) * 2 != len(frame) or wide.isna().any().any():
        raise ValueError("Incomplete L1/L4 trajectory scores")
    result = pd.DataFrame(index=wide.index)
    for col in columns:
        result[col] = wide[(col, "L4")] - wide[(col, "L1")]
    return result.reset_index()


def sanity(frame):
    delta = endpoint_deltas(frame, list(COLS.values()))
    actual = {(metric, region): float(delta[col].mean()) for (metric, region), col in COLS.items()}
    for key, expected in EXPECTED.items():
        if abs(actual[key] - expected) >= 0.0005:
            raise ValueError(f"RQ3 sanity failed: {key} = {actual[key]:.9f}, expected {expected:.3f}")
    print("Sanity passed:", {f"{m}_{r}": round(v, 6) for (m, r), v in actual.items()}, flush=True)
    return delta, actual


def reference_metadata():
    rows = []
    for metadata_path in sorted(MASKS.glob("*/metadata.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        path = metadata_path.parent / "instance.png"
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 0
        rows.append({
            "image_id": metadata_path.parent.name,
            "area": float(mask.mean()),
            "prompt": str(metadata.get("prompt") or ""),
            "empty_list": not bool(metadata.get("voted_objects")),
            "empty_detection": not bool(metadata.get("num_detections")),
            "mask_path": str(path),
        })
    refs = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    if len(refs) != 500 or refs.image_id.duplicated().any() or int((refs.area == 0).sum()) != 45:
        raise ValueError("Reference masks are not the expected 500 with 45 empty foregrounds")
    refs["stratum"] = "empty FG"
    positive = refs.area > 0
    refs.loc[positive, "stratum"] = pd.qcut(refs.loc[positive, "area"], 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    return refs


def cluster_ci(delta, columns, n_boot=BOOTSTRAPS):
    by_ref = delta.groupby("image_id")[columns].mean().to_numpy(dtype=float)
    if not len(by_ref):
        raise ValueError("No reference clusters for bootstrap")
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, len(by_ref), size=(n_boot, len(by_ref)))
    bootstrap = by_ref[sampled].mean(axis=1)
    return by_ref.mean(axis=0), np.quantile(bootstrap, [0.025, 0.975], axis=0)


def slope_ci(delta):
    ref = delta.groupby("image_id")[["area", "gap"]].mean()
    x, y = ref.area.to_numpy(), ref.gap.to_numpy()
    def slope(xv, yv):
        centered = xv - xv.mean(axis=-1, keepdims=True)
        return (centered * (yv - yv.mean(axis=-1, keepdims=True))).sum(axis=-1) / (centered ** 2).sum(axis=-1)
    observed = float(slope(x, y))
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(0, len(ref), size=(BOOTSTRAPS, len(ref)))
    interval = np.quantile(slope(x[sampled], y[sampled]), [0.025, 0.975])
    return observed, interval


def donors(refs):
    ids = refs.image_id.to_list()
    area = refs.area.to_numpy()
    result = {}
    for i, image_id in enumerate(ids):
        distance = np.abs(area - area[i])
        distance[i] = np.inf
        result[image_id] = ids[int(np.argmin(distance))]
    return result


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def masked_views(path, mask, crop=False):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), "L")
    if mask_image.size != rgb.size:
        mask_image = mask_image.resize(rgb.size, Image.Resampling.NEAREST)
    black = Image.new("RGB", rgb.size)
    fg = Image.composite(rgb, black, mask_image)
    bg = Image.composite(black, rgb, mask_image)
    if crop:
        box = mask_image.getbbox()
        if box is not None:
            fg = fg.crop(box)
    return fg, bg


class Scorer:

    def __init__(self):
        sys.path.insert(0, str(ROOT / "step6-evaluate"))
        from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric
        self.clip = ClipMetric("openai/clip-vit-large-patch14", "cuda", True, True, 20)
        self.dino = DinoMetric("facebook/dinov2-base", "cuda", True, 224, True, 20)
        self.lpips = LpipsMetric("alex", "cuda", 224)

    def compute(self, originals, generated):
        import torch
        import torch.nn.functional as F
        from evaluate_generation_metrics import ensure_feature_tensor

        unique_originals = []
        original_indices = []
        seen = {}
        for image in originals:
            identity = id(image)
            if identity not in seen:
                seen[identity] = len(unique_originals)
                unique_originals.append(image)
            original_indices.append(seen[identity])

        def clip_features(images):
            data = self.clip.processor(images=images, return_tensors="pt")
            data = {key: value.to(self.clip.device) for key, value in data.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                features = self.clip.model.get_image_features(**data)
            return F.normalize(ensure_feature_tensor(features).float(), dim=-1)

        original_features = clip_features(unique_originals)[original_indices]
        generated_features = clip_features(generated)
        clip = (original_features * generated_features).sum(dim=-1).detach().cpu().numpy()

        def dino_features(images):
            resized = [image.resize((224, 224)) for image in images]
            data = self.dino.processor(images=resized, return_tensors="pt")
            data = {key: value.to(self.dino.device) for key, value in data.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                features = self.dino.model(**data)
            return F.normalize(ensure_feature_tensor(features).float(), dim=-1)

        dino_original = dino_features(unique_originals)[original_indices]
        dino_generated = dino_features(generated)
        dino = (dino_original * dino_generated).sum(dim=-1).detach().cpu().numpy()
        lpips_q = 1 - np.asarray(self.lpips.compute(originals, generated))
        return np.stack([clip, dino, lpips_q], axis=1)


def score_batch(scorer, tasks, mode, ref_cache):
    originals_fg, generated_fg, originals_bg, generated_bg = [], [], [], []
    for task in tasks:
        row, ref_mask, gen_mask = task
        if mode == "random":
            gen_mask = ref_mask
        ref_key = (row.image_id, mode)
        if ref_key not in ref_cache:
            ref_cache.clear()
            ref_cache[ref_key] = masked_views(row.original_image_path, ref_mask, crop=mode == "crop")
        original_fg, original_bg = ref_cache[ref_key]
        generated_fg_one, generated_bg_one = masked_views(row.generated_image_path, gen_mask, crop=mode == "crop")
        originals_fg.append(original_fg)
        originals_bg.append(original_bg)
        generated_fg.append(generated_fg_one)
        generated_bg.append(generated_bg_one)
    fg = scorer.compute(originals_fg, generated_fg)
    bg = scorer.compute(originals_bg, generated_bg)
    return [{"clip_fg": fg[i, 0], "dino_fg": fg[i, 1], "lpips_q_fg": fg[i, 2],
             "clip_bg": bg[i, 0], "dino_bg": bg[i, 1], "lpips_q_bg": bg[i, 2]}
            for i in range(len(tasks))]


def completed_keys(path):
    if not path.is_file():
        return set()
    return set(map(tuple, pd.read_csv(path, usecols=KEY)[KEY].itertuples(index=False, name=None)))


def append_scores(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.8f")


def record_elapsed(stage, seconds):
    timings = json.loads(TIMINGS.read_text()) if TIMINGS.is_file() else {}
    timings[stage] = timings.get(stage, 0.0) + seconds
    TIMINGS.write_text(json.dumps(timings, indent=2) + "\n")


def run_random(frame, refs, batch_size, limit):
    CACHE.mkdir(exist_ok=True)
    donor = donors(refs)
    ref_mask = {r.image_id: read_mask(r.mask_path) for r in refs.itertuples()}
    done = completed_keys(STAGE2)
    pending = frame.loc[[tuple(row) not in done for row in frame[KEY].itertuples(index=False, name=None)]]
    if limit:
        pending = pending.head(limit)
    print(f"Analysis 2: {len(pending)} image pairs to score", flush=True)
    if pending.empty:
        return
    scorer = Scorer()
    start = time.monotonic()
    last_recorded = start
    ref_cache = {}
    for offset in range(0, len(pending), batch_size):
        batch = pending.iloc[offset:offset + batch_size]
        tasks = [(row, ref_mask[donor[row.image_id]], None) for row in batch.itertuples(index=False)]
        scores = score_batch(scorer, tasks, "random", ref_cache)
        append_scores(STAGE2, [dict(zip(KEY, (row.image_id, row.encoder_name, row.decoder_name, row.prompt_level)),
                                    donor_id=donor[row.image_id], **score)
                               for row, score in zip(batch.itertuples(index=False), scores)])
        now = time.monotonic()
        record_elapsed("analysis2_seconds", now - last_recorded)
        last_recorded = now
        if (offset // batch_size) % 50 == 0:
            print(f"Analysis 2: {offset + len(batch)}/{len(pending)}, {time.monotonic() - start:.0f}s", flush=True)


def run_crop(frame, refs, batch_size, limit):
    CACHE.mkdir(exist_ok=True)
    eligible = refs.loc[refs.area > 0]
    prompts = dict(zip(eligible.image_id, eligible.prompt))
    ref_mask = {r.image_id: read_mask(r.mask_path) for r in eligible.itertuples()}
    done = completed_keys(STAGE3)
    subset = frame[frame.image_id.isin(prompts)]
    pending = subset.loc[[tuple(row) not in done for row in subset[KEY].itertuples(index=False, name=None)]]
    if limit:
        pending = pending.head(limit)
    print(f"Analysis 3: {len(pending)} generated images to detect, segment, and score", flush=True)
    if pending.empty:
        return
    sys.path.insert(0, str(ROOT / "step5-samGenPic"))
    from run_sam_genpic import load_models, run_groundingdino_batch, run_sam
    detector, segmenter = load_models(SimpleNamespace(
        sam_checkpoint=Path("external_refs/607272b663ba8baafe032684.pth"),
        sam_type="vit_h", gdino_model="IDEA-Research/grounding-dino-base", device="cuda",
    ))
    scorer = Scorer()
    start = time.monotonic()
    last_recorded = start
    ref_cache = {}
    for offset in range(0, len(pending), batch_size):
        batch = pending.iloc[offset:offset + batch_size]
        rows = list(batch.itertuples(index=False))
        detections = run_groundingdino_batch(
            [Path(row.generated_image_path) for row in rows],
            [prompts[row.image_id] for row in rows], detector,
            0.30, 0.25, 0.80, "cuda",
        )
        tasks, hit = [], []
        for row, (rgb, boxes, _, _) in zip(rows, detections):
            masks = run_sam(rgb, boxes, segmenter, "cuda")
            union = masks.any(axis=0) if masks.size else np.zeros(rgb.shape[:2], dtype=bool)
            tasks.append((row, ref_mask[row.image_id], union))
            hit.append(int(len(boxes) > 0))
        scores = score_batch(scorer, tasks, "crop", ref_cache)
        append_scores(STAGE3, [dict(zip(KEY, (row.image_id, row.encoder_name, row.decoder_name, row.prompt_level)),
                                    hit=h, **score)
                               for row, h, score in zip(rows, hit, scores)])
        now = time.monotonic()
        record_elapsed("analysis3_seconds", now - last_recorded)
        last_recorded = now
        if (offset // batch_size) % 50 == 0:
            print(f"Analysis 3: {offset + len(batch)}/{len(pending)}, {time.monotonic() - start:.0f}s", flush=True)


def format_delta(value, ci=None):
    return f"{value:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci is not None else "")


def verified_cache(path, expected_keys):
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed score checkpoint: {path}")
    result = pd.read_csv(path)
    if len(result) != len(expected_keys) or result.duplicated(KEY).any() or set(map(tuple, result[KEY].itertuples(index=False, name=None))) != expected_keys:
        raise ValueError(f"Incomplete/duplicate score checkpoint: {path}, {len(result)} rows")
    return result


def write_report(frame, base_delta, baseline, refs):
    expected2 = set(map(tuple, frame[KEY].itertuples(index=False, name=None)))
    expected3 = set(map(tuple, frame.loc[frame.image_id.isin(refs.loc[refs.area > 0, "image_id"]), KEY].itertuples(index=False, name=None)))
    random_scores = verified_cache(STAGE2, expected2)
    crop_scores = verified_cache(STAGE3, expected3)
    score_columns = [f"{m}_{r}" for m in METRICS for r in REGIONS]
    random_delta = endpoint_deltas(random_scores, score_columns)
    crop_delta = endpoint_deltas(crop_scores, score_columns)
    lines = ["# RQ3 regional measurement controls", "",
             "Existing L1/L4 reconstructions only; no new reconstruction images generated. "
             "All intervals use reference-cluster bootstrap (2,000 replicates, seed 20260724).", "",
             "### Sanity", "",
             "| metric | original ΔFG | reproduced ΔFG | original ΔBG | reproduced ΔBG |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for metric in METRICS:
        lines.append(f"| {metric} | {EXPECTED[metric, 'fg']:+.3f} | {baseline[metric, 'fg']:+.3f} | "
                     f"{EXPECTED[metric, 'bg']:+.3f} | {baseline[metric, 'bg']:+.3f} |")
    lines += ["", "### Analysis 1: mask-area strata", "",
              "| stratum | n refs | area range | ΔFG CLIP | ΔFG DINO | ΔFG LPIPS-Q | ΔBG CLIP | ΔBG DINO | ΔBG LPIPS-Q |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    joined = base_delta.merge(refs[["image_id", "area", "stratum"]], on="image_id", validate="many_to_one")
    cols = [COLS[m, r] for r in REGIONS for m in METRICS]
    for name in ["empty FG", "Q1", "Q2", "Q3", "Q4"]:
        group = joined[joined.stratum == name]
        values, ci = cluster_ci(group, cols)
        a = group.area
        area_range = f"{a.min():.3f}–{a.max():.3f}"
        lines.append(f"| {name} | {group.image_id.nunique()} | {area_range} | "
                     + " | ".join(format_delta(v, ci[:, i]) for i, v in enumerate(values)) + " |")
    lines += [""]
    for metric in METRICS:
        reg = joined[["image_id", "area"]].copy()
        reg["gap"] = joined[COLS[metric, "bg"]] - joined[COLS[metric, "fg"]]
        slope, ci = slope_ci(reg)
        lines.append(f"- Regression `(ΔBG−ΔFG) ~ a`, {metric}: slope {format_delta(slope, ci)} per unit area fraction.")

    true_fg = base_delta[TRAJECTORY + [COLS[m, "fg"] for m in METRICS]].copy()
    comparison = true_fg.merge(random_delta, on=TRAJECTORY, validate="one_to_one")
    lines += ["", "### Analysis 2: area-matched borrowed masks", "",
              "| metric | Δ true FG | Δ random region | difference [95% CI] |",
              "| --- | ---: | ---: | ---: |"]
    for metric in METRICS:
        true = COLS[metric, "fg"]
        random = f"{metric}_fg"
        comparison["difference"] = comparison[true] - comparison[random]
        estimate, ci = cluster_ci(comparison, [true, random, "difference"])
        lines.append(f"| {metric} | {estimate[0]:+.3f} | {estimate[1]:+.3f} | {format_delta(estimate[2], ci[:, 2])} |")
    lines += ["", "Borrowed-mask complement endpoint gains:", "",
              "| metric | Δ random complement [95% CI] |", "| --- | ---: |"]
    for metric in METRICS:
        estimate, ci = cluster_ci(random_delta, [f"{metric}_bg"])
        lines.append(f"| {metric} | {format_delta(estimate[0], ci[:, 0])} |")

    lines += ["", "### Analysis 3: consensus prompt + crop", "",
              "| metric | ΔFG crop [95% CI] | ΔBG [95% CI] | ΔBG−ΔFG [95% CI] |",
              "| --- | ---: | ---: | ---: |"]
    for metric in METRICS:
        x = crop_delta[["image_id", f"{metric}_fg", f"{metric}_bg"]].copy()
        x["gap"] = x[f"{metric}_bg"] - x[f"{metric}_fg"]
        estimate, ci = cluster_ci(x, [f"{metric}_fg", f"{metric}_bg", "gap"])
        lines.append(f"| {metric} | {format_delta(estimate[0], ci[:, 0])} | "
                     f"{format_delta(estimate[1], ci[:, 1])} | {format_delta(estimate[2], ci[:, 2])} |")
    hits = crop_scores.groupby("prompt_level").hit.agg(["mean", "sum", "count"])
    lines += ["", "| level | detected ≥1 consensus object | empty detections | count |",
              "| --- | ---: | ---: | ---: |"]
    for level in ["L1", "L4"]:
        h = hits.loc[level]
        lines.append(f"| {level} | {h['mean']:.1%} | {int(h['count'] - h['sum'])} | "
                     f"{int(h['sum'])}/{int(h['count'])} |")

    n_empty_list = int(refs.empty_list.sum())
    n_empty_mask = int((refs.area == 0).sum())
    timings = json.loads(TIMINGS.read_text()) if TIMINGS.is_file() else {}
    minutes2 = timings.get("analysis2_seconds", 0) / 60
    minutes3 = timings.get("analysis3_seconds", 0) / 60
    lines += ["", "### Notes", "",
              "- Interpretation: the original foreground<background ordering weakens with reference-mask area "
              "and reverses for CLIP/DINO in the largest-area quartile. Under the joint consensus-prompt + crop "
              "control, the CLIP and DINO gap intervals include zero, whereas the LPIPS-Q gap remains positive. "
              "The blanket three-metric RQ3 claim is therefore measurement-dependent.",
              f"- Analysis 1 has {n_empty_mask} empty-foreground references. "
              "Area quartiles are computed among the other 455 references; each reference contributes 16 matched trajectories. "
              "The original method masks generated images separately, so an empty reference mask does not imply a zero foreground gain.",
              f"- Analysis 3 excludes {n_empty_mask} empty-mask references: {n_empty_list} have empty voted lists, "
              f"and {n_empty_mask - n_empty_list} has a nonempty list but no detected box. "
              f"The analysis retains {500 - n_empty_mask} references and {len(crop_delta):,} trajectories.",
              "- For a generated image with no consensus-prompt detection, the foreground score uses an all-black "
              "uncropped canvas because no bounding box exists; such images remain in both endpoint comparisons.",
              "- The area-matched donor is the nearest other reference by absolute mask-area fraction, "
              "with image-ID order breaking ties. Borrowed masks are nearest-neighbor resized to each image canvas. "
              "Empty masks may borrow other empty masks. This control also changes the original asymmetric "
              "(separately detected) masks into one common spatial mask, so a difference is not uniquely attributable to object semantics.",
              "- CLIP ViT-L/14, DINOv2-base, and LPIPS-Alex use the original evaluation preprocessing; "
              "DINO and LPIPS resize to 224 pixels. Consensus detection uses Grounding DINO thresholds 0.30/0.25, "
              "class-agnostic NMS IoU 0.80, and SAM ViT-H. Existing reference masks are reused because they "
              "were already generated from the voted consensus lists; all eligible generated images were "
              "re-detected and re-segmented with those lists. All image transforms are in memory.",
              "- Detection/segmentation reruns can change masks even when the prompt text is unchanged. "
              "In an audit of one such image (test_04315, internvl/flux, L1), the original mask covered "
              "97.9% of pixels, while the rerun covered 48.2% (mask IoU 0.492): the original detector "
              "found both prompted objects, but the rerun found only one. Thus Analysis 3 combines "
              "prompt/crop changes with possible detector-run variation; its bootstrap intervals do not "
              "capture that variation.",
              "- Intervals describe reference-sampling uncertainty, not detector or metric-model uncertainty. "
              "The optional spatial-map control (Analysis 4) was not run.",
              f"- Recorded scoring time (excluding model startup, input checks, and bootstrap): "
              f"Analysis 2 {minutes2:.1f} min; Analysis 3 {minutes3:.1f} min.", ""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "1", "2", "3", "report"], default="all")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Pilot only; report rejects incomplete caches")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("batch-size must be positive and limit nonnegative")
    started = time.monotonic()
    frame = load_data()
    base_delta, baseline = sanity(frame)
    refs = reference_metadata()
    print(f"Reference masks: {len(refs)}, empty FG: {(refs.area == 0).sum()}, "
          f"empty voted list: {refs.empty_list.sum()}", flush=True)
    if args.stage in ["all", "2"]:
        run_random(frame, refs, args.batch_size, args.limit)
    if args.stage in ["all", "3"]:
        run_crop(frame, refs, args.batch_size, args.limit)
    if args.stage in ["all", "report"]:
        write_report(frame, base_delta, baseline, refs)
    print(f"Elapsed: {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
