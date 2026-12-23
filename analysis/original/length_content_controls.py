from __future__ import annotations

import copy
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_versions/02_i2t2i_semantic_reconstruction/paper_rewriting_output/final_paper/manuscript_revision_02/source_data"
GENERATE = ROOT / "step3-generate"
CHECK_DIR = ROOT / "analysis/pipeline_check"
REPEAT_DIR = ROOT / "analysis/pipeline_check_repeat"
EXPANDED_DIR = ROOT / "analysis/pipeline_check_expanded"
DOCCI_DIR = ROOT / "generations/control_docci"
TRUNC_DIR = ROOT / "generations/control_trunc"
TRUNC_TEXTS = ROOT / "analysis/control_trunc_texts.csv"
CONTROL_SCORES = ROOT / "analysis/control_scores.csv"
OUTPUT = ROOT / "analysis/length_content_results.md"
IMAGES = ROOT / "step1-choicePic/outputs/base_images"
COMFY_URL = "http://local-runtime.invalid"
METRICS = {
    "CLIP": "clip_I_G_global",
    "DINOv2": "dino_I_G_global",
    "LPIPS-Q": "lpips_I_G_global_quality",
}
GENERATORS = ["zimage", "qwen", "flux", "ernie"]
GENERATOR_NAMES = {"zimage": "Z-Image", "qwen": "Qwen-Image",
                   "flux": "FLUX.1-schnell", "ernie": "ERNIE-Image"}
DESCRIBER_NAMES = {
    "doubao_chat_doubao-seed-2-0-mini-260428": "Doubao Seed 2.0 mini",
    "openai_responses_gpt-5.4-mini": "GPT-5.4-mini",
    "internvl_chat_internvl": "InternVL2.5-38B",
    "qwen-vl_chat_qwen-vl": "Qwen2.5-VL-72B",
}
EXPECTED = np.array([[.717, .467, .334], [.748, .531, .357],
                     [.767, .582, .393], [.782, .617, .406]])
SEED = 2026
BOOT_SEED = 20260724
BOOTSTRAPS = 2000
SEED_SIGMA = {"CLIP": .030, "DINOv2": .047, "LPIPS-Q": .025}

sys.path.insert(0, str(GENERATE))
import run_generate as generation


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def sanity():
    scores = pd.read_csv(SOURCE / "reconstruction_metrics.csv")
    captions = pd.read_csv(SOURCE / "caption_texts.csv")
    keys = ["image_id", "encoder_name", "decoder_name", "prompt_level"]
    if len(scores) != 32000 or scores.image_id.nunique() != 500 or len(captions) != 8000:
        raise ValueError("Unexpected main-grid or caption dimensions")
    if scores.duplicated(keys).any() or captions.duplicated(["image_id", "encoder_name", "prompt_level"]).any():
        raise ValueError("Duplicate main-grid or caption keys")
    means = scores.groupby("prompt_level")[list(METRICS.values())].mean().reindex(["L1", "L2", "L3", "L4"]).to_numpy()
    if not np.array_equal(np.round(means, 3), EXPECTED):
        raise ValueError(f"Stage-3 metric sanity failed: {means}")
    if set(scores.decoder_name) != set(GENERATORS):
        raise ValueError("Unexpected generator labels")
    docci = pd.read_csv(ROOT / "step1-choicePic/outputs/07_selected_base_data.csv")
    if len(docci) != 500 or set(docci.example_id) != set(scores.image_id) or docci.description.isna().any():
        raise ValueError("Incomplete DOCCI original descriptions")
    subset = set((GENERATE / "seed_stability_subset_50.txt").read_text().split())
    if len(subset) != 50 or not subset.issubset(set(scores.image_id)):
        raise ValueError("Invalid 50-reference seed subset")
    paths = {}
    for image_id in scores.image_id.unique():
        path = IMAGES / f"{image_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[image_id] = path
    for generator in GENERATORS:
        workflow = generation.build_workflow_path(generation.load_json(GENERATE / "config.json"), GENERATE, generator)
        if not workflow.is_file():
            raise FileNotFoundError(workflow)
    return scores, captions, docci, subset, paths


def pipeline_cells(scores, captions):
    rng = np.random.default_rng(SEED)
    cap = captions.set_index(["image_id", "encoder_name", "prompt_level"])
    cells = []
    for generator in GENERATORS:
        candidates = scores[(scores.prompt_level == "L4") & (scores.decoder_name == generator)].sort_values(
            ["image_id", "encoder_name"]
        ).reset_index(drop=True)
        for i in rng.choice(len(candidates), 2, replace=False):
            row = candidates.iloc[int(i)].to_dict()
            row["text"] = cap.loc[(row["image_id"], row["encoder_name"], "L4"), "text"]
            old_image = GENERATE / "outputs" / row["encoder_name"] / "L4" / generator / f"{row['image_id']}.png"
            if not old_image.is_file():
                raise FileNotFoundError(old_image)
            row["old_image"] = old_image
            cells.append(row)
    return cells


def generate_one(generator, text, destination, workflow_cache):
    if destination.exists():
        with Image.open(destination) as existing:
            expected = (1328, 1328) if generator == "qwen" else (1024, 1024)
            if existing.size != expected:
                raise ValueError(f"Existing control image has wrong size: {destination} {existing.size}")
        return "reused existing check image"
    workflow = copy.deepcopy(workflow_cache[generator][0])
    text_node, output_node = workflow_cache[generator][1:]
    workflow[text_node]["inputs"]["text"] = text
    prompt_id = generation.queue_prompt(COMFY_URL, workflow, f"control-check-{generator}-{time.time_ns()}", 120)
    task = generation.wait_history(COMFY_URL, prompt_id, 900, 1.0)
    info = generation.extract_first_image_info(task, output_node)
    image = generation.download_generated_image(COMFY_URL, info, 120)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as f:
        f.write(image)
    return prompt_id


def word_count(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def truncate_at_sentence(text, target):
    pieces = re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s+", text.strip())
    prefixes = [" ".join(pieces[:i]).strip() for i in range(1, len(pieces) + 1)]
    return min(prefixes, key=lambda value: (abs(word_count(value) - target), word_count(value)))


def prepare_trunc_texts(captions, subset):
    cap = captions[captions.image_id.isin(subset) & captions.prompt_level.isin(["L3", "L4"])]
    if len(cap) != 400:
        raise ValueError(f"Expected 400 L3/L4 captions for 50 references × 4 describers; got {len(cap)}")
    wide = cap.pivot(index=["image_id", "encoder_name"], columns="prompt_level", values=["text", "word_count"])
    rows = []
    for (image_id, describer), row in wide.iterrows():
        l3_text = row[("text", "L3")]
        l4_text = row[("text", "L4")]
        target = int(row[("word_count", "L3")])
        if word_count(l3_text) != target or word_count(l4_text) != int(row[("word_count", "L4")]):
            raise ValueError(f"Word-count provenance mismatch: {image_id} {describer}")
        truncated = truncate_at_sentence(l4_text, target)
        rows.append({"image_id": image_id, "encoder_name": describer,
                     "l3_text": l3_text, "l4_text": l4_text, "truncated_l4_text": truncated,
                     "l3_words": target, "l4_words": word_count(l4_text),
                     "truncated_l4_words": word_count(truncated)})
    result = pd.DataFrame(rows)
    if len(result) != 200 or result.duplicated(["image_id", "encoder_name"]).any():
        raise ValueError("Incomplete truncation texts")
    if TRUNC_TEXTS.is_file():
        prior = pd.read_csv(TRUNC_TEXTS)
        if not result.equals(prior):
            raise ValueError("Existing truncation-text manifest differs; will not overwrite")
    else:
        result.to_csv(TRUNC_TEXTS, index=False)
    return result


def control_job_lists(docci, trunc):
    a = []
    for generator in GENERATORS:
        for row in docci.sort_values("example_id").itertuples():
            a.append((generator, row.description.strip(), DOCCI_DIR / generator / f"{row.example_id}.png"))
    b = []
    for generator in GENERATORS:
        for condition, field in [("L3", "l3_text"), ("L4", "l4_text"),
                                 ("truncated_L4", "truncated_l4_text")]:
            for row in trunc.sort_values(["image_id", "encoder_name"]).itertuples():
                b.append((generator, getattr(row, field),
                          TRUNC_DIR / condition / generator / row.encoder_name / f"{row.image_id}.png"))
    if len(a) != 2000 or len(b) != 2400:
        raise ValueError("Expected 2,000 DOCCI and 2,400 B-control generation jobs")
    return a, b


def generate_jobs(jobs, workflows, label):
    retries = 0
    started = time.time()
    for i, (generator, text, path) in enumerate(jobs, 1):
        for attempt in range(1, 3):
            try:
                generate_one(generator, text, path, workflows)
                break
            except Exception as exc:
                retries += 1
                print(f"{label} retry {attempt}, {generator}, {path.name}: {exc}", flush=True)
                if attempt == 2:
                    raise RuntimeError(f"{label} failed: {path}") from exc
        if i % 25 == 0 or i == len(jobs):
            print(f"{label}: {i}/{len(jobs)} generated or verified, elapsed {(time.time()-started)/60:.1f} min", flush=True)
    return retries


def generate_controls():
    scores, captions, docci, subset, paths = sanity()
    if not (ROOT / "analysis/pipeline_consistency_differences.csv").is_file():
        raise FileNotFoundError("3.0b difference data must exist before running the controls")
    token_counts = ROOT / "analysis/docci_token_counts.csv"
    if not token_counts.is_file() or len(pd.read_csv(token_counts)) != 2000:
        raise ValueError("DOCCI tokenizer statistics must be complete before generation")
    try:
        generation.http_json(COMFY_URL + "/system_stats", timeout=5)
    except Exception as exc:
        raise RuntimeError("ComfyUI must be running at 127.0.0.1:8188") from exc
    trunc = prepare_trunc_texts(captions, subset)
    a, b = control_job_lists(docci, trunc)
    workflows = workflow_cache(prune_enhancer=True)
    print("Starting 3.1 DOCCI generation (2,000 images)", flush=True)
    retries_a = generate_jobs(a, workflows, "DOCCI")
    print("Starting 3.2 same-run L3/full-L4/truncated-L4 generation (2,400 images)", flush=True)
    retries_b = generate_jobs(b, workflows, "B control")
    print(f"Generation complete; retry attempts A={retries_a}, B={retries_b}", flush=True)


def score_control_images():
    scores, captions, docci, subset, paths = sanity()
    trunc = prepare_trunc_texts(captions, subset)
    jobs = []
    for generator in GENERATORS:
        for row in docci.sort_values("example_id").itertuples():
            jobs.append({"condition": "DOCCI", "image_id": row.example_id, "encoder_name": "DOCCI",
                         "decoder_name": generator, "text": row.description.strip(),
                         "words": word_count(row.description),
                         "path": DOCCI_DIR / generator / f"{row.example_id}.png"})
        for condition, field, words_field in [("L3", "l3_text", "l3_words"),
                                               ("L4", "l4_text", "l4_words"),
                                               ("truncated_L4", "truncated_l4_text", "truncated_l4_words")]:
            for row in trunc.sort_values(["image_id", "encoder_name"]).itertuples():
                jobs.append({"condition": condition, "image_id": row.image_id,
                             "encoder_name": row.encoder_name, "decoder_name": generator,
                             "text": getattr(row, field), "words": getattr(row, words_field),
                             "path": TRUNC_DIR / condition / generator / row.encoder_name / f"{row.image_id}.png"})
    if len(jobs) != 4400:
        raise ValueError("Control scoring manifest is incomplete")
    for job in jobs:
        if not job["path"].is_file():
            raise FileNotFoundError(job["path"])
    key_cols = ["condition", "image_id", "encoder_name", "decoder_name"]
    header = key_cols + ["words", *METRICS.values(), "image_path"]
    done = set()
    if CONTROL_SCORES.is_file():
        prior = pd.read_csv(CONTROL_SCORES)
        if not set(header).issubset(prior.columns) or prior.duplicated(key_cols).any():
            raise ValueError("Existing control score file has invalid schema or duplicate keys")
        done = set(map(tuple, prior[key_cols].itertuples(index=False, name=None)))
    pending = [job for job in jobs if tuple(job[k] for k in key_cols) not in done]
    print(f"Scoring {len(pending)} pending of 4,400 control images", flush=True)
    if not pending:
        return
    sys.path.insert(0, str(ROOT / "step6-evaluate"))
    from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric

    clip = ClipMetric("openai/clip-vit-large-patch14", "cuda", True, True, 20)
    dino = DinoMetric("facebook/dinov2-base", "cuda", True, 224, True, 20)
    lpips = LpipsMetric("alex", "cuda", 224)
    started = time.time()
    with CONTROL_SCORES.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        if not done:
            writer.writeheader()
        for start in range(0, len(pending), 8):
            batch = pending[start:start + 8]
            originals, generated = [], []
            for job in batch:
                with Image.open(paths[job["image_id"]]) as im:
                    originals.append(im.convert("RGB"))
                with Image.open(job["path"]) as im:
                    generated.append(im.convert("RGB"))
            cs = clip.compute([job["text"] for job in batch], originals, generated)[0]
            ds = dino.compute(originals, generated)
            ps = lpips.compute(originals, generated)
            for job, c, d, p in zip(batch, cs, ds, ps):
                writer.writerow({**{k: job[k] for k in key_cols}, "words": job["words"],
                                 METRICS["CLIP"]: c, METRICS["DINOv2"]: d,
                                 METRICS["LPIPS-Q"]: 1 - p, "image_path": str(job["path"])})
            stream.flush()
            if (start // 8 + 1) % 25 == 0 or start + len(batch) == len(pending):
                print(f"Scored {start+len(batch)}/{len(pending)} pending, elapsed {(time.time()-started)/60:.1f} min", flush=True)
    result = pd.read_csv(CONTROL_SCORES)
    if len(result) != 4400 or result.duplicated(key_cols).any():
        raise ValueError("Control scoring did not yield exactly 4,400 unique rows")
    print(f"Wrote {CONTROL_SCORES}", flush=True)


def clustered_contrast(frame):
    per_reference = frame.groupby("image_id")[list(METRICS)].mean().sort_index()
    vals = per_reference.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite paired contrast values")
    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(0, len(vals), size=(BOOTSTRAPS, len(vals)))
    mean = vals.mean(axis=0)
    ci = np.quantile(vals[indices].mean(axis=1), [.025, .975], axis=0)
    return {metric: (float(mean[i]), float(ci[0, i]), float(ci[1, i]))
            for i, metric in enumerate(METRICS)}


def contrast_cells(name, scope, result):
    return [name, scope, *[f"{result[metric][0]:+.5f} [{result[metric][1]:+.5f}, {result[metric][2]:+.5f}]"
                            for metric in METRICS]]


def score_means(frame, words):
    return [len(frame), f"{words:.2f}", *[f"{frame[metric].mean():.5f}" for metric in METRICS]]


def analyze_controls():
    old, captions, docci_text, subset, paths = sanity()
    if not CONTROL_SCORES.is_file():
        raise FileNotFoundError(CONTROL_SCORES)
    controls = pd.read_csv(CONTROL_SCORES).rename(columns={raw: name for name, raw in METRICS.items()})
    key = ["condition", "image_id", "encoder_name", "decoder_name"]
    if len(controls) != 4400 or controls.duplicated(key).any() or controls[list(METRICS)].isna().any().any():
        raise ValueError("Control score coverage or quality failed")
    expected_counts = {"DOCCI": 2000, "L3": 800, "L4": 800, "truncated_L4": 800}
    if controls.condition.value_counts().to_dict() != expected_counts:
        raise ValueError(f"Unexpected control conditions: {controls.condition.value_counts().to_dict()}")
    old = old.rename(columns={raw: name for name, raw in METRICS.items()})
    token = pd.read_csv(ROOT / "analysis/docci_token_counts.csv")
    trunc = pd.read_csv(TRUNC_TEXTS)
    runtime = json.loads((ROOT / "analysis/control_run_metadata.json").read_text(encoding="utf-8"))
    bias_data = pd.read_csv(ROOT / "analysis/pipeline_consistency_differences.csv")
    if len(bias_data) != 48 or bias_data.duplicated(["image_id", "encoder_name", "decoder_name"]).any():
        raise ValueError("3.0b bias manifest must contain 48 unique cells")
    bias = bias_data.groupby("decoder_name")[[f"{m}_difference" for m in METRICS]].mean()
    if set(bias.index) != set(GENERATORS):
        raise ValueError("Missing generator bias estimates")

    condition_rows = []
    for level in ("L3", "L4"):
        frame = old[old.prompt_level == level]
        words = captions[captions.prompt_level == level].word_count.mean()
        condition_rows.append([level + " (existing main grid)", "500 references × 4 describers × 4 generators",
                               *score_means(frame, words)])
    for condition, label, scope in [("L3", "L3 (same-run B)", "50 × 4 × 4"),
                                     ("L4", "L4 (same-run B)", "50 × 4 × 4"),
                                     ("DOCCI", "DOCCI", "500 × 4 generators"),
                                     ("truncated_L4", "Truncated L4 (same-run B)", "50 × 4 × 4")]:
        frame = controls[controls.condition == condition]
        condition_rows.append([label, scope, *score_means(frame, frame.words.mean())])

    docci = controls[controls.condition == "DOCCI"]
    paired_rows = []
    by_generator_rows = []
    for level in ("L4", "L3"):
        old_level = old[old.prompt_level == level]
        baseline = old_level.groupby(["image_id", "decoder_name"], as_index=False)[list(METRICS)].mean()
        pair = docci.merge(baseline, on=["image_id", "decoder_name"], suffixes=("_new", "_old"), validate="one_to_one")
        if len(pair) != 2000:
            raise ValueError(f"Incomplete DOCCI/{level} pairing")
        for corrected in (True, False):
            diff = pair[["image_id", "decoder_name"]].copy()
            for metric in METRICS:
                diff[metric] = pair[f"{metric}_new"] - pair[f"{metric}_old"]
                if corrected:
                    diff[metric] -= pair.decoder_name.map(bias[f"{metric}_difference"])
            mode = "corrected" if corrected else "raw"
            paired_rows.append(contrast_cells(f"DOCCI − {level} (4-describer mean)",
                                              f"all 500 refs × 4 generators; {mode}", clustered_contrast(diff)))
            no_qwen = diff[diff.decoder_name != "qwen"]
            paired_rows.append(contrast_cells(f"DOCCI − {level} (3-generator sensitivity)",
                                              f"500 refs; exclude Qwen-Image; {mode}", clustered_contrast(no_qwen)))
            if level == "L4":
                for generator in GENERATORS:
                    by_generator_rows.append([GENERATOR_NAMES[generator], mode, *contrast_cells("", "", clustered_contrast(
                        diff[diff.decoder_name == generator]))[2:]])
        for describer in sorted(old_level.encoder_name.unique()):
            base_desc = old_level[old_level.encoder_name == describer]
            merged = docci.merge(base_desc, on=["image_id", "decoder_name"],
                                 suffixes=("_new", "_old"), validate="one_to_one")
            if len(merged) != 2000:
                raise ValueError(f"Incomplete describer-specific DOCCI/{level} pairing")
            for corrected in (True, False):
                diff = merged[["image_id", "decoder_name"]].copy()
                for metric in METRICS:
                    diff[metric] = merged[f"{metric}_new"] - merged[f"{metric}_old"]
                    if corrected:
                        diff[metric] -= merged.decoder_name.map(bias[f"{metric}_difference"])
                paired_rows.append(contrast_cells(f"DOCCI − {level} ({DESCRIBER_NAMES[describer]})",
                                                  "500 refs × 4 generators; " + ("corrected" if corrected else "raw"),
                                                  clustered_contrast(diff)))

    b_key = ["image_id", "encoder_name", "decoder_name"]
    truncated = controls[controls.condition == "truncated_L4"]
    for other, label in [("L3", "same-run L3"), ("L4", "same-run complete L4")]:
        rhs = controls[controls.condition == other]
        merged = truncated.merge(rhs, on=b_key, suffixes=("_trunc", "_other"), validate="one_to_one")
        if len(merged) != 800:
            raise ValueError(f"Incomplete same-run B pairing: {other}")
        diff = merged[["image_id", "decoder_name"]].copy()
        for metric in METRICS:
            diff[metric] = merged[f"{metric}_trunc"] - merged[f"{metric}_other"]
        paired_rows.append(contrast_cells(f"Truncated L4 − {label}",
                                          "50 refs × 4 describers × 4 generators; uncorrected", clustered_contrast(diff)))

    token_rows = []
    for generator in GENERATORS:
        sub = token[token.generator == generator]
        if len(sub) != 500:
            raise ValueError(f"Token counts incomplete for {generator}")
        counts = []
        if generator == "zimage":
            counts.append(f">512: {(sub.primary_tokens > 512).sum()}")
        elif generator == "qwen":
            counts += [f">512 default: {(sub.primary_tokens > 512).sum()}",
                       f">1024 hard cap: {(sub.primary_tokens > 1024).sum()}"]
        elif generator == "flux":
            counts += [f"CLIP-L >1 chunk: {(sub.clip_l_chunks > 1).sum()}",
                       f"T5 >256 (retained): {(sub.t5_tokens > 256).sum()}"]
        else:
            counts.append("no explicit encoder cap in workflow")
        extra = f"; CLIP-L max {int(sub.clip_l_tokens.max())}, T5 max {int(sub.t5_tokens.max())}" if generator == "flux" else ""
        token_rows.append([GENERATOR_NAMES[generator], f"{sub.words.mean():.2f}", int(sub.words.median()), int(sub.words.max()),
                           f"{int(sub.primary_tokens.max())}{extra}", "; ".join(counts)])

    consistency = bias_data.copy()
    summary_rows = []
    rng = np.random.default_rng(BOOT_SEED)
    for generator, frame in [(g, consistency[consistency.decoder_name == g]) for g in GENERATORS] + [("overall", consistency)]:
        boot = rng.integers(0, len(frame), size=(BOOTSTRAPS, len(frame)))
        for metric in METRICS:
            vals = frame[f"{metric}_difference"].to_numpy()
            lo, hi = np.quantile(vals[boot].mean(axis=1), [.025, .975])
            summary_rows.append([GENERATOR_NAMES.get(generator, generator), metric, f"{vals.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]",
                                 f"{vals.std(ddof=1)/SEED_SIGMA[metric]:.3f}"])

    prior_report = OUTPUT.read_text(encoding="utf-8")
    prefix = (prior_report.split("### DOCCI text stats", 1)[0].split("### Notes", 1)[0].rstrip()
              .replace("Condition A will therefore report", "Condition A reports")
              .replace("Condition B will compare", "Condition B compares"))
    prior_sections = prior_report.split("### Notes", 1)
    consistency_notes = (prior_sections[1].split("- DOCCI uses", 1)[0].strip().splitlines()
                         if len(prior_sections) == 2 else [])
    lines = [prefix, "", "### DOCCI text stats", ""]
    lines += table(["generator", "words mean", "median", "max", "max tokens per encoder", "truncated/chunked counts"], token_rows)
    lines += ["", "### Condition means (full image)", ""]
    lines += table(["condition", "scope", "n", "words (mean)", *METRICS], condition_rows)
    lines += ["", "### Paired contrasts", ""]
    lines += table(["contrast", "scope", "ΔCLIP [CI]", "ΔDINOv2 [CI]", "ΔLPIPS-Q [CI]"], paired_rows)
    lines += ["", "### DOCCI − L4 by generator", ""]
    lines += table(["generator", "estimate", "ΔCLIP [CI]", "ΔDINOv2 [CI]", "ΔLPIPS-Q [CI]"], by_generator_rows)
    lines += ["", "### Notes", "", *consistency_notes,
              "- DOCCI uses original descriptions after trimming only leading/trailing whitespace; each description is sent to all four generators with seed 2026.",
              "- FLUX.1-schnell's CLIP-L path uses only its first chunk; the table records descriptions that form additional CLIP-L chunks. Its T5 path retains the reported >256-token descriptions.",
              "- ERNIE's disconnected prompt-enhancer output branch was omitted; a one-cell check against the unpruned workflow was pixel-identical. The raw text still enters its encoder directly.",
              "- Condition A uses existing-grid L3/L4 scores. Corrected difference = raw DOCCI − existing difference − the same generator's mean 3.0b new-minus-old bias (12 cells per generator). Bias point estimates are held fixed in the reference-cluster CIs.",
              "- Condition B uses only same-run generated L3, complete L4 and truncated L4 images; all 800 comparisons are paired on reference, describer and generator and have no bias correction.",
              f"- Truncated L4 minus L3 words: mean {(trunc.truncated_l4_words-trunc.l3_words).mean():+.3f}; mean absolute difference {(trunc.truncated_l4_words-trunc.l3_words).abs().mean():.3f}; max absolute difference {(trunc.truncated_l4_words-trunc.l3_words).abs().max():.0f}.",
              f"- Paired CIs use reference-cluster bootstrap, {BOOTSTRAPS:,} replicates, seed {BOOT_SEED}, percentile 2.5%/97.5%; the 3.0b reproducibility CIs use the requested cell bootstrap.",
              "- Optional same-run Qwen-Image 2,000-image L4 sensitivity control was not run; the mandatory three-generator exclusion sensitivity is reported above.",
              f"- Control runtime: DOCCI image-generation span {runtime['docci_generation_span_min']:.1f} min; B image-generation span {runtime['b_generation_span_min']:.1f} min; metric scoring {runtime['metric_scoring_elapsed_min']:.1f} min. Generation spans use first-to-last PNG modification times.",
              f"- Control generation retry attempts: DOCCI {runtime['generation_retry_attempts_docci']}, B {runtime['generation_retry_attempts_b']}.",
              "- Control image counts: DOCCI 2,000; same-run L3 800; same-run complete L4 800; same-run truncated L4 800. All expected images and scores were present; anomalous/corrupt images: 0.",
              "", "### Reproducibility summary", ""]
    lines += table(["generator", "metric", "mean new − old [95% CI]", "SD/seed σ"], summary_rows)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote final {OUTPUT}", flush=True)


def evaluate_check(cells, paths):
    sys.path.insert(0, str(ROOT / "step6-evaluate"))
    from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric

    clip = ClipMetric("openai/clip-vit-large-patch14", "cuda", True, True, 20)
    dino = DinoMetric("facebook/dinov2-base", "cuda", True, 224, True, 20)
    lpips = LpipsMetric("alex", "cuda", 224)
    originals = [Image.open(paths[c["image_id"]]).convert("RGB") for c in cells]
    recreated = [Image.open(c["check_image"]).convert("RGB") for c in cells]
    cs = clip.compute([c["text"] for c in cells], originals, recreated)[0]
    ds = dino.compute(originals, recreated)
    ps = lpips.compute(originals, recreated)
    for c, clip_score, dino_score, lpips_distance in zip(cells, cs, ds, ps):
        c["new_scores"] = {"CLIP": clip_score, "DINOv2": dino_score, "LPIPS-Q": 1 - lpips_distance}
        with Image.open(c["old_image"]) as old, Image.open(c["check_image"]) as new:
            c["pixels_identical"] = old.size == new.size and np.array_equal(np.asarray(old), np.asarray(new))


def version_info():
    comfy_python = "external_refs/25f0143fddcb009097856100"
    script = "import torch, transformers, sys; print(sys.version.split()[0], torch.__version__, transformers.__version__, torch.version.cuda)"
    info = subprocess.check_output([comfy_python, "-c", script], text=True).strip().split()
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    comfy_file = Path("external_refs/de13690ee851bd9d8b33edc4.py").read_text()
    import re
    match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", comfy_file)
    return {"ComfyUI": match.group(1) if match else "unknown", "Python": info[0],
            "PyTorch": info[1], "Transformers": info[2], "CUDA runtime": info[3],
            "NVIDIA driver": driver}


def workflow_cache(prune_enhancer=False):
    config = generation.load_json(GENERATE / "config.json")
    workflows = {}
    for generator in GENERATORS:
        path = generation.build_workflow_path(config, GENERATE, generator)
        workflow = generation.load_json(path)
        generation.disable_comfy_persistent_save(workflow)
        if generator == "ernie" and prune_enhancer:
            workflow.pop("88:103", None)
        text_node = generation.choose_text_node(workflow)
        output_node = generation.choose_output_node(workflow)
        generation.set_workflow_seed(workflow, SEED)
        workflows[generator] = (workflow, text_node, output_node)
    return workflows


def selected_expanded_cells(scores, captions):
    rng = np.random.default_rng(SEED)
    cap = captions.set_index(["image_id", "encoder_name", "prompt_level"])
    cells = []
    for generator in GENERATORS:
        for describer in sorted(scores.encoder_name.unique()):
            candidates = scores[(scores.prompt_level == "L4") & (scores.decoder_name == generator)
                                & (scores.encoder_name == describer)].sort_values("image_id").reset_index(drop=True)
            for index in rng.choice(len(candidates), 3, replace=False):
                row = candidates.iloc[int(index)].to_dict()
                row["text"] = cap.loc[(row["image_id"], describer, "L4"), "text"]
                row["old_image"] = GENERATE / "outputs" / describer / "L4" / generator / f"{row['image_id']}.png"
                if not row["old_image"].is_file():
                    raise FileNotFoundError(row["old_image"])
                cells.append(row)
    assert len(cells) == 48
    return cells


def evaluate_differences(cells, paths):
    evaluate_check(cells, paths)
    rows = []
    rng = np.random.default_rng(BOOT_SEED)
    for generator, sample in [(g, [c for c in cells if c["decoder_name"] == g]) for g in GENERATORS] + [("overall", cells)]:
        n = len(sample)
        indices = rng.integers(0, n, size=(BOOTSTRAPS, n))
        for metric, col in METRICS.items():
            vals = np.array([c["new_scores"][metric] - c[col] for c in sample], dtype=float)
            mean = float(vals.mean())
            ci = np.quantile(vals[indices].mean(axis=1), [.025, .975])
            sd = float(vals.std(ddof=1))
            mean_pass = (ci[0] <= 0 <= ci[1]) or abs(mean) < .005
            sd_pass = sd < .6 * SEED_SIGMA[metric]
            rows.append({"generator": generator, "metric": metric, "n": n, "mean": mean,
                         "lo": float(ci[0]), "hi": float(ci[1]), "sd": sd,
                         "ratio": sd / SEED_SIGMA[metric], "passed": mean_pass and sd_pass,
                         "mean_pass": mean_pass, "sd_pass": sd_pass})
    return rows


def write_consistency(a_cells, b_cells, b_rows, versions, status, notes):
    a_rows = []
    for c in a_cells:
        with Image.open(c["old_image"]) as old, Image.open(c["check_image"]) as first, Image.open(c["repeat_image"]) as second:
            old_arr = np.asarray(old.convert("RGB"))
            first_arr = np.asarray(first.convert("RGB"))
            second_arr = np.asarray(second.convert("RGB"))
            same_res = old.size == first.size == second.size
            same_pixels = np.array_equal(first_arr, second_arr)
            a_rows.append([c["decoder_name"], c["image_id"], c["encoder_name"],
                           str(old.size), str(first.size), str(second.size),
                           "yes" if same_res else "no", "yes" if same_pixels else "no"])
    lines = ["# Length and content controls", "", "### Pipeline consistency", "",
             "**3.0a — repeated rerun at seed 2026**", ""]
    lines += table(["generator", "reference", "describer", "old resolution", "first rerun", "second rerun",
                    "all resolutions match", "reruns pixel-identical"], a_rows)
    if b_rows:
        lines += ["", "**3.0b — expanded 48-cell rerun**", ""]
        report_rows = [[r["generator"], r["metric"], r["n"],
                        f"{r['mean']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]",
                        f"{r['sd']:.5f}", f"{r['ratio']:.3f}", "yes" if r["passed"] else "no"] for r in b_rows]
        lines += table(["generator", "metric", "n", "mean difference [95% CI]", "difference SD", "SD/seed σ", "passes"], report_rows)
    previous = ROOT / "analysis/length_content_results_previous.md"
    if previous.is_file():
        old_report = previous.read_text(encoding="utf-8")
        if "### Pipeline check" in old_report and "### Notes" in old_report:
            old_section = old_report.split("### Pipeline check", 1)[1].split("### Notes", 1)[0].strip()
            lines += ["", "### Pipeline check", "", old_section]
    lines += ["", f"Pipeline consistency status: **{status}**.", "", "### Notes", ""]
    lines += [f"- Current environment: " + "; ".join(f"{k} {v}" for k, v in versions.items()) + "."]
    lines += [f"- {note}" for note in notes]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cells(cells, directory, workflows, label):
    retries = 0
    for i, cell in enumerate(cells, 1):
        generator = cell["decoder_name"]
        destination = directory / generator / f"{cell['image_id']}__{cell['encoder_name']}.png"
        cell["check_image"] = destination
        print(f"{label} {i}/{len(cells)}: {generator} {cell['image_id']} {cell['encoder_name']}", flush=True)
        for attempt in range(1, 3):
            try:
                cell["prompt_id"] = generate_one(generator, cell["text"], destination, workflows)
                break
            except Exception as exc:
                retries += 1
                if attempt == 2:
                    raise RuntimeError(f"{label} failed at cell {i}: {exc}") from exc
                print(f"Retry {attempt}: {exc}", flush=True)
    return retries


def write_check_report(cells, status, notes):
    rows = []
    for c in cells:
        old = [float(c[col]) for col in METRICS.values()]
        new = c.get("new_scores", {})
        rows.append([c["decoder_name"], c["image_id"], c["encoder_name"],
                     *[f"{old[i]:.5f} / {new.get(name, float('nan')):.5f} / {new.get(name, float('nan'))-old[i]:+.5f}"
                       for i, name in enumerate(METRICS)],
                     "yes" if c.get("pixels_identical") else "no"])
    lines = ["# Length and content controls", "", "### Pipeline check", "",
             "Each score cell reports old / regenerated / difference (new − old).", ""]
    lines += table(["generator", "reference", "describer", "CLIP", "DINOv2", "LPIPS-Q", "identical pixels"], rows)
    lines += ["", f"Pipeline check status: **{status}**.", "", "### Notes", "", *["- " + n for n in notes]]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    start = time.time()
    scores, captions, docci, subset, paths = sanity()
    try:
        generation.http_json(COMFY_URL + "/system_stats", timeout=5)
    except Exception as exc:
        raise RuntimeError("ComfyUI must be running at 127.0.0.1:8188") from exc
    versions = version_info()
    a_cells = pipeline_cells(scores, captions)
    workflows = workflow_cache()
    retries = 0
    for i, cell in enumerate(a_cells, 1):
        first = CHECK_DIR / cell["decoder_name"] / f"{cell['image_id']}__{cell['encoder_name']}.png"
        if not first.is_file():
            raise FileNotFoundError(f"Missing first rerun image: {first}")
        cell["check_image"] = first
        repeat = REPEAT_DIR / cell["decoder_name"] / f"{cell['image_id']}__{cell['encoder_name']}.png"
        print(f"3.0a repeat {i}/8: {cell['decoder_name']} {cell['image_id']}", flush=True)
        for attempt in range(1, 3):
            try:
                cell["repeat_prompt_id"] = generate_one(cell["decoder_name"], cell["text"], repeat, workflows)
                break
            except Exception as exc:
                retries += 1
                if attempt == 2:
                    raise
                print(f"Retry {attempt}: {exc}", flush=True)
        cell["repeat_image"] = repeat
    repeat_identical, resolution_identical = [], []
    for cell in a_cells:
        with Image.open(cell["old_image"]) as old, Image.open(cell["check_image"]) as first, Image.open(cell["repeat_image"]) as second:
            resolution_identical.append(old.size == first.size == second.size)
            repeat_identical.append(np.array_equal(np.asarray(first.convert("RGB")), np.asarray(second.convert("RGB"))))
    a_notes = [f"3.0a deterministic rerun: {sum(repeat_identical)}/8 pixel-identical pairs; {sum(resolution_identical)}/8 old/first/second resolution triples match.",
               "Pixel equality compares decoded RGB arrays, not PNG byte streams."]
    if not all(repeat_identical):
        nonidentical = [f"{c['decoder_name']}/{c['image_id']}/{c['encoder_name']}"
                        for c, same in zip(a_cells, repeat_identical) if not same]
        a_notes.append("Non-deterministic current-pipeline cells: " + ", ".join(nonidentical) + ".")
    if not all(resolution_identical):
        write_consistency(a_cells, [], [], versions, "FAILED: image resolution mismatch", a_notes)
        print("STOP: 3.0a resolution mismatch", flush=True)
        return
    b_cells = selected_expanded_cells(scores, captions)
    retries += run_cells(b_cells, EXPANDED_DIR, workflows, "3.0b")
    try:
        generation.http_json(COMFY_URL + "/free", method="POST", payload={"unload_models": True}, timeout=30)
    except Exception:
        pass
    b_rows = evaluate_differences(b_cells, paths)
    notes = [f"Sanity: 32,000 main-grid cells, 8,000 captions, 500 references, and 500 DOCCI descriptions; level means match expected values to three decimals.",
             *a_notes,
             "3.0b sampled 3 L4 cells per describer per generator (12 each, 48 total) with seed 2026; differences are new − original.",
             "3.0b mean CIs use cell bootstrap, 2,000 resamples, seed 20260724; pass requires (CI includes 0 or |mean| < 0.005) and SD < 0.6 × seed-repeat σ for each metric, per generator and overall.",
             f"Generation retries: {retries}. Pipeline-consistency duration: {(time.time()-start)/60:.1f} min."]
    failed = [r for r in b_rows if not r["passed"]]
    if failed:
        worst = max(failed, key=lambda r: max(abs(r["mean"])/.005, r["ratio"]/.6))
        notes.append(f"Stopped before controls: largest normalized failing deviation is {worst['generator']} / {worst['metric']} (mean {worst['mean']:+.5f}, SD/σ {worst['ratio']:.3f}).")
        write_consistency(a_cells, b_cells, b_rows, versions, "FAILED", notes)
        print(f"STOP: 3.0b failed; worst generator {worst['generator']}; wrote {OUTPUT}", flush=True)
        return
    write_consistency(a_cells, b_cells, b_rows, versions, "PASSED; controls pending", notes)
    print(f"3.0b passed; wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["consistency", "generate-controls", "score-controls", "analyze-controls"],
                        default="consistency")
    args = parser.parse_args()
    if args.mode == "consistency":
        main()
    elif args.mode == "generate-controls":
        generate_controls()
    elif args.mode == "score-controls":
        score_control_images()
    else:
        analyze_controls()
