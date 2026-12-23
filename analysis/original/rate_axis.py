from __future__ import annotations

import io
import math
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_versions/02_i2t2i_semantic_reconstruction/paper_rewriting_output/final_paper/manuscript_revision_02/source_data"
IMAGES = ROOT / "step1-choicePic/outputs/base_images"
OUTPUT = ROOT / "analysis/rate_axis_results.md"
FIG_PDF = ROOT / "figures/fig_rate_fidelity.pdf"
FIG_PNG = ROOT / "figures/fig_rate_fidelity.png"
LEVELS = ["L1", "L2", "L3", "L4"]
METRICS = {
    "CLIP": "clip_I_G_global",
    "DINOv2": "dino_I_G_global",
    "LPIPS-Q": "lpips_I_G_global_quality",
}
DESCRIBERS = {
    "doubao_chat_doubao-seed-2-0-mini-260428": "Doubao Seed 2.0 mini",
    "openai_responses_gpt-5.4-mini": "GPT-5.4-mini",
    "internvl_chat_internvl": "InternVL2.5-38B",
    "qwen-vl_chat_qwen-vl": "Qwen2.5-VL-72B",
}
COLORS = ["#2874B2", "#D47A2C", "#229E91", "#80738F"]
EXPECTED = np.array([[.717, .467, .334], [.748, .531, .357],
                     [.767, .582, .393], [.782, .617, .406]])
SEED = 20260724
BOOTSTRAPS = 2000


def markdown_table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def fmt(x, digits=6):
    return f"{x:.{digits}f}" if np.isfinite(x) else "NA"


def deflate_bits(text):
    obj = zlib.compressobj(level=9, wbits=-15)
    data = text.encode("utf-8")
    return 8 * len(obj.compress(data) + obj.flush())


def local_lm_path():
    hub = Path.home() / ".cache/huggingface/hub"
    for model in ("models--Qwen--Qwen2.5-0.5B", "models--openai-community--gpt2", "models--gpt2"):
        root = hub / model / "snapshots"
        if root.is_dir():
            for snapshot in root.iterdir():
                if (snapshot / "config.json").exists() and any(
                    (snapshot / name).exists() for name in ("model.safetensors", "pytorch_model.bin")
                ):
                    return snapshot, model
    return None, None


def lm_bits(texts, model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    vals = []
    with torch.inference_mode():
        for text in texts:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            if ids.shape[1] < 2:
                vals.append(0.0)
                continue
            logits = model(ids).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum"
            )
            vals.append(float(loss / math.log(2)))
    return vals


def sanity():
    scores = pd.read_csv(SOURCE / "reconstruction_metrics.csv")
    captions = pd.read_csv(SOURCE / "caption_texts.csv")
    keys = ["image_id", "encoder_name", "prompt_level"]
    required_s = set(keys + ["decoder_name", *METRICS.values()])
    required_c = set(keys + ["text", "word_count"])
    if not required_s.issubset(scores) or not required_c.issubset(captions):
        raise ValueError("Required source columns are missing")
    if len(scores) != 32000 or len(captions) != 8000 or scores.image_id.nunique() != 500:
        raise ValueError("Main grid or caption count differs from 32,000 / 8,000 / 500")
    if scores.duplicated(keys + ["decoder_name"]).any() or captions.duplicated(keys).any():
        raise ValueError("Duplicate source cells")
    if scores[[*METRICS.values()]].isna().any().any() or captions.text.isna().any():
        raise ValueError("Missing score or caption text")
    means = scores.groupby("prompt_level")[list(METRICS.values())].mean().reindex(LEVELS).to_numpy()
    if not np.array_equal(np.round(means, 3), EXPECTED):
        raise ValueError(f"Stage-2 metric sanity failed: {means}")
    if set(scores.encoder_name) != set(DESCRIBERS) or set(captions.encoder_name) != set(DESCRIBERS):
        raise ValueError("Unexpected describer values")
    if set(scores.prompt_level) != set(LEVELS) or set(captions.prompt_level) != set(LEVELS):
        raise ValueError("Unexpected level values")
    if scores.groupby(keys).size().ne(4).any():
        raise ValueError("Scores do not have four generator cells per caption")
    if captions[keys].merge(scores[keys].drop_duplicates(), on=keys, how="left", indicator=True)._merge.ne("both").any():
        raise ValueError("Captions and scores do not align")
    paths = {}
    sizes = {}
    for image_id in sorted(scores.image_id.unique()):
        path = IMAGES / f"{image_id}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as im:
            sizes[image_id] = (im.width, im.height)
        paths[image_id] = path
    return scores, captions, paths, sizes


def encode_jpeg(image, short, quality):
    w, h = image.size
    scale = short / min(w, h)
    shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = image.resize(shape, Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=quality, optimize=False)
    return buffer.getvalue()


def matched_jpeg(image, target_bpp):
    w, h = image.size
    target_bytes = target_bpp * w * h / 8
    best = None
    for short in range(16, min(w, h) + 1):
        lo_data = encode_jpeg(image, short, 1)
        if len(lo_data) > 1.1 * target_bytes:
            break
        hi_data = encode_jpeg(image, short, 95)
        candidates = [(1, lo_data), (95, hi_data)]
        if len(lo_data) <= target_bytes <= len(hi_data):
            lo, hi = 1, 95
            while hi - lo > 1:
                mid = (lo + hi) // 2
                data = encode_jpeg(image, short, mid)
                candidates.append((mid, data))
                if len(data) < target_bytes:
                    lo = mid
                else:
                    hi = mid
            for q in (max(1, lo - 1), min(95, hi + 1)):
                candidates.append((q, encode_jpeg(image, short, q)))
        for quality, data in candidates:
            delta = abs(len(data) - target_bytes)
            if best is None or delta < best[0]:
                best = (delta, len(data), data, short, quality)
        if best is not None and best[0] <= .01 * target_bytes:
            break
    if best is None or best[0] > .1 * target_bytes:
        return None, None, None
    decoded = Image.open(io.BytesIO(best[2])).convert("RGB")
    restored = decoded.resize((w, h), Image.Resampling.BICUBIC)
    return restored, 8 * best[1] / (w * h), (best[3], best[4])


def score_jpegs(paths, targets):
    sys.path.insert(0, str(ROOT / "step6-evaluate"))
    from evaluate_generation_metrics import ClipMetric, DinoMetric, LpipsMetric

    clip = ClipMetric("openai/clip-vit-large-patch14", "cuda", True, True, 20)
    dino = DinoMetric("facebook/dinov2-base", "cuda", True, 224, True, 20)
    lpips = LpipsMetric("alex", "cuda", 224)
    records = {level: [] for level in LEVELS}
    batch_original, batch_jpeg, batch_meta = [], [], []

    def flush():
        if not batch_original:
            return
        cs = clip.compute(["image"] * len(batch_original), batch_original, batch_jpeg)[0]
        ds = dino.compute(batch_original, batch_jpeg)
        ps = lpips.compute(batch_original, batch_jpeg)
        for (level, image_id, actual_bpp, short, quality), c, d, p in zip(batch_meta, cs, ds, ps):
            records[level].append((image_id, actual_bpp, short, quality, c, d, 1 - p))
        batch_original.clear(); batch_jpeg.clear(); batch_meta.clear()

    for i, (image_id, path) in enumerate(paths.items(), 1):
        with Image.open(path) as im:
            original = im.convert("RGB")
        for level in LEVELS:
            image, actual_bpp, settings = matched_jpeg(original, targets[level])
            if image is None:
                continue
            batch_original.append(original)
            batch_jpeg.append(image)
            batch_meta.append((level, image_id, actual_bpp, *settings))
            if len(batch_meta) == 8:
                flush()
        if i % 50 == 0:
            flush()
            print(f"JPEG baseline: {i}/500 references", flush=True)
    flush()
    return records


def plot(by_describer, jpeg_rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.labelcolor": "#253746", "text.color": "#253746",
                         "xtick.color": "#253746", "ytick.color": "#253746"})
    fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 62 / 25.4))
    fig.subplots_adjust(left=.055, right=.995, top=.84, bottom=.31, wspace=.26)
    handles = []
    for ax, (metric, letter) in zip(axes, zip(METRICS, "abc")):
        for color, (key, name) in zip(COLORS, DESCRIBERS.items()):
            rows = by_describer[by_describer.encoder_name == key].set_index("prompt_level").reindex(LEVELS)
            line, = ax.plot(rows.bpp_mean, rows[metric], color=color, marker="o", markersize=3,
                            linewidth=1.15, label=name)
            if ax is axes[0]: handles.append(line)
            for level in ("L1", "L4"):
                ax.annotate(level, (rows.loc[level, "bpp_mean"], rows.loc[level, metric]),
                            xytext=(2, 3), textcoords="offset points", fontsize=5.5, color=color)
        valid = [r for r in jpeg_rows if np.isfinite(r[metric])]
        if valid:
            jline, = ax.plot([r["actual_bpp"] for r in valid], [r[metric] for r in valid],
                             color="#777777", linestyle="--", marker="s", markersize=3,
                             linewidth=1.0, label="JPEG baseline")
            if ax is axes[0]: handles.append(jline)
        ax.set_xscale("log")
        ax.set_xlabel("Rate (bpp)", fontsize=7)
        ax.set_ylabel("Global similarity", fontsize=7)
        ax.set_title(rf"$\bf{{{letter}}}$  {metric}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7, length=2)
        ax.grid(axis="y", alpha=.18, linewidth=.4)
    fig.legend(handles=handles, labels=[*DESCRIBERS.values(), "JPEG baseline"],
               loc="lower center", bbox_to_anchor=(.5, .015), ncol=3,
               fontsize=6.3, frameon=False, columnspacing=1.3, handlelength=2.1)
    fig.savefig(FIG_PDF)
    fig.savefig(FIG_PNG, dpi=300)
    plt.close(fig)


def main():
    t0 = time.time()
    scores, captions, paths, sizes = sanity()
    caption = captions.copy()
    caption["raw_bits"] = caption.text.map(lambda s: 8 * len(s.encode("utf-8")))
    caption["deflate_bits"] = caption.text.map(deflate_bits)
    lm_path, lm_name = local_lm_path()
    if lm_path is not None:
        caption["lm_bits"] = lm_bits(caption.text.tolist(), lm_path)
        main_col = "lm_bits"
    else:
        caption["lm_bits"] = np.nan
        main_col = "deflate_bits"
    caption["pixels"] = caption.image_id.map(lambda image_id: sizes[image_id][0] * sizes[image_id][1])
    caption["bpp"] = caption[main_col] / caption.pixels
    combined = scores.merge(caption[["image_id", "encoder_name", "prompt_level", "word_count", "bpp"]],
                            on=["image_id", "encoder_name", "prompt_level"], validate="many_to_one")
    summary = caption.groupby(["prompt_level", "encoder_name"], as_index=False).agg(
        words=("word_count", "mean"), raw_bits=("raw_bits", "mean"),
        deflate_bits=("deflate_bits", "mean"), lm_bits=("lm_bits", "mean"),
        bpp_mean=("bpp", "mean"), bpp_median=("bpp", "median"),
    )
    by_desc = combined.groupby(["prompt_level", "encoder_name"], as_index=False)[list(METRICS.values())].mean()
    by_desc = by_desc.rename(columns={v: k for k, v in METRICS.items()}).merge(
        summary[["prompt_level", "encoder_name", "bpp_mean", "bpp_median"]],
        on=["prompt_level", "encoder_name"], validate="one_to_one")
    by_ref = combined.groupby(["image_id", "prompt_level"], as_index=False).agg(
        bpp=("bpp", "mean"), **{name: (col, "mean") for name, col in METRICS.items()}
    )
    refs = sorted(by_ref.image_id.unique())
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(refs), size=(BOOTSTRAPS, len(refs)))
    level_rows, targets = [], {}
    for level in LEVELS:
        sub = by_ref[by_ref.prompt_level == level].set_index("image_id").reindex(refs)
        if sub[["bpp", *METRICS]].isna().any().any():
            raise ValueError("Incomplete by-reference level means")
        means, intervals = {}, {}
        for key in ["bpp", *METRICS]:
            vals = sub[key].to_numpy()
            means[key] = vals.mean()
            intervals[key] = np.quantile(vals[boot].mean(axis=1), [.025, .975])
        targets[level] = means["bpp"]
        level_rows.append([level, *[f"{fmt(means[k])} [{fmt(intervals[k][0])}, {fmt(intervals[k][1])}]"
                                    for k in ["bpp", *METRICS]]])

    print("Computing matched-bpp JPEG baseline...", flush=True)
    jpeg = score_jpegs(paths, targets)
    jpeg_rows, jpeg_plot = [], []
    for level in LEVELS:
        recs = jpeg[level]
        scores_array = np.array([r[-3:] for r in recs], dtype=float).reshape(-1, 3)
        vals = scores_array.mean(axis=0) if len(recs) else [np.nan] * 3
        actual_bpp = np.mean([r[1] for r in recs]) if recs else np.nan
        jpeg_rows.append([level, fmt(targets[level]), f"{100 * len(recs)/500:.1f}%",
                          *[fmt(v, 4) for v in vals]])
        jpeg_plot.append({"level": level, "actual_bpp": actual_bpp,
                          **dict(zip(METRICS, vals))})
    plot(by_desc, jpeg_plot)

    code_rows = []
    for level in LEVELS:
        for key, name in DESCRIBERS.items():
            row = summary[(summary.prompt_level == level) & (summary.encoder_name == key)].iloc[0]
            code_rows.append([level, name, fmt(row.words, 2), fmt(row.raw_bits, 1),
                              fmt(row.deflate_bits, 1), fmt(row.lm_bits, 1), fmt(row.bpp_mean)])
    desc_rows = []
    for level in LEVELS:
        for key, name in DESCRIBERS.items():
            row = by_desc[(by_desc.prompt_level == level) & (by_desc.encoder_name == key)].iloc[0]
            desc_rows.append([level, name, fmt(row.bpp_mean), fmt(row.bpp_median),
                              *[fmt(row[m], 4) for m in METRICS]])
    size_dist = Counter(sizes.values())
    dist = ", ".join(f"{w}×{h}: {n}" for (w, h), n in sorted(size_dist.items(), key=lambda kv: -kv[1]))
    notes = [
        f"- Main code length: {'LM (' + lm_name + ')' if lm_name else 'raw deflate (wbits=-15, level=9)'}; "
        + ("local LM weights loaded." if lm_name else "no local Qwen2.5-0.5B or GPT-2 weights were available, so LM bits were skipped."),
        "- bpp uses each original DOCCI image's H×W; deflate/raw/LM columns are mean bits per caption, not bpp.",
        f"- Original resolution distribution (width×height, counts): {dist}.",
        f"- CIs: reference-cluster bootstrap, {BOOTSTRAPS:,} replicates, seed {SEED}, percentile 2.5%/97.5%; each reference contributes its four describers and four generators.",
        "- JPEG baseline uses minimum short side 16 px, proportional bicubic downscaling, Pillow JPEG quality 1–95, and bicubic return to original size; only reconstructions within ±10% of target bpp are evaluated. NA means no image is reachable.",
        "- JPEG target-level means use only reachable references; the reachable sets differ by target. Consequently, the dashed JPEG line is descriptive and its points are not a paired rate–distortion trajectory.",
        "- JPEG CLIP, DINOv2 and LPIPS-Q reuse the Step6 evaluator classes and model/preprocessing settings (CLIP ViT-L/14, DINOv2-base at 224 px, LPIPS Alex at 224 px).",
        f"- Runtime: {(time.time()-t0)/60:.1f} min. JPEG reachable counts: " + ", ".join(f"{k}={len(jpeg[k])}/500" for k in LEVELS) + ".",
    ]
    lines = ["# Rate-axis results", "", "### Code length summary", ""]
    lines += markdown_table(["level", "describer", "words (mean)", "raw bits", "deflate bits", "LM bits", "bpp (main)"], code_rows)
    lines += ["", "**Rate–fidelity by level × describer (generator mean)**", ""]
    lines += markdown_table(["level", "describer", "bpp mean", "bpp median", *METRICS], desc_rows)
    lines += ["", "### Rate–fidelity by level", ""]
    lines += markdown_table(["level", "bpp mean [CI]", "CLIP [CI]", "DINOv2 [CI]", "LPIPS-Q [CI]"], level_rows)
    lines += ["", "### JPEG baseline at matched bpp", ""]
    lines += markdown_table(["target level", "target bpp", "reachable %", *METRICS], jpeg_rows)
    lines += ["", "### Notes", "", *notes]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}, {FIG_PDF}, {FIG_PNG}", flush=True)


if __name__ == "__main__":
    main()
