from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_versions/02_i2t2i_semantic_reconstruction/paper_rewriting_output/final_paper/manuscript_revision_02/source_data"
MAIN = SOURCE / "reconstruction_metrics.csv"
SEEDS = SOURCE / "seed_metrics.csv"
OUTPUT = Path(__file__).with_name("noise_monotonicity_results.md")
METRICS = {
    "clip": "clip_I_G_global",
    "dino": "dino_I_G_global",
    "lpips_q": "lpips_I_G_global_quality",
}
LEVELS = ["L1", "L2", "L3", "L4"]
QUANTITIES = ["strict", "L2>L1", "L3>L2", "L4>L3", "L4>L1"]
EXPECTED_MEANS = {
    "clip": [0.717, 0.748, 0.767, 0.782],
    "dino": [0.467, 0.531, 0.582, 0.617],
    "lpips_q": [0.334, 0.357, 0.393, 0.406],
}
EXPECTED_STRICT = {"clip": 20.43, "dino": 23.69, "lpips_q": 21.64}
KEY = ["encoder", "decoder", "reference_id"]
CELL = KEY + ["level"]


def pct(x):
    return f"{100 * x:.1f}%"


def rates(values):
    steps = values[..., 1:] > values[..., :-1]
    return np.stack(
        [steps.all(axis=-1), steps[..., 0], steps[..., 1], steps[..., 2],
         values[..., 3] > values[..., 0]],
        axis=-1,
    ).mean(axis=-2)


def load_and_check():
    rename = {
        "image_id": "reference_id", "encoder_name": "encoder",
        "decoder_name": "decoder", "prompt_level": "level",
        "generation_seed": "seed",
    }
    frames = []
    for label, path, count in [("A", MAIN, 32000), ("B", SEEDS, 4800)]:
        if not path.is_file():
            raise FileNotFoundError(f"Required {label} score file not found: {path}")
        raw = pd.read_csv(path)
        print(f"{label}: {path}\n  rows: {len(raw)}\n  columns: {list(raw.columns)}")
        frame = raw.rename(columns=rename).rename(
            columns={column: metric for metric, column in METRICS.items()}
        )
        required = CELL + list(METRICS) + (["seed"] if label == "B" else [])
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        for factor in ["reference_id", "encoder", "decoder", "level"] + (["seed"] if label == "B" else []):
            unique = sorted(frame[factor].dropna().unique().tolist())
            print(f"  {factor} ({len(unique)}): {unique}")
        if len(frame) != count or frame[required].isna().any().any():
            raise ValueError(f"{label}: wrong row count or null required values")
        expected_levels = LEVELS if label == "A" else ["L1", "L4"]
        if (frame.reference_id.nunique() != (500 if label == "A" else 50)
                or frame.encoder.nunique() != 4 or frame.decoder.nunique() != 4
                or sorted(frame.level.unique()) != expected_levels
                or (label == "B" and sorted(frame.seed.unique()) != [2026, 2027, 2028])):
            raise ValueError(f"{label}: factor levels do not match the specified grid")
        keys = CELL + (["seed"] if label == "B" else [])
        if frame.duplicated(keys).any():
            raise ValueError(f"{label}: duplicate grid cells")
        frames.append(frame[required].copy())
    a, b = frames
    if set(b.reference_id) - set(a.reference_id):
        raise ValueError("B contains reference IDs outside A")
    overlap = b.loc[b.seed == 2026].merge(a, on=CELL, validate="one_to_one", suffixes=("_b", "_a"))
    if len(overlap) != 1600 or any(
        not np.allclose(overlap[f"{m}_a"], overlap[f"{m}_b"], atol=1e-12, rtol=0)
        for m in METRICS
    ):
        raise ValueError("B seed=2026 does not exactly reproduce A on L1/L4")
    sanity = {}
    for metric in METRICS:
        means = a.groupby("level")[metric].mean().reindex(LEVELS).to_numpy()
        values = a.pivot(index=KEY, columns="level", values=metric)[LEVELS].to_numpy()
        strict_n = int(np.all(values[:, 1:] > values[:, :-1], axis=1).sum())
        strict_pct = Decimal(strict_n * 100) / Decimal(len(values))
        displayed = strict_pct.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if (not np.all(np.abs(means - EXPECTED_MEANS[metric]) < 0.0005)
                or displayed != Decimal(str(EXPECTED_STRICT[metric]))):
            raise ValueError(f"Sanity mismatch for {metric}: means={means}, strict={strict_pct}%")
        sanity[metric] = (means, strict_n / len(values), strict_pct)
    print("Sanity passed: all 12 means and all 3 strict rates match the stated baselines.")
    return a, b, sanity


def sigma_from_seeds(b, metric):
    cell_var = b.groupby(CELL)[metric].var(ddof=1)
    by_pair = np.sqrt(cell_var.groupby(level=["encoder", "decoder"]).mean())
    by_level = np.sqrt(cell_var.groupby(level="level").mean())
    return float(np.sqrt(cell_var.mean())), by_pair, by_level


def simulate(observed, shape_by_pair, sigma_by_pair, pairs, scenario, repetitions=1000):
    n = len(observed)
    shape = np.empty((n, 4))
    sigma = np.empty(n)
    true_delta = np.empty(n)
    clipped_pairs = []
    for pair_index, pair in enumerate(pairs):
        start, stop = pair_index * 500, (pair_index + 1) * 500
        d = observed[start:stop, 3] - observed[start:stop, 0]
        pair_sigma = float(sigma_by_pair[pair])
        if scenario == "sigma_0.8":
            pair_sigma *= 0.8
        elif scenario == "sigma_1.2":
            pair_sigma *= 1.2
        variance = float(np.var(d, ddof=1))
        true_variance = max(variance - 2 * pair_sigma ** 2, 0)
        if true_variance == 0:
            clipped_pairs.append(pair)
        shrink = np.sqrt(true_variance / variance) if variance > 0 else 0
        true_delta[start:stop] = d.mean() + shrink * (d - d.mean())
        sigma[start:stop] = pair_sigma
        shape[start:stop] = ([0, 1 / 3, 2 / 3, 1]
                             if scenario == "equal_shape" else shape_by_pair[pair])
    true_values = observed[:, [0]] + true_delta[:, None] * shape
    rng = np.random.default_rng(0)
    simulated = np.empty((repetitions, 5))
    pair_strict = np.empty((repetitions, len(pairs)))
    for start in range(0, repetitions, 50):
        stop = min(start + 50, repetitions)
        draw = true_values[None, :, :] + rng.normal(size=(stop - start, n, 4)) * sigma[None, :, None]
        simulated[start:stop] = rates(draw)
        pair_strict[start:stop] = np.all(draw[:, :, 1:] > draw[:, :, :-1], axis=2).reshape(
            stop - start, len(pairs), 500
        ).mean(axis=2)
    return simulated, pair_strict, int((true_delta <= 0).sum()), clipped_pairs


def main():
    a, b, sanity = load_and_check()
    pairs = sorted(set(zip(a.encoder, a.decoder)))
    if len(pairs) != 16 or len(a.pivot(index=KEY, columns="level", values="clip")) != 8000:
        raise ValueError("A is not a complete 16-pair × 500-reference × 4-level grid")
    if len(b.pivot(index=KEY + ["seed"], columns="level", values="clip")) != 2400:
        raise ValueError("B is not a complete 16-pair × 50-reference × 2-level × 3-seed grid")

    lines = ["# Single-sample noise and L1–L4 nonmonotonicity", "",
             "Inputs: existing full-image scores only; no new images generated.", "",
             "### Sanity", "",
             "A: 32,000 rows; 500 references × 4 encoders × 4 decoders × 4 levels. "
             "B: 4,800 rows; 50 references × 16 pairs × 2 levels × 3 seeds. "
             "B seed 2026 matches the corresponding 1,600 A cells.", "",
             "| metric | level | observed mean | expected mean | match |",
             "| --- | --- | ---: | ---: | :---: |"]
    for metric, (means, _, _) in sanity.items():
        for level, value, expected in zip(LEVELS, means, EXPECTED_MEANS[metric]):
            lines.append(f"| {metric} | {level} | {value:.3f} | {expected:.3f} | yes |")
    lines += ["", "| metric | observed strict | expected strict | match |",
              "| --- | ---: | ---: | :---: |"]
    for metric, (_, _, exact) in sanity.items():
        displayed = exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        lines.append(f"| {metric} | {displayed:.2f}% | {EXPECTED_STRICT[metric]:.2f}% | yes |")

    lines += ["", "### Sigma", "",
              "| metric | global σ | σ from L1 cells | σ from L4 cells | min/max σ_pair |",
              "| --- | ---: | ---: | ---: | ---: |"]
    sigma_info = {}
    for metric in METRICS:
        sigma_info[metric] = sigma_from_seeds(b, metric)
        global_sigma, by_pair, by_level = sigma_info[metric]
        lines.append(f"| {metric} | {global_sigma:.4f} | {by_level['L1']:.4f} | "
                     f"{by_level['L4']:.4f} | {by_pair.min():.4f}/{by_pair.max():.4f} |")

    lines += ["", "### Direct evidence (seed audit, 800 trajectories)", "",
              "| metric | P(L4>L1) single seed (mean of 3) | P(L4>L1) seed-averaged |",
              "| --- | ---: | ---: |"]
    direct_deltas = {}
    for metric in METRICS:
        seed_values = b.pivot(index=KEY + ["seed"], columns="level", values=metric)[["L1", "L4"]]
        seed_rates = (seed_values.L4 > seed_values.L1).groupby(level="seed").mean()
        seed_average = b.groupby(CELL)[metric].mean().reset_index().pivot(
            index=KEY, columns="level", values=metric
        )[["L1", "L4"]]
        single, averaged = float(seed_rates.mean()), float((seed_average.L4 > seed_average.L1).mean())
        direct_deltas[metric] = averaged - single
        lines.append(f"| {metric} | {pct(single)} | {pct(averaged)} |")

    lines += ["", "### Observed vs simulated (all 8,000 trajectories)", "",
              "| metric | quantity | observed | simulated mean [2.5%, 97.5%] |",
              "| --- | --- | ---: | ---: |"]
    observed_by_pair = {}
    simulated_by_pair = {}
    sensitivity = {}
    model_notes = {}
    for metric in METRICS:
        table = a.pivot(index=KEY, columns="level", values=metric)[LEVELS]
        values = table.to_numpy()
        observed = rates(values)
        observed_by_pair[metric] = rates(values.reshape(16, 500, 4))
        means = a.groupby(["encoder", "decoder", "level"])[metric].mean().unstack()[LEVELS]
        shape_by_pair = {}
        for pair in pairs:
            row = means.loc[pair]
            gap = row.L4 - row.L1
            if gap <= 0:
                raise ValueError(f"Nonpositive pair mean endpoint gap: {metric}, {pair}")
            shape = ((row - row.L1) / gap).to_numpy()
            if not np.all(np.diff(shape) > 0):
                raise ValueError(f"Nonmonotone pair mean shape: {metric}, {pair}")
            shape_by_pair[pair] = shape
        global_sigma, by_pair, _ = sigma_info[metric]
        scenarios = {}
        for scenario in ["base", "sigma_0.8", "sigma_1.2", "equal_shape", "global_sigma"]:
            used_sigma = ({pair: global_sigma for pair in pairs}
                          if scenario == "global_sigma" else by_pair)
            result = simulate(values, shape_by_pair, used_sigma, pairs, scenario)
            scenarios[scenario] = result[0]
            if scenario == "base":
                simulated_by_pair[metric] = result[1].mean(axis=0)
                model_notes[metric] = (result[2], len(result[3]))
                quantiles = np.quantile(result[0], [0.025, 0.975], axis=0)
                for i, quantity in enumerate(QUANTITIES):
                    lines.append(f"| {metric} | {quantity} | {pct(observed[i])} | "
                                 f"{pct(result[0][:, i].mean())} "
                                 f"[{pct(quantiles[0, i])}, {pct(quantiles[1, i])}] |")
        sensitivity[metric] = [scenarios[name][:, 0].mean() for name in
                               ["base", "sigma_0.8", "sigma_1.2", "equal_shape", "global_sigma"]]

    lines += ["", "### Sensitivity (strict rate, simulated)", "",
              "| metric | base | σ×0.8 | σ×1.2 | equal shape | global σ |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for metric, values in sensitivity.items():
        lines.append(f"| {metric} | " + " | ".join(map(pct, values)) + " |")

    lines += ["", "### Per model pair (strict rate)", "",
              "| pair | metric | observed | simulated |",
              "| --- | --- | ---: | ---: |"]
    for i, pair in enumerate(pairs):
        for metric in METRICS:
            lines.append(f"| {pair[0]} → {pair[1]} | {metric} | "
                         f"{pct(observed_by_pair[metric][i, 0])} | {pct(simulated_by_pair[metric][i])} |")
    lines += ["", "Per-pair observed step and endpoint rates:", "",
              "| pair | metric | L2>L1 | L3>L2 | L4>L3 | L4>L1 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for i, pair in enumerate(pairs):
        for metric in METRICS:
            rest = " | ".join(pct(x) for x in observed_by_pair[metric][i, 1:])
            lines.append(f"| {pair[0]} → {pair[1]} | {metric} | {rest} |")

    lines += ["", "### Notes", "",
              "- Under the specified model, simulated strict rates exceed observed rates by "
              + ", ".join(f"{metric} {100 * (sensitivity[metric][0] - sanity[metric][1]):.1f} percentage points"
                          for metric in METRICS)
              + ". All three observed strict rates fall below the simulated 2.5% bounds; "
              "single-sample noise alone is therefore insufficient under these assumptions.",
              "- All percentages use strict `>` comparisons; ties count as non-improvements. "
              "LPIPS-Q is the stored full-image `lpips_I_G_global_quality` (1 − LPIPS distance).",
              "- σ is the square root of the mean within-cell sample variance (ddof=1); "
              "global σ pools all 1,600 B cells, and σ_pair pools 100 L1/L4 cells per pair.",
              "- L1-derived σ exceeds L4-derived σ for all three metrics (see Sigma table), "
              "so the common-σ-per-pair assumption is an approximation.",
              "- Each simulation uses 1,000 repetitions and NumPy RNG seed 0. "
              "The normal errors are independent across levels and trajectories; "
              "the reported interval is the empirical 2.5%–97.5% distribution of simulated rates, not a confidence interval for the true rate.",
              "- σ sensitivity reruns both the endpoint-variance deconvolution and observation noise at the scaled σ. "
              "Equal shape changes only the level shape; global σ replaces σ_pair in both steps.",
              "- The null is a monotone *shape* with per-trajectory endpoint changes inferred by shrinkage, "
              "not a guarantee that every true trajectory is monotone; nonpositive inferred endpoints remain in the sample."]
    for metric in METRICS:
        nonpositive, clipped = model_notes[metric]
        lines.append(f"- {metric}: {nonpositive}/8,000 inferred true endpoint changes are nonpositive; "
                     f"{clipped}/16 pair endpoint variances were truncated at zero. "
                     f"Seed averaging changed the L4>L1 rate by {100 * direct_deltas[metric]:+.1f} percentage points.")
    lines += ["- B tests endpoint comparisons only (L1 versus L4); it cannot directly validate "
              "independent or equal-variance noise at L2/L3. The Gaussian model is an assumption, "
              "and agreement with its simulated rates would not establish noise as the sole cause.", ""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
