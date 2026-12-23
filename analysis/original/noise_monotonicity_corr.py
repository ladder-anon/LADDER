from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from noise_monotonicity import (
    CELL, EXPECTED_MEANS, EXPECTED_STRICT, KEY, LEVELS, METRICS, QUANTITIES,
    load_and_check, pct, rates, sigma_from_seeds, simulate as simulate_previous,
)


OUTPUT = Path(__file__).with_name("noise_monotonicity_corr_results.md")
REPETITIONS = 1000
BOOTSTRAPS = 2000
BOOT_SEED = 20260724
SEEDS = [2026, 2027, 2028]
SCENARIOS = ["base", "rho_half", "rho_one_half", "independent", "equal_sigma", "global"]


def check_seed_pairing(a, b):
    if len(a.pivot(index=KEY, columns="level", values="clip")) != 8000:
        raise ValueError("A is not a complete 16-pair × 500-reference × 4-level grid")
    paired = b.pivot(index=KEY + ["seed"], columns="level", values="clip")
    if (len(paired) != 2400 or paired[["L1", "L4"]].isna().any().any()
            or not b.groupby(KEY + ["level"])["seed"].agg(lambda x: sorted(x.tolist()) == SEEDS).all()):
        raise ValueError("B does not pair L1 and L4 under each of the same three seeds")


def noise_structure(b, metric, pairs):
    residual = b.copy()
    residual["e"] = residual[metric] - residual.groupby(CELL)[metric].transform("mean")
    wide = residual.pivot(index=KEY + ["seed"], columns="level", values="e")[["L1", "L4"]]
    if len(wide) != 2400 or wide.isna().any().any():
        raise ValueError("Incomplete paired residual grid")

    def estimate(frame):
        values = frame.to_numpy()
        cells = len(values) // 3
        if cells * 3 != len(values):
            raise ValueError("Paired residual count is not divisible by three")
        ss = np.square(values).sum(axis=0) / (cells * 2)
        cov = np.prod(values, axis=1).sum() / (cells * 2)
        sigma = np.sqrt(ss)
        if np.any(sigma <= 0):
            raise ValueError(f"Zero residual SD for {metric}")
        return np.array([sigma[0], sigma[1], cov / np.prod(sigma)])

    by_pair = {pair: estimate(wide.xs(pair, level=["encoder", "decoder"])) for pair in pairs}
    global_est = estimate(wide)
    cluster = np.empty((50, 3))
    for i, (_, frame) in enumerate(wide.groupby(level="reference_id")):
        values = frame.to_numpy()
        cluster[i] = [np.square(values[:, 0]).sum(), np.square(values[:, 1]).sum(),
                      np.prod(values, axis=1).sum()]
    if i != 49:
        raise ValueError("B must have 50 reference clusters")
    rng = np.random.default_rng(BOOT_SEED)
    selected = rng.integers(0, 50, size=(BOOTSTRAPS, 50))
    sums = cluster[selected].sum(axis=1)
    rho_boot = sums[:, 2] / np.sqrt(sums[:, 0] * sums[:, 1])
    ci = np.quantile(rho_boot, [0.025, 0.975])
    return global_est, by_pair, ci


def simulate_correlated(observed, shape_by_pair, by_pair, global_est, pairs, scenario):
    n = len(observed)
    if n != len(pairs) * 500:
        raise ValueError("Expected 500 trajectories per model pair")
    true_values = np.empty_like(observed)
    sigmas = np.empty((len(pairs), 4))
    cholesky = np.empty((len(pairs), 4, 4))
    nonpositive = 0
    clipped = 0
    for index, pair in enumerate(pairs):
        start, stop = index * 500, (index + 1) * 500
        sigma1, sigma4, rho = global_est if scenario == "global" else by_pair[pair]
        if scenario == "rho_half":
            rho *= 0.5
        elif scenario == "rho_one_half":
            rho = min(rho * 1.5, 0.95)
        elif scenario == "independent":
            rho = 0.0
        if not -1 / 3 < rho < 1:
            raise ValueError(f"Invalid four-level equicorrelation: {pair}, {rho}")
        if scenario == "equal_sigma":
            sigmas[index] = (sigma1 + sigma4) / 2
        else:
            sigmas[index] = np.linspace(sigma1, sigma4, 4)
        sigma1, sigma4 = sigmas[index, [0, 3]]
        d = observed[start:stop, 3] - observed[start:stop, 0]
        variance = float(np.var(d, ddof=1))
        noise_variance = sigma1 ** 2 + sigma4 ** 2 - 2 * rho * sigma1 * sigma4
        true_variance = max(variance - noise_variance, 0)
        clipped += true_variance == 0
        shrink = np.sqrt(true_variance / variance) if variance > 0 else 0
        true_delta = d.mean() + shrink * (d - d.mean())
        nonpositive += int((true_delta <= 0).sum())
        true_values[start:stop] = (observed[start:stop, [0]]
                                   + true_delta[:, None] * shape_by_pair[pair])
        correlation = np.full((4, 4), rho)
        np.fill_diagonal(correlation, 1)
        cholesky[index] = np.linalg.cholesky(correlation)

    rng = np.random.default_rng(0)
    simulated = np.empty((REPETITIONS, len(QUANTITIES)))
    means = true_values.reshape(len(pairs), 500, 4)
    for start in range(0, REPETITIONS, 20):
        stop = min(start + 20, REPETITIONS)
        standard = rng.normal(size=(stop - start, len(pairs), 500, 4))
        errors = np.einsum("rpni,pji->rpnj", standard, cholesky, optimize=True)
        draw = means[None] + errors * sigmas[None, :, None, :]
        simulated[start:stop] = rates(draw.reshape(stop - start, n, 4))
    return simulated, nonpositive, clipped


def main():
    a, b, sanity = load_and_check()
    check_seed_pairing(a, b)
    pairs = sorted(set(zip(a.encoder, a.decoder)))
    if len(pairs) != 16:
        raise ValueError("A must contain 16 model pairs")

    lines = ["# Correlated single-sample noise and L1–L4 nonmonotonicity", "",
             "Inputs: existing full-image scores only; no new images generated.", "",
             "### Sanity", "",
             "A: 32,000 rows; 500 references × 4 encoders × 4 decoders × 4 levels. "
             "B: 4,800 rows; 50 references × 16 pairs × 2 levels × 3 seeds. "
             "B seed 2026 matches the corresponding 1,600 A cells; "
             "each B seed pairs L1 with L4.", "",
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

    structures = {metric: noise_structure(b, metric, pairs) for metric in METRICS}
    lines += ["", "### Noise structure", "",
              "| metric | σ_L1 | σ_L4 | ρ [95% CI] | min/max ρ across pairs |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for metric, (global_est, by_pair, ci) in structures.items():
        pair_rhos = [v[2] for v in by_pair.values()]
        lines.append(f"| {metric} | {global_est[0]:.4f} | {global_est[1]:.4f} | "
                     f"{global_est[2]:.3f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                     f"{min(pair_rhos):.3f}/{max(pair_rhos):.3f} |")

    lines += ["", "### Observed vs simulated (all 8,000 trajectories)", "",
              "| metric | quantity | observed | simulated (correlated) [2.5%, 97.5%] | simulated (independent, previous) |",
              "| --- | --- | ---: | ---: | ---: |"]
    shortfalls = {}
    sensitivity = {}
    model_notes = {}
    below_simulated = []
    for metric in METRICS:
        table = a.pivot(index=KEY, columns="level", values=metric)[LEVELS]
        values = table.to_numpy()
        observed = rates(values)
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
        global_est, by_pair, _ = structures[metric]
        _, previous_by_pair, _ = sigma_from_seeds(b, metric)
        previous, _, _, _ = simulate_previous(values, shape_by_pair, previous_by_pair, pairs, "base")
        scenarios = {}
        for scenario in SCENARIOS:
            result, nonpositive, clipped = simulate_correlated(
                values, shape_by_pair, by_pair, global_est, pairs, scenario
            )
            scenarios[scenario] = result
            if scenario == "base":
                model_notes[metric] = (nonpositive, clipped)
                quantiles = np.quantile(result, [0.025, 0.975], axis=0)
                below_simulated.append(observed[0] < quantiles[0, 0])
                for i, quantity in enumerate(QUANTITIES):
                    lines.append(f"| {metric} | {quantity} | {pct(observed[i])} | "
                                 f"{pct(result[:, i].mean())} "
                                 f"[{pct(quantiles[0, i])}, {pct(quantiles[1, i])}] | "
                                 f"{pct(previous[:, i].mean())} |")
                shortfalls[metric] = ((1 - result[:, 0].mean()) / (1 - observed[0]),
                                      (1 - previous[:, 0].mean()) / (1 - observed[0]))
        sensitivity[metric] = [scenarios[name][:, 0].mean() for name in SCENARIOS]

    lines += ["", "### Share of shortfall explained by noise", "",
              "| metric | (100 − sim_strict)/(100 − obs_strict), correlated | independent previous |",
              "| --- | ---: | ---: |"]
    for metric, (correlated, independent) in shortfalls.items():
        lines.append(f"| {metric} | {pct(correlated)} | {pct(independent)} |")

    lines += ["", "### Sensitivity (strict rate)", "",
              "| metric | base | ρ×0.5 | ρ×1.5 | ρ=0 | equal σ | global σ,ρ |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for metric, values in sensitivity.items():
        lines.append(f"| {metric} | " + " | ".join(map(pct, values)) + " |")

    lines += ["", "### Notes", "",
              "- Main-grid generation used seed 2026 for L1–L4: the generation configuration keeps "
              "the workflow seed, the original zimage/flux workflows specify 2026, and the runner "
              "overrides ernie/qwen to 2026. The main score CSV has no seed column, so this is "
              "pipeline provenance corroborated by exact B-2026 endpoint score matches, not a "
              "row-level seed audit of A.",
              "- The 64 repeat-generation manifests cover 16 pairs × L1/L4 × seeds 2027/2028; "
              "each manifest records the seed named in its path. The B score grid independently "
              "contains both endpoints under each of seeds 2026, 2027, and 2028.",
              "- Residuals are centered within each reference × pair × level cell. Each pooled "
              "variance and covariance divides by 2 per cell; ρ is paired on the same seed. "
              "The global ρ interval is a 2,000-resample reference-cluster bootstrap "
              "(seed 20260724), not a simulation interval.",
              "- Pair-specific σ_L1/σ_L4 are linearly interpolated for L2/L3. "
              "All six simulations rerun endpoint-variance deconvolution using their own "
              "σ and ρ, then add four-level equicorrelated Gaussian noise.",
              "- Each simulation uses 1,000 repetitions and NumPy RNG seed 0. "
              "The simulated brackets are empirical 2.5%/97.5% rate quantiles, not confidence "
              "intervals. All rates use strict `>`; ties count as non-improvements.",
              "- The independent-previous column reruns the prior script's common-σ-per-pair "
              "model. The ρ=0 sensitivity instead retains this script's interpolated σ_L1–σ_L4; "
              "therefore those two independent columns need not agree.",
              "- The requested shortfall ratio `(100 − sim_strict)/(100 − obs_strict)` is the "
              "share of the observed shortfall remaining in simulation; its complement is the "
              "share removed relative to the observed shortfall.",
              "- All three observed strict rates fall below the correlated model's simulated "
              "2.5% bounds; under these assumptions, single-sample noise alone does not account "
              "for the observed nonmonotonicity." if all(below_simulated) else
              "- At least one observed strict rate is within or above the correlated model's "
              "simulated 2.5% bound.",
              "- LPIPS-Q is stored full-image `lpips_I_G_global_quality` (1 − LPIPS distance). "
              "The L2/L3 σ interpolation and equicorrelation are assumptions: B directly measures "
              "only L1/L4 seed pairing. Pair-level ρ can be negative despite positive global ρ.",
              "- The null has a monotone pair-mean shape, but nonpositive inferred trajectory "
              "endpoint changes remain; it does not force every true trajectory to increase."]
    for metric, (nonpositive, clipped) in model_notes.items():
        lines.append(f"- {metric}: {nonpositive}/8,000 inferred true endpoint changes are "
                     f"nonpositive; {clipped}/16 pair endpoint variances were truncated at zero.")
    lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
