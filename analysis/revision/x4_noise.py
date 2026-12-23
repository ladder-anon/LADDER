import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", type=Path, default=Path("metrics"))
parser.add_argument("--output", type=Path, default=Path("reproduction/X4"))
parser.add_argument("--config", type=Path, default=Path("analysis/config/X4/noise_protocol.json"))
parser.add_argument("--reference", type=Path, default=Path("revision_experiments/X4/tables/reproduction_check.csv"))
args = parser.parse_args()
import noise_monotonicity as original
import noise_monotonicity_corr as historical

OUT = args.output
TABLES = OUT / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
CONFIG = args.config
P = json.loads(CONFIG.read_text())
assert hashlib.sha256(CONFIG.read_bytes()).hexdigest() == "d960dcd69647a06477128c4c3483e7a993b10dc047e9a803a0d2815498dab2a5"
N = P["replicates"]
BATCH = P["batch"]
FLOOR = P["diagnostic_floor"]
CONTROLS = {"S8_equicorr_matched": "S8", "S9_equicorr_matched": "S9"}
DIAGNOSTICS = ("S10a_pos_floor", "S10b_abs_amp")
assert list(P["scenarios"]) == ["B0", *[f"S{i}" for i in range(1, 10)]]
DISTANCE = np.abs(np.arange(4)[:, None] - np.arange(4))

def parameters(pair_est, pool, name, global_ar):
    original_name = CONTROLS.get(name, name)
    a, b, rho = pool if original_name == "S5" else pair_est
    if original_name == "S1":
        rho *= .5
    elif original_name == "S2":
        rho = min(rho * 1.5, .95)
    elif original_name == "S3":
        rho = 0.
    elif original_name in ("S8", "S9") and global_ar:
        rho = float(pool[2])
    sigma = np.linspace(a, b, 4)
    if original_name == "S4":
        sigma[:] = (a+b)/2
    elif original_name in ("S6", "S9"):
        sigma[1:3] = min(a, b)
    elif original_name == "S7":
        sigma[1:3] = max(a, b)
    if name in ("S8", "S9"):
        assert 0 <= rho < 1
        r = np.cbrt(rho)
        correlation = r ** DISTANCE
    else:
        assert -1/3 < rho < 1
        r = rho
        correlation = np.full((4, 4), rho)
        np.fill_diagonal(correlation, 1)
    return sigma, rho, r, np.linalg.cholesky(correlation)

def latent_amplitude(values, sigma, rho):
    gap = values[:, 3] - values[:, 0]
    v = float(np.var(gap, ddof=1))
    error_v = sigma[0] ** 2 + sigma[3] ** 2 - 2 * rho * sigma[0] * sigma[3]
    residual_v = max(v - error_v, 0.)
    factor = np.sqrt(residual_v/v) if v > 0 else 0.
    return gap.mean() + factor * (gap-gap.mean()), factor, residual_v == 0

def noise_batches(cholesky, sigmas):
    rng = np.random.default_rng(P["simulation_seed"])
    for start in range(0, N, BATCH):
        stop = min(start + BATCH, N)
        shape = (stop-start, *sigmas.shape[:1], 500, 4)
        standard = rng.normal(size=shape)
        z = np.einsum("rpni,pji->rpnj", standard, cholesky, optimize=True)
        yield start, z * sigmas[None, :, None, :]

def observed_stats(draws, baseline):
    mean = draws.mean(axis=0)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return mean, lo, hi, (1 - mean[0]) / (1 - baseline[0])

def store_b0(metric, cholesky, sigmas):
    path = OUT / f"B0_noise_{metric}.npy"
    if not path.exists():
        pending = path.with_suffix(".partial")
        cache = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float64, shape=(N, 16, 500, 4))
        for offset, block in noise_batches(cholesky, sigmas):
            cache[offset:offset+len(block)] = block
        cache.flush()
        del cache
        pending.chmod(0o444)
        pending.replace(path)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    cache = np.load(path, mmap_mode="r")
    assert cache.shape == (N, 16, 500, 4) and cache.dtype == np.float64
    return cache, dict(metric=metric, path=str(Path(path.name)), sha256=sha, bytes=path.stat().st_size,
                       seed=P["simulation_seed"], dtype="float64", shape="1000×16×500×4")

def eval_rates(latent, shared_noise=None, sigmas=None, factors=None):
    rates = np.empty((N, 5))
    blocks = (
        ((i, shared_noise[i:i+BATCH]) for i in range(0, N, BATCH))
        if shared_noise is not None else noise_batches(factors, sigmas)
    )
    for i, block in blocks:
        draws = (latent[None] + block).reshape(len(block), 8000, 4)
        rates[i:i+len(block)] = original.rates(draws)
    return rates

def main():
    original.MAIN = args.inputs / "reconstruction_metrics.csv"
    original.SEEDS = args.inputs / "seed_metrics.csv"
    all_data, seeds, _ = original.load_and_check()
    historical.check_seed_pairing(all_data, seeds)
    pairs = sorted(set(zip(all_data.encoder, all_data.decoder)))
    assert len(pairs) == 16 and N == historical.REPETITIONS and BATCH == 20
    reference = pd.read_csv(args.reference).set_index("item")
    rates, param, shape_audit, latent_audit, synthetic_rows, dist_rows, matched_rows, noise_files = ([] for _ in range(8))
    for metric in original.METRICS:
        table = all_data.pivot(index=original.KEY, columns="level", values=metric)[original.LEVELS]
        assert list(dict.fromkeys(table.index.droplevel("reference_id"))) == pairs
        obs = table.to_numpy().reshape(16, 500, 4)
        baseline = original.rates(obs.reshape(8000, 4))
        means = all_data.groupby(["encoder", "decoder", "level"])[metric].mean().unstack()[original.LEVELS]
        means = means.loc[pairs].to_numpy()
        weights = (means - means[:, :1]) / (means[:, -1:] - means[:, :1])
        strict_weights = np.all(np.diff(weights, axis=1) > 0, axis=1)
        diag_weights = weights if strict_weights.all() else np.tile([0, 1/3, 2/3, 1], (16, 1))
        pooled, pair_est, _ = historical.noise_structure(seeds, metric, pairs)
        use_global_ar = any(estimate[2] < 0 for estimate in pair_est.values())
        amps, latent, draw_rates = {}, {}, {}
        for name in [*P["scenarios"], *CONTROLS]:
            sig, cholesky, amplitudes = [], [], []
            for i, pair in enumerate(pairs):
                sd, rho, r, factor = parameters(pair_est[pair], pooled, name, use_global_ar)
                amp, shrink, variance_floor = latent_amplitude(obs[i], sd, rho)
                sig.append(sd)
                cholesky.append(factor)
                amplitudes.append(amp)
                orig_rho = float(pair_est[pair][2])
                global_ar_used = use_global_ar and (name in ("S8", "S9") or name in CONTROLS)
                param.append(dict(metric=metric, setting=name, encoder=pair[0], decoder=pair[1],
                                  rho_original=orig_rho, original_rho_negative=orig_rho<0,
                                  rho_global=pooled[2], rho_endpoint_used=rho, rho_adjacent_used=r,
                                  global_ar_fallback=global_ar_used, rho_changed_vs_B0=rho != orig_rho,
                                  sd_L1=sd[0], sd_L2=sd[1], sd_L3=sd[2], sd_L4=sd[3],
                                  amplitude_shrink=shrink, variance_floor_applied=variance_floor))
            sig, cholesky, amp = map(np.stack, (sig, cholesky, amplitudes))
            amps[name] = amp
            latent[name] = obs[:, :, :1] + amp[:, :, None] * weights[:, None, :]
            if name == "B0":
                shared, item = store_b0(metric, cholesky, sig)
                noise_files.append(item)
                draw_rates[name] = eval_rates(latent[name], shared_noise=shared)
                for i, pair in enumerate(pairs):
                    group_delta = np.diff(latent[name][i], axis=1)
                    pos = amp[i] > 0
                    shape_audit.append(dict(metric=metric, encoder=pair[0], decoder=pair[1],
                                            **dict(zip(["weight_L1","weight_L2","weight_L3","weight_L4"],weights[i])),
                                            shape_strict=bool(strict_weights[i]), trajectories=500,
                                            nonpositive_amplitudes=int((~pos).sum()),
                                            positive_amplitude_nonmonotone=int((pos & ~np.all(group_delta>0,axis=1)).sum()),
                                            diagnostic_shape_replaced=500*int(not strict_weights.all())))
                for j, q in enumerate(original.QUANTITIES):
                    mean, low, high, _ = observed_stats(draw_rates[name], baseline)
                    for suffix, value in [("mean", mean[j]), ("low", low[j]), ("high", high[j])]:
                        expected = float(reference.loc[f"{metric} {q} B0 {suffix} (%)", "reproduced_value"])
                        assert np.isclose(100*value, expected, rtol=0, atol=5e-8), (metric, q, suffix, value, expected)
                b0_legacy, _, _ = historical.simulate_correlated(
                    obs.reshape(8000, 4), dict(zip(pairs, weights, strict=True)), pair_est, pooled, pairs, "base"
                )
                assert np.array_equal(b0_legacy, draw_rates[name])
            else:
                draw_rates[name] = eval_rates(latent[name], sigmas=sig, factors=cholesky)
        changed = amps["B0"] <= 0
        for name in DIAGNOSTICS:
            amp = amps["B0"].copy()
            amp[changed] = FLOOR if name == DIAGNOSTICS[0] else np.maximum(np.abs(amp[changed]), FLOOR)
            amps[name] = amp
            latent[name] = obs[:, :, :1] + amp[:, :, None] * diag_weights[:, None, :]
            inc = np.diff(latent[name], axis=2).reshape(8000, 3)
            strict = np.all(inc > 0, axis=1)
            assert strict.all() and int(changed.sum()) == {"clip":915, "dino":874, "lpips_q":971}[metric]
            vals = zip(table.index, amps["B0"].flat, amp.flat, changed.flat, inc, strict, strict=True)
            for key, before, after, replaced, delta, is_strict in vals:
                synthetic_rows.append(dict(metric=metric, setting=name, encoder=key[0], decoder=key[1],
                                           reference_id=key[2], amplitude_B0=before, amplitude_diagnostic=after,
                                           amplitude_replaced=replaced, L2_minus_L1=delta[0], L3_minus_L2=delta[1],
                                           L4_minus_L3=delta[2], all_increments_positive=is_strict))
            draw_rates[name] = eval_rates(latent[name], shared_noise=shared)
        for name in ("B0", *DIAGNOSTICS):
            for label, x in [("all_8000", amps[name].ravel()), ("modified_B0_subset", amps[name][changed])]:
                quant = np.quantile(x,[0,.025,.25,.5,.75,.975,1])
                dist_rows.append(dict(metric=metric, setting=name, subset=label, n=len(x), mean=x.mean(),
                                      sd=x.std(ddof=1), **dict(zip(("min","p025","q1","median","q3","p975","max"),quant))))
        for name, sim in draw_rates.items():
            mean, lo, hi, e = observed_stats(sim, baseline)
            data = np.diff(latent[name], axis=2)
            latent_audit.append(dict(metric=metric, setting=name, n=8000, 
                                     nonpositive_endpoints=int((amps[name]<=0).sum()),
                                     latent_nonmonotone=int((~np.all(data>0,axis=2)).sum()),
                                     min_latent_increment=data.min(),
                                     amplitude_replaced=int(changed.sum()) if name in DIAGNOSTICS else 0,
                                     shape_replaced=8000*int(not strict_weights.all()) if name in DIAGNOSTICS else 0))
            typ = "matched_control" if name in CONTROLS else ("strict_diagnostic" if name in DIAGNOSTICS else "main")
            for j, q in enumerate(original.QUANTITIES):
                rates.append(dict(metric=metric, family=typ, setting=name, quantity=q,
                                  observed=baseline[j], simulated_mean=mean[j], p025=lo[j], p975=hi[j],
                                  E=e if j==0 else "", draws=N))
        for control, name in CONTROLS.items():
            assert np.array_equal(latent[control], latent[name])
            paired = draw_rates[name]-draw_rates[control]
            l, h = np.quantile(paired,[.025,.975],axis=0)
            for j, q in enumerate(original.QUANTITIES):
                matched_rows.append(dict(metric=metric, AR1_setting=name, equicorr_control=control,
                                         quantity=q, AR1_mean=draw_rates[name][:,j].mean(),
                                         equicorr_mean=draw_rates[control][:,j].mean(),
                                         paired_mean_difference=paired[:,j].mean(), p025=l[j], p975=h[j]))
        print(f"{metric}: B0 matches the original draws.", flush=True)
    for name, rows in [
        ("noise_sensitivity", rates), ("noise_parameters", param), ("shape_audit", shape_audit),
        ("latent_audit", latent_audit), ("strict_trajectory_checks", synthetic_rows),
        ("amplitude_distributions", dist_rows), ("ar1_matched_comparisons", matched_rows),
        ("B0_noise_files", noise_files),
    ]:
        pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False)

if __name__ == "__main__":
    main()
