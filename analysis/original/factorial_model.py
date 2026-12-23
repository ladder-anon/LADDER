from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper_versions/02_i2t2i_semantic_reconstruction/paper_rewriting_output/final_paper/manuscript_revision_02/source_data/reconstruction_metrics.csv"
OUTPUT = ROOT / "analysis/factorial_model_results.md"
SEED = 20260724
BOOTSTRAPS = 2000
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
GENERATORS = {
    "zimage": "Z-Image",
    "qwen": "Qwen-Image",
    "flux": "FLUX.1-schnell",
    "ernie": "ERNIE-Image",
}
EXPECTED = np.array(
    [[.717, .467, .334], [.748, .531, .357],
     [.767, .582, .393], [.782, .617, .406]]
)
TERM_NAMES = {
    "C(level, Sum)": "level",
    "C(describer, Sum)": "describer",
    "C(generator, Sum)": "generator",
    "C(level, Sum):C(describer, Sum)": "level × describer",
    "C(level, Sum):C(generator, Sum)": "level × generator",
    "C(describer, Sum):C(generator, Sum)": "describer × generator",
    "C(level, Sum):C(describer, Sum):C(generator, Sum)": "level × describer × generator",
    "C(reference)": "reference",
    "Residual": "residual",
}
FACTOR = "C(level, Sum)*C(describer, Sum)*C(generator, Sum)"
GAIN_FACTOR = "C(describer, Sum)*C(generator, Sum)"


def check_data() -> pd.DataFrame:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing source data: {SOURCE}")
    df = pd.read_csv(SOURCE)
    need = {"image_id", "encoder_name", "decoder_name", "prompt_level", *METRICS.values()}
    if missing := need.difference(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    d = df.rename(columns={
        "image_id": "reference", "encoder_name": "describer",
        "decoder_name": "generator", "prompt_level": "level",
    }).copy()
    if len(d) != 32000 or d.reference.nunique() != 500:
        raise ValueError(f"Expected 32,000 rows and 500 references; got {len(d)} and {d.reference.nunique()}")
    for col, values in [("level", LEVELS), ("describer", DESCRIBERS), ("generator", GENERATORS)]:
        if set(d[col]) != set(values):
            raise ValueError(f"Unexpected {col} values: {sorted(set(d[col]))}")
    if d[list(need - {"image_id", "encoder_name", "decoder_name", "prompt_level"})].isna().any().any():
        raise ValueError("Missing metric values")
    if d.duplicated(["reference", "describer", "generator", "level"]).any():
        raise ValueError("Duplicate factorial cells")
    if not d.groupby("reference").size().eq(64).all():
        raise ValueError("Incomplete reference blocks")
    means = d.groupby("level")[list(METRICS.values())].mean().reindex(LEVELS).to_numpy()
    if not np.array_equal(np.round(means, 3), EXPECTED):
        raise ValueError(f"Sanity means differ: {means}")
    d["level_num"] = d.level.map(dict(zip(LEVELS, range(4)))).astype(int)
    return d


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def p_fmt(x: float) -> str:
    return "<1e-300" if x < 1e-300 else f"{x:.3g}"


def anova_rows(table: pd.DataFrame, total_ss: float) -> list[list[str]]:
    error_ss = table.loc["Residual", "sum_sq"]
    rows = []
    for term, row in table.iterrows():
        ss = row["sum_sq"]
        residual = term == "Residual"
        rows.append([
            TERM_NAMES.get(term, term), fmt(row["df"], 0),
            "—" if residual else fmt(row["F"], 3),
            "—" if residual else p_fmt(row["PR(>F)"]),
            "—" if residual else fmt(ss / (ss + error_ss)),
            fmt(ss / total_ss, 6),
        ])
    if not np.isclose(table.sum_sq.sum() / total_ss, 1.0, atol=1e-7):
        raise ValueError("ANOVA SS shares do not sum to one")
    return rows


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def fit_mixed(formula: str, data: pd.DataFrame, re_formula: str):
    model = smf.mixedlm(formula, data, groups=data["reference"], re_formula=re_formula)
    errors = []
    for method in ("lbfgs", "powell"):
        try:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                result = model.fit(reml=True, method=method, maxiter=300, disp=False)
            if result.converged:
                return result, [str(w.message) for w in seen]
            errors.append(f"{method}: not converged")
        except (ValueError, np.linalg.LinAlgError) as exc:
            errors.append(f"{method}: {exc}")
    raise RuntimeError("; ".join(errors))


def main() -> None:
    d = check_data()
    lines = ["# Factorial model results", "", "### Sanity", "",
             f"Main grid: {len(d):,} rows; {d.reference.nunique()} references; complete 4 × 4 × 4 cells per reference.", ""]
    mean_rows = []
    for level in LEVELS:
        subset = d[d.level == level]
        mean_rows.append([level, *[fmt(subset[c].mean(), 6) for c in METRICS.values()]])
    lines += table(["level", *METRICS], mean_rows)
    lines += ["", "### Variance decomposition", ""]

    mixed_rows, slope_rows, gain_rows, pair_rows, notes = [], [], [], [], []
    gain = d[d.level.isin(["L1", "L4"])].pivot(
        index=["reference", "describer", "generator"], columns="level",
        values=list(METRICS.values()),
    )
    if len(gain) != 8000 or gain.isna().any().any():
        raise ValueError("Incomplete L1/L4 gain trajectories")
    gains = pd.DataFrame(index=gain.index).reset_index()
    for metric, col in METRICS.items():
        gains[metric] = (gain[(col, "L4")] - gain[(col, "L1")]).to_numpy()

    rng = np.random.default_rng(SEED)
    refs = sorted(d.reference.unique())
    boot_indices = rng.integers(0, len(refs), size=(BOOTSTRAPS, len(refs)))
    for metric, col in METRICS.items():
        print(f"Fitting {metric}...", flush=True)
        ols = smf.ols(f"Q('{col}') ~ C(reference) + {FACTOR}", d).fit(method="qr")
        an = anova_lm(ols, typ=2)
        total_ss = ((d[col] - d[col].mean()) ** 2).sum()
        rows = anova_rows(an, total_ss)
        lines += [f"**{metric}**", ""] + table(
            ["term", "df", "F", "p", "partial η²", "share of total SS"], rows
        ) + [""]
        marginal = d.groupby("level")[col].mean().reindex(LEVELS).to_numpy()
        if not np.array_equal(np.round(marginal, 3), EXPECTED[:, list(METRICS).index(metric)]):
            raise ValueError(f"OLS level marginal means failed sanity: {metric}")

        ri, ri_warnings = fit_mixed(f"Q('{col}') ~ {FACTOR}", d, "1")
        ref_var = float(ri.cov_re.iloc[0, 0])
        residual_var = float(ri.scale)
        mixed_rows.append([metric, fmt(ref_var, 6), fmt(residual_var, 6),
                           fmt(ref_var / (ref_var + residual_var), 4)])
        if ri_warnings:
            notes.append(f"{metric} random-intercept fit: {'; '.join(dict.fromkeys(ri_warnings))}")

        slope_formula = f"Q('{col}') ~ level_num*C(describer, Sum)*C(generator, Sum)"
        try:
            rs, rs_warnings = fit_mixed(slope_formula, d, "1 + level_num")
            if not rs.converged or not np.isfinite(rs.cov_re.loc["level_num", "level_num"]):
                raise RuntimeError("optimizer did not converge")
            slope = float(rs.fe_params["level_num"])
            slope_sd = float(np.sqrt(max(0, rs.cov_re.loc["level_num", "level_num"])))
            slope_rows.append([metric, fmt(slope, 6), fmt(slope_sd, 6), "yes"])
            notes.append(f"{metric} fixed slope ± 1 reference slope SD: [{slope-slope_sd:.6f}, {slope+slope_sd:.6f}] per level.")
            if rs_warnings:
                notes.append(f"{metric} random-slope fit: {'; '.join(dict.fromkeys(rs_warnings))}")
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            slope_rows.append([metric, "—", "—", "no"])
            notes.append(f"{metric} random-slope MixedLM did not converge ({exc}); L4 − L1 gain model below is the fallback.")

        g_ols = smf.ols(f"Q('{metric}') ~ C(reference) + {GAIN_FACTOR}", gains).fit(method="qr")
        g_an = anova_lm(g_ols, typ=2)
        for term, label in [("C(describer, Sum)", "describer"),
                            ("C(generator, Sum)", "generator"),
                            ("C(describer, Sum):C(generator, Sum)", "describer × generator")]:
            row = g_an.loc[term]
            gain_rows.append([metric, label, fmt(row["F"], 3), p_fmt(row["PR(>F)"]),
                              fmt(row["sum_sq"] / (row["sum_sq"] + g_an.loc["Residual", "sum_sq"]))])
        gm, gm_warnings = fit_mixed(f"Q('{metric}') ~ {GAIN_FACTOR}", gains, "1")
        if gm_warnings:
            notes.append(f"{metric} gain MixedLM: {'; '.join(dict.fromkeys(gm_warnings))}")
        notes.append(f"{metric} gain-model random-intercept variance: {gm.cov_re.iloc[0, 0]:.6f}; residual variance: {gm.scale:.6f}.")

        wide = gains.pivot(index="reference", columns=["describer", "generator"], values=metric)
        wide = wide.reindex(refs)
        if wide.isna().any().any():
            raise ValueError("Incomplete gain pair cells")
        point = wide.mean(axis=0).to_numpy()
        samples = wide.to_numpy()[boot_indices].mean(axis=1)
        ci = np.quantile(samples, [.025, .975], axis=0)
        for i, (describer, generator) in enumerate(wide.columns):
            pair_rows.append([metric, DESCRIBERS[describer], GENERATORS[generator],
                              fmt(point[i], 5), f"[{ci[0, i]:.5f}, {ci[1, i]:.5f}]"])

    lines += ["### Mixed model", ""] + table(
        ["metric", "reference variance", "residual variance", "reference ICC"], mixed_rows
    ) + ["", "### Random slope", ""] + table(
        ["metric", "fixed slope per level", "slope SD across references", "converged"], slope_rows
    ) + ["", "### Gain model", ""] + table(
        ["metric", "term", "F", "p", "partial η²"], gain_rows
    ) + ["", "**L4 − L1 gain by describer × generator**", ""] + table(
        ["metric", "describer", "generator", "mean gain", "95% CI"], pair_rows
    ) + ["", "### Notes", "",
         "- All factors in mixed models use sum (deviation) coding; MixedLM uses REML.",
         "- Type II OLS ANOVA includes reference as a fixed block. Partial η² = SS(term)/(SS(term)+SS(residual)); SS shares use corrected total SS.",
         f"- Gain CIs use reference-cluster bootstrap: {BOOTSTRAPS:,} resamples, seed {SEED}, percentile 2.5%/97.5%.",
         f"- Input: `{SOURCE.relative_to(ROOT)}`. Software: statsmodels {statsmodels.__version__}, pandas {pd.__version__}, numpy {np.__version__}."]
    lines += [f"- {note}" for note in notes]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
