from bisect import bisect_left
from collections import Counter, defaultdict
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_metrics import METRIC_NAMES, NA, sd
from preflight import LEVELS, RUN, read_csv, require, write_csv

BOOTSTRAP_SEED=20260724
N_BOOTSTRAP=2000
DIRECTION="higher_is_better"
COLORS={"ladder":"#16697a","progressive_prefix":"#aa5632"}
GROUP_NAMES={"ladder":"Instruction-defined","progressive_prefix":"Progressive prefix"}


def scopes(d,g):
    return ("overall",f"describer:{d}",f"generator:{g}",f"combination:{d}/{g}")


def pair_records(logical):
    trajectories=defaultdict(list)
    for row in logical:
        key=tuple(row[x] for x in ("source_image_id","describer","generator"))
        trajectories[key].append(row)
    pairs=[]
    for (image,d,g),rows in trajectories.items():
        ladder={r["level"]:r for r in rows if r["group"]=="ladder"}
        prefix=sorted((r for r in rows if r["group"]=="progressive_prefix"),key=lambda r:int(r["level"][1:]))
        words=[int(r["word_count"]) for r in prefix]
        increasing=all(a<b for a,b in zip(words,words[1:]))
        for level in LEVELS:
            rung=ladder[level]
            w=int(rung["word_count"])
            for metric,name in METRIC_NAMES.items():
                observed=number(rung[metric])
                expected=delta=NA
                if level=="L4":
                    require(rung["job_id"]==prefix[-1]["job_id"] and w==words[-1] and rung[metric]==prefix[-1][metric],
                            f"Invalid shared endpoint: {image}/{d}/{g}")
                    status="missing_metric" if observed==NA else "valid"
                    if status=="valid":
                        expected=observed
                        delta=0.0
                elif len(words)<2:
                    status="insufficient_prefix_levels"
                elif not increasing:
                    status="non_unique_word_count"
                elif not words[0]<=w<=words[-1]:
                    status="out_of_range"
                else:
                    j=bisect_left(words,w)
                    exact=words[j]==w
                    right=number(prefix[j][metric])
                    left=right if exact else number(prefix[j-1][metric])
                    status="missing_metric" if NA in (observed,left,right) else "valid"
                    if status=="valid":
                        expected=right if exact else left+(right-left)*(w-words[j-1])/(words[j]-words[j-1])
                        delta=observed-expected
                pairs.append(dict(source_image_id=image,describer=d,generator=g,ladder_level=level,
                                  metric_name=name,metric_direction=DIRECTION,word_budget=w,
                                  prefix_min_words=words[0],prefix_max_words=words[-1],
                                  interpolation_status=status,ladder_metric=observed,
                                  progressive_metric_interpolated=expected,paired_difference=delta,
                                  is_shared_endpoint_anchor=level=="L4"))
    return pairs


def number(value):
    return NA if value==NA or not math.isfinite(float(value)) else float(value)


def summarize(pairs,ids):
    strata=defaultdict(list)
    for r in pairs:
        for scope in scopes(r["describer"],r["generator"]):
            strata[scope,r["ladder_level"],r["metric_name"]].append(r)
            if r["ladder_level"]!="L4":
                strata[scope,"L1-L3",r["metric_name"]].append(r)
    counts=[]; estimates=[]
    draws=np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(ids),size=(N_BOOTSTRAP,len(ids)))
    for (scope,level,metric),rows in sorted(strata.items()):
        status=Counter(r["interpolation_status"] for r in rows)
        values=defaultdict(list)
        for r in rows:
            if r["interpolation_status"]=="valid":
                values[r["source_image_id"]].append(r["paired_difference"])
        base=dict(scope=scope,ladder_level=level,metric_name=metric,metric_direction=DIRECTION,
                  valid_pair_count=status["valid"],valid_source_image_count=len(values))
        counts.append(dict(**base,total_possible_pairs=len(rows),out_of_range_count=status["out_of_range"],
                           insufficient_prefix_count=status["insufficient_prefix_levels"],
                           non_unique_word_count=status["non_unique_word_count"],failed_metric_count=status["missing_metric"],
                           coverage_rate=status["valid"]/len(rows)))
        require(sum(status.values())==len(rows), "Coverage does not close")
        n=np.array([len(values.get(i,())) for i in ids])
        sums=np.array([sum(values.get(i,())) for i in ids])
        means=np.divide(sums,n,out=np.zeros_like(sums,dtype=float),where=n>0)
        for label,a,b in (("cluster_macro_mean",means,n>0),("pair_micro_mean",sums,n)):
            point=a.sum()/b.sum() if b.sum() else NA
            lo=hi="NA (insufficient_clusters)"
            effective=0
            if len(values)>=5:
                numer=a[draws].sum(axis=1)
                denom=b[draws].sum(axis=1)
                distribution=numer[denom>0]/denom[denom>0]
                effective=len(distribution)
                lo,hi=np.quantile(distribution,(.025,.975))
            estimates.append(dict(**base,estimator_type=label,point_estimate=point,ci_95_lower=lo,ci_95_upper=hi,
                                  n_bootstrap=N_BOOTSTRAP,effective_bootstrap_draws=effective,bootstrap_seed=BOOTSTRAP_SEED))
    return counts,estimates


def aggregate(logical):
    bins=defaultdict(list)
    for r in logical:
        if r["metric_status"]!="valid":
            continue
        for scope in scopes(r["describer"],r["generator"]):
            for metric,name in METRIC_NAMES.items():
                w=int(r["word_count"])
                bins[scope,r["group"],name,w//10].append((w,float(r[metric])))
    return [dict(scope=scope,group=g,metric_name=metric,metric_direction=DIRECTION,
                 word_bin_lower=10*bucket,word_bin_upper=10*bucket+9,
                 actual_mean_words=float(np.mean([w for w,_ in values])),
                 mean_metric=float(np.mean([v for _,v in values])),n=len(values))
            for (scope,g,metric,bucket),values in sorted(bins.items())]


def make_figures(curves,estimates):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                        "axes.spines.right":False,"legend.frameon":False,"axes.linewidth":0.8})
    metrics=list(METRIC_NAMES.values())

    def panel(ax,frame,name):
        for group,color in COLORS.items():
            data=[r for r in frame if r["group"]==group and r["metric_name"]==name]
            if data:
                n=sum(r["n"] for r in data)
                ax.plot([r["actual_mean_words"] for r in data],[r["mean_metric"] for r in data],
                        color=color,label=f"{GROUP_NAMES[group]} (n={n:,})",marker="o",
                        linewidth=1.25,markersize=2.4)
        ax.set(xlabel="Actual cumulative word count",ylabel=f"{name} (higher_is_better)")
        ax.legend(fontsize=7)

    def export(fig,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=300,bbox_inches="tight",facecolor="white")
        plt.close(fig)

    scopes_present=sorted({r["scope"] for r in curves})
    for scope in scopes_present:
        frame=[r for r in curves if r["scope"]==scope]
        kind,_,key=scope.partition(":")
        dirs={"describer":"describer_comparison","generator":"generator_comparison","combination":"combination_comparison"}
        target=RUN/"figures"
        path=target/"overall_word_budget_curves.png" if not key else target/dirs[kind]/(key.replace("/","__")+".png")
        fig,axs=plt.subplots(1,3,figsize=(9,2.75),layout="constrained")
        for ax,m in zip(axs,metrics):
            panel(ax,frame,m)
        export(fig,path)
        if scope=="overall":
            for m,filename in zip(metrics,("clip","dinov2","lpips_q")):
                fig,ax=plt.subplots(figsize=(4,3),layout="constrained")
                panel(ax,frame,m)
                export(fig,target/f"{filename}_word_budget_curve.png")
    for m in metrics:
        values=[r for r in estimates if r["metric_name"]==m and r["scope"]=="overall"
                and r["estimator_type"]=="cluster_macro_mean" and r["ladder_level"] in LEVELS]
        fig,ax=plt.subplots(figsize=(4,2.75),layout="constrained")
        ax.axvline(0,color=".65",linewidth=0.8)
        for i,r in enumerate(values):
            p=r["point_estimate"]
            if p==NA:
                ax.annotate("No eligible pairs",(0,i),xytext=(6,0),textcoords="offset points",va="center")
                continue
            lo,hi=r["ci_95_lower"],r["ci_95_upper"]
            if isinstance(lo,str):
                ax.plot(p,i,"o",color=COLORS["ladder"],markersize=4)
            else:
                ax.hlines(i,lo,hi,color=COLORS["ladder"],linewidth=1.2)
                ax.plot(p,i,"o",color=COLORS["ladder"],markersize=4)
        ax.set(yticks=range(len(values)),yticklabels=[r["ladder_level"]+(" (anchor)" if r["ladder_level"]=="L4" else "")
                                                     for r in values],
               xlabel=f"Δ {m}: LADDER − prefix (higher_is_better)")
        ax.invert_yaxis()
        export(fig,RUN/"figures/matched_budget_comparison"/f"{m.lower()}.png")


def report(logical,counts,estimates,curves):
    valid=sum(r["metric_status"]=="valid" for r in logical)
    historical=read_csv(RUN/"analysis/evaluation_consistency_check.csv")
    comparison=read_csv(RUN/"analysis/generation_reproducibility_check.csv")
    hist_missing=sum(r["evaluation_status"]!="success" for r in historical)
    missing=len(logical)-valid
    lines=["# RC1 — prefix comparison and environment checks","",
           f"Physical PNGs verified: 7,976. Logical rows: {len(logical):,}; valid: {valid:,}; missing: {missing:,}.",
           f"Historical metric comparison: {len(historical):,} metric values, {hist_missing:,} unavailable.",
           "“Complete” requires all required evaluations to succeed; no equivalence claim follows from a confidence interval crossing zero.",
           "", "## Historical evaluation consistency","",
           "| Generator | CLIP max absolute difference | DINOv2 max absolute difference | LPIPS-Q max absolute difference |",
           "|---|---:|---:|---:|"]
    gnames=sorted({r["generator"] for r in historical})
    for g in gnames:
        maxima=[max((abs(float(r["delta"])) for r in historical if r["generator"]==g
                     and r["metric_name"]==m and r["delta"]!=NA),default=float("nan")) for m in METRIC_NAMES.values()]
        lines.append("| "+" | ".join([g,*[fmt(v) for v in maxima]])+" |")
    lines.extend(["","## Generation reproducibility","",
        "L3/L4 use Table 4 same-environment imagewise references. A truncated L4 is matched only when the exact prompt is present.",
        "L1/L2 compare means within the same source subset against the historical main grid (unknown historical ComfyUI version). "
        "Qwen is reported separately; a score shift does not by itself indicate a configuration error.","",
        "| Generator | Level | Comparison | CLIP Δ | DINOv2 Δ | LPIPS-Q Δ |","|---|---|---|---:|---:|---:|"])
    strata=defaultdict(dict)
    for row in comparison:
        if row["comparison_type"] in {"table4_same_batch_summary","main_grid_cross_environment_mean"}:
            strata[row["generator"],row["level"],row["comparison_type"]][row["metric_name"]]=row["delta"]
    for (g,l,scope),values in sorted(strata.items()):
        lines.append("| "+" | ".join([g,l,scope,*[fmt(values.get(m,NA)) for m in METRIC_NAMES.values()]])+" |")
    lines.extend(["","## Same-word-budget comparison","",
                  "Difference = LADDER − progressive prefix at an exact or adjacent interpolated word budget; all metrics are higher-is-better. "
                  "L4 is a shared anchor and is excluded from the pooled L1–L3 estimate.",
                  "CI: 2,000 source-image cluster draws, percentile 95%, seed 20260724. Macro weights valid sources equally; micro weights valid pairs equally.",
                  "", "| Level | Metric | Valid / total | Out of range | Missing metrics | Macro Δ [95% CI] | Micro Δ [95% CI] |",
                  "|---|---|---:|---:|---:|---|---|"])
    lookup={(r["scope"],r["ladder_level"],r["metric_name"],r["estimator_type"]):r for r in estimates}
    for r in counts:
        if r["scope"]!="overall":
            continue
        root=("overall",r["ladder_level"],r["metric_name"])
        intervals=[]
        for est in ("cluster_macro_mean","pair_micro_mean"):
            v=lookup[(*root,est)]
            intervals.append(f"{fmt(v['point_estimate'])} [{fmt(v['ci_95_lower'])}, {fmt(v['ci_95_upper'])}]")
        lines.append("| "+" | ".join([r["ladder_level"],r["metric_name"],
                     f"{r['valid_pair_count']}/{r['total_possible_pairs']}",str(r["out_of_range_count"]),
                     str(r["failed_metric_count"]),*intervals])+" |")
    lines.extend(["","## Model specificity","",
        "| Generator | Metric | L2 macro Δ | L3 macro Δ |","|---|---|---:|---:|"])
    for g in gnames:
        for m in METRIC_NAMES.values():
            values=[lookup[(f"generator:{g}",level,m,"cluster_macro_mean")]["point_estimate"] for level in ("L2","L3")]
            lines.append(f"| {g} | {m} | {fmt(values[0])} | {fmt(values[1])} |")
    lines.extend(["","## Empirical word-count curves","",
        "Plots use all valid logical records. Each point is a 10-word bin located at that bin's actual mean word count. "
        "Binned means are descriptive, not a paired effect. No extrapolation beyond observed trajectories.",
        "", "| Metric | Group | First observed bin mean (words, score) | Last observed bin mean (words, score) |",
        "|---|---|---|---|"])
    for m in METRIC_NAMES.values():
        for group,name in GROUP_NAMES.items():
            series=[r for r in curves if r["scope"]=="overall" and r["metric_name"]==m and r["group"]==group]
            if series:
                first,last=series[0],series[-1]
                lines.append(f"| {m} | {name} | {first['actual_mean_words']:.1f}, {first['mean_metric']:.5f} "
                             f"| {last['actual_mean_words']:.1f}, {last['mean_metric']:.5f} |")
    lines.extend(["","Interpretation is limited to these two text-construction strategies and the supported word budgets. "
                  "The experiment does not isolate a causal effect of description granularity.",
                  "", "See the original [preflight plan](preflight_plan.md), the [pairwise table](matched_word_budget.csv), "
                  "[cluster bootstrap](bootstrap_results.csv), and [coverage summary](../tables/matched_budget_summary.csv)."])
    (RUN/"analysis/analysis_report.md").write_text("\n".join(lines)+"\n")
    if not (hist_missing or missing):
        print("Done.",flush=True)
    else:
        raise SystemExit(f"Incomplete evaluation: {missing} missing logical rows; {hist_missing} missing historical metric values.")


def fmt(value):
    try:
        x=float(value)
    except (ValueError,TypeError):
        return str(value)
    return f"{x:.5f}" if math.isfinite(x) else NA


def main():
    rows=read_csv(RUN/"analysis/per_image_metrics.csv")
    ids=sorted({r["source_image_id"] for r in rows})
    require(len(ids)==50 and len(rows)==8776,"Unexpected logical analysis population")
    pairs=pair_records(rows)
    require(len(pairs)==800*4*3, f"Unexpected matched record count {len(pairs)}")
    counts,estimates=summarize(pairs,ids)
    curves=aggregate(rows)
    write_csv(RUN/"analysis/matched_word_budget.csv",pairs)
    write_csv(RUN/"tables/matched_budget_summary.csv",counts)
    write_csv(RUN/"analysis/bootstrap_results.csv",estimates)
    write_csv(RUN/"analysis/aggregated_metrics.csv",[r for r in curves if r["scope"]=="overall"])
    write_csv(RUN/"analysis/model_level_metrics.csv",[r for r in curves if r["scope"]!="overall"])
    write_csv(RUN/"tables/metric_summary.csv",[r for r in counts if r["scope"]=="overall"])
    write_csv(RUN/"tables/describer_generator_summary.csv",[r for r in counts if r["scope"].startswith("combination:")])
    make_figures(curves,estimates)
    report(rows,counts,estimates,curves)


if __name__=="__main__":
    main()
