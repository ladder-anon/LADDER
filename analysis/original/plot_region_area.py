from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "analysis" / "regional_controls_results.md"
OUT = ROOT / "figures"
FIELDS = ("stratum", "area_range", "region", "metric", "mean", "ci_low", "ci_high")
METRICS = ("CLIP", "DINOv2", "LPIPS-Q")
REGIONS = ("Foreground", "Complement")
STRATA = ("Q1", "Q2", "Q3", "Q4", "Matched")
AREA_RANGES = ("0.000–0.121", "0.124–0.257", "0.257–0.508", "0.511–0.995", "protocol")
AREA_LABELS = ("<0.12", "0.12–0.26", "0.26–0.51", ">0.51", "protocol")
METRIC_KEYS = ("clip", "dino", "lpips_q")

EXPECTED = {
    "Q1": {
        "Foreground": ((.013, .005, .020), (.054, .040, .069), (.009, -.001, .020)),
        "Complement": ((.040, .035, .045), (.100, .087, .113), (.058, .051, .065)),
    },
    "Q2": {
        "Foreground": ((.024, .015, .032), (.083, .069, .097), (.013, .003, .022)),
        "Complement": ((.036, .031, .041), (.096, .083, .109), (.049, .043, .055)),
    },
    "Q3": {
        "Foreground": ((.035, .027, .044), (.086, .072, .100), (.021, .014, .027)),
        "Complement": ((.036, .030, .041), (.106, .092, .120), (.048, .042, .053)),
    },
    "Q4": {
        "Foreground": ((.040, .032, .049), (.112, .098, .127), (.048, .042, .055)),
        "Complement": ((.036, .030, .042), (.103, .088, .118), (.056, .046, .066)),
    },
    "Matched": {
        "Foreground": ((.047, .043, .051), (.126, .118, .135), (.054, .050, .060)),
        "Complement": ((.047, .044, .050), (.131, .124, .139), (.070, .066, .074)),
    },
}
TRIPLE = re.compile(r"([+-]?\d+\.\d+)\s*\[\s*([+-]?\d+\.\d+),\s*([+-]?\d+\.\d+)\s*\]")


def expected_rows():
    return {
        (stratum, region, metric): {
            "stratum": stratum, "area_range": AREA_RANGES[STRATA.index(stratum)],
            "region": region, "metric": metric, "mean": triple[0],
            "ci_low": triple[1], "ci_high": triple[2],
        }
        for stratum in STRATA
        for region in REGIONS
        for metric, triple in zip(METRICS, EXPECTED[stratum][region])
    }


def parse_triplet(cell):
    match = TRIPLE.fullmatch(cell.strip())
    if not match:
        raise ValueError(f"Cannot parse result cell: {cell!r}")
    return tuple(map(float, match.groups()))


def load_rows():
    expected = expected_rows()
    if not REPORT.exists():
        print("No regional result file; using the supplied table.")
        return expected

    text = REPORT.read_text(encoding="utf-8")
    area_section = text.split("### Analysis 1: mask-area strata\n", 1)[1].split("### Analysis 2:", 1)[0]
    matched_section = text.split("### Analysis 3: consensus prompt + crop\n", 1)[1].split("### Notes", 1)[0]
    rows = {}
    for line in area_section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] not in STRATA[:4]:
            continue
        stratum = cells[0]
        for region, start in (("Foreground", 3), ("Complement", 6)):
            for metric, cell in zip(METRICS, cells[start:start + 3]):
                mean, low, high = parse_triplet(cell)
                rows[stratum, region, metric] = dict(stratum=stratum, area_range=cells[2],
                                                     region=region, metric=metric,
                                                     mean=mean, ci_low=low, ci_high=high)
    for line in matched_section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] not in METRIC_KEYS:
            continue
        metric = METRICS[METRIC_KEYS.index(cells[0])]
        for region, cell in zip(REGIONS, cells[1:3]):
            mean, low, high = parse_triplet(cell)
            rows["Matched", region, metric] = dict(stratum="Matched", area_range="protocol",
                                                   region=region, metric=metric,
                                                   mean=mean, ci_low=low, ci_high=high)

    if set(rows) != set(expected):
        raise ValueError(f"Result rows incomplete: expected {len(expected)}, found {len(rows)}")
    for key, actual in rows.items():
        target = expected[key]
        if actual["area_range"] != target["area_range"]:
            raise ValueError(f"Area range mismatch at {key}: {actual['area_range']}")
        for field in ("mean", "ci_low", "ci_high"):
            if not np.isfinite(actual[field]) or abs(actual[field] - target[field]) > .001:
                raise ValueError(f"Result mismatch at {key}, {field}: {actual[field]} vs {target[field]}")
    print(f"Validated {len(rows)} plotted rows against {REPORT}")
    return rows


def save_data(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fig_region_area_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for stratum in STRATA:
            for region in REGIONS:
                for metric in METRICS:
                    row = rows[stratum, region, metric].copy()
                    for field in ("mean", "ci_low", "ci_high"):
                        row[field] = f"{row[field]:.3f}"
                    writer.writerow(row)


def plot(rows):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": .6, "xtick.major.width": .55, "ytick.major.width": .55,
    })
    fig, axes = plt.subplots(1, 3, figsize=(174 / 25.4, 60 / 25.4), facecolor="white")
    fig.subplots_adjust(left=.075, right=.988, bottom=.275, top=.77, wspace=.29)
    xs = np.array([0, 1, 2, 3, 4.72])
    style = {
        "Foreground": dict(color="#0072B2", marker="o", linestyle="-", offset=-.12),
        "Complement": dict(color="#E69F00", marker="s", linestyle="--", offset=.12),
    }
    for ax, metric in zip(axes, METRICS):
        for region in REGIONS:
            spec = style[region]
            triples = np.array([[rows[stratum, region, metric][field]
                                 for field in ("mean", "ci_low", "ci_high")]
                                for stratum in STRATA])
            values = triples[:, 0]
            errors = np.vstack((values - triples[:, 1], triples[:, 2] - values))
            shifted_x = xs + spec["offset"]
            ax.errorbar(shifted_x[:4], values[:4], yerr=errors[:, :4],
                        color=spec["color"], marker=spec["marker"],
                        linestyle=spec["linestyle"], linewidth=1.05,
                        markersize=3.8, markeredgewidth=0,
                        elinewidth=.7, capsize=2, capthick=.7, zorder=3)
            ax.errorbar(shifted_x[4], values[4], yerr=errors[:, 4:5],
                        color=spec["color"], marker=spec["marker"],
                        linestyle="none", markersize=3.8, markeredgewidth=0,
                        elinewidth=.7, capsize=2, capthick=.7, zorder=3)
        ax.axhline(0, color="#C7C7C7", linewidth=.65, zorder=0)
        ax.axvline(3.85, color="#C7C7C7", linewidth=.7, linestyle=(0, (3, 3)), zorder=0)
        ax.set_xlim(-.38, 5.3)
        high = max(rows[s, r, metric]["ci_high"] for s in STRATA for r in REGIONS)
        ax.set_ylim(-.008 if metric == "LPIPS-Q" else -.006, high * 1.13)
        ax.set_xticks(xs, STRATA)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", length=2.5, pad=2)
        ax.set_title(metric, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#555555")
        ax.spines["bottom"].set_color("#555555")
        transform = blended_transform_factory(ax.transData, ax.transAxes)
        for x, label in zip(xs, AREA_LABELS):
            ax.text(x, -.17, label, transform=transform,
                    ha="center" if label == "protocol" else "right", va="top",
                    rotation=0 if label == "protocol" else 50,
                    fontsize=5.6, color="#555555", clip_on=False)
    axes[0].set_ylabel("L4 − L1 change", labelpad=4)
    handles = [Line2D([0], [0], color=style[region]["color"], marker=style[region]["marker"],
                      linestyle=style[region]["linestyle"], linewidth=1.05,
                      markersize=4, markeredgewidth=0)
               for region in REGIONS]
    fig.legend(handles, ("Foreground (detected objects)", "Complement (scene)"),
               loc="upper center", bbox_to_anchor=(.5, .975), ncol=2,
               frameon=False, fontsize=7, handlelength=2.4, columnspacing=2.5)
    fig.savefig(OUT / "fig_region_area.pdf", facecolor="white")
    fig.savefig(OUT / "fig_region_area.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    rows = load_rows()
    save_data(rows)
    plot(rows)
    print(f"Wrote {OUT / 'fig_region_area.pdf'}")
    print(f"Wrote {OUT / 'fig_region_area.png'}")
    print(f"Wrote {OUT / 'fig_region_area_data.csv'}")


if __name__ == "__main__":
    main()
