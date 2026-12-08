"""Render ITBound manuscript figures or separate benchmark diagnostics.

Dependencies: Python 3.9 or later, NumPy and Matplotlib.
Use --paper-points with the complete paper-figure record or the benchmark
manifest containing it. To export the separate CATE figure, combine --cate-dir
with --cate-only. The paired diagnostic entry points remain available.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from textwrap import fill
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter, MaxNLocator, NullLocator
from matplotlib.transforms import blended_transform_factory
import matplotlib.pyplot as plt
import numpy as np


def _zip_equal(*sequences):
    if len({len(sequence) for sequence in sequences}) != 1:
        raise ValueError("Plot coordinates must have matching lengths")
    return zip(*sequences)


def figure_captions(bootstrap: int, gaussian_draws: int):
    """Return manuscript captions for the PDF pages, outside the plot artwork."""
    return {
        "paired-coverage": (
            "Intersection bounds for the treated-arm mean in the Gaussian design. "
            "Each size uses 25 paired replicates of the debiased estimators, with 200 fixed evaluation "
            "points per replicate. The dotted line marks 95% and the band spans the 10th–90th percentiles "
            "of calibrated replicate coverage. All evaluation points enter coverage, and width uses "
            "queries with finite intervals from both methods. Width and mean standalone CPU time use log "
            "scales. Calibrated CPU time includes 50 bootstrap refits per replicate."
        ),
        "divergence-diagnostics": (
            "Comparisons for the treated-arm mean across debiased runs. Divergence rows compare "
            "v4 raw intervals with legacy intervals. The intersection row compares v4 joint calibration "
            "with the legacy rank-one plug-in rule. Numbered columns give Gaussian training sample sizes. "
            "IHDP uses 500 and Student-t₃ uses 10,000 training observations. Each condition uses "
            "25 paired replicates and 200 evaluation points per replicate. Coverage differences are "
            "percentage points. Width ratios use common finite queries and a compressed log color scale. "
            "CPU-time ratios include propensity fitting and 50 bootstrap refits for v4 calibration."
        ),
        "cate-validation": (
            "Held-out conditional average treatment effect (CATE) intervals from the intersection of "
            "five divergences. The interval subtracts the control-arm interval from the treated-arm "
            "interval. Joint calibration uses "
            f"{bootstrap} bootstrap refits and {gaussian_draws:,} Gaussian draws per replicate. "
            "The dotted 95% guide applies to known CATE, including supplied semi-synthetic conditional "
            "means. Empirical strata use held-out stratum mean contrasts as references. Coverage includes "
            "all evaluation rows, and whole-line intervals count as covered. The width ratio is calibrated "
            "over raw on queries with both intervals finite. The benchmark manifest records sizes and repeats."
        ),
    }


SIZES = [100, 200, 400, 800, 1_600, 3_200]
METHODS = {
    "legacy": ("Legacy rank-one", "#48566A", (0, (2, 2)), "s"),
    "v4_raw": ("v4 raw", "#9C4819", (0, (5, 2)), "^"),
    "v4_adjusted": ("v4 calibrated", "#0072A7", "-", "o"),
}
INK = "#172833"
MUTED = "#4C5A64"
GRID = "#DAE1E5"


def load_intersection_tradeoffs(bundle: Path):
    manifest = json.loads((bundle / "run_manifest.json").read_text())
    if (manifest["status"], manifest["query_treatment"], manifest["bootstrap"],
        manifest["replicates"]) != ("complete", 1, 50, list(range(25))):
        raise ValueError("Expected the completed 25-replicate, 50-resample treated-arm run")
    for name in ("summary.csv", "results.csv"):
        observed = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        if observed != manifest["outputs_sha256"][name]:
            raise ValueError(f"Source hash mismatch for {name}")

    def select(file):
        with (bundle / file).open(newline="") as handle:
            return [
                row for row in csv.DictReader(handle)
                if row["design"] == "gaussian" and row["mode"] == "debiased"
                and row["method"].startswith("intersection:")
            ]

    summary_rows = select("summary.csv")
    summary = {(r["implementation"], int(r["n"])): r for r in summary_rows}
    replicates = select("results.csv")
    points = {kind: {} for kind in METHODS}
    expected = {(kind, n) for kind in METHODS for n in SIZES}
    if len(summary_rows) != len(expected) or set(summary) != expected:
        raise ValueError("Missing or duplicate Gaussian intersection aggregate")
    if len(replicates) != 25 * len(expected):
        raise ValueError("Missing or duplicate Gaussian intersection replicate")
    for kind in METHODS:
        for n in SIZES:
            rows = [r for r in replicates
                    if (r["implementation"], int(r["n"])) == (kind, n)]
            if sorted(int(r["replicate"]) for r in rows) != list(range(25)):
                raise ValueError(f"Incorrect replicate index for {kind} n={n}")
            summary_row = summary[kind, n]
            total = sum(int(r["evaluation_count"]) for r in rows)
            covered = sum(int(r["covered_count"]) for r in rows)
            cpu_mean = np.mean([float(r["standalone_cpu_s"]) for r in rows])
            coverage = covered / total
            expected_values = (float(summary_row["coverage"]),
                               float(summary_row["mean_standalone_cpu_s"]))
            if total != 5000 or not np.allclose((coverage, cpu_mean), expected_values):
                raise ValueError(f"Aggregate does not match replicate rows for {kind} n={n}")
            ratio = 1.0
            if kind != "legacy":
                paired_n = sum(int(r["matched_finite_count"]) for r in rows)
                new_sum = sum(float(r["matched_new_width_sum"]) for r in rows if r["matched_new_width_sum"])
                old_sum = sum(float(r["matched_legacy_width_sum"]) for r in rows if r["matched_legacy_width_sum"])
                if not np.allclose((new_sum / paired_n, old_sum / paired_n),
                                   (float(summary_row["matched_finite_width_v4"]),
                                    float(summary_row["matched_finite_width_legacy"]))):
                    raise ValueError(f"Paired widths do not match replicate rows for {kind} n={n}")
                ratio = new_sum / old_sum
            q10, q90 = np.quantile([float(r["coverage"]) for r in rows], [.10, .90])
            points[kind][n] = (coverage, ratio, cpu_mean, q10, q90)
    return points


def plot_intersection_tradeoffs(points):
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 180, "savefig.dpi": 360,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": True,
    }):
        return _render_intersection_tradeoffs(points)


def _render_intersection_tradeoffs(points):
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.62), facecolor="white")
    fig.subplots_adjust(left=.083, right=.978, bottom=.23, top=.73, wspace=.41)
    handles = [
        Line2D([0], [0], color=color, ls=style, marker=marker, lw=1.65,
               mfc="white", mec=color, mew=1.1, ms=6, label=label)
        for label, color, style, marker in METHODS.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.068, .985),
               frameon=False, ncol=3, handlelength=2.4, columnspacing=1.65,
               labelspacing=.1, borderpad=.3, handletextpad=.55, fontsize=10.5)

    x = np.arange(len(SIZES))
    labels = ["100", "200", "400", "800", "1.6k", "3.2k"]
    panel_titles = ["A  Coverage", "B  Width / legacy", "C  CPU time (s)"]
    for ax, title in _zip_equal(axes, panel_titles):
        ax.set_title(title, fontsize=11.7, loc="left", pad=9, weight="bold")
        ax.set_xticks(x, labels)
        ax.set_xlim(-.16, 5.18)
        ax.tick_params(length=0, pad=4, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.55)
        ax.spines["bottom"].set_color(GRID)
        ax.spines["bottom"].set_linewidth(.7)
        ax.yaxis.set_minor_locator(NullLocator())

    a, b, c = axes
    a.set_ylim(0, 1.015)
    a.yaxis.set_major_locator(FixedLocator([0, .25, .50, .75, .95]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    a.axhline(.95, color="#586A72", lw=.65, dashes=(2, 2), zorder=2)
    b.set_yscale("log", base=2)
    b.set_ylim(.68, 7.05)
    b.yaxis.set_major_locator(FixedLocator([1, 2, 4, 6]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    c.set_yscale("log")
    c.set_ylim(1.45, 1350)
    c.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100, 300, 1000]))
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in (b, c):
        ax.yaxis.set_minor_locator(NullLocator())
    for kind, (_, color, style, marker) in METHODS.items():
        y = np.asarray([points[kind][n] for n in SIZES])
        if kind == "v4_adjusted":
            a.fill_between(x, y[:, 3], y[:, 4], color=color, alpha=.14, lw=0, zorder=1)
        for i, ax in enumerate(axes):
            ax.plot(x, y[:, i], color=color, ls=style,
                    marker=marker, lw=1.75, ms=5.6, mfc="white",
                    mec=color, mew=.94, zorder=4, clip_on=False)
    fig.supxlabel("Training sample size", x=.53, y=.028, fontsize=10.75)
    return fig


METHOD_LABELS = {
    "KL": "KL",
    "TV": "Total variation",
    "Hellinger": "Hellinger",
    "Chi2": "χ²",
    "JS": "Jensen–Shannon",
    "Intersection": "Intersection",
}


def load_divergence_comparisons(summary, manifest, mode):
    """Verify the finalized summary and read its matched comparison cells."""
    summary = Path(summary)
    receipt = json.loads(Path(manifest).read_text())
    if receipt["status"] != "complete":
        raise ValueError("This figure requires the complete paired benchmark")
    if hashlib.sha256(summary.read_bytes()).hexdigest() != receipt["outputs_sha256"]["summary.csv"]:
        raise ValueError("Summary content differs from the benchmark manifest")
    with summary.open(newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row["mode"] == mode]
    cells = sorted({(row["design"], int(row["n"])) for row in selected})
    expected_counts = {"debiased": 8, "naive": 6}
    if len(cells) != expected_counts[mode]:
        raise ValueError(f"Expected {expected_counts[mode]} complete conditions for {mode}")
    rows = {
        (row["design"], int(row["n"]), row["implementation"], row["method"]): row
        for row in selected
    }
    coverage, width, cpu = (np.empty((len(METHOD_LABELS), len(cells))) for _ in range(3))
    for i, method in enumerate(METHOD_LABELS):
        legacy_method = "intersection:rank_one" if method == "Intersection" else method
        v4_method = "intersection:calibrated" if method == "Intersection" else method
        v4_implementation = "v4_adjusted" if method == "Intersection" else "v4_raw"
        for j, (design, n) in enumerate(cells):
            old = rows[design, n, "legacy", legacy_method]
            new = rows[design, n, v4_implementation, v4_method]
            if old["replicates"] != new["replicates"] or int(new["replicates"]) != len(receipt["replicates"]):
                raise ValueError(f"Unmatched repeat counts for {design}, {n}, {method}")
            delta = float(new["coverage"]) - float(old["coverage"])
            if not np.isclose(delta, float(new["paired_coverage_difference"]), atol=1e-12, rtol=0):
                raise ValueError(f"Paired coverage differs for {design}, {n}, {method}")
            coverage[i, j] = 100 * delta
            width[i, j] = float(new["matched_finite_width_v4"]) / float(new["matched_finite_width_legacy"])
            cpu[i, j] = float(new["mean_standalone_cpu_s"]) / float(old["mean_standalone_cpu_s"])
    return cells, coverage, width, cpu


def _ratio_label(value):
    if value >= 10:
        return f"{value:,.0f}×" if value >= 100 else f"{value:.1f}×"
    return f"{value:.2f}×"


def plot_divergence_diagnostics(summary, manifest, mode="debiased"):
    """Return a paper-width figure using only authenticated benchmark rows."""
    cells, coverage, width, cpu = load_divergence_comparisons(summary, manifest, mode)
    palette = LinearSegmentedColormap.from_list(
        "signed_comparison", ["#365B99", "#BED5EF", "#F6F5F1", "#F5CCAA", "#A64118"]
    )
    coverage_extent = max(20, np.ceil(np.abs(coverage).max() / 20) * 20)
    coverage_ticks = np.linspace(-coverage_extent, coverage_extent, 5)
    cov_norm = TwoSlopeNorm(vmin=-coverage_extent, vcenter=0, vmax=coverage_extent)
    width_scale = lambda values: np.arcsinh(np.log2(values))
    width_ticks = np.asarray([0.125, 0.5, 1, 4, 64, 1024])
    width_extent = width_scale([min(0.11, width.min()), max(2048, width.max())])
    width_norm = TwoSlopeNorm(vmin=width_extent[0], vcenter=0, vmax=width_extent[1])
    cpu_ticks = np.asarray([0.125, 0.5, 1, 4, 16, 64])
    cpu_norm = TwoSlopeNorm(vmin=np.log2(min(0.11, cpu.min())), vcenter=0,
                           vmax=np.log2(max(64, cpu.max())))
    panels = [
        ("A  Coverage change (v4 − legacy, pp)", coverage, coverage, cov_norm,
         coverage_ticks, [f"{x:+.0f}".replace("-", "−") if x else "0" for x in coverage_ticks], lambda x: f"{x:+.1f}" if round(x, 1) else "0.0"),
        ("B  Width ratio (v4 / legacy)", width, width_scale(width), width_norm,
         width_scale(width_ticks), ["⅛×", "½×", "1×", "4×", "64×", "1,024×"], _ratio_label),
        ("C  CPU-time ratio (v4 / legacy)", cpu, np.log2(cpu), cpu_norm,
         np.log2(cpu_ticks), ["⅛×", "½×", "1×", "4×", "16×", "64×"], _ratio_label),
    ]
    ink, quiet, rule = INK, MUTED, GRID
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(7.15, 6.77), facecolor="white")
        left, horizontal = 0.189, 0.683
        panel_height = 0.232
        for i, (title, values, data, norm, ticks, labels, fmt) in enumerate(panels):
            bottom = (0.691, 0.367, 0.043)[i]
            top = bottom + panel_height
            fig.text(left, top + .049, title, color=ink, fontsize=12, weight="bold", va="center")
            ax = fig.add_axes([left, bottom, horizontal, panel_height])
            x_edges = np.arange(len(cells) + 1) - 0.5
            y_edges = np.arange(len(METHOD_LABELS) + 1) - 0.5
            matrix = ax.pcolormesh(x_edges, y_edges, data, norm=norm, cmap=palette, shading="flat")
            ax.invert_yaxis()
            ax.tick_params(which="both", length=0)
            ax.set_xticks(range(len(cells)), labels=[f"{n:,}" if d == "gaussian" else
                          ("IHDP" if d == "ihdp" else "Student-t₃") for d, n in cells],
                          fontsize=9.8, color=quiet)
            ax.xaxis.tick_top()
            ax.tick_params(axis="x", pad=4)
            ax.set_yticks(range(len(METHOD_LABELS)), labels=METHOD_LABELS.values(), fontsize=9.8, color=ink)
            ax.tick_params(axis="y", pad=5)
            ax.get_yticklabels()[-1].set_weight("bold")
            ax.set_xticks(np.arange(-0.5, len(cells)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(METHOD_LABELS)), minor=True)
            ax.grid(True, which="minor", color="white", linewidth=1.3)
            ax.axhline(len(METHOD_LABELS) - 1.5, color=ink, lw=0.9)
            if len(cells) > 6:
                ax.axvline(5.5, color=ink, lw=0.8)
            for edge in ax.spines.values():
                edge.set_visible(False)
            for row, col in np.ndindex(values.shape):
                rgb = np.asarray(palette(norm(data[row, col])))[:3]
                lum = np.dot(np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
                             [0.2126, 0.7152, 0.0722])
                foreground = "white" if lum < 0.20 else ink
                ax.text(col, row, fmt(values[row, col]).replace("-", "−"), ha="center", va="center",
                        fontsize=10.4, color=foreground,
                        weight="bold" if row == len(METHOD_LABELS) - 1 else "normal")
            cax = fig.add_axes([0.883, bottom + 0.007, 0.013, panel_height - 0.014])
            cbar = fig.colorbar(matrix, cax=cax, ticks=ticks)
            cbar.solids.set_rasterized(False)
            cbar.ax.set_yticklabels(labels, fontsize=9.25, color=quiet)
            cbar.ax.tick_params(length=1.8, width=0.5, color=rule, pad=2.5)
            cbar.outline.set_edgecolor(rule)
            cbar.outline.set_linewidth(0.5)
    return fig


CATE_METHODS = {
    "raw:intersection": ("Unadjusted", METHODS["v4_raw"][1], "^", -.180),
    "calibrated:intersection": ("Jointly adjusted", METHODS["v4_adjusted"][1], "o", .180),
}
CATE_DATASETS = {
    "bounded_bernoulli": ("Bounded Bernoulli", "Analytic CATE"),
    "probit_sine": ("Probit sine", "Analytic CATE"),
    "csuite": ("CSuite", "Analytic CATE"),
    "csuite_binary": ("CSuite binary", "Analytic CATE"),
    "csuite_backdoor": ("CSuite · Backdoor", "Analytic CATE"),
    "csuite_weak_arrows": ("CSuite · Weak arrows", "Analytic CATE"),
    "csuite_mixed_confounding": ("CSuite · Mixed confounding", "Analytic CATE"),
    "csuite_mixed": ("CSuite · Mixed confounding", "Analytic CATE"),
    "csuite_weak": ("CSuite · Weak arrows", "Analytic CATE"),
    "ihdp": ("IHDP · CSV pilot", "Semi-synthetic CATE"),
    "ihdp_official": ("IHDP", "Semi-synthetic CATE"),
    "acic2016": ("ACIC 2016", "Semi-synthetic CATE"),
    "acic2017": ("ACIC 2017", "Semi-synthetic CATE"),
    "news": ("NEWS", "Semi-synthetic CATE"),
    "twins": ("Twins", "Empirical stratum reference"),
    "twins_strata": ("Twins", "Empirical stratum reference"),
    "income_strata": ("IncomeSCM", "Empirical stratum reference"),
    "incomescm": ("IncomeSCM", "Empirical stratum reference"),
}


def _short_int_collection(values):
    values = sorted(set(values))
    return str(values[0]) if len(values) == 1 else f"{values[0]}–{values[-1]}"


def read_pilot(root, bootstrap):
    """Read actual per-case query predictions and their run manifests."""
    files, metadata = [], {}
    for path in sorted(Path(root).glob(f"*/manifest-B{bootstrap}.json")):
        info = json.loads(path.read_text())
        key = (info["design"], int(info["replicate"]))
        if key in metadata:
            raise ValueError(f"Duplicate case {key}")
        metadata[key] = info
        files.append(path.with_name(f"queries-B{bootstrap}.csv"))
    if not files:
        raise ValueError("No completed CATE cases matched bootstrap count")
    return files, metadata


def summarize_cate(query_paths, metadata=None):
    """Aggregate only paired raw and calibrated rows, using all evaluation rows."""
    metadata = {} if metadata is None else metadata
    points = defaultdict(dict)
    for path in query_paths:
        with Path(path).open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["method"] not in CATE_METHODS:
                    continue
                key = row["dataset"], int(row["replicate"]), int(row["query"])
                method = row["method"]
                if method in points[key]:
                    raise ValueError(f"Duplicate CATE query {key} {method}")
                truth, lo, hi = (float(row[k]) for k in ("truth", "lower", "upper"))
                if not math.isfinite(truth):
                    raise ValueError(f"Nonfinite CATE reference {key}")
                if row.get("truth_arm0") and row.get("truth_arm1"):
                    expected = float(row["truth_arm1"]) - float(row["truth_arm0"])
                    if not math.isclose(truth, expected, rel_tol=1.e-7, abs_tol=1.e-12):
                        raise ValueError(f"Arm-specific reference mismatch {key}")
                finite = math.isfinite(lo) and math.isfinite(hi) and lo <= hi
                whole = lo == -math.inf and hi == math.inf
                covered = lo <= truth <= hi
                for field, value in (("finite", finite), ("whole_line", whole), ("covered", covered)):
                    if row.get(field) not in {None, ""} and bool(int(row[field])) != value:
                        raise ValueError(f"{field} mismatch {key} {method}")
                points[key][method] = (truth, covered, finite, whole, hi - lo if finite else math.nan)
    grouped = defaultdict(list)
    for (name, rep, query), methods in points.items():
        if set(methods) != set(CATE_METHODS):
            raise ValueError(f"Missing v4 comparison on {(name, rep, query)}")
        values = tuple(methods.values())
        if values[0][0] != values[1][0]:
            raise ValueError(f"Unpaired CATE reference on {(name, rep, query)}")
        grouped[name].append((rep, methods))
    if metadata and set(metadata) != {(name, rep) for name, rep, _ in points}:
        raise ValueError("CATE results and case manifest keys differ")
    if not grouped:
        raise ValueError("No paired CATE intersection rows")
    order = {dataset: i for i, dataset in enumerate(CATE_DATASETS)}
    result = []
    for name in sorted(grouped, key=lambda k: (order.get(k, len(order)), k)):
        rows = grouped[name]
        reps = sorted({rep for rep, _ in rows})
        infos = [metadata.get((name, rep), {}) for rep in reps]
        counts = [sum(r == rep for r, _ in rows) for rep in reps]
        for info, count in _zip_equal(infos, counts):
            if info.get("q") is not None and int(info["q"]) != count:
                raise ValueError(f"Held-out row count mismatch for {name}")
        n = [int(info["n"]) for info in infos if info.get("n") is not None]
        label, ref = CATE_DATASETS.get(name, (name.replace("_", " "), "Benchmark reference"))
        label = next((i["display_name"] for i in infos if i.get("display_name")), label)
        kinds = {i["reference_kind"] for i in infos if i.get("reference_kind")}
        if len(kinds) > 1:
            raise ValueError(f"Mixed reference types for {name}")
        ref = next(iter(kinds), ref)
        empirical = name in {"twins", "twins_strata", "incomescm", "income_strata"} or any(
            term in ref.lower() for term in ("empirical", "cohort", "stratum")
        )
        if empirical:
            ref = "Empirical strata"
        metric = {}
        for method in CATE_METHODS:
            scores = np.asarray([row[method][1:4] for _, row in rows], dtype=float)
            metric[method] = dict(_zip_equal(("covered", "finite", "whole"), scores.mean(axis=0)))
        common_width = np.asarray([[row[method][4] for method in CATE_METHODS] for _, row in rows])
        both_finite = np.isfinite(common_width).all(axis=1)
        ratio = math.nan
        if both_finite.any():
            raw, calibrated = common_width[both_finite].mean(axis=0)
            if raw > 0 and calibrated > 0:
                ratio = calibrated / raw
        result.append({"dataset": name, "label": label, "reference": ref, "empirical": empirical,
                       "n": _short_int_collection(n) if n else None,
                       "q": _short_int_collection(counts), "r": len(reps),
                       "metric": metric, "ratio": ratio, "paired_finite": int(both_finite.sum()),
                       "queries": len(rows)})
    return sorted(result, key=lambda row: row["empirical"])


def _pct(value, decimal=False):
    if value == 0:
        return "0%"
    if 0 < value < .001:
        return "<0.1%"
    return f"{100 * value:.1f}%" if decimal else f"{100 * value:.0f}%"


def render_cate_figure(points, *, pilot_label=None):
    """Return a vector-safe Figure, with no export or global data access."""
    if not points:
        raise ValueError("No benchmark points to plot")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        return _render_cate_figure(points, pilot_label)


def _render_cate_figure(points, pilot_label):
    first_empirical = next((i for i, point in enumerate(points) if point["empirical"]), len(points))
    have_known = first_empirical > 0
    have_empirical = first_empirical < len(points)
    gap = .65
    rows = np.arange(len(points), dtype=float)
    if have_empirical and have_known:
        rows[first_empirical:] += gap
    height = .93 + .405 * (rows[-1] + 1)
    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, height), facecolor="white",
        gridspec_kw={"width_ratios": [1.12, .97, 1.22]},
    )
    fig.subplots_adjust(left=.33, right=.984, bottom=.37/height,
                        top=1-.56/height, wspace=.29)
    handles = [
        Line2D([0], [0], ls="none", marker=shape, color=color, mfc="white",
               mew=1.2, ms=6.25, label=label)
        for label, color, shape, _ in CATE_METHODS.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.015, 1-.005/height),
               frameon=False, ncol=2, fontsize=10.7, handletextpad=.4, columnspacing=1.25)
    if pilot_label:
        fig.text(.982, 1-.11/height, pilot_label, va="center", ha="right", fontsize=10, color=MUTED)
    divider = rows[first_empirical] - .5 - gap / 2 if have_known and have_empirical else None
    min_y = -.95
    for ax, title in _zip_equal(axes, ("A  Coverage", "B  Width ratio", "C  Status")):
        ax.set_ylim(rows[-1] + .45, min_y)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=3.5, labelsize=9.85)
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=5.5)
        for current, following in _zip_equal(rows[:-1], rows[1:]):
            is_divider = following - current > 1
            ax.axhline((current + following)/2, color="#8697A0" if is_divider else GRID,
                       lw=.85 if is_divider else .55, zorder=0)
    cover, width, status = axes
    cover.set_xlim(-.03, 1.055)
    cover.set_xticks([0, .5, 1.], ["0%", "50%", "100%"])
    if have_known:
        last_known = divider if divider is not None else rows[-1] + .45
        cover.vlines(.95, min_y, last_known, lw=.8, color="#667785",
                     linestyles=(0, (2, 2)), zorder=1)
    status.set_xlim(0, 1)
    status.set_xticks([])
    for position, label in ((.075, "Finite"), (.53, "Whole line")):
        status.text(position, -.70, label, va="center", color=MUTED, fontsize=9.65)
    left_label = blended_transform_factory(fig.transFigure, cover.transData)
    if have_known:
        cover.text(.022, -.70, "Known CATE", transform=left_label, ha="left",
                   va="center", color=MUTED, weight="bold", fontsize=10.15)
    if have_empirical:
        label_y = divider if divider is not None else -.70
        cover.text(.022, label_y, "Empirical strata", transform=left_label, ha="left",
                   va="center", color=MUTED, weight="bold", fontsize=10.15)
    ratios = np.asarray([point["ratio"] for point in points], dtype=float)
    good = ratios[np.isfinite(ratios)]
    min_ratio = min(good, default=1.)
    max_ratio = max(good, default=1.)
    low = min(.82, min_ratio * .78)
    high = max(2.2, max_ratio * 1.34)
    width.set_xscale("log")
    width.set_xlim(low, high)
    decades = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
    ticks = [value * 10.**decade for decade in decades for value in (1, 2, 5)
             if low < value * 10.**decade < high]
    if len(ticks) > 4:
        ticks = [10.**decade for decade in decades if low < 10.**decade < high]
    if len(ticks) > 4:
        ticks = [ticks[i] for i in np.unique(np.linspace(0, len(ticks)-1, 4, dtype=int))]
    width.xaxis.set_major_locator(FixedLocator(ticks))
    width.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    width.xaxis.set_minor_locator(NullLocator())
    width.axvline(1., color=GRID, lw=1., zorder=1)
    names = tuple(CATE_METHODS)
    for row, point in _zip_equal(rows, points):
        cover.text(.022, row, fill(point["label"], width=25, break_long_words=False),
                   transform=left_label, ha="left", va="center",
                   weight="medium", fontsize=10.35, clip_on=False)
        for method, (_, color, shape, dy) in CATE_METHODS.items():
            metrics = point["metric"][method]
            cover.plot(metrics["covered"], row+dy, marker=shape, ls="none", color=color,
                       ms=6.2, mfc="white", mew=1.15, zorder=3)
            status.plot(.018, row+dy, marker=shape, ls="none", color=color,
                        ms=4.1, mfc="white", mew=.95, clip_on=False)
            status.text(.075, row+dy, _pct(metrics["finite"], True), ha="left", va="center",
                        color=color, fontsize=9.55)
            status.text(.53, row+dy, _pct(metrics["whole"], True), ha="left", va="center",
                        color=color, fontsize=9.55)
        pair = [point["metric"][method]["covered"] for method in names]
        cover.plot(pair, [row+CATE_METHODS[method][3] for method in names], color=GRID, lw=1.25, zorder=2)
        ratio = point["ratio"]
        if math.isfinite(ratio):
            width.plot([1, ratio], [row, row], color="#9DBDCB", lw=1.3, zorder=2)
            width.plot(ratio, row, marker="o", ls="none", color=CATE_METHODS[names[1]][1],
                       ms=5.7, mfc="white", mew=1.1, zorder=3)
            width.text(ratio, row-.12, f"{ratio:.2g}×", ha="center", va="bottom",
                       color=CATE_METHODS[names[1]][1], fontsize=9.55)
        else:
            width.text(.58, row, "—", transform=width.get_yaxis_transform(),
                       ha="center", va="center", color=MUTED, fontsize=11.0)
    return fig


def read_cate_bundle(bundle: Path):
    """Read the query-level release and its case manifest."""
    path = bundle / "cate-results.csv"
    receipt = json.loads((bundle / "benchmark-manifest.json").read_text())
    if receipt["status"] not in {"complete", "pilot"}:
        raise ValueError("The CATE bundle must be complete or explicitly labeled as a pilot")
    pilot = receipt["status"] == "pilot" or receipt.get("pilot") is True
    fingerprints = receipt.get("outputs_sha256", receipt.get("output_sha256", {}))
    if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprints.get(path.name):
        raise ValueError("CATE query results differ from the benchmark manifest")
    cases = receipt["cases"]
    keys = [(case["design"], int(case["replicate"])) for case in cases]
    metadata = dict(_zip_equal(keys, cases))
    if len(metadata) != len(cases):
        raise ValueError("Duplicate CATE case manifest")
    reference_labels = {
        "analytic": "Analytic CATE",
        "benchmark_surface": "Semi-synthetic CATE",
        "empirical_stratum": "Empirical strata",
    }
    datasets = {entry["id"]: entry for entry in receipt.get("datasets", [])}
    for (name, _), case in metadata.items():
        definition = datasets.get(name, {})
        kind = case.get("reference_type", definition.get("reference_type"))
        if kind in reference_labels:
            case.setdefault("reference_kind", reference_labels[kind])
        if definition.get("display_name"):
            case.setdefault("display_name", definition["display_name"])
    mc = receipt.get("mc", receipt.get("gaussian_draws"))
    return [path], metadata, int(receipt["bootstrap"]), int(mc), pilot


PAPER_WIDTH = 6.27
SAMPLE_SIZES = (100, 200, 400, 800, 1600, 3200)
PAPER_INK = "#1A252C"
AXIS = "#576973"
PAPER_GRID = "#DCE4E9"
INTERVAL_FILL = "#D7E9F2"
INTERVAL_EDGE = "#6595AD"
DEBIASED = "#006895"
NON_DEBIASED = "#9B4318"
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.6,
    "axes.labelcolor": PAPER_INK,
    "text.color": PAPER_INK,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
VARIANTS = {
    "debiased": ("Debiased", DEBIASED, "-", "o"),
    "naive": ("Non-debiased", NON_DEBIASED, (0, (4, 2)), "s"),
}


def manuscript_captions(points):
    """Return the captions accompanying the two PDF pages."""
    repeats = int(points["replicates_per_condition"])
    queries = int(points["query_n"])
    synthetic = int(points["synthetic_ribbon"]["eligible_queries"])
    ihdp = int(points["ihdp_ribbon"]["eligible_queries"])
    return {
        "fitted_intervals": (
            "Fitted intervals for the treated-arm conditional causal mean θ(1,x), using the "
            "unadjusted intersection of five divergence-based intervals. "
            f"(A) Synthetic data with Student's t₃ outcome noise. "
            f"Each of {repeats} fits uses 10,000 training observations. "
            "The ribbon and reference curve use archived LOWESS smoothing over the mean fitted "
            f"propensity at the {synthetic} of {queries} fixed evaluation points with finite, "
            "positive-width intervals in every fit. "
            f"(B) IHDP. Each of {repeats} fits uses 500 training observations and five of the 25 "
            f"covariates. At each of {ihdp} fixed evaluation units, the interval averages fitted "
            "endpoints and the dot gives the benchmark-provided treated-arm mean μ₁. "
            "The horizontal coordinate is the out-of-fold estimated propensity."
        ),
        "sample_size": (
            "Unadjusted intersection fits to the treated-arm conditional causal mean in the "
            f"Gaussian-noise design. Each point is a mean over {repeats} paired fits on {queries} "
            "fixed evaluation points. (A) Penalized width equals width × [1 + 10 max(0, 0.95 − coverage)]. "
            "Width averages finite, positive-width intervals. Coverage counts inclusion across the "
            "full evaluation set. (B) Upper-endpoint root mean squared error (RMSE) compares finite "
            "endpoints with the common reference fit from 20,000 training observations using the "
            "true propensity. Estimated propensities in these sample-size experiments receive Gaussian "
            "perturbations with mean and standard deviation n⁻¹/⁴ and are then clipped."
        ),
    }


def ribbon_arrays(ribbon, *, raw=False):
    """Read and verify the plotted coordinates without re-smoothing or dropping rows."""
    prefix = "raw_" if raw else ""
    result = np.asarray([ribbon[prefix + key] for key in ("x", "lower", "upper", "reference")], dtype=float)
    if result.ndim != 2 or result.shape[1] < 2 or not np.isfinite(result).all():
        raise ValueError("The fitted interval arrays must have equal lengths and finite entries")
    x, lower, upper, _ = result
    if np.any((x <= 0) | (x >= 1)) or np.any(np.diff(x) < 0) or np.any(lower >= upper):
        raise ValueError("Estimated propensities must be ordered and intervals must have positive width")
    if raw and len(x) != int(ribbon["eligible_queries"]):
        raise ValueError("An eligible evaluation point is missing")
    return result


def metric_curves(points, metrics):
    """Verify every manuscript sample size and all fit-level averages."""
    curves = points["gaussian_sample_size"]
    repeats = int(points["replicates_per_condition"])
    if set(curves) != set(VARIANTS):
        raise ValueError("Expected debiased and non-debiased series")
    result = {}
    for variant, rows in curves.items():
        if tuple(row["n"] for row in rows) != SAMPLE_SIZES:
            raise ValueError(f"Sample sizes differ from the manuscript for {variant}")
        for metric in metrics:
            if any(int(row[metric]["reps_used"]) != repeats for row in rows):
                raise ValueError(f"Incomplete {metric} replicates for {variant}")
            values = np.asarray([row[metric]["mean"] for row in rows], dtype=float)
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid {metric} means for {variant}")
            result[variant, metric] = values
    return result


def axes_style(ax, label, *, integer=False):
    ax.set_title(label, loc="left", fontsize=12.05, weight="bold", pad=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PAPER_GRID, linewidth=.58)
    ax.tick_params(axis="both", length=0, pad=4.1, labelsize=10.6)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#B1C1C8")
        ax.spines[spine].set_linewidth(.66)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=integer))
    ax.yaxis.set_minor_locator(NullLocator())


def plot_fitted_intervals(points):
    synthetic = points["synthetic_ribbon"]
    sx, sl, su, sr = ribbon_arrays(synthetic)
    sx_raw, *_ = ribbon_arrays(synthetic, raw=True)
    if (sx[0], sx[-1]) != (sx_raw[0], sx_raw[-1]):
        raise ValueError("The synthetic curve must stay on the observed propensity range")
    ix, il, iu, ir = ribbon_arrays(points["ihdp_ribbon"], raw=True)
    query_count = int(points["query_n"])
    if int(synthetic["eligible_queries"]) > query_count or len(ix) != query_count:
        raise ValueError("Unexpected number of eligible evaluation points")
    if min(sx[0], ix[0]) < .045 or max(sx[-1], ix[-1]) > .855:
        raise ValueError("The observed propensity range exceeds the manuscript axes")

    with mpl.rc_context(PLOT_STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 2.82),
                                         sharex=True, facecolor="white")
        fig.subplots_adjust(left=.142, right=.983, bottom=.237, top=.746, wspace=.25)
        axes_style(left, "A  Synthetic", integer=True)
        axes_style(right, "B  IHDP", integer=True)
        left.set_xlim(.045, .855)
        for ax in (left, right):
            ax.xaxis.set_major_locator(FixedLocator([.1, .3, .5, .7]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

        left.fill_between(sx, sl, su, color=INTERVAL_FILL, lw=0)
        left.plot(sx, sl, color=INTERVAL_EDGE, lw=.88)
        left.plot(sx, su, color=INTERVAL_EDGE, lw=.88)
        left.plot(sx, sr, color=PAPER_INK, lw=1.65)
        left.margins(y=.105)

        segments = np.stack([np.column_stack([ix, il]), np.column_stack([ix, iu])], axis=1)
        right.add_collection(LineCollection(segments, colors=INTERVAL_EDGE,
                                            linewidths=.58, alpha=.47))
        right.scatter(ix, ir, s=7.8, c=PAPER_INK, alpha=.87, linewidths=0, zorder=3)
        limits = [min(il.min(), ir.min()), max(iu.max(), ir.max())]
        margin = .1 * (limits[1]-limits[0])
        right.set_ylim(limits[0]-margin, limits[1]+margin)
        fig.supxlabel("Estimated propensity score", fontsize=11.5, x=.559, y=.031)
        fig.supylabel("Conditional causal mean", fontsize=11.5, x=.02, y=.525)
        handles = [
            Patch(facecolor=INTERVAL_FILL, edgecolor=INTERVAL_EDGE, lw=.7, label="Fitted interval"),
            Line2D([], [], color=PAPER_INK, lw=1.55, marker="o", ms=4.1, label="Reference mean"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .98),
                   frameon=False, ncol=2, fontsize=10.8, handlelength=2.25, columnspacing=1.65)
    return fig


def plot_sample_size(points):
    metrics = ("penalized_width", "rmse")
    series = metric_curves(points, metrics)
    with mpl.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 2.82), sharex=True, facecolor="white")
        fig.subplots_adjust(left=.07, right=.973, bottom=.237, top=.746, wspace=.25)
        titles = ("A  Penalized width", "B  Upper-endpoint RMSE")
        for ax, metric, title in _zip_equal(axes, metrics, titles):
            axes_style(ax, title)
            ax.set_xscale("log", base=2)
            ax.set_xlim(SAMPLE_SIZES[0] / 1.15, SAMPLE_SIZES[-1] * 1.14)
            ax.set_xticks(SAMPLE_SIZES, [f"{n:,}" for n in SAMPLE_SIZES])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.margins(y=.13)
            for variant, (label, color, style, marker) in VARIANTS.items():
                ax.plot(SAMPLE_SIZES, series[variant, metric], label=label,
                        color=color, linestyle=style, lw=1.72, marker=marker, ms=5.6,
                        mfc="white", mec=color, mew=1.12)
        fig.legend(handles=axes[0].lines, loc="upper center", bbox_to_anchor=(.50, .98),
                   frameon=False, ncol=2, fontsize=10.8, handlelength=2.35, columnspacing=1.65)
        fig.supxlabel("Sample size", fontsize=11.5, x=.53, y=.031)
    return fig


def read_paper_points(path):
    receipt = json.loads(Path(path).read_text())
    points = receipt.get("paper_figures", receipt)
    if points["status"] not in {"paper-preview", "complete"}:
        raise ValueError("The paper figure inputs are unavailable")
    if (points["replicates_per_condition"], points["query_n"]) != (25, 200):
        raise ValueError("Expected 25 replicates and 200 fixed evaluation points")
    if points["status"] == "complete":
        oracle = points["provenance"]["oracle"]
        if (oracle["oracle_n"], oracle["query_n"]) != (20_000, 200):
            raise ValueError("The RMSE reference differs from the archived protocol")
    return points


def render_paper_figures(points, outdir, *, preview=False):
    """Export the paper PDF and PNG pages. Preview can show only the fitted page."""
    complete = points["status"] == "complete"
    if not complete and not preview:
        raise ValueError("The paper release needs a complete archived RMSE replay")
    figures = {"manuscript-fitted-intervals": plot_fitted_intervals(points)}
    if complete:
        figures["manuscript-sample-size"] = plot_sample_size(points)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    filename = "ITBound-v4-figures.pdf" if complete else "paper-fitted-intervals-preview.pdf"
    with mpl.rc_context(PLOT_STYLE), PdfPages(
        outdir / filename, metadata={"Title": "ITBound paper figures", "CreationDate": None}
    ) as pdf:
        for stem, fig in figures.items():
            pdf.savefig(fig, facecolor="white")
            fig.savefig(outdir / f"{stem}.png", dpi=360, facecolor="white")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-dir", type=Path,
                        help="Directory containing the original paired benchmark results")
    cate_input = parser.add_mutually_exclusive_group(required=True)
    cate_input.add_argument("--cate-dir", type=Path,
                            help="Directory containing the completed CATE benchmark release")
    cate_input.add_argument("--pilot-root", type=Path,
                            help="Checkpoint directory for an explicitly labeled pilot preview")
    cate_input.add_argument("--paired-only", action="store_true",
                            help="Render the two original-benchmark figures")
    cate_input.add_argument("--paper-points", type=Path,
                            help="Paper figure record or benchmark manifest containing paper_figures")
    parser.add_argument("--paper-preview", action="store_true",
                        help="Allow a scratch-only page without RMSE")
    parser.add_argument("--cate-only", action="store_true",
                        help="Write only the separate CATE PNG")
    parser.add_argument("--bootstrap", type=int, default=5,
                        help="Bootstrap count to select from pilot checkpoints")
    parser.add_argument("--mc", type=int, default=4096, help="Gaussian draws in the pilot run")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if args.paper_preview and not args.paper_points:
        parser.error("--paper-preview requires --paper-points")
    if args.cate_only and not (args.cate_dir or args.pilot_root):
        parser.error("--cate-only requires --cate-dir or --pilot-root")
    if args.paper_points:
        render_paper_figures(read_paper_points(args.paper_points), args.outdir,
                             preview=args.paper_preview)
        return
    if args.cate_only:
        figures = {}
    else:
        if not args.paired_dir:
            parser.error("--paired-dir is required for paired diagnostic figures")
        figures = {
            "paired-coverage": plot_intersection_tradeoffs(load_intersection_tradeoffs(args.paired_dir)),
            "divergence-diagnostics": plot_divergence_diagnostics(
                args.paired_dir / "summary.csv", args.paired_dir / "run_manifest.json"),
        }
    if not args.paired_only:
        if args.pilot_root:
            query_paths, metadata = read_pilot(args.pilot_root, args.bootstrap)
            bootstrap, mc, pilot = args.bootstrap, args.mc, True
        else:
            query_paths, metadata, bootstrap, mc, pilot = read_cate_bundle(args.cate_dir)
        for case in metadata.values():
            if int(case.get("bootstrap", bootstrap)) != bootstrap or int(case.get("mc", mc)) != mc:
                raise ValueError("Calibration settings differ from a case manifest")
        points = summarize_cate(query_paths, metadata)
        figures["cate-validation"] = render_cate_figure(
            points, pilot_label=f"Pilot · B={bootstrap}" if pilot else None)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.cate_only:
        fig = figures["cate-validation"]
        fig.savefig(args.outdir / "cate-validation.png", dpi=360, facecolor="white")
        plt.close(fig)
        return
    with mpl.rc_context({"pdf.fonttype": 42}), PdfPages(
        args.outdir / "ITBound-v4-figures.pdf",
        metadata={"Title": "ITBound v4 experimental figures", "CreationDate": None},
    ) as pdf:
        for stem, fig in figures.items():
            pdf.savefig(fig, facecolor="white")
            fig.savefig(args.outdir / f"{stem}.png", dpi=360, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
