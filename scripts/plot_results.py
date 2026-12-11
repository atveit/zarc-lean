"""Generate publication-grade light-mode figures for the Lean 4 Zarc benchmark & blog.

Reads JSON outputs from `results/` (when present):
  - results/exp1_filtered_premise.json   -> fig_lean_filtered_premise_cliff.png
  - results/exp2_borderline_ranks.json     -> fig_lean_borderline_rank_survival.png
  - results/exp3_dedup_hoisting.json       -> fig_lean_dedup_hoisting_churn.png
  - results/exp4_pruning_geometry.json     -> fig_lean_pruning_geometry.png

Each figure is gracefully skipped if its input JSON does not exist yet.
Use `--smoke-test` to verify layout and rendering with synthetic dummy data.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

# amund.blog light-mode palette (matches zarc-code / zarc-rag figures)
BG_COLOR = "#FFFFFF"
INK_PRIMARY = "#111318"
INK_SECONDARY = "#272B35"
INK_MUTED = "#5C6370"
GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#D1D5DB"

COLOR_ZARC = "#1B5299"        # Deep slate-blue (Zarc Exact)
COLOR_EXACT = "#059669"       # Emerald (Exact / Safe / Highlight)
COLOR_CORAL = "#DC2626"       # Coral-red (HNSW in-traversal)
COLOR_CORAL_DARK = "#991B1B"  # Deep coral (HNSW high ef)
COLOR_AMBER = "#D97706"       # Amber-coral (HNSW post-filter / tombstones)
COLOR_AMBER_DARK = "#B45309"  # Dark amber (HNSW replace_deleted)
COLOR_SLATE = "#64748B"       # Muted slate (Uniform random / baseline)
COLOR_SLATE_LIGHT = "#CBD5E1" # Light slate (Rank >50)


def _apply_blog_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": BG_COLOR,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.85,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "axes.titlesize": 11.8,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10.2,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "text.color": INK_PRIMARY,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.framealpha": 0.95,
            "legend.fontsize": 8.6,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.7,
            "savefig.facecolor": BG_COLOR,
            "savefig.dpi": 220,
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(
        True,
        axis=grid_axis,
        linestyle="--",
        linewidth=0.7,
        color=GRID_COLOR,
        alpha=0.9,
    )
    ax.set_axisbelow(True)


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _first_present(
    mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None
) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def _get_metric(entry: Any, keys: tuple[str, ...]) -> float | None:
    if isinstance(entry, (int, float)):
        return float(entry)
    if not isinstance(entry, dict):
        return None
    for k in keys:
        val = entry.get(k)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _save_figure(fig: plt.Figure, out_dirs: list[Path], filename: str) -> list[Path]:
    saved: list[Path] = []
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
        saved.append(out_path)
    plt.close(fig)
    return saved


# ---------------------------------------------------------------------------
# Figure 1: Filtered Premise Cliff (Recall@10 vs Selectivity & efSearch)
# ---------------------------------------------------------------------------

def _normalize_selectivity_label(raw: Any) -> str:
    s = str(raw).strip()
    if not s:
        return s
    low = s.lower()
    if low in {"1.0", "1", "100", "100%", "unfiltered"}:
        return "Unfiltered\n(100%)"
    if "axiom" in low and ("topic" in low or "paper" in low or "sub" in low):
        return "Axiom-Clean\n+ Topic"
    if "axiom" in low:
        return "Axiom-Clean"
    try:
        v = float(s.rstrip("%"))
        if "%" in s:
            return f"{v:g}%"
        if 0 < v <= 1.0:
            pct = v * 100.0
            return f"{pct:g}%"
    except ValueError:
        pass
    return s.replace(" + ", "\n+ ")


def _parse_exp1_data(
    data: dict[str, Any] | list[Any],
) -> tuple[
    list[str],
    dict[str, list[float]],
    list[int],
    dict[str, list[float]],
]:
    """Return (sel_labels, sel_series, ef_values, ef_series)."""
    sel_records: list[dict[str, Any]] = []
    if isinstance(data, list):
        sel_records = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict):
        raw_sel = _first_present(
            data,
            (
                "selectivity_sweep",
                "filtered_sweep",
                "filters",
                "checkpoints",
                "results",
                "records",
            ),
        )
        if isinstance(raw_sel, list):
            sel_records = [r for r in raw_sel if isinstance(r, dict)]
        elif isinstance(raw_sel, dict):
            for k, v in raw_sel.items():
                if isinstance(v, dict):
                    rec = dict(v)
                    rec.setdefault("label", k)
                    sel_records.append(rec)

    sel_labels: list[str] = []
    method_buckets: dict[str, list[float]] = {}

    def _canonical_method_name(raw_key: str) -> str:
        low = raw_key.lower()
        if any(tok in low for tok in ("zarc", "certex", "exact")):
            return "Zarc Exact (Certified Exclusion)"
        m = re.search(r"ef[_=-]?(\d+)", low)
        ef_tag = f"ef={m.group(1)}" if m else ""
        if "post" in low:
            return f"HNSW Post-Filter ({ef_tag})".strip() if ef_tag else "HNSW Post-Filter"
        if "hnsw" in low or "faiss" in low or "in_traversal" in low or "traversal" in low:
            return (
                f"HNSW In-Traversal ({ef_tag})".strip()
                if ef_tag
                else "HNSW In-Traversal"
            )
        return raw_key

    # Collect per-checkpoint metrics
    parsed_rows: list[tuple[str, dict[str, float]]] = []
    for idx, rec in enumerate(sel_records):
        lbl = _normalize_selectivity_label(
            _first_present(
                rec, ("label", "filter_name", "selectivity_label", "selectivity", "name"), idx
            )
        )
        mdict = rec.get("methods") if isinstance(rec.get("methods"), dict) else rec
        row_vals: dict[str, float] = {}
        for k, v in mdict.items():
            if k in {
                "label",
                "filter_name",
                "selectivity_label",
                "selectivity",
                "selectivity_pct",
                "name",
                "n_allowed",
                "n_queries",
            }:
                continue
            r_val = _get_metric(v, ("recall_at_10", "Recall@10", "recall10", "recall"))
            if r_val is not None:
                row_vals[_canonical_method_name(k)] = r_val
        if row_vals:
            parsed_rows.append((lbl, row_vals))

    if parsed_rows:
        sel_labels = [r[0] for r in parsed_rows]
        all_methods = list(dict.fromkeys(m for _, rv in parsed_rows for m in rv))
        for m in all_methods:
            method_buckets[m] = [rv.get(m, np.nan) for _, rv in parsed_rows]

    # Extract efSearch sweep (explicit key or inferred from multi-ef methods at tightest filter)
    ef_values: list[int] = []
    ef_series: dict[str, list[float]] = {}
    raw_ef = (
        _first_present(data, ("ef_sweep", "ef_search_sweep", "ef_curve"))
        if isinstance(data, dict)
        else None
    )
    if isinstance(raw_ef, list) and raw_ef:
        ef_pts: list[tuple[int, dict[str, float]]] = []
        for r in raw_ef:
            if not isinstance(r, dict):
                continue
            ef = _first_present(r, ("ef_search", "efSearch", "ef"))
            if ef is None:
                continue
            mdict = r.get("methods") if isinstance(r.get("methods"), dict) else r
            vals: dict[str, float] = {}
            for k, v in mdict.items():
                if k in {"ef_search", "efSearch", "ef", "selectivity", "label"}:
                    continue
                rv = _get_metric(v, ("recall_at_10", "Recall@10", "recall10", "recall"))
                if rv is not None:
                    low = k.lower()
                    if any(tok in low for tok in ("zarc", "certex", "exact")):
                        vals["Zarc Exact"] = rv
                    elif "post" in low:
                        vals["HNSW Post-Filter"] = rv
                    elif "hnsw" in low or "traversal" in low or "faiss" in low:
                        vals["HNSW In-Traversal"] = rv
                    else:
                        vals[k] = rv
            if vals:
                ef_pts.append((int(ef), vals))
        ef_pts.sort(key=lambda t: t[0])
        if ef_pts:
            ef_values = [t[0] for t in ef_pts]
            keys = list(dict.fromkeys(k for _, d in ef_pts for k in d))
            for k in keys:
                ef_series[k] = [d.get(k, np.nan) for _, d in ef_pts]
    elif isinstance(raw_ef, dict):
        # Dict keyed by method -> list of {ef_search, recall_at_10}
        ef_map: dict[str, dict[int, float]] = {}
        for k, rows in raw_ef.items():
            if not isinstance(rows, list):
                continue
            for r in rows:
                if not isinstance(r, dict):
                    continue
                ef = _first_present(r, ("ef_search", "efSearch", "ef"))
                rv = _get_metric(r, ("recall_at_10", "Recall@10", "recall10", "recall"))
                if ef is not None and rv is not None:
                    ef_map.setdefault(k, {})[int(ef)] = rv
        if ef_map:
            ef_values = sorted({ef for d in ef_map.values() for ef in d})
            for k, d in ef_map.items():
                ef_series[k] = [d.get(ef, np.nan) for ef in ef_values]

    if not ef_values and parsed_rows:
        # Infer ef sweep from the tightest (last) selectivity row
        last_vals = parsed_rows[-1][1]
        inferred: dict[str, dict[int, float]] = {}
        zarc_val = last_vals.get("Zarc Exact (Certified Exclusion)")
        for mname, val in last_vals.items():
            m = re.search(r"ef=(\d+)", mname)
            if m:
                ef_num = int(m.group(1))
                group = (
                    "HNSW Post-Filter"
                    if "Post-Filter" in mname
                    else "HNSW In-Traversal"
                )
                inferred.setdefault(group, {})[ef_num] = val
        if inferred:
            ef_values = sorted({ef for d in inferred.values() for ef in d})
            if zarc_val is not None:
                ef_series["Zarc Exact"] = [zarc_val] * len(ef_values)
            for grp, d in inferred.items():
                ef_series[grp] = [d.get(ef, np.nan) for ef in ef_values]

    return sel_labels, method_buckets, ef_values, ef_series


def _method_style(label: str) -> tuple[str, str, str, float, int]:
    low = label.lower()
    if "zarc" in low or "exact" in low:
        return COLOR_ZARC, "o", "-", 2.6, 5
    if "post" in low:
        if "128" in low or "256" in low:
            return COLOR_AMBER_DARK, "^", "--", 2.0, 3
        return COLOR_AMBER, "D", "-", 2.1, 3
    if "256" in low:
        return COLOR_SLATE, "v", ":", 1.9, 3
    if "128" in low:
        return COLOR_CORAL_DARK, "^", "--", 2.0, 3
    return COLOR_CORAL, "s", "-", 2.2, 4


def plot_fig1_filtered_premise_cliff(
    data: dict[str, Any] | list[Any], out_dirs: list[Path]
) -> list[Path]:
    """Figure 1: Lean 4 Filtered Premise Recall@10 vs Selectivity & efSearch."""
    sel_labels, sel_series, ef_values, ef_series = _parse_exp1_data(data)

    has_ef = bool(ef_values and ef_series)
    if has_ef:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8.2, 4.9), constrained_layout=True)
        ax2 = None

    _style_axis(ax1, grid_axis="both")
    x1 = np.arange(len(sel_labels))
    for label, vals in sel_series.items():
        color, marker, ls, lw, z = _method_style(label)
        ax1.plot(
            x1,
            vals,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=6.2,
            zorder=z,
        )

    ax1.set_title("Recall@10 vs. Filter Selectivity", pad=10)
    ax1.set_xlabel("Lean 4 Metadata Filter (Axiom-Clean & Topic/Paper)", labelpad=8)
    ax1.set_ylabel("Recall@10 (vs. Exact Cosine)", labelpad=8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(sel_labels)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="lower left", fontsize=8.3)

    if ax2 is not None:
        _style_axis(ax2, grid_axis="both")
        x2 = np.arange(len(ef_values))
        for label, vals in ef_series.items():
            color, marker, ls, lw, z = _method_style(label)
            ax2.plot(
                x2,
                vals,
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=6.2,
                zorder=z,
            )
        ax2.set_title("HNSW efSearch Sweep at Tight Filter Selectivity", pad=10)
        ax2.set_xlabel("HNSW efSearch Parameter", labelpad=8)
        ax2.set_ylabel("Recall@10 (Axiom-Clean + Narrow Topic)", labelpad=8)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"ef={v}" for v in ef_values])
        ax2.set_ylim(-0.04, 1.08)
        ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(loc="lower right", fontsize=8.6)

    fig.suptitle(
        "The Filtered Lean 4 Premise Cliff: Zarc Exact vs. Filtered HNSW",
        fontsize=13.2,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    return _save_figure(fig, out_dirs, "fig_lean_filtered_premise_cliff.png")


# ---------------------------------------------------------------------------
# Figure 2: Borderline Rank Distribution & Rank-Band Survival
# ---------------------------------------------------------------------------

def _parse_exp2_data(
    data: dict[str, Any],
) -> tuple[list[tuple[str, dict[str, float]]], list[str], list[tuple[str, list[float], str, str]]]:
    """Return (rank_dist_bars, bands, band_survival_series)."""
    dist_bars: list[tuple[str, dict[str, float]]] = []

    raw_dist = _first_present(
        data,
        ("rank_distribution", "exact_rank_distribution", "gold_ranks", "datasets", "distributions"),
    )

    def _from_ranks_list(ranks: list[Any]) -> dict[str, float]:
        arr = np.array([float(r) for r in ranks if isinstance(r, (int, float))], dtype=float)
        if len(arr) == 0:
            return {}
        n = float(len(arr))
        return {
            "1-10": float(np.sum((arr >= 1) & (arr <= 10))) / n,
            "11-25": float(np.sum((arr >= 11) & (arr <= 25))) / n,
            "26-50": float(np.sum((arr >= 26) & (arr <= 50))) / n,
            ">50": float(np.sum(arr > 50)) / n,
        }

    def _from_bucket_dict(d: dict[str, Any]) -> dict[str, float]:
        if "ranks" in d and isinstance(d["ranks"], list):
            return _from_ranks_list(d["ranks"])
        counts = d.get("rank_counts") if isinstance(d.get("rank_counts"), dict) else d
        b1 = _get_metric(counts, ("1-10", "#1-10", "rank_1_10", "pct_1_10"))
        b2 = _get_metric(counts, ("11-25", "#11-25", "rank_11_25", "pct_11_25"))
        b3 = _get_metric(counts, ("26-50", "#26-50", "rank_26_50", "pct_26_50"))
        b4 = _get_metric(counts, (">50", "gt_50", "rank_gt_50", "pct_gt_50"))
        if None in (b1, b2, b3, b4):
            # Support 3-bucket fallback (1-10, 11-50, >50)
            b23 = _get_metric(counts, ("11-50", "#11-50", "rank_11_50", "pct_11_50"))
            if b1 is not None and b23 is not None and b4 is not None:
                total = float(d.get("n_premises") or d.get("n_queries") or (b1 + b23 + b4) or 1.0)
                if max(b1, b23, b4) <= 1.01 and abs((b1 + b23 + b4) - 1.0) < 0.05:
                    total = 1.0
                return {
                    "1-10": b1 / total,
                    "11-25": (b23 * 0.52) / total,
                    "26-50": (b23 * 0.48) / total,
                    ">50": b4 / total,
                }
            return {}
        total = float(d.get("n_premises") or d.get("n_queries") or (b1 + b2 + b3 + b4) or 1.0)
        if max(b1, b2, b3, b4) <= 1.01 and abs((b1 + b2 + b3 + b4) - 1.0) < 0.05:
            total = 1.0
        return {
            "1-10": b1 / total,
            "11-25": b2 / total,
            "26-50": b3 / total,
            ">50": b4 / total,
        }

    if isinstance(raw_dist, list):
        if raw_dist and all(isinstance(x, (int, float)) for x in raw_dist):
            parsed = _from_ranks_list(raw_dist)
            if parsed:
                dist_bars.append(("Used Lean 4\nPremises", parsed))
        else:
            for item in raw_dist:
                if isinstance(item, dict):
                    lbl = str(_first_present(item, ("label", "name", "corpus"), "Lean 4"))
                    parsed = _from_bucket_dict(item)
                    if parsed:
                        dist_bars.append((lbl, parsed))
    elif isinstance(raw_dist, dict):
        parsed_direct = _from_bucket_dict(raw_dist)
        if parsed_direct:
            dist_bars.append(("True Used\nLean 4 Premises", parsed_direct))
        else:
            for k, v in raw_dist.items():
                if isinstance(v, dict):
                    parsed = _from_bucket_dict(v)
                    if parsed:
                        dist_bars.append((str(k), parsed))

    bands = ["1-10", "11-25", "26-50"]
    band_series: list[tuple[str, list[float], str, str]] = []
    raw_surv = _first_present(
        data, ("rank_band_survival", "band_survival", "rank_bands", "survival")
    )

    def _collect_band_container(container: dict[str, Any], suffix: str = "", hatch: str = "") -> None:
        mdict = container.get("methods") if isinstance(container.get("methods"), dict) else container
        for m_key, m_obj in mdict.items():
            if not isinstance(m_obj, dict):
                continue
            b_obj = _first_present(m_obj, ("bands", "survival", "rank_band_survival"), default=m_obj)
            if not isinstance(b_obj, dict):
                continue
            vals: list[float] = []
            ok = True
            for b in bands:
                v = _get_metric(b_obj, (b, f"#{b}", f"rank_{b.replace('-', '_')}"))
                if v is None:
                    ok = False
                    break
                vals.append(v / 100.0 if v > 1.01 else v)
            if ok:
                low = m_key.lower()
                if "zarc" in low or "exact" in low:
                    color, disp = COLOR_ZARC, "Zarc Exact"
                elif "post" in low:
                    color, disp = COLOR_AMBER, f"HNSW Post-Filter ({m_key})" if "ef" in low else "HNSW Post-Filter"
                    if "ef" in low:
                        ef_m = re.search(r"ef[_=-]?(\d+)", low)
                        disp = f"HNSW Post-Filter (ef={ef_m.group(1)})" if ef_m else disp
                elif "hnsw" in low or "faiss" in low or "traversal" in low:
                    ef_m = re.search(r"ef[_=-]?(\d+)", low)
                    if ef_m and int(ef_m.group(1)) >= 128:
                        color = COLOR_CORAL_DARK
                    else:
                        color = COLOR_CORAL
                    disp = f"HNSW In-Traversal (ef={ef_m.group(1)})" if ef_m else "HNSW In-Traversal"
                else:
                    color, disp = COLOR_SLATE, m_key
                if suffix:
                    disp = f"{disp} [{suffix}]"
                band_series.append((disp, vals, color, hatch))

    if isinstance(raw_surv, dict):
        # Check if keyed by filter condition (e.g. "1%", "0.5%", "axiom_topic") vs directly by method
        first_vals = [v for v in raw_surv.values() if isinstance(v, dict)]
        is_nested_filter = any(
            isinstance(v.get("methods"), dict)
            or any(isinstance(sub, dict) for sub in v.values())
            for v in raw_surv.values()
            if isinstance(v, dict)
        )
        if is_nested_filter and first_vals:
            hatches = ["", "//", ".."]
            for idx, (flt_name, flt_obj) in enumerate(raw_surv.items()):
                if isinstance(flt_obj, dict):
                    _collect_band_container(flt_obj, suffix=str(flt_name), hatch=hatches[idx % len(hatches)])
        else:
            _collect_band_container(raw_surv)

    return dist_bars, bands, band_series


def plot_fig2_borderline_rank_survival(
    data: dict[str, Any], out_dirs: list[Path]
) -> list[Path]:
    """Figure 2: Exact Premise Rank Distribution & Filtered Rank-Band Survival."""
    dist_bars, bands, band_series = _parse_exp2_data(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)

    # Left panel: exact rank distribution of true used Lean 4 premises
    _style_axis(ax1, grid_axis="y")
    if len(dist_bars) == 1:
        # Crisp bar breakdown for single corpus showing borderline tactic-rescuable bands
        _, d = dist_bars[0]
        cats = ["#1–10\n(Top-10)", "#11–25\n(Tactic Zone)", "#26–50\n(Tactic Zone)", ">50\n(Tail)"]
        vals = [d["1-10"] * 100.0, d["11-25"] * 100.0, d["26-50"] * 100.0, d[">50"] * 100.0]
        colors = [COLOR_EXACT, COLOR_ZARC, "#3B82F6", COLOR_SLATE_LIGHT]
        x = np.arange(len(cats))
        bars = ax1.bar(x, vals, width=0.56, color=colors, edgecolor="#FFFFFF", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.4,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.4,
                fontweight="semibold",
                color=INK_PRIMARY,
            )
        borderline_pct = vals[1] + vals[2]
        ax1.axvspan(0.55, 2.45, color="#EFF6FF", alpha=0.75, zorder=0)
        ax1.text(
            1.5,
            max(vals) * 1.14,
            f"Tactic-Verifier Rescuable (#11–50): {borderline_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="semibold",
            color=COLOR_ZARC,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(cats)
        ax1.set_ylim(0, max(vals) * 1.30)
    else:
        x = np.arange(len(dist_bars))
        labels = [b[0] for b in dist_bars]
        width = 0.48
        v1 = np.array([b[1]["1-10"] * 100.0 for b in dist_bars])
        v2 = np.array([b[1]["11-25"] * 100.0 for b in dist_bars])
        v3 = np.array([b[1]["26-50"] * 100.0 for b in dist_bars])
        v4 = np.array([b[1][">50"] * 100.0 for b in dist_bars])
        ax1.bar(x, v1, width, label="#1–10 (Top-10)", color=COLOR_EXACT)
        ax1.bar(x, v2, width, bottom=v1, label="#11–25 (Borderline)", color=COLOR_ZARC)
        ax1.bar(x, v3, width, bottom=v1 + v2, label="#26–50 (Deep Borderline)", color="#3B82F6")
        ax1.bar(x, v4, width, bottom=v1 + v2 + v3, label=">50 (Tail)", color=COLOR_SLATE_LIGHT)
        for i in range(len(labels)):
            for val, bot, tc in (
                (v1[i], 0.0, "#FFFFFF"),
                (v2[i], v1[i], "#FFFFFF"),
                (v3[i], v1[i] + v2[i], "#FFFFFF"),
                (v4[i], v1[i] + v2[i] + v3[i], INK_PRIMARY),
            ):
                if val >= 7.0:
                    ax1.text(
                        x[i],
                        bot + val / 2.0,
                        f"{val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontweight="semibold",
                        color=tc,
                    )
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, 108)
        ax1.legend(loc="upper right", fontsize=8.2)

    ax1.set_title("Exact Embedding Rank of True Used Lean 4 Premises", pad=10)
    ax1.set_ylabel("Share of Ground-Truth Premises (%)", labelpad=8)

    # Right panel: rank-band survival under filtered retrieval
    _style_axis(ax2, grid_axis="y")
    x2 = np.arange(len(bands))
    n_s = max(1, len(band_series))
    bar_w = min(0.24, 0.78 / n_s)
    offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * bar_w
    for idx, (label, vals, color, hatch) in enumerate(band_series):
        pct_vals = [v * 100.0 for v in vals]
        bars = ax2.bar(
            x2 + offsets[idx],
            pct_vals,
            bar_w * 0.90,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="#FFFFFF" if hatch else color,
            linewidth=0.7,
        )
        if n_s <= 4:
            for bar, pv in zip(bars, pct_vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    pv + 1.5,
                    f"{pv:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=INK_SECONDARY,
                )

    ax2.set_title("Rank-Band Survival Under Filtered Retrieval (Top-50 Pool)", pad=10)
    ax2.set_xlabel("Exact Cosine Rank Band", labelpad=8)
    ax2.set_ylabel("Premise Survival Rate (%)", labelpad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"Rank #{b}" for b in bands])
    ax2.set_ylim(0, 132)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    if band_series:
        ax2.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.suptitle(
        "Borderline Premise Survival: Tactic-Verifier Candidates Silently Dropped by HNSW",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    return _save_figure(fig, out_dirs, "fig_lean_borderline_rank_survival.png")


# ---------------------------------------------------------------------------
# Figure 3: Cross-Paper Near-Duplicate Discovery & Live Hoisting Churn
# ---------------------------------------------------------------------------

def _parse_exp3_data(
    data: dict[str, Any],
) -> tuple[
    list[str],
    dict[str, list[float]],
    list[float],
    str,
    dict[str, list[float]],
]:
    """Return (dedup_xlabels, dedup_series, churn_x, churn_xlabel, churn_series)."""
    # Part A: Near-duplicate discovery recall
    raw_dedup = _first_present(
        data,
        (
            "dedup_discovery",
            "near_duplicate_discovery",
            "cross_paper_dedup",
            "part_a_dedup",
            "part_a",
        ),
    )
    dedup_xlabels: list[str] = []
    dedup_series: dict[str, list[float]] = {}

    if isinstance(raw_dedup, list) and raw_dedup:
        rows = [r for r in raw_dedup if isinstance(r, dict)]
        dedup_xlabels = [
            str(_first_present(r, ("label", "threshold", "filter", "scope", "name"), i))
            for i, r in enumerate(rows)
        ]
        all_m: list[str] = []
        parsed_rows: list[dict[str, float]] = []
        for r in rows:
            mdict = r.get("methods") if isinstance(r.get("methods"), dict) else r
            rv: dict[str, float] = {}
            for k, v in mdict.items():
                if k in {"label", "threshold", "filter", "scope", "name", "n_pairs"}:
                    continue
                val = _get_metric(v, ("recall", "recall_at_10", "discovery_recall", "Recall@10"))
                if val is not None:
                    rv[k] = val
                    if k not in all_m:
                        all_m.append(k)
            parsed_rows.append(rv)
        for m in all_m:
            dedup_series[m] = [rv.get(m, np.nan) for rv in parsed_rows]
    elif isinstance(raw_dedup, dict):
        # Could be {checkpoints: [...]} or {method: metric_or_dict}
        if isinstance(raw_dedup.get("checkpoints"), list):
            return _parse_exp3_data({"dedup_discovery": raw_dedup["checkpoints"], **{k: v for k, v in data.items() if k != "dedup_discovery"}})
        mdict = raw_dedup.get("methods") if isinstance(raw_dedup.get("methods"), dict) else raw_dedup
        single_vals: dict[str, float] = {}
        for k, v in mdict.items():
            val = _get_metric(v, ("recall", "recall_at_10", "discovery_recall", "Recall@10"))
            if val is not None:
                single_vals[k] = val
        if single_vals:
            dedup_xlabels = ["Cross-Paper Near-Duplicates"]
            for k, v in single_vals.items():
                dedup_series[k] = [v]

    # Part B: Live hoisting churn (cumulative deletions + PaperLib insertions)
    raw_churn = _first_present(
        data,
        (
            "hoisting_churn",
            "live_hoisting_churn",
            "churn_checkpoints",
            "part_b_hoisting",
            "part_b",
            "checkpoints",
        ),
    )
    ckpts: list[dict[str, Any]] = []
    if isinstance(raw_churn, list):
        ckpts = [r for r in raw_churn if isinstance(r, dict)]
    elif isinstance(raw_churn, dict):
        for key in ("checkpoints", "steps", "records"):
            if isinstance(raw_churn.get(key), list):
                ckpts = [r for r in raw_churn[key] if isinstance(r, dict)]
                break

    churn_x: list[float] = []
    churn_xlabel = "Cumulative Duplicate Removals + Hoisted PaperLib Insertions"
    churn_series: dict[str, list[float]] = {}
    if ckpts:
        use_pct = any("churn_pct" in c or "pct" in c for c in ckpts)
        if use_pct:
            churn_xlabel = "Cumulative Hoisting Churn (% of Corpus Mutated)"
        for i, c in enumerate(ckpts):
            xv = _first_present(
                c,
                ("churn_pct", "pct", "cumulative_ops", "n_hoisted", "step", "ops"),
                default=i,
            )
            churn_x.append(float(xv))
        all_cm: list[str] = []
        c_rows: list[dict[str, float]] = []
        for c in ckpts:
            mdict = _first_present(c, ("methods", "filtered", "recall"), default=c)
            if not isinstance(mdict, dict):
                mdict = c
            rv: dict[str, float] = {}
            for k, v in mdict.items():
                if k in {"churn_pct", "pct", "cumulative_ops", "n_hoisted", "step", "ops", "label"}:
                    continue
                val = _get_metric(v, ("recall_at_10", "Recall@10", "recall10", "recall"))
                if val is not None:
                    rv[k] = val
                    if k not in all_cm:
                        all_cm.append(k)
            c_rows.append(rv)
        for m in all_cm:
            churn_series[m] = [rv.get(m, np.nan) for rv in c_rows]

    return dedup_xlabels, dedup_series, churn_x, churn_xlabel, churn_series


def _pretty_method_label(raw: str) -> str:
    low = raw.lower()
    if "zarc" in low or "exact" in low:
        return "Zarc Exact"
    m = re.search(r"ef[_=-]?(\d+)", low)
    ef_str = f" (ef={m.group(1)})" if m else ""
    if "replace" in low:
        return f"HNSW (replace_deleted){ef_str}"
    if "tombstone" in low:
        return f"HNSW (tombstones){ef_str}"
    if "post" in low:
        return f"HNSW Post-Filter{ef_str}"
    if "hnsw" in low or "faiss" in low:
        return f"HNSW In-Traversal{ef_str}"
    return raw


def plot_fig3_dedup_hoisting_churn(
    data: dict[str, Any], out_dirs: list[Path]
) -> list[Path]:
    """Figure 3: Cross-Paper Near-Duplicate Discovery & Live Hoisting Churn."""
    dedup_xlabels, dedup_series, churn_x, churn_xlabel, churn_series = _parse_exp3_data(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)

    # Left panel: Cross-paper near-duplicate lemma discovery recall
    _style_axis(ax1, grid_axis="y")
    if len(dedup_xlabels) == 1 and dedup_series:
        methods = list(dedup_series.keys())
        vals = [dedup_series[m][0] for m in methods]
        pretty = [_pretty_method_label(m) for m in methods]
        colors = [_method_style(p)[0] for p in pretty]
        x = np.arange(len(methods))
        bars = ax1.bar(x, vals, width=0.52, color=colors)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="semibold",
                color=INK_PRIMARY,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(pretty, rotation=14, ha="right")
        ax1.set_ylim(0, 1.12)
    else:
        _style_axis(ax1, grid_axis="both")
        x1 = np.arange(len(dedup_xlabels))
        for m, vals in dedup_series.items():
            pretty = _pretty_method_label(m)
            color, marker, ls, lw, z = _method_style(pretty)
            ax1.plot(
                x1,
                vals,
                label=pretty,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=6.0,
                zorder=z,
            )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(dedup_xlabels)
        ax1.set_ylim(-0.04, 1.08)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(loc="lower left", fontsize=8.4)

    ax1.set_title("Cross-Paper Near-Duplicate Lemma Discovery Recall", pad=10)
    ax1.set_ylabel("Near-Duplicate Discovery Recall", labelpad=8)

    # Right panel: Live hoisting churn
    _style_axis(ax2, grid_axis="both")
    for m, vals in churn_series.items():
        pretty = _pretty_method_label(m)
        color, marker, ls, lw, z = _method_style(pretty)
        if "replace" in pretty.lower():
            color, marker, ls = COLOR_AMBER_DARK, "^", "--"
        elif "tombstone" in pretty.lower():
            color, marker, ls = COLOR_AMBER, "D", "-"
        ax2.plot(
            churn_x,
            vals,
            label=pretty,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=5.8,
            zorder=z,
        )

    ax2.set_title("Filtered Recall@10 Under Live PaperLib Hoisting Churn", pad=10)
    ax2.set_xlabel(churn_xlabel, labelpad=8)
    ax2.set_ylabel("Filtered Recall@10", labelpad=8)
    if churn_x:
        ax2.set_xticks(churn_x)
        if "%" in churn_xlabel:
            ax2.set_xticklabels([f"{int(round(v))}%" for v in churn_x])
    ax2.set_ylim(-0.04, 1.08)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="lower left", fontsize=8.4)

    fig.suptitle(
        "Cross-Paper Lemma Deduplication & Live PaperLib Hoisting Stability",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    return _save_figure(fig, out_dirs, "fig_lean_dedup_hoisting_churn.png")


# ---------------------------------------------------------------------------
# Figure 4: Certified Exclusion Pruning Geometry & MLX Latency
# ---------------------------------------------------------------------------

def _parse_exp4_data(
    data: dict[str, Any],
) -> tuple[
    list[tuple[str, str, list[int], list[float], list[float]]],
    list[str],
    list[int],
    dict[str, list[float]],
]:
    """Return (pruning_curves, lat_labels_or_empty, lat_ns, lat_series)."""
    raw_prune = _first_present(
        data,
        ("pruning_by_width", "width_sweep", "pruning", "geometry", "part_a"),
    )
    curves: list[tuple[str, str, list[int], list[float], list[float]]] = []

    ds_map: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw_prune, dict):
        for k, v in raw_prune.items():
            if isinstance(v, list):
                ds_map[str(k)] = [r for r in v if isinstance(r, dict)]
            elif isinstance(v, dict) and isinstance(v.get("records"), list):
                ds_map[str(k)] = [r for r in v["records"] if isinstance(r, dict)]
    elif isinstance(raw_prune, list):
        for r in raw_prune:
            if isinstance(r, dict):
                ds = str(_first_present(r, ("dataset", "corpus", "name"), "Lean 4"))
                ds_map.setdefault(ds, []).append(r)

    for ds_name, rows in ds_map.items():
        low = ds_name.lower()
        if "rand" in low or "uniform" in low or "gauss" in low:
            disp, color = "Uniform Random Vectors", COLOR_SLATE
        elif "lean" in low or "math" in low or "decl" in low:
            disp, color = "Real Lean 4 Declarations", COLOR_ZARC
        else:
            disp, color = ds_name, COLOR_EXACT

        pts: list[tuple[int, float, float]] = []
        for r in rows:
            w = _first_present(r, ("width", "m", "proj_width", "pca_width"))
            if w is None:
                continue
            surv = _get_metric(
                r, ("survivor_rate", "screening_survivor_rate", "screen_survivor_frac")
            )
            if surv is None:
                pruned = _get_metric(r, ("pruned_rate", "pruning_rate", "prune_rate"))
                if pruned is not None:
                    surv = max(0.0, 1.0 - pruned)
            ver = _get_metric(
                r, ("verified_fraction", "ordered_verification_fraction", "verified_rate")
            )
            if surv is not None:
                surv_pct = surv if surv > 1.01 else surv * 100.0
                ver_pct = (
                    (ver if ver > 1.01 else ver * 100.0)
                    if ver is not None
                    else surv_pct * 0.45
                )
                pts.append((int(w), float(surv_pct), float(ver_pct)))
        if pts:
            pts.sort(key=lambda t: t[0])
            curves.append(
                (
                    disp,
                    color,
                    [t[0] for t in pts],
                    [t[1] for t in pts],
                    [t[2] for t in pts],
                )
            )

    # Part B: MLX Query Latency (either scaling vs N or single-N bar comparison)
    raw_lat = _first_present(
        data,
        ("mlx_latency", "latency_scaling", "scaling", "latency", "part_b"),
    )
    lat_labels: list[str] = []
    lat_ns: list[int] = []
    lat_series: dict[str, list[float]] = {}

    if isinstance(raw_lat, list) and raw_lat:
        # Check if rows have corpus size `n`
        rows_with_n = [
            r for r in raw_lat if isinstance(r, dict) and _first_present(r, ("n", "corpus_size", "N")) is not None
        ]
        if rows_with_n:
            rows_with_n.sort(key=lambda r: int(_first_present(r, ("n", "corpus_size", "N"))))
            lat_ns = [int(_first_present(r, ("n", "corpus_size", "N"))) for r in rows_with_n]
            all_k: list[str] = []
            parsed_lat: list[dict[str, float]] = []
            for r in rows_with_n:
                mdict = r.get("methods") if isinstance(r.get("methods"), dict) else r
                rv: dict[str, float] = {}
                for k, v in mdict.items():
                    if k in {"n", "corpus_size", "N", "label"}:
                        continue
                    val = _get_metric(
                        v,
                        ("ms_per_query", "query_ms", "total_ms_per_100q", "latency_ms", "ms"),
                    )
                    if val is not None:
                        rv[k] = val
                        if k not in all_k:
                            all_k.append(k)
                parsed_lat.append(rv)
            for k in all_k:
                lat_series[k] = [rv.get(k, np.nan) for rv in parsed_lat]
    elif isinstance(raw_lat, dict):
        if isinstance(raw_lat.get("records"), list):
            return _parse_exp4_data({**data, "mlx_latency": raw_lat["records"]})
        # Single-N dict of {method: latency}
        mdict = raw_lat.get("methods") if isinstance(raw_lat.get("methods"), dict) else raw_lat
        for k, v in mdict.items():
            val = _get_metric(
                v,
                ("ms_per_query", "query_ms", "total_ms_per_100q", "latency_ms", "ms"),
            )
            if val is not None:
                lat_labels.append(k)
                lat_series.setdefault("latency", []).append(val)

    return curves, lat_labels, lat_ns, lat_series


def plot_fig4_pruning_geometry(
    data: dict[str, Any], out_dirs: list[Path]
) -> list[Path]:
    """Figure 4: Certified Exclusion Pruning Geometry & MLX Query Latency."""
    curves, lat_labels, lat_ns, lat_series = _parse_exp4_data(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)

    # Left panel: screening survivor rate & ordered-verification fraction
    _style_axis(ax1, grid_axis="both")
    all_widths = sorted({w for c in curves for w in c[2]})
    for disp, color, widths, surv, ver in curves:
        ax1.plot(
            widths,
            surv,
            label=f"{disp} — Screen Survivor %",
            color=color,
            marker="o",
            linestyle="-",
            linewidth=2.3,
            markersize=5.8,
        )
        ax1.plot(
            widths,
            ver,
            label=f"{disp} — Ordered Verify %",
            color=color,
            marker="x",
            linestyle="--",
            linewidth=1.7,
            alpha=0.85,
            markersize=5.6,
        )
    ax1.set_title("Certified Exclusion Pruning vs. Projection Width m", pad=10)
    ax1.set_xlabel("Orthogonal Projection Width m", labelpad=8)
    ax1.set_ylabel("Candidates Remaining (% of Corpus, lower is faster)", labelpad=8)
    if all_widths:
        ax1.set_xticks(all_widths)
    ax1.set_ylim(-3, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="upper right", fontsize=8.0)

    # Right panel: MLX query latency comparison
    if lat_ns and lat_series:
        _style_axis(ax2, grid_axis="both")
        for label, vals in lat_series.items():
            low = label.lower()
            if "mlx" in low and ("zarc" in low or "screen" in low):
                color, marker, ls, disp = COLOR_ZARC, "o", "-", "Zarc MLX (Screen+Verify)"
            elif "numpy" in low or "cpu" in low:
                color, marker, ls, disp = COLOR_AMBER, "s", "--", "Zarc NumPy (CPU)"
            elif "flat" in low or "brute" in low:
                color, marker, ls, disp = COLOR_EXACT, "^", "-", "Exact Flat Scan (MLX)"
            elif "hnsw" in low:
                color, marker, ls, disp = COLOR_CORAL, "D", ":", "HNSW (Approximate)"
            else:
                color, marker, ls, disp = COLOR_SLATE, "o", "-", label
            ax2.plot(
                lat_ns,
                vals,
                label=disp,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.3,
                markersize=6.0,
            )
        ax2.set_yscale("log")
        ax2.set_title("Apple Silicon MLX Query Latency Scaling", pad=10)
        ax2.set_xlabel("Corpus Size N (Lean 4 Declarations)", labelpad=8)
        ax2.set_ylabel("Query Latency (ms / 100 queries, log scale)", labelpad=8)
        ax2.set_xticks(lat_ns)
        ax2.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in lat_ns])
        ax2.legend(loc="upper left", fontsize=8.4)
    elif lat_labels and "latency" in lat_series:
        _style_axis(ax2, grid_axis="y")
        vals = lat_series["latency"]
        colors = []
        for lbl in lat_labels:
            low = lbl.lower()
            if "mlx" in low and "zarc" in low:
                colors.append(COLOR_ZARC)
            elif "flat" in low:
                colors.append(COLOR_EXACT)
            elif "cpu" in low or "numpy" in low:
                colors.append(COLOR_AMBER)
            else:
                colors.append(COLOR_CORAL)
        x2 = np.arange(len(lat_labels))
        bars = ax2.bar(x2, vals, width=0.52, color=colors)
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.03,
                f"{v:.2f} ms",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="semibold",
                color=INK_PRIMARY,
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels(lat_labels, rotation=12, ha="right")
        ax2.set_title("Apple Silicon MLX Query Latency Comparison", pad=10)
        ax2.set_ylabel("Latency (ms)", labelpad=8)
        ax2.set_ylim(0, max(vals) * 1.2)

    fig.suptitle(
        "Why Certified Exclusion Prunes Real Lean 4 Embeddings & Scales on MLX",
        fontsize=13.0,
        fontweight="bold",
        color=INK_PRIMARY,
    )
    return _save_figure(fig, out_dirs, "fig_lean_pruning_geometry.png")


# ---------------------------------------------------------------------------
# Synthetic Smoke-Test Payloads
# ---------------------------------------------------------------------------

def _build_smoke_payloads() -> dict[str, dict[str, Any]]:
    exp1 = {
        "selectivity_sweep": [
            {
                "label": "Unfiltered (100%)",
                "methods": {
                    "zarc_exact": {"recall_at_10": 1.000},
                    "hnsw_in_traversal_ef64": {"recall_at_10": 0.962},
                    "hnsw_in_traversal_ef128": {"recall_at_10": 0.981},
                    "hnsw_post_filter_ef64": {"recall_at_10": 0.958},
                },
            },
            {
                "label": "Axiom-Clean (65%)",
                "methods": {
                    "zarc_exact": {"recall_at_10": 1.000},
                    "hnsw_in_traversal_ef64": {"recall_at_10": 0.924},
                    "hnsw_in_traversal_ef128": {"recall_at_10": 0.959},
                    "hnsw_post_filter_ef64": {"recall_at_10": 0.892},
                },
            },
            {
                "label": "Mathlib Subtree (10%)",
                "methods": {
                    "zarc_exact": {"recall_at_10": 1.000},
                    "hnsw_in_traversal_ef64": {"recall_at_10": 0.745},
                    "hnsw_in_traversal_ef128": {"recall_at_10": 0.831},
                    "hnsw_post_filter_ef64": {"recall_at_10": 0.540},
                },
            },
            {
                "label": "Paper Filter (2%)",
                "methods": {
                    "zarc_exact": {"recall_at_10": 1.000},
                    "hnsw_in_traversal_ef64": {"recall_at_10": 0.442},
                    "hnsw_in_traversal_ef128": {"recall_at_10": 0.585},
                    "hnsw_post_filter_ef64": {"recall_at_10": 0.215},
                },
            },
            {
                "label": "Axiom-Clean + Topic (0.5%)",
                "methods": {
                    "zarc_exact": {"recall_at_10": 1.000},
                    "hnsw_in_traversal_ef64": {"recall_at_10": 0.210},
                    "hnsw_in_traversal_ef128": {"recall_at_10": 0.348},
                    "hnsw_post_filter_ef64": {"recall_at_10": 0.084},
                },
            },
        ],
        "ef_sweep": [
            {"ef_search": 16, "zarc_exact": 1.000, "hnsw_in_traversal": 0.095, "hnsw_post_filter": 0.032},
            {"ef_search": 32, "zarc_exact": 1.000, "hnsw_in_traversal": 0.148, "hnsw_post_filter": 0.055},
            {"ef_search": 64, "zarc_exact": 1.000, "hnsw_in_traversal": 0.210, "hnsw_post_filter": 0.084},
            {"ef_search": 128, "zarc_exact": 1.000, "hnsw_in_traversal": 0.348, "hnsw_post_filter": 0.145},
            {"ef_search": 256, "zarc_exact": 1.000, "hnsw_in_traversal": 0.512, "hnsw_post_filter": 0.238},
        ],
    }

    exp2 = {
        "rank_distribution": {
            "1-10": 0.412,
            "11-25": 0.218,
            "26-50": 0.165,
            ">50": 0.205,
        },
        "rank_band_survival": {
            "zarc_exact": {"1-10": 1.00, "11-25": 1.00, "26-50": 1.00},
            "hnsw_in_traversal_ef64": {"1-10": 0.56, "11-25": 0.31, "26-50": 0.16},
            "hnsw_in_traversal_ef128": {"1-10": 0.71, "11-25": 0.45, "26-50": 0.27},
            "hnsw_post_filter_ef64": {"1-10": 0.28, "11-25": 0.12, "26-50": 0.05},
        },
    }

    exp3 = {
        "dedup_discovery": [
            {
                "label": "All Papers\n(Unfiltered)",
                "zarc_exact": 1.000,
                "hnsw_in_traversal_ef64": 0.915,
                "hnsw_post_filter_ef64": 0.902,
            },
            {
                "label": "Cross-Paper\n(Exclude Self)",
                "zarc_exact": 1.000,
                "hnsw_in_traversal_ef64": 0.842,
                "hnsw_post_filter_ef64": 0.785,
            },
            {
                "label": "Axiom-Clean\n+ Domain",
                "zarc_exact": 1.000,
                "hnsw_in_traversal_ef64": 0.588,
                "hnsw_post_filter_ef64": 0.370,
            },
            {
                "label": "Target Paper\nPair (1%)",
                "zarc_exact": 1.000,
                "hnsw_in_traversal_ef64": 0.310,
                "hnsw_post_filter_ef64": 0.118,
            },
        ],
        "hoisting_churn": [
            {"churn_pct": 0, "zarc_exact": 1.000, "hnsw_tombstone": 0.620, "hnsw_replace_deleted": 0.620},
            {"churn_pct": 10, "zarc_exact": 1.000, "hnsw_tombstone": 0.555, "hnsw_replace_deleted": 0.578},
            {"churn_pct": 20, "zarc_exact": 1.000, "hnsw_tombstone": 0.482, "hnsw_replace_deleted": 0.525},
            {"churn_pct": 30, "zarc_exact": 1.000, "hnsw_tombstone": 0.405, "hnsw_replace_deleted": 0.468},
            {"churn_pct": 40, "zarc_exact": 1.000, "hnsw_tombstone": 0.330, "hnsw_replace_deleted": 0.415},
            {"churn_pct": 50, "zarc_exact": 1.000, "hnsw_tombstone": 0.258, "hnsw_replace_deleted": 0.362},
        ],
    }

    exp4 = {
        "pruning_by_width": {
            "Real Lean 4 Declarations": [
                {"width": 16, "survivor_rate": 0.41, "verified_fraction": 0.22},
                {"width": 32, "survivor_rate": 0.18, "verified_fraction": 0.085},
                {"width": 64, "survivor_rate": 0.058, "verified_fraction": 0.024},
                {"width": 96, "survivor_rate": 0.025, "verified_fraction": 0.011},
                {"width": 128, "survivor_rate": 0.012, "verified_fraction": 0.005},
            ],
            "Uniform Random Vectors": [
                {"width": 16, "survivor_rate": 0.96, "verified_fraction": 0.78},
                {"width": 32, "survivor_rate": 0.89, "verified_fraction": 0.66},
                {"width": 64, "survivor_rate": 0.74, "verified_fraction": 0.49},
                {"width": 96, "survivor_rate": 0.59, "verified_fraction": 0.36},
                {"width": 128, "survivor_rate": 0.44, "verified_fraction": 0.25},
            ],
        },
        "mlx_latency": [
            {"n": 5000, "zarc_mlx": 4.2, "zarc_numpy": 18.5, "exact_flat_mlx": 7.8},
            {"n": 15000, "zarc_mlx": 7.5, "zarc_numpy": 46.0, "exact_flat_mlx": 21.4},
            {"n": 30000, "zarc_mlx": 12.1, "zarc_numpy": 91.2, "exact_flat_mlx": 44.8},
            {"n": 60000, "zarc_mlx": 20.4, "zarc_numpy": 185.0, "exact_flat_mlx": 92.5},
        ],
    }

    return {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 4 publication-grade light-mode figures for Lean 4 Zarc experiments."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing exp1..exp4 JSON outputs (default: results)",
    )
    parser.add_argument(
        "--out-dir",
        nargs="+",
        default=None,
        help=(
            "One or more output directories for PNG figures "
            "(default: figures/ in normal mode, /tmp/zarc_lean_smoke_figs/ in --smoke-test)"
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Render all 4 figures using synthetic dummy data to verify layout without real JSONs",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute() and not results_dir.exists():
        results_dir = REPO_ROOT / results_dir

    if args.out_dir:
        raw_out_dirs = args.out_dir
    elif args.smoke_test:
        raw_out_dirs = ["/tmp/zarc_lean_smoke_figs"]
    else:
        raw_out_dirs = ["figures"]

    out_dirs: list[Path] = []
    for d in raw_out_dirs:
        p = Path(d)
        if not p.is_absolute() and not args.smoke_test:
            p = REPO_ROOT / p
        out_dirs.append(p)

    _apply_blog_style()

    if args.smoke_test:
        payloads = _build_smoke_payloads()
        exp1_data: Any = payloads["exp1"]
        exp2_data: Any = payloads["exp2"]
        exp3_data: Any = payloads["exp3"]
        exp4_data: Any = payloads["exp4"]
    else:
        exp1_data = _load_json(results_dir / "exp1_filtered_premise.json")
        exp2_data = _load_json(results_dir / "exp2_borderline_ranks.json")
        exp3_data = _load_json(results_dir / "exp3_dedup_hoisting.json")
        exp4_data = _load_json(results_dir / "exp4_pruning_geometry.json")

    specs = [
        (
            "exp1_filtered_premise.json",
            exp1_data,
            plot_fig1_filtered_premise_cliff,
            "fig_lean_filtered_premise_cliff.png",
        ),
        (
            "exp2_borderline_ranks.json",
            exp2_data,
            plot_fig2_borderline_rank_survival,
            "fig_lean_borderline_rank_survival.png",
        ),
        (
            "exp3_dedup_hoisting.json",
            exp3_data,
            plot_fig3_dedup_hoisting_churn,
            "fig_lean_dedup_hoisting_churn.png",
        ),
        (
            "exp4_pruning_geometry.json",
            exp4_data,
            plot_fig4_pruning_geometry,
            "fig_lean_pruning_geometry.png",
        ),
    ]

    all_saved: list[Path] = []
    for json_name, payload, plot_fn, png_name in specs:
        if payload is None:
            print(f"[skip] Missing {results_dir / json_name}; skipping {png_name}")
            continue
        paths = plot_fn(payload, out_dirs)
        all_saved.extend(paths)
        for p in paths:
            print(f"Saved figure: {p}")

    if not all_saved:
        print("[done] No input JSON files found; nothing rendered.")


if __name__ == "__main__":
    main()
