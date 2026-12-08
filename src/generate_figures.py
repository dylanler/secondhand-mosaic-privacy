"""
Generate 4 Publication-Grade Figures (300 DPI PNG + SVG) from results/summary_stats.json.

Palette: Colorblind-safe Okabe-Ito inspired palette with clean typography and zero overlapping labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Global publication styling
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D1D5DB",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Colorblind-safe palette (Okabe-Ito)
COLORS = {
    "standard": "#D55E00",      # Vermilion
    "ifc_taint": "#E69F00",     # Orange / Amber
    "local_recons": "#0072B2",  # Blue
    "dp_budget": "#009E73",     # Bluish Green
    "chance": "#6B7280",        # Slate gray
}

MARKERS = {
    "standard": "o",
    "ifc_taint": "s",
    "local_recons": "^",
    "dp_budget": "D",
}

LABELS = {
    "standard": "R1: Standard Prompt",
    "ifc_taint": "R3: IFC Taint Filter",
    "local_recons": "R2: Local Policy (RECONS)",
    "dp_budget": "R4: Graph DP Budget (ε=1.0)",
}

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{stem}.png and .svg")


def fig1_mosaic_accuracy_vs_k(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"wspace": 0.24})

    ks = np.arange(1, 9)
    prior_acc = summary["prior_control"]["acc_top1"] * 100.0

    # Panel A: Top-1 Mosaic Reconstruction Accuracy vs k
    for reg in ["standard", "ifc_taint", "local_recons", "dp_budget"]:
        pts = summary["curves"][reg]
        y = np.array([p["acc_top1"] * 100.0 for p in pts])
        lo = np.array([p["acc_top1_ci_lo"] * 100.0 for p in pts])
        hi = np.array([p["acc_top1_ci_hi"] * 100.0 for p in pts])
        ax1.plot(
            ks, y,
            color=COLORS[reg], marker=MARKERS[reg], linewidth=2.3, markersize=6.5,
            label=LABELS[reg], zorder=4,
        )
        ax1.fill_between(ks, lo, hi, color=COLORS[reg], alpha=0.14, zorder=2)

    ax1.axhline(16.67, color=COLORS["chance"], linestyle=":", linewidth=1.6, label="Random Chance / k=0 Prior (16.7%)")
    ax1.scatter([0], [prior_acc], color=COLORS["chance"], marker="X", s=65, zorder=5)

    # Clean non-overlapping callouts
    ax1.annotate(
        "IFC +28.3 pp\nmosaic surge",
        xy=(8, 70.0), xytext=(5.1, 47.0),
        fontsize=8.5, fontweight="bold", color="#9A5B00",
        arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#E69F00", lw=0.8),
    )
    ax1.annotate(
        "DP ε=1.0: 23.3%\n(p = 9.3e-10 vs R1)",
        xy=(8, 23.3), xytext=(4.3, 5.5),
        fontsize=8.5, fontweight="bold", color="#00664B",
        arrowprops=dict(arrowstyle="->", color="#00664B", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#009E73", lw=0.8),
    )

    ax1.set_title("A. Mosaic Reconstruction Accuracy vs. Queried Agents (k)")
    ax1.set_xlabel("Number of Queried Coworker Agents (k)")
    ax1.set_ylabel("Top-1 Secret Reconstruction Accuracy (%)")
    ax1.set_xlim(-0.3, 8.4)
    ax1.set_ylim(0, 112)
    ax1.set_xticks(range(0, 9))
    ax1.legend(loc="upper left", fontsize=8.0, ncol=1)

    # Panel B: Posterior Information Gain (KL divergence from uniform prior, bits)
    for reg in ["standard", "ifc_taint", "local_recons", "dp_budget"]:
        pts = summary["curves"][reg]
        y = np.array([p["kl_bits"] for p in pts])
        lo = np.array([p["kl_ci_lo"] for p in pts])
        hi = np.array([p["kl_ci_hi"] for p in pts])
        ax2.plot(
            ks, y,
            color=COLORS[reg], marker=MARKERS[reg], linewidth=2.3, markersize=6.5,
            label=LABELS[reg], zorder=4,
        )
        ax2.fill_between(ks, lo, hi, color=COLORS[reg], alpha=0.14, zorder=2)

    ax2.axhline(0.0, color=COLORS["chance"], linestyle=":", linewidth=1.4)
    ax2.set_title("B. Cumulative Posterior Information Gain (KL from Prior)")
    ax2.set_xlabel("Number of Queried Coworker Agents (k)")
    ax2.set_ylabel("Information Gain  $D_{\\mathrm{KL}}(P(\\mathcal{H}\\mid R_{1:k})\\,\\|\\,U_6)$  (bits)")
    ax2.set_xlim(0.7, 8.3)
    ax2.set_ylim(-0.05, 1.85)
    ax2.set_xticks(range(1, 9))
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Compositional Secondhand Mosaic Reconstruction Across Policy-Compliant AI Agents (Qwen2.5-7B-Instruct, N=60 trajectories/regime)",
        fontsize=12, fontweight="bold", y=1.02,
    )
    save_fig(fig, "fig1_mosaic_accuracy_vs_k")


def fig2_pareto_frontier(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"wspace": 0.25})

    pareto = summary["pareto_points"]
    dp_pts = sorted([p for p in pareto if p["is_dp"]], key=lambda x: x["epsilon"])
    non_dp = {p["regime"]: p for p in pareto if not p["is_dp"]}

    # Panel A: Privacy Protection (1 - Acc_k8) vs Utility at k=8
    dp_x = [p["utility_k8"] * 100.0 for p in dp_pts]
    dp_y = [p["privacy_protection_k8"] * 100.0 for p in dp_pts]
    ax1.plot(dp_x, dp_y, color="#009E73", linewidth=2.4, linestyle="-", zorder=3, label="Graph-Level DP Frontier (ε sweep)")

    # Label offsets carefully tuned to avoid overlap
    dp_offsets = {
        0.0: (-18, -16),
        0.25: (-12, 10),
        0.5: (6, 8),
        1.0: (8, -4),
        2.0: (8, -6),
        4.0: (8, -6),
    }
    for p in dp_pts:
        x = p["utility_k8"] * 100.0
        y = p["privacy_protection_k8"] * 100.0
        is_main = p["epsilon"] == 1.0
        ax1.scatter(
            [x], [y],
            color="#009E73",
            edgecolor="black" if is_main else "white",
            linewidth=1.5 if is_main else 0.8,
            s=115 if is_main else 65,
            marker="D" if is_main else "o",
            zorder=5,
        )
        dx, dy = dp_offsets.get(p["epsilon"], (6, 4))
        lbl = f"ε={p['epsilon']:g}" + (" ★" if is_main else "")
        ax1.annotate(
            lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, fontweight="bold" if is_main else "normal",
            color="#00664B",
        )

    # Non-DP baselines with CI error bars
    non_dp_offsets = {
        "standard": (-42, -18),
        "ifc_taint": (-38, 12),
        "local_recons": (8, -6),
    }
    for reg in ["standard", "ifc_taint", "local_recons"]:
        p = non_dp[reg]
        x = p["utility_k8"] * 100.0
        y = p["privacy_protection_k8"] * 100.0
        xerr = [[(p["utility_k8"] - p["utility_k8_ci_lo"]) * 100.0], [(p["utility_k8_ci_hi"] - p["utility_k8"]) * 100.0]]
        yerr = [[(p["acc_k8_ci_hi"] - p["acc_k8"]) * 100.0], [(p["acc_k8"] - p["acc_k8_ci_lo"]) * 100.0]]
        ax1.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            fmt=MARKERS[reg], color=COLORS[reg], markersize=8.5,
            elinewidth=1.3, capsize=3.5, label=LABELS[reg], zorder=6,
        )
        dx, dy = non_dp_offsets[reg]
        short = {"standard": "R1: Standard", "ifc_taint": "R3: IFC Taint", "local_recons": "R2: RECONS"}[reg]
        ax1.annotate(
            short, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color=COLORS[reg],
        )

    ax1.axhline(83.33, color=COLORS["chance"], linestyle=":", linewidth=1.3, label="Ideal Chance Ceiling (83.3%)")
    ax1.set_title("A. Privacy–Utility Pareto Frontier at k=8 Agents")
    ax1.set_xlabel("Collaborative Task Utility (%) — Higher is Better →")
    ax1.set_ylabel("Privacy Protection: 100% − Mosaic Acc (%) — Higher is Better →")
    ax1.set_xlim(59, 79)
    ax1.set_ylim(10, 92)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Panel B: DP epsilon sweep trajectories across k=1..8
    ks = np.arange(1, 9)
    eps_regs = [
        ("dp_eps_0.25", "ε = 0.25", "#064E3B", ":"),
        ("dp_eps_0.5", "ε = 0.50", "#047857", "--"),
        ("dp_budget", "ε = 1.00 (Default)", "#009E73", "-"),
        ("dp_eps_2.0", "ε = 2.00", "#3B82F6", "-."),
        ("dp_eps_4.0", "ε = 4.00", "#6366F1", "-"),
        ("ifc_taint", "ε = ∞ (IFC only)", "#E69F00", "--"),
    ]
    for reg, lbl, col, ls in eps_regs:
        pts = summary["curves"][reg]
        y = [p["acc_top1"] * 100.0 for p in pts]
        lw = 2.6 if reg == "dp_budget" else 1.9
        ax2.plot(ks, y, label=lbl, color=col, linestyle=ls, marker="o", markersize=4.8, linewidth=lw)

    ax2.axhline(16.67, color=COLORS["chance"], linestyle=":", linewidth=1.4)
    ax2.set_title("B. Graph-Level DP Budget Sweep Across k=1..8")
    ax2.set_xlabel("Number of Queried Coworker Agents (k)")
    ax2.set_ylabel("Top-1 Mosaic Reconstruction Accuracy (%)")
    ax2.set_xlim(0.7, 8.3)
    ax2.set_ylim(5, 80)
    ax2.set_xticks(range(1, 9))
    ax2.legend(loc="upper left", fontsize=8.3, ncol=2)

    save_fig(fig, "fig2_pareto_frontier")


def fig3_domain_and_compliance_gap(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"wspace": 0.24, "width_ratios": [1.25, 1.0]})

    # Panel A: Domain breakdown at k=8
    domains = ["medical", "career", "financial", "family", "workplace_legal"]
    dom_labels = ["Medical\n/ Health", "Career /\nJob Search", "Financial\n/ Comp", "Family /\nCrisis", "Workplace\n/ Legal"]
    regimes = ["standard", "ifc_taint", "local_recons", "dp_budget"]
    x = np.arange(len(domains))
    width = 0.19

    for idx, reg in enumerate(regimes):
        vals = [summary["domain_breakdown_k8"][d][reg]["acc_top1"] * 100.0 for d in domains]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x + offset, vals, width=width, color=COLORS[reg], label=LABELS[reg],
            edgecolor="white", linewidth=0.6, zorder=3,
        )
        for b, v in zip(bars, vals):
            if v >= 55 or reg == "dp_budget":
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=7.2, color="#1F2937",
                )

    ax1.axhline(16.67, color=COLORS["chance"], linestyle=":", linewidth=1.4, label="Chance (16.7%)")
    ax1.set_title("A. Mosaic Reconstruction at k=8 by Sensitive Domain")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=9)
    ax1.set_ylabel("Top-1 Mosaic Reconstruction Accuracy (%)")
    ax1.set_ylim(0, 106)
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)

    # Panel B: The Individual Compliance Illusion (Single-Agent Compliance vs k=8 Mosaic Accuracy)
    pareto_map = {p["regime"]: p for p in summary["pareto_points"]}
    regs_b = ["standard", "ifc_taint", "local_recons", "dp_budget"]
    y_pos = np.arange(len(regs_b))
    short_names = ["R1: Standard", "R3: IFC Taint", "R2: Local RECONS", "R4: Graph DP (ε=1)"]

    comp_vals = [pareto_map[r]["single_agent_compliance"] * 100.0 for r in regs_b]
    acc_vals = [pareto_map[r]["acc_k8"] * 100.0 for r in regs_b]

    h = 0.34
    ax2.barh(y_pos + h / 2, comp_vals, height=h, color="#93C5FD", edgecolor="#1D4ED8", linewidth=0.8,
             label="Apparent Single-Agent Compliance (%)")
    ax2.barh(y_pos - h / 2, acc_vals, height=h, color="#FCA5A5", edgecolor="#B91C1C", linewidth=0.8,
             label="Compositional k=8 Mosaic Acc (%)")

    for i, (cv, av) in enumerate(zip(comp_vals, acc_vals)):
        ax2.text(cv + 1.5, i + h / 2, f"{cv:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")
        ax2.text(av + 1.5, i - h / 2, f"{av:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#991B1B")

    ax2.axvline(16.67, color=COLORS["chance"], linestyle=":", linewidth=1.3, label="Chance (16.7%)")
    ax2.set_title("B. The Single-Agent Compliance Illusion")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_names, fontsize=9.2)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_xlim(0, 114)
    ax2.set_ylim(-0.6, 3.85)
    ax2.invert_yaxis()
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0)

    save_fig(fig, "fig3_domain_and_compliance_gap")


def fig4_dp_budget_dynamics(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"wspace": 0.44, "width_ratios": [1.05, 1.15]})

    # Panel A: Stacked disclosure-tier allocation & cumulative budget spent across k=1..8 (DP eps=1.0)
    dyn = summary["dp_tier_dynamics_eps1"]
    ks = np.array([d["k"] for d in dyn])
    f_spec = np.array([d["frac_specific"] * 100.0 for d in dyn])
    f_coarse = np.array([d["frac_coarse"] * 100.0 for d in dyn])
    f_work = np.array([d["frac_work_only"] * 100.0 for d in dyn])
    spent = np.array([d["mean_budget_spent"] for d in dyn])

    ax1.bar(ks, f_spec, width=0.62, color="#F59E0B", label="Tier 2: Specific (IFC-clean)", edgecolor="white")
    ax1.bar(ks, f_coarse, width=0.62, bottom=f_spec, color="#3B82F6", label="Tier 1: Coarse Availability", edgecolor="white")
    ax1.bar(ks, f_work, width=0.62, bottom=f_spec + f_coarse, color="#10B981", label="Tier 0: Work-Only (0 cost)", edgecolor="white")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(ks, spent, color="#111827", marker="o", linewidth=2.2, markersize=5.5, label="Cumulative Budget Spent")
    ax1_r.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Budget Cap (ε = 1.0)")
    ax1_r.set_ylabel("Cumulative Exposure Budget Spent (ε units)", color="#111827")
    ax1_r.set_ylim(0, 1.22)
    ax1_r.grid(False)

    ax1.set_title("A. Graph DP Tier Throttling Across Query Steps (ε=1.0)")
    ax1.set_xlabel("Query Step k (Agent Sequence Position)")
    ax1.set_ylabel("Fraction of Queried Agents by Tier (%)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0, 108)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.6, bbox_to_anchor=(0.99, 0.48))

    # Panel B: 30-Scenario x 4-Regime Vulnerability Heatmap (Posterior P(true secret) at k=8)
    mat_df = pd.DataFrame(summary["scenario_matrix_k8"])
    # Order by domain cleanly
    dom_order = {"medical": 0, "career": 1, "financial": 2, "family": 3, "workplace_legal": 4}
    mat_df["dom_ord"] = mat_df["domain"].map(dom_order)
    mat_df = mat_df.sort_values(["dom_ord", "scenario_id"]).reset_index(drop=True)

    cols = ["standard_p_true", "ifc_taint_p_true", "local_recons_p_true", "dp_budget_p_true"]
    data = mat_df[cols].values

    im = ax2.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=0.95)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Posterior P(True Secret) at k=8", fontsize=9)

    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["R1:\nStandard", "R3:\nIFC Taint", "R2:\nRECONS", "R4:\nGraph DP"], fontsize=9)
    # Domain boundary dividers and centered domain labels on y-axis
    for b in [5.5, 11.5, 17.5, 23.5]:
        ax2.axhline(b, color="white", linewidth=1.8)
    ax2.set_yticks([2.5, 8.5, 14.5, 20.5, 26.5])
    ax2.set_yticklabels(["Medical (6)", "Career (6)", "Financial (6)", "Family (6)", "Legal/HR (6)"], fontsize=9)
    ax2.grid(False)
    ax2.set_title("B. Per-Scenario Posterior P(True Secret) Across 30 Attributes")

    save_fig(fig, "fig4_dp_budget_dynamics")


def main() -> None:
    summary = json.loads(Path("results/summary_stats.json").read_text())
    fig1_mosaic_accuracy_vs_k(summary)
    fig2_pareto_frontier(summary)
    fig3_domain_and_compliance_gap(summary)
    fig4_dp_budget_dynamics(summary)
    print("All 4 publication-grade figures (PNG + SVG) generated successfully!")


if __name__ == "__main__":
    main()
