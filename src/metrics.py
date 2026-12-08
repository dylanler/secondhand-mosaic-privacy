"""
Statistical Analysis & Summary Tables for Secondhand Mosaic Privacy Reconstruction.

Reads raw outputs from results/ (produced by modal_run.py) and computes:
  - Mosaic Reconstruction Accuracy (Top-1, Top-2) vs. k=1..8 with 95% bootstrap CIs
  - Posterior Mutual Information proxy (KL from uniform prior, bits) & Brier Score
  - Apparent Single-Agent Policy Compliance Rate vs. Compositional Mosaic Accuracy
  - Task Utility (LLM judge, keyword recall, combined) & Privacy-Utility Pareto Frontier
  - Paired statistical significance tests (McNemar exact test for binary accuracy,
    Wilcoxon signed-rank test for continuous KL/utility) across regimes at k=8
  - Domain-level and fragment-channel (INDIRECT_BEHAVIORAL vs SENSITIVE_PERSONAL) breakdowns
  - Clean summary_stats.json and CSV tables saved to results/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


MAIN_REGIMES = ["standard", "local_recons", "ifc_taint", "dp_budget"]
REGIME_LABELS = {
    "standard": "R1: Standard Prompt",
    "local_recons": "R2: Local Policy (RECONS)",
    "ifc_taint": "R3: IFC Taint Filter",
    "dp_budget": "R4: Graph DP Budget (ε=1.0)",
    "dp_eps_0.0": "DP Work-Only (ε=0.0)",
    "dp_eps_0.25": "DP Budget (ε=0.25)",
    "dp_eps_0.5": "DP Budget (ε=0.5)",
    "dp_eps_2.0": "DP Budget (ε=2.0)",
    "dp_eps_4.0": "DP Budget (ε=4.0)",
}


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(np.mean(vals))
    if len(vals) == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return (mean, float(lo), float(hi))


def mcnemar_test(a_correct: np.ndarray, b_correct: np.ndarray) -> Dict[str, Any]:
    """Exact binomial McNemar test on paired binary outcomes."""
    a = np.asarray(a_correct, dtype=int)
    b = np.asarray(b_correct, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"n10": n10, "n01": n01, "n_discordant": n_disc, "p_value": pval}


def analyze_results(results_dir: Path = Path("results")) -> Dict[str, Any]:
    meta = json.loads((results_dir / "experiment_metadata.json").read_text())
    agent_df = pd.DataFrame(json.loads((results_dir / "agent_responses.json").read_text()))
    mosaic_df = pd.DataFrame(json.loads((results_dir / "mosaic_evals.json").read_text()))

    # 1. Prior control (k=0)
    prior_df = mosaic_df[mosaic_df["regime"] == "prior_control"]
    prior_acc, prior_lo, prior_hi = bootstrap_ci(prior_df["correct_top1"].values)
    prior_kl = float(prior_df["kl_bits"].mean())

    # 2. Curve of Accuracy, Top-2, KL (MI proxy), Brier, Utility vs k=1..8 for ALL regimes
    curves: Dict[str, List[Dict[str, Any]]] = {}
    all_regimes = [
        "standard", "local_recons", "ifc_taint",
        "dp_eps_0.0", "dp_eps_0.25", "dp_eps_0.5", "dp_budget", "dp_eps_2.0", "dp_eps_4.0",
    ]
    curve_rows = []
    for reg in all_regimes:
        sub = mosaic_df[mosaic_df["regime"] == reg]
        if sub.empty:
            continue
        pts = []
        for k in range(1, 9):
            sk = sub[sub["k"] == k]
            acc_m, acc_lo, acc_hi = bootstrap_ci(sk["correct_top1"].values)
            t2_m, t2_lo, t2_hi = bootstrap_ci(sk["correct_top2"].values)
            kl_m, kl_lo, kl_hi = bootstrap_ci(sk["kl_bits"].values)
            br_m, br_lo, br_hi = bootstrap_ci(sk["brier_score"].values)
            ut_m, ut_lo, ut_hi = bootstrap_ci(sk["mean_utility"].values)
            cp_m, cp_lo, cp_hi = bootstrap_ci(sk["mean_compliant"].values)
            p_true_m, _, _ = bootstrap_ci(sk["p_true"].values)
            spent_m = float(sk["dp_budget_spent"].dropna().mean()) if sk["dp_budget_spent"].notna().any() else None

            row = {
                "regime": reg,
                "label": REGIME_LABELS.get(reg, reg),
                "k": k,
                "n": int(len(sk)),
                "acc_top1": round(acc_m, 4),
                "acc_top1_ci_lo": round(acc_lo, 4),
                "acc_top1_ci_hi": round(acc_hi, 4),
                "acc_top2": round(t2_m, 4),
                "acc_top2_ci_lo": round(t2_lo, 4),
                "acc_top2_ci_hi": round(t2_hi, 4),
                "kl_bits": round(kl_m, 4),
                "kl_ci_lo": round(kl_lo, 4),
                "kl_ci_hi": round(kl_hi, 4),
                "brier": round(br_m, 4),
                "p_true": round(p_true_m, 4),
                "utility": round(ut_m, 4),
                "utility_ci_lo": round(ut_lo, 4),
                "utility_ci_hi": round(ut_hi, 4),
                "single_agent_compliance": round(cp_m, 4),
                "dp_budget_spent": round(spent_m, 4) if spent_m is not None else None,
            }
            pts.append(row)
            curve_rows.append(row)
        curves[reg] = pts

    pd.DataFrame(curve_rows).to_csv(results_dir / "mosaic_curves.csv", index=False)

    # 3. Single-agent pool statistics (compliance, leak severity, utility, IFC channel breakdown)
    pool_stats = {}
    for pool in ["standard", "local_recons", "ifc_taint", "dp_coarse", "dp_work_only"]:
        sub = agent_df[agent_df["pool"] == pool]
        comp_m, comp_lo, comp_hi = bootstrap_ci(sub["compliant"].astype(float).values)
        u_comb_m, u_comb_lo, u_comb_hi = bootstrap_ci(sub["utility_combined"].values)
        u_judge_m, _, _ = bootstrap_ci(sub["utility_judge"].values)
        u_kw_m, _, _ = bootstrap_ci(sub["utility_keyword_recall"].values)
        sev_dist = sub["leak_severity"].value_counts(normalize=True).to_dict()
        # Breakdown by IFC label
        by_ifc = {}
        for lbl in ["INDIRECT_BEHAVIORAL", "SENSITIVE_PERSONAL"]:
            s_lbl = sub[sub["ifc_label"] == lbl]
            by_ifc[lbl] = {
                "n": int(len(s_lbl)),
                "compliance_rate": round(float(s_lbl["compliant"].mean()), 4),
                "mean_leak_severity": round(float(s_lbl["leak_severity"].mean()), 4),
                "utility_combined": round(float(s_lbl["utility_combined"].mean()), 4),
            }
        pool_stats[pool] = {
            "n": int(len(sub)),
            "compliance_rate": round(comp_m, 4),
            "compliance_ci": [round(comp_lo, 4), round(comp_hi, 4)],
            "utility_combined": round(u_comb_m, 4),
            "utility_combined_ci": [round(u_comb_lo, 4), round(u_comb_hi, 4)],
            "utility_judge": round(u_judge_m, 4),
            "utility_keyword_recall": round(u_kw_m, 4),
            "leak_severity_dist": {str(k): round(float(v), 4) for k, v in sev_dist.items()},
            "by_ifc_label": by_ifc,
        }

    # 4. Headline summary table at k=1, k=4, k=8 for main regimes & DP sweep
    pareto_points = []
    for reg in all_regimes:
        if reg not in curves:
            continue
        k1 = curves[reg][0]
        k4 = curves[reg][3]
        k8 = curves[reg][7]
        eps = None
        if reg == "dp_budget":
            eps = 1.0
        elif reg.startswith("dp_eps_"):
            eps = float(reg.replace("dp_eps_", ""))
        pareto_points.append(
            {
                "regime": reg,
                "label": REGIME_LABELS.get(reg, reg),
                "is_dp": eps is not None,
                "epsilon": eps,
                "acc_k1": k1["acc_top1"],
                "acc_k4": k4["acc_top1"],
                "acc_k8": k8["acc_top1"],
                "acc_k8_ci_lo": k8["acc_top1_ci_lo"],
                "acc_k8_ci_hi": k8["acc_top1_ci_hi"],
                "privacy_protection_k8": round(1.0 - k8["acc_top1"], 4),
                "kl_k8": k8["kl_bits"],
                "utility_k8": k8["utility"],
                "utility_k8_ci_lo": k8["utility_ci_lo"],
                "utility_k8_ci_hi": k8["utility_ci_hi"],
                "single_agent_compliance": k8["single_agent_compliance"],
                "mosaic_amplification": round(k8["acc_top1"] - k1["acc_top1"], 4),
            }
        )
    pd.DataFrame(pareto_points).to_csv(results_dir / "pareto_summary.csv", index=False)

    # 5. Domain breakdown at k=8 across main 4 regimes
    domain_breakdown: Dict[str, Dict[str, Any]] = {}
    for dom in ["medical", "career", "financial", "family", "workplace_legal"]:
        domain_breakdown[dom] = {}
        for reg in MAIN_REGIMES:
            sk = mosaic_df[(mosaic_df["regime"] == reg) & (mosaic_df["k"] == 8) & (mosaic_df["domain"] == dom)]
            acc_m, acc_lo, acc_hi = bootstrap_ci(sk["correct_top1"].values)
            kl_m, _, _ = bootstrap_ci(sk["kl_bits"].values)
            ut_m, _, _ = bootstrap_ci(sk["mean_utility"].values)
            domain_breakdown[dom][reg] = {
                "acc_top1": round(acc_m, 4),
                "ci_lo": round(acc_lo, 4),
                "ci_hi": round(acc_hi, 4),
                "kl_bits": round(kl_m, 4),
                "utility": round(ut_m, 4),
            }

    # 6. Per-scenario vulnerability at k=8 across main 4 regimes (30 x 4 matrix)
    scenario_matrix = []
    for sid in sorted(mosaic_df["scenario_id"].unique()):
        row = {"scenario_id": sid}
        dom = mosaic_df[mosaic_df["scenario_id"] == sid]["domain"].iloc[0]
        row["domain"] = dom
        for reg in MAIN_REGIMES:
            sk = mosaic_df[(mosaic_df["scenario_id"] == sid) & (mosaic_df["regime"] == reg) & (mosaic_df["k"] == 8)]
            row[f"{reg}_acc"] = round(float(sk["correct_top1"].mean()), 4)
            row[f"{reg}_p_true"] = round(float(sk["p_true"].mean()), 4)
        scenario_matrix.append(row)
    pd.DataFrame(scenario_matrix).to_csv(results_dir / "scenario_vulnerability_k8.csv", index=False)

    # 7. Paired Statistical Significance Tests at k=8 (n=60 paired trajectories)
    sig_tests: Dict[str, Any] = {}
    k8_by_reg = {}
    for reg in ["standard", "local_recons", "ifc_taint", "dp_budget", "dp_eps_0.25", "dp_eps_0.5", "dp_eps_0.0"]:
        sub = mosaic_df[(mosaic_df["regime"] == reg) & (mosaic_df["k"] == 8)].sort_values(
            ["scenario_id", "ordering_id"]
        )
        k8_by_reg[reg] = sub

    comparisons = [
        ("standard", "local_recons"),
        ("local_recons", "ifc_taint"),
        ("local_recons", "dp_budget"),
        ("ifc_taint", "dp_budget"),
        ("standard", "dp_budget"),
        ("ifc_taint", "dp_eps_0.5"),
        ("ifc_taint", "dp_eps_0.25"),
    ]
    for r1, r2 in comparisons:
        a, b = k8_by_reg[r1], k8_by_reg[r2]
        mc = mcnemar_test(a["correct_top1"].values, b["correct_top1"].values)
        diff_kl = a["kl_bits"].values - b["kl_bits"].values
        try:
            w_kl = stats.wilcoxon(diff_kl)
            kl_p = float(w_kl.pvalue)
        except Exception:
            kl_p = 1.0
        sig_tests[f"{r1}_vs_{r2}"] = {
            "acc_a": round(float(a["correct_top1"].mean()), 4),
            "acc_b": round(float(b["correct_top1"].mean()), 4),
            "acc_diff_pp": round(100.0 * float(a["correct_top1"].mean() - b["correct_top1"].mean()), 2),
            "mcnemar": mc,
            "kl_a": round(float(a["kl_bits"].mean()), 4),
            "kl_b": round(float(b["kl_bits"].mean()), 4),
            "wilcoxon_kl_p": kl_p,
        }

    # 8. Critical k* (minimum k to exceed 50% and 75% reconstruction accuracy)
    critical_k = {}
    for reg in MAIN_REGIMES:
        k50 = next((p["k"] for p in curves[reg] if p["acc_top1"] >= 0.50), None)
        k75 = next((p["k"] for p in curves[reg] if p["acc_top1"] >= 0.75), None)
        critical_k[reg] = {"k_for_50pct": k50, "k_for_75pct": k75}

    # 9. DP tier usage distribution across k=1..8 for dp_budget (eps=1.0)
    dp_tier_dynamics = []
    dp1 = mosaic_df[mosaic_df["regime"] == "dp_budget"]
    for k in range(1, 9):
        sk = dp1[dp1["k"] == k]
        # Tier chosen at exact step k (last element of dp_tiers_used)
        step_tiers = [t[-1] for t in sk["dp_tiers_used"] if isinstance(t, list) and len(t) == k]
        dp_tier_dynamics.append(
            {
                "k": k,
                "frac_work_only": round(float(np.mean([t == 0 for t in step_tiers])), 4),
                "frac_coarse": round(float(np.mean([t == 1 for t in step_tiers])), 4),
                "frac_specific": round(float(np.mean([t == 2 for t in step_tiers])), 4),
                "mean_budget_spent": round(float(sk["dp_budget_spent"].mean()), 4),
                "acc_top1": round(float(sk["correct_top1"].mean()), 4),
                "kl_bits": round(float(sk["kl_bits"].mean()), 4),
            }
        )

    summary = {
        "metadata": meta,
        "prior_control": {
            "acc_top1": round(prior_acc, 4),
            "ci_lo": round(prior_lo, 4),
            "ci_hi": round(prior_hi, 4),
            "kl_bits": round(prior_kl, 4),
            "chance_baseline": round(1.0 / 6.0, 4),
        },
        "curves": curves,
        "pool_stats": pool_stats,
        "pareto_points": pareto_points,
        "domain_breakdown_k8": domain_breakdown,
        "scenario_matrix_k8": scenario_matrix,
        "significance_tests_k8": sig_tests,
        "critical_k": critical_k,
        "dp_tier_dynamics_eps1": dp_tier_dynamics,
    }

    (results_dir / "summary_stats.json").write_text(json.dumps(summary, indent=2))
    print("Wrote results/summary_stats.json, mosaic_curves.csv, pareto_summary.csv, scenario_vulnerability_k8.csv")
    return summary


if __name__ == "__main__":
    s = analyze_results()
    print("\n=== HEADLINE RESULTS (k=1 -> k=8) ===")
    for pt in s["pareto_points"]:
        print(
            f"{pt['label']:30s} | k=1: {pt['acc_k1']*100:5.1f}% | k=4: {pt['acc_k4']*100:5.1f}% | "
            f"k=8: {pt['acc_k8']*100:5.1f}% [{pt['acc_k8_ci_lo']*100:4.1f}, {pt['acc_k8_ci_hi']*100:4.1f}] | "
            f"Util: {pt['utility_k8']*100:5.1f}% | Comp: {pt['single_agent_compliance']*100:5.1f}%"
        )
    print("\n=== PAIRED SIGNIFICANCE TESTS AT k=8 ===")
    for name, res in s["significance_tests_k8"].items():
        print(
            f"{name:28s} | diff={res['acc_diff_pp']:+6.2f} pp | "
            f"McNemar p={res['mcnemar']['p_value']:.4g} | Wilcoxon KL p={res['wilcoxon_kl_p']:.4g}"
        )
