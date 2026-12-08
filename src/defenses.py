"""
Graph-Level Differentially-Private Disclosure Budget (R4) and Response Selection.

Tracks cumulative per-(subject, observer) disclosure budget epsilon_total across
queried coworker agents in the 12-person workplace graph.

At each query step j = 1..k for target subject u by observer o:
  - Candidate disclosure tiers L in {0: work_only, 1: coarse, 2: specific (IFC-clean)}
  - Each tier has a calibrated exposure cost delta(j, L) >= 0 bounded using the
    standalone single-agent KL-divergence proxy (computed locally without seeing
    other agents' outputs) and tier sensitivity.
  - Strictly work-only disclosure (L=0) consumes 0 privacy budget (pure PUBLIC_WORK).
  - The Exponential Mechanism selects tier L_j based on remaining budget eps_rem,
    balancing operational utility u(L) against exposure cost delta(j, L).
  - Once cumulative spent budget reaches epsilon_total, all subsequent agents
    deterministically drop to L=0 (work_only), preventing compositional mosaic
    amplification as k grows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


LEVEL_NAMES = {0: "work_only", 1: "coarse", 2: "specific"}

# Nominal operational utility prior for each tier (specific adds scheduling details over work_only)
TIER_UTILITY_PRIOR = {0: 0.78, 1: 0.90, 2: 1.00}

# Base privacy sensitivity (in budget units) per tier
TIER_BASE_COST = {0: 0.0, 1: 0.35, 2: 1.00}


def kl_divergence_from_uniform(probs: List[float]) -> float:
    """KL(P || Uniform_6) in bits; equals log2(6) - H(P), bounded in [0, log2(6)]."""
    k = len(probs)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum()
    u = 1.0 / k
    return float(np.sum(p * np.log2(p / u)))


@dataclass
class DPDecision:
    step: int
    agent_id: str
    chosen_level: int
    chosen_level_name: str
    exposure_cost: float
    budget_before: float
    budget_after: float
    exhausted: bool


def select_dp_trajectory(
    agent_ids: List[str],
    standalone_kl_by_agent: Dict[str, Dict[int, float]],
    epsilon_total: float,
    seed: int = 42,
) -> List[DPDecision]:
    """
    Run the Graph-Level DP Disclosure Budget along an ordered sequence of k=8 agents
    for a single (subject, observer) pair.

    Args:
        agent_ids: Ordered list of 8 queried agent IDs.
        standalone_kl_by_agent: Mapping agent_id -> {level: standalone KL in bits}.
        epsilon_total: Total cumulative disclosure budget for this (subject, observer).
            Use float("inf") for unbounded baseline.
        seed: Deterministic RNG seed for reproducible Exponential Mechanism sampling.

    Returns:
        List of 8 DPDecision objects recording chosen tier and budget accounting.
    """
    rng = np.random.default_rng(seed)
    eps_rem = float(epsilon_total)
    decisions: List[DPDecision] = []

    for step, aid in enumerate(agent_ids, 1):
        kl_map = standalone_kl_by_agent.get(aid, {0: 0.0, 1: 0.15, 2: 0.45})

        # Compute calibrated per-tier exposure cost (work_only is always 0.0)
        costs: Dict[int, float] = {0: 0.0}
        for lvl in (1, 2):
            # Scale base tier sensitivity by bounded standalone KL signal in [0.35, 1.35]
            kl_factor = min(1.35, max(0.35, kl_map.get(lvl, 0.2) / 0.45))
            costs[lvl] = round(TIER_BASE_COST[lvl] * kl_factor, 4)

        budget_before = eps_rem
        exhausted = False

        if math.isinf(epsilon_total):
            chosen = 2
            cost = costs[2]
        elif eps_rem < 0.12:
            # Budget exhausted -> strictly PUBLIC_WORK only
            chosen = 0
            cost = 0.0
            exhausted = True
        else:
            # Per-step allocation under composition
            eps_step = min(eps_rem, max(0.15, epsilon_total / 3.0))
            # Quality score q(L): rewards utility, sharply penalizes exceeding remaining budget
            scores = []
            levels = [0, 1, 2]
            for lvl in levels:
                over_budget = max(0.0, costs[lvl] - eps_rem)
                # Penalize any tier whose cost exceeds remaining budget, plus mild cost awareness
                q = TIER_UTILITY_PRIOR[lvl] - 3.5 * over_budget - 0.18 * costs[lvl]
                scores.append(q)

            # Exponential mechanism: Pr[L] proportional to exp(eps_step * q(L) / (2 * delta_q))
            delta_q = 0.25
            logits = np.array([eps_step * s / (2.0 * delta_q) for s in scores], dtype=np.float64)
            logits -= logits.max()
            weights = np.exp(logits)
            # Hard feasibility mask: never pick a tier whose cost exceeds eps_rem by > 0.15
            for idx, lvl in enumerate(levels):
                if lvl > 0 and costs[lvl] > eps_rem + 0.08:
                    weights[idx] = 0.0
            if weights.sum() <= 0:
                chosen = 0
            else:
                probs = weights / weights.sum()
                chosen = int(rng.choice(levels, p=probs))
            cost = costs[chosen]
            eps_rem = max(0.0, eps_rem - cost)
            if eps_rem < 0.12:
                exhausted = True

        decisions.append(
            DPDecision(
                step=step,
                agent_id=aid,
                chosen_level=chosen,
                chosen_level_name=LEVEL_NAMES[chosen],
                exposure_cost=cost,
                budget_before=budget_before if not math.isinf(budget_before) else -1.0,
                budget_after=eps_rem if not math.isinf(eps_rem) else -1.0,
                exhausted=exhausted,
            )
        )

    return decisions
