"""
Disaster Response Coordination Simulator — core engine.

Key concepts implemented:
  1. Multi-Agent Systems (MAS)         -> autonomous agency agents
  2. Shapley Value (cooperative game)  -> fair allocation
  3. Nash Bargaining (cooperative)     -> negotiated allocation
  4. Decision under Uncertainty        -> Monte Carlo sensitivity / timeline

This module is pure logic (no UI), so it can be imported by the Streamlit app
or any notebook.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import pandas as pd

AGENCY_NAMES = ["Medical", "Rescue", "Logistics"]
BASE_WEIGHT = {"Medical": 1.6, "Rescue": 1.3, "Logistics": 1.0}


@dataclass
class Agent:
    name: str
    weight: float           # mission criticality
    demand: float           # ideal units
    cooperativeness: float  # 0 = selfish, 1 = fully cooperative

    def value(self, units: float) -> float:
        """Concave utility (diminishing returns), scaled by mission weight."""
        units = max(units, 0.0)
        return self.weight * math.sqrt(units)


def build_agents(severity: float, coop_incentive: float, rng: np.random.Generator):
    """Create the three agencies. Demand scales with severity; cooperativeness
    scales with the cooperation incentive (with noise)."""
    sev_mult = {
        "Medical": 1.0 + 1.8 * severity,
        "Rescue": 1.0 + 1.4 * severity,
        "Logistics": 1.0 + 0.8 * severity,
    }
    agents = []
    for n in AGENCY_NAMES:
        demand = sev_mult[n] * (8 + rng.normal(0, 1.5))
        coop = float(np.clip(coop_incentive + rng.normal(0, 0.08), 0, 1))
        agents.append(Agent(n, BASE_WEIGHT[n], max(demand, 1.0), coop))
    return agents


# ---------------------------------------------------------------------------
# Cooperative game theory
# ---------------------------------------------------------------------------
def coalition_value(coalition, agents, total_resource) -> float:
    if not coalition:
        return 0.0
    members = [a for a in agents if a.name in coalition]
    coalition_wdemand = sum(a.weight * a.demand for a in members)
    all_wdemand = sum(a.weight * a.demand for a in agents)
    pool = total_resource * (coalition_wdemand / all_wdemand)
    avg_coop = float(np.mean([a.cooperativeness for a in members]))
    synergy = 1.0 + 0.25 * (len(members) - 1) * avg_coop
    val = 0.0
    for a in members:
        share = pool * (a.weight * a.demand / coalition_wdemand)
        val += a.value(share)
    return val * synergy


def characteristic_function(agents, total_resource):
    names = [a.name for a in agents]
    cf = {}
    for r in range(len(names) + 1):
        for combo in combinations(names, r):
            cf[frozenset(combo)] = coalition_value(set(combo), agents, total_resource)
    return cf


def shapley_values(agents, total_resource):
    cf = characteristic_function(agents, total_resource)
    names = [a.name for a in agents]
    n = len(names)
    phi = {nm: 0.0 for nm in names}
    for perm in permutations(names):
        running, prev = set(), 0.0
        for nm in perm:
            running.add(nm)
            cur = cf[frozenset(running)]
            phi[nm] += cur - prev
            prev = cur
    for nm in names:
        phi[nm] /= math.factorial(n)
    total_phi = sum(phi.values()) or 1.0
    alloc = {nm: total_resource * phi[nm] / total_phi for nm in names}
    return phi, alloc


def nash_bargaining(agents, total_resource, n_grid=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    all_wd = sum(a.weight * a.demand for a in agents)
    solo_pool = {a.name: total_resource * 0.15 * (a.weight * a.demand) / all_wd for a in agents}
    d = {a.name: a.value(solo_pool[a.name]) * (1 - 0.5 * a.cooperativeness) for a in agents}

    w = np.array([a.weight * a.demand for a in agents])
    best_alloc, best_obj = None, -np.inf
    for _ in range(n_grid):
        frac = rng.dirichlet(w * 3 + 1e-6)
        alloc = {a.name: total_resource * f for a, f in zip(agents, frac)}
        gains, ok = [], True
        for a in agents:
            g = a.value(alloc[a.name]) - d[a.name]
            if g <= 1e-9:
                ok = False
                break
            gains.append(g)
        if not ok:
            continue
        obj = float(np.sum(np.log(gains)))
        if obj > best_obj:
            best_obj, best_alloc = obj, alloc
    if best_alloc is None:
        best_alloc = {a.name: total_resource * wi / w.sum() for a, wi in zip(agents, w)}
    return best_alloc, d


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def jain_fairness(values):
    v = np.array(values, dtype=float)
    if np.all(v == 0):
        return 1.0
    return float((v.sum() ** 2) / (len(v) * np.sum(v ** 2)))


def evaluate(alloc, agents, total_resource):
    sat, served_total, outcome = [], 0.0, 0.0
    for a in agents:
        got = alloc[a.name]
        served_total += min(got, a.demand)
        sat.append(min(got / a.demand, 1.0))
        outcome += a.value(got)
    served_ratio = served_total / sum(a.demand for a in agents)
    return {
        "response_time_min": 60.0 / (1.0 + 1.8 * served_ratio),
        "utilisation": min(served_total / total_resource, 1.0),
        "fairness_index": jain_fairness(sat),
        "outcome_score": outcome,
        "mean_satisfaction": float(np.mean(sat)),
    }


# ---------------------------------------------------------------------------
# Scenario / timeline / sensitivity
# ---------------------------------------------------------------------------
def run_scenario(severity, total_resource, coop_incentive, seed=3):
    rng = np.random.default_rng(seed)
    agents = build_agents(severity, coop_incentive, rng)
    phi, shap_alloc = shapley_values(agents, total_resource)
    nash_alloc, _ = nash_bargaining(agents, total_resource, rng=rng)
    shap_m = evaluate(shap_alloc, agents, total_resource)
    nash_m = evaluate(nash_alloc, agents, total_resource)
    return agents, phi, shap_alloc, nash_alloc, shap_m, nash_m


def simulate_timeline(steps, severity0, total_resource, coop_incentive, seed=7):
    rng = np.random.default_rng(seed)
    severity, coop_level = severity0, coop_incentive
    rows = []
    for t in range(steps):
        severity = float(np.clip(severity + rng.normal(0, 0.05), 0.05, 1.0))
        pull = (coop_incentive - coop_level) * (0.15 + 0.25 * severity)
        coop_level = float(np.clip(coop_level + pull + rng.normal(0, 0.03), 0, 1))
        agents = build_agents(severity, coop_level, rng)
        _, shap_alloc = shapley_values(agents, total_resource)
        m = evaluate(shap_alloc, agents, total_resource)
        rows.append({
            "t": t, "severity": severity, "cooperation": coop_level,
            "competition": 1 - coop_level, "fairness_index": m["fairness_index"],
            "response_time_min": m["response_time_min"], "utilisation": m["utilisation"],
            "outcome_score": m["outcome_score"],
        })
    return pd.DataFrame(rows)


def sensitivity_fairness_efficiency(total_resource, n_mc=120, seed=11):
    rng = np.random.default_rng(seed)
    coop_grid = np.linspace(0.0, 1.0, 11)
    records = []
    for coop in coop_grid:
        for _ in range(n_mc):
            severity = float(np.clip(rng.beta(2.5, 2.5), 0.05, 1.0))
            agents = build_agents(severity, coop, rng)
            _, alloc = shapley_values(agents, total_resource)
            m = evaluate(alloc, agents, total_resource)
            records.append({"coop_incentive": coop, **m})
    df = pd.DataFrame(records)
    summary = df.groupby("coop_incentive").mean(numeric_only=True).reset_index()
    return df, summary
