"""Compare the heuristics and the RL experts on scenarios that none of them has seen.

    python evaluate.py

Every policy faces the same customer demand and the same disruptions. Results are averaged
over the training seeds, and nothing is picked by hand. Writes results/results.json and
results/results.md.
"""
import json
from pathlib import Path

import numpy as np

from agents import Blend, Expert
from heuristics import MRP, EchelonBaseStock, tune
from metrics import bullwhip, fill_rate, recovery_weeks, weekly_cost
from supply_chain import make_scenario, simulate

WEEKS = 104
RUNS = 500
TUNING_SEED = 1          # used only to tune the heuristics
TEST_SEED = 2027         # used only here
TRAINED = (0, 1, 2)
WEIGHTS = (0.25, 0.5, 0.75)
REFERENCE = "Echelon base stock"
HEURISTICS = {
    "MRP, local demand": lambda alpha, safety_weeks: MRP(alpha, safety_weeks, shared=False),
    "MRP, shared demand": lambda alpha, safety_weeks: MRP(alpha, safety_weeks, shared=True),
    REFERENCE: EchelonBaseStock,
}


def measure(policy, scenario):
    history = simulate(policy, scenario)
    values = {
        "cost": weekly_cost(history),
        "bullwhip": bullwhip(history, scenario),
        "fill_rate": fill_rate(history, scenario),
    }
    if (scenario.start >= 0).all():
        values["recovery"] = recovery_weeks(history, scenario)
    return values


def experts(seed, folder="models"):
    return (Expert(f"{folder}/stability_seed{seed}"), Expert(f"{folder}/cost_seed{seed}"))


def policies(settings):
    """Name -> list of policies, one per training seed. The heuristics have nothing random."""
    out = {name: [build(**settings[name])] for name, build in HEURISTICS.items()}
    out["RL, cost expert"] = [experts(k)[1] for k in TRAINED]
    for w in WEIGHTS:
        out[f"RL, blend {w:.0%} stability"] = [Blend(*experts(k), w) for k in TRAINED]
    out["RL, stability expert"] = [experts(k)[0] for k in TRAINED]
    return out


def summarise(per_seed, reference):
    """Mean, range across training seeds, and difference from the reference with its 95% interval."""
    out = {}
    for metric in reference:
        stack = np.stack([values[metric] for values in per_seed])     # (training seeds, runs)
        gap = stack.mean(axis=0) - reference[metric]                  # same runs, so paired
        half = 1.96 * gap.std(ddof=1) / np.sqrt(len(gap))
        base = reference[metric].mean()
        out[metric] = {
            "mean": float(stack.mean()),
            "seed_min": float(stack.mean(axis=1).min()),
            "seed_max": float(stack.mean(axis=1).max()),
            "vs_reference_pct": float(100 * gap.mean() / base),
            "vs_reference_pct_ci": [float(100 * (gap.mean() - half) / base),
                              float(100 * (gap.mean() + half) / base)],
        }
    return out


def table(results, case):
    head = "| Policy | Weekly cost | Bullwhip | Served on time |"
    rule = "|---|---|---|---|"
    if case == "disruption":
        head, rule = head + " Recovery (weeks) |", rule + "---|"
    lines = [head, rule]
    for name, r in results[case].items():
        line = (f"| {name} | {r['cost']['mean']:.0f} | {r['bullwhip']['mean']:.2f} | "
                f"{r['fill_rate']['mean']:.1%} |")
        if case == "disruption":
            line += f" {r['recovery']['mean']:.1f} |"
        lines.append(line)
    return "\n".join(lines)


def main():
    tuning = make_scenario(200, WEEKS, TUNING_SEED, disruption=0.5)
    lowest_cost = lambda history, scenario: weekly_cost(history).mean()
    settings = {name: tune(build, tuning, lowest_cost) for name, build in HEURISTICS.items()}
    results = {}
    for case, disruption in (("normal", 0.0), ("disruption", 1.0)):
        scenario = make_scenario(RUNS, WEEKS, TEST_SEED, disruption)
        measured = {name: [measure(p, scenario) for p in group]
                    for name, group in policies(settings).items()}
        reference = measured[REFERENCE][0]
        results[case] = {name: summarise(group, reference) for name, group in measured.items()}

    Path("results").mkdir(exist_ok=True)
    text = "\n\n".join(f"### {case.capitalize()}\n\n{table(results, case)}" for case in results)
    Path("results/results.md").write_text(text + "\n")
    Path("results/results.json").write_text(
        json.dumps({"reference": REFERENCE, "heuristic_settings": settings, "results": results}, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
