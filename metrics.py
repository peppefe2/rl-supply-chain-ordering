"""Performance measures. Each function returns one value per run."""
import numpy as np

WARMUP = 12    # weeks left out, so the starting stock does not count


def weekly_cost(history):
    return history["cost"][:, WARMUP:].sum(axis=2).mean(axis=1)


def bullwhip(history, scenario):
    """Variance of the orders reaching the external source over variance of customer demand."""
    return history["orders"][:, WARMUP:, -1].var(axis=1) / scenario.demand[:, WARMUP:].var(axis=1)


def fill_rate(history, scenario):
    """Share of customer demand served in the week it arrives. Older backlog is served first."""
    late = np.minimum(history["backlog"][:, WARMUP:, 0], scenario.demand[:, WARMUP:])
    return 1 - late.sum(axis=1) / scenario.demand[:, WARMUP:].sum(axis=1)


def recovery_weeks(history, scenario, calm=4):
    """Weeks from the end of the disruption until customer backlog stays at zero for `calm` weeks.

    Runs that never recover count as the weeks left in the run.
    """
    clear = history["backlog"][:, :, 0] <= 0.5
    out = np.full(scenario.runs, np.nan)
    for r in range(scenario.runs):
        if scenario.start[r] < 0:
            continue
        first = scenario.end[r]
        out[r] = scenario.weeks - first
        for t in range(first, scenario.weeks - calm + 1):
            if clear[r, t:t + calm].all():
                out[r] = t - first
                break
    return out
