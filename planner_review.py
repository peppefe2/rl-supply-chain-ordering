"""Weekly review of the proposed orders: accept them or type your own.

    python planner_review.py                       interactive, 30 weeks
    python planner_review.py --overrides mine.csv  replay overrides from a file

The file has the columns week, tier, order. At the end the script runs the same weeks again
without the overrides, so the planner sees what the changes cost or saved.
"""
import argparse
import csv

from agents import Blend
from evaluate import experts
from supply_chain import TIERS, SupplyChain, make_scenario

NAMES = ("Retailer", "Wholesaler", "Distributor", "Factory", "Components")


def warning(chain, orders, tier):
    """Flag a very small order when the tier is short of stock."""
    short = chain.stock[0, tier] - chain.backlog[0, tier] < chain.incoming[0, tier]
    if short and orders[0, tier] < 0.25 * chain.incoming[0, tier]:
        return "  <- small order, low stock"
    return ""


def show(chain, orders):
    print(f"\nWeek {chain.week}, customer demand {chain.incoming[0, 0]:.0f}")
    print(f"{'':12s}{'stock':>8s}{'backlog':>9s}{'on order':>10s}{'proposal':>10s}")
    for i in range(TIERS):
        print(f"{NAMES[i]:12s}{chain.stock[0, i]:8.0f}{chain.backlog[0, i]:9.0f}"
              f"{chain.on_order[0, i]:10.0f}{orders[0, i]:10.0f}{warning(chain, orders, i)}")


def ask():
    """Return {tier: order} typed by the planner. Enter accepts everything."""
    changes = {}
    while True:
        text = input("Enter to accept, or 'tier order' (0 is the retailer): ").split()
        if not text:
            return changes
        try:
            tier, order = int(text[0]), float(text[1])
            if not 0 <= tier < TIERS or order < 0:
                raise ValueError
        except (ValueError, IndexError):
            print("Not understood. Example: 1 120")
            continue
        changes[tier] = order


def run(policy, scenario, choose, verbose=False):
    """`choose(week)` returns the overrides of that week. Returns total cost and the log."""
    chain, log, cost = SupplyChain(scenario), [], 0.0
    policy.reset(1)
    while not chain.done:
        chain.observe_week()
        cost += chain.cost.sum()
        proposal = policy.orders(chain)
        if verbose:
            show(chain, proposal)
        final = proposal.copy()
        for tier, order in choose(chain.week).items():
            log.append((chain.week, tier, round(float(proposal[0, tier]), 1), order))
            final[0, tier] = order
        chain.place_orders(final)
    return cost, log


def read_overrides(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(int(row["week"]), {})[int(row["tier"])] = float(row["order"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weeks", type=int, default=30)
    parser.add_argument("--scenario", type=int, default=7)
    parser.add_argument("--stability", type=float, default=0.5, help="weight of the stability expert")
    parser.add_argument("--overrides")
    args = parser.parse_args()

    scenario = make_scenario(1, args.weeks, args.scenario, disruption=1.0)
    policy = Blend(*experts(0), args.stability)
    if args.overrides:
        planned = read_overrides(args.overrides)
        cost, log = run(policy, scenario, lambda week: planned.get(week, {}))
    else:
        cost, log = run(policy, scenario, lambda week: ask(), verbose=True)
    alone, _ = run(policy, scenario, lambda week: {})

    print(f"\nOverrides: {len(log)}")
    for week, tier, proposed, chosen in log:
        print(f"  week {week}, {NAMES[tier]}: proposed {proposed:.0f}, ordered {chosen:.0f}")
    print(f"Total cost with your changes: {cost:.0f}")
    print(f"Total cost without them:      {alone:.0f}")


if __name__ == "__main__":
    main()
