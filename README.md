# Ordering under disruption: two RL experts, one planner

A small, reproducible demo of the idea behind my Master's thesis. Two reinforcement learning agents propose the weekly orders of a five-tier supply chain. One is trained for low cost, the other for stable orders. The planner chooses how much weight each one gets, and can override any order.

This is a simplified rewrite. The thesis model is larger and its code is not public, so the numbers below belong to this demo and should not be read as the thesis results.

![Cost against bullwhip for the RL experts and the heuristics](results/tradeoff.png)

## What came out

All policies face the same 500 demand histories without disruption, and the same 500 with one. None of them was used for training or tuning. RL rows are averages over three training seeds.

**One disruption per run**

| Policy | Weekly cost | Bullwhip | Served on time | Recovery (weeks) |
|---|---|---|---|---|
| MRP, local demand | 837 | 2.00 | 89.2% | 6.9 |
| MRP, shared demand | 807 | 1.48 | 89.9% | 6.7 |
| Echelon base stock | 721 | 1.64 | 95.5% | **4.0** |
| RL, cost expert | **421** | 5.94 | 88.6% | 9.6 |
| RL, blend 50% stability | 520 | 2.72 | 86.9% | 11.4 |
| RL, stability expert | 760 | **0.94** | 92.4% | 6.2 |

No policy wins on everything.

- The cost expert is 42% cheaper than the best heuristic (95% interval over the test runs: 40% to 43%), but the variance of its orders is 3.6 times higher.
- The stability expert cuts the bullwhip by 43% (41% to 44%) and costs 5.5% more.
- After a disruption, the echelon rule recovers first. The cost expert holds 43% less stock than that rule, so customers wait longer.

That is the reason for keeping two agents: a single reward would hide the choice between cost and stability, while here the planner makes it. The full tables, with and without disruption, are in [`results/results.md`](results/results.md). Intervals and the spread between training seeds are in [`results/results.json`](results/results.json).

![One disrupted run](results/one_run.png)

The figure shows the first run of the test set.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
python evaluate.py          # rebuilds the tables, under a minute
python plot.py              # rebuilds the figures
python planner_review.py    # review 30 weeks of orders yourself
```

The trained agents are in `models/`. To train one again (about 7 minutes on one CPU core):

```bash
python train.py --expert cost --seed 0
python train.py --expert stability --seed 0
```

To replay a set of overrides and see what they cost or saved:

```bash
python planner_review.py --overrides examples/overrides.csv
```

## How it works

**Simulation** (`supply_chain.py`). Each week the shipments arrive, every tier sees its demand, ships what it can and places an order. Shipping takes two weeks and an order reaches the supplier one week later. A unit in stock costs 1 per week and a unit of backlog costs 5. Customer demand moves around a level that jumps about twice a year. A disruption lasts 4 to 8 weeks and leaves the factory at most 30 units a week, against a demand of about 100.

**Agents** (`agents.py`, `train.py`). Both are PPO policies from Stable-Baselines3 with two layers of 128 units, trained for 5 million weekly decisions. They see stock, backlog, shipments and orders of all five tiers. They are not told when a disruption starts. The order of each tier is smoothed customer demand plus a correction chosen by the agent, up to 100 units either way.

| Expert | Reward, every week |
|---|---|
| Cost | minus holding and backlog cost |
| Stability | the same, minus the squared distance between orders and smoothed demand |

**Blend.** The final proposal is a weighted average of the two, with a weight set by the planner. The thesis combines the agents in a different way, which is not included here.

**Heuristics** (`heuristics.py`). Two versions of an MRP rule and an echelon base stock rule. The last one uses data from the whole chain, as the agents do, so it is the fairest comparison. All three are tuned for cost on separate scenarios, with one safety stock per tier.

**Measures** (`metrics.py`). Bullwhip is the variance of the orders reaching the external source divided by the variance of customer demand. Recovery is the number of weeks from the end of the disruption until customer backlog stays at zero for four weeks in a row.

## Limits

- Demand and disruptions are synthetic, and there is one product and one supplier per tier.
- The agents were tested on the same kind of disruption they were trained on. A longer one, or one at another tier, may break them.
- The heuristics have fixed parameters. A rule that adapts its forecast when demand jumps would probably close part of the cost gap.
- The override works, but nobody has tested it with real planners.

## Credits

The thesis was developed at the University of Calabria and at CIGIP, Universitat Politècnica de València, together with [Lorenzo Lopez](https://www.linkedin.com/in/lorenzo-lopez-14a4a9307/).

Giuseppe Emanuele Ferro
