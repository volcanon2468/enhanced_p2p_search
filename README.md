# Enhanced_P2P_Search

**Adaptive Reinforced Intelligent Agent for Peer-to-Peer Resource Discovery**

A self-learning search algorithm for peer-to-peer networks that combines UCB1 bandit scoring, temporal-difference credit propagation, Boltzmann-annealed action selection, adaptive weight tuning, and bounded BFS flood fallback — all without oracle knowledge of resource locations.

---

## Overview

Enhanced_P2P_Search is a novel routing agent for decentralized peer-to-peer networks. Given a network of nodes where only a small fraction hold a queried resource, the agent must locate that resource by walking from node to node, using only locally observable information (its current position, neighbor degree, and neighbor capacity). Unlike static heuristics, Enhanced_P2P_Search **learns from every query** and improves its routing decisions over time via reinforcement learning, while remaining fully honest — it never has access to information about where the resource is located until it physically visits a node.

The repository includes:

- A complete, dependency-light reference implementation (`Enhanced_P2P_Search.py`)
- Two honest baseline algorithms (random walk, degree/capacity-biased walk) for comparison
- A unified benchmark harness that runs all three algorithms on identical network conditions
- Auto-generated visualizations of comparative performance

---

## Why This Exists

Most P2P search literature either:

1. Uses **oracle-biased heuristics** that secretly encode resource location into the routing weight (not realistic — a real network cannot know this in advance), or
2. Uses **static heuristics** (pure random walk, degree-biased walk) that never adapt or learn from past queries, or
3. Uses **learning-based routing** in isolation, without combining it with proven exploration/exploitation theory (UCB1), discounted path credit (TD-learning), or a principled cold-start-to-convergence temperature schedule.

Enhanced_P2P_Search combines all of these into a single coherent agent, using only mathematically justified components — nothing here is asserted without a reference or a first-principles derivation.

---

## How It Works

1. **Network model** — a Barabási-Albert scale-free graph (`m=3`, mean degree 6) models realistic P2P topology: a few high-degree hub nodes, most nodes with few connections.

2. **Step budget** — `max_steps` is derived from the proven BA graph diameter formula `O(log N / log log N)`, scaled by average degree and an empirical walk-inefficiency constant. This means the agent's search budget scales correctly regardless of network size.

3. **Scoring** — at every hop, each unvisited, live neighbor is scored using a weighted sum of three signals:
   - **Degree score** — preference for high-connectivity hub nodes
   - **UCB1 score** — a learned score combining exploitation (past success) and an exploration bonus that shrinks as a node is tried more (Auer et al., 2002)
   - **Capacity score** — a sigmoid-normalized comparison of node service capacity

4. **Selection** — the next hop is chosen via Boltzmann (softmax) selection with a temperature that anneals exponentially from exploratory (T=2.0) to exploitative (T=0.2) across the query sequence.

5. **Learning** — after each query, Temporal-Difference credit is propagated backward along the walked path, with reward discounted by `gamma=0.9` per hop — nodes closer to the found resource receive higher credit. Failed queries decay Q-values proportionally rather than erasing them.

6. **Fallback** — if the agent hits a dead end (no unvisited, live neighbors), a bounded breadth-first flood search (depth 3) is triggered before declaring failure.

7. **Self-tuning** — the three scoring weights adapt automatically based on a rolling window of recent success rate and hop count, keeping the agent balanced between exploration and efficient routing.

A full, beginner-friendly walkthrough of every mechanism and the reasoning behind it is available in [`Enhanced_P2P_Search_Explanation.md`](./Enhanced_P2P_Search_Explanation.md).

---

## Repository Structure

```text
.
├── Enhanced_P2P_Search.py                 # Complete reference implementation
├── Enhanced_P2P_Search_benchmark.png      # Generated benchmark chart (produced on run)
└── README.md                              # This file
```

---

## Installation

```bash
git clone https://github.com/<your-username>/Enhanced_P2P_Search.git
cd Enhanced_P2P_Search
pip install -r requirements.txt
```

**Requirements:**

```text
networkx
numpy
matplotlib
```

---

## Usage

Run the full benchmark (creates a 1,000-node network, runs 600 queries per algorithm, prints results, saves a comparison chart):

```bash
python Enhanced_P2P_Search.py
```

**Example output:**

```text
Random Walk success=85.0% avg_hops=21.33 overhead=21.52
Biased Walk success=96.7% avg_hops=13.81 overhead=14.20
Enhanced_P2P_Search success=91.0% avg_hops=18.08 overhead=19.08

Enhanced_P2P_Search first-100: 90.0% success, 19.53 avg hops
Enhanced_P2P_Search last-100: 95.0% success, 14.76 avg hops
```

### Using Enhanced_P2P_Search in your own code

```python
from Enhanced_P2P_Search import create_network, adaptive_max_steps, make_ucb_table, aria_p2p_search

G = create_network(num_nodes=1000, resource_prob=0.03)
max_hops = adaptive_max_steps(G)
max_degree = max(d for _, d in G.degree())
ucb_table = make_ucb_table()
weights = [0.3, 0.5, 0.2]

found, hops, overhead, path = aria_p2p_search(
    G,
    start_node=0,
    query_type="default",
    ucb_table=ucb_table,
    weights=weights,
    temperature=1.0,
    max_hops=max_hops,
    max_degree=max_degree
)

print(found, hops, overhead, path)
```

Reuse the same `ucb_table` across multiple calls to let the agent accumulate learning across queries — this is what makes Enhanced_P2P_Search adaptive rather than stateless.

---

## Benchmark Methodology

All three algorithms (random walk, biased walk, Enhanced_P2P_Search) are evaluated:

- On the **same generated network** per run (seeded for reproducibility)
- From the **same starting nodes**, in the **same order**
- With **identical churn simulation** (each neighbor independently available with probability 0.95 per step)
- Recording metrics for **both successes and failures** (unconditional averages — a common flaw in prior P2P search evaluations is averaging hop count only over successful queries, which produces misleadingly optimistic numbers)

This ensures the reported comparison reflects genuine algorithmic differences rather than experimental setup bias.

---

## Key Design Decisions

| Decision | Reasoning |
|-----------|-----------|
| No oracle resource-weighting in any algorithm | A real network cannot know where a resource is before visiting a node — this must never leak into scoring |
| `t_global` as a single shared clock across all UCB selections | Required by the UCB1 convergence proof; a per-node clock breaks the exploration/exploitation guarantee |
| TD credit excludes the start node and flood-found node | Neither was chosen by the UCB mechanism — crediting them would corrupt the learned Q-values |
| `max_steps` derived from BA diameter theory | A fixed step budget is either wasteful (small networks) or insufficient (large networks) |
| Softmax with `max`-subtraction stability trick | Prevents floating-point overflow; mathematically identical to the unstabilized formula |
| Weight clipping to `[0.05, 0.80]` | Prevents any single scoring component from being silenced or from totally dominating |

---

## Limitations & Future Work

- Currently evaluated only on Barabási-Albert topologies; performance on other graph models (e.g. random geometric, small-world) is untested
- `query_type` is a placeholder for multi-resource-class learning; the current benchmark uses a single query type only
- Churn model is a simplified per-step Bernoulli process rather than a time-based node join/leave simulation
- No distributed/networked implementation yet — this is a single-process simulation

Contributions addressing any of the above are welcome.

---

## References

- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning, 47(2-3), 235-256.
- Barabási, A.-L., & Albert, R. (1999). *Emergence of Scaling in Random Networks*. Science, 286(5439), 509-512.
- Bollobás, B., Riordan, O., Spencer, J., & Tusnády, G. (2001). *The Degree Sequence of a Scale-Free Random Graph Process*. Random Structures & Algorithms, 18(3), 279-290.
- Lv, Q., Cao, P., Cohen, E., Li, K., & Shenker, S. (2002). *Search and Replication in Unstructured Peer-to-Peer Networks*. ACM SIGMETRICS.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

---
