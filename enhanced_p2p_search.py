import networkx as nx
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import math


def create_network(num_nodes, resource_prob=0.1, capacity_range=(1, 10)):
    G = nx.barabasi_albert_graph(num_nodes, 3)
    for node in G.nodes():
        G.nodes[node]['resource'] = random.random() < resource_prob
        G.nodes[node]['capacity'] = random.randint(*capacity_range)
    return G


def adaptive_max_steps(G, beta=3.0):
    N = G.number_of_nodes()
    if N <= 1:
        return 10
    log_n = math.log2(N)
    log_log_n = math.log2(log_n + 1)
    diameter_est = log_n / (log_log_n + 1e-9)
    return max(20, int(beta * diameter_est * 6))


def make_ucb_table():
    return {
        'Q': defaultdict(lambda: defaultdict(float)),
        'N': defaultdict(lambda: defaultdict(int)),
        't_global': 0
    }


def ucb1_score(ucb_table, node, query_type):
    Q = ucb_table['Q'][node][query_type]
    N = ucb_table['N'][node][query_type]
    t = ucb_table['t_global']
    return Q + math.sqrt(2 * math.log(t + 1) / (N + 1))


def propagate_td(walk_path, query_type, ucb_table, alpha=0.1, gamma=0.9, reward=1.0):
    t = len(walk_path) - 1
    for i, node in enumerate(walk_path):
        td_reward = reward * (gamma ** (t - i))
        Q_old = ucb_table['Q'][node][query_type]
        ucb_table['Q'][node][query_type] += alpha * (td_reward - Q_old)
        ucb_table['N'][node][query_type] += 1


def boltzmann_select(candidates, scores, temperature):
    T = max(temperature, 1e-9)
    s = np.array(scores, dtype=float)
    s -= s.max()
    e = np.exp(s / T)
    p = e / e.sum()
    return candidates[np.random.choice(len(candidates), p=p)]


def flood_bfs(origin, depth, global_visited, G, p_live=0.95):
    frontier = deque([origin])
    flood_visited = set()
    messages = 0
    for _ in range(depth):
        next_frontier = deque()
        while frontier:
            node = frontier.popleft()
            for nbr in G.neighbors(node):
                if (nbr not in global_visited
                        and nbr not in flood_visited
                        and random.random() < p_live):
                    messages += 1
                    if G.nodes[nbr]['resource']:
                        return nbr, messages
                    next_frontier.append(nbr)
                    flood_visited.add(nbr)
        frontier = next_frontier
        if not frontier:
            break
    return None, messages


def update_weights(weights, recent_success_rate, recent_avg_hops, max_hops):
    w = list(weights)
    if recent_success_rate < 0.4:
        delta = min(0.05, 0.80 - w[1])
        w[1] += delta
        total_other = w[0] + w[2]
        if total_other > 0:
            scale = (1.0 - w[1]) / total_other
            w[0] *= scale
            w[2] *= scale
    elif recent_avg_hops > 0.7 * max_hops:
        delta = min(0.03, 0.80 - w[0])
        w[0] += delta
        total_other = w[1] + w[2]
        if total_other > 0:
            scale = (1.0 - w[0]) / total_other
            w[1] *= scale
            w[2] *= scale
    else:
        target = np.array([1/3, 1/3, 1/3])
        w = (0.95 * np.array(w) + 0.05 * target).tolist()
    w = [max(0.05, min(0.80, x)) for x in w]
    total = sum(w)
    return [x / total for x in w]


def Enhanced_p2p_search(G, start_node, query_type, ucb_table, weights,
                    temperature, max_hops, max_degree, p_live=0.95):
    current = start_node
    path = [current]
    global_visited = {current}
    hops = 0
    flood_msgs = 0

    while hops < max_hops:
        if G.nodes[current]['resource']:
            propagate_td(path[1:], query_type, ucb_table, reward=1.0)
            return True, hops, len(global_visited) + flood_msgs, path

        candidates = [n for n in G.neighbors(current)
                      if n not in global_visited
                      and random.random() < p_live]

        if candidates:
            cap_c = G.nodes[current]['capacity']
            scores = []
            for n in candidates:
                d_s   = G.degree(n) / max_degree
                u_s   = ucb1_score(ucb_table, n, query_type)
                cap_n = G.nodes[n]['capacity']
                c_s   = cap_n / (cap_n + cap_c)
                scores.append(weights[0]*d_s + weights[1]*u_s + weights[2]*c_s)
            next_node = boltzmann_select(candidates, scores, temperature)
            ucb_table['t_global'] += 1
            global_visited.add(next_node)
            path.append(next_node)
            current = next_node
            hops += 1

        else:
            flood_node, msgs = flood_bfs(current, 3, global_visited, G, p_live)
            flood_msgs += msgs
            if flood_node:
                path.append(flood_node)
                propagate_td(path[1:-1], query_type, ucb_table, reward=1.0)
                return True, hops, len(global_visited) + flood_msgs, path
            else:
                break

    propagate_td(path[1:], query_type, ucb_table, reward=0.0)
    return False, max_hops, len(global_visited) + flood_msgs, path


def random_walk_search(G, start_node, max_hops, p_live=0.95):
    current = start_node
    visited = {current}
    for step in range(max_hops):
        if G.nodes[current]['resource']:
            return True, step, len(visited)
        neighbors = [n for n in G.neighbors(current)
                     if n not in visited and random.random() < p_live]
        if not neighbors:
            break
        current = random.choice(neighbors)
        visited.add(current)
    return False, max_hops, len(visited)


def biased_walk_search(G, start_node, max_hops, p_live=0.95):
    current = start_node
    visited = {current}
    for step in range(max_hops):
        if G.nodes[current]['resource']:
            return True, step, len(visited)
        candidates = [n for n in G.neighbors(current)
                      if n not in visited and random.random() < p_live]
        if not candidates:
            break
        cap_c = G.nodes[current]['capacity']
        raw_weights = []
        for n in candidates:
            cap_n = G.nodes[n]['capacity']
            raw_weights.append(max(G.degree(n) * (cap_n / (cap_n + cap_c)), 1e-9))
        total = sum(raw_weights)
        probs = [w / total for w in raw_weights]
        current = random.choices(candidates, weights=probs)[0]
        visited.add(current)
    return False, max_hops, len(visited)


def simulate(G, num_queries=600, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    max_hops   = adaptive_max_steps(G)
    max_degree = max(d for _, d in G.degree())
    start_nodes = [random.choice(list(G.nodes())) for _ in range(num_queries)]

    ucb_table = make_ucb_table()
    weights   = [0.3, 0.5, 0.2]
    T_max, T_min = 2.0, 0.2

    results = {
        'random': {'success': [], 'hops': [], 'overhead': []},
        'biased': {'success': [], 'hops': [], 'overhead': []},
        'Enhanced':   {'success': [], 'hops': [], 'overhead': [], 'weights': []},
    }
    recent_successes = []
    recent_hops      = []

    for i, start in enumerate(start_nodes):
        T = T_max * (T_min / T_max) ** (i / num_queries)

        fr, hr, ohr = random_walk_search(G, start, max_hops)
        results['random']['success'].append(fr)
        results['random']['hops'].append(hr if fr else max_hops)
        results['random']['overhead'].append(ohr)

        fb, hb, ohb = biased_walk_search(G, start, max_hops)
        results['biased']['success'].append(fb)
        results['biased']['hops'].append(hb if fb else max_hops)
        results['biased']['overhead'].append(ohb)

        fa, ha, oha, _ = Enhanced_p2p_search(
            G, start, 'default', ucb_table, weights,
            T, max_hops, max_degree
        )
        results['Enhanced']['success'].append(fa)
        results['Enhanced']['hops'].append(ha if fa else max_hops)
        results['Enhanced']['overhead'].append(oha)
        results['Enhanced']['weights'].append(list(weights))

        recent_successes.append(int(fa))
        recent_hops.append(ha)
        window  = min(20, i + 1)
        sr      = sum(recent_successes[-window:]) / window
        ah      = np.mean(recent_hops[-window:])
        weights = update_weights(weights, sr, ah, max_hops)

    return results, max_hops


def visualize_results(results, max_hops, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Enhanced-P2P v2 vs Baselines', fontsize=13, fontweight='bold')

    colors = {'random': '#e74c3c', 'biased': '#3498db', 'Enhanced': '#2ecc71'}
    labels = {'random': 'Random Walk', 'biased': 'Biased Walk', 'Enhanced': 'Enhanced-P2P v2'}

    ax = axes[0, 0]
    for algo in ['random', 'biased', 'Enhanced']:
        s   = np.array(results[algo]['success'], dtype=float)
        cum = np.cumsum(s) / (np.arange(len(s)) + 1) * 100
        ax.plot(cum, color=colors[algo], label=labels[algo], linewidth=2)
    ax.set_title('Cumulative Success Rate')
    ax.set_xlabel('Query Index')
    ax.set_ylabel('Success Rate (%)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    data  = [results[a]['hops'] for a in ['random', 'biased', 'Enhanced']]
    parts = ax.violinplot(data, positions=[1, 2, 3], showmedians=True)
    for pc, algo in zip(parts['bodies'], ['random', 'biased', 'Enhanced']):
        pc.set_facecolor(colors[algo])
        pc.set_alpha(0.7)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['Random', 'Biased', 'Enhanced-P2P'])
    ax.set_title('Hops Distribution')
    ax.set_ylabel('Hops')
    ax.axhline(max_hops, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    for algo in ['random', 'biased', 'Enhanced']:
        ax.hist(results[algo]['overhead'], bins=25, alpha=0.6,
                color=colors[algo], label=labels[algo], density=True)
    ax.set_title('Message Overhead')
    ax.set_xlabel('Nodes Visited + BFS Messages')
    ax.set_ylabel('Density')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax    = axes[1, 0]
    w_arr = np.array(results['Enhanced']['weights'])
    ax.plot(w_arr[:, 0], color='#e67e22', label='w1 degree',   linewidth=1.5)
    ax.plot(w_arr[:, 1], color='#9b59b6', label='w2 UCB',      linewidth=1.5)
    ax.plot(w_arr[:, 2], color='#1abc9c', label='w3 capacity', linewidth=1.5)
    ax.set_title('Enhanced Weight Adaptation')
    ax.set_xlabel('Query Index')
    ax.set_ylabel('Weight Value')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    window = 20
    for algo in ['random', 'biased', 'Enhanced']:
        h       = np.array(results[algo]['hops'], dtype=float)
        rolling = np.convolve(h, np.ones(window) / window, mode='valid')
        ax.plot(rolling, color=colors[algo], label=labels[algo], linewidth=2)
    ax.set_title(f'Rolling Avg Hops (window={window})')
    ax.set_xlabel('Query Index')
    ax.set_ylabel('Average Hops')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax    = axes[1, 2]
    algos = ['random', 'biased', 'Enhanced']
    names = ['Random Walk', 'Biased Walk', 'Enhanced-P2P v2']
    sr_v  = [np.mean(results[a]['success']) * 100 for a in algos]
    bars  = ax.bar(range(len(algos)), sr_v,
                   color=[colors[a] for a in algos], alpha=0.85, width=0.5)
    ax.bar_label(bars, fmt='%.1f%%', fontsize=10, padding=3)
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels(names)
    ax.set_title('Final Success Rate')
    ax.set_ylabel('Success Rate (%)')
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)

    G = create_network(1000, resource_prob=0.03)
    results, mh = simulate(G, num_queries=600, seed=42)

    for algo, name in [('random', 'Random Walk'), ('biased', 'Biased Walk'), ('Enhanced', 'Enhanced-P2P v2')]:
        sr  = np.mean(results[algo]['success']) * 100
        ah  = np.mean(results[algo]['hops'])
        oh  = np.mean(results[algo]['overhead'])
        print(f"{name:<20} success={sr:.1f}%  avg_hops={ah:.2f}  overhead={oh:.2f}")

    s = results['Enhanced']['success']
    h = results['Enhanced']['hops']
    print(f"\\nEnhanced first-100: {np.mean(s[:100])*100:.1f}% success, {np.mean(h[:100]):.2f} avg hops")
    print(f"Enhanced last-100:  {np.mean(s[-100:])*100:.1f}% success, {np.mean(h[-100:]):.2f} avg hops")

    visualize_results(results, mh, save_path='Enhanced_v2_benchmark.png')