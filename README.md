# Enhanced P2P Search Algorithm with Adaptive Learning

This repository contains the Python implementation of the **Enhanced P2P Search Algorithm**, an intelligent resource discovery protocol designed for complex, unstructured Peer-to-Peer networks. It dynamically balances network topologies, capability restrictions, and historical node success rates to drastically reduce network overhead and hop counts.

## Key Features
- **Tripartite Scoring System**: Nodes route queries dynamically using:
  1. **Node Degree (`w_d`)**: Favoring highly connected hubs.
  2. **Past Success (`w_p`)**: A dynamic learning weight based on historical cache hits.
  3. **Node Capacity (`w_c`)**: Avoiding processing bottlenecks.
- **Adaptive Memory Learning**: The algorithm self-adjusts the importance of past success relative to static node connection limits over time.
- **Robustness and Scalability**: Tested rigorously against Scale-free Barabási-Albert topologies, Erdős–Rényi unstructured network models, and physical node churn (device disconnects).

## Repository Structure
- `enhanced_p2p_search.py` - The core implementation, agent logic, memory update functions, and visualization logic. Highly faithful to the theoretical pseudocode.
- `test_enhanced_p2p_search.py` - Intensive test suite covering Baseline, Scalable (1,000+ nodes), Dense, Sparse, and Scarcity scenarios.
- `test_realistic_scenario.py` - Simulates a real-world scale-free network. Implements node architectures (Mobiles, Desktops, Servers), uptime probabilities, and Zipf-distributed resource libraries.
- `test_dynamic_unstructured.py` - A stress-test simulating an unstructured network where nodes continuously join and permanently leave the network in real-time.
