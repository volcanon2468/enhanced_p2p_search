Enhanced_P2P_Search(starting_node, max_hops, target_resource):
// Step 1: 
Initialization current_node = starting_node 
hops = 0 
visited_nodes = empty_list 
add current_node to visited_nodes
// Step 2: Search Loop
while hops < max_hops:
    // Check current node for resource
    if current_node has target_resource:
        update_memory(current_node, target_resource)
        return "Resource found at current_node"
    
    // Get unvisited neighbors
    neighbors = get_neighbors(current_node) excluding visited_nodes
    
    if neighbors is not empty:
        // Score each neighbor
        for each neighbor in neighbors:
            degree_score = count_connections(neighbor)
            past_success_score = query_cache_lookup(neighbor, target_resource)
            capability_score = get_processing_power(neighbor)
            total_score = combine_scores(degree_score, past_success_score, capability_score)
            store total_score for neighbor
        
        // Choose next node using softmax with temperature
        probabilities = softmax(total_scores, temperature)
        next_node = select_node(neighbors, probabilities)
        
        // Move to next node
        current_node = next_node
        add current_node to visited_nodes
        hops = hops + 1
    else:
        // No unvisited neighbors, initiate flooding
        found_node = flood_search(current_node, flood_distance, target_resource)
        if found_node is not null:
            update_memory(found_node, target_resource)
            return "Resource found via flooding at found_node"
        else:
            hops = hops + 1  // Continue if possible
    
    // Check termination condition
    if hops >= max_hops:
        return "Resource not found, hop limit reached"
    if no nodes left to explore:
        return "Resource not found, network exhausted"

// Step 3: Memory Update (called if resource found)
update_memory(node, resource):
    for each node in successful_path:
        increment past_success_score for node in query_cache
    adjust_score_weights(degree, past_success, capability)

// Helper Functions
get_neighbors(node): returns list of adjacent nodes
query_cache_lookup(node, resource): returns past success rate
combine_scores(d, p, c): returns weighted sum of inputs
softmax(scores, temp): returns probability distribution
select_node(nodes, probs): returns node based on probabilities
flood_search(node, distance, resource): searches nodes within distance
