from heapq import heappop, heappush
def a_star_search(graph: dict, start: str, goal: str, heuristic_values: dict):
    open_list = [(heuristic_values[start], 0, start)]  # (f, g, node)
    parent = {start: None}
    g_cost = {start: 0}  # Actual path cost so far
    while open_list:
        f, g, node = heappop(open_list)
        if node == goal:
            # Reconstruct path
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return g, path  # return both cost and path
        for neighbor, edge_cost in graph.get(node, []):
            tentative_g = g + edge_cost
            tentative_f = tentative_g + heuristic_values[neighbor]
            # If this path to neighbor is better, record it
            if neighbor not in g_cost or tentative_g < g_cost[neighbor]:
                g_cost[neighbor] = tentative_g
                parent[neighbor] = node
                heappush(open_list, (tentative_f, tentative_g, neighbor))
    return -1, []  # No path found
 # -------- User Input Section -------
def get_user_input():
    graph = {}
    heuristic_values = {}
    n = int(input("Enter number of nodes: "))
    print("\nEnter heuristic values:")
    for _ in range(n):
        node, h = input("Node and heuristic value (e.g., A 5): ").split()
        heuristic_values[node] = int(h)
    print("\nEnter graph edges (node neighbor cost). Type 'done' to stop:")
    while True:
        entry = input("Edge (e.g., A B 4): ")
        if entry.lower() == "done":
            break
        u, v, c = entry.split()
        c = int(c)
        if u not in graph:
            graph[u] = []
        graph[u].append((v, c))
    start = input("\nEnter start node: ")
    goal = input("Enter goal node: ")
    return graph, heuristic_values, start, goal

if __name__ == "__main__":
    graph, heuristic_values, start, goal = get_user_input()
    result, path = a_star_search(graph, start, goal, heuristic_values)
    if result != -1:
        print(f"\nShortest path cost from {start} to {goal}: {result}")
        print("Path:", " -> ".join(path))
    else:
        print(f"\nNo path found from {start} to {goal}.")
