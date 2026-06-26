import time
import os
# Required Cplex from official site of IBM company
try:
    from docplex.mp.model import Model
except ImportError:
    Model = None

from Shared_params import GRID_SIZE, NUM_WALLS, START, GOAL
from shared_functions import all_possible_walls ,draw_grid_common,iter_neighbors,shortest_path

#Generating walls on the board - modifying graph
ALL_WALLS = all_possible_walls(GRID_SIZE)

wall_to_idx = {wall: i for i, wall in enumerate(ALL_WALLS)}

# Solving maximum
def solve_max_path_ilp(
    grid_size=GRID_SIZE,
    num_walls=NUM_WALLS,
    start=None,
    goal=None,
    time_limit=None,
    mip_gap=0.0,
    log_output=True,
    require_optimal=True,
):
    if Model is None:
        raise RuntimeError(
            "Lack of packet docplex. Install docplex and also local runtime IBM CPLEX")

    start = start if start is not None else (0, grid_size // 2)
    goal = goal if goal is not None else (grid_size - 1, grid_size // 2)

    all_walls = all_possible_walls(grid_size)
    wall_to_idx_local = {wall: i for i, wall in enumerate(all_walls)}
    big_m = grid_size * grid_size
    
    print("Creating model CPLEX: "
        f"grid = {grid_size}x{grid_size}, number of walls = {num_walls}, start = {start}, goal = {goal}")
    mdl = Model("Max_Min - ShortestPath_Interdiction_CPLEX")
    # mdl.parameters.threads = os.cpu_count()

    wall_vars = {
        wall: mdl.binary_var(name=f"wall_{wall_to_idx_local[wall]}")
        for wall in all_walls}
    distance = {
        (x, y): mdl.continuous_var(lb=0, ub=big_m, name=f"dist_{x}_{y}")
        for x in range(grid_size)
        for y in range(grid_size)}
    # Flow to force feasible solutions
    flow = {}
    for wall in all_walls:
        u, v = wall
        flow[(u, v)] = mdl.continuous_var(lb=0, ub=1, name=f"flow_{wall_to_idx_local[wall]}_uv")
        flow[(v, u)] = mdl.continuous_var(lb=0, ub=1, name=f"flow_{wall_to_idx_local[wall]}_vu")

    mdl.add_constraint(mdl.sum(wall_vars[wall] for wall in all_walls) == num_walls)

    for x in range(grid_size):
        for y in range(grid_size):
            node = (x, y)
            out_edges = [(node, nxt) for nxt in iter_neighbors(node, grid_size)]
            in_edges = [(nxt, node) for nxt in iter_neighbors(node, grid_size)]
            net_flow = mdl.sum(flow[edge] for edge in out_edges) - mdl.sum(flow[edge] for edge in in_edges)

            if node == start:
                mdl.add_constraint(net_flow == 1)
            elif node == goal:
                mdl.add_constraint(net_flow == -1)
            else:
                mdl.add_constraint(net_flow == 0)
#cutting off nodes of graph
    for wall in all_walls:
        u, v = wall
        mdl.add_constraint(flow[(u, v)] <= 1 - wall_vars[wall])
        mdl.add_constraint(flow[(v, u)] <= 1 - wall_vars[wall])

    mdl.add_constraint(distance[start] == 0)
    for wall in all_walls:
        u, v = wall
        mdl.add_constraint(distance[v] - distance[u] <= 1 + big_m * wall_vars[wall])
        mdl.add_constraint(distance[u] - distance[v] <= 1 + big_m * wall_vars[wall])
#maximazing the path
    mdl.maximize(distance[goal])

    #mdl.parameters.mip.tolerances.mipgap = mip_gap
    mdl.parameters.mip.strategy.probe = 3
    mdl.parameters.emphasis.mip = 3
    if time_limit is not None:
        mdl.parameters.timelimit = time_limit



# --------------------------------- PO formułowaniu modelu ---------------------------------
    print("Rozwiazywanie modelu Cplex")
    start_time = time.time()
    solution = mdl.solve(log_output=log_output)
    elapsed = time.time() - start_time
    print(f"Czas obliczen Cplex: {elapsed:.2f} sekund")

    if not solution:
        print("Brak dopuszczalnego rozwiazania.")
        return None, None, None

    solve_status = str(mdl.solve_details.status)
    if require_optimal and "optimal" not in solve_status.lower():
        print(f"CPLEX zakonczyl bez dowodu optimum: {solve_status}")
        return None, None, None

    blocked_walls = {
        wall
        for wall in all_walls
        if solution.get_value(wall_vars[wall]) > 0.5
    }
    path_length, path = shortest_path(blocked_walls, grid_size, start, goal)
    model_score = solution.get_value(distance[goal])
    is_consistent = abs(model_score - path_length) <= 1e-5

    print(f"Status CPLEX: {solve_status}")
    print(f"Wartosc modelu Cplex: {model_score:.6g}")
    print(f"Weryfikacja BFS najkrotszej sciezki: {path_length}")
    print(f"Zgodnosc modelu z BFS: {'TAK' if is_consistent else 'NIE'}")

    if not is_consistent:
        return None, None, None

    return blocked_walls, path, path_length


def run_experiment(
    grid_size=GRID_SIZE,
    num_walls=NUM_WALLS,
    time_limit=None,
    log_output=True,
    draw=True,
):
    start = (0, grid_size // 2)
    goal = (grid_size - 1, grid_size // 2)

    print("Cplex - maksymalizacja najkrotszej sciezki przeciwnika")

    try:
        blocked_walls, path, score = solve_max_path_ilp(
            grid_size=grid_size,
            num_walls=num_walls,
            start=start,
            goal=goal,
            time_limit=time_limit,
            mip_gap=0.0,
            log_output=log_output,
            require_optimal=True,
        )
    except RuntimeError as exc:
        print(f"Unable to run Cplex: {exc}")
        return False

    if blocked_walls is None:
        return False

    print("\nResults")
    print(f"Optimal length of shortest: {score}")
    print(f"Liczba wygenerowanych scian: {len(blocked_walls)} / {num_walls}")
    print(f"Path length returned: {len(path)} nodes")
#result visualisation
    if draw:
        draw_grid_common(blocked_walls, path, score, grid_size, start, goal)

    return True
if __name__ == "__main__":
    run_experiment(grid_size=5, num_walls=10) #recommended to not go beyond grid_size = 9 (8GB RAM case)
