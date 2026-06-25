import time
import os
try:
    from docplex.mp.model import Model
except ImportError:
    Model = None

from Parametry_ogl import GRID_SIZE, NUM_WALLS, START, GOAL
from Funkcje_wspolne import (
    all_possible_walls as common_all_possible_walls,
    draw_grid_common,
    iter_neighbors as common_iter_neighbors,
    reconstruct_path_via_bfs as common_reconstruct_path_via_bfs,
)

def all_possible_walls(n):
    return common_all_possible_walls(n)

def iter_neighbors(node, grid_size):
    yield from common_iter_neighbors(node, grid_size)

ALL_WALLS = all_possible_walls(GRID_SIZE)
wall_to_idx = {wall: i for i, wall in enumerate(ALL_WALLS)}


def reconstruct_path_via_bfs(
    blocked_walls,
    grid_size=GRID_SIZE,
    start=START,
    goal=GOAL,
):
    return common_reconstruct_path_via_bfs(blocked_walls, grid_size, start, goal)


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
            "Brak pakietu docplex. Zainstaluj docplex oraz lokalny runtime IBM CPLEX"
        )

    start = start if start is not None else (0, grid_size // 2)
    goal = goal if goal is not None else (grid_size - 1, grid_size // 2)

    all_walls = all_possible_walls(grid_size)
    wall_to_idx_local = {wall: i for i, wall in enumerate(all_walls)}
    big_m = grid_size * grid_size
    
    print("Tworzenie modelu CPLEX: "
        f"grid={grid_size}x{grid_size}, sciany={num_walls}, start={start}, goal={goal}")
    mdl = Model("MaxMinShortestPath_Interdiction_CPLEX")
    # mdl.parameters.threads = os.cpu_count() - 1 # na prawie wszystkich rdzeniach

    wall_vars = {
        wall: mdl.binary_var(name=f"wall_{wall_to_idx_local[wall]}")
        for wall in all_walls}
    distance = {
        (x, y): mdl.continuous_var(lb=0, ub=big_m, name=f"dist_{x}_{y}")
        for x in range(grid_size)
        for y in range(grid_size)}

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

    for wall in all_walls:
        u, v = wall
        mdl.add_constraint(flow[(u, v)] <= 1 - wall_vars[wall])
        mdl.add_constraint(flow[(v, u)] <= 1 - wall_vars[wall])

    mdl.add_constraint(distance[start] == 0)
    for wall in all_walls:
        u, v = wall
        mdl.add_constraint(distance[v] - distance[u] <= 1 + big_m * wall_vars[wall])
        mdl.add_constraint(distance[u] - distance[v] <= 1 + big_m * wall_vars[wall])

    mdl.maximize(distance[goal])

    mdl.parameters.mip.tolerances.mipgap = mip_gap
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
    path_length, path = reconstruct_path_via_bfs(blocked_walls, grid_size, start, goal)
    model_score = solution.get_value(distance[goal])
    is_consistent = abs(model_score - path_length) <= 1e-5

    print(f"Status CPLEX: {solve_status}")
    print(f"Wartosc modelu Cplex: {model_score:.6g}")
    print(f"Weryfikacja BFS najkrotszej sciezki: {path_length}")
    print(f"Zgodnosc modelu z BFS: {'TAK' if is_consistent else 'NIE'}")

    if not is_consistent:
        return None, None, None

    return blocked_walls, path, path_length


def draw_grid(
    blocked_walls,
    path,
    score,
    grid_size=GRID_SIZE,
    start=START,
    goal=GOAL,
):
    draw_grid_common(
        blocked_walls,
        path,
        score=score,
        grid_size=grid_size,
        start=start,
        goal=goal,
        title="Cplex max-min shortest path",
        point_size=7,
        wall_width=6,
    )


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
        print(f"Nie mozna uruchomic Cplex: {exc}")
        return False

    if blocked_walls is None:
        return False

    print("\nWyniki")
    print(f"Optymalna dlugosc najkrotszej sciezki: {score}")
    print(f"Liczba wygenerowanych scian: {len(blocked_walls)} / {num_walls}")
    print(f"Dlugosc zwroconej sciezki: {len(path)} pol")

    if draw:
        draw_grid(blocked_walls, path, score, grid_size, start, goal)

    return True
