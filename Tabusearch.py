import random
from Shared_params import GRID_SIZE
from shared_functions import random_feasible_solution, shortest_path, all_possible_walls

TABU_SIZE = 49 
ITERATIONS = 10_000 
NEIGHBORS_PER_ITER = 50
#Condition to make sure neighbors aren't in tabu list
if TABU_SIZE >= NEIGHBORS_PER_ITER:
    NEIGHBORS_PER_ITER = TABU_SIZE + 1

#Generating walls on the board - modifying graph
ALL_WALLS = all_possible_walls(GRID_SIZE)

def generate_neighbor(solution):
    """Function to generate neighbors to current state that are one modification away """
    solution = set(solution)
    removed_wall = random.choice(list(solution))
    available = list(set(ALL_WALLS) - solution)
    added_wall = random.choice(available)
    solution.remove(removed_wall)
    solution.add(added_wall)
    move = (removed_wall, added_wall)
    return solution, move

#Main  - algorithm Tabu Search
def tabu_search():
    """Generating possible solutions, comparing them and after number of iterations finishing.
    Input: Board and number of walls to use
    Output: The best current solution of setting up walls, score of best current solution, history of changing score"""
    current_solution = random_feasible_solution()
    current_score, _ = shortest_path(current_solution)

    best_solution = set(current_solution)
    best_score = current_score

    tabu_list = []

    history = []

    print("Start score =", current_score)

    for iteration in range(ITERATIONS):
        best_neighbor = None
        best_neighbor_score = -1
        best_move = None
        for _ in range(NEIGHBORS_PER_ITER):
            neighbor, move = generate_neighbor(current_solution)
            reverse_move = (move[1], move[0])
            if reverse_move in tabu_list:
                continue
            score, _ = shortest_path(neighbor)
            if score == float('inf'):
                continue

            if score > best_neighbor_score:
                best_neighbor = neighbor
                best_neighbor_score = score
                best_move = move

        if best_neighbor is None:
            continue

        current_solution = best_neighbor
        current_score = best_neighbor_score

        if current_score > best_score:
            best_solution = set(current_solution)
            best_score = current_score

        tabu_list.append(best_move)

        if len(tabu_list) > TABU_SIZE:
            tabu_list.pop(0)

        history.append(best_score)

        print(
            f"Iteration: {iteration+1:3d} | "
            f"Current = {current_score:3d} | "
            f"Best score = {best_score:3d} |"
        )

    return best_solution, best_score, history