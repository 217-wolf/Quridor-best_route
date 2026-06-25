import random
from collections import deque
import matplotlib.pyplot as plt
from Parametry_ogl import GRID_SIZE, NUM_WALLS, START, GOAL
from Funkcje_wspolne import (
    all_possible_walls as common_all_possible_walls,
    draw_grid_common,
    random_feasible_solution,
    shortest_path as common_shortest_path,
)

TABU_SIZE = 101 
ITERATIONS = 10_000 
NEIGHBORS_PER_ITER = 49


#Generowanie ścian na planszy
def all_possible_walls(n):
    return common_all_possible_walls(n)

ALL_WALLS = all_possible_walls(GRID_SIZE)

def shortest_path(blocked_walls):
    return common_shortest_path(blocked_walls, GRID_SIZE, START, GOAL)

def random_solution():
    return random_feasible_solution(ALL_WALLS, NUM_WALLS, GRID_SIZE, START, GOAL)

def generate_neighbor(solution):

    solution = set(solution)
    removed_wall = random.choice(list(solution))
    available = list(set(ALL_WALLS) - solution)
    added_wall = random.choice(available)
    solution.remove(removed_wall)
    solution.add(added_wall)
    move = (removed_wall, added_wall)
    return solution, move

#główny algorytm Tabu Search
def tabu_search():

    current_solution = random_solution()
    current_score, _ = shortest_path(current_solution)

    best_solution = set(current_solution)
    best_score = current_score

    tabu_list = []

    history = []

    print("START SCORE:", current_score)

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
            f"ITER {iteration+1:3d} | "
            f"CURRENT = {current_score:3d} | "
            f"BEST = {best_score:3d}"
        )

    return best_solution, best_score, history

def draw_grid(blocked_walls, path):
    draw_grid_common(
        blocked_walls,
        path,
        grid_size=GRID_SIZE,
        start=START,
        goal=GOAL,
        title="Tabu Search - Best Solution",
        point_size=7,
        wall_width=6,
    )
    return

# WYKRES Postępu Konwergencji

def draw_convergence(history):

    plt.figure(figsize=(10, 5))

    plt.plot(history)

    plt.xlabel("Iteracje")
    plt.ylabel("Najlepszy wynik Tabu Search")
    plt.title("Tabu Search - Postęp konwergencji")

    plt.grid(True)

    plt.show()
