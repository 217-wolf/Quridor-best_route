import random
import math
from collections import deque
import matplotlib.pyplot as plt
from Parametry_ogl import GRID_SIZE, NUM_WALLS, START, GOAL
from Funkcje_wspolne import (
    all_possible_walls as common_all_possible_walls,
    draw_grid_common,
    random_feasible_solution,
    shortest_path as common_shortest_path,
)

ITERATIONS = 100_000
START_TEMP = 10
END_TEMP = 0.02
COOLING_RATE = 0.9999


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
    return solution

def simulated_annealing():

    current_solution = random_solution()
    current_score, _ = shortest_path(current_solution)
    best_solution = set(current_solution)
    best_score = current_score

    temperature = START_TEMP
    history = []
    print("START SCORE:", current_score)

    for iteration in range(ITERATIONS):
        neighbor = generate_neighbor(current_solution)
        neighbor_score, _ = shortest_path(neighbor)
        # pomijamy rozwiązania bez ścieżki
        if neighbor_score == float('inf'):
            continue

        delta = neighbor_score - current_score

    # akceptacja ruchu

        # lepsze rozwiązanie
        if delta > 0:
            current_solution = neighbor
            current_score = neighbor_score

        else:
            probability = math.exp(delta / temperature)
            if random.random() < probability:
                current_solution = neighbor
                current_score = neighbor_score

        if current_score > best_score:
            best_solution = set(current_solution)
            best_score = current_score

        history.append(best_score)

        print(
            f"ITER {iteration+1:5d} | "
            f"TEMP = {temperature:8.4f} | "
            f"CURRENT = {current_score:3d} | "
            f"BEST = {best_score:3d}")


        temperature *= COOLING_RATE

        if temperature < END_TEMP:
            break

    return best_solution, best_score, history

def draw_grid(blocked_walls, path):
    draw_grid_common(
        blocked_walls,
        path,
        grid_size=GRID_SIZE,
        start=START,
        goal=GOAL,
        title="Simulated Annealing - Best Solution",
        point_size=5,
        wall_width=5,
    )
    return

def draw_convergence(history):

    plt.figure(figsize=(10, 5))
    plt.plot(history)
    plt.xlabel("Iteracje")
    plt.ylabel("Najlepszy wynik")
    plt.title("Simulated Annealing - Postęp konwergencji")
    plt.grid(True)
    plt.show()
