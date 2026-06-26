import random
import math
from Shared_params import GRID_SIZE
from shared_functions import random_feasible_solution, shortest_path, all_possible_walls


# Paramaters to adjust
START_TEMP = 10 # range recommended from 10 to 100 - depending on cooling rate
END_TEMP = 0.02 #Value cannot be 0 or below
COOLING_RATE = 0.9999 # recommended range from 0.9 to 0.99999

# condition for wrong value
if END_TEMP <= 0:
    END_TEMP = 0.1

#Generating walls on the board - modifying graph
ALL_WALLS = all_possible_walls(GRID_SIZE)

def generate_neighbor(solution):
    solution = set(solution)
    removed_wall = random.choice(list(solution))
    available = list(set(ALL_WALLS) - solution)
    added_wall = random.choice(available)
    solution.remove(removed_wall)
    solution.add(added_wall)
    return solution

# Main function of SA
def simulated_annealing():
    """Input: Board and number of walls to use
    
    Output: Current best solution and its score, history of changes in best score"""
    current_solution = random_feasible_solution()
    current_score, _ = shortest_path(current_solution)
    best_solution = set(current_solution)
    best_score = current_score

    temperature = START_TEMP
    history = []
    print("Start score:", current_score)

    while temperature > END_TEMP:
        neighbor = generate_neighbor(current_solution)
        neighbor_score, _ = shortest_path(neighbor)
        #Path infeasible is ignored
        if neighbor_score == float('inf'):
            continue

        delta = neighbor_score - current_score

    # Acception of move

        # Better solution
        if delta > 0:
            current_solution = neighbor
            current_score = neighbor_score
        #condition to accept worse solution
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
            f"Temperature = {temperature:8.4f} | "
            f"Current = {current_score:3d} | "
            f"Best score = {best_score:3d} |")


        temperature *= COOLING_RATE

        if temperature < END_TEMP:
            break

    return best_solution, best_score, history