from collections import deque
import random
import matplotlib.pyplot as plt
from Shared_params import GRID_SIZE, NUM_WALLS, START, GOAL

# Function for generating walls on board
def all_possible_walls(grid_size=GRID_SIZE):
    walls = []
    for x in range(grid_size):
        for y in range(grid_size):
            if x < grid_size - 1:
                walls.append(tuple(sorted(((x, y), (x + 1, y)))))
            if y < grid_size - 1:
                walls.append(tuple(sorted(((x, y), (x, y + 1)))))
    return walls

#Neihbors of Node - only nodes that are part of the board
def iter_neighbors(node, grid_size=GRID_SIZE):
    x, y = node
    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if 0 <= nx < grid_size and 0 <= ny < grid_size:
            yield (nx, ny)

#Function for finidng shortest path from start to goal point
def shortest_path(blocked_walls,grid_size=GRID_SIZE,start=START,goal=GOAL,):
    """Function measuring shortest path by BFS
    Input: Walls configuration, Board Size, start and end point
    Output: Length of shortest path connecting start and end point, path that is the shortest"""
    queue = deque([start])
    parent = {start: None}

    while queue:
        current = queue.popleft()
        if current == goal:
            break

        for neighbor in iter_neighbors(current, grid_size):
            edge = tuple(sorted((current, neighbor)))
            if edge in blocked_walls or neighbor in parent:
                continue

            parent[neighbor] = current
            queue.append(neighbor)

    if goal not in parent:
        return float("inf"), []

    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = parent[current]
    path.reverse()
    return len(path) - 1, path


def reconstruct_path_via_bfs(blocked_walls,grid_size=GRID_SIZE,start=START,goal=GOAL,):
    return shortest_path(blocked_walls, grid_size, start, goal)

def random_feasible_solution(all_walls=None,
    num_walls=NUM_WALLS,grid_size=GRID_SIZE,
    start=START,goal=GOAL,):
    all_walls = all_walls if all_walls is not None else all_possible_walls(grid_size)

    while True:
        candidate = set(random.sample(all_walls, num_walls))
        score, _ = shortest_path(candidate, grid_size, start, goal)
        if score != float("inf"):
            return candidate


def draw_grid_common(blocked_walls,path,
    score=None,grid_size=GRID_SIZE,
    start=START,goal=GOAL,
    title="Best Solution",
    point_size=7,wall_width=6,):

    fig, ax = plt.subplots(figsize=(8, 8))

    for x in range(grid_size):
        for y in range(grid_size):
            ax.plot(x, y, "ko", markersize=point_size)

    for x in range(grid_size):
        for y in range(grid_size):
            for nx, ny in ((x + 1, y), (x, y + 1)):
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    edge = tuple(sorted(((x, y), (nx, ny))))
                    if edge not in blocked_walls:
                        ax.plot([x, nx], [y, ny], color="lightgray", linewidth=1)

    for wall in blocked_walls:
        (x1, y1), (x2, y2) = wall
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        dx = x2 - x1
        dy = y2 - y1
        px = -dy * 0.25
        py = dx * 0.25
        ax.plot([mx - px, mx + px], [my - py, my + py], linewidth=wall_width, color="red")

    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, linewidth=3, color="green")

    ax.plot(start[0], start[1], "go", markersize=14, color="LimeGreen")
    ax.plot(goal[0], goal[1], "bo", markersize=14, color="Blue")

    if score is not None:
        title = f"{title}\nShortest path: {score} steps"
    ax.set_title(title)
    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
