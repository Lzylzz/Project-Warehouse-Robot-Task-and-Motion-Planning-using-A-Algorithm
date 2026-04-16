import matplotlib
matplotlib.use('TkAgg')

import heapq
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation

# --------------------------
# Grid Map (0 = free, 1 = obstacle)
# --------------------------
grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
]

ROWS, COLS = len(grid), len(grid[0])

# --------------------------
# Locations & Tasks
# --------------------------
locations = {
    #(row, col)
    "Start": (0, 0),
    "A": (0, 4),
    "B": (2, 1),
    "C": (4, 2),
    "D1": (4, 0),
    "D2": (2, 4)
}

tasks = {
    "T1": "A",
    "T2": "B",
    "T3": "C"
}

DROP_POINTS = ["D1", "D2"]

# --------------------------
# Grid A* (Low-level)
# --------------------------
def heuristic_grid(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])    # Manhattan distance


def astar_grid(start, goal):
    pq = []
    heapq.heappush(pq, (0, 0, start))
    print(f"Running A* from {start} to {goal}")

    visited = set()

    while pq:
        f, g, current = heapq.heappop(pq)

        print(f"  Visiting: {current}")

        if current == goal:
            return g

        if current in visited:
            continue
        visited.add(current)

        x, y = current

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x + dx, y + dy

            if 0 <= nx < ROWS and 0 <= ny < COLS and grid[nx][ny] == 0:
                neighbor = (nx, ny)
                new_g = g + 1
                h = heuristic_grid(neighbor, goal)

                heapq.heappush(pq, (new_g + h, new_g, neighbor))

    return float("infinity")

# --------------------------
# Distance Cache
# --------------------------
distance_cache = {}

def get_distance(loc1, loc2):
    key = (loc1, loc2)
    if key not in distance_cache:
        p1 = locations[loc1]
        p2 = locations[loc2]
        distance_cache[key] = astar_grid(p1, p2)
    return distance_cache[key]

# --------------------------
# A* Task Planner (High-level)
# --------------------------

def heuristic_task(position, remaining_tasks):
    if not remaining_tasks:
        return 0
    return min(get_distance(position, tasks[t]) for t in remaining_tasks)

def astar_task_planning():
    start_state = ("Start", frozenset())
    goal_tasks = frozenset(tasks.keys())

    pq = []
    heapq.heappush(pq, (0, 0, start_state, []))

    visited = {}

    while pq:
        f, g, (pos, done), path = heapq.heappop(pq)

        if done == goal_tasks:
            return path, g

        if (pos, done) in visited and visited[(pos, done)] <= g:
            continue
        visited[(pos, done)] = g

        remaining = goal_tasks - done

        for task in remaining:
            task_loc = tasks[task]

            cost_to_task = get_distance(pos, task_loc)

            for drop in DROP_POINTS:
                cost_to_drop = get_distance(task_loc, drop)

                new_g = g + cost_to_task + cost_to_drop

                new_done = set(done)
                new_done.add(task)

                new_state = (drop, frozenset(new_done))

                h = heuristic_task(drop, goal_tasks - new_done)
                new_f = new_g + h

                new_path = path + [
                    f"{pos} -> {task_loc} -> {drop} (Complete {task})"
                ]

                heapq.heappush(pq, (new_f, new_g, new_state, new_path))

    return None

# --------------------------
# Path Reconstruction (Grid)
# --------------------------

def astar_grid_path(start, goal):
    pq = []
    heapq.heappush(pq, (0, 0, start))

    came_from = {}
    g_score = {start: 0}

    while pq:
        f, g, current = heapq.heappop(pq)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        x, y = current

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x + dx, y + dy

            if 0 <= nx < ROWS and 0 <= ny < COLS and grid[nx][ny] == 0:
                neighbor = (nx, ny)
                new_g = g + 1

                if neighbor not in g_score or new_g < g_score[neighbor]:
                    g_score[neighbor] = new_g
                    h = heuristic_grid(neighbor, goal)

                    heapq.heappush(pq, (new_g + h, new_g, neighbor))
                    came_from[neighbor] = current

    return []

# --------------------------
# Build Full Path
# --------------------------

def get_full_path(plan):
    full_path = []

    for step in plan:
        parts = step.split(" -> ")

        for i in range(len(parts) - 1):
            loc1 = parts[i].split()[0]
            loc2 = parts[i+1].split()[0]

            p1 = locations[loc1]
            p2 = locations[loc2]

            segment = astar_grid_path(p1, p2)

            if full_path:
                segment = segment[1:]  # 避免重复

            full_path.extend(segment)

    return full_path

# --------------------------
# Animation (Dynamic)
# --------------------------

def animate_path(path):
    grid_array = np.array(grid)

    fig, ax = plt.subplots()
    ax.imshow(grid_array, origin='lower')

    x_coords = [p[1] for p in path]
    y_coords = [p[0] for p in path]

    line, = ax.plot([], [], marker='o')             # path
    point, = ax.plot([], [], marker='o', color="red", markersize=10)            # current location

    # key points
    for name, (y, x) in locations.items():
        ax.text(x, y, name, fontsize=12, color="white", weight="bold")
    ax.grid()

    def update(frame):
        line.set_data(x_coords[:frame+1], y_coords[:frame+1])   # current path
        point.set_data([x_coords[frame]], [y_coords[frame]])    # current location

        return line, point

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(path),
        interval=500,   # 0.5s
        repeat=False
    )

    plt.title("Robot Path Animation")
    plt.show()



# --------------------------
# Main Execution
# --------------------------
result = astar_task_planning()

print("Optimal Plan:")
for step in result[0]:
    print(step)

print("Total Cost:", result[1])

# --------------------------
# Animation (Dynamic)
# --------------------------
full_path = get_full_path(result[0])
animate_path(full_path)
