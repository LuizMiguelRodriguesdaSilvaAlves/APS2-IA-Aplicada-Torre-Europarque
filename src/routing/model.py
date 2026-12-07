"""Grid pathfinding with A* and fleet allocation through integer programming.

This stage combines two classic operations-research problems:
1. finding a lowest-cost path through a grid containing obstacles;
2. selecting a fleet composition that meets demand at minimum cost.

Fleet values are synthetic demonstration assumptions, not real quotations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx


# Orthogonal grid configuration for the demonstration scenario.
GRID_SIZE = 8
OBSTACLES = {(3, 3), (3, 4)}
START = (0, 0)
GOAL = (7, 7)


def manhattan_distance(
    point_a: tuple[int, int],
    point_b: tuple[int, int],
) -> int:
    """Calculate Manhattan distance between two grid cells.

    Since movement is orthogonal, the heuristic adds horizontal and
    vertical displacement. With unit edge costs, it is admissible for A*.
    """
    return abs(point_a[0] - point_b[0]) + abs(point_a[1] - point_b[1])


def build_grid_graph(
    size: int = GRID_SIZE,
    obstacles: Iterable[tuple[int, int]] = OBSTACLES,
) -> nx.Graph:
    """Build an undirected graph representing a square grid.

    Each free cell is a node. Edges connect only horizontal and vertical
    neighbors, with a cost of one unit.
    """
    blocked_cells = set(obstacles)

    if size < 2:
        raise ValueError("The grid must contain at least 2 x 2 cells.")
    if any(not (0 <= x < size and 0 <= y < size) for x, y in blocked_cells):
        raise ValueError("An obstacle is outside the grid boundaries.")

    graph = nx.Graph()
    nodes = [
        (x, y)
        for x in range(size)
        for y in range(size)
        if (x, y) not in blocked_cells
    ]
    graph.add_nodes_from(nodes)

    for x, y in nodes:
        neighbors = ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
        for neighbor in neighbors:
            if neighbor in graph:
                graph.add_edge((x, y), neighbor, weight=1)

    return graph


def find_route(
    start: tuple[int, int] = START,
    goal: tuple[int, int] = GOAL,
):
    """Run A* and return the graph, the resulting path, and its distance."""
    graph = build_grid_graph()

    if start not in graph or goal not in graph:
        raise ValueError("Start and goal must be free cells inside the grid.")

    path = nx.astar_path(
        graph,
        start,
        goal,
        heuristic=manhattan_distance,
        weight="weight",
    )
    distance = nx.path_weight(graph, path, weight="weight")

    return {"graph": graph, "path": path, "distance": distance}


@dataclass(frozen=True)
class LoaderType:
    """Parameters for a skid-steer loader type in the synthetic scenario."""

    capacity_tons_per_day: int
    daily_cost_brl: float
    available_units: int


# Educational assumptions: capacity, cost, and availability are not real data.
FLEET = {
    "A": LoaderType(150, 900.0, 2),
    "B": LoaderType(100, 700.0, 3),
    "C": LoaderType(75, 550.0, 3),
}


def optimize_fleet(minimum_demand_tons: int = 450):
    """Minimize daily fleet cost while meeting minimum capacity demand.

    Decision variables represent the number of units of each type.
    They are integer, non-negative, and limited by the availability
    specified in FLEET.
    """
    try:
        import pulp
    except ImportError as exc:
        raise RuntimeError("Install the dependencies from requirements.txt.") from exc

    problem = pulp.LpProblem("Skid_Steer_Loader_Allocation", pulp.LpMinimize)
    units = {
        key: pulp.LpVariable(
            f"units_{key}",
            lowBound=0,
            upBound=loader.available_units,
            cat=pulp.LpInteger,
        )
        for key, loader in FLEET.items()
    }

    problem += pulp.lpSum(
        units[key] * FLEET[key].daily_cost_brl
        for key in FLEET
    )
    problem += pulp.lpSum(
        units[key] * FLEET[key].capacity_tons_per_day
        for key in FLEET
    ) >= minimum_demand_tons

    status = problem.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Optimization did not reach an optimum: {pulp.LpStatus[status]}")

    allocation = {
        key: int(round(units[key].value() or 0))
        for key in FLEET
    }
    capacity = sum(
        allocation[key] * FLEET[key].capacity_tons_per_day
        for key in FLEET
    )

    return {
        "status": pulp.LpStatus[status],
        "allocation": allocation,
        "capacity_tons_per_day": capacity,
        "minimum_demand_tons_per_day": minimum_demand_tons,
        "daily_cost_brl": float(pulp.value(problem.objective)),
    }
