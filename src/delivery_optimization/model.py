"""Delivery optimization with a genetic algorithm and discrete-event simulation.

This stage compares a genetic route with an exhaustive benchmark and models
the flow of loads through two sequential construction resources. Coordinates,
demands, and arrival parameters are synthetic.
"""
from __future__ import annotations

import math
import random
from itertools import permutations

# Depot location and demonstration data for six destination blocks.
DEPOT = (0.0, 0.0)
BLOCKS = {
    "Block 1": {"coordinates": (2.0, 1.0), "demand_tons": 18.0},
    "Block 2": {"coordinates": (4.0, 2.0), "demand_tons": 22.0},
    "Block 3": {"coordinates": (6.0, 1.0), "demand_tons": 15.0},
    "Block 4": {"coordinates": (1.0, 5.0), "demand_tons": 20.0},
    "Block 5": {"coordinates": (4.0, 5.0), "demand_tons": 17.0},
    "Block 6": {"coordinates": (7.0, 6.0), "demand_tons": 16.0},
}
TRUCK_CAPACITY_TONS = 120.0


def euclidean_distance(point_a, point_b):
    """Calculate the Euclidean distance between two points."""
    return math.dist(point_a, point_b)


def evaluate_route(
    order,
    blocks=BLOCKS,
    depot=DEPOT,
    capacity=TRUCK_CAPACITY_TONS,
    penalty_per_excess_ton=10000.0,
):
    """Evaluate a closed route, including the depot at the beginning and end.

    Fitness is the traveled distance plus a large penalty for any load
    exceeding truck capacity. The function also returns separate metrics.
    """
    block_names = list(blocks)
    if sorted(order) != sorted(block_names):
        raise ValueError("A route must contain every block exactly once.")

    points = [depot] + [blocks[name]["coordinates"] for name in order] + [depot]
    distance = sum(
        euclidean_distance(point_a, point_b)
        for point_a, point_b in zip(points, points[1:])
    )
    load = sum(blocks[name]["demand_tons"] for name in order)
    overload = max(0.0, load - capacity)
    fitness = distance + overload * penalty_per_excess_ton

    return fitness, distance, load, overload


def exhaustive_best_route():
    """Find the best route by checking every possible permutation.

    Six blocks have 6! = 720 possible orders. Exhaustive search is feasible
    for this small scenario and provides an exact reference for DEAP.
    """
    best = None
    for order in permutations(BLOCKS):
        evaluation = evaluate_route(order)
        candidate = (
            evaluation[0],
            tuple(order),
            evaluation[1],
            evaluation[2],
            evaluation[3],
        )
        if best is None or candidate < best:
            best = candidate

    return {
        "fitness": best[0],
        "route": list(best[1]),
        "distance_units": best[2],
        "load_tons": best[3],
        "overload_tons": best[4],
        "permutations_checked": 720,
    }


def optimize_route(seed=42, population_size=100, generations=120):
    """Search for a visiting order using DEAP genetic operators.

    The chromosome is a permutation of block indices. Tournament selection,
    ordered crossover, and shuffle mutation preserve a valid route encoding.
    """
    try:
        from deap import algorithms, base, creator, tools
    except ImportError as exc:
        raise RuntimeError("Install the dependencies from requirements.txt.") from exc

    block_names = list(BLOCKS)
    if not hasattr(creator, "FitnessMinEnglishAPS2"):
        creator.create("FitnessMinEnglishAPS2", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualEnglishAPS2"):
        creator.create(
            "IndividualEnglishAPS2",
            list,
            fitness=creator.FitnessMinEnglishAPS2,
        )

    random.seed(seed)
    toolbox = base.Toolbox()
    toolbox.register(
        "indices",
        random.sample,
        range(len(block_names)),
        len(block_names),
    )
    toolbox.register(
        "individual",
        tools.initIterate,
        creator.IndividualEnglishAPS2,
        toolbox.indices,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register(
        "evaluate",
        lambda individual: (
            evaluate_route([block_names[index] for index in individual])[0],
        ),
    )
    toolbox.register("mate", tools.cxOrdered)
    toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)

    initial_population = toolbox.population(n=population_size)
    best_individuals = tools.HallOfFame(1)
    algorithms.eaSimple(
        initial_population,
        toolbox,
        cxpb=0.75,
        mutpb=0.25,
        ngen=generations,
        stats=None,
        halloffame=best_individuals,
        verbose=False,
    )

    route = [block_names[index] for index in best_individuals[0]]
    fitness, distance, load, overload = evaluate_route(route)
    return {
        "route": route,
        "distance_units": distance,
        "load_tons": load,
        "capacity_tons": TRUCK_CAPACITY_TONS,
        "overload_tons": overload,
        "fitness": fitness,
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
    }


def simulate_concrete_pouring(
    duration_minutes=300,
    arrival_interval_minutes=4,
    mixer_service_minutes=5,
    pump_service_minutes=7,
):
    """Simulate load arrivals and service by two sequential resources.

    M1 represents the first operation and M2 the second. Each resource has
    capacity one, so only one load can occupy it at a time. Queue waiting
    time is accumulated at both service points.
    """
    try:
        import simpy
    except ImportError as exc:
        raise RuntimeError("Install the dependencies from requirements.txt.") from exc

    environment = simpy.Environment()
    mixer = simpy.Resource(environment, capacity=1)
    pump = simpy.Resource(environment, capacity=1)
    completed, waiting_times, arrival_times = [], [], []

    def process_load(load_number):
        """Represent one load's lifecycle through both resources."""
        total_wait = 0.0
        request_time = environment.now

        with mixer.request() as request:
            yield request
            total_wait += environment.now - request_time
            mixer_start = environment.now
            yield environment.timeout(mixer_service_minutes)
            mixer_end = environment.now

        request_time = environment.now
        with pump.request() as request:
            yield request
            total_wait += environment.now - request_time
            pump_start = environment.now
            yield environment.timeout(pump_service_minutes)
            finish_time = environment.now

        completed.append({
            "load": load_number,
            "mixer_start_minutes": mixer_start,
            "mixer_end_minutes": mixer_end,
            "pump_start_minutes": pump_start,
            "finish_minutes": finish_time,
            "queue_wait_minutes": total_wait,
        })
        waiting_times.append(total_wait)

    def generate_arrivals():
        """Create a new load process at regular intervals."""
        load_number = 0
        while True:
            environment.process(process_load(load_number))
            arrival_times.append(environment.now)
            load_number += 1
            yield environment.timeout(arrival_interval_minutes)

    environment.process(generate_arrivals())
    environment.run(until=duration_minutes)

    bottleneck = (
        "Pump M2"
        if pump_service_minutes >= mixer_service_minutes
        else "Concrete Mixer M1"
    )
    return {
        "duration_minutes": duration_minutes,
        "arrivals": len(arrival_times),
        "loads_processed": len(completed),
        "average_queue_wait_minutes": (
            sum(waiting_times) / len(waiting_times) if waiting_times else 0.0
        ),
        "bottleneck": bottleneck,
        "mixer_theoretical_load_ratio": mixer_service_minutes / arrival_interval_minutes,
        "pump_theoretical_load_ratio": pump_service_minutes / arrival_interval_minutes,
        "completed": completed,
    }
