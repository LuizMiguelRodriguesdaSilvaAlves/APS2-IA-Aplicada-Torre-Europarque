"""Regression and consistency tests for the project modules."""

import pytest

from src.routing.model import build_grid_graph, find_route, manhattan_distance
from src.knowledge_graph.model import build_graph, query_suppliers
from src.neural_network.model import diagnose, sample_test_batch, train_mlp


def test_astar_respects_obstacles_and_heuristic():
    """Check start, goal, expected distance, and obstacle exclusion."""
    result = find_route()
    assert result["distance"] == 14
    assert (3, 3) not in result["path"]
    assert (3, 4) not in result["path"]
    assert result["path"][0] == (0, 0)
    assert result["path"][-1] == (7, 7)
    assert manhattan_distance((0, 0), (7, 7)) == 14
    assert (3, 3) not in build_grid_graph()


def test_rdf_sparql_returns_only_high_resistance_materials():
    """Check RDF triples and material-supplier pairs returned by the query."""
    graph = build_graph()
    assert len(graph) > 0
    rows = query_suppliers(graph)
    assert len(rows) == 2
    assert all("Simulated" in row["supplier"] for row in rows)
    assert {row["material"] for row in rows} == {"Concrete FCK 30", "Steel CA-50"}


def test_mlp_output_format_and_probabilities():
    """Check inference output format and per-class probability sums."""
    model = train_mlp(epochs=30)
    features, _ = sample_test_batch()
    result = diagnose(features, model)
    assert len(result) == 10
    assert all(
        abs(sum(item["probabilities"].values()) - 1.0) < 1e-8
        for item in result
    )
    assert 0 <= model["accuracy"] <= 1


def test_pulp_dependency_is_explicit():
    """Run fleet optimization when PuLP is installed."""
    pytest.importorskip("pulp")
    from src.routing.model import optimize_fleet

    result = optimize_fleet()
    assert result["capacity_tons_per_day"] >= 450
    assert result["daily_cost_brl"] > 0


def test_deap_and_simpy_dependencies_are_explicit():
    """Validate genetic routing and simulation when DEAP and SimPy are available."""
    pytest.importorskip("deap")
    pytest.importorskip("simpy")
    from src.delivery_optimization.model import optimize_route, simulate_concrete_pouring

    genetic = optimize_route(population_size=20, generations=10)
    simulation = simulate_concrete_pouring()
    assert len(genetic["route"]) == 6
    assert simulation["loads_processed"] > 0
    assert simulation["bottleneck"] == "Pump M2"


def test_scikit_fuzzy_dependency_is_explicit():
    """Check that both controllers return values within the output universe."""
    pytest.importorskip("skfuzzy")
    from src.fuzzy_logic.model import calculate_mamdani, calculate_sugeno

    assert 0 <= calculate_mamdani(34, 30) <= 100
    assert 0 <= calculate_sugeno(34, 30) <= 100


def test_exact_route_benchmark():
    """Check the exhaustive enumeration of all 720 possible block orders."""
    from src.delivery_optimization.model import evaluate_route, exhaustive_best_route

    result = exhaustive_best_route()
    assert result["permutations_checked"] == 720
    assert abs(result["distance_units"] - 23.068520619853317) < 1e-9
    assert result["load_tons"] == 108.0
    assert result["overload_tons"] == 0.0
    assert evaluate_route(result["route"])[0] == result["fitness"]


def test_fleet_optimum_by_exhaustive_enumeration():
    """Validate the expected fleet solution independently of PuLP."""
    from src.routing.model import FLEET

    options = []
    for count_a in range(FLEET["A"].available_units + 1):
        for count_b in range(FLEET["B"].available_units + 1):
            for count_c in range(FLEET["C"].available_units + 1):
                capacity = 150 * count_a + 100 * count_b + 75 * count_c
                cost = 900 * count_a + 700 * count_b + 550 * count_c
                if capacity >= 450:
                    options.append((cost, capacity, count_a, count_b, count_c))

    assert min(options) == (2900, 450, 2, 0, 2)
