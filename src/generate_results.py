"""Run all five stages and save metrics, data, and visualizations.

Run from the repository root:
    python -m src.generate_results

Generated files are saved to results/. Because the scenarios use synthetic
parameters, the outputs are intended for reproducibility and educational study.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

# Select a non-interactive backend for CI and headless environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    """Run the modules in sequence and consolidate their results into JSON."""
    data = {}

    # Stage 1: A* search and fleet composition optimization with PuLP.
    from src.routing.model import find_route, optimize_fleet

    astar_result = find_route()
    fleet_result = optimize_fleet()
    data["stage1"] = {
        "astar": {
            "distance": astar_result["distance"],
            "path": astar_result["path"],
        },
        "pulp": fleet_result,
    }

    positions = {node: node for node in astar_result["graph"].nodes}
    figure, axis = plt.subplots(figsize=(7, 6))
    nx.draw_networkx(
        astar_result["graph"],
        pos=positions,
        node_size=90,
        with_labels=False,
        node_color="#dbeafe",
        edge_color="#cbd5e1",
        ax=axis,
    )
    nx.draw_networkx_nodes(
        astar_result["graph"],
        positions,
        nodelist=astar_result["path"],
        node_color="#16a34a",
        node_size=120,
        ax=axis,
    )
    axis.scatter(
        [3, 3],
        [3, 4],
        marker="s",
        s=150,
        color="#dc2626",
        label="Obstacles",
    )
    axis.set_title("A* on an 8 x 8 grid")
    axis.set_aspect("equal")
    axis.grid(True, alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "stage1_astar_route.png", dpi=160)
    plt.close(figure)

    # Stage 2: genetic search, exact benchmark, and SimPy simulation.
    from src.delivery_optimization.model import (
        exhaustive_best_route,
        optimize_route,
        simulate_concrete_pouring,
    )

    genetic_result = optimize_route()
    exact_benchmark = exhaustive_best_route()
    simulation = simulate_concrete_pouring()
    data["stage2"] = {
        "deap": genetic_result,
        "exact_benchmark": exact_benchmark,
        "simpy": {
            key: value
            for key, value in simulation.items()
            if key != "completed"
        },
    }

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(["M1 - mixing", "M2 - pumping"], [5, 7])
    axis.set_ylabel("Average service time per load (min)")
    axis.set_title("Service times")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "stage2_service_times.png", dpi=160)
    plt.close(figure)

    # Stage 3: build the RDF graph and execute the SPARQL query.
    from src.knowledge_graph.model import build_graph, query_suppliers

    knowledge_graph = build_graph()
    supplier_query = query_suppliers(knowledge_graph)
    data["stage3"] = {
        "triples": len(knowledge_graph),
        "high_resistance_suppliers": supplier_query,
    }
    (OUTPUT_DIR / "torre_europarque_graph.ttl").write_text(
        knowledge_graph.serialize(format="turtle"),
        encoding="utf-8",
    )

    # Stage 4: train and run inference with the MLP using synthetic telemetry.
    from src.neural_network.model import diagnose, sample_test_batch, train_mlp

    model = train_mlp()
    example_features, _ = sample_test_batch()
    diagnoses = diagnose(example_features, model)
    data["stage4"] = {
        "synthetic_holdout_accuracy": model["accuracy"],
        "final_training_loss": model["loss_history"][-1],
        "diagnoses": diagnoses,
    }

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(model["loss_history"])
    axis.set_xlabel("Epochs")
    axis.set_ylabel("Cross-entropy")
    axis.set_title("MLP training loss")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "stage4_mlp_loss.png", dpi=160)
    plt.close(figure)

    # Stage 5: calculate a reference point and both controller surfaces.
    from src.fuzzy_logic.model import (
        calculate_mamdani,
        calculate_sugeno,
        response_surface,
    )

    mamdani_value = calculate_mamdani(34, 30)
    sugeno_value = calculate_sugeno(34, 30)
    temperatures, humidity, mamdani_grid, sugeno_grid = response_surface()
    data["stage5"] = {
        "temperature_c": 34,
        "humidity_percent": 30,
        "mamdani_centroid_percent": mamdani_value,
        "sugeno_weighted_percent": sugeno_value,
    }

    temperature_grid, humidity_grid = np.meshgrid(
        temperatures,
        humidity,
        indexing="ij",
    )
    for name, values in (
        ("mamdani", mamdani_grid),
        ("sugeno", sugeno_grid),
    ):
        figure = plt.figure(figsize=(8, 6))
        axis = figure.add_subplot(111, projection="3d")
        surface = axis.plot_surface(
            temperature_grid,
            humidity_grid,
            values,
            cmap="viridis",
            linewidth=0,
            antialiased=True,
        )
        axis.set_xlabel("Temperature (°C)")
        axis.set_ylabel("Relative humidity (%)")
        axis.set_zlabel("Additive rate (%)")
        axis.set_title(f"Fuzzy response surface - {name.title()}")
        figure.colorbar(surface, shrink=0.6)
        figure.tight_layout()
        figure.savefig(
            OUTPUT_DIR / f"stage5_{name}_surface.png",
            dpi=160,
        )
        plt.close(figure)

    results_file = OUTPUT_DIR / "execution_results.json"
    results_file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
