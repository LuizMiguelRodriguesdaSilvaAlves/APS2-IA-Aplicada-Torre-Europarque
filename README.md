# Smart Construction Site — AI and Optimization for Construction Planning

[![Tests](https://github.com/LuizMiguelRodriguesdaSilvaAlves/APS2-IA-Aplicada-Torre-Europarque/actions/workflows/tests.yml/badge.svg?branch=english)](https://github.com/LuizMiguelRodriguesdaSilvaAlves/APS2-IA-Aplicada-Torre-Europarque/actions/workflows/tests.yml?query=branch%3Aenglish)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Language:** English | [Português](https://github.com/LuizMiguelRodriguesdaSilvaAlves/APS2-IA-Aplicada-Torre-Europarque/tree/main)

A collection of Python prototypes exploring how search algorithms, optimization, simulation, knowledge representation, neural networks, and fuzzy logic can support planning problems on a construction site.

The project was developed as a team assignment based on an educational scenario inspired by Torre Europarque and is maintained as a learning and portfolio project. Its purpose is to demonstrate core concepts and make each stage reproducible through organized code, automated tests, and documented assumptions.

> **Scope:** this is an experimental prototype. Costs, capacities, coordinates, demands, suppliers, and telemetry are hypothetical or synthetic. Results do not represent measurements from a real construction site and must not be used for operational decisions.

## Overview

The repository contains five stages that can be studied independently or executed in sequence:

| Stage | Problem explored | Techniques and libraries |
| --- | --- | --- |
| 1. Routing and fleet allocation | Finding paths across a grid with obstacles and selecting lower-cost equipment | A*, NetworkX, integer linear programming with PuLP |
| 2. Optimization and workflow | Planning deliveries and analyzing queues in sequential operations | Genetic algorithm with DEAP, exact benchmark, and SimPy |
| 3. Knowledge representation | Representing materials and suppliers, then querying their relationships | RDF, RDFLib, and SPARQL |
| 4. Neural network | Classifying simulated equipment states | NumPy-based MLP, ReLU, Softmax, and cross-entropy |
| 5. Fuzzy logic | Estimating an illustrative output from temperature and humidity | Mamdani, zero-order Sugeno, and scikit-fuzzy |

## How each stage works

### 1. Routing and skid-steer loader allocation

The work area is represented by an 8 × 8 orthogonal grid. Blocked cells are removed from the graph, and A* searches for a path between the start and destination using Manhattan distance as its heuristic.

An integer linear programming model selects how many skid-steer loaders of each type should be allocated. The objective function minimizes hypothetical daily costs, while the main constraint ensures enough capacity to meet minimum demand.

### 2. Delivery optimization and concrete-pouring simulation

The delivery problem is modeled as a closed route: a truck leaves the depot, visits six construction blocks, and returns to the starting point. DEAP searches for a good visiting order through selection, crossover, and mutation. The project also enumerates all 720 possible permutations to calculate the exact best result for this small scenario.

The SimPy simulation models incoming loads and service by two sequential resources. It records arrivals, completed loads, average queue waiting time, and the resource most likely to constrain throughput.

### 3. RDF knowledge graph

Materials, the project, and suppliers are represented as resources connected by RDF triples. A SPARQL query demonstrates how to retrieve materials classified as having high resistance and associated with suppliers marked as approved.

The suppliers are fictional. SINAPI/CUB labels are illustrative references and do not represent queries to commercial databases.

### 4. NumPy-based MLP neural network

The network is built from matrix operations without a high-level training framework. The demonstration architecture has ten input features, one hidden layer with 16 neurons, and three output classes.

The workflow includes feature standardization, mini-batches, forward propagation, gradient calculation, backpropagation, and weight updates through gradient descent. The dataset is artificially generated to make the experiment reproducible.

### 5. Mamdani and Sugeno fuzzy controllers

The controllers receive temperature and humidity as inputs and calculate an illustrative additive rate as the output. The Mamdani model uses linguistic rules and centroid defuzzification; the zero-order Sugeno model uses constant consequents and a weighted average.

The membership functions and rules demonstrate the two methods; they are not recommendations for concrete additive dosage.

## Reference results

In the reference execution recorded for the integrated prototype, the stages produced the following results:

| Component | Observed result |
| --- | --- |
| A* | Path with 14 edges between the start and destination |
| PuLP | 2 type-A units and 2 type-C units; capacity of 450 t/day; hypothetical cost of R$ 2,900/day |
| DEAP | Same distance as the exact benchmark: 23.069 units |
| SimPy | 42 loads completed out of 75 arrivals; Pump M2 identified as the bottleneck; average waiting time of 61.5 min |
| RDF/SPARQL | Graph with 35 triples; query returned 2 fictional suppliers |
| MLP | 100% accuracy on the synthetic test set used in the reference execution |
| Fuzzy logic | At 34 °C and 30% humidity: 50.000% (Mamdani) and 56.786% (Sugeno) |

These figures are results from a specific scenario and reference execution, not real-world performance indicators. In particular, the MLP's accuracy does not demonstrate that it can detect failures in real industrial sensors.

## Repository structure

~~~text
.
├── .github/workflows/tests.yml
├── data/README.md
├── docs/
│   ├── architecture.md
│   └── assumptions-and-decisions.md
├── results/
│   ├── README.md
│   └── partial_validation.json
├── src/
│   ├── routing/model.py
│   ├── delivery_optimization/model.py
│   ├── knowledge_graph/model.py
│   ├── neural_network/model.py
│   ├── fuzzy_logic/model.py
│   └── generate_results.py
├── tests/test_available_stages.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
~~~

See [docs/architecture.md](docs/architecture.md) for the workflow between modules and [docs/assumptions-and-decisions.md](docs/assumptions-and-decisions.md) for modeling choices and data limitations.

## Technologies

- **Python 3.11+** — primary language.
- **NetworkX** — graph modeling and A* search.
- **PuLP** — integer allocation optimization.
- **DEAP** — genetic algorithm operators and execution.
- **SimPy** — discrete-event simulation and shared resources.
- **RDFLib** — RDF graph and SPARQL queries.
- **NumPy** — matrix operations and MLP implementation.
- **scikit-fuzzy** — membership sets and fuzzy control.
- **Matplotlib** — visualizations.
- **pytest** — automated tests.
- **GitHub Actions** — runs tests on pushes and pull requests targeting the `main` or `english` branches.

## Getting started

### Requirements

Python 3.11 or newer, pip, and Git.

### 1. Clone the English branch

~~~bash
git clone --branch english https://github.com/LuizMiguelRodriguesdaSilvaAlves/APS2-IA-Aplicada-Torre-Europarque.git
cd APS2-IA-Aplicada-Torre-Europarque
~~~

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
~~~

**Linux or macOS:**

~~~bash
python3 -m venv .venv
source .venv/bin/activate
~~~

### 3. Install dependencies

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

### 4. Run the tests

~~~bash
python -m pytest -q
~~~

### 5. Generate results and charts

~~~bash
python -m src.generate_results
~~~

The runner executes all five stages and writes generated files to `results/`, including JSON metrics, an RDF graph in Turtle format, and PNG visualizations. These artifacts are local outputs and can be regenerated at any time.

## Tests and continuous integration

The automated suite checks A* pathfinding and obstacle handling, RDF/SPARQL query consistency, MLP probability output, the reference result for fleet optimization, comparison between the exact route and the genetic algorithm, and optional components that depend on PuLP, DEAP, SimPy, and scikit-fuzzy.

The workflow in `.github/workflows/tests.yml` installs the dependencies and runs pytest with Python 3.12 on pushes and pull requests targeting `main` or `english`.

## Data, assumptions, and limitations

The scenario was created for demonstration purposes. Its assumptions include hypothetical daily capacities and costs for skid-steer loaders, artificial coordinates and demands for six blocks, regular load arrival intervals, fictional suppliers and simplified RDF properties, telemetry generated from synthetic distributions, and fuzzy membership functions and rules defined to illustrate the methods.

Before any real-world application, example data must be replaced with verified information, models must be validated by domain experts, risks assessed, parameters calibrated, and tests performed with representative data. See [docs/assumptions-and-decisions.md](docs/assumptions-and-decisions.md) for details.

## Team

Team project developed by:

- **Luiz Miguel Rodrigues da Silva Alves** — team lead.
- Fábio Araújo Bruno.
- Eduardo Odelon Wagner.
- Gustavo Henrique Volso Fernandes.
- Mateus Bolotaro Rodrigues.

## License

This project is distributed under the [MIT License](LICENSE). Third-party libraries retain their respective licenses.
