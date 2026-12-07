# Technical architecture

## Purpose

The project is organized into five independent domain modules and one runner responsible for chaining the experiments. Each stage can be imported and used separately, while the runner consolidates metrics and artifacts in a single execution.

## Workflow overview

~~~text
                         +----------------------+
                         | src/generate_results |
                         | orchestration        |
                         +----------+-----------+
                                    |
            +-----------------------+-----------------------+
            |             |              |          |        |
            v             v              v          v        v
        Stage 1        Stage 2        Stage 3    Stage 4   Stage 5
        A* / PuLP      DEAP / SimPy   RDF/SPARQL MLP       Mamdani /
                                                           Sugeno
            |             |              |          |        |
            +-------------+--------------+----------+--------+
                                    |
                                    v
                                  results/
                           JSON, Turtle, and charts
~~~

## Module responsibilities

### Stage 1 — routing and fleet allocation

File: `src/routing/model.py`

- Builds an undirected graph from an orthogonal grid.
- Removes cells configured as obstacles.
- Applies A* with a Manhattan heuristic and unit edge cost.
- Defines skid-steer loader types by capacity, cost, and availability.
- Formulates a cost-minimization problem with integer variables and a minimum-capacity constraint.

### Stage 2 — optimization and simulation

File: `src/delivery_optimization/model.py`

- Calculates Euclidean distances for segments in a closed route.
- Penalizes solutions that exceed truck capacity.
- Compares genetic search with enumeration of all possible permutations.
- Represents sequential operations with SimPy resources of unit capacity.
- Records arrivals, completions, queue times, and the potential bottleneck.

### Stage 3 — knowledge representation

File: `src/knowledge_graph/model.py`

- Declares example classes and relationships in an RDF namespace.
- Models the project, materials, and suppliers as resources.
- Stores attributes such as resistance level and approval status.
- Queries relationships with SPARQL and returns material-supplier pairs.

### Stage 4 — MLP classification

File: `src/neural_network/model.py`

- Generates an artificial tabular dataset with ten features and three classes.
- Splits examples into training and test sets and standardizes the features.
- Implements dense layers, ReLU, Softmax, and cross-entropy.
- Trains with mini-batches and backpropagation.
- Exposes an inference routine that returns a class and probabilities.

### Stage 5 — fuzzy control

File: `src/fuzzy_logic/model.py`

- Defines universes of discourse for temperature, humidity, and output.
- Configures triangular membership functions.
- Applies Mamdani inference rules and centroid defuzzification.
- Calculates zero-order Sugeno output using constant consequents.
- Samples an input grid to generate response surfaces.

## Orchestration and artifacts

The `src/generate_results.py` module executes the stages in order and consolidates the results in `results/execution_results.json`. It also exports PNG charts for the A* path, simulation service times, the MLP loss curve, and the Mamdani and Sugeno response surfaces, as well as the RDF graph in Turtle format.

Generated result files are excluded from version control by default. This allows each person to reproduce the artifacts in their own environment without mixing outputs from different executions.

## Tests and CI

The suite in `tests/test_available_stages.py` contains functional checks for the main models. Optional dependencies are checked with `pytest.importorskip`, allowing independent tests to run even when a specific package is not installed.

The GitHub Actions workflow installs the complete requirements file and runs the suite with Python 3.12.

## Architectural limitations

The architecture prioritizes educational clarity over production readiness. The modules use data and parameters defined in code, do not persist information in a database, do not integrate sensors or external systems, and do not include an operational interface. Further development would require separating configuration from code, validating inputs, introducing versioned datasets, and adding systematic model evaluation.
