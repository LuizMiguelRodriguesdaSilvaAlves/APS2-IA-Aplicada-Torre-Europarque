# Data and assumptions

This repository does not contain an operational database from a construction company or measurements from a real construction site. The values used by the models were selected to build a reproducible educational scenario.

## Scenario-defined data

- grid dimensions, obstacles, start, and destination;
- minimum fleet capacity demand;
- number of construction blocks, truck capacity, and M1/M2 service times;
- universes of discourse for fuzzy variables;
- number and meaning of the MLP input features and classes.

## Synthetic data defined in the implementation

- costs, capacities, and availability of the skid-steer loader types;
- individual coordinates and demands of the construction blocks;
- load arrival intervals in the simulation;
- suppliers and attributes in the RDF graph;
- artificial telemetry used to train and test the MLP;
- membership functions, rules, and consequents of the fuzzy controllers.

Textual references to SINAPI/CUB are illustrative. There is no integration with, query to, or validation against those commercial databases. See [assumptions-and-decisions.md](../docs/assumptions-and-decisions.md) for the complete parameters and limitations.
