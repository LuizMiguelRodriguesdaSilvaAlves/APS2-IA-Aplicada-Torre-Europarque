"""RDF knowledge graph for materials and suppliers with a SPARQL query.

The graph is built from fictional data and uses a reserved example namespace.
The query demonstrates how to filter high-resistance materials associated
with suppliers marked as approved.
"""
from rdflib import Graph, Literal, Namespace, RDF, RDFS, XSD

# Example namespace: this does not represent a real commercial domain or system.
EX = Namespace("https://aps2-torre-europarque.example/ontology/")


def build_graph():
    """Create and populate an RDF graph with a project, materials, and suppliers."""
    graph = Graph()
    graph.bind("ex", EX)

    classes = [
        (EX.Project, "Project"),
        (EX.Material, "Material"),
        (EX.Supplier, "Supplier"),
    ]
    for rdf_class, label in classes:
        graph.add((rdf_class, RDF.type, RDFS.Class))
        graph.add((rdf_class, RDFS.label, Literal(label, lang="en")))

    project = EX.TorreEuroparque
    graph.add((project, RDF.type, EX.Project))
    graph.add((project, RDFS.label, Literal("Torre Europarque", lang="en")))

    # Catalog references are illustrative labels; no commercial database is queried.
    materials = {
        EX.ConcreteFCK30: (
            "Concrete FCK 30",
            "high",
            "SINAPI/CUB - illustrative reference",
        ),
        EX.SteelCA50: (
            "Steel CA-50",
            "high",
            "SINAPI/CUB - illustrative reference",
        ),
        EX.Mortar: (
            "Mortar",
            "medium",
            "SINAPI/CUB - illustrative reference",
        ),
    }
    for uri, (label, resistance, reference) in materials.items():
        graph.add((uri, RDF.type, EX.Material))
        graph.add((uri, RDFS.label, Literal(label, lang="en")))
        graph.add((uri, EX.resistanceLevel, Literal(resistance)))
        graph.add((uri, EX.catalogReference, Literal(reference)))
        graph.add((project, EX.usesMaterial, uri))

    # Suppliers are simulated entities with no real commercial identity.
    suppliers = {
        EX.ConcreteSupplier: "Simulated concrete supplier",
        EX.SteelSupplier: "Simulated steel supplier",
        EX.MortarSupplier: "Simulated mortar supplier",
    }
    for uri, label in suppliers.items():
        graph.add((uri, RDF.type, EX.Supplier))
        graph.add((uri, RDFS.label, Literal(label, lang="en")))
        graph.add((uri, EX.approved, Literal(True, datatype=XSD.boolean)))

    graph.add((EX.ConcreteFCK30, EX.suppliedBy, EX.ConcreteSupplier))
    graph.add((EX.SteelCA50, EX.suppliedBy, EX.SteelSupplier))
    graph.add((EX.Mortar, EX.suppliedBy, EX.MortarSupplier))
    return graph


SUPPLIER_QUERY = """
PREFIX ex: <https://aps2-torre-europarque.example/ontology/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?materialName ?supplierName
WHERE {
 ex:TorreEuroparque ex:usesMaterial ?material .
 ?material ex:resistanceLevel "high" ; rdfs:label ?materialName ; ex:suppliedBy ?supplier .
 ?supplier ex:approved true ; rdfs:label ?supplierName .
}
ORDER BY ?materialName
"""


def query_suppliers(graph=None):
    """Run the SPARQL query against the supplied graph or the example graph."""
    if graph is None:
        graph = build_graph()

    return [
        {
            "material": str(row.materialName),
            "supplier": str(row.supplierName),
        }
        for row in graph.query(SUPPLIER_QUERY)
    ]
