from HOGDB.db import Label, Schema
from HOGDB.db.neo4j import Neo4jDatabase
from HOGDB.graph.hypergraph_storage import HyperGraphStorage
db = Neo4jDatabase()
gs = HyperGraphStorage(db)
import time

def prepare():
    gs.clear_graph()
    session = db.start_session()

    start = time.perf_counter()
    db.import_nodes_from_csv(
        session=session,
        file_name="nodes.csv",
        labels=[Label("_node")],
        node_schema=[Schema("node_id", int), Schema("label_id", int)],
    )

    print("Nodes import time:", time.perf_counter() - start)

    start = time.perf_counter()

    # db.import_edges_from_csv(
    #     session=session,
    #     file_name="edges-short.csv",
    #     start_labels=[Label("_node")],
    #     start_schema=[Schema("node_id", int, field_name="start_node_id")],
    #     end_labels=[Label("_node")],
    #     end_schema=[Schema("node_id", int, field_name="end_node_id")],
    #     edge_label=Label("_edge"),
    #     edge_schema=[],
    # )

    print("Edges time:", time.perf_counter() - start)

    start = time.perf_counter()

    db.import_hyperedges_from_csv(
        session=session,
        file_name="hyperedges.csv",
        node_labels=[Label("_node")],
        node_schema=Schema("node_id", int),
        common_schema=[],
        hyperedge_labels=[Label("_hyperedge")],
        hyperedge_schema=[Schema("hyperedge_id", int)],
    )

    print("Hyperedges time:", time.perf_counter() - start)

def export_data():
    gs.export_nodes_to_csv(
        file_name="exported_nodes.csv",
        labels=[Label("_node")],
        node_schema=[Schema("node_id", int), Schema("label_id", int)]
    )

    gs.export_nodes_to_csv(
        file_name="exported_hyperedge_nodes.csv",
        labels=[Label("_hyperedge")],
        node_schema=[Schema("hyperedge_id", int)]
    )
    gs.export_edges_to_csv(
        file_name="exported_edges.csv",
        start_node_label=Label("_node"),
        start_node_schema=[Schema("node_id", int, field_name="start_node_id")],
        end_node_label=Label("_hyperedge"),
        end_node_schema=[Schema("hyperedge_id", int, field_name="end_node_id")],
        edge_label=Label("_adjacency"),
        edge_schema=[]
    )


if __name__ == "__main__":
    prepare()
    export_data()