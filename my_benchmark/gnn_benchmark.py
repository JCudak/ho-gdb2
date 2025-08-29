import time

import pandas as pd
import torch
from torch_geometric import nn

from torch_geometric.data import Data, Dataset, DataLoader, HeteroData
from sklearn.model_selection import train_test_split

from HOGDB.db import Label, Schema, Property
from HOGDB.db.neo4j import Neo4jDatabase
from HOGDB.graph import Node, Edge
from HOGDB.graph.hypergraph_storage import HyperGraphStorage
from my_benchmark.HypergraphGCN import HypergraphGCN



def prepare():
    db = Neo4jDatabase()
    gs = HyperGraphStorage(db)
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
    db = Neo4jDatabase()
    gs = HyperGraphStorage(db)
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

import torch
import numpy as np
from torch_geometric.data import HeteroData
from sklearn.model_selection import train_test_split

def load_graph_data(from_database: bool = False):
    """
    Load nodes, hyperedges, and edges.
    CSV format expected if from_database=False:
      - nodes:      columns ['node_id', 'label_id']
      - hyperedges: columns ['hyperedge_id']
      - edges:      columns ['start_node_id', 'end_node_id']  (node -> hyperedge)
    """
    if from_database:
        raise NotImplementedError("Database loading not implemented in this script.")
    else:
        nodes = pd.read_csv("exported_nodes.csv")
        hyperedges = pd.read_csv("exported_hyperedge_nodes.csv")
        edges = pd.read_csv("exported_edges.csv")

    print(f"Loaded {len(nodes)} nodes, {len(hyperedges)} hyperedges, {len(edges)} edges.")
    return nodes, hyperedges, edges


# ----------------------------
# Preprocessing helpers
# ----------------------------
def create_id_maps(nodes: pd.DataFrame, hyperedges: pd.DataFrame):
    """Map node_id and hyperedge_id to contiguous indices [0..N-1]."""
    node_id_map = {row['node_id']: i for i, row in nodes.iterrows()}
    hyperedge_id_map = {row['hyperedge_id']: i for i, row in hyperedges.iterrows()}
    return node_id_map, hyperedge_id_map


def map_labels(nodes: pd.DataFrame):
    """Remap original labels to 0-based indices and return tensor labels + unique classes."""
    original_labels = nodes['label_id'].to_numpy()
    unique_labels = sorted(np.unique(original_labels))
    label_to_index = {lab: i for i, lab in enumerate(unique_labels)}
    node_labels = torch.tensor([label_to_index[l] for l in original_labels], dtype=torch.long)
    return node_labels, unique_labels


def build_edge_indices(edges: pd.DataFrame, node_id_map: dict, hyperedge_id_map: dict):
    """
    Build bidirectional adjacency:
      node_to_hyper: shape [2, E]  with rows [node_idx; hyperedge_idx]
      hyper_to_node: shape [2, E]  with rows [hyperedge_idx; node_idx]
    """
    node_to_hyper, hyper_to_node = [], []
    skipped = 0

    for _, e in edges.iterrows():
        n_id = e['start_node_id']
        h_id = e['end_node_id']

        if n_id not in node_id_map or h_id not in hyperedge_id_map:
            skipped += 1
            continue

        n_idx = node_id_map[n_id]
        h_idx = hyperedge_id_map[h_id]

        node_to_hyper.append([n_idx, h_idx])
        hyper_to_node.append([h_idx, n_idx])

    if skipped > 0:
        print(f"Skipped {skipped} edges due to missing mappings.")

    if node_to_hyper:
        node_to_hyper = torch.tensor(np.array(node_to_hyper).T, dtype=torch.long)  # [2, E]
        hyper_to_node = torch.tensor(np.array(hyper_to_node).T, dtype=torch.long)
    else:
        node_to_hyper = torch.empty((2, 0), dtype=torch.long)
        hyper_to_node = torch.empty((2, 0), dtype=torch.long)

    return node_to_hyper, hyper_to_node


# ----------------------------
# HeteroData builder (only frequency features)
# ----------------------------
def create_heterodata_freq_only(
    nodes: pd.DataFrame,
    hyperedges: pd.DataFrame,
    node_labels: torch.Tensor,
    node_to_hyper: torch.Tensor,
    hyper_to_node: torch.Tensor,
    node_id_map: dict,
    hyperedge_id_map: dict,
    edges: pd.DataFrame
):
    """
    Build HeteroData with only frequency features:
      - node.x: [degree_freq]   shape [N,1]
      - hyperedge.x: [degree_freq] shape [H,1]
    Learnable embeddings are created inside the model, not here.
    """
    data = HeteroData()
    num_nodes = len(nodes)
    num_hyperedges = len(hyperedges)

    # Node degree frequency: count how often node appears as start_node_id
    start_counts = edges['start_node_id'].value_counts()
    node_freq = np.zeros(num_nodes, dtype=np.float32)
    for node_id, cnt in start_counts.items():
        if node_id in node_id_map:
            node_freq[node_id_map[node_id]] = float(cnt)
    max_deg = float(node_freq.max()) if node_freq.size > 0 else 1.0
    node_freq = node_freq / max(max_deg, 1.0)
    node_freq = torch.tensor(node_freq, dtype=torch.float32).unsqueeze(1)  # [N,1]

    # Hyperedge degree frequency: count how often hyperedge appears as end_node_id
    end_counts = edges['end_node_id'].value_counts()
    hyper_freq = np.zeros(num_hyperedges, dtype=np.float32)
    for hyper_id, cnt in end_counts.items():
        if hyper_id in hyperedge_id_map:
            hyper_freq[hyperedge_id_map[hyper_id]] = float(cnt)
    max_hdeg = float(hyper_freq.max()) if hyper_freq.size > 0 else 1.0
    hyper_freq = hyper_freq / max(max_hdeg, 1.0)
    hyper_freq = torch.tensor(hyper_freq, dtype=torch.float32).unsqueeze(1)  # [H,1]

    data['node'].x = node_freq
    data['node'].y = node_labels.clone().detach().long()

    data['hyperedge'].x = hyper_freq

    data['node', '_adjacency', 'hyperedge'].edge_index = node_to_hyper
    data['hyperedge', '_adjacency', 'node'].edge_index = hyper_to_node

    return data
def compute_class_weights(node_labels: torch.Tensor):
    """Return class weights inversely proportional to class frequency."""
    labels = node_labels.cpu().numpy()
    unique, counts = np.unique(labels, return_counts=True)
    freq = counts.astype(np.float32)
    inv = 1.0 / (freq + 1e-12)
    weights = inv / np.sum(inv) * len(unique)  # normalized to number of classes
    weight_vec = np.zeros(unique.max() + 1, dtype=np.float32)
    for u, w in zip(unique, weights):
        weight_vec[u] = w
    return torch.tensor(weight_vec, dtype=torch.float32)


def train_model(model, data, node_labels, device, epochs=200, lr=0.005):
    model = model.to(device)
    data = data.to(device)
    node_labels = node_labels.to(device)

    num_nodes = data['node'].x.shape[0]

    # Stratified split if possible
    try:
        train_idx, test_idx = train_test_split(
            np.arange(num_nodes), test_size=0.2, random_state=42,
            stratify=node_labels.cpu().numpy()
        )
    except ValueError:
        # fallback if stratify fails (single class or other issues)
        train_idx, test_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=42)

    train_idx = torch.tensor(train_idx, dtype=torch.long, device=device)
    test_idx = torch.tensor(test_idx, dtype=torch.long, device=device)

    # Class weights
    class_weights = compute_class_weights(node_labels).to(device)
    from torch.nn import CrossEntropyLoss

    loss_fn = CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)  # [N, num_classes]
        loss = loss_fn(out[train_idx], node_labels[train_idx])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                out_eval = model(data.x_dict, data.edge_index_dict)
                preds = out_eval.argmax(dim=1)
                test_acc = (preds[test_idx] == node_labels[test_idx]).float().mean().item()
                train_acc = (preds[train_idx] == node_labels[train_idx]).float().mean().item()
            print(f"Epoch {epoch:04d} | Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

    print("Training finished.")


# ----------------------------
# Orchestration
# ----------------------------
def run_pipeline(embedding_dim=32, hidden=64, epochs=200, lr=0.005, from_database=False):
    torch.manual_seed(0)
    np.random.seed(0)

    nodes, hyperedges, edges = load_graph_data(from_database=from_database)
    node_id_map, hyperedge_id_map = create_id_maps(nodes, hyperedges)
    node_labels, unique_labels = map_labels(nodes)

    print("Label distribution (label:count):")
    unique, counts = np.unique(node_labels.numpy(), return_counts=True)
    print(dict(zip(unique.tolist(), counts.tolist())))

    node_to_hyper, hyper_to_node = build_edge_indices(edges, node_id_map, hyperedge_id_map)

    data = create_heterodata_freq_only(
        nodes, hyperedges, node_labels, node_to_hyper, hyper_to_node,
        node_id_map, hyperedge_id_map, edges
    )

    # Verify shapes
    print("Data shapes:")
    print(" node.x:", data['node'].x.shape)
    print(" hyperedge.x:", data['hyperedge'].x.shape)
    print(" node.y:", data['node'].y.shape)
    print(" edge_index (node->hyper):", data['node', '_adjacency', 'hyperedge'].edge_index.shape)

    num_nodes = len(nodes)
    num_hyperedges = len(hyperedges)
    num_classes = len(unique_labels)

    model = HypergraphGCN(
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        embedding_dim=embedding_dim,
        hidden_channels=hidden,
        out_channels=num_classes,
        dropout=0.1
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_model(model, data, node_labels, device, epochs=epochs, lr=lr)


if __name__ == "__main__":
    # prepare()
    # export_data()
    run_pipeline(embedding_dim=32, hidden=64, epochs=200, lr=0.005, from_database=False)