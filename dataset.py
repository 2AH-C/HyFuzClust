"""
Dataset loader for HyFuzClust.

"""

import numpy as np
import torch


def _read_lines(path):
    with open(path, "r") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


class GraphData:
    """Simple container mirroring the fields the model/pretrainer expect."""

    def __init__(self, A, X, edge_index, L, device):
        self.device = device
        self.A = A.to(device)
        self.X = X.to(device)
        self.edge_index = edge_index.to(device)
        self.L = L.to(device)

        self.num_nodes = self.X.shape[0]
        self.num_feas = self.X.shape[1]
        self.num_classes = int(self.L.max().item()) + 1

    def to(self, device):
        self.device = device
        self.A = self.A.to(device)
        self.X = self.X.to(device)
        self.edge_index = self.edge_index.to(device)
        self.L = self.L.to(device)
        return self


def _load_raw(feature_file, graph_file, label_file):
    # ---- labels (this file defines the canonical node ID -> index map) ----
    lines = _read_lines(label_file)
    node_map, label_map = {}, {}
    Y = []
    cnt = 0
    for idx, line in enumerate(lines):
        parts = line.split(" ")
        node_map[parts[0]] = idx
        y = []
        for label in parts[1:]:
            if label not in label_map:
                label_map[label] = cnt
                cnt += 1
            y.append(label_map[label])
        Y.append(y)
    L = np.array([y[0] for y in Y], dtype=np.int64)
    num_nodes = len(node_map)

    # ---- features ----
    lines = _read_lines(feature_file)
    num_features = len(lines[0].split(" ")) - 1
    X = np.zeros((num_nodes, num_features), dtype=np.float32)
    seen = set()
    for line in lines:
        parts = line.split(" ")
        node_id_str = parts[0]
        if node_id_str not in node_map:
            raise KeyError(
                f"Node '{node_id_str}' appears in {feature_file} but not in "
                f"{label_file}. All three files (features/graph/labels) must "
                f"reference the same set of node IDs."
            )
        node_id = node_map[node_id_str]
        X[node_id] = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        seen.add(node_id_str)
    missing = set(node_map) - seen
    if missing:
        raise ValueError(
            f"{len(missing)} node(s) from {label_file} have no row in "
            f"{feature_file}, e.g. {sorted(missing)[:5]}."
        )

    # ---- graph / adjacency ----
    edge_list = []
    lines = _read_lines(graph_file)
    for line in lines:
        parts = line.split(" ")
        src, dst = parts[0], parts[1]
        if src not in node_map or dst not in node_map:
            raise KeyError(
                f"Edge ({src}, {dst}) in {graph_file} references a node ID "
                f"not present in {label_file}."
            )
        i, j = node_map[src], node_map[dst]
        edge_list.append((i, j))
        edge_list.append((j, i))  # undirected

    if not edge_list:
        raise ValueError(f"No edges parsed from {graph_file}.")

    edge_index = np.array(edge_list, dtype=np.int64).T  # (2, E)
    # de-duplicate any repeated edges (e.g. file lists both directions already)
    edge_index = np.unique(edge_index, axis=1)

    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    A[edge_index[0], edge_index[1]] = 1.0

    return A, X, edge_index, L


def load_dataset(config) -> GraphData:
    """
    config keys: feature_file, graph_file, label_file, device
    """
    A, X, edge_index, L = _load_raw(
        config["feature_file"], config["graph_file"], config["label_file"]
    )

    graph = GraphData(
        A=torch.from_numpy(A),
        X=torch.from_numpy(X),
        edge_index=torch.from_numpy(edge_index),
        L=torch.from_numpy(L),
        device=config["device"],
    )

    print(
        "Nodes: {} | Edges: {} | Features: {} | Classes: {}".format(
            graph.num_nodes, edge_index.shape[1], graph.num_feas, graph.num_classes
        )
    )
    return graph