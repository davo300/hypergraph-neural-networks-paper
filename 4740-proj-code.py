import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, DBLP as PyGDBLP
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import random
import math
from collections import deque, defaultdict
import scipy.sparse as sp

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================
# REPRODUCIBILITY
# ======================================================
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================================================
# DATA
# ======================================================
def hetero_dblp_to_author_graph(hetero_data):
    """Convert the heterogeneous DBLP graph into a homogeneous author-author graph
    using the author-paper-author meta-path. Labels and masks are taken from author nodes.
    """
    x = hetero_data['author'].x
    y = hetero_data['author'].y
    train_mask = hetero_data['author'].train_mask
    val_mask = hetero_data['author'].val_mask
    test_mask = hetero_data['author'].test_mask
    num_authors = hetero_data['author'].num_nodes
    num_papers = hetero_data['paper'].num_nodes

    # PyG DBLP stores author-paper relations. Use them to form an author-author graph.
    if ('author', 'to', 'paper') in hetero_data.edge_types:
        ap = hetero_data['author', 'to', 'paper'].edge_index
    elif ('author', 'paper') in hetero_data.edge_types:
        ap = hetero_data['author', 'paper'].edge_index
    else:
        raise KeyError(f"Could not find author-paper edges in edge types: {hetero_data.edge_types}")

    row = ap[0].cpu().numpy()
    col = ap[1].cpu().numpy()
    values = np.ones(row.shape[0], dtype=np.float32)

    author_paper = sp.coo_matrix((values, (row, col)), shape=(num_authors, num_papers)).tocsr()
    author_author = author_paper @ author_paper.T
    author_author.setdiag(0)
    author_author.eliminate_zeros()
    author_author.data[:] = 1.0
    author_author = author_author.tocoo()

    edge_index = torch.tensor(
        np.vstack([author_author.row, author_author.col]),
        dtype=torch.long,
    )

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_authors,
    )

def load_dataset(name):
    print(f"\n📥 Loading dataset: {name}")
    if name in ["Cora", "Citeseer", "PubMed"]:
        dataset = Planetoid(root=f"./data/{name}", name=name)
        return dataset, dataset[0]
    elif name == "DBLP":
        dataset = PyGDBLP(root="./data/DBLP")
        hetero_data = dataset[0]
        data = hetero_dblp_to_author_graph(hetero_data)
        return dataset, data
    else:
        raise ValueError(f"Unsupported dataset: {name}")


# ======================================================
# GRAPH BASELINES
# ======================================================
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, return_embedding=False):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.conv2(h, edge_index)
        if return_embedding:
            return h
        return out


class GAT(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=2, dropout=dropout)
        self.conv2 = GATConv(hidden * 2, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ======================================================
# HGNN+ STYLE LAYER
# Matrix-based normalized propagation
# X' = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2} X Theta
# ======================================================
def build_incidence_matrix(hyperedges, num_nodes, device):
    """
    hyperedges: list of 1D tensors of node indices
    returns:
        H: [num_nodes, num_hyperedges]
    """
    num_edges = len(hyperedges)
    H = torch.zeros((num_nodes, num_edges), dtype=torch.float32, device=device)

    for e_id, he in enumerate(hyperedges):
        he = torch.unique(he.to(device).long())
        if he.numel() == 0:
            continue
        H[he, e_id] = 1.0

    return H


def build_hypergraph_matrices(hyperedges, num_nodes, device):
    """
    Constructs:
      H   incidence matrix
      W   diagonal hyperedge weight matrix
      Dv  node degree diagonal
      De  hyperedge degree diagonal
    """
    H = build_incidence_matrix(hyperedges, num_nodes, device)   # [N, M]
    N, M = H.shape

    # Uniform hyperedge weights for now
    w = torch.ones(M, dtype=torch.float32, device=device)
    W = torch.diag(w)

    # Hyperedge degrees: number of nodes in each hyperedge
    de = H.sum(dim=0)  # [M]
    De_inv = torch.diag(1.0 / de.clamp(min=1.0))

    # Vertex degrees: sum of incident hyperedge weights
    dv = (H * w.unsqueeze(0)).sum(dim=1)  # [N]
    Dv_inv_sqrt = torch.diag(1.0 / torch.sqrt(dv.clamp(min=1.0)))

    return H, W, Dv_inv_sqrt, De_inv


class HGNNPlusLayer(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.theta = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x, hyperedges):
        """
        x: [N, F]
        hyperedges: list of tensors
        """
        N = x.size(0)
        device = x.device

        H, W, Dv_inv_sqrt, De_inv = build_hypergraph_matrices(hyperedges, N, device)

        # Propagation matrix:
        # G = Dv^{-1/2} H W De^{-1} H^T Dv^{-1/2}
        G = Dv_inv_sqrt @ H @ W @ De_inv @ H.t() @ Dv_inv_sqrt

        x = self.theta(x)
        x = G @ x
        return x


class HGNNPlus(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.layer1 = HGNNPlusLayer(in_dim, hidden)
        self.layer2 = HGNNPlusLayer(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, hyperedges, return_embedding=False):
        h = self.layer1(x, hyperedges)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.layer2(h, hyperedges)

        if return_embedding:
            return h
        return out


# ======================================================
# GRAPH / SUBGRAPH UTILITIES
# ======================================================
def edge_index_to_adj_list(edge_index, num_nodes):
    adj = [set() for _ in range(num_nodes)]
    src = edge_index[0].cpu().tolist()
    dst = edge_index[1].cpu().tolist()
    for u, v in zip(src, dst):
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def induced_edge_count(nodes_set, adj):
    count = 0
    for u in nodes_set:
        for v in adj[u]:
            if v in nodes_set and v > u:
                count += 1
    return count


def density_of_nodes(nodes_set, adj):
    if len(nodes_set) == 0:
        return 0.0
    return induced_edge_count(nodes_set, adj) / len(nodes_set)


def subgraph_degrees(nodes_set, adj):
    deg = {}
    for u in nodes_set:
        deg[u] = sum(1 for v in adj[u] if v in nodes_set)
    return deg


def bfs_distances_from_source(source, nodes_set, adj):
    dist = {source: 0}
    q = deque([source])

    while q:
        u = q.popleft()
        for v in adj[u]:
            if v in nodes_set and v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def diameter_of_nodes(nodes_set, adj):
    if len(nodes_set) <= 1:
        return 0

    max_d = 0
    for u in nodes_set:
        dist = bfs_distances_from_source(u, nodes_set, adj)
        if len(dist) != len(nodes_set):
            return float("inf")  # disconnected induced subgraph
        local_max = max(dist.values())
        max_d = max(max_d, local_max)
    return max_d


def graph_is_connected(adj):
    n = len(adj)
    if n == 0:
        return True
    start = 0
    visited = set([start])
    q = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    return len(visited) == n


def average_shortest_path_length(adj):
    n = len(adj)
    if n <= 1:
        return 1.0

    total = 0
    count = 0
    for s in range(n):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for t, d in dist.items():
            if t != s:
                total += d
                count += 1
    return total / max(count, 1)


# ======================================================
# PAPER-LIKE SUPPORTING FUNCTIONS
# Algorithm 2
# ======================================================
def distance_between_subgraphs(U, Z):
    """
    Paper-like distance:
    0 if identical
    else 2 - |U intersection Z|^2 / (|U||Z|)
    """
    if len(U) == 0 or len(Z) == 0:
        return 2.0
    if U == Z:
        return 0.0
    inter = len(U.intersection(Z))
    return 2.0 - (inter ** 2) / (len(U) * len(Z))


def objective_function(W_sets, adj, lam):
    total_density = sum(density_of_nodes(S, adj) for S in W_sets)
    total_distance = 0.0
    for i in range(len(W_sets)):
        for j in range(i + 1, len(W_sets)):
            total_distance += distance_between_subgraphs(W_sets[i], W_sets[j])
    return total_density + lam * total_distance


def is_distinct(candidate_set, W_sets):
    for S in W_sets:
        if distance_between_subgraphs(candidate_set, S) == 0.0:
            return False
    return True


# ======================================================
# DOSAGE: Much more faithful implementation
# ======================================================
def densest_subgraph(adj, alpha, beta, theta):
    """
    Closer to paper's DensestSubgraph:
    - start with full graph
    - repeatedly peel min-degree vertices
    - track best valid subgraph
    """
    current = set(range(len(adj)))
    best_set = set()
    best_density = -1.0

    while len(current) > 0:
        if alpha <= len(current) <= beta:
            diam = diameter_of_nodes(current, adj)
            if diam <= theta:
                dcur = density_of_nodes(current, adj)
                if dcur > best_density:
                    best_density = dcur
                    best_set = set(current)

        degs = subgraph_degrees(current, adj)
        if len(degs) == 0:
            break

        min_deg = min(degs.values())
        to_remove = {u for u, d in degs.items() if d == min_deg}
        current -= to_remove

        if len(current) < alpha:
            break

    return best_set


def expand_seed_to_candidate(seed, adj, alpha, beta, theta):
    """
    Practical candidate generator for DensestDistinctSubgraph.
    Grows a seed greedily using local density.
    """
    candidate = {seed}
    frontier = set(adj[seed])

    # grow until at least alpha
    while len(candidate) < alpha and len(frontier) > 0:
        best_node = None
        best_score = -1.0
        for v in frontier:
            trial = set(candidate)
            trial.add(v)
            if diameter_of_nodes(trial, adj) > theta:
                continue
            score = density_of_nodes(trial, adj)
            if score > best_score:
                best_score = score
                best_node = v

        if best_node is None:
            break

        candidate.add(best_node)
        frontier |= adj[best_node]
        frontier -= candidate

    if len(candidate) < alpha:
        return set()

    # continue growing up to beta if helpful
    improved = True
    while improved and len(candidate) < beta:
        improved = False
        best_node = None
        current_density = density_of_nodes(candidate, adj)
        best_score = current_density

        frontier = set()
        for u in candidate:
            frontier |= adj[u]
        frontier -= candidate

        for v in frontier:
            trial = set(candidate)
            trial.add(v)
            if diameter_of_nodes(trial, adj) > theta:
                continue
            score = density_of_nodes(trial, adj)
            if score > best_score:
                best_score = score
                best_node = v

        if best_node is not None:
            candidate.add(best_node)
            improved = True

    return candidate


def densest_distinct_subgraph(adj, W_sets, lam, alpha, beta, theta, max_trials=200):
    """
    Heuristic stand-in for the paper's DensestDistinctSubgraph.
    Still checks:
    - size bounds
    - diameter
    - distinctness
    - objective function
    """
    n = len(adj)
    degrees = np.array([len(adj[i]) for i in range(n)])
    seed_order = np.argsort(-degrees)

    best_set = set()
    best_obj = -1.0
    trials = 0

    for seed in seed_order:
        if trials >= max_trials:
            break
        trials += 1

        cand = expand_seed_to_candidate(int(seed), adj, alpha, beta, theta)
        if len(cand) == 0:
            continue
        if not is_distinct(cand, W_sets):
            continue

        Wtemp = W_sets + [cand]
        obj = objective_function(Wtemp, adj, lam)
        if obj > best_obj:
            best_obj = obj
            best_set = cand

    return best_set


def ensure_full_coverage(W_sets, adj, alpha, beta):
    covered = set()
    for S in W_sets:
        covered |= S

    n = len(adj)
    for u in range(n):
        if u not in covered:
            local = {u}
            neigh = sorted(list(adj[u]), key=lambda v: len(adj[v]), reverse=True)

            for v in neigh:
                local.add(v)
                if len(local) >= alpha:
                    break

            local = set(list(local)[:beta])
            W_sets.append(local)
            covered |= local

    return W_sets


def dosage_hyperedges_from_graph(edge_index, num_nodes, k=30, lam=0.5, alpha=4, beta=10):
    """
    DOSAGE main routine:
    closer to Algorithm 1 + 3
    """
    adj = edge_index_to_adj_list(edge_index, num_nodes)

    if graph_is_connected(adj):
        theta = max(2, int(round(2 * average_shortest_path_length(adj))))
    else:
        theta = max(2, int(round(math.log2(max(num_nodes, 2)))))

    initial = densest_subgraph(adj, alpha, beta, theta)

    W_sets = []
    if len(initial) > 0:
        W_sets.append(initial)

    while len(W_sets) < k:
        nxt = densest_distinct_subgraph(adj, W_sets, lam, alpha, beta, theta)
        if len(nxt) == 0:
            break
        W_sets.append(nxt)

    W_sets = ensure_full_coverage(W_sets, adj, alpha, beta)

    hyperedges = [torch.tensor(sorted(list(S)), dtype=torch.long) for S in W_sets if len(S) > 0]
    return hyperedges


# ======================================================
# OTHER HYPEREDGE CONSTRUCTIONS
# ======================================================
def knn_hyperedges(x, k=10):
    x = F.normalize(x, dim=1)
    sim = torch.mm(x, x.T)
    _, idx = torch.topk(sim, k=k, dim=1)

    hyperedges = []
    for i in range(idx.size(0)):
        hyperedges.append(torch.unique(idx[i].cpu()))
    return hyperedges


def multi_view_hyperedges(x, k=10):
    x = x.cpu().float()

    # View 1: original
    x1 = x

    # View 2: PCA
    from sklearn.decomposition import PCA
    n_comp = min(64, x.shape[0], x.shape[1])
    x2 = PCA(n_components=n_comp).fit_transform(x.numpy())
    x2 = torch.tensor(x2, dtype=torch.float32)

    # View 3: deterministic nonlinear transform
    x3 = torch.log1p(torch.abs(x))

    def knn(x_view):
        x_view = F.normalize(x_view, dim=1)
        sim = torch.mm(x_view, x_view.T)
        _, idx = torch.topk(sim, k=k, dim=1)

        hes = []
        for i in range(idx.size(0)):
            hes.append(torch.unique(idx[i]))
        return hes

    H1 = knn(x1)
    H2 = knn(x2)
    H3 = knn(x3)

    return H1 + H2 + H3

def knn_edge_index_from_embeddings(x, k=10):
    """
    Build a symmetric kNN graph from node embeddings/features.
    Returns edge_index in PyG format [2, E].
    """
    x = x.cpu().float()
    x = F.normalize(x, dim=1)

    sim = torch.mm(x, x.T)
    _, idx = torch.topk(sim, k=k, dim=1)   # includes self

    edges = set()
    num_nodes = x.size(0)

    for i in range(num_nodes):
        for j in idx[i].tolist():
            if i == j:
                continue
            a, b = sorted((i, j))
            edges.add((a, b))

    if len(edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    row = []
    col = []
    for u, v in edges:
        row.extend([u, v])
        col.extend([v, u])

    edge_index = torch.tensor([row, col], dtype=torch.long)
    return edge_index


def dynamic_dosage_hyperedges(x, k_knn=10, k_subgraphs=30, lam=0.5, alpha=4, beta=10):
    """
    Simplified dynamic DOSAGE approximation:
    embeddings -> kNN graph -> DOSAGE-style subgraphs -> hyperedges
    """
    edge_index = knn_edge_index_from_embeddings(x, k=k_knn)
    num_nodes = x.size(0)

    return dosage_hyperedges_from_graph(
        edge_index=edge_index,
        num_nodes=num_nodes,
        k=k_subgraphs,
        lam=lam,
        alpha=alpha,
        beta=beta
    )

# ======================================================
# TRAIN / EVAL
# ======================================================
def train(model, data, edge_index=None, hyperedges=None, is_hyper=False, epochs=100, lr=0.01, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()

        if is_hyper:
            out = model(data.x, hyperedges)
        else:
            out = model(data.x, edge_index)

        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"   🔄 Epoch {epoch}/{epochs} | Loss: {loss.item():.4f}")

def train_dynamic(model, data, initial_hyperedges, hyperedge_fn, rebuild_every=20, epochs=100, lr=0.01, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    x = data.x
    H = initial_hyperedges

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(x, H)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"   🔄 Epoch {epoch}/{epochs} | Loss: {loss.item():.4f}")

        if epoch % rebuild_every == 0 and epoch > 0:
            model.eval()
            with torch.no_grad():
                embeddings = model(x, H, return_embedding=True)
                H = hyperedge_fn(embeddings.detach().cpu())
            model.train()

    model.final_hyperedges = H
    return model


def evaluate(model, data, edge_index=None, hyperedges=None, is_hyper=False):
    model.eval()
    with torch.no_grad():
        if is_hyper:
            out = model(data.x, hyperedges)
        else:
            out = model(data.x, edge_index)

        pred = out.argmax(dim=1)

        acc = accuracy_score(
            data.y[data.test_mask].cpu(),
            pred[data.test_mask].cpu()
        )
        f1 = f1_score(
            data.y[data.test_mask].cpu(),
            pred[data.test_mask].cpu(),
            average="macro"
        )
    return acc, f1


def run_model(name, model_fn, train_fn, eval_fn, seeds=1):
    accs, f1s = [], []

    print(f"\n🚀 Running {name} with {seeds} seeds...")

    for seed in range(seeds):
        print(f"\n   🔁 Seed {seed+1}/{seeds}")
        set_seed(seed)

        model = model_fn().to(device)
        train_fn(model)
        acc, f1 = eval_fn(model)

        print(f"   📊 Seed {seed+1} -> Acc: {acc:.4f}, F1: {f1:.4f}")
        accs.append(acc)
        f1s.append(f1)

    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)


# ======================================================
# MAIN EXPERIMENT
# ======================================================
datasets = ["DBLP"]
final_results = {}

for name in datasets:
    print("\n" + "=" * 60)
    print(f"📚 DATASET: {name}")
    print("=" * 60)

    dataset, data = load_dataset(name)
    data = data.to(device)

    final_results[name] = {}

    if name in ["Cora", "Citeseer", "PubMed"]:
        in_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif name == "DBLP":
        in_dim = data.x.size(1)
        out_dim = int(data.y.max().item()) + 1
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    # Graph baselines
    def gcn_model():
        return GCN(in_dim, 16, out_dim)

    def gat_model():
        return GAT(in_dim, 8, out_dim)

    def hgnn_model():
        return HGNNPlus(in_dim, 32, out_dim)

    # ----------- 1 -----------
    print("\n🔵 Training GCN...")
    gcn_acc, gcn_acc_std, gcn_f1, gcn_f1_std = run_model(
        "GCN",
        gcn_model,
        lambda m: train(m, data, edge_index=data.edge_index, is_hyper=False),
        lambda m: evaluate(m, data, edge_index=data.edge_index, is_hyper=False)
    )
    final_results[name]["GCN"] = (gcn_acc, gcn_acc_std, gcn_f1, gcn_f1_std)

    # ----------- 2 -----------

    print("\n🟣 Training GAT...")
    gat_acc, gat_acc_std, gat_f1, gat_f1_std = run_model(
        "GAT",
        gat_model,
        lambda m: train(m, data, edge_index=data.edge_index, is_hyper=False),
        lambda m: evaluate(m, data, edge_index=data.edge_index, is_hyper=False)
    )
    final_results[name]["GAT"] = (gat_acc, gat_acc_std, gat_f1, gat_f1_std)

    # ----------- 3 -----------

    print("\n🟢 Training HGNN-KNN...")
    knn_hes = knn_hyperedges(data.x.detach().cpu(), k=10)
    hgnn_acc, hgnn_acc_std, hgnn_f1, hgnn_f1_std = run_model(
        "HGNN-KNN",
        hgnn_model,
        lambda m, hes=knn_hes: train(m, data, hyperedges=hes, is_hyper=True),
        lambda m, hes=knn_hes: evaluate(m, data, hyperedges=hes, is_hyper=True)
    )
    final_results[name]["HGNN-KNN"] = (hgnn_acc, hgnn_acc_std, hgnn_f1, hgnn_f1_std)

    # ----------- 4 -----------

    print("\n🟠 Training DOSAGE-style...")
    dosage_hes = dosage_hyperedges_from_graph(
        edge_index=data.edge_index.cpu(),
        num_nodes=data.num_nodes,
        k=30,
        lam=0.5,
        alpha=4,
        beta=10
    )
    dos_acc, dos_acc_std, dos_f1, dos_f1_std = run_model(
        "DOSAGE-style",
        hgnn_model,
        lambda m, hes=dosage_hes: train(m, data, hyperedges=hes, is_hyper=True),
        lambda m, hes=dosage_hes: evaluate(m, data, hyperedges=hes, is_hyper=True)
    )
    final_results[name]["DOSAGE-style"] = (dos_acc, dos_acc_std, dos_f1, dos_f1_std)
    
    # ----------- 5 -----------

    print("\n🔵 Training dynamic HGNN-KNN...")
    knn_hes = knn_hyperedges(data.x.detach().cpu(), k=10)
    hgnn_acc, hgnn_acc_std, hgnn_f1, hgnn_f1_std = run_model(
        "Dynamic-HGNN-KNN",
        hgnn_model,
        lambda m, hes=knn_hes: train_dynamic(
            m,
            data,
            initial_hyperedges=hes,
            hyperedge_fn=lambda emb: knn_hyperedges(emb.detach().cpu(), k=10)
        ),
        lambda m: evaluate(m, data, hyperedges=m.final_hyperedges, is_hyper=True)
    )
    final_results[name]["Dynamic-HGNN-KNN"] = (hgnn_acc, hgnn_acc_std, hgnn_f1, hgnn_f1_std)

    # ----------- 6 -----------

    print("\n🟡 Training Dynamic LFH-multiview...")

    lfh_hes = multi_view_hyperedges(data.x.detach().cpu())

    lfh_acc, lfh_acc_std, lfh_f1, lfh_f1_std = run_model(
        "Dynamic-LFH-multiview",
        hgnn_model,
        lambda m, hes=lfh_hes: train_dynamic(
            m,
            data,
            initial_hyperedges=hes,
            hyperedge_fn=lambda emb: multi_view_hyperedges(emb, k=10)
        ),
        lambda m: evaluate(m, data, hyperedges=m.final_hyperedges, is_hyper=True)
    )
    final_results[name]["Dynamic-LFH-multiview"] = (lfh_acc, lfh_acc_std, lfh_f1, lfh_f1_std)

    # ----------- 7 -----------

    print("\n🟠 Training Dynamic-DOSAGE-approx...")

    dos_init_hes = dosage_hyperedges_from_graph(
        edge_index=data.edge_index.cpu(),
        num_nodes=data.num_nodes,
        k=30,
        lam=0.5,
        alpha=4,
        beta=10
    )

    dos_acc, dos_acc_std, dos_f1, dos_f1_std = run_model(
        "Dynamic-DOSAGE-approx",
        hgnn_model,
        lambda m, hes=dos_init_hes: train_dynamic(
            m,
            data,
            initial_hyperedges=hes,
            hyperedge_fn=lambda emb: dynamic_dosage_hyperedges(
                emb,
                k_knn=10,
                k_subgraphs=30,
                lam=0.5,
                alpha=4,
                beta=10
            ),
            rebuild_every=20
        ),
        lambda m: evaluate(m, data, hyperedges=m.final_hyperedges, is_hyper=True)
    )

final_results[name]["Dynamic-DOSAGE-approx"] = (
    dos_acc, dos_acc_std, dos_f1, dos_f1_std
)

print("\n" + "=" * 60)
print("🏁 FINAL RESULTS TABLE")
print("=" * 60)

for dataset_name, res in final_results.items():
    print(f"\n📊 Dataset: {dataset_name}")
    for model_name, (acc, acc_std, f1, f1_std) in res.items():
        print(
            f"{model_name:18} | "
            f"Acc: {acc:.4f} ± {acc_std:.4f} | "
            f"F1: {f1:.4f} ± {f1_std:.4f}"
        )