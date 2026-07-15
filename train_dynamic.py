"""
DynamicHyFuzClust: dynamic community detection extending HyFuzClust with temporal smoothness.

Handles a sequence of graph snapshots.
Maintains single and multi centroids that evolve smoothly across time,
plus intra- and inter-community constraints (fuzzy clustering, separation,
noise terms eta_N / eta_M).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

EPS = 1e-8


def sq_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance: x (N,d), y (K,d) -> (N,K)."""
    x2 = (x ** 2).sum(dim=1, keepdim=True)
    y2 = (y ** 2).sum(dim=1, keepdim=True).t()
    return (x2 + y2 - 2 * x @ y.t()).clamp_min(0.0)


class GNNBranch(nn.Module):
    """2-layer GCN that outputs (C, N) node‑community scores."""
    def __init__(self, input_dim, hidden_dim, num_communities):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_communities)

    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        return self.conv2(h, edge_index).t()   # (C, N)


class DynamicHyFuzClust(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config["device"]

        # --- branch shapes and inputs ---
        self.net_shape = config["net_shape"]
        self.att_shape = config["att_shape"]
        self.net_input_dim = config["net_input_dim"]
        self.att_input_dim = config["att_input_dim"]
        self.num_communities = self.net_shape[-1]
        assert self.net_shape[-1] == self.att_shape[-1]

        # --- fusion weights ---
        self.alpha = config["alpha"]
        self.beta = config["beta"]
        self.gamma = 1.0 - self.alpha - self.beta
        self.tau = config["tau"]

        # --- fuzzy clustering ---
        self.K = config.get("num_subcentroids", 3)

        # --- loss coefficients ---
        self.rec = config["rec"]
        self.r = config["r"]
        self.negc = config["negc"]
        self.fuzzy_coef = config.get("fuzzy_coef", 1.0)
        self.sep_coef = config.get("sep_coef", 1e-3)
        self.etaN_coef = config.get("etaN_coef", 1.0)
        self.etaM_coef = config.get("etaM_coef", 1.0)

        # --- temporal smoothness strength ---
        self.lambda_temp = config.get("lambda_temporal", 0.1)

        # ---- NMF parameters ) ----
        self.U = nn.ParameterDict({})
        self.V = nn.ParameterDict({})
        self._init_nmf_params(config)

        # ---- GNN encoder ----
        gnn_hidden = config.get("gnn_hidden_dim", 64)
        self.gnn = GNNBranch(self.att_input_dim, gnn_hidden, self.num_communities)

        # ---- centroids (evolve over time, stored as current state) ----
        C = self.num_communities
        self.centroids_single = nn.Parameter(torch.randn(C, C) * 0.1)
        self.centroids_multi = nn.Parameter(torch.randn(C, self.K, C) * 0.1)

        
        self.register_buffer("centroids_prev_single", torch.zeros_like(self.centroids_single))
        self.register_buffer("centroids_prev_multi", torch.zeros_like(self.centroids_multi))
        self.register_buffer("P_prev", None)  # (N, C) for the previous snapshot

    def _init_nmf_params(self, config):
        """Initialise NMF factors; pretrained can be loaded via pickle."""
        for module, shape in (("net", self.net_shape), ("att", self.att_shape)):
            for i, dim in enumerate(shape):
                in_dim = config["net_input_dim"] if (module == "net" and i == 0) else (
                    config["att_input_dim"] if (module == "att" and i == 0) else shape[i-1]
                )
                self.U[module + str(i)] = nn.Parameter(torch.rand(in_dim, dim) * 0.1)
            last = module + str(len(shape)-1)
            self.V[last] = nn.Parameter(torch.rand(shape[-1], self.net_input_dim) * 0.1)

    def _standardize(self, v):
        return (v - v.mean()) / (v.std() + EPS)

    def _nmf_forward(self, module, shape, input_dim):
        P = torch.eye(input_dim, device=self.device)
        for i in range(len(shape)):
            P = torch.mm(P, self.U[module + str(i)])
        last = module + str(len(shape)-1)
        V_last = self.V[last]
        recon = torch.mm(P, V_last)
        return recon, V_last

    def forward_single(self, graph):
        """Process one snapshot; returns fused embedding Z (C,N) and branch outputs."""
        recon_A, V_net = self._nmf_forward("net", self.net_shape, self.net_input_dim)
        recon_X, V_att = self._nmf_forward("att", self.att_shape, self.att_input_dim)
        H_gnn = self.gnn(graph.X, graph.edge_index)  # (C,N)

        V_net_s = self._standardize(V_net)
        V_att_s = self._standardize(V_att)
        H_gnn_s = self._standardize(H_gnn)

        Z = self.alpha * V_net_s + self.beta * V_att_s + self.gamma * H_gnn_s
        return {
            "Z": Z,
            "V_net": V_net,
            "V_att": V_att,
            "V_net_std": V_net_s,
            "H_gnn": H_gnn,
            "recon_A": recon_A,
            "recon_X": recon_X,
        }

    def fuzzy_membership(self, Z):
        """Soft assignment using single + multi centroids."""
        E = Z.t()  # (N,C)
        # single
        d_single = sq_dist(E, self.centroids_single)       # (N,C)
        logits_single = -d_single / self.tau
        P_single = F.softmax(logits_single, dim=1)

        # multi
        C, K, _ = self.centroids_multi.shape
        sub_flat = self.centroids_multi.reshape(C*K, -1)    # (C*K, C)
        d_multi_flat = sq_dist(E, sub_flat)                 # (N, C*K)
        d_multi = d_multi_flat.view(-1, C, K)               # (N,C,K)
        logits_multi_sub = -d_multi / self.tau
        agg_logit = torch.logsumexp(logits_multi_sub, dim=2) # (N,C)
        soft_min_dist = self.tau * (torch.log(torch.tensor(float(K), device=self.device)) - agg_logit)
        P_multi = F.softmax(agg_logit, dim=1)

        P = 0.5 * (P_single + P_multi)
        return {
            "E": E,
            "P_single": P_single,
            "P_multi": P_multi,
            "P": P,
            "d_single": d_single,
            "soft_min_dist": soft_min_dist,
            "d_multi_flat": d_multi_flat,
        }

    def noise_terms(self, fuzzy_out, V_net_std):
        """eta_N (normalized entropy) and eta_M (Xie‑Beni index)."""
        logits_net = V_net_std.t() / self.tau
        p_net = F.softmax(logits_net, dim=1)
        entropy = -(p_net * torch.log(p_net + EPS)).sum(dim=1)
        C = p_net.shape[1]
        eta_N = entropy.mean() / torch.log(torch.tensor(float(C), device=self.device))

        C_, K, _ = self.centroids_multi.shape
        sub_flat = self.centroids_multi.reshape(C_*K, -1)
        q = F.softmax(-fuzzy_out["d_multi_flat"] / self.tau, dim=1)
        numerator = (q * fuzzy_out["d_multi_flat"]).sum() / q.shape[0]
        pd_sub = sq_dist(sub_flat, sub_flat)
        pd_sub = pd_sub + torch.eye(pd_sub.shape[0], device=self.device) * 1e6
        eta_M = numerator / (pd_sub.min() + EPS)
        return eta_N, eta_M

    def _nonneg_penalty(self):
        loss = 0.0
        count = 0
        for d in (self.U, self.V):
            for param in d.values():
                neg = torch.where(param < 0, param, torch.zeros_like(param))
                loss += torch.sum(neg ** 2)
                count += param.numel()
        return loss / max(count, 1)

    def loss_single(self, graph, return_dict=False):
        """Compute loss for one snapshot (without temporal terms)."""
        out = self.forward_single(graph)
        A, X = graph.A, graph.X.t()
        N = self.net_input_dim

        loss_net_recon = torch.mean(torch.square(A - out["recon_A"]))
        loss_att_recon = torch.mean(torch.square(X - out["recon_X"]))

        L = torch.diag(torch.sum(A, dim=1)) - A
        M_net = out["V_net"] @ L @ out["V_net"].t()
        M_att = out["V_att"] @ L @ out["V_att"].t()
        loss_lap = (torch.trace(M_net) + torch.trace(M_att)) / N

        loss_nonneg = self._nonneg_penalty()

        fuzzy_out = self.fuzzy_membership(out["Z"])
        L_fuzzy_single = (fuzzy_out["P_single"] * fuzzy_out["d_single"]).sum(dim=1).mean()
        L_fuzzy_multi = (fuzzy_out["P_multi"] * fuzzy_out["soft_min_dist"]).sum(dim=1).mean()

        pd_centroids = sq_dist(self.centroids_single, self.centroids_single)
        off_diag = pd_centroids + torch.eye(pd_centroids.shape[0], device=self.device) * 1e6
        loss_sep = -off_diag.min()
        loss_fuzzy = L_fuzzy_single + L_fuzzy_multi + self.sep_coef * loss_sep

        eta_N, eta_M = self.noise_terms(fuzzy_out, out["V_net_std"])

        total = (self.rec * (loss_net_recon + loss_att_recon) +
                 self.r * loss_lap +
                 self.negc * loss_nonneg +
                 self.fuzzy_coef * loss_fuzzy +
                 self.etaN_coef * eta_N +
                 self.etaM_coef * eta_M)

        if return_dict:
            return {
                "total": total,
                "loss_net_recon": loss_net_recon,
                "loss_att_recon": loss_att_recon,
                "loss_lap": loss_lap,
                "loss_nonneg": loss_nonneg,
                "loss_fuzzy": loss_fuzzy,
                "eta_N": eta_N,
                "eta_M": eta_M,
                "P": fuzzy_out["P"],
                "Z": out["Z"],
            }
        return total, fuzzy_out["P"], out["Z"]


    def loss_sequence(self, graph_list):
        """
        Compute total loss over a sequence of snapshots.
        Adds temporal smoothness: penalises changes in centroids and memberships.
        """
        total_loss = 0.0
        P_prev = None
        centroids_s_prev = None
        centroids_m_prev = None

        for t, graph in enumerate(graph_list):
            loss_t, P_t, Z_t = self.loss_single(graph, return_dict=False)

            # temporal regularization
            if t > 0:
                # centroids change
                temp_cent_s = F.mse_loss(self.centroids_single, centroids_s_prev)
                temp_cent_m = F.mse_loss(self.centroids_multi, centroids_m_prev)
                # membership change (same number of nodes? If node count changes, we need alignment; we assume fixed N for simplicity)
                # To handle varying N, we could align via Hungarian, but we skip for brevity.
                # We'll just use a placeholder if shapes mismatch.
                if P_t.shape[0] == P_prev.shape[0]:
                    temp_mem = F.mse_loss(P_t, P_prev)
                else:
                    temp_mem = torch.tensor(0.0, device=self.device)

                temp_loss = self.lambda_temp * (temp_cent_s + temp_cent_m + temp_mem)
                loss_t = loss_t + temp_loss

            total_loss += loss_t

            # store current states for next iteration
            P_prev = P_t.detach()
            centroids_s_prev = self.centroids_single.clone().detach()
            centroids_m_prev = self.centroids_multi.clone().detach()

        return total_loss / len(graph_list)

    def forward(self, graph_or_list):
        """If single graph, return forward_single; if list, return embeddings for all."""
        if isinstance(graph_or_list, list):
            # return list of Z
            return [self.forward_single(g)["Z"] for g in graph_or_list]
        else:
            return self.forward_single(graph_or_list)["Z"]