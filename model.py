"""
HyFuzClust model with supervised classification head.
(Extended with optional fuzzy clustering, noise regularisation, and similarity.)
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

EPS = 1e-8

def sq_dist(x, y):
    x2 = (x ** 2).sum(dim=1, keepdim=True)
    y2 = (y ** 2).sum(dim=1, keepdim=True).t()
    return (x2 + y2 - 2 * x @ y.t()).clamp_min(0.0)

class GNNBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_communities, dropout=0.0):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_communities)
        self.dropout = dropout
    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        return h.t()  # (C, N)

class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config["device"]
        self.net_shape = config["net_shape"]
        self.att_shape = config["att_shape"]
        self.net_input_dim = config["net_input_dim"]
        self.att_input_dim = config["att_input_dim"]
        self.num_communities = self.net_shape[-1]
        assert self.net_shape[-1] == self.att_shape[-1]
        self.is_init = config["is_init"]
        self.pretrain_params_path = config["pretrain_params_path"]

        # Fusion weights
        self.alpha = config["alpha"]
        self.beta = config["beta"]
        self.gamma = 1.0 - self.alpha - self.beta
        self.tau = config.get("tau", 1.0)

        # Loss coefficients
        self.rec = config["rec"]
        self.r = config["r"]
        self.negc = config["negc"]
        self.fuzzy_coef = config.get("fuzzy_coef", 0.0)
        self.sep_coef = config.get("sep_coef", 0.0)
        self.etaN_coef = config.get("etaN_coef", 0.0)
        self.etaM_coef = config.get("etaM_coef", 0.0)
        self.cls_coef = config.get("cls_coef", 1.0)
        self.sim_coef = config.get("sim_coef", 0.0)    # <-- NEW

        # NMF branches
        self.U = nn.ParameterDict({})
        self.V = nn.ParameterDict({})
        self._init_nmf_params()

        # GNN branch with dropout
        gnn_hidden = config.get("gnn_hidden_dim", 64)
        dropout = config.get("dropout", 0.05)
        self.gnn = GNNBranch(self.att_input_dim, gnn_hidden, self.num_communities, dropout)

        # Classification head (on fused embedding E = Z^T, shape (N, C))
        self.classifier = nn.Linear(self.num_communities, config["num_classes"])

        # Fuzzy clustering centroids (always initialised, used if coefficients > 0)
        C = self.num_communities
        K = config.get("num_subcentroids", 3)
        self.K = K
        self.centroids_single = nn.Parameter(torch.randn(C, C) * 0.1)
        self.centroids_multi = nn.Parameter(torch.randn(C, K, C) * 0.1)

    def _init_nmf_params(self):
        pretrained = None
        if self.is_init and os.path.isfile(self.pretrain_params_path):
            with open(self.pretrain_params_path, "rb") as handle:
                U_init, V_init = pickle.load(handle)
            net_keys_expected = [f"net{i}" for i in range(len(self.net_shape))]
            att_keys_expected = [f"att{i}" for i in range(len(self.att_shape))]
            if all(k in U_init for k in net_keys_expected + att_keys_expected):
                pretrained = (U_init, V_init)
        for module, shape in (("net", self.net_shape), ("att", self.att_shape)):
            for i in range(len(shape)):
                name = module + str(i)
                if pretrained is not None:
                    U_init, _ = pretrained
                    self.U[name] = nn.Parameter(torch.tensor(U_init[name], dtype=torch.float32))
                else:
                    in_dim = (self.net_input_dim if module=="net" else self.att_input_dim) if i==0 else shape[i-1]
                    self.U[name] = nn.Parameter(torch.rand(in_dim, shape[i]) * 0.1)
            last = module + str(len(shape)-1)
            if pretrained is not None:
                _, V_init = pretrained
                self.V[last] = nn.Parameter(torch.tensor(V_init[last], dtype=torch.float32))
            else:
                self.V[last] = nn.Parameter(torch.rand(shape[-1], self.net_input_dim) * 0.1)

    def _nmf_forward(self, module, shape):
        P = self.U[module + "0"]
        for i in range(1, len(shape)):
            P = torch.mm(P, self.U[module + str(i)])
        last = module + str(len(shape)-1)
        V_last = self.V[last]
        recon = torch.mm(P, V_last)
        return recon, V_last

    @staticmethod
    def _standardize(v):
        return (v - v.mean()) / (v.std() + EPS)

    def forward(self, graph):
        recon_A, V_net = self._nmf_forward("net", self.net_shape)
        recon_X, V_att = self._nmf_forward("att", self.att_shape)
        H_gnn = self.gnn(graph.X, graph.edge_index)  # (C, N)
        V_net_s = self._standardize(V_net)
        V_att_s = self._standardize(V_att)
        H_gnn_s = self._standardize(H_gnn)
        Z = self.alpha * V_net_s + self.beta * V_att_s + self.gamma * H_gnn_s   # (C, N)
        E = Z.t()  # (N, C) node embeddings
        logits = self.classifier(E)  # (N, num_classes)
        return {
            "Z": Z,
            "E": E,
            "logits": logits,
            "recon_A": recon_A,
            "recon_X": recon_X,
            "V_net": V_net,
            "V_att": V_att,
            "V_net_std": V_net_s,
            "H_gnn": H_gnn,
        }

    # ---------- FUZZY CLUSTERING AND NOISE TERMS ----------
    def fuzzy_membership(self, Z):
        E = Z.t()
        # Single centroid
        d_single = sq_dist(E, self.centroids_single)
        logits_single = -d_single / self.tau
        P_single = F.softmax(logits_single, dim=1)
        # Multi centroid
        C, K, _ = self.centroids_multi.shape
        sub_flat = self.centroids_multi.reshape(C * K, -1)
        d_multi_flat = sq_dist(E, sub_flat)
        d_multi = d_multi_flat.view(-1, C, K)
        logits_multi_sub = -d_multi / self.tau
        agg_logit = torch.logsumexp(logits_multi_sub, dim=2)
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
        # eta_N
        logits_net = V_net_std.t() / self.tau
        p_net = F.softmax(logits_net, dim=1)
        entropy = -(p_net * torch.log(p_net + EPS)).sum(dim=1)
        C = p_net.shape[1]
        eta_N = entropy.mean() / torch.log(torch.tensor(float(C), device=self.device))
        # eta_M
        C_, K, _ = self.centroids_multi.shape
        sub_flat = self.centroids_multi.reshape(C_ * K, -1)
        q = F.softmax(-fuzzy_out["d_multi_flat"] / self.tau, dim=1)
        numerator = (q * fuzzy_out["d_multi_flat"]).sum() / q.shape[0]
        pd_sub = sq_dist(sub_flat, sub_flat)
        pd_sub = pd_sub + torch.eye(pd_sub.shape[0], device=self.device) * 1e6
        min_sep = pd_sub.min()
        eta_M = numerator / (min_sep + EPS)
        return eta_N, eta_M

    def gnn_warmup_loss(self, graph):
        H_gnn = self.gnn(graph.X, graph.edge_index)
        H_gnn_s = self._standardize(H_gnn)
        A = graph.A
        L = torch.diag(torch.sum(A, dim=1)) - A
        M = H_gnn_s @ L @ H_gnn_s.t()
        return torch.trace(M) / self.net_input_dim

    def _nonneg_penalty(self):
        loss = 0.0
        count = 0
        for d in (self.U, self.V):
            for _, param in d.items():
                neg_part = torch.where(param < 0, param, torch.zeros_like(param))
                loss += torch.sum(neg_part ** 2)
                count += param.numel()
        return loss / max(count, 1)

    # ---------- FULL LOSS  ----------
    def loss(self, graph):
        out = self.forward(graph)
        A, X = graph.A, graph.X.t()
        N = self.net_input_dim

        # 1) Reconstruction losses
        loss_net_recon = torch.mean(torch.square(A - out["recon_A"]))
        loss_att_recon = torch.mean(torch.square(X - out["recon_X"]))

       
        L = torch.diag(torch.sum(A, dim=1)) - A
        M_net = out["V_net"] @ L @ out["V_net"].t()
        M_att = out["V_att"] @ L @ out["V_att"].t()
        loss_lap = (torch.trace(M_net) + torch.trace(M_att)) / N

        # 3) Non-negativity penalty
        loss_nonneg = self._nonneg_penalty()

       
        if graph.L is not None and self.cls_coef > 0:
            mask = graph.L >= 0
            logits = out["logits"][mask]
            labels = graph.L[mask]
            loss_cls = F.cross_entropy(logits, labels)
        else:
            loss_cls = torch.tensor(0.0, device=self.device)

        # ---------- 5) FUZZY CLUSTERING + NOISE TERMS  ----------
        if self.fuzzy_coef > 0 or self.etaN_coef > 0 or self.etaM_coef > 0:
            fuzzy_out = self.fuzzy_membership(out["Z"])
            # Intra‑community: fuzzy compactness
            L_fuzzy_single = (fuzzy_out["P_single"] * fuzzy_out["d_single"]).sum(dim=1).mean()
            L_fuzzy_multi = (fuzzy_out["P_multi"] * fuzzy_out["soft_min_dist"]).sum(dim=1).mean()
            # Inter‑community: separation (push single centroids apart)
            pd_centroids = sq_dist(self.centroids_single, self.centroids_single)
            off_diag = pd_centroids + torch.eye(pd_centroids.shape[0], device=self.device) * 1e6
            loss_sep = -off_diag.min()
            loss_fuzzy = L_fuzzy_single + L_fuzzy_multi + self.sep_coef * loss_sep
            # Noise terms (normalised entropy + Xie‑Beni index)
            eta_N, eta_M = self.noise_terms(fuzzy_out, out["V_net_std"])
        else:
            loss_fuzzy = torch.tensor(0.0, device=self.device)
            eta_N = torch.tensor(0.0, device=self.device)
            eta_M = torch.tensor(0.0, device=self.device)

        # ---------- 6) SIMILARITY  ----------
        if self.sim_coef > 0:
            Z = out["Z"]  # (C, N)
            loss_sim = torch.trace(Z @ L @ Z.t()) / N
        else:
            loss_sim = torch.tensor(0.0, device=self.device)

        # ---------- 7) TOTAL LOSS ----------
        total = (
            self.rec * (loss_net_recon + loss_att_recon)
            + self.r * loss_lap
            + self.negc * loss_nonneg
            + self.cls_coef * loss_cls
            + self.fuzzy_coef * loss_fuzzy
            + self.etaN_coef * eta_N
            + self.etaM_coef * eta_M
            + self.sim_coef * loss_sim
        )

        return {
            "total": total,
            "loss_net_recon": loss_net_recon,
            "loss_att_recon": loss_att_recon,
            "loss_lap": loss_lap,
            "loss_nonneg": loss_nonneg,
            "loss_cls": loss_cls,
            "loss_fuzzy": loss_fuzzy,
            "loss_sim": loss_sim,
            "eta_N": eta_N,
            "eta_M": eta_M,
            "logits": out["logits"],
        }