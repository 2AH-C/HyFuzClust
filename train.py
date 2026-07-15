import argparse
import os
import random
import time
import numpy as np
import torch
from configs import DATASETS
from dataset import load_dataset
from pretrainer import PreTrainer
from model import Model
from evaluate import clusterscores

os.environ["OMP_NUM_THREADS"] = "1"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_pretraining(graph, cfg):
    pretrainer = PreTrainer({
        "net_shape": cfg["net_shape"],
        "att_shape": cfg["att_shape"],
        "pretrain_params_path": cfg["pretrain_params_path"],
        "seed": cfg["seed"],
        "pre_iterations": cfg["pre_iterations"],
    })
    pretrainer.pre_training(graph.A.detach().cpu().numpy(), "net")
    pretrainer.pre_training(graph.X.t().detach().cpu().numpy(), "att")
    pretrainer.save()

def build_model_config(cfg, graph, device):
    return {
        "device": device,
        "net_shape": cfg["net_shape"],
        "att_shape": cfg["att_shape"],
        "net_input_dim": graph.num_nodes,
        "att_input_dim": graph.num_feas,
        "num_classes": graph.num_classes,
        "is_init": True,
        "pretrain_params_path": cfg["pretrain_params_path"],
        "alpha": cfg["alpha"],
        "beta": cfg["beta"],
        "tau": cfg.get("tau", 1.0),
        "rec": cfg["rec"],
        "r": cfg["r"],
        "negc": cfg["negc"],
        "fuzzy_coef": cfg.get("fuzzy_coef", 0.0),
        "sep_coef": cfg.get("sep_coef", 0.0),
        "etaN_coef": cfg.get("etaN_coef", 0.0),
        "etaM_coef": cfg.get("etaM_coef", 0.0),
        "cls_coef": cfg.get("cls_coef", 1.0),
        "sim_coef": cfg.get("sim_coef", 0.0),        # <-- add this
        "gnn_hidden_dim": cfg.get("gnn_hidden_dim", 64),
        "dropout": cfg.get("dropout", 0.05),
        "num_subcentroids": cfg.get("num_subcentroids", 3),
    }

def train_one_run(graph, cfg, device, epochs, warmup_epochs=30, ramp_epochs=0, log_every=50):
    model_config = build_model_config(cfg, graph, device)
    model = Model(model_config).to(device)

    print(f"  Warmup: {warmup_epochs} epochs (reconstruction + GNN smoothness)...")
    original_cls_coef = model.cls_coef
    model.cls_coef = 0.0

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                                 weight_decay=cfg["weight_decay"])
    gnn_warmup_coef = cfg.get("gnn_warmup_coef", 1.0)
    for epoch in range(1, warmup_epochs + 1):
        optimizer.zero_grad()
        result = model.loss(graph)
        gnn_loss = model.gnn_warmup_loss(graph)
        (result["total"] + gnn_warmup_coef * gnn_loss).backward()
        optimizer.step()

    model.cls_coef = original_cls_coef

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"],
                                 weight_decay=cfg["weight_decay"])
    last_result = None
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        result = model.loss(graph)
        result["total"].backward()
        optimizer.step()
        last_result = result

        if epoch % log_every == 0 or epoch == epochs:
            logits = result["logits"].detach().cpu().numpy()
            y_pred = logits.argmax(axis=1)
            y_true = graph.L.detach().cpu().numpy()
            scores = clusterscores(y_pred, y_true)
            print(
                f"  epoch {epoch:4d}/{epochs} | total={result['total'].item():.4f} "
                f"recon={result['loss_net_recon'].item():.4f}+{result['loss_att_recon'].item():.4f} "
                f"lap={result['loss_lap'].item():.4f} nonneg={result['loss_nonneg'].item():.4f} "
                f"cls={result['loss_cls'].item():.4f} | ACC={scores['ACC']:.4f} NMI={scores['NMI']:.4f}"
            )

    y_pred = last_result["logits"].detach().cpu().numpy().argmax(axis=1)
    y_true = graph.L.detach().cpu().numpy()
    scores = clusterscores(y_pred, y_true)
    return scores

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    print(f"Using device: {device}")
    set_seed(cfg["seed"])
    graph = load_dataset({**cfg["dataset"], "device": device})

    if not args.no_pretrain:
        pretrain_path = cfg["pretrain_params_path"]
        if os.path.isfile(pretrain_path):
            print(f"[pretrain] Found existing pretrained params at {pretrain_path}, reusing.")
        else:
            print("[pretrain] Running NMF layer-wise pretraining...")
            run_pretraining(graph, cfg)
    else:
        print("[pretrain] Skipped (--no-pretrain): NMF factors will cold-start randomly.")

    runs = args.runs or cfg["runs"]
    epochs = args.epochs or cfg["epochs"]
    warmup_epochs = cfg.get("warmup_epochs", 30)

    all_scores = []
    start = time.perf_counter()
    for run in range(runs):
        print(f"\n=== Run {run + 1}/{runs} ===")
        set_seed(cfg["seed"] + run)
        scores = train_one_run(graph, cfg, device, epochs, warmup_epochs)
        all_scores.append(scores)

    elapsed = time.perf_counter() - start
    print(f"\n=== Final results over {runs} run(s), dataset={args.dataset} ===")
    for key in ("ACC", "NMI", "ARI"):
        vals = [s[key] for s in all_scores]
        print(f"{key}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")
    print(f"Total time: {elapsed:.2f}s")

if __name__ == "__main__":
    main()