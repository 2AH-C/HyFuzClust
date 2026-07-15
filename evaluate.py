import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)

def _cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    cost = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        cost[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = dict(zip(row_ind, col_ind))
    correct = sum(cost[i, mapping[i]] for i in row_ind)
    return correct / y_pred.size

def clusterscores(y_pred, y_true) -> dict:
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    return {
        "ACC": _cluster_acc(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
        "ARI": adjusted_rand_score(y_true, y_pred),
    }

def internal_validity(embedding: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_pred)) < 2:
        return float("nan")
    return float(silhouette_score(embedding, y_pred))

def temporal_stability(y_pred_prev, active_prev, y_pred_curr, active_curr) -> dict:
    joint = np.asarray(active_prev) & np.asarray(active_curr)
    n_active = int(joint.sum())
    if n_active < 2:
        return {"NMI": float("nan"), "ARI": float("nan"), "n_active": n_active}
    yp = np.asarray(y_pred_prev)[joint]
    yc = np.asarray(y_pred_curr)[joint]
    return {
        "NMI": float(normalized_mutual_info_score(yp, yc)),
        "ARI": float(adjusted_rand_score(yp, yc)),
        "n_active": n_active,
    }

def community_churn(y_pred_prev, active_prev, y_pred_curr, active_curr) -> float:
    joint = np.asarray(active_prev) & np.asarray(active_curr)
    if joint.sum() < 1:
        return float("nan")
    yp = np.asarray(y_pred_prev)[joint]
    yc = np.asarray(y_pred_curr)[joint]
    return float((yp != yc).mean())