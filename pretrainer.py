import pickle
import os
from tqdm import tqdm
from sklearn.decomposition import NMF

class PreTrainer:
    def __init__(self, config):
        self.net_shape = config["net_shape"]
        self.att_shape = config["att_shape"]
        self.pretrain_params_path = config["pretrain_params_path"]
        self.seed = config["seed"]
        self.pre_iterations = config["pre_iterations"]
        self.U_init = {}
        self.V_init = {}
        self.Z = None
        self.layers = None

    def _setup_z(self, i, modal):
        if i == 0:
            self.Z = self.A
        else:
            self.Z = self.V_init[modal + str(i - 1)]

    def _sklearn_pretrain(self, i):
        nmf_model = NMF(
            n_components=self.layers[i],
            init="random",
            random_state=self.seed,
            max_iter=self.pre_iterations,
        )
        U = nmf_model.fit_transform(self.Z)
        V = nmf_model.components_
        return U, V

    def pre_training(self, data, module):
        self.A = data
        self.layers = self.net_shape if module == "net" else self.att_shape
        print(f"\n[PreTrainer] Layer-wise NMF pre-training started for '{module}' branch.")
        for i in tqdm(range(len(self.layers)), desc=f"{module} layers", leave=True):
            self._setup_z(i, module)
            U, V = self._sklearn_pretrain(i)
            name = module + str(i)
            self.U_init[name] = U
            self.V_init[name] = V

    def save(self):
        os.makedirs(os.path.dirname(self.pretrain_params_path), exist_ok=True)
        with open(self.pretrain_params_path, "wb") as handle:
            pickle.dump([self.U_init, self.V_init], handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[PreTrainer] Saved pretrained params to {self.pretrain_params_path}")