# HyFuzClust:  Hybrid Fuzzy Clustering for Community Detection

Official implementation of **HyFuzClust**, a hybrid framework that integrates NMF and GNN-based representation learning with fuzzy clustering for robust community detection in complex networks.

---

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.12
- CUDA-enabled GPU (recommended)

Install dependencies:

```bash
pip install -r requirements.txt



Database/
 ├── cora/
 │   ├── features.txt
 │   ├── edges.txt
 │   └── group.txt
 ├── citeseer/
 ├── pubmed/
 ├── facebook/
 ├── enron/
 └── flickr/



 Dataset Preparation

Prepare datasets in the Database/ directory using the following structure:

Database/
 ├── cora/
 │   ├── features.txt
 │   ├── edges.txt
 │   └── group.txt
 ├── citeseer/
 ├── pubmed/
 ├── facebook/
 ├── enron/
 └── flickr/




Update dataset paths in configs.py if necessary.

Training
Static Networks

For static datasets (Cora, Citeseer, PubMed):

python train.py --dataset cora






Example:

python train.py --dataset citeseer --epochs 200 --runs 5
Dynamic Networks




For dynamic datasets (Enron, Facebook, Flickr):

python train_dynamic.py --dataset enron

Example:

python train_dynamic.py --dataset flickr --epochs 200
Configuration

Main training configurations are defined in:

configs.py

Important settings include:

learning rate
training epochs
number of communities
GNN hidden dimensions
fuzzy clustering parameters
noise regularization coefficients
centroid configurations

Modify these parameters according to the dataset and experimental requirements.




Evaluation

The model reports community detection performance using:

Accuracy (ACC)
Normalized Mutual Information (NMI)
ARI

Results are averaged over multiple random seeds.






Citation

If you use this code or find this work useful, please cite:

@article{hyfuzclust,
  title={HyFuzClust: A Hybrid Fuzzy Clustering Framework for Community Detection in Complex Networks},
  author={Anonymous},
  journal={},
  year={2026}
}
