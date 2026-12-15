"""Secure federated learning for multi-hospital medical AI.

Modules
-------
config     ExpConfig dataclass and the command-line interface
data       MedMNIST loading, hospital partitioning, poisoned views
models     SmallCNN and ResNet-18 with GroupNorm, flat-vector helpers
client     local training (FedAvg / FedProx), evaluation, root-set scoring
attacks    label flip, backdoor, sign flip, scaling, ALIE, IPM
defenses   FedAvg, median, trimmed mean, Krum, Multi-Krum, FLTrust, HTA
trust      the proposed reputation mechanism
metrics    clinical, security and fairness metrics
server     the federated simulation loop
"""

__version__ = "0.1.0"
