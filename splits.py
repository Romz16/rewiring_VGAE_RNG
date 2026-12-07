from __future__ import annotations
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split

def _split_indices(
    indices: np.ndarray,
    labels: np.ndarray,
    held_out_count: int,
    seed: int,
    stratify: bool,
) -> tuple[np.ndarray, np.ndarray]:
    stratifier = labels[indices] if stratify else None
    try:
        return train_test_split(indices, test_size=held_out_count, random_state=seed, stratify=stratifier)
    except ValueError:
        return train_test_split(indices, test_size=held_out_count, random_state=seed, stratify=None)

def apply_nested_split(data: Data, seed: int, device: torch.device) -> Data:
    """Create 60/10/10/20 train/inner/topology/test masks."""
    labels = data.y.detach().cpu().numpy()
    indices = np.arange(int(data.num_nodes))
    test_count = max(1, int(round(data.num_nodes * 0.20)))
    topology_count = max(1, int(round(data.num_nodes * 0.10)))
    inner_count = max(1, int(round(data.num_nodes * 0.10)))
    remaining, test_idx = _split_indices(indices, labels, test_count, seed, True)
    remaining, topology_idx = _split_indices(remaining, labels, topology_count, seed + 1, True)
    train_idx, inner_idx = _split_indices(remaining, labels, inner_count, seed + 2, True)

    def mask(values: np.ndarray) -> torch.Tensor:
        result = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        result[torch.as_tensor(values, dtype=torch.long, device=device)] = True
        return result

    data.train_mask = mask(train_idx)
    data.inner_val_mask = mask(inner_idx)
    data.topology_val_mask = mask(topology_idx)
    data.test_mask = mask(test_idx)
    return data
