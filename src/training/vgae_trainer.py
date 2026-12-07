"""Training utilities for VGAE embedding extraction."""

from __future__ import annotations

import numpy as np
import torch
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import VGAE

from src.models.vgae import VGAEParams, build_vgae
from src.utils.seed import set_seed


class VGAETrainer:
    """Train VGAE models and extract latent embeddings."""

    def __init__(self, device: torch.device) -> None:
        """Initialize the trainer.

        Args:
            device: Target PyTorch device.
        """
        self.device = device

    def train(
        self,
        data: Data,
        params: VGAEParams,
        epochs: int,
        seed: int,
        edge_index: torch.Tensor | None = None,
    ) -> VGAE:
        """Train a VGAE model.

        Args:
            data: Input graph.
            params: VGAE hyperparameters.
            epochs: Number of training epochs.
            seed: Random seed.
            edge_index: Optional edge index. Defaults to ``data.edge_index``.

        Returns:
            Trained VGAE model.
        """
        set_seed(seed)
        graph_edges = (edge_index if edge_index is not None else data.edge_index).to(self.device)
        model = build_vgae(int(data.num_features), params, self.device)
        optimizer = optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)

        for _ in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            # PATCH_DEVICE_SYNC_VGAE_FINAL
            target_device = getattr(self, "device", next(model.parameters()).device)
            model = model.to(target_device)
            data = data.to(target_device)
            graph_edges = graph_edges.to(target_device)
            z = model.encode(data.x, graph_edges)
            loss = model.recon_loss(z, graph_edges)
            loss = loss + (1.0 / data.num_nodes) * model.kl_loss()
            loss.backward()
            optimizer.step()

        return model

    @torch.no_grad()
    def extract_embeddings(self, model: VGAE, data: Data, edge_index: torch.Tensor | None = None) -> np.ndarray:
        """Extract VGAE latent embeddings from a trained model.

        Args:
            model: Trained VGAE model.
            data: Input graph.
            edge_index: Optional edge index. Defaults to ``data.edge_index``.

        Returns:
            NumPy array with shape [num_nodes, latent_channels].
        """
        model.eval()
        graph_edges = (edge_index if edge_index is not None else data.edge_index).to(self.device)
        z = model.encode(data.x, graph_edges)
        return z.detach().cpu().numpy().astype(np.float32, copy=False)
