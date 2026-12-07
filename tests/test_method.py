import unittest
import numpy as np
from scipy.spatial.distance import cdist
from geometry import construct
from core import candidate_bank, rewired, edge_array
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import torch
from torch_geometric.data import Data
from src.models.gnn import GNNParams
from src.models.vgae import VGAEParams
from src.training.vgae_trainer import VGAETrainer
from splits import apply_nested_split
import run


class MethodTests(unittest.TestCase):
    def test_vgae_rng_and_all_three_classifiers(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        n = 40
        edges = torch.tensor([(i, (i + 1) % n) for i in range(n)]).t()
        edges = torch.cat((edges, edges.flip(0)), dim=1)
        source = Data(x=torch.rand(n, 8), y=torch.arange(n) % 2, edge_index=edges)
        device = torch.device('cpu')
        data = apply_nested_split(source, 12345, device)
        masks = [data.train_mask, data.inner_val_mask, data.topology_val_mask, data.test_mask]
        self.assertTrue(torch.all(sum(mask.int() for mask in masks) == 1))
        trainer = VGAETrainer(device)
        encoder = trainer.train(data, VGAEParams(8, 4, .01, 0., 0.), 2, 12345)
        z = trainer.extract_embeddings(encoder, data)
        self.assertEqual(z.shape, (n, 4))
        original_out, original_paths = run.OUT, run.paths
        try:
            with TemporaryDirectory() as directory:
                folder = Path(directory)
                run.OUT = folder / 'outputs'
                run.paths = lambda dataset: folder
                np.save(folder / 'shared_vgae_embeddings.npy', z)
                cfg = {'ratios': [0., .1, .25, .4, .55], 'dataset_sources': {},
                       'cache_roots': [], 'final_epochs': 2, 'geometry_timeout_seconds': 60}
                graphs, metadata = run.prepare_dataset('Synthetic', n, cfg)
                params = GNNParams(8, 2, .01, 0., 0., 'relu', False, heads=2)
                for backbone in ('gcn', 'sage', 'gat'):
                    run.evaluate(data, 'Synthetic', 12345, backbone, params, graphs, metadata, cfg)
                    case = run.OUT / 'checkpoints' / 'Synthetic' / f'12345_{backbone}'
                    selection = json.loads((case / 'selection.json').read_text())
                    self.assertFalse(selection['test_accessed'])
                    self.assertTrue((case / 'selected.csv').is_file())
                    self.assertEqual(set(selection['choices']), {'with_fallback', 'forced_positive'})
        finally:
            run.OUT, run.paths = original_out, original_paths

    def test_rng_matches_definition_in_full_128_dimensions(self):
        z = np.random.default_rng(1337).normal(size=(19, 128))
        z[2] = z[1]
        d = cdist(z, z)
        expected = {(u, v) for u in range(len(z)) for v in range(u + 1, len(z))
                    if not any(w != u and w != v and d[u, w] < d[u, v]
                               and d[v, w] < d[u, v] for w in range(len(z)))}
        self.assertEqual(construct(z, 'rng'), expected)

    def test_last_dimension_is_used(self):
        z = np.zeros((3, 128))
        z[:, -1] = [0, 1, 2]
        self.assertEqual(construct(z, 'rng'), {(0, 1), (1, 2)})

    def test_refinement_preserves_budget_and_zero_rate(self):
        z = np.random.default_rng(12).normal(size=(12, 16))
        base = construct(z, 'rng')
        normalized = z / np.linalg.norm(z, axis=1, keepdims=True)
        old = edge_array(base)
        values = np.einsum('ij,ij->i', normalized[old[:, 0]], normalized[old[:, 1]])
        with TemporaryDirectory() as directory:
            bank = candidate_bank(z, Path(directory) / 'bank.npz')
            for rate in (0., .1, .25, .4, .55):
                edges, _ = rewired(base, bank['pairs'], values, bank['cosine'], rate)
                self.assertEqual(len(edges), len(base))
                if rate == 0:
                    self.assertEqual(edges, base)


if __name__ == '__main__':
    unittest.main()
