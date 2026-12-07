"""Generate new full VGAE embeddings; this does not recreate historical frozen Z."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.data.loaders import GraphLoader
from src.models.vgae import VGAEParams
from src.training.vgae_trainer import VGAETrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--seed', type=int, default=12345)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    root = Path(__file__).resolve().parent
    folder = root / 'artifacts' / args.dataset.lower().replace('-', '_')
    destination = folder / 'shared_vgae_embeddings.npy'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    params = VGAEParams(**json.loads((folder / 'shared_vgae_params.json').read_text())['params'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cpu')
    data = GraphLoader(str(root / 'data'), device=device).load_from_name(args.dataset)
    trainer = VGAETrainer(device)
    model = trainer.train(data, params, args.epochs, args.seed)
    z = trainer.extract_embeddings(model, data)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise RuntimeError('Invalid embeddings')
    with destination.open('xb') as handle:
        np.save(handle, z)
    metadata = {'dataset': args.dataset, 'epochs': args.epochs, 'seed': args.seed,
                'shape': list(z.shape), 'params': vars(params),
                'historical_frozen_representation': False}
    destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(destination, z.shape)


if __name__ == '__main__':
    main()
