"""Controlled last-layer message interventions; no geometry-specific decision rule."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import Delaunay
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def acquire_local_lock(identity):
    """NFS work storage has no lock service; locks live in this container's /tmp."""
    import fcntl
    directory = Path('/tmp/romulo_controlled_utility_locks')
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(Path(identity).resolve()).encode()).hexdigest()
    handle = (directory/(key+'.lock')).open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    tmp.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def edge_set(edge_index):
    return {tuple(sorted((int(a), int(b)))) for a, b in edge_index.detach().cpu().t().tolist() if a != b}


def edge_array(edges):
    return np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2)


def edge_tensor(edges, device):
    pairs = edge_array(edges)
    return torch.as_tensor(np.concatenate([pairs, pairs[:, ::-1]], axis=0).T.copy(), device=device)


def fingerprint(edges):
    return hashlib.sha256(edge_array(edges).tobytes()).hexdigest()


def split_hash(data):
    h = hashlib.sha256()
    for name in ('train_mask', 'inner_val_mask', 'topology_val_mask', 'test_mask'):
        h.update(getattr(data, name).detach().cpu().numpy().tobytes())
    return h.hexdigest()


def scores(y, prediction, mask):
    from sklearn.metrics import f1_score, accuracy_score
    labels = y.detach().cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
    keep = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    return {'f1': float(f1_score(labels[keep], prediction[keep], average='macro', zero_division=0)),
            'acc': float(accuracy_score(labels[keep], prediction[keep]))}


def fit_reference(data, backbone, edges, params, seed, epochs, device, build_gnn, return_model=False,
                  measure_topology=True):
    """Checkpoint only on inner validation. Never compute a test metric here."""
    seed_all(seed)
    model = build_gnn(backbone, int(data.num_features), int(data.y.max().item()) + 1, params, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    index = edge_tensor(edges, device)
    best_f1, best_epoch, state = -1., 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(data.x, index).argmax(1).cpu().numpy()
        val = scores(data.y, prediction, data.inner_val_mask)['f1']
        if val > best_f1:
            best_f1, best_epoch = val, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state is None:
        raise RuntimeError('No reference checkpoint')
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        prediction = model(data.x, index).argmax(1).cpu().numpy()
    result = {'inner_val_f1': best_f1, 'best_epoch': best_epoch,
              'topology_val_f1': scores(data.y, prediction, data.topology_val_mask)['f1'] if measure_topology else None}
    return (model if return_model else None), result, prediction


class MessageIntervention:
    """Exact final-layer edits conditional on the frozen prefix.

    Present and placebo branches share topology, normalization and (for GAT)
    real-branch attention coefficients. Only the value on j -> i is replaced.
    This is an intervention on model computation, not causal discovery in nature.
    """
    def __init__(self, model, data, edges, device):
        self.kind = model.kind
        self.n = int(data.num_nodes)
        self.adj = [set() for _ in range(self.n)]
        for u, v in edges:
            self.adj[u].add(v)
            self.adj[v].add(u)
        self.degree = np.asarray([len(x) for x in self.adj], dtype=np.int64)
        last = model.convs[-1]
        captured = []
        hook = last.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        model.eval()
        with torch.no_grad():
            self.baseline = model(data.x, edge_tensor(edges, device)).cpu().numpy().astype(np.float64)
        hook.remove()
        h = captured[0]
        self.bias = np.zeros(self.baseline.shape[1], dtype=np.float64)
        self.root = np.zeros_like(self.baseline)
        with torch.no_grad():
            if self.kind == 'gcn':
                self.messages = last.lin(h).cpu().numpy().astype(np.float64)
                if last.bias is not None:
                    self.bias = last.bias.cpu().numpy().astype(np.float64)
            elif self.kind == 'sage':
                self.messages = F.linear(h, last.lin_l.weight, None).cpu().numpy().astype(np.float64)
                self.root = last.lin_r(h).cpu().numpy().astype(np.float64)
                if last.lin_l.bias is not None:
                    self.bias = last.lin_l.bias.cpu().numpy().astype(np.float64)
            elif self.kind == 'gat':
                if last.heads != 1 or not last.concat or last.residual:
                    raise ValueError('Intervention requires default single-head final GAT layer without residual')
                self.messages = last.lin(h).cpu().numpy().astype(np.float64)
                self.att_src = last.att_src.cpu().numpy().reshape(-1).astype(np.float64)
                self.att_dst = last.att_dst.cpu().numpy().reshape(-1).astype(np.float64)
                self.negative_slope = last.negative_slope
                if last.bias is not None:
                    self.bias = last.bias.cpu().numpy().astype(np.float64)
            else:
                raise ValueError(self.kind)
        self.prefix = h.cpu()
        self.sums = np.zeros_like(self.messages)
        for i, neighbors in enumerate(self.adj):
            ids = np.asarray(sorted(neighbors), dtype=np.int64)
            if len(ids):
                values = self.messages[ids]
                if self.kind == 'gcn':
                    values = values / np.sqrt(self.degree[ids, None] + 1.)
                self.sums[i] = values.sum(0)
        norms = np.linalg.norm(self.messages, axis=1)
        self.norm_bins = np.searchsorted(np.quantile(norms, [.25, .5, .75]), norms)
        self.degree_bins = np.floor(np.log2(self.degree + 1)).astype(int)
        self.groups = {}
        for i in range(self.n):
            self.groups.setdefault((int(self.degree_bins[i]), int(self.norm_bins[i])), []).append(i)
        ids = np.linspace(0, self.n - 1, min(64, self.n), dtype=int)
        check = np.stack([self.logits(i, next(iter(self.adj[i])) if self.adj[i] else (i + 1) % self.n,
                                      bool(self.adj[i]))[0] for i in ids])
        if not np.allclose(check, self.baseline[ids], atol=2e-4, rtol=2e-4):
            raise RuntimeError(f'Analytic {self.kind} final layer differs from PyG: {np.max(np.abs(check-self.baseline[ids]))}')

    def donors(self, i, j, count, rng):
        pool = self.groups.get((int(self.degree_bins[j]), int(self.norm_bins[j])), [])
        pool = [v for v in pool if v not in (i, j)]
        if not pool:
            pool = [v for v in range(self.n) if v not in (i, j) and self.degree_bins[v] == self.degree_bins[j]]
        if not pool:
            pool = [v for v in range(self.n) if v not in (i, j)]
        return rng.choice(pool, size=count, replace=len(pool) < count)

    def logits(self, i, j, present, donor=None):
        """Return (target logits, coefficient on candidate incoming message)."""
        existing = j in self.adj[i]
        m = self.messages
        if self.kind == 'gcn':
            other = self.sums[i].copy()
            if existing:
                other -= m[j] / math.sqrt(self.degree[j] + 1.)
            di = self.degree[i] - int(existing) + int(present) + 1
            value = other / math.sqrt(di) + m[i] / di + self.bias
            coefficient = 0.
            if present:
                dj = self.degree[j] - int(existing) + 2
                coefficient = 1. / math.sqrt(di * dj)
                value = value + coefficient * m[j if donor is None else donor]
            return value, coefficient
        if self.kind == 'sage':
            other = self.sums[i].copy() - (m[j] if existing else 0.)
            di = self.degree[i] - int(existing) + int(present)
            coefficient = 1. / di if present else 0.
            if present:
                other += m[j if donor is None else donor]
            return other / max(di, 1) + self.root[i] + self.bias, coefficient
        ids = sorted(self.adj[i] - {j}) + [i] + ([j] if present else [])
        ids = np.asarray(ids, dtype=int)
        attention = m[ids] @ self.att_src + m[i] @ self.att_dst
        attention = np.where(attention >= 0, attention, attention * self.negative_slope)
        weights = np.exp(attention - attention.max())
        weights /= weights.sum()
        values = m[ids].copy()
        if present and donor is not None:
            values[-1] = m[donor]
        return weights @ values + self.bias, float(weights[-1]) if present else 0.

    def query(self, i, j, label, count, rng):
        def ce(x):
            return float(np.logaddexp.reduce(x) - x[int(label)])
        absent = ce(self.logits(i, j, False)[0])
        real = ce(self.logits(i, j, True)[0])
        donors = self.donors(i, j, count, rng)
        placebo = np.asarray([ce(self.logits(i, j, True, int(d))[0]) for d in donors])
        return np.asarray([absent - real, placebo.mean() - real], dtype=np.float32), {
            'absent_loss': absent, 'real_loss': real, 'placebo_loss': float(placebo.mean()),
            'placebo_std': float(placebo.std()), 'donors': donors.tolist()}


def candidate_bank(z, path, neighbors=32, block_size=256, global_count=0):
    """Exact blockwise cosine: global top-6N plus per-node top-k, no N x N storage."""
    path = Path(path)
    if path.exists():
        with np.load(path) as saved:
            return {key: saved[key] for key in saved.files}
    z = np.asarray(z, dtype=np.float32)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    n, k = len(z), min(neighbors, len(z) - 1)
    keep = min(max(6 * n, global_count), n * (n - 1) // 2)
    nearest = np.empty((n, k), dtype=np.int64)
    global_ids = np.empty(0, dtype=np.int64)
    global_values = np.empty(0, dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        sim = z[start:end] @ z.T
        sim[np.arange(end-start), np.arange(start, end)] = -np.inf
        top = np.argpartition(sim, -k, axis=1)[:, -k:]
        top_values = np.take_along_axis(sim, top, axis=1)
        for row in range(end-start):
            nearest[start+row] = top[row, np.lexsort((top[row], -top_values[row]))]
        for local, node in enumerate(range(start, end)):
            sim[local, :node+1] = -np.inf
        flat = sim.ravel()
        take = min(keep, len(flat))
        ids = np.argpartition(flat, -take)[-take:]
        values = flat[ids]
        finite = np.isfinite(values)
        ids, values = ids[finite] + start*n, values[finite]
        global_ids = np.concatenate([global_ids, ids])
        global_values = np.concatenate([global_values, values])
        if len(global_ids) > keep:
            select = np.argpartition(global_values, -keep)[-keep:]
            global_ids, global_values = global_ids[select], global_values[select]
    u = np.repeat(np.arange(n), k)
    v = nearest.ravel()
    knn_ids = np.minimum(u, v) * n + np.maximum(u, v)
    all_ids = np.unique(np.concatenate([global_ids, knn_ids]))
    pairs = np.column_stack([all_ids // n, all_ids % n])
    cos = np.einsum('ij,ij->i', z[pairs[:, 0]], z[pairs[:, 1]])
    order = np.lexsort((pairs[:, 1], pairs[:, 0], -cos))
    result = {'pairs': pairs[order], 'cosine': cos[order], 'nearest': nearest}
    atomic_npz(path, **result)
    return result


class PairFeatures:
    def __init__(self, z, edges):
        z = np.asarray(z, dtype=np.float32)
        self.z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        self.edges = edges
        self.degree = np.zeros(len(z), dtype=np.int64)
        self.context = np.zeros_like(self.z)
        for a, b in edges:
            self.degree[a] += 1
            self.degree[b] += 1
            self.context[a] += self.z[b]
            self.context[b] += self.z[a]
        self.context /= np.maximum(self.degree[:, None], 1)

    def get(self, pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        a, b = pairs.T
        za, zb = self.z[a], self.z[b]
        existing = np.asarray([tuple(sorted((int(u), int(v)))) in self.edges for u, v in pairs], dtype=np.float32)
        numeric = np.column_stack([np.log1p(self.degree[a]), np.log1p(self.degree[b]),
                                   np.einsum('ij,ij->i', za, zb), existing])
        return np.concatenate([za, zb, self.context[a], np.abs(za-zb), za*zb, numeric], axis=1).astype(np.float32)


def make_folds(data, seed, count):
    ids = torch.where(data.train_mask)[0].cpu().numpy()
    labels = data.y[torch.as_tensor(ids, device=data.y.device)].cpu().numpy()
    _, frequency = np.unique(labels, return_counts=True)
    count = min(count, len(ids))
    if count < 2:
        raise ValueError('At least two training nodes are needed for cross fitting')
    splitter = (StratifiedKFold(count, shuffle=True, random_state=seed)
                if frequency.min() >= count else KFold(count, shuffle=True, random_state=seed))
    return [(ids[train], ids[held]) for train, held in splitter.split(ids, labels)]


def training_queries(data, backbone, base_edges, params, seed, epochs, device, build_gnn,
                     bank, folder, folds=3, targets=64, per_kind=4, controls=4):
    folder = Path(folder)
    results = []
    for fold, (train_ids, held_ids) in enumerate(make_folds(data, seed, folds)):
        path = folder / f'fold_{fold}_queries.npz'
        if not path.exists():
            fold_data = copy.copy(data)
            fold_data.train_mask = torch.zeros_like(data.train_mask)
            fold_data.train_mask[torch.as_tensor(train_ids, device=device)] = True
            assert not bool(fold_data.train_mask[torch.as_tensor(held_ids, device=device)].any())
            model, fit, _ = fit_reference(fold_data, backbone, base_edges, params, seed+10000+fold,
                                           epochs, device, build_gnn, return_model=True, measure_topology=False)
            engine = MessageIntervention(model, data, base_edges, device)
            rng = np.random.default_rng(seed+20000+fold)
            if len(held_ids) > targets:
                labels = data.y[torch.as_tensor(held_ids, device=device)].cpu().numpy()
                try:
                    _, held_ids = train_test_split(held_ids, test_size=targets, stratify=labels,
                                                   random_state=seed+fold)
                except ValueError:
                    held_ids = rng.choice(held_ids, targets, replace=False)
            pairs, values, diagnostics = [], [], []
            for i in sorted(held_ids):
                old = sorted(engine.adj[int(i)])
                new = [int(j) for j in bank['nearest'][i] if int(j) not in engine.adj[int(i)]]
                if not new:
                    new = [j for j in range(engine.n) if j != i and j not in engine.adj[int(i)]]
                chosen = []
                for pool in (old, new):
                    if pool:
                        chosen.extend(rng.choice(pool, min(per_kind, len(pool)), replace=False).tolist())
                for j in chosen:
                    value, diag = engine.query(int(i), int(j), int(data.y[int(i)].item()), controls, rng)
                    pairs.append((int(i), int(j)))
                    values.append(value)
                    diagnostics.append([diag['absent_loss'], diag['real_loss'], diag['placebo_loss'], diag['placebo_std']])
            if not pairs:
                raise RuntimeError('No intervention queries generated')
            atomic_npz(path, pairs=np.asarray(pairs), targets=np.asarray(values), diagnostics=np.asarray(diagnostics),
                       train_nodes=np.asarray(train_ids), held_nodes=np.asarray(held_ids))
            atomic_json(folder / f'fold_{fold}_audit.json', {'fit': fit, 'training_nodes': len(train_ids),
                        'held_nodes': len(held_ids), 'queries': len(pairs), 'seed': seed+10000+fold,
                        'intervention': 'final_layer_value_only_frozen_prefix_and_real_attention',
                        'donor_matching': 'log2 degree bin and projected-value norm quartile; degree-only then global fallback',
                        'controls_per_query': controls, 'uses_topology_validation_labels': False,
                        'uses_test_labels': False})
            del model, engine
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        with np.load(path) as saved:
            results.append((saved['pairs'], saved['targets']))
    return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])


class UtilityRegressor:
    def __init__(self, feature_count):
        self.model = torch.nn.Sequential(torch.nn.Linear(feature_count, 128), torch.nn.ReLU(),
                                         torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))

    def fit(self, features, values, groups, seed, epochs=200):
        seed_all(seed)
        for module in self.model.modules():
            if isinstance(module, torch.nn.Linear):
                module.reset_parameters()
        nodes = np.unique(groups)
        if len(nodes) < 3:
            raise ValueError('Insufficient held-out target nodes for utility train/validation separation')
        train_nodes, validation_nodes = train_test_split(nodes, test_size=.2, random_state=seed)
        train = np.isin(groups, train_nodes)
        val = np.isin(groups, validation_nodes)
        assert not set(train_nodes) & set(validation_nodes)
        self.mean = features[train].mean(0)
        self.scale = np.maximum(features[train].std(0), 1e-3)
        self.y_mean = values[train].mean(0)
        self.y_scale = np.maximum(values[train].std(0), 1e-3)
        x = torch.from_numpy((features-self.mean)/self.scale)
        y = torch.from_numpy((values-self.y_mean)/self.y_scale)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_loss, state = float('inf'), None
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            self.model.train()
            indices = rng.permutation(np.flatnonzero(train))
            for start in range(0, len(indices), 256):
                idx = indices[start:start+256]
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(self.model(x[idx]), y[idx])
                loss.backward()
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                error = float(F.mse_loss(self.model(x[val]), y[val]))
            if error < best_loss:
                best_loss = error
                state = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(state)
        prediction = self.predict(features[val])
        correlation = []
        for col in range(2):
            actual, predicted = values[val, col], prediction[:, col]
            rho = spearmanr(actual, predicted).statistic if np.std(actual) > 0 and np.std(predicted) > 0 else float('nan')
            correlation.append(float(rho))
        return {'grouped_validation_mse_standardized': best_loss, 'validation_spearman_total_content': correlation,
                'train_target_nodes': len(train_nodes), 'validation_target_nodes': len(validation_nodes),
                'queries': len(features), 'target_mean': self.y_mean.tolist(), 'target_std': self.y_scale.tolist()}

    def predict(self, features):
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.from_numpy((features-self.mean)/self.scale)).numpy()*self.y_scale+self.y_mean

    def score_pairs(self, extractor, pairs, batch_size=4096):
        result = np.empty((len(pairs), 2), dtype=np.float32)
        for start in range(0, len(pairs), batch_size):
            subset = pairs[start:start+batch_size]
            forward = self.predict(extractor.get(subset))
            backward = self.predict(extractor.get(subset[:, ::-1]))
            result[start:start+len(subset)] = (forward+backward)/2
        return result

    def save(self, path):
        tmp = Path(str(path)+'.tmp')
        torch.save({'model': self.model.state_dict(), 'mean': self.mean, 'scale': self.scale,
                    'y_mean': self.y_mean, 'y_scale': self.y_scale}, tmp)
        tmp.replace(path)


def rewired(base, pool_pairs, existing_values, candidate_values, ratio):
    count = int(len(base)*ratio)
    if count == 0:
        return set(base), {'scheduled_replacements': 0, 'effective_added': 0,
                           'effective_removed': 0, 'readded_removed_edges': 0}
    ordered = sorted(base)
    old_order = sorted(range(len(ordered)), key=lambda k: (float(existing_values[k]), ordered[k]))
    removed = {ordered[k] for k in old_order[:count]}
    result = base - removed
    order = np.lexsort((pool_pairs[:, 1], pool_pairs[:, 0], -candidate_values))
    added = set()
    for k in order:
        pair = tuple(map(int, pool_pairs[k]))
        if pair not in result:
            result.add(pair)
            added.add(pair)
            if len(added) == count:
                break
    if len(added) != count or len(result) != len(base):
        raise RuntimeError('Rewiring could not preserve the edge budget')
    return result, {'scheduled_replacements': count, 'effective_added': len(result-base),
                    'effective_removed': len(base-result), 'readded_removed_edges': len(added & removed)}


def construct_graphs(base, z, bank, extractor, regressor, ratios, include_ablation=True):
    pairs = edge_array(base)
    zn = extractor.z
    old_cos = np.einsum('ij,ij->i', zn[pairs[:, 0]], zn[pairs[:, 1]])
    old_utility = regressor.score_pairs(extractor, pairs)
    new_utility = regressor.score_pairs(extractor, bank['pairs'])
    families = {'similarity': (old_cos, bank['cosine']),
                'controlled_utility': (old_utility.sum(1), new_utility.sum(1))}
    if include_ablation:
        families['utility_total_only'] = (old_utility[:, 0], new_utility[:, 0])
    graphs, metadata = {}, {}
    for family, (old, new) in families.items():
        for ratio in ratios:
            key = f'{family}_r_{ratio:.2f}'
            graphs[key], metadata[key] = rewired(base, bank['pairs'], old, new, ratio)
            metadata[key].update(family=family, ratio=ratio)
    return graphs, metadata


def select_gates(validation, families, ratios):
    result = {}
    def key(candidate):
        rank = 0 if candidate == 'original' else 1 if candidate == 'delaunay' else 2
        return (-validation[candidate]['topology_val_f1'], rank, candidate)
    for family in families:
        positive = [f'{family}_r_{r:.2f}' for r in ratios]
        result[(family, 'forced_positive')] = min(positive, key=key)
        result[(family, 'with_fallback')] = min(['original', 'delaunay']+positive, key=key)
    return result
