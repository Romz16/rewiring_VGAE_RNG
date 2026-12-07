"""Exact Euclidean neighborhood graphs, retaining all embedding coordinates."""
import sys, time
import numpy as np
from scipy.spatial.distance import cdist
from numba import njit

@njit
def rng_edges(d):
    result = []
    n = len(d)
    for u in range(n):
        order = np.argsort(d[u])
        for v in range(u+1, n):
            threshold = d[u,v]
            blocked = False
            for w in order:
                if d[u,w] >= threshold:
                    break
                if w != u and w != v and d[v,w] < threshold:
                    blocked = True
                    break
            if not blocked:
                result.append((u,v))
    return result

def construct(h, method, k=10):
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2 or not np.isfinite(h).all():
        raise ValueError('Expected finite matrix')
    d = cdist(h,h,metric='sqeuclidean')
    if method == 'rng':
        return set(rng_edges(d))
    if method != 'knn':
        raise ValueError(method)
    edges = set()
    ids = np.arange(len(h))
    for u in ids:
        order = np.lexsort((ids,d[u]))
        for v in order[order != u][:min(k,len(h)-1)]:
            edges.add((int(min(u,v)),int(max(u,v))))
    return edges

if __name__ == '__main__':
    start = time.monotonic()
    h = np.load(sys.argv[1])
    edges = construct(h,sys.argv[3])
    np.savez_compressed(sys.argv[2],edges=np.asarray(sorted(edges),dtype=np.int64).reshape(-1,2),seconds=time.monotonic()-start)
