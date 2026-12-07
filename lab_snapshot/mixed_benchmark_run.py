"""Resume the frozen RNG study with seven CPU workers and one CUDA worker."""
import os
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8")
import argparse
import copy
import fcntl
import gc
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path("/media/work/romulorocha")
PREVIOUS = ROOT / "rng_vgae_full_benchmark_20261128"
SOURCE = ROOT / "vgae_delaunay_hybrid_pipeline"
REFERENCE = ROOT / "vgae_delaunay_edgeflip_experiments"
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
sys.path[:0] = [str(SOURCE), str(REFERENCE), str(PREVIOUS)]
import numpy as np
import pandas as pd
import torch
import core as frozen_core
from src.data.loaders import GraphLoader
from src.models.gnn import GNNParams, build_gnn
from run_edgeflip_pilot import apply_nested_split
from core import (atomic_json, atomic_csv, atomic_npz, edge_set, fingerprint,
                  fit_reference, scores, split_hash, acquire_local_lock)
if Path(frozen_core.__file__).resolve() != (PREVIOUS / "core.py").resolve():
    raise RuntimeError("Unexpected training implementation")

spec = importlib.util.spec_from_file_location("frozen_cpu_runner", PREVIOUS / "run.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    return json.loads((HERE / "config.json").read_text())


def verify(c):
    legacy.verify(c)
    if sha(HERE / "run.py") != c["mixed_runner_sha256"]:
        raise RuntimeError("Mixed runner changed after configuration was frozen")


def setup(device):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if device == "cpu":
        resource.setrlimit(resource.RLIMIT_AS, (24 * 1024**3,) * 2)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.50, 0)


def key(dataset, seed, backbone):
    return f"{dataset}|{seed}|{backbone}"


def case_path(dataset, seed, backbone):
    return OUT / "checkpoints" / dataset / f"{seed}_{backbone}"


def lock_file(name):
    digest = hashlib.sha256(str(HERE).encode()).hexdigest()[:20]
    handle = open(f"/tmp/rng_mixed_{digest}_{name}.lock", "a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def eligible(dataset, backbone, c, blocked):
    return key(dataset, 0, backbone) not in blocked and backbone in c["gpu_eligible"].get(dataset, [])


def load_graphs(dataset):
    folder = PREVIOUS / "outputs/representations" / dataset
    audit = json.loads((folder / "graphs.json").read_text())
    if sha(legacy.paths(dataset) / "shared_vgae_embeddings.npy") != audit["Z_sha256"]:
        raise RuntimeError("Frozen VGAE representation changed")
    with np.load(folder / "graphs.npz") as bank:
        graphs = {k: {tuple(map(int, e)) for e in bank[k]} for k in bank.files}
    for name, edges in graphs.items():
        if fingerprint(edges) != audit["graphs"][name]["graph_sha256"]:
            raise RuntimeError("Frozen topology changed")
    return graphs, audit


def prepare(c):
    """Snapshot completed cases; the old supervisor must be stopped before activation."""
    OUT.mkdir(parents=True, exist_ok=True)
    imported = []
    for p in sorted((PREVIOUS / "outputs/checkpoints").glob("*/*/selected.csv")):
        dataset = p.parent.parent.name
        seed_text, backbone = p.parent.name.rsplit("_", 1)
        seed = int(seed_text)
        if dataset not in c["datasets"] or seed not in c["seeds"] or backbone not in c["backbones"]:
            raise RuntimeError("Unexpected old case")
        selection = p.parent / "selection.json"
        if not selection.exists():
            raise RuntimeError("Incomplete old selection")
        frame = pd.read_csv(p)
        if len(frame) != 2 or set(frame.scenario) != {"with_fallback", "forced_positive"}:
            raise RuntimeError("Incomplete old scenario pair")
        if not all(frame.dataset == dataset) or not all(frame.seed == seed) or not all(frame.backbone == backbone):
            raise RuntimeError("Old case key mismatch")
        selected = json.loads(selection.read_text())
        if any(selected["choices"][row.scenario] != row.selected for row in frame.itertuples()):
            raise RuntimeError("Old choice mismatch")
        target = case_path(dataset, seed, backbone)
        target.mkdir(parents=True, exist_ok=True)
        for source_file in [p, selection]:
            dest = target / source_file.name
            if dest.exists() and sha(dest) != sha(source_file):
                raise RuntimeError("A saved resumed result would be overwritten")
            if not dest.exists():
                shutil.copyfile(source_file, dest)
            if sha(dest) != sha(source_file):
                raise RuntimeError("Snapshot changed saved scores")
        provenance = {"compute_device": "cpu", "imported_from": str(p.parent),
                      "selected_csv_sha256": sha(p), "selection_json_sha256": sha(selection),
                      "raw_result_bytes_preserved": True}
        atomic_json(target / "provenance.json", provenance)
        imported.append({"key": key(dataset, seed, backbone), **provenance})
    atomic_json(OUT / "import_manifest.json", {"previous_run": str(PREVIOUS), "cases": imported})
    jobs = {}
    for d in c["datasets"]:
        for s in c["seeds"]:
            for b in c["backbones"]:
                jobs[key(d, s, b)] = {"dataset": d, "seed": s, "backbone": b,
                    "state": "complete" if (case_path(d, s, b) / "selected.csv").exists() else "pending",
                    "attempts": 0}
    atomic_json(OUT / "queue.json", {"jobs": jobs, "gpu_blocked": []})
    atomic_json(OUT / "migration_prepared.json", {"imported_cases": len(imported),
        "prepared_at": time.time(), "expected_cases": len(jobs), "old_results_modified": False})
    print("RESUME_PREPARED", len(imported), "saved cases", flush=True)


def claim(device, worker, c):
    handle = lock_file("queue")
    try:
        q = json.loads((OUT / "queue.json").read_text())
        pending = [(k, j) for k, j in q["jobs"].items() if j["state"] == "pending"]
        if device != "cpu":
            pending = [(k, j) for k, j in pending if eligible(j["dataset"], j["backbone"], c, q["gpu_blocked"])]
        else:
            active_large = sum(j["state"] == "running" and j["dataset"] == "Coauthor-CS"
                               and j["backbone"] == "sage" for j in q["jobs"].values())
            if active_large >= c["large_cpu_case_concurrency"]:
                allowed = [(k, j) for k, j in pending if not (j["dataset"] == "Coauthor-CS" and j["backbone"] == "sage")]
                if pending and not allowed:
                    return "wait", None
                pending = allowed
        if not pending:
            return None
        def rank(item):
            _, j = item
            d, b = j["dataset"], j["backbone"]
            use_gpu = eligible(d, b, c, q["gpu_blocked"])
            heavy_sage = d == "Coauthor-CS" and b == "sage"
            # Hardware allocation depends on workload, never validation/test scores.
            return (int(use_gpu) if device == "cpu" else 0,
                    0 if heavy_sage else 1,
                    c["gpu_priority"].index(d) if device != "cpu" and d in c["gpu_priority"] else c["datasets"].index(d),
                    j["seed"], c["backbones"].index(b))
        k, j = min(pending, key=rank)
        j.update(state="running", assigned_device=device, worker=worker, pid=os.getpid(),
                 started_at=time.time(), attempts=j["attempts"] + 1)
        atomic_json(OUT / "queue.json", q)
        return k, dict(j)
    finally:
        handle.close()


def update_job(k, **updates):
    handle = lock_file("queue")
    try:
        q = json.loads((OUT / "queue.json").read_text())
        q["jobs"][k].update(updates, updated_at=time.time())
        atomic_json(OUT / "queue.json", q)
    finally:
        handle.close()


def block_gpu(dataset, backbone):
    handle = lock_file("queue")
    try:
        q = json.loads((OUT / "queue.json").read_text())
        blocked = key(dataset, 0, backbone)
        if blocked not in q["gpu_blocked"]:
            q["gpu_blocked"].append(blocked)
        atomic_json(OUT / "queue.json", q)
    finally:
        handle.close()


def fit(data, dataset, seed, backbone, params, edges, device, c):
    digest = fingerprint(edges)
    backend = "cpu" if device == "cpu" else "cuda"
    target = OUT / "fit_cache" / backend / dataset / f"{seed}_{backbone}" / digest
    candidates = [target]
    if device == "cpu":
        candidates.append(PREVIOUS / "outputs/fit_cache" / dataset / f"{seed}_{backbone}" / digest)
    for folder in candidates:
        if not (folder / "metrics.json").exists() or not (folder / "prediction.npz").exists():
            continue
        m = json.loads((folder / "metrics.json").read_text())
        if (m["graph_sha256"] != digest or m["split_sha256"] != split_hash(data)
                or m.get("params") != vars(params) or m.get("epochs") != c["final_epochs"]):
            raise RuntimeError("Cached graph, split, parameters, or budget mismatch")
        if m.get("compute_device", "cpu") != device:
            raise RuntimeError("Attempted to mix CPU and GPU fits within a case")
        with np.load(folder / "prediction.npz") as archive:
            prediction = archive["prediction"]
        return {**m, "compute_device": device, "cache_source": str(folder)}, prediction
    started = time.monotonic()
    _, m, prediction = fit_reference(data, backbone, edges, params, seed, c["final_epochs"],
                                     torch.device(device), build_gnn)
    if device != "cpu":
        torch.cuda.synchronize()
    m.update(graph_sha256=digest, split_sha256=split_hash(data), seconds=time.monotonic() - started,
             params=vars(params), epochs=c["final_epochs"], compute_device=device,
             precision="float32", amp=False, strict_determinism=True)
    atomic_npz(target / "prediction.npz", prediction=prediction)
    atomic_json(target / "metrics.json", m)
    return m, prediction


def evaluate(data, dataset, seed, backbone, graphs, audit, device, c, job_key):
    folder = case_path(dataset, seed, backbone)
    params = legacy.params_for(dataset)[backbone]
    candidates = {"original": edge_set(data.edge_index), **graphs}
    values, predictions = {}, {}
    for name, edges in candidates.items():
        update_job(job_key, candidate=name, actual_device=device)
        logging.info("fit %s seed=%s backbone=%s device=%s candidate=%s", dataset, seed, backbone, device, name)
        values[name], predictions[name] = fit(data, dataset, seed, backbone, params, edges, device, c)
    if {m["compute_device"] for m in values.values()} != {device}:
        raise RuntimeError("Mixed devices in one topology selection")
    metadata = audit["graphs"]
    def rank(name):
        return (-values[name]["topology_val_f1"], 0 if name == "original" else 1,
                metadata.get(name, {}).get("ratio", 0), name)
    choices = {"with_fallback": min(candidates, key=rank),
               "forced_positive": min([k for k in graphs if metadata[k]["ratio"] > 0], key=rank)}
    atomic_json(folder / "selection.json", {"choices": choices, "validation": values,
        "split_sha256": split_hash(data), "test_accessed": False, "candidate_pool": list(candidates),
        "compute_device": device, "all_candidates_same_device": True})
    tests = {k: scores(data.y, predictions[k], data.test_mask) for k in set(choices.values()) | {"original"}}
    rows = []
    for scenario, name in choices.items():
        rows.append({"dataset": dataset, "seed": seed, "backbone": backbone, "family": "rng",
            "scenario": scenario, "selected": name, "selected_ratio": metadata.get(name, {}).get("ratio", 0.),
            "test_f1": tests[name]["f1"], "test_acc": tests[name]["acc"],
            "original_test_f1": tests["original"]["f1"],
            "gain_vs_original_pp": 100 * (tests[name]["f1"] - tests["original"]["f1"]),
            "topology_val_f1": values[name]["topology_val_f1"], "edges": len(candidates[name]),
            "Z_dimension": audit["Z_shape"][1], "split_sha256": split_hash(data),
            "graph_sha256": fingerprint(candidates[name]), "case_origin": "new_mixed_backend",
            "compute_device": device, "precision": "float32"})
    atomic_json(folder / "provenance.json", {"compute_device": device, "imported_from": None,
        "all_candidates_same_device": True, "strict_determinism": True, "amp": False})
    atomic_csv(folder / "selected.csv", pd.DataFrame(rows))


def worker(index, device, c):
    setup(device)
    source = None
    previous_dataset = None
    while True:
        claimed = claim(device, index, c)
        if claimed is None:
            return
        k, j = claimed
        if k == "wait":
            time.sleep(10)
            continue
        d, s, b = j["dataset"], j["seed"], j["backbone"]
        data = None
        try:
            if previous_dataset != d:
                source = GraphLoader(str(SOURCE / "data"), torch.device("cpu")).load_from_name(d)
                previous_dataset = d
            graphs, audit = load_graphs(d)
            data = apply_nested_split(copy.deepcopy(source), s, torch.device("cpu")).to(device)
            used_device = device
            try:
                evaluate(data, d, s, b, graphs, audit, device, c, k)
            except Exception as error:
                backend_error = isinstance(error, RuntimeError) and any(
                    word in str(error).lower() for word in ["cuda", "cublas", "deterministic"])
                if device == "cpu" or not backend_error:
                    raise
                reason = traceback.format_exc()
                logging.exception("CUDA case deferred entirely to CPU")
                atomic_json(OUT / "hardware_events" / d / f"{s}_{b}.json",
                            {"event": "cuda_to_cpu_fallback", "error": reason, "at": time.time()})
                block_gpu(d, b)
                used_device = "cpu"
            if used_device == "cpu" and device != "cpu":
                # Leave the exception scope before releasing CUDA memory.
                del data
                data = None
                gc.collect()
                torch.cuda.empty_cache()
                # Rebuild the full case on CPU; CUDA cache is never a CPU cache.
                data = apply_nested_split(copy.deepcopy(source), s, torch.device("cpu"))
                evaluate(data, d, s, b, graphs, audit, "cpu", c, k)
            update_job(k, state="complete", actual_device=used_device, finished_at=time.time())
        except Exception:
            error = traceback.format_exc()
            logging.exception("Recorded case failure")
            atomic_json(OUT / "failures" / d / f"{s}_{b}.json", {"error": error, "at": time.time()})
            update_job(k, state="failed", error=error)
        finally:
            del data
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()


def aggregate(c):
    frames = []
    for p in (OUT / "checkpoints").glob("*/*/selected.csv"):
        frame = pd.read_csv(p)
        provenance = json.loads((p.parent / "provenance.json").read_text())
        frame["compute_device"] = provenance["compute_device"]
        frame["imported_from"] = provenance.get("imported_from")
        frames.append(frame)
    if not frames:
        return {"completed_cases": 0, "cases_by_device": {}}
    frame = pd.concat(frames, ignore_index=True)
    columns = ["dataset", "seed", "backbone"]
    if frame.duplicated(columns + ["scenario"]).any() or any(frame.groupby(columns).size() != 2):
        raise RuntimeError("Duplicate or incomplete scenario pair")
    if not set(map(tuple, frame[columns].itertuples(index=False, name=None))) <= legacy.keys(c):
        raise RuntimeError("Unexpected completed case")
    atomic_csv(OUT / "selected_runs.csv", frame)
    summary = frame.groupby(["dataset", "backbone", "scenario"]).agg(
        mean_test_f1=("test_f1", "mean"), std_test_f1=("test_f1", "std"),
        mean_test_acc=("test_acc", "mean"), mean_gain_vs_original_pp=("gain_vs_original_pp", "mean"),
        cases=("seed", "count")).reset_index()
    atomic_csv(OUT / "summary.csv", summary)
    dataset = frame.groupby(["dataset", "scenario"]).agg(mean_test_f1=("test_f1", "mean"),
        mean_gain_vs_original_pp=("gain_vs_original_pp", "mean"), cases=("seed", "count")).reset_index()
    atomic_csv(OUT / "dataset_summary.csv", dataset)
    by_device = frame.groupby(["dataset", "backbone", "scenario", "compute_device"]).agg(
        mean_test_f1=("test_f1", "mean"), mean_gain_vs_original_pp=("gain_vs_original_pp", "mean"),
        cases=("seed", "count")).reset_index()
    atomic_csv(OUT / "summary_by_device.csv", by_device)
    cases = frame.drop_duplicates(columns)
    return {"completed_cases": len(cases),
            "cases_by_device": {str(k): int(v) for k, v in cases.compute_device.value_counts().items()},
            "imported_cases": int(cases.imported_from.notna().sum())}


def preflight(c):
    for d in c["datasets"]:
        graphs, audit = load_graphs(d)
        if len(graphs) != 5 or audit["Z_shape"][1] != np.load(legacy.paths(d) / "shared_vgae_embeddings.npy", mmap_mode="r").shape[1]:
            raise RuntimeError("Full representation or candidate family changed")
    setup("cuda:0")
    source = GraphLoader(str(SOURCE / "data"), torch.device("cpu")).load_from_name("Cora")
    data = apply_nested_split(copy.deepcopy(source), 12345, torch.device("cpu")).to("cuda:0")
    graphs, _ = load_graphs("Cora")
    for b in c["backbones"]:
        _, m, p = fit_reference(data, b, graphs["rng_r_0.00"], legacy.params_for("Cora")[b],
                                12345, 3, torch.device("cuda:0"), build_gnn, measure_topology=False)
        if not np.isfinite(m["inner_val_f1"]) or len(p) != source.num_nodes:
            raise RuntimeError("CUDA training smoke failed")
    torch.cuda.synchronize()
    atomic_json(OUT / "PREFLIGHT_OK.json", {"at": time.time(), "graphs_verified": 14,
        "cuda_models_verified": c["backbones"], "test_metrics_computed": False,
        "strict_determinism": True, "production_configuration_changed": False})
    print("PREFLIGHT_OK full-Z graphs unchanged; GCN/SAGE/GAT CUDA trained; no test metric", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda:0"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    c = config()
    verify(c)
    if a.preflight:
        preflight(c)
        return
    if a.prepare:
        prepare(c)
        return
    if a.worker is not None:
        worker(a.worker, a.device, c)
        return
    lock = acquire_local_lock(OUT / "supervisor")
    if not (OUT / "PREFLIGHT_OK.json").exists() or not (OUT / "queue.json").exists():
        raise RuntimeError("Missing preflight or migration snapshot")
    atomic_json(OUT / "run_metadata.json", c)
    processes = []
    logs = []
    devices = ["cpu"] * c["cpu_workers"] + ["cuda:0"] * c["gpu_workers"]
    started = time.monotonic()
    def spawn(i):
        log = (OUT / f"worker_{i}_{devices[i].replace(':', '_')}.log").open("a", buffering=1)
        logs.append(log)
        return subprocess.Popen([sys.executable, str(HERE / "run.py"), "--worker", str(i),
                                 "--device", devices[i]], stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
    processes = [spawn(i) for i in range(len(devices))]
    restarts = [0] * len(devices)
    def status(state):
        result = aggregate(c)
        handle = lock_file("queue")
        try:
            q = json.loads((OUT / "queue.json").read_text())
        finally:
            handle.close()
        counts = {}
        for j in q["jobs"].values():
            counts[j["state"]] = counts.get(j["state"], 0) + 1
        info = {"state": state, **result, "expected_cases": c["expected_cases"],
            "cpu_workers": c["cpu_workers"], "gpu_workers": c["gpu_workers"],
            "worker_pids": [p.pid for p in processes], "worker_devices": devices,
            "worker_returncodes": [p.poll() for p in processes], "queue_counts": counts,
            "failed_cases": counts.get("failed", 0), "gpu_blocked": q["gpu_blocked"],
            "hardware_fallbacks": len(list((OUT / "hardware_events").glob("*/*.json"))),
            "elapsed_seconds": time.monotonic() - started, "updated_at": time.time(),
            "previous_run": str(PREVIOUS)}
        atomic_json(OUT / "status.json", info)
        return info
    while any(p.poll() is None for p in processes):
        for i, p in enumerate(processes):
            if p.poll() not in (None, 0) and restarts[i] < 2:
                handle = lock_file("queue")
                try:
                    q = json.loads((OUT / "queue.json").read_text())
                    for j in q["jobs"].values():
                        if j.get("pid") == p.pid and j["state"] == "running":
                            j.update(state="pending", interrupted_worker_pid=p.pid)
                    atomic_json(OUT / "queue.json", q)
                finally:
                    handle.close()
                restarts[i] += 1
                processes[i] = spawn(i)
        status("running")
        time.sleep(30)
    last = status("finished")
    success = last["completed_cases"] == c["expected_cases"] and last["failed_cases"] == 0
    atomic_json(OUT / ("COMPLETED.json" if success else "FINISHED_WITH_FAILURES.json"), last)
    status("complete" if success else "finished_with_failures")
    for log in logs:
        log.close()
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
