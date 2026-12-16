"""Run a grid of training jobs with per-resource concurrency limits (resumable).

Grid YAML:
    name: pilot
    max_mps: 3          # concurrent GPU (MPS) jobs
    max_cpu: 6          # concurrent CPU (numba) jobs
    jobs:
      - config: configs/afterstate.yaml
        cet: [none, exact]
        seeds: [0, 1]
        resource: mps
        set: {env_steps: 3000000}
        name: afterstate          # optional override of the run name

Each run writes to results/runs/<grid>/<name>/<cet>/seed<k>/ and is skipped if final.json exists.
Usage: uv run python scripts/run_grid.py configs/grids/pilot.yaml [--dry-run]
"""

import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def expand(grid):
    runs = []
    for job in grid["jobs"]:
        cfg = yaml.safe_load(Path(job["config"]).read_text())
        name = job.get("name", cfg.get("name", Path(job["config"]).stem))
        cets = job.get("cet", ["none"])
        seeds = job.get("seeds", [0])
        for cet, seed in itertools.product(cets, seeds):
            out = Path("results/runs") / grid["name"] / name / str(cet) / f"seed{seed}"
            sets = [f"{k}={v}" for k, v in (job.get("set") or {}).items()] + [f"name={name}"]
            cmd = [sys.executable, "scripts/train.py", "--config", job["config"], "--cet", str(cet),
                   "--seed", str(seed), "--out", str(out), "--set", *sets]
            runs.append(dict(cmd=cmd, out=out, resource=job.get("resource", "mps"),
                             label=f"{name}/{cet}/s{seed}", priority=job.get("priority", 0)))
    runs.sort(key=lambda r: -r["priority"])
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    grid = yaml.safe_load(Path(args.grid).read_text())
    runs = [r for r in expand(grid) if not (r["out"] / "final.json").exists()]
    limits = {"mps": grid.get("max_mps", 2), "cpu": grid.get("max_cpu", 4)}
    log_dir = Path("results/runs") / grid["name"] / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs pending; limits {limits}", flush=True)
    if args.dry_run:
        for r in runs:
            print(r["resource"], r["label"], " ".join(r["cmd"][2:]))
        return
    env = dict(os.environ, OMP_NUM_THREADS="2", NUMBA_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    active = []
    t0 = time.time()
    while runs or active:
        try:  # limits can be edited in the grid file while the runner is live
            g2 = yaml.safe_load(Path(args.grid).read_text())
            limits = {"mps": g2.get("max_mps", limits["mps"]), "cpu": g2.get("max_cpu", limits["cpu"])}
        except Exception:
            pass
        for p, r, f in list(active):
            if p.poll() is not None:
                f.close()
                active.remove((p, r, f))
                status = "ok" if p.returncode == 0 else f"FAILED rc={p.returncode}"
                print(f"[{(time.time()-t0)/60:7.1f} min] done {r['label']}: {status}", flush=True)
        for r in list(runs):
            used = sum(1 for _, a, _ in active if a["resource"] == r["resource"])
            if used < limits[r["resource"]]:
                f = open(log_dir / (r["label"].replace("/", "__") + ".log"), "w")
                p = subprocess.Popen(r["cmd"], stdout=f, stderr=subprocess.STDOUT, env=env)
                active.append((p, r, f))
                runs.remove(r)
                print(f"[{(time.time()-t0)/60:7.1f} min] start {r['label']}", flush=True)
        time.sleep(5)
    print(f"grid {grid['name']} finished in {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
