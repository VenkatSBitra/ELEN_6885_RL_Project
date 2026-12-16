"""Overnight runner: fill a fixed time window with a queue of jobs, then export small results for Git.

Cross-platform (macOS / Windows / Linux; no shell scripts). A night plan (configs/night/*.yaml) lists tasks:

    name: laptop_night1
    hours: 7.5            # default window; override with --hours
    gpu_slots: 1          # concurrent GPU jobs  (grid resource "mps" counts as GPU)
    cpu_slots: 12         # concurrent single-threaded CPU jobs
    tasks:
      - {name: bench, resource: gpu, est_h: 0.15, cmd: [scripts/benchmark_machine.py, --out, results/shared/bench.json]}
      - {name: m3, grid: configs/grids/m3.yaml, est_h: 1.5}      # every run of a run_grid grid, est_h each
      # optional max_concurrent: N on any task caps its simultaneous runs (memory-heavy jobs)

Scheduling: tasks run in plan order within each resource; a job is started only if its estimate fits in the
remaining window (minus --margin); at the deadline every running job is terminated (grid runs are resumable:
a run without final.json is simply redone next night). Runs that finished are exported to
results/shared/<grid>/... (config.yaml, final.json, progress.jsonl -- small text files that Git tracks),
and a night summary goes to results/shared/nights/<plan>_<timestamp>.json.

    uv run python scripts/night.py configs/night/laptop_night1.yaml --dry-run
    uv run python scripts/night.py configs/night/laptop_night1.yaml --hours 7.5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("run_grid", ROOT / "scripts" / "run_grid.py")
RG = importlib.util.module_from_spec(_s)
_s.loader.exec_module(RG)


def expand(plan):
    """Plan tasks -> list of runs {label, cmd, resource, est_h, out (or None), log}."""
    runs = []
    for t in plan["tasks"]:
        est = float(t.get("est_h", 1.0))
        if "grid" in t:
            grid = yaml.safe_load((ROOT / t["grid"]).read_text())
            for r in RG.expand(grid):
                if (ROOT / r["out"] / "final.json").exists():
                    continue
                res = "gpu" if r["resource"] in ("mps", "gpu", "cuda") else "cpu"
                runs.append(dict(label=f"{grid['name']}:{r['label']}", cmd=r["cmd"], resource=res, est_h=est,
                                 out=ROOT / r["out"], grid=grid["name"], task=t["name"],
                                 cap=int(t.get("max_concurrent", 10**6))))
        else:
            cmd = [sys.executable, *[str(c) for c in t["cmd"]]]
            out = ROOT / t["out"] if "out" in t else None
            if out is not None and (out / "final.json").exists():
                continue  # finished on an earlier night
            runs.append(dict(label=t["name"], cmd=cmd, resource=t.get("resource", "cpu"), est_h=est, out=out,
                             grid=None, task=t["name"], cap=int(t.get("max_concurrent", 10**6))))
    return runs


def export(run):
    """Copy the small text artefacts of a finished grid run to results/shared (tracked by Git)."""
    if run["out"] is None:
        return
    rel = run["out"].relative_to(ROOT / "results" / "runs")
    dst = ROOT / "results" / "shared" / rel
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "final.json", "progress.jsonl"):
        if (run["out"] / f).exists():
            shutil.copy2(run["out"] / f, dst / f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.1, help="hours kept free before the deadline")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    plan = yaml.safe_load(Path(args.plan).read_text())
    hours = float(args.hours if args.hours is not None else plan.get("hours", 7.5))
    slots = {"gpu": int(plan.get("gpu_slots", 1)), "cpu": int(plan.get("cpu_slots", 4))}
    queue = expand(plan)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    log_dir = ROOT / "results" / "night_logs" / f"{plan['name']}_{stamp}"
    print(f"plan {plan['name']}: {len(queue)} jobs, window {hours:.2f} h, slots {slots}", flush=True)
    if args.dry_run:  # greedy simulation of the schedule with the estimates
        t_free = {"gpu": [0.0] * slots["gpu"], "cpu": [0.0] * slots["cpu"]}
        for r in queue:
            lanes = t_free[r["resource"]]
            k = min(range(len(lanes)), key=lambda i: lanes[i])
            start = lanes[k]
            fits = start + r["est_h"] <= hours - args.margin
            if fits:
                lanes[k] = start + r["est_h"]
            print(f"  {r['resource']:3s} {'start %5.2f h' % start if fits else 'SKIP (no time)':14s} "
                  f"est {r['est_h']:4.2f} h  {r['label']}")
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", NUMBA_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    t0 = time.time()
    deadline = t0 + 3600 * hours
    active, done = [], []
    while True:
        now = time.time()
        for p, r, f, ts in list(active):
            if p.poll() is not None:
                f.close()
                active.remove((p, r, f, ts))
                r["status"] = "ok" if p.returncode == 0 else f"failed rc={p.returncode}"
                r["hours"] = (now - ts) / 3600
                done.append(r)
                if p.returncode == 0:
                    export(r)
                print(f"[{(now-t0)/3600:5.2f} h] done  {r['label']}: {r['status']} ({r['hours']:.2f} h)", flush=True)
        if now >= deadline - 60:
            for p, r, f, ts in active:
                p.terminate()
                r["status"], r["hours"] = "stopped at deadline", (now - ts) / 3600
                done.append(r)
                print(f"[{(now-t0)/3600:5.2f} h] STOP  {r['label']} (deadline)", flush=True)
            for p, r, f, ts in active:
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
                f.close()
            active = []
            break
        remaining_h = (deadline - now) / 3600 - args.margin
        for r in list(queue):
            used = sum(1 for _, a, _, _ in active if a["resource"] == r["resource"])
            if used >= slots[r["resource"]]:
                continue
            if sum(1 for _, a, _, _ in active if a["task"] == r["task"]) >= r["cap"]:
                continue  # per-task concurrency cap (e.g. memory-heavy runs)
            if r["est_h"] > remaining_h:
                continue  # leave it for a later night
            f = open(log_dir / (r["label"].replace("/", "__").replace(":", "__") + ".log"), "w")
            p = subprocess.Popen(r["cmd"], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            active.append((p, r, f, time.time()))
            queue.remove(r)
            print(f"[{(now-t0)/3600:5.2f} h] start {r['label']} ({r['resource']}, est {r['est_h']:.2f} h)", flush=True)
        if not active and (not queue or all(r["est_h"] > remaining_h for r in queue)):
            break
        time.sleep(10)
    summary = dict(plan=plan["name"], started=stamp, hours_window=hours, wall_h=(time.time() - t0) / 3600,
                   jobs=[{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items() if k != "cmd"} for r in done],
                   not_started=[r["label"] for r in queue], log_dir=str(log_dir.relative_to(ROOT)))
    out = ROOT / "results" / "shared" / "nights"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{plan['name']}_{stamp}.json").write_text(json.dumps(summary, indent=1))
    ok = sum(r.get("status") == "ok" for r in done)
    print(f"night finished: {ok}/{len(done)} jobs ok, {len(queue)} not started; summary in results/shared/nights/. "
          f"Commit results/shared and results/summary to share.", flush=True)


if __name__ == "__main__":
    main()
