"""Final evaluation of DAgger students (scripts/dagger.py) and an overfitting check.

For each saved student: (1) fresh games on seeds never used during training (the per-round evals all reuse
seed 777, so the best round is an optimistic pick); (2) value loss (Huber on the h-scale, as trained) and
decision error vs the teacher on three state sets:
    train      teacher states from the round-0 generator (seed 1000 + seed): states the student was fit to
    heldout    teacher states from an unused generator seed: same distribution, never seen
    student    states from the student's own fresh games (the DAgger held-out set)
Overfitting predicts train << heldout; equal errors mean the student is capacity/precision-limited instead.

uv run python scripts/dagger_eval.py results/summary/dagger/dagger_mac_big3.pt ... -> results/summary/dagger/dagger_eval.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from g2048.agents import afterstate_net as AN
from g2048.agents.ntuple import NTupleNet
from g2048.encode import h, h_inv
from g2048.eval import play_games, summarize

_s = importlib.util.spec_from_file_location("dagger", Path(__file__).with_name("dagger.py"))
DG = importlib.util.module_from_spec(_s)
_s.loader.exec_module(DG)


@torch.no_grad()
def check(agent, teacher, states, chunk=4096):
    """Value loss and teacher-agreement profile of the student on a set of states. Chunks stay small: the MPS
    backend returned wrong network outputs for batches of 200k afterstates."""
    lab = DG.label(teacher, states)
    acts, losses = [], []
    for i in range(0, len(states), chunk):
        a4 = lab["A4"][i:i + chunk]
        pred = agent.forward(agent.v, a4.reshape(-1)).view(-1, 4)
        L = torch.from_numpy(lab["L4"][i:i + chunk]).to(agent.dev)
        R = torch.from_numpy(lab["R4"][i:i + chunk]).to(agent.dev)
        V = torch.from_numpy(lab["V4"][i:i + chunk]).to(agent.dev)
        losses.append(F.smooth_l1_loss(pred[L], h(V[L]), reduction="sum").item() / max(int(L.sum()), 1) * len(a4))
        q = (R + h_inv(pred)).masked_fill(~L, -np.inf)
        acts.append(q.argmax(1).cpu().numpy())
    out = DG.gap_profile(lab, np.concatenate(acts))
    out["value_loss"] = float(np.sum(losses) / len(states))
    out["n_states"] = len(states)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("students", nargs="+")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2027, help="evaluation game seed (training evals used 777)")
    ap.add_argument("--n-check", type=int, default=200_000, help="states per check set")
    ap.add_argument("--chunk", type=int, default=4096, help="states per network batch")
    ap.add_argument("--out", default="results/summary/dagger/dagger_eval.csv")
    args = ap.parse_args()
    rows = []
    for path in args.students:
        ck = torch.load(path, map_location="cpu")
        run = json.loads(Path(path).with_suffix(".json").read_text())["args"]
        tp = Path(run["teacher"])
        teacher = NTupleNet.load(tp if tp.suffix == ".npz" else tp / "weights.npz")
        agent = AN.AfterstateAgent(ck["cfg"])
        agent.v.load_state_dict(ck["v"])
        agent.v_t.load_state_dict(ck["v"])
        agent.v.eval()
        n_params = sum(p.numel() for p in agent.v.parameters())
        ev = summarize(play_games(agent.policy(), args.games, seed=args.seed, batch=args.games))
        row = dict(student=Path(path).stem, params=n_params, games=args.games, mean=ev["mean"], ci_lo=ev["ci95_lo"],
                   ci_hi=ev["ci95_hi"], median=ev["median"],
                   **{k: v for k, v in ev.items() if k.startswith("reach_")})
        rng = np.random.default_rng(0)
        train_all = DG.D.teacher_data(teacher.w, teacher.iso, run["n0"], 0.25, 1000 + run["seed"])[0]
        sets = {
            "train": train_all[rng.choice(len(train_all), args.n_check, replace=False)],
            "heldout": DG.D.teacher_data(teacher.w, teacher.iso, args.n_check, 0.25, 777_777)[0],
        }
        st, _, _, _, _ = DG.FA.play_and_record(agent.policy(), 300, 1.0, seed=31_337)
        sets["student"] = st[rng.choice(len(st), min(args.n_check, len(st)), replace=False)]
        for name, S in sets.items():
            r = check(agent, teacher, S, args.chunk)
            row.update({f"{name}_{k}": v for k, v in r.items()})
        rows.append(row)
        print(f"{row['student']:20s} {n_params/1e6:.2f}M  mean {row['mean']:8.0f} [{row['ci_lo']:.0f},{row['ci_hi']:.0f}]  "
              + "  ".join(f"{s}: err {row[s + '_error_rate']:.3f} loss {row[s + '_value_loss']:.4f}" for s in sets),
              flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
