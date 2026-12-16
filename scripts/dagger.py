"""Capacity vs learning: can the deep afterstate CNN represent a strong 2048 policy at all?

Plain distillation (scripts/distill.py) fits the teacher's afterstate values to ~1.9% relative error yet the
student plays at ~4.5k (teacher 120k): it is trained only on states the teacher visits, so after its first
deviation it is off-distribution and errors compound (covariate shift). DAgger (Ross et al. 2011) removes
this: the student plays, the teacher labels EVERY legal sibling afterstate of the student's own states,
the data are aggregated and the student retrained. If the DAgger student becomes strong, the architecture can
represent strong play and the deep RL agents are limited by their learning signal / data; if it stays weak,
the architecture is the bottleneck.

Loss per state: Huber in h-space on all legal sibling values (teacher V) + pol_weight * cross-entropy of the
teacher's move under softmax((R + V_student) / (tau * |Q_teacher(best)|)) (relative temperature: action gaps
are relative, median 0.5% of the value). Also logs the student's error rate by action-gap bin each round.

uv run python scripts/dagger.py --tag dagger_cnn
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from g2048.agents import afterstate_net as AN
from g2048.agents.ntuple import NTupleNet
from g2048.encode import h, h_inv
from g2048.env import symmetry as sym
from g2048.eval import play_games, summarize

_here = Path(__file__).parent
_s = importlib.util.spec_from_file_location("distill", _here / "distill.py")
D = importlib.util.module_from_spec(_s)
_s.loader.exec_module(D)
_s = importlib.util.spec_from_file_location("fa", _here / "failure_atlas.py")
FA = importlib.util.module_from_spec(_s)
_s.loader.exec_module(FA)

BINS = [0, 0.002, 0.005, 0.02, 0.05, 0.2, np.inf]


def label(teacher, states):
    A4, R4, L4, V4, act = D.sibling_data(teacher.w, teacher.iso, states)
    Q = np.where(L4, R4 + V4, -np.inf)
    return dict(A4=A4, R4=R4, L4=L4, V4=V4, act=act, qbest=np.max(Q, 1).astype(np.float32))


def cat(a, b, cap, rng):
    out = {k: np.concatenate([a[k], b[k]]) for k in a}
    n = len(out["act"])
    if n > cap:  # keep a uniform subsample (old rounds included)
        keep = np.sort(rng.choice(n, cap, replace=False))
        out = {k: v[keep] for k, v in out.items()}
    return out


def gap_profile(lab, actions):
    Q = np.where(lab["L4"], lab["R4"] + lab["V4"], -np.inf)
    srt = np.sort(Q, 1)[:, ::-1]
    gap = (srt[:, 0] - srt[:, 1]) / np.maximum(np.abs(srt[:, 0]), 1.0)
    qa = Q[np.arange(len(actions)), actions]
    rreg = (srt[:, 0] - qa) / np.maximum(np.abs(srt[:, 0]), 1.0)
    err = rreg > 1e-12
    prof = {f"err_{lo:g}-{hi:g}": float(err[(gap >= lo) & (gap < hi)].mean()) for lo, hi in zip(BINS[:-1], BINS[1:])}
    return dict(error_rate=float(err.mean()), rel_regret=float(rreg.mean()), **prof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="results/runs/main/nt_cetk2_a0.4/k2/seed0")
    ap.add_argument("--tag", default="dagger_cnn")
    ap.add_argument("--encoding", default="onehot")
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n0", type=int, default=800_000, help="teacher states in round 0")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--games", type=int, default=400, help="student games per DAgger round")
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--cap", type=int, default=3_000_000)
    ap.add_argument("--updates", type=int, default=15_000, help="updates per round")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pol-weight", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.005, help="relative temperature of the decision loss")
    ap.add_argument("--eval-games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=None, help="wall-clock budget: no new round starts after it")
    ap.add_argument("--init", default=None, help="warm start: a results/summary/dagger/<tag>.pt of the same architecture")
    args = ap.parse_args()
    t_begin = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tp = Path(args.teacher)
    teacher = NTupleNet.load(tp if tp.suffix == ".npz" else tp / "weights.npz")
    t0 = time.perf_counter()
    S0 = D.teacher_data(teacher.w, teacher.iso, args.n0, 0.25, 1000 + args.seed)[0]
    data = label(teacher, S0)
    print(f"[{args.tag}] round 0: {len(S0)} teacher states ({time.perf_counter()-t0:.0f}s)", flush=True)
    cfg = {**AN.DEFAULTS, "encoding": args.encoding, "arch": "cnn", "filters": args.filters,
           "hidden": args.hidden, "lr": args.lr, "augment": True}
    agent = AN.AfterstateAgent(cfg)
    net = agent.v
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=agent.dev)["v"])
        print(f"[{args.tag}] warm start from {args.init}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    log = []
    out = Path("results/summary/dagger")
    out.mkdir(parents=True, exist_ok=True)
    for rnd in range(args.rounds + 1):
        # ---- train on the aggregated data
        dev = agent.dev
        R4g, L4g, V4g, ACTg, QBg = (torch.from_numpy(data[k]).to(dev) for k in ("R4", "L4", "V4", "act", "qbest"))
        A4 = data["A4"]
        n = len(A4)
        t1 = time.perf_counter()
        for u in range(args.updates):
            lr = args.lr * (0.5 * (1 + math.cos(math.pi * u / args.updates)) * 0.9 + 0.1)
            for g_ in opt.param_groups:
                g_["lr"] = lr
            i = rng.integers(0, n, args.batch)
            t = rng.integers(0, 8, args.batch)
            it = torch.from_numpy(i).to(dev)
            a4 = sym.transform_boards_per_item(A4[i], t, sym.DEST)
            pred = agent.forward(net, a4.reshape(-1)).view(-1, 4)
            Lb = L4g[it]
            loss = F.smooth_l1_loss(pred[Lb], h(V4g[it][Lb]))
            if args.pol_weight > 0:
                scale = args.tau * QBg[it].abs().clamp_min(100.0)[:, None]
                q = (R4g[it] + h_inv(pred)) / scale
                loss = loss + args.pol_weight * F.cross_entropy(q.masked_fill(~Lb, -1e9), ACTg[it])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
        net.eval()
        agent.v_t.load_state_dict(net.state_dict())
        # ---- evaluate
        ev = summarize(play_games(agent.policy(), args.eval_games, seed=777, batch=args.eval_games))
        # ---- collect the student's own states, label with the teacher
        st, ac, sc, ln, _ = FA.play_and_record(agent.policy(), args.games, args.keep, seed=10_000 + rnd)
        lab = label(teacher, st)
        prof = gap_profile(lab, ac)
        row = dict(round=rnd, data=n, train_s=round(time.perf_counter() - t1), eval_mean=ev["mean"],
                   eval_ci_lo=ev["ci95_lo"], eval_ci_hi=ev["ci95_hi"], reach_2048=ev["reach_2048"],
                   reach_8192=ev["reach_8192"], student_states=len(st), **prof)
        log.append(row)
        print(f"[{args.tag}] {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})}",
              flush=True)
        net.train()
        if args.hours is not None and (time.perf_counter() - t_begin) / 3600 * (rnd + 2) / (rnd + 1) > args.hours:
            print(f"[{args.tag}] stopping after round {rnd}: next round would exceed --hours {args.hours}", flush=True)
            break
        if rnd < args.rounds:
            data = cat(data, lab, args.cap, rng)
    (out / f"{args.tag}.json").write_text(json.dumps(dict(args=vars(args), log=log), indent=1))
    torch.save({"v": net.state_dict(), "cfg": cfg}, out / f"{args.tag}.pt")


if __name__ == "__main__":
    main()
