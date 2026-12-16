"""Distillation probe: can a deep value network even REPRESENT a strong 2048 value function?

Separates the representation bottleneck from the learning (credit-assignment) bottleneck of the
deep learners. A strong n-tuple teacher plays greedy games; we record its afterstates and regress
a deep network (same VNet / encoding / h-space Huber loss as the afterstate learner, with D4
augmentation) onto

    --target v  : the teacher's own afterstate values V_T(as)        (policy-recovery probe)
    --target mc : the realised return-to-go of the teacher's games   (offline MC on expert data)

then play the distilled network greedily (a = argmax R + V_student) and compare with the teacher.

    uv run python scripts/distill.py --tag cnn_onehot_v
    uv run python scripts/distill.py --tag tf_onehot_v --arch transformer
Appends one row per run to results/summary/distill.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from g2048.agents import afterstate_net as AN
from g2048.agents.ntuple import NTupleNet, best_action, value
from g2048.encode import h, h_inv
from g2048.env import bitboard as bb
from g2048.env import symmetry as sym
from g2048.eval import play_games, summarize


@njit(cache=False)  # calls functions from other modules: keep numba's disk cache out of it
def teacher_data(w, iso, n_states, p_keep, seed):
    """Greedy teacher games. Returns (states, afters, teacher V(after), return-to-go, game id)."""
    np.random.seed(seed)
    states = np.zeros(n_states, dtype=np.uint64)
    afters = np.zeros(n_states, dtype=np.uint64)
    vt = np.zeros(n_states)
    rtg = np.zeros(n_states)
    gid = np.zeros(n_states, dtype=np.int64)
    k = 0
    g = 0
    cap = 200_000
    cum = np.zeros(cap)
    idx = np.zeros(cap, dtype=np.int64)
    while k < n_states:
        s = bb.initial_board()
        score = 0.0
        m = 0  # kept states of this game
        k0 = k
        while True:
            a = best_action(w, iso, s)
            if a < 0:
                break
            after, r = bb.move(s, a)
            score += r
            if k < n_states and m < cap and np.random.random() < p_keep:
                states[k] = s
                afters[k] = after
                vt[k] = value(w, iso, after)
                gid[k] = g
                cum[m] = score
                idx[m] = k
                m += 1
                k += 1
            s = bb.spawn(after)
        for j in range(m):  # return-to-go after the move that produced the afterstate
            rtg[idx[j]] = score - cum[j]
        g += 1
        if k >= n_states and k0 == k:
            break
    return states, afters, vt, rtg, gid, g


@njit(cache=False)
def sibling_data(w, iso, states):
    """All four moves of each state: afterstates, rewards, legality, teacher V, teacher action."""
    N = states.shape[0]
    A4 = np.zeros((N, 4), dtype=np.uint64)
    R4 = np.zeros((N, 4), dtype=np.float32)
    L4 = np.zeros((N, 4), dtype=np.bool_)
    V4 = np.zeros((N, 4), dtype=np.float32)
    act = np.zeros(N, dtype=np.int64)
    for n in range(N):
        s = states[n]
        best = -1e300
        for a in range(4):
            o, r = bb.move(s, a)
            A4[n, a] = o
            R4[n, a] = r
            if o != s:
                L4[n, a] = True
                V4[n, a] = value(w, iso, o)
                if r + V4[n, a] > best:
                    best = r + V4[n, a]
                    act[n] = a
    return A4, R4, L4, V4, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="results/runs/main/nt_cetk2_a0.4/k2/seed0")
    ap.add_argument("--tag", default="cnn_onehot_v")
    ap.add_argument("--target", default="v", choices=["v", "mc"])
    ap.add_argument("--encoding", default="onehot")
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=1_500_000)
    ap.add_argument("--n-test", type=int, default=50_000)
    ap.add_argument("--p-keep", type=float, default=0.25)
    ap.add_argument("--updates", type=int, default=40_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--siblings", action="store_true",
                    help="train on all legal afterstates of each teacher state (value loss on each); --target v only")
    ap.add_argument("--pol-weight", type=float, default=0.0,
                    help="weight of the decision loss CE(softmax((R + V_student)/tau), teacher move); implies --siblings")
    ap.add_argument("--tau", type=float, default=500.0, help="temperature (score points) of the decision loss")
    ap.add_argument("--eval-games", type=int, default=300)
    ap.add_argument("--search-games", type=int, default=0, help="also evaluate the student with 2-ply expectimax")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/summary/distill.csv")
    ap.add_argument("--save", default=None, help="optional path for the distilled model state_dict")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    teacher = NTupleNet.load(Path(args.teacher) / "weights.npz")
    t0 = time.perf_counter()
    S, A, VT, RTG, _, n_games = teacher_data(teacher.w, teacher.iso, args.n_train, args.p_keep, 1000 + args.seed)
    St, At, VTt, RTGt, _, n_games_t = teacher_data(teacher.w, teacher.iso, args.n_test, args.p_keep, 5000 + args.seed)
    t_data = time.perf_counter() - t0
    Y = VT if args.target == "v" else RTG
    print(f"[{args.tag}] data: {len(A)} train states from {n_games} games, {len(At)} test states from "
          f"{n_games_t} games ({t_data:.0f}s); mean V_T {VT.mean():.0f}, mean RTG {RTG.mean():.0f}", flush=True)

    cfg = {**AN.DEFAULTS, "encoding": args.encoding, "arch": args.arch, "filters": args.filters,
           "hidden": args.hidden, "lr": args.lr, "augment": True}
    agent = AN.AfterstateAgent(cfg)
    net = agent.v
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: 0.5 * (1 + math.cos(math.pi * min(u / args.updates, 1.0))) * 0.97 + 0.03)
    n_params = sum(p.numel() for p in net.parameters())
    Yt_all = torch.from_numpy(Y.astype(np.float32))
    sib = args.siblings or args.pol_weight > 0
    if sib:
        if args.target != "v":
            raise SystemExit("--siblings / --pol-weight need --target v")
        A4, R4, L4, V4, ACT = sibling_data(teacher.w, teacher.iso, S)
        A4t, R4t, L4t, V4t, ACTt = sibling_data(teacher.w, teacher.iso, St)
        R4g, L4g, V4g, ACTg = (torch.from_numpy(x).to(agent.dev) for x in (R4, L4, V4, ACT))

    def test_metrics():
        net.eval()
        v = agent.v_raw(At).cpu().numpy().astype(np.float64)
        net.train()
        ref = VTt if args.target == "v" else RTGt
        hl = F.smooth_l1_loss(h(torch.from_numpy(v)), h(torch.from_numpy(ref))).item()
        return dict(test_h_loss=hl, test_rel_mae=float(np.abs(v - ref).mean() / np.abs(ref).mean()),
                    test_rel_bias=float((v - ref).mean() / np.abs(ref).mean()),
                    test_rel_mae_vs_teacherV=float(np.abs(v - VTt).mean() / np.abs(VTt).mean()),
                    test_rel_mae_vs_rtg=float(np.abs(v - RTGt).mean() / np.abs(RTGt).mean()))

    t1 = time.perf_counter()
    losses = []
    for u in range(1, args.updates + 1):
        i = rng.integers(0, len(A), args.batch)
        t = rng.integers(0, 8, args.batch)
        if sib:  # value loss on every legal sibling afterstate (+ optional decision loss)
            it = torch.from_numpy(i).to(agent.dev)
            a4 = sym.transform_boards_per_item(A4[i], t, sym.DEST)  # same symmetry for the 4 siblings
            pred = agent.forward(net, a4.reshape(-1)).view(-1, 4)
            Lb = L4g[it]
            loss = F.smooth_l1_loss(pred[Lb], h(V4g[it][Lb]))
            if args.pol_weight > 0:
                q = (R4g[it] + h_inv(pred)) / args.tau
                loss = loss + args.pol_weight * F.cross_entropy(q.masked_fill(~Lb, -1e9), ACTg[it])
        else:
            b = sym.transform_boards_per_item(A[i][:, None], t, sym.DEST)[:, 0]
            pred = agent.forward(net, b)
            loss = F.smooth_l1_loss(pred, h(Yt_all[i].to(agent.dev)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if u % 5000 == 0 or u == args.updates:
            m = test_metrics()
            print(f"[{args.tag}] upd {u:>6d} train {np.mean(losses):.4f} test h-loss {m['test_h_loss']:.4f} "
                  f"rel MAE {m['test_rel_mae']:.3f} bias {m['test_rel_bias']:+.3f} ({time.perf_counter()-t1:.0f}s)", flush=True)
            losses = []
    t_train = time.perf_counter() - t1
    m = test_metrics()

    # policy agreement on held-out teacher states
    net.eval()
    agent.v_t.load_state_dict(net.state_dict())
    agree = []
    for j in range(0, len(St), 8192):
        sub = St[j:j + 8192]
        vals, _ = agent.move_values(sub)
        a_s = vals.argmax(1).cpu().numpy()
        a_t = np.array([best_action(teacher.w, teacher.iso, s) for s in sub])
        agree.append(a_s == a_t)
    agreement = float(np.concatenate(agree).mean())

    t2 = time.perf_counter()
    stu = summarize(play_games(agent.policy(), args.eval_games, seed=777, batch=args.eval_games))
    t_eval = time.perf_counter() - t2
    tea = summarize(play_games(teacher.policy(), args.eval_games, seed=777, batch=args.eval_games))
    srch = None
    if args.search_games > 0:
        from g2048.search.expectimax import lookahead_policy

        srch = summarize(play_games(lookahead_policy(agent.g_fn, 1.0), args.search_games, seed=777,
                                    batch=args.search_games))
        print(f"[{args.tag}] student + 2-ply search: mean {srch['mean']:.0f} [{srch['ci95_lo']:.0f},"
              f"{srch['ci95_hi']:.0f}] 2048 {srch['reach_2048']:.2f} 8192 {srch['reach_8192']:.2f}", flush=True)
    print(f"[{args.tag}] policy agreement {agreement:.3f}; student mean {stu['mean']:.0f} "
          f"[{stu['ci95_lo']:.0f},{stu['ci95_hi']:.0f}] 2048 {stu['reach_2048']:.2f} 8192 {stu['reach_8192']:.2f}; "
          f"teacher mean {tea['mean']:.0f} 8192 {tea['reach_8192']:.2f}  (train {t_train:.0f}s, eval {t_eval:.0f}s)",
          flush=True)
    if args.save:
        torch.save({"v": net.state_dict(), "cfg": cfg}, args.save)

    row = dict(tag=args.tag, teacher=args.teacher, target=args.target, encoding=args.encoding, arch=args.arch,
               filters=args.filters, n_params=n_params, n_train=len(A), n_train_games=int(n_games),
               updates=args.updates, batch=args.batch, lr=args.lr, siblings=sib, pol_weight=args.pol_weight,
               tau=args.tau, train_seconds=round(t_train, 1),
               **{k: round(v, 5) for k, v in m.items()}, policy_agreement=round(agreement, 4),
               eval_games=args.eval_games, eval_mean=stu["mean"], eval_ci95_lo=stu["ci95_lo"],
               eval_ci95_hi=stu["ci95_hi"], eval_median=stu["median"], eval_reach_2048=stu["reach_2048"],
               eval_reach_4096=stu["reach_4096"], eval_reach_8192=stu["reach_8192"],
               eval_reach_16384=stu["reach_16384"], eval_max_tile=stu["max_tile"],
               teacher_eval_mean=tea["mean"], teacher_reach_8192=tea["reach_8192"],
               search2_mean=srch["mean"] if srch else float("nan"),
               search2_reach_2048=srch["reach_2048"] if srch else float("nan"), seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(out.open())) if out.exists() else []
    fields = list(row) + [k for r in rows for k in r if k not in row]
    fields = list(dict.fromkeys(fields))
    with out.open("w", newline="") as f:  # rewrite with the union of columns (schema may grow)
        wr = csv.DictWriter(f, fieldnames=fields, restval="")
        wr.writeheader()
        wr.writerows(rows + [row])
    print(f"[{args.tag}] appended to {out}", flush=True)


if __name__ == "__main__":
    main()
