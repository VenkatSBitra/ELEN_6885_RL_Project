"""Load run directories and compute the statistics reported in the paper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

RUNS = Path("results/runs")


def load_runs(grid: str) -> list[dict]:
    out = []
    for cfg_path in sorted((RUNS / grid).glob("*/*/seed*/config.yaml")):
        d = cfg_path.parent
        cfg = yaml.safe_load(cfg_path.read_text())
        prog = d / "progress.jsonl"
        rows = [json.loads(line) for line in prog.read_text().splitlines() if line.strip()] if prog.exists() else []
        final = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else None
        games = None
        if (d / "final_games.npz").exists():
            z = np.load(d / "final_games.npz")
            games = {k: z[k] for k in z.files}
        out.append(
            dict(
                name=d.parent.parent.name,
                cet=d.parent.name,
                seed=int(d.name.replace("seed", "")),
                dir=d,
                cfg=cfg,
                progress=pd.DataFrame(rows),
                final=final,
                games=games,
            )
        )
    return out


def t_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    h = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def prob_improvement(x, y) -> float:
    """P(X > Y) over all seed pairs (ties count 1/2) -- rliable's probability of improvement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return float(gt + 0.5 * eq)


def curve_auc(df: pd.DataFrame, x: str = "env_steps", y: str = "eval_mean") -> float:
    """Normalised area under the learning curve (mean height)."""
    if df.empty or y not in df:
        return float("nan")
    xs, ys = df[x].to_numpy(float), df[y].to_numpy(float)
    xs = np.concatenate([[0.0], xs])
    ys = np.concatenate([[ys[0]], ys])
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))


def per_seed_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        if r["final"] is None:
            continue
        f = r["final"]
        rows.append(
            dict(
                name=r["name"],
                cet=r["cet"],
                seed=r["seed"],
                mean=f["eval_mean"],
                median=f["eval_median"],
                iqm=f["eval_iqm"],
                reach_2048=f["eval_reach_2048"],
                reach_4096=f["eval_reach_4096"],
                reach_8192=f["eval_reach_8192"],
                reach_16384=f["eval_reach_16384"],
                max_tile=f["eval_max_tile"],
                auc=curve_auc(r["progress"], y="eval_mean"),
                wall_h=f["wall"] / 3600,
                env_steps=f.get("env_steps", np.nan),
            )
        )
    return pd.DataFrame(rows)


def summary_table(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, cet), g in per_seed.groupby(["name", "cet"]):
        lo, hi = t_ci(g["mean"])
        row = dict(
            name=name,
            cet=cet,
            n_seeds=len(g),
            mean=g["mean"].mean(),
            ci_lo=lo,
            ci_hi=hi,
            iqm=g["iqm"].mean(),
            auc=g["auc"].mean(),
            reach_2048=g["reach_2048"].mean(),
            reach_4096=g["reach_4096"].mean(),
            reach_8192=g["reach_8192"].mean(),
            reach_16384=g["reach_16384"].mean(),
            wall_h=g["wall_h"].mean(),
        )
        row["n_diverged"] = int((g["mean"] <= 0).sum())
        base = per_seed[(per_seed.name == name) & (per_seed.cet == "none")]
        if cet != "none" and len(base) > 0:
            bm, ba = base["mean"].mean(), base["auc"].mean()
            row["delta_vs_sampled_%"] = 100 * (g["mean"].mean() / bm - 1) if bm > 0 else float("nan")
            row["auc_delta_%"] = 100 * (g["auc"].mean() / ba - 1) if ba > 0 else float("nan")
            if len(g) > 1 and len(base) > 1:
                row["welch_p"] = float(stats.ttest_ind(g["mean"], base["mean"], equal_var=False).pvalue)
                row["welch_p_auc"] = float(stats.ttest_ind(g["auc"], base["auc"], equal_var=False).pvalue)
            row["P(improve)"] = prob_improvement(g["mean"], base["mean"])
            row["P(improve)_auc"] = prob_improvement(g["auc"], base["auc"])
        rows.append(row)
    return pd.DataFrame(rows)
