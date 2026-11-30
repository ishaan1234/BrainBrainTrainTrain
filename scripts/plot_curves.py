#!/usr/bin/env python3
"""Plot training curves from one or more run folders (each with the log.jsonl that train.py writes).

python scripts/plot_curves.py runs/dynunet_og runs/dynunet_harsha --out export/curves.png

Panels: soft Dice loss on training patches (same definition for every loss, so runs are comparable;
the total loss is not, since each loss has its own scale), mean held-out Dice at each evaluation,
held-out Dice per case, learning rate, and seconds per step. Also writes curves.csv next to the PNG.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_log(run: Path):
    """Training rows and EVAL rows of the most recent run in log.jsonl (a fresh run appends to it)."""
    rows = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
    start = 0
    for i in range(1, len(rows)):
        if rows[i]["step"] < rows[i - 1]["step"]:
            start = i
    rows = rows[start:]
    return [r for r in rows if "loss" in r], [r for r in rows if "val" in r]


def smooth(v, k=9):
    v = np.asarray(v, float)
    if len(v) < k:
        return v
    pad = np.pad(v, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="curves.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {Path(r).name.replace("dynunet_", ""): read_log(Path(r)) for r in a.runs}
    colors = ["#2a6fdb", "#e0782b", "#2e9e5b", "#b03aa8"]
    cases = sorted({c for _, ev in runs.values() for e in ev for c in e["val"]})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    ax = ax.ravel()
    for (name, (tr, ev)), col in zip(runs.items(), colors):
        st = [r["step"] for r in tr]
        ax[0].plot(st, [r["soft_dice_loss"] for r in tr], color=col, alpha=0.18, lw=0.8)
        ax[0].plot(st, smooth([r["soft_dice_loss"] for r in tr]), color=col, lw=2, label=name)
        if ev:
            ax[1].plot([e["step"] for e in ev], [e["mean_dice"] for e in ev], "o-", color=col, lw=2, label=name)
            for c, ls in zip(cases, ["-", "--", ":", "-.", (0, (5, 1)), (0, (1, 1))] * 4):
                pts = [(e["step"], e["val"][c]["dice"]) for e in ev if c in e["val"]]
                if pts:
                    ax[2].plot(*zip(*pts), color=col, ls=ls, lw=1.4, label=f"{name} {c}")
        ax[3].plot(st, [r["lr"] for r in tr], color=col, lw=2, label=name)
        ax[4].plot(st, smooth([r["sec_per_step"] for r in tr]), color=col, lw=2, label=name)
        ax[5].plot(st, smooth([r["grad_norm"] for r in tr]), color=col, lw=2, label=name)
    titles = ["Soft Dice loss on training patches (lower is better)", "Held-out Dice, mean (higher is better)",
              "Held-out Dice per case", "Learning rate", "Seconds per step", "Gradient norm"]
    for i, t in enumerate(titles):
        ax[i].set_title(t, fontsize=11)
        ax[i].set_xlabel("step")
        ax[i].grid(alpha=0.3)
        ax[i].legend(fontsize=7 if i == 2 else 9, ncol=2 if i == 2 else 1)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "kind", "step", "minutes", "soft_dice_loss", "loss", "lr", "sec_per_step", "held_out_mean_dice"])
        for name, (tr, ev) in runs.items():
            for r in tr:
                w.writerow([name, "train", r["step"], r["min"], r["soft_dice_loss"], r["loss"], r["lr"], r["sec_per_step"], ""])
            for e in ev:
                w.writerow([name, "eval", e["step"], e["min"], "", "", "", "", e["mean_dice"]])
    print(f"wrote {out} and {out.with_suffix('.csv')}")
    for name, (tr, ev) in runs.items():
        last = ev[-1] if ev else None
        print(f"  {name}: {tr[-1]['step'] if tr else 0} steps in {tr[-1]['min'] if tr else 0:.0f} min"
              + (f", last held-out mean Dice {last['mean_dice']:.3f} at step {last['step']}" if last else ""))


if __name__ == "__main__":
    main()
