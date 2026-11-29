#!/usr/bin/env python3
"""Train one network for a fixed number of steps (--steps) or on a wall-clock budget (--minutes).
Warmup + cosine LR runs on the step fraction or the elapsed-time fraction. All math is fp32.

--loss og      batch soft Dice + BCE (the original recipe)
--loss harsha  0.5 CE + 0.25 Dice + 0.25 clDice + 0.5 Skeleton Recall (arteryseg/losses.py)
Two runs with the same --seed see identical patches, augmentations and initial weights, so they
differ only in the loss.

Resumable: a full training state (model, optimizer, step, elapsed time) is written to state.pt every
--ckpt-every-min minutes and on SIGUSR1/SIGTERM. Re-running the same command continues where it
stopped, with the LR schedule picking up at the same point. `--train all` uses every case in records.

python scripts/train.py --records data/cache/records.json --arch dynunet --train case01,case02 \
    --val case03 --minutes 90 --patch 160 --batch 2 --out runs/dynunet

Several runs can share one large GPU: start them as separate processes.
"""
import argparse
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arteryseg import models as M  # noqa: E402
from arteryseg.inference import predict_prob  # noqa: E402
from arteryseg.metrics import scores  # noqa: E402
from arteryseg.losses import LOSSES, deep_supervision_loss, harsha_loss, seg_loss  # noqa: E402
from arteryseg.training import Crops, cosine_lr, crop_size, gpu_augment  # noqa: E402

EXIT_RESUME = 99  # "stopped early, state saved": job scripts requeue on this code
DEFAULT_LR = dict(dynunet=1e-3, segresnet=1e-3, swinunetr=2e-4)


def evaluate(model, roi, records, cases, device, overlap):
    model.eval()
    res = {}
    for c in cases:
        r = records[c]
        x = np.load(r["image"], mmap_mode="r")
        y = np.load(r["label"], mmap_mode="r")
        res[c] = scores(predict_prob([(model, roi)], x, device, overlap=overlap) >= 0.5, y)
    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--arch", required=True, choices=M.ARCHS)
    ap.add_argument("--train", required=True, help="comma-separated case ids")
    ap.add_argument("--val", default="", help="comma-separated held-out case ids (optional)")
    ap.add_argument("--minutes", type=float, default=90, help="time budget (ignored when --steps is set)")
    ap.add_argument("--steps", type=int, default=0, help="train for exactly this many steps (0 = use --minutes)")
    ap.add_argument("--loss", default="og", choices=LOSSES)
    ap.add_argument("--patch", type=int, default=160, help="cube edge; must be divisible by 32")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--eval-every-min", type=float, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", help="cuda, or cpu for a quick smoke test")
    ap.add_argument("--ckpt-every-min", type=float, default=10)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing state.pt and start over")
    a = ap.parse_args()
    if a.patch % 32:
        sys.exit("--patch must be divisible by 32")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(a.records).read_text())
    val = [v for v in a.val.split(",") if v]
    train = [c for c in records if c not in val] if a.train == "all" else a.train.split(",")
    missing = [c for c in val + train if c not in records]
    if missing:
        sys.exit(f"unknown case ids {missing}; available: {', '.join(records)}")
    lr_max = a.lr or DEFAULT_LR[a.arch]
    roi = [a.patch] * 3
    (out / "config.json").write_text(json.dumps(dict(vars(a), lr_max=lr_max), indent=2))

    model = M.build_model(a.arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    state_path, step, hist, elapsed = out / "state.pt", 0, [], 0.0
    # Only resume the same run: a different case list, budget or setup means a new run, not a resume.
    run_key = dict(arch=a.arch, train=sorted(train), minutes=None if a.steps else a.minutes, steps=a.steps,
                   loss=a.loss, patch=a.patch, batch=a.batch, seed=a.seed)
    st = torch.load(state_path, map_location="cpu", weights_only=False) if state_path.exists() and not a.fresh else None
    if st is not None and st.get("run_key") != run_key:
        print(f"{state_path} is from a different run (cases, budget or settings changed): starting fresh", flush=True)
        st = None
    if st is not None:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, hist, elapsed = st["step"], st["hist"], st["elapsed"]
        torch.set_rng_state(st["rng"])
        print(f"resumed from {state_path}: step {step}, {elapsed / 60:.1f} min in", flush=True)
    print(f"{a.arch} / loss {a.loss}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, patch {a.patch}, "
          f"batch {a.batch}, {len(train)} train cases {train}, val {val}", flush=True)

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, hist=hist, run_key=run_key,
                        elapsed=time.time() - t0, rng=torch.get_rng_state()), tmp)
        tmp.replace(state_path)

    stop = {"now": False}
    for sig in (signal.SIGUSR1, signal.SIGTERM):  # Slurm warns with USR1 (--signal) and ends with TERM
        signal.signal(sig, lambda *_: stop.update(now=True))

    # a different sample stream after each resume, so restarts don't replay the first batches
    tube = a.loss == "harsha"  # Skeleton Recall target, built per crop in the loader workers
    loader = DataLoader(Crops([records[c] for c in train], crop_size(a.patch), a.seed + step, tube=tube), batch_size=a.batch,
                        num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0,
                        prefetch_factor=4 if a.workers else None)
    budget, t0 = a.minutes * 60, time.time() - elapsed
    last_eval = last_ckpt = tick = time.time()
    log = open(out / "log.jsonl", "a")
    model.train()
    for batch in loader:
        frac = step / a.steps if a.steps else (time.time() - t0) / budget
        if frac >= 1:
            break
        if stop["now"]:
            save_state()
            print(f"stopped by signal at step {step}; state saved, re-run to resume", flush=True)
            sys.exit(EXIT_RESUME)
        if time.time() - last_ckpt > a.ckpt_every_min * 60:
            save_state()
            last_ckpt = time.time()
        for g in opt.param_groups:
            g["lr"] = cosine_lr(frac, lr_max)
        batch = [t.to(dev, non_blocking=True) for t in batch]
        if tube:
            x, y, tb = gpu_augment(batch[0], batch[1], a.patch, tube=batch[2])
        else:
            x, y = gpu_augment(batch[0], batch[1], a.patch)
        z = model(x)
        if tube:
            loss, dice = harsha_loss(z, y, tb)
        else:
            loss, dice = deep_supervision_loss(z, y) if z.dim() == 6 else seg_loss(z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()
        step += 1
        if step % 50 == 0 or step == 1:
            row = dict(step=step, min=round((time.time() - t0) / 60, 2), lr=cosine_lr(frac, lr_max),
                       loss=round(loss.item(), 4), soft_dice_loss=round(dice.item(), 4),
                       grad_norm=round(float(grad_norm), 3),
                       sec_per_step=round((time.time() - tick) / (1 if step == 1 else 50), 3),
                       vram_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None)
            tick = time.time()
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if val and time.time() - last_eval > a.eval_every_min * 60:
            res = evaluate(model, roi, records, val, dev, overlap=0.25)
            last_eval = time.time()
            row = dict(step=step, min=round((last_eval - t0) / 60, 2), val=res,
                       mean_dice=float(np.mean([m["dice"] for m in res.values()])))
            print("EVAL", json.dumps(row), flush=True)
            hist.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()

    M.save_checkpoint(out / "final.pt", model, a.arch, roi, steps=step, n_train_cases=len(train), loss=a.loss)
    save_state()
    final = dict(arch=a.arch, loss=a.loss, steps=step, minutes=round((time.time() - t0) / 60, 1), history=hist)
    if val:
        final["final_val"] = evaluate(model, roi, records, val, dev, overlap=0.5)
        final["final_mean_dice"] = float(np.mean([m["dice"] for m in final["final_val"].values()]))
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print("DONE", json.dumps(final.get("final_val")), flush=True)


if __name__ == "__main__":
    main()
