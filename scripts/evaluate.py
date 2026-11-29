#!/usr/bin/env python3
"""Score checkpoints on preprocessed cases and write STLs.

python scripts/evaluate.py --records data/cache/records.json --models models/ --cases case05,case06 --out eval/
python scripts/evaluate.py ... --compare     # side by side: each model alone, with topology metrics

Default: each model and their average (ensemble) are scored with Dice/precision/recall, and one STL
per case is written from the ensemble.
--compare: no ensemble; each model gets its own STL per case, and is also scored with the topology
metrics (clDice, broken pieces, stray fragments, thin-vessel recall) both on the raw mask and after
removing components under 10 mm³. A table of means is written to comparison.md.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arteryseg import mesh, models as M, preprocess as P  # noqa: E402
from arteryseg.inference import predict_prob  # noqa: E402
from arteryseg.metrics import scores, topology_scores  # noqa: E402

CLEANUP_MM3 = 10.0
COLUMNS = ["dice", "precision", "recall", "cldice", "thin_recall", "broken_pieces", "stray_fragments"]


def full_scores(pred, y):
    return dict(scores(pred, y), **topology_scores(pred, y, P.SPACING))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--models", required=True, help="folder of .pt files or one .pt")
    ap.add_argument("--cases", required=True, help="comma-separated case ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--compare", action="store_true", help="models side by side, with topology metrics")
    ap.add_argument("--no-stl", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = json.loads(Path(a.records).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = M.find_checkpoints(a.models)
    nets = M.load_models(paths, dev)
    min_vox = int(round(CLEANUP_MM3 / P.SPACING ** 3))
    summary = {}
    for case in a.cases.split(","):
        t0 = time.time()
        r = records[case]
        x = np.load(r["image"], mmap_mode="r")
        y = np.load(r["label"], mmap_mode="r") > 0
        affine = np.array(r["affine"])
        probs = {p.stem: predict_prob([net], x, dev, overlap=a.overlap) for p, net in zip(paths, nets)}
        row = {}
        if a.compare:
            for name, prob in probs.items():
                pred = prob >= 0.5
                row[name] = full_scores(pred, y)
                row[name + "+10mm3"] = full_scores(mesh.remove_small_components(pred, min_vox), y)
                if not a.no_stl:
                    mesh.stl_from_prob(prob, affine, out / f"{case}_{name}.stl", P.SPACING, min_component_mm3=CLEANUP_MM3)
        else:
            ens = np.mean(list(probs.values()), 0)
            row = {k: scores(v >= 0.5, y) for k, v in probs.items()}
            if len(probs) > 1:
                row["ensemble"] = scores(ens >= 0.5, y)
            if not a.no_stl:
                mesh.stl_from_prob(ens, affine, out / f"{case}.stl", P.SPACING)
        summary[case] = row
        print(f"[{case}] " + "  ".join(f"{k}={v['dice']:.4f}" for k, v in row.items()) +
              f" ({time.time() - t0:.0f}s)", flush=True)
        del probs
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    if a.compare:
        variants = list(next(iter(summary.values())).keys())
        lines = [f"Mean over {len(summary)} cases: {', '.join(summary)}", "",
                 "| model | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
        for v in variants:
            vals = [np.nanmean([summary[c][v][k] for c in summary]) for k in COLUMNS]
            lines.append(f"| {v} | " + " | ".join(f"{m:.3f}" for m in vals) + " |")
        lines += ["", "Higher is better for dice, precision, recall, cldice, thin_recall; "
                      "lower is better for broken_pieces and stray_fragments."]
        (out / "comparison.md").write_text("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
