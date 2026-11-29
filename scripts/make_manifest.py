#!/usr/bin/env python3
"""Build cases.json from a messy folder of CTs and artery labels.

python scripts/make_manifest.py raw/ --out cases.json

Rules:
- Every .zip in `raw/` is extracted first. All .nii/.nii.gz/.nrrd/.mha files below `raw/` are considered,
  including extra Drive folders downloaded into `raw/_drive_*/`.
- A file whose voxels are all 0/1 is a label; anything else is a CT. Names don't matter.
- Copies count once: same grid and voxels (e.g. a .nii and its .nii.gz), or the same CT saved again
  in another format or folder (same grid, same voxels after rounding).
- Each label is paired with the CT whose grid physically contains it (same voxel size and orientation,
  label sitting on whole-voxel offsets inside the CT). It does not need to be in the same folder, so a
  label in "Patient 4 Updated/" pairs with the CT in "004/". Cropped 3D Slicer exports are fine.
- If one CT has several different labels, the preferred one is: a path containing "updated", then
  a label from a "Patient N" folder, then any other. Between equals, a label that contains >=95% of
  the other and covers more wins (the more complete annotation). Otherwise the CT is skipped.
- The case id comes from the CT's folder ("004" -> 004, "Patient 22" -> pat022, "case28" -> case028), or
  from its file name when it sits loose in a folder root ("case12_volume.nii.gz" -> case012). When a
  folder holds two labeled CTs, a CT whose label lives in another folder is named after that folder.
Everything skipped or overridden is reported at the end, so read the summary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arteryseg import io  # noqa: E402
from arteryseg.preprocess import label_to_grid  # noqa: E402


def case_id(name: str) -> str:
    m = re.search(r"\d+", name)
    if not m:
        return re.sub(r"\W+", "_", name)
    low = name.lower()
    prefix = "pat" if low.startswith("patient") else "case" if low.startswith("case") else ""
    return f"{prefix}{int(m.group()):03d}"


def inspect(p: Path) -> dict:
    """Read the file once: kind, grid, content hash and (for labels) volume."""
    img = io.read_volume(p)
    if img.ndim != 3:
        return dict(path=p, kind="other")
    x = np.asarray(img.dataobj)
    h = hashlib.sha1(np.asarray(img.affine, np.float32).round(4).tobytes() + str(x.shape).encode())
    h.update(np.ascontiguousarray(x).tobytes())
    is_label = x.dtype.kind in "biu" and bool(np.isin(np.unique(x[::4, ::4, ::4]), [0, 1]).all())
    zooms = img.header.get_zooms()[:3]
    return dict(path=p, kind="label" if is_label else "ct", shape=x.shape, affine=img.affine, hash=h.hexdigest(),
                thumb=None if is_label else np.round(x[::4, ::4, ::4].astype(np.float32)),
                ml=float(np.count_nonzero(x) * np.prod(zooms) / 1000) if is_label else None)


def contains(ct: dict, lab: dict) -> bool:
    A, B = ct["affine"], lab["affine"]
    if not np.allclose(A[:3, :3], B[:3, :3], atol=1e-3):
        return False
    off = np.linalg.solve(A[:3, :3], B[:3, 3] - A[:3, 3])
    if not np.allclose(off, np.round(off), atol=0.05):
        return False
    off = np.round(off).astype(int)
    return bool((off >= 0).all() and (off + np.array(lab["shape"]) <= np.array(ct["shape"])).all())


def more_complete(ct: dict, a: dict, b: dict):
    """The label that contains >=95% of the other and is larger, or None."""
    A = label_to_grid(io.read_volume(a["path"]), ct["shape"], ct["affine"]) > 0
    B = label_to_grid(io.read_volume(b["path"]), ct["shape"], ct["affine"]) > 0
    ab = np.count_nonzero(A & B)
    for big, small, nb, ns in ((a, b, A, B), (b, a, B, A)):
        if ab >= 0.95 * np.count_nonzero(ns) and np.count_nonzero(nb) > np.count_nonzero(ns):
            big["won"] = True
            return big
    return None


def priority(lab: dict, root: Path) -> int:
    rel = str(lab["path"].relative_to(root)).lower()
    return 2 if "updated" in rel else 1 if rel.startswith("patient") else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="cases.json")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    for z in sorted(root.glob("*.zip")):
        if not (root / z.stem).exists():
            with zipfile.ZipFile(z) as zz:
                zz.extractall(root)

    files = sorted(p for p in root.rglob("*") if p.is_file() and io.is_volume(p))
    print(f"reading {len(files)} volume files ...", flush=True)
    items, seen, dup_notes = [], {}, []
    for p in files:
        it = inspect(p)
        if it["kind"] == "other":
            continue
        if it["hash"] in seen:
            first = seen[it["hash"]]
            if it["kind"] == "ct" and first.parent != p.parent:
                dup_notes.append(f"identical CT in two places, using {first.relative_to(root)}, ignoring {p.relative_to(root)}")
            continue
        seen[it["hash"]] = p
        items.append(it)
    cts = []
    for c in (i for i in items if i["kind"] == "ct"):
        same = next((k for k in cts if k["shape"] == c["shape"] and np.allclose(k["affine"], c["affine"], atol=1e-2)
                     and np.mean(k["thumb"] == c["thumb"]) > 0.99), None)
        if same:
            dup_notes.append(f"same CT twice, using {same['path'].relative_to(root)}, ignoring {c['path'].relative_to(root)}")
        else:
            cts.append(c)
    labels = [i for i in items if i["kind"] == "label"]

    per_ct, orphans = {id(c): [] for c in cts}, []
    for lab in labels:
        match = next((c for c in cts if contains(c, lab)), None)
        if match is None:
            orphans.append(lab)
        else:
            per_ct[id(match)].append(lab)

    out_dir = Path(a.out).resolve().parent
    rel = lambda p: str(p.relative_to(out_dir)) if p.is_relative_to(out_dir) else str(p)  # noqa: E731
    cases, notes = {}, list(dup_notes)
    shared = {}  # folders holding more than one labeled CT: name those cases after their label's folder
    for ct in cts:
        if per_ct[id(ct)]:
            shared[ct["path"].parent] = shared.get(ct["path"].parent, 0) + 1
    for ct in cts:
        labs = sorted(per_ct[id(ct)], key=lambda l: -priority(l, root))
        if not labs:
            notes.append(f"no label for CT {ct['path'].relative_to(root)}: skipped")
            continue
        if len(labs) > 1 and priority(labs[0], root) == priority(labs[1], root):
            winner = more_complete(ct, labs[0], labs[1])
            if winner is not None:
                labs = [winner] + [l for l in labs if l is not winner]
        if len(labs) > 1 and priority(labs[0], root) == priority(labs[1], root) and not labs[0].get("won"):
            notes.append(f"{ct['path'].relative_to(root)} has several labels of equal priority: skipped "
                         f"({', '.join(str(l['path'].relative_to(root)) for l in labs)})")
            continue
        lab = labs[0]
        parent = ct["path"].parent
        if parent == root or parent.name.startswith("_drive_"):  # loose file: name the case after the file
            cid = case_id(re.sub(r"(_volume|_image|_ct)?\.(nii(\.gz)?|nrrd|nhdr|mha|mhd)$", "", ct["path"].name, flags=re.I))
        else:
            cid = case_id(ct["path"].relative_to(root).parts[0])
            lab_dir = lab["path"].relative_to(root).parts[0]
            if shared.get(parent, 0) > 1 and lab_dir != ct["path"].relative_to(root).parts[0] \
                    and lab["path"].parent != root and not lab_dir.startswith("_drive_"):
                cid = case_id(lab_dir)
                notes.append(f"{cid}: its CT {ct['path'].relative_to(root)} sits in another case's folder "
                             f"(matched by geometry to {lab['path'].relative_to(root)})")
        while cid in cases:
            cid += "b"
        cases[cid] = dict(image=rel(ct["path"]), label=rel(lab["path"]))
        print(f"{cid:8s} CT {ct['path'].relative_to(root)}  |  label {lab['path'].relative_to(root)} ({lab['ml']:.1f} mL)")
        for other in labs[1:]:
            notes.append(f"{cid}: using {lab['path'].relative_to(root)} instead of {other['path'].relative_to(root)}")
    for lab in orphans:
        notes.append(f"label with no matching CT (upload its CT): {lab['path'].relative_to(root)}")

    Path(a.out).write_text(json.dumps(cases, indent=2))
    print(f"\n{len(cases)} cases -> {a.out}")
    for n in notes:
        print("  !", n)


if __name__ == "__main__":
    main()
