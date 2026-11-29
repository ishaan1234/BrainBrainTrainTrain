import numpy as np


def scores(pred, label) -> dict:
    """Dice, precision and recall of two binary volumes."""
    pred = np.asarray(pred, bool)
    label = np.asarray(label, bool)
    tp = int(np.count_nonzero(pred & label))
    p, g = int(pred.sum()), int(label.sum())
    return dict(dice=2 * tp / (p + g) if p + g else 1.0, precision=tp / p if p else 0.0,
                recall=tp / g if g else 1.0, predicted_voxels=p, ground_truth_voxels=g)


def topology_scores(pred, label, spacing: float, thin_radius_mm: float = 0.75) -> dict:
    """Vessel-topology metrics on an isotropic grid (the ones in the Gator loss study):
    cldice            centreline Dice (hard skeletons)
    broken_pieces     |#components(pred) - #components(label)|, 26-connectivity (Betti-0 error)
    stray_fragments   predicted components touching no labelled vessel
    thin_recall       share of the label centreline in vessels thinner than `thin_radius_mm` covered by pred
    """
    from scipy import ndimage
    from skimage.morphology import skeletonize

    pred = np.asarray(pred, bool)
    label = np.asarray(label, bool)
    s26 = np.ones((3, 3, 3))
    sp, sl = skeletonize(pred) > 0, skeletonize(label) > 0
    tprec = (sp & label).sum() / max(sp.sum(), 1)
    tsens = (sl & pred).sum() / max(sl.sum(), 1)
    cldice = 2 * tprec * tsens / (tprec + tsens) if tprec + tsens else 0.0
    lab_p, n_p = ndimage.label(pred, s26)
    _, n_l = ndimage.label(label, s26)
    touching = np.unique(lab_p[label & pred])
    stray = n_p - int(np.count_nonzero(touching))
    radius = ndimage.distance_transform_edt(label) * spacing
    thin = sl & (radius < thin_radius_mm)
    thin_recall = (thin & pred).sum() / thin.sum() if thin.any() else float("nan")
    return dict(cldice=float(cldice), broken_pieces=abs(n_p - n_l), stray_fragments=int(stray),
                thin_recall=float(thin_recall), components_pred=int(n_p), components_label=int(n_l))
