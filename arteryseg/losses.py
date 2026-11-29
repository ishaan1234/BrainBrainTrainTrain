"""Training losses.

og:     batch soft Dice + BCE (the original recipe; DynUNet deep-supervision heads weighted 1, 1/2, 1/4, 1/8).
harsha: "Gator DICOM - Final Training Loss" (26 Nov 2026):
        0.5 CE + 0.25 Dice + 0.25 clDice + 0.5 Skeleton Recall, all in float32, on the full-resolution
        output. Lower-resolution deep-supervision heads keep plain Dice + CE, as that document advises.
"""
import numpy as np
import torch
import torch.nn.functional as F

W_CE, W_DICE, W_CLDICE, W_SKELREC = 0.5, 0.25, 0.25, 0.5
SKEL_ITERS = 10       # K, soft-skeleton depth (same for prediction and label)
DICE_EPS = 1e-5       # batch-level Dice smoothing
TOPO_SMOOTH = 1.0     # clDice / Skeleton Recall smoothing
TUBE_RADIUS = 2       # Skeleton Recall tube: city-block radius around the hard skeleton


# ----------------------------------------------------------------------------- original loss
def seg_loss(z: torch.Tensor, y: torch.Tensor):
    """Batch soft Dice + BCE. Returns (loss, dice_loss)."""
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y).sum() + DICE_EPS) / (p.sum() + y.sum() + DICE_EPS)
    return dice + F.binary_cross_entropy_with_logits(z, y), dice


def _ds_weights(n: int, device) -> torch.Tensor:
    w = torch.tensor([0.5 ** i for i in range(n)], device=device)
    return w / w.sum()


def deep_supervision_loss(z: torch.Tensor, y: torch.Tensor):
    """DynUNet training output (B, heads, C, D, H, W). Returns (loss, full-res dice_loss)."""
    w = _ds_weights(z.shape[1], z.device)
    parts = [seg_loss(z[:, i], y) for i in range(z.shape[1])]
    return sum(wi * p[0] for wi, p in zip(w, parts)), parts[0][1]


# ----------------------------------------------------------------------------- soft skeleton
def _erode(x):
    """Minimum of three 1-D length-3 minimum filters (one per axis)."""
    return torch.minimum(torch.minimum(-F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0)),
                                       -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))),
                         -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1)))


def _dilate(x):
    return F.max_pool3d(x, 3, 1, 1)


def _open(x):
    return _dilate(_erode(x))


def soft_skeleton(x: torch.Tensor, iters: int = SKEL_ITERS) -> torch.Tensor:
    s = F.relu(x - _open(x))
    for _ in range(iters):
        x = _erode(x)
        delta = F.relu(x - _open(x))
        s = s + F.relu(delta - s * delta)
    return s


# ----------------------------------------------------------------------------- Skeleton Recall target
def skeleton_tube(label: np.ndarray, radius: int = TUBE_RADIUS) -> np.ndarray:
    """(skeletonize(y) dilated by the 6-connected cross `radius` times) cut to y, as uint8.
    Skeletonizes only the label's bounding box, which gives the same result much faster."""
    from scipy import ndimage
    from skimage.morphology import skeletonize

    y = np.asarray(label) > 0
    tube = np.zeros(y.shape, np.uint8)
    if not y.any():
        return tube
    nz = np.argwhere(y)
    lo, hi = np.maximum(nz.min(0) - radius, 0), np.minimum(nz.max(0) + 1 + radius, y.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = y[box]
    sk = skeletonize(sub)  # 3-D input -> Lee's method
    cross = ndimage.generate_binary_structure(3, 1)
    tube[box] = ndimage.binary_dilation(sk > 0, cross, iterations=radius) & sub
    return tube


# ----------------------------------------------------------------------------- harsha loss
def gator_final_loss(z: torch.Tensor, y: torch.Tensor, tube: torch.Tensor):
    """z: (B,1,D,H,W) logits; y, tube: (B,1,D,H,W) in {0,1}. Returns (loss, parts dict)."""
    z, y, tube = z.float(), y.float(), tube.float()
    p = torch.sigmoid(z)
    ce = F.binary_cross_entropy_with_logits(z, y)
    dice = 1 - (2 * (p * y).sum() + DICE_EPS) / (p.sum() + y.sum() + DICE_EPS)
    sp = soft_skeleton(p)
    with torch.no_grad():
        sy = soft_skeleton(y)
    tprec = ((sp * y).sum() + TOPO_SMOOTH) / (sp.sum() + TOPO_SMOOTH)
    tsens = ((sy * p).sum() + TOPO_SMOOTH) / (sy.sum() + TOPO_SMOOTH)
    cldice = 1 - 2 * tprec * tsens / (tprec + tsens)
    dims = tuple(range(1, z.dim()))
    skelrec = 1 - (((p * tube).sum(dims) + TOPO_SMOOTH) / (tube.sum(dims) + TOPO_SMOOTH)).mean()
    loss = W_CE * ce + W_DICE * dice + W_CLDICE * cldice + W_SKELREC * skelrec
    return loss, dict(ce=ce, dice=dice, cldice=cldice, skelrec=skelrec)


def harsha_loss(z: torch.Tensor, y: torch.Tensor, tube: torch.Tensor):
    """Gator final loss on the full-resolution head; Dice + CE on any lower deep-supervision heads,
    with the same head weights as the original recipe. Returns (loss, full-res dice_loss)."""
    if z.dim() == 5:
        loss, parts = gator_final_loss(z, y, tube)
        return loss, parts["dice"]
    w = _ds_weights(z.shape[1], z.device)
    loss, parts = gator_final_loss(z[:, 0], y, tube)
    total = w[0] * loss + sum(w[i] * seg_loss(z[:, i], y)[0] for i in range(1, z.shape[1]))
    return total, parts["dice"]


LOSSES = ("og", "harsha")
