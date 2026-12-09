"""Make a synthetic test case: a folded 'cortex' T1 plus paired white and pial surfaces.

Writes, into OUTDIR:
  T1.mgz    256^3, 1 mm, conformed (LIA) orientation, non-zero c_ras
  lh.white  FreeSurfer surface (tkRAS, with volume_info / cras)
  lh.pial   FreeSurfer surface, SAME mesh as lh.white (vertex i <-> vertex i)

Both surfaces are radial graphs over one icosphere mesh (163,842 vertices, as
fsaverage): vertex i of each lies on the same ray from the centre, at radius
r_white(u) and r_pial(u) > r_white(u). Each surface is star-shaped, so neither
self-intersects and they cannot cross each other. The white has deep, steep
sulcal grooves; the pial has narrower grooves, leaving pial banks ~3 mm apart.
Links run along the rays, so they tilt on sulcal walls, as in FreeSurfer.

Usage:  python make_synthetic.py OUTDIR
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer import write_geometry
from scipy.ndimage import gaussian_filter

N = 256
C_RAS = np.array([3.0, -12.0, 8.0])
R0, AMP, THICK = 50.0, 4.0, 2.5          # mm
N_SULCI, DEPTH = 5, 12.0                  # number of grooves, white groove depth (mm)
HW_WHITE, HW_PIAL = 4.0, 1.6              # groove half widths (mm) at radius R0
ICO_LEVEL = 7


def conformed_affine():
    """FreeSurfer conformed vox2ras (LIA), with centre shifted by C_RAS."""
    a = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    a[:3, 3] = C_RAS - a[:3, :3] @ np.array([N / 2] * 3)
    return a


def _dirs(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _gentle(u):
    return AMP * sum(np.cos(5.0 * (u @ d) + i) for i, d in enumerate(_dirs(5, 7))) / 3.0


def _grooves(u, half_width):
    s = half_width / R0
    g = sum(1.0 / (1.0 + ((u @ n) / s) ** 8) for n in _dirs(N_SULCI, 11))
    return np.minimum(g, 1.0)


def r_white(u):
    return R0 + _gentle(u) - DEPTH * _grooves(u, HW_WHITE)


def r_pial(u):
    rp = R0 + THICK + _gentle(u) - 0.9 * DEPTH * _grooves(u, HW_PIAL)
    return np.maximum(rp, r_white(u) + 0.5)


def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(level):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.ravel()
        mid = v[ue].mean(1)
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        m = inv.reshape(3, -1).T + len(v)
        a, b, c = f.T
        ab, bc, ca = m.T
        v = np.vstack([v, mid])
        f = np.vstack([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return v, f


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    aff = conformed_affine()
    tkr = aff.copy()
    tkr[:3, 3] -= C_RAS  # tkRAS = scanner - c_ras

    # T1: classify each voxel by its radius along its own ray
    ijk = np.indices((N, N, N)).reshape(3, -1).T.astype(np.float32)
    ras = ijk @ aff[:3, :3].T + aff[:3, 3] - C_RAS
    r = np.linalg.norm(ras, axis=1) + 1e-9
    u = ras / r[:, None]
    rw, rp = r_white(u), r_pial(u)
    t1 = np.where(r < rw, 110.0, np.where(r < rp, 70.0, np.where(r < rp + 8, 30.0, 0.0)))
    t1 = t1.reshape(N, N, N)
    t1 = gaussian_filter(t1, 0.8) + np.random.default_rng(0).normal(0, 3, t1.shape)
    t1 = np.clip(t1, 0, 255).astype(np.uint8)
    nib.save(nib.MGHImage(t1, aff), out / "T1.mgz")

    vinfo = {
        "head": np.array([2, 0, 20], dtype=np.int32),
        "valid": "1  # volume info valid",
        "filename": str(out / "T1.mgz"),
        "volume": np.array([N, N, N]),
        "voxelsize": np.array([1.0, 1.0, 1.0]),
        "xras": aff[:3, 0].copy(),
        "yras": aff[:3, 1].copy(),
        "zras": aff[:3, 2].copy(),
        "cras": C_RAS.copy(),
    }
    sph, f = icosphere(ICO_LEVEL)
    # surfaces in scanner RAS relative to c_ras, written as tkRAS
    for name, rad in (("lh.white", r_white(sph)), ("lh.pial", r_pial(sph))):
        verts = sph * rad[:, None]
        write_geometry(str(out / name), verts.astype(np.float32), f.astype(np.int32),
                       volume_info=vinfo)
        print(f"{name}: {len(verts)} vertices, {len(f)} faces")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
