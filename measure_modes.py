"""Measure how each edit mode affects the white-pial link, on a real subject.

    python measure_modes.py SUBJDIR [WHITE PIAL] [--n 30] [--radius 6]

SUBJDIR holds T1.mgz and the two surfaces (default lh.white, lh.pial.T1).
For the same random pial edits (two kinds: random in-plane direction, and
along the pial normal = thickness-like), reports per mode:
  link deviation  angle between each edited vertex's link and the ORIGINAL
                  link field at its (possibly slid) white location
  flips           white triangles that flipped
  inv. cols       columns that became inverted
  slide           largest white slide (mm)
  crossings       edits that created new intersections
"""
import argparse
import time

import numpy as np

import surfedit_core as sc

ap = argparse.ArgumentParser()
ap.add_argument("subjdir")
ap.add_argument("white", nargs="?", default="lh.white")
ap.add_argument("pial", nargs="?", default="lh.pial.T1")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--radius", type=float, default=6.0)
a = ap.parse_args()

d = a.subjdir.rstrip("/") + "/"
vol = sc.Volume(d + "T1.mgz")
S = [sc.Surface(d + a.white, vol), sc.Surface(d + a.pial, vol)]
s = sc.EditSession(vol, S, radius=a.radius)
assert s.pair == (0, 1), "white and pial must share one mesh"
iw, ip = s.pair
F = S[iw].faces
W0, P0 = S[iw].ras0.copy(), S[ip].ras0.copy()
locW = sc.SurfaceSnapper(W0, F, s.VF(iw))
n_w = sc.vertex_normals(W0, F, s.VF(iw), sign=s.nsign[iw])
n_p = sc.vertex_normals(P0, F, s.VF(ip), sign=s.nsign[ip])
b = s.link_baseline()
print(f"baseline ({b['vertices']} vertices with a link): tilt p50 {b['tilt_deg'][50]:.1f}, "
      f"p95 {b['tilt_deg'][95]:.1f} deg; tangential offset p50 {b['tangential_mm'][50]:.2f}, "
      f"p95 {b['tangential_mm'][95]:.2f} mm; inverted columns {b['inverted_columns']}/{b['columns']}")


def deviation(idx):
    W, P = S[iw].ras, S[ip].ras
    f, bary = locW.locate(W[idx], n_w[idx])
    L0 = np.einsum("ij,ijk->ik", bary, P0[F[f]] - W0[F[f]])
    L = P[idx] - W[idx]
    ok = np.linalg.norm(L0, axis=1) > sc.ACTIVE_MM
    c = np.einsum("ij,ij->i", sc._unit(L[ok]), sc._unit(L0[ok]))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


rng = np.random.default_rng(2026)
picks = []
while len(picks) < a.n:
    axis = int(rng.integers(3))
    lo, hi = np.percentile(s.vox[ip][:, axis], [15, 85])
    sl = float(np.round(rng.uniform(lo, hi)))
    sec = s.sections(axis, sl)[ip]
    if len(sec.face) < 50:
        continue
    k = int(rng.integers(len(sec.face)))
    pk = s.pick(axis, sl, (sec.P1[k] + sec.P2[k]) / 2, 0.3)
    if pk is None or pk.surf != ip or not s.active[pk.verts].all():
        continue
    mag = rng.uniform(1.0, 3.0)
    Dr = rng.normal(size=3); Dr[axis] = 0; Dr = mag * Dr / np.linalg.norm(Dr)
    nrm = vol.ras_to_vox(P0[pk.verts].mean(0) + n_p[pk.verts].mean(0)) - vol.ras_to_vox(P0[pk.verts].mean(0))
    nrm[axis] = 0
    Dn = (mag if rng.random() < 0.5 else -mag) * nrm / max(np.linalg.norm(nrm), 1e-9)
    picks.append((pk, Dr, Dn))

modes = [("ambient", "ambient", None), ("geodesic a=0", "geodesic", 0.0),
         ("geodesic a=0.5", "geodesic", 0.5), ("geodesic a=1", "geodesic", 1.0),
         ("vertex", "vertex", None)]
rows = []
for kind, col in (("random direction", 1), ("along pial normal", 2)):
    for label, mode, alpha in modes:
        s.mode = mode
        if alpha is not None:
            s.alpha = alpha
        devs, flips, inv, slide, cross, tms = [], 0, 0, [], 0, []
        for p in picks:
            pk, D = p[0], p[col]
            t = time.perf_counter()
            s.begin_drag(pk)
            for f in np.linspace(0.25, 1, 4):
                s.update_drag(pk.point_vox + f * D)
            s.end_drag()
            tms.append(time.perf_counter() - t)
            rec = s.undo_stack[-1]
            idx = np.unique(np.concatenate([rec[i][0] for i in rec if i in s.pair]))
            devs.append(deviation(idx))
            lk = s.last_link
            inv += lk["new_inverted_columns"]
            if "flipped_triangles" in lk:
                flips += lk["flipped_triangles"]
                slide.append(lk["partner_slide_max"])
            cross += int(len(s.check(last_only=True)) > 0)
            s.undo()
        assert all(np.allclose(x.ras, x.ras0) for x in S)
        dv = np.concatenate(devs)
        rows.append((kind, label, np.median(dv), np.percentile(dv, 95), dv.max(), flips, inv,
                     max(slide) if slide else 0.0, cross, np.median(tms)))
        print(f"{kind:18s} {label:15s} deviation p50 {rows[-1][2]:5.1f} p95 {rows[-1][3]:5.1f} "
              f"max {rows[-1][4]:6.1f} deg | flips {flips:3d} | inv. cols {inv:4d} | "
              f"white slide {rows[-1][7]:.2f} mm | crossings {cross}/{a.n} | {rows[-1][9]*1000:.0f} ms/edit")

print("\n| Edit kind | Mode | Link deviation p50 / p95 / max (deg) | White flips | New inverted columns | Max white slide (mm) | Edits with new crossings |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]:.1f} / {r[3]:.1f} / {r[4]:.0f} | {r[5]} | {r[6]} | {r[7]:.2f} | {r[8]}/{a.n} |")
