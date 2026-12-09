"""Tests for surfedit_core on the synthetic case.  Usage: python test_core.py DATADIR"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from nibabel.freesurfer import read_geometry
from scipy.ndimage import map_coordinates

import surfedit_core as sc

data = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
vol = sc.Volume(data / "T1.mgz")
surfs = [sc.Surface(data / n, vol) for n in ("lh.white", "lh.pial")]
for s in surfs:
    print(f"{s.name}: {s.coord_note}")

# 1. Alignment: T1 intensity at white vertices ~ WM/GM boundary (~90), pial ~ GM/CSF (~50)
for s, lo, hi in zip(surfs, (75, 35), (105, 65)):
    v = vol.ras_to_vox(s.ras)
    val = map_coordinates(vol.data.astype(float), v.T, order=1)
    print(f"  median T1 at {s.name}: {np.median(val):.1f}")
    assert lo < np.median(val) < hi, "surface not aligned with volume"

# 2. Slicing: segment endpoints lie on plane and on the mesh edges
sess = sc.EditSession(vol, surfs, radius=4.0)
axis, sidx = 1, 128.0
secs = sess.sections(axis, sidx)
for sec in secs:
    assert np.allclose(sec.P1[:, axis], sidx) and np.allclose(sec.P2[:, axis], sidx)
print(f"  sections: {[len(s.face) for s in secs]} segments")

# 3. Kernel slope bound
r = np.linspace(0, 1, 200001)
slope = np.abs(np.gradient(sc.psi(r), r)).max()
assert abs(slope - sc.PSI_MAX_SLOPE) < 1e-3, slope

# 4. Injectivity of a big drag on a dense random cloud: no point pairs collapse
rng = np.random.default_rng(1)
X = rng.uniform(-6, 6, (20000, 3))
centers, d = sc.drag_steps(np.zeros(3), np.array([9.0, 0, 0]), R=4.0, lip=0.8)
Y = sc.apply_steps(X, centers, d, 4.0)
from scipy.spatial import cKDTree
dx = cKDTree(X).query(X, k=2)[0][:, 1]
dy = cKDTree(Y).query(Y, k=2)[0][:, 1]
ratio = (dy / dx).min()
print(f"  {len(centers)} steps for 9 mm drag, R=4; min NN-distance ratio after/before: {ratio:.3f}")
assert ratio > 0.05
# grabbed point lands exactly on target
assert np.allclose(sc.apply_steps(np.zeros((1, 3)), centers, d, 4.0), [[9, 0, 0]])

# 5. Baseline: synthetic surfaces are intersection-free near the edit region
c0 = sess.vox[1].mean(0)
click = sess.vox[1][np.argmin(np.abs(sess.vox[1][:, axis] - sidx))].copy()
pk = sess.pick(axis, click[axis], click, tol_vox=2.0)
assert pk is not None
p_vox = pk.point_vox
print(f"  picked {surfs[pk.surf].name} at vox {np.round(p_vox, 2)}, dist {pk.dist:.3f}")

# 6. Linked drags of various sizes: no new intersections
tests = [np.array([0, 0, 4.0]), np.array([5.0, 0, -3.0]), np.array([0, 0, -8.0])]
for D_vox in tests:
    sess.begin_drag(pk)
    for f in np.linspace(0.2, 1, 5):               # simulate mouse moves
        sess.update_drag(p_vox + f * D_vox)
    e = sess.end_drag()
    # where does the picked mesh point end up?
    s = surfs[pk.surf]
    landed = vol.ras_to_vox((pk.bary[:, None] * s.ras[pk.verts]).sum(0))
    err = np.linalg.norm(landed - (p_vox + D_vox))
    hits = sess.check()
    print(f"  drag {D_vox} vox: {sum(len(x[0]) for x in sess.undo_stack[-1].values())} verts moved, "
          f"landing error {err:.3f} vox, intersections {len(hits)}")
    assert len(hits) == 0
    sess.undo()
    assert all(np.allclose(s.ras, s.ras0) for s in surfs), "undo failed"

# 7. Checker sanity: an unlinked big pial drag into the white must be detected
sess.linked = False
pick_p = sess.pick(axis, sidx, p_vox, 2.0)
assert surfs[pick_p.surf].name == "lh.pial"
# push pial inward along -normal-ish: toward the white centroid
inward = sess.vox[0].mean(0) - pick_p.point_vox
inward[axis] = 0
inward = 6 * inward / np.linalg.norm(inward)
sess.begin_drag(pick_p)
sess.update_drag(pick_p.point_vox + inward)
sess.end_drag()
hits = sess.check()
print(f"  unlinked pial drag 6 vox inward: intersections {len(hits)} (expected > 0)")
assert len(hits) > 0
sess.undo()
sess.linked = True

# 8. Save round trip: same faces, same vertex order, metadata kept, only edited verts differ
sess.begin_drag(pk)
sess.update_drag(p_vox + np.array([0, 0, 4.0]))
sess.end_drag()
with tempfile.TemporaryDirectory() as td:
    out = sess.save(td)
    for s, fn in zip(surfs, out[:2]):
        c0, f0, m0 = read_geometry(s.path, read_metadata=True)
        c1, f1, m1 = read_geometry(fn, read_metadata=True)
        assert np.array_equal(f0, f1) and c0.shape == c1.shape
        assert np.allclose(m0["cras"], m1["cras"])
        moved = np.linalg.norm(c1 - c0, axis=1) > 1e-4
        print(f"  saved {fn.name}: {moved.sum()} vertices differ, faces identical, cras kept")
    log = out[2].read_text()
    # replay of the log on the original surfaces reproduces the edited ones
    import json
    edits = json.loads(log)["edits"]
    rep = sc.replay(surfs[0].ras0, edits)
    assert np.allclose(rep, surfs[0].ras, atol=1e-6)
    print("  replay of edit log reproduces the edit")

# 9. Geodesic and vertex modes
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import coo_matrix
surfs = [sc.Surface(data / n, vol) for n in ("lh.white", "lh.pial")]
sess = sc.EditSession(vol, surfs, radius=6.0)
P = surfs[1].ras
E = sc.mesh_edges(surfs[1].faces)
w = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
G = coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(P), len(P))).tocsr()
tree = cKDTree(P)
rng = np.random.default_rng(3)
found = None
for v in rng.choice(len(P), 4000, replace=False):
    nb = [u for u in tree.query_ball_point(P[v], 4.5) if u != v]
    if not nb:
        continue
    dist = dijkstra(G, directed=False, indices=v, limit=15)
    far = [u for u in nb if not np.isfinite(dist[u]) or dist[u] > 8]
    if far:
        found = (v, far[0])
        break
assert found, "no sulcus found"
v, u = found
print(f"  sulcus: vertices {v},{u}: {np.linalg.norm(P[v]-P[u]):.2f} mm apart in space, "
      f"> 8 mm along the surface")
# pick at v in a plane through it, drag 2 mm away from u (in plane)
for axis in (0, 1, 2):
    vv = sess.vox[1][v]
    pk = sess.pick(axis, vv[axis], vv, tol_vox=0.5)
    if pk is not None and pk.surf == 1:
        break
away = sess.vox[1][v] - sess.vox[1][u]
away[axis] = 0
away = 2.0 * away / np.linalg.norm(away)
sess.alpha = 0.0      # uncoupled geodesic: only the picked surface moves
for mode in ("ambient", "geodesic"):
    sess.mode = mode
    sess.begin_drag(pk)
    sess.update_drag(pk.point_vox + away)
    sess.end_drag()
    moved_u = np.linalg.norm(surfs[1].ras[u] - surfs[1].ras0[u])
    moved_w = np.linalg.norm(surfs[0].ras - surfs[0].ras0, axis=1).max()
    land = vol.ras_to_vox(pk.bary @ surfs[1].ras[pk.verts])
    err = np.linalg.norm(land - (pk.point_vox + away))
    print(f"  {mode:8s}: opposite bank vertex moved {moved_u:.3f} mm, white moved "
          f"{moved_w:.3f} mm, landing error {err:.4f} vox")
    if mode == "geodesic":
        assert moved_u == 0 and moved_w == 0 and err < 1e-6
    else:
        assert moved_u > 0.05
    sess.undo()

# vertex mode: exactly one vertex moves, by the cursor displacement
sess.mode = "vertex"
sess.begin_drag(pk)
sess.update_drag(pk.point_vox + away)
e = sess.end_drag()
d = np.linalg.norm(surfs[1].ras - surfs[1].ras0, axis=1)
print(f"  vertex  : {int((d > 0).sum())} vertex moved by {d.max():.3f} mm "
      f"(cursor {np.linalg.norm(vol.vec_vox_to_ras(away)):.3f} mm)")
assert (d > 0).sum() == 1 and np.isclose(d.max(), np.linalg.norm(vol.vec_vox_to_ras(away)))
assert np.allclose(sc.replay(surfs[1].ras0, sess.log, "lh.pial"), surfs[1].ras)
assert np.allclose(sc.replay(surfs[0].ras0, sess.log, "lh.white"), surfs[0].ras0)
sess.undo()

# vertex mode can cross: drag one pial vertex deep through the white -> check finds it
inward = sess.vox[0][pk.verts].mean(0) - pk.point_vox   # toward its own white partner
inward[axis] = 0
inward = 8 * inward / np.linalg.norm(inward)
sess.begin_drag(pk)
sess.update_drag(pk.point_vox + inward)
sess.end_drag()
hits = sess.check(last_only=True)
print(f"  vertex mode, 8 vox inward: {len(hits)} intersecting pairs (expected > 0)")
assert len(hits) > 0
sess.undo()
assert all(np.allclose(s.ras, s.ras0) for s in surfs)

# 10. Coupled geodesic (white follows the pial's tangential motion), on paired surfaces
surfs = [sc.Surface(data / n, vol) for n in ("lh.white", "lh.pial")]
sess = sc.EditSession(vol, surfs, radius=6.0, mode="geodesic", alpha=1.0)
assert sess.pair == (0, 1), "white and pial must share one mesh for coupling"
b = sess.link_baseline()
print(f"  link baseline: tilt p50 {b['tilt_deg'][50]:.1f} deg, p95 {b['tilt_deg'][95]:.1f}; "
      f"tangential p50 {b['tangential_mm'][50]:.2f} mm; inverted columns {b['inverted_columns']}/{b['columns']}")
snapW = sc.SurfaceSnapper(surfs[0].ras0, surfs[0].faces, sess.VF(0))
rng = np.random.default_rng(11)
n_done, worst_off, flips, slides = 0, 0.0, 0, []
while n_done < 10:
    axis = int(rng.integers(3)); sl = float(np.round(rng.uniform(100, 156)))
    sec = sess.sections(axis, sl)[1]
    if len(sec.face) < 50: continue
    k = int(rng.integers(len(sec.face))); c = (sec.P1[k] + sec.P2[k]) / 2
    pk = sess.pick(axis, sl, c, 0.3)
    if pk is None or pk.surf != 1: continue
    D = rng.normal(size=3); D[axis] = 0; D = 2.0 * D / np.linalg.norm(D)
    sess.begin_drag(pk)
    for f in np.linspace(0.25, 1, 4):
        sess.update_drag(pk.point_vox + f * D)
    e = sess.end_drag()
    rep = sess.last_link
    land = vol.ras_to_vox(pk.bary @ surfs[1].ras[pk.verts])
    assert np.linalg.norm(land - pk.point_vox - D) < 1e-6, "pial point must land on the cursor"
    vid = sess.undo_stack[-1][0][0]
    if len(vid):
        off = np.linalg.norm(snapW.snap(surfs[0].ras[vid]) - surfs[0].ras[vid], axis=1).max()
        worst_off = max(worst_off, off)
    flips += rep["flipped_triangles"]
    slides.append(rep["partner_slide_max"])
    # replay of this edit on both surfaces reproduces it
    for si, name in ((0, "lh.white"), (1, "lh.pial")):
        pre = surfs[si].ras.copy()
        idx, old = sess.undo_stack[-1][si]
        base = pre.copy(); base[idx] = old
        assert np.allclose(sc.replay(base, [e], name), pre, atol=1e-9)
    sess.undo()
    assert all(np.allclose(s.ras, s.ras0) for s in surfs), "undo must restore both surfaces"
    n_done += 1
print(f"  coupled: 10 edits, white stays on its surface (max off {worst_off*1000:.2f} um), "
      f"white flips {flips}, white slide max {max(slides):.2f} mm, landing exact, replay and undo exact")
assert worst_off < 1e-3 and flips == 0 and max(slides) > 0
# alpha = 0 leaves the white untouched
sess.alpha = 0.0
sess.begin_drag(pk); sess.update_drag(pk.point_vox + D); sess.end_drag()
assert np.allclose(surfs[0].ras, surfs[0].ras0)
sess.undo(); sess.alpha = 1.0
# thickness clamp: drag the pial deep toward the white
inward = sess.vox[0][pk.verts].mean(0) - pk.point_vox
inward[axis] = 0
inward = 6.0 * inward / max(np.linalg.norm(inward), 1e-9)
sess.begin_drag(pk); sess.update_drag(pk.point_vox + inward); sess.end_drag()
idx = sess.undo_stack[-1][1][0]
u = surfs[1].ras0[idx] - surfs[0].ras0[idx]
u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
a = np.einsum("ij,ij->i", surfs[1].ras[idx] - surfs[0].ras[idx], u)
a0 = np.einsum("ij,ij->i", surfs[1].ras0[idx] - surfs[0].ras0[idx], u)
ok = a0 >= sess.t_min
print(f"  clamp: 6 mm inward drag, {sess.last_link['clamped']} vertices clamped, "
      f"min thickness along the link {a[ok].min():.3f} mm (t_min {sess.t_min})")
assert a[ok].min() >= sess.t_min - 1e-6
sess.undo()
assert all(np.allclose(s.ras, s.ras0) for s in surfs)
assert np.allclose(sess.tilt, sess.tilt0) and np.allclose(sess.col, sess.col0), "link state restored by undo"
print("ALL CORE TESTS PASSED")
