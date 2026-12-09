import numpy as np, time, tempfile, sys
sys.path.insert(0, '.')
import surfedit_core as sc
from nibabel.freesurfer import read_geometry
d = sys.argv[1].rstrip('/') + '/' if len(sys.argv) > 1 else 'real/'
vol = sc.Volume(d + 'T1.mgz')
S = [sc.Surface(d + n, vol) for n in ('lh.white', 'lh.pial.T1')]
sess = sc.EditSession(vol, S, radius=6.0)
rng = np.random.default_rng(42)
for mode in ("ambient", "geodesic", "vertex"):
    sess.mode = mode
    stats = dict(land=[], new=[], pre=[], moved=[], t_move=[], t_check=[])
    n = 0
    while n < 30:
        axis = int(rng.integers(3)); si = int(rng.integers(2))
        lo, hi = np.percentile(sess.vox[si][:, axis], [15, 85]); sl = float(np.round(rng.uniform(lo, hi)))
        sec = sess.sections(axis, sl)[si]
        if len(sec.face) < 50: continue
        k = int(rng.integers(len(sec.face))); c = (sec.P1[k] + sec.P2[k]) / 2
        pk = sess.pick(axis, sl, c, 0.3)
        if pk is None or pk.surf != si: continue
        D = rng.normal(size=3); D[axis] = 0; D = rng.uniform(1.0, 3.0) * D / np.linalg.norm(D)
        sess.begin_drag(pk)
        for f in np.linspace(.2, 1, 5):
            t = time.perf_counter(); sess.update_drag(pk.point_vox + f * D); sess.sections(axis, sl)
            stats['t_move'].append(time.perf_counter() - t)
        sess.end_drag()
        land = vol.ras_to_vox(pk.bary @ S[si].ras[pk.verts])
        stats['land'].append(np.linalg.norm(land - pk.point_vox - D) if mode != "vertex" else 0)
        t = time.perf_counter(); h = sess.check(last_only=True); stats['t_check'].append(time.perf_counter() - t)
        stats['new'].append(len(h)); stats['pre'].append(sess.last_preexisting)
        stats['moved'].append(sum(len(x[0]) for x in sess.undo_stack[-1].values()))
        sess.undo(); n += 1
    assert all(np.allclose(s.ras, s.ras0) for s in S)
    nz = sum(1 for x in stats['new'] if x)
    print(f"{mode:8s}: 30 random 1-3 mm drags | landing err max {max(stats['land']):.3f} vox | "
          f"verts moved median {int(np.median(stats['moved']))} | edits with new crossings {nz}/30 "
          f"(max {max(stats['new'])}) | per move median {np.median(stats['t_move'])*1e3:.0f} ms | "
          f"check median {np.median(stats['t_check'])*1e3:.0f} ms")

# edit right next to the pre-existing crossings
spot = np.array([-28.5, -48.6, -15.2])
sess.mode = "ambient"
v = vol.ras_to_vox(spot); axis = 1; sl = float(np.round(v[axis]))
sec = sess.sections(axis, sl)[1]; mid = (sec.P1 + sec.P2) / 2
k = np.argmin(np.linalg.norm(mid - v, axis=1)); pk = sess.pick(axis, sl, mid[k], 0.3)
D = np.zeros(3); D[0] = 1.5
sess.begin_drag(pk); sess.update_drag(pk.point_vox + D); sess.end_drag()
h = sess.check(last_only=True)
print(f"ambient edit {np.linalg.norm(vol.vox_to_ras(mid[k]) - spot):.1f} mm from the pre-existing crossings: "
      f"{len(h)} new, of which {sess.last_near_tangle} at the pre-existing tangle; {sess.last_preexisting} pre-existing")
assert sess.last_preexisting > 0 and sess.last_near_tangle > 0

# save round trip
with tempfile.TemporaryDirectory() as td:
    out = sess.save(td)
    for s, fn in zip(S, out[:2]):
        c0, f0, m0 = read_geometry(s.path, read_metadata=True)
        c1, f1, m1 = read_geometry(fn, read_metadata=True)
        assert np.array_equal(f0, f1) and c0.shape == c1.shape and np.allclose(m0['cras'], m1['cras'])
        print(f"saved {fn.name}: faces identical, {int((np.linalg.norm(c1 - c0, axis=1) > 1e-4).sum())} vertices changed, volume_info kept; "
              f"unchanged vertices identical: {np.allclose(c0[np.linalg.norm(c1-c0,axis=1)<=1e-4], c1[np.linalg.norm(c1-c0,axis=1)<=1e-4])}")
print("REAL-DATA TESTS PASSED")
