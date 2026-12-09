"""Headless GUI test: real Qt mouse/key events on the napari canvas.

Run under a virtual display:  xvfb-run -a python test_gui.py DATADIR OUTDIR
"""
import sys
import time
from pathlib import Path

import numpy as np
import napari
from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication
from imageio.v3 import imwrite

from surfedit_core import EditSession, Surface, Volume
from surfedit_napari import SurfEditor, make_controls

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
vol = Volume(data / "T1.mgz")
surfs = [Surface(data / n, vol) for n in ("lh.white", "lh.pial")]
sess = EditSession(vol, surfs, radius=4.0)
viewer = napari.Viewer(show=True)
viewer.window._qt_window.resize(1400, 1000)
ed = SurfEditor(sess, [(viewer, "coronal", viewer.window._qt_viewer.canvas.native)])
ctl = make_controls(ed)
viewer.window.add_dock_widget(ctl, name="surfedit", area="right")
app = QApplication.instance()
qcanvas = viewer.window._qt_viewer.canvas.native


def pump(n=5):
    for _ in range(n):
        app.processEvents()
        time.sleep(0.005)


pump(20)
viewer.scene.camera.zoom *= 2.2           # zoom in a bit
viewer.scene.camera.center = (0, 128 + 25, 128 + 25)
pump(10)

# --- learn the world <-> pixel mapping from napari itself
seen = []
rec = lambda v, e: seen.append(np.array(e.position))
viewer.mouse_move_callbacks.insert(0, rec)
cw, ch = qcanvas.width(), qcanvas.height()
print(f"canvas {cw} x {ch} px")
pix = [(int(cw * 0.25), int(ch * 0.25)), (int(cw * 0.65), int(ch * 0.6))]
for attempt in range(20):
    seen.clear()
    for x, y in pix:
        QTest.mouseMove(qcanvas, QPoint(x, y))
        pump()
    if len(seen) >= 2:
        break
    pump(20)
viewer.mouse_move_callbacks.remove(rec)
w0, w1 = seen[-2], seen[-1]
axis, s = ed.plane()
a, b = viewer.dims.order[1], viewer.dims.order[2]   # vertical, horizontal world axes
sy = (w1[a] - w0[a]) / (pix[1][1] - pix[0][1])
sx = (w1[b] - w0[b]) / (pix[1][0] - pix[0][0])


def to_px(world):
    return QPoint(int(round(pix[0][0] + (world[b] - w0[b]) / sx)),
                  int(round(pix[0][1] + (world[a] - w0[a]) / sy)))


print(f"plane axis {axis} slice {s}; px per mm: {1/abs(sx):.2f}; vertical sign {np.sign(sy)}")
imwrite(out / "01_initial.png", viewer.screenshot(canvas_only=True))

# --- choose a pial outline point near the view centre
sec = sess.sections(axis, s)[1]
mid = (sec.P1 + sec.P2) / 2 * vol.zooms
ctr = np.array(viewer.scene.camera.center)
k = np.argmin(np.linalg.norm(mid[:, [a, b]] - ctr[[1, 2]], axis=1))
grab_world = mid[k]
inward = np.zeros(3)
# drag outward (away from brain centre) by 5 mm, in plane
centre_world = sess.vox[0].mean(0) * vol.zooms
dirv = grab_world - centre_world
dirv[axis] = 0
dirv = 3.0 * dirv / np.linalg.norm(dirv)

cam0 = np.array(viewer.scene.camera.center)
zoom0 = viewer.scene.camera.zoom
p0 = to_px(grab_world)
QTest.mouseMove(qcanvas, p0)
pump()
QTest.mousePress(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0)
pump()
for f in np.linspace(0.1, 1.0, 10):
    QTest.mouseMove(qcanvas, to_px(grab_world + f * dirv))
    pump()
    if f == 0.6:
        imwrite(out / "02_mid_drag.png", viewer.screenshot(canvas_only=True))
QTest.mouseRelease(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                   to_px(grab_world + dirv))
pump()
cam1 = np.array(viewer.scene.camera.center)
moved = [np.linalg.norm(s_.ras - s_.ras0, axis=1).max() for s_ in surfs]
print(f"after grab-drag: edits={len(sess.log)}, max vertex move per surface (mm)="
      f"{np.round(moved, 2)}, camera moved {np.linalg.norm(cam1 - cam0):.3f}")
assert len(sess.log) == 1, "drag on outline did not create an edit"
assert np.linalg.norm(cam1 - cam0) < 1e-6, "camera panned during a grab"
D = np.array(sess.log[0]["D"])
print(f"  logged drag vector |D| = {np.linalg.norm(D):.2f} mm (cursor moved 3.00 mm; "
      f"slightly larger because of the landing correction)")
hits = ed.check()
print(f"  intersections after edit: {len(hits)}")
assert len(hits) == 0
imwrite(out / "03_after_edit.png", viewer.screenshot(canvas_only=True))

# --- drag on empty background should pan, not edit
bg = to_px(centre_world)       # inside white matter, far from outlines
QTest.mouseMove(qcanvas, bg)
QTest.mousePress(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, bg)
for dx in range(0, 80, 8):
    QTest.mouseMove(qcanvas, bg + QPoint(dx, 0))
    pump(2)
QTest.mouseRelease(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                   bg + QPoint(80, 0))
pump()
cam2 = np.array(viewer.scene.camera.center)
print(f"background drag: edits={len(sess.log)}, camera moved {np.linalg.norm(cam2 - cam1):.2f}")
assert len(sess.log) == 1 and np.linalg.norm(cam2 - cam1) > 1.0
viewer.scene.camera.center = tuple(cam1)
pump()

# --- keys: radius, undo, view change
qcanvas.setFocus()
r0 = sess.radius
steps = [(Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, +0.5),
         (Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier, -0.5),
         (Qt.Key.Key_E, Qt.KeyboardModifier.ShiftModifier, +2.0),
         (Qt.Key.Key_R, Qt.KeyboardModifier.ShiftModifier, -2.0),
         (Qt.Key.Key_Equal, Qt.KeyboardModifier.NoModifier, +0.5),
         (Qt.Key.Key_Minus, Qt.KeyboardModifier.NoModifier, -0.5),
         (Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, +0.5)]
for key, mod, dr in steps:
    before = sess.radius
    QTest.keyClick(qcanvas, key, mod)
    pump()
    print(f"  key {key.name}{'+Shift' if mod != Qt.KeyboardModifier.NoModifier else ''}: "
          f"radius {before} -> {sess.radius}")
    assert abs(sess.radius - (before + dr)) < 1e-9
assert sess.radius == r0 + 0.5
QTest.keyClick(qcanvas, Qt.Key.Key_U)
pump()
print(f"'u' undo: edits={len(sess.log)}, surfaces restored: "
      f"{all(np.allclose(x.ras, x.ras0) for x in surfs)}")
assert len(sess.log) == 0
QTest.keyClick(qcanvas, Qt.Key.Key_V)
pump(10)
print(f"'v' view order {viewer.dims.order}, status: {ed.text.text!r}")
assert viewer.dims.order == (2, 1, 0)
imwrite(out / "04_axial.png", viewer.screenshot(canvas_only=True))

# --- unlinked: pull the pial deep into the white; k must find and jump to crossings
QTest.keyClick(qcanvas, Qt.Key.Key_V)
QTest.keyClick(qcanvas, Qt.Key.Key_V)
pump(5)
assert viewer.dims.order == (1, 2, 0), viewer.dims.order
print(f"  camera after view cycle: zoom {viewer.scene.camera.zoom:.2f} (was {zoom0:.2f})")
viewer.scene.camera.zoom = zoom0
viewer.scene.camera.center = tuple(cam1)
pump(5)
QTest.keyClick(qcanvas, Qt.Key.Key_L)
pump()
assert not sess.linked
deep = -2.2 * dirv          # 6.6 mm inward
QTest.mouseMove(qcanvas, p0)
QTest.mousePress(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0)
for f in np.linspace(0.1, 1.0, 10):
    QTest.mouseMove(qcanvas, to_px(grab_world + f * deep))
    pump()
QTest.mouseRelease(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                   to_px(grab_world + deep))
pump()
moved = [np.linalg.norm(s_.ras - s_.ras0, axis=1).max() for s_ in surfs]
print(f"unlinked drag: max move per surface {np.round(moved, 2)} (white must stay put)")
assert moved[0] == 0
QTest.keyClick(qcanvas, Qt.Key.Key_K)
pump(10)
print(f"'k': {len(ed.marks.data)} marks; status: {ed.text.text!r}")
assert len(ed.marks.data) > 0
imwrite(out / "05_unlinked_check.png", viewer.screenshot(canvas_only=True))
QTest.keyClick(qcanvas, Qt.Key.Key_U)
QTest.keyClick(qcanvas, Qt.Key.Key_L)
pump()
assert sess.linked and len(sess.log) == 0

# --- modes: geodesic, vertex, back to ambient (with real mouse events)
assert sess.mode == "ambient"
viewer.dims.set_point(axis, s * vol.zooms[axis])   # 'k' jumped elsewhere; come back
viewer.scene.camera.zoom = zoom0
viewer.scene.camera.center = tuple(cam1)
pump(5)
assert ed.plane()[1] == s


def mouse_drag(start_world, delta_world, n=10):
    p = to_px(start_world)
    QTest.mouseMove(qcanvas, p)
    pump()
    QTest.mousePress(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p)
    pump()
    for f in np.linspace(1.0 / n, 1.0, n):
        QTest.mouseMove(qcanvas, to_px(start_world + f * delta_world))
        pump()
    QTest.mouseRelease(qcanvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       to_px(start_world + delta_world))
    pump()


QTest.keyClick(qcanvas, Qt.Key.Key_M)
pump()
print(f"'m': mode {sess.mode}; status {ed.text.text!r}")
assert sess.mode == "geodesic"
mouse_drag(grab_world, dirv)
d = [np.linalg.norm(s_.ras - s_.ras0, axis=1) for s_ in surfs]
print(f"geodesic drag, partner follow 1: vertices moved white {int((d[0] > 0).sum())}, "
      f"pial {int((d[1] > 0).sum())}; status {ed.text.text.splitlines()[-1]!r}")
assert (d[0] > 0).sum() > 0 and (d[1] > 0).sum() > 5
assert "flipped triangles 0" in ed.text.text and "intersect" in ed.text.text
imwrite(out / "06_geodesic.png", viewer.screenshot(canvas_only=True))
QTest.keyClick(qcanvas, Qt.Key.Key_U)
pump()
ctl.alpha.setValue(0)                       # slider: partner stays put
pump()
assert sess.alpha == 0.0 and "partner follow 0.00" in ed.text.text
side = np.zeros(3)                          # in-plane, perpendicular to the outward drag
side[a] = -dirv[b]
side[b] = dirv[a]
mouse_drag(grab_world, side)
d = [np.linalg.norm(s_.ras - s_.ras0, axis=1) for s_ in surfs]
print(f"geodesic drag, partner follow 0 (slider): white {int((d[0] > 0).sum())}, pial {int((d[1] > 0).sum())}")
assert (d[0] > 0).sum() == 0 and (d[1] > 0).sum() > 5
# outline colouring: tilted links show as magenta segments
magenta = [np.mean(~np.all(np.isclose(l.edge_color, ed.panes[0].base_rgba[k], atol=1e-3), axis=1))
           if len(l.data) else 0 for k, l in enumerate(ed.panes[0].outlines)]
print(f"  fraction of outline segments shaded toward magenta (white, pial): {np.round(magenta, 3)}")
assert max(magenta) > 0
QTest.keyClick(qcanvas, Qt.Key.Key_U)
pump()
ctl.alpha.setValue(100)
ctl.radius.setValue(9)                      # 4.5 mm via the slider
pump()
assert sess.alpha == 1.0 and sess.radius == 4.5
# hover: partner link drawn
for dpx in (6, 3, 0):
    QTest.mouseMove(qcanvas, to_px(grab_world) + QPoint(dpx, 0))
    pump(10)
print(f"  hover on pial outline: link segments {len(ed.panes[0].link.data)}, partner points {len(ed.panes[0].partner.data)}")
assert len(ed.panes[0].link.data) == 1
QTest.keyClick(qcanvas, Qt.Key.Key_M)
pump()
assert sess.mode == "vertex"
mouse_drag(grab_world, dirv)
d = [np.linalg.norm(s_.ras - s_.ras0, axis=1) for s_ in surfs]
print(f"vertex drag: vertices moved white {int((d[0] > 0).sum())}, pial {int((d[1] > 0).sum())}, "
      f"by {d[1].max():.2f} mm (cursor 3.00 mm)")
assert (d[0] > 0).sum() == 0 and (d[1] > 0).sum() == 1 and abs(d[1].max() - 3.0) < 0.15  # pixel rounding
QTest.keyClick(qcanvas, Qt.Key.Key_U)
pump()
mouse_drag(grab_world, -3.0 * dirv)      # 9 mm inward: through the white
print(f"vertex drag 9 mm inward: {len(ed.marks.data)} marks; status "
      f"{ed.text.text.splitlines()[-1]!r}")
assert len(ed.marks.data) > 0
imwrite(out / "07_vertex_crossing.png", viewer.screenshot(canvas_only=True))
QTest.keyClick(qcanvas, Qt.Key.Key_U)
QTest.keyClick(qcanvas, Qt.Key.Key_M)
pump()
assert sess.mode == "ambient" and len(sess.log) == 0
assert all(np.allclose(x.ras, x.ras0) for x in surfs)

# --- toggle the automatic check off and on
assert ed.autocheck
QTest.keyClick(qcanvas, Qt.Key.Key_T)
pump()
print(f"'t': autocheck {ed.autocheck}; status {ed.text.text!r}")
assert not ed.autocheck and "check OFF" in ed.text.text
mouse_drag(grab_world, dirv)
print(f"  drag with check off: status {ed.text.text.splitlines()[-1]!r}")
assert "intersect" not in ed.text.text.splitlines()[-1] and len(sess.log) == 1
QTest.keyClick(qcanvas, Qt.Key.Key_U)
QTest.keyClick(qcanvas, Qt.Key.Key_T)
pump()
assert ed.autocheck and len(sess.log) == 0

# --- write
ed.outdir = str(out / "edited")
QTest.keyClick(qcanvas, Qt.Key.Key_W)
pump()
print("files:", sorted(p.name for p in (out / "edited").iterdir()))
viewer.close()
print("ALL GUI TESTS PASSED")
