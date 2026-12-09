"""Headless GUI test of the three-view layout, with real Qt mouse/key events.

    xvfb-run -a python test_gui_three.py DATADIR OUTDIR [WHITE PIAL]
"""
import sys
import time
from pathlib import Path

import numpy as np
from imageio.v3 import imwrite
from napari.qt import get_qapp
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QImage, QMouseEvent, QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from surfedit_core import EditSession, Surface, Volume
from surfedit_napari import build_three_view

data, out = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:5] if len(sys.argv) >= 5 else ["lh.white", "lh.pial"]
out.mkdir(parents=True, exist_ok=True)
app = get_qapp()
vol = Volume(data / "T1.mgz")
surfs = [Surface(data / n, vol) for n in names]
sess = EditSession(vol, surfs, radius=6.0)
win, ed, keep = build_three_view(sess)
win.resize(1400, 1100)
win.show()
P = {p.view: p for p in ed.panes}
W = {p.view: p.canvas_widget for p in ed.panes}


def settle(n=12):
    for _ in range(n):
        app.processEvents()
        time.sleep(0.01)


def shot(name):
    settle(10)
    imwrite(out / name, _grab_rgba())


def _grab_rgba():
    img = win.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    ptr.setsize(h * img.bytesPerLine())
    a = np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine() // 4, 4)[:, :w]
    return a.copy()


settle(40)
assert [p.view for p in ed.panes] == ["coronal", "sagittal", "axial"]
print("panes:", {v: p.v.dims.order for v, p in P.items()})
print("slices:", {v: round(p.plane()[1], 1) for v, p in P.items()}, "cross:", np.round(ed.cross, 1))
for v, p in P.items():                       # every pane passes through the shared point
    assert abs(p.plane()[1] - ed.cross[p.axis]) < 0.51


def mapper(view):
    """Learn this pane's world <-> pixel mapping from napari itself."""
    p, w = P[view], W[view]
    seen = []
    rec = lambda v, e: seen.append(np.array(e.position))
    p.v.mouse_move_callbacks.insert(0, rec)
    pix = [(80, 80), (300, 260)]
    for _ in range(20):
        seen.clear()
        for x, y in pix:
            QTest.mouseMove(w, QPoint(x, y))
            settle(3)
        if len(seen) >= 2:
            break
        settle(10)
    p.v.mouse_move_callbacks.remove(rec)
    w0, w1 = seen[-2], seen[-1]
    a, b = p.v.dims.order[1], p.v.dims.order[2]
    sy = (w1[a] - w0[a]) / (pix[1][1] - pix[0][1])
    sx = (w1[b] - w0[b]) / (pix[1][0] - pix[0][0])
    return lambda wv: QPoint(int(round(pix[0][0] + (wv[b] - w0[b]) / sx)),
                             int(round(pix[0][1] + (wv[a] - w0[a]) / sy)))


cams = lambda: {v: (round(p.v.scene.camera.zoom, 3), tuple(np.round(p.v.scene.camera.center, 2)))
                for v, p in P.items()}

# --- zoom in the coronal view only (wheel)
c0 = cams()
w = W["coronal"]
pos = QPointF(w.width() / 2, w.height() / 2)
for _ in range(3):
    ev = QWheelEvent(pos, QPointF(w.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(0, 120),
                     Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                     Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(w, ev)
    settle(4)
c1 = cams()
print(f"wheel in coronal: zoom {c0['coronal'][0]} -> {c1['coronal'][0]}; "
      f"sagittal {c0['sagittal'][0]} -> {c1['sagittal'][0]}, axial {c0['axial'][0]} -> {c1['axial'][0]}")
assert c1["coronal"][0] > c0["coronal"][0] * 1.1
assert c1["sagittal"] == c0["sagittal"] and c1["axial"] == c0["axial"]

# --- pan the axial view only (drag on background, far from outlines)
to_ax = mapper("axial")
pa = P["axial"]
bg = np.array(vol.data.shape, float) * vol.zooms * 0.05   # a corner of the volume
bg[pa.axis] = pa.plane()[1] * vol.zooms[pa.axis]
p0 = to_ax(bg)
QTest.mouseMove(W["axial"], p0)
QTest.mousePress(W["axial"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p0)
for dx in range(0, 60, 6):
    QTest.mouseMove(W["axial"], p0 + QPoint(dx, 0))
    settle(2)
QTest.mouseRelease(W["axial"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                   p0 + QPoint(60, 0))
settle()
c2 = cams()
print(f"background drag in axial: axial centre moved "
      f"{np.linalg.norm(np.subtract(c2['axial'][1], c1['axial'][1])):.1f} mm; "
      f"coronal and sagittal unchanged: {c2['coronal'] == c1['coronal'] and c2['sagittal'] == c1['sagittal']}")
assert c2["axial"][1] != c1["axial"][1]
assert c2["coronal"] == c1["coronal"] and c2["sagittal"] == c1["sagittal"]
assert len(sess.log) == 0
shot("three_01_initial.png")

# --- Shift + move in the coronal view moves the sagittal and axial slices
to_co = mapper("coronal")
pc = P["coronal"]
s_cor0 = pc.plane()[1]
sec = sess.sections(pc.axis, s_cor0)[1]
mid = (sec.P1 + sec.P2) / 2
ctr = np.array(pc.v.scene.camera.center)
k = np.argmin(np.linalg.norm(mid[:, [pc.v.dims.order[1], pc.v.dims.order[2]]] * vol.zooms[[pc.v.dims.order[1], pc.v.dims.order[2]]] - ctr[[1, 2]], axis=1))
grab = mid[k]                                  # a pial outline point (voxel coords) near the view centre
target = grab.copy()
target[pc.v.dims.order[2]] += 12               # 12 voxels to the side, off the outline
before = {v: P[v].plane()[1] for v in ("sagittal", "axial")}
gp = to_co(target * vol.zooms)
for dx in (-4, -2, 0):
    pt = QPointF(gp.x() + dx, gp.y())
    ev = QMouseEvent(QEvent.Type.MouseMove, pt, QPointF(W["coronal"].mapToGlobal(pt.toPoint())),
                     Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.ShiftModifier)
    QApplication.sendEvent(W["coronal"], ev)
    settle(4)
after = {v: P[v].plane()[1] for v in ("sagittal", "axial")}
print(f"Shift+move in coronal: sagittal slice {before['sagittal']:.0f} -> {after['sagittal']:.0f} "
      f"(target {target[0]:.1f}), axial {before['axial']:.0f} -> {after['axial']:.0f} "
      f"(target {target[2]:.1f}); coronal stays {pc.plane()[1]:.0f}")
assert abs(after["sagittal"] - target[0]) <= 1.0 and abs(after["axial"] - target[2]) <= 1.0
assert pc.plane()[1] == s_cor0
cr = P["axial"].cross.data
print(f"  crosshair in axial view: {len(cr)} lines")
assert len(cr) == 2

# --- plain move (no Shift) must not move other slices
QTest.mouseMove(W["coronal"], to_co(grab * vol.zooms))
settle()
assert {v: P[v].plane()[1] for v in ("sagittal", "axial")} == after

# --- grab-drag in coronal: other views jump to the grab point; edit shows in all views
outl0 = {v: [l.data.copy() for l in P[v].outlines] for v in P}
p_grab = to_co(grab * vol.zooms)
QTest.mouseMove(W["coronal"], p_grab)
settle()
QTest.mousePress(W["coronal"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p_grab)
settle()
jumped = {v: round(P[v].plane()[1], 1) for v in ("sagittal", "axial")}
print(f"on grab: sagittal -> {jumped['sagittal']} (grab {grab[0]:.1f}), axial -> {jumped['axial']} (grab {grab[2]:.1f})")
assert abs(jumped["sagittal"] - grab[0]) <= 0.51 and abs(jumped["axial"] - grab[2]) <= 0.51
outl_grab = {v: [l.data.copy() for l in P[v].outlines] for v in P}
centre = sess.vox[0].mean(0)
dirv = grab - centre
dirv[pc.axis] = 0
dirv = 3.0 * dirv / np.linalg.norm(dirv)       # 3 mm outward, in the coronal plane
brush_sizes = []
for f in np.linspace(0.1, 1.0, 10):
    QTest.mouseMove(W["coronal"], to_co((grab + f * dirv) * vol.zooms))
    settle(3)
    if abs(f - 0.6) < 1e-9:
        brush_sizes = {v: len(P[v].brush.data) for v in P}
        shot("three_02_mid_drag.png")
QTest.mouseRelease(W["coronal"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                   to_co((grab + dirv) * vol.zooms))
settle()
print(f"brush segments during drag: {brush_sizes}")
assert all(n > 0 for n in brush_sizes.values()), "brush not visible in every view"
changed = {v: any(a.shape != b.shape or not np.allclose(a, b)
                  for a, b in zip(outl_grab[v], [l.data for l in P[v].outlines])) for v in P}
print(f"edit: {len(sess.log)} edit, outlines changed per view {changed}; status: "
      f"{ed.status_text.splitlines()[1]!r}")
assert len(sess.log) == 1 and all(changed.values())
shot("three_03_after_edit.png")

# --- keys from any view: m in the axial view, u in the sagittal view
W["axial"].setFocus()
QTest.keyClick(W["axial"], Qt.Key.Key_M)
settle()
assert sess.mode == "geodesic", sess.mode
W["sagittal"].setFocus()
QTest.keyClick(W["sagittal"], Qt.Key.Key_U)
settle()
assert len(sess.log) == 0 and all(np.allclose(s.ras, s.ras0) for s in surfs)
QTest.keyClick(W["sagittal"], Qt.Key.Key_E)
settle()
print(f"keys from other views: mode {sess.mode}, edits {len(sess.log)}, radius {sess.radius}")
assert sess.radius == 6.5
QTest.keyClick(W["sagittal"], Qt.Key.Key_J)
settle()
assert not ed.follow_grab
print("status panel:\n  " + "\n  ".join(ed.status_text.splitlines()[:2]))
win.close()
print("ALL THREE-VIEW TESTS PASSED")
