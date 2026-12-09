"""Interactive cortical surface editor — napari prototype.

    python surfedit_napari.py T1.mgz lh.white lh.pial [options]

Three views side by side (coronal, sagittal, axial), each with its own zoom
and pan. Grab a surface outline in any view and drag it; the edit shows live
in all three views. --layout single gives one large view instead (v cycles it).

Edit modes (key m):
  ambient   smooth injective map of space, applied to all loaded surfaces at
            once (linked), so they cannot cross each other or themselves
  geodesic  falloff by distance along the picked surface: one sulcal bank.
            With a white/pial pair loaded, the partner surface follows the
            tangential motion (slider "partner follow", alpha; default 1),
            sliding on itself, so the white-pial links follow the columns
  vertex    moves the nearest vertex only; no regularization; no guarantee
After every edit a local collision check runs and marks new crossings in
magenta; the status panel also reports the effect on the white-pial link.
Outline segments turn magenta where an edit tilted the link (>5 degrees) or
inverted a column. Hovering an outline shows the point's partner on the other
surface and the link between them. Ambient mode cannot create crossings in theory, but the mesh can
still show micro-crossings where surfaces already nearly touch.

Mouse
  drag on/near an outline   move the surface (live preview in every view)
  Shift + move              move the other views' slices to the point under the cursor
  drag elsewhere            pan this view;  wheel: zoom this view
  Left/Right or slider      change this view's slice
Keys (work in any view)
  m           cycle mode: ambient -> geodesic -> vertex
  v           single layout: cycle view sagittal -> coronal -> axial
  r / e       brush radius -/+ 0.5 mm   (Shift: -/+ 2 mm);  also - / =
  u           undo last edit
  l           ambient mode: linked (all surfaces move) / picked surface only
  t           toggle the automatic check after each edit (on by default)
  j           three views: on grab, other views jump to the grab point (on by default)
  k           check intersections near all edits now; jumps to the first (magenta)
  n           next intersection mark
  w           write edited surfaces + edit log
"""
from __future__ import annotations

import argparse
from pathlib import Path

import napari
import numpy as np
from napari.utils.colormaps.standardize_color import transform_color

from surfedit_core import MODES, EditSession, Surface, Volume

VIEWS = {"sagittal": (0, 2, 1), "coronal": (1, 2, 0), "axial": (2, 1, 0)}
PALETTE = [("white", "yellow"), ("smoothwm", "orange"), ("pial", "red"),
           ("mid", "cyan"), ("inflated", "lime")]
FALLBACK = ["lime", "magenta", "dodgerblue", "orange"]
PICK_TOL_PX = 10
R_MIN, R_MAX = 2.0, 30.0
VERTEX_MARK_MM = 0.8
HELP = ("drag outline: edit · Shift+move: link slices · drag elsewhere: pan · wheel: zoom\n"
        "m mode · e/r radius · u undo · l link · t auto-check · j jump on grab · "
        "k check · n next · w write\n"
        "magenta outline = link tilted or column inverted by an edit")
TILT_OK, TILT_FULL = 5.0, 25.0     # degrees: outline colouring of link tilt change
PROBLEM_RGBA = np.array([1.0, 0.0, 1.0, 1.0])


def color_for(name, i):
    for key, col in PALETTE:
        if key in name:
            return col
    return FALLBACK[i % len(FALLBACK)]


def cam(viewer):
    """The viewer's camera (viewer.scene.camera since napari 0.9; viewer.camera before)."""
    scene = getattr(viewer, "scene", None)
    return scene.camera if scene is not None and hasattr(scene, "camera") else viewer.camera


def has_shift(modifiers):
    return any("shift" in str(getattr(m, "name", m)).lower() for m in modifiers or ())


class Pane:
    """One 2D view: a napari viewer model with its own camera, slice and layers."""

    # line widths in screen pixels (napari widths are in data units, so they are
    # rescaled whenever this view's zoom changes)
    PX = {"outline": 1.6, "cross": 1.0, "brush": 1.3}

    def __init__(self, ed: "SurfEditor", viewer, view, canvas_widget, width=0.25):
        self.ed, self.v, self.view = ed, viewer, view
        self.canvas_widget = canvas_widget
        s, vol = ed.s, ed.s.vol
        z = vol.zooms
        lo, hi = np.percentile(vol.data[vol.data > 0], [0.5, 99.5]) if (vol.data > 0).any() \
            else (0, 1)
        self.img = viewer.add_image(vol.data, name="T1", colormap="gray", scale=z,
                                    contrast_limits=(float(lo), float(hi)))
        self.outlines = [
            viewer.add_vectors(np.zeros((0, 2, 3)), name=srf.name, scale=z,
                               edge_color=color_for(srf.name, i), edge_width=width,
                               vector_style="line")
            for i, srf in enumerate(s.surfs)]
        self.cross = None
        if ed.multi:
            self.cross = viewer.add_vectors(np.zeros((0, 2, 3)), name="crosshair", scale=z,
                                            edge_color="deepskyblue", edge_width=width * 0.5,
                                            vector_style="line", opacity=0.6)
        self.brush = viewer.add_vectors(np.zeros((0, 2, 3)), name="brush", scale=z,
                                        edge_color="cyan", edge_width=width * 0.6,
                                        vector_style="line", opacity=0.7)
        self.marks = viewer.add_points(np.zeros((0, 3)), name="intersections", scale=z,
                                       face_color="magenta", border_width=0, size=2.0)
        self.link = viewer.add_vectors(np.zeros((0, 2, 3)), name="link", scale=z,
                                       edge_color="lime", edge_width=width * 0.6,
                                       vector_style="line", opacity=0.9)
        self.partner = viewer.add_points(np.zeros((0, 3)), name="partner", scale=z,
                                         face_color="lime", border_width=0, size=1.2)
        self.base_rgba = [np.asarray(transform_color(color_for(srf.name, i))[0], float)
                          for i, srf in enumerate(s.surfs)]
        for lay in [self.brush, self.marks, self.link, self.partner] + \
                ([self.cross] if self.cross else []):
            lay.editable = False
        viewer.layers.selection.active = self.img
        cam(viewer).events.zoom.connect(self.update_widths)
        self.text = viewer.canvas.overlays.text
        self.text.visible = True
        self.text.position = "top_left"
        self.text.font_size = 11 if not ed.multi else 10
        self.text.color = "white"

    # --- geometry
    @property
    def axis(self):
        return self.v.dims.order[0]

    def plane(self):
        axis = self.axis
        return axis, self.v.dims.point[axis] / self.ed.z[axis]

    def to_vox(self, world):
        return np.asarray(world, float)[-3:] / self.ed.z

    def tol_vox(self):
        return PICK_TOL_PX / max(cam(self.v).zoom, 1e-6) / self.ed.z.min()

    def set_slice(self, s_vox):
        self.v.dims.set_point(self.axis, float(s_vox) * self.ed.z[self.axis])

    def set_view(self, name, keep_zoom=True, through=None):
        zoom0 = cam(self.v).zoom
        order = VIEWS[name]
        self.view = name
        self.v.dims.order = order
        flip = "left" if (self.ed.radiological and name != "sagittal") else "right"
        cam(self.v).orientation2d = ("up", flip)
        if through is not None:
            p = through * self.ed.z
            self.v.dims.set_point(order[0], p[order[0]])
            if keep_zoom:
                cam(self.v).zoom = zoom0
                self.center_on(through)

    def center_on(self, point_vox):
        p = point_vox * self.ed.z
        c = list(cam(self.v).center)
        c[-2], c[-1] = p[self.v.dims.order[1]], p[self.v.dims.order[2]]
        cam(self.v).center = tuple(c)

    def ensure_visible(self, point_vox, frac=0.8):
        """Re-centre (keeping the zoom) only if the point is outside the view."""
        if self.canvas_widget is None:
            return
        w, h = self.canvas_widget.width(), self.canvas_widget.height()
        if w < 2 or h < 2:
            return
        z = cam(self.v).zoom
        p = point_vox * self.ed.z
        c = cam(self.v).center
        dv = abs(p[self.v.dims.order[1]] - c[-2]) * z
        dh = abs(p[self.v.dims.order[2]] - c[-1]) * z
        if dv > frac * h / 2 or dh > frac * w / 2:
            self.center_on(point_vox)

    # --- drawing
    def update_widths(self, event=None):
        z = max(cam(self.v).zoom, 1e-6)
        for lay in self.outlines:
            lay.edge_width = self.PX["outline"] / z
        self.brush.edge_width = self.PX["brush"] / z
        self.link.edge_width = self.PX["brush"] / z
        if self.cross is not None:
            self.cross.edge_width = self.PX["cross"] / z

    def refresh(self):
        axis, s = self.plane()
        sess = self.ed.s
        for si, (lay, sec) in enumerate(zip(self.outlines, sess.sections(axis, s))):
            lay.data = np.stack([sec.P1, sec.P2 - sec.P1], 1) if len(sec.face) \
                else np.zeros((0, 2, 3))
            if len(sec.face) and sess.pair and si in sess.pair:
                lay.edge_color = self.segment_colors(si, sec.face)
        self.draw_cross()

    def segment_colors(self, si, face):
        """Base colour, shading to magenta where an edit tilted the link or
        inverted the column of that triangle."""
        sess = self.ed.s
        F = sess.surfs[si].faces[face]
        dt = np.abs(sess.tilt[F] - sess.tilt0[F]).max(1)
        dt[~sess.active[F].all(1)] = 0
        t = np.clip((dt - TILT_OK) / (TILT_FULL - TILT_OK), 0, 1)
        inv = (sess.col[face] <= 0) & (sess.col0[face] > 0) & sess.active_faces[face]
        t[inv] = 1.0
        rgba = (1 - t)[:, None] * self.base_rgba[si] + t[:, None] * PROBLEM_RGBA
        return rgba

    def draw_link(self, a_vox, b_vox):
        """Projected link segment between a point and its partner (if near this plane)."""
        if a_vox is None:
            self.link.data = np.zeros((0, 2, 3))
            self.partner.data = np.zeros((0, 3))
            return
        axis, s = self.plane()
        near = min(abs(a_vox[axis] - s), abs(b_vox[axis] - s)) * self.ed.z[axis] < 3.0
        if not near:
            self.link.data = np.zeros((0, 2, 3))
            self.partner.data = np.zeros((0, 3))
            return
        A, B = a_vox.copy(), b_vox.copy()
        A[axis] = s
        B[axis] = s
        self.link.data = np.stack([A, B - A])[None]
        self.partner.data = B[None]

    def draw_cross(self):
        if self.cross is None:
            return
        axis, s = self.plane()
        a, b = self.v.dims.order[1], self.v.dims.order[2]
        shape = np.array(self.ed.s.vol.data.shape, float)
        c = self.ed.cross
        L1 = np.zeros(3); L1[axis] = s; L1[a] = c[a]; L1[b] = 0
        L2 = np.zeros(3); L2[axis] = s; L2[b] = c[b]; L2[a] = 0
        d1 = np.zeros(3); d1[b] = shape[b] - 1
        d2 = np.zeros(3); d2[a] = shape[a] - 1
        self.cross.data = np.stack([np.stack([L1, d1]), np.stack([L2, d2])])

    def draw_brush(self, center_vox, r_mm, color):
        """Circle where the brush sphere (radius r_mm) cuts this view's plane."""
        axis, s = self.plane()
        dz = (center_vox[axis] - s) * self.ed.z[axis]
        if r_mm <= abs(dz):
            self.brush.data = np.zeros((0, 2, 3))
            return
        r = np.sqrt(r_mm ** 2 - dz ** 2)
        a, b = self.v.dims.order[1], self.v.dims.order[2]
        th = np.linspace(0, 2 * np.pi, 65)
        P = np.zeros((65, 3))
        P[:, axis] = s
        P[:, a] = center_vox[a] + r / self.ed.z[a] * np.sin(th)
        P[:, b] = center_vox[b] + r / self.ed.z[b] * np.cos(th)
        self.brush.data = np.stack([P[:-1], P[1:] - P[:-1]], 1)
        self.brush.edge_color = color

    def label(self, header=""):
        axis, s = self.plane()
        self.text.text = f"{self.view} {s:.0f}" + (f" | {header}" if header else "")


class SurfEditor:
    """Editing controller. One pane (single layout) or three linked panes."""

    def __init__(self, session: EditSession, viewers, radiological=False, outdir=None,
                 width=0.25, autocheck=True, status_label=None, follow_grab=True):
        """viewers: list of (viewer model, view name, canvas QWidget or None)."""
        self.s = session
        self.z = session.vol.zooms
        self.multi = len(viewers) > 1
        self.radiological = radiological
        self.outdir = outdir
        self.autocheck = autocheck
        self.follow_grab = follow_grab
        self.status_label = status_label
        self.controls = None
        self.dragging = False
        self.mark_idx = -1
        self.last_msg = ""
        allv = np.vstack(session.vox)
        self.cross = (allv.min(0) + allv.max(0)) / 2      # linked 3D point (voxel coords)
        self.last_cursor = None
        self.panes = []
        for viewer, view, canvas in viewers:
            pane = Pane(self, viewer, view, canvas, width)
            self.panes.append(pane)
            pane.set_view(view)
            viewer.reset_view()
            pane.update_widths()
            pane.set_slice(self.cross[pane.axis])
            viewer.dims.events.current_step.connect(
                lambda e, p=pane: self.on_slice_changed(p))
            viewer.dims.events.order.connect(lambda e, p=pane: self.on_slice_changed(p))
            viewer.mouse_drag_callbacks.append(
                lambda v, e, p=pane: (yield from self.on_drag(p, v, e)))
            viewer.mouse_move_callbacks.append(lambda v, e, p=pane: self.on_hover(p, e))
            self._bind_keys(viewer)
        for p in self.panes:
            p.refresh()
        self.update_status()

    # ----------------------------------------------------------- compatibility
    @property
    def v(self):
        return self.panes[0].v

    @property
    def text(self):
        return self.panes[0].text

    @property
    def marks(self):
        return self.panes[0].marks

    def plane(self):
        return self.panes[0].plane()

    @property
    def status_text(self):
        return self.status_label.text() if self.status_label is not None else self.text.text

    # ----------------------------------------------------------- linking
    def on_slice_changed(self, pane):
        axis, s = pane.plane()
        self.cross[axis] = s
        pane.refresh()
        for p in self.panes:
            if p is not pane:
                p.draw_cross()
        self.update_status(self.last_msg)

    def set_cross(self, point_vox, source=None, show=False):
        """Move every other pane's slice through point_vox."""
        self.cross = np.array(point_vox, float)
        for p in self.panes:
            if p is not source:
                p.set_slice(self.cross[p.axis])
                if show:
                    p.ensure_visible(self.cross)
        for p in self.panes:
            p.draw_cross()

    def refresh_all(self):
        for p in self.panes:
            p.refresh()

    def brush_all(self, center_vox, color, source=None, active=False):
        r = VERTEX_MARK_MM if self.s.mode == "vertex" else self.s.radius
        for p in self.panes:
            col = color if (p is source or self.dragging) else "gray"
            p.draw_brush(center_vox, r, col if (active or self.dragging) else "gray")

    # ----------------------------------------------------------- status
    def update_status(self, extra=""):
        self.last_msg = extra
        geo = ("geodesic, partner follow " + f"{self.s.alpha:.2f}") if self.s.pair \
            else "geodesic (picked surface)"
        mode = {"ambient": "ambient, " + ("linked" if self.s.linked else "UNLINKED"),
                "geodesic": geo,
                "vertex": "vertex (no regularization)"}[self.s.mode]
        radius = "" if self.s.mode == "vertex" else f"radius {self.s.radius:.1f} mm | "
        check = "check on" if self.autocheck else "check OFF"
        head = f"{mode} | {radius}{check} | edits {len(self.s.log)}"
        if self.multi:
            for p in self.panes:
                p.label()
            msg = head + ("\n" + extra if extra else "")
            if self.status_label is not None:
                self.status_label.setText(msg + "\n\n" + HELP)
            if self.controls is not None:
                self.controls.sync()
        else:
            p = self.panes[0]
            axis, s = p.plane()
            msg = f"{p.view} slice {s:.0f} | {head}" + ("\n" + extra if extra else "")
            p.text.text = msg
            if self.controls is not None:
                self.controls.sync()
        try:
            self.panes[0].v.title = "surfedit — " + msg.replace("\n", " | ")
        except Exception:
            pass

    # ----------------------------------------------------------- mouse
    def on_hover(self, pane, event):
        if self.dragging:
            return
        axis, s = pane.plane()
        c = pane.to_vox(event.position)
        c[axis] = s
        self.last_cursor = c
        if self.multi and has_shift(event.modifiers):
            self.set_cross(c, source=pane)
        pk = self.s.pick(axis, s, c, pane.tol_vox())
        self.brush_all(c, "cyan", source=pane, active=pk is not None)
        self.show_partner(pk)

    def show_partner(self, pk):
        """Draw the link from a picked point to its partner, in every view."""
        pp = self.s.partner_point(pk) if pk is not None else None
        if pp is None:
            for p in self.panes:
                p.draw_link(None, None)
            return
        a = self.s.vol.ras_to_vox(pk.bary @ self.s.surfs[pk.surf].ras[pk.verts])
        b = self.s.vol.ras_to_vox(pp[1])
        for p in self.panes:
            p.draw_link(a, b)

    def on_drag(self, pane, viewer, event):
        if event.button != 1 or event.modifiers:
            return
        axis, s = pane.plane()
        c = pane.to_vox(event.position)
        pk = self.s.pick(axis, s, c, pane.tol_vox())
        if pk is None:
            return  # not on an outline: let napari pan this view
        pan0 = cam(viewer).mouse_pan
        cam(viewer).mouse_pan = False
        self.dragging = True
        self.s.begin_drag(pk)
        if self.multi and self.follow_grab:
            self.set_cross(pk.point_vox, source=pane, show=True)
        self.brush_all(pk.point_vox, "cyan", source=pane, active=True)
        q = pk.point_vox
        yield
        try:
            while event.type == "mouse_move":
                q = pane.to_vox(event.position)
                q[axis] = s
                self.s.update_drag(q)
                self.refresh_all()
                self.show_partner(pk)
                long = (self.s.mode == "ambient"
                        and np.linalg.norm(self.s.drag.D_ras) > self.s.radius)
                self.brush_all(q, "orange" if long else "cyan", source=pane, active=True)
                if long:
                    self.update_status("drag longer than radius: enlarge brush (e) "
                                       "for a smoother edit")
                yield
            entry = self.s.end_drag(commit=True)
        except Exception:
            self.s.end_drag(commit=False)
            raise
        finally:
            cam(viewer).mouse_pan = pan0
            self.dragging = False
        if entry:
            self.last_cursor = q
        self.refresh_all()
        self.show_partner(None)
        if entry:
            msg = f"moved {np.linalg.norm(entry['D']):.1f} mm"
            if self.autocheck:
                # always check: even the injective ambient map can leave micro-crossings
                # in the mesh where surfaces already nearly touch (interpolation error)
                hits = self.s.check(last_only=True)
                self.show_hits(hits, jump=False)
                msg += (f" — {len(hits)} new intersecting triangle pairs (magenta): "
                        "u to undo, n to visit" if hits else " — no new intersections")
                msg += self.tangle_note()
            lk = self.s.last_link
            if lk:
                msg += (f"\nlink: tilt change max {lk['tilt_change_max']:.0f}°, "
                        f"columns inverted +{lk['new_inverted_columns']}")
                if "partner_slide_max" in lk:
                    msg += (f", {lk['partner'].split('.')[1]} slid {lk['partner_slide_max']:.1f} mm, "
                            f"flipped triangles {lk['flipped_triangles']}")
                    if lk["follow_capped"]:
                        msg += " (follow capped)"
                if lk["clamped"]:
                    msg += f", thickness clamped at {lk['clamped']} vertices"
            self.update_status(msg)

    # ----------------------------------------------------------- keys
    def _bind_keys(self, viewer):
        b = lambda key, fn: viewer.bind_key(key, lambda _v: fn(), overwrite=True)
        # keys chosen to avoid napari's own layer shortcuts (C, X, Y, Z, O, A, S, P, digits)
        b("v", self.cycle_view)
        b("m", self.cycle_mode)
        # letters work on any keyboard layout; - and = as alternates
        b("r", lambda: self.change_radius(-0.5))
        b("e", lambda: self.change_radius(+0.5))
        b("Shift-R", lambda: self.change_radius(-2.0))
        b("Shift-E", lambda: self.change_radius(+2.0))
        b("-", lambda: self.change_radius(-0.5))
        b("=", lambda: self.change_radius(+0.5))
        b("u", self.undo)
        b("l", self.toggle_link)
        b("k", self.check)
        b("t", self.toggle_autocheck)
        b("j", self.toggle_follow)
        b("n", self.next_mark)
        b("w", self.write)

    def cycle_view(self):
        if self.multi:
            self.update_status("views are fixed in the three-view layout")
            return
        p = self.panes[0]
        names = list(VIEWS)
        p.set_view(names[(names.index(p.view) + 1) % len(names)],
                   through=self.last_cursor)
        p.refresh()
        self.update_status()

    def cycle_mode(self):
        self.s.mode = MODES[(MODES.index(self.s.mode) + 1) % len(MODES)]
        note = {"ambient": "no crossings in linked mode",
                "geodesic": "one bank; the partner surface follows by the slider; checked after each edit",
                "vertex": "one vertex, no regularization; checked after each edit"}
        self.update_status(note[self.s.mode])

    def change_radius(self, delta):
        self.set_radius(self.s.radius + delta)

    def set_radius(self, r):
        self.s.radius = float(np.clip(r, R_MIN, R_MAX))
        self.update_status(self.last_msg)

    def set_alpha(self, a):
        self.s.alpha = float(np.clip(a, 0.0, 1.0))
        self.update_status(self.last_msg)

    def undo(self):
        ok = self.s.undo()
        self.refresh_all()
        self.update_status("undone" if ok else "nothing to undo")

    def toggle_link(self):
        self.s.linked = not self.s.linked
        self.update_status("" if self.s.linked else
                           "only the picked surface moves: crossings possible, press k")

    def toggle_autocheck(self):
        self.autocheck = not self.autocheck
        self.update_status("automatic check after each edit: " +
                           ("on" if self.autocheck else "off (press k to check on demand)"))

    def toggle_follow(self):
        self.follow_grab = not self.follow_grab
        self.update_status("other views jump to the grab point: " +
                           ("on" if self.follow_grab else "off"))

    def check(self):
        hits = self.s.check()
        self.show_hits(hits, jump=True)
        return hits

    def show_hits(self, hits, jump=True):
        pts = []
        for si, fi, sj, fj in hits:
            for a, f in ((si, fi), (sj, fj)):
                pts.append(self.s.vox[a][self.s.surfs[a].faces[f]].mean(0))
        data = np.array(pts) if pts else np.zeros((0, 3))
        for p in self.panes:
            p.marks.data = data
        self.mark_idx = -1
        if not jump:
            return hits
        pre = self.tangle_note()
        if pts:
            self.next_mark(f"{len(hits)} new intersecting triangle pairs near edits{pre}")
        else:
            self.update_status(f"no new intersections near edits{pre}")
        return hits

    def tangle_note(self):
        notes = []
        if self.s.last_near_tangle:
            notes.append(f"{self.s.last_near_tangle} of them at a pre-existing tangle")
        if self.s.last_preexisting:
            notes.append(f"{self.s.last_preexisting} pre-existing, ignored")
        return f" ({'; '.join(notes)})" if notes else ""

    def next_mark(self, msg=""):
        """Go to the next intersection mark, in every view."""
        data = self.panes[0].marks.data
        if len(data) == 0:
            return
        self.mark_idx = (self.mark_idx + 1) % len(data)
        m = np.asarray(data[self.mark_idx], float)
        self.set_cross(m, source=None)
        for p in self.panes:
            p.center_on(m)
        self.update_status((msg + " — " if msg else "") +
                           f"mark {self.mark_idx + 1}/{len(data)} (n: next)")

    def write(self):
        files = self.s.save(self.outdir)
        print("wrote:", *map(str, files), sep="\n  ")
        rerun = [f for f in files if f.name == "surfedit_rerun.sh"]
        extra = f"; FreeSurfer re-run script: {rerun[0].name}" if rerun else ""
        self.update_status(f"wrote {len(files)} files to {files[0].parent}{extra}")
        return files


def make_controls(ed):
    """Sliders for the partner-follow factor (alpha) and the brush radius."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QFormLayout, QLabel, QSlider, QWidget

    class Controls(QWidget):
        def __init__(self):
            super().__init__()
            form = QFormLayout(self)
            form.setContentsMargins(10, 4, 10, 8)
            self.alpha = QSlider(Qt.Orientation.Horizontal)
            self.alpha.setRange(0, 100)
            self.alpha_lbl = QLabel()
            self.radius = QSlider(Qt.Orientation.Horizontal)
            self.radius.setRange(int(R_MIN * 2), int(R_MAX * 2))
            self.radius_lbl = QLabel()
            form.addRow(self.alpha_lbl, self.alpha)
            form.addRow(self.radius_lbl, self.radius)
            self.alpha.setToolTip("geodesic mode: how much the partner surface follows the "
                                  "tangential motion (1 = follows the column, 0 = stays put)")
            self.radius.setToolTip("brush radius (also e / r keys)")
            self.alpha.valueChanged.connect(lambda v: ed.set_alpha(v / 100.0))
            self.radius.valueChanged.connect(lambda v: ed.set_radius(v / 2.0))
            self.sync()

        def sync(self):
            for w in (self.alpha, self.radius):
                w.blockSignals(True)
            self.alpha.setValue(int(round(ed.s.alpha * 100)))
            self.radius.setValue(int(round(ed.s.radius * 2)))
            for w in (self.alpha, self.radius):
                w.blockSignals(False)
            self.alpha.setEnabled(ed.s.pair is not None)
            self.alpha_lbl.setText(f"partner follow  {ed.s.alpha:.2f}" if ed.s.pair
                                   else "partner follow  (no white/pial pair)")
            self.radius_lbl.setText(f"brush radius  {ed.s.radius:.1f} mm")

    ed.controls = Controls()
    return ed.controls


def build_three_view(session, title="surfedit", **kw):
    """A window with coronal, sagittal and axial views and a status panel."""
    from napari.components import ViewerModel
    from napari.qt import QtViewer
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QGridLayout, QLabel, QMainWindow, QWidget

    win = QMainWindow()
    win.setWindowTitle(title)
    central = QWidget()
    grid = QGridLayout(central)
    grid.setContentsMargins(2, 2, 2, 2)
    grid.setSpacing(3)
    viewers, keep = [], []
    for view, (r, c) in (("coronal", (0, 0)), ("sagittal", (0, 1)), ("axial", (1, 0))):
        vm = ViewerModel(title=view)
        qv = QtViewer(vm, show_welcome_screen=False)
        grid.addWidget(qv, r, c)
        viewers.append((vm, view, qv.canvas.native))
        keep.append(qv)
    label = QLabel()
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    label.setStyleSheet("QLabel { background: #262930; color: #e6e6e6; padding: 10px; "
                        "font-family: monospace; font-size: 12px; }")
    from qtpy.QtWidgets import QVBoxLayout
    panel = QWidget()
    panel.setStyleSheet("QWidget { background: #262930; color: #e6e6e6; }")
    vbox = QVBoxLayout(panel)
    vbox.setContentsMargins(0, 0, 0, 0)
    vbox.addWidget(label, 1)
    grid.addWidget(panel, 1, 1)
    grid.setRowStretch(0, 1)
    grid.setRowStretch(1, 1)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    win.setCentralWidget(central)
    win.resize(1400, 1100)
    ed = SurfEditor(session, viewers, status_label=label, **kw)
    vbox.addWidget(make_controls(ed))
    ed.update_status()
    win._surfedit_keep = (keep, ed)  # keep Qt viewers alive
    return win, ed, keep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("volume", help="T1 volume (.mgz, .nii, .nii.gz)")
    ap.add_argument("surfaces", nargs="+", help="FreeSurfer surfaces or GIFTI (.gii)")
    ap.add_argument("--layout", choices=["three", "single"], default="three",
                    help="three linked views (default) or one view")
    ap.add_argument("--radius", type=float, default=6.0, help="brush radius in mm (default 6)")
    ap.add_argument("--coords", choices=["auto", "tkr", "scanner"], default="auto",
                    help="surface coordinate convention (default: auto)")
    ap.add_argument("--mode", choices=list(MODES), default="ambient",
                    help="starting edit mode (default: ambient); m cycles")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="geodesic mode: how much the partner surface follows (0-1, default 1)")
    ap.add_argument("--view", choices=list(VIEWS), default="coronal",
                    help="single layout: starting view")
    ap.add_argument("--radiological", action="store_true", help="patient right on screen left")
    ap.add_argument("--out", default=None, help="output folder (default: next to inputs)")
    ap.add_argument("--recon-cmd", default="auto",
                    help="subject's scripts/recon-all.cmd: on save, also write surfedit_rerun.sh "
                         "to re-run FreeSurfer's derived steps (default: found next to surf/)")
    ap.add_argument("--no-autocheck", action="store_true",
                    help="start with the automatic check off (t toggles it)")
    ap.add_argument("--lip", type=float, default=0.8,
                    help="Lipschitz bound per step, < 1 (default 0.8)")
    args = ap.parse_args(argv)

    vol = Volume(args.volume)
    surfs = [Surface(p, vol, args.coords) for p in args.surfaces]
    for s in surfs:
        print(f"{s.name}: {len(s.ras)} vertices — {s.coord_note}")
    session = EditSession(vol, surfs, radius=args.radius, lip=args.lip, mode=args.mode,
                          alpha=args.alpha)
    rc = None
    if args.recon_cmd == "auto":
        cand = Path(args.surfaces[0]).resolve().parent.parent / "scripts" / "recon-all.cmd"
        rc = cand if cand.exists() else None
    elif args.recon_cmd:
        rc = Path(args.recon_cmd)
    session.recon_cmd = rc
    print(f"re-run script on save: {'from ' + str(rc) if rc else 'off (no recon-all.cmd found)'}")
    if session.pair:
        b = session.link_baseline()
        print(f"white/pial link as loaded: tilt median {b['tilt_deg'][50]:.0f} deg, "
              f"95th pct {b['tilt_deg'][95]:.0f}; inverted columns {b['inverted_columns']}")
    kw = dict(radiological=args.radiological, outdir=args.out,
              autocheck=not args.no_autocheck)
    if args.layout == "single":
        viewer = napari.Viewer(title="surfedit")
        ed = SurfEditor(session, [(viewer, args.view, viewer.window._qt_viewer.canvas.native)], **kw)
        viewer.window.add_dock_widget(make_controls(ed), name="surfedit", area="right")
        napari.run()
    else:
        from napari.qt import get_qapp
        app = get_qapp()
        win, ed, keep = build_three_view(session, **kw)
        win.show()
        app.exec_() if hasattr(app, "exec_") else app.exec()


if __name__ == "__main__":
    main()
