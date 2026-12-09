# surfedit — interactive cortical surface editing (napari prototype)

Drag a surface outline on a T1 slice. The surface follows the cursor.

The window shows three views at once: coronal, sagittal and axial. Each view keeps its own zoom and pan. Shift + mouse move in one view moves the other two views' slices through the point under the cursor; crosshair lines show where the other planes cut. Grabbing an outline makes the other views jump to the grab point (`j` toggles this), and the edit, the brush and the outlines update live in all three. `--layout single` gives one large view instead.

![three views](screenshots/three_views_real.png)

Three edit modes, switched with `m`:

| Mode | What moves | Guarantee |
|---|---|---|
| `ambient` (default) | everything inside a ball of radius R, on all loaded surfaces (linked) | the map is injective; the mesh can show micro-crossings where surfaces already nearly touch |
| `geodesic` | the picked surface, within distance R along that surface (one sulcal bank); its partner surface follows the tangential motion by the "partner follow" slider α (default 1) | none for crossings: checked after each edit; the partner never folds |
| `vertex` | the nearest vertex of the picked triangle only, by the cursor displacement (no regularization) | none: checked after each edit |

After every edit, in every mode, a local collision check runs. New crossings are marked in magenta and reported in the status line. Crossings already present in the surfaces as loaded are ignored, and new ones within 2 mm of an old one are reported as "at a pre-existing tangle". Press `t` to switch it off or on while editing, or start with `--no-autocheck`. `k` still checks on demand.

**Caveat (found on real data).** The ambient map is injective, but the mesh only moves its vertices; triangle interiors are interpolated. Where FreeSurfer's pial banks already nearly touch (typically 0.03–0.14 mm apart), that interpolation error (tens of µm) can push one bank through the other. So "no crossings" holds for the map, not always for the mesh. See "Measured" below.

![modes](screenshots/modes_comparison.png)

*The mode comparison above was made before the partner surface followed in geodesic mode (α = 0).*

## The white–pial link

FreeSurfer's white and pial share one mesh: vertex i of the pial is vertex i of the white, and labels on the pial come from the white. The index link cannot break here (no vertex is added, removed or reordered), but its geometry can: an edit can tilt the white→pial link, slide one surface relative to the other, or invert a column (the prism between a white triangle and its pial triangle).

- **Baseline.** On load, the link is measured for every vertex (length, tilt against the white normal, tangential offset) and every column. FreeSurfer's own links are far from normal (on the test subject: tilt median 19°, 95th percentile 46°; 2.5% of columns already inverted), so the tool only reports and shows *changes*.
- **Partner follows (geodesic mode).** With a white/pial pair loaded, the partner surface follows the tangential part of the motion, scaled by α (slider, `--alpha`). The picked column is transferred exactly, through the affine map between the picked triangle and its partner triangle. The partner then moves by that amount under its own geodesic falloff (radius scaled by the local partner/picked size ratio), sliding on itself and snapped back onto its own surface, so it keeps its shape. A fold guard halves the slide around any partner triangle that would flip, so the partner never folds; the slide is capped at 0.45 × its radius ("follow capped" in the status). Vertices where the pial is pinned to the white (medial wall) do not slide. The normal part of the motion only changes thickness, kept ≥ 0.3 mm along the link; when that clamp engages, the grabbed point stops short of the cursor (the status says "thickness clamped"). Pial edits slide the white; white edits slide the pial.
- **Display.** Outline segments shade toward magenta where an edit tilted the link by more than 5° (full magenta at 25°) or inverted a column. Hovering an outline (or dragging) shows the point's partner on the other surface and the link between them, in every view.
- **Report.** After each edit the status panel gives the largest tilt change, new inverted columns, how far the partner slid, flipped partner triangles, and thickness clamps.

Simpler designs were tried and rejected on the real subject: copying the tangential motion vertex by vertex onto the white (with or without area scaling, or via the per-vertex Jacobian, or via the barycentric correspondence) folded the white (110–325 flipped triangles over 20 edits) because the white is much smaller than the pial under gyral crowns.

## After editing: FreeSurfer re-run script

Edited surfaces make everything FreeSurfer derived from them stale (cortex label, sphere and registration, parcellations, curvature, thickness, ribbon, aparc+aseg, stats). If the subject's `scripts/recon-all.cmd` is found next to `surf/` (or given with `--recon-cmd`), pressing `w` also writes `surfedit_rerun.sh` and `compare_parc.py`. The script never modifies the original subject. It:

1. copies the original subject to a new subject folder in `$SUBJECTS_DIR`, by default `<subject>_surfedit` (set `NEW_SUBJ` to choose another name);
2. installs the edited surfaces in the copy; the edited white also replaces `?h.white.preaparc`, because in FreeSurfer 7 the sphere chain starts from it;
3. re-runs, in the copy, that subject's own recorded commands from `CortexLabel` onward, for the edited hemisphere, plus the both-hemisphere volume and stats steps. It never re-runs surface placement (`mris_place_surface --white/--pial`, `mris_make_surfaces`): the edited surfaces are final;
4. compares the original and new parcellations vertex by vertex (changed vertices, per-region Dice), saved in the copy's `stats/`.

```bash
export SUBJECTS_DIR=/path/to/subjects     # with FreeSurfer sourced
DRY_RUN=1 bash edits/surfedit_rerun.sh    # print the commands only
bash edits/surfedit_rerun.sh              # creates $SUBJECTS_DIR/sub-01_surfedit
```

Before running the steps, the script restores a missing `?h.pial → ?h.pial.T1` link in the copy (copying a subject folder often loses symlinks) and checks that both hemispheres' white and pial exist. If a step fails, fix the cause and resume in the existing copy:

```bash
START_AT="Cortical ribbon mask" bash edits/surfedit_rerun.sh
```

Running again into an existing copy without `START_AT` is refused; remove the copy or set another `NEW_SUBJ` to start over.

Working directories are not recorded in `recon-all.cmd` for most steps; they come from a FreeSurfer 7 table plus the file's own `cd` lines. Generated from a FreeSurfer 7.4.1 `recon-all.cmd` and tested against stubbed commands (`test_rerun.py`); not yet run with real FreeSurfer. `fs_rerun.py` also works from the command line.

## Install and run

```bash
pip install "napari[pyqt]" nibabel scipy scikit-image
python make_synthetic.py synthetic                 # optional test case
python surfedit_napari.py synthetic/T1.mgz synthetic/lh.white synthetic/lh.pial
```

On a FreeSurfer subject:

```bash
python surfedit_napari.py $SUBJ/mri/T1.mgz $SUBJ/surf/lh.white $SUBJ/surf/lh.pial --out edits/
```

Tested with napari 0.10, Python 3.13, PyQt6.

## Controls

| Input | Action |
|---|---|
| drag on/near an outline | move the surface (live preview in every view) |
| Shift + mouse move | move the other views' slices through the point under the cursor |
| drag elsewhere | pan this view |
| wheel | zoom this view |
| slider, or Left/Right arrow keys | change this view's slice |
| `m` | cycle mode: ambient, geodesic, vertex |
| `v` | single layout: cycle view sagittal, coronal, axial (keeps the zoom and goes through the cursor) |
| `j` | three views: other views jump to the grab point when you grab an outline (on by default) |
| sliders (status panel, or dock in single layout) | partner follow α (geodesic mode), brush radius |
| `r` / `e` | brush radius −/+ 0.5 mm (Shift: 2 mm). `-` / `=` also work |
| `u` | undo |
| `l` | ambient mode: linked (all surfaces move) / unlinked (picked surface only) |
| `t` | automatic check after each edit: on / off |
| `k` | check intersections near all edits now; jumps to the first |
| `n` | next intersection |
| `w` | write edited surfaces and the edit log |

Keys work in whichever view has the focus (click a view, or hover it after a click). The brush circle turns cyan when an outline is in reach. In the other views, the circle is where the brush sphere cuts their plane, so it shrinks and disappears as their slice moves away from the brush. In ambient mode it turns orange when the drag is longer than the radius; a larger brush gives a smoother edit. In vertex mode the circle shrinks to a small marker, since the radius is not used.

Letter keys avoid napari's own layer shortcuts (C, X, Y, Z, O, A, S, P, digits). Radius keys are letters so they work on any keyboard layout.

## Options

- `--layout three|single` three linked views (default) or one view.
- `--mode ambient|geodesic|vertex` starting mode (default ambient).
- `--alpha` geodesic mode: how much the partner surface follows, 0–1 (default 1).
- `--recon-cmd` the subject's `scripts/recon-all.cmd`, for the re-run script (default: found next to `surf/`; empty to disable).
- `--radius` brush radius in mm (default 6).
- `--coords auto|tkr|scanner` surface coordinates. `auto` uses `c_ras` from the surface's volume_info, then from the `.mgz`. GIFTI is taken as scanner RAS. The console prints the choice for each surface. Check the outlines sit on the T1.
- `--view` (single layout), `--radiological`, `--out`.
- `--lip` Lipschitz bound per step (default 0.8, must be < 1).
- `--no-autocheck` start with the automatic check off (`t` toggles it).

## Output

- `lh.white.edited`, `lh.pial.edited` (or `*.edited.gii`). Same faces and vertex order as the input. volume_info is kept, so labels and overlays still map by index.
- `surfedit_log.edited.json`: every edit with its mode, plus the link baseline. Ambient edits are stored as (p, D, R, lip): a map of space that `surfedit_core.replay(X, edits)` re-applies to any points in the same space, for example a midthickness surface. Geodesic and vertex edits are stored as per-vertex displacements of each surface they moved; `replay(X, edits, surface_name="lh.pial")` applies those to that surface.
- `surfedit_rerun.sh`, `compare_parc.py`: see "After editing" above.

## How an ambient edit works

An ambient edit is not a vertex move. It is a map of space applied to every loaded surface:

  x → x + d · ψ(|x − c| / R),  ψ(r) = (1 − r²)³ for r < 1, else 0.

- ψ is C² with compact support, and flat at the centre.
- Its largest slope is 96 / (25√5) ≈ 1.717 at r = 1/√5. The displacement therefore has Lipschitz constant L = 1.717 |d| / R.
- If L < 1, the step is injective: |x − y| = |u(x) − u(y)| ≤ L|x − y| forces x = y. It is also orientation preserving.
- A drag p → q is split into n steps with L ≤ 0.8. Each step is centred on the current position of the grabbed point. The composition is still a diffeomorphism.
- The mesh interpolates between vertices, so the picked mesh point would land slightly short of the cursor. The drag vector is adjusted (a few secant steps) until it lands within 0.01 mm. Each step is still injective.

Only vertices within R of the segment [p, q] can move. That keeps each mouse move cheap.

## How a geodesic edit works

On press, a Dijkstra search along mesh edges finds the vertices of the picked surface within distance R of the picked point. Each moves by w · D with w = ψ(g / R), g its distance along the surface. The displacement is linear in D, so one gain (1 / weight of the picked point) makes the picked point land exactly on the cursor. Edge paths overestimate true geodesic distance by roughly 5–15%, so the effective radius is a little smaller than R.

## How a vertex edit works

The vertex of the picked triangle with the largest barycentric weight moves by the cursor displacement. Nothing else moves.

## Collision check

Any new crossing involves a changed triangle, and a changed triangle has a moved vertex. The check therefore tests all triangles, on all surfaces, within (2 mm + the longest edge of the changed triangles) of the moved vertices.

## Measured on a real FreeSurfer subject (lh.white + lh.pial.T1, 129k vertices each)

- Surfaces align with the T1 using c_ras from volume_info (T1 median 88 at white vertices, 54 at pial).
- The input surfaces already contain 36 white–pial crossing pairs, all in one spot (scanner RAS −28.5, −48.6, −15.2; tkRAS −23.1, −62.1, −8.4).
- 30 random 1–3 mm drags per mode, R = 6 mm:

| Mode | Vertices moved (median) | Edits with new crossings | Per mouse move | Check after release |
|---|---|---|---|---|
| ambient | 557 | 19/30 (all pial–pial, median depth 11 µm, p95 69 µm, max 0.2 mm) | 10 ms | ~230 ms |
| geodesic | 134 | 7/30 | 5 ms | ~120 ms |
| vertex | 1 | 9/30 | 5 ms | ~70 ms |

- A larger brush makes the ambient micro-crossings shallower (median 4 µm at R = 15 mm) but more frequent (26/30), since it reaches more near-touching banks.
- Shrinking each crossing edit to its largest crossing-free fraction was tried and rejected: it kept a median of 9% of the drag.
- Saving: faces identical, untouched vertices bit-identical, volume_info kept.
- `test_real.py SUBJDIR` reruns these checks on a folder with T1.mgz, lh.white, lh.pial.T1.

Link preservation, 30 pial edits of each kind, R = 6 mm (`measure_modes.py SUBJDIR`). Link deviation is the angle between each edited vertex's link and the original link at its (possibly slid) white location:

| Edit kind | Mode | Link deviation p50 / p95 / max (°) | White flips | New inverted columns | Max white slide (mm) | Edits with new crossings |
|---|---|---|---|---|---|---|
| random direction | ambient | 1.2 / 18.4 / 77 | 0 | 61 | 0.00 | 17/30 |
| random direction | geodesic α=0 | 2.8 / 30.0 / 105 | 0 | 206 | 0.00 | 18/30 |
| random direction | geodesic α=0.5 | 1.7 / 22.2 / 79 | 0 | 173 | 2.33 | 18/30 |
| random direction | geodesic α=1 | 2.1 / 22.3 / 73 | 0 | 166 | 3.11 | 18/30 |
| random direction | vertex | 25.6 / 53.5 / 87 | 0 | 66 | 0.00 | 10/30 |
| along pial normal | ambient | 1.1 / 18.1 / 129 | 0 | 55 | 0.00 | 15/30 |
| along pial normal | geodesic α=0 | 2.5 / 27.3 / 125 | 0 | 194 | 0.00 | 17/30 |
| along pial normal | geodesic α=0.5 | 1.4 / 23.7 / 79 | 0 | 211 | 2.15 | 16/30 |
| along pial normal | geodesic α=1 | 1.9 / 25.0 / 78 | 0 | 211 | 2.93 | 16/30 |
| along pial normal | vertex | 20.5 / 71.6 / 125 | 0 | 60 | 0.00 | 11/30 |

Partner following (α > 0) cuts the 95th-percentile link deviation by about a quarter and the worst case by about a third compared with α = 0, with no white folds and no extra crossings. α = 0.5 does about as well as α = 1. Ambient keeps links best but changes the white's shape. The crossings are pial–pial micro-crossings at near-touching banks, in every mode.

## Measured (synthetic data)

- Landing error of the picked point: < 0.01 voxel for R ≥ 3 mm. At R = 2 mm (two edge lengths) up to 0.4 voxel.
- Linked ambient edits: zero new intersections in every test (no near-touching banks in the synthetic data). Unlinked or vertex-mode drags through the white are detected.
- Geodesic with partner following: the partner stays on its surface (to within rounding), no flipped triangles, exact landing, undo and replay exact for both surfaces; thickness clamp holds at 0.3 mm.
- Sulcus test (pial banks 3.6 mm apart in space, > 8 mm along the surface; 2 mm drag, R = 6 mm): ambient moves the facing bank 0.52 mm and the white up to 1.2 mm; geodesic moves neither; vertex moves exactly one vertex.
- ~200k vertices per surface, two surfaces: 16 ms per mouse move in ambient mode (update and reslice), 155 ms per local collision check.
- ~270k vertices per surface, geodesic mode: ~50 ms graph search on press (~170 ms on the first press, which builds the edge list), 10 ms per mouse move, ~200 ms auto-check.

## Limitations

- Drags are in the slice plane. Out-of-plane edits need another view.
- No remeshing. Long drags stretch triangles, and stretched triangles show as corners in the outline.
- Ambient: the ball is Euclidean. Across a narrow sulcus the opposite bank moves too. It cannot cross, but it follows. Use a radius below the sulcal gap, or geodesic mode.
- Geodesic and vertex modes can create crossings (the auto-check reports them). Vertex mode easily makes spikes and folded triangles.
- Ambient mode can leave micro-crossings in the mesh where surfaces already nearly touch (see the caveat above). They are typically µm-deep. FreeSurfer's `mris_remove_intersection` is the usual cleanup.
- The check compares triangle pairs with the surfaces as loaded. Near an existing tangle, shifted crossings count as new; they are flagged as "at a pre-existing tangle".
- Linked mode also moves the other surface inside the ball. That is what keeps them nested.
- The guarantee holds for the smooth map. The mesh is its piecewise-linear sample, so keep R at several edge lengths.
- The collision check is local (around edits). It skips triangles that share a vertex, and coplanar overlaps.
- Partner following is approximate away from the picked column: the partner falloff is its own, so the links of vertices near the edge of the region tilt a little.
- The synthetic test data has radial links, which are unrealistically long on sulcal walls (95th percentile 14 mm); it tests mechanics, not anatomy.

## Files

- `surfedit_core.py`: I/O and coordinates, slicing, picking, the map, collision check, session with undo, save.
- `surfedit_napari.py`: the viewer (three linked views, or one view with `--layout single`).
- `make_synthetic.py`: synthetic T1 with a white and pial that share one icosphere mesh (163,842 vertices, like fsaverage), as radial graphs: gentle folding plus five steep sulci, pial banks ~3 mm apart (non-zero c_ras, LIA orientation).
- `fs_rerun.py`: the FreeSurfer re-run script generator. `test_rerun.py RECON_ALL_CMD` tests a generated script against stubbed FreeSurfer commands.
- `measure_modes.py`: link-preservation measurements per mode on a real subject.
- `test_core.py`: core tests. `python test_core.py synthetic`
- `test_gui.py`: single layout, real Qt mouse and key events on the canvas. `xvfb-run -a python test_gui.py synthetic out/`
- `test_gui_three.py`: three-view layout: local zoom and pan, Shift-move linking, jump on grab, brush and live edit in all views, keys from any view. `xvfb-run -a python test_gui_three.py synthetic out/` (add `lh.white lh.pial.T1` for a subject folder).
