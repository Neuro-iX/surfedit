"""Core logic for interactive cortical surface editing (no GUI).

Key idea: an edit is not a vertex move. It is a smooth, compactly supported
ambient map applied to every loaded surface:

    x -> x + d * psi(|x - c| / R)

psi(r) = (1 - r^2)^3 for r < 1, else 0: a C2 bump, flat at the centre,
polynomial in |x|^2. Its largest slope is 96 / (25 sqrt 5) = 1.7173 at
r = 1/sqrt(5), so the displacement u has Lipschitz constant |d| * 1.7173 / R. When that is < 1, x + u(x) is injective (and a
diffeomorphism of R^3). A drag p -> q is split into n such steps, each
re-centred on the moving grabbed point, so the grabbed point lands exactly on q.
The composition is still a diffeomorphism. Applied to white and pial together,
it cannot create crossings within or between them (up to piecewise-linear
discretisation of the mesh; keep R at several edge lengths).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_geometry, write_geometry
from scipy.spatial import cKDTree

PSI_MAX_SLOPE = 96.0 / (25.0 * np.sqrt(5.0))  # max |psi'(r)|, at r = 1/sqrt(5)


# ----------------------------------------------------------------------------
# Kernel and deformation
# ----------------------------------------------------------------------------
def psi(r):
    """C2 compactly supported bump (1 - r^2)^3; r = distance / R."""
    r = np.clip(r, 0.0, 1.0)
    return (1.0 - r * r) ** 3


def drag_steps(p, D, R, lip=0.8):
    """Split drag p -> p + D into steps of Lipschitz constant <= lip (< 1).

    Returns (centers (n, 3), d (3,)): step k moves x by d * psi(|x - c_k| / R).
    """
    p = np.asarray(p, float)
    D = np.asarray(D, float)
    if not 0 < lip < 1:
        raise ValueError("lip must be in (0, 1) to guarantee injectivity")
    smax = lip * R / PSI_MAX_SLOPE
    n = max(1, int(np.ceil(np.linalg.norm(D) / smax)))
    d = D / n
    centers = p + np.arange(n)[:, None] * d
    return centers, d


def apply_steps(X, centers, d, R):
    """Apply the composed map to points X (m, 3). Returns a new array."""
    X = np.array(X, float, copy=True)
    for c in centers:
        r = np.linalg.norm(X - c, axis=1) / R
        m = r < 1.0
        if m.any():
            X[m] += psi(r[m])[:, None] * d
    return X


def near_segment(X, p, q, R):
    """Mask of points within R of segment [p, q] (the only points a drag can move)."""
    pq = q - p
    L2 = float(pq @ pq)
    t = np.zeros(len(X)) if L2 == 0 else np.clip((X - p) @ pq / L2, 0.0, 1.0)
    proj = p + t[:, None] * pq
    return np.linalg.norm(X - proj, axis=1) < R


def replay(X, edits, surface_name=None):
    """Re-apply logged edits to points X.

    Ambient edits are maps of space: they apply to any points in the same space
    (to all surfaces they moved, or to anything if surface_name is None).
    Geodesic and vertex edits are per-vertex displacements: they apply only to
    the named surface (X must have that surface's vertices).
    """
    X = np.array(X, float, copy=True)
    for e in edits:
        mode = e.get("mode", "ambient")
        if mode == "ambient":
            if surface_name is not None and surface_name not in e["surfaces"]:
                continue
            centers, d = drag_steps(e["p"], e["D"], e["R"], e["lip"])
            m = near_segment(X, np.asarray(e["p"]), np.asarray(e["p"]) + e["D"], e["R"])
            X[m] = apply_steps(X[m], centers, d, e["R"])
        elif "moves" in e:
            mv = e["moves"].get(surface_name)
            if mv:
                X[np.asarray(mv["vertices"], int)] += np.asarray(mv["delta"], float)
        elif surface_name == e.get("surface"):       # older log format
            X[np.asarray(e["vertices"], int)] += np.asarray(e["delta"], float)
    return X


# ----------------------------------------------------------------------------
# Volume and surfaces
# ----------------------------------------------------------------------------
class Volume:
    """T1 volume reoriented to the closest canonical (RAS) voxel axes."""

    def __init__(self, path):
        img = nib.load(str(path))
        self.path = Path(path)
        self.c_ras = None
        if isinstance(img, nib.MGHImage):
            h = img.header
            self.c_ras = (h.get_vox2ras() @ np.linalg.inv(h.get_vox2ras_tkr()))[:3, 3]
        nii = nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine)
        canon = nib.as_closest_canonical(nii)
        self.data = np.asanyarray(canon.dataobj)
        self.affine = canon.affine  # canonical voxel -> scanner RAS (mm)
        self.inv_affine = np.linalg.inv(self.affine)
        self.zooms = np.array(canon.header.get_zooms()[:3], float)

    def ras_to_vox(self, X):
        return X @ self.inv_affine[:3, :3].T + self.inv_affine[:3, 3]

    def vox_to_ras(self, V):
        return V @ self.affine[:3, :3].T + self.affine[:3, 3]

    def vec_vox_to_ras(self, D):
        return D @ self.affine[:3, :3].T


class Surface:
    """A triangle mesh, held in scanner RAS (mm). Vertex count and order never change."""

    def __init__(self, path, volume: Volume, coords="auto"):
        self.path = Path(path)
        self.name = self.path.name
        self.is_gifti = self.path.suffix.lower() == ".gii"
        self.meta, self.gii = {}, None
        if self.is_gifti:
            self.gii = nib.load(str(path))
            pts = self.gii.agg_data("NIFTI_INTENT_POINTSET")
            tri = self.gii.agg_data("NIFTI_INTENT_TRIANGLE")
            native = np.asarray(pts, float)
            self.faces = np.asarray(tri, np.int64)
        else:
            native, faces, self.meta = read_geometry(str(path), read_metadata=True)
            native = native.astype(float)
            self.faces = faces.astype(np.int64)

        # offset such that scanner RAS = native + offset
        meta_cras = np.asarray(self.meta["cras"], float) if "cras" in self.meta else None
        if coords == "scanner":
            self.offset, how = np.zeros(3), "scanner RAS (as requested)"
        elif coords == "tkr":
            src = meta_cras if meta_cras is not None else volume.c_ras
            if src is None:
                raise ValueError(f"{self.name}: tkr requested but no c_ras available "
                                 "(no volume_info in surface, volume is not .mgz)")
            self.offset, how = src, "tkRAS (as requested)"
        elif self.is_gifti:
            self.offset, how = np.zeros(3), "scanner RAS (GIFTI default)"
        elif meta_cras is not None:
            self.offset, how = meta_cras, "tkRAS + c_ras from surface volume_info"
        elif volume.c_ras is not None:
            self.offset, how = volume.c_ras, "tkRAS + c_ras from the .mgz volume"
        else:
            self.offset, how = np.zeros(3), "scanner RAS (no c_ras found: check alignment!)"
        self.coord_note = how
        self.ras = native + self.offset
        self.ras0 = self.ras.copy()  # as loaded

    def native(self):
        return self.ras - self.offset

    def save(self, path):
        path = Path(path)
        if self.is_gifti:
            img = self.gii
            for da in img.darrays:
                if da.intent == nib.nifti1.intent_codes["NIFTI_INTENT_POINTSET"]:
                    da.data = self.native().astype(np.float32)
            nib.save(img, str(path))
        else:
            write_geometry(str(path), self.native().astype(np.float32),
                           self.faces.astype(np.int32),
                           create_stamp="edited with surfedit",
                           volume_info=self.meta if self.meta else None)
        return path


# ----------------------------------------------------------------------------
# Slicing and picking (in canonical voxel coordinates)
# ----------------------------------------------------------------------------
@dataclass
class Section:
    """Intersection of one mesh with the plane vox[axis] == s."""
    P1: np.ndarray        # (k, 3) segment starts (voxel coords)
    P2: np.ndarray        # (k, 3) segment ends
    face: np.ndarray      # (k,) face index
    abc: np.ndarray       # (k, 3) vertex ids: P1 on edge a-b, P2 on edge a-c
    t: np.ndarray         # (k, 2) edge parameters for P1, P2


def slice_mesh(vox, faces, axis, s):
    d = vox[:, axis] - s
    df = d[faces]
    pos = df >= 0
    npos = pos.sum(1)
    cross = (npos == 1) | (npos == 2)
    fi = np.nonzero(cross)[0]
    if len(fi) == 0:
        z = np.zeros((0, 3))
        return Section(z, z, fi, np.zeros((0, 3), np.int64), np.zeros((0, 2)))
    pc, fc = pos[fi], faces[fi]
    lone = np.where(npos[fi] == 1, pc.argmax(1), pc.argmin(1))
    r = np.arange(len(fi))
    a, b, c = fc[r, lone], fc[r, (lone + 1) % 3], fc[r, (lone + 2) % 3]
    t1 = d[a] / (d[a] - d[b])
    t2 = d[a] / (d[a] - d[c])
    P1 = vox[a] + t1[:, None] * (vox[b] - vox[a])
    P2 = vox[a] + t2[:, None] * (vox[c] - vox[a])
    return Section(P1, P2, fi, np.stack([a, b, c], 1), np.stack([t1, t2], 1))


@dataclass
class Pick:
    surf: int
    point_vox: np.ndarray
    dist: float
    verts: np.ndarray     # (3,) vertex ids of the face
    bary: np.ndarray      # (3,) barycentric weights of the picked point


def pick_on_section(sec: Section, c):
    """Closest point to c (voxel coords, in plane) on a section's segments."""
    if len(sec.face) == 0:
        return None
    v = sec.P2 - sec.P1
    L2 = np.einsum("ij,ij->i", v, v)
    u = np.where(L2 > 0, np.einsum("ij,ij->i", c - sec.P1, v) / np.maximum(L2, 1e-20), 0)
    u = np.clip(u, 0, 1)
    P = sec.P1 + u[:, None] * v
    dist = np.linalg.norm(P - c, axis=1)
    k = int(dist.argmin())
    t1, t2 = sec.t[k]
    uk = u[k]
    bary = np.array([(1 - uk) * (1 - t1) + uk * (1 - t2), (1 - uk) * t1, uk * t2])
    return P[k], float(dist[k]), sec.abc[k], bary


# ----------------------------------------------------------------------------
# Collision check
# ----------------------------------------------------------------------------
def _seg_tri(P0, P1, A, B, C, eps=1e-9):
    dirv = P1 - P0
    e1, e2 = B - A, C - A
    h = np.cross(dirv, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-14
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = P0 - A
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", dirv, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def find_intersections(surfaces_ras, surfaces_faces, centers=None, radius=None,
                       chunk=200000):
    """Find intersecting triangle pairs, within and between surfaces.

    If centers/radius are given, only triangles with a vertex within radius of a
    centre are tested (local check after edits). Pairs sharing a vertex on the
    same surface are skipped. Returns a list of (surf_i, face_i, surf_j, face_j).

    Candidate pairs come from centroid distances. The search radius is set by
    the 99th-percentile triangle; the few larger (stretched) triangles are
    queried one by one, so long thin triangles cannot blow up the pair list.
    """
    tris, ids, gfac = [], [], []
    ctree = cKDTree(np.atleast_2d(centers)) if centers is not None and len(centers) else None
    off = 0
    for si, (X, F) in enumerate(zip(surfaces_ras, surfaces_faces)):
        if ctree is not None:
            dmin, _ = ctree.query(X, distance_upper_bound=radius)
            fm = np.isfinite(dmin)[F].any(1)
        else:
            fm = np.ones(len(F), bool)
        fsel = np.nonzero(fm)[0]
        tris.append(X[F[fsel]])
        ids.append(np.stack([np.full(len(fsel), si), fsel], 1))
        gfac.append(F[fsel] + off)          # vertex ids made unique across surfaces
        off += len(X)
    if sum(len(t) for t in tris) == 0:
        return []
    T = np.concatenate(tris)            # (M, 3, 3)
    I = np.concatenate(ids)             # (M, 2): surf, face
    GF = np.concatenate(gfac)           # (M, 3) global vertex ids
    cen = T.mean(1)
    rad = np.linalg.norm(T - cen[:, None], axis=2).max(1)
    tree = cKDTree(cen)
    r_t = float(np.percentile(rad, 99))
    pairs = tree.query_pairs(r=2 * r_t, output_type="ndarray")
    big = np.nonzero(rad > r_t)[0]
    if len(big):
        extra = [np.stack([np.full(len(nb), b_), nb], 1)
                 for b_, nb in zip(big, tree.query_ball_point(cen[big], rad[big] + rad.max()))
                 if len(nb)]
        if extra:
            ex = np.concatenate(extra)
            ex = ex[ex[:, 0] != ex[:, 1]]
            ex.sort(1)
            pairs = np.unique(np.concatenate([pairs.reshape(-1, 2), ex]), axis=0)
    if len(pairs) == 0:
        return []
    out = []
    for s0 in range(0, len(pairs), chunk):
        pr = pairs[s0:s0 + chunk]
        i, j = pr[:, 0], pr[:, 1]
        keep = np.linalg.norm(cen[i] - cen[j], axis=1) <= rad[i] + rad[j]
        i, j = i[keep], j[keep]
        share = (GF[i][:, :, None] == GF[j][:, None, :]).any((1, 2))
        i, j = i[~share], j[~share]
        if len(i) == 0:
            continue
        hit = np.zeros(len(i), bool)
        for (A, B) in ((T[i], T[j]), (T[j], T[i])):
            for e in range(3):
                hit |= _seg_tri(A[:, e], A[:, (e + 1) % 3], B[:, 0], B[:, 1], B[:, 2])
        out += [(int(I[a, 0]), int(I[a, 1]), int(I[b, 0]), int(I[b, 1]))
                for a, b in zip(i[hit], j[hit])]
    return out


# ----------------------------------------------------------------------------
# Geodesic falloff
# ----------------------------------------------------------------------------
def mesh_edges(faces):
    """Unique undirected edges (k, 2). Encoded as int64 keys for a fast unique."""
    E = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    E.sort(1)
    n = int(E.max()) + 1
    keys = np.unique(E[:, 0] * n + E[:, 1])
    return np.stack([keys // n, keys % n], 1)


def geodesic_ball(X, edges, seeds, seed_dist, R):
    """Vertices within graph distance R of a point given by seeds + offsets.

    Dijkstra on mesh edges from a virtual source joined to the seed vertices
    (edge weight = Euclidean distance from the point to each seed). Edge-path
    distance slightly overestimates true geodesic distance (~5-15%), so the
    effective radius is a little smaller than R.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(X)
    w = np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1)
    rows = np.concatenate([edges[:, 0], np.full(len(seeds), n)])
    cols = np.concatenate([edges[:, 1], seeds])
    vals = np.concatenate([w, np.maximum(seed_dist, 1e-9)])
    G = coo_matrix((vals, (rows, cols)), shape=(n + 1, n + 1)).tocsr()
    dist = dijkstra(G, directed=False, indices=n, limit=R)[:n]
    idx = np.nonzero(np.isfinite(dist) & (dist < R))[0]
    return idx, dist[idx]


# ----------------------------------------------------------------------------
# Mesh helpers: normals, vertex-face incidence, snapping onto a surface
# ----------------------------------------------------------------------------
def face_normals(X, faces):
    """Area-weighted face normals (length = 2 x area)."""
    return np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]])


def _unit(V):
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    return V / np.maximum(n, 1e-12)


def vertex_faces(faces, n):
    """Padded vertex -> incident faces table (n, maxdeg), -1 = none."""
    f = faces.ravel()
    order = np.argsort(f, kind="stable")
    counts = np.bincount(f, minlength=n)
    start = np.r_[0, np.cumsum(counts)[:-1]]
    maxdeg = int(counts.max())
    VF = -np.ones((n, maxdeg), np.int64)
    rank = np.arange(len(f)) - np.repeat(start, counts)
    VF[f[order], rank] = order // 3
    return VF


def vertex_normals(X, faces, VF, idx=None, sign=1.0):
    """Unit vertex normals (area-weighted), for all vertices or a subset idx."""
    if idx is None:
        fn = face_normals(X, faces)
        N = np.stack([np.bincount(faces.ravel(), weights=np.repeat(fn[:, d], 3),
                                  minlength=len(X)) for d in range(3)], 1)
        return sign * _unit(N)
    F = VF[idx]                                   # (m, maxdeg)
    valid = F >= 0
    fsel = faces[np.where(valid, F, 0)]           # (m, maxdeg, 3)
    fn = np.cross(X[fsel[..., 1]] - X[fsel[..., 0]], X[fsel[..., 2]] - X[fsel[..., 0]])
    fn[~valid] = 0
    return sign * _unit(fn.sum(1))


def closest_point_on_triangles(P, A, B, C):
    """Closest point on triangle ABC to P, row-wise (Ericson, Real-Time Collision Detection)."""
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = P - B
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = P - C
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        v_in, w_in = vb * denom, vc * denom
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    res = A + ab * v_in[:, None] + ac * w_in[:, None]
    cases = [
        ((d1 <= 0) & (d2 <= 0), A),
        ((d3 >= 0) & (d4 <= d3), B),
        ((d6 >= 0) & (d5 <= d6), C),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + t_ab[:, None] * ab),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + t_ac[:, None] * ac),
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), B + t_bc[:, None] * (C - B)),
    ]
    done = np.zeros(len(P), bool)
    for m, val in cases:
        m = m & ~done
        res[m] = val[m]
        done |= m
    return res


class SurfaceSnapper:
    """Closest point on a fixed copy of a surface, restricted to local triangles
    whose normal agrees with a reference normal (so a point cannot snap onto the
    facing bank of a sulcus)."""

    def __init__(self, X, faces, VF, k=10):
        self.X, self.faces, self.VF, self.k = X.copy(), faces, VF, k
        self.tree = cKDTree(self.X)
        self.fn = _unit(face_normals(self.X, faces))

    def snap(self, Q, ref_normals=None):
        k = min(self.k, len(self.X))
        _, nn = self.tree.query(Q, k=k)
        cand = self.VF[nn].reshape(len(Q), -1)           # (m, k*maxdeg)
        valid = cand >= 0
        c = np.where(valid, cand, 0)
        m, K = c.shape
        tri = self.faces[c.ravel()]
        Pq = np.repeat(Q, K, axis=0)
        cp = closest_point_on_triangles(Pq, self.X[tri[:, 0]], self.X[tri[:, 1]], self.X[tri[:, 2]])
        d = np.linalg.norm(cp - Pq, axis=1).reshape(m, K)
        d[~valid] = np.inf
        if ref_normals is not None:
            agree = (self.fn[c] * ref_normals[:, None, :]).sum(-1) > 0
            d_ok = np.where(agree, d, np.inf)
            use = np.isfinite(d_ok).any(1)
            d = np.where(use[:, None], d_ok, d)
        j = d.argmin(1)
        self._last_face = c[np.arange(m), j]
        return cp.reshape(m, K, 3)[np.arange(m), j]

    def locate(self, Q, ref_normals=None):
        """Closest point on the surface as (face index, barycentric weights)."""
        cp = self.snap(Q, ref_normals)
        f = self._last_face
        A, B, C = (self.X[self.faces[f, k]] for k in range(3))
        v0, v1, v2 = B - A, C - A, cp - A
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        d00, d01, d11, d20, d21 = dot(v0, v0), dot(v0, v1), dot(v1, v1), dot(v2, v0), dot(v2, v1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        bary = np.clip(np.stack([1 - v - w, v, w], 1), 0, 1)
        bary /= bary.sum(1, keepdims=True)
        return f, bary


# ----------------------------------------------------------------------------
# White-pial link metrics
# ----------------------------------------------------------------------------
ACTIVE_MM = 0.05   # links shorter than this (e.g. medial wall, pial pinned to white) are ignored


def link_metrics(W, P, n_w):
    """Per-vertex link (white -> pial) metrics, given unit white normals n_w.

    Returns length, normal component a, tangential offset t (mm) and tilt
    (degrees between the link and the white normal; > 90 = pial behind white).
    """
    L = P - W
    a = np.einsum("ij,ij->i", L, n_w)
    t = np.linalg.norm(L - a[:, None] * n_w, axis=1)
    return {"length": np.linalg.norm(L, axis=1), "a": a, "t": t,
            "tilt": np.degrees(np.arctan2(t, a))}


def column_jacobians(W, P, faces):
    """Smallest corner determinant of each column (prism between a white
    triangle and its pial triangle). <= 0 means the column is inverted."""
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]
    det = lambda a, b, c: np.einsum("ij,ij->i", np.cross(a, b), c)
    out = []
    for S in (W, P):
        for a_, b_, c_ in ((i, j, k), (j, k, i), (k, i, j)):
            out.append(det(S[b_] - S[a_], S[c_] - S[a_], P[a_] - W[a_]))
    return np.min(out, axis=0)


# ----------------------------------------------------------------------------
# Editing session
# ----------------------------------------------------------------------------
MODES = ("ambient", "geodesic", "vertex")
MODE_NOTES = {
    "ambient": "smooth injective map of space; no crossings in linked mode",
    "geodesic": "falloff along the picked surface; partner coupled by alpha",
    "vertex": "moves one vertex only; no regularization; may cross",
}


@dataclass
class _Drag:
    pick: Pick
    p_ras: np.ndarray
    movers: list           # surface indices that move
    snapshot: dict         # surf -> copy of ras at press
    mode: str = "ambient"
    touched: dict = field(default_factory=dict)  # surf -> vertex ids changed
    D_ras: np.ndarray = None
    weights: tuple = None  # (vertex ids, weights) for geodesic / vertex modes
    scale: float = 1.0     # cursor-to-displacement gain (geodesic landing)
    q_ras: np.ndarray = None
    coupled: dict = None   # geodesic coupling data (partner, link dirs, snapper, alpha)
    clamped: int = 0


class EditSession:
    def __init__(self, volume: Volume, surfaces: list[Surface], radius=4.0, lip=0.8,
                 mode="ambient", alpha=1.0, t_min=0.3):
        self.vol = volume
        self.surfs = surfaces
        self.radius = float(radius)
        self.lip = float(lip)
        self.linked = True
        self.mode = mode
        self.alpha = float(alpha)      # geodesic: partner follows alpha x tangential motion
        self.t_min = float(t_min)      # geodesic: smallest thickness along the link (mm)
        self.vox = [volume.ras_to_vox(s.ras) for s in surfaces]
        self._edges = {}
        self._VF = {}
        self.undo_stack = []
        self.log = []
        self.drag = None
        self.last_preexisting = 0
        self.last_near_tangle = 0
        self.last_link = None
        self.recon_cmd = None          # subject's scripts/recon-all.cmd, for the re-run script
        self.pair = self._find_pair()
        if self.pair:
            self._init_links()

    # --- white / pial pair and their link
    def _find_pair(self):
        """(white index, pial index) if a white and a pial with the same mesh are loaded."""
        w = [i for i, s in enumerate(self.surfs) if "white" in s.name.lower()]
        p = [i for i, s in enumerate(self.surfs) if "pial" in s.name.lower()]
        for iw in w:
            for ip in p:
                if self.surfs[iw].faces.shape == self.surfs[ip].faces.shape and \
                        np.array_equal(self.surfs[iw].faces, self.surfs[ip].faces):
                    return iw, ip
        return None

    def VF(self, i):
        if i not in self._VF:
            self._VF[i] = vertex_faces(self.surfs[i].faces, len(self.surfs[i].ras))
        return self._VF[i]

    def _normal_sign(self, i, X):
        N = vertex_normals(X, self.surfs[i].faces, self.VF(i))
        return 1.0 if np.einsum("ij,ij->", N, X - X.mean(0)) >= 0 else -1.0

    def _init_links(self):
        iw, ip = self.pair
        W0, P0 = self.surfs[iw].ras0, self.surfs[ip].ras0
        F = self.surfs[iw].faces
        self.nsign = {iw: self._normal_sign(iw, W0), ip: self._normal_sign(ip, P0)}
        self.n_w = vertex_normals(W0, F, self.VF(iw), sign=self.nsign[iw])
        m0 = link_metrics(W0, P0, self.n_w)
        self.link0 = m0
        self.active = m0["length"] > ACTIVE_MM
        self.tilt0 = m0["tilt"]
        self.tilt = self.tilt0.copy()
        J = column_jacobians(W0, P0, F)
        act_f = self.active[F].all(1)
        self.jsign = 1.0 if np.median(J[act_f]) >= 0 else -1.0
        self.col0 = self.jsign * J
        self.col = self.col0.copy()
        self.active_faces = act_f
        self._Wcur_faces = None

    def link_baseline(self):
        """Summary of the link as loaded (active columns only)."""
        if not self.pair:
            return None
        a, m = self.active, self.link0
        pct = lambda x: {q: float(np.percentile(x, q)) for q in (50, 90, 95, 99)}
        return {"vertices": int(a.sum()), "length_mm": pct(m["length"][a]),
                "tilt_deg": pct(m["tilt"][a]), "tangential_mm": pct(m["t"][a]),
                "behind_white": int((m["a"][a] < 0).sum()),
                "inverted_columns": int(((self.col0 <= 0) & self.active_faces).sum()),
                "columns": int(self.active_faces.sum())}

    def _update_links(self, changed):
        """Refresh tilt and column state around vertices whose position changed."""
        if not self.pair or changed is None or len(changed) == 0:
            return
        iw, ip = self.pair
        W, P, F = self.surfs[iw].ras, self.surfs[ip].ras, self.surfs[iw].faces
        VF = self.VF(iw)
        # white normals depend on the 1-ring: refresh changed vertices and their neighbours
        fz = VF[changed]
        fz = np.unique(fz[fz >= 0])
        ring = np.unique(F[fz])
        n = vertex_normals(W, F, VF, ring, sign=self.nsign[iw])
        L = P[ring] - W[ring]
        a = np.einsum("ij,ij->i", L, n)
        t = np.linalg.norm(L - a[:, None] * n, axis=1)
        self.tilt[ring] = np.degrees(np.arctan2(t, a))
        self.col[fz] = self.jsign * column_jacobians(W, P, F[fz])

    # --- display helpers
    def sections(self, axis, s):
        return [slice_mesh(v, srf.faces, axis, s) for v, srf in zip(self.vox, self.surfs)]

    def pick(self, axis, s, click_vox, tol_vox):
        c = np.array(click_vox, float)
        c[axis] = s
        best = None
        for si, sec in enumerate(self.sections(axis, s)):
            res = pick_on_section(sec, c)
            if res and res[1] <= tol_vox and (best is None or res[1] < best.dist):
                best = Pick(si, res[0], res[1], res[2], res[3])
        return best

    def partner_point(self, pick):
        """The picked point's counterpart on the paired surface (same face, same weights)."""
        if not self.pair or pick.surf not in self.pair:
            return None
        other = self.pair[1] if pick.surf == self.pair[0] else self.pair[0]
        return other, pick.bary @ self.surfs[other].ras[pick.verts]

    def edges(self, i):
        if i not in self._edges:
            self._edges[i] = mesh_edges(self.surfs[i].faces)
        return self._edges[i]

    # --- dragging
    def begin_drag(self, pick: Pick):
        mode = self.mode
        if mode == "ambient":
            movers = list(range(len(self.surfs))) if self.linked else [pick.surf]
        else:
            movers = [pick.surf]
        coupled = (mode == "geodesic" and self.pair is not None and pick.surf in self.pair
                   and self.alpha > 0)
        if coupled:
            other = self.pair[1] if pick.surf == self.pair[0] else self.pair[0]
            movers = [pick.surf, other]
        p_ras = self.vol.vox_to_ras(pick.point_vox)
        dr = _Drag(pick, p_ras, movers, {i: self.surfs[i].ras.copy() for i in movers}, mode)
        X = dr.snapshot[pick.surf]
        if mode == "geodesic":
            seed_d = np.linalg.norm(X[pick.verts] - p_ras, axis=1)
            idx, g = geodesic_ball(X, self.edges(pick.surf), pick.verts, seed_d, self.radius)
            w = psi(g / self.radius)
            dr.weights = (idx, w)
            # weight of the picked point = barycentric mix of its face's weights
            wf = np.zeros(3)
            pos = {v: k for k, v in enumerate(idx)}
            for k, v in enumerate(pick.verts):
                if v in pos:
                    wf[k] = w[pos[v]]
            dr.scale = 1.0 / max(float(pick.bary @ wf), 0.2)
            if coupled:
                dr.coupled = self._prepare_coupling(dr, other, idx)
        elif mode == "vertex":
            j = int(pick.verts[int(np.argmax(pick.bary))])
            dr.weights = (np.array([j]), np.array([1.0]))
        self.drag = dr

    def _vertex_areas(self, X, i):
        F = self.surfs[i].faces
        fa = 0.5 * np.linalg.norm(face_normals(X, F), axis=1) / 3.0
        return np.bincount(F.ravel(), weights=np.repeat(fa, 3), minlength=len(X))

    def _prepare_coupling(self, dr, other, idx):
        """Data for letting the partner surface follow the tangential motion.

        The picked column is transferred exactly: the tangential motion of the
        picked point (in its triangle's plane) is mapped by the affine map
        between the picked triangle and its partner triangle. The partner then
        moves by that amount under its OWN geodesic falloff (radius scaled by
        the local partner/picked size ratio), tangentially, snapped back onto
        its own surface. A fold guard halves the slide of partner vertices
        around any triangle that would flip, so the partner never folds; the
        slide is also capped at 0.45 x its radius. Partner vertices whose link
        is inactive (pial pinned to white, medial wall) do not slide.
        """
        S, O = dr.pick.surf, other
        iw, ip = self.pair
        F = self.surfs[S].faces
        XS, XO = dr.snapshot[S], dr.snapshot[O]
        fv = dr.pick.verts
        e1, e2 = XS[fv[1]] - XS[fv[0]], XS[fv[2]] - XS[fv[0]]
        nS = _unit(np.cross(e1, e2)) * self.nsign[S]
        Es = np.stack([e1, e2, nS], 1)
        Eo = np.stack([XO[fv[1]] - XO[fv[0]], XO[fv[2]] - XO[fv[0]], np.zeros(3)], 1)
        J = Eo @ np.linalg.inv(Es)
        AS, AO = self._vertex_areas(XS, S), self._vertex_areas(XO, O)
        ratio = np.sqrt(AO[fv].sum() / max(AS[fv].sum(), 1e-12))
        Ro = float(np.clip(self.radius * ratio, 0.5 * self.radius, 1.5 * self.radius))
        o_star = dr.pick.bary @ XO[fv]
        jo, g = geodesic_ball(XO, self.edges(O), fv, np.linalg.norm(XO[fv] - o_star, axis=1), Ro)
        keep = self.active[jo]
        jo, g = jo[keep], g[keep]
        n_o = vertex_normals(XO, F, self.VF(O), jo, sign=self.nsign[O])
        U = np.union1d(idx, jo)
        W, P = dr.snapshot[iw], dr.snapshot[ip]
        L = P[U] - W[U]
        a0 = np.linalg.norm(L, axis=1)
        n_wU = vertex_normals(W, F, self.VF(iw), U, sign=self.nsign[iw])
        u = np.where((a0 > 0.2)[:, None], L / np.maximum(a0, 1e-12)[:, None], n_wU)
        return {"other": O, "J": J, "nS": nS, "Ro": Ro, "jo": jo, "omega": psi(g / Ro),
                "n_o": n_o, "snapper": SurfaceSnapper(XO, F, self.VF(O)),
                "U": U, "u": u, "a0": np.einsum("ij,ij->i", L, u),
                "alpha": self.alpha, "pial_picked": S == ip, "capped": False, "guarded": 0}

    def _follow(self, dr, Dc):
        """Partner positions for cursor displacement Dc (see _prepare_coupling)."""
        c = dr.coupled
        O = c["other"]
        XO = dr.snapshot[O]
        F = self.surfs[O].faces
        T = c["alpha"] * (c["J"] @ (Dc - (Dc @ c["nS"]) * c["nS"]))
        lim = 0.45 * c["Ro"]
        c["capped"] = bool(np.linalg.norm(T) > lim)
        if c["capped"]:
            T = T * lim / np.linalg.norm(T)
        jo, n_o = c["jo"], c["n_o"]
        disp = c["omega"][:, None] * T
        disp -= np.einsum("ij,ij->i", disp, n_o)[:, None] * n_o
        new = XO.copy()
        if len(jo) == 0 or np.linalg.norm(T) < 1e-9:
            c["guarded"] = 0
            return new, jo
        scale = np.ones(len(jo))
        pos = np.full(len(XO), -1)
        pos[jo] = np.arange(len(jo))
        VF = self.VF(O)
        fz = VF[jo]
        fz = np.unique(fz[fz >= 0])
        n_before = face_normals(XO, F[fz])
        for _ in range(7):
            new[jo] = c["snapper"].snap(XO[jo] + scale[:, None] * disp, n_o)
            bad = fz[np.einsum("ij,ij->i", n_before, face_normals(new, F[fz])) <= 0]
            if len(bad) == 0:
                break
            ring = VF[np.unique(F[bad])]
            ring = np.unique(F[ring[ring >= 0]])
            k = pos[ring]
            scale[k[k >= 0]] *= 0.5
        else:
            new[jo] = XO[jo]          # give up following rather than fold
        c["guarded"] = int((scale < 1).sum())
        return new, jo

    def _landed(self, D):
        """Where the picked mesh point lands (RAS) if the map uses drag vector D."""
        dr = self.drag
        snap = dr.snapshot[dr.pick.surf][dr.pick.verts]
        centers, d = drag_steps(dr.p_ras, D, self.radius, self.lip)
        moved = apply_steps(snap, centers, d, self.radius)
        return dr.pick.bary @ moved

    def update_drag(self, target_vox, iters=6, tol=0.01):
        """Move the grabbed point to target_vox (voxel coords, in plane).

        ambient: the map sends the picked point exactly to the target, but the
        mesh interpolates between vertices, which move a little less. So the
        drag vector is adjusted (a few secant-like iterations) until the picked
        mesh point lands on the target. Each map is still injective.
        geodesic: displacement is linear in D with fixed weights, so one gain
        (1 / weight of the picked point) makes it land exactly. With a white /
        pial pair loaded, the partner of each moved vertex follows alpha x the
        tangential part of its motion (perpendicular to the link), and is
        snapped back onto its own surface: the partner surface keeps its shape,
        the link keeps its tilt. The normal part only changes thickness, which
        is kept >= t_min.
        vertex: the nearest vertex of the picked face moves by the cursor
        displacement.
        """
        dr = self.drag
        q = self.vol.vox_to_ras(np.asarray(target_vox, float))
        dr.q_ras = q
        D = q - dr.p_ras
        if dr.mode != "ambient":
            D = D * dr.scale
            dr.D_ras = D
            i = dr.pick.surf
            idx, w = dr.weights
            new_i = dr.snapshot[i][idx] + w[:, None] * D
            if dr.coupled is not None:
                c = dr.coupled
                o = c["other"]
                newO, jo = self._follow(dr, q - dr.p_ras)
                # thickness along the link, kept >= t_min (where it was >= t_min)
                Ui = c["U"]
                Xi = dr.snapshot[i].copy()
                Xi[idx] = new_i
                Pn, Wn = (Xi, newO) if c["pial_picked"] else (newO, Xi)
                a = np.einsum("ij,ij->i", Pn[Ui] - Wn[Ui], c["u"])
                low = (a < self.t_min) & (c["a0"] >= self.t_min)
                if low.any():
                    corr = (self.t_min - a[low])[:, None] * c["u"][low]
                    vl = Ui[low]
                    inS = np.isin(vl, idx)
                    sgnS = 1.0 if c["pial_picked"] else -1.0
                    Xi[vl[inS]] += sgnS * corr[inS]
                    newO[vl[~inS]] -= sgnS * corr[~inS]
                    new_i = Xi[idx]
                dr.clamped = int(low.sum())
                prev = dr.touched.get(o)
                if prev is not None and len(prev):
                    self.surfs[o].ras[prev] = dr.snapshot[o][prev]
                    self.vox[o][prev] = self.vol.ras_to_vox(dr.snapshot[o][prev])
                self.surfs[o].ras[jo] = newO[jo]
                self.vox[o][jo] = self.vol.ras_to_vox(newO[jo])
                dr.touched[o] = jo
            self.surfs[i].ras[idx] = new_i
            self.vox[i][idx] = self.vol.ras_to_vox(new_i)
            dr.touched[i] = idx
            ch = idx if dr.coupled is None else np.union1d(idx, dr.coupled["jo"])
            self._update_links(ch)
            return None
        if np.linalg.norm(D) > 1e-9:
            for _ in range(iters):
                res = q - self._landed(D)
                if np.linalg.norm(res) < tol:
                    break
                moved = self._landed(D) - dr.p_ras
                alpha = np.clip(moved @ D / max(D @ D, 1e-12), 0.2, 1.0)
                D = D + res / alpha
        dr.D_ras = D
        centers, d = drag_steps(dr.p_ras, D, self.radius, self.lip)
        changed_all = []
        for i in dr.movers:
            snap = dr.snapshot[i]
            prev = dr.touched.get(i)
            if prev is not None and len(prev):          # restore last preview
                self.surfs[i].ras[prev] = snap[prev]
            m = np.nonzero(near_segment(snap, dr.p_ras, dr.p_ras + D, self.radius))[0]
            if len(m):
                self.surfs[i].ras[m] = apply_steps(snap[m], centers, d, self.radius)
            changed = m if prev is None else np.union1d(m, prev)
            if len(changed):
                self.vox[i][changed] = self.vol.ras_to_vox(self.surfs[i].ras[changed])
            dr.touched[i] = m
            if self.pair and i in self.pair:
                changed_all.append(changed)
        if changed_all:
            self._update_links(np.unique(np.concatenate(changed_all)))
        return centers

    def end_drag(self, commit=True):
        dr, self.drag = self.drag, None
        if dr is None:
            return None
        if not commit or dr.D_ras is None or np.linalg.norm(dr.D_ras) < 1e-6:
            for i in dr.movers:
                ch = dr.touched.get(i)
                self.surfs[i].ras[:] = dr.snapshot[i]
                self.vox[i] = self.vol.ras_to_vox(self.surfs[i].ras)
                if self.pair and i in self.pair and ch is not None:
                    self._update_links(ch)
            return None
        for i in dr.movers:
            dr.touched.setdefault(i, np.zeros(0, int))
        rec = {i: (dr.touched[i], dr.snapshot[i][dr.touched[i]]) for i in dr.movers}
        self.undo_stack.append(rec)
        entry = {"mode": dr.mode, "p": dr.p_ras.tolist(), "D": dr.D_ras.tolist(),
                 "R": self.radius}
        if dr.mode == "ambient":
            entry.update(lip=self.lip, surfaces=[self.surfs[i].name for i in dr.movers])
        else:
            entry["moves"] = {
                self.surfs[i].name: {
                    "vertices": dr.touched[i].tolist(),
                    "delta": (self.surfs[i].ras[dr.touched[i]] - dr.snapshot[i][dr.touched[i]]).tolist()}
                for i in dr.movers}
            if dr.coupled is not None:
                entry.update(alpha=dr.coupled["alpha"], t_min=self.t_min, clamped=dr.clamped)
        self.log.append(entry)
        self.last_link = self.link_report(rec, dr) if self.pair else None
        return entry

    def undo(self):
        if not self.undo_stack:
            return False
        rec = self.undo_stack.pop()
        self.log.pop()
        changed = []
        for i, (idx, old) in rec.items():
            self.surfs[i].ras[idx] = old
            self.vox[i][idx] = self.vol.ras_to_vox(old)
            if self.pair and i in self.pair:
                changed.append(idx)
        if changed:
            self._update_links(np.unique(np.concatenate(changed)))
        return True

    # --- checks and output
    def link_report(self, rec=None, dr=None):
        """Effect of the last edit (or of rec) on the white-pial link."""
        if not self.pair:
            return None
        rec = rec if rec is not None else (self.undo_stack[-1] if self.undo_stack else None)
        if rec is None:
            return None
        iw, ip = self.pair
        F = self.surfs[iw].faces
        idx = np.unique(np.concatenate([rec[i][0] for i in rec if i in self.pair] or
                                       [np.zeros(0, int)])).astype(int)
        if len(idx) == 0:
            return None
        fz = self.VF(iw)[idx]
        fz = np.unique(fz[fz >= 0])
        act = self.active[idx]
        dtilt = np.abs(self.tilt[idx] - self.tilt0[idx])[act] if act.any() else np.zeros(1)
        new_inv = int(((self.col[fz] <= 0) & (self.col0[fz] > 0) & self.active_faces[fz]).sum())
        out = {"tilt_change_max": float(dtilt.max()), "tilt_change_p95": float(np.percentile(dtilt, 95)),
               "new_inverted_columns": new_inv, "clamped": int(dr.clamped) if dr else 0}
        # partner slide and flipped triangles on the surface that slid (coupled geodesic)
        if dr is not None and dr.coupled is not None:
            o = dr.coupled["other"]
            vid, old = rec[o]
            slide = np.linalg.norm(self.surfs[o].ras[vid] - old, axis=1)
            Xb = self.surfs[o].ras.copy()
            Xb[vid] = old
            fo = self.VF(o)[vid]
            fo = np.unique(fo[fo >= 0])
            n_before = face_normals(Xb, self.surfs[o].faces[fo])
            n_after = face_normals(self.surfs[o].ras, self.surfs[o].faces[fo])
            out.update(partner=self.surfs[o].name,
                       partner_slide_max=float(slide.max()) if len(slide) else 0.0,
                       flipped_triangles=int((np.einsum("ij,ij->i", n_before, n_after) < 0).sum()),
                       follow_capped=dr.coupled["capped"], fold_guarded=dr.coupled["guarded"])
        return out

    def check(self, margin=2.0, last_only=False, tangle_mm=2.0):
        """New intersections near edited vertices (within and between surfaces).

        Returns only crossings that were not present in the surfaces as loaded;
        the number of pre-existing ones still present is kept in
        self.last_preexisting, and the number of new ones within tangle_mm of a
        pre-existing crossing (a shifted tangle, likely) in self.last_near_tangle.

        Any new crossing involves a changed triangle, which has a moved vertex.
        The search radius around moved vertices is margin + the longest edge of
        the changed triangles, so a crossing partner is never missed.
        """
        recs = self.undo_stack[-1:] if last_only else self.undo_stack
        pts, longest = [], 0.0
        for rec in recs:
            for i, (idx, _) in rec.items():
                if not len(idx):
                    continue
                X, F = self.surfs[i].ras, self.surfs[i].faces
                pts.append(X[idx])
                fsel = F[np.isin(F, idx).any(1)]
                if len(fsel):
                    T = X[fsel]
                    e = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max()
                    longest = max(longest, float(e))
        self.last_preexisting = 0
        self.last_near_tangle = 0
        if not pts:
            return []
        pts, rad = np.vstack(pts), margin + longest
        faces = [s.faces for s in self.surfs]
        norm = lambda h: tuple(sorted([(h[0], h[1]), (h[2], h[3])]))
        cur = {norm(h) for h in find_intersections([s.ras for s in self.surfs], faces, pts, rad)}
        # crossings already present in the surfaces as loaded are not the edits' fault
        base = {norm(h) for h in find_intersections([s.ras0 for s in self.surfs], faces, pts, rad)}
        self.last_preexisting = len(cur & base)
        new = sorted(cur - base)
        # moving an existing tangle changes which triangle pairs cross, so new
        # pairs right next to an old crossing are flagged as part of that tangle
        self.last_near_tangle = 0
        if new and base:
            cen = lambda pr: np.mean([self.surfs[s].ras[self.surfs[s].faces[f]].mean(0)
                                      for s, f in pr], axis=0)
            old = np.array([cen(pr) for pr in base])
            d, _ = cKDTree(old).query(np.array([cen(pr) for pr in new]))
            self.last_near_tangle = int((d < tangle_mm).sum())
        return [(a[0], a[1], b[0], b[1]) for a, b in new]

    def save(self, outdir=None, suffix=".edited"):
        written = []
        for s in self.surfs:
            d = Path(outdir) if outdir else s.path.parent
            d.mkdir(parents=True, exist_ok=True)
            stem, ext = (s.path.name[:-4], ".gii") if s.is_gifti else (s.path.name, "")
            written.append(s.save(d / f"{stem}{suffix}{ext}"))
        d = Path(outdir) if outdir else self.surfs[0].path.parent
        logf = d / f"surfedit_log{suffix}.json"
        payload = {"volume": str(self.vol.path), "edits": self.log}
        if self.pair:
            payload["link_baseline"] = self.link_baseline()
        logf.write_text(json.dumps(payload, indent=1))
        written.append(logf)
        script = self._rerun_script(written, d)
        if script:
            written += script
        return written

    def _rerun_script(self, written, outdir):
        """FreeSurfer re-run script for the edited white/pial pair (needs recon_cmd)."""
        if not getattr(self, "recon_cmd", None) or not self.pair:
            return None
        iw, ip = self.pair
        if all(np.array_equal(self.surfs[k].ras, self.surfs[k].ras0) for k in self.pair):
            return None
        hemi = self.surfs[iw].name.split(".")[0]
        if hemi not in ("lh", "rh"):
            return None
        from fs_rerun import make_rerun_script
        p, _ = make_rerun_script(self.recon_cmd, outdir, {hemi: {
            "white": written[iw], "pial": written[ip], "pial_target": self.surfs[ip].name}})
        return [p, p.parent / "compare_parc.py"]
