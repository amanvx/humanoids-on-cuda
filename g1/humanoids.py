# Modified for Windows and native CUDA from Matthew Hamilton, warp-on-metal afdd841 (Apache-2.0).
"""Unitree G1 model and CUDA ray tracer."""
from __future__ import annotations

import argparse
import logging
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "g1"))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache" / "warp"))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True
logging.getLogger("trimesh").setLevel(logging.CRITICAL)  # optional-scipy fallbacks while loading meshes

import newton  # noqa: E402
import newton.utils  # noqa: E402
from PIL import Image  # noqa: E402

NB, NQ = 30, 36
NB_C = wp.constant(NB)
wp.set_device("cuda:0")

def asset():
    return pathlib.Path(newton.utils.download_asset("unitree_g1"))

def g1_builder():
    """One G1 with Newton's G1-example drive settings, the pelvis kinematic, collision as boxes."""
    path = asset() / "urdf" / "g1_29dof_rev_1_0.urdf"
    g1 = newton.ModelBuilder()
    g1.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5)
    g1.default_shape_cfg.mu = 0.75
    g1.add_urdf(str(path), floating=True, collapse_fixed_joints=True, enable_self_collisions=False)
    assert g1.body_count == NB and g1.joint_coord_count == NQ, (g1.body_count, g1.joint_coord_count)
    for i in range(6, g1.joint_dof_count):
        g1.joint_target_ke[i] = float(os.environ.get("G1_KE", 2000.0))
        g1.joint_target_kd[i] = float(os.environ.get("G1_KD", 100.0))
        g1.joint_target_mode[i] = int(newton.JointTargetMode.POSITION)
    g1.body_flags[0] = int(newton.BodyFlags.KINEMATIC)
    # The G1's small links (ankles, wrists) have ~1e-5 kg m^2 of inertia, which XPBD can't hold under a
    # backflip's loads. Add armature to every body, as Newton's own quadruped example does for stability.
    for b in range(g1.body_count):
        g1.body_inertia[b] = wp.mat33(np.asarray(g1.body_inertia[b], np.float32).reshape(3, 3) + np.eye(3, dtype=np.float32) * float(os.environ.get("G1_ARM", 0.01)))
    visual = [(i, g1.shape_body[i], g1.shape_transform[i], g1.shape_scale[i], g1.shape_source[i])
              for i in range(g1.shape_count)
              if g1.shape_source[i] is not None and not (g1.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES))]
    _collision_boxes(g1)
    return g1, visual


def _collision_boxes(b):
    """Each collision mesh becomes the box around its vertices in its own frame (what Newton's G1 example
    gets from approximate_meshes("bounding_box"), whose convex hulls would need scipy)."""
    from newton._src.geometry.utils import compute_shape_radius
    for i in range(b.shape_count):
        if b.shape_type[i] != newton.GeoType.MESH or not (b.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)):
            continue
        v = np.asarray(b.shape_source[i].vertices, np.float32) * np.asarray(b.shape_scale[i], np.float32)
        lo, hi = v.min(0), v.max(0)
        half = np.maximum((hi - lo) / 2, 1e-3)
        b.shape_transform[i] = wp.transform_multiply(b.shape_transform[i], wp.transform(wp.vec3(*((lo + hi) / 2)), wp.quat_identity()))
        b.shape_type[i] = newton.GeoType.BOX
        b.shape_scale[i] = wp.vec3(*half)
        b.shape_source[i] = None
        b.shape_collision_radius[i] = compute_shape_radius(newton.GeoType.BOX, b.shape_scale[i], None)


# ---------------------------------------------------------------- ray tracer
@wp.kernel
def robot_boxes(body_q: wp.array(dtype=wp.transform), body_r: wp.array(dtype=float), grid: int, spacing: float,
                box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3), xf: wp.array(dtype=wp.transform)):
    """Per robot: its bounding box in the rendered layout; per body: its transform in that layout."""
    w = wp.tid()
    off = wp.vec3((float(w % grid) - 0.5 * float(grid - 1)) * spacing,
                  (float(w // grid) - 0.5 * float(grid - 1)) * spacing, 0.0)
    lo = wp.vec3(1.0e9, 1.0e9, 1.0e9)
    hi = wp.vec3(-1.0e9, -1.0e9, -1.0e9)
    for b in range(NB_C):
        X = body_q[w * NB_C + b]
        X = wp.transform(wp.transform_get_translation(X) + off, wp.transform_get_rotation(X))
        xf[w * NB_C + b] = X
        r = body_r[b]
        c = wp.transform_get_translation(X)
        lo = wp.min(lo, c - wp.vec3(r, r, r))
        hi = wp.max(hi, c + wp.vec3(r, r, r))
    box_lo[w] = lo
    box_hi[w] = hi


@wp.func
def slab(ro: wp.vec3, inv: wp.vec3, lo: wp.vec3, hi: wp.vec3, t_max: float):
    t0 = wp.cw_mul(lo - ro, inv)
    t1 = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0[0], t1[0]), wp.min(t0[1], t1[1])), wp.min(t0[2], t1[2]))
    tf = wp.min(wp.min(wp.max(t0[0], t1[0]), wp.max(t0[1], t1[1])), wp.max(t0[2], t1[2]))
    return tf >= wp.max(tn, 0.0) and tn < t_max


@wp.func
def safe_inv(d: wp.vec3):
    return wp.vec3(1.0 / wp.where(wp.abs(d[0]) > 1.0e-9, d[0], 1.0e-9),
                   1.0 / wp.where(wp.abs(d[1]) > 1.0e-9, d[1], 1.0e-9),
                   1.0 / wp.where(wp.abs(d[2]) > 1.0e-9, d[2], 1.0e-9))


@wp.func
def trace(ro: wp.vec3, rd: wp.vec3, t_max: float, any_hit: bool, grid: int, spacing: float,
          xf: wp.array(dtype=wp.transform), meshes: wp.array(dtype=wp.uint64),
          mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3),
          box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3)):
    """Walk the robot grid along the ray (Amanatides-Woo), testing each cell's robot and its neighbours'.
    A robot's bodies are tested in their own frames against their shared meshes."""
    half = 0.5 * float(grid) * spacing
    inv = safe_inv(rd)
    best = t_max
    best_n = wp.vec3(0.0, 0.0, 1.0)
    hit = int(-1)
    lo = wp.vec3(-half - spacing, -half - spacing, -0.2)
    hi = wp.vec3(half + spacing, half + spacing, 3.2)
    t0v = wp.cw_mul(lo - ro, inv)
    t1v = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0v[0], t1v[0]), wp.min(t0v[1], t1v[1])), wp.max(wp.min(t0v[2], t1v[2]), 0.0))
    tf = wp.min(wp.min(wp.max(t0v[0], t1v[0]), wp.max(t0v[1], t1v[1])), wp.min(wp.max(t0v[2], t1v[2]), t_max))
    if tn > tf:
        return best, best_n, hit
    p = ro + rd * tn
    cx = int(wp.floor((p[0] + half) / spacing))
    cy = int(wp.floor((p[1] + half) / spacing))
    sx = int(1)
    if rd[0] < 0.0:
        sx = -1
    sy = int(1)
    if rd[1] < 0.0:
        sy = -1
    nx = (float(cx + wp.max(sx, 0)) * spacing - half - ro[0]) * inv[0]
    ny = (float(cy + wp.max(sy, 0)) * spacing - half - ro[1]) * inv[1]
    dx = spacing * wp.abs(inv[0])
    dy = spacing * wp.abs(inv[1])
    t_cell = tn
    steps = int(0)
    while t_cell <= wp.min(tf, best) and steps < 4 * grid + 8:
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                gx = cx + ox
                gy = cy + oy
                if gx >= 0 and gx < grid and gy >= 0 and gy < grid:
                    w = gy * grid + gx
                    if slab(ro, inv, box_lo[w], box_hi[w], best):
                        for b in range(NB_C):
                            m = meshes[b]
                            if m != wp.uint64(0):
                                X = xf[w * NB_C + b]
                                Xi = wp.transform_inverse(X)
                                lro = wp.transform_point(Xi, ro)
                                lrd = wp.transform_vector(Xi, rd)
                                if slab(lro, safe_inv(lrd), mlo[b], mhi[b], best):
                                    q = wp.mesh_query_ray(m, lro, lrd, best)
                                    if q.result and q.t > 1.0e-4 and q.t < best:
                                        best = q.t
                                        best_n = wp.normalize(wp.transform_vector(X, q.normal))
                                        hit = w * NB_C + b
        if any_hit and hit >= 0:
            return best, best_n, hit
        if nx < ny:
            t_cell = nx
            nx += dx
            cx += sx
        else:
            t_cell = ny
            ny += dy
            cy += sy
        steps += 1
    return best, best_n, hit


@wp.kernel
def render(width: int, height: int, eye: wp.vec3, fwd: wp.vec3, right: wp.vec3, up: wp.vec3, focal: float,
           light: wp.vec3, grid: int, spacing: float, xf: wp.array(dtype=wp.transform), meshes: wp.array(dtype=wp.uint64),
           mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3),
           box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3), img: wp.array(dtype=float)):
    tid = wp.tid()
    px = tid % width
    py = tid // width
    u = (float(px) + 0.5 - 0.5 * float(width)) / focal
    v = (0.5 * float(height) - float(py) - 0.5) / focal
    rd = wp.normalize(fwd + right * u + up * v)
    t_ground = float(1.0e6)
    if rd[2] < -1.0e-6:
        t_ground = -eye[2] / rd[2]
    t, n, s = trace(eye, rd, t_ground, False, grid, spacing, xf, meshes, mlo, mhi, box_lo, box_hi)
    sky = 0.02 + 0.10 * wp.max(rd[2] + 0.15, 0.0)
    col = sky
    if s >= 0 or t_ground < 1.0e6:
        p = eye + rd * t
        albedo = float(0.11)
        spec = float(0.0)
        if s >= 0:
            if wp.dot(n, rd) > 0.0:
                n = -n
            albedo = 0.78
            h = wp.normalize(light - rd)
            spec = 0.30 * wp.pow(wp.max(wp.dot(n, h), 0.0), 48.0)
        else:
            n = wp.vec3(0.0, 0.0, 1.0)
            gx = wp.abs(p[0] - wp.round(p[0]))
            gy = wp.abs(p[1] - wp.round(p[1]))
            if wp.min(gx, gy) < 0.012:
                albedo = 0.16
        diff = wp.max(wp.dot(n, light), 0.0)
        if diff > 0.0:
            ts, ns, ss = trace(p + n * 2.0e-3, light, 1.0e6, True, grid, spacing, xf, meshes, mlo, mhi, box_lo, box_hi)
            if ss >= 0:
                diff = 0.0
                spec = 0.0
        amb = 0.20 + 0.10 * n[2]
        lit = albedo * (amb + 0.95 * diff) + spec
        fog = wp.exp(-0.012 * t)
        col = lit * fog + sky * (1.0 - fog)
    img[tid] = col


class Renderer:
    """Grayscale PIL frames of the crowd, 2x2 supersampled."""

    def __init__(self, crowd, width, height, ss=2):
        self.grid, self.spacing, self.W, self.H, self.ss, self.n = crowd.grid, crowd.spacing, width, height, ss, crowd.n
        per_body: dict[int, tuple[list, list]] = {}
        for _, body, X, scale, mesh in crowd.visual:
            v = np.asarray(mesh.vertices, np.float32) * np.asarray(scale, np.float32)
            v = _xform(np.asarray(X, np.float32), v)
            pts, idx = per_body.setdefault(body, ([], []))
            base = sum(len(p) for p in pts)
            pts.append(v)
            idx.append(np.asarray(mesh.indices, np.int32).reshape(-1) + base)
        self._meshes, ids = [], np.zeros(NB, np.uint64)
        lo, hi, rad = np.zeros((NB, 3), np.float32), np.zeros((NB, 3), np.float32), np.zeros(NB, np.float32)
        for b, (pts, idx) in per_body.items():
            P = np.concatenate(pts)
            m = wp.Mesh(wp.array(P, wp.vec3), wp.array(np.concatenate(idx), wp.int32))
            self._meshes.append(m)
            ids[b] = m.id
            lo[b], hi[b] = P.min(0) - 1e-3, P.max(0) + 1e-3
            rad[b] = np.linalg.norm(P, axis=1).max()
        self.meshes = wp.array(ids, wp.uint64)

        self.mlo, self.mhi, self.body_r = wp.array(lo, wp.vec3), wp.array(hi, wp.vec3), wp.array(rad, wp.float32)
        self.body_q = wp.empty(crowd.n * NB, wp.transform)
        self.xf = wp.empty(crowd.n * NB, wp.transform)
        self.box_lo, self.box_hi = wp.empty(crowd.n, wp.vec3), wp.empty(crowd.n, wp.vec3)
        self.img = wp.empty(width * height * ss * ss, wp.float32)

    def __call__(self, body_q: np.ndarray, eye, target, fov=36.0, light=(-0.45, -0.35, 0.82)):
        W, H = self.W * self.ss, self.H * self.ss
        self.body_q.assign(body_q)
        wp.launch(robot_boxes, self.n, [self.body_q, self.body_r, self.grid, self.spacing, self.box_lo, self.box_hi, self.xf])
        eye = np.asarray(eye, np.float32)
        f = np.asarray(target, np.float32) - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        focal = 0.5 * H / math.tan(math.radians(fov) / 2)
        L = np.asarray(light, np.float32); L /= np.linalg.norm(L)
        wp.launch(render, W * H, [W, H, wp.vec3(*eye), wp.vec3(*f), wp.vec3(*r), wp.vec3(*u), focal, wp.vec3(*L),
                                  self.grid, self.spacing, self.xf, self.meshes, self.mlo, self.mhi,
                                  self.box_lo, self.box_hi, self.img])
        wp.synchronize()
        a = self.img.numpy().reshape(self.H, self.ss, self.W, self.ss).mean(axis=(1, 3))
        a = np.clip(a, 0.0, 1.0) ** (1 / 2.2)
        return Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L")


def _xform(X, v):
    p, q = X[:3], X[3:]
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)
    return v @ R.T + p
