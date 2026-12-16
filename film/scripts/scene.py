"""Blender scene of the film. Usage: python scene.py look <film_frame> <out.png> [samples] [scale%]   |   render <first> <last> <dir> [samples]"""
import sys, math, random
from pathlib import Path
import numpy as np, bpy, bmesh
from mathutils import Matrix, Vector, Quaternion
ROOT = Path(__file__).resolve().parents[1]
D = np.load(ROOT / "assets/film.npz"); HZ = 100.0
FPS = 30
# ---------------------------------------------------------------- film clock: slow motion for the pair, real time for the herd
def smooth(u): u = np.clip(u, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)
N = 375
_f = np.arange(-2, N + 3); _rate = 0.6 + 0.4 * smooth((_f / FPS - 5.7) / 1.4)
_tau = 0.45 + np.concatenate([[0], np.cumsum((_rate[1:] + _rate[:-1]) / 2)]) / FPS; _tau -= np.interp(0, _f, _tau) - 0.45
tau = lambda f: np.interp(f, _f, _tau)
def at(P, t):
    i = np.clip(t * HZ, 0, len(P) - 1.001); k = int(i); return P[k] + (i - k) * (P[k + 1] - P[k])
# ---------------------------------------------------------------- meshes, all unit parts along local -Z (joint at the origin), x forward
def mesh(name, build, mats):
    bm = bmesh.new(); build(bm); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for m in mats: me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
    return me
def loft(bm, rings, mat=0, n=20, p=2.6, cap=True):
    """rings: (centre xyz, half width a (x or y..), half b, axis frame u, v)"""
    R = []
    for c, a, b, u, v in rings:
        vs = []
        for i in range(n):
            t = 2 * math.pi * i / n; ct, st = math.cos(t), math.sin(t)
            x, y = a * math.copysign(abs(ct) ** (2 / p), ct), b * math.copysign(abs(st) ** (2 / p), st)
            vs.append(bm.verts.new(Vector(c) + Vector(u) * x + Vector(v) * y))
        R.append(vs)
    for A, B in zip(R, R[1:]):
        for i in range(n): bm.faces.new((A[i], A[(i + 1) % n], B[(i + 1) % n], B[i])).material_index = mat
    if cap:
        for r in (R[0], R[-1]): bm.faces.new(r).material_index = mat
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
def disc(bm, x, y, z, r, h, mat, n=24):
    loft(bm, [((x, y - h, z), r * .9, r * .9, X, Z), ((x, y - h * .8, z), r, r, X, Z), ((x, y + h * .8, z), r, r, X, Z), ((x, y + h, z), r * .9, r * .9, X, Z)], mat, n, 2)
def limb(bm, y, prof, mat):  # prof: (z, half depth x, half width y, x offset)
    loft(bm, [((dx, y, z), a, b, X, Y) for z, a, b, dx in prof], mat, 18, 2.8)
LEGY = {"b": 0.175, "f": 0.15}
def parts(mats):
    """mats: shell, dark, chrome, rubber, light"""
    P = {}
    def body(bm):   # spine x from -0.5 (rear hip) to 0.5 (front hip)
        S = [(-.66, .035, .05, .05), (-.63, .075, .085, .045), (-.52, .112, .118, .035), (-.34, .100, .112, .04), (-.12, .088, .102, .05), (.12, .100, .112, .045), (.34, .128, .128, .03), (.50, .128, .122, .03), (.60, .098, .10, .05), (.645, .05, .06, .06)]
        loft(bm, [((x, 0, z), b, h, Y, Z) for x, b, h, z in S], 0, 32, 2.9)
        # dark belly and spine rail
        loft(bm, [((x, 0, -.055), b, .035, Y, Z) for x, b in ((-.5, .06), (-.46, .085), (0, .075), (.46, .1), (.52, .07))], 1, 20, 3)
        loft(bm, [((x, 0, .155), b, .018, Y, Z) for x, b in ((-.46, .02), (-.42, .032), (.36, .032), (.42, .02))], 1, 16, 3)
        for x, w in ((-.5, .135), (.5, .115)): disc(bm, x, 0, 0, .082, w, 1, 28)
        for sx in (-1, 1): loft(bm, [((x, sx * b, .045), .006, .013, Y, Z) for x, b in ((-.30, .098), (-.28, .103), (.22, .117), (.24, .117))], 4, 10, 3)
    P["body"] = mesh("body", body, mats)
    def head(bm):   # origin at the front hip, +x along the head link (length 0.214)
        loft(bm, [((x, 0, 0), b, h, Y, Z) for x, b, h in ((.06, .05, .05), (.10, .055, .055), (.17, .055, .05))], 1, 20, 2.4)
    P["neck"] = mesh("neck", head, mats)
    def skull(bm):  # origin at the head tip, world-ish axes of the torso
        loft(bm, [((x, 0, z), b, h, Y, Z) for x, b, h, z in ((-.12, .05, .045, .0), (-.09, .085, .072, .0), (.02, .095, .078, .0), (.13, .082, .062, -.008), (.20, .062, .045, -.018), (.215, .05, .034, -.02))], 0, 28, 3.2)
        loft(bm, [((x, 0, z), b, h, Y, Z) for x, b, h, z in ((.10, .089, .02, .012), (.17, .0765, .02, .006), (.205, .064, .018, .0), (.222, .05, .014, -.002))], 4, 24, 3.4)
    P["skull"] = mesh("skull", skull, mats)
    for s in "bf":
        for part, (w, dep, ln) in {"thigh": (.036, .062, .150 if s == "b" else .215), "shin": (.028, .044, .135 if s == "b" else .165)}.items():
            def sleeve(bm, w=w, dep=dep, ln=ln, s=s, part=part):
                for sy in (-1, 1):
                    y = sy * LEGY[s]
                    limb(bm, y, [(.03, dep * .7, w * .8, 0), (.0, dep * 1.08, w, 0), (-.05, dep * 1.05, w * 1.02, 0), (-ln * .8, dep * .72, w * .9, 0), (-ln, dep * .62, w * .82, 0)], 0)
                    limb(bm, y, [(-ln + .004, dep * .66, w * .88, 0), (-ln - .012, dep * .62, w * .84, 0)], 1)
                    disc(bm, 0, y, 0, dep * .80, w * 1.28, 1)
                    disc(bm, 0, y, 0, dep * .40, w * 1.42, 2)
            P[s + part] = mesh(s + part, sleeve, mats)
            def rod(bm, w=w, s=s):
                for sy in (-1, 1): limb(bm, sy * LEGY[s], [(-.02, w * .62, w * .62, 0), (-1, w * .62, w * .62, 0)], 4 if s == "b" else 2)
            P[s + part + "_rod"] = mesh(s + part + "_rod", rod, mats)
        def foot(bm, s=s):  # unit length
            for sy in (-1, 1):
                y = sy * LEGY[s]
                limb(bm, y, [(.04, .026, .022, 0), (0, .036, .026, 0), (-.55, .024, .021, 0), (-.90, .022, .022, 0)], 1)
        P[s + "foot"] = mesh(s + "foot", foot, mats)
        def toe(bm, s=s):
            for sy in (-1, 1):
                y = sy * LEGY[s]
                loft(bm, [((x, y, z), .036, h, Y, Z) for x, h, z in ((-.052, .02, 0), (-.03, .042, .0), (.02, .045, 0), (.06, .03, -.012), (.078, .014, -.022))], 3, 20, 2.6)
                disc(bm, 0, y, .0, .02, .04, 2, 16)
        P[s + "toe"] = mesh(s + "toe", toe, mats)
        def ank(bm, s=s):
            for sy in (-1, 1):
                disc(bm, 0, sy * LEGY[s], 0, .038, .036, 1, 20); disc(bm, 0, sy * LEGY[s], 0, .018, .041, 2, 16)
        P[s + "ankle"] = mesh(s + "ankle", ank, mats)
    return P
def mat(name, color, rough=.4, metal=0., coat=0., emit=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .06
    if emit: b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = emit
    return m
def pose(P9, dy=0., dx=0.):
    """{part: (location, pitch angle about +Y, z scale)} of one instant. P9: hip knee ankle toe (b), (f), head; x, z."""
    out = {}; p = [Vector((q[0] + dx, dy, q[1])) for q in P9]
    ang = lambda a, b: math.atan2(-(b.x - a.x), -(b.z - a.z))       # rotation about +Y that takes -Z to b - a ... checked in look()
    b0, f0 = p[0], p[4]; th = math.atan2(-(f0.z - b0.z), f0.x - b0.x)
    out["body"] = ((b0 + f0) / 2, th, 1)
    h = p[8] - f0; out["neck"] = (f0, math.atan2(-h.z, h.x), 1); out["skull"] = (p[8], th + .10, 1)
    for s, o in (("b", 0), ("f", 4)):
        a, k, n, t = p[o:o + 4]
        for part, u, v in (("thigh", a, k), ("shin", k, n)):
            g = ang(u, v); L = (v - u).length
            out[s + part] = (u, g, 1); out[s + part + "_rod"] = (u, g, L)
        g = ang(n, t); out[s + "foot"] = (n, g, (t - n).length); out[s + "ankle"] = (n, g, 1); out[s + "toe"] = (t, g * .35, 1)
    return out
class Robot:
    def __init__(self, name, P, lib, dy=0., dx=0.):
        self.P, self.dy, self.dx, self.ob = P, dy, dx, {}
        for k, me in lib.items():
            o = bpy.data.objects.new(f"{name}_{k}", me); bpy.context.collection.objects.link(o); o.rotation_mode = "XYZ"; self.ob[k] = o
    def key(self, frames, hide_before=None):
        data = {k: np.zeros((len(frames), 7)) for k in self.ob}
        for i, f in enumerate(frames):
            for k, (l, a, sc) in pose(at(self.P, tau(f)), self.dy, self.dx).items(): data[k][i] = (*l, a, sc, 0, 0)
        for k, o in self.ob.items():
            A = data[k]; A[:, 3] = np.unwrap(A[:, 3]); act = bpy.data.actions.new(o.name); o.animation_data_create().action = act
            for path, idx, col in (("location", 0, 0), ("location", 1, 1), ("location", 2, 2), ("rotation_euler", 1, 3), ("scale", 2, 4)):
                fc = act.fcurves.new(path, index=idx); fc.keyframe_points.add(len(frames)); co = np.empty(2 * len(frames)); co[::2] = frames; co[1::2] = A[:, col]
                fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", np.full(len(frames), 1, int)); fc.update()
            if hide_before is not None:
                fc = act.fcurves.new("hide_render")
                for f, v in ((-10, 1), (hide_before, 0)): fc.keyframe_points.insert(f, v).interpolation = "CONSTANT"
            o.animation_data.action_slot = act.slots[0]
