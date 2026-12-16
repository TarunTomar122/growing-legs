"""HalfCheetah, Walker and Ant at 80, 100 and 120 %, in the look of the film. One cell per body.
Usage: python bodies.py <family> <percent> <first> <last> <dir> [samples] [scale%]"""
import sys
import film, scene
from film import *
FAMILY, PCT, F0, F1, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
SAMPLES, SCALE = (int(x) for x in (sys.argv[6:8] + ["12", "100"][len(sys.argv[6:8]):]))
B = np.load(ROOT / "assets/bodies.npz"); Q = B[f"{FAMILY}_{PCT}"]; G = {n: i for i, n in enumerate(B[f"{FAMILY}_geoms"])}
ends = lambda n: Q[:, G[n]]                                     # (time, [far end, near end], xyz)
HUB = {"halfcheetah": lambda: ends("torso_geom").mean(1), "walker": lambda: ends("torso_geom")[:, 0], "ant": lambda: ends("torso_geom")[:, 0]}[FAMILY]()
LOOP, FPS = 72, 24                                              # film frames per loop
def loop():
    """Start and length, in seconds, of a stretch that ends in the pose it starts with."""
    R = (Q[:, :-1] - HUB[:, None, None] * [1, 1, 0]).reshape(len(Q), -1); want = {"halfcheetah": 1.5, "walker": 1.5, "ant": 2.1}[FAMILY]
    return min((np.linalg.norm(R[i + n - 3:i + n + 4] - R[i - 3:i + 4]) * (1 + abs(n / HZ / want - 1)), i / HZ, n / HZ) for i in range(130, 420, 2) for n in range(int(want * 85), int(want * 115)))
ERR, T0, LEN = loop(); print("loop", FAMILY, PCT, round(ERR, 3), T0, LEN, flush=True)
film.tau = scene.tau = lambda f: T0 + np.asarray(f) / LOOP * LEN
TRACK = gaussian_filter1d(HUB, 26, axis=0, mode="nearest")
def close_loop():
    """From frame 54 to 72 the pose moves over to the pose one loop earlier, and stays there. The ground goes on, so only the ground has to be faded."""
    global Q, HUB, TRACK
    n, i1 = round(LEN * HZ), round((T0 + LEN) * HZ); i = np.arange(round((T0 + .75 * LEN) * HZ), min(i1 + n // 2, len(Q))); w = smooth((i - i[0]) / (i1 - i[0]))
    flat = np.array([1, 1, 0]); R = Q.astype(float); R[:, :-1] -= HUB[:, None, None] * flat; C = (HUB - TRACK) * flat
    R[i] += w[:, None, None, None] * (R[i - n] - R[i]); C[i] += w[:, None] * (C[i - n] - C[i])
    R[:, :-1] += HUB[:, None, None] * flat; Q = R; TRACK = HUB * flat - C
close_loop()
EYE, AIM, LENS = {"halfcheetah": ((1.15, -3.3, .52), (.02, 0, .46), 42), "walker": ((1.5, -4.2, .62), (.0, 0, .86), 46), "ant": ((2.5, -3.3, 1.25), (0, 0, .36), 43)}[FAMILY]
def cam(f):
    c = at(TRACK, film.tau(f)) * [1, 1, 0]; return np.array(EYE) + c, np.array(AIM) + c
film.cam = cam; film.contacts = lambda P: P


def frame(p, q, side):
    """Location, rotation that takes local -Z to q - p and keeps local Y near ``side``, and the length."""
    p, q = Vector(p), Vector(q); z = (p - q).normalized(); x = Vector(side).cross(z).normalized(); y = z.cross(x)
    return p, Matrix((x, y, z)).transposed().to_quaternion(), (q - p).length


def animate(me, frames, where, stretch=False):
    """``where(i)`` of a time t in seconds: (location, quaternion, length)."""
    o = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(o); o.rotation_mode = "QUATERNION"; prev = None
    for f in frames:
        l, q, n = where(float(film.tau(f)))
        if prev and prev.dot(q) < 0: q.negate()
        prev = q.copy(); o.location = l; o.rotation_quaternion = q; o.scale = (1, 1, n if stretch else 1)
        for d in ("location", "rotation_quaternion", "scale"): o.keyframe_insert(d, frame=f)


def steps(name, radius, gap=14):
    """Times and places where the far end of a capsule lands."""
    p = ends(name)[:, 0]; low = p[:, 2] < radius; on = np.flatnonzero(low[1:] & ~low[:-1]) + 1; out, last = [], -99
    for i in on:
        if i - last > gap: out.append((i / HZ, p[i, 0], p[i, 1])); last = i
    return out


def leg_part(mats, name, w, dep, ln, rod):
    def sleeve(bm):
        limb(bm, 0, [(.03, dep * .7, w * .8, 0), (0, dep * 1.08, w, 0), (-.05, dep * 1.05, w * 1.02, 0), (-ln * .8, dep * .72, w * .9, 0), (-ln, dep * .62, w * .82, 0)], 0)
        limb(bm, 0, [(-ln + .004, dep * .66, w * .88, 0), (-ln - .014, dep * .62, w * .84, 0)], 1)
        disc(bm, 0, 0, 0, dep * .8, w * 1.28, 1); disc(bm, 0, 0, 0, dep * .4, w * 1.42, 2)
    return mesh(name, sleeve, mats), mesh(name + "_rod", lambda bm: limb(bm, 0, [(-.02, w * .62, w * .62, 0), (-1, w * .62, w * .62, 0)], 4 if rod else 2), mats)


def walker(mats, frames, puff, rng):
    S = [(-.10, .05, .06, 0), (-.06, .085, .095, 0), (.02, .105, .12, 0), (.16, .10, .115, .005), (.30, .125, .15, .01), (.40, .115, .14, .01), (.46, .07, .085, .005), (.48, .035, .045, 0)]
    def body(bm):   # origin at the hip, up along +Z
        loft(bm, [((x, 0, z), a, b, X, Y) for z, a, b, x in S], 0, 32, 2.8)
        loft(bm, [((-.10 + x, 0, z), .03, b, X, Y) for z, b, x in ((.02, .05, 0), (.06, .075, -.005), (.34, .085, -.012), (.40, .06, 0))], 1, 18, 3)
        disc(bm, 0, 0, 0, .085, .135, 1, 28)
        for sy in (-1, 1): loft(bm, [((.012, sy * b, z), .013, .006, X, Y) for z, b in ((.10, .112), (.12, .119), (.34, .150), (.36, .147))], 4, 10, 3)
        loft(bm, [((0, 0, z), .045, .045, X, Y) for z in (.46, .54)], 1, 18, 2)
    def head(bm):
        loft(bm, [((x, 0, .60), b, h, Y, Z) for x, b, h in ((-.10, .05, .045), (-.07, .082, .07), (.03, .09, .075), (.11, .078, .06), (.145, .05, .04))], 0, 28, 3.2)
        loft(bm, [((x, 0, .61), b, .02, Y, Z) for x, b in ((.06, .0895), (.11, .081), (.15, .054))], 4, 24, 3.4)
    for n, b in (("torso", body), ("head", head)):
        animate(mesh(n, b, mats), frames, lambda t: frame(at(ends("torso_geom")[:, 0], t), at(2 * ends("torso_geom")[:, 0] - ends("torso_geom")[:, 1], t), Y))
    def boot(bm):   # from the heel (origin) to the toe (-Z), sole towards local +X or -X: symmetric
        loft(bm, [((0, 0, z), a, b, X, Y) for z, a, b in ((.055, .03, .035), (.035, .05, .05), (-.08, .052, .054), (-.2, .042, .056), (-.245, .02, .04))], 3, 20, 2.8)
        disc(bm, 0, 0, -.03, .045, .06, 1, 20); disc(bm, 0, 0, -.03, .02, .066, 2, 16)
    B_ = mesh("boot", boot, mats)
    for side, y in (("right", -.13), ("left", .13)):
        off = np.array([0, y, 0])
        for part, w, dep, ln in (("thigh", .046, .075, .24), ("shank", .036, .056, .24)):
            E_ = ends(f"{part}_{side}_geom") + off
            for me, st in zip(leg_part(mats, part + side, w, dep, ln, True), (False, True)): animate(me, frames, lambda t, E_=E_: frame(at(E_[:, 1], t), at(E_[:, 0], t), Y), st)
        E_ = ends(f"foot_{side}_geom") + off; animate(B_, frames, lambda t, E_=E_: frame(at(E_[:, 1], t), at(E_[:, 0], t), Y))
        puffs(puff, [s[:2] for s in steps(f"foot_{side}_geom", .085)], y, 0, frames, 9, rng, cam, .9)


def ant(mats, frames, puff, rng):
    def body(bm):
        n = 12; loft(bm, [((0, 0, .215 * math.sin(a)), .27 * math.cos(a) + .004, .27 * math.cos(a) + .004, X, Y) for a in np.linspace(-math.pi / 2, math.pi / 2, n)], 0, 40, 2.1)
        loft(bm, [((0, 0, z), r, r, X, Y) for z, r in ((-.05, .262), (-.035, .281), (.02, .281), (.035, .270))], 1, 40, 2.1)
        loft(bm, [((0, 0, z), r, r, X, Y) for z, r in ((.094, .2475), (.098, .2515), (.112, .2460), (.116, .2410))], 4, 40, 2.1)
        loft(bm, [((0, 0, z), r, r, X, Y) for z, r in ((.185, .13), (.205, .12), (.228, .09), (.232, .05))], 1, 28, 2.1)
    def torso(t):
        a = at(Q[:, -1], t); x, z = Vector(a[0]), Vector(a[1]); return Vector(at(ends("torso_geom")[:, 0], t)), Matrix((x, z.cross(x), z)).transposed().to_quaternion(), 1
    animate(mesh("antbody", body, mats), frames, torso)
    hip = leg_part(mats, "hip", .07, .075, .20, False); thigh = leg_part(mats, "thigh", .066, .078, .20, False); shin = leg_part(mats, "shin", .055, .078, .26, True)
    tip = mesh("tip", lambda bm: loft(bm, [((0, 0, z), r, r, X, Y) for z, r in ((.10, .04), (.07, .058), (0, .075), (-.05, .062), (-.078, .03))], 3, 22, 2.1), mats)
    for s in ("fl", "fr", "bl", "br"):
        def place(n, t, s=s):
            far, near = at(ends(f"{s}_{n}_geom"), t); up = Vector(at(Q[:, -1], t)[1]); d = Vector(far) - Vector(near); side = up.cross(Vector((*at(ends(f"{s}_shin_geom"), t)[0],)) - Vector(at(ends("torso_geom")[:, 0], t)))
            return frame(near, far, side if side.length > 1e-4 else Y)
        for n, ms in (("hip", hip), ("thigh", thigh), ("shin", shin)):
            for me, st in zip(ms, (False, True)):
                if n == "hip" and not st: continue
                animate(me, frames, lambda t, n=n, place=place: place(n, t), st)
        animate(tip, frames, lambda t, place=place, s=s: (Vector(at(ends(f"{s}_shin_geom")[:, 0], t)), place("shin", t)[1], 1))
        for t0, x, y in steps(f"{s}_shin_geom", .10): puffs(puff, [(t0, x)], y, 0, frames, 9, rng, cam, .9)


def cheetah(mats, frames, puff, rng):
    P = np.stack([ends(n)[:, k] for n, k in (("bthigh_geom", 1), ("bshin_geom", 1), ("bfoot_geom", 1), ("bfoot_geom", 0), ("fthigh_geom", 1), ("fshin_geom", 1), ("ffoot_geom", 1), ("ffoot_geom", 0), ("head_geom", 0))], 1)[:, :, [0, 2]]
    Robot("cheetah", P, parts(mats)).key(frames)
    for n in ("bfoot_geom", "ffoot_geom"): puffs(puff, [s[:2] for s in steps(n, .062)], 0, 0, frames, 12, rng, cam)


def build(frames):
    world(); ground()
    mats = [mat("orange", (1.0, .16, .012), .28, 0, 1.), mat("dark", (.018, .019, .022), .38, .3, .3), mat("chrome", (.86, .87, .9), .13, 1.), mat("rubber", (.012, .012, .012), .75), mat("eye", (.01, .34, 1.), emit=3.2)]
    {"halfcheetah": cheetah, "walker": walker, "ant": ant}[FAMILY](mats, frames, dust_mesh(), np.random.default_rng(PCT))
    c = bpy.data.cameras.new("c"); o = bpy.data.objects.new("c", c); bpy.context.collection.objects.link(o); SC.camera = o; c.lens = LENS; c.clip_end = 3000; c.dof.use_dof = True; c.dof.aperture_fstop = 3.5; o.rotation_mode = "QUATERNION"
    for f in frames:
        e, g = cam(f); o.location = e; o.rotation_quaternion = (Vector(g) - Vector(e)).to_track_quat("-Z", "Y"); o.keyframe_insert("location", frame=f)
    c.dof.focus_distance = float(np.linalg.norm(np.array(EYE) - np.array(AIM)))


settings(SAMPLES, SCALE); SC.render.fps = FPS; SC.render.resolution_x, SC.render.resolution_y = 800, 500
build(list(range(F0 - 2, F1 + 3))); OUT.mkdir(parents=True, exist_ok=True)
import time
for f in range(F0, F1 + 1):
    out = OUT / f"{f:04d}.png"
    if out.exists(): continue
    t = time.time(); SC.frame_set(f); SC.render.filepath = str(out); bpy.ops.render.render(write_still=True); print(FAMILY, PCT, f, round(time.time() - t, 1), flush=True)
