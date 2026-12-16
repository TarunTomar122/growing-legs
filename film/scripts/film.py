from scene import *
from scipy.ndimage import gaussian_filter1d
A = sys.argv[1:]; SC = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
def nodes(m): m.use_nodes = True; return m.node_tree, m.node_tree.nodes, m.node_tree.links
SUN_EL, SUN_AZ = math.radians(11), math.radians(152)     # azimuth of the sun seen from the origin, from +x towards +y
def world():
    w = bpy.data.worlds.new("w"); SC.world = w; t, n, l = nodes(w); bg = n["Background"]; s = n.new("ShaderNodeTexSky"); s.sky_type = "NISHITA"
    s.sun_elevation = SUN_EL; s.sun_rotation = math.pi / 2 - SUN_AZ; s.sun_disc = True; s.sun_size = math.radians(1.2); s.sun_intensity = .55; s.air_density = 1.3; s.dust_density = 2.2; s.altitude = 200
    l.new(s.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = .22
def ground():
    bpy.ops.mesh.primitive_plane_add(size=1600, location=(0, 0, 0)); g = bpy.context.object; m = bpy.data.materials.new("salt"); t, n, l = nodes(m); b = n["Principled BSDF"]
    geo = n.new("ShaderNodeNewGeometry"); P = geo.outputs["Position"]
    wob = n.new("ShaderNodeTexNoise"); wob.inputs["Scale"].default_value = 1.6; l.new(P, wob.inputs["Vector"])
    mixv = n.new("ShaderNodeVectorMath"); mixv.operation = "MULTIPLY_ADD"; l.new(wob.outputs["Color"], mixv.inputs[0]); mixv.inputs[1].default_value = (.45, .45, 0); l.new(P, mixv.inputs[2])
    v = n.new("ShaderNodeTexVoronoi"); v.feature = "DISTANCE_TO_EDGE"; v.voronoi_dimensions = "2D"; v.inputs["Scale"].default_value = .85; l.new(mixv.outputs[0], v.inputs["Vector"])
    ridge = n.new("ShaderNodeMapRange"); ridge.inputs["From Min"].default_value = 0; ridge.inputs["From Max"].default_value = .045; ridge.inputs["To Min"].default_value = 1; ridge.inputs["To Max"].default_value = 0; ridge.interpolation_type = "SMOOTHSTEP"; l.new(v.outputs["Distance"], ridge.inputs["Value"])
    fine = n.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 14; fine.inputs["Detail"].default_value = 8; l.new(P, fine.inputs["Vector"])
    big = n.new("ShaderNodeTexNoise"); big.inputs["Scale"].default_value = .12; big.inputs["Detail"].default_value = 4; l.new(P, big.inputs["Vector"])
    h = n.new("ShaderNodeMath"); h.operation = "MULTIPLY_ADD"; l.new(fine.outputs[0], h.inputs[0]); h.inputs[1].default_value = .35; l.new(ridge.outputs[0], h.inputs[2])
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = .55; bump.inputs["Distance"].default_value = .035; l.new(h.outputs[0], bump.inputs["Height"]); l.new(bump.outputs[0], b.inputs["Normal"])
    c = n.new("ShaderNodeMix"); c.data_type = "RGBA"; c.inputs[6].default_value = (.52, .46, .40, 1); c.inputs[7].default_value = (.80, .76, .71, 1); l.new(ridge.outputs[0], c.inputs[0])
    c2 = n.new("ShaderNodeMix"); c2.data_type = "RGBA"; c2.blend_type = "MULTIPLY"; c2.inputs[0].default_value = .5; l.new(c.outputs[2], c2.inputs[6]); l.new(big.outputs[0], c2.inputs[7]); l.new(c2.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = .62
    cd = n.new("ShaderNodeCameraData"); r = n.new("ShaderNodeMapRange"); r.inputs["From Min"].default_value = 60; r.inputs["From Max"].default_value = 420; l.new(cd.outputs["View Distance"], r.inputs["Value"]); r.interpolation_type = "SMOOTHSTEP"
    tr = n.new("ShaderNodeBsdfTransparent"); mx = n.new("ShaderNodeMixShader"); l.new(r.outputs[0], mx.inputs[0]); l.new(b.outputs[0], mx.inputs[1]); l.new(tr.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], n["Material Output"].inputs[0])
    g.data.materials.append(m)
def dust_mesh():
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1); me = bpy.data.meshes.new("puff"); bm.to_mesh(me); bm.free()
    m = bpy.data.materials.new("dust"); t, n, l = nodes(m); n.remove(n["Principled BSDF"])
    tc = n.new("ShaderNodeTexCoord"); oi = n.new("ShaderNodeObjectInfo"); ln = n.new("ShaderNodeVectorMath"); ln.operation = "LENGTH"; l.new(tc.outputs["Object"], ln.inputs[0])
    add = n.new("ShaderNodeVectorMath"); add.operation = "MULTIPLY_ADD"; l.new(oi.outputs["Random"], add.inputs[0]); add.inputs[1].default_value = (37, 91, 53); l.new(tc.outputs["Object"], add.inputs[2])
    no = n.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 1.7; no.inputs["Detail"].default_value = 6; no.inputs["Roughness"].default_value = .62; l.new(add.outputs[0], no.inputs["Vector"])
    f = n.new("ShaderNodeMapRange"); f.inputs["From Min"].default_value = 1; f.inputs["From Max"].default_value = .05; f.interpolation_type = "SMOOTHERSTEP"; l.new(ln.outputs["Value"], f.inputs["Value"])
    k = n.new("ShaderNodeMapRange"); k.inputs["From Min"].default_value = .36; k.inputs["From Max"].default_value = .68; l.new(no.outputs[0], k.inputs["Value"])
    a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY"; l.new(f.outputs[0], a.inputs[0]); l.new(k.outputs[0], a.inputs[1]); a2 = n.new("ShaderNodeMath"); a2.operation = "MULTIPLY"; l.new(a.outputs[0], a2.inputs[0]); l.new(oi.outputs["Alpha"], a2.inputs[1])
    d = n.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (.86, .78, .68, 1); tl = n.new("ShaderNodeBsdfTranslucent"); tl.inputs[0].default_value = (.95, .80, .62, 1); s = n.new("ShaderNodeMixShader"); s.inputs[0].default_value = .6; l.new(d.outputs[0], s.inputs[1]); l.new(tl.outputs[0], s.inputs[2])
    tr = n.new("ShaderNodeBsdfTransparent"); mx = n.new("ShaderNodeMixShader"); l.new(a2.outputs[0], mx.inputs[0]); l.new(tr.outputs[0], mx.inputs[1]); l.new(s.outputs[0], mx.inputs[2]); l.new(mx.outputs[0], n["Material Output"].inputs[0])
    me.materials.append(m); return me
def contacts(P):
    out = []
    for c in (3, 7):
        z = P[:, c, 1] < .062; z = np.concatenate([[False], z]); on = np.flatnonzero(z[1:] & ~z[:-1])
        last = -99
        for i in on:
            if i - last > 12: out.append((i / HZ, P[i, c, 0])); last = i
    return out
def puffs(me, P, dy, dx, frames, per, rng, cam, size=1.):
    lo, hi = tau(frames[0]), tau(frames[-1])
    for t0, x in contacts(P):
        if t0 > hi or t0 < lo - 1.2: continue
        for _ in range(per):
            life = rng.uniform(.5, 1.15); r0, r1 = .05 * size, rng.uniform(.22, .55) * size; vx, vz, vy = rng.uniform(-1.6, .5), rng.uniform(.2, .9), rng.uniform(-.7, .7); sy = rng.choice((-1, 1)) * .16; al = rng.uniform(.4, .9)
            o = bpy.data.objects.new("puff", me); bpy.context.collection.objects.link(o); o.visible_shadow = False
            fs = [f for f in frames if t0 <= tau(f) <= t0 + life]
            if not fs: bpy.data.objects.remove(o); continue
            spin = rng.uniform(0, 6.28)
            for f in [fs[0] - 1, *fs, fs[-1] + 1]:
                u = np.clip((tau(f) - t0) / life, 0, 1); e = 1 - (1 - u) ** 2.2
                p = Vector((x + dx - .03 + vx * e * .55, dy + sy + vy * e * .5, .03 + vz * e * .42)); s = r0 + (r1 - r0) * e
                o.location = p; o.scale = (s, s, s); q = (Vector(cam(f)[0]) - p).to_track_quat("Z", "Y") @ Quaternion((0, 0, 1), spin + .4 * u); o.rotation_mode = "QUATERNION"; o.rotation_quaternion = q
                o.color = (1, 1, 1, al * min(1, u * 8) * (1 - u) ** 1.4 if fs[0] <= f <= fs[-1] else 0)
                for d in ("location", "scale", "rotation_quaternion", "color"): o.keyframe_insert(d, frame=f)
                o.hide_render = not fs[0] <= f <= fs[-1]; o.keyframe_insert("hide_render", frame=f)
# ---------------------------------------------------------------- camera, relative to the smoothed hero
HP = D["hero"]; FR = np.arange(-2, N + 3); cx = gaussian_filter1d(np.array([(lambda p: (p[0, 0] + p[4, 0]) / 2)(at(HP, tau(f))) for f in FR]), 14, mode="nearest") 
KEYS = [  # film s, eye, target, lens, focus distance from the hero
    (0.0, (1.75, -1.75, .30), (.16, .30, .47)), (1.3, (1.85, -2.5, .42), (.05, .35, .50)), (3.6, (1.5, -3.9, 1.0), (-.45, .7, .58)), (5.4, (1.2, -5.0, 1.1), (-1.25, .8, .62)), (5.9, (1.1, -4.7, 1.0), (-1.15, .8, .62)),
    (6.9, (.85, -2.7, .48), (.0, .2, .55)), (9.4, (6.0, -2.7, 1.25), (-7.0, .9, .62)), (12.5, (6.9, -2.3, 2.1), (-8.0, .9, .45))]
from scipy.interpolate import PchipInterpolator
_T = [k[0] for k in KEYS]; _E = PchipInterpolator(_T, [k[1] for k in KEYS]); _G = PchipInterpolator(_T, [k[2] for k in KEYS])
def cam(f):
    s = np.clip(f / FPS, 0, _T[-1]); c = np.interp(f, FR, cx); return _E(s) + [c, 0, 0], _G(s) + [c, 0, 0]
def camera(frames):
    c = bpy.data.cameras.new("c"); o = bpy.data.objects.new("c", c); bpy.context.collection.objects.link(o); SC.camera = o; c.lens = 35; c.dof.use_dof = True; c.dof.aperture_fstop = 2.0; o.rotation_mode = "QUATERNION"; c.clip_end = 3000; prev = None
    for f in frames:
        e, g = cam(f); o.location = e; q = (Vector(g) - Vector(e)).to_track_quat("-Z", "Y")
        if prev and prev.dot(q) < 0: q.negate()
        prev = q.copy(); o.rotation_quaternion = q; c.lens = float(np.interp(f / FPS, (6.9, 9.4), (35, 38))); c.keyframe_insert('lens', frame=f); c.dof.focus_distance = float(np.linalg.norm(e - np.array([np.interp(f, FR, cx), 0, .5]))); c.dof.aperture_fstop = float(np.interp(f / FPS, (6.6, 8.6), (2.4, 7)))
        o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_quaternion", frame=f); c.dof.keyframe_insert("focus_distance", frame=f); c.dof.keyframe_insert("aperture_fstop", frame=f)
REVEAL = 199
ROWS = (2, 4, 6, 8, 10, 11, 12, 12, 12, 13)
SLOT = [(-3.4 * (r + 1) - .6 * abs(j - (m - 1) / 2) / 2, (j - (m - 1) / 2) * 1.75) for r, m in enumerate(ROWS) for j in range(m)]
def lane(y): return y + 1.8 if y > 1.3 else y
def build(frames):
    world(); ground()
    dark, chrome, rub = mat("dark", (.018, .019, .022), .38, .3, .3), mat("chrome", (.86, .87, .9), .13, 1.), mat("rubber", (.012, .012, .012), .75)
    ours = parts([mat("orange", (1.0, .16, .012), .28, 0, 1.), dark, chrome, rub, mat("eye", (.01, .34, 1.), emit=3.2)])
    grey = parts([mat("grey", (.16, .17, .185), .34, 0, .8), dark, chrome, rub, mat("eye2", (1., .02, .012), emit=3)])
    rng = np.random.default_rng(0); puff = dust_mesh()
    Robot("hero", HP, ours).key(frames); puffs(puff, HP, 0, 0, frames, 16, rng, cam)
    Robot("twin", D["frozen"], grey, 2.3).key(frames); puffs(puff, D["frozen"], 2.3, 0, frames, 13, rng, cam)
    if frames[-1] >= REVEAL - 5:
        t = tau(266); hx = at(HP, t)[0, 0]
        for i, (P, (sx, sy)) in enumerate(zip(D["herd"], SLOT)):
            dx = hx + sx + rng.uniform(-.5, .5) - at(P, t)[0, 0]
            Robot(f"h{i}", P, ours, lane(sy), dx).key(frames, REVEAL); puffs(puff, P, lane(sy), dx, frames, 4, rng, cam, 1.5)
    camera(frames)
def settings(samples, pct):
    r = SC.render; r.engine = "CYCLES"; r.fps = FPS; r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, pct; c = SC.cycles; c.samples = samples; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.use_adaptive_sampling = True; c.adaptive_threshold = .02
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "METAL"; p.get_devices()
    for d in p.devices: d.use = d.type == "METAL"
    c.device = "GPU"; c.max_bounces = 6; c.transparent_max_bounces = 160; c.caustics_reflective = c.caustics_refractive = False; r.use_motion_blur = True; r.motion_blur_shutter = .5; r.use_persistent_data = True
    SC.view_settings.view_transform = "AgX"; SC.view_settings.look = "AgX - Medium High Contrast"; SC.view_settings.exposure = float(0.); r.image_settings.file_format = "PNG"
if __name__ == "__main__":
    import time; t = time.time()
    if A[0] == "look":
        fs = [int(x) for x in A[1].split(",")]; settings(int(A[3]), int(A[4]))
        for i, f in enumerate(fs):
            if i: bpy.ops.wm.read_factory_settings(use_empty=True); SC = bpy.context.scene; settings(int(A[3]), int(A[4]))
            build(list(range(f - 2, f + 3))); SC.frame_set(f); SC.render.filepath = A[2].replace("%", str(f)); t1 = time.time(); bpy.ops.render.render(write_still=True); print("frame", f, "build", round(t1 - t, 1), "render", round(time.time() - t1, 1), flush=True); t = time.time()
    else:
        a, b = int(A[1]), int(A[2]); settings(int(A[4]), int(A[5]) if len(A) > 5 else 100); build(list(range(a - 2, b + 3)))
        for f in range(a, b + 1):
            out = Path(A[3]) / f"{f:04d}.png"
            if out.exists(): continue
            SC.frame_set(f); SC.render.filepath = str(out); bpy.ops.render.render(write_still=True); print(f, round(time.time() - t, 1), flush=True)
