"""Write film/assets/film.npz: the pair (run 0) and the 90 robots behind it, as joint points at 100 Hz."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from grow_legs import ramp, simulate, written  # noqa: E402

SECONDS = 13.0


def points(e) -> np.ndarray:
    """(9, 2) x, z: rear hip, knee, ankle, toe, front hip, knee, ankle, toe, head."""
    m, d, G = e.mj_model, e.data, mujoco.mjtObj
    body = lambda n: d.xpos[mujoco.mj_name2id(m, G.mjOBJ_BODY, n)]  # noqa: E731

    def far_end(name, ref):
        g = mujoco.mj_name2id(m, G.mjOBJ_GEOM, name)
        half = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g, 1]
        return max((d.geom_xpos[g] + half, d.geom_xpos[g] - half), key=lambda v: np.linalg.norm(v - ref))
    out = []
    for s in "bf":
        out += [body(s + "thigh"), body(s + "shin"), body(s + "foot"), far_end(s + "foot_geom", body(s + "foot"))]
    return np.array([*out, far_end("head_geom", d.geom_xpos[mujoco.mj_name2id(m, G.mjOBJ_GEOM, "torso_geom")])])[:, [0, 2]]


def record(size, controller, episode):
    P = []

    def keep(e, _):
        mujoco.mj_kinematics(e.mj_model, e.data)
        P.append(points(e))
    simulate(size, controller, SECONDS, episode, True, keep)
    return np.array(P, "f4")


def wave(delay):
    return lambda t: int(round(100 + 40 * np.cos(2 * np.pi * (t - 5 - delay) / 5)))


hero = lambda t: ramp(60, 140, 1, 3)(t) if t < 5 else wave(0)(t)  # noqa: E731
herd = [record(wave(0.32 * row), written, 100 + i) for i, row in enumerate([r for r in range(1, 13) for _ in range(r + 1)])]
out = ROOT / "film/assets/film.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, hero=record(hero, written, 0), frozen=record(ramp(60, 140, 1, 3), lambda _: written(60), 0), herd=np.array(herd))
print(out)
