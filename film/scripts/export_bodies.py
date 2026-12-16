"""Write film/assets/bodies.npz: HalfCheetah, Walker and Ant at 80, 100 and 120 %, each running with the controller the model writes for that body."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "film/scripts")]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from grow_legs import latent, model  # noqa: E402

from policy_codec import general_zoo_train as T  # noqa: E402
from policy_codec import multibody_zoo as Z  # noqa: E402

SECONDS = 7.0


def capsules(e) -> np.ndarray:
    """(geoms, 2, 3): both ends of every capsule; a sphere gives its centre twice. Then one row with the torso's x and z axes."""
    m, d = e.mj_model, e.data
    mujoco.mj_kinematics(m, d)
    R = d.geom_xmat.reshape(-1, 3, 3)[:, :, 2] * np.where(m.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE, m.geom_size[:, 1], 0)[:, None]
    torso = d.xmat[1].reshape(3, 3)
    return np.concatenate([np.stack([d.geom_xpos - R, d.geom_xpos + R], 1)[1:], torso[:, [0, 2]].T[None]])


out = {}
for family in ("halfcheetah", "walker", "ant"):
    for percent in (80, 100, 120):
        spec = Z.shape_spec(family, percent / 100)
        actor = T.NumpyActor(model().decode(latent(), Z.build_body(spec).graph))
        e = Z.NativeEnv(spec, "nominal", "total")
        q, v, _ = e.episode_start("x_video", 1)
        obs, rows, every = e.reset_to(q, v), [], round(0.01 / e.sub_dt)
        for k in range(round(SECONDS / e.sub_dt)):
            if k % e.action_repeat == 0:
                obs = e.observe(e.data.qpos, e.data.qvel, np)
                assert not e.terminated(e.data.qpos, e.data.qvel, np), (family, percent, k)
                e.data.ctrl[e.body.ctrl_index] = np.clip(actor(obs), -1, 1)
            mujoco.mj_step(e.mj_model, e.data)
            if k % every == 0:
                rows.append(capsules(e))
        out[f"{family}_{percent}"] = np.array(rows, "f4")
        print(family, percent, out[f"{family}_{percent}"].shape, round(float(e.data.qpos[e.body.x_q]), 1), flush=True)
    out[f"{family}_geoms"] = np.array([e.mj_model.geom(i).name for i in range(1, e.mj_model.ngeom)])
np.savez_compressed(ROOT / "film/assets/bodies.npz", **out)
