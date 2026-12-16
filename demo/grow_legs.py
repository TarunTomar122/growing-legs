#!/usr/bin/env python
"""Grow a HalfCheetah's hind legs while it sprints, and rewrite its controller at every 1 % of length.

Two robots start with the same controller. "rewritten" gets new weights from the model whenever its body changes. "frozen" keeps the weights it started with.
Nothing is trained here: the model in ``model/`` is only evaluated. Native MuJoCo on the CPU; the default run takes a few seconds on a laptop.

  python demo/grow_legs.py                        # 16 runs of each, 60 % -> 140 %
  python demo/grow_legs.py --runs 1 --video out/grow_legs.mp4
"""

from __future__ import annotations

import argparse
import copy
import functools
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from policy_codec import general_zoo_train as T  # noqa: E402
from policy_codec import multibody_fae as M  # noqa: E402
from policy_codec import multibody_zoo as Z  # noqa: E402

BODY, TASK, SOURCE_PERCENT = "halfcheetah", "nominal", 80      # the source controller was trained on a body with 80 % hind legs


@functools.lru_cache(None)
def model() -> M.Checkpoint:
    return M.Checkpoint(ROOT / "model/ckpt_step_750.json")


@functools.lru_cache(None)
def latent() -> np.ndarray:
    """The 24 numbers that describe the source controller."""
    raw = {k: np.asarray(v, np.float64) for k, v in T.load_encoder_actor(ROOT / "model/source_controller", "raw").items()}
    return model().encode(raw, Z.shape_spec(BODY, SOURCE_PERCENT / 100))[:model().cfg.sem_dim]


@functools.lru_cache(None)
def written(percent: int):
    """The controller that the model writes for a body with this hind-leg length."""
    return T.NumpyActor(model().decode(latent(), Z.build_body(Z.shape_spec(BODY, percent / 100)).graph))


@functools.lru_cache(None)
def environment(percent: int, full_contact: bool = True):
    """``full_contact``: every part of the robot can touch the floor. Training and the benchmark let only the feet touch it, and a fallen robot would sink."""
    e = Z.NativeEnv(Z.shape_spec(BODY, percent / 100), TASK, "total")
    if full_contact:
        e.mj_model = copy.copy(e.mj_model)
        e.mj_model.geom_contype[1:] = 1
        e.mj_model.body_contype[1:] = 1
        e.data = mujoco.MjData(e.mj_model)
    return e


def lowest_foot(e) -> float:
    m, d = e.mj_model, e.data
    mujoco.mj_kinematics(m, d)
    return min(d.geom_xpos[g, 2] - abs(d.geom_xmat[g, 8]) * m.geom_size[g, 1] - m.geom_size[g, 0] for g in e.body.foot_geoms)


def change_body(a, b) -> np.ndarray:
    """Move the state of ``a`` onto ``b``: same joint angles and speeds, and the lowest foot stays at its height."""
    clearance = lowest_foot(a)
    b.reset_to(a.data.qpos, a.data.qvel)
    b.data.qacc_warmstart[:] = a.data.qacc_warmstart
    b.data.qpos[b.body.z_q] += clearance - lowest_foot(b)
    return b.observe(b.data.qpos, b.data.qvel, np)


def simulate(size, controller, seconds: float, episode: int = 0, full_contact: bool = True, on_substep=None) -> dict:
    """``size(t)``: hind-leg length in percent. ``controller(percent)``: the actor in charge. ``on_substep(env, percent)`` sees every physics step."""
    e = environment(size(0.0), full_contact)
    q, v, _ = e.episode_start("x_video", episode)
    obs, fell, x, dt = e.reset_to(q, v), None, [], e.dt
    if on_substep:
        on_substep(e, size(0.0))
    for k in range(int(round(seconds / dt))):
        p = size(k * dt)
        n = environment(p, full_contact)
        if n is not e:
            obs, e = change_body(e, n), n
        e.data.ctrl[e.body.ctrl_index] = np.clip(controller(p)(obs), -1, 1)
        for _ in range(e.action_repeat):
            mujoco.mj_step(e.mj_model, e.data)
            if on_substep:
                on_substep(e, p)
        obs = e.observe(e.data.qpos, e.data.qvel, np)
        x.append(float(e.data.qpos[e.body.x_q]))
        if fell is None and e.terminated(e.data.qpos, e.data.qvel, np):
            fell = (k + 1) * dt
    last = int(round(min(3.0, seconds) / dt))
    return {"fell": fell, "distance": x[-1], "last_3s": x[-1] - x[-last]}


def ramp(start: int, end: int, at: float, seconds: float):
    def size(t: float) -> int:
        u = np.clip((t - at) / seconds, 0, 1)
        return int(round(start + (end - start) * u * u * (3 - 2 * u)))
    return size


def save_video(path: Path, size, controllers: dict, seconds: float, fps: int = 30, w: int = 960, h: int = 360) -> None:
    """One strip per robot, with MuJoCo's own renderer. Needs ffmpeg."""
    import subprocess
    strips = []
    for c, color in zip(controllers.values(), ((0.95, 0.40, 0.10, 1), (0.42, 0.44, 0.47, 1))):
        frames, step, renderers = [], [0], {}

        def draw(e, p, frames=frames, step=step, renderers=renderers, color=color):
            if step[0] >= len(frames) / fps / e.sub_dt:
                if p not in renderers:
                    m = copy.copy(e.mj_model)
                    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
                    m.geom_rgba[1:] = color
                    m.geom_matid[:] = -1
                    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.55, 0.6
                    m.light_diffuse[:] *= 0.3
                    renderers[p] = (m, mujoco.MjData(m))
                m, d = renderers[p]
                d.qpos[:] = e.data.qpos
                mujoco.mj_forward(m, d)
                cam = mujoco.MjvCamera()
                cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = 90, 0, 2.6, (d.qpos[e.body.x_q], 0, 0.5)
                with mujoco.Renderer(m, h, w) as r:
                    r.update_scene(d, cam)
                    image = r.render().copy()
                    r.enable_segmentation_rendering()
                    r.update_scene(d, cam)
                    seg = r.render()
                robot = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] > 0)
                image[~robot] = (245, 241, 233)
                tiles = np.floor(((np.arange(w) - w / 2) * 2 * cam.distance * np.tan(np.radians(m.vis.global_.fovy / 2)) / h + cam.lookat[0]) / 0.5) % 2 == 0
                y = int(h / 2 + 0.5 * h / (2 * cam.distance * np.tan(np.radians(m.vis.global_.fovy / 2))))
                image[y:y + 6][~robot[y:y + 6]] = np.where(tiles[:, None], (150, 140, 125), (215, 206, 190)).astype(np.uint8)[None].repeat(6, 0)[~robot[y:y + 6]]
                frames.append(image)
            step[0] += 1
        simulate(size, c, seconds, 0, True, draw)
        strips.append(frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(np.vstack(f).tobytes() for f in zip(*strips))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h * len(strips)}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
                   input=data, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=60, help="hind-leg length at the start, percent of normal")
    ap.add_argument("--end", type=int, default=140)
    ap.add_argument("--grow-seconds", type=float, default=3.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--runs", type=int, default=16)
    ap.add_argument("--feet-only", action="store_true", help="only the feet touch the floor, as in training")
    ap.add_argument("--video", type=Path, help="also save run 0 of both robots, rewritten on top")
    a = ap.parse_args()
    size = ramp(a.start, a.end, 1.0, a.grow_seconds)
    controllers = {"rewritten": written, "frozen": lambda _: written(a.start)}
    for name, c in controllers.items():
        r = [simulate(size, c, a.seconds, i, not a.feet_only) for i in range(a.runs)]
        stopped = sum(x["last_3s"] < 1.0 for x in r)
        print(f"{name:10s} fell or stopped: {sum(x['fell'] is not None or x['last_3s'] < 1.0 for x in r)}/{a.runs}   "
              f"(tripped the fall rule {sum(x['fell'] is not None for x in r)}, not moving at the end {stopped})   mean distance {np.mean([x['distance'] for x in r]):.1f} m", flush=True)
    if a.video:
        save_video(a.video, size, controllers, a.seconds)
        print(a.video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
