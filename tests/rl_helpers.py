"""Shared fixtures for the PPO stage: a toy simulator and small comparisons."""
from __future__ import annotations
import copy
import importlib.util
import json
import subprocess
from dataclasses import replace
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fae_helpers import QUIET, TINY, fast_compile, random_params, write_actor_dir  # noqa: F401  (fast_compile: autouse fixture)
from policy_codec import general_fae as F
from policy_codec import general_fae_v3_rl as R
from policy_codec import general_zoo_env as E
from policy_codec import general_zoo_train as T
from policy_codec import general_zoo_v2 as V
ROOT = Path(__file__).resolve().parents[1]
CFG = R.V3Config(iterations=2, num_envs=6, unrolls_per_env=2, num_minibatches=2, updates_per_batch=2, wta_bc_weight=0.1, wta_bc_decay_frac=1.0)
OPTS = ("actor_opt", "critic_opt", "log_std_opt")
SIX = ("nominal", "backward", "crouch", "high_posture", "economical", "sprint")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ToySim:
    """A linear system with RegimeSim's interface: episodes of 12 steps, a fall when one coordinate grows large."""

    horizon = 12

    def __init__(self, family, regimes):
        o, a = E.EXPECTED_DIMS[family]
        self.B = jnp.asarray(np.random.default_rng(o + a).normal(size=(a, o)), jnp.float32)
        self.tree = {"friction": jnp.array([F.regime_spec(r).mu for r in regimes], jnp.float32)}

    def reset(self, tree, keys):
        zero = jnp.zeros(len(keys))
        return {"obs": jax.vmap(lambda k: jax.random.normal(k, (self.B.shape[1],)))(keys), **dict.fromkeys(("reward", "done", "truncation", "return", "length"), zero)}

    def step(self, tree, s, action):
        obs, n = 0.9 * s["obs"] + 0.3 * action @ self.B, (1 - s["done"]) * s["length"] + 1
        fall = (obs[:, 0] > 1.5).astype(jnp.float32)
        r = (1 - fall) * (1 + tree["friction"] * action[:, 0])
        truncation = (n >= self.horizon) * (1 - fall)
        done = jnp.maximum(fall, truncation)
        return {"obs": jnp.where(done[:, None] > 0, 0.1, obs), "reward": r, "done": done, "truncation": truncation, "return": (1 - s["done"]) * s["return"] + r, "length": n}

    view = staticmethod(lambda s: s)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Both zoo roots with a few training and v2_val actors, a v2 checkpoint with every path live, and a 2-iteration v3 run."""
    tmp = tmp_path_factory.mktemp("v3")
    v1, v2, plan1, plan2 = tmp / "v1", tmp / "v2", T.build_plan("scale", allow_ungated=True), V.build_v2_plan("torso")
    T.write_plan(v1, plan1)
    V.write_plan(v2, plan2)
    for r in plan1["rows"]:
        if r["regime"] in ("ice", "grip") and r["seed"] < 2:
            write_actor_dir(v1, plan1, r)
        elif r["regime_split"] == "sealed":                      # opening one of these would raise
            (v1 / "actors" / r["actor_id"]).mkdir(parents=True)
            (v1 / "actors" / r["actor_id"] / "metadata.json").write_text("never parsed")
    for r in plan2["rows"]:
        if (r["regime"], r["seed"]) in {("ice", 3), ("v2_c38", 0), ("v2_c38", 1), ("ice", 9), ("grip", 9), ("v2_vc04", 0)}:
            write_actor_dir(v2, plan2, r)
    zoo = F.load_train_zoo(v1, True, v2_root=v2, **QUIET)
    tr = F.Trainer(zoo, TINY)
    fns, D = F._codec(TINY), tr.data["ant"]
    params = {"enc": random_params(fns["enc"].init, F._take(D["fp"], jnp.arange(1)), D["enc_static"]), "dec": random_params(fns["dec"].init, D["G"], seed=1)}
    with pytest.MonkeyPatch.context() as m:                      # general_fae's own tests cover these two; here they would only cost compile time
        m.setattr(F, "verify_export_parity", lambda *a, **kw: {})
        m.setattr(tr, "latents", lambda p, f: np.zeros((len(tr.policies[f]), TINY.latent_dim)))
        F.save_checkpoint(tmp / "v2ck", tr, {"params": params, "step": 7}, smoke=True)
    ck = R.load_frozen(tmp / "v2ck", smoke=True)
    pop = R.load_training_population(ck, v1, v2, **QUIET)
    slots = R.RegimeSlots(pop.policies, CFG.num_envs, CFG.seed)
    run = R.Run(ck, pop, CFG, {f: ToySim(f, slots.regimes[f]) for f in E.BODIES}, **QUIET)
    state = run.fit(tmp / "full", checkpoint_every=1, snapshot_iters=(1,), smoke=True, **QUIET)
    return {"tmp": tmp, "v1": v1, "v2": v2, "ck": ck, "pop": pop, "run": run, "state": state, "plan2": plan2}


def same(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def actor_side(st) -> dict:
    """All that critic warm-up and a KL stop must leave alone."""
    return {**{k: st[k] for k in ("actor", "actor_opt", "log_std_opt")}, "log_std": {f: st["local"][f]["log_std"] for f in E.BODIES}}


def critic_side(st, f) -> dict:
    return {"critic": st["local"][f]["critic"], "opt": st["critic_opt"][f]}


def adam_state(tree):
    (adam,) = [x for x in jax.tree.leaves(tree, is_leaf=lambda x: hasattr(x, "mu")) if hasattr(x, "mu")]
    return adam


def with_config(run, **kw):
    """``run`` with another learner; the compiled collectors stay."""
    new = copy.copy(run)
    new.cfg = replace(run.cfg, **kw)
    new.learner = R.Learner(run.fcfg, run.ck.norm, new.cfg)
    return new
