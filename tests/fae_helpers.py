"""Shared fixtures: synthetic actors, a synthetic zoo and a fast-compile fixture. No real data."""
from __future__ import annotations
import gc
import hashlib
import importlib.util
import json
import pickle
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from policy_codec import general_encoder_screen as S
from policy_codec import general_fae as F
from policy_codec import general_zoo_env as E
from policy_codec import general_zoo_train as T
from policy_codec import general_zoo_v2 as V
from policy_codec import wall2_rl_3body as W
ROOT = Path(__file__).resolve().parents[1]
TINY = F.FAEConfig(**{**F.TINY, "learning_rate": 1e-2, "steps": 24, "dagger_every": 0})
QUIET = dict(log=lambda *a: None)


@pytest.fixture(scope="module", autouse=True)
def fast_compile():
    """Nearly all of this file's time is XLA compilation of small functions."""
    old = jax.config.read("jax_disable_most_optimizations"), jax.config.jax_traceback_in_locations_limit
    jax.config.update("jax_disable_most_optimizations", True)
    jax.config.update("jax_traceback_in_locations_limit", 0)
    gc.disable()                                                 # tracing allocates millions of small objects, none of them cyclic garbage
    yield
    gc.enable()
    jax.config.update("jax_disable_most_optimizations", old[0])
    jax.config.update("jax_traceback_in_locations_limit", old[1])


def random_actor(family, rng, width=64):
    o, a = E.EXPECTED_DIMS[family]
    return {"W1": rng.normal(size=(width, o)) / np.sqrt(o), "b1": 0.3 * rng.normal(size=width),
            "W2": rng.normal(size=(width, width)) / np.sqrt(width), "b2": 0.3 * rng.normal(size=width),
            "W3": rng.normal(size=(a, width)) / np.sqrt(width), "b3": 0.3 * rng.normal(size=a),
            "mu": rng.normal(size=o), "sigma": np.exp(rng.uniform(-1.5, 1.5, o))}


def shuffled(raw, rng):
    """The same function with permuted and sign-flipped hidden units in both layers."""
    n = len(raw["b1"])
    p1, p2, (s1, s2) = rng.permutation(n), rng.permutation(n), rng.choice([-1.0, 1.0], (2, n))
    return dict(raw, W1=s1[:, None] * raw["W1"][p1], b1=s1 * raw["b1"][p1], b2=s2 * raw["b2"][p2],
                W2=s2[:, None] * raw["W2"][p2][:, p1] * s1, W3=raw["W3"][:, p2] * s2)


def random_params(init, *inputs, seed=0):
    """Parameters of the right shapes with every path live, without compiling the initializers."""
    rng, shapes = np.random.default_rng(seed), jax.eval_shape(init, jax.random.PRNGKey(0), *inputs)["params"]
    return jax.tree.map(lambda x: (rng.normal(size=x.shape) / np.sqrt(x.shape[0] if x.ndim == 2 else 4)).astype(np.float32), shapes)


def batched_fp(family, raw, dtype=np.float32):
    return {k: np.asarray(v, dtype)[None] for k, v in F.fingerprint(raw, family).items()}


def step0(cfg):
    tr = F.Trainer(F.synthetic_zoo(), cfg)
    return tr, tr.init_params()


class FakeCollector:
    """Stands in for MJX: teacher-like states, and a record of what it was asked for."""

    def __init__(self):
        self.calls = []

    def collect(self, family, weights, regimes, kind, key):
        assert all(set(w) == set(T.WEIGHT_KEYS) and w["W1"].shape[1] == E.EXPECTED_DIMS[family][0] for w in weights)
        self.calls.append((family, kind, tuple(regimes)))
        out = np.array(jax.random.normal(key, (len(weights), 20, E.EXPECTED_DIMS[family][0])))
        out[0, 0] = np.nan                                      # a diverged simulator state must never reach the ring
        return out, np.zeros(len(weights))


def write_actor_dir(root, plan, r, qualified=True):
    """A synthetic actor with the file layout of ``general_zoo_train.export_actor``."""
    d, raw = root / "actors" / r["actor_id"], random_actor(r["family"], np.random.default_rng(r["ppo_seed"]), 16)
    W1 = raw["W1"] / raw["sigma"]
    d.mkdir(parents=True)
    np.savez(d / "actor_raw.npz", **raw)
    np.savez(d / "actor_folded.npz", **dict({k: raw[k] for k in T.WEIGHT_KEYS}, W1=W1, b1=raw["b1"] - W1 @ raw["mu"]))
    np.savez(d / "state_probe_bank.npz", obs=raw["mu"] + raw["sigma"] * np.ones((5, len(raw["mu"]))), tag=np.array(T.PROBE_TAG))
    (d / "metadata.json").write_text(json.dumps({
        **{k: r[k] for k in ("actor_id", "family", "regime", "seed", "role", "arm", "objective", "regime_vec", "ppo_seed") if k in r},
        "smoke": False, "qualified": qualified, "home": {"score": 1.0},
        "config_sha256": plan["config_sha256"][r["family"]], "public_graph_sha256": E.public_graph_sha256(r["family"]),
        "files": {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("actor_raw.npz", "actor_folded.npz", "state_probe_bank.npz")}}))


def write_zoo(root, rows_wanted):
    """A scale root whose held-out actors are synthetic."""
    plan = T.build_plan("scale", allow_ungated=True)
    T.write_plan(root, plan)
    for r in plan["rows"]:
        if r["regime_split"] == "sealed" and r["seed"] == 0:
            (root / "actors" / r["actor_id"]).mkdir(parents=True)
            (root / "actors" / r["actor_id"] / "metadata.json").write_text("never parsed")
        if (r["regime"], r["seed"]) in rows_wanted:
            write_actor_dir(root, plan, r)
    return plan


def v2_synthetic_zoo(bodies=("walker", "halfcheetah")):
    """Two anchors with all eight training seeds (0, 1 from v1, 3 .. 8 from v2) and one continuous regime with two."""
    zoo = F.synthetic_zoo(regimes=("ice", "grip"), seeds=F.TRAIN_SEEDS)
    for arm, regimes, seeds in (("v2_anchor", ("ice", "grip"), V.ANCHOR_TRAIN_SEEDS), ("v2_continuous", ("v2_c38",), V.CONTINUOUS_SEEDS)):
        zoo.policies += [dict(p, arm=arm) for p in F.synthetic_zoo(regimes, seeds).policies]
    zoo.policies = [p for p in zoo.policies if p["family"] in bodies]
    return zoo
