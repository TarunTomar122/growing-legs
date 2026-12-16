"""general_zoo_v1 specialists: manifests, from-scratch PPO, folded export, reciprocal-crossover pilot gate.

Data flow
---------
``write_plan`` (pilot: 20 actors, scale: 216) -> immutable ``<root>/plan.json``; ``train_shard`` trains rows with one
PPO configuration per body (identical across regimes) and exports ``<root>/actors/<body>__<regime>__s<seed>/``:

  actor_folded.npz       W1 b1 W2 b2 W3 b3 (float64); action = tanh(W3 tanh(W2 tanh(W1 obs + b1) + b2) + b3)
  actor_raw.npz          the same six arrays before folding + the normalizer (mu, sigma), for folded-vs-raw ablations
  state_probe_bank.npz   512 native TRAINING-rollout states and actions, tagged; never an encoder input at eval time
  metadata.json          identity, hashes, config, parity, home evaluation. Holds the regime label: not encoder-facing

Encoders read actors only through ``load_encoder_actor``, which accepts exactly the weight arrays (no critic, no
stochastic head, no label) and checks the nominal public graph hash. The final PPO iterate is exported; nothing is
selected on an evaluation. A directory appears under ``actors/`` only when complete (written aside, then renamed).

Pilot gate
----------
Every pilot actor runs in every pilot regime of its body on the same 32 native episodes. ``evaluate_pilot_gate`` is a
pure function of that score table. The paired impulse-response test is reported next to it as a diagnostic and does
not change a verdict.
"""

from __future__ import annotations

import functools
import hashlib
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import general_zoo_env as E
from .brax_export import artifact_from_brax, make_policy_apply
from .ppo_compiled import CompiledPPO, PPOConfig
from .schema import atomic_write_bytes, atomic_write_json, stable_hash

PLAN_KIND = "general_zoo_v1_plan"
COHORTS = ("pilot", "scale")
SEEDS = (0, 1, 2)
PILOT_SEEDS = (0, 1)
RESERVED_SEED = 2                    # unseen policy, seen regime: never used to fit an encoder
PILOT_REGIMES = {"ant": ("ice", "grip", "nominal", "pushes"), "walker": ("ice", "grip", "nominal", "pushes"),
                 "halfcheetah": ("ice", "grip")}
CONTRASTS = (("ice", "grip"), ("nominal", "pushes"))
ORDER_SEED = 20261215
WIDTH = 256
WEIGHT_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")
PARITY_TOL = 1e-6
PROBE_STATES, PROBE_TAG = 512, "training_rollout_states"
EVAL_EPISODES = 32

# gate
MIN_MARGIN_FRAC = 0.10               # pooled margin / (home specialist - zero action)
MIN_MEDIAN_SURVIVAL = 0.75
IMPULSE_SIZE, IMPULSE_WINDOW_S, IMPULSE_STATES_PER_ACTOR = 0.375, 0.5, 8
VERDICTS = ("RECIPROCAL_SPECIALISTS", "COMPETENT_BUT_NONSPECIFIC", "INSUFFICIENT_TRAINING")

_BODY_PPO = {
    "ant": dict(num_timesteps=20_000_000, discounting=0.97, unroll_length=10, reward_scaling=1.0),
    "walker": dict(num_timesteps=30_000_000, discounting=0.997, unroll_length=40, reward_scaling=0.1),
    "halfcheetah": dict(num_timesteps=20_000_000, discounting=0.97, unroll_length=10, reward_scaling=1.0),
}
_SMOKE = dict(num_envs=16, num_timesteps=1_600, num_evals=2, episode_length=20, unroll_length=5, batch_size=16,
              num_minibatches=2, updates_per_batch=1)


class ZooError(ValueError):
    """A plan, actor or artifact is missing, inconsistent or not what it claims to be."""


def ppo_config(family: str, timesteps: int | None = None, smoke: bool = False) -> PPOConfig:
    kw = dict(_BODY_PPO[family], width=WIDTH, num_envs=1024, num_evals=11, episode_length=E.horizon_steps(family))
    if smoke:
        kw.update(_SMOKE)
    elif timesteps is not None:
        kw["num_timesteps"] = int(timesteps)
    return PPOConfig(**kw)


# ---------------------------------------------------------------- manifests

def actor_row(family: str, regime: str, seed: int) -> dict:
    r = E.get_regime(regime)
    role = r.split if r.split != "train" else ("unseen_policy_seen_regime" if seed == RESERVED_SEED else "train_fit")
    return {"actor_id": f"{family}__{regime}__s{seed}", "family": family, "regime": regime, "seed": int(seed),
            "regime_split": r.split, "role": role, "ppo_seed": E.seed_from("ppo", family, regime, seed)}


def _shuffled(rows: list[dict], cohort: str) -> list[dict]:
    random.Random(f"{ORDER_SEED}/{cohort}").shuffle(rows)
    return [dict(r, index=i) for i, r in enumerate(rows)]


def pilot_manifest() -> list[dict]:
    """20 rows in a fixed random order (one GPU job each)."""
    return _shuffled([actor_row(f, r, s) for f in E.BODIES for r in PILOT_REGIMES[f] for s in PILOT_SEEDS], "pilot")


def scale_manifest() -> list[dict]:
    """216 rows: 3 bodies x 24 regimes x 3 seeds."""
    return _shuffled([actor_row(f, r, s) for f in E.BODIES for r in E.REGIMES for s in SEEDS], "scale")


def _config_sha(ppo: dict, push_mass: str) -> str:
    """Everything that must be equal for two actors of one body to belong to the same zoo."""
    return stable_hash({"version": E.VERSION, "ppo": ppo, "push_mass": push_mass, "catalog": E.catalog_sha256()})


def build_plan(cohort: str, timesteps: dict[str, int] | None = None, push_mass: str = "torso",
               pilot_root: Path | None = None, allow_ungated: bool = False) -> dict:
    """``scale`` needs the pilot root: its gate must say SCALE_ALLOWED (or ``allow_ungated``), and its qualified actors
    with this exact configuration are reused instead of retrained."""
    if cohort not in COHORTS:
        raise ZooError(f"cohort {cohort!r} not in {COHORTS}")
    E.push_impulse_unit("ant", push_mass)
    unknown = sorted(set(timesteps or {}) - set(E.BODIES))
    if unknown:
        raise ZooError(f"timesteps for unknown bodies {unknown}")
    ppo = {f: asdict(ppo_config(f, (timesteps or {}).get(f))) for f in E.BODIES}
    rows = pilot_manifest() if cohort == "pilot" else scale_manifest()
    plan = {"kind": PLAN_KIND, "version": E.VERSION, "cohort": cohort, "push_mass": push_mass, "ppo": ppo,
            "config_sha256": {f: _config_sha(ppo[f], push_mass) for f in E.BODIES},
            "catalog_sha256": E.catalog_sha256(), "public_graph_sha256": {f: E.public_graph_sha256(f) for f in E.BODIES},
            "push_com_dv_over_v0": {f: [k * E.push_impulse_unit(f, push_mass) / (b.total_mass * b.v0) for k in E.PUSH_RANGE]
                                    for f in E.BODIES for b in [E.nominal_body(f)]},
            "pilot_gate": None}
    if cohort == "scale":
        gate = None
        if pilot_root is not None and (Path(pilot_root) / "pilot_gate.json").exists():
            gate = json.loads((Path(pilot_root) / "pilot_gate.json").read_text())
        if (gate is None or gate["overall"] != "SCALE_ALLOWED") and not allow_ungated:
            raise ZooError(f"pilot gate is {gate and gate['overall']}; scale needs SCALE_ALLOWED or --allow-ungated")
        plan["pilot_gate"] = gate and {"overall": gate["overall"], "plan_sha256": gate["plan_sha256"]}
        for row in rows:
            row["reuse_from"] = None
            d = None if pilot_root is None else Path(pilot_root) / "actors" / row["actor_id"]
            if d is not None and (d / "metadata.json").exists():
                meta = verify_actor(d)
                if meta["qualified"] and meta["config_sha256"] == plan["config_sha256"][row["family"]]:
                    row["reuse_from"] = str(d.resolve())
    plan["rows"] = rows
    plan["plan_sha256"] = stable_hash(plan)
    return plan


def write_plan(root: Path, plan: dict) -> Path:
    path = Path(root) / "plan.json"
    if path.exists():
        raise ZooError(f"{path} exists; a plan is immutable (use a new root)")
    return atomic_write_json(path, plan)


def load_plan(root: Path) -> dict:
    path = Path(root) / "plan.json"
    if not path.exists():
        raise ZooError(f"{path} is missing (run `plan` first)")
    plan = json.loads(path.read_text())
    if plan.get("kind") != PLAN_KIND or stable_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ZooError(f"{path} was edited or is not a {PLAN_KIND}")
    if plan["catalog_sha256"] != E.catalog_sha256() or plan["public_graph_sha256"] != {f: E.public_graph_sha256(f) for f in E.BODIES}:
        raise ZooError(f"{path} was written by another version of the regimes or bodies")
    return plan


def shard_rows(plan: dict, task_index: int, num_tasks: int) -> list[dict]:
    """Rows of one task (rows reused from the pilot are nobody's), grouped by body so that each body compiles once."""
    if not 0 <= task_index < num_tasks:
        raise ZooError(f"task index {task_index} outside 0..{num_tasks - 1}")
    rows = [r for r in plan["rows"] if not r.get("reuse_from")]
    return sorted(rows[task_index::num_tasks], key=lambda r: E.BODIES.index(r["family"]))


# ---------------------------------------------------------------- PPO

class GeneralPPO(CompiledPPO):
    """``CompiledPPO`` whose runtime argument is a regime (``env.regime_tree()``) and whose auto-reset is fresh."""

    def _wrapped(self, tree):
        return E.wrap_general(self.env.bind(tree), self.cfg.episode_length)


# ---------------------------------------------------------------- actors and export

class NumpyActor:
    """Deterministic float64 tanh MLP on physical observations."""

    def __init__(self, weights: dict, mu=None, sigma=None):
        self.w = {k: np.asarray(weights[k], np.float64) for k in WEIGHT_KEYS}
        self.mu, self.sigma = (None if v is None else np.asarray(v, np.float64) for v in (mu, sigma))

    def __call__(self, obs):
        w, x = self.w, np.asarray(obs, np.float64)
        if self.mu is not None:
            x = (x - self.mu) / self.sigma
        h = np.tanh(x @ w["W1"].T + w["b1"])
        return np.tanh(np.tanh(h @ w["W2"].T + w["b2"]) @ w["W3"].T + w["b3"])


def zero_actor(act_dim: int):
    return lambda obs: np.zeros(act_dim)


@functools.lru_cache(maxsize=None)
def _brax_apply(width: int, obs_dim: int, act_dim: int):
    return jax.jit(make_policy_apply(width, obs_dim, act_dim))


def brax_action64(params, obs, width: int, act_dim: int) -> np.ndarray:
    """The original unfolded Brax inference path, in float64, so that a parity gap is a folding error and not rounding."""
    with jax.enable_x64(True):
        p64 = jax.tree.map(lambda x: jnp.asarray(np.asarray(x), jnp.float64) if np.asarray(x).dtype.kind == "f" else x,
                           (params[0], params[1]))
        x = jnp.asarray(np.asarray(obs, np.float64))
        return np.asarray(_brax_apply(width, x.shape[-1], act_dim)(p64, x))


def actor_arrays(params, graph) -> tuple[dict, dict]:
    """(folded, raw) weight arrays of a Brax PPO actor: W1' = W1 / sigma, b1' = b1 - W1' mu, in float64."""
    art = artifact_from_brax(params, graph)
    arrays = lambda a: {k: v for i in range(3) for k, v in ((f"W{i + 1}", a.weights[i]), (f"b{i + 1}", a.biases[i]))}  # noqa: E731
    return arrays(art.fold_normalizer()), dict(arrays(art), mu=art.normalizer.mean, sigma=art.normalizer.denom)


def fold_actor(params, graph, obs, tol: float = PARITY_TOL) -> tuple[dict, dict, dict]:
    """(folded arrays, raw arrays, parity report). Raises when folded and Brax actions differ by more than ``tol``."""
    folded, raw = actor_arrays(params, graph)
    obs, width = np.asarray(obs, np.float64), len(folded["b1"])
    ref, got = brax_action64(params, obs, width, graph.act_dim), NumpyActor(folded)(obs)
    raw_got = NumpyActor(raw, raw["mu"], raw["sigma"])(obs)
    f32 = np.asarray(_brax_apply(width, graph.obs_dim, graph.act_dim)(tuple(params[:2]), jnp.asarray(obs, jnp.float32)))
    rep = {"max_abs_folded": float(np.abs(got - ref).max()), "max_abs_raw": float(np.abs(raw_got - ref).max()),
           "max_abs_brax_float32_diagnostic": float(np.abs(f32 - ref).max()), "n_obs": len(obs), "tol": tol}
    if not max(rep["max_abs_folded"], rep["max_abs_raw"]) <= tol:          # also catches NaN
        raise ZooError(f"fold parity failed: {rep}")
    return folded, raw, rep


def _npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rollout_states(env: E.GeneralRegimeNativeEnv, actor, n: int, namespace: str, horizon: int | None = None) -> dict:
    """``n`` states drawn uniformly from deterministic native episodes of ``namespace``."""
    traces, total, ep = [], 0, 0
    while total < 2 * n and ep < 64:
        tr = E.run_episode(env, actor, env.episode_start(namespace, ep), horizon, record=True)["trace"]
        traces.append(dict(tr, episode=np.full(len(tr["obs"]), ep), t=np.arange(len(tr["obs"]))))
        total, ep = total + len(tr["obs"]), ep + 1
    pool = {k: np.concatenate([t[k] for t in traces]) for k in traces[0]}
    idx = np.random.default_rng(E.seed_from("thin", namespace)).choice(total, n, replace=total < n)
    return {k: v[np.sort(idx)] for k, v in pool.items()}


def export_actor(out: Path, params, env: E.GeneralRegimeNativeEnv, row: dict, meta: dict, horizon: int | None = None,
                 episodes: int = EVAL_EPISODES) -> dict:
    """Fold, verify, evaluate at home and write one actor directory atomically. Returns its metadata."""
    out = Path(out)
    if out.exists():
        raise ZooError(f"{out} exists")
    graph_sha = E.public_graph_sha256(env.graph)
    if graph_sha != E.public_graph_sha256(row["family"]) or env.family != row["family"]:
        raise ZooError(f"{row['actor_id']}: the environment's graph is not the nominal public graph")
    probe_actor = NumpyActor(actor_arrays(params, env.graph)[0])
    held = rollout_states(env, probe_actor, PROBE_STATES, "export_parity", horizon)["obs"]
    rng = np.random.default_rng(0)
    wide = held.mean(0) + (10.0 * held.std(0) + 1.0) * rng.normal(size=held.shape)
    folded, raw, parity = fold_actor(params, env.graph, np.concatenate([held, wide]))
    actor = NumpyActor(folded)
    bank = rollout_states(env, actor, PROBE_STATES, f"{PROBE_TAG}/{row['actor_id']}", horizon)
    home = home_evaluation(env, actor, episodes, horizon)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    atomic_write_bytes(tmp / "actor_folded.npz", _npz_bytes(folded))
    atomic_write_bytes(tmp / "actor_raw.npz", _npz_bytes(raw))
    atomic_write_bytes(tmp / "state_probe_bank.npz", _npz_bytes(dict(bank, tag=np.array(PROBE_TAG))))
    rec = dict(meta, **{k: row[k] for k in ("actor_id", "family", "regime", "seed", "regime_split", "role", "ppo_seed")},
               version=E.VERSION, encoder_facing=False, regime_spec=asdict(env.regime), push_mass=env.push_mass,
               public_graph_sha256=graph_sha, parity=parity, home=home, qualified=is_competent(home)["ok"],
               compiled_physics=E.verify_compiled_physics(env.mj_model, env.family, env.regime),
               files={n: _sha(tmp / n) for n in ("actor_folded.npz", "actor_raw.npz", "state_probe_bank.npz")})
    atomic_write_json(tmp / "metadata.json", rec)
    os.replace(tmp, out)
    return rec


def verify_actor(path: Path) -> dict:
    """Metadata of a complete actor directory whose files match their hashes."""
    path = Path(path)
    if not (path / "metadata.json").exists():
        raise ZooError(f"{path}: no complete actor")
    meta = json.loads((path / "metadata.json").read_text())
    for n, sha in meta["files"].items():
        if _sha(path / n) != sha:
            raise ZooError(f"{path / n} does not match its recorded hash")
    if meta["public_graph_sha256"] != E.public_graph_sha256(meta["family"]):
        raise ZooError(f"{path}: public graph hash is not the nominal graph of {meta['family']}")
    return meta


def load_encoder_actor(path: Path, which: str = "folded") -> dict[str, np.ndarray]:
    """The only arrays an encoder may read: six weight arrays (``raw`` adds mu, sigma). Fails on anything extra."""
    want = {"folded": WEIGHT_KEYS, "raw": WEIGHT_KEYS + ("mu", "sigma")}[which]
    with np.load(Path(path) / f"actor_{which}.npz", allow_pickle=False) as z:
        if set(z.files) != set(want):
            raise ZooError(f"{path}: actor_{which}.npz holds {sorted(z.files)}, expected {sorted(want)}")
        return {k: z[k] for k in want}


def load_state_probe_bank(path: Path, purpose: str) -> dict[str, np.ndarray]:
    """Training-rollout states of an actor; ``purpose`` must be "training" (an encoder never sees them at eval time)."""
    if purpose != "training":
        raise ZooError("state_probe_bank.npz is training-only")
    with np.load(Path(path) / "state_probe_bank.npz", allow_pickle=False) as z:
        if str(z["tag"]) != PROBE_TAG:
            raise ZooError(f"{path}: probe bank tag {z['tag']}")
        return {k: z[k] for k in z.files if k != "tag"}


def is_competent(cell: dict) -> dict:
    """A specialist at home: better than zero action, forward (commanded) travel, and long median survival."""
    checks = {"advantage": cell["score"] > cell["zero_score"], "travel": cell["commanded_distance"] > 0.0,
              "survival": cell["median_survival_frac"] >= MIN_MEDIAN_SURVIVAL}
    return {"ok": all(checks.values()), **checks}


def home_evaluation(env, actor, episodes: int, horizon: int | None = None) -> dict:
    """Own regime, on episodes the pilot gate never uses."""
    out = E.evaluate_native(env, actor, episodes, "home", horizon)
    out["zero_score"] = E.evaluate_native(env, zero_actor(env.action_size), episodes, "home", horizon)["score"]
    return out


# ---------------------------------------------------------------- training

def _git_rev() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train_shard(root: Path, task_index: int, num_tasks: int, smoke: bool = False, timesteps: int | None = None,
                log=print) -> list[dict]:
    """Train the missing actors of one shard. ``smoke`` uses a tiny budget and writes to ``<root>/smoke`` only.
    ``timesteps`` overrides the plan's budget; it changes the config hash, so such actors do not pass as the plan's."""
    root, plan = Path(root), load_plan(root)
    if str(jax.config.jax_default_matmul_precision) != "highest" and not smoke:
        raise ZooError("set JAX_DEFAULT_MATMUL_PRECISION=highest before importing jax")
    out_root, ppos, done = root / "smoke" if smoke else root, {}, []
    for row in shard_rows(plan, task_index, num_tasks):
        out = out_root / "actors" / row["actor_id"]
        if out.exists():
            verify_actor(out)
            log(f"{row['actor_id']}: complete, skipped")
            continue
        family, t0 = row["family"], time.time()
        cfg = ppo_config(family, smoke=True) if smoke else PPOConfig(**plan["ppo"][family])
        if timesteps is not None and not smoke:
            cfg = replace(cfg, num_timesteps=int(timesteps))
        env = E.GeneralRegimeMJXEnv(family, row["regime"], plan["push_mass"])
        native = E.GeneralRegimeNativeEnv(family, row["regime"], plan["push_mass"])
        if family not in ppos:
            ppos[family] = GeneralPPO(env, cfg)
        ppo, curve = ppos[family], []

        def on_epoch(e, steps, params, metrics):
            actor = NumpyActor(actor_arrays(params, native.graph)[0])
            ev = E.evaluate_native(native, actor, 4, "progress")
            curve.append({"epoch": e, "env_steps": steps, "wall_s": round(time.time() - t0, 1),
                          **{k: ev[k] for k in ("score", "commanded_distance", "median_survival_frac")}})
            log(f"{row['actor_id']} {json.dumps(curve[-1])}")

        params, steps = ppo.train(env.regime_tree(), row["ppo_seed"], on_epoch)
        meta = {"smoke": smoke, "plan_sha256": plan["plan_sha256"], "ppo": asdict(cfg), "env_steps": steps,
                "config_sha256": _config_sha(asdict(cfg), plan["push_mass"]), "training_curve": curve,
                "wall_s": time.time() - t0, "git_rev": _git_rev(), "device": str(jax.devices()[0]),
                "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision)}
        rec = export_actor(out, params, native, row, meta)
        log(f"{row['actor_id']}: exported, qualified={rec['qualified']}, {rec['wall_s']:.0f} s, "
            f"parity={rec['parity']['max_abs_folded']:.1e}, compiled={ppo.compiled_counts()}")
        done.append(rec)
    return done


def status(root: Path) -> dict:
    plan, rows = load_plan(root), []
    for r in plan["rows"]:
        d = Path(r.get("reuse_from") or Path(root) / "actors" / r["actor_id"])
        state = "missing"
        if (d / "metadata.json").exists():
            state = "qualified" if json.loads((d / "metadata.json").read_text())["qualified"] else "not_qualified"
        rows.append({"index": r["index"], "actor_id": r["actor_id"], "state": state, "reused": bool(r.get("reuse_from"))})
    counts = {s: sum(x["state"] == s for x in rows) for s in ("qualified", "not_qualified", "missing")}
    return {"cohort": plan["cohort"], "total": len(rows), **counts, "reused": sum(x["reused"] for x in rows), "rows": rows}


# ---------------------------------------------------------------- pilot evaluation

@functools.lru_cache(maxsize=None)
def _native_env(family, regime, push_mass):
    return E.GeneralRegimeNativeEnv(family, regime, push_mass)


def _folded(path) -> NumpyActor:
    return NumpyActor(load_encoder_actor(path, "folded"))


def _score_cell(job: tuple) -> dict:
    family, regime, seed, path, column, push_mass, episodes, horizon = job
    env = _native_env(family, column, push_mass)
    actor = zero_actor(env.action_size) if path is None else _folded(path)
    return dict(E.evaluate_native(env, actor, episodes, "pilot_gate", horizon), family=family, regime=regime, seed=seed,
                column=column)


def impulse_response(env: E.GeneralRegimeNativeEnv, actor, states, window_s: float = IMPULSE_WINDOW_S) -> dict:
    """Odd part (half the difference) of the response to +J and -J from each physical state: the actor's feedback with
    its undisturbed gait removed. ``action`` (S, T, act); ``recovery`` (S, T, 3) = forward speed / v0, height / h0, pitch.
    After a fall the last physical values are held and the action is zero."""
    b, T = env.body, int(round(window_s / env.dt))
    A, X = np.zeros((2, len(states), T, env.action_size)), np.zeros((2, len(states), T, 3))
    fell = np.zeros((2, len(states)), bool)
    for s, (q, v) in enumerate(states):
        for j, sign in enumerate((1.0, -1.0)):
            obs = env.reset_to(q, v, E.single_push(env.family, sign * IMPULSE_SIZE, 0, env.push_mass))
            for t in range(T):
                A[j, s, t] = actor(obs)
                obs, _, done, _ = env.step(A[j, s, t])
                d = env.data
                X[j, s, t] = d.qvel[b.x_q] / b.v0, env.height(d.qpos) / b.h0, env.pitch(d.qpos, np)
                if done:
                    X[j, s, t:] = np.nan_to_num(X[j, s, t])
                    fell[j, s] = True
                    break
    return {"action": (A[0] - A[1]) / 2, "recovery": (X[0] - X[1]) / 2, "fall_frac": float(fell.mean())}


def impulse_contrast(family: str, contrast: tuple[str, str], paths: dict, push_mass: str, horizon: int | None = None,
                     per_actor: int = IMPULSE_STATES_PER_ACTOR) -> dict:
    """Between-regime vs within-regime (seed) divergence of the impulse responses of one contrast's actors.

    All actors start from the same states, pooled equally from every actor's own home rollouts, in NOMINAL physics with
    no other push, so that a difference is a difference of controllers."""
    keys = [(r, s) for r in contrast for s in PILOT_SEEDS]
    actors = {k: _folded(paths[k]) for k in keys}
    states = []
    for r, s in keys:
        st = rollout_states(_native_env(family, r, push_mass), actors[(r, s)], per_actor, "impulse_states", horizon)
        states += list(zip(st["qpos"], st["qvel"]))
    spec = replace(E.REGIMES["nominal"], name="nominal_single_push", pushes=True)
    env = E.GeneralRegimeNativeEnv(family, spec, push_mass)
    resp = {k: impulse_response(env, a, states) for k, a in actors.items()}
    out = {"n_states": len(states), "relative_impulse": IMPULSE_SIZE, "window_s": IMPULSE_WINDOW_S,
           "fall_frac": {f"{r}_s{s}": resp[(r, s)]["fall_frac"] for r, s in keys}}
    for what in ("action", "recovery"):
        dist = lambda a, b: float(np.sqrt(np.mean((resp[a][what] - resp[b][what]) ** 2)))  # noqa: B023, E731
        pairs = list(itertools.combinations(keys, 2))
        between = float(np.mean([dist(a, b) for a, b in pairs if a[0] != b[0]]))
        within = float(np.mean([dist(a, b) for a, b in pairs if a[0] == b[0]]))
        out[what] = {"between_regime_rms": between, "within_regime_rms": within,
                     "ratio": between / within if within > 0 else None}
    out["between_exceeds_within"] = all(out[w]["ratio"] is not None and out[w]["ratio"] > 1.0 for w in ("action", "recovery"))
    return out


def _impulse_job(job: tuple) -> dict:
    return impulse_contrast(*job)


def evaluate_pilot_gate(cells: list[dict], impulse: dict | None = None) -> dict:
    """Verdicts from the score table. ``cells``: one dict per (family, regime, seed, column) with ``score``,
    ``commanded_distance``, ``median_survival_frac``; the zero-action baseline is the row with ``regime=None``.

    For a contrast (r, s) and each home h with other regime o:
      margin(h, seed) = S(h_seed, h) - S(o_seed, h)    must be > 0 for every seed
      pooled margin   = mean over seeds                must be >= 10 % of mean_seed S(h_seed, h) - S(zero, h)
    Competence (every seed at home): score above zero action, forward travel, median survival >= 75 %.
    A missing cell is INSUFFICIENT_TRAINING: the gate never passes on partial data."""
    table = {}
    for c in cells:
        k = (c["family"], c["regime"], c["seed"] if c["regime"] is not None else None, c["column"])
        if k in table:
            raise ZooError(f"duplicate cell {k}")
        table[k] = c
    contrasts, crossed = {}, {}
    for f in E.BODIES:
        for pair in CONTRASTS:
            if not set(pair) <= set(PILOT_REGIMES[f]):
                continue
            homes, missing, competent, specific = {}, [], True, True
            for h, o in (pair, pair[::-1]):
                need = [(f, r, s, h) for r in (h, o) for s in PILOT_SEEDS] + [(f, None, None, h)]
                gone = [k for k in need if k not in table or table[k]["score"] is None]
                if gone:
                    missing += ["/".join(map(str, k)) for k in gone]
                    continue
                zero = table[(f, None, None, h)]["score"]
                own = [dict(table[(f, h, s, h)], zero_score=zero) for s in PILOT_SEEDS]
                margins = [own[i]["score"] - table[(f, o, s, h)]["score"] for i, s in enumerate(PILOT_SEEDS)]
                adv, pooled = float(np.mean([c["score"] for c in own])) - zero, float(np.mean(margins))
                comp = [is_competent(c) for c in own]
                homes[h] = {"home_scores": [c["score"] for c in own], "zero_score": zero, "home_advantage": adv,
                            "margin_by_seed": margins, "pooled_margin": pooled,
                            "pooled_margin_frac": pooled / adv if adv > 0 else None, "competence_by_seed": comp,
                            "margins_positive": min(margins) > 0,
                            "margin_large_enough": adv > 0 and pooled >= MIN_MARGIN_FRAC * adv}
                competent &= all(c["ok"] for c in comp)
                specific &= homes[h]["margins_positive"] and homes[h]["margin_large_enough"]
            verdict = VERDICTS[2] if missing or not competent else VERDICTS[0] if specific else VERDICTS[1]
            name = f"{f}:{pair[0]}_vs_{pair[1]}"
            contrasts[name] = {"family": f, "pair": list(pair), "verdict": verdict, "homes": homes, "missing": missing,
                               "impulse_response": (impulse or {}).get(name)}
            crossed[(f, pair)] = verdict == VERDICTS[0]
    key = CONTRASTS[0]
    ok = crossed[("ant", key)] and (crossed[("walker", key)] or crossed[("halfcheetah", key)])
    return {"overall": "SCALE_ALLOWED" if ok else "DIAGNOSE_FIRST", "contrasts": contrasts,
            "rule": {"scale_allowed": "ice_vs_grip RECIPROCAL_SPECIALISTS on ant and on walker or halfcheetah",
                     "min_pooled_margin_frac": MIN_MARGIN_FRAC, "min_median_survival": MIN_MEDIAN_SURVIVAL,
                     "impulse_response": "diagnostic, not part of the verdict"}}


def run_pilot_eval(root: Path, workers: int = 1, episodes: int = EVAL_EPISODES, horizon: int | None = None,
                   log=print) -> dict:
    """Score every pilot actor in every pilot regime of its body and write ``pilot_gate.json`` + ``summary.txt``.

    Refuses to run until all 20 actors are complete and share the plan's configuration, so the gate is read once."""
    root, plan = Path(root), load_plan(root)
    if plan["cohort"] != "pilot":
        raise ZooError("the pilot gate needs a pilot root")
    if (root / "pilot_gate.json").exists():
        raise ZooError(f"{root / 'pilot_gate.json'} exists; the gate is evaluated once")
    paths, problems = {}, []
    for r in plan["rows"]:
        d = root / "actors" / r["actor_id"]
        try:
            meta = verify_actor(d)
        except ZooError as e:
            problems.append(str(e))
            continue
        if meta["smoke"] or any(meta[k] != r[k] for k in ("actor_id", "ppo_seed")) or \
                meta["config_sha256"] != plan["config_sha256"][r["family"]]:
            problems.append(f"{d}: not trained with this plan's configuration")
        paths[(r["family"], r["regime"], r["seed"])] = str(d)
    if problems:
        raise ZooError("pilot incomplete:\n  " + "\n  ".join(problems))
    pm = plan["push_mass"]
    jobs = [(f, r, s, p, c, pm, episodes, horizon) for (f, r, s), p in paths.items() for c in PILOT_REGIMES[f]]
    jobs += [(f, None, None, None, c, pm, episodes, horizon) for f in E.BODIES for c in PILOT_REGIMES[f]]
    names = [(f, pair) for f in E.BODIES for pair in CONTRASTS if set(pair) <= set(PILOT_REGIMES[f])]
    ijobs = [(f, pair, {(r, s): paths[(f, r, s)] for r in pair for s in PILOT_SEEDS}, pm, horizon) for f, pair in names]
    log(f"{len(jobs)} cells x {episodes} episodes, {len(ijobs)} impulse contrasts, {workers} workers")
    if workers > 1:
        import multiprocessing as mp

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            fc, fi = ex.map(_score_cell, jobs), ex.map(_impulse_job, ijobs)
            cells, imp = list(fc), list(fi)
    else:
        cells, imp = [_score_cell(j) for j in jobs], [_impulse_job(j) for j in ijobs]
    gate = evaluate_pilot_gate(cells, {f"{f}:{p[0]}_vs_{p[1]}": x for (f, p), x in zip(names, imp)})
    gate.update(kind="general_zoo_v1_pilot_gate", plan_sha256=plan["plan_sha256"], episodes=episodes,
                config_sha256=plan["config_sha256"], push_mass=pm, git_rev=_git_rev(), cells=cells)
    atomic_write_bytes(root / "summary.txt", render_summary(gate).encode())
    atomic_write_json(root / "pilot_gate.json", gate)
    return gate


def render_summary(gate: dict) -> str:
    num = lambda x, f="+.3f": "n/a" if x is None else format(x, f)  # noqa: E731
    lines = [f"general_zoo_v1 pilot gate: {gate['overall']}", f"rule: {gate['rule']['scale_allowed']}", ""]
    for name, c in gate["contrasts"].items():
        lines.append(f"{name}: {c['verdict']}")
        for h, x in c["homes"].items():
            fails = sorted({k for comp in x["competence_by_seed"] for k, v in comp.items() if k != "ok" and not v})
            lines.append(f"  home {h:8s} advantage over zero {num(x['home_advantage'])}  margin by seed "
                         f"{', '.join(map(num, x['margin_by_seed']))}  pooled {num(x['pooled_margin'])} "
                         f"({num(x['pooled_margin_frac'], '+.0%')} of advantage)" + (f"  fails: {', '.join(fails)}" if fails else ""))
        if c["missing"]:
            lines.append(f"  missing: {', '.join(c['missing'])}")
        if c["impulse_response"]:
            i = c["impulse_response"]
            lines.append("  impulse response, between / within regime (diagnostic): " + ", ".join(
                f"{w} {num(i[w]['between_regime_rms'], '.3f')} / {num(i[w]['within_regime_rms'], '.3f')}" for w in ("action", "recovery")))
    if gate.get("cells"):
        lines += ["", "S(row actor, column regime): mean reward per horizon step; commanded distance (m); median survival"]
        for f in E.BODIES:
            cols = PILOT_REGIMES[f]
            lines.append(f"{f:>22s} " + " ".join(f"{c:>22s}" for c in cols))
            rows = {}
            for c in (c for c in gate["cells"] if c["family"] == f):
                rows.setdefault("zero action" if c["regime"] is None else f"{c['regime']} s{c['seed']}", {})[c["column"]] = c
            for r, by in rows.items():
                lines.append(f"{r:>22s} " + " ".join(
                    f"{num(by[c]['score'])} {num(by[c]['commanded_distance'], '+7.2f')} {num(by[c]['median_survival_frac'], '5.2f')}".rjust(22)
                    for c in cols))
    return "\n".join(lines) + "\n"
