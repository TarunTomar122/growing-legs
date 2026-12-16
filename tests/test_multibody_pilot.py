"""Foundation plan, step 2B: bodies and plan of the multi-body pilot zoo, the multi-body codec, typed-port copying and the zero-shot evaluator.
CPU only, synthetic actors; native MuJoCo for 2 control steps per episode, MJX for 3 steps of one body pair."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from fae_helpers import QUIET, FakeCollector, fast_compile  # noqa: F401  (fast_compile: autouse)

from policy_codec import general_fae as F
from policy_codec import general_zoo_env as E
from policy_codec import general_zoo_train as T
from policy_codec import multibody_fae as M
from policy_codec import multibody_zoo as Z

ROOT = Path(__file__).resolve().parents[1]
V1_CATALOG_SHA256 = E.catalog_sha256()
HOPPERS = [Z.shape_spec("hopper", x) for x in (0.8, 0.9, 1.2)]
TINY = M.MultiBodyConfig(**{**{k: v for k, v in M.SMOKE.items() if k != "seed"}, "learning_rate": 1e-2, "steps": 8, "offline_warmstart_steps": 2, "dagger_every": 4})
equal = lambda a, b: all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))  # noqa: E731
graph = lambda f, x=1.0: Z.build_body(Z.shape_spec(f, x)).graph  # noqa: E731


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_files(d, raw):
    d.mkdir(parents=True)
    np.savez(d / "actor_raw.npz", **raw)
    np.savez(d / "actor_folded.npz", **F.fold_raw(raw))
    np.savez(d / "state_probe_bank.npz", obs=raw["mu"] + raw["sigma"] * np.random.default_rng(0).normal(size=(40, len(raw["mu"]))), tag=np.array(T.PROBE_TAG))
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in Z.ACTOR_FILES}


def write_actors(root, plan, wanted):
    """Synthetic actors with the file layout of ``multibody_zoo.export_actor`` for the rows that ``wanted`` selects."""
    for r in filter(wanted, plan["rows"]):
        d = Z.actor_path(root, r)
        files = write_files(d, M.synthetic_raw(Z.plan_body(plan, r["body_id"]), r["regime"], r["seed"], 16))
        (d / "metadata.json").write_text(json.dumps({**{k: r[k] for k in Z._IDENTITY}, "smoke": False, "qualified": True, "push_mass": plan["push_mass"], "files": files,
                                                     "config_sha256": plan["config_sha256"][r["body_id"]], "public_graph_sha256": plan["bodies"][r["body_id"]]["public_graph_sha256"]}))


@pytest.fixture(scope="module")
def plan():
    return Z.build_plan(**QUIET)


@pytest.fixture(scope="module")
def zoo_root(plan, tmp_path_factory):
    """A pilot root with two training shapes and the held-out shape of every family, in two regimes."""
    root = tmp_path_factory.mktemp("zoo")
    Z.write_plan(root, plan)
    write_actors(root, plan, lambda r: r["shape"] < 1.1 and r["regime"] in ("nominal", "ice") and r["seed"] == 0)
    return root


@pytest.fixture(scope="module")
def no_walker(zoo_root, tmp_path_factory):
    """Smoke training from the zoo without Walker, through the command line."""
    out = tmp_path_factory.mktemp("ckpt") / "no_walker"
    assert script("train_multibody_fae").main(["train", "--smoke", "--zoo-root", str(zoo_root), "--exclude-families", "walker", "--allow-missing", "--dagger-every", "0",
                                               "--out", str(out)]) == 0
    return M.Checkpoint(out)


# ====================================================================== 1. bodies

def test_pilot_and_hopper_bodies_build_with_identifiable_ports_and_xml_coordinates(plan):
    specs = [Z.plan_body(plan, i) for i in plan["bodies"]] + HOPPERS
    ports = Z.check_bodies(specs)                                                # raises on two ports that the decoder cannot tell apart
    assert len(specs) == 15 and len({p["public_graph_sha256"] for p in ports.values()}) == 15 and max(p["min_rounds"] for p in ports.values()) <= 5
    for spec in specs:
        b = Z.build_body(spec)
        assert set(b.graph.params) == {"body", "nominal_height", "home_qpos", "branch_tags"} and b.graph.params["home_qpos"] == b.home.tolist()
        assert b.graph.params["body"] == b.params.to_dict() and b.graph.params["nominal_height"] == b.h0
        assert b.v0 == pytest.approx((E.G0 * b.h0) ** 0.5) and b.t0 == pytest.approx(b.h0 / b.v0) and b.total_mass == pytest.approx(b.model.body_mass.sum())
        mu, sigma = F.xml_target_norm(b.graph)                                   # refuses a modified Ant without home_qpos
        assert mu.shape == sigma.shape == (b.graph.obs_dim,) and (sigma > 0).all() and np.isfinite(mu).all()
        assert not any(p.is_global or p.target_kind == "task" for p in b.graph.obs_ports)                 # no clock, no command
    assert [Z.build_body(Z.shape_spec("ant", x)).h0 for x in (0.8, 0.9, 1.0)] == sorted(Z.build_body(Z.shape_spec("ant", x)).h0 for x in (0.8, 0.9, 1.0))

    for f in E.BODIES:                                                           # an unmodified body is v1's body
        b, v1 = Z.build_body(f), E.nominal_body(f)
        assert set(b.graph.params) - set(v1.graph.params) == {"home_qpos"}       # ``graph_from_model`` adds branch_tags to every graph
        assert (b.xml, b.h0, b.v1_graph_sha256, b.foot_names) == (v1.xml, v1.h0, E.public_graph_sha256(f), v1.foot_names)
        assert Z.GE.reward_coefficients(b.spec, "economical") == E.reward_coefficients(f, "economical")
    assert E.nominal_body("walker") is not Z.build_body("walker") and E.catalog_sha256() == V1_CATALOG_SHA256           # the public module is untouched
    two = Z.build_body("walker", {"leg_len": 0.5, "torso_len": 0.35})
    assert two.body_id.startswith("walker__b") and two.params.leg_len == 0.5
    for bad in ({"no_such_field": 1.0}, {"leg_len": float("nan")}, {"leg_len": "long"}):
        with pytest.raises(Z.MultiBodyError):
            Z.BodySpec("walker", bad)
    with pytest.raises(Z.MultiBodyError, match="same body"):
        Z.check_bodies([Z.shape_spec("walker", 0.8), Z.BodySpec("walker", Z.shape_spec("walker", 0.8).overrides, "again")])


def test_bound_shape_matches_native_mujoco_and_shares_one_compilation():
    """The MJX environment of the nominal Walker, bound to two other shapes: those bodies' own physics, units, reset and pushes."""
    base, traces = Z.MJXEnv(Z.BodySpec("walker"), "nominal"), []

    @jax.jit
    def step(tree, s, a):
        traces.append(1)
        return base.bind(tree).step(s, a)

    for x, regime in ((0.8, "pushes"), (1.2, "economical")):
        spec = Z.shape_spec("walker", x)
        own, native = Z.MJXEnv(spec, regime), Z.NativeEnv(spec, regime, "total")
        q, v, sched = own.fresh_start(jax.random.PRNGKey(3))
        q2, v2, sched2 = base.bind(own.regime_tree()).fresh_start(jax.random.PRNGKey(3))
        for a, b in ((q, q2), (v, v2), (sched["onset"], sched2["onset"]), (sched["force"], sched2["force"])):
            np.testing.assert_allclose(a, b, rtol=1e-6)
        sched = {"onset": np.array(sched["onset"]), "force": np.array(sched["force"], float)}
        sched["onset"][0] = 2                                                    # a push within the first step
        s, _ = base.bind(own.regime_tree()).reset_to(q, v, sched), native.reset_to(np.array(q, float), np.array(v, float), sched)
        pushed = 0.0
        for k in range(3):
            a = np.random.default_rng(k).uniform(-0.3, 0.3, native.action_size)
            s = step(own.regime_tree(), s, jnp.asarray(a, jnp.float32))
            obs, reward, _, m = native.step(a)
            np.testing.assert_allclose(s.obs, obs, atol=2e-3)
            assert float(s.reward) == pytest.approx(reward, abs=1e-3) and float(s.metrics["impulse"]) == pytest.approx(m["impulse"], rel=1e-5, abs=1e-6)
            pushed += abs(m["impulse"])
        assert (pushed > 0) == (regime == "pushes")
    assert len(traces) == 1
    with pytest.raises(Z.MultiBodyError, match="structure"):
        base.bind(Z.MJXEnv(Z.BodySpec("hopper"), "nominal").regime_tree())


# ====================================================================== 2. plan, reuse, actors

def test_pilot_plan_has_144_slots_and_shards_cover_it(plan, tmp_path):
    rows = plan["rows"]
    assert len(rows) == len({r["actor_id"] for r in rows}) == 144 and len(plan["bodies"]) == 12
    assert {role: sum(r["role"] == role for r in rows) for role in Z.ROLES} == {"train_shape": 108, "dev_shape": 36}
    assert all((r["role"] == "dev_shape") == (r["shape"] == 0.9) for r in rows) and {r["regime"] for r in rows} == set(Z.PILOT["regimes"])
    assert plan["push_mass"] == "total" and not any(r["reuse_from"] for r in rows)
    shards = [Z.shard_rows(plan, i, 36) for i in range(36)]
    assert sorted(r["index"] for s in shards for r in s) == list(range(144)) and {len(s) for s in shards} == {4}
    Z.write_plan(tmp_path, plan)
    assert Z.load_plan(tmp_path) == json.loads(json.dumps(plan)) and Z.status(tmp_path)["missing"] == 144
    with pytest.raises(Z.MultiBodyError, match="immutable"):
        Z.write_plan(tmp_path, plan)
    (tmp_path / "plan.json").write_text((tmp_path / "plan.json").read_text().replace('"push_mass": "total"', '"push_mass": "torso"'))
    with pytest.raises(Z.MultiBodyError, match="edited"):
        Z.load_plan(tmp_path)


def test_reuse_v1_root_links_only_exact_provenance_matches(tmp_path, monkeypatch):
    v1, root = tmp_path / "v1", tmp_path / "zoo"
    v1_plan = T.build_plan("scale", push_mass="total", allow_ungated=True)
    T.write_plan(v1, v1_plan)
    row = {(r["family"], r["regime"], r["seed"]): r for r in v1_plan["rows"]}
    other_ppo = dict(v1_plan["ppo"]["ant"], num_timesteps=123)
    variants = {("walker", "nominal", 0): {}, ("walker", "ice", 1): {}, ("ant", "nominal", 0): {}, ("ant", "grip", 0): {"push_mass": "torso"}, ("ant", "ice", 0): {"ppo": other_ppo},
                ("ant", "uphill", 0): {"qualified": False}, ("ant", "backward", 0): {"regime_spec": asdict(E.REGIMES["nominal"])}, ("ant", "economical", 0): {"smoke": True}}
    for (f, regime, seed), change in variants.items():
        r = row[f, regime, seed]
        d = v1 / "actors" / r["actor_id"]
        files = write_files(d, M.synthetic_raw(Z.BodySpec(f), regime, seed, 16))
        (d / "metadata.json").write_text(json.dumps({**r, "version": E.VERSION, "smoke": False, "qualified": True, "push_mass": "total", "ppo": v1_plan["ppo"][f],
                                                     "config_sha256": v1_plan["config_sha256"][f], "regime_spec": asdict(E.REGIMES[regime]),
                                                     "public_graph_sha256": E.public_graph_sha256(f), "files": files, **change}))
    log, exact = [], {f"{f}__s100__{r}__s{s}" for (f, r, s), change in variants.items() if not change}
    plan = Z.build_plan(reuse_v1_root=v1, log=log.append)
    assert {r["actor_id"] for r in plan["rows"] if r["reuse_from"]} == exact and len(exact) == 3
    for name, why in (("grip", "push_mass"), ("ice", "ppo"), ("uphill", "qualified"), ("backward", "regime_spec"), ("economical", "smoke"), ("nominal__s1", "missing")):
        assert any(m.startswith(f"ant__s100__{name}") and why in m for m in log), (name, log)
    assert not any("s080" in m or "s090" in m for m in log)                      # modified bodies are no candidates
    Z.write_plan(root, plan)
    st = Z.status(root)
    assert (st["reused"], st["qualified"], st["missing"]) == (3, 3, 141)
    r = next(r for r in plan["rows"] if r["actor_id"] == "ant__s100__nominal__s0")
    raw, meta = Z.load_actor(root, r, Z.load_plan(root))                         # the link verifies under this plan and is the v1 actor
    assert equal(raw, {k: np.asarray(v, float) for k, v in M.synthetic_raw(Z.BodySpec("ant"), "nominal", 0, 16).items()})
    assert (Z.actor_path(root, r) / "actor_raw.npz").is_symlink() and meta["reused_from"]["actor_id"] == row["ant", "nominal", 0]["actor_id"]
    assert meta["public_graph_sha256"] == plan["bodies"]["ant__s100"]["public_graph_sha256"] != meta["reused_from"]["public_graph_sha256"]

    # `train` skips complete actors, links where only it was given the v1 root, and trains nothing for either
    late = tmp_path / "late"
    fresh = Z.build_plan(**QUIET)
    Z.write_plan(late, fresh)
    monkeypatch.setattr(Z, "shard_rows", lambda plan, i, n: [r for r in plan["rows"] if r["actor_id"] in exact])
    monkeypatch.setattr(Z, "MJXEnv", lambda *a: pytest.fail("an actor was trained"))
    jax.config.update("jax_default_matmul_precision", "highest")
    for words in ("linked", "skipped"):
        said = []
        assert Z.train_shard(late, 0, 1, reuse_v1_root=v1, log=said.append) == [] and len(said) == 3 and all(words in m for m in said)
    with open(v1 / "actors" / row["ant", "nominal", 0]["actor_id"] / "actor_raw.npz", "ab") as fh:
        fh.write(b"x")                                                           # an altered v1 actor is an error everywhere
    with pytest.raises(T.ZooError, match="hash"):
        Z.load_actor(root, r, plan)
    with pytest.raises(T.ZooError, match="hash"):
        Z.build_plan(reuse_v1_root=v1, **QUIET)


def test_export_of_brax_parameters_on_a_modified_body(plan, tmp_path):
    from brax.training.acme import running_statistics

    from policy_codec.brax_export import make_network_factory

    r = next(r for r in plan["rows"] if r["body_id"] == "walker__s080" and r["regime"] == "ice")
    spec, rng = Z.plan_body(plan, r["body_id"]), np.random.default_rng(0)
    o, a = Z.DIMS["walker"]
    norm = running_statistics.init_state(jax.ShapeDtypeStruct((o,), jnp.float32)).replace(mean=jnp.asarray(rng.normal(size=o), jnp.float32),
                                                                                         std=jnp.asarray(np.exp(rng.normal(size=o)), jnp.float32))
    params = norm, make_network_factory(T.WIDTH)(o, a).policy_network.init(jax.random.PRNGKey(0))
    meta = {"smoke": True, "config_sha256": "x", "ppo": {}}
    rec = Z.export_actor(Z.actor_path(tmp_path, r), params, Z.NativeEnv(spec, "ice", "total"), r, meta, horizon=2, episodes=1)
    assert rec["parity"]["max_abs_folded"] <= 1e-6 and rec["body"] == spec.to_json() and {"score", "zero_score"} <= set(rec["home"])
    assert Z.verify_actor(Z.actor_path(tmp_path, r), r, plan, allow_smoke=True)["actor_id"] == r["actor_id"]
    with pytest.raises(Z.MultiBodyError, match="not an actor of this plan"):
        Z.verify_actor(Z.actor_path(tmp_path, r), r, plan)                       # a smoke actor is never a zoo actor


# ====================================================================== 3. training and zero-shot decoding

def test_general_fae_hooks_leave_nominal_bodies_unchanged():
    for f in E.BODIES:
        raw = M.synthetic_raw(Z.BodySpec(f), "nominal", 0)
        for mode in ("full", "folded_physical"):
            assert equal(F.fingerprint(raw, f, mode), F.fingerprint(raw, {**F.public_body(f), "probes": F.physical_probes(f)}, mode))
            assert equal(F.fingerprint(raw, f, mode), F.fingerprint(raw, M.public_body(Z.BodySpec(f)), mode))      # home_qpos changes nothing that E reads


def test_smoke_training_on_several_shapes_per_family_resumes_and_passes_parity(tmp_path):
    specs = [Z.shape_spec(f, x) for f in ("ant", "walker", "halfcheetah") for x in (0.8, 1.0, 1.2)]
    zoo, sim = M.synthetic_zoo(specs, ("nominal", "ice"), (0, 1), 16), FakeCollector()
    tr = M.MultiBodyTrainer(zoo, TINY, sim, **QUIET)
    assert {n: len(m) for n, m in tr.members.items()} == {"o27a8n23": 3, "o17a6n17": 6} and dict(tr.layout) == {"o27a8n23": ("ant",) * 2, "o17a6n17": ("walker",) * 2 + ("halfcheetah",) * 2}
    seen = set()
    for step in range(12):
        batch = tr.sample_batch(step)
        for n, b in batch.items():
            seen |= {tr.members[n][k] for k in b["body"]}
            for k, idx in zip(b["body"], b["idx"]):
                assert set(idx.ravel()) <= set(tr.where[tr.members[n][k]][2])                    # a body's own policies only
    assert seen == set(tr.bodies)
    run = dict(checkpoint_every=4, log_every=1, smoke=True, **QUIET)
    tr.fit(tmp_path / "full", **run)
    assert {(f, kind) for f, kind, _ in sim.calls} == {(f, k) for f in E.BODIES for k in ("native", "perturbed")}         # one simulator call per family and kind
    assert {str(b) for _, _, what in sim.calls for b, _ in what} == set(tr.bodies)
    again = M.MultiBodyTrainer(zoo, TINY, FakeCollector(), **QUIET)
    again.fit(tmp_path / "killed", stop_after=4, **run)
    again.fit(tmp_path / "killed", resume=True, **run)
    full, killed = M.Checkpoint(tmp_path / "full"), M.Checkpoint(tmp_path / "killed")
    assert equal(full.params, killed.params) and full.rec["step"] == 8 and full.rec["complete"]
    losses = [json.loads(x)["loss"] for x in next((tmp_path / "full").glob("*.jsonl")).read_text().splitlines() if '"loss"' in x]
    assert np.isfinite(losses).all() and losses[-1] < losses[0]
    rec = full.rec
    assert rec["train_body_ids"] == [s.body_id for s in specs] and rec["train_actor_ids"] == sorted(p["actor_id"] for p in zoo.policies) and rec["train_families"] == sorted(E.BODIES)
    assert set(rec["parity"]) == set(rec["train_body_ids"]) and all(p["max_abs_actions"] <= 1e-6 and p["float32_max_abs_actions"] <= 5e-5 for p in rec["parity"].values())
    strict = M.MultiBodyTrainer(zoo, TINY, FakeCollector(), float32_action_tol=0.0, **QUIET)
    with pytest.raises(F.FAEError):
        strict.fit(tmp_path / "strict", stop_after=4, **run)                     # the gate stops an export, and nothing was written
    assert not (tmp_path / "strict" / F.CKPT_NAME).exists()


def test_exclude_family_then_zero_shot_decode_without_target_rollouts(no_walker, zoo_root, plan, tmp_path, monkeypatch):
    ck, rec = no_walker, no_walker.rec
    assert rec["train_families"] == ["ant", "halfcheetah"] and rec["train_body_ids"] == ["ant__s080", "ant__s100", "halfcheetah__s080", "halfcheetah__s100"]
    assert not any("walker" in a or "s090" in a for a in rec["train_actor_ids"]) and len(rec["train_actor_ids"]) == 8 and rec["config"]["target_norm_mode"] == "xml_physics"
    assert all(p["max_abs_actions"] <= 1e-6 and p["float32_max_abs_actions"] <= 5e-5 for p in rec["parity"].values())
    with pytest.raises(M.MultiBodyFAEError, match="only training regimes"):
        M.MultiBodyCollector(ck.cfg, "total").tree("walker", (Z.BodySpec("walker"), "nominal"), None)

    monkeypatch.setattr(mujoco, "mj_step", lambda *a: pytest.fail("a target was simulated"))
    monkeypatch.setattr(Z, "NativeEnv", lambda *a: pytest.fail("a target was simulated"))
    raw = M.synthetic_raw(Z.shape_spec("ant", 0.8), "ice", 0, 16)
    z = ck.encode(raw, Z.shape_spec("ant", 0.8))
    W1 = []
    for spec in (Z.shape_spec("ant", 0.9), Z.shape_spec("walker", 0.9), Z.shape_spec("walker", 1.2), *HOPPERS):
        g = Z.build_body(spec).graph
        assert spec.body_id not in rec["bodies"]
        folded = ck.decode(z[:ck.cfg.sem_dim], g)
        assert folded["W1"].shape[1] == g.obs_dim and folded["W3"].shape[0] == g.act_dim and all(np.isfinite(v).all() for v in folded.values())
        assert ck.export(tmp_path / spec.body_id, z[:ck.cfg.sem_dim], g) <= 1e-6                                          # reloaded file = decoder
        W1.append(folded["W1"])
    assert not np.array_equal(W1[1], W1[2])                                      # the decoder reads the shape
    with pytest.raises(M.MultiBodyFAEError, match="encoder"):
        ck.encode(M.synthetic_raw(HOPPERS[0], "ice", 0, 16), HOPPERS[0])         # Hopper is a decoding target only


# ====================================================================== 4. copying

def test_typed_port_copy_for_same_and_cross_topology():
    rng, home = np.random.default_rng(0), lambda f, x=1.0: (lambda b: np.concatenate([b.home, np.zeros(b.model.nv)])[b.obs_index])(Z.build_body(Z.shape_spec(f, x)))
    act = lambda w, x: np.tanh(M.S.mlp_logits_and_jacobian(w, x)[0])  # noqa: E731
    folded = {f: F.fold_raw(M.synthetic_raw(Z.BodySpec(f), "nominal", 0, 16)) for f in E.BODIES}
    for f in E.BODIES:                                                           # same topology: the donor's weights, full coverage
        pm = M.port_map(graph(f), graph(f, 0.9))
        c = pm["coverage"]
        assert c["same_topology"] and (c["obs"], c["act"]) == (1.0, 1.0) and equal(M.copy_policy(folded[f], pm), {k: folded[f][k] for k in T.WEIGHT_KEYS})
    matched = {("walker", "halfcheetah"): (17, 6), ("halfcheetah", "walker"): (17, 6), ("ant", "walker"): (13, 4), ("walker", "ant"): (13, 4)}
    for (d, t), want in matched.items():
        gd, gt = graph(d), graph(t, 0.9)
        pm = M.port_map(gd, gt)
        c, M_, A, w = pm["coverage"], pm["M"], pm["A"], M.copy_policy(folded[d], pm)
        assert not c["same_topology"] and (c["obs_matched"], c["act_matched"]) == want and (c["obs_total"], c["act_total"]) == (gt.obs_dim, gt.act_dim)
        assert c["obs"] == want[0] / gt.obs_dim and len(c["unmatched_obs"]) == gt.obs_dim - want[0] and len(c["unmatched_act"]) == gt.act_dim - want[1]
        assert ((M_ != 0).sum(0) <= 1).all() and ((M_ != 0).sum(1) <= 1).all() and set(np.unique(A)) <= {-1.0, 0.0, 1.0}                      # one port to one port
        np.testing.assert_allclose(pm["offset"] + M_ @ home(t, 0.9), home(d), atol=1e-12)                                                     # home maps to home
        x = home(t, 0.9) + rng.normal(size=(5, gt.obs_dim))
        np.testing.assert_allclose(act(w, x), act(folded[d], pm["offset"] + x @ M_.T) @ A.T, atol=1e-12)                                      # weights = wrapped policy
        assert not act(w, x)[:, [p.name in c["unmatched_act"] for p in gt.act_ports]].any()
    there, back = M.port_map(graph("walker"), graph("halfcheetah")), M.port_map(graph("halfcheetah"), graph("walker"))
    np.testing.assert_allclose(there["M"] @ back["M"], np.eye(17), atol=1e-12)
    assert M.port_map(graph("walker"), graph("hopper"))["coverage"]["act"] == 1.0
    donors = {Z.shape_spec(f, x).body_id: graph(f, x) for f in E.BODIES for x in (0.8, 1.0, 1.2)}
    assert [M.nearest_body(graph(f, 0.9), donors).split("__")[0] for f in E.BODIES] == list(E.BODIES)
    assert M.nearest_body(graph("walker", 0.9), {i: g for i, g in donors.items() if "walker" not in i}).startswith("halfcheetah")


# ====================================================================== 5. evaluator

def test_evaluator_smoke_writes_all_baselines_and_gates(no_walker, zoo_root, plan, tmp_path):
    out = tmp_path / "eval"
    rep = M.run_eval(no_walker.path, zoo_root, out, n_resets=2, boot_draws=50, horizon=2, **QUIET)
    saved, text = json.loads((out / "eval.json").read_text()), (out / "summary.txt").read_text()
    assert saved == json.loads(json.dumps(rep)) and saved["smoke"] and "SMOKE" in text
    assert saved["splits"] == {"dev_shape": ["ant__s090", "halfcheetah__s090"], "heldout_family": [f"walker__s{x}" for x in ("080", "090", "100", "120")], "train_shape": no_walker.rec["train_body_ids"]}
    assert len(saved["cells"]) == 8 * 2 + 8 * 4 + 8 and saved["max_export_gap"] <= 1e-6
    trained = set(no_walker.rec["train_actor_ids"])
    for c in saved["cells"]:
        assert set(c["result"]) == set(M.KINDS) and c["source"] in trained and all(len(r["score"]) == 2 for r in c["result"].values() if r)
        assert c["wrong_donor"].split("__")[:2] == c["source"].split("__")[:2] and c["wrong_donor"] != c["source"]
        assert (c["result"]["teacher"] is None) == (c["target_body"] == "walker__s120") and (c["teacher"] is None or c["teacher"].startswith(f"{c['target_body']}__{c['regime']}"))
        for k, v in c["copies"].items():
            assert (v is None and c["split"] == "train_shape") or (v["donor"] in trained and v["donor"] != (c["source"] if c["split"] == "train_shape" else None)), k
        if c["split"] != "train_shape":
            assert c["copies"]["copy_oracle"]["regime"] == c["regime"] and c["copies"]["copy_source"]["donor"] == c["source"]
    same = [c for c in saved["cells"] if (c["target_body"], c["regime"]) == ("ant__s090", "ice")]
    assert len(same) == 4 and len({json.dumps(c["result"]["zero"]) for c in same}) == len({json.dumps(c["result"]["teacher"]) for c in same}) == 1        # paired episodes
    assert same[0]["result"]["teacher"] == M.run_cell((Z.plan_body(plan, "ant__s090"), "ice", "total", str(zoo_root / "actors" / "ant__s090__ice__s0"), 2, 2))
    g = saved["groups"]["heldout_family/walker"]
    assert set(g["score"]) == set(M.KINDS) and 0 < g["coverage"]["copy_source"]["act"] < 1 and g["coverage"]["copy_retrieved"]["act"] == 1.0              # nearest: HalfCheetah
    assert all(len(g[k]["ci95"]) == 2 for k in ("true_minus_wrong", "true_minus_mean", "true_minus_copy_retrieved", "true_minus_copy_source"))
    assert all(x["true_minus_best_deployable_copy"] == x[f"true_minus_{x['best_deployable_copy']}"] for x in saved["groups"].values())
    gates = saved["gates"]
    assert set(gates) == {"heldout_shapes", "leave_walker_out"} and gates["leave_walker_out"]["verdict"] == gates["heldout_shapes"]["verdict"] == "INCOMPLETE"
    # every dev_shape cell has its teacher, yet 20 of the 2 x 6 x 2 planned ones do not exist; Walker: 4 x 6 x 2 planned, 3 x 2 exist
    assert all(c["teacher"] for c in saved["cells"] if c["split"] == "dev_shape")
    assert [(gates[k]["planned_target_teachers"], gates[k]["missing_target_teachers"], gates[k]["unqualified_target_teachers"]) for k in ("heldout_shapes", "leave_walker_out")] == [(24, 20, 0), (48, 42, 0)]
    assert (saved["planned_target_teachers"], saved["missing_target_teachers"], saved["unqualified_target_teachers"]) == (120, 20 + 42 + 40, 0)
    assert "missing_target_teachers 102, unqualified_target_teachers 0" in text and "missing_target_teachers 20, unqualified_target_teachers 0" in text
    assert set(gates["leave_walker_out"]["checks"]) == {"recovery", "survival"} and len(gates["heldout_shapes"]["checks"]) == 4 + 2 * 3 + 2 * 2
    for word in ("ORACLE", "retrieved", "wrong", "mean", "zero", "recovery", "survival", "port coverage", "leave_walker_out", "true - best deployable copy"):
        assert word in text, word
    with pytest.raises(M.MultiBodyFAEError, match="not empty"):
        M.run_eval(no_walker.path, zoo_root, out, **QUIET)
    with pytest.raises(M.MultiBodyFAEError, match="splits"):
        M.run_eval(no_walker.path, zoo_root, tmp_path / "x", ("sealed",), **QUIET)


def test_missing_target_teacher_is_not_replaced_by_another_seed(no_walker, zoo_root, plan, tmp_path):
    root = tmp_path / "zoo"
    shutil.copytree(zoo_root, root)
    shutil.rmtree(root / "actors" / "ant__s090__ice__s0")
    write_actors(root, plan, lambda r: r["actor_id"] == "ant__s090__ice__s1")    # same body and regime, another seed than the sources
    meta = root / "actors" / "halfcheetah__s090__ice__s0" / "metadata.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"qualified": False}))
    rep = M.run_eval(no_walker.path, root, tmp_path / "eval", ("dev_shape",), n_resets=1, boot_draws=20, horizon=1, **QUIET)
    for c in rep["cells"]:
        want = None if (c["target_body"], c["regime"]) == ("ant__s090", "ice") else f"{c['target_body']}__{c['regime']}__s0"
        assert c["teacher"] == want and (c["result"]["teacher"] is None) == (want is None)
    t, saved, text = rep["target_teachers"]["dev_shape"], json.loads((tmp_path / "eval" / "eval.json").read_text()), (tmp_path / "eval" / "summary.txt").read_text()
    assert t["planned"] == 24 and len(t["missing"]) == 20 and "ant__s090__ice__s0" in t["missing"] and "ant__s090__ice__s1" not in t["missing"]
    assert t["unqualified"] == ["halfcheetah__s090__ice__s0"]
    for x in (saved, saved["gates"]["heldout_shapes"]):
        assert (x["missing_target_teachers"], x["unqualified_target_teachers"]) == (20, 1)
    assert saved["gates"]["heldout_shapes"]["verdict"] == "INCOMPLETE" and text.count("missing_target_teachers 20, unqualified_target_teachers 1") == 2
    assert "dev_shape, unqualified: halfcheetah__s090__ice__s0" in text


def known_cells(split, f, relation, **score):
    """One cell per regime; a score is a number or {regime: number}."""
    base = {"teacher": 1.0, "zero": 0.0, "true": 0.8, "wrong": 0.3, "mean": 0.4, "copy_retrieved": 0.5, "copy_source": 0.6, "copy_oracle": 0.7} | score
    cov = {"regime": "ice", "coverage": {"obs": 1.0, "act": 1.0}}
    at = lambda v, r: v[r] if isinstance(v, dict) else v  # noqa: E731
    return [{"split": split, "family": f, "relation": relation, "regime": r, "copies": {k: cov for k in ("copy_retrieved", "copy_source", "copy_oracle")},
             "result": {k: None if v is None else {"score": [at(v, r), at(v, r) + 0.01], "survival_frac": [at(v, r)] * 2, "commanded_distance": [at(v, r)] * 2} for k, v in base.items()}}
            for r in ("ice", "grip", "nominal")]


def shape_gate(worse=lambda f, rel: {}, relations=M.RELATIONS, missing=(), unqualified=(), drop=()):
    """(gate, pooled group) of held-out shapes where ``worse(family, relation)`` changes the known scores."""
    cells = [c for f in E.BODIES for rel in relations for c in known_cells("dev_shape", f, rel, **worse(f, rel))]
    groups = {"dev_shape": M.group_report(cells, "dev", 400)}
    for key, names in (("family", E.BODIES), ("relation", relations if len(relations) > 1 else ())):
        groups |= {f"dev_shape/{x}": M.group_report([c for c in cells if c[key] == x], x, 400) for x in names if x not in drop}
    audit = {"dev_shape": {"planned": 36, "missing": list(missing), "unqualified": list(unqualified)}}
    return M.gate_report(groups, list(E.BODIES), [], audit)["heldout_shapes"], groups["dev_shape"]


failed = lambda gate: {k for k, c in gate["checks"].items() if c["pass"] is False}  # noqa: E731


def test_gates_decide_on_known_scores():
    ant = lambda **s: shape_gate(lambda f, rel: s if f == "ant" else {})[0]  # noqa: E731
    gate, g = shape_gate()
    assert gate["verdict"] == "GO" and g["recovery"]["true"] == pytest.approx(0.8) and g["best_deployable_copy"] == "copy_source" and g["points_over_best_copy"] == pytest.approx(0.2)
    assert ant(mean=0.9)["verdict"] == "NO-GO" and failed(ant(mean=0.9)) == {"ant_true_minus_mean_ci_low"}                                           # one family is enough
    assert ant(teacher=None)["verdict"] == "INCOMPLETE"
    assert failed(ant(copy_source=1.0)) == {"points_over_best_deployable_copy"}  # 6.7 points
    audit = {"heldout_family/walker": {"planned": 48, "missing": [], "unqualified": []}}
    left = lambda a=audit, **s: M.gate_report({"heldout_family/walker": M.group_report(known_cells("heldout_family", "walker", "cross_family", **s), "w", 50)}, [], ["walker"], a)["leave_walker_out"]["verdict"]  # noqa: E731
    assert (left(), left(true=0.5), left(true=0.3)) == ("GO", "NO-GO", "NO-GO")  # 0.5: recovery passes, survival does not
    assert left({"heldout_family/walker": {"planned": 48, "missing": ["walker__s120__ice__s1"], "unqualified": []}}) == "INCOMPLETE"


def test_gate_needs_the_interval_against_both_deployable_copies():
    # One copy has the higher mean and is beaten everywhere; the other is worse on average but beats the codec in two regimes of three.
    for best, other in (("copy_source", "copy_retrieved"), ("copy_retrieved", "copy_source")):
        gate, g = shape_gate(lambda f, rel: {best: 0.6, other: {"ice": 0.88, "grip": 0.85, "nominal": 0.0}})
        assert g["best_deployable_copy"] == best and g["true_minus_best_deployable_copy"] == g[f"true_minus_{best}"] and g[f"true_minus_{best}"]["ci95"][0] > 0
        assert g["points_over_best_copy"] == pytest.approx(0.2) and g[f"true_minus_{other}"]["mean"] > 0 > g[f"true_minus_{other}"]["ci95"][0]
        assert gate["verdict"] == "NO-GO" and failed(gate) == {f"{p}true_minus_{other}_ci_low" for p in ("", "same_family_", "cross_family_")}


def test_gate_needs_a_positive_margin_within_each_relation():
    for bad in M.RELATIONS:                                                      # the other relation carries the pooled checks
        gate, g = shape_gate(lambda f, rel: {"copy_source": 0.85 if rel == bad else 0.3, "copy_retrieved": 0.3})
        assert g["points_over_best_copy"] == pytest.approx(0.225) and gate["checks"]["true_minus_copy_source_ci_low"]["pass"]
        assert gate["verdict"] == "NO-GO" and failed(gate) == {f"{bad}_true_minus_best_deployable_copy", f"{bad}_true_minus_copy_source_ci_low"}
        assert shape_gate(drop=(bad,))[0]["verdict"] == "INCOMPLETE"             # both relations were evaluated, one report is absent
        gate, _ = shape_gate(relations=(bad,))                                   # a single relation: the pooled checks cover it
        assert gate["verdict"] == "GO" and gate["relations"] == [bad] and not any(k.startswith(M.RELATIONS) for k in gate["checks"])


def test_gate_is_incomplete_while_any_planned_target_teacher_is_missing(plan):
    bodies = ["ant__s090", "walker__s090"]
    planned = {f"{b}__{r}__s{s}" for b in bodies for r in Z.PILOT["regimes"] for s in Z.PILOT["seeds"]}
    have = dict.fromkeys(planned, True) | {"ant__s100__ice__s0": False}          # the last one is no target
    assert M.target_teachers(plan["rows"], bodies, have) == {"planned": 24, "missing": [], "unqualified": []}
    have["walker__s090__grip__s0"] = False
    del have["ant__s090__ice__s1"]                                               # its seed-0 sibling exists and does not count for it
    t = M.target_teachers(plan["rows"], bodies, have)
    assert t == {"planned": 24, "missing": ["ant__s090__ice__s1"], "unqualified": ["walker__s090__grip__s0"]}
    gate, g = shape_gate(missing=t["missing"], unqualified=t["unqualified"])
    assert not g["n_without_teacher"] and not failed(gate) and gate["verdict"] == "INCOMPLETE" and (gate["missing_target_teachers"], gate["unqualified_target_teachers"]) == (1, 1)
    gate, _ = shape_gate(unqualified=t["unqualified"])                           # counted, does not decide
    assert gate["verdict"] == "GO" and (gate["missing_target_teachers"], gate["unqualified_target_teachers"]) == (0, 1)


