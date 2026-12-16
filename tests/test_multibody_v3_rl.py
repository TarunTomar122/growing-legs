"""Foundation plan, step 2B, stages 0 and 1: the cliff diagnostic, and the multi-body return-trained decoder on discrete and continuous shape pools.
CPU only, synthetic actors and a toy simulator; native MuJoCo for 2 control steps per episode, MJX traced with a stubbed physics step."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fae_helpers import QUIET, fast_compile, random_params  # noqa: F401  (fast_compile: autouse)
from rl_helpers import ToySim, actor_side, adam_state, same
from test_multibody_pilot import ROOT, TINY, plan, script, write_actors  # noqa: F401  (plan: fixture)

from policy_codec import general_fae as F
from policy_codec import general_fae_v3_rl as R
from policy_codec import general_zoo_env as E
from policy_codec import general_zoo_train as T
from policy_codec import multibody_fae as M
from policy_codec import multibody_v3_rl as V3
from policy_codec import multibody_zoo as Z

POOLS = ("discrete", "continuous")
BASE = replace(TINY, dagger_every=0)
HELD_OUT = [*(f"{f}__{x}" for f in E.BODIES for x in ("s090", "s130")), "hopper__s080", "hopper__s090", "hopper__s120"]
CFG = V3.MultiBodyV3Config(iterations=2, num_envs=8, unrolls_per_env=2, num_minibatches=2, updates_per_batch=2, critic_warmup_iters=1, target_kl=0.0, continuous_shapes=4)


@pytest.fixture(scope="module")
def world(plan, tmp_path_factory):  # noqa: F811
    """A pilot root in two regimes and both seeds, a base checkpoint with every path live, and a 2-iteration run on either pool."""
    tmp = tmp_path_factory.mktemp("mbv3")
    Z.write_plan(tmp / "zoo", plan)
    write_actors(tmp / "zoo", plan, lambda r: r["regime"] in ("nominal", "ice"))
    tr = M.MultiBodyTrainer(M.load_train_zoo(tmp / "zoo", (), True, **QUIET), BASE, **QUIET)
    fns, D = F._codec(BASE), next(iter(tr.data["buckets"].values()))
    params = {"enc": random_params(fns["enc"].init, F._take(D["fp"], jnp.arange(1)), F._take(D["static"]["enc"], 0)),
              "dec": random_params(fns["dec"].init, F._take(D["static"]["G"], 0), seed=1)}
    F.save_checkpoint(tmp / "base", None, None, packed=tr.pack({"params": params, "step": 7}, True))
    ck, w = V3.load_base(tmp / "base", smoke=True), {"tmp": tmp, "zoo": tmp / "zoo"}
    pop = V3.load_training_population(ck, tmp / "zoo", **QUIET)
    for name in POOLS:
        run = make_run(ck, pop, replace(CFG, shape_pool=name, wta_bc_weight=0.1 if name == "discrete" else 0.0))
        w[name] = run, run.fit(tmp / name, checkpoint_every=1, snapshot_iters=(1,), smoke=True, **QUIET)
    return {**w, "ck": ck, "pop": pop}


def make_run(ck, pop, cfg, **kw):
    slots = V3.ShapeSlots(pop.policies, {f: len(v) for f, v in V3.shape_pool(ck, cfg).items()}, cfg.num_envs, cfg.seed)
    return V3.Run(ck, pop, cfg, {f: ToySim(f, rs) for f, rs in slots.regimes.items()}, **QUIET, **kw)


def with_config(run, **kw):
    """``run`` with another learner; the compiled collectors stay."""
    new = copy.copy(run)
    new.cfg = replace(run.cfg, **kw)
    new.learner = V3.Learner(run.fcfg, run.pool, run.slots.shape, new.cfg)
    return new


def actor_of(run, state, f, s, z_sem, obs):
    """The PPO actor's mean action on shape ``s`` of family ``f``, as training computes it."""
    L, (mu, sigma) = run.learner, (x[s] for x in run.learner.shape_norm[f])
    T_ = L.take(L.shape_templates(state["learner"]["actor"], L.G[f]), jnp.array([s]))
    y = jnp.asarray((obs - mu) / sigma, jnp.float32)[None]
    return np.tanh(np.asarray(L.logits(T_, y, jnp.asarray(z_sem, jnp.float32)[None, None])[0], np.float64))


# ====================================================================== stage 0


# ====================================================================== shapes

def test_training_pools_never_enter_the_held_out_interval(world, plan):  # noqa: F811
    ck = world["ck"]
    assert set(Z.CATALOGS) == {"pilot_v1"} and len(plan["bodies"]) == 12         # continuous shapes are no part of the zoo or its plan
    assert [[s.multiplier for s in v] for v in V3.shape_pool(ck, CFG).values()] == [[0.8, 1.0, 1.2]] * 3
    assert [s.spec for v in V3.shape_pool(ck, CFG).values() for s in v] == [Z.BodySpec.from_json(ck.bodies[f"{f}__s{x}"]["spec"]) for f in E.BODIES for x in ("080", "100", "120")]
    pool = V3.shape_pool(ck, V3.MultiBodyV3Config(shape_pool="continuous"))
    want = [0.75, 0.772, 0.794, 0.816, 0.838, 0.86, 0.94, 1.002, 1.064, 1.126, 1.188, 1.25]
    assert list(pool) == list(E.BODIES) and pool == V3.shape_pool(ck, V3.MultiBodyV3Config(shape_pool="continuous", seed=5))
    for f, shapes in pool.items():
        assert [s.multiplier for s in shapes] == want and len({s.spec.body_id for s in shapes}) == 12
        nominal = getattr(Z.build_body(f).params, Z.SHAPE_FIELDS[f])
        np.testing.assert_allclose([getattr(Z.build_body(s.spec).params, Z.SHAPE_FIELDS[f]) / nominal for s in shapes], want)
        V3.check_training_shapes(shapes)
    for n in (2, 3, 7, 40):
        x = np.array(V3.continuous_multipliers(n))
        assert len(set(x)) == n and x.min() == 0.75 and not ((x > 0.86) & (x < 0.94)).any() and x.max() <= 1.25
    # fail closed, on what the body is and not on what it is called
    shape = lambda x: V3.Shape(V3.multiplier_spec("walker", x), x)  # noqa: E731
    for x in (0.8601, 0.9, 0.9399, 1.2501, 1.3):
        with pytest.raises(V3.MultiBodyV3Error, match="held-out interval"):
            V3.check_training_shapes([shape(0.8), shape(x)])
    with pytest.raises(V3.MultiBodyV3Error, match="held-out interval"):
        V3.check_training_shapes([V3.Shape(Z.BodySpec("walker", Z.shape_spec("walker", 0.9).overrides, "s080"), 0.8)])
    with pytest.raises(V3.MultiBodyV3Error, match="torso_len"):
        V3.shape_multiplier(Z.BodySpec("walker", {"torso_len": 0.3}))
    with pytest.raises(V3.MultiBodyV3Error, match="held-out bodies"):
        V3.check_not_held_out({"ant": [V3.Shape(Z.shape_spec("ant", 0.9), 0.9)]}, plan)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(V3, "continuous_multipliers", lambda n: [0.8, 0.91])
        with pytest.raises(V3.MultiBodyV3Error, match="held-out interval"):
            V3.shape_pool(ck, replace(CFG, shape_pool="continuous"))
        m.undo()
        tampered = copy.copy(ck)
        tampered.bodies = {**ck.bodies, "ant__s090": {"spec": Z.shape_spec("ant", 0.9).to_json()}}
        with pytest.raises(V3.MultiBodyV3Error, match="held-out interval"):
            V3.shape_pool(tampered, CFG)


def test_slots_cover_every_shape_and_regime_and_sources_take_turns(world):
    P = [{"regime": r, "body_id": f"{f}__{x}", "family": f, "seed": s} for r in Z.PILOT["regimes"] for f in E.BODIES for x in ("s080", "s100", "s120") for s in (0, 1)
         if (r, f, x, s) != ("economical", "ant", "s080", 1)]                    # one actor did not qualify
    for K in (3, 12):
        slots = V3.ShapeSlots(P, dict.fromkeys(E.BODIES, K), 256, 0)
        for f in E.BODIES:
            n = np.zeros((K, 6), int)
            for s, r in zip(slots.shape[f], slots.regimes[f]):
                n[s, Z.PILOT["regimes"].index(r)] += 1
            assert n.sum() == 256 and n.max() - n.min() <= 1 and n.min() >= 256 // (6 * K)
            seen = np.array([slots.sources(i, f) for i in range(18)])            # one turn of 9 bodies x 2 seeds
            for e, r in enumerate(slots.regimes[f]):
                ids = [(P[k]["body_id"], P[k]["seed"]) for k in seen[:, e]]
                assert {P[k]["regime"] for k in seen[:, e]} == {r} and len(set(ids)) == 18 - (r == "economical") and all(sum(b == x for b, _ in ids) == 2 for x in {b for b, _ in ids})
    with pytest.raises(V3.MultiBodyV3Error, match="cannot hold"):
        V3.ShapeSlots(P, {"ant": 12}, 71, 0)


# ====================================================================== stage 1

@pytest.mark.parametrize("name", POOLS)
def test_warm_start_importance_ratio_and_gradient_into_the_prior(world, name):
    run, _ = world[name]
    c = run.conversion
    assert 0 < c["max_logit_gap_to_base_prior_decoder"] <= 1e-5 and c["float32_max_rel_logit_gap_to_base_prior_decoder"] <= 1e-3
    s0 = run.init_state()
    assert same(s0["learner"]["actor"], world["ck"].params["dec"])
    log = [json.loads(x) for x in (world["tmp"] / name / F.LOG_NAME).read_text().splitlines()]
    assert all(d["max"] <= 1e-4 for d in log[0]["ratio_check"].values()) and len(log) == 2 and set(log[0]["bodies"]) == set(E.BODIES)
    assert log[1]["transitions"] == {"ant": 320, "walker": 1280, "halfcheetah": 320}
    for r in log:
        for f, b in r["bodies"].items():
            assert b["epoch0_step0_ratio_dev"] <= 1e-4 and ("wta_bc" in b) == (name == "discrete")
            assert set(b["reward_per_step_by_shape"]) == {f"{s.multiplier:g}" for s in run.pool[f]} and None not in b["reward_per_step_by_shape"].values()
    _, batches, _ = run.rollouts(s0)
    L, st = run.learner, s0["learner"]
    for f in E.BODIES:
        B = batches[f]
        np.testing.assert_array_equal(B["shape"], np.tile(run.slots.shape[f], 2))
        np.testing.assert_allclose(B["priv"][:, -1], (np.array([run.pool[f][s].multiplier for s in B["shape"]]) - 1) / 0.25, atol=1e-6)
        g = jax.jit(jax.grad(lambda a: L.body_loss(a, st["local"][f], f, B, jax.random.PRNGKey(0), 0.0)[0]))(st["actor"])  # noqa: B023
        assert np.abs(g["z_res_prior"]["kernel"]).max() > 0 and np.abs(g["B1"]).max() > 0 and all(np.isfinite(x).all() for x in jax.tree.leaves(g))
        # per-environment templates, one decoder call per shape: the same actor as the decoder on that shape alone
        e, (mu, sigma) = int(np.flatnonzero(run.slots.shape[f] == 1)[0]), (x[1] for x in L.shape_norm[f])
        one = F._codec(run.fcfg)["templates"](st["actor"], jax.tree.map(jnp.asarray, R.W.graph_arrays(run.pool[f][1].graph)))
        np.testing.assert_allclose(R.W.actor_logits(one, B["y"][e], R.prior_latent(B["z"][e], one)), B["loc"][e], atol=2e-4)
        np.testing.assert_allclose(L.norm[f][0][e], mu, rtol=1e-6), np.testing.assert_allclose(L.norm[f][1][e], sigma, rtol=1e-6)


def test_critic_warmup_and_target_kl_leave_the_actor_bit_identical(world):
    run, state = world["continuous"]
    s0 = run.init_state()
    s1, r1 = run.iterate(s0)
    s2, r2 = run.iterate(s1)
    l0, l1, l2 = (s["learner"] for s in (s0, s1, s2))
    assert (r1["critic_warmup"], r1["actor_epochs_used"], r2["critic_warmup"], r2["actor_epochs_used"]) == (True, 0, False, 2)
    assert same(actor_side(l0), actor_side(l1)) and not same(l1["actor"]["z_res_prior"], l2["actor"]["z_res_prior"]) and same(l2, state["learner"])
    first = M.Checkpoint(world["tmp"] / "continuous" / "ckpt_step_1.json")       # what warm-up exports is the base decoder
    assert same(first.params, world["ck"].params)
    _, batches, _ = run.rollouts(s2)
    go = lambda n: with_config(run, target_kl=1e-9, updates_per_batch=n).learner.learn(l2, batches, jax.random.PRNGKey(3), jnp.float32(0), jnp.bool_(True))  # noqa: E731
    (one, _, used1), (three, _, used3) = go(1), go(3)
    assert int(used1) == int(used3) == 1 and same(actor_side(one), actor_side(three)) and not same(one["actor"], l2["actor"])
    for f in E.BODIES:
        n = [int(adam_state(x["critic_opt"][f]).count) for x in (l0, l1, l2, one, three)]
        assert n == [0, 4, 8, 10, 14] and not same(l0["local"][f]["critic"], l1["local"][f]["critic"]) and not same(one["local"][f]["critic"], three["local"][f]["critic"])


def test_privileged_inputs_reach_the_critic_only(world, monkeypatch):
    run, s = world["continuous"]
    col, key, got = run.collectors["walker"], jax.random.PRNGKey(5), []
    own = col.data["priv"]
    assert own.shape == (8, R.PRIV_DIM + 1) and s["learner"]["local"]["walker"]["critic"]["params"]["hidden_0"]["kernel"].shape[0] == 17 + BASE.sem_dim + R.PRIV_DIM + 1
    for priv in (own, own[::-1] + 1.0):
        monkeypatch.setitem(col.data, "priv", priv)
        got.append(col.collect(s["learner"], s["env"]["walker"], run.slots.sources(0, "walker"), key)[1])
    for k in got[0]:
        assert np.array_equal(got[0][k], got[1][k]) == (k != "priv"), k
    L, st, B = run.learner, s["learner"], got[0]
    B = {**B, "last_y": B["last_y"]}
    moved = {**B, "priv": B["priv"].at[:, -1].add(1.0)}                          # the shape scale alone
    v = [np.asarray(L.values("walker", st["local"]["walker"]["critic"], x["last_y"], x["z"], x["priv"])) for x in (B, moved)]
    assert np.abs(v[0] - v[1]).min() > 0 and np.array_equal(*(np.asarray(L.trajectory_logits(st["actor"], "walker", x)) for x in (B, moved)))
    files = np.load(world["tmp"] / "continuous" / M.Checkpoint(world["tmp"] / "continuous").rec["weights"]).files
    assert {k.split("/")[0] for k in files} == {"dec", "enc"} and not any("critic" in k or "log_std" in k for k in files)


@pytest.mark.parametrize("name", POOLS)
def test_export_passes_parity_on_every_shape_and_decodes_onto_the_held_out_shape(world, name, tmp_path):
    (run, state), base = world[name], world["ck"]
    ck = M.Checkpoint(world["tmp"] / name)
    rec, sem = ck.rec, base.cfg.sem_dim
    assert ck.cfg == replace(base.cfg, use_z_res_prior_only=True) and (ck.cfg.sem_dim, ck.cfg.latent_dim) == (base.cfg.sem_dim, base.cfg.latent_dim)
    assert same(ck.params["enc"], base.params["enc"]) and jax.tree.structure(ck.params) == jax.tree.structure(base.params) and not same(ck.params["dec"], base.params["dec"])
    assert rec["bodies"] == base.rec["bodies"] and rec["step"] == 2 and rec["complete"] and rec["v3"]["base_ckpt"]["weights_sha256"] == base.rec["weights_sha256"]
    listed = {x["body_id"]: x["multiplier"] for v in rec["v3"]["shape_pool"].values() for x in v}
    assert len(listed) == {"discrete": 9, "continuous": 12}[name] and set(rec["parity"]) == {*base.bodies, *listed, *HELD_OUT}
    summary = rec["v3"]["parity_summary"]
    assert set(summary["training_rl"]["bodies"]) == {*base.bodies, *listed} and set(summary["held_out"]["bodies"]) == set(HELD_OUT)
    for x in summary.values():
        assert all(x[k] == max(rec["parity"][i][k] for i in x["bodies"]) for k in x if k != "bodies")
    assert all(p["ok"] and p["max_abs_actions"] <= 1e-6 and p["max_abs_logits"] <= 1e-6 and p["float32_max_abs_actions"] <= 5e-5 for p in rec["parity"].values())
    p, rng = next(p for p in world["pop"].policies if p["actor_id"] == "walker__s080__ice__s0"), np.random.default_rng(0)
    z = ck.encode(p["raw"], Z.shape_spec("walker", 0.8))
    np.testing.assert_array_equal(z, base.encode(p["raw"], Z.shape_spec("walker", 0.8)))                       # the same encoder: z_sem and z_res to the bit
    for f in E.BODIES:
        for s, shape in enumerate(run.pool[f]):
            mu, sigma = F.xml_target_norm(shape.graph)
            obs = mu + sigma * rng.normal(size=(64, len(mu)))
            act = T.NumpyActor(ck.decode(z[:sem], shape.graph))(obs)
            np.testing.assert_array_equal(act, T.NumpyActor(ck.decode(z, shape.graph))(obs))                   # z_res is never read
            assert np.abs(actor_of(run, state, f, s, z[:sem], obs) - act).max() <= 5e-5                        # the export is the PPO actor
            assert np.abs(act - T.NumpyActor(base.decode(z[:sem], shape.graph))(obs)).max() > 1e-6             # and it has been trained
    # multibody_fae's own evaluator: prior-only decodes on the training shapes too, zero-shot onto 0.90
    rep = M.run_eval(world["tmp"] / name / F.CKPT_NAME, world["zoo"], tmp_path / "ev", n_resets=1, boot_draws=20, horizon=2, **QUIET)
    assert rep["use_z_res_prior_only"] and rep["splits"] == {"dev_shape": [f"{f}__s090" for f in ("ant", "halfcheetah", "walker")], "train_shape": rec["train_body_ids"]}
    assert len(rep["cells"]) == 36 * 3 + 36 and rep["max_export_gap"] <= 1e-6 and not list((tmp_path / "ev" / "decoded").glob("*/full_*"))
    assert "z_res_prior in every split" in (tmp_path / "ev" / "summary.txt").read_text()
    for target, x in (("walker__s080", 0.8), ("walker__s090", 0.9)):
        w = T.load_encoder_actor(tmp_path / "ev" / "decoded" / target / f"sem_{p['actor_id']}", "folded")
        g = Z.build_body(Z.shape_spec("walker", x)).graph
        direct = F.fold_physical(F.templates64(ck.params["dec"], ck.cfg, g), np.concatenate([z[:sem], ck.templates(g)["z_res_prior"]]), *F.xml_target_norm(g))
        assert same(dict(w), {k: direct[k] for k in w})


def test_parity_covers_the_held_out_graphs_before_training_and_on_every_write(world, monkeypatch):
    run, state = world["discrete"]
    dec, own = state["learner"]["actor"], set(run.parity_graphs["training_rl"])
    assert list(run.parity_graphs["held_out"]) == HELD_OUT and own == set(world["ck"].bodies)
    for i, g in run.parity_graphs["held_out"].items():                           # the stated multiple of the shape field and nothing else
        fam, x = i.split("__s")
        assert E.public_graph_sha256(g) == E.public_graph_sha256(Z.build_body(Z.shape_spec(fam, int(x) / 100)).graph)
    assert [s.spec.body_id for s in V3.held_out_shapes(("walker",), 5)] == ["walker__s090", "walker__s130", *HELD_OUT[-3:]]     # trained families only
    with pytest.raises(V3.MultiBodyV3Error, match="message-passing"):
        V3.held_out_shapes(("walker",), 4)
    for what in ("pack", "start"):                                               # both go through the same gate
        with monkeypatch.context() as m:
            def stop(*_):
                raise RuntimeError("gate")
            m.setattr(V3.Run, "verify_parity", stop)
            with pytest.raises(RuntimeError, match="gate"):
                run.pack(state, True) if what == "pack" else make_run(world["ck"], world["pop"], run.cfg)
    # the real gate with nothing but held-out graphs: float32 rounding breaks a tolerance of 0 on each of them
    only = copy.copy(run)
    only.parity_graphs, only.float32_action_tol = {"training_rl": {}, "held_out": run.parity_graphs["held_out"]}, 0.0
    with pytest.raises(F.FAEError, match="parity failed") as e:
        only.verify_parity(dec)
    assert all(i in str(e.value) for i in HELD_OUT)
    # one bad number, or one absent report, of one held-out graph
    real = run.verify_parity(dec)
    assert {i: r["group"] for i, r in real.items()} == {**dict.fromkeys(own, "training_rl"), **dict.fromkeys(HELD_OUT, "held_out")}
    for i in ("ant__s090", "walker__s130", "hopper__s120"):
        for k, v in (("float32_max_abs_actions", 5.1e-5), ("max_abs_logits", 1.1e-6), ("max_abs_actions", float("nan"))):
            monkeypatch.setattr(F, "verify_export_parity", lambda *a, **kw: {**real, i: {**real[i], k: v}})  # noqa: B023
            with pytest.raises(V3.MultiBodyV3Error, match=f"{i}: {k}"):
                run.verify_parity(dec)
        monkeypatch.setattr(F, "verify_export_parity", lambda *a, **kw: {j: r for j, r in real.items() if j != i})  # noqa: B023
        with pytest.raises(V3.MultiBodyV3Error, match=f"not checked on .*{i}"):
            run.verify_parity(dec)
    # a held-out body among the training bodies is refused, not silently counted as both
    leaky = copy.copy(run)
    leaky.pool = {**run.pool, "ant": [*run.pool["ant"], V3.Shape(Z.shape_spec("ant", 1.3), 1.3)]}
    with pytest.raises(V3.MultiBodyV3Error, match="among the training bodies"):
        leaky.export_graphs()


def test_warm_start_check_refuses_non_finite_logits(world):
    run, nan = world["discrete"][0], lambda t: jax.tree.map(lambda x: np.full_like(x, np.nan), t)  # noqa: E731
    both, ref, single = (copy.copy(run) for _ in range(3))
    both.actor0 = nan(run.actor0)                                                # training path, float64 and float32
    ref.ck = copy.copy(run.ck)
    ref.ck.decode = lambda z, g: nan(run.ck.decode(z, g))                        # the checkpoint's actor
    single.learner = copy.copy(run.learner)
    single.learner.G = {**run.learner.G, "walker": {k: jnp.full_like(v, jnp.nan) if v.dtype == jnp.float32 else v for k, v in run.learner.G["walker"].items()}}
    for bad, f in ((both, "ant"), (ref, "ant"), (single, "walker")):             # the last: float32 alone, in the second of three families
        with pytest.raises(V3.MultiBodyV3Error, match=f"{f}: non-finite logits"):
            bad.check_start()


def test_evaluator_refuses_an_absent_or_inconsistent_or_leaking_shape_pool(world, tmp_path):
    src, n = world["tmp"] / "continuous", iter(range(100))
    entry = lambda spec: V3.Shape(spec, 1.0).to_json()  # noqa: E731
    sneaky = Z.BodySpec("ant", Z.shape_spec("ant", 0.9).overrides, "x07700")     # 0.90 under another name
    named = Z.BodySpec("ant", Z.shape_spec("ant", 0.8).overrides, "s090")        # 0.80 under the held-out name

    def refused(edit, match, splits=("dev_shape",), source=src):
        rec, d = json.loads((source / F.CKPT_NAME).read_text()), tmp_path / str(next(n))
        edit(rec)
        d.mkdir()
        (d / rec["weights"]).write_bytes((source / rec["weights"]).read_bytes())
        (d / F.CKPT_NAME).write_text(json.dumps(rec))
        with pytest.raises(ValueError, match=match):
            M.run_eval(d, world["zoo"], d / "ev", splits, **QUIET)
        assert not (d / "ev").exists()

    pool = lambda r: r["v3"]["shape_pool"]  # noqa: E731
    for edit in (lambda r: r.pop("v3"), lambda r: r["v3"].pop("shape_pool"), lambda r: r["v3"].update(shape_pool={}), lambda r: r["v3"].update(shape_pool=None),
                 lambda r: pool(r).pop("walker"), lambda r: pool(r).update(walker=[])):
        refused(edit, "must list the training shapes")
    refused(lambda r: r.pop("v3"), "must list the training shapes", ("train_shape",))
    refused(lambda r: r["config"].update(use_z_res_prior_only=True), "must list the training shapes", source=world["tmp"] / "base")
    for edit in (lambda x: x.pop("spec"), lambda x: x.pop("public_graph_sha256"), lambda x: x["spec"].pop("overrides"), lambda x: x["spec"]["overrides"].update(shin_len="long"),
                 lambda x: x["spec"]["overrides"].update(shin_len=-1.0), lambda x: x["spec"].update(family="snake")):
        refused(lambda r: edit(pool(r)["ant"][0]), "entry 0: missing or malformed")  # noqa: B023
    for edit in (lambda x: x.update(public_graph_sha256="0" * 64), lambda x: x["spec"].update(overrides=dict(Z.shape_spec("ant", 0.9).overrides)), lambda x: x.update(body_id="ant__s081")):
        refused(lambda r: edit(pool(r)["ant"][0]), "entry 0: the saved spec is")  # noqa: B023
    refused(lambda r: pool(r)["ant"].append(entry(Z.shape_spec("walker", 0.8))), "the saved spec is walker__s080")
    cover = Z.BodySpec("ant", Z.shape_spec("ant", 0.8).overrides, sneaky.label)                                # a second body under the sneaky one's name
    refused(lambda r: pool(r)["ant"].extend([entry(sneaky), entry(cover)]), "listed twice")
    for spec in (Z.shape_spec("ant", 0.9), sneaky, named):
        refused(lambda r: pool(r)["ant"].append(entry(spec)), "was trained on")  # noqa: B023
    assert M.rl_shapes(M.Checkpoint(src)) == {x["body_id"]: x["public_graph_sha256"] for v in pool(M.Checkpoint(src).rec).values() for x in v}
    assert M.rl_shapes(world["ck"]) == {}                                        # an autoencoder checkpoint needs no such record


def test_each_mjx_environment_has_its_own_shape_and_regime(world, monkeypatch):
    run, s = world["continuous"]
    trees = M.MultiBodyCollector(world["ck"].cfg, "total")
    slots = [(run.pool["walker"][k].spec, r) for k, r in zip(run.slots.shape["walker"], run.slots.regimes["walker"])]
    sim = V3.ShapeSim(trees, "walker", slots)
    assert list(trees._env) == ["walker"] and sim.horizon == Z.horizon_steps(slots[0][0])                      # one simulator for all shapes
    for e, (spec, regime) in enumerate(slots):
        b, env = Z.build_body(spec), Z.NativeEnv(spec, regime, "total")
        assert float(sim.tree["shape"]["h0"][e]) == pytest.approx(b.h0) and float(sim.tree["shape"]["push"][e]) == pytest.approx(Z.GE.push_impulse_unit(spec, "total"))
        np.testing.assert_allclose(sim.tree["mx"].body_mass[e], env.mj_model.body_mass, rtol=1e-6)
        np.testing.assert_allclose(sim.tree["mx"].geom_friction[e], env.mj_model.geom_friction, rtol=1e-6)
        assert {k: float(v[e]) for k, v in sim.tree["coef"].items()} == pytest.approx(Z.GE.reward_coefficients(spec, regime))
    with pytest.raises(M.MultiBodyFAEError, match="only training regimes"):
        V3.ShapeSim(trees, "walker", [(slots[0][0], "mid_friction")])
    monkeypatch.setattr(E.mjx, "step", lambda m, d: d)                           # the same mjx module serves multibody_zoo's private environment
    col = V3.Collector(run.learner, "walker", sim, run.slots.regimes["walker"], run.Z, run.scatter)
    env = jax.eval_shape(col.reset, jax.random.PRNGKey(0))
    env2, B, _ = jax.eval_shape(col._collect, run.actor0, s["learner"]["local"]["walker"], col.data, env, jnp.zeros(8, int), jax.random.PRNGKey(0))
    assert jax.tree.map(lambda x: x.shape, env2) == jax.tree.map(lambda x: x.shape, env) and B["y"].shape == (16, 40, 17) and B["shape"].shape == (16,) and "teacher" not in B


def test_copy_bc_uses_the_nearest_training_shape_in_the_environments_own_coordinates(world):
    cfg = replace(CFG, shape_pool="continuous", continuous_shapes=12, num_envs=24, wta_bc_weight=0.2, wta_bc_decay_frac=0.5, iterations=8)
    assert CFG.bc_coef(0) == 0.0 and [cfg.bc_coef(i) for i in (0, 2, 4, 7)] == pytest.approx([0.2, 0.1, 0.0, 0.0])
    P, run = world["pop"].policies, world["continuous"][0]
    pool = V3.shape_pool(world["ck"], cfg)
    slots = V3.ShapeSlots(P, {"ant": 12}, 24, 0)
    L = V3.Learner(run.fcfg, {"ant": pool["ant"]}, slots.shape, cfg)
    teachers = [{**p, "spec": Z.shape_spec("ant", int(p["body_id"][-3:]) / 100)} for p in P if p["family"] == "ant"]
    teachers = [p for p in teachers if p["actor_id"] != "ant__s120__ice__s1"]
    col = V3.Collector(L, "ant", ToySim("ant", slots.regimes["ant"]), slots.regimes["ant"], run.Z, run.scatter, teachers)
    obs = np.random.default_rng(0).normal(size=(5, 27))
    for e, (s, r) in enumerate(zip(slots.shape["ant"], slots.regimes["ant"])):
        x = pool["ant"][s].multiplier
        near = min((0.8, 1.0, 1.2), key=lambda m: abs(np.log(m / x)))  # noqa: B023
        want = [p for p in teachers if p["body_id"] == f"ant__s{round(100 * near):03d}" and p["regime"] == r]
        ok = np.asarray(col.data["cand_ok"][e])
        assert ok.sum() == len(want) == (1 if (near, r) == (1.2, "ice") else 2)
        mu, sigma = F.xml_target_norm(pool["ant"][s].graph)
        y = jnp.asarray((obs - mu) / sigma, jnp.float32)
        got = np.asarray(F.teacher_logits(F._take(col.data["bank"], col.data["cand"][e]), jnp.broadcast_to(y, (len(ok), *y.shape))))[ok]
        ref = [M.S.mlp_logits_and_jacobian(F.fold_raw(p["raw"]), obs)[0] for p in want]                       # the teacher on the same physical observation
        assert all(min(np.abs(g - t).max() for t in ref) < 1e-4 for g in got)


def test_resume_and_refusals(world, tmp_path):
    (run, state), tmp, ck = world["continuous"], world["tmp"], world["ck"]
    run.fit(tmp_path / "cut", checkpoint_every=1, stop_after=1, smoke=True, **QUIET)
    run.fit(tmp_path / "cut", resume=True, checkpoint_every=1, smoke=True, **QUIET)
    a, b = (json.loads((d / F.CKPT_NAME).read_text()) for d in (tmp / "continuous", tmp_path / "cut"))
    assert a["weights_sha256"] == b["weights_sha256"]
    with pytest.raises(R.V3Error, match="another run"):
        world["discrete"][0].read_resume(tmp_path / "cut")
    with pytest.raises(F.FAEError, match="parity"):                              # the gate runs before any training
        make_run(ck, world["pop"], replace(CFG, shape_pool="continuous"), float32_action_tol=0.0)
    with pytest.raises(V3.MultiBodyV3Error, match="not one of this module"):
        V3.load_base(tmp / "continuous", smoke=True)
    with pytest.raises(V3.MultiBodyV3Error, match="smoke"):
        V3.load_base(tmp / "base")
    with pytest.raises(M.MultiBodyFAEError, match="needs z_res"):
        M.train(tmp_path / "no", replace(BASE, use_z_res_prior_only=True), world["zoo"], smoke=True, allow_missing=True, **QUIET)
    other = F.TrainZoo([dict(p, raw=dict(p["raw"], b1=p["raw"]["b1"] + (p["seed"] == 1))) for p in world["pop"].policies], world["pop"].provenance)
    with pytest.raises(V3.MultiBodyV3Error, match="not the ones"):
        V3.check_population(ck, other)
    for bad in ({"prior_mode": "switch"}, {"init": "random"}, {"shape_pool": "all"}, {"continuous_shapes": 1}):
        with pytest.raises(V3.MultiBodyV3Error):
            V3.MultiBodyV3Config(**bad)


