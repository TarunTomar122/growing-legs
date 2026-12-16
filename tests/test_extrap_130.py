"""Step E0: the zoo of 1.30 target teachers and the paired extrapolation evaluator. CPU only, synthetic actors; native MuJoCo for 2 control steps per episode."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fae_helpers import QUIET, fast_compile, random_params  # noqa: F401  (fast_compile: autouse)
from test_multibody_pilot import ROOT, TINY, plan, write_actors  # noqa: F401  (plan: fixture, pilot_v1)

from policy_codec import general_fae as F
from policy_codec import general_zoo_env as E
from policy_codec import multibody_fae as M
from policy_codec import multibody_v3_rl as V3
from policy_codec import multibody_zoo as Z

sys.path.insert(0, str(ROOT / "scripts"))
import eval_extrap_130 as EV  # noqa: E402
import train_extrap_130_zoo as X  # noqa: E402

PILOT_PLAN_SHA256 = "a3d230ffe0fffeac9374d758bea6b8463a61687caae2a5cc8e1a74435d3df0ed"     # ``build_plan()`` at 66c287b, before this step (macOS arm64)
TARGETS = [f"{f}__s130" for f in E.BODIES]
NO_ORACLE = "halfcheetah__s120__ice"                                             # both seeds absent, as economical is in the real pilot
WEAK = "walker__s130__ice__s1"


@pytest.fixture(scope="module")
def world(plan, tmp_path_factory):  # noqa: F811
    """A pilot root in three regimes, all 36 teachers (one unqualified), a multibody_fae checkpoint and the same weights as a multibody_v3_rl one."""
    tmp = tmp_path_factory.mktemp("extrap")
    Z.write_plan(tmp / "pilot", plan)
    write_actors(tmp / "pilot", plan, lambda r: r["role"] == "train_shape" and r["regime"] in ("nominal", "ice", "grip") and not r["actor_id"].startswith(NO_ORACLE))
    assert X.main(["plan", "--out", str(tmp / "extrap"), "--pilot-zoo-root", str(tmp / "pilot")]) == 0
    write_actors(tmp / "extrap", X.load_plan(tmp / "extrap"), lambda r: True)
    meta = tmp / "extrap" / "actors" / WEAK / "metadata.json"
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"qualified": False}))
    cfg = replace(TINY, dagger_every=0)
    tr = M.MultiBodyTrainer(M.load_train_zoo(tmp / "pilot", (), True, **QUIET), cfg, **QUIET)
    fns, D = F._codec(cfg), next(iter(tr.data["buckets"].values()))
    params = {"enc": random_params(fns["enc"].init, F._take(D["fp"], jnp.arange(1)), F._take(D["static"]["enc"], 0)),
              "dec": random_params(fns["dec"].init, F._take(D["static"]["G"], 0), seed=1)}
    F.save_checkpoint(tmp / "fae", None, None, packed=tr.pack({"params": params, "step": 7}, True))
    pool = V3.shape_pool(M.Checkpoint(tmp / "fae"), V3.MultiBodyV3Config(shape_pool="continuous"))
    edited(tmp / "fae", tmp / "v3", lambda r: (r["config"].update(use_z_res_prior_only=True), r.update(v3={"shape_pool": {f: [s.to_json() for s in v] for f, v in pool.items()}})))
    return tmp


def edited(src, dst, edit):
    """A copy of a checkpoint with another record."""
    rec = json.loads((src / F.CKPT_NAME).read_text())
    edit(rec)
    dst.mkdir()
    (dst / rec["weights"]).write_bytes((src / rec["weights"]).read_bytes())
    (dst / F.CKPT_NAME).write_text(json.dumps(rec))
    return dst


# ====================================================================== 1. zoo

def test_catalog_is_36_slots_on_the_held_out_graphs_and_pilot_v1_is_unchanged(plan, tmp_path):  # noqa: F811
    assert Z.build_plan(**QUIET)["plan_sha256"] == plan["plan_sha256"] == PILOT_PLAN_SHA256 and set(Z.CATALOGS) == {"pilot_v1"} and Z.ROLES == ("train_shape", "dev_shape")
    p = X.build_plan()
    assert list(p["bodies"]) == TARGETS and len(p["rows"]) == len({r["actor_id"] for r in p["rows"]}) == 36 and {r["role"] for r in p["rows"]} == {"extrap_130"}
    assert {(r["body_id"], r["regime"], r["seed"]) for r in p["rows"]} == {(b, r, s) for b in TARGETS for r in Z.PILOT["regimes"] for s in (0, 1)}
    parity = {s.spec.body_id: s.to_json() for s in V3.held_out_shapes(E.BODIES, 5)}                            # the graphs of multibody_v3_rl's export parity
    for i, b in p["bodies"].items():
        assert b["public_graph_sha256"] == parity[i]["public_graph_sha256"] and Z.BodySpec.from_json(b) == Z.BodySpec.from_json(parity[i]["spec"]) == Z.shape_spec(b["family"], 1.30)
        assert b["multiplier"] == b["shape"] == 1.30 and b["role"] == "extrap_130"
        assert p["ppo"][i] == plan["ppo"][i.replace("s130", "s120")]             # the pilot's trainer settings
    assert not {r["actor_id"] for r in p["rows"]} & {r["actor_id"] for r in plan["rows"]} and not {r["ppo_seed"] for r in p["rows"]} & {r["ppo_seed"] for r in plan["rows"]}
    for i in range(6):
        rows = Z.shard_rows(p, i, 6)
        assert [r["family"] for r in rows] == [f for f in E.BODIES for _ in range(2)]
    Z.write_plan(tmp_path, p)
    with pytest.raises(M.MultiBodyFAEError, match="two bodies"):                 # no training loader takes these actors
        M.MultiBodyTrainer(M.load_train_zoo(tmp_path, (), True, **QUIET), TINY, **QUIET)


def test_plan_check_refuses_any_other_body_role_or_slot(plan, tmp_path):  # noqa: F811
    p = X.build_plan()
    small = Z.BodySpec("ant", Z.shape_spec("ant", 1.2).overrides, "s130")        # 1.20 under the 1.30 name

    def refused(edit, match):
        q = copy.deepcopy(p)
        edit(q)
        with pytest.raises(Z.MultiBodyError, match=match):
            X.check_plan(q)

    refused(lambda q: q["bodies"]["ant__s130"].update(small.to_json()), "multiplier 1.2,")
    refused(lambda q: q["bodies"]["ant__s130"].update(role="train_shape"), "role 'train_shape'")
    refused(lambda q: q["bodies"]["ant__s130"].update(multiplier=1.2), "every body")
    refused(lambda q: q["rows"][0].update(role="train_shape"), "slots")
    refused(lambda q: q["rows"].pop(), "slots")
    refused(lambda q: q["bodies"].pop("ant__s130"), "not the extrap_130 zoo")
    Z.write_plan(tmp_path, plan)
    with pytest.raises(Z.MultiBodyError, match="not the extrap_130 zoo"):        # the trainer does not touch a pilot root
        X.main(["train", "--out", str(tmp_path), "--shard-index", "0"])
    assert not (tmp_path / "manifest.json").exists()


def test_shards_resume_and_the_manifest_lists_every_actor(tmp_path, monkeypatch, capsys):
    out = tmp_path / "zoo"
    assert X.main(["plan", "--out", str(out)]) == 0
    p = X.load_plan(out)
    mine = [r["actor_id"] for r in Z.shard_rows(p, 2, 6)]
    write_actors(out, p, lambda r: r["actor_id"] in mine)
    monkeypatch.setattr(Z, "MJXEnv", lambda *a: pytest.fail("a complete actor was trained again"))
    jax.config.update("jax_default_matmul_precision", "highest")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    capsys.readouterr()
    assert X.main(["train", "--out", str(out), "--array"]) == 0 and capsys.readouterr().out.count("complete, skipped") == 6
    man = json.loads((out / "manifest.json").read_text())
    assert (man["role"], man["multiplier"], man["total"], man["qualified"], man["missing"], man["plan_sha256"]) == ("extrap_130", 1.3, 36, 6, 30, p["plan_sha256"])
    assert {a["actor_id"] for a in man["actors"] if a["state"] == "qualified"} == set(mine) and all(a["role"] == "extrap_130" and a["shape"] == 1.3 for a in man["actors"])
    assert X.parse(["train", "--out", "x", "--shard-index", "5", "--num-shards", "12"]).num_shards == 12


# ====================================================================== 2. leakage

def test_evaluator_refuses_leaking_or_undocumented_checkpoints(world, tmp_path):
    n = iter(range(100))
    entry = lambda spec, **kw: V3.Shape(spec, V3.shape_multiplier(spec)).to_json() | kw  # noqa: E731
    pool = lambda r: r["v3"]["shape_pool"]  # noqa: E731
    hidden = Z.BodySpec("ant", Z.shape_spec("ant", 1.3).overrides, "x12000")     # 1.30 under another name
    named = Z.BodySpec("ant", Z.shape_spec("ant", 1.1).overrides, "s130")        # 1.10 under the held-out name

    def refused(edit, match, source="v3", pilot="pilot", extrap="extrap"):
        d = edited(world / source, tmp_path / str(next(n)), edit)
        with pytest.raises(ValueError, match=match):
            EV.evaluate(d, world / pilot, world / extrap, d / "ev", **QUIET)
        assert not (d / "ev").exists()

    for spec in (Z.shape_spec("ant", 1.3), hidden, named, V3.multiplier_spec("ant", 1.26), Z.shape_spec("ant", 1.4)):
        refused(lambda r: pool(r)["ant"].append(entry(spec)), "not below the extrapolation bodies")  # noqa: B023
    for edit in (lambda r: r.pop("v3"), lambda r: r["v3"].pop("shape_pool"), lambda r: pool(r).pop("walker"), lambda r: pool(r).update(walker=[])):
        refused(edit, "must list the training shapes")
    refused(lambda r: pool(r)["ant"][0].pop("spec"), "missing or malformed")
    refused(lambda r: pool(r)["ant"][0].update(public_graph_sha256="0" * 64), "the saved spec is")
    for edit in (lambda x: x.pop("multiplier"), lambda x: x.update(multiplier=1.0)):
        refused(lambda r: edit(pool(r)["ant"][0]), "its spec has 0.75")  # noqa: B023
    refused(lambda r: r["provenance"]["bodies"].update(ant__s130=Z.shape_spec("ant", 1.3).to_json()), "not below", "fae")
    refused(lambda r: r["train_actor_ids"].append("ant__s090__ice__s0"), "no train_shape actors", "fae")
    refused(lambda r: r["train_actor_ids"].append("ant__s130__ice__s0"), "no train_shape actors", "fae")
    refused(lambda r: r.update(train_families=["ant", "walker"]), "needs a checkpoint of", "fae")
    refused(lambda r: r["provenance"].update(plan_sha256="x"), "this pilot_v1 plan", "fae")
    refused(lambda r: None, "not the extrap_130 zoo", extrap="pilot")
    refused(lambda r: None, "this pilot_v1 plan", pilot="extrap")
    for ck, largest in (("v3", 1.25), ("fae", 1.2)):                             # and both untouched checkpoints are accepted
        x = EV.check_no_leakage(M.Checkpoint(world / ck), Z.load_plan(world / "pilot"), X.load_plan(world / "extrap"))
        assert max(x.values()) == largest and set(M.Checkpoint(world / ck).bodies) <= set(x)
    other = X.load_plan(world / "extrap")
    other["ppo"]["ant__s130"]["num_timesteps"] = 1
    with pytest.raises(EV.ExtrapError, match="not trained like"):
        EV.check_same_training(Z.load_plan(world / "pilot"), other)
    with pytest.raises(EV.ExtrapError, match="10000"):
        EV.evaluate(world / "v3", world / "pilot", world / "extrap", tmp_path / "few", boot_draws=999, **QUIET)


# ====================================================================== 3. evaluation

@pytest.fixture(scope="module")
def report(world):
    assert EV.main(["--ckpt", str(world / "v3"), "--pilot-zoo-root", str(world / "pilot"), "--extrap-zoo-root", str(world / "extrap"), "--n-resets", "2", "--workers", "2", "--horizon", "2",
                    "--out", str(world / "ev")]) == 0
    return json.loads((world / "ev" / "summary.json").read_text()), json.loads((world / "ev" / "cells.json").read_text()), (world / "ev" / "summary.txt").read_text()


def test_every_cell_runs_the_stated_actors_on_shared_episodes(world, report):
    rep, cells, _ = report
    ck, plan_, plan130 = M.Checkpoint(world / "v3"), Z.load_plan(world / "pilot"), X.load_plan(world / "extrap")
    src, sem = ck.rec["train_actor_ids"], ck.cfg.sem_dim
    assert len(src) == 3 * 3 * 3 * 2 - 2 and len(cells) == 3 * len(src) == rep["n_cells"] and {c["source"] for c in cells} == set(src)
    row = {r["actor_id"]: r for r in plan_["rows"]}
    z = {i: ck.encode(Z.load_actor(world / "pilot", row[i], plan_)[0], Z.plan_body(plan_, row[i]["body_id"]))[:sem] for i in src}
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
    run = lambda c, path: M.run_cell((Z.plan_body(plan130, c["target_body"]), c["regime"], "total", path and str(path), 2, 2))  # noqa: E731
    for k, c in enumerate(cells):
        f, own = c["family"], row[c["source"]]
        assert c["target_body"] == f"{f}__s130" and c["relation"] == ("same_family" if own["family"] == f else "cross_family") and own["role"] == "train_shape"
        assert c["teacher"] == f"{c['target_body']}__{own['regime']}__s{own['seed']}" and c["teacher_qualified"] == (c["teacher"] != WEAK)
        donors = [i for i in src if i.startswith(f"{f}__s120")]
        assert c["copies"]["copy_retrieved_120"]["donor"] == max(donors, key=lambda i: cos(z[i], z[c["source"]])) and c["copies"]["copy_source"]["donor"] == c["source"]
        assert (c["result"]["copy_source_120"] is not None) == (c["source"] in donors)
        if c["source"] in donors:                                                # it retrieves itself: three names of one run
            assert c["result"]["copy_source_120"] == c["result"]["copy_source"] == c["result"]["copy_retrieved_120"]
        oracle = c["copies"]["oracle_120"]
        assert (oracle is None and c["result"]["oracle_120"] is None) if (f, own["regime"]) == ("halfcheetah", "ice") else oracle["donor"] == f"{f}__s120__{own['regime']}__s{own['seed']}"
        if k % 17 == 0:                                                          # recomputed from the files and from the decoder
            g = Z.build_body(Z.plan_body(plan130, c["target_body"])).graph
            for arm, latent in (("true", z[c["source"]]), ("wrong", z[c["wrong_donor"]]), ("mean", np.mean([z[i] for i in src if row[i]["family"] == own["family"]], 0))):
                F.write_actor(world / "check" / str(k) / arm, ck.decode(np.concatenate([latent, ck.templates(g)["z_res_prior"]]), g))
                assert c["result"][arm] == run(c, world / "check" / str(k) / arm), arm
            assert c["result"]["copy_retrieved_120"] == run(c, world / "pilot" / "actors" / c["copies"]["copy_retrieved_120"]["donor"])       # the 1.20 weights, unchanged
            assert c["result"]["teacher"] == run(c, world / "extrap" / "actors" / c["teacher"]) and c["result"]["zero"] == run(c, None)
            assert row[c["wrong_donor"]]["body_id"] == own["body_id"] and row[c["wrong_donor"]]["regime"] != own["regime"]


def test_summary_files_have_every_group_arm_contrast_and_check(world, report):
    rep, cells, text = report
    assert rep["smoke"] and rep["not_a_result"] and rep["ckpt_kind"] == "multibody_v3_rl" and rep["max_export_gap"] <= 1e-6 and rep["boot_draws"] == 10_000 and max(rep["trained_multipliers"].values()) == 1.25
    assert rep["target_teachers"] == {"planned": 36, "missing": [], "unqualified": [WEAK]} and set(rep["groups"]) == {"pooled", "same_family", "cross_family", *E.BODIES}
    for g, x in rep["groups"].items():
        mine = [c for c in cells if g in ("pooled", c["relation"], c["family"])]
        assert x["n"] == len(mine) and set(x["arms"]) == set(EV.ARMS) and set(x["contrasts"]) == {f"true_minus_{k}" for k in EV.ARMS[1:]} and {"score", "survival"} <= set(x["teacher"]) & set(x["zero"])
        for k, d in x["contrasts"].items():
            have = [c for c in mine if c["result"][k[11:]] is not None]
            assert (d is None and not have) or (d["n_rows"] == len(have) and len(d["ci95"]) == 2 and d["n_episodes"] == 2), (g, k)
        adv = lambda k, cs: sum(np.mean(c["result"][k]["score"]) - np.mean(c["result"]["zero"]["score"]) for c in cs)  # noqa: E731
        ok = [c for c in mine if c["teacher"] != WEAK]
        for got, cs in ((x["arms"]["true"]["recovery"], ok), (x["arms"]["true"]["recovery_all_teachers"], mine)):
            assert got is None or got == pytest.approx(adv("true", cs) / adv("teacher", cs))
    assert rep["groups"]["cross_family"]["contrasts"]["true_minus_copy_source_120"] is None and rep["groups"]["pooled"]["arms"]["copy_source_120"]["n"] == 6 + 6 + 4
    assert rep["gate"]["complete"] and set(rep["gate"]["checks"]) == {"pooled_recovery", *(f"pooled_true_minus_{k}_ci_low" for k in ("copy_retrieved_120", "copy_source", "wrong", "mean")),
                                                                      "same_family_true_minus_copy_retrieved_120_ci_low", "cross_family_true_minus_copy_retrieved_120_ci_low"}
    for word in ("E0 gate:", "NOT A RESULT", "recovery", "survival", "return", "teacher", "zero", WEAK, *EV.ARMS, *EV.GROUPS, *rep["gate"]["checks"]):
        assert word in text, word
    with pytest.raises(EV.ExtrapError, match="not empty"):
        EV.evaluate(world / "v3", world / "pilot", world / "extrap", world / "ev", **QUIET)


def known(teacher_id="t", qualified=True, **score):
    """Six regimes x three families x both relations with constant scores; a score is a number or a function of (family, relation, regime)."""
    base = {"teacher": 1.0, "zero": 0.0, "true": 0.7, "wrong": 0.2, "mean": 0.3, "copy_retrieved_120": 0.5, "copy_source": 0.4, "copy_source_120": None, "oracle_120": 0.6} | score
    at = lambda v, *a: v(*a) if callable(v) else v  # noqa: E731
    cells = []
    for f in E.BODIES:
        for rel in M.RELATIONS:
            for r in Z.PILOT["regimes"]:
                v = {k: at(x, f, rel, r) for k, x in base.items()}
                cells.append({"source": f"{f}{rel}{r}", "family": f, "relation": rel, "regime": r, "teacher": teacher_id, "teacher_qualified": bool(teacher_id) and at(qualified, f, rel, r),
                              "copies": {"copy_retrieved_120": {"regime": "ice"}}, "result": {k: None if x is None else {"score": [x, x + 0.01], "survival_frac": [x, x]} for k, x in v.items()}})
    groups = {g: EV.group_report([c for c in cells if g in ("pooled", c["relation"], c["family"])], g, 500) for g in EV.GROUPS}
    return groups, EV.gate_report(groups, 0)


def test_gate_decides_on_known_scores():
    failed = lambda gate: {k for k, c in gate["checks"].items() if c["pass"] is False}  # noqa: E731
    groups, gate = known()
    assert gate["verdict"] == "PASS" and groups["pooled"]["arms"]["true"]["recovery"] == pytest.approx(0.7) and groups["pooled"]["contrasts"]["true_minus_copy_retrieved_120"]["mean"] == pytest.approx(0.2)
    assert EV.gate_report(groups, 1)["verdict"] == "INCOMPLETE" and known(teacher_id=None, teacher=None)[1]["verdict"] == "INCOMPLETE"
    assert failed(known(true=0.59)[1]) == {"pooled_recovery"} and known(true=0.61)[1]["verdict"] == "PASS"
    for k in ("wrong", "mean", "copy_source"):
        assert failed(known(**{k: 0.7})[1]) == {f"pooled_true_minus_{k}_ci_low"}                                    # equal is not better
    for rel in M.RELATIONS:                                                      # the other relation carries the pooled interval
        gate = known(copy_retrieved_120=lambda f, x, r: 0.71 if x == rel else 0.1)[1]  # noqa: B023
        assert gate["verdict"] == "FAIL" and failed(gate) == {f"{rel}_true_minus_copy_retrieved_120_ci_low"}
    # a better mean is not enough: one regime of six carries it
    assert "pooled_true_minus_copy_retrieved_120_ci_low" in failed(known(copy_retrieved_120=lambda f, x, r: 0.0 if r == "ice" else 0.75)[1])
    # a teacher that failed at home is no denominator: counting it would give 0.7 x 6 / (5 + 0.1)
    weak = lambda f, x, r: r == "economical"  # noqa: E731
    x = known(qualified=lambda *a: not weak(*a), teacher=lambda *a: 0.1 if weak(*a) else 1.0)[0]["pooled"]
    assert x["arms"]["true"]["recovery"] == pytest.approx(0.7) and x["arms"]["true"]["recovery_all_teachers"] == pytest.approx(4.2 / 5.1) and x["n_unqualified_teacher"] == 6


