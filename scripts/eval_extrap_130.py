#!/usr/bin/env python
"""Step E0: zero-shot decoding onto the 1.30 bodies, beyond every training shape, paired against copying the nearest training shape (1.20). Native MuJoCo.

A cell = (source actor, target body) in the source's regime. Sources: every ``train_shape`` actor of pilot_v1 that the checkpoint was trained on. Targets: Ant, Walker
and HalfCheetah at 1.30. All arms of a target body run on the same episodes (``multibody_fae.run_cell``: start state and pushes depend on the body and the episode alone):

  true                D([z_sem(source) | z_res_prior(G_1.30)], G_1.30)
  wrong               the same with the z_sem of an actor of the source's body and another regime (``general_fae.wrong_regime_donors``)
  mean                the same with the mean z_sem over all training actors of the source's FAMILY (multibody_fae's own ``mean`` is per source body)
  copy_retrieved_120  deployable: of the target family's 1.20 training actors, the one whose z_sem has the highest cosine with the source's, run on 1.30 unchanged.
                      A 1.20 source of the target's family retrieves itself
  copy_source         deployable: the source actor itself through ``multibody_fae.port_map``
  copy_source_120     copy_source where the source is a 1.20 actor of the target's family; no other cell has this arm
  oracle_120          ORACLE: the 1.20 training actor of the true regime (the source's seed if it exists), run on 1.30 unchanged. No arm where the checkpoint was
                      trained on no such actor
  teacher, zero       the 1.30 specialist of the source's regime and seed (never another seed's), and zero action

Recovery of an arm = sum (arm - zero) / sum (teacher - zero) over its cells with a QUALIFIED teacher: one that failed at home would shrink the denominator and flatter
every arm. ``recovery_all_teachers`` keeps those cells. The paired differences involve no teacher and use every cell of the arm. Scores are the mean reward per control
step of the fixed horizon. Intervals: 95 %, >= 10,000 draws, regimes and episodes resampled together (``general_fae.paired_bootstrap``).

E0 gate. PASS: pooled recovery of true >= 60 %; the pooled intervals of true minus copy_retrieved_120, copy_source, wrong and mean are above 0; that of true minus
copy_retrieved_120 is above 0 within the same-family and within the cross-family sources too. INCOMPLETE while any of the 36 planned teachers is missing.

Refused before anything is decoded (``check_no_leakage``): a checkpoint that trained on a body above 1.25 or on a 1.30 body under any name, whose ``v3.shape_pool`` is absent,
incomplete or disagrees with its own specs (``multibody_fae.rl_shapes``), that misses one of the three families, or that belongs to another pilot plan.

  python scripts/eval_extrap_130.py --ckpt runs/mb-v3-<rev>/continuous-s0/ckpt_step_750.json --pilot-zoo-root runs/multibody_pilot_v1-f12dc18 \\
      --extrap-zoo-root runs/extrap_130_zoo-<rev> --out runs/extrap-130-eval/continuous-s0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402
import train_extrap_130_zoo as X  # noqa: E402

from policy_codec import general_fae as F  # noqa: E402
from policy_codec import multibody_fae as M  # noqa: E402
from policy_codec import multibody_v3_rl as V3  # noqa: E402
from policy_codec import multibody_zoo as Z  # noqa: E402
from policy_codec.schema import atomic_write_bytes, atomic_write_json  # noqa: E402

FAMILIES, RELATIONS, NEAREST = X.CATALOG["families"], M.RELATIONS, 1.20
ARMS = ("true", "wrong", "mean", "copy_retrieved_120", "copy_source", "copy_source_120", "oracle_120")
GROUPS = ("pooled", *RELATIONS, *FAMILIES)
MIN_DRAWS, RECOVERY = 10_000, 0.60
# the preregistered intervals: (group, what true must beat)
GATE_CI = (*(("pooled", k) for k in ("copy_retrieved_120", "copy_source", "wrong", "mean")), *((g, "copy_retrieved_120") for g in RELATIONS))


class ExtrapError(M.MultiBodyFAEError):
    """Fail-closed refusal."""


def check_no_leakage(ck: M.Checkpoint, pilot: dict, extrap: dict) -> dict[str, float]:
    """{body_id: multiplier} of every body that the checkpoint was trained on, each rebuilt from its saved spec."""
    rec, rows = ck.rec, {r["actor_id"]: r for r in pilot["rows"]}
    if pilot["catalog"] != "pilot_v1" or rec["provenance"]["plan_sha256"] != pilot["plan_sha256"]:
        raise ExtrapError("the checkpoint was not trained on this pilot_v1 plan")
    if set(rec["train_families"]) != set(FAMILIES):
        raise ExtrapError(f"trained on {rec['train_families']}; E0 needs a checkpoint of {', '.join(FAMILIES)}")
    pool = M.rl_shapes(ck)                                                       # recomputes every hash; refuses an absent or inconsistent shape pool
    specs = [Z.BodySpec.from_json(b) for b in (*(b["spec"] for b in ck.bodies.values()), *rec["provenance"]["bodies"].values())]
    for f, shapes in rec["v3"]["shape_pool"].items() if pool else ():
        for x in shapes:
            spec = Z.BodySpec.from_json(x["spec"])
            specs.append(spec)
            if not isinstance(x.get("multiplier"), (int, float)) or abs(x["multiplier"] - V3.shape_multiplier(spec)) > 1e-9:
                raise ExtrapError(f"{ck.path}: v3.shape_pool, {f}, {spec}: multiplier {x.get('multiplier')}, its spec has {V3.shape_multiplier(spec):g}")
    held = {b["public_graph_sha256"]: i for i, b in extrap["bodies"].items()}
    trained = {}
    for s in specs:
        x, sha = V3.shape_multiplier(s), Z.E.public_graph_sha256(Z.build_body(s).graph)
        if x > V3.MAX_SHAPE + 1e-9 or s.body_id in extrap["bodies"] or sha in held:
            raise ExtrapError(f"{ck.path}: trained on {s}, multiplier {x:g}: not below the extrapolation bodies (largest allowed {V3.MAX_SHAPE})")
        trained[s.body_id] = x
    bad = [i for i in rec["train_actor_ids"] if i not in rows or rows[i]["role"] != "train_shape" or rows[i]["shape"] not in Z.PILOT["train_shapes"] or rows[i]["body_id"] not in ck.bodies]
    if bad:
        raise ExtrapError(f"{ck.path}: training actors that are no train_shape actors of pilot_v1: {bad[:5]}")
    return trained


def check_same_training(pilot: dict, extrap: dict) -> None:
    """The teachers had the pilot's push mass and, family by family, its PPO settings."""
    differs = [f for f in FAMILIES if pilot["ppo"][f"{f}__s120"] != extrap["ppo"][f"{f}__s130"]]
    if differs or pilot["push_mass"] != extrap["push_mass"]:
        raise ExtrapError(f"the 1.30 teachers were not trained like the pilot's: PPO settings differ for {differs}, push mass {pilot['push_mass']} / {extrap['push_mass']}")


def group_report(cells: list[dict], name: str, draws: int = MIN_DRAWS) -> dict:
    """Every arm over the cells that have it; paired differences over the cells that have both arms."""
    num = lambda x: None if x is None or not np.isfinite(x) else float(x)  # noqa: E731
    of = lambda k: [c for c in cells if c["result"][k] is not None]  # noqa: E731
    mean = lambda k, q: num(np.mean([c["result"][k][q] for c in of(k)] or [np.nan]))  # noqa: E731

    def versus(k):
        mine = of(k)
        D = np.array([np.subtract(c["result"]["true"]["score"], c["result"][k]["score"]) for c in mine])
        return F.paired_bootstrap(D, [c["regime"] for c in mine], draws, M.E.seed_from("extrap_130", name, k)) if mine else None

    return {"n": len(cells), "n_sources": len({c["source"] for c in cells}), "n_missing_teacher": sum(c["teacher"] is None for c in cells),
            "n_unqualified_teacher": sum(c["teacher"] is not None and not c["teacher_qualified"] for c in cells),
            "arms": {k: {"n": len(of(k)), "recovery": num(M.recovery([c for c in of(k) if c["teacher_qualified"]], k)), "recovery_all_teachers": num(M.recovery(of(k), k)),
                         "survival": mean(k, "survival_frac"), "score": mean(k, "score")} for k in ARMS},
            **{k: {"n": len(of(k)), "survival": mean(k, "survival_frac"), "score": mean(k, "score")} for k in ("teacher", "zero")},
            "contrasts": {f"true_minus_{k}": versus(k) for k in ARMS[1:]},
            "retrieved_regime_correct": float(np.mean([c["copies"]["copy_retrieved_120"]["regime"] == c["regime"] for c in cells]))}


def gate_report(groups: dict, missing: int) -> dict:
    x = groups["pooled"]["arms"]["true"]["recovery"]
    checks = {"pooled_recovery": {"value": x, "needs": f">= {RECOVERY:.2f}", "pass": None if x is None else x >= RECOVERY}}
    for g, k in GATE_CI:
        d = groups[g]["contrasts"][f"true_minus_{k}"] if g in groups else None
        checks[f"{g}_true_minus_{k}_ci_low"] = {"value": d and d["ci95"][0], "needs": "> 0", "pass": d and d["ci95"][0] > 0}
    ok = [c["pass"] for c in checks.values()]
    complete = not missing and not any(g["n_missing_teacher"] for g in groups.values())
    return {"checks": checks, "complete": complete, "verdict": "INCOMPLETE" if not complete or None in ok else "PASS" if all(ok) else "FAIL"}


def evaluate(ckpt: Path, pilot_root: Path, extrap_root: Path, out: Path, n_resets: int = 16, workers: int = 8, boot_draws: int = MIN_DRAWS, horizon: int | None = None,
             log=print) -> dict:
    """``horizon``: control steps per episode, for tests; such a report is marked as no result."""
    if n_resets < 1 or workers < 1 or boot_draws < MIN_DRAWS:
        raise ExtrapError(f"needs n_resets and workers >= 1 and >= {MIN_DRAWS} bootstrap draws")
    ck, pilot_root, extrap_root, out = M.Checkpoint(ckpt), Path(pilot_root), Path(extrap_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ExtrapError(f"{out} is not empty")
    pilot, extrap = Z.load_plan(pilot_root), X.load_plan(extrap_root)
    trained = check_no_leakage(ck, pilot, extrap)
    check_same_training(pilot, extrap)
    # ---- sources and their latents: weights and public graphs of training actors only
    rows = {r["actor_id"]: r for r in pilot["rows"]}
    src, sem = [rows[i] for i in ck.rec["train_actor_ids"]], ck.cfg.sem_dim
    spec = {i: Z.plan_body(pilot, i) for i in ck.bodies} | {i: Z.plan_body(extrap, i) for i in extrap["bodies"]}
    graphs = {i: Z.build_body(s).graph for i, s in spec.items()}
    z = {r["actor_id"]: ck.encode(Z.load_actor(pilot_root, r, pilot)[0], spec[r["body_id"]])[:sem] for r in src}
    unit = {i: v / max(np.linalg.norm(v), 1e-300) for i, v in z.items()}
    mean = {f: np.mean([z[r["actor_id"]] for r in src if r["family"] == f], 0) for f in FAMILIES}
    wrong = F.wrong_regime_donors([{**r, "family": r["body_id"]} for r in src])
    near = {f: [r for r in src if (r["family"], r["shape"]) == (f, NEAREST)] for f in FAMILIES}
    if not all(near.values()):
        raise ExtrapError(f"the checkpoint has no {NEAREST:.2f} training actor of {[f for f in FAMILIES if not near[f]]}")
    # ---- teachers
    qualified = {r["actor_id"]: bool(Z.verify_actor(Z.actor_path(extrap_root, r), r, extrap)["qualified"]) for r in extrap["rows"]
                 if (Z.actor_path(extrap_root, r) / "metadata.json").exists()}
    teachers = {(r["body_id"], r["regime"], r["seed"]): r for r in extrap["rows"] if r["actor_id"] in qualified}
    audit = M.target_teachers(extrap["rows"], extrap["bodies"], qualified)
    # ---- cells
    jobs, gaps, maps, cells = {}, {}, {}, []

    def job(target, regime, path):
        key = (spec[target], regime, extrap["push_mass"], path, n_resets, horizon)
        jobs[key] = None
        return key

    def decoded(name, latent, target):
        d = out / "decoded" / target / name
        if d not in gaps:
            gaps[d] = ck.export(d, latent, graphs[target])
        return str(d)

    def copied(r, target):
        d, pair = out / "copied" / target / r["actor_id"], (r["body_id"], target)
        if pair not in maps:
            maps[pair] = M.port_map(graphs[r["body_id"]], graphs[target])
        if not d.exists():
            F.write_actor(d, M.copy_policy(M.T.load_encoder_actor(Z.actor_path(pilot_root, r), "folded"), maps[pair]))
        return str(d), {"donor": r["actor_id"], "regime": r["regime"], "coverage": {k: maps[pair]["coverage"][k] for k in ("same_topology", "obs", "act")}}

    for target, body in extrap["bodies"].items():
        f = body["family"]
        for r in src:
            i, reg, same = r["actor_id"], r["regime"], r["family"] == f
            found = max(near[f], key=lambda x: (float(unit[x["actor_id"]] @ unit[i]), x["actor_id"]))  # noqa: B023
            label = [x for x in near[f] if x["regime"] == reg]
            donors = {"copy_retrieved_120": found, "copy_source": r, "copy_source_120": r if same and r["shape"] == NEAREST else None,
                      "oracle_120": min(label, key=lambda x: (x["seed"] != r["seed"], x["seed"])) if label else None}  # noqa: B023
            path, copies = {}, {}
            for k, d in donors.items():
                path[k], copies[k] = copied(d, target) if d else (None, None)
            path |= {"true": decoded(f"sem_{i}", z[i], target), "wrong": decoded(f"sem_{wrong[i]}", z[wrong[i]], target),
                     "mean": decoded(f"sem_mean_{r['family']}", mean[r["family"]], target)}
            t = teachers.get((target, reg, r["seed"]))
            cells.append({"source": i, "source_body": r["body_id"], "source_family": r["family"], "target_body": target, "family": f, "relation": RELATIONS[not same], "regime": reg,
                          "wrong_donor": wrong[i], "copies": copies, "teacher": t and t["actor_id"], "teacher_qualified": bool(t and qualified[t["actor_id"]]),
                          "result": {**{k: path[k] and job(target, reg, path[k]) for k in ARMS}, "teacher": t and job(target, reg, str(Z.actor_path(extrap_root, t))),
                                     "zero": job(target, reg, None)}})
    log(f"{len(src)} sources, {len(cells)} cells, {len(jobs)} simulator jobs x {n_resets} episodes, {workers} workers; 1.30 teachers: planned {audit['planned']}, "
        f"missing {len(audit['missing'])}, not qualified {len(audit['unqualified'])}")
    done = dict(zip(jobs, M.run_jobs(list(jobs), workers), strict=True))
    for c in cells:
        c["result"] = {k: v and done[v] for k, v in c["result"].items()}
    groups = {g: group_report([c for c in cells if g in ("pooled", c["relation"], c["family"])], g, boot_draws) for g in GROUPS}
    rep = {"kind": "extrap_130_eval", "ckpt": str(ck.path), "ckpt_sha256": ck.rec["weights_sha256"], "ckpt_kind": "multibody_v3_rl" if "v3" in ck.rec else "multibody_fae",
           "step": ck.rec["step"], "smoke": ck.rec["smoke"], "not_a_result": bool(ck.rec["smoke"] or horizon is not None), "trained_multipliers": trained,
           "pilot_plan_sha256": pilot["plan_sha256"], "extrap_plan_sha256": extrap["plan_sha256"], "targets": {i: b["public_graph_sha256"] for i, b in extrap["bodies"].items()},
           "n_sources": len(src), "n_cells": len(cells), "n_resets": n_resets, "boot_draws": boot_draws, "horizon": horizon, "namespace": M.EVAL_NAMESPACE, "target_teachers": audit,
           "max_export_gap": max(gaps.values()), "git_rev": M.T._git_rev(), "groups": groups, "gate": gate_report(groups, len(audit["missing"]))}
    atomic_write_json(out / "cells.json", cells)
    atomic_write_bytes(out / "summary.txt", render(rep).encode())
    atomic_write_json(out / "summary.json", rep)
    return rep


def render(rep: dict) -> str:
    n = lambda x, f="+.3f": "n/a" if x is None else format(x, f)  # noqa: E731
    ci = lambda d: "n/a" if d is None else f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"  # noqa: E731
    mark, t = "  [NOT A RESULT: smoke checkpoint or shortened episodes]" if rep["not_a_result"] else "", rep["target_teachers"]
    xs = rep["trained_multipliers"].values()
    lines = [f"E0: extrapolation to 1.30, {rep['ckpt_kind']} step {rep['step']}, {rep['n_resets']} paired resets, {rep['boot_draws']} bootstrap draws{mark}", rep["ckpt"],
             f"trained on {len(xs)} bodies, multipliers {min(xs):g} to {max(xs):g}; {rep['n_sources']} sources, {rep['n_cells']} cells on {', '.join(rep['targets'])}",
             f"1.30 teachers: planned {t['planned']}, missing {len(t['missing'])}, not qualified {len(t['unqualified'])}"]
    lines += [f"  {k}: {', '.join(t[k])}" for k in ("missing", "unqualified") if t[k]]
    lines += ["", "recovery = sum (arm - zero) / sum (teacher - zero) over cells with a qualified teacher; return = mean reward per control step", "copy_source_120 and oracle_120 exist on n cells only"]
    for g, x in rep["groups"].items():
        lines += ["", f"{g}: {x['n']} cells, {x['n_unqualified_teacher']} with an unqualified and {x['n_missing_teacher']} without a teacher; retrieved regime correct {x['retrieved_regime_correct']:.0%}",
                  f"  {'arm':20s}{'n':>5s}{'recovery':>10s}{'(all teachers)':>16s}{'survival':>10s}{'return':>9s}   true - arm [95% CI]"]
        lines += [f"  {k:20s}{a['n']:5d}{n(a['recovery'], '.1%'):>10s}{n(a['recovery_all_teachers'], '.1%'):>16s}{n(a['survival'], '.2f'):>10s}{n(a['score']):>9s}"
                  + (f"   {ci(x['contrasts'][f'true_minus_{k}'])}" if k != "true" else "") for k, a in x["arms"].items()]
        lines += [f"  {k:20s}{x[k]['n']:5d}{'':26s}{n(x[k]['survival'], '.2f'):>10s}{n(x[k]['score']):>9s}" for k in ("teacher", "zero")]
    lines += ["", f"E0 gate: {rep['gate']['verdict']}{mark}"]
    lines += [f"  {k:52s}{n(c['value']):>8s}  needs {c['needs']:8s} {'undecided' if c['pass'] is None else 'pass' if c['pass'] else 'fail'}" for k, c in rep["gate"]["checks"].items()]
    return "\n".join(lines) + "\n"


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="multibody_v3_rl or multibody_fae training directory, ckpt.json or ckpt_step_<N>.json")
    ap.add_argument("--pilot-zoo-root", type=Path, required=True, help="the pilot_v1 zoo that it was trained on: sources and 1.20 donors")
    ap.add_argument("--extrap-zoo-root", type=Path, required=True, help="the zoo of scripts/train_extrap_130_zoo.py: teachers")
    ap.add_argument("--n-resets", type=int, default=16, help="episodes per cell (default 16)")
    ap.add_argument("--workers", type=int, default=8, help="CPU processes (default 8)")
    ap.add_argument("--boot-draws", type=int, default=MIN_DRAWS, help=f"at least {MIN_DRAWS} (default)")
    ap.add_argument("--horizon", type=int, help="control steps per episode, for a quick check; the report is then marked as no result (default: the body's 8 s)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    evaluate(a.ckpt, a.pilot_zoo_root, a.extrap_zoo_root, a.out, a.n_resets, a.workers, a.boot_draws, a.horizon, log=lambda m: print(m, flush=True))
    print((a.out / "summary.txt").read_text())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except F.T.ZooError as err:
        sys.exit(f"error: {err}")
