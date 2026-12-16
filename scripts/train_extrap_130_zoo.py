#!/usr/bin/env python
"""Target teachers on the 1.30 bodies (step E0): 3 bodies x 6 regimes x 2 seeds = 36 actors. scripts/eval_extrap_130.py measures recovery against them.

Nothing is ever trained FROM these actors. Every body and every row has role ``extrap_130``, which no training loader accepts, and ``check_plan`` reads the
multiplier off the body's own parameters, whatever its label says. The bodies are ``multibody_zoo.shape_spec(family, 1.30)``, the same public graphs on which
``multibody_v3_rl`` checks its export parity.

Trainer, environments, push scaling per shape, export and the competence check are ``multibody_zoo``'s own code (``train_shard``). The regimes and seeds are those of
``pilot_v1``, read from its catalog: a cell of the evaluator is scored in the regime of its pilot source, so any other regime would have no source.

  plan    write the immutable <out>/plan.json. --pilot-zoo-root takes the env steps and the push mass of that zoo; the evaluator refuses teachers that differ in either
  train   one shard, 6 actors with the default 6 shards (2 per family). Complete actors are verified and skipped, an interrupted one starts over.
          --smoke: tiny budget, written to <out>/smoke only
  status  per actor: qualified / not_qualified / missing

Every command rewrites <out>/manifest.json, an index of what is on disk. The evaluator does not read it; it verifies plan.json and every actor's metadata and hashes.

  uv run --no-sync python scripts/train_extrap_130_zoo.py plan --out runs/extrap_130_zoo-<rev> --pilot-zoo-root runs/multibody_pilot_v1-f12dc18
  mkdir -p logs && OUT=runs/extrap_130_zoo-<rev> sbatch --array=0-5 scripts/train_extrap_130_zoo.sbatch
"""

from __future__ import annotations

import os

# before jax / policy_codec are imported: TF32 matmuls on Ampere / Hopper are not float32-exact
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_codec import multibody_v3_rl as V3  # noqa: E402
from policy_codec import multibody_zoo as Z  # noqa: E402
from policy_codec.schema import atomic_write_json, stable_hash  # noqa: E402

ROLE, MULTIPLIER, NUM_SHARDS = "extrap_130", 1.30, 6
CATALOG = {"name": ROLE, "families": Z.PILOT["families"], "extrap_shapes": (MULTIPLIER,), "regimes": Z.PILOT["regimes"], "seeds": Z.PILOT["seeds"]}


def build_plan(pilot_root: Path | None = None) -> dict:
    """In ``multibody_zoo``'s plan format, so that its ``load_plan``, ``train_shard`` and ``verify_actor`` apply. Without ``pilot_root``: the pilot's default settings."""
    steps, push_mass = {}, "total"
    if pilot_root is not None:
        pilot = Z.load_plan(pilot_root)
        if pilot["catalog"] != "pilot_v1":
            raise Z.MultiBodyError(f"{pilot_root}: not a pilot_v1 zoo")
        steps, push_mass = {f: pilot["ppo"][f"{f}__s120"]["num_timesteps"] for f in CATALOG["families"]}, pilot["push_mass"]
    specs = {f: Z.shape_spec(f, MULTIPLIER) for f in CATALOG["families"]}
    ports, rows = Z.check_bodies(specs.values()), []
    for f, s in specs.items():                                                   # family after family: every shard gets the same number of each
        own = [Z.actor_row(s, ROLE, MULTIPLIER, r, k) for r in CATALOG["regimes"] for k in CATALOG["seeds"]]
        random.Random(f"{Z.T.ORDER_SEED}/{ROLE}/{f}").shuffle(own)
        rows += own
    ppo = {s.body_id: asdict(Z.ppo_config(s, steps.get(f))) for f, s in specs.items()}
    plan = {"kind": Z.PLAN_KIND, "version": Z.VERSION, "catalog": ROLE, "catalog_spec": json.loads(json.dumps(CATALOG)), "push_mass": push_mass,
            "regime_catalog_sha256": Z.E.catalog_sha256(), "ppo": ppo, "config_sha256": {i: Z.T._config_sha(c, push_mass) for i, c in ppo.items()},
            "bodies": {s.body_id: {**s.to_json(), "role": ROLE, "shape": MULTIPLIER, "multiplier": V3.shape_multiplier(s), "h0": Z.build_body(s).h0, **ports[s.body_id]}
                       for s in specs.values()},
            "rows": [dict(r, index=k, reuse_from=None) for k, r in enumerate(rows)]}
    plan["plan_sha256"] = stable_hash(plan)
    return check_plan(plan)


def check_plan(plan: dict) -> dict:
    """Refuses everything but the 36 slots on the 1.30 bodies."""
    specs = {s.body_id: s for s in (Z.shape_spec(f, MULTIPLIER) for f in CATALOG["families"])}
    if plan["catalog"] != ROLE or set(plan["bodies"]) != set(specs):
        raise Z.MultiBodyError(f"catalog {plan['catalog']!r} on {sorted(plan['bodies'])}: not the {ROLE} zoo on {sorted(specs)}")
    for i, b in plan["bodies"].items():
        x = V3.shape_multiplier(Z.BodySpec.from_json(b))
        if Z.BodySpec.from_json(b) != specs[i] or {x, b["shape"], b["multiplier"]} != {MULTIPLIER} or b["role"] != ROLE:
            raise Z.MultiBodyError(f"{i}: multiplier {x:g}, role {b['role']!r}; every body of this zoo is {MULTIPLIER:.2f} with role {ROLE}")
    of = lambda r: tuple(r[k] for k in Z._IDENTITY)  # noqa: E731
    want = {of(Z.actor_row(s, ROLE, MULTIPLIER, r, k)) for s in specs.values() for r in CATALOG["regimes"] for k in CATALOG["seeds"]}
    if len(plan["rows"]) != len(want) or {of(r) for r in plan["rows"]} != want:
        raise Z.MultiBodyError(f"the rows are not the {len(want)} (body, regime, seed) slots of {ROLE}")
    return plan


def load_plan(root: Path) -> dict:
    """``multibody_zoo.load_plan`` (hash, regimes, public graphs) and ``check_plan``."""
    return check_plan(Z.load_plan(root))


def write_manifest(root: Path) -> dict:
    """Rebuilt from the actors on disk. Atomic; of two shards that finish together the later one wins, and ``status`` rebuilds it at any time."""
    plan, st = load_plan(root), Z.status(root)
    rows = {r["actor_id"]: r for r in plan["rows"]}
    man = {"kind": "extrap_130_manifest", "role": ROLE, "multiplier": MULTIPLIER, "plan_sha256": plan["plan_sha256"], "push_mass": plan["push_mass"],
           "bodies": {i: {k: b[k] for k in ("role", "multiplier", "public_graph_sha256")} for i, b in plan["bodies"].items()},
           **{k: st[k] for k in ("total", "qualified", "not_qualified", "missing")},
           "actors": [{**{k: rows[x["actor_id"]][k] for k in ("index", *Z._IDENTITY)}, "state": x["state"], "path": f"actors/{x['actor_id']}"} for x in st["rows"]]}
    atomic_write_json(Path(root) / "manifest.json", man)
    return man


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p, t, s = (sub.add_parser(x) for x in ("plan", "train", "status"))
    p.add_argument("--pilot-zoo-root", type=Path, help="pilot_v1 zoo whose env steps and push mass the teachers get (default: pilot_v1's defaults)")
    which = t.add_mutually_exclusive_group(required=True)
    which.add_argument("--shard-index", type=int)
    which.add_argument("--array", action="store_true", help="take the shard index from SLURM_ARRAY_TASK_ID")
    t.add_argument("--num-shards", type=int, default=NUM_SHARDS, help=f"the same for every submission of a root (default {NUM_SHARDS})")
    t.add_argument("--smoke", action="store_true")
    for q in (p, t, s):
        q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.array:
        if "SLURM_ARRAY_TASK_ID" not in os.environ:
            ap.error("--array needs SLURM_ARRAY_TASK_ID (submit with sbatch --array)")
        a.shard_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    return a


def main(argv=None) -> int:
    a, log = parse(argv), lambda m: print(m, flush=True)
    if a.cmd == "plan":
        plan = build_plan(a.pilot_zoo_root)
        log(f"{Z.write_plan(a.out, plan)}: {len(plan['rows'])} actors on {', '.join(plan['bodies'])}, push mass {plan['push_mass']}, env steps "
            + ", ".join(f"{i} {c['num_timesteps']}" for i, c in plan["ppo"].items()) + f", plan_sha256 {plan['plan_sha256']}")
    elif a.cmd == "train":
        load_plan(a.out)                                                         # nothing but the 1.30 zoo is trained here
        Z.train_shard(a.out, a.shard_index, a.num_shards, a.smoke, None, log)
    man = write_manifest(a.out)
    if a.cmd == "status":
        for x in man["actors"]:
            log(f"{x['index']:4d} {x['state']:14s} {x['actor_id']}")
    log(f"{a.out / 'manifest.json'}: " + ", ".join(f"{k} {man[k]}" for k in ("total", "qualified", "not_qualified", "missing")))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Z.T.ZooError as err:
        sys.exit(f"error: {err}")
