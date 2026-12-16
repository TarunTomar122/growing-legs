#!/usr/bin/env python
"""Multi-body specialist zoo (``policy_codec/multibody_zoo.py``): pilot_v1 = 12 bodies x 6 regimes x 2 seeds = 144 actors.

  plan    check every body, write the immutable <out>/plan.json. --reuse-v1-root links the matching general_zoo_v1 actors (up to 36)
  train   rows of one task; complete actors are skipped, an interrupted one starts over. --smoke: tiny budget, written to <out>/smoke only.
          The task is --task-index, or with --array the SLURM array index. Keep --num-tasks the same for every submission of a root
  status  complete / qualified / missing actors

  uv run --no-sync python scripts/train_multibody_zoo.py plan --out runs/multibody_pilot_v1 --reuse-v1-root runs/general_zoo_v1
  mkdir -p logs && OUT=runs/multibody_pilot_v1 NUM_TASKS=36 sbatch --array=0-35 scripts/train_multibody_zoo.sbatch
"""

from __future__ import annotations

import os

# before jax / policy_codec are imported: TF32 matmuls on Ampere / Hopper are not float32-exact
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_codec import multibody_zoo as Z  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--catalog", choices=tuple(Z.CATALOGS), default="pilot_v1")
    p.add_argument("--timesteps", action="append", default=[], metavar="FAMILY=N", help="env steps per actor (default: general_zoo_v1's 20M / 30M / 20M)")
    p.add_argument("--push-mass", choices=Z.E.PUSH_MASSES, default="total", help="M in the push impulse J = k M v0; must be v1's to reuse its actors")
    t = sub.add_parser("train")
    which = t.add_mutually_exclusive_group(required=True)
    which.add_argument("--task-index", type=int)
    which.add_argument("--array", action="store_true", help="take the task index from SLURM_ARRAY_TASK_ID")
    t.add_argument("--num-tasks", type=int, required=True)
    t.add_argument("--smoke", action="store_true")
    for q in (p, t):
        q.add_argument("--reuse-v1-root", type=Path, help="general_zoo_v1 root whose identical, qualified actors are linked instead of trained")
    for q in (p, t, sub.add_parser("status")):
        q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.array:
        if "SLURM_ARRAY_TASK_ID" not in os.environ:
            ap.error("--array needs SLURM_ARRAY_TASK_ID (submit with sbatch --array)")
        a.task_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if a.cmd == "plan":
        bad = [x for x in a.timesteps if x.count("=") != 1 or not x.split("=")[1].isdigit()]
        if bad:
            ap.error(f"--timesteps {bad}: expected FAMILY=N")
        a.timesteps = {f: int(n) for f, n in (x.split("=") for x in a.timesteps)}
    return a


def main(argv=None) -> int:
    a, log = parse(argv), lambda m: print(m, flush=True)
    if a.cmd == "plan":
        plan = Z.build_plan(a.catalog, a.timesteps, a.push_mass, a.reuse_v1_root, log)
        path = Z.write_plan(a.out, plan)
        todo = sum(not r["reuse_from"] for r in plan["rows"])
        log(f"{path}: {len(plan['rows'])} actors on {len(plan['bodies'])} bodies, {todo} to train, {len(plan['rows']) - todo} linked, plan_sha256 {plan['plan_sha256']}")
    elif a.cmd == "train":
        Z.train_shard(a.out, a.task_index, a.num_tasks, a.smoke, a.reuse_v1_root, log)
    else:
        st = Z.status(a.out)
        for r in st.pop("rows"):
            log(f"{r['index']:4d} {r['state']:14s} {r['role']:12s} {r['actor_id']}{'  (v1)' if r['reused'] else ''}")
        log(json.dumps(st))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Z.T.ZooError as err:
        sys.exit(f"error: {err}")
