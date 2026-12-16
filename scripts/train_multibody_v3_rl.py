#!/usr/bin/env python
"""Return-trained decoder over many shapes per family, on the frozen z_sem of a multibody_fae checkpoint (src/policy_codec/multibody_v3_rl.py).

  python scripts/train_multibody_v3_rl.py --base-ckpt runs/mbfae-pilot-f12dc18/pilot-all-shapes/ckpt_step_30000.json \\
      --zoo-root runs/multibody_pilot_v1-f12dc18 --shape-pool continuous --snapshot-iters 100,250,500,750 --out runs/mb-v3/continuous-s0
  ... --shape-pool discrete                # only the checkpoint's own training shapes
  ... --smoke --out runs/mb-v3/smoke       # 2 iterations, real MJX; do this first on a new GPU
  ... --copy-bc-weight 0.1                 # ablation: plus a decaying action error to the nearest training shape's teacher
  ... --resume                             # continue a killed run; everything else unchanged

Its checkpoints are multibody_fae checkpoints:
  python scripts/train_multibody_fae.py eval --ckpt runs/mb-v3/continuous-s0/ckpt_step_750.json --zoo-root runs/multibody_pilot_v1-f12dc18 \\
      --workers 8 --out runs/mb-v3/continuous-s0-eval
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_codec import multibody_fae as M  # noqa: E402
from policy_codec import multibody_v3_rl as V3  # noqa: E402

D = V3.MultiBodyV3Config()
# option -> MultiBodyV3Config field; init and prior_mode have one value here
OPTIONS = {"--seed": "seed", "--iterations": "iterations", "--num-envs": "num_envs", "--unrolls-per-env": "unrolls_per_env", "--num-minibatches": "num_minibatches",
           "--updates-per-batch": "updates_per_batch", "--learning-rate": "learning_rate", "--actor-lr": "actor_lr", "--max-grad-norm": "max_grad_norm",
           "--critic-warmup-iters": "critic_warmup_iters", "--target-kl": "target_kl", "--entropy-cost": "entropy_cost", "--gae-lambda": "gae_lambda",
           "--clipping-epsilon": "clipping_epsilon", "--latent-noise-scale": "latent_noise_scale", "--init-log-std": "init_log_std",
           "--copy-bc-weight": "wta_bc_weight", "--copy-bc-decay-frac": "wta_bc_decay_frac", "--continuous-shapes": "continuous_shapes"}
ALIASES = {"--learning-rate": ("--lr",)}
HELP = {"num_envs": "per family, spread evenly over its (shape, regime) pairs", "learning_rate": "of the critics", "actor_lr": "of the actor and log_std",
        "max_grad_norm": "global-norm clipping of every gradient, 0: off", "critic_warmup_iters": "first iterations that train the critics only",
        "target_kl": "an epoch whose mean KL exceeds this on any family is the iteration's last one for the actor, 0: off",
        "latent_noise_scale": "noise on z_sem in units of its scatter between seeds",
        "wta_bc_weight": "action error to the closest same-regime teacher on the nearest training shape; 0: return alone",
        "wta_bc_decay_frac": "part of the run over which that weight decays to 0", "continuous_shapes": "shapes per family of --shape-pool continuous"}


def iteration_list(text: str) -> tuple[int, ...]:
    return tuple(sorted({int(x) for x in text.split(",") if x.strip()}))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ckpt", type=Path, required=True, help="multibody_fae checkpoint: the frozen encoder and the decoder that training starts from")
    ap.add_argument("--zoo-root", type=Path, required=True, help="the multi-body zoo that it was trained on")
    ap.add_argument("--shape-pool", choices=V3.SHAPE_POOLS, required=True, help="discrete: the checkpoint's training shapes; continuous: evenly spaced in "
                    f"{V3.RANGES[0]} and {V3.RANGES[1]}")
    for opt, field in OPTIONS.items():
        default = getattr(D, field)
        ap.add_argument(opt, *ALIASES.get(opt, ()), dest=field, type=type(default), default=default, help="; ".join(x for x in (HELP.get(field), f"default {default}") if x))
    ap.add_argument("--float32-action-tol", type=float, default=V3.F.FLOAT32_ACTION_PARITY_TOL,
                    help=f"export gate on float32 actions (default {V3.F.FLOAT32_ACTION_PARITY_TOL}); a run that it stopped can be continued with --resume and another value")
    ap.add_argument("--checkpoint-every", type=int, default=25, help="iterations between ckpt.json + resume state (default 25)")
    ap.add_argument("--snapshot-iters", type=iteration_list, default=(), metavar="N,N,...", help="also keep ckpt_step_<N>.json + .npz for good")
    ap.add_argument("--smoke", action="store_true", help="2 short iterations with one environment per (shape, regime)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a, log = parse(argv), lambda m: print(m, flush=True)
    cfg = V3.MultiBodyV3Config(shape_pool=a.shape_pool, **{f: getattr(a, f) for f in OPTIONS.values()})
    V3.train(a.out, a.base_ckpt, a.zoo_root, cfg, smoke=a.smoke, resume=a.resume, checkpoint_every=a.checkpoint_every, snapshot_iters=a.snapshot_iters,
             float32_action_tol=a.float32_action_tol, log=log)
    rec = M.Checkpoint(a.out).rec
    worst = {k: max(rec["parity"].items(), key=lambda p: p[1][k]) for k in ("max_abs_actions", "float32_max_abs_actions")}
    log(f"{a.out / V3.F.CKPT_NAME}: iteration {rec['step']}, parity on {len(rec['parity'])} bodies, worst " + ", ".join(f"{k} {p[k]:.1e} ({i})" for k, (i, p) in worst.items()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except V3.T.ZooError as err:
        sys.exit(f"error: {err}")
