#!/usr/bin/env python
"""Multi-body functional autoencoder: train on the training shapes of a multi-body zoo, evaluate zero-shot on held-out shapes and families.
Protocol, baselines and gates in src/policy_codec/multibody_fae.py.

  train --smoke --out runs/mbfae/smoke                                                                     # synthetic actors, tiny model, runs MJX
  train --zoo-root runs/multibody_pilot_v1 --steps 20 --dagger-every 10 --offline-warmstart-steps 10 --out runs/mbfae/bench      # full-size bench
  train --zoo-root runs/multibody_pilot_v1 --snapshot-steps 10000,20000 --out runs/mbfae/all
  train --zoo-root runs/multibody_pilot_v1 --exclude-families walker --out runs/mbfae/no-walker
  eval  --ckpt runs/mbfae/all --zoo-root runs/multibody_pilot_v1 --workers 8 --out runs/mbfae/all-eval               # dev_shape, train_shape
  eval  --ckpt runs/mbfae/no-walker --zoo-root runs/multibody_pilot_v1 --workers 8 --out runs/mbfae/no-walker-eval   # and heldout_family
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_codec import general_fae as F  # noqa: E402
from policy_codec import multibody_fae as M  # noqa: E402

D = M.MultiBodyConfig()
# option -> MultiBodyConfig field
OPTIONS = {"--seed": "seed", "--rank": "rank", "--dec-dim": "dec_dim", "--sem-dim": "sem_dim", "--latent-dim": "latent_dim", "--steps": "steps", "--lr": "learning_rate",
           "--z-res-dropout": "z_res_dropout", "--lambda-j": "lambda_j", "--regimes-per-batch": "regimes_per_batch", "--states-per-policy": "states_per_policy",
           "--shapes-per-family": "shapes_per_family", "--wta-sources": "wta_sources", "--offline-warmstart-steps": "offline_warmstart_steps",
           "--dagger-every": "dagger_every", "--dagger-envs": "dagger_envs", "--dagger-seconds": "dagger_seconds", "--dagger-chunk-size": "dagger_chunk_size",
           "--cross-body-weight": "cross_body_weight", "--coral-weight": "coral_weight", "--wta-weight": "wta_weight", "--vicreg-var": "vicreg_var",
           "--vicreg-cov": "vicreg_cov", "--enc-dropout": "enc_dropout", "--source-input-mode": "source_input_mode"}
HELP = {"source_input_mode": "what the encoder reads of an actor", "shapes_per_family": "bodies per family and step; 0: all. Lower it when the GPU runs out of memory"}


def names(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    t.add_argument("--zoo-root", type=Path, help="multi-body zoo root (optional only with --smoke: synthetic actors)")
    t.add_argument("--exclude-families", type=names, default=(), metavar="FAMILY[,...]", help="leave these families out altogether, e.g. walker")
    for opt, field in OPTIONS.items():
        t.add_argument(opt, dest=field, type=type(getattr(D, field)), default=getattr(D, field), help=HELP.get(field, " "),
                       choices=F.SOURCE_INPUT_MODES if field == "source_input_mode" else None)
    t.add_argument("--enc-weight-decay", type=float, help="AdamW decay of the encoder (default: the decay of everything else)")
    t.add_argument("--snapshot-steps", type=lambda s: tuple(sorted({int(x) for x in names(s)})), default=(), metavar="N,N,...",
                   help="also keep ckpt_step_<N>.json + .npz of these steps for good")
    t.add_argument("--float32-action-tol", type=float, default=F.FLOAT32_ACTION_PARITY_TOL,
                   help="export gate on float32 actions; a run that it stopped can be continued with --resume and another value")
    t.add_argument("--checkpoint-every", type=int, default=1_000, help=" ")
    t.add_argument("--log-every", type=int, default=100, help=" ")
    t.add_argument("--allow-missing", action="store_true", help="train although some training actors are missing")
    t.add_argument("--include-unqualified", action="store_true", help="keep actors that failed the home competence check")
    t.add_argument("--smoke", action="store_true", help="tiny model and 20 steps; --dagger-every 0 also skips MJX")
    t.add_argument("--resume", action="store_true", help=" ")
    t.add_argument("--out", type=Path, required=True, help=" ")
    e = sub.add_parser("eval", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    e.add_argument("--ckpt", type=Path, required=True, help="training directory, its ckpt.json or a ckpt_step_<N>.json")
    e.add_argument("--zoo-root", type=Path, required=True, help=" ")
    e.add_argument("--splits", type=names, metavar=",".join(M.SPLITS), help="default: every split that the checkpoint has")
    e.add_argument("--n-resets", type=int, default=16, help=" ")
    e.add_argument("--workers", type=int, default=1, help=" ")
    e.add_argument("--boot-draws", type=int, default=10_000, help=" ")
    e.add_argument("--out", type=Path, required=True, help=" ")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a, log = parse(argv), lambda m: print(m, flush=True)
    if a.cmd == "train":
        cfg = M.MultiBodyConfig(exclude_families=a.exclude_families, enc_weight_decay=a.enc_weight_decay, **{f: getattr(a, f) for f in OPTIONS.values()})
        M.train(a.out, cfg, a.zoo_root, smoke=a.smoke, resume=a.resume, allow_missing=a.allow_missing, include_unqualified=a.include_unqualified,
                checkpoint_every=a.checkpoint_every, log_every=a.log_every, snapshot_steps=a.snapshot_steps, float32_action_tol=a.float32_action_tol, log=log)
        rec = M.Checkpoint(a.out).rec
        log(f"{a.out / F.CKPT_NAME}: step {rec['step']}, parity (float64 / float32 actions) "
            + ", ".join(f"{i} {p['max_abs_actions']:.1e} / {p['float32_max_abs_actions']:.1e}" for i, p in rec["parity"].items()))
    else:
        M.run_eval(a.ckpt, a.zoo_root, a.out, a.splits, a.n_resets, a.workers, a.boot_draws, log=log)
        print((a.out / "summary.txt").read_text())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except F.T.ZooError as err:
        sys.exit(f"error: {err}")
