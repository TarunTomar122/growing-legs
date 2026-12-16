"""matched_prospective_v1: a bounded, training-only matched teacher pilot with epoch selection
fixed in advance and applied equally to every teacher.

Why: the three matched_repair_v1 rows were repaired post hoc (chosen because they failed), so
their pass is biased. Here the same epoch-selection rule (``repair_matched.rank_key`` on 32
selection resets disjoint from the acceptance and progress resets) is declared before any
training and applied to EVERY teacher of a fresh grid, with exactly one acceptance evaluation per
teacher, every outcome written (pass or fail), and no retries of failed lineages.

Fixed grid (16 train rows, nothing else): matched-v1 ant b00 and walker b00 x private profiles
8, 9, 10, 12 x PPO roots 0, 1. Profiles 3/7/11 are ``val_profile``, 4..7 are reserved for
matched_confirm_v1 and the adaptation test, roots >= 2 are ``val_root``; none of them can be
requested. Config is exactly ``matched.DEFAULT`` (shared public schedule, version, profile
generator); PPO budgets and options are the ``train_matched.py`` defaults.

Layout under the new root (default ``runs/matched_prospective_v1``):
  prospective_root.json                     marker: version, grid, config sha (no timestamps)
  staging/<lineage>/                        a row while it trains / evaluates (never read)
  matched-v1/<family>/b00/mNN/rN/           a COMPLETE row, moved here atomically at the end
  prospective_outcomes.json                 written by ``finalize``: all 16 rows, pass or fail
so ``check_matched_scale.py --out <root> --profiles 8,9,10,12 --roots 0,1`` works unchanged and
partial rows never appear in its tree.

This module is pure bookkeeping (no JAX, no simulation): grid validation, seeds, tags, the rank
rule, and file-level row verification used by ``scripts/train_matched_prospective.py finalize``
and by ``matched_pairs`` for prospective rows.
"""

from __future__ import annotations

import hashlib
import json
import numbers
import os
from pathlib import Path

import numpy as np

from . import matched as M
from .matched_pairs import FORBIDDEN_ROOT_PREFIXES, PROSPECTIVE_OUTCOMES, RESERVED_VALIDATION_PROFILES

VERSION = "matched_prospective_v1"
BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
PROFILES: tuple[int, ...] = (8, 9, 10, 12)
ROOTS: tuple[int, ...] = (0, 1)
SELECT_N = 32
NUM_EPOCHS = 10                     # train_matched default num_evals=11 -> 10 PPO epochs
TAG_PREFIX = "prospective_epoch_"
ROOT_MARKER = "prospective_root.json"
OUTCOMES_NAME = PROSPECTIVE_OUTCOMES
OUTCOMES_KIND = "matched_prospective_outcomes"
STAGING_DIR = "staging"
NAMESPACE = M.MATCHED_VERSION       # lineage directory prefix of this protocol's rows
RECORD_KEY = "prospective"          # run.json block written at completion
META_VERSION_KEY = "prospective_version"
LEDGER_TOKEN = "prospective"        # a separate ledger must carry this in its name
ROOT_KIND = "matched_prospective_root"
# finalize: keys that must not repeat across verified rows (init seeds are shared by a (body, root) here)
FINALIZE_DISTINCT = ("selection_seed", "selection_resets_sha", "policy_identity")
RANK_RULE = ("max (passes_gates[survival>=min_survival & track>=min_track], survival_frac, mean_track, "
             "task_return, epoch) over ALL epochs on the selection resets only; acceptance never consulted "
             "(repair_matched.rank_key)")
# files every complete row has (besides run.json, attempts.jsonl and selection/epoch_EE.pt)
ROW_FILES = ("program.json", "graph.json", "body.xml", "outcomes.json", "policy.pt", "policy_folded.pt",
             "rollout.npz", "speed_trace.npz", "selection.json", "selection_scores.npz", "attempts.jsonl")


class ProspectiveError(ValueError):
    """Fail-closed refusal (all problems listed)."""


def checkpoint_tag(epoch: int) -> str:
    return f"{TAG_PREFIX}{int(epoch):02d}"


def _is_int(x) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def selection_seed(lid: str, init_seed: int) -> int:
    """Fixed lineage-specific key of the selection resets; never a training / acceptance / progress key."""
    s = M._seed(VERSION, "selection", lid) % (2**31)
    base = init_seed % 2**31
    if s in {base, base + 1, base + 7}:
        raise ProspectiveError(f"{lid}: selection seed {s} collides with a training/acceptance/progress key")
    return s


def rank_key(row: dict) -> tuple:
    """Identical to ``scripts/repair_matched.rank_key`` (a test pins the equivalence)."""
    return (bool(row["passes_gates"]), row["survival_frac"], row["mean_track"], row["task_return"], row["epoch"])


def choose_epoch(rows: list[dict]) -> dict:
    if not rows:
        raise ProspectiveError("no epochs scored")
    return max(rows, key=rank_key)


# ---------------------------------------------------------------- grid

def grid_problems(bodies, profiles, roots, cfg: M.MatchedConfig = M.DEFAULT, full: bool = True) -> list[str]:
    """Everything wrong with a requested grid. ``full``: it must be exactly the fixed grid;
    otherwise (CPU smoke only) a non-empty subset of it."""
    bad = []
    if cfg.sha() != M.DEFAULT.sha():
        bad.append(f"matched config {cfg.sha()} != matched.DEFAULT {M.DEFAULT.sha()}")
    bodies = [(str(f), int(b)) for f, b in bodies]
    profiles, roots = [int(p) for p in profiles], [int(r) for r in roots]
    if len(set(bodies)) != len(bodies) or len(set(profiles)) != len(profiles) or len(set(roots)) != len(roots):
        bad.append("duplicate body, profile or root")
    for fb in bodies:
        if fb not in BODIES:
            bad.append(f"body {fb[0]}:{fb[1]} is not in the prospective grid {BODIES}")
    for p in profiles:
        if p in RESERVED_VALIDATION_PROFILES:
            bad.append(f"profile {p} is reserved for matched_confirm_v1 / adaptation (validation only)")
        elif p < 0 or M.split_of(p, 0, cfg) != "train":
            bad.append(f"profile {p} is {M.split_of(p, 0, cfg) if p >= 0 else 'invalid'} (validation only)")
        elif p not in PROFILES:
            bad.append(f"profile {p} is not in the prospective grid {PROFILES}")
    for r in roots:
        if r < 0 or r >= cfg.n_train_roots:
            bad.append(f"PPO root {r} is val_root (only roots < {cfg.n_train_roots} are train)")
        elif r not in ROOTS:
            bad.append(f"PPO root {r} is not in the prospective grid {ROOTS}")
    if not (bodies and profiles and roots):
        bad.append("empty grid")
    if full and (sorted(bodies) != sorted(BODIES) or sorted(profiles) != sorted(PROFILES)
                 or sorted(roots) != sorted(ROOTS)):
        bad.append(f"the prospective pilot is exactly {BODIES} x profiles {PROFILES} x roots {ROOTS} "
                   f"(subsets only with --smoke)")
    return bad


def plan_rows(bodies=BODIES, profiles=PROFILES, roots=ROOTS, cfg: M.MatchedConfig = M.DEFAULT,
              full: bool = True, manifest=None) -> list[dict]:
    """Planned rows with every key derived in advance (no file access except the zoo manifest)."""
    bad = grid_problems(bodies, profiles, roots, cfg, full)
    if manifest is not None:
        for f, b in bodies:
            try:
                M.check_train_body(f, b, manifest)
            except (ValueError, KeyError) as e:
                bad.append(str(e))
    if bad:
        raise ProspectiveError("prospective grid refused:\n  " + "\n  ".join(bad))
    rows = []
    for f, b in bodies:
        for p in profiles:
            for r in roots:
                lid = M.lineage_id(f, b, p, r, cfg)
                seed = M.init_seed(f, b, p, r, cfg)
                split = M.split_of(p, r, cfg)
                if split != "train":                    # unreachable after grid_problems
                    raise ProspectiveError(f"{lid} is {split}")
                rows.append({"lineage_id": lid, "family": f, "body": b, "profile": p, "root": r, "split": split,
                             "init_seed": seed, "selection_seed": selection_seed(lid, seed),
                             "acceptance_key": seed % 2**31 + 1, "progress_key": seed % 2**31 + 7})
    sels = [r["selection_seed"] for r in rows]
    if len(set(sels)) != len(sels):
        raise ProspectiveError("selection seeds are not distinct across rows")
    return rows


def refuse_root(path: str | Path) -> None:
    for p in {os.path.abspath(path), os.path.realpath(path)}:
        for part in Path(p).parts:
            if any(part.startswith(x) for x in FORBIDDEN_ROOT_PREFIXES):
                raise ProspectiveError(f"{path}: '{part}' is a validation-only confirmation root; never used here")


def marker(smoke: bool, cfg: M.MatchedConfig = M.DEFAULT) -> dict:
    """Deterministic root marker (both array tasks write identical bytes)."""
    return {"kind": ROOT_KIND, "version": VERSION, "matched_config_sha": cfg.sha(),
            "bodies": [list(x) for x in BODIES], "profiles": list(PROFILES), "roots": list(ROOTS),
            "select_n": SELECT_N, "rank_rule": RANK_RULE, "tag_prefix": TAG_PREFIX, "smoke": bool(smoke)}


def extra_meta(row: dict) -> dict:
    """Extra artifact / run metadata per row (none for this protocol)."""
    return {}


def outcomes_extra(rows: list[dict]) -> dict:
    """Extra top-level outcomes fields (none for this protocol)."""
    return {}


def next_command(a) -> str:
    return (f"uv run --no-sync python scripts/check_matched_scale.py --out {a.out} "
            f"--profiles {','.join(map(str, a.profiles))} --roots {','.join(map(str, a.roots))}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_file_hashes(d: Path) -> dict[str, str]:
    """sha256 of every regular file of a row directory except run.json (which records them)."""
    out = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_symlink():
            raise ProspectiveError(f"symlink in row {p}")
        if p.is_file() and p.name != "run.json":
            out[str(p.relative_to(d))] = sha256_file(p)
    return out


# ---------------------------------------------------------------- shared record checks

def _spec(spec):
    """The protocol module whose constants / keys apply (default: this one). ``matched_independent`` reuses
    the identical selection / acceptance rule with its own version, namespace, tags and seeds."""
    import sys

    return spec if spec is not None else sys.modules[__name__]


def selection_problems(sel: dict, pro: dict, lid: str, init_seed: int, ident: str, spec=None) -> list[str]:
    """selection.json vs the run.json prospective block, planned keys and the policy identity."""
    S = _spec(spec)
    bad = []
    E, n = pro.get("selected_epoch"), pro.get("num_epochs")
    if sel.get("version") != S.VERSION or sel.get("lineage_id") != lid:
        bad.append("selection.json version / lineage differ")
    if sel.get("selected_epoch") != E or sel.get("selected_policy_identity") != ident:
        bad.append("selection.json selected epoch / identity disagree with run.json / policy.pt")
    try:
        want_seed = S.selection_seed(lid, init_seed)
    except ProspectiveError as e:
        return bad + [str(e)]
    if not (sel.get("selection_seed") == pro.get("selection_seed") == want_seed):
        bad.append(f"selection seed {sel.get('selection_seed')!r}/{pro.get('selection_seed')!r} != planned {want_seed}")
    if sel.get("n_resets") != S.SELECT_N or pro.get("n_selection_resets") != S.SELECT_N:
        bad.append(f"selection resets != {S.SELECT_N}")
    eps = sel.get("epochs") or []
    if not _is_int(n) or len(eps) != n or [e.get("epoch") for e in eps] != list(range(1, n + 1)):
        bad.append(f"selection.json does not score every epoch 1..{n}")
    else:
        try:
            ch = choose_epoch(eps)
            if ch["epoch"] != E:
                bad.append(f"rank rule picks epoch {ch['epoch']}, recorded {E}")
            if ch.get("env_steps") != pro.get("selected_env_steps") or sel.get("selected_env_steps") != ch.get("env_steps"):
                bad.append("selected env steps disagree")
        except (KeyError, TypeError) as e:
            bad.append(f"selection epochs unreadable: {e!r}")
    ri = sel.get("reset_independence") or {}
    for k in ("acceptance", "progress"):
        if (ri.get(k) or {}).get("shared_reset_states") != 0:
            bad.append(f"selection resets not shown disjoint from the {k} resets")
    return bad


def tag_problems(pro: dict, art_meta: dict, ident: str, spec=None) -> list[str]:
    S = _spec(spec)
    E = pro.get("selected_epoch")
    if not (_is_int(E) and _is_int(pro.get("num_epochs")) and 1 <= E <= pro["num_epochs"]):
        return [f"selected epoch {E!r} not in 1..{pro.get('num_epochs')!r}"]
    bad = []
    want = S.checkpoint_tag(E)
    if not (art_meta.get("checkpoint_tag") == want == pro.get("checkpoint_tag")):
        bad.append(f"checkpoint tags disagree: policy {art_meta.get('checkpoint_tag')!r} "
                   f"record {pro.get('checkpoint_tag')!r} expected {want!r}")
    sm = art_meta.get("selection") or {}
    if sm.get("version") != S.VERSION or sm.get("selected_epoch") != E:
        bad.append("policy.pt selection metadata differs")
    if pro.get("selected_policy_identity") != ident:
        bad.append("prospective.selected_policy_identity != policy.pt")
    if art_meta.get("env_steps") != pro.get("selected_env_steps"):
        bad.append("policy.pt env_steps != prospective.selected_env_steps")
    if any(k in art_meta for k in ("repair", "repair_version")):
        bad.append("policy.pt carries repair metadata")
    return bad


# ---------------------------------------------------------------- full row verification (finalize)

def verify_row(out: Path, row: dict, expected_ppo: dict | None = None,
               cfg: M.MatchedConfig = M.DEFAULT, spec=None) -> tuple[list[str], dict]:
    """File-level provenance of one complete row (no simulation). Acceptance is NOT required:
    a verified rejected row is a valid 'fail' outcome. ``spec``: protocol module (default this one)."""
    from .schema import PolicyArtifact, RolloutBuffer

    S = _spec(spec)
    fam_hooks = getattr(S, "TASK_FAMILY", None)      # opt-in (matched_v3): another task family's config / program
    if fam_hooks is not None:
        cfg = fam_hooks.cfg
    lid, d = row["lineage_id"], Path(out) / row["lineage_id"]
    need = ("run.json",) + S.ROW_FILES
    absent = [f for f in need if not (d / f).is_file()]
    if absent:
        return [f"missing {absent}"], {}
    run = json.loads((d / "run.json").read_text())
    pro = run.get(S.RECORD_KEY) or {}
    bad = []
    if "repair" in run or "repair_version" in run:
        bad.append("run.json carries repair metadata")
    if pro.get("status") != "complete" or pro.get("version") != S.VERSION:
        return bad + [f"prospective record {pro.get('status')!r}/{pro.get('version')!r} (stale or partial)"], {}
    want = {k: row[k] for k in ("lineage_id", "split", "family", "body", "profile", "root")}
    bad += [f"run.{k}={run.get(k)!r} != {v!r}" for k, v in want.items() if run.get(k) != v]
    if json.dumps(run.get("matched_config"), sort_keys=True) != json.dumps(cfg.to_json(), sort_keys=True):
        bad.append("run.matched_config != matched.DEFAULT" if fam_hooks is None
                   else f"run.matched_config != the {fam_hooks.name} config")
    if expected_ppo is not None and json.dumps(run.get("ppo_config"), sort_keys=True) != \
            json.dumps(expected_ppo, sort_keys=True):
        bad.append("ppo_config != train_matched defaults")
    prog = json.loads((d / "program.json").read_text())
    from .matched_pairs import check_program_json

    if fam_hooks is None:
        bad += check_program_json(prog, row["family"], row["profile"], cfg)
    else:
        bad += fam_hooks.check_program_json(prog, row["family"], row["profile"])
    if run.get("program_id") != prog.get("program_id"):
        bad.append("run.program_id != program.json")

    art = PolicyArtifact.load(d / "policy.pt")
    ident = art.identity()
    am = art.meta or {}
    for k, v in {"lineage_id": lid, "split": row["split"], "program_id": prog.get("program_id")}.items():
        if am.get(k) != v:
            bad.append(f"policy.pt meta.{k}={am.get(k)!r} != {v!r}")
    if not (_is_int(am.get("init_seed")) and am["init_seed"] == row["init_seed"]):
        bad.append(f"policy.pt init_seed {am.get('init_seed')!r} != planned {row['init_seed']}")
    if run.get("policy_identity") != ident:
        bad.append("run.policy_identity != policy.pt")
    bad += tag_problems(pro, am, ident, spec)
    E = pro.get("selected_epoch")
    tag = am.get("checkpoint_tag")
    if PolicyArtifact.load(d / "policy_folded.pt").meta.get("checkpoint_tag") != tag:
        bad.append("policy_folded.pt tag differs")
    buf = RolloutBuffer.load(d / "rollout.npz")
    if buf.checkpoint_tag != tag or buf.policy_id != ident[:16] or buf.lineage_id != lid:
        bad.append("rollout.npz tag / policy id / lineage differ from policy.pt")
    sel = json.loads((d / "selection.json").read_text())
    bad += selection_problems(sel, pro, lid, row["init_seed"], ident, spec)
    if pro.get("training_env_steps_total") != (run.get("timing") or {}).get("env_steps"):
        bad.append("training_env_steps_total != timing.env_steps")
    n = pro.get("num_epochs")
    if _is_int(n):
        for e in range(1, n + 1):
            p = d / "selection" / f"epoch_{e:02d}.pt"
            if not p.is_file():
                bad.append(f"missing selection/{p.name}")
                continue
            eid = PolicyArtifact.load(p).identity()
            rec = next((x for x in sel.get("epochs", []) if x.get("epoch") == e), {})
            if rec.get("policy_identity") != eid:
                bad.append(f"selection/{p.name} identity != selection.json")
            if e == E and eid != ident:
                bad.append(f"selection/{p.name} (selected) identity != policy.pt")
        sc = np.load(d / "selection_scores.npz")
        if list(sc["epochs"]) != list(range(1, n + 1)) or sc["survived"].shape != (n, S.SELECT_N) \
                or int(sc["selection_seed"]) != pro.get("selection_seed"):
            bad.append("selection_scores.npz does not match the record")
        else:
            surv = sc["survived"].mean(1)
            if not np.allclose(surv, [x.get("survival_frac") for x in sel["epochs"]], atol=1e-9):
                bad.append("selection_scores.npz survival != selection.json")
    hashes = row_file_hashes(d)
    if hashes != pro.get("files_sha256"):
        diff = sorted(set(hashes.items()) ^ set((pro.get("files_sha256") or {}).items()))
        bad.append(f"files differ from the sha256 recorded at completion: {sorted({k for k, _ in diff})}")
    surv = ((run.get("outcomes") or {}).get("values") or {}).get("survival_frac")
    rec = {"accepted": run.get("accepted"), "survival": surv, "mean_track": run.get("mean_track"),
           "action_parity_ok": (run.get("parity") or {}).get("action_parity_ok"),
           "policy_identity": ident, "checkpoint_tag": tag, "selected_epoch": E,
           "selected_env_steps": pro.get("selected_env_steps"),
           "training_env_steps_total": pro.get("training_env_steps_total"), "num_epochs": n,
           "selection_seed": pro.get("selection_seed"), "selected_scores": pro.get("selected_scores"),
           "final_epoch_policy_identity": pro.get("final_epoch_policy_identity"),
           "selected_is_final_epoch": E == n,
           "selection_resets_sha": ((sel.get("reset_independence") or {}).get("acceptance") or {})
           .get("selection_resets_sha"),
           "epoch_scores": [{k: x.get(k) for k in ("epoch", "env_steps", "passes_gates", "survival_frac",
                                                   "mean_track", "task_return")} for x in sel.get("epochs", [])],
           "attempt": pro.get("attempt"), "batch_id": run.get("batch_id"), "slurm_job": run.get("slurm_job"),
           "host": run.get("host"), "device_kind": run.get("device_kind"),
           "files_sha256": dict(hashes, **{"run.json": sha256_file(d / "run.json")})}
    return bad, rec


__all__ = ["BODIES", "NUM_EPOCHS", "OUTCOMES_KIND", "OUTCOMES_NAME", "PROFILES", "ROOTS", "ROOT_MARKER",
           "RANK_RULE", "SELECT_N", "STAGING_DIR", "TAG_PREFIX", "VERSION", "ProspectiveError", "checkpoint_tag",
           "choose_epoch", "grid_problems", "marker", "plan_rows", "rank_key", "refuse_root", "row_file_hashes",
           "selection_problems", "selection_seed", "sha256_file", "tag_problems", "verify_row"]
