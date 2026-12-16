"""matched_independent_v1: a TRAIN-ONLY addition of genuinely new, independent PPO solutions to the fixed
28-row matched-v1 training experiment, a fixed reproducibility gate, and (only after a passed gate) an
independent-weighted Gram ridge readout bound to the frozen conditioned decoders d35bf7fa.

Why
---
Copies of existing teachers (replica_factory, dbd03c2: 54/56 pilot and 236/252 expansion copies passed) did not
move both-new Ant identity off chance: a copy inherits its teacher's PPO solution. This adds new PPO runs of
the same seven training behaviours, each from its own initialization, so a weights-only readout sees more
than two independent weight realizations per behaviour.

Grid (fixed in advance; nothing else can be requested)
------------------------------------------------------
Ant b00 and Walker b00 x the seven training profiles 0, 1, 2, 8, 9, 10, 12 x two NEW independent roots = 28
rows, in a separate namespace ``matched-independent-v1/<family>/b00/mNN/rN`` (r0, r1 of THIS namespace; never a
matched-v1 root, never a relabelled validation row). Profiles 3/7/11 (val_profile) and 4..7 (reserved for
matched_confirm_v1 / adaptation) are refused.

Identical task: ``matched.DEFAULT`` everywhere (public program, phase clock, push, private curves, knots,
matched-v1 task generation, config sha, body identities). The ONLY difference is the PPO init seed:
``matched.init_seed(f, b, p, r, SEED_CFG)`` with ``SEED_CFG = replace(matched.DEFAULT, seed_scope="lineage")``
used for seed derivation only (it never builds a program, profile or config record). Every planned key (init
seed mod 2^31, acceptance key +1, progress key +7, selection seed) is checked distinct across the 28 rows and
disjoint from every legacy key: zoo manifest PPO seeds, matched-v1 body_root seeds (ant/walker, bodies 0..7,
roots 0..63) with their +1/+7 keys, and the matched_prospective_v1 / matched_repair_v1 selection seeds.

Training (scripts/train_matched_independent.py train; reuses train_matched_prospective.cmd_train unchanged)
-------------------------------------------------------------------------------------------------------------
Same PPO budget / config / run options as train_matched_prospective (train_matched defaults: Ant 20M, Walker
30M env steps, 10 epochs), the same fixed rank rule (``repair_matched.rank_key``) over ALL 10 epochs on 32
selection resets drawn from this protocol's own lineage-specific selection seeds (shown disjoint from the
acceptance and progress resets), exactly ONE acceptance evaluation of the selected params, every row written
pass or fail, no retry: a crash before export resumes; a started export finalizes as a failure. Teachers,
residual heads, replicas or any existing weights are never read for training. Rows train in ``staging/`` and
move atomically into the namespace; ``finalize`` writes ``independent_outcomes.json`` (all 28 rows).

Reproducibility gate (``check``; behaviour only, never reward)
-------------------------------------------------------------
Rows are loaded and scored by the UNCHANGED strict checker (``check_matched_scale.load_row`` with this
namespace's lineage id and planned seed, ``check_rows``): coverage of the shared first 8 s, metadata and
identity binding, duplicates, acceptance + action parity (survival / track gates), live cover, collapse
(gain) and positive self-correlation with the intended profile, on the same 55 eligible 0.1 s bins. A row is
additionally invalid unless ``finalize`` recorded it ``pass`` with matching file hashes. Every one of the 28
rows is listed with its reasons; missing rows fail; nothing is imputed, replaced or dropped.

Gate (``GateConfig``; fixed before any result):
  * per body: >= 12/14 valid rows and every (body, profile) covered by >= 1 valid root;
  * per body: >= 5 complete two-root profiles;
  * within body, on the complete profiles: same-profile margin >= 0.3 and exact whole-profile permutation
    p <= 0.05 (statistic = mean corr(root 0 profile i, root 1 profile pi(i)));
  * cross body, on every covered profile, root-averaged over that body's valid roots: margin >= 0.3, p <= 0.05.

Readout (``retrieval`` and ``fit``; CPU, weights only, only after FIT_ALLOWED)
-----------------------------------------------------------------------------
* Pre-fit, training-only retrieval: the FROZEN original 09e5e61 Gram readout (pinned file hash, unaugmented,
  28 original lineages) encodes every eligible new row; top-1 vs the seven ORIGINAL centroids.
* Fit: the ``weight_ridge`` Gram feature (W1^T W1 in the frozen nominal port order) and affine ridge with the
  same lambda rule, weighted (``replica_factory.fit_ridge_weighted``): per profile the total weight is its 2
  original rows (the 09e5e61 data scale against lambda); the original teachers share 1/2 of it and the valid new
  rows 1/2 (originals 1 each if a profile had no valid new row; zero new rows = exactly the 09e5e61 fit). Targets: the frozen
  centroids of the ORIGINAL 28 only. Replicas are never combined with these rows.
* Binding: the encoder file pins the gate / outcomes / original-readout hashes and every new row's file hash
  and identities; ``weight_ridge.verify_ridge_bundle`` adds every new identity (policy, clean, folded) to the
  evaluated-row exclusion set. Evaluation uses the existing ``--ridge-encoder`` opt-in (user-run).

Nothing here reads validation, confirmation or test data; ``matched_confirm*`` roots are refused.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import matched as M
from . import matched_prospective as MPV
from .matched_pairs import RESERVED_VALIDATION_PROFILES

VERSION = "matched_independent_v1"
NAMESPACE = "matched-independent-v1"
BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
PROFILES: tuple[int, ...] = (0, 1, 2, 8, 9, 10, 12)
ROOTS: tuple[int, ...] = (0, 1)
SELECT_N = MPV.SELECT_N
NUM_EPOCHS = MPV.NUM_EPOCHS
RANK_RULE = MPV.RANK_RULE
TAG_PREFIX = "independent_epoch_"
ROOT_MARKER = "independent_root.json"
OUTCOMES_NAME = "independent_outcomes.json"
OUTCOMES_KIND = "matched_independent_outcomes"
GATE_NAME = "independent_gate.json"
GATE_KIND = "matched_independent_gate"
STAGING_DIR = "staging"
RECORD_KEY = "independent"
META_VERSION_KEY = "independent_version"
LEDGER_TOKEN = "independent"
ROOT_KIND = "matched_independent_root"
ROW_FILES = MPV.ROW_FILES
FINALIZE_DISTINCT = ("init_seed",) + MPV.FINALIZE_DISTINCT     # every row has its own PPO init seed
SEED_CFG = replace(M.DEFAULT, seed_scope="lineage")     # seed derivation ONLY
# roots of the original reserved / training cohorts: never an output root of this protocol
ORIGINAL_ROOT_NAMES = ("matched_prospective_v1", "matched_repair_v1", "matched", "curated", "matched-v1")
LEGACY_BODIES = range(8)
LEGACY_ROOTS = range(64)
SMOKE_BANNER = "SMOKE: format / plumbing check only, not evidence (reduced PPO budget or partial grid)"
EXPECTED_ELIGIBLE_BINS = 55
FIT_PROFILES = PROFILES                 # profiles with original centroids (readout targets)
READOUT_KEY = RECORD_KEY                # encoder-record / sidecar key read by weight_ridge.verify_ridge_bundle
READOUT_VARIANT = "independent_gram"

choose_epoch = MPV.choose_epoch
rank_key = MPV.rank_key
row_file_hashes = MPV.row_file_hashes
sha256_file = MPV.sha256_file


class IndependentError(MPV.ProspectiveError):
    """Fail-closed refusal (all problems listed)."""


def _spec(spec):
    """The protocol whose constants / ids / seeds apply (default: this module). ``matched_scale_v2`` passes its
    own spec object; every v1 path (``spec=None``) is unchanged."""
    import sys

    return spec if spec is not None else sys.modules[__name__]


# ====================================================================== ids, seeds

def lineage_id(family: str, body: int, profile: int, root: int) -> str:
    return f"{NAMESPACE}/{family}/b{int(body):02d}/m{int(profile):02d}/r{int(root)}"


def init_seed(family: str, body: int, profile: int, root: int) -> int:
    return M.init_seed(family, body, profile, root, SEED_CFG)


def checkpoint_tag(epoch: int) -> str:
    return f"{TAG_PREFIX}{int(epoch):02d}"


def selection_seed(lid: str, init_seed_: int, spec=None) -> int:
    s = M._seed(_spec(spec).VERSION, "selection", lid) % (2**31)
    base = init_seed_ % 2**31
    if s in {base, base + 1, base + 7}:
        raise IndependentError(f"{lid}: selection seed {s} collides with a training/acceptance/progress key")
    return s


def legacy_keys(manifest=None) -> dict[int, str]:
    """{key mod 2^31: origin} of every legacy PPO / reset key this protocol must not reuse."""
    out: dict[int, str] = {}

    def add(k: int, why: str):
        out.setdefault(int(k) % 2**31, why)

    for f in ("ant", "walker"):
        for b in LEGACY_BODIES:
            for r in LEGACY_ROOTS:
                s = M.init_seed(f, b, 0, r, M.DEFAULT) % 2**31        # body_root scope: profile-free
                add(s, f"matched-v1 body_root init {f}/b{b:02d}/r{r}")
                add(s + 1, f"matched-v1 acceptance key {f}/b{b:02d}/r{r}")
                add(s + 7, f"matched-v1 progress key {f}/b{b:02d}/r{r}")
        for p in range(16):
            for r in range(4):
                lid = M.lineage_id(f, 0, p, r)
                add(M._seed(MPV.VERSION, "selection", lid), f"matched_prospective_v1 selection {lid}")
                add(M._seed("matched_repair_v1", "selection", lid), f"matched_repair_v1 selection {lid}")
    if manifest is not None:
        for lid in manifest.lineages():
            s = manifest.init_seed(lid) % 2**31
            add(s, f"zoo init {lid}")
            add(s + 1, f"zoo key+1 {lid}")
            add(s + 7, f"zoo key+7 {lid}")
    return out


def key_problems(rows: list[dict], legacy: dict[int, str]) -> list[str]:
    """Every planned key distinct across rows (and roles) and disjoint from the legacy keys."""
    bad, seen = [], {}
    for r in rows:
        for role in ("init_seed", "acceptance_key", "progress_key", "selection_seed"):
            k = int(r[role]) % 2**31
            if k in legacy:
                bad.append(f"{r['lineage_id']} {role} {k} == legacy {legacy[k]}")
            if k in seen:
                bad.append(f"{r['lineage_id']} {role} {k} == {seen[k]}")
            seen[k] = f"{r['lineage_id']} {role}"
    return bad


# ====================================================================== grid / plan

def grid_problems(bodies, profiles, roots, cfg: M.MatchedConfig = M.DEFAULT, full: bool = True,
                  spec=None) -> list[str]:
    S = _spec(spec)
    BODIES, PROFILES, ROOTS = S.BODIES, S.PROFILES, S.ROOTS
    bad = []
    if cfg.sha() != M.DEFAULT.sha():
        bad.append(f"matched config {cfg.sha()} != matched.DEFAULT {M.DEFAULT.sha()}")
    bodies = [(str(f), int(b)) for f, b in bodies]
    profiles, roots = [int(p) for p in profiles], [int(r) for r in roots]
    if len(set(bodies)) != len(bodies) or len(set(profiles)) != len(profiles) or len(set(roots)) != len(roots):
        bad.append("duplicate body, profile or root")
    for fb in bodies:
        if fb not in BODIES:
            bad.append(f"body {fb[0]}:{fb[1]} is not in the independent grid {BODIES}")
    for p in profiles:
        if p in RESERVED_VALIDATION_PROFILES:
            bad.append(f"profile {p} is reserved for matched_confirm_v1 / adaptation (validation only)")
        elif p < 0 or M.split_of(p, 0, cfg) != "train":
            bad.append(f"profile {p} is {M.split_of(p, 0, cfg) if p >= 0 else 'invalid'} (validation only)")
        elif p not in PROFILES:
            bad.append(f"profile {p} is not in the independent grid {PROFILES}")
    for r in roots:
        if r not in ROOTS:
            bad.append(f"independent root {r} is not in the grid {ROOTS}")
    if not (bodies and profiles and roots):
        bad.append("empty grid")
    if full and (sorted(bodies) != sorted(BODIES) or sorted(profiles) != sorted(PROFILES)
                 or sorted(roots) != sorted(ROOTS)):
        bad.append(f"the independent addition is exactly {BODIES} x profiles {PROFILES} x roots {ROOTS} "
                   f"(subsets only with --smoke)")
    return bad


def plan_rows(bodies=BODIES, profiles=PROFILES, roots=ROOTS, cfg: M.MatchedConfig = M.DEFAULT,
              full: bool = True, manifest=None, spec=None) -> list[dict]:
    """Planned rows with every key derived in advance; the WHOLE fixed grid's keys are always checked."""
    S = _spec(spec)
    bad = grid_problems(bodies, profiles, roots, cfg, full, spec=spec)
    if manifest is not None:
        for f, b in bodies:
            try:
                M.check_train_body(f, b, manifest)
            except (ValueError, KeyError) as e:
                bad.append(str(e))
    if bad:
        raise IndependentError("independent grid refused:\n  " + "\n  ".join(bad))

    def mk(f, b, p, r):
        lid, seed = S.lineage_id(f, b, p, r), S.init_seed(f, b, p, r)
        return {"lineage_id": lid, "family": f, "body": b, "profile": p, "root": r, "split": "train",
                "init_seed": seed, "selection_seed": S.selection_seed(lid, seed),
                "acceptance_key": seed % 2**31 + 1, "progress_key": seed % 2**31 + 7}

    full_rows = [mk(f, b, p, r) for f, b in S.BODIES for p in S.PROFILES for r in S.ROOTS]
    kb = key_problems(full_rows, S.legacy_keys(manifest))
    if kb:
        raise IndependentError("planned keys collide:\n  " + "\n  ".join(kb))
    want = {(str(f), int(b), int(p), int(r)) for f, b in bodies for p in profiles for r in roots}
    return [x for x in full_rows if (x["family"], x["body"], x["profile"], x["root"]) in want]


def refuse_root(path: str | Path, spec=None) -> None:
    import os

    MPV.refuse_root(path)
    for p in {os.path.abspath(path), os.path.realpath(path)}:
        for part in Path(p).parts:
            if part in _spec(spec).ORIGINAL_ROOT_NAMES:
                raise IndependentError(f"{path}: '{part}' is an original training / reserved cohort root; the "
                                       f"independent addition writes only to its own root")


def marker(smoke: bool, cfg: M.MatchedConfig = M.DEFAULT) -> dict:
    return {"kind": ROOT_KIND, "version": VERSION, "namespace": NAMESPACE, "matched_config_sha": cfg.sha(),
            "seed_scope": SEED_CFG.seed_scope, "seed_config_sha": SEED_CFG.sha(),
            "bodies": [list(x) for x in BODIES], "profiles": list(PROFILES), "roots": list(ROOTS),
            "select_n": SELECT_N, "rank_rule": RANK_RULE, "tag_prefix": TAG_PREFIX, "smoke": bool(smoke)}


def extra_meta(row: dict) -> dict:
    return {"independent": {"namespace": NAMESPACE, "seed_scope": SEED_CFG.seed_scope,
                            "seed_rule": "matched.init_seed(f, b, p, r, replace(DEFAULT, seed_scope='lineage'))"}}


def outcomes_extra(rows: list[dict]) -> dict:
    return {"namespace": NAMESPACE, "seed_scope": SEED_CFG.seed_scope,
            "init_seeds": {r["lineage_id"]: r["init_seed"] for r in rows},
            "keys_checked": "distinct across the 28 planned rows and disjoint from legacy keys (plan_rows)"}


def gate_extra(a) -> dict:
    """Extra top-level gate-report fields (none for v1)."""
    return {}


def next_command(a) -> str:
    return (f"uv run --no-sync python scripts/train_matched_independent.py check --out {a.out}"
            + (" --smoke" if a.smoke else ""))


# ====================================================================== gate statistics (pure)

@dataclass(frozen=True)
class GateConfig:
    min_valid_per_body: int = 12          # of 14
    min_complete_profiles: int = 5        # two-root profiles per body
    min_margin: float = 0.3               # within-body and cross-body
    alpha: float = 0.05
    max_profiles_exact: int = 9


def corr_overlap(a: np.ndarray, b: np.ndarray, min_n: int) -> float:
    """Identical to ``check_matched_scale._corr_overlap`` (a test pins it)."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < max(min_n, 3):
        return float("nan")
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-12 else float("nan")


def exact_perm_test(S: np.ndarray, max_k: int) -> dict:
    """Identical to ``check_matched_scale.exact_perm_test`` (a test pins it)."""
    k = S.shape[0]
    if k < 2 or k > max_k:
        return {"ok": False, "reason": f"{k} units (need 2..{max_k} for exact enumeration)"}
    if not np.isfinite(S).all():
        return {"ok": False, "reason": "a required comparison lacks live overlap"}
    stats = np.array([S[np.arange(k), list(pi)].mean() for pi in itertools.permutations(range(k))])
    obs = float(np.trace(S) / k)
    p = float(np.sum(stats >= obs - 1e-12) / len(stats))
    return {"ok": True, "n_units": k, "n_permutations": int(len(stats)), "identity_stat": obs,
            "shuffle_mean": float(stats.mean()), "margin": obs - float(stats.mean()), "p_one_sided": p,
            "min_attainable_p": 1.0 / len(stats), "matrix": S.round(6).tolist()}


def gate_stats(curves: dict, families: list[str], profiles: list[int], roots: list[int], min_n: int,
               n_planned_rows: int, g: GateConfig = GateConfig()) -> dict:
    """``curves[(family, profile, root)]`` = response of a VALID row only (absent = not valid). Fixed rule."""
    if len(families) != 2 or len(roots) != 2:
        raise IndependentError("the gate is defined for two bodies x two independent roots")
    return gate_core(curves, families, profiles, roots, min_n, n_planned_rows, min_valid=g.min_valid_per_body,
                     min_covered=len(profiles), min_units=g.min_complete_profiles, unit_min_roots=len(roots),
                     root_pairs=[tuple(roots)], min_margin=g.min_margin, alpha=g.alpha,
                     perm_test=lambda S: exact_perm_test(S, g.max_profiles_exact), gate_config=asdict(g))


def gate_core(curves: dict, families: list[str], profiles: list[int], roots: list[int], min_n: int,
              n_planned_rows: int, *, min_valid: int, min_covered: int, min_units: int, unit_min_roots: int,
              root_pairs: list[tuple[int, int]], min_margin: float, alpha: float, perm_test, gate_config: dict,
              unit_rule: str | None = None) -> dict:
    """The shared fixed gate (v1 ``gate_stats``; ``matched_scale_v2`` with more roots). Per body: valid rows,
    covered profiles (>= 1 valid root), units = profiles with >= ``unit_min_roots`` valid roots; within body on the
    units, S[i, j] = mean over the ordered ``root_pairs`` (ra, rb) present for both of corr(i at ra, j at rb);
    cross body on the profiles covered on both bodies, root-averaged over the valid roots (NaN propagates)."""
    complete_rule = unit_min_roots >= len(roots) if unit_rule is None else unit_rule == "complete"
    unit_gate = "complete_profiles" if complete_rule else "multi_root_profiles"
    gates, per = {}, {}
    for f in families:
        valid = sorted((p, r) for (ff, p, r) in curves if ff == f)
        covered = [p for p in profiles if any((f, p, r) in curves for r in roots)]
        complete = [p for p in profiles if all((f, p, r) in curves for r in roots)]
        units = complete if complete_rule else [p for p in profiles
                                                if sum((f, p, r) in curves for r in roots) >= unit_min_roots]
        k = len(units)
        if k >= 2:
            def sim(pi, pj):
                v = [corr_overlap(curves[(f, pi, ra)], curves[(f, pj, rb)], min_n) for ra, rb in root_pairs
                     if (f, pi, ra) in curves and (f, pj, rb) in curves]
                return (v[0] if len(v) == 1 else float(np.mean(v))) if v else float("nan")
            S = np.array([[sim(pi, pj) for pj in units] for pi in units])
            within = perm_test(S)
        else:
            within = {"ok": False, "reason": f"{k} complete two-root profiles" if complete_rule
                      else f"{k} profiles with >= {unit_min_roots} valid roots"}
        within["profiles"] = units
        per[f] = {"valid": len(valid), "planned": len(profiles) * len(roots), "valid_rows": [list(x) for x in valid],
                  "covered_profiles": covered, "uncovered_profiles": [p for p in profiles if p not in covered],
                  "complete_profiles": complete, "within_body": within}
        if not complete_rule:
            per[f]["multi_root_profiles"] = units
            per[f]["valid_roots_per_profile"] = {str(p): [r for r in roots if (f, p, r) in curves] for p in profiles}
        gates[f"valid:{f}"] = len(valid) >= min_valid
        gates[f"coverage:{f}"] = len(covered) >= min_covered
        gates[f"{unit_gate}:{f}"] = k >= min_units
        gates[f"within_body:{f}"] = bool(within.get("ok") and within["margin"] >= min_margin
                                         and within["p_one_sided"] <= alpha)
    fa, fb = families
    both = [p for p in profiles if p in per[fa]["covered_profiles"] and p in per[fb]["covered_profiles"]]
    avg = {(f, p): np.mean(np.stack([curves[(f, p, r)] for r in roots if (f, p, r) in curves]), 0)
           for f in families for p in both}         # NaN propagates: bins live in every averaged root
    if len(both) >= 2:
        S = np.array([[corr_overlap(avg[(fa, pi)], avg[(fb, pj)], min_n) for pj in both] for pi in both])
        cross = perm_test(S)
    else:
        cross = {"ok": False, "reason": f"{len(both)} profiles covered on both bodies"}
    cross["profiles"] = both
    cross["roots_averaged"] = {f"{f}/m{p:02d}": [r for r in roots if (f, p, r) in curves] for f in families
                               for p in both}
    gates["cross_body"] = bool(cross.get("ok") and cross["margin"] >= min_margin and cross["p_one_sided"] <= alpha)
    gates["all_planned_rows_accounted"] = n_planned_rows == len(families) * len(profiles) * len(roots)
    failed = [k for k, v in gates.items() if not v]
    return {"decision": "FIT_ALLOWED" if not failed else "DO_NOT_FIT", "failed_gates": failed, "gates": gates,
            "per_body": per, "cross_body": cross, "gate_config": gate_config,
            "statistical_unit": "whole profile (reset trials averaged, never counted); exact permutations"}


# ====================================================================== readout (CPU, weights only)

def verify_gate(root: Path, expect_gate_sha256: str, allow_smoke: bool = False, spec=None) -> dict:
    S = _spec(spec)
    root = Path(root)
    p = root / S.GATE_NAME
    if not p.is_file():
        raise IndependentError(f"no {S.GATE_NAME} under {root}")
    if sha256_file(p) != expect_gate_sha256:
        raise IndependentError(f"{S.GATE_NAME} sha256 != expected {expect_gate_sha256}")
    gate = json.loads(p.read_text())
    if gate.get("kind") != S.GATE_KIND or gate.get("version") != S.VERSION or gate.get("namespace") != S.NAMESPACE:
        raise IndependentError(f"not a {S.VERSION} gate report")
    if gate.get("smoke") and not allow_smoke:
        raise IndependentError("smoke gate (format check only); refused")
    if gate.get("decision") != "FIT_ALLOWED":
        raise IndependentError(f"gate decision {gate.get('decision')!r}: no fit (failed {gate.get('failed_gates')})")
    if sha256_file(root / S.OUTCOMES_NAME) != gate.get("outcomes_sha256"):
        raise IndependentError(f"{S.OUTCOMES_NAME} changed since the gate")
    elig = [t["lineage_id"] for t in gate["teachers"] if t["status"] == "ok"]
    if elig != gate.get("eligible") or len(gate["teachers"]) != len(S.BODIES) * len(S.PROFILES) * len(S.ROOTS):
        raise IndependentError("gate eligible list / planned rows inconsistent")
    return gate


def load_new_rows(root: Path, gate: dict, graphs: dict, orig_ids: dict[str, str], spec=None,
                  outcomes_path=None) -> tuple[dict, dict]:
    """(clean artifacts, source records) of the eligible new rows, every file hash pinned by the gate.
    ``outcomes_path`` (opt-in, PARTIAL reads): outcomes outside the root; default ``<root>/<OUTCOMES_NAME>``."""
    from .adapt import clean_artifact
    from .schema import PolicyArtifact

    S = _spec(spec)
    arts, recs, bad = {}, {}, []
    out = json.loads((Path(root) / S.OUTCOMES_NAME if outcomes_path is None else Path(outcomes_path)).read_text())
    by = {x["lineage_id"]: x for x in out["rows"]}
    for t in gate["teachers"]:
        if t["status"] != "ok":
            continue
        lid = t["lineage_id"]
        _, f, b, p, r = M.parse_lineage(lid)
        d = Path(root) / lid
        o = by.get(lid) or {}
        fh = o.get("files_sha256") or {}
        h = {k: sha256_file(d / k) for k in ("policy.pt", "policy_folded.pt", "run.json")}
        if o.get("outcome") != "pass" or any(h[k] != fh.get(k) for k in h) or h["policy.pt"] != t.get("policy_sha256"):
            bad.append(f"{lid}: files differ from the outcomes / gate pins")
            continue
        art = PolicyArtifact.load(d / "policy.pt")
        fold = PolicyArtifact.load(d / "policy_folded.pt")
        am = art.meta or {}
        want_split = getattr(S, "ROW_SPLIT", "train")       # opt-in (matched_v3_scale.V3ValSpec): val_profile rows
        if lid != S.lineage_id(f, b, p, r) or art.identity() != t.get("policy_identity") or am.get("lineage_id") != lid \
                or am.get("init_seed") != S.init_seed(f, b, p, r) or am.get("split") != want_split:
            bad.append(f"{lid}: identity / lineage / seed binding failed")
            continue
        clean = clean_artifact(art)
        if clean.graph.identity() != graphs[f]["graph_identity"]:
            bad.append(f"{lid}: graph != the frozen {f} graph")
            continue
        ids = {"policy_identity": art.identity(), "clean_identity": clean.identity(),
               "folded_identity": fold.identity(), "folded_clean_identity": clean_artifact(fold).identity()}
        hit = sorted({orig_ids[x] for x in ids.values() if x in orig_ids})
        if hit:
            bad.append(f"{lid}: identity equals original training source(s) {hit}")
            continue
        arts[lid] = clean
        recs[lid] = dict(ids, family=f, body=b, profile=p, root=r, policy_sha256=h["policy.pt"],
                         policy_folded_sha256=h["policy_folded.pt"], run_sha256=h["run.json"],
                         init_seed=S.init_seed(f, b, p, r))
    if bad:
        raise IndependentError("new rows refused:\n  " + "\n  ".join(bad))
    if sorted(arts) != sorted(gate["eligible"]):
        raise IndependentError("loaded new rows != gate eligible rows")
    return arts, recs


def profile_weights(orig: list[str], new: list[str]) -> dict[str, float]:
    """Per profile the total weight equals its number of original rows (2), as in the unit-weight 09e5e61 fit, so
    the data term keeps the same scale against lambda: originals share 1/2 of it and the valid new rows 1/2
    (originals keep weight 1 each if a profile has no valid new row; no new rows = exactly the 09e5e61 fit)."""
    out = {}
    profiles = sorted({M.parse_lineage(l)[3] for l in orig})
    for p in profiles:
        o = [l for l in orig if M.parse_lineage(l)[3] == p]
        n = [l for l in new if M.parse_lineage(l)[3] == p]
        tot = float(len(o))
        for l in o:
            out[l] = (0.5 if n else 1.0) * tot / len(o)
        for l in n:
            out[l] = 0.5 * tot / len(n)
    extra = [l for l in new if M.parse_lineage(l)[3] not in profiles]
    if extra:
        raise IndependentError(f"new rows of profiles outside the original training set: {extra}")
    return out


def _orig_identity_map(inp) -> dict[str, str]:
    ids = {}
    for r in inp.rows:
        ids[r.policy_identity] = r.lineage_id
        ids[inp.arts[r.lineage_id].identity()] = r.lineage_id
    return ids


def load_original_readout(path, expect_sha256: str, inp, cents: dict, allow_smoke: bool = False, spec=None):
    """The frozen, unaugmented 09e5e61 Gram readout (pinned file + sidecar), bound to the same bundle and the
    centroids of the ORIGINAL 28."""
    from . import matched_closed_loop as CL
    from . import weight_ridge as WR

    key = _spec(spec).READOUT_KEY
    path = Path(path)
    if CL.sha256_file(path) != expect_sha256:
        raise IndependentError(f"original readout sha256 != expected {expect_sha256}")
    side, side_sha = WR.read_sidecar(path)
    enc, rec = WR.load_encoder_file(path)
    lids = sorted(r.lineage_id for r in inp.rows)
    prof = sorted(cents)
    ok = (side.get("encoder_sha256") == expect_sha256 and rec.get("arm") == "gram" and side.get("arm") == "gram"
          and rec.get("replica") is None and rec.get(key) is None and side.get("replica") is None
          and side.get(key) is None and sorted(rec.get("train_lineages") or []) == lids
          and rec.get("base_bundle_sha256") == inp.bundle["bundle_sha256"]
          and (rec.get("targets") or {}).get("centroid_sha256") == WR.arr_sha(*[cents[p] for p in prof])
          and (allow_smoke or rec.get("smoke") is False))
    if not ok:
        raise IndependentError("original readout is not the unaugmented 28-row Gram readout of this bundle / "
                               "these centroids (or is smoke)")
    return enc, rec, {"encoder_sha256": expect_sha256, "sidecar_sha256": side_sha, "path": str(path.resolve())}


def prefit_retrieval(enc, arts: dict, recs: dict, gate: dict, C7: np.ndarray, profiles: list[int],
                     spec=None) -> dict:
    """Training-only: frozen original readout on every eligible new row; top-1 vs the 7 original centroids."""
    from . import weight_ridge as WR

    S = _spec(spec)
    out = {}
    for f, _ in S.BODIES:
        per, U = {}, {}
        for lid in sorted(l for l in arts if recs[l]["family"] == f):
            u = enc.encode_u(arts[lid], arts[lid].graph)
            U[lid] = u
            ip = C7 @ u
            cs = np.array([WR._cos(u, c) for c in C7])
            p = recs[lid]["profile"]
            per[lid] = {"profile": p, "top1_inner_product": profiles[int(np.argmax(ip))],
                        "top1_cosine": profiles[int(np.argmax(cs))], "hit_ip": profiles[int(np.argmax(ip))] == p,
                        "hit_cosine": profiles[int(np.argmax(cs))] == p}
        excluded = {t["lineage_id"]: t["status"] for t in gate["teachers"]
                    if t["status"] != "ok" and M.parse_lineage(t["lineage_id"])[1] == f
                    and M.parse_lineage(t["lineage_id"])[3] in profiles}
        by_root = {}
        for r in S.ROOTS:
            ls = [S.lineage_id(f, 0, p, r) for p in profiles]
            if all(l in U for l in ls):
                by_root[f"root{r}"] = WR.retrieval(np.stack([U[l] for l in ls]), C7)
            else:
                by_root[f"root{r}"] = {"complete": False, "missing": [l for l in ls if l not in U]}
        out[f] = {"hits_inner_product": int(sum(v["hit_ip"] for v in per.values())),
                  "hits_cosine": int(sum(v["hit_cosine"] for v in per.values())), "scored": len(per),
                  "planned": len(S.FIT_PROFILES) * len(S.ROOTS), "chance_per_row": 1.0 / len(profiles),
                  "excluded_not_valid": excluded, "per": per, "whole_root_assignment": by_root}
    return {"label": "TRAINING-ONLY: new independent training rows through the frozen original readout; not "
                     "validation", "per_body": out}


def fit_independent(inp, root: Path, expect_gate_sha256: str, original_readout, expect_original_readout_sha256: str,
                    out: Path, allow_smoke: bool = False, retrieval_only: bool = False, log=print, spec=None) -> dict:
    """Pre-fit retrieval (always, written first) and, unless ``retrieval_only``, the independent-weighted Gram
    readout in ``weight_ridge`` format bound to the ORIGINAL bundle actors. ``spec`` (``matched_scale_v2``): its
    gate / rows; only rows of ``spec.FIT_PROFILES`` (the profiles with original centroids) enter the readout."""
    from . import matched_closed_loop as CL
    from . import replica_factory as RF
    from . import weight_ridge as WR
    from .schema import atomic_write_json

    S = _spec(spec)
    out = Path(out)
    for name in ("prefit_retrieval.json", "fit_report.json"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists; outputs are write-once")
    if inp.smoke and not allow_smoke:
        raise IndependentError("smoke training inputs need --smoke")
    t0 = time.time()
    gate = verify_gate(root, expect_gate_sha256, allow_smoke, spec=spec)
    gate_sha = expect_gate_sha256
    arts, recs = load_new_rows(root, gate, inp.graphs, _orig_identity_map(inp), spec=spec)
    not_fit = sorted(l for l in arts if recs[l]["profile"] not in S.FIT_PROFILES)   # v1: none
    arts = {l: a for l, a in arts.items() if l not in not_fit}
    lids = sorted(r.lineage_id for r in inp.rows)
    profiles = sorted({WR.profile_of(l) for l in lids})
    if profiles != sorted(S.FIT_PROFILES):
        raise IndependentError(f"original training profiles {profiles} != {sorted(S.FIT_PROFILES)}")
    cents = WR.centroid_targets(inp.U, profiles)           # ORIGINAL 28 only
    C7 = np.stack([cents[p] for p in profiles])
    enc0, rec0, ro = load_original_readout(original_readout, expect_original_readout_sha256, inp, cents, allow_smoke,
                                           spec=spec)
    smoke = bool(gate.get("smoke") or inp.smoke)
    ret = dict(prefit_retrieval(enc0, arts, recs, gate, C7, profiles, spec=spec), gate_sha256=gate_sha,
               original_readout=ro, smoke=smoke, banner=S.SMOKE_BANNER if smoke else None)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "prefit_retrieval.json", WR._jsonable(ret))
    log(f"[{S.LEDGER_TOKEN}] pre-fit retrieval (frozen original readout, top-1 ip): " + " ".join(
        f"{f} {v['hits_inner_product']}/{v['scored']} (planned {v['planned']})" for f, v in ret["per_body"].items()))
    if retrieval_only:
        return {"prefit_retrieval": ret}

    feat = lambda a, f: WR.features(a, "gram", inp.graphs[f]["obs_keys"], inp.graphs[f]["act_keys"])["gram"]  # noqa
    b = inp.bundle
    per, diag = {}, {}
    for fam, _ in S.BODIES:
        g = inp.graphs[fam]
        o = [l for l in lids if M.parse_lineage(l)[1] == fam]
        n = sorted(l for l in arts if recs[l]["family"] == fam)
        w = profile_weights(o, n)
        keys = o + n
        F = {"gram": np.stack([feat(inp.arts[l] if l in inp.arts else arts[l], fam) for l in keys])}
        Y = np.stack([cents[WR.profile_of(l)] for l in keys])
        mdl = RF.fit_ridge_weighted(F, Y, np.array([w[k] for k in keys]))
        per[fam] = dict(blocks=["gram"], graph_identity=g["graph_identity"], obs_keys=g["obs_keys"],
                        act_keys=g["act_keys"], mu=mdl["mu"], scale=mdl["scale"], coef=mdl["coef"],
                        intercept=mdl["intercept"])
        # reproduction of the frozen 09e5e61 rule (unit weights, originals only) vs the frozen readout file, and the
        # weighting rule with zero new rows reduces to it exactly
        ref = WR.fit_ridge({"gram": F["gram"][:len(o)]}, Y[:len(o)])
        w0 = profile_weights(o, [])
        z0 = RF.fit_ridge_weighted({"gram": F["gram"][:len(o)]}, Y[:len(o)], np.array([w0[k] for k in o]))
        if not np.allclose(z0["coef"], ref["coef"], rtol=1e-9, atol=1e-12):
            raise IndependentError(f"{fam}: weighting rule without new rows != the 09e5e61 fit")
        m0 = enc0.model(fam)
        rep_diff = float(np.abs(ref["coef"] - m0["coef"]).max() / max(np.abs(m0["coef"]).max(), 1e-300))
        if not rep_diff <= 1e-6:
            raise IndependentError(f"{fam}: the 09e5e61 rule does not reproduce the frozen readout ({rep_diff:.2e})")

        def score(model, ls):
            hits = {l: profiles[int(np.argmax(C7 @ WR.predict(model, {"gram": feat(arts[l], fam)})))] == recs[l]["profile"]
                    for l in ls}
            return {"top1_hits": int(sum(hits.values())), "scored": len(ls), "per": hits}
        cross = {}
        R_ = list(S.ROOTS)
        folds = ([([ra], rb) for ra, rb in zip(R_, R_[::-1])] if len(R_) == 2      # v1: fit root ra, score the other
                 else [([r for r in R_ if r != rb], rb) for rb in R_])           # leave one new root out
        for fit_roots, rb in folds:                       # fit originals + new roots fit_roots, score new root rb
            nk = [l for l in n if recs[l]["root"] in fit_roots]
            ka = o + nk
            wa = profile_weights(o, nk)
            ma = RF.fit_ridge_weighted({"gram": np.stack([feat(inp.arts[l] if l in inp.arts else arts[l], fam)
                                                          for l in ka])},
                                       np.stack([cents[WR.profile_of(l)] for l in ka]), np.array([wa[k] for k in ka]))
            name = (f"fit_new_root{fit_roots[0]}" if len(fit_roots) == 1
                    else "fit_new_roots" + "".join(map(str, fit_roots)))
            cross[f"{name}_score_new_root{rb}"] = score(ma, [l for l in n if recs[l]["root"] == rb])
        diag[fam] = {"rows": len(keys), "original": len(o), "new_valid": len(n), "weights": w,
                     "lambda": mdl["lambda"], "reproduces_09e5e61_rel_coef_diff": rep_diff,
                     "new_in_sample": score(mdl, n), "cross_new_root": cross,
                     "label": "training rows only (in-sample and cross-new-root); not validation"}
    sources = {r.lineage_id: {"policy_identity": r.policy_identity, "clean_identity": inp.arts[r.lineage_id].identity(),
                              "family": r.family, "profile": r.profile, "root": r.root, "grid": r.grid}
               for r in inp.rows}
    weight_rule = ("per profile total = its 2 original rows (as in the unit-weight 09e5e61 fit): original teachers share "
                   "1/2, valid new independent rows share 1/2 (originals 1 each if none); weighted centring / block RMS / "
                   "lambda = 0.1 x weighted mean diag / intercept; no new rows = exactly the 09e5e61 fit")
    block = {"version": S.VERSION, "namespace": S.NAMESPACE, "variant": S.READOUT_VARIANT, "gate_sha256": gate_sha,
             "outcomes_sha256": gate["outcomes_sha256"], "original_readout_sha256": expect_original_readout_sha256,
             "sources": {l: dict(recs[l], used_in_fit=True) for l in sorted(arts)},
             "excluded": {t["lineage_id"]: t["status"] for t in gate["teachers"] if t["status"] != "ok"
                          and M.parse_lineage(t["lineage_id"])[3] in S.FIT_PROFILES},
             "weight_rule": weight_rule, "smoke": smoke}
    if not_fit:                                           # matched_scale_v2: valid rows of profiles without centroids
        block["not_fit_profile_rows"] = not_fit
    rec = {"version": WR.VERSION, "arm": "gram", "deployable": True, "smoke": smoke, "blocks": ["gram"],
           "base_encoder_sha256": b["base_encoder_sha256"], "base_bundle_sha256": b["bundle_sha256"],
           "actor_sha256": b["actor_sha256"], "codes_npz_sha256": b["vrec"]["per"]["ant"]["sha256"]["codes.npz"],
           "z_norm_sha256": b["z_norm_sha256"],
           "z_norm": {"mean": b["z_norm"]["mean"], "denom": b["z_norm"]["denom"], "eps": b["z_norm"]["eps"]},
           "train_lineages": lids, "train_sources": sources,
           "targets": {"rule": "c_p = mean u over {ant r0, ant r1, walker r0, walker r1} of profile p of the ORIGINAL "
                               "28, by lineage id", "profiles": profiles,
                       "centroid_sha256": WR.arr_sha(*[cents[p] for p in profiles])},
           "ridge": {"rule": weight_rule, "rel": WR.RIDGE_REL},
           "graphs": {f: {k: per[f][k] for k in ("graph_identity", "obs_keys", "act_keys")} for f in per},
           "lambda": {f: diag[f]["lambda"] for f in per}, S.READOUT_KEY: block,
           "inputs": "raw W1 in the frozen nominal port order (gram = W1^T W1)", "git_rev": WR.git_rev()}
    if CL.DATA_ROOT_PREFIX in json.dumps(WR._jsonable(rec)):
        raise IndependentError(f"record names a {CL.DATA_ROOT_PREFIX} root")
    enc_sha, side_sha, side = WR.save_encoder(
        out / S.READOUT_VARIANT, "gram", per, b["z_norm"]["mean"], b["z_norm"]["denom"], rec, b["actor_sha256"], lids,
        extra_side={S.READOUT_KEY: {"variant": S.READOUT_VARIANT, "record_sha256": WR.json_sha(block),
                                    "gate_sha256": gate_sha}})
    report = {"version": S.VERSION, "smoke": smoke, "banner": S.SMOKE_BANNER if smoke else None, "gate_sha256": gate_sha,
              "outcomes_sha256": gate["outcomes_sha256"], "original_readout": ro,
              "base_bundle_sha256": b["bundle_sha256"], "eligible": gate["eligible"], "excluded": block["excluded"],
              "weight_rule": weight_rule, "prefit_retrieval_sha256": sha256_file(out / "prefit_retrieval.json"),
              "arms": {S.READOUT_VARIANT: {"encoder_file": str((out / S.READOUT_VARIANT / WR.CKPT_NAME).resolve()),
                                            "encoder_sha256": enc_sha, "sidecar_sha256": side_sha,
                                            "ridge_bundle_sha256": side["ridge_bundle_sha256"], "diagnostics": diag}},
              "comparators": {"original_09e5e61_gram": expect_original_readout_sha256,
                              "note": "compare against 09e5e61 (unaugmented) and dbd03c2 replica readouts separately; "
                                      "replicas are never combined with independent rows"},
              "seconds": time.time() - t0, "git_rev": WR.git_rev()}
    RF._write_once(out / "fit_report.json", report)
    log(f"[{S.LEDGER_TOKEN}] fit enc {enc_sha[:12]} sidecar {side_sha[:12]}; cross-new-root top-1 " + " ".join(
        f"{f}:" + "/".join(f"{v['top1_hits']}of{v['scored']}" for v in diag[f]["cross_new_root"].values()) for f in diag))
    return report


__all__ = ["BODIES", "GATE_NAME", "GateConfig", "IndependentError", "NAMESPACE", "OUTCOMES_NAME", "PROFILES",
           "ROOTS", "SEED_CFG", "VERSION", "checkpoint_tag", "exact_perm_test", "fit_independent", "gate_core",
           "gate_stats", "init_seed", "key_problems", "legacy_keys", "lineage_id", "load_new_rows", "marker",
           "plan_rows", "prefit_retrieval", "profile_weights", "refuse_root", "selection_seed", "verify_gate"]
