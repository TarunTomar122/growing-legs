"""matched_scale_v2: the SCALED train-only independent PPO grid, a generalisation of matched_independent_v1.

Why
---
A first-layer Gram ridge readout identifies Ant behaviour on new seeds but not when seed AND behaviour are new;
copies of one PPO solution did not teach seed invariance. The bottleneck is data: 7 training behaviours with 2-4
independent PPO lineages each. v2 adds more behaviours and more independent roots per behaviour.

Profile pool (the generator decides; nothing is relaxed)
-------------------------------------------------------
New behaviours are ``matched.profile_knots(i)`` for indices beyond 12 under ``matched.DEFAULT`` (unchanged
max_profile_corr / min_reversals / bound / spread, unchanged generator and its 100k-draw budget). Sealed and never
requested: ``val_profile`` (i % heldout_profile_every == heldout_profile_every - 1), RESERVED_VALIDATION_PROFILES
(4..7) and every profile an existing validation / confirmation loader names (``confirm_profiles``). The first
``n_profiles`` valid indices are taken in index order (deterministic). Profile i is generated against every profile
< i, so once the generator fails at an index (no admissible draw) NO later index exists. Under matched.DEFAULT
it fails at 17: the valid new indices are 13, 14, 16 only (15 is val_profile), so at most 3 new behaviours (10
training profiles in all). A larger request fails closed with the scan report (``plan`` prints it).

Grid
----
BODIES (Ant b00, Walker b00; ``BODIES`` is the extension point for more bodies, none added) x the 7 original
training profiles + the new ones x K independent roots (default 4) in the namespace ``matched-scale-v2/<family>/
b00/mNN/rN`` (own root marker, outcomes, gate and ledger). Identical task: ``matched.DEFAULT`` everywhere. PPO init
seed: v1's lineage seed scope, ``matched.init_seed(f, b, p, SEED_ROOT_OFFSET + r, matched_independent.SEED_CFG)``
with SEED_ROOT_OFFSET = 2 (v1 used seed roots 0, 1), so every row has its own seed; every key (init seed, +1
acceptance, +7 progress, selection seed) is checked distinct across the whole grid and disjoint from every legacy
key (``matched_independent.legacy_keys``) AND every matched_independent_v1 key (assertion in ``plan_rows``).

Training (identical to v1: ``train_matched_prospective.cmd_train`` with this spec)
---------------------------------------------------------------------------------
Same PPO budget / config / options, the fixed prospective rank rule over all 10 epochs on 32 own selection resets,
one acceptance evaluation, pass or fail final, no retry. A Slurm array task trains one contiguous chunk of one
family's rows serially (compile once); chunks are balanced and at most ``chunk[family]`` rows. A resubmission skips
complete rows, resumes rows that crashed before export and never retrains a row whose export / acceptance started.

Gate (``ScaleGateConfig``; fixed before any result; behaviour only, never reward)
-------------------------------------------------------------------------------
Rows are scored by the unchanged strict checker and the finalize binding (v1 ``cmd_check`` with this spec). Per
body: valid rows >= 85% of planned; every profile covered by >= 1 valid root; >= 80% of profiles with >= 2 valid
roots ("multi-root"); within body on the multi-root profiles S[i, j] = mean over ordered root pairs (ra != rb) of
corr(i at ra, j at rb), margin >= 0.3 and exact whole-profile permutation p <= 0.05; cross body on the profiles
covered on both bodies (root-averaged): margin >= 0.3, p <= 0.05. Exact enumeration up to 10 profiles (10! =
3,628,800), which covers every grid matched.DEFAULT admits. Write-once, all failures listed, no imputation.

Readout (CPU, weights only at encode time; only after FIT_ALLOWED)
----------------------------------------------------------------
(a) ``fit``: v1's fit path unchanged (first-layer Gram feature, affine ridge with the v1 weighting rule, frozen
    conditioned decoders, ORIGINAL-28 centroids) restricted to the 7 original profiles, now with up to K new roots
    each; cross-new-root diagnostics leave one new root out. New-profile rows never enter it (no decoder codes).
    The encoder record uses the v1 ``independent`` key so ``weight_ridge.verify_ridge_bundle`` excludes every new
    identity from evaluated rows unchanged.
(b) ``behaviour``: decoder-free identification across ALL profiles of a body from the Gram feature of the weights:
    * leave-one-root-out: fit on the other roots, identify the held-out root's profile (affine ridge on one-hot
      profile labels, primary; cosine 1-NN, secondary);
    * held-out profiles (2 interleaved folds of profiles): ridge from weights to the achieved response curve (the
      strict checker's 0.1 s grid, masked per bin, never imputed) fitted on the other fold's profiles; a held-out
      row is identified AMONG ITS FOLD'S HELD-OUT PROFILES by which profile's OTHER-root achieved curves its
      prediction correlates with best (training-fold mean curve removed). Training profiles are never candidates
      (they would attract predictions and bias against the truth).
    Top-1 vs chance with exact whole-profile permutation p (leave-one-root-out: all k! relabellings; held-out
    profiles: the product of within-fold relabellings, exact by convolution). Ties count against. Profile ids and achieved curves
    are labels / references only; no simulator, no reward or intended profile, no run metadata at encode time.

Nothing here reads validation, confirmation or test data; ``matched_confirm*`` and every original / v1 root are
refused as outputs.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import matched as M
from . import matched_independent as MI
from . import matched_prospective as MPV
from .matched_pairs import RESERVED_VALIDATION_PROFILES

VERSION = "matched_scale_v2"
NAMESPACE = "matched-scale-v2"
# Extension point: more (family, body) pairs go here (each needs a strict-checker task mapping, a matched env and a
# per-row cost estimate); the gate's cross-body statistic is defined for exactly two bodies.
BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
ORIGINAL_PROFILES: tuple[int, ...] = MI.PROFILES
DEFAULT_N_PROFILES = 48
DEFAULT_K_ROOTS = 4
PROFILE_SCAN_CAP = 64                   # report valid new indices below this
SEED_ROOT_OFFSET = len(MI.ROOTS)        # v1 used seed roots 0, 1 of the lineage scope; v2 uses 2 .. 2 + K - 1
MINUTES_PER_ROW = {"ant": 10.0, "walker": 15.0}     # 2080 Ti estimates (Ant measured, Walker assumed)
DEFAULT_CHUNK = {"ant": 18, "walker": 12}           # max rows per array task (~3 h + setup)
TASK_SETUP_MIN = 10.0                   # compile + env setup per array task (estimate)
MAX_TASK_HOURS = 4.0                    # Slurm time limit of the array
MAX_CONCURRENT = 8
MAX_EXACT_UNITS = 10                    # exact whole-profile enumeration limit (10! assignments)
V1_ROOT_NAMES = ("matched_independent_v1", MI.NAMESPACE)


class ScaleError(MI.IndependentError):
    """Fail-closed refusal (all problems listed)."""


# ====================================================================== profile pool

def confirm_profiles() -> dict[int, str]:
    """Every profile an existing validation / confirmation loader names: never a v2 training behaviour."""
    from . import adapt as A
    from . import matched_closed_loop as CL
    from .matched_factor import COHORTS

    out: dict[int, str] = {}
    for p in RESERVED_VALIDATION_PROFILES:
        out.setdefault(int(p), "matched_pairs.RESERVED_VALIDATION_PROFILES (matched_confirm_v1)")
    for p in CL.VALIDATION_PROFILES:
        out.setdefault(int(p), "matched_closed_loop.VALIDATION_PROFILES")
    for p in A.VALIDATION_PROFILES:
        out.setdefault(int(p), "adapt.VALIDATION_PROFILES")
    for p in COHORTS["new_profile"]["profiles"]:
        out.setdefault(int(p), "matched_factor new_profile cohort")
    return out


def sealed_reason(p: int, cfg: M.MatchedConfig = M.DEFAULT) -> str | None:
    if p < 0:
        return "negative index"
    if M.split_of(p, 0, cfg) != "train":
        return f"val_profile (i % {cfg.heldout_profile_every} == {cfg.heldout_profile_every - 1})"
    return confirm_profiles().get(int(p))


def profile_problems(i: int, cfg: M.MatchedConfig = M.DEFAULT) -> list[str]:
    """Re-check the generator's own constraints for profile i (spread, bound, reversals, |corr| to every j < i)."""
    grid = np.arange(M.GRID) / M.GRID
    c = M.profile_curve(M.profile_knots(i, cfg), grid)
    bad = []
    if abs(c.mean()) > 1e-9 or abs(c.std() - cfg.spread) > 1e-9:
        bad.append(f"profile {i}: mean {c.mean():.2e} / std {c.std():.4f} != 0 / {cfg.spread}")
    if np.abs(c).max() > cfg.bound:
        bad.append(f"profile {i}: max |offset| {np.abs(c).max():.3f} > bound {cfg.bound}")
    if M.count_reversals(c) < cfg.min_reversals:
        bad.append(f"profile {i}: {M.count_reversals(c)} reversals < {cfg.min_reversals}")
    for j in range(i):
        r = M._corr(c, M.profile_curve(M.profile_knots(j, cfg), grid))
        if abs(r) > cfg.max_profile_corr:
            bad.append(f"profile {i}: |corr| with {j} = {abs(r):.3f} > {cfg.max_profile_corr}")
    return bad


_GENERATOR_FAILED: dict[tuple[str, int], str] = {}


def scan_profiles(need: int | None = None, cap: int = PROFILE_SCAN_CAP, cfg: M.MatchedConfig = M.DEFAULT) -> dict:
    """New training-profile indices after the originals, in index order, below ``cap`` (stops early once ``need``
    are found). The scan stops at the first index the generator cannot produce: every later index depends on it."""
    start = max(ORIGINAL_PROFILES) + 1
    valid, sealed, exhausted, last = [], {}, None, start - 1
    for i in range(start, cap):
        if need is not None and len(valid) >= need:
            break
        last = i
        why = sealed_reason(i, cfg)
        if why:
            sealed[i] = why
            continue
        try:
            if (cfg.sha(), i) in _GENERATOR_FAILED:             # deterministic: never re-run a failed 100k-draw search
                raise RuntimeError(_GENERATOR_FAILED[(cfg.sha(), i)])
            M.profile_knots(i, cfg)
        except RuntimeError as e:
            _GENERATOR_FAILED[(cfg.sha(), i)] = str(e)
            exhausted = {"index": i, "error": str(e),
                         "consequence": f"profile i is drawn against every profile < i, so no index >= {i} exists"}
            break
        bad = profile_problems(i, cfg)
        if bad:
            raise ScaleError("generator output violates its own constraints:\n  " + "\n  ".join(bad))
        valid.append(i)
    return {"first_index": start, "cap": cap, "scanned_through": last, "need": need, "valid": valid,
            "n_valid": len(valid), "sealed": {str(k): v for k, v in sealed.items()}, "exhausted": exhausted,
            "complete": need is None or exhausted is not None or last == cap - 1,
            "constraints": {"max_profile_corr": cfg.max_profile_corr, "min_reversals": cfg.min_reversals,
                            "bound": cfg.bound, "spread": cfg.spread, "n_knots": cfg.n_knots,
                            "config_sha": cfg.sha()}}


def new_profiles(n: int, cap: int = PROFILE_SCAN_CAP) -> tuple[int, ...]:
    if not isinstance(n, int) or n < 0:
        raise ScaleError(f"n_profiles must be an integer >= 0, got {n!r}")
    sc = scan_profiles(need=n, cap=cap)
    if sc["n_valid"] < n:
        ex = sc["exhausted"]
        why = (f"the generator is exhausted at index {ex['index']} ({ex['consequence']})" if ex
               else f"no more below the scan cap {cap}")
        raise ScaleError(f"requested {n} new training profiles but only {sc['n_valid']} valid indices exist under "
                         f"matched.DEFAULT: {sc['valid']}; {why}. Sealed: {sc['sealed']}. "
                         f"Rerun with --n-profiles {sc['n_valid']} (the maximum).")
    return tuple(sc["valid"][:n])


# ====================================================================== protocol spec

@dataclass(frozen=True)
class ScaleGateConfig:
    min_valid_frac: float = 0.85          # valid rows of the planned rows, per body
    min_covered_frac: float = 1.0         # profiles with >= 1 valid root, per body
    unit_min_roots: int = 2               # a within-body unit = profile with >= 2 valid roots
    min_multi_root_frac: float = 0.8      # profiles that are units, per body
    min_margin: float = 0.3               # within-body and cross-body
    alpha: float = 0.05
    max_profiles_exact: int = MAX_EXACT_UNITS


class ScaleSpec:
    """Everything ``train_matched_prospective`` / ``matched_prospective.verify_row`` / the v1 gate and readout read
    from a protocol (the role the ``matched_independent`` module plays for v1), for one fixed grid."""

    VERSION = VERSION
    NAMESPACE = NAMESPACE
    SELECT_N = MI.SELECT_N
    NUM_EPOCHS = MI.NUM_EPOCHS
    RANK_RULE = MI.RANK_RULE
    TAG_PREFIX = "scale_v2_epoch_"
    ROOT_MARKER = "scale_v2_root.json"
    OUTCOMES_NAME = "scale_v2_outcomes.json"
    OUTCOMES_KIND = "matched_scale_v2_outcomes"
    GATE_NAME = "scale_v2_gate.json"
    GATE_KIND = "matched_scale_v2_gate"
    STAGING_DIR = "staging"
    RECORD_KEY = "scale_v2"                 # run.json completion block
    META_VERSION_KEY = "scale_v2_version"
    LEDGER_TOKEN = "scale_v2"
    ROOT_KIND = "matched_scale_v2_root"
    ROW_FILES = MI.ROW_FILES
    FINALIZE_DISTINCT = MI.FINALIZE_DISTINCT
    SEED_CFG = MI.SEED_CFG
    SEED_ROOT_OFFSET = SEED_ROOT_OFFSET
    ORIGINAL_ROOT_NAMES = MI.ORIGINAL_ROOT_NAMES + V1_ROOT_NAMES
    SMOKE_BANNER = MI.SMOKE_BANNER
    EXPECTED_ELIGIBLE_BINS = MI.EXPECTED_ELIGIBLE_BINS
    READOUT_KEY = MI.READOUT_KEY            # "independent": weight_ridge binds / excludes the new rows unchanged
    READOUT_VARIANT = "scale_v2_gram"
    FIT_PROFILES = ORIGINAL_PROFILES        # only these have original centroids (decoder codes)
    GATE = ScaleGateConfig()
    choose_epoch = staticmethod(MPV.choose_epoch)
    rank_key = staticmethod(MPV.rank_key)
    sha256_file = staticmethod(MI.sha256_file)

    def __init__(self, n_profiles: int = DEFAULT_N_PROFILES, k_roots: int = DEFAULT_K_ROOTS):
        if not isinstance(k_roots, int) or k_roots < 2:
            raise ScaleError(f"k_roots must be an integer >= 2 (independent roots per profile), got {k_roots!r}")
        self.N_NEW = n_profiles
        self.NEW_PROFILES = new_profiles(n_profiles)
        self.PROFILES = tuple(sorted(ORIGINAL_PROFILES + self.NEW_PROFILES))
        self.ROOTS = tuple(range(k_roots))
        self.BODIES = BODIES
        if len(self.PROFILES) > MAX_EXACT_UNITS:
            raise ScaleError(f"{len(self.PROFILES)} profiles > {MAX_EXACT_UNITS} (exact enumeration limit)")

    def __repr__(self):
        return f"ScaleSpec(n_profiles={self.N_NEW}, k_roots={len(self.ROOTS)})"

    # ---- ids, seeds
    def lineage_id(self, family: str, body: int, profile: int, root: int) -> str:
        return f"{NAMESPACE}/{family}/b{int(body):02d}/m{int(profile):02d}/r{int(root)}"

    def init_seed(self, family: str, body: int, profile: int, root: int) -> int:
        return M.init_seed(family, body, profile, SEED_ROOT_OFFSET + int(root), self.SEED_CFG)

    def selection_seed(self, lid: str, init_seed_: int) -> int:
        return MI.selection_seed(lid, init_seed_, spec=self)

    def checkpoint_tag(self, epoch: int) -> str:
        return f"{self.TAG_PREFIX}{int(epoch):02d}"

    def legacy_keys(self, manifest=None) -> dict[int, str]:
        """v1's legacy keys + every key of the matched_independent_v1 grid."""
        out = dict(MI.legacy_keys(manifest))
        for r in MI.plan_rows(full=True):
            for role in ("init_seed", "acceptance_key", "progress_key", "selection_seed"):
                out.setdefault(int(r[role]) % 2**31, f"matched_independent_v1 {role} {r['lineage_id']}")
        return out

    # ---- grid / plan
    def grid_problems(self, bodies, profiles, roots, cfg: M.MatchedConfig = M.DEFAULT, full: bool = True) -> list[str]:
        bad = MI.grid_problems(bodies, profiles, roots, cfg, full, spec=self)
        for p in profiles:
            why = sealed_reason(int(p), cfg) if int(p) >= 0 else "negative index"
            if why and not any(f"profile {p} " in x for x in bad):
                bad.append(f"profile {p} is sealed: {why}")
        return bad

    def plan_rows(self, bodies=None, profiles=None, roots=None, cfg: M.MatchedConfig = M.DEFAULT, full: bool = True,
                  manifest=None) -> list[dict]:
        bodies = self.BODIES if bodies is None else bodies
        profiles = self.PROFILES if profiles is None else profiles
        roots = self.ROOTS if roots is None else roots
        bad = self.grid_problems(bodies, profiles, roots, cfg, full)
        if bad:
            raise ScaleError("scale grid refused:\n  " + "\n  ".join(bad))
        return MI.plan_rows(bodies, profiles, roots, cfg, full, manifest, spec=self)

    def refuse_root(self, path) -> None:
        MI.refuse_root(path, spec=self)

    # ---- records
    def marker(self, smoke: bool, cfg: M.MatchedConfig = M.DEFAULT) -> dict:
        return {"kind": self.ROOT_KIND, "version": VERSION, "namespace": NAMESPACE, "matched_config_sha": cfg.sha(),
                "seed_scope": self.SEED_CFG.seed_scope, "seed_config_sha": self.SEED_CFG.sha(),
                "seed_root_offset": SEED_ROOT_OFFSET, "bodies": [list(x) for x in self.BODIES],
                "original_profiles": list(ORIGINAL_PROFILES), "new_profiles": list(self.NEW_PROFILES),
                "profiles": list(self.PROFILES), "roots": list(self.ROOTS), "select_n": self.SELECT_N,
                "rank_rule": self.RANK_RULE, "tag_prefix": self.TAG_PREFIX, "smoke": bool(smoke)}

    def extra_meta(self, row: dict) -> dict:
        return {"scale_v2": {"namespace": NAMESPACE, "seed_scope": self.SEED_CFG.seed_scope,
                             "seed_root": SEED_ROOT_OFFSET + int(row["root"]),
                             "profile_origin": "original" if row["profile"] in ORIGINAL_PROFILES else "new",
                             "seed_rule": "matched.init_seed(f, b, p, 2 + r, replace(DEFAULT, seed_scope='lineage'))"}}

    def outcomes_extra(self, rows: list[dict]) -> dict:
        return {"namespace": NAMESPACE, "seed_scope": self.SEED_CFG.seed_scope, "seed_root_offset": SEED_ROOT_OFFSET,
                "new_profiles": list(self.NEW_PROFILES), "init_seeds": {r["lineage_id"]: r["init_seed"] for r in rows},
                "keys_checked": "distinct across the planned grid and disjoint from legacy + matched_independent_v1 "
                                "keys (plan_rows)"}

    def grid_args(self, a=None) -> str:
        s = f"--n-profiles {self.N_NEW} --k-roots {len(self.ROOTS)}"
        if a is not None and getattr(a, "smoke", False):
            s += f" --profiles {','.join(map(str, a.profiles))} --roots {','.join(map(str, a.roots))} --smoke"
        return s

    def next_command(self, a) -> str:
        return f"uv run --no-sync python scripts/train_matched_scale_v2.py check --out {a.out} {self.grid_args(a)}"

    def gate_extra(self, a) -> dict:
        return {"scale": {"original_profiles": list(ORIGINAL_PROFILES), "new_profiles": list(self.NEW_PROFILES),
                          "n_new_requested": self.N_NEW, "k_roots": len(self.ROOTS),
                          "seed_root_offset": SEED_ROOT_OFFSET, "permutation_test": perm_rule()}}

    # ---- gate
    def gate_stats(self, curves: dict, families: list[str], profiles: list[int], roots: list[int], min_n: int,
                   n_planned_rows: int, g: ScaleGateConfig | None = None) -> dict:
        g = self.GATE if g is None else g
        if len(families) != 2 or len(roots) < 2:
            raise ScaleError("the gate is defined for two bodies x >= 2 independent roots")
        planned = len(profiles) * len(roots)
        pairs = [(ra, rb) for ra in roots for rb in roots if ra != rb]
        rep = MI.gate_core(curves, families, profiles, roots, min_n, n_planned_rows,
                           min_valid=math.ceil(g.min_valid_frac * planned - 1e-9),
                           min_covered=math.ceil(g.min_covered_frac * len(profiles) - 1e-9),
                           min_units=max(2, math.ceil(g.min_multi_root_frac * len(profiles) - 1e-9)),
                           unit_min_roots=g.unit_min_roots, root_pairs=pairs, min_margin=g.min_margin, alpha=g.alpha,
                           perm_test=lambda S: perm_test(S, g.max_profiles_exact), gate_config=asdict(g),
                           unit_rule="multi_root")
        rep["thresholds"] = {"min_valid_rows_per_body": math.ceil(g.min_valid_frac * planned - 1e-9),
                             "min_covered_profiles": math.ceil(g.min_covered_frac * len(profiles) - 1e-9),
                             "min_multi_root_profiles": max(2, math.ceil(g.min_multi_root_frac * len(profiles) - 1e-9)),
                             "root_pairs": "ordered (ra, rb), ra != rb, both valid"}
        return rep


# ====================================================================== exact permutation test

def perm_rule() -> str:
    return (f"exact enumeration of all k! whole-profile relabellings for k <= {MAX_EXACT_UNITS} "
            "(k <= 9: matched_independent.exact_perm_test itself); ties count against")


def exact_perm_enumerate(S: np.ndarray) -> np.ndarray:
    """mean_i S[i, pi(i)] for every permutation pi (lexicographic order), chunked by pi(0)."""
    k = S.shape[0]
    rest = np.array(list(itertools.permutations(range(k - 1))), dtype=np.int64).reshape(-1, k - 1)
    out = []
    for first in range(k):
        others = np.array([j for j in range(k) if j != first], dtype=np.int64)
        cols = others[rest]
        out.append((S[0, first] + S[np.arange(1, k)[None, :], cols].sum(1)) / k)
    return np.concatenate(out)


def perm_test(S: np.ndarray, max_k: int = MAX_EXACT_UNITS) -> dict:
    """v1 ``exact_perm_test`` for k <= 9 (identical output); the same statistic / output by chunked exact
    enumeration for k == 10; refused above ``max_k``."""
    S = np.asarray(S, np.float64)
    k = S.shape[0]
    if k <= 9:
        return MI.exact_perm_test(S, 9)
    if k > max_k:
        return {"ok": False, "reason": f"{k} units (need 2..{max_k} for exact enumeration)"}
    if not np.isfinite(S).all():
        return {"ok": False, "reason": "a required comparison lacks live overlap"}
    stats = exact_perm_enumerate(S)
    obs = float(np.trace(S) / k)
    p = float(np.sum(stats >= obs - 1e-12) / len(stats))
    return {"ok": True, "n_units": k, "n_permutations": int(len(stats)), "identity_stat": obs,
            "shuffle_mean": float(stats.mean()), "margin": obs - float(stats.mean()), "p_one_sided": p,
            "min_attainable_p": 1.0 / len(stats), "matrix": S.round(6).tolist()}


# ====================================================================== task chunks / cost

def task_table(rows: list[dict], chunk: dict[str, int], bodies=BODIES) -> list[dict]:
    """Array tasks: per family (in BODIES order) the planned rows in plan order, cut into the fewest balanced
    contiguous chunks of at most ``chunk[family]`` rows. Deterministic in (rows, chunk)."""
    tasks = []
    for f, _ in bodies:
        fr = [r for r in rows if r["family"] == f]
        if not fr:
            continue
        c = int(chunk[f])
        if c < 1:
            raise ScaleError(f"chunk size for {f} must be >= 1")
        n = math.ceil(len(fr) / c)
        start = 0
        for i in range(n):
            size = len(fr) // n + (1 if i < len(fr) % n else 0)
            part = fr[start:start + size]
            tasks.append({"task": len(tasks), "family": f, "chunk": i, "n_rows": len(part),
                          "lineages": [r["lineage_id"] for r in part]})
            start += size
    return tasks


def cost(tasks: list[dict], minutes: dict[str, float] = MINUTES_PER_ROW, setup_min: float = TASK_SETUP_MIN) -> dict:
    per = [setup_min / 60 + t["n_rows"] * minutes[t["family"]] / 60 for t in tasks]
    return {"tasks": len(tasks), "task_hours": [round(h, 3) for h in per], "max_task_hours": round(max(per), 3),
            "gpu_hours": round(sum(per), 2), "row_gpu_hours": round(sum(t["n_rows"] * minutes[t["family"]]
                                                                         for t in tasks) / 60, 2),
            "minutes_per_row": dict(minutes), "setup_minutes_per_task": setup_min}


# ====================================================================== behaviour-level retrieval (decoder-free)

def _pick(scores: np.ndarray, true_idx: int) -> int:
    """argmax with ties counted against the truth."""
    s = np.where(np.isfinite(scores), scores, -np.inf)
    m = s.max()
    tied = np.flatnonzero(s >= m - 1e-12)
    if len(tied) == 1:
        return int(tied[0])
    other = [j for j in tied if j != true_idx]
    return int(other[0])


def _hits_report(H: np.ndarray, profiles: list[int], unscored: list[str], extra: dict | None = None,
                 perm=None) -> dict:
    """``perm`` (opt-in, ``matched_v3_pilot``: Monte Carlo beyond the exact limit): the whole-profile permutation
    test of the hits matrix; default ``perm_test`` (exact, unchanged)."""
    n = int(H.sum())
    k = len(profiles)
    hits = int(np.trace(H))
    rep = {"profiles": list(profiles), "n_scored": n, "top1_hits": hits, "top1": hits / n if n else None,
           "chance_top1": 1.0 / k if k else None, "expected_hits_under_permutation": n / k if k else None,
           "confusion": H.astype(int).tolist(), "unscored": unscored,
           "per_profile_hits": {str(p): [int(H[i, i]), int(H[i].sum())] for i, p in enumerate(profiles)}}
    if k >= 2 and n:
        t = (perm_test if perm is None else perm)(H.astype(np.float64))
        rep["permutation"] = {x: t[x] for x in t if x != "matrix"}
        rep["p_one_sided"] = t.get("p_one_sided")
    else:
        rep["permutation"] = {"ok": False, "reason": f"{k} profiles / {n} scored rows"}
        rep["p_one_sided"] = None
    if extra:
        rep.update(extra)
    return rep


def identify_roots(X: dict[str, np.ndarray], recs: dict, profiles: list[int], roots: list[int], perm=None) -> dict:
    """Leave-one-root-out identification of the profile from weights alone (ridge on one-hot labels, cosine 1-NN).
    ``perm``: see ``_hits_report`` (default exact)."""
    from . import weight_ridge as WR

    k = len(profiles)
    idx = {p: i for i, p in enumerate(profiles)}
    out = {}
    for method in ("ridge", "nn"):
        H = np.zeros((k, k))
        unscored, folds = [], {}
        for rb in roots:
            tr = sorted(l for l in X if recs[l]["root"] != rb)
            te = sorted(l for l in X if recs[l]["root"] == rb)
            cand = sorted({recs[l]["profile"] for l in tr})
            fh = 0
            for l in te:
                if recs[l]["profile"] not in cand:
                    unscored.append(f"{l}: no training row of its profile in this fold")
            te = [l for l in te if recs[l]["profile"] in cand]
            if not te or len(cand) < 2:
                folds[f"heldout_root{rb}"] = {"scored": 0, "hits": 0}
                continue
            Xtr = np.stack([X[l] for l in tr])
            if method == "ridge":
                Y = np.zeros((len(tr), k))
                Y[np.arange(len(tr)), [idx[recs[l]["profile"]] for l in tr]] = 1.0
                mdl = WR.fit_ridge({"gram": Xtr}, Y)
                scores = {l: WR.predict(mdl, {"gram": X[l]}) for l in te}
            else:
                mu = Xtr.mean(0)
                Z = Xtr - mu
                Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-300)
                scores = {}
                for l in te:
                    z = X[l] - mu
                    cs = Z @ (z / max(np.linalg.norm(z), 1e-300))
                    sc = np.full(k, -np.inf)
                    for j, m in enumerate(tr):
                        i = idx[recs[m]["profile"]]
                        sc[i] = max(sc[i], cs[j])
                    scores[l] = sc
            for l in te:
                s = np.array(scores[l], np.float64)
                s[[i for i, p in enumerate(profiles) if p not in cand]] = -np.inf
                t = idx[recs[l]["profile"]]
                j = _pick(s, t)
                H[t, j] += 1
                fh += int(j == t)
            folds[f"heldout_root{rb}"] = {"scored": len(te), "hits": fh, "candidates": len(cand)}
        out[method] = _hits_report(H, profiles, unscored, {"folds": folds}, perm=perm)
    out["primary"] = "ridge"
    return out


def _masked_ridge_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Per-bin affine ridge (weight_ridge.fit_ridge) on the rows live in that bin; bins grouped by their row mask.
    Bins live in < 2 training rows are NaN (never imputed)."""
    from . import weight_ridge as WR

    pred = np.full((Xte.shape[0], Ytr.shape[1]), np.nan)
    live = np.isfinite(Ytr)
    groups: dict[bytes, list[int]] = {}
    for b in range(Ytr.shape[1]):
        if live[:, b].sum() >= 2:
            groups.setdefault(live[:, b].tobytes(), []).append(b)
    for key, bins in groups.items():
        m = live[:, bins[0]]
        if len({X.tobytes() for X in Xtr[m]}) < 2:
            continue
        mdl = WR.fit_ridge({"gram": Xtr[m]}, Ytr[m][:, bins])
        pred[:, bins] = WR.predict(mdl, {"gram": Xte})
    return pred


def profile_folds(profiles: list[int], n_folds: int = 2) -> list[list[int]]:
    """Deterministic interleaved held-out profile folds (sorted profile i -> fold i % n_folds)."""
    ps = sorted(profiles)
    return [ps[i::n_folds] for i in range(n_folds)]


def grouped_perm_test(blocks: list[np.ndarray]) -> dict:
    """Exact one-sided p of total hits = sum_f trace(H_f) under independent whole-profile relabelling WITHIN each
    block (the product of the blocks' symmetric groups; per-block integer hit distributions convolved). Ties
    count against."""
    dist = np.zeros(1)
    dist[0] = 1.0
    obs, n_perm, expect = 0, 1, 0.0
    for H in blocks:
        H = np.rint(np.asarray(H, np.float64)).astype(np.int64)
        k = H.shape[0]
        if k > MAX_EXACT_UNITS:
            return {"ok": False, "reason": f"a block of {k} profiles (> {MAX_EXACT_UNITS})"}
        obs += int(np.trace(H))
        vals = np.array([int(H[np.arange(k), list(pi)].sum()) for pi in itertools.permutations(range(k))])
        h = np.bincount(vals).astype(np.float64) / len(vals)
        dist = np.convolve(dist, h)
        n_perm *= len(vals)
        expect += float(H.sum()) / k
    p = float(dist[obs:].sum()) if obs < len(dist) else 0.0
    return {"ok": True, "statistic": "total top-1 hits", "observed": obs, "expected_under_relabelling": expect,
            "margin_hits": obs - expect, "p_one_sided": min(1.0, p), "n_relabellings": int(n_perm),
            "min_attainable_p": float(dist[-1]) if len(dist) else None,
            "group": "product over folds of within-fold whole-profile relabellings (exact)"}


def identify_profiles_response(X: dict[str, np.ndarray], recs: dict, curves: dict[str, np.ndarray],
                               profiles: list[int], min_n: int, n_folds: int = 2) -> dict:
    """Held-out PROFILES: ridge from weights to the achieved response curve, fitted on the other folds' profiles;
    each held-out row is identified among its fold's held-out profiles (candidates never trained on) by which
    profile's achieved curves on OTHER roots (never the row itself) its prediction correlates with best; the
    training-fold mean curve is removed from both sides. Chance = 1 / fold size."""
    import warnings

    folds = profile_folds(profiles, n_folds)
    if min(len(f) for f in folds) < 2:
        return {"ok": False, "reason": f"{len(profiles)} profiles: every one of {n_folds} folds needs >= 2"}
    lids = sorted(X)
    blocks, per_fold, unscored = [], {}, []
    n_scored, hits_tot, chance_sum = 0, 0, 0.0
    for fi, fold in enumerate(folds):
        k = len(fold)
        idx = {p: i for i, p in enumerate(fold)}
        tr = [l for l in lids if recs[l]["profile"] not in fold]
        te = [l for l in lids if recs[l]["profile"] in fold]
        H = np.zeros((k, k))
        Ytr = np.stack([curves[l] for l in tr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mbar = np.nanmean(Ytr, 0)
        pred = _masked_ridge_predict(np.stack([X[l] for l in tr]), Ytr, np.stack([X[l] for l in te]))
        for i, l in enumerate(te):
            q = recs[l]["profile"]
            refs = {p: [m for m in lids if recs[m]["profile"] == p and m != l] for p in fold}
            if not refs[q]:
                unscored.append(f"{l}: its profile has no other valid root")
                continue
            u = pred[i] - mbar
            sc = np.array([np.mean([MI.corr_overlap(u, curves[m] - mbar, min_n) for m in refs[p]])
                           if refs[p] else -np.inf for p in fold])
            j = _pick(np.where(np.isfinite(sc), sc, -np.inf), idx[q])
            H[idx[q], j] += 1
        blocks.append(H)
        h, n = int(np.trace(H)), int(H.sum())
        n_scored, hits_tot, chance_sum = n_scored + n, hits_tot + h, chance_sum + n / k
        per_fold[f"fold{fi}"] = {"heldout_profiles": fold, "train_rows": len(tr), "scored": n, "hits": h,
                                 "chance_top1": 1.0 / k, "confusion": H.astype(int).tolist()}
    t = grouped_perm_test(blocks) if n_scored else {"ok": False, "reason": "no scored rows"}
    return {"profiles": list(profiles), "n_folds": n_folds, "n_scored": n_scored, "top1_hits": hits_tot,
            "top1": hits_tot / n_scored if n_scored else None,
            "chance_top1": chance_sum / n_scored if n_scored else None, "folds": per_fold, "unscored": unscored,
            "permutation": t, "p_one_sided": t.get("p_one_sided")}


def behaviour_retrieval(arts: dict, recs: dict, gate: dict, graphs: dict, spec: ScaleSpec) -> dict:
    """Decoder-free identification across all profiles of each body (training rows of this grid only)."""
    from . import weight_ridge as WR

    resp = {t["lineage_id"]: np.array([np.nan if x is None else float(x) for x in t["response"]], np.float64)
            for t in gate["teachers"] if t["status"] == "ok"}
    min_n = int(gate["grid"]["min_overlap_bins"])
    out = {}
    for f, _ in spec.BODIES:
        ls = sorted(l for l in arts if recs[l]["family"] == f)
        g = graphs[f]
        X = {l: np.asarray(WR.features(arts[l], "gram", g["obs_keys"], g["act_keys"])["gram"], np.float64).ravel()
             for l in ls}
        R = {l: recs[l] for l in ls}
        profiles = sorted({R[l]["profile"] for l in ls})
        out[f] = {"rows": len(ls), "profiles": profiles,
                  "rows_per_profile": {str(p): sum(R[l]["profile"] == p for l in ls) for p in profiles},
                  "leave_one_root_out": identify_roots(X, R, profiles, list(spec.ROOTS)) if len(profiles) >= 2
                  else {"ok": False, "reason": f"{len(profiles)} profiles"},
                  "heldout_profile_response": identify_profiles_response(X, R, resp, profiles, min_n)}
    return {"label": "TRAINING-ONLY: decoder-free behaviour identification on this grid's training rows; not "
                     "validation",
            "encoder_input": "Gram W1^T W1 of the policy weights in the frozen nominal port order (weights only)",
            "labels_and_references": "profile ids (labels) and achieved response curves on the strict checker grid "
                                     "(references); no simulator, reward, intended profile or run metadata",
            "permutation": perm_rule(), "per_body": out}


def load_scale_rows(root: Path, expect_gate_sha256: str, spec: ScaleSpec, graphs: dict | None = None,
                    orig_ids: dict | None = None, allow_smoke: bool = False) -> tuple[dict, dict, dict, dict]:
    """Gate-verified (FIT_ALLOWED, pinned sha256) eligible rows of every profile: (gate, clean arts, records,
    graphs)."""
    from . import weight_ridge as WR

    gate = MI.verify_gate(root, expect_gate_sha256, allow_smoke, spec=spec)
    if graphs is None:
        graphs = {}
        for f, b in spec.BODIES:
            g = M.make_matched_env(f, b).graph
            ok_, ak_ = WR.port_keys(g)
            graphs[f] = {"graph_identity": g.identity(), "obs_keys": ok_, "act_keys": ak_}
    arts, recs = MI.load_new_rows(root, gate, graphs, orig_ids or {}, spec=spec)
    return gate, arts, recs, graphs


def run_behaviour(root: Path, expect_gate_sha256: str, out: Path, spec: ScaleSpec, graphs: dict | None = None,
                  orig_ids: dict | None = None, allow_smoke: bool = False, log=print) -> dict:
    from . import replica_factory as RF
    from . import weight_ridge as WR

    out = Path(out)
    path = out / "behaviour_retrieval.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are write-once")
    MPV.refuse_root(out)                                      # never under a matched_confirm* root
    t0 = time.time()
    gate, arts, recs, graphs = load_scale_rows(root, expect_gate_sha256, spec, graphs, orig_ids, allow_smoke)
    smoke = bool(gate.get("smoke"))
    rep = dict(behaviour_retrieval(arts, recs, gate, graphs, spec), version=VERSION, gate_sha256=expect_gate_sha256,
               outcomes_sha256=gate["outcomes_sha256"], eligible=len(gate["eligible"]), smoke=smoke,
               banner=spec.SMOKE_BANNER if smoke else None, grid=spec.marker(smoke),
               seconds=time.time() - t0, git_rev=WR.git_rev())
    out.mkdir(parents=True, exist_ok=True)
    RF._write_once(path, WR._jsonable(rep))
    for f, v in rep["per_body"].items():
        a_ = v["leave_one_root_out"]
        b_ = v["heldout_profile_response"]
        fmt = lambda r: (f"{r['top1_hits']}/{r['n_scored']} (chance {r['chance_top1']:.3f}, p {r['p_one_sided']})"  # noqa
                         if r.get("n_scored") else "n/a")
        if "ridge" in a_:
            log(f"[scale_v2] {f}: leave-one-root-out ridge {fmt(a_['ridge'])} nn {fmt(a_['nn'])}; held-out "
                f"profile response "
                f"{fmt(b_) if 'n_scored' in b_ else b_.get('reason')}")
    log(f"behaviour -> {path}")
    return rep


__all__ = ["BODIES", "DEFAULT_K_ROOTS", "DEFAULT_N_PROFILES", "NAMESPACE", "ORIGINAL_PROFILES", "SEED_ROOT_OFFSET",
           "ScaleError", "ScaleGateConfig", "ScaleSpec", "VERSION", "behaviour_retrieval", "confirm_profiles", "cost",
           "exact_perm_enumerate", "grouped_perm_test", "identify_profiles_response", "identify_roots",
           "load_scale_rows", "new_profiles", "perm_test", "profile_folds", "profile_problems", "run_behaviour",
           "scan_profiles", "sealed_reason", "task_table"]
