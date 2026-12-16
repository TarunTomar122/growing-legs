"""matched_v3_pilot: a GPU pilot of the matched_v3 two-channel family before scaling it (train split only).

Grid
----
Ant b00 + Walker b00 x the first ``n_profiles`` (default 16) ``train`` profiles of the sealed matched_v3 manifest
(index order) x ``k_roots`` (default 2) independent PPO roots (train roots 0..k-1; roots >= 4 are sealed
``heldout_root``) = 64 rows in the namespace ``matched-v3/<family>/b00/mNNN/rN``. ``val_profile`` / ``test_profile``
indices and held-out roots are refused by ``plan_rows`` (and so by train / finalize / check / behaviour). PPO init
seed per row: ``seed(cfg.seed, "matched-v3", "init", family, body, profile, root)`` (own lineage scope), every key
(init, +1 acceptance, +7 progress, selection) checked distinct across the grid and disjoint from every legacy key
(zoo, matched-v1 body_root, prospective / repair selection, matched_independent_v1, matched_scale_v2 up to 16 roots).

Reuse (no fork)
---------------
Training: ``train_matched_prospective.cmd_train`` with this spec (its ``TASK_FAMILY`` hook builds the v3 env and
programs): the train_matched PPO budget / config (ant 20M, walker 30M env steps, 10 epochs), the fixed prospective
rank rule over all epochs on 32 own selection resets, one acceptance evaluation, pass or fail final, no retry, the
scale_v2 array chunking / compile-once / resume / never-retrain-a-started-export rules. Finalize:
``train_matched_prospective.cmd_finalize`` (``matched_prospective.verify_row`` with the v3 program check). Check:
``train_matched_independent.cmd_check`` (the strict checker's ``load_row`` / ``check_rows`` with v3's program check
and the two-channel scorer ``matched_v3.score_row``) and this module's ``gate_stats``.

Response
--------
The strict checker's 0.1 s grid over the shared first 8 s (55 eligible bins, warm-up and push window excluded):
speed residual (m/s) and height residual (z / h0 - public), each centred over its live bins and divided by its
spread, concatenated (2 x 80 grid bins, 110 eligible entries); a bin is live only if live in both channels.
Comparisons need >= 0.6 x 110 = 66 overlapping live entries.

Pilot gate (``PilotGateConfig``; fixed in code before any data; fail-closed, write-once, all failures listed)
---------------------------------------------------------------------------------------------------------------
Per body: >= 85% of the planned rows valid (28 of 32) and every profile covered by >= 1 valid root. Within body on
the profiles with both roots valid: S[i, j] = mean over ordered root pairs of corr(i at ra, j at rb); cross body on
the profiles covered on both bodies, root-averaged; both need margin (identity mean - mean over all relabellings)
>= 0.3 and one-sided whole-profile permutation p <= 0.05. Permutations: exact enumeration up to 10 units (10! =
3.6M); above that Monte Carlo with 100,000 uniform relabellings from a fixed seed, p = (1 + #{stat >= observed}) /
(1 + 100,000) (16! = 2.1e13 cannot be enumerated; at p = 0.05 the Monte Carlo standard error is 0.0007, far below
the threshold's resolution, and the smallest attainable p is 1e-5). The margin's shuffle mean is the exact
expectation (mean of all S entries), not an estimate. Collapse check (the response must not be one channel): per
body the median share of the normalised response variance carried by height lies in [0.2, 0.8], AND each channel
alone, within body on the same profiles, reaches margin >= 0.15 with p <= 0.05.

Behaviour retrieval (``behaviour``; CPU, weights only at encode time)
--------------------------------------------------------------------
As scale_v2's ``behaviour``: first-layer Gram feature of the weights (frozen nominal port order); leave-one-root-out
profile identification (affine ridge on one-hot labels, primary; cosine 1-NN, secondary) and held-out-profile
response prediction (2 interleaved profile folds; ridge from weights to the achieved two-channel response; a
held-out row is identified among its fold's held-out profiles by correlation with their OTHER-root achieved curves).
Top-1 vs chance with whole-profile permutation p (leave-root-out: this module's exact / Monte Carlo test; held-out
profiles: exact within-fold relabellings). Needs a pinned gate sha256; a DO_NOT_FIT gate only with
``allow_failed_gate`` (labelled DIAGNOSTIC). Training rows of this grid only; never validation.
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import matched as M
from . import matched_independent as MI
from . import matched_prospective as MPV
from . import matched_scale_v2 as V2
from . import matched_v3 as V3

VERSION = "matched_v3_pilot"
NAMESPACE = "matched-v3"
BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
DEFAULT_N_PROFILES = 16
DEFAULT_K_ROOTS = 2
MINUTES_PER_ROW = {"ant": 10.0, "walker": 15.0}     # 2080 Ti estimates
DEFAULT_CHUNK = {"ant": 8, "walker": 8}              # rows per array task: ant 1.5 h, walker 2.2 h incl. setup
TASK_SETUP_MIN = 10.0
MAX_TASK_HOURS = 4.0
MAX_CONCURRENT = 8
EXACT_MAX_UNITS = 10
MC_DRAWS = 100_000
MC_SEED = 20261212
SCALE_V2_LEGACY_ROOTS = 16                           # scale_v2 keys checked up to this many roots
# opt-in LOCAL CPU run (``train_matched_v3.py local``): own root / ledger, never the cluster pilot's names.
# Minutes per row with 4 concurrent CPU workers, measured on an Apple M1 Max (10 cores, JAX 0.9.2 CPU) at 2f70c7d with
# the exact pilot config (one full PPO epoch + per-epoch evals + post-training eval timed; 1 worker: ant 28, walker 27)
LOCAL_VERSION = f"{VERSION}_local"
LOCAL_DEFAULT_WORKERS = 4
LOCAL_MINUTES_PER_ROW = {"ant": 36.5, "walker": 36.0}
LOCAL_TASK_SETUP_MIN = 1.0
CLUSTER_NAMES = (VERSION,)                           # runs/matched_v3_pilot, ledger/matched_v3_pilot (cluster job)


class PilotError(MI.IndependentError):
    """Fail-closed refusal (all problems listed)."""


@dataclass(frozen=True)
class PilotGateConfig:
    min_valid_frac: float = 0.85          # valid rows of the planned rows, per body
    min_covered_frac: float = 1.0         # profiles with >= 1 valid root, per body
    unit_min_roots: int = 2               # within-body unit = profile with >= 2 valid roots
    min_margin: float = 0.3               # within-body and cross-body, two-channel response
    alpha: float = 0.05
    exact_max_units: int = EXACT_MAX_UNITS
    mc_draws: int = MC_DRAWS
    mc_seed: int = MC_SEED
    min_height_share: float = 0.2         # collapse: median height share of the normalised response variance
    max_height_share: float = 0.8
    min_channel_margin: float = 0.15      # collapse: each channel alone, within body (and p <= alpha)


# ====================================================================== permutation tests

def mc_perm_test(S: np.ndarray, draws: int = MC_DRAWS, seed: int = MC_SEED) -> dict:
    """Statistic(pi) = mean_i S[i, pi(i)]; Monte Carlo over uniform relabellings (fixed seed); ties count against.
    The shuffle mean is exact (mean of all entries of S = expectation over uniform permutations)."""
    S = np.asarray(S, np.float64)
    k = S.shape[0]
    if k < 2:
        return {"ok": False, "reason": f"{k} units"}
    if not np.isfinite(S).all():
        return {"ok": False, "reason": "a required comparison lacks live overlap"}
    rng = np.random.default_rng(seed)
    obs = float(np.trace(S) / k)
    rows = np.arange(k)
    ge, done = 0, 0
    while done < draws:
        m = min(10_000, draws - done)
        P = rng.permuted(np.tile(rows, (m, 1)), axis=1)
        vals = S[rows[None, :], P].mean(1)
        ge += int((vals >= obs - 1e-12).sum())
        done += m
    shuffle = float(S.mean())
    return {"ok": True, "n_units": k, "method": "monte_carlo", "n_permutations": int(draws), "mc_seed": int(seed),
            "identity_stat": obs, "shuffle_mean": shuffle, "margin": obs - shuffle,
            "p_one_sided": (1 + ge) / (1 + draws), "min_attainable_p": 1.0 / (1 + draws),
            "matrix": S.round(6).tolist()}


def perm_test(S: np.ndarray, g: PilotGateConfig = PilotGateConfig()) -> dict:
    """Exact (scale_v2 ``perm_test``) up to ``exact_max_units``, Monte Carlo above."""
    S = np.asarray(S, np.float64)
    if S.shape[0] <= g.exact_max_units:
        res = V2.perm_test(S, g.exact_max_units)
        if res.get("ok"):
            res["method"] = "exact"
        return res
    return mc_perm_test(S, g.mc_draws, g.mc_seed)


def perm_rule(g: PilotGateConfig = PilotGateConfig()) -> str:
    return (f"whole-profile relabellings: exact enumeration for k <= {g.exact_max_units}; Monte Carlo with "
            f"{g.mc_draws} uniform permutations (seed {g.mc_seed}) above, p = (1 + #{{stat >= obs}}) / (1 + draws); "
            "margin uses the exact shuffle mean; ties count against")


# ====================================================================== legacy keys

@functools.lru_cache(maxsize=1)
def _static_legacy_keys() -> tuple[tuple[int, str], ...]:
    out = dict(MI.legacy_keys(None))
    for r in MI.plan_rows(full=True):
        for role in ("init_seed", "acceptance_key", "progress_key", "selection_seed"):
            out.setdefault(int(r[role]) % 2**31, f"matched_independent_v1 {role} {r['lineage_id']}")
    for r in V2.ScaleSpec(3, SCALE_V2_LEGACY_ROOTS).plan_rows():
        for role in ("init_seed", "acceptance_key", "progress_key", "selection_seed"):
            out.setdefault(int(r[role]) % 2**31, f"matched_scale_v2 {role} {r['lineage_id']}")
    return tuple(sorted(out.items()))


# ====================================================================== protocol spec

class V3PilotSpec:
    """The protocol object ``train_matched_prospective`` / ``matched_prospective.verify_row`` /
    ``train_matched_independent.cmd_check`` / ``matched_independent.load_new_rows`` read (as ``ScaleSpec``)."""

    VERSION = VERSION
    NAMESPACE = NAMESPACE
    SELECT_N = MI.SELECT_N
    NUM_EPOCHS = MI.NUM_EPOCHS
    RANK_RULE = MI.RANK_RULE
    TAG_PREFIX = "v3_pilot_epoch_"
    ROOT_MARKER = "v3_pilot_root.json"
    OUTCOMES_NAME = "v3_pilot_outcomes.json"
    OUTCOMES_KIND = "matched_v3_pilot_outcomes"
    GATE_NAME = "v3_pilot_gate.json"
    GATE_KIND = "matched_v3_pilot_gate"
    STAGING_DIR = "staging"
    RECORD_KEY = "v3_pilot"
    META_VERSION_KEY = "v3_pilot_version"
    LEDGER_TOKEN = "v3_pilot"
    ROOT_KIND = "matched_v3_pilot_root"
    ROW_FILES = MI.ROW_FILES
    FINALIZE_DISTINCT = MI.FINALIZE_DISTINCT
    ORIGINAL_ROOT_NAMES = MI.ORIGINAL_ROOT_NAMES + V2.V1_ROOT_NAMES + (V2.VERSION, V2.NAMESPACE)
    SMOKE_BANNER = MI.SMOKE_BANNER
    EXPECTED_ELIGIBLE_BINS = MI.EXPECTED_ELIGIBLE_BINS
    GATE = PilotGateConfig()
    TASK_FAMILY = V3.TaskFamily(V3.DEFAULT)
    BODIES = BODIES
    LOCAL_VERSION = LOCAL_VERSION
    choose_epoch = staticmethod(MPV.choose_epoch)
    rank_key = staticmethod(MPV.rank_key)
    sha256_file = staticmethod(MI.sha256_file)

    def __init__(self, n_profiles: int = DEFAULT_N_PROFILES, k_roots: int = DEFAULT_K_ROOTS):
        cfg = self.TASK_FAMILY.cfg
        train = V3.train_profiles(cfg)
        if not isinstance(n_profiles, int) or isinstance(n_profiles, bool) or not 2 <= n_profiles <= len(train):
            raise PilotError(f"n_profiles must be an integer in 2..{len(train)} (train profiles of the sealed "
                             f"manifest), got {n_profiles!r}")
        if not isinstance(k_roots, int) or isinstance(k_roots, bool) or not 2 <= k_roots <= cfg.n_train_roots:
            raise PilotError(f"k_roots must be an integer in 2..{cfg.n_train_roots} (train roots; roots >= "
                             f"{cfg.n_train_roots} are sealed heldout_root), got {k_roots!r}")
        self.N_PROFILES = n_profiles
        self.PROFILES = tuple(train[:n_profiles])
        self.ROOTS = tuple(range(k_roots))

    def __repr__(self):
        return f"V3PilotSpec(n_profiles={self.N_PROFILES}, k_roots={len(self.ROOTS)})"

    @property
    def MATCHED_CFG(self):
        return self.TASK_FAMILY.cfg

    # ---- ids, seeds
    def lineage_id(self, family: str, body: int, profile: int, root: int) -> str:
        return f"{self.NAMESPACE}/{family}/b{int(body):02d}/m{int(profile):02d}/r{int(root)}"

    def init_seed(self, family: str, body: int, profile: int, root: int) -> int:
        cfg = self.TASK_FAMILY.cfg
        return M._seed(cfg.seed, cfg.version, "init", family, int(body), int(profile), int(root))

    def selection_seed(self, lid: str, init_seed_: int) -> int:
        return MI.selection_seed(lid, init_seed_, spec=self)

    def checkpoint_tag(self, epoch: int) -> str:
        return f"{self.TAG_PREFIX}{int(epoch):02d}"

    def legacy_keys(self, manifest=None) -> dict[int, str]:
        out = dict(_static_legacy_keys())
        if manifest is not None:
            for k, v in MI.legacy_keys(manifest).items():
                out.setdefault(k, v)
        return out

    # ---- grid / plan
    def grid_problems(self, bodies, profiles, roots, cfg=None, full: bool = True) -> list[str]:
        fam_cfg = self.TASK_FAMILY.cfg
        bad = []
        if cfg is not None and getattr(cfg, "sha", lambda: None)() != fam_cfg.sha():
            bad.append(f"task config {getattr(cfg, 'sha', lambda: '?')()} != matched_v3 DEFAULT {fam_cfg.sha()}")
        try:
            man = V3.load_manifest(cfg=fam_cfg)
        except V3.V3Error as e:
            return bad + [str(e)]
        pool = len(man["profiles"])
        bodies = [(str(f), int(b)) for f, b in bodies]
        profiles, roots = list(profiles), list(roots)
        if len(set(bodies)) != len(bodies) or len(set(profiles)) != len(profiles) or len(set(roots)) != len(roots):
            bad.append("duplicate body, profile or root")
        for fb in bodies:
            if fb not in self.BODIES:
                bad.append(f"body {fb[0]}:{fb[1]} is not in the {self.VERSION} grid {self.BODIES}")
        for p in profiles:
            if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 0 <= int(p) < pool:
                bad.append(f"profile {p!r} is not in the sealed matched_v3 pool 0..{pool - 1}")
                continue
            s = man["profiles"][int(p)]["split"]
            if s != "train" or V3.profile_split(int(p), fam_cfg) != "train":
                bad.append(f"profile {p} is {s} (sealed: never trained, finalized or gated here)")
            elif int(p) not in self.PROFILES:
                bad.append(f"profile {p} is not in the pilot grid {list(self.PROFILES)}")
        for r in roots:
            if not isinstance(r, (int, np.integer)) or isinstance(r, bool) or r < 0:
                bad.append(f"root {r!r} is not an integer >= 0")
            elif V3.root_split(int(r), fam_cfg) != "train":
                bad.append(f"PPO root {r} is heldout_root (sealed: roots >= {fam_cfg.n_train_roots})")
            elif int(r) not in self.ROOTS:
                bad.append(f"root {r} is not in the pilot grid {list(self.ROOTS)}")
        if not (bodies and profiles and roots):
            bad.append("empty grid")
        if full and not bad and (sorted(bodies) != sorted(self.BODIES) or sorted(profiles) != sorted(self.PROFILES)
                                 or sorted(roots) != sorted(self.ROOTS)):
            bad.append(f"the pilot is exactly {self.BODIES} x profiles {list(self.PROFILES)} x roots {list(self.ROOTS)} "
                       f"(subsets only with --smoke)")
        return bad

    def plan_rows(self, bodies=None, profiles=None, roots=None, cfg=None, full: bool = True,
                  manifest=None) -> list[dict]:
        bodies = self.BODIES if bodies is None else bodies
        profiles = self.PROFILES if profiles is None else profiles
        roots = self.ROOTS if roots is None else roots
        bad = self.grid_problems(bodies, profiles, roots, cfg, full)
        if manifest is not None:
            for f, b in bodies:
                try:
                    M.check_train_body(f, b, manifest)
                except (ValueError, KeyError) as e:
                    bad.append(str(e))
        if bad:
            raise PilotError("v3 pilot grid refused:\n  " + "\n  ".join(bad))

        def mk(f, b, p, r):
            lid, seed = self.lineage_id(f, b, p, r), self.init_seed(f, b, p, r)
            split = V3.split_of(p, r, self.TASK_FAMILY.cfg)
            if split != "train":                          # unreachable after grid_problems
                raise PilotError(f"{lid} is {split}")
            return {"lineage_id": lid, "family": f, "body": b, "profile": p, "root": r, "split": split,
                    "init_seed": seed, "selection_seed": self.selection_seed(lid, seed),
                    "acceptance_key": seed % 2**31 + 1, "progress_key": seed % 2**31 + 7}

        full_rows = [mk(f, b, p, r) for f, b in self.BODIES for p in self.PROFILES for r in self.ROOTS]
        kb = MI.key_problems(full_rows, self.legacy_keys(manifest))
        if kb:
            raise PilotError("planned keys collide:\n  " + "\n  ".join(kb))
        want = {(str(f), int(b), int(p), int(r)) for f, b in bodies for p in profiles for r in roots}
        return [x for x in full_rows if (x["family"], x["body"], x["profile"], x["root"]) in want]

    def refuse_root(self, path) -> None:
        MI.refuse_root(path, spec=self)

    # ---- records
    def marker(self, smoke: bool, cfg=None) -> dict:
        c = self.TASK_FAMILY.cfg
        return {"kind": self.ROOT_KIND, "version": self.VERSION, "namespace": self.NAMESPACE, "task_family": c.version,
                "matched_config_sha": c.sha(), "manifest_sha256": V3.MANIFEST_SHA256,
                "seed_rule": "seed(cfg.seed, 'matched-v3', 'init', family, body, profile, root)",
                "bodies": [list(x) for x in self.BODIES], "profiles": list(self.PROFILES), "roots": list(self.ROOTS),
                "select_n": self.SELECT_N, "rank_rule": self.RANK_RULE, "tag_prefix": self.TAG_PREFIX,
                "smoke": bool(smoke)}

    def extra_meta(self, row: dict) -> dict:
        return {"v3_pilot": {"namespace": self.NAMESPACE, "task_family": self.TASK_FAMILY.cfg.version,
                             "manifest_sha256": V3.MANIFEST_SHA256,
                             "profile_split": V3.profile_split(int(row["profile"]), self.TASK_FAMILY.cfg)}}

    def outcomes_extra(self, rows: list[dict]) -> dict:
        return {"namespace": self.NAMESPACE, "task_family": self.TASK_FAMILY.cfg.version,
                "manifest_sha256": V3.MANIFEST_SHA256, "init_seeds": {r["lineage_id"]: r["init_seed"] for r in rows},
                "keys_checked": "distinct across the planned grid and disjoint from legacy, matched_independent_v1 "
                                "and matched_scale_v2 keys (plan_rows)"}

    def grid_args(self, a=None) -> str:
        s = f"--n-profiles {self.N_PROFILES} --k-roots {len(self.ROOTS)}"
        if a is not None and getattr(a, "smoke", False):
            s += f" --profiles {','.join(map(str, a.profiles))} --roots {','.join(map(str, a.roots))} --smoke"
        return s

    def next_command(self, a) -> str:
        return f"uv run --no-sync python scripts/train_matched_v3.py check --out {a.out} {self.grid_args(a)}"

    def gate_extra(self, a) -> dict:
        rep = {"v3": {"task_family": self.TASK_FAMILY.cfg.version, "manifest_sha256": V3.MANIFEST_SHA256,
                      "channels": list(V3.CHANNELS), "pilot_profiles": list(self.PROFILES),
                      "k_roots": len(self.ROOTS), "permutation_test": perm_rule(self.GATE),
                      "response": "per channel residual on the strict grid, centred over live bins and divided by "
                                  "the channel spread; speed bins then height bins (same eligible bins)"}}
        if getattr(a, "local", False):                # opt-in local CPU run: labelled in the gate itself
            sc = local_scope(self, getattr(a, "profiles", None), getattr(a, "roots", None))
            rep.update(sc, banner=" | ".join(x for x in (sc["local"]["note"], MI.SMOKE_BANNER if a.smoke else None)
                                             if x))
        return rep

    # ---- gate
    def perm_test(self, S: np.ndarray) -> dict:
        return perm_test(S, self.GATE)

    def gate_stats(self, curves: dict, families: list[str], profiles: list[int], roots: list[int], min_n: int,
                   n_planned_rows: int, g: PilotGateConfig | None = None) -> dict:
        return pilot_gate(curves, families, profiles, roots, min_n, n_planned_rows, self.GATE if g is None else g)


# ====================================================================== gate

def _within_matrix(curves: dict, f: str, units: list[int], root_pairs, min_n: int, sel=None) -> np.ndarray:
    def cur(p, r):
        c = curves[(f, p, r)]
        return c if sel is None else V3.split_curve(c)[sel]

    def sim(pi, pj):
        v = [MI.corr_overlap(cur(pi, ra), cur(pj, rb), min_n) for ra, rb in root_pairs
             if (f, pi, ra) in curves and (f, pj, rb) in curves]
        return float(np.mean(v)) if v else float("nan")
    return np.array([[sim(pi, pj) for pj in units] for pi in units])


def pilot_gate(curves: dict, families: list[str], profiles: list[int], roots: list[int], min_n: int,
               n_planned_rows: int, g: PilotGateConfig = PilotGateConfig()) -> dict:
    """``curves[(family, profile, root)]`` = two-channel response of a VALID row only (absent = not valid)."""
    if len(families) != 2 or len(roots) < 2:
        raise PilotError("the pilot gate is defined for two bodies x >= 2 independent roots")
    planned = len(profiles) * len(roots)
    pairs = [(ra, rb) for ra in roots for rb in roots if ra != rb]
    min_valid = math.ceil(g.min_valid_frac * planned - 1e-9)
    min_covered = math.ceil(g.min_covered_frac * len(profiles) - 1e-9)
    rep = MI.gate_core(curves, families, profiles, roots, min_n, n_planned_rows, min_valid=min_valid,
                       min_covered=min_covered, min_units=2, unit_min_roots=g.unit_min_roots, root_pairs=pairs,
                       min_margin=g.min_margin, alpha=g.alpha, perm_test=lambda S: perm_test(S, g),
                       gate_config=asdict(g), unit_rule="multi_root")
    n_ch = len(V3.CHANNELS)
    min_n_ch = int(math.ceil(min_n / n_ch))
    for f in families:
        units = rep["per_body"][f]["within_body"]["profiles"]
        shares = {f"m{p:02d}/r{r}": V3.height_share(curves[(f, p, r)]) for (ff, p, r) in sorted(curves) if ff == f}
        vals = [x for x in shares.values() if np.isfinite(x)]
        med = float(np.median(vals)) if vals else float("nan")
        ch = {"height_share_median": med, "height_share_rows": shares,
              "height_share_bounds": [g.min_height_share, g.max_height_share]}
        rep["gates"][f"channel_balance:{f}"] = bool(vals and g.min_height_share <= med <= g.max_height_share)
        for c in V3.CHANNELS:
            if len(units) >= 2:
                res = perm_test(_within_matrix(curves, f, units, pairs, min_n_ch, sel=c), g)
            else:
                res = {"ok": False, "reason": f"{len(units)} profiles with >= {g.unit_min_roots} valid roots"}
            res["profiles"] = units
            ch[f"within_body_{c}"] = res
            rep["gates"][f"channel_signal:{f}:{c}"] = bool(res.get("ok") and res["margin"] >= g.min_channel_margin
                                                          and res["p_one_sided"] <= g.alpha)
        rep["per_body"][f]["channels"] = ch
    rep["failed_gates"] = [k for k, v in rep["gates"].items() if not v]
    rep["decision"] = "FIT_ALLOWED" if not rep["failed_gates"] else "DO_NOT_FIT"
    rep["thresholds"] = {"min_valid_rows_per_body": min_valid, "min_covered_profiles": min_covered,
                         "min_margin": g.min_margin, "alpha": g.alpha, "min_overlap_entries": min_n,
                         "min_overlap_entries_per_channel": min_n_ch,
                         "height_share": [g.min_height_share, g.max_height_share],
                         "min_channel_margin": g.min_channel_margin, "root_pairs": "ordered (ra, rb), ra != rb",
                         "permutation_test": perm_rule(g),
                         "decision_meaning": "FIT_ALLOWED = pilot passed: expand the v3 family and fit readouts"}
    return rep


# ====================================================================== behaviour retrieval (decoder-free)

def verify_gate(root: Path, expect_gate_sha256: str, spec: V3PilotSpec, allow_smoke: bool = False,
                allow_failed_gate: bool = False) -> dict:
    root = Path(root)
    p = root / spec.GATE_NAME
    if not p.is_file():
        raise PilotError(f"no {spec.GATE_NAME} under {root}")
    if MI.sha256_file(p) != expect_gate_sha256:
        raise PilotError(f"{spec.GATE_NAME} sha256 != expected {expect_gate_sha256}")
    gate = json.loads(p.read_text())
    if gate.get("kind") != spec.GATE_KIND or gate.get("version") != spec.VERSION or gate.get("namespace") != spec.NAMESPACE:
        raise PilotError(f"not a {spec.VERSION} gate report")
    if gate.get("smoke") and not allow_smoke:
        raise PilotError("smoke gate (format check only); refused")
    if gate.get("decision") != "FIT_ALLOWED" and not allow_failed_gate:
        raise PilotError(f"gate decision {gate.get('decision')!r}: no readout (failed {gate.get('failed_gates')}); "
                         "a labelled diagnostic needs --allow-failed-gate")
    if gate.get("decision") not in ("FIT_ALLOWED", "DO_NOT_FIT"):
        raise PilotError(f"gate decision {gate.get('decision')!r} unknown")
    if MI.sha256_file(root / spec.OUTCOMES_NAME) != gate.get("outcomes_sha256"):
        raise PilotError(f"{spec.OUTCOMES_NAME} changed since the gate")
    elig = [t["lineage_id"] for t in gate["teachers"] if t["status"] == "ok"]
    plan = gate.get("plan") or {}
    n_plan = len(plan.get("bodies") or []) * len(plan.get("profiles") or []) * len(plan.get("roots") or [])
    if elig != gate.get("eligible") or len(gate["teachers"]) != n_plan:
        raise PilotError("gate eligible list / planned rows inconsistent")
    if not gate.get("smoke") and (sorted(plan["profiles"]) != sorted(spec.PROFILES)
                                  or sorted(plan["roots"]) != sorted(spec.ROOTS)):
        raise PilotError("gate plan != this spec's grid")
    bad = spec.grid_problems(plan["bodies"], plan["profiles"], plan["roots"], full=not gate.get("smoke"))
    if bad:
        raise PilotError("gate plan refused:\n  " + "\n  ".join(bad))
    return gate


def behaviour_retrieval(arts: dict, recs: dict, gate: dict, graphs: dict, spec: V3PilotSpec) -> dict:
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
        roots = sorted({R[l]["root"] for l in ls})
        out[f] = {"rows": len(ls), "profiles": profiles,
                  "rows_per_profile": {str(p): sum(R[l]["profile"] == p for l in ls) for p in profiles},
                  "leave_one_root_out": V2.identify_roots(X, R, profiles, roots, perm=spec.perm_test)
                  if len(profiles) >= 2 and len(roots) >= 2 else {"ok": False, "reason": f"{len(profiles)} profiles / "
                                                                                       f"{len(roots)} roots"},
                  "heldout_profile_response": V2.identify_profiles_response(X, R, resp, profiles, min_n)
                  if len(profiles) >= 4 else {"ok": False, "reason": f"{len(profiles)} profiles"}}
    return {"label": "TRAINING-ONLY: decoder-free behaviour identification on the v3 pilot's training rows; not "
                     "validation",
            "encoder_input": "Gram W1^T W1 of the policy weights in the frozen nominal port order (weights only)",
            "labels_and_references": "profile ids (labels) and achieved two-channel response curves on the strict "
                                     "checker grid (references); no simulator, reward, intended profile or run metadata",
            "permutation": {"leave_one_root_out": perm_rule(spec.GATE),
                            "heldout_profile_response": "exact within-fold whole-profile relabellings (scale_v2)"},
            "per_body": out}


def graphs_for(spec: V3PilotSpec) -> dict:
    from . import weight_ridge as WR

    graphs = {}
    for f, b in spec.BODIES:
        gr = spec.TASK_FAMILY.make_env(f, b).graph
        ok_, ak_ = WR.port_keys(gr)
        graphs[f] = {"graph_identity": gr.identity(), "obs_keys": ok_, "act_keys": ak_}
    return graphs


def run_behaviour(root: Path, expect_gate_sha256: str, out: Path, spec: V3PilotSpec, graphs: dict | None = None,
                  allow_smoke: bool = False, allow_failed_gate: bool = False, log=print) -> dict:
    from . import replica_factory as RF
    from . import weight_ridge as WR

    out = Path(out)
    path = out / "behaviour_retrieval.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are write-once")
    spec.refuse_root(out)
    t0 = time.time()
    gate = verify_gate(root, expect_gate_sha256, spec, allow_smoke, allow_failed_gate)
    graphs = graphs_for(spec) if graphs is None else graphs
    arts, recs = MI.load_new_rows(root, gate, graphs, {}, spec=spec)
    smoke = bool(gate.get("smoke"))
    failed = gate.get("decision") != "FIT_ALLOWED"
    rep = dict(behaviour_retrieval(arts, recs, gate, graphs, spec), version=VERSION,
               gate_sha256=expect_gate_sha256, gate_decision=gate.get("decision"),
               outcomes_sha256=gate["outcomes_sha256"], eligible=len(gate["eligible"]), smoke=smoke,
               banner=spec.SMOKE_BANNER if smoke else None,
               diagnostic=("DIAGNOSTIC: the pilot gate failed " + str(gate.get("failed_gates"))) if failed else None,
               grid=spec.marker(smoke), seconds=time.time() - t0, git_rev=WR.git_rev())
    out.mkdir(parents=True, exist_ok=True)
    RF._write_once(path, WR._jsonable(rep))
    for f, v in rep["per_body"].items():
        a_, b_ = v["leave_one_root_out"], v["heldout_profile_response"]
        fmt = lambda r: (f"{r['top1_hits']}/{r['n_scored']} (chance {r['chance_top1']:.3f}, p {r['p_one_sided']})"  # noqa
                         if r.get("n_scored") else "n/a")
        log(f"[v3_pilot] {f}: leave-one-root-out ridge "
            + (f"{fmt(a_['ridge'])} nn {fmt(a_['nn'])}" if "ridge" in a_ else a_.get("reason", "n/a"))
            + "; held-out profile response " + (fmt(b_) if "n_scored" in b_ else str(b_.get("reason"))))
    log(f"behaviour -> {path}")
    return rep


# ====================================================================== tasks / cost (scale_v2's)

task_table = V2.task_table
cost = V2.cost


# ====================================================================== opt-in local CPU run

def local_problems(out, ledger=None) -> list[str]:
    """A local run writes only to its own root / ledger: a name containing 'local', never the cluster pilot's
    ``matched_v3_pilot`` root / ledger names (so a later sync or the cluster job can never collide with it)."""
    bad = []
    for what, p in (("--out", out), ("--ledger", ledger)):
        if p is None:
            continue
        parts = Path(os.path.abspath(p)).parts
        if any(x in CLUSTER_NAMES for x in parts):
            bad.append(f"{what} {p}: '{VERSION}' is the cluster pilot's root / ledger name; a local run uses its own")
        if "local" not in Path(p).name:
            bad.append(f"{what} {p}: the final path component must contain 'local' (e.g. {LOCAL_VERSION})")
    return bad


def local_name(spec: "V3PilotSpec") -> str:
    """Default local root / ledger name: ``matched_v3_pilot_local`` for the whole pilot grid, ``..._pN`` (``_kK``)
    for a subset, so a subset and the full grid never share a root."""
    s = spec.LOCAL_VERSION
    if spec.N_PROFILES != DEFAULT_N_PROFILES:
        s += f"_p{spec.N_PROFILES}"
    if len(spec.ROOTS) != DEFAULT_K_ROOTS:
        s += f"_k{len(spec.ROOTS)}"
    return s


def local_scope(spec: "V3PilotSpec", profiles=None, roots=None) -> dict:
    """Gate label of a local run: LOCAL SUBSET unless the gated grid covers the whole default pilot grid
    (``profiles`` / ``roots``: the gated grid, default the spec's)."""
    profiles = list(spec.PROFILES if profiles is None else profiles)
    roots = list(spec.ROOTS if roots is None else roots)
    pilot = V3.train_profiles(spec.TASK_FAMILY.cfg)[:DEFAULT_N_PROFILES]
    subset = not (set(pilot) <= set(profiles) and set(range(DEFAULT_K_ROOTS)) <= set(roots))
    label = "LOCAL SUBSET" if subset else "LOCAL"
    note = (f"{label}: {len(spec.BODIES)} bodies x {len(profiles)} of the {DEFAULT_N_PROFILES} planned pilot profiles "
            f"x {len(roots)} roots, trained on local CPU with the planned rows' trainer, budget, seeds and keys; "
            "thresholds unchanged, valid-row and coverage fractions computed over this grid only; CPU numerics differ "
            "from the GPU job (rows are not bitwise replicas)")
    return {"scope": label, "local": {"label": label, "subset": subset, "profiles": profiles, "roots": roots,
                                      "pilot_profiles": list(pilot), "pilot_k_roots": DEFAULT_K_ROOTS, "note": note}}


def local_wall_hours(tasks: list[dict], workers: int, minutes: dict[str, float] = LOCAL_MINUTES_PER_ROW,
                     setup_min: float = LOCAL_TASK_SETUP_MIN) -> float:
    """Wall hours of ``tasks`` run in plan order by ``workers`` concurrent processes (each takes the next task)."""
    free = [0.0] * max(1, int(workers))
    for t in tasks:
        i = free.index(min(free))
        free[i] += setup_min / 60 + t["n_rows"] * minutes[t["family"]] / 60
    return round(max(free), 2)


__all__ = ["BODIES", "CLUSTER_NAMES", "DEFAULT_CHUNK", "DEFAULT_K_ROOTS", "DEFAULT_N_PROFILES", "LOCAL_DEFAULT_WORKERS",
           "LOCAL_MINUTES_PER_ROW", "LOCAL_VERSION", "MAX_CONCURRENT", "MAX_TASK_HOURS", "MINUTES_PER_ROW", "NAMESPACE",
           "PilotError", "PilotGateConfig", "V3PilotSpec", "VERSION", "behaviour_retrieval", "cost", "graphs_for",
           "local_name", "local_problems", "local_scope", "local_wall_hours", "mc_perm_test", "perm_rule", "perm_test",
           "pilot_gate", "run_behaviour", "task_table", "verify_gate"]
