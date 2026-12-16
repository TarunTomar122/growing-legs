"""matched_v3_halfcheetah: HalfCheetah b00 as the third body of the matched_v3 two-channel benchmark (opt-in).

What it adds (nothing existing changes: ``matched_v3``, its sealed manifest, hashes and the Ant / Walker rows are read
only)
--------------------------------------------------------------------------------------------------------------------
HalfCheetah b00 specialists on the SAME sealed profiles as the gated scale-up (``matched_v3_scale``), trained with the
Ant PPO settings (20M env steps, 10 epochs, discounting 0.97), the prospective epoch rule on 32 own selection resets
and one acceptance evaluation; then the 3-body admission matrix (Ant and Walker responses come from the pinned
v3_scale gate, HalfCheetah from this root) with a FIT_ALLOWED / DO_NOT_FIT verdict.

Cohorts (train profiles only; val_profile / test_profile and held-out roots are always refused)
-----------------------------------------------------------------------------------------------
Candidates = the train profiles whose four v3_scale rows (Ant, Walker x roots 0, 1) all passed the pinned gate, in
index order. ``pilot`` = the first 16 (32 rows); ``scale`` = all of them. Seeds depend only on (family, body, profile,
root), so a profile's rows have the same ids and keys in both cohorts. CONSEQUENCE: Ant / Walker validity, survival
and coverage on the cohort are 100% by selection; only HalfCheetah's are evidence.

Reuse (no fork)
---------------
``registered()`` adds HalfCheetah's control dt and nominal height to the lookup tables of ``matched_v3`` and the
strict checker for the duration of a call, so the program check, the response, the row scorer and ``load_row`` are
literally the matched_v3 code. ``HalfCheetahSpec`` is a ``matched_v3_scale.V3ScaleSpec`` (ids, keys, marker, grid
rules) that ``train_matched_prospective.cmd_train`` / ``cmd_finalize`` accept. HalfCheetah is planar like Walker: no
yaw, so the ``heading`` weight is 0 by the public program's own rule.

Body holdout (recorded, not hidden)
-----------------------------------
The frozen Day-2 zoo manifest (``splits/manifest.json``) lists HalfCheetah body 0 as a TEST morphology.
``matched.check_train_body`` would refuse it; this benchmark uses b00 by specification, so the check is not applied
and the body's zoo role is written to plan.json and every run.json. Models trained on these rows must not be scored
as if HalfCheetah b00 were an unseen zoo body.

3-body gate (``ADMISSION_GATE`` = matched_v3's ``PilotGateConfig`` with a valid-row floor of 87.5%)
-------------------------------------------------------------------------------------------------
Per body: valid rows >= 87.5% (28 of 32), every profile covered by >= 1 valid root, within-body two-channel margin
>= 0.3 with p <= 0.05, each channel alone within body >= 0.15 with p <= 0.05, median height share in [0.2, 0.8].
Per body pair: two-channel cross-body margin >= 0.3 with p <= 0.05, and a positive margin on speed alone AND on height
alone. These are ``matched_v3_pilot.pilot_gate`` on each of the three pairs plus the per-channel cross-body rule.
Margins there are identity mean - mean over relabellings; the matrix also reports matched - mismatched (off-diagonal)
correlation with a whole-profile bootstrap interval (10,000 draws; descriptive, not gated).
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import matched_independent as MI
from . import matched_v3 as V3
from . import matched_v3_pilot as P
from . import matched_v3_scale as MS

VERSION = "matched_v3_halfcheetah"
NAMESPACE = "matched-v3hc"
FAMILY, BODY = "halfcheetah", 0
BODIES: tuple[tuple[str, int], ...] = ((FAMILY, BODY),)
CONTROL_DT = 0.05
NOMINAL_HEIGHT = 0.634611                 # grounded home-pose torso height of b00 (m)
OBS_DIM, ACT_DIM = 20, 6
ACT_PORTS = ("bthigh_motor", "bshin_motor", "bfoot_motor", "fthigh_motor", "fshin_motor", "ffoot_motor")
ROOTS = (0, 1)
COHORTS = ("pilot", "scale")
PILOT_PROFILES = 16
PPO_FAMILY = "ant"                        # whose matched_v3_scale PPO settings HalfCheetah uses
MINUTES_PER_ROW = 6.3                     # 2080 Ti Ant rows, same dt and budget (an estimate until measured)
STRICT_SURVIVAL, STRICT_TRACK = 0.8, 0.35  # the trainer's acceptance thresholds (RunOptions, FAMILY_DEFAULTS)

THREE_BODIES = ("ant", "walker", FAMILY)
PAIRS = (("ant", FAMILY), ("walker", FAMILY), ("ant", "walker"))
ADMISSION_GATE = replace(P.PilotGateConfig(), min_valid_frac=0.875)
BOOT_DRAWS, BOOT_SEED = 10_000, 20261215
PLAN_NAME, PLAN_KIND = "plan.json", "matched_v3_halfcheetah_plan"
SUMMARY_NAME = "summary.txt"
SELECTION_NOTE = ("Ant / Walker rows were SELECTED to be valid (cohort = v3_scale profiles with all four rows passing), "
                  "so their validity, coverage and survival here are 100% by construction")


class HalfCheetahError(MS.ScaleError):
    """Fail-closed refusal (all problems listed)."""


# ====================================================================== matched_v3 wrappers

@contextlib.contextmanager
def registered():
    """HalfCheetah's dt / h0 in the body tables of ``matched_v3`` and the strict checker, for this block only."""
    added = []
    try:
        for table, value in ((V3.EXPECTED_DT, CONTROL_DT), (V3.NOMINAL_HEIGHT, NOMINAL_HEIGHT),
                             (V3.checker().EXPECTED_DT, CONTROL_DT)):
            if FAMILY not in table:
                table[FAMILY] = value
                added.append(table)
        yield
    finally:
        for table in added:
            table.pop(FAMILY, None)


def body_problems(env) -> list[str]:
    bad = []
    if not math.isclose(env.dt, CONTROL_DT, rel_tol=1e-9):
        bad.append(f"dt {env.dt} != {CONTROL_DT}")
    if abs(env.nominal_height - NOMINAL_HEIGHT) > 1e-5:
        bad.append(f"nominal height {env.nominal_height} != {NOMINAL_HEIGHT}")
    if (env.observation_size, env.action_size) != (OBS_DIM, ACT_DIM):
        bad.append(f"obs / act dims {env.observation_size} / {env.action_size} != {OBS_DIM} / {ACT_DIM}")
    ports = tuple(p.name for p in env.graph.act_ports)
    if ports != ACT_PORTS:
        bad.append(f"act ports {ports} != {ACT_PORTS}")
    return bad


def make_halfcheetah_env(impl: str = "jax", cfg: V3.MatchedV3Config = V3.DEFAULT):
    """Nominal HalfCheetah b00 with the matched_v3 public program installed; the body constants are asserted. The zoo
    manifest is deliberately not consulted (module docstring: body holdout)."""
    env = V3.make_matched_env(FAMILY, BODY, None, impl=impl, cfg=cfg)
    bad = body_problems(env)
    if bad:
        raise HalfCheetahError("HalfCheetah b00 differs from the planned body:\n  " + "\n  ".join(bad))
    return env


def halfcheetah_program(caps, profile: int, cfg: V3.MatchedV3Config = V3.DEFAULT, man: dict | None = None):
    """matched_v3's program (public schedule + both private tables) of a TRAIN profile."""
    s = V3.profile_split(profile, cfg)
    if s != "train":
        raise HalfCheetahError(f"profile {profile} is {s} (sealed: never trained here)")
    return V3.matched_program(caps, profile, cfg, man)


def expected_weights(cfg: V3.MatchedV3Config = V3.DEFAULT) -> dict[str, float]:
    return dict({k: float(v) for k, v in cfg.weights}, heading=0.0)      # planar: no yaw (as Walker)


def check_halfcheetah_program_json(prog: dict, profile: int, cfg: V3.MatchedV3Config = V3.DEFAULT,
                                   man: dict | None = None) -> list[str]:
    """``matched_v3.check_program_json`` with the planar (no heading) weights."""
    with registered():
        bad = V3.check_program_json(prog, FAMILY, profile, cfg, man)
    bad = [b for b in bad if b != "reward weights differ"]               # that rule knows only Walker as planar
    if {k: float(v) for k, v in (prog.get("weights") or {}).items()} != expected_weights(cfg):
        bad.append("reward weights differ")
    return bad


def halfcheetah_response_from_trace(v, z, alive, prog: dict, g=None, cfg: V3.MatchedV3Config = V3.DEFAULT,
                                    family: str = FAMILY) -> dict:
    """``matched_v3.response_from_trace`` for HalfCheetah (0.05 s steps, 80 bins of 0.1 s over 8 s, two channels)."""
    with registered():
        return V3.response_from_trace(v, z, alive, prog, family, V3.checker().StrictGates() if g is None else g, cfg)


def halfcheetah_intended_response(profile: int, g=None, cfg: V3.MatchedV3Config = V3.DEFAULT,
                                  man: dict | None = None) -> dict:
    with registered():
        return V3.intended_response(profile, FAMILY, V3.checker().StrictGates() if g is None else g, cfg, man)


class HalfCheetahTaskFamily(V3.TaskFamily):
    """matched_v3's trainer / verifier / checker hooks for HalfCheetah."""

    def make_env(self, family: str, body: int, zoo_manifest=None, impl: str = "jax"):
        if (family, int(body)) != (FAMILY, BODY):
            raise HalfCheetahError(f"{family} b{int(body):02d}: only {FAMILY} b{BODY:02d} is trained here")
        return make_halfcheetah_env(impl, self.cfg)

    def program(self, caps, profile: int):
        return halfcheetah_program(caps, profile, self.cfg)

    def check_program(self, program, family: str, profile: int) -> list[str]:
        return self.check_program_json(json.loads(json.dumps(program.to_json())), family, profile)

    def check_program_json(self, prog: dict, family: str, profile: int, cfg=None) -> list[str]:
        return check_halfcheetah_program_json(prog, profile, self.cfg)

    def score_row(self, row: dict, cfg, g) -> None:
        with registered():
            V3.score_row(row, self.cfg, g)


# ====================================================================== pinned v3_scale gate / cohorts

def load_v3_scale_gate(root, sha256: str, allow_failed_gate: bool = False) -> dict:
    """The gate report of the pinned matched_v3 scale-up (``matched_v3_pilot.verify_gate``; per-row statuses and
    achieved responses of Ant + Walker). A DO_NOT_FIT gate needs ``allow_failed_gate`` (then labelled DIAGNOSTIC)."""
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise HalfCheetahError("--v3-scale-gate-sha256 must be the 64-hex sha256 of the gate file")
    spec = MS.make_spec("train")
    gate = P.verify_gate(Path(root), sha256, spec, allow_failed_gate=allow_failed_gate)
    if (gate.get("config") or {}).get("sha") != V3.DEFAULT.sha() \
            or (gate.get("v3_scale") or {}).get("manifest_sha256") != V3.MANIFEST_SHA256:
        raise HalfCheetahError("v3_scale gate: task config or sealed manifest sha256 differs")
    return gate


def complete_v3_profiles(gate: dict, roots=ROOTS) -> list[int]:
    """Sorted train profiles with every Ant and Walker row x ``roots`` valid in the pinned gate."""
    ok = {(t["family"], int(t["profile"]), int(t["root"])) for t in gate["teachers"] if t["status"] == "ok"}
    out = sorted(p for p in {k[1] for k in ok} if all((f, p, r) in ok for f, _ in MS.BODIES for r in roots))
    bad = [p for p in out if V3.profile_split(p) != "train"]
    if bad:
        raise HalfCheetahError(f"v3_scale gate holds non-train profiles {bad}")
    return out


def cohort_profiles(gate: dict, cohort: str) -> list[int]:
    if cohort not in COHORTS:
        raise HalfCheetahError(f"cohort {cohort!r}: one of {COHORTS}")
    done = complete_v3_profiles(gate)
    need = PILOT_PROFILES if cohort == "pilot" else 2
    if len(done) < need:
        raise HalfCheetahError(f"{len(done)} complete v3_scale profiles < {need}")
    return done[:PILOT_PROFILES] if cohort == "pilot" else done


# ====================================================================== protocol spec

@functools.lru_cache(maxsize=1)
def _foreign_keys() -> tuple[tuple[int, str], ...]:
    """Every key of the v3 / v3b pilots, the scale-up, its validation grid and their own legacy set."""
    out = dict(MS._pilot_keys())
    for kind in ("scale", "val"):
        for k, v in MS._other_grid_keys(kind):
            out.setdefault(k, v)
    return tuple(sorted(out.items()))


class HalfCheetahSpec(MS.V3ScaleSpec):
    """HalfCheetah b00 x a fixed list of train profiles x roots 0, 1 (from a verified plan)."""

    VERSION = VERSION
    NAMESPACE = NAMESPACE
    BODIES = BODIES
    PPO_OVERRIDES: dict = {}
    TASK_FAMILY = HalfCheetahTaskFamily(V3.DEFAULT)
    SEED_SCOPE = "halfcheetah-init"
    TAG_PREFIX = "v3_hc_epoch_"
    ROOT_MARKER = "v3_halfcheetah_root.json"
    OUTCOMES_NAME = "outcomes.json"
    OUTCOMES_KIND = "matched_v3_halfcheetah_outcomes"
    GATE_NAME = "halfcheetah_3body_gate.json"
    GATE_KIND = "matched_v3_halfcheetah_3body_gate"
    RECORD_KEY = "v3_halfcheetah"
    META_VERSION_KEY = "v3_halfcheetah_version"
    LEDGER_TOKEN = "halfcheetah"
    ROOT_KIND = "matched_v3_halfcheetah_root"
    LOCAL_VERSION = f"{VERSION}_local"
    CLUSTER_NAMES = (VERSION,)
    ORIGINAL_ROOT_NAMES = MS.V3ScaleSpec.ORIGINAL_ROOT_NAMES + (MS.NAMESPACE, MS.VAL_NAMESPACE)
    FOREIGN_PREFIXES = MS.V3ScaleSpec.FOREIGN_PREFIXES + (MS.VERSION,)
    GATE = ADMISSION_GATE

    def __init__(self, profiles, cohort: str, v3_scale_gate_sha256: str, roots=ROOTS, plan_sha256: str | None = None,
                 zoo_body_role: str | None = None):
        self.PROFILES = tuple(profiles)
        self.N_PROFILES = len(self.PROFILES)
        self.ROOTS = tuple(roots)
        self.COHORT = cohort
        self.V3_SCALE_GATE_SHA256 = v3_scale_gate_sha256
        self.PLAN_SHA256 = plan_sha256
        self.ZOO_BODY_ROLE = zoo_body_role
        bad = self.grid_problems(self.BODIES, self.PROFILES, self.ROOTS)
        if bad:
            raise HalfCheetahError("HalfCheetah grid refused:\n  " + "\n  ".join(bad))

    def legacy_keys(self, manifest=None) -> dict[int, str]:
        out = dict(_foreign_keys())
        if manifest is not None:
            for k, v in MI.legacy_keys(manifest).items():
                out.setdefault(k, v)
        return out

    def plan_rows(self, bodies=None, profiles=None, roots=None, cfg=None, full: bool = True,
                  manifest=None) -> list[dict]:
        """``V3ScaleSpec.plan_rows`` without the zoo body-holdout refusal (module docstring); the zoo manifest's PPO
        keys are still checked for collisions."""
        rows = super().plan_rows(bodies, profiles, roots, cfg, full, manifest=None)
        if manifest is not None:
            kb = MI.key_problems(rows, MI.legacy_keys(manifest))
            if kb:
                raise HalfCheetahError("planned keys collide:\n  " + "\n  ".join(kb[:20]))
        return rows

    def _block(self) -> dict:
        return {"namespace": self.NAMESPACE, "task_family": self.TASK_FAMILY.cfg.version,
                "manifest_sha256": V3.MANIFEST_SHA256, "profile_split": "train", "cohort": self.COHORT,
                "v3_scale_gate_sha256": self.V3_SCALE_GATE_SHA256, "plan_sha256": self.PLAN_SHA256,
                "ppo_settings_of": PPO_FAMILY, "zoo_manifest_body_role": self.ZOO_BODY_ROLE}

    def marker(self, smoke: bool, cfg=None) -> dict:
        return dict(self._block(), kind=self.ROOT_KIND, version=self.VERSION,
                    matched_config_sha=self.TASK_FAMILY.cfg.sha(), seed_scope=self.SEED_SCOPE,
                    bodies=[list(x) for x in self.BODIES], profiles=list(self.PROFILES), roots=list(self.ROOTS),
                    select_n=self.SELECT_N, rank_rule=self.RANK_RULE, tag_prefix=self.TAG_PREFIX, smoke=bool(smoke))

    def next_command(self, a) -> str:
        return "(the 3-body gate follows in the same report command)"


# ====================================================================== plan

def build_plan(gate: dict, gate_sha256: str, cohort: str, ppo: dict, zoo_manifest, graph_identity: str | None = None,
               profiles=None) -> dict:
    """The immutable plan (deterministic: no timestamps / hosts). ``profiles`` (tests / audits): an explicit list in
    place of the cohort rule; it passes the same train-only checks."""
    profiles = cohort_profiles(gate, cohort) if profiles is None else list(profiles)
    role = zoo_body_role(zoo_manifest)
    spec = HalfCheetahSpec(profiles, cohort, gate_sha256, zoo_body_role=role)
    missing = sorted(set(profiles) - set(complete_v3_profiles(gate)))
    if missing:
        raise HalfCheetahError(f"profiles {missing} lack passing Ant + Walker partners in the v3_scale gate")
    rows = spec.plan_rows(manifest=zoo_manifest)
    return {"kind": PLAN_KIND, "version": VERSION, "namespace": NAMESPACE, "cohort": cohort,
            "manifest_sha256": V3.MANIFEST_SHA256, "matched_config_sha": V3.DEFAULT.sha(),
            "v3_scale_gate_sha256": gate_sha256, "v3_scale_gate_decision": gate["decision"],
            "v3_scale_failed_gates": list(gate.get("failed_gates") or []),
            "diagnostic": gate["decision"] != "FIT_ALLOWED",
            "n_complete_v3_scale_profiles": len(complete_v3_profiles(gate)),
            "profiles": [int(p) for p in profiles], "roots": list(spec.ROOTS),
            "body": {"family": FAMILY, "body": BODY, "control_dt": CONTROL_DT, "nominal_height": NOMINAL_HEIGHT,
                     "obs_dim": OBS_DIM, "act_dim": ACT_DIM, "act_ports": list(ACT_PORTS),
                     "graph_identity": graph_identity, "zoo_manifest_body_role": role},
            "ppo_config": dict(ppo), "select_n": spec.SELECT_N, "n_rows": len(rows), "rows": rows,
            "selection_note": SELECTION_NOTE}


def zoo_body_role(zoo_manifest) -> str:
    f = zoo_manifest.families[FAMILY]
    return "test" if BODY in f["test_bodies"] else "val" if BODY in f["val_bodies"] else "train"


def load_plan(out, zoo_manifest) -> tuple[dict, HalfCheetahSpec]:
    """plan.json and its spec; every planned row is re-derived (an edited plan is refused here or by the marker)."""
    path = Path(out) / PLAN_NAME
    if not path.is_file():
        raise HalfCheetahError(f"no {PLAN_NAME} under {out}: run `plan` first")
    plan = json.loads(path.read_text())
    if plan.get("kind") != PLAN_KIND or plan.get("version") != VERSION:
        raise HalfCheetahError(f"{path}: not a {VERSION} plan")
    if plan.get("manifest_sha256") != V3.MANIFEST_SHA256 or plan.get("matched_config_sha") != V3.DEFAULT.sha():
        raise HalfCheetahError(f"{path}: sealed manifest or task config differs")
    spec = HalfCheetahSpec(plan["profiles"], plan["cohort"], plan["v3_scale_gate_sha256"], plan["roots"],
                           MS.sha256_file(path), plan["body"]["zoo_manifest_body_role"])
    if spec.plan_rows(manifest=zoo_manifest) != plan["rows"]:
        raise HalfCheetahError(f"{path}: rows differ from the re-derived plan")
    return plan, spec


def shard_rows(rows: list[dict], task_index: int, num_tasks: int) -> list[dict]:
    """Contiguous balanced shard ``task_index`` of ``num_tasks`` (profile-major, so roots stay together)."""
    if not 1 <= num_tasks <= len(rows):
        raise HalfCheetahError(f"--num-tasks {num_tasks} not in 1..{len(rows)} (planned rows)")
    if not 0 <= task_index < num_tasks:
        raise HalfCheetahError(f"--task-index {task_index} not in 0..{num_tasks - 1}")
    return [rows[i] for i in np.array_split(np.arange(len(rows)), num_tasks)[task_index]]


# ====================================================================== 3-body admission matrix

ROW_REQUIREMENTS = ("missing", "metadata", "survival", "track", "action_parity", "duplicate", "incomplete_trace",
                    "insufficient_live", "collapsed", "off_profile", "finalize")


def row_requirement(row: dict) -> str | None:
    """First failed requirement of a strict-checker row (``rejected`` resolved into survival / track / parity)."""
    if row["status"] == "ok":
        return None
    fails = set(row.get("failures") or {}) or {row["status"]}
    if "rejected" in fails:
        fails.discard("rejected")
        s, t = row.get("survival"), row.get("mean_track")
        fails.add("survival" if s is None or not s >= STRICT_SURVIVAL else
                  "track" if t is None or not t >= STRICT_TRACK else "action_parity")
    return next((k for k in ROW_REQUIREMENTS if k in fails), row["status"])


def gate_body_rows(gate: dict, family: str, profiles, roots=ROOTS) -> list[dict]:
    """The pinned gate's rows of ``family`` on the cohort (``_curve`` = the stored achieved response)."""
    by = {(t["family"], int(t["profile"]), int(t["root"])): t for t in gate["teachers"]}
    out = []
    for p in profiles:
        for r in roots:
            t = dict(by[(family, int(p), int(r))])
            resp = t.pop("response", None)
            if resp is not None:
                t["_curve"] = np.array([np.nan if x is None else float(x) for x in resp], np.float64)
            out.append(t)
    return out


def _summary_stats(x) -> dict:
    a = np.array([float(v) for v in x if v is not None and np.isfinite(v)])
    return {"n": int(a.size), "median": float(np.median(a)) if a.size else None,
            "min": float(a.min()) if a.size else None}


def cross_matrix(curves: dict, fa: str, fb: str, profiles, roots, min_n: int, channel: str | None = None) -> np.ndarray:
    """Root-averaged cross-body response correlations, as ``matched_independent.gate_core`` (optionally one channel)."""
    def avg(f, p):
        c = np.mean(np.stack([curves[(f, p, r)] for r in roots if (f, p, r) in curves]), 0)
        return c if channel is None else V3.split_curve(c)[channel]
    A, B = [avg(fa, p) for p in profiles], [avg(fb, p) for p in profiles]
    return np.array([[MI.corr_overlap(x, y, min_n) for y in B] for x in A])


def bootstrap_margin(S: np.ndarray, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> dict:
    """Matched (diagonal) minus mismatched (different-profile) mean correlation; whole profiles resampled with
    replacement (a profile drawn twice is never counted as a mismatch of itself)."""
    S = np.asarray(S, np.float64)
    k = len(S)
    if k < 2 or not np.isfinite(S).all():
        return {"ok": False, "reason": f"{k} profiles" if k < 2 else "a required comparison lacks live overlap"}
    d = np.diag(S)
    off = S - np.diag(d)
    matched, mismatched = float(d.mean()), float(off.sum() / (k * (k - 1)))
    W = np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=draws).astype(np.float64)
    den = k * k - (W * W).sum(1)
    keep = den > 0                                        # den = 0: one profile drawn k times
    W, den = W[keep], den[keep]
    m = W @ d / k - ((W @ off) * W).sum(1) / den
    return {"ok": True, "n_profiles": k, "matched_corr": matched, "mismatched_corr": mismatched,
            "margin_vs_mismatched": matched - mismatched, "ci95": [float(x) for x in np.percentile(m, [2.5, 97.5])],
            "frac_draws_le_0": float((m <= 0).mean()), "draws": int(len(m)), "seed": int(seed)}


def _brief(res: dict) -> dict:
    keys = ("ok", "reason", "n_units", "identity_stat", "shuffle_mean", "margin", "p_one_sided", "method",
            "n_permutations")
    return {k: res[k] for k in keys if k in res}


def three_body_admission(rows_by_body: dict[str, list[dict]], profiles, roots=ROOTS,
                         g: P.PilotGateConfig = ADMISSION_GATE, boot_draws: int = BOOT_DRAWS) -> dict:
    """The admission matrix and verdict. ``rows_by_body[family]``: every planned row of the cohort with ``profile``,
    ``root``, ``status``, ``failures``, ``survival``, ``live_cover`` and, if valid, ``_curve`` (160-D response)."""
    profiles, roots = [int(p) for p in profiles], [int(r) for r in roots]
    want = sorted((p, r) for p in profiles for r in roots)
    for f in THREE_BODIES:
        if sorted((int(x["profile"]), int(x["root"])) for x in rows_by_body.get(f) or []) != want:
            raise HalfCheetahError(f"{f}: rows are not exactly the planned {len(profiles)} profiles x {roots}")
    sealed = [p for p in profiles if V3.profile_split(p) != "train"]
    if sealed:
        raise HalfCheetahError(f"profiles {sealed} are not train profiles")
    curves = {(f, int(x["profile"]), int(x["root"])): np.asarray(x["_curve"], np.float64)
              for f in THREE_BODIES for x in rows_by_body[f] if x["status"] == "ok"}
    CHK = V3.checker()
    sg = CHK.StrictGates()
    n_elig = int(CHK.grid_layout(sg, V3.DEFAULT.push_s)[1].sum())
    min_n_ch = int(math.ceil(sg.min_bin_cover * n_elig))
    min_n = min_n_ch * len(V3.CHANNELS)

    gates, per_body, pairs = {}, {}, {}
    for fa, fb in PAIRS:
        name = f"{fa}<->{fb}"
        sub = {k: c for k, c in curves.items() if k[0] in (fa, fb)}
        pg = P.pilot_gate(sub, [fa, fb], profiles, roots, min_n, 2 * len(profiles) * len(roots), g)
        for f in (fa, fb):
            per_body.setdefault(f, pg["per_body"][f])
        for k, v in pg["gates"].items():
            if k == "cross_body":
                gates[f"cross_body:{name}"] = v
            elif k != "all_planned_rows_accounted":       # exact row grids are required above
                gates.setdefault(k, v)
        both = pg["cross_body"]["profiles"]
        res = {"profiles": both, "two_channel": _brief(pg["cross_body"])}
        for ch in (None,) + V3.CHANNELS:
            S = cross_matrix(curves, fa, fb, both, roots, min_n if ch is None else min_n_ch, ch)
            key = "two_channel" if ch is None else ch
            if ch is not None:
                res[ch] = _brief(P.perm_test(S, g)) if len(both) >= 2 else {"ok": False, "reason": f"{len(both)} profiles"}
                gates[f"cross_body_positive:{name}:{ch}"] = bool(res[ch].get("ok") and res[ch]["margin"] > 0)
            res[key]["bootstrap"] = bootstrap_margin(S, boot_draws)
        pairs[name] = res

    bodies = {}
    for f in THREE_BODIES:
        rows, pb = rows_by_body[f], per_body[f]
        surv = [x.get("survival") for x in rows]
        failed = [(x, row_requirement(x)) for x in rows if x["status"] != "ok"]
        counts: dict[str, int] = {}
        for _, q in failed:
            counts[q] = counts.get(q, 0) + 1
        first = None
        if failed:
            x, q = min(failed, key=lambda t: ROW_REQUIREMENTS.index(t[1]) if t[1] in ROW_REQUIREMENTS else 99)
            why = "; ".join(str(y) for v in (x.get("failures") or {}).values() for y in v)
            first = {"requirement": q, "lineage_id": x.get("lineage_id"), "reason": why}
        body_gates = [k for k in gates if f in k.split(":")[1:]]
        n_ok_surv = sum(s is not None and s >= STRICT_SURVIVAL for s in surv)
        bodies[f] = {
            "valid_rows": pb["valid"], "planned_rows": pb["planned"], "valid_frac": pb["valid"] / pb["planned"],
            "complete_profiles": pb["complete_profiles"], "uncovered_profiles": pb["uncovered_profiles"],
            "survival": dict(_summary_stats(surv), threshold=STRICT_SURVIVAL,
                             frac_of_planned_at_threshold=n_ok_surv / len(rows)),
            "live_cover": dict(_summary_stats([x.get("live_cover") for x in rows]), threshold=sg.min_bin_cover),
            "failed_requirement_counts": counts, "first_failed_requirement": first,
            "failed_gates": [k for k in body_gates if not gates[k]],
            "within_body": {"two_channel": _brief(pb["within_body"]),
                            **{c: _brief(pb["channels"][f"within_body_{c}"]) for c in V3.CHANNELS}},
            "height_share_median": pb["channels"]["height_share_median"]}
    complete = [p for p in profiles if all((f, p, r) in curves for f in THREE_BODIES for r in roots)]
    failed_gates = [k for k, v in gates.items() if not v]
    return {"decision": "DO_NOT_FIT" if failed_gates else "FIT_ALLOWED", "failed_gates": failed_gates, "gates": gates,
            "bodies": bodies, "pairs": pairs, "profiles": profiles, "roots": roots,
            "complete_3body_profiles": complete, "n_complete_3body_profiles": len(complete),
            "gate_config": dict(g.__dict__), "permutation_test": P.perm_rule(g),
            "thresholds": {"min_valid_rows_per_body": math.ceil(g.min_valid_frac * len(want) - 1e-9),
                           "min_overlap_entries": min_n, "min_overlap_entries_per_channel": min_n_ch,
                           "eligible_bins": n_elig},
            "statistical_unit": "whole profile (reset trials averaged, never counted)", "note": SELECTION_NOTE}


def _f(x, fmt="+.3f") -> str:
    return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)


def render_summary(rep: dict) -> str:
    """summary.txt: the admission matrix, the three pairs and the verdict."""
    adm = rep["admission"]
    n = len(adm["profiles"])
    L = [f"matched_v3 3-body admission matrix ({rep['cohort']} cohort: {n} train profiles x roots {adm['roots']})"]
    L += [f"*** {b} ***" for b in rep.get("banners") or []]
    L += [f"complete 6/6 three-body profiles: {adm['n_complete_3body_profiles']}/{n}", ""]
    head = ["requirement"] + list(THREE_BODIES)
    B = [adm["bodies"][f] for f in THREE_BODIES]

    def margin(b, c):
        r = b["within_body"][c]
        return f"{_f(r['margin'])} p={r['p_one_sided']:.2g}" if r.get("ok") else "n/a"
    table = [head,
             ["valid / planned rows"] + [f"{b['valid_rows']}/{b['planned_rows']}" for b in B],
             ["complete 2-root profiles"] + [f"{len(b['complete_profiles'])}/{n}" for b in B],
             ["survival median / min"] + [f"{_f(b['survival']['median'], '.3f')} / {_f(b['survival']['min'], '.3f')}"
                                          for b in B],
             [f"survival >= {STRICT_SURVIVAL} (of planned)"] + [f"{b['survival']['frac_of_planned_at_threshold']:.3f}"
                                                                for b in B],
             ["live-bin cover median / min"] + [f"{_f(b['live_cover']['median'], '.3f')} / "
                                                f"{_f(b['live_cover']['min'], '.3f')}" for b in B],
             ["within-body margin, speed"] + [margin(b, "speed") for b in B],
             ["within-body margin, height"] + [margin(b, "height") for b in B],
             ["within-body margin, combined"] + [margin(b, "two_channel") for b in B],
             ["height share (median)"] + [_f(b["height_share_median"], ".3f") for b in B],
             ["first failed row requirement"] + [(b["first_failed_requirement"] or {}).get("requirement", "none")
                                                 for b in B]]
    w = [max(len(r[i]) for r in table) for i in range(len(head))]
    L += ["  ".join(x.ljust(w[i]) for i, x in enumerate(r)).rstrip() for r in table]
    for f, b in zip(THREE_BODIES, B):
        q = b["first_failed_requirement"]
        if q:
            L.append(f"  {f}: {b['failed_requirement_counts']}; first: {q['lineage_id']}: {q['reason'][:200]}")
    L += ["", "cross-body alignment (margin = matched - mean over relabellings, the gated statistic; "
              "diff = matched - mismatched profiles, bootstrap 95% CI)"]
    for name, r in adm["pairs"].items():
        for c in ("two_channel",) + V3.CHANNELS:
            x, b = r[c], r[c].get("bootstrap") or {}
            label = f"  {name:26s} {'combined' if c == 'two_channel' else c:9s}"
            if x.get("ok") and b.get("ok"):
                L.append(f"{label} matched {_f(b['matched_corr'])}  margin {_f(x['margin'])} p={x['p_one_sided']:.2g}  "
                         f"diff {_f(b['margin_vs_mismatched'])} [{_f(b['ci95'][0])}, {_f(b['ci95'][1])}]  "
                         f"k={x['n_units']}")
            else:
                L.append(f"{label} FAIL: {x.get('reason') or b.get('reason')}")
    L += ["", f"note: {adm['note']}", f"failed gates: {rep['failed_gates'] or 'none'}", f"VERDICT: {rep['decision']}"]
    return "\n".join(L) + "\n"


__all__ = ["ACT_PORTS", "ADMISSION_GATE", "BODIES", "COHORTS", "CONTROL_DT", "HalfCheetahError", "HalfCheetahSpec",
           "HalfCheetahTaskFamily", "NAMESPACE", "NOMINAL_HEIGHT", "PAIRS", "PLAN_NAME", "THREE_BODIES", "VERSION",
           "bootstrap_margin", "build_plan", "check_halfcheetah_program_json", "cohort_profiles",
           "complete_v3_profiles", "cross_matrix", "gate_body_rows", "halfcheetah_intended_response",
           "halfcheetah_program", "halfcheetah_response_from_trace", "load_plan", "load_v3_scale_gate",
           "make_halfcheetah_env", "registered", "render_summary", "row_requirement", "shard_rows",
           "three_body_admission", "zoo_body_role"]
