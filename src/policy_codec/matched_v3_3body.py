"""matched_v3 3-body registry: one explicit, fail-closed family -> spec table for Ant, Walker and HalfCheetah b00.

Why
---
The 2-body modules look a body's control step up in ``matched_v3.EXPECTED_DT`` (Ant and Walker only).
``wall1_fable_screen.bin_u`` does so with ``.get(family, 0.0)``: for HalfCheetah it silently uses dt = 0, which places
every achieved-curve bin dt / 2 = 25 ms late. Here every lookup goes through ``get_family_spec``, which raises
``ValueError`` on an unknown family. Nothing in ``matched_v3`` (its sealed manifest included) or the 2-body modules
changes; HalfCheetah's entries exist in their tables only inside ``matched_v3_halfcheetah.registered()``.

PPO fields
----------
``gamma`` / ``unroll_length`` / ``reward_scaling``: settings for training a code-conditioned actor ON this body (Wall
#2). ``ppo_preset``: the settings the matched_v3 specialists themselves were trained with (a test pins them to the
trainer). They differ on Walker, whose specialists used unroll 10 and reward scale 1; the 40 / 0.1 override is passed
explicitly to ``wall2_rl_decoder.ppo_config`` (its own defaults are 10 / 1.0).

Cohort (``load_3body_cohort``)
------------------------------
Ant + Walker rows from the pinned v3_scale gate, HalfCheetah rows from the pinned 3-body gate of the same v3_scale gate.
The profile split is v3_scale's own (``wall2_rl_decoder.rl_splits``: 139 fit / 52 dev, or 110 / 29 inside fit), never
re-drawn from the HalfCheetah rows. A profile is used only as a complete 6/6 triplet (3 bodies x roots 0, 1); a missing or
gate-failed row refuses the cohort unless ``require_complete_triplets=False``, which drops the whole profile and records
it. Only train-split profiles are ever read; profiles outside the requested split are not loaded for HalfCheetah and
have no target extracted for any body.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import matched_v3 as V3
from . import matched_v3_halfcheetah as HC

VERSION = "matched-v3-3body-v1"
FAMILIES_3BODY = ("ant", "walker", "halfcheetah")
ROOTS = (0, 1)
CYCLE_S = 8.0
N_DEV, N_HOLDOUT = 52, 29
SPLITS_3BODY = ("fit", "inner", "fit_dev")
STANDARD_COUNTS = {"fit": (139, 0), "inner": (110, 29), "fit_dev": (139, 52)}
HC_ROLE_NOTE = ("HalfCheetah b00 is a TRAINED morphology in the 3-body matched_v3 experiment, not an unseen body. The "
                "legacy zoo manifest lists it as a held-out test body; no result on it may be reported as transfer to an "
                "unseen morphology")


class ThreeBodyError(ValueError):
    """Fail-closed refusal (all problems listed)."""


# ====================================================================== family registry

def _preset(**kw) -> Mapping:
    base = dict(width=64, num_envs=1024, num_timesteps=20_000_000, num_evals=11, episode_length=1000, unroll_length=10,
                batch_size=512, num_minibatches=16, updates_per_batch=4, learning_rate=3e-4, entropy_cost=1e-2,
                discounting=0.97, reward_scaling=1.0, gae_lambda=0.95, clipping_epsilon=0.3)
    return MappingProxyType(dict(base, **kw))


def _env_matched_v3(family: str, impl: str, cfg: V3.MatchedV3Config):
    return V3.make_matched_env(family, 0, None, impl=impl, cfg=cfg)


def _env_halfcheetah(family: str, impl: str, cfg: V3.MatchedV3Config):
    with HC.registered():
        return HC.make_halfcheetah_env(impl, cfg)


@dataclass(frozen=True)
class FamilySpec:
    family: str
    body: int
    control_dt: float                 # s
    nominal_height: float             # m (grounded home-pose torso height h0)
    obs_dim: int
    act_dim: int
    act_ports: tuple[str, ...]        # canonical actuator order of the frozen graph
    gamma: float
    unroll_length: int
    reward_scaling: float
    ppo_preset: Mapping
    env_factory: Callable = field(repr=False)

    def to_json(self) -> dict:
        return {"family": self.family, "body": self.body, "control_dt": self.control_dt,
                "nominal_height": self.nominal_height, "obs_dim": self.obs_dim, "act_dim": self.act_dim,
                "act_ports": list(self.act_ports), "gamma": self.gamma, "unroll_length": self.unroll_length,
                "reward_scaling": self.reward_scaling, "ppo_preset": dict(self.ppo_preset)}


# obs_dim counts every port of the frozen matched_v3 graph, task cues included (Ant 27 + 5, planar bodies 17 + 3)
_SPECS: Mapping[str, FamilySpec] = MappingProxyType({
    "ant": FamilySpec("ant", 0, V3.EXPECTED_DT["ant"], V3.NOMINAL_HEIGHT["ant"], 32, 8,
                      ("fl_hip_motor", "fl_ankle_motor", "fr_hip_motor", "fr_ankle_motor", "bl_hip_motor",
                       "bl_ankle_motor", "br_hip_motor", "br_ankle_motor"),
                      0.97, 10, 1.0, _preset(), _env_matched_v3),
    "walker": FamilySpec("walker", 0, V3.EXPECTED_DT["walker"], V3.NOMINAL_HEIGHT["walker"], 20, 6,
                         ("hip_right_motor", "knee_right_motor", "ankle_right_motor", "hip_left_motor",
                          "knee_left_motor", "ankle_left_motor"),
                         0.997, 40, 0.1, _preset(num_timesteps=30_000_000, discounting=0.997), _env_matched_v3),
    HC.FAMILY: FamilySpec(HC.FAMILY, HC.BODY, HC.CONTROL_DT, HC.NOMINAL_HEIGHT, HC.OBS_DIM, HC.ACT_DIM, HC.ACT_PORTS,
                          0.97, 10, 1.0, _preset(), _env_halfcheetah),
})


def get_family_spec(family: str) -> FamilySpec:
    if not isinstance(family, str) or family not in _SPECS:
        raise ThreeBodyError(f"unknown family {family!r}: one of {FAMILIES_3BODY}")
    return _SPECS[family]


def expected_dt_3body(family: str) -> float:
    return float(get_family_spec(family).control_dt)


def nominal_height_3body(family: str) -> float:
    return float(get_family_spec(family).nominal_height)


def target_clock_times_3body(family: str, n_bins: int = 64) -> np.ndarray:
    """(n_bins,) seconds in [0, 8): the mean simulator time of the control steps averaged into each of ``n_bins`` equal
    bins of the 8 s cycle, (i + 0.5) * 8 / n_bins - control_dt / 2. Divided by 8 it is ``wall1_fable_screen.bin_u``
    bit for bit on Ant and Walker. The achieved curves have 80 bins: pass ``n_bins=80`` to place them on the clock."""
    dt = expected_dt_3body(family)
    n = int(n_bins)
    if n < 1:
        raise ThreeBodyError(f"n_bins {n_bins}: >= 1")
    gs = CYCLE_S / n
    return CYCLE_S * np.mod(((np.arange(n) + 0.5) * gs - dt / 2.0) / CYCLE_S, 1.0)      # x 8 is exact in binary


def env_problems(env, spec: FamilySpec) -> list[str]:
    bad = []
    if not math.isclose(float(env.dt), spec.control_dt, rel_tol=1e-9):
        bad.append(f"control dt {env.dt} != {spec.control_dt}")
    if not math.isclose(float(env.nominal_height), spec.nominal_height, rel_tol=1e-5):
        bad.append(f"nominal height {env.nominal_height} != {spec.nominal_height}")
    if (env.observation_size, env.action_size) != (spec.obs_dim, spec.act_dim):
        bad.append(f"obs / act dims {env.observation_size} / {env.action_size} != {spec.obs_dim} / {spec.act_dim}")
    return bad + graph_problems(env.graph, spec)


def graph_problems(graph, spec: FamilySpec) -> list[str]:
    """The graph is ``spec``'s body in canonical port order with the exact sibling-branch tags."""
    from . import branch_tags as BT
    from .adapt import EXPECTED_GRAPH_IDENTITY

    bad = []
    if graph.family != spec.family:
        bad.append(f"graph family {graph.family!r} != {spec.family!r}")
    if (graph.obs_dim, graph.act_dim) != (spec.obs_dim, spec.act_dim):
        bad.append(f"graph dims {graph.obs_dim} / {graph.act_dim} != {spec.obs_dim} / {spec.act_dim}")
    ports = tuple(p.name for p in graph.act_ports)
    if ports != spec.act_ports:
        bad.append(f"act ports {ports} != {spec.act_ports}")
    want = EXPECTED_GRAPH_IDENTITY.get(spec.family)      # HalfCheetah's is bound to the plan of the loaded cohort
    if want is not None and graph.identity() != want:
        bad.append("graph identity != the frozen matched graph")
    tags = BT.persisted(graph)
    if tags is None or not np.array_equal(tags, BT.body_tags(graph)):
        bad.append("graph.params branch_tags missing or != the tags recomputed from the graph")
    return bad


def make_env_3body(family: str, impl: str = "jax", cfg: V3.MatchedV3Config = V3.DEFAULT):
    """The nominal b00 body with the matched_v3 public program; every registered constant is checked."""
    spec = get_family_spec(family)
    env = spec.env_factory(spec.family, impl, cfg)
    bad = env_problems(env, spec)
    if bad:
        raise ThreeBodyError(f"{family}: environment != the registered spec:\n  " + "\n  ".join(bad))
    return env


@functools.lru_cache(maxsize=None)
def build_graph_3body(family: str):
    """The frozen b00 morphology graph (branch tags in ``graph.params['branch_tags']``, canonical port order)."""
    return make_env_3body(family).graph


def branch_tags_3body(family: str) -> np.ndarray:
    """(act_dim, depth) sibling-branch tags of the actuator ports in canonical order."""
    from . import branch_tags as BT

    return BT.port_tags(build_graph_3body(family))[1]


# ====================================================================== splits / triplets

def keys_3body(profiles) -> list[tuple[str, int, int]]:
    """(family, profile, root) of every body and root, in a fixed order."""
    return [(f, p, r) for f in FAMILIES_3BODY for p in sorted({int(p) for p in profiles}) for r in ROOTS]


def split_profiles_3body(complete, split: str, n_dev: int = N_DEV, n_holdout: int = N_HOLDOUT) -> dict:
    """v3_scale's own profile split. ``complete``: ALL its complete Ant + Walker profiles. ``fit``: the fit profiles alone;
    ``inner``: 110 inner-fit / 29 inner-val (dev dropped); ``fit_dev``: 139 fit / 52 dev."""
    from . import wall2_rl_decoder as R

    if split not in SPLITS_3BODY:
        raise ThreeBodyError(f"split {split!r}: one of {SPLITS_3BODY}")
    sp = R.rl_splits(complete, "inner" if split == "inner" else "dev", n_dev, n_holdout)
    fit, held = list(sp["train"]), [] if split == "fit" else list(sp["heldout"])
    return {"split": split, "fit": fit, "eval": held, "standard": (len(fit), len(held)) == STANDARD_COUNTS[split]}


@dataclass
class Row3Body:
    key: str                          # lineage id
    family: str
    profile: int
    root: int
    policy_identity: str
    art: object                       # clean PolicyArtifact
    trace_sha256: str | None = None   # pinned speed_trace.npz behind this row's achieved target


@dataclass
class Cohort3Body:
    """Complete 6/6 triplets only. ``targets``: {key: (y160, live160)} achieved residuals, speed (m/s) then height (x h0)
    on the 80 checker bins, 0 where dead."""
    split: str
    fit_profiles: list[int]
    eval_profiles: list[int]
    rows: dict
    targets: dict
    metadata: dict

    def keys(self, profiles=None) -> list:
        return keys_3body([*self.fit_profiles, *self.eval_profiles] if profiles is None else profiles)


def assemble_cohort(rows: dict, targets: dict, complete, split: str, *, reasons: dict | None = None,
                    require_complete_triplets: bool = True, n_dev: int = N_DEV, n_holdout: int = N_HOLDOUT,
                    metadata: dict | None = None) -> Cohort3Body:
    """The triplet guard (pure; no file access). ``complete``: v3_scale's complete profiles, which define the split.
    ``reasons``: {key: why that row is absent} for the refusal message."""
    sp = split_profiles_3body(complete, split, n_dev, n_holdout)
    want = [*sp["fit"], *sp["eval"]]
    if set(sp["fit"]) & set(sp["eval"]):
        raise ThreeBodyError("fit and evaluation profiles overlap")
    sealed = [p for p in want if V3.profile_split(int(p)) != "train"]
    if sealed:
        raise ThreeBodyError(f"sealed profiles {sealed[:8]} (v3_val / test are never read here)")
    missing = [k for k in keys_3body(want) if k not in rows or k not in targets]
    if missing and require_complete_triplets:
        n = {f: sum(k[0] == f for k in missing) for f in FAMILIES_3BODY}
        why = [f"{f} m{p} r{r}: {(reasons or {}).get((f, p, r), 'missing')}" for f, p, r in missing[:12]]
        raise ThreeBodyError(f"incomplete 6/6 triplets on split {split!r}: {len(missing)} rows absent {n} over "
                             f"{len({k[1] for k in missing})} of {len(want)} profiles:\n  " + "\n  ".join(why))
    drop = {k[1] for k in missing}
    fit, ev = ([p for p in sp[s] if p not in drop] for s in ("fit", "eval"))
    if not fit or (sp["eval"] and not ev):
        raise ThreeBodyError(f"no complete 6/6 triplet left on split {split!r} (fit {len(fit)}, eval {len(ev)})")
    keys = keys_3body([*fit, *ev])
    bad = [f"{k}: row is {rows[k].family} m{rows[k].profile} r{rows[k].root}" for k in keys
           if (rows[k].family, int(rows[k].profile), int(rows[k].root)) != k]
    ids: dict = {}
    for k in keys:
        if rows[k].policy_identity in ids:
            bad.append(f"{k}: same policy identity as {ids[rows[k].policy_identity]}")
        ids[rows[k].policy_identity] = k
    if bad:
        raise ThreeBodyError("cohort rows refused:\n  " + "\n  ".join(bad[:20]))
    meta = dict(metadata or {}, version=VERSION, split=split, families=list(FAMILIES_3BODY), roots=list(ROOTS),
                n_fit_profiles=len(fit), n_eval_profiles=len(ev), n_rows=len(keys),
                standard_split=bool(sp["standard"] and not drop), dropped_incomplete_profiles=sorted(drop),
                require_complete_triplets=bool(require_complete_triplets), halfcheetah_b00_is_trained_morphology=True,
                halfcheetah_b00_role=HC_ROLE_NOTE, manifest_sha256=V3.MANIFEST_SHA256)
    return Cohort3Body(split, fit, ev, {k: rows[k] for k in keys}, {k: targets[k] for k in keys}, meta)


# ====================================================================== pinned loaders

def _need_sha(name: str, sha) -> str:
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ThreeBodyError(f"{name} must be the 64-hex sha256 of the gate file")
    return sha


def load_halfcheetah_gate(root, sha256: str, v3_scale_gate_sha256: str, allow_failed_gate: bool = False) -> dict:
    """The FINAL 3-body gate of a HalfCheetah root, pinned by sha256 and bound to the same v3_scale gate, the sealed
    manifest, its plan and its outcomes."""
    from .label_decoder import sha256_file

    root, S = Path(root), HC.HalfCheetahSpec
    p = root / S.GATE_NAME
    _need_sha("hc_gate_sha256", sha256)
    if not p.is_file():
        raise ThreeBodyError(f"no {S.GATE_NAME} under {root}")
    if sha256_file(p) != sha256:
        raise ThreeBodyError(f"{p}: sha256 != the pinned hc_gate_sha256")
    g = json.loads(p.read_text())
    bad = []
    if (g.get("kind"), g.get("version"), g.get("namespace")) != (S.GATE_KIND, S.VERSION, S.NAMESPACE):
        bad.append(f"not a {S.VERSION} gate report")
    if g.get("interim") is not False:
        bad.append("interim gate (rows can still be trained)")
    if g.get("decision") not in ("FIT_ALLOWED", "DO_NOT_FIT"):
        bad.append(f"unknown decision {g.get('decision')!r}")
    elif g["decision"] != "FIT_ALLOWED" and not allow_failed_gate:
        bad.append(f"decision DO_NOT_FIT (failed {g.get('failed_gates')}); needs allow_failed_hc_gate (DIAGNOSTIC)")
    if g.get("v3_scale_gate_sha256") != v3_scale_gate_sha256:
        bad.append("made from another v3_scale gate")
    if g.get("manifest_sha256") != V3.MANIFEST_SHA256 or (g.get("config") or {}).get("sha") != V3.DEFAULT.sha():
        bad.append("sealed manifest or task config differs")
    for name, key in ((HC.PLAN_NAME, "plan_sha256"), (S.OUTCOMES_NAME, "outcomes_sha256")):
        if not (root / name).is_file() or sha256_file(root / name) != g.get(key):
            bad.append(f"{name} missing or changed since the gate")
    if [t["lineage_id"] for t in g.get("teachers") or [] if t.get("status") == "ok"] != g.get("eligible"):
        bad.append("eligible list != the rows with status ok")
    if bad:
        raise ThreeBodyError(f"{p} refused:\n  " + "\n  ".join(bad))
    return g


def _achieved(rows: dict, families, profiles, root, resp: dict, pins: dict) -> dict:
    """{key: (y160, live160)} from the hash-pinned traces, accepted against the gate curves (never intended knots).
    Sets each row's ``trace_sha256``."""
    from . import wall1_v6_beh_encoder as E6
    from . import wall2_rl_decoder as R

    src = [d for f in families for d in R.source_dicts(rows, f, profiles, root, resp, pins)]
    with HC.registered():                                   # the response code reads matched_v3.EXPECTED_DT[family]
        ach = R.extract_source_achieved_targets(src, allow_shape_only=False)
    for k, t in ach.items():
        rows[k].trace_sha256 = t.trace_sha256
    return E6.targets_from_achieved(ach)


def _load_v3_scale(root, sha256: str, split: str, allow_failed_gate: bool, log) -> dict:
    """Ant + Walker rows and targets of the requested split, plus every complete profile (they define the split)."""
    from . import label_decoder as LD
    from . import wall2_rl_decoder as R

    graphs = {f: build_graph_3body(f) for f in ("ant", "walker")}
    teachers, rec, _ = LD.load_v3_scale(root, sha256, graphs, allow_failed_gate=allow_failed_gate, log=log)
    complete = rec["complete_profiles"]
    sp = split_profiles_3body(complete, split)
    want = {*sp["fit"], *sp["eval"]}
    rows = {(t.family, int(t.profile), int(t.root)): Row3Body(t.key, t.family, int(t.profile), int(t.root),
                                                              t.policy_identity, t.art)
            for t in teachers if t.profile in want}
    odd = sorted({k[2] for k in rows} - set(ROOTS))
    if odd:
        raise ThreeBodyError(f"v3_scale rows of roots {odd}: the 3-body experiment uses roots {ROOTS}")
    resp, pins, _ = R.gate_curves_and_pins(rec, sha256)
    return {"rows": rows, "targets": _achieved(rows, ("ant", "walker"), want, rec["root"], resp, pins),
            "complete": complete,
            "record": {"root": str(root), "gate_sha256": sha256, "decision": rec.get("decision"),
                       "failed_gates": rec.get("failed_gates"), "outcomes_sha256": rec.get("outcomes_sha256"),
                       "wall1_train_sha256": rec.get("wall1_train_sha256"), "n_complete_profiles": len(complete)}}


def _load_halfcheetah(root, sha256: str, v3_scale_gate_sha256: str, profiles, allow_failed_gate: bool) -> dict:
    """Gate-admitted HalfCheetah rows and targets of ``profiles`` (no other profile's weights or traces are read)."""
    from . import matched_independent as MI
    from .codec.features import align_to_graph
    from .splits import SplitManifest

    root = Path(root)
    gate = load_halfcheetah_gate(root, sha256, v3_scale_gate_sha256, allow_failed_gate)
    plan, spec = HC.load_plan(root, SplitManifest.load(V3.MANIFEST_PATH.parent / "manifest.json"))
    graph = build_graph_3body(HC.FAMILY)
    if plan["body"].get("graph_identity") not in (None, graph.identity()):
        raise ThreeBodyError("HalfCheetah graph identity != the plan's")
    if tuple(plan["roots"]) != ROOTS:
        raise ThreeBodyError(f"HalfCheetah plan roots {plan['roots']} != {ROOTS}")
    want = {int(p) for p in profiles}
    sub = [t for t in gate["teachers"] if int(t["profile"]) in want]
    ok = [t for t in sub if t["status"] == "ok"]
    arts, recs = MI.load_new_rows(root, {"teachers": ok, "eligible": [t["lineage_id"] for t in ok]},
                                  {HC.FAMILY: {"graph_identity": graph.identity()}}, {}, spec=spec)
    rows = {}
    for lid, art in arts.items():
        r = recs[lid]
        k = (HC.FAMILY, int(r["profile"]), int(r["root"]))
        rows[k] = Row3Body(lid, *k, r["policy_identity"], align_to_graph(art, graph))
    reasons = {(HC.FAMILY, int(t["profile"]), int(t["root"])): f"gate status {t['status']} ({HC.row_requirement(t)})"
               for t in sub if t["status"] != "ok"}
    for p in want - set(spec.PROFILES):
        reasons.update({(HC.FAMILY, p, r): f"never trained (not in the {spec.COHORT} plan)" for r in ROOTS})
    outcomes = json.loads((root / spec.OUTCOMES_NAME).read_text())
    pins = {x["lineage_id"]: x.get("files_sha256") or {} for x in outcomes["rows"]}
    both = [p for p in sorted(want) if all((HC.FAMILY, p, r) in rows for r in ROOTS)]
    targets = _achieved(rows, (HC.FAMILY,), both, root, {t["lineage_id"]: t.get("response") for t in ok}, pins)
    adm = gate.get("admission") or {}
    return {"rows": rows, "targets": targets, "reasons": reasons,
            "record": {"root": str(root), "gate_sha256": sha256, "decision": gate["decision"],
                       "failed_gates": gate.get("failed_gates"), "outcomes_sha256": gate["outcomes_sha256"],
                       "plan_sha256": gate["plan_sha256"], "cohort": gate.get("cohort"),
                       "n_complete_3body_profiles": adm.get("n_complete_3body_profiles"),
                       "legacy_zoo_body_role": spec.ZOO_BODY_ROLE}}


def load_3body_cohort(v3_scale_dir, halfcheetah_dir, *, v3_scale_gate_sha256: str, hc_gate_sha256: str,
                      allow_failed_scale_gate: bool = False, allow_failed_hc_gate: bool = False,
                      require_complete_triplets: bool = True, split: str = "fit_dev", log=print) -> Cohort3Body:
    """Gate-admitted Ant + Walker + HalfCheetah rows of one profile split (module docstring). Both gates are pinned by
    sha256; ``allow_failed_*`` accepts a DO_NOT_FIT gate and labels the cohort DIAGNOSTIC (failed rows stay unloaded)."""
    _need_sha("v3_scale_gate_sha256", v3_scale_gate_sha256)
    load_halfcheetah_gate(halfcheetah_dir, hc_gate_sha256, v3_scale_gate_sha256, allow_failed_hc_gate)  # refuse early
    a = _load_v3_scale(v3_scale_dir, v3_scale_gate_sha256, split, allow_failed_scale_gate, log)
    sp = split_profiles_3body(a["complete"], split)
    if require_complete_triplets and not sp["standard"]:
        raise ThreeBodyError(f"split {split!r} has {len(sp['fit'])} / {len(sp['eval'])} profiles, not "
                             f"{STANDARD_COUNTS[split]}: not the v3_scale cohort of the 2-body runs")
    b = _load_halfcheetah(halfcheetah_dir, hc_gate_sha256, v3_scale_gate_sha256, [*sp["fit"], *sp["eval"]],
                          allow_failed_hc_gate)
    diag = [n for n, r in (("v3_scale", a["record"]), ("halfcheetah", b["record"])) if r["decision"] != "FIT_ALLOWED"]
    meta = {"admission": {"v3_scale": a["record"], "halfcheetah": b["record"]}, "diagnostic": bool(diag),
            "failed_gate_sources": diag}
    co = assemble_cohort({**a["rows"], **b["rows"]}, {**a["targets"], **b["targets"]}, a["complete"], split,
                         reasons=b["reasons"], require_complete_triplets=require_complete_triplets, metadata=meta)
    log(f"[3body] {split}: {len(co.fit_profiles)} fit + {len(co.eval_profiles)} eval complete 6/6 profiles, "
        f"{len(co.rows)} rows" + (f"; DIAGNOSTIC (failed gates: {diag})" if diag else ""))
    return co


__all__ = ["Cohort3Body", "FAMILIES_3BODY", "FamilySpec", "ROOTS", "Row3Body", "SPLITS_3BODY", "ThreeBodyError",
           "assemble_cohort", "branch_tags_3body", "build_graph_3body", "env_problems", "expected_dt_3body",
           "get_family_spec", "graph_problems", "keys_3body", "load_3body_cohort", "load_halfcheetah_gate",
           "make_env_3body", "nominal_height_3body", "split_profiles_3body", "target_clock_times_3body"]
