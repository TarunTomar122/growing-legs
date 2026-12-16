"""Strict training-only loader for matched-v1 teachers and paired Ant <-> Walker supervision.

What this is for
----------------
The codec maps raw policy weights + morphology to a code and decodes it onto a target
morphology: ``E(theta_A, G_A) -> z -> D(z, G_B)``. The matched-v1 teachers (``matched.py``)
give, for each private speed profile, separately trained policies on Ant and Walker whose
public program is identical. This module turns a *train* subset of those teachers into
``ZooPolicy`` rows for the unchanged ``codec.train.Trainer`` and pairs them for the existing
cross-body action loss: ``D(E(theta_A, G_A), G_B)`` regressed on teacher B's saved actions on
B's saved states, where A and B were trained for the SAME verified private profile on
DIFFERENT bodies. This is "paired Ant <-> Walker supervision"; both directions are always on.

The default ``XBodySampler`` pairs by public template. Every matched-v1 program has the same
public template (``matched``), so template pairing would align every profile with every
other one. This loader therefore clears ``ZooPolicy.template`` and pairing goes only through
``MatchedProfilePairSampler`` (``TrainConfig.xbody_pairing = "matched_v1_profile"``).

What never enters the model
---------------------------
Profile, root, lineage, program, reward, init seed, acceptance and every other metadata item
are used offline only (row validation and choosing pairs). The encoder reads each policy's
prepared weights (``prepare_policy(art, G)``) and G; the decoder reads z and the target G.
``PolicyArtifact.meta`` is emptied before ``prepare_policy`` and ``audit_model_inputs`` checks
that (a) G is identical for every row of a body, (b) the prepared weights equal those of a
metadata-free copy bit for bit, (c) no template is set. No simulation, rollout or task probe
runs anywhere in this module (teacher actions come from saved buffers and exact weights).

Leakage rules (fail closed, everything decided before any artifact file is read)
-------------------------------------------------------------------------------
``plan_matched_train`` takes an explicit list of bodies, profiles and PPO roots and derives
every lineage and split from ``matched.split_of`` and the frozen zoo manifest. It reads only
the manifest. It refuses:
  * bodies outside ``APPROVED_BODIES`` or held out in the manifest, or a body set other than
    one Ant and one Walker body;
  * ``val_profile`` profiles (3, 7, ...), the profiles reserved for the fresh confirmation run
    ``matched_confirm_v1`` (``RESERVED_VALIDATION_PROFILES`` = 4..7: all validation), PPO
    roots >= ``n_train_roots`` (2 and 3 are ``val_root``);
  * fewer than two profiles or two roots (independent seeds), duplicates, a config other than
    ``matched.DEFAULT``;
  * a data root with a path component starting with ``matched_confirm``.
``load_matched_train`` then opens only ``<data>/<lineage>/{run.json, program.json, graph.json,
policy.pt, rollout.npz}`` of planned rows (plus ``selection/epoch_EE.pt`` and
``selection.json`` for curated selected-epoch rows, and ``<data>/curation_manifest.json`` when
present). There is no directory scan, glob or recursive walk; symlinks are refused. Every
opened path is recorded in the report (``files_read``).

Row checks (every failure for every row is listed, then the load refuses):
  * lineage: run.json lineage/split/family/body/profile/root; policy.pt meta lineage, split,
    program id and the planned PPO init seed (``matched.init_seed``); run.init_seed if present;
  * program: matched config (exact), profile, control dt, public phases / speeds / push,
    ``private_speed`` == ``profile_table(profile)`` and a recomputed program id;
  * graph: graph.json == policy.pt graph == run.graph_identity, identical on a body, buffer and
    policy port order equal;
  * acceptance and parity: ``accepted is True``, ``parity.action_parity_ok is True``, survival
    >= the run's own ``min_survival``;
  * artifact selection: either the ordinary final export (``checkpoint_tag == "final"`` and no
    repair metadata) or a curated selected-epoch row (``repair.status == complete``,
    ``checkpoint_tag == selected_epoch_EE`` everywhere, selected identity == policy.pt ==
    ``selection/epoch_EE.pt``, listed as ``source == "repair"`` in the curation manifest), or a
    ``matched_prospective_v1`` row (``prospective.status == complete``, no repair metadata, tag
    ``prospective_epoch_EE`` everywhere, the recorded epoch re-ranks from selection.json with the
    planned selection seed, inside the prospective grid, listed as ``outcome == "pass"`` with
    matching sha256 in the root's ``prospective_outcomes.json``; such roots may not mix with
    curated or ordinary rows, and a ``--smoke`` prospective root is refused);
  * buffer: rollout.npz lineage, checkpoint tag and ``policy_id == identity[:16]`` agree with
    policy.pt; finite; enough states; the exact teacher reproduces the saved action means;
  * curation manifest (when present): kind ``matched_repair_curation``; every planned row
    listed, curated identity and sha256 of every file read equal to the manifest;
  * across rows: unique policy identity, unique buffer, identical PPO config / run options on a
    body, distinct init seeds across roots of a body.
Coverage must be complete: every requested (body, profile, root) row must pass.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import numbers
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import matched as M

PAIRING = "matched_v1_profile"
LABEL = "paired Ant <-> Walker supervision (matched-v1 verified private profile; both directions)"
APPROVED_BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
EXPECTED_DT = {"ant": 0.05, "walker": 0.008}
# matched_confirm_v1 (array 3788186): profiles 4..7 on roots 2, 3, all rows validation only.
RESERVED_VALIDATION_PROFILES = frozenset(range(4, 8))
FORBIDDEN_ROOT_PREFIXES = ("matched_confirm",)
CURATION_MANIFEST = "curation_manifest.json"
PROSPECTIVE_OUTCOMES = "prospective_outcomes.json"     # matched_prospective_v1 outcome ledger (root level)
ROW_FILES = ("run.json", "program.json", "graph.json", "policy.pt", "rollout.npz")
MIN_STATES = 64


class MatchedDataError(ValueError):
    """Fail-closed refusal of the matched training data (all problems listed)."""


# ---------------------------------------------------------------- plan (no artifact access)

@dataclass(frozen=True)
class PlannedRow:
    family: str
    body: int
    profile: int
    root: int
    lineage_id: str
    split: str
    init_seed: int


@dataclass(frozen=True)
class MatchedTrainPlan:
    data_root: str
    bodies: tuple[tuple[str, int], ...]
    profiles: tuple[int, ...]
    roots: tuple[int, ...]
    rows: tuple[PlannedRow, ...]
    manifest_sha256: str
    config_sha: str

    def to_json(self) -> dict:
        return {"data_root": self.data_root, "bodies": [f"{f}:{b}" for f, b in self.bodies],
                "profiles": list(self.profiles), "roots": list(self.roots),
                "lineages": [r.lineage_id for r in self.rows], "manifest_sha256": self.manifest_sha256,
                "matched_config_sha": self.config_sha}


def _refuse_root(data_root: Path) -> None:
    for p in {os.path.abspath(data_root), os.path.realpath(data_root)}:
        for part in Path(p).parts:
            if any(part.startswith(x) for x in FORBIDDEN_ROOT_PREFIXES):
                raise MatchedDataError(f"{data_root}: '{part}' is a validation-only confirmation root "
                                       f"(matched_confirm_v1 is never training data)")


def plan_matched_train(data_root: str | Path, bodies, profiles, roots, manifest,
                       cfg: M.MatchedConfig = M.DEFAULT) -> MatchedTrainPlan:
    """Derive lineages and splits from the explicit grid and the frozen manifest only.

    ``manifest`` is a ``splits.SplitManifest`` or a path to the frozen manifest JSON.
    No file under ``data_root`` is touched here."""
    from .splits import SplitManifest

    if cfg.sha() != M.DEFAULT.sha():
        raise MatchedDataError(f"matched config {cfg.sha()} != matched.DEFAULT {M.DEFAULT.sha()}")
    data_root = Path(data_root)
    _refuse_root(data_root)
    if not isinstance(manifest, SplitManifest):
        manifest = SplitManifest.load(manifest)
    bodies = tuple((str(f), int(b)) for f, b in bodies)
    profiles, roots = tuple(int(p) for p in profiles), tuple(int(r) for r in roots)
    bad = []
    if len(set(bodies)) != len(bodies) or len(set(profiles)) != len(profiles) or len(set(roots)) != len(roots):
        bad.append("duplicate body, profile or root in the request")
    for fb in bodies:
        if fb not in APPROVED_BODIES:
            bad.append(f"body {fb[0]}:{fb[1]} is not approved (approved: {APPROVED_BODIES})")
        else:
            try:
                M.check_train_body(fb[0], fb[1], manifest)
            except (ValueError, KeyError) as e:
                bad.append(str(e))
    if sorted(f for f, _ in bodies) != ["ant", "walker"]:
        bad.append(f"paired Ant <-> Walker supervision needs exactly one ant and one walker body, got {bodies}")
    if len(profiles) < 2:
        bad.append("need >= 2 train profiles (one profile cannot separate behaviours)")
    if len(roots) < 2:
        bad.append("need >= 2 independent PPO roots per (body, profile)")
    for p in profiles:
        if p < 0:
            bad.append(f"profile {p} < 0")
        elif p in RESERVED_VALIDATION_PROFILES:
            bad.append(f"profile {p} is reserved for matched_confirm_v1 validation")
        elif M.split_of(p, 0, cfg) != "train":
            bad.append(f"profile {p} is {M.split_of(p, 0, cfg)} (validation only)")
    for r in roots:
        if r < 0 or r >= cfg.n_train_roots:
            bad.append(f"PPO root {r} is val_root (only roots < {cfg.n_train_roots} are train)")
    if bad:
        raise MatchedDataError("matched training plan refused:\n  " + "\n  ".join(bad))
    rows = []
    for f, b in bodies:
        for p in profiles:
            for r in roots:
                split = M.split_of(p, r, cfg)
                if split != "train":                    # unreachable after the checks above
                    raise MatchedDataError(f"{M.lineage_id(f, b, p, r, cfg)} is {split}")
                rows.append(PlannedRow(f, b, p, r, M.lineage_id(f, b, p, r, cfg), split,
                                       M.init_seed(f, b, p, r, cfg)))
    return MatchedTrainPlan(str(data_root), bodies, profiles, roots, tuple(rows),
                            manifest.to_json()["sha256"], cfg.sha())


# ---------------------------------------------------------------- guarded reads

class GuardedReader:
    """Reads only files inside planned lineage directories (and the root curation manifest).
    Symlinks anywhere below the data root are refused; every opened path is logged."""

    def __init__(self, data_root: Path, lineages: list[str]):
        self.root = Path(os.path.abspath(data_root))
        self.allowed_dirs = [self.root / lid for lid in lineages]
        self.files_read: list[str] = []

    def _check(self, path: Path) -> Path:
        path = Path(os.path.abspath(path))
        if path not in (self.root / CURATION_MANIFEST, self.root / PROSPECTIVE_OUTCOMES) \
                and not any(d in path.parents for d in self.allowed_dirs):
            raise MatchedDataError(f"refusing to read {path}: outside the planned train lineages")
        q = path
        while q != self.root and q != q.parent:
            if q.is_symlink():
                raise MatchedDataError(f"refusing symlink {q}")
            q = q.parent
        self.files_read.append(str(path.relative_to(self.root)))
        return path

    def exists(self, path: Path) -> bool:
        return Path(path).is_file() and not Path(path).is_symlink()

    def json(self, path: Path) -> dict:
        return json.loads(self._check(path).read_text())

    def artifact(self, path: Path):
        from .schema import PolicyArtifact

        return PolicyArtifact.load(self._check(path))

    def buffer(self, path: Path):
        from .schema import RolloutBuffer

        return RolloutBuffer.load(self._check(path))

    def sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(self._check(path), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.files_read.pop()                 # a hash of a file already read: not a new access
        return h.hexdigest()


def _jeq(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _int_eq(x, want: int) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool) and int(x) == int(want)


def check_program_json(prog: dict, fam: str, p: int, cfg: M.MatchedConfig = M.DEFAULT) -> list[str]:
    """Public program as configured and the private table of profile ``p`` (no simulation)."""
    from .envs.program import RewardProgram

    bad = []
    meta = (prog.get("meta") or {}).get("matched") or {}
    dt = EXPECTED_DT[fam]
    if meta.get("profile") != p:
        bad.append(f"program profile {meta.get('profile')!r} != {p}")
    if meta.get("config_sha") != cfg.sha() or meta.get("version") != cfg.version:
        bad.append("program matched config differs")
    knots = meta.get("knots")
    if (not isinstance(knots, list) or len(knots) != cfg.n_knots
            or not np.array_equal(np.asarray(knots, np.float64), M.profile_knots(p, cfg))):
        bad.append("program knots != profile_knots(profile)")
    if not math.isclose(float(meta.get("control_dt", -1)), dt, rel_tol=1e-9):
        bad.append(f"control_dt {meta.get('control_dt')} != {dt}")
    n = int(prog.get("n_phases", -1))
    if n != len(cfg.phase_seconds):
        return bad + [f"n_phases {n}"]
    dur = np.asarray(prog["duration"][:n], np.float64)
    if not np.allclose(dur * dt, cfg.phase_seconds, atol=1e-6):
        bad.append("public phase durations differ")
    if not np.allclose(prog["speed"][:n], cfg.phase_speed, atol=1e-6):
        bad.append("public phase speeds differ")
    if not np.allclose(prog["heading"][:n], 0.0):
        bad.append("heading not 0")
    if not (math.isclose(int(prog.get("push_t", -1)) * dt, cfg.push_s, abs_tol=1e-6)
            and math.isclose(float(prog.get("push_mag", -1)), cfg.push_mag, abs_tol=1e-6)
            and math.isclose(float(prog.get("push_angle", -1)), cfg.push_angle, abs_tol=1e-6)):
        bad.append("common push differs")
    L = int(dur.sum())
    tab = prog.get("private_speed")
    if tab is None or len(tab) != L or not np.allclose(tab, M.profile_table(p, L, cfg), atol=1e-6):
        bad.append("private_speed != profile_table(profile)")
    try:
        if RewardProgram.from_json(prog).program_id != prog.get("program_id"):
            bad.append("program_id does not recompute")
    except Exception as e:  # noqa: BLE001
        bad.append(f"program unreadable: {e}")
    return bad


def profile_key(p: int, cfg: M.MatchedConfig = M.DEFAULT) -> str:
    """Pairing key of a verified private profile: version, config sha, index, knot bytes."""
    k = hashlib.sha256(np.ascontiguousarray(M.profile_knots(p, cfg), np.float64).tobytes()).hexdigest()[:16]
    return f"{cfg.version}/{cfg.sha()}/m{p:02d}/{k}"


# ---------------------------------------------------------------- load

@dataclass
class MatchedTrainSet:
    policies: list                       # codec.train.ZooPolicy, all split == "train"
    pair_keys: list[str]                 # per policy: verified private-profile key (offline only)
    rows: list[dict]                     # per policy: validation record (offline only)
    report: dict = field(default_factory=dict)


def _check_prospective_row(rd: GuardedReader, d: Path, pr: PlannedRow, run: dict, am: dict, tag,
                           ident: str, ledger: dict | None) -> tuple[list[str], int | None]:
    """A matched_prospective_v1 row: selected epoch fixed by the prospective rule, listed as a
    verified 'pass' in the root's prospective_outcomes.json with matching file hashes."""
    from . import matched_prospective as MPV

    bad = []
    pro = run.get("prospective") or {}
    if "repair" in run or "repair_version" in run:
        bad.append("prospective row carries repair metadata")
    if (pr.family, pr.body) not in MPV.BODIES or pr.profile not in MPV.PROFILES or pr.root not in MPV.ROOTS:
        bad.append(f"{pr.lineage_id} is outside the {MPV.VERSION} grid")
    if pro.get("status") != "complete" or pro.get("version") != MPV.VERSION:
        return bad + [f"prospective record incomplete or stale ({pro.get('status')!r}/{pro.get('version')!r})"], None
    tb = MPV.tag_problems(pro, am, ident)
    if tb:
        return bad + tb, None
    E = pro["selected_epoch"]
    ep, sj = d / "selection" / f"epoch_{E:02d}.pt", d / "selection.json"
    if not (rd.exists(ep) and rd.exists(sj)):
        bad.append(f"selected-epoch artifact {ep.name} or selection.json missing")
    else:
        if rd.artifact(ep).identity() != ident:
            bad.append(f"selection/{ep.name} identity != policy.pt")
        bad += MPV.selection_problems(rd.json(sj), pro, pr.lineage_id, pr.init_seed, ident)
    if ledger is None:
        bad.append(f"a prospective row is accepted only from its own root (no {PROSPECTIVE_OUTCOMES})")
        return bad, E
    lrow = ledger.get(pr.lineage_id)
    if lrow is None:
        return bad + [f"not listed in {PROSPECTIVE_OUTCOMES}"], E
    if lrow.get("outcome") != "pass":
        bad.append(f"{PROSPECTIVE_OUTCOMES} outcome {lrow.get('outcome')!r} != 'pass'")
    if lrow.get("policy_identity") != ident or lrow.get("selected_epoch") != E:
        bad.append(f"{PROSPECTIVE_OUTCOMES} identity / selected epoch != policy.pt")
    hashes = lrow.get("files_sha256") or {}
    for f in ROW_FILES + ("selection.json", f"selection/{ep.name}"):
        if f not in hashes:
            bad.append(f"{PROSPECTIVE_OUTCOMES} has no sha256 for {f}")
        elif not rd.exists(d / f) or rd.sha256(d / f) != hashes[f]:
            bad.append(f"{f} differs from {PROSPECTIVE_OUTCOMES}")
    return bad, E


def _check_row(rd: GuardedReader, pr: PlannedRow, cfg: M.MatchedConfig, curation: dict | None,
               buffer_check_states: int, prospective: dict | None = None) -> tuple[list[str], dict, tuple | None]:
    d = rd.root / pr.lineage_id
    info = {"lineage_id": pr.lineage_id, "family": pr.family, "body": pr.body, "profile": pr.profile,
            "root": pr.root, "split": pr.split, "init_seed": pr.init_seed}
    absent = [f for f in ROW_FILES if not rd.exists(d / f)]
    if absent:
        return [f"missing {absent}"], info, None
    bad: list[str] = []
    run = rd.json(d / "run.json")
    prog = rd.json(d / "program.json")
    from .schema import MorphologyGraph

    g = MorphologyGraph.from_json(rd.json(d / "graph.json"))
    art = rd.artifact(d / "policy.pt")
    buf = rd.buffer(d / "rollout.npz")
    ident = art.identity()
    info.update(policy_identity=ident, graph_identity=g.identity(), program_id=prog.get("program_id"))

    # ---- lineage, seed
    want = {"lineage_id": pr.lineage_id, "split": pr.split, "family": pr.family, "body": pr.body,
            "profile": pr.profile, "root": pr.root}
    bad += [f"run.{k}={run.get(k)!r} != {v!r}" for k, v in want.items() if run.get(k) != v]
    if "init_seed" in run and not _int_eq(run["init_seed"], pr.init_seed):
        bad.append(f"run.init_seed={run['init_seed']!r} != planned {pr.init_seed}")
    am = art.meta or {}
    for k, v in {"lineage_id": pr.lineage_id, "split": pr.split, "program_id": prog.get("program_id")}.items():
        if am.get(k) != v:
            bad.append(f"policy.pt meta.{k}={am.get(k, '<absent>')!r} != {v!r}")
    if not _int_eq(am.get("init_seed"), pr.init_seed):
        bad.append(f"policy.pt meta.init_seed={am.get('init_seed', '<absent>')!r} != planned {pr.init_seed}")
    for k, v in {"family": pr.family, "body": pr.body, "profile": pr.profile, "root": pr.root}.items():
        if k in am and am[k] != v:
            bad.append(f"policy.pt meta.{k}={am[k]!r} != {v!r}")

    # ---- program / private profile identity
    if not _jeq(run.get("matched_config"), json.loads(json.dumps(cfg.to_json()))):
        bad.append("run.matched_config != matched.DEFAULT")
    if not _jeq(run.get("matched"), (prog.get("meta") or {}).get("matched")):
        bad.append("run.matched != program meta")
    if run.get("program_id") != prog.get("program_id"):
        bad.append("run.program_id != program.json")
    bad += check_program_json(prog, pr.family, pr.profile, cfg)

    # ---- graph
    if not (g.identity() == art.graph.identity() == run.get("graph_identity")):
        bad.append("graph.json / policy.pt graph / run.graph_identity disagree")
    if ([q.semantic_key() for q in g.obs_ports] != [q.semantic_key() for q in art.graph.obs_ports]
            or [q.semantic_key() for q in g.act_ports] != [q.semantic_key() for q in art.graph.act_ports]):
        bad.append("policy.pt port order != graph.json port order")

    # ---- acceptance and parity
    parity = (run.get("parity") or {}).get("action_parity_ok")
    if run.get("accepted") is not True or parity is not True:
        bad.append(f"not accepted: accepted={run.get('accepted')!r} action_parity_ok={parity!r}")
    try:
        surv = float(run["outcomes"]["values"]["survival_frac"])
        min_surv = float((run.get("run_options") or {})["min_survival"])
        if not surv >= min_surv:
            bad.append(f"survival {surv} < run min_survival {min_surv}")
    except Exception as e:  # noqa: BLE001
        surv = float("nan")
        bad.append(f"survival / min_survival unreadable: {e!r}")
    if run.get("checkpoints"):
        info["ignored_intermediate_checkpoints"] = len(run["checkpoints"])
    info.update(accepted=run.get("accepted"), survival=surv, mean_track=run.get("mean_track"))

    # ---- which artifact: ordinary final export, or a curated selected-epoch repair
    rep = run.get("repair")
    tag = am.get("checkpoint_tag")
    if "prospective" in run:
        info["artifact"] = "prospective_selected_epoch"
        pbad, info["selected_epoch"] = _check_prospective_row(rd, d, pr, run, am, tag, ident, prospective)
        bad += pbad
        if curation is not None:
            bad.append("a prospective row cannot come from a curated repair root")
    elif rep is None and "repair_version" not in run:
        info["artifact"] = "final"
        if tag != "final":
            bad.append(f"policy.pt checkpoint_tag {tag!r} != 'final'")
        if prospective is not None:
            bad.append(f"a non-prospective row in a prospective root ({PROSPECTIVE_OUTCOMES} present)")
    else:
        info["artifact"] = "curated_selected_epoch"
        E = (rep or {}).get("selected_epoch")
        want_tag = f"selected_epoch_{E:02d}" if isinstance(E, int) and not isinstance(E, bool) else None
        info["selected_epoch"] = E
        if not rep or rep.get("status") != "complete" or want_tag is None:
            bad.append("repair metadata incomplete")
        else:
            if not (tag == want_tag == rep.get("checkpoint_tag")):
                bad.append(f"checkpoint tags disagree: policy {tag!r} repair {rep.get('checkpoint_tag')!r} "
                           f"expected {want_tag!r}")
            if rep.get("selected_policy_identity") != ident:
                bad.append("repair.selected_policy_identity != policy.pt")
            if am.get("env_steps") != rep.get("selected_env_steps"):
                bad.append("policy.pt env_steps != repair.selected_env_steps")
            ep = d / "selection" / f"epoch_{E:02d}.pt"
            sj = d / "selection.json"
            if not (rd.exists(ep) and rd.exists(sj)):
                bad.append(f"selected-epoch artifact {ep.name} or selection.json missing")
            else:
                if rd.artifact(ep).identity() != ident:
                    bad.append(f"selection/{ep.name} identity != policy.pt")
                sel = rd.json(sj)
                if sel.get("selected_epoch") != E or sel.get("selected_policy_identity") != ident:
                    bad.append("selection.json disagrees with the repair record")
        if curation is None:
            bad.append("a repaired row is accepted only from a curated root (no curation_manifest.json)")
    if run.get("policy_identity") != ident:
        bad.append("run.policy_identity != policy.pt")

    # ---- curation manifest provenance
    if curation is not None:
        crow = curation.get(pr.lineage_id)
        if crow is None:
            bad.append("not listed in curation_manifest.json")
        else:
            want_src = "repair" if info["artifact"] == "curated_selected_epoch" else "original"
            if crow.get("source") != want_src:
                bad.append(f"curation source {crow.get('source')!r} != {want_src!r}")
            if crow.get("curated_policy_identity") != ident:
                bad.append("curation curated_policy_identity != policy.pt")
            hashes = crow.get("files_sha256") or {}
            for f in ROW_FILES:
                if f not in hashes:
                    bad.append(f"curation manifest has no sha256 for {f}")
                elif rd.sha256(d / f) != hashes[f]:
                    bad.append(f"{f} differs from the curation manifest")

    # ---- rollout buffer consistency
    info.update(buffer_states=len(buf.obs), buffer_tag=buf.checkpoint_tag)
    if buf.lineage_id != pr.lineage_id:
        bad.append(f"rollout lineage {buf.lineage_id!r}")
    if buf.checkpoint_tag != tag:
        bad.append(f"rollout checkpoint_tag {buf.checkpoint_tag!r} != policy.pt {tag!r}")
    if buf.policy_id != ident[:16]:
        bad.append("rollout policy_id != policy.pt identity[:16]")
    if buf.obs.ndim != 2 or buf.obs.shape[1] != g.obs_dim or buf.act_mean.shape[1:] != (g.act_dim,):
        bad.append(f"rollout dims {buf.obs.shape}/{buf.act_mean.shape} != graph {g.obs_dim}/{g.act_dim}")
    elif len(buf.obs) < MIN_STATES:
        bad.append(f"rollout has {len(buf.obs)} < {MIN_STATES} states")
    elif not (np.isfinite(buf.obs).all() and np.isfinite(buf.act_mean).all()):
        bad.append("rollout has non-finite values")
    else:
        k = min(buffer_check_states, len(buf.obs))
        idx = np.linspace(0, len(buf.obs) - 1, k).astype(int)
        from .codec.features import align_to_graph

        err = float(np.abs(align_to_graph(art, g).act_numpy(buf.obs[idx]) - buf.act_mean[idx]).max())
        info["buffer_teacher_max_err"] = err
        if not err <= 1e-4:
            bad.append(f"saved action means differ from the exact teacher (max {err:.3g})")
    buf_sha = hashlib.sha256(np.ascontiguousarray(buf.obs).tobytes()
                             + np.ascontiguousarray(buf.act_mean).tobytes()).hexdigest()[:16]
    info.update(buffer_sha=buf_sha, ppo_config=run.get("ppo_config"), run_options=run.get("run_options"))
    return bad, info, (art, g, buf, tag)


def load_matched_train(plan: MatchedTrainPlan, strict_ties: bool = True, max_states: int | None = None,
                       buffer_check_states: int = 256, cfg: M.MatchedConfig = M.DEFAULT,
                       log=print) -> MatchedTrainSet:
    """Validate every planned row and build training ``ZooPolicy`` rows (fail closed)."""
    from .codec.features import prepare_policy
    from .codec.train import ZooPolicy, _outcome_arrays
    if plan.config_sha != cfg.sha():
        raise MatchedDataError("plan built for a different matched config")
    root = Path(plan.data_root)
    _refuse_root(root)
    if not root.is_dir():
        raise MatchedDataError(f"{root}: data root does not exist")
    rd = GuardedReader(root, [r.lineage_id for r in plan.rows])
    curation = None
    if rd.exists(root / CURATION_MANIFEST):
        cm = rd.json(root / CURATION_MANIFEST)
        if cm.get("kind") != "matched_repair_curation":
            raise MatchedDataError(f"{CURATION_MANIFEST}: unknown kind {cm.get('kind')!r}")
        curation = {r["lineage_id"]: r for r in cm.get("rows", [])}
    prospective = None
    if rd.exists(root / PROSPECTIVE_OUTCOMES):
        from . import matched_prospective as MPV

        po = rd.json(root / PROSPECTIVE_OUTCOMES)
        if po.get("kind") != MPV.OUTCOMES_KIND or po.get("version") != MPV.VERSION:
            raise MatchedDataError(f"{PROSPECTIVE_OUTCOMES}: unknown kind/version {po.get('kind')!r}/{po.get('version')!r}")
        if po.get("smoke"):
            raise MatchedDataError(f"{PROSPECTIVE_OUTCOMES}: a --smoke root is never training data")
        if curation is not None:
            raise MatchedDataError(f"{root}: both {CURATION_MANIFEST} and {PROSPECTIVE_OUTCOMES}; refusing a mixed root")
        prospective = {r["lineage_id"]: r for r in po.get("rows", [])}

    problems: dict[str, list[str]] = {}
    infos, loaded = [], []
    for pr in plan.rows:
        try:
            bad, info, obj = _check_row(rd, pr, cfg, curation, buffer_check_states, prospective)
        except MatchedDataError:
            raise
        except Exception as e:  # noqa: BLE001  (unreadable files fail the row, not the process)
            bad, info, obj = [f"unreadable: {type(e).__name__}: {e}"], {"lineage_id": pr.lineage_id}, None
        infos.append(info)
        loaded.append(obj)
        if bad:
            problems[pr.lineage_id] = bad

    # ---- cross-row consistency
    for f, b in plan.bodies:
        mine = [i for i, pr in enumerate(plan.rows) if (pr.family, pr.body) == (f, b) and loaded[i] is not None]
        for key in ("graph_identity", "ppo_config", "run_options"):
            if len({json.dumps(infos[i].get(key), sort_keys=True, default=str) for i in mine}) > 1:
                for i in mine:
                    problems.setdefault(plan.rows[i].lineage_id, []).append(f"{key} not identical across {f}:{b}")
        seeds = {plan.rows[i].root: plan.rows[i].init_seed for i in mine}
        if len(set(seeds.values())) != len(seeds):
            for i in mine:
                problems.setdefault(plan.rows[i].lineage_id, []).append("PPO roots share an init seed")
    for key in ("policy_identity", "buffer_sha"):
        seen: dict[str, list[str]] = {}
        for info in infos:
            if info.get(key):
                seen.setdefault(info[key], []).append(info["lineage_id"])
        for v, lids in seen.items():
            if len(lids) > 1:
                for lid in lids:
                    problems.setdefault(lid, []).append(f"duplicate {key} {v[:12]} shared with "
                                                        f"{[x for x in lids if x != lid]}")
    if problems:
        raise MatchedDataError(f"matched training data refused ({len(problems)}/{len(plan.rows)} rows; complete "
                               f"coverage required):\n" + json.dumps(problems, indent=1))

    policies, keys, rows = [], [], []
    for pr, info, (art, g, buf, tag) in zip(plan.rows, infos, loaded):
        clean = dataclasses.replace(art, meta={})
        if clean.identity() != info["policy_identity"]:
            raise MatchedDataError(f"{pr.lineage_id}: identity changed by dropping metadata")
        prep = prepare_policy(clean, g, strict_ties=strict_ties)
        obs, act = buf.obs, buf.act_mean
        if max_states and len(obs) > max_states:
            obs, act = obs[:max_states], act[:max_states]
        v, m = _outcome_arrays(None)          # no outcome labels: the outcome head stays off
        policies.append(ZooPolicy(f"{pr.lineage_id}@{tag}", pr.family, g.identity(), "train", pr.lineage_id, prep,
                                  obs.astype(np.float32), act.astype(np.float32), v, m, template=None, art=clean,
                                  run_dir=None))
        keys.append(profile_key(pr.profile, cfg))
        rows.append({k: info[k] for k in ("lineage_id", "family", "body", "profile", "root", "init_seed",
                                          "policy_identity", "artifact", "survival", "mean_track",
                                          "buffer_states", "buffer_teacher_max_err")}
                    | {"selected_epoch": info.get("selected_epoch"), "checkpoint_tag": tag})
    report = {"label": LABEL, "plan": plan.to_json(), "n_rows": len(rows),
              "curated_root": curation is not None, "prospective_root": prospective is not None,
              "artifacts": {a: sum(r["artifact"] == a for r in rows)
                            for a in ("final", "curated_selected_epoch", "prospective_selected_epoch")},
              "coverage": coverage_table(rows, plan), "rows": rows, "files_read": rd.files_read,
              "n_files_read": len(rd.files_read)}
    log(f"[matched] {len(rows)} train rows ({report['artifacts']}) from {root}; "
        f"{len(rd.files_read)} files read, no scans")
    return MatchedTrainSet(policies, keys, rows, report)


def coverage_table(rows: list[dict], plan: MatchedTrainPlan) -> dict:
    """(body, profile) -> roots present; plus the possible directed pairs per profile."""
    have = {(r["family"], r["body"], r["profile"], r["root"]) for r in rows}
    tab = {f"{f}:{b}": {f"m{p:02d}": [r for r in plan.roots if (f, b, p, r) in have] for p in plan.profiles}
           for f, b in plan.bodies}
    (fa, ba), (fb, bb) = plan.bodies
    pairs = {}
    for p in plan.profiles:
        na = len(tab[f"{fa}:{ba}"][f"m{p:02d}"])
        nb = len(tab[f"{fb}:{bb}"][f"m{p:02d}"])
        pairs[f"m{p:02d}"] = {f"{fa}->{fb}": na * nb, f"{fb}->{fa}": nb * na}
    return {"rows": tab, "directed_pairs": pairs, "complete": len(have) == len(plan.rows)}


# ---------------------------------------------------------------- pairing

class MatchedProfilePairSampler:
    """Cross-body pairs (A, B) with the SAME verified private profile on DIFFERENT bodies.

    Each draw: a direction (both ordered family pairs alternate within a draw of ``n``, the
    starting one random), a profile present on both bodies, then the source root and the target
    root independently and uniformly. Template, lineage names and any other metadata are never
    consulted; ``pair_keys`` comes from ``load_matched_train`` (offline only). Refuses to exist
    unless both directions have at least one pair.

    ``target_root`` (opt-in, default None = the rule above): the cross-body TARGET is always the
    row of PPO root ``target_root`` for the target body and profile, so every cross-decoded
    student regresses on ONE coherent teacher per (target body, profile); sources still come
    from every root. ``roots`` (one PPO root per policy, offline only) is then required. A
    (target body, profile) without that root is refused; there is no fallback to another root."""

    label = LABEL

    def __init__(self, policies: list, pair_keys: list[str], idxs: list[int], rng: np.random.Generator,
                 target_root: int | None = None, roots: list[int] | None = None):
        if len(pair_keys) != len(policies):
            raise ValueError("one pair key per policy")
        if target_root is not None and (roots is None or len(roots) != len(policies)):
            raise ValueError("target_root needs one PPO root per policy (roots=)")
        self.rng = rng
        self.target_root = None if target_root is None else int(target_root)
        self.roots = None if roots is None else [int(r) for r in roots]
        groups: dict[tuple[str, str], list[int]] = {}     # (family, key) -> policy indices
        body_of: dict[str, str] = {}
        for i in idxs:
            p = policies[i]
            if p.split != "train":
                raise MatchedDataError(f"{p.pid}: only train rows may be paired")
            groups.setdefault((p.family, pair_keys[i]), []).append(i)
            if body_of.setdefault(p.family, p.body_key) != p.body_key:
                raise MatchedDataError(f"{p.family}: more than one body; pairing is Ant <-> Walker on one body each")
        fams = sorted(body_of)
        if fams != ["ant", "walker"]:
            raise MatchedDataError(f"paired supervision needs ant and walker rows, got {fams}")
        self.directions = [("ant", "walker"), ("walker", "ant")]
        self.profiles: dict[tuple[str, str], list[str]] = {}
        for fa, fb in self.directions:
            ks = sorted(k for (f, k) in groups if f == fa and (fb, k) in groups)
            if not ks:
                raise MatchedDataError(f"direction {fa}->{fb} has no shared profile: both directions are required")
            self.profiles[(fa, fb)] = ks
        if body_of["ant"] == body_of["walker"]:
            raise MatchedDataError("ant and walker rows share a body key")
        self.groups = {k: sorted(v) for k, v in groups.items()}
        # targets per (family, key): every row (default) or only the row of root ``target_root``
        self.targets = dict(self.groups)
        if self.target_root is not None:
            missing = []
            for fa, fb in self.directions:
                for k in self.profiles[(fa, fb)]:
                    t = [i for i in self.groups[(fb, k)] if self.roots[i] == self.target_root]
                    if len(t) != 1:
                        missing.append(f"{fb} {k.split('/')[2]}: {len(t)} rows of root {self.target_root}")
                    self.targets[(fb, k)] = t
            if missing:
                raise MatchedDataError(f"fixed cross-body target root {self.target_root} absent or ambiguous "
                                       f"(no fallback to another root): " + "; ".join(missing))
        self.policies, self.pair_keys = policies, pair_keys
        self.counts: dict[str, int] = {}

    def __bool__(self) -> bool:
        return True

    def sample(self, n: int) -> list[tuple[int, int]]:
        out = []
        start = int(self.rng.integers(2))
        for k in range(n):
            fa, fb = self.directions[(start + k) % 2]
            ks = self.profiles[(fa, fb)]
            key = ks[self.rng.integers(len(ks))]
            src, tgt = self.groups[(fa, key)], self.targets[(fb, key)]
            a = int(src[self.rng.integers(len(src))])
            b = int(tgt[self.rng.integers(len(tgt))])      # independent of the source root
            pa, pb = self.policies[a], self.policies[b]
            if self.pair_keys[a] != self.pair_keys[b] or pa.body_key == pb.body_key or pa.family == pb.family:
                raise AssertionError("invalid matched pair")    # defensive: the construction forbids this
            if self.target_root is not None and self.roots[b] != self.target_root:
                raise AssertionError("target outside the fixed target root")
            tag = f"{fa}->{fb}|{key.split('/')[2]}|{pa.lineage.rsplit('/', 1)[1]}->{pb.lineage.rsplit('/', 1)[1]}"
            self.counts[tag] = self.counts.get(tag, 0) + 1
            out.append((a, b))
        return out

    def stats(self) -> dict:
        per_dir = {}
        for (fa, fb), ks in self.profiles.items():
            per_dir[f"{fa}->{fb}"] = {
                "profiles": [k.split("/")[2] for k in ks],
                "possible_pairs": sum(len(self.groups[(fa, k)]) * len(self.targets[(fb, k)]) for k in ks),
                "sources": sum(len(self.groups[(fa, k)]) for k in ks)}
        drawn: dict[str, int] = {}
        for t, c in self.counts.items():
            drawn[t.split("|")[0]] = drawn.get(t.split("|")[0], 0) + c
        out = {"pairing": PAIRING, "label": self.label, "directions": per_dir, "drawn_by_direction": drawn,
               "drawn": dict(sorted(self.counts.items())),
               "rule": "same verified private profile, different body; source and target roots drawn "
                       "independently; template never consulted"}
        if self.target_root is not None:
            by_root: dict[str, int] = {}
            for t, c in self.counts.items():
                d, _, rr = t.split("|")
                k = f"{d}|src_{rr.split('->')[0]}|tgt_{rr.split('->')[1]}"
                by_root[k] = by_root.get(k, 0) + c
            out.update(target_root=self.target_root, drawn_by_direction_and_root=dict(sorted(by_root.items())),
                       rule=f"same verified private profile, different body; source from every root, target "
                            f"fixed to PPO root {self.target_root} (one teacher per target body/profile; no "
                            f"fallback); template never consulted")
        return out


# ---------------------------------------------------------------- model-input audit

def audit_model_inputs(ts: MatchedTrainSet, strict_ties: bool = True) -> dict:
    """What reaches the encoder / decoder, checked: weights in G coordinates and G only."""
    from .codec.features import prepare_policy

    by_body: dict[str, set[str]] = {}
    bad = []
    for p in ts.policies:
        by_body.setdefault(p.family, set()).add(p.graph.identity())
        if p.template is not None:
            bad.append(f"{p.pid}: template set")
        if p.art is None or p.art.meta:
            bad.append(f"{p.pid}: teacher artifact carries metadata")
        ref = prepare_policy(p.art, p.graph, strict_ties=strict_ties)
        same = all(np.array_equal(x, y) for x, y in zip(ref.raw.weights + ref.raw.biases + [ref.raw.in_extra],
                                                        p.prep.raw.weights + p.prep.raw.biases + [p.prep.raw.in_extra]))
        if not same or len(ref.views) != len(p.prep.views):
            bad.append(f"{p.pid}: prepared weights differ from a metadata-free copy")
    for f, ids in by_body.items():
        if len(ids) != 1:
            bad.append(f"{f}: G differs across rows (G could carry profile/root)")
    if bad:
        raise MatchedDataError("model-input audit failed:\n  " + "\n  ".join(bad))
    return {"encoder_reads": "prepare_policy(theta, G): G-coordinate weights/biases/clip features (+ G)",
            "decoder_reads": "z and the target G", "graphs_per_body": {f: len(v) for f, v in by_body.items()},
            "template": None, "artifact_meta": {}, "metadata_used_for": "offline validation and pair choice only",
            "simulation": "none"}


__all__ = ["APPROVED_BODIES", "LABEL", "PAIRING", "RESERVED_VALIDATION_PROFILES", "GuardedReader",
           "MatchedDataError", "MatchedProfilePairSampler", "MatchedTrainPlan", "MatchedTrainSet", "PlannedRow",
           "audit_model_inputs", "check_program_json", "coverage_table", "load_matched_train",
           "plan_matched_train", "profile_key"]
