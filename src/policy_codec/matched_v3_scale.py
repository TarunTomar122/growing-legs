"""matched_v3_scale: the opt-in scale-up of the matched_v3 two-channel family to every sealed TRAIN profile, plus a
separate, explicitly unsealed generator of VALIDATION-profile rows (test profiles are never touched).

Precondition (fail closed)
--------------------------
Nothing trains, finalizes or gates unless a PASSING combined pilot gate is supplied as a file path AND its pinned
sha256 (``verify_combined_gate``): the ``matched_v3b_pilot`` combined gate (v3 Ant rows + v3b Walker rows) with
decision FIT_ALLOWED, no failed gates, not smoke, not a LOCAL SUBSET, the whole 16-profile x 2-root pilot grid, the
sealed manifest sha256, the matched_v3 config sha and the v3b Walker override. The gate's sha256 is written into the
root marker, every row's run.json and the outcomes, so every row of a root is bound to the one gate that allowed it.

Rows
----
``V3ScaleSpec`` (namespace ``matched-v3s/``): Ant b00 + Walker b00 x ALL 261 ``train`` profiles of the sealed
manifest x K independent train roots (default 2; roots >= 4 are sealed ``heldout_root``) = 1044 rows at K = 2.
Per body the pilot's settings that passed: Ant = matched_v3 (train_matched defaults, discounting 0.97), Walker =
matched_v3b (discounting 0.997; ``matched_v3b_pilot.PPO_OVERRIDES``); everything else (task family, budget 20M / 30M
env steps x 10 epochs, prospective rank rule on 32 own selection resets, one acceptance evaluation, strict checker,
pilot gate thresholds) is unchanged. Seeds: own lineage scope ``seed(cfg.seed, 'matched-v3', 'scale-init', family,
body, profile, root)``; every key (init, +1 acceptance, +7 progress, selection) is checked distinct across the grid
and disjoint from every legacy key, the 64 pilot rows' keys (v3 and v3b share them) and the validation grid's keys
for all 4 train roots. The 16 pilot profiles are retrained here with fresh keys (the pilot rows are CPU-local and
keep their own roots; the scaled population is one homogeneous GPU population).

``V3ValSpec`` (namespace ``matched-v3v/``, scope ``'val-init'``): the same bodies / settings x the 52 sealed
``val_profile`` profiles x K roots (208 rows at K = 2). Produced ONLY with an explicit unseal flag (the CLI's
``--split val --unseal-val``), written only to its own root / ledger (``matched_v3_val``; the scale and val roots
refuse each other's names and every pilot root). Its rows carry ``split = val_profile``; their strict-checker
report is descriptive (the pilot gate statistics on val rows: reproducibility of the held-out behaviours), never a
model-selection signal. ``test_profile`` indices are refused by every spec and every command; no flag unseals them.

Execution
---------
Identical machinery to the pilot: ``train_matched_prospective.cmd_train`` per array task (a contiguous chunk of one
family's rows, compile once), skip complete rows, resume a row that crashed before export, never retrain a row whose
export started (it finalizes as a failure), one ledger record per row, atomic row commit. Finalize / check are the
pilot's (``train_matched_prospective.cmd_finalize``, ``train_matched_independent.cmd_check`` with the two-channel
scorer and ``matched_v3_pilot.pilot_gate``).

Cost (measured, not guessed; ``measure_row_minutes`` re-derives the local numbers from any root's batch records)
------------------------------------------------------------------------------------------------------------
* GPU: 2080 Ti rows of the same trainer, budget and per-epoch selection scorer (matched_prospective_v1,
  runs/train28-1204, 8 rows per body): Ant 6.3, Walker 6.1 min per row end to end (training + 10 selection
  scorings + acceptance). Task setup (compile, env build) 10 min. Chunks are sized so a task fits the 4 h limit even
  at ``GPU_PLANNING_FACTOR`` (2x) the measured time.
* Local CPU: the matched_v3 local pilot (runs/matched_v3_pilot_local/batches, Apple M1 Max, 4 concurrent workers):
  batch wall / rows = Ant 42.5, Walker 39.6 min per row per worker.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from . import matched as M
from . import matched_independent as MI
from . import matched_v3 as V3
from . import matched_v3_pilot as P
from . import matched_v3b_pilot as PB

VERSION = "matched_v3_scale"
NAMESPACE = "matched-v3s"
VAL_VERSION = "matched_v3_val"
VAL_NAMESPACE = "matched-v3v"
BODIES: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
DEFAULT_K_ROOTS = 2
PPO_OVERRIDES = PB.PPO_OVERRIDES                    # Walker: v3b discounting 0.997; Ant: v3 defaults (no entry)
MAX_TRAIN_ROOTS = V3.DEFAULT.n_train_roots          # 4: keys of both grids checked for every train root
_SCALE_NAMES = (VERSION, NAMESPACE)                 # (module-level: class bodies below rebind VERSION / NAMESPACE)
_VAL_NAMES = (VAL_VERSION, VAL_NAMESPACE)

# ---- cost model (measured; see module docstring)
GPU_MINUTES_PER_ROW = {"ant": 6.3, "walker": 6.1}   # 2080 Ti, prospective trainer + selection scorer, train28-1204
GPU_PLANNING_FACTOR = 2.0                            # chunk sizing / time-limit safety on slower Teaching GPUs
TASK_SETUP_MIN = 10.0
MAX_TASK_HOURS = 4.0
DEFAULT_CHUNK = {"ant": 16, "walker": 16}            # 16 x 6.3 min + 10 = 1.85 h (3.5 h at the 2x factor)
MAX_CONCURRENT = 8
LOCAL_MINUTES_PER_ROW = {"ant": 42.5, "walker": 39.6}   # M1 Max, 4 workers, matched_v3_pilot_local batch wall / rows
LOCAL_DEFAULT_WORKERS = 4
LOCAL_TASK_SETUP_MIN = 10.0                          # first-row compile on CPU (pilot: 47 vs 37 min)

VAL_BANNER = ("SEALED VALIDATION ROWS (val_profile): produced only with an explicit unseal flag; held-out "
              "behaviours for scoring the behaviour encoder; never used for training, selection or tuning")

# ---- local task order (opt-in; the task table, row keys, seeds, settings and roots never change)
LOCAL_ORDERS = ("index", "interleave")
LOCK_DIR = "locks"                                   # <out>/locks: launcher lock + one flock file per row (local)
LAUNCHER_LOCK = "local_launcher.lock"

# ---- PARTIAL / interim check (opt-in): the profiles complete on BOTH bodies x ALL roots so far, never a gate
PARTIAL_KIND = "matched_v3_scale_partial_check"
PARTIAL_OUTCOMES_KIND = "matched_v3_scale_partial_outcomes"
PARTIAL_CHECK_NAME = "v3_scale_partial_check.json"
PARTIAL_OUTCOMES_NAME = "v3_scale_partial_outcomes.json"
PARTIAL_DECISION = "PARTIAL_INTERIM"                  # never FIT_ALLOWED / DO_NOT_FIT: no gate reader accepts it
PARTIAL_BANNER = ("PARTIAL / INTERIM: only the profiles complete on both bodies and all roots at the time of this "
                  "check (the run is still going); an early read, NOT the gated result. The final population is "
                  "gated only by `check` on the whole grid")


class ScaleError(P.PilotError):
    """Fail-closed refusal (all problems listed)."""


# ====================================================================== combined-gate precondition

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combined_gate_problems(gate: dict, smoke: bool = False) -> list[str]:
    """Every reason ``gate`` (a parsed ``matched_v3b_pilot`` combined gate) does not allow the scale-up.
    ``smoke``: a smoke gate (format check on smoke roots) is accepted for smoke runs only, never a production one."""
    bad = []
    if gate.get("kind") != PB.COMBINED_GATE_KIND or gate.get("version") != PB.VERSION \
            or gate.get("namespace") != PB.NAMESPACE:
        return [f"not a {PB.VERSION} combined gate (kind {gate.get('kind')!r}, version {gate.get('version')!r})"]
    if bool(gate.get("smoke")) != bool(smoke):
        bad.append("smoke gate: only a --smoke run may use it" if gate.get("smoke")
                   else "a --smoke run takes a smoke gate (a production gate is never spent on a format check)")
    if gate.get("manifest_sha256") != V3.MANIFEST_SHA256:
        bad.append("gate manifest sha256 != the sealed matched_v3 manifest")
    if (gate.get("config") or {}).get("sha") != V3.DEFAULT.sha():
        bad.append("gate task config sha != matched_v3 DEFAULT")
    if ((gate.get("sources") or {}).get("walker") or {}).get("ppo_overrides") != PPO_OVERRIDES:
        bad.append(f"gate Walker ppo_overrides != {PPO_OVERRIDES}")
    if smoke:
        return bad
    if gate.get("decision") != "FIT_ALLOWED" or gate.get("failed_gates"):
        bad.append(f"gate decision {gate.get('decision')!r}, failed {gate.get('failed_gates')}: the combined pilot "
                   "gate has not passed")
    if not gate.get("gates") or not all(gate["gates"].values()):
        bad.append("gate lists a failed or no individual gate")
    if gate.get("scope") == "LOCAL SUBSET" or (gate.get("local") or {}).get("subset"):
        bad.append("LOCAL SUBSET gate: the whole pilot grid must have been gated")
    pilot = P.V3PilotSpec()
    plan = gate.get("plan") or {}
    if sorted(map(tuple, plan.get("bodies") or [])) != sorted(BODIES) \
            or list(plan.get("profiles") or []) != list(pilot.PROFILES) \
            or list(plan.get("roots") or []) != list(pilot.ROOTS):
        bad.append(f"gate plan != the whole pilot grid ({list(pilot.PROFILES)} x roots {list(pilot.ROOTS)})")
    return bad


def verify_combined_gate(path, expect_sha256: str, smoke: bool = False) -> dict:
    """The parsed combined gate, only if the file's sha256 is the pinned one and it allows the scale-up."""
    if not path or not expect_sha256:
        raise ScaleError("the scale-up needs a passing combined pilot gate: --combined-gate <path to "
                         f"{PB.COMBINED_GATE_NAME}> --combined-gate-sha256 <its sha256>")
    p = Path(path)
    if not isinstance(expect_sha256, str) or len(expect_sha256) != 64:
        raise ScaleError("--combined-gate-sha256 must be the 64-hex sha256 of the gate file")
    if not p.is_file():
        raise ScaleError(f"no combined gate file at {p}")
    got = sha256_file(p)
    if got != expect_sha256:
        raise ScaleError(f"{p}: sha256 {got} != pinned {expect_sha256}")
    try:
        gate = json.loads(p.read_text())
    except ValueError as e:
        raise ScaleError(f"{p}: not JSON ({e})") from None
    bad = combined_gate_problems(gate, smoke)
    if bad:
        raise ScaleError("combined gate refused:\n  " + "\n  ".join(bad))
    return gate


# ====================================================================== keys

def _grid_keys(scope: str, version: str, namespace: str, profiles, roots) -> dict[int, str]:
    """{key mod 2^31: origin} of every planned key of a v3-family grid (same derivation as the specs)."""
    cfg = V3.DEFAULT
    out: dict[int, str] = {}
    for f, b in BODIES:
        for p in profiles:
            for r in roots:
                lid = f"{namespace}/{f}/b{b:02d}/m{int(p):02d}/r{int(r)}"
                s = M._seed(cfg.seed, cfg.version, scope, f, b, int(p), int(r))
                sel = M._seed(version, "selection", lid) % 2**31
                for k, role in ((s % 2**31, "init"), (s % 2**31 + 1, "acceptance"), (s % 2**31 + 7, "progress"),
                                (sel, "selection")):
                    out.setdefault(int(k) % 2**31, f"{version} {role} {lid}")
    return out


@functools.lru_cache(maxsize=1)
def _pilot_keys() -> tuple[tuple[int, str], ...]:
    """The 64 pilot rows' keys (matched_v3; matched_v3b reuses the Walker ones) and the pilot's own legacy set."""
    sp = P.V3PilotSpec()
    out = dict(P._static_legacy_keys())
    for r in sp.plan_rows():
        for role in ("init_seed", "acceptance_key", "progress_key", "selection_seed"):
            out.setdefault(int(r[role]) % 2**31, f"{P.VERSION} {role} {r['lineage_id']}")
    return tuple(sorted(out.items()))


@functools.lru_cache(maxsize=2)
def _other_grid_keys(kind: str) -> tuple[tuple[int, str], ...]:
    man = V3.load_manifest()
    roots = range(MAX_TRAIN_ROOTS)
    if kind == "val":
        return tuple(sorted(_grid_keys(V3ValSpec.SEED_SCOPE, VAL_VERSION, VAL_NAMESPACE,
                                       man["splits"]["val_profile"], roots).items()))
    return tuple(sorted(_grid_keys(V3ScaleSpec.SEED_SCOPE, VERSION, NAMESPACE, man["splits"]["train"], roots).items()))


# ====================================================================== protocol specs

class V3ScaleSpec(P.V3PilotSpec):
    """All 261 sealed train profiles x K roots, Ant with the v3 settings and Walker with the v3b settings."""

    VERSION = VERSION
    NAMESPACE = NAMESPACE
    BODIES = BODIES
    PPO_OVERRIDES = PPO_OVERRIDES
    PROFILE_SPLIT = "train"               # manifest split of every profile of this grid
    ROW_SPLIT = "train"                   # the rows' split label (run.json / policy meta; loaders check it)
    SEED_SCOPE = "scale-init"
    OTHER_GRID = "val"
    TAG_PREFIX = "v3_scale_epoch_"
    ROOT_MARKER = "v3_scale_root.json"
    OUTCOMES_NAME = "v3_scale_outcomes.json"
    OUTCOMES_KIND = "matched_v3_scale_outcomes"
    GATE_NAME = "v3_scale_gate.json"
    GATE_KIND = "matched_v3_scale_gate"
    RECORD_KEY = "v3_scale"
    META_VERSION_KEY = "v3_scale_version"
    LEDGER_TOKEN = "v3_scale"
    ROOT_KIND = "matched_v3_scale_root"
    LOCAL_VERSION = f"{VERSION}_local"
    CLUSTER_NAMES = (VERSION,)
    ORIGINAL_ROOT_NAMES = P.V3PilotSpec.ORIGINAL_ROOT_NAMES + (P.NAMESPACE, PB.NAMESPACE)
    # a path component starting with any of these is another protocol's root: refused
    FOREIGN_PREFIXES = (P.VERSION, PB.VERSION) + _VAL_NAMES
    BANNER = None

    def __init__(self, k_roots: int = DEFAULT_K_ROOTS, combined_gate_sha256: str | None = None,
                 combined_gate_path: str | None = None):
        cfg = self.TASK_FAMILY.cfg
        man = V3.load_manifest(cfg=cfg)
        if not isinstance(k_roots, int) or isinstance(k_roots, bool) or not 2 <= k_roots <= cfg.n_train_roots:
            raise ScaleError(f"k_roots must be an integer in 2..{cfg.n_train_roots} (train roots; roots >= "
                             f"{cfg.n_train_roots} are sealed heldout_root), got {k_roots!r}")
        self.PROFILES = tuple(int(p) for p in man["splits"][self.PROFILE_SPLIT])
        self.N_PROFILES = len(self.PROFILES)
        self.ROOTS = tuple(range(k_roots))
        self.COMBINED_GATE_SHA256 = combined_gate_sha256
        self.COMBINED_GATE_PATH = None if combined_gate_path is None else str(combined_gate_path)

    def __repr__(self):
        return f"{type(self).__name__}(k_roots={len(self.ROOTS)}, profiles={self.N_PROFILES})"

    # ---- seeds / keys
    def init_seed(self, family: str, body: int, profile: int, root: int) -> int:
        cfg = self.TASK_FAMILY.cfg
        return M._seed(cfg.seed, cfg.version, self.SEED_SCOPE, family, int(body), int(profile), int(root))

    def legacy_keys(self, manifest=None) -> dict[int, str]:
        out = dict(_pilot_keys())
        for k, v in _other_grid_keys(self.OTHER_GRID):
            out.setdefault(k, v)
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
            if s == "test_profile" or V3.profile_split(int(p), fam_cfg) == "test_profile":
                bad.append(f"profile {p} is test_profile (sealed test split: never trained, checked or scored)")
            elif s != self.PROFILE_SPLIT or V3.profile_split(int(p), fam_cfg) != self.PROFILE_SPLIT:
                bad.append(f"profile {p} is {s}; the {self.VERSION} grid holds {self.PROFILE_SPLIT} profiles only")
            elif int(p) not in self.PROFILES:
                bad.append(f"profile {p} is not in the {self.VERSION} grid")
        for r in roots:
            if not isinstance(r, (int, np.integer)) or isinstance(r, bool) or r < 0:
                bad.append(f"root {r!r} is not an integer >= 0")
            elif V3.root_split(int(r), fam_cfg) != "train":
                bad.append(f"PPO root {r} is heldout_root (sealed: roots >= {fam_cfg.n_train_roots})")
            elif int(r) not in self.ROOTS:
                bad.append(f"root {r} is not in the {self.VERSION} grid {list(self.ROOTS)}")
        if not (bodies and profiles and roots):
            bad.append("empty grid")
        if full and not bad and (sorted(bodies) != sorted(self.BODIES) or sorted(profiles) != sorted(self.PROFILES)
                                 or sorted(roots) != sorted(self.ROOTS)):
            bad.append(f"the {self.VERSION} grid is exactly {self.BODIES} x all {self.N_PROFILES} "
                       f"{self.PROFILE_SPLIT} profiles x roots {list(self.ROOTS)} (subsets only with --smoke)")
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
            raise ScaleError(f"{self.VERSION} grid refused:\n  " + "\n  ".join(bad))
        fam_cfg = self.TASK_FAMILY.cfg

        def mk(f, b, p, r):
            lid, seed = self.lineage_id(f, b, p, r), self.init_seed(f, b, p, r)
            split = V3.split_of(p, r, fam_cfg)
            if split != self.ROW_SPLIT:                    # unreachable after grid_problems
                raise ScaleError(f"{lid} is {split}, not {self.ROW_SPLIT}")
            return {"lineage_id": lid, "family": f, "body": b, "profile": p, "root": r, "split": split,
                    "init_seed": seed, "selection_seed": self.selection_seed(lid, seed),
                    "acceptance_key": seed % 2**31 + 1, "progress_key": seed % 2**31 + 7}

        full_rows = [mk(f, b, p, r) for f, b in self.BODIES for p in self.PROFILES for r in self.ROOTS]
        kb = MI.key_problems(full_rows, self.legacy_keys(manifest))
        if kb:
            raise ScaleError("planned keys collide:\n  " + "\n  ".join(kb[:20]))
        want = {(str(f), int(b), int(p), int(r)) for f, b in bodies for p in profiles for r in roots}
        return [x for x in full_rows if (x["family"], x["body"], x["profile"], x["root"]) in want]

    def refuse_root(self, path) -> None:
        MI.refuse_root(path, spec=self)
        for p in {os.path.abspath(path), os.path.realpath(path)}:
            for part in Path(p).parts:
                if any(part.startswith(x) for x in self.FOREIGN_PREFIXES):
                    raise ScaleError(f"{path}: '{part}' is another protocol's root (pilot / "
                                     f"{'scale' if self.ROW_SPLIT != 'train' else 'validation'}); {self.VERSION} "
                                     "writes only to its own root")

    # ---- records
    def marker(self, smoke: bool, cfg=None) -> dict:
        c = self.TASK_FAMILY.cfg
        return {"kind": self.ROOT_KIND, "version": self.VERSION, "namespace": self.NAMESPACE, "task_family": c.version,
                "matched_config_sha": c.sha(), "manifest_sha256": V3.MANIFEST_SHA256,
                "profile_split": self.PROFILE_SPLIT, "row_split": self.ROW_SPLIT,
                "seed_rule": f"seed(cfg.seed, 'matched-v3', '{self.SEED_SCOPE}', family, body, profile, root)",
                "bodies": [list(x) for x in self.BODIES], "profiles": list(self.PROFILES), "roots": list(self.ROOTS),
                "select_n": self.SELECT_N, "rank_rule": self.RANK_RULE, "tag_prefix": self.TAG_PREFIX,
                "ppo_overrides": PPO_OVERRIDES, "combined_gate_sha256": self.COMBINED_GATE_SHA256,
                "smoke": bool(smoke)}

    def _block(self) -> dict:
        return {"namespace": self.NAMESPACE, "task_family": self.TASK_FAMILY.cfg.version,
                "manifest_sha256": V3.MANIFEST_SHA256, "ppo_overrides": PPO_OVERRIDES,
                "combined_gate_sha256": self.COMBINED_GATE_SHA256, "profile_split": self.PROFILE_SPLIT}

    def extra_meta(self, row: dict) -> dict:
        return {self.RECORD_KEY + "_grid": dict(self._block(),
                                                 profile_split=V3.profile_split(int(row["profile"]),
                                                                                self.TASK_FAMILY.cfg))}

    def outcomes_extra(self, rows: list[dict]) -> dict:
        return dict(self._block(), init_seeds={r["lineage_id"]: r["init_seed"] for r in rows},
                    keys_checked="distinct across the planned grid and disjoint from legacy keys, the pilot rows' "
                                 "keys and the other (train / val) grid's keys for every train root (plan_rows)",
                    banner=self.BANNER)

    def gate_args(self) -> str:
        return (f"--combined-gate {self.COMBINED_GATE_PATH or '<path>'} "
                f"--combined-gate-sha256 {self.COMBINED_GATE_SHA256 or '<sha256>'}")

    def grid_args(self, a=None) -> str:
        s = f"--split {'train' if self.ROW_SPLIT == 'train' else 'val --unseal-val'} --k-roots {len(self.ROOTS)}"
        if a is not None and getattr(a, "smoke", False):
            s += f" --profiles {','.join(map(str, a.profiles))} --roots {','.join(map(str, a.roots))} --smoke"
        return s

    def next_command(self, a) -> str:
        return (f"JAX_PLATFORMS=cpu uv run --no-sync python scripts/train_matched_v3_scale.py check --out {a.out} "
                f"{self.grid_args(a)} {self.gate_args()}")

    def gate_extra(self, a) -> dict:
        rep = {"v3_scale": dict(self._block(), channels=list(V3.CHANNELS), k_roots=len(self.ROOTS),
                                n_profiles=self.N_PROFILES, permutation_test=P.perm_rule(self.GATE),
                                combined_gate_path=self.COMBINED_GATE_PATH)}
        banners = [self.BANNER]
        if getattr(a, "local", False):
            rep["scope"] = "LOCAL"
            banners.append("LOCAL: trained on local CPU with the planned rows' trainer, budget, seeds and keys; CPU "
                           "numerics differ from the GPU job")
        if getattr(a, "smoke", False):
            banners.append(MI.SMOKE_BANNER)
        rep["banner"] = " | ".join(b for b in banners if b) or None
        return rep

    def gate_stats(self, curves, families, profiles, roots, min_n, n_planned_rows, g=None) -> dict:
        rep = P.pilot_gate(curves, families, profiles, roots, min_n, n_planned_rows, self.GATE if g is None else g)
        rep["thresholds"]["decision_meaning"] = (
            "FIT_ALLOWED = the scaled population meets the pilot gate (valid rows, coverage, within / cross-body "
            "reproducibility, both channels): behaviour-encoder fits may read it" if self.ROW_SPLIT == "train" else
            "FIT_ALLOWED = the sealed validation rows meet the pilot gate (descriptive: their behaviours reproduce "
            "across roots and bodies); scoring only, never fitting")
        return rep


class V3ValSpec(V3ScaleSpec):
    """The 52 sealed val_profile profiles x K roots (explicit unseal only; own namespace / root / ledger)."""

    VERSION = VAL_VERSION
    NAMESPACE = VAL_NAMESPACE
    PROFILE_SPLIT = "val_profile"
    ROW_SPLIT = "val_profile"
    SEED_SCOPE = "val-init"
    OTHER_GRID = "scale"
    TAG_PREFIX = "v3_val_epoch_"
    ROOT_MARKER = "v3_val_root.json"
    OUTCOMES_NAME = "v3_val_outcomes.json"
    OUTCOMES_KIND = "matched_v3_val_outcomes"
    GATE_NAME = "v3_val_check.json"
    GATE_KIND = "matched_v3_val_check"
    RECORD_KEY = "v3_val"
    META_VERSION_KEY = "v3_val_version"
    LEDGER_TOKEN = "v3_val"
    ROOT_KIND = "matched_v3_val_root"
    LOCAL_VERSION = f"{VAL_VERSION}_local"
    CLUSTER_NAMES = (VAL_VERSION,)
    FOREIGN_PREFIXES = (P.VERSION, PB.VERSION) + _SCALE_NAMES
    BANNER = VAL_BANNER


def make_spec(split: str, k_roots: int = DEFAULT_K_ROOTS, combined_gate_sha256: str | None = None,
              combined_gate_path=None, unseal_val: bool = False) -> V3ScaleSpec:
    """The train (scale-up) or the explicitly unsealed validation spec. ``test`` never exists."""
    if split == "train":
        return V3ScaleSpec(k_roots, combined_gate_sha256, combined_gate_path)
    if split == "val":
        if not unseal_val:
            raise ScaleError("validation rows are sealed: --split val needs the explicit --unseal-val flag (rows go "
                             f"to their own {VAL_VERSION} root / ledger)")
        return V3ValSpec(k_roots, combined_gate_sha256, combined_gate_path)
    raise ScaleError(f"split {split!r}: only 'train' and (explicitly unsealed) 'val' exist; test_profile is never "
                     "trained")


class V3ScalePartialSpec(V3ScaleSpec):
    """PARTIAL / interim read of a running TRAIN scale-up root (opt-in): the same rows, seeds, marker and checker as
    ``V3ScaleSpec``, restricted to ``partial_profiles`` (each complete on both bodies x all roots). Its outcomes and
    check are written OUTSIDE the root under their own names / kinds, with decision ``PARTIAL_INTERIM``: no gate
    reader (``matched_v3_pilot.verify_gate``) accepts it, and the final finalize / check never read it."""

    OUTCOMES_NAME = PARTIAL_OUTCOMES_NAME
    OUTCOMES_KIND = PARTIAL_OUTCOMES_KIND
    GATE_NAME = PARTIAL_CHECK_NAME
    GATE_KIND = PARTIAL_KIND

    def __init__(self, k_roots: int = DEFAULT_K_ROOTS, combined_gate_sha256: str | None = None,
                 combined_gate_path: str | None = None, partial_profiles=(), root=None, n_planned_profiles=None):
        super().__init__(k_roots, combined_gate_sha256, combined_gate_path)
        self.PARTIAL_PROFILES = tuple(int(p) for p in partial_profiles)
        self.PARTIAL_ROOT = None if root is None else str(Path(root).resolve())
        self.N_PLANNED_PROFILES = n_planned_profiles if n_planned_profiles is not None else self.N_PROFILES
        self._interim_decision = None

    def partial_record(self) -> dict:
        return {"root": self.PARTIAL_ROOT, "profiles": list(self.PARTIAL_PROFILES),
                "n_profiles": len(self.PARTIAL_PROFILES), "n_planned_profiles": self.N_PLANNED_PROFILES,
                "roots": list(self.ROOTS), "bodies": [list(x) for x in self.BODIES],
                "rule": "a profile is included only when every planned row of it (both bodies x all roots) is "
                        "complete in the root; nothing else is read"}

    def outcomes_extra(self, rows: list[dict]) -> dict:
        return dict(super().outcomes_extra(rows), banner=PARTIAL_BANNER, partial=self.partial_record())

    def next_command(self, a) -> str:
        return "(partial: see the printed behaviour_encoder.py eval --v3-scale-partial command)"

    def gate_stats(self, curves, families, profiles, roots, min_n, n_planned_rows, g=None) -> dict:
        rep = super().gate_stats(curves, families, profiles, roots, min_n, n_planned_rows, g)
        self._interim_decision = rep["decision"]
        return rep

    def gate_extra(self, a) -> dict:
        rep = super().gate_extra(a)
        rep.update(decision=PARTIAL_DECISION, scope="PARTIAL", partial=self.partial_record(),
                   interim_pilot_gate_decision=self._interim_decision,
                   banner=" | ".join(b for b in (PARTIAL_BANNER, rep.get("banner")) if b))
        return rep


def verify_partial_check(path, expect_sha256: str, allow_smoke: bool = False) -> tuple[dict, V3ScalePartialSpec, Path]:
    """(parsed PARTIAL check, its spec, its outcomes path) only if the file's sha256 is the pinned one and the check,
    its outcomes (next to it) and the root marker it names agree. Never a gate: callers label the result PARTIAL."""
    p = Path(path)
    if not isinstance(expect_sha256, str) or len(expect_sha256) != 64:
        raise ScaleError("a PARTIAL check needs its pinned 64-hex sha256")
    if not p.is_file():
        raise ScaleError(f"no PARTIAL check at {p}")
    if sha256_file(p) != expect_sha256:
        raise ScaleError(f"{p}: sha256 != pinned {expect_sha256}")
    c = json.loads(p.read_text())
    if c.get("kind") != PARTIAL_KIND or c.get("version") != VERSION or c.get("namespace") != NAMESPACE \
            or c.get("decision") != PARTIAL_DECISION:
        raise ScaleError(f"{p}: not a {VERSION} PARTIAL check (kind {c.get('kind')!r}, decision {c.get('decision')!r})")
    if c.get("smoke") and not allow_smoke:
        raise ScaleError("smoke PARTIAL check (format check only); refused")
    part, plan, v = c.get("partial") or {}, c.get("plan") or {}, c.get("v3_scale") or {}
    bad = []
    k = len(part.get("roots") or [])
    try:
        spec = V3ScalePartialSpec(k, v.get("combined_gate_sha256"), v.get("combined_gate_path"),
                                  part.get("profiles") or [], part.get("root"), part.get("n_planned_profiles"))
    except ScaleError as e:
        raise ScaleError(f"{p}: {e}") from None
    if list(plan.get("profiles") or []) != list(spec.PARTIAL_PROFILES) or not spec.PARTIAL_PROFILES:
        bad.append("plan profiles != the partial profiles (or none)")
    if list(plan.get("roots") or []) != list(spec.ROOTS):
        bad.append(f"plan roots {plan.get('roots')} != all {k} roots")
    if sorted(map(tuple, plan.get("bodies") or [])) != sorted(BODIES):
        bad.append("plan bodies != both bodies")
    bad += spec.grid_problems(BODIES, spec.PARTIAL_PROFILES, spec.ROOTS, full=False)
    n_plan = len(BODIES) * len(spec.PARTIAL_PROFILES) * len(spec.ROOTS)
    elig = [t["lineage_id"] for t in c.get("teachers") or [] if t.get("status") == "ok"]
    if len(c.get("teachers") or []) != n_plan or elig != c.get("eligible"):
        bad.append("teachers / eligible list inconsistent with the partial plan")
    root = Path(part.get("root") or "")
    mk = root / spec.ROOT_MARKER
    if not mk.is_file() or json.loads(mk.read_text()) != spec.marker(bool(c.get("smoke"))):
        bad.append(f"{root}: no matching {spec.ROOT_MARKER} (not the scale root this check was made on)")
    op = p.parent / PARTIAL_OUTCOMES_NAME
    if not op.is_file() or sha256_file(op) != c.get("outcomes_sha256"):
        bad.append(f"{op}: missing or changed since the PARTIAL check")
    elif json.loads(op.read_text()).get("kind") != PARTIAL_OUTCOMES_KIND:
        bad.append(f"{op}: not PARTIAL outcomes")
    if bad:
        raise ScaleError(f"{p}: PARTIAL check refused:\n  " + "\n  ".join(bad))
    return c, spec, op


# ====================================================================== local task order / locks / status

def order_tasks(tasks: list[dict], rows: list[dict], order: str = "index", bodies=BODIES) -> list[dict]:
    """The local launcher's run order of the (unchanged) task table. ``index``: task index (the default, as the
    array). ``interleave``: by the first planned profile each task covers, then body: with the default equal chunks
    Ant chunk i, Walker chunk i, Ant chunk i + 1, ...; rows inside a task stay in plan order (profile-major, roots
    inner), so concurrent workers finish whole profiles on both bodies together."""
    if order == "index":
        return list(tasks)
    if order != "interleave":
        raise ScaleError(f"order {order!r}: one of {LOCAL_ORDERS}")
    prof = {r["lineage_id"]: r["profile"] for r in rows}
    pos: dict[int, int] = {}
    for r in rows:
        pos.setdefault(r["profile"], len(pos))
    bix = {f: i for i, (f, _) in enumerate(bodies)}
    return sorted(tasks, key=lambda t: (min(pos[prof[l]] for l in t["lineages"]), bix[t["family"]], t["task"]))


def complete_profiles(state, spec: V3ScaleSpec, profiles=None, roots=None) -> list[int]:
    """Profiles (plan order) whose every planned row, both bodies x all ``roots``, has ``state(lineage) ==
    'complete'``."""
    profiles = spec.PROFILES if profiles is None else profiles
    roots = spec.ROOTS if roots is None else roots
    return [int(p) for p in profiles
            if all(state(spec.lineage_id(f, b, p, r)) == "complete" for f, b in spec.BODIES for r in roots)]


def staging_activity(out, stale_minutes: float = 60.0, now: float | None = None) -> dict:
    """Rows under ``<out>/staging``: ``training`` (only attempts.jsonl: a stop loses the row's progress, it resumes
    with the same seeds), ``exporting`` (export / acceptance files written in the last ``stale_minutes``: a stop now
    makes the row a permanent failure) and ``stale`` (export files, untouched for longer: an earlier interrupted
    export, already a failure)."""
    import time as _t

    now = _t.time() if now is None else now
    out = Path(out)
    rep = {"training": [], "exporting": [], "stale": []}
    st = out / "staging"
    if not st.is_dir():
        return rep
    for att in sorted(st.rglob("attempts.jsonl")):
        d = att.parent
        lid = str(d.relative_to(st))
        files = [p for p in d.rglob("*") if p.is_file() and p.name != "attempts.jsonl"]
        if not files:
            rep["training"].append(lid)
        elif now - max(p.stat().st_mtime for p in files) <= stale_minutes * 60:
            rep["exporting"].append(lid)
        else:
            rep["stale"].append(lid)
    return rep


def row_lock_path(out, lid: str) -> Path:
    return Path(out) / LOCK_DIR / "rows" / (lid.replace("/", "__") + ".lock")


def try_lock(path) -> int | None:
    """An exclusive non-blocking ``flock`` on ``path`` (fd, held until the process exits or ``unlock``), or None
    if another process holds it. The kernel drops the lock when the holder dies (also on SIGKILL)."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd


def unlock(fds) -> None:
    import fcntl

    for fd in fds:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def lock_rows(out, lids) -> list[int]:
    """Exclusive locks on every row of ``lids`` (all or nothing): ScaleError listing the rows another process holds."""
    fds, held = [], []
    for lid in lids:
        fd = try_lock(row_lock_path(out, lid))
        if fd is None:
            held.append(lid)
        else:
            fds.append(fd)
    if held:
        unlock(fds)
        raise ScaleError(f"{len(held)} row(s) are locked by another running process (another local launcher / task "
                         f"on this root): {held[:4]}{' ...' if len(held) > 4 else ''}; stop it first")
    return fds


def _flag(tokens: list[str], name: str):
    for i, t in enumerate(tokens):
        if t == name and i + 1 < len(tokens):
            return tokens[i + 1]
        if t.startswith(name + "="):
            return t.split("=", 1)[1]
    return None


def conflicting_processes(ps_rows, self_pid: int, out, repo_root) -> list[str]:
    """Other processes (``ps_rows`` = (pid, ppid, command)) running ``train_matched_v3_scale.py local`` or ``train``
    on the root ``out`` (the current process and its ancestors excluded; ``local --dry-run`` ignored). Catches
    launchers that predate the lock files."""
    import shlex

    parent = {int(p): int(pp) for p, pp, _ in ps_rows}
    mine, p = set(), int(self_pid)
    while p and p not in mine:
        mine.add(p)
        p = parent.get(p, 0)
    out = Path(os.path.abspath(out))
    repo_root = Path(repo_root)

    def resolve(x):
        x = Path(x)
        return Path(os.path.abspath(x if x.is_absolute() else repo_root / x))

    bad = []
    for pid, _, cmd in ps_rows:
        if int(pid) in mine or "train_matched_v3_scale.py" not in cmd:
            continue
        try:
            tok = shlex.split(cmd)
        except ValueError:
            tok = cmd.split()
        i = next((k for k, t in enumerate(tok) if t.endswith("train_matched_v3_scale.py")), None)
        if i is None or i + 1 >= len(tok):
            continue
        sub = tok[i + 1]
        if sub == "local" and "--dry-run" not in tok:
            split = _flag(tok, "--split") or "train"
            name = f"{VERSION if split == 'train' else VAL_VERSION}_local"
            target = _flag(tok, "--local-out") or f"runs/{name}"
        elif sub == "train":
            target = _flag(tok, "--out")
            if target is None:
                continue
        else:
            continue
        if resolve(target) == out:
            bad.append(f"pid {pid}: {cmd[:160]}")
    return bad


def ps_rows() -> list[tuple[int, int, str]] | None:
    """(pid, ppid, command) of every process, or None if ``ps`` is unavailable."""
    import subprocess

    try:
        txt = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,command="], capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in txt.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


# ====================================================================== local roots

def local_problems(spec: V3ScaleSpec, out, ledger=None) -> list[str]:
    """A local run writes only to its own root / ledger: final component contains 'local', never the cluster name."""
    bad = []
    for what, p in (("--out", out), ("--ledger", ledger)):
        if p is None:
            continue
        parts = Path(os.path.abspath(p)).parts
        if any(x in spec.CLUSTER_NAMES for x in parts):
            bad.append(f"{what} {p}: '{spec.VERSION}' is the cluster root / ledger name; a local run uses its own")
        if "local" not in Path(p).name:
            bad.append(f"{what} {p}: the final path component must contain 'local' (e.g. {spec.LOCAL_VERSION})")
    return bad


# ====================================================================== cost

def task_table(rows: list[dict], chunk: dict[str, int], bodies=BODIES) -> list[dict]:
    return P.task_table(rows, chunk, bodies)


def wall_hours(tasks: list[dict], workers: int, minutes: dict[str, float], setup_min: float) -> float:
    """Wall hours of ``tasks`` taken in order by ``workers`` concurrent slots (array concurrency or local workers)."""
    return P.local_wall_hours(tasks, workers, minutes, setup_min)


def cost_report(tasks: list[dict], concurrency: int = MAX_CONCURRENT, local_workers: int = LOCAL_DEFAULT_WORKERS,
                gpu_minutes: dict[str, float] = GPU_MINUTES_PER_ROW, local_minutes: dict[str, float] = LOCAL_MINUTES_PER_ROW,
                setup_min: float = TASK_SETUP_MIN, factor: float = GPU_PLANNING_FACTOR) -> dict:
    gpu = P.cost(tasks, gpu_minutes, setup_min)
    slow = {f: m * factor for f, m in gpu_minutes.items()}
    gpu_slow = P.cost(tasks, slow, setup_min)
    rows = sum(t["n_rows"] for t in tasks)
    local_row_h = sum(t["n_rows"] * local_minutes[t["family"]] for t in tasks) / 60
    return {
        "rows": rows, "tasks": len(tasks),
        "gpu": {"minutes_per_row": dict(gpu_minutes), "setup_minutes_per_task": setup_min,
                "gpu_hours": gpu["gpu_hours"], "row_gpu_hours": gpu["row_gpu_hours"],
                "max_task_hours": gpu["max_task_hours"], "task_hours": gpu["task_hours"],
                "wall_hours_at_concurrency": wall_hours(tasks, concurrency, gpu_minutes, setup_min),
                "concurrency": concurrency, "planning_factor": factor,
                "gpu_hours_at_factor": gpu_slow["gpu_hours"], "max_task_hours_at_factor": gpu_slow["max_task_hours"],
                "wall_hours_at_factor": wall_hours(tasks, concurrency, slow, setup_min),
                "source": "2080 Ti matched_prospective_v1 rows (train28-1204): same trainer, budget, per-epoch "
                          "selection scorer and acceptance"},
        "local": {"minutes_per_row_per_worker": dict(local_minutes), "workers": local_workers,
                  "worker_hours": round(local_row_h, 1),
                  "wall_hours": wall_hours(tasks, local_workers, local_minutes, LOCAL_TASK_SETUP_MIN),
                  "source": "matched_v3_pilot_local batch records (M1 Max, 4 concurrent workers): batch wall / rows"}}


def measure_row_minutes(root) -> dict:
    """Measured minutes per row from a root's ``batches/*.json`` (one per array task / local worker): per family the
    batch wall time divided by its rows (includes setup and per-epoch selection) and the median per-row total."""
    out: dict[str, dict] = {}
    for f in sorted(Path(root).glob("batches/*.json")):
        b = json.loads(f.read_text())
        fam = b.get("family")
        if not fam or not b.get("K"):
            continue
        d = out.setdefault(fam, {"batches": 0, "rows": 0, "wall_s": 0.0, "row_total_s": []})
        d["batches"] += 1
        d["rows"] += int(b["K"])
        d["wall_s"] += float(b["wall_s"])
        d["row_total_s"] += [float(s["total_s"]) for s in b.get("specialists") or []]
    return {fam: {"batches": d["batches"], "rows": d["rows"],
                  "wall_minutes_per_row": round(d["wall_s"] / d["rows"] / 60, 2),
                  "median_row_total_minutes": round(float(np.median(d["row_total_s"])) / 60, 2)
                  if d["row_total_s"] else None}
            for fam, d in out.items()}


def chunk_problems(tasks: list[dict], minutes: dict[str, float] = GPU_MINUTES_PER_ROW,
                   setup_min: float = TASK_SETUP_MIN, factor: float = GPU_PLANNING_FACTOR,
                   limit_h: float = MAX_TASK_HOURS) -> list[str]:
    worst = P.cost(tasks, {f: m * factor for f, m in minutes.items()}, setup_min)["max_task_hours"]
    if worst >= limit_h:
        return [f"a task needs {worst:.2f} h at {factor}x the measured minutes per row (>= the {limit_h} h limit): "
                "lower --chunk-ant / --chunk-walker"]
    return []


__all__ = ["BODIES", "DEFAULT_CHUNK", "DEFAULT_K_ROOTS", "GPU_MINUTES_PER_ROW", "GPU_PLANNING_FACTOR",
           "LOCAL_DEFAULT_WORKERS", "LOCAL_MINUTES_PER_ROW", "LOCAL_ORDERS", "MAX_CONCURRENT", "MAX_TASK_HOURS",
           "NAMESPACE", "PARTIAL_BANNER", "PARTIAL_DECISION", "PARTIAL_KIND", "PPO_OVERRIDES", "ScaleError",
           "TASK_SETUP_MIN", "V3ScalePartialSpec", "V3ScaleSpec", "V3ValSpec", "VAL_BANNER", "VAL_NAMESPACE",
           "VAL_VERSION", "VERSION", "chunk_problems", "combined_gate_problems", "complete_profiles",
           "conflicting_processes", "cost_report", "local_problems", "lock_rows", "make_spec", "measure_row_minutes",
           "order_tasks", "ps_rows", "row_lock_path", "sha256_file", "staging_activity", "task_table", "try_lock",
           "unlock", "verify_combined_gate", "verify_partial_check", "wall_hours"]
