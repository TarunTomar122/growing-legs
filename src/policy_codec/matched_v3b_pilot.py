"""matched_v3b_pilot: Walker-only re-pilot of matched_v3 with a longer PPO horizon (Walker discounting 0.99 -> 0.997).

Why (diagnosis of the matched_v3 local pilot, runs/matched_v3_pilot_local; training split only)
--------------------------------------------------------------------------------------------
* Final: Ant 30/32 valid, Walker 23/32 (needs 28) and m03 uncovered -> DO_NOT_FIT on valid:walker /
  coverage:walker only (within / cross-body margins +0.58 / +0.59, both channels pass). The 9 rejected Walker rows
  are survival failures (m14 r1 and m18 r1 also on track). Two failure modes, read from the per-epoch selection
  scores (32 selection resets, 10 epochs):
  - never learned (m03 r0, m03 r1, m07 r0, m09 r0; m18 r1 too, except one epoch at survival 0.75 / track
    0.25, which it selected and failed on track): survival 0 at every epoch,
    every reset falls at nearly the same step (m03 r0 463..516, m03 r1 409..443, m07 r0 240..303) and the fall
    is only slowly postponed (median steps alive m03 r1 266 -> 488 over 10 epochs), while the per-step reward
    while alive is 4.0 to 4.2, close to the passing rows' 4.6 to 4.8;
  - learned, then traded away (m02 r1: selection survival 0.53 at epoch 3 -> 0 from epoch 5 while track rose
    0.47 -> 0.68; m16 r0 accepted at epoch 3 but survival 0.81 -> 0 by epoch 9 while track rose 0.45 -> 0.83).
* Not a crouch-feasibility problem: falling rows track the height profile well (corr(z, target) 0.96 and 0.98 on
  m03); the target height at the fall is near the band centre (median 0.89 h0); the never-learned rows keep a
  forward-pitched torso (mean pitch +0.36..+0.44 rad vs -0.53..+0.30 on accepted v3 rows) and terminate on height
  (z < 0.6 h0) while pitching forward. Four of the rejected profiles (m03 / m07 / m09 / m11) are the four with
  the fastest height changes (0.35..0.39 h0/s) and the deepest crouch (<= 0.823 h0), so profile difficulty raises the
  risk; but the other root of m07 / m09 / m11 is accepted and m18 r1 (the gentlest profile, 0.25 h0/s, min 0.845
  h0) shows the same never-learned pattern, so the band is trackable while surviving.
* Mechanism: Walker's PPO discount 0.99 at a 0.008 s control step is a 100-step = 0.8 s horizon (Ant: 0.97 at
  0.05 s = 1.67 s). A fall 2..4 s ahead costs gamma^250 = 8% .. gamma^500 = 0.7% of the discounted value, so the
  discounted objective barely separates "track precisely, fall at 4 s" from "track precisely forever". matched-v1
  got away with it because nothing rewarded a fragile posture (height weight 0.3: every surviving v1 Walker row
  earns 3.0..3.2 per step); v3's height term (weight 2.0, sigma 0.07 h0, centre 0.90 h0) is worth up to
  2.0 per step, so a fragile crouched gait out-earns a robust one by ~1 per step and wins under gamma 0.99.
  ``break_even_rate``: under 0.99 a surviving gait must earn >= 3.97 / step to beat a 4.0 / step gait that falls
  at step 500 (>= 3.68 vs a fall at 250); under 0.997 >= 3.27 (>= 2.22).

Fix (one variable, opt-in)
--------------------------
Walker PPO discounting 0.997 (horizon 333 steps = 2.7 s, covering the 2 s phases and the 2..4 s fall times; the
value Brax's own walker2d PPO example uses at this 0.008 s step). Nothing else changes: the matched_v3 task family
(``matched_v3.DEFAULT``, config sha, sealed manifest and its sha256, height band, reward weights, the 16 pilot
train profiles, train / val_profile / test_profile split, roots), the Walker budget (30M steps, 10 epochs), the
prospective rank rule, acceptance, strict checker and gate thresholds. Ant is not retrained. Rejected: an alive
bonus / termination penalty cannot fix a fall the discount hides (to beat a 4.0 / step gait falling at step 500
under 0.99 the per-step alive bonus would need to exceed ~150); a narrower Walker band would change the behaviour
family across bodies and shrink the private signal; a larger budget only prolongs the slow drift (~25 steps per
epoch on m03 r1) and lets the trade-off rows trade more.

Rows (paired with matched_v3)
-----------------------------
Walker b00 x the same 16 train profiles x the same 2 roots = 32 rows in namespace ``matched-v3b/`` with exactly the
matched_v3 Walker rows' keys (init seed, selection seed, acceptance key +1, progress key +7): a paired design in
which the discount is the only difference (no seed reroll; every Walker row is retrained, none is reused). Its
own root / ledger names; refuses the matched_v3 roots.

Combined gate (``combined_gate``)
--------------------------------
The pilot gate (``matched_v3_pilot.pilot_gate``, thresholds unchanged) on Ant rows from the matched_v3 root and
Walker rows from the v3b root, only if: both roots are finalized production roots of the same grid (profiles,
roots, task config sha, manifest sha256), every Ant row of the v3 root is final with the default Ant PPO config,
every Walker row of the v3b root is final with the v3b Walker config and the v3 Walker keys, and the v3 gate (if
written) is recorded by sha256. Written once to its own file; labels LOCAL like ``check --local``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import matched_v3 as V3
from . import matched_v3_pilot as P

VERSION = "matched_v3b_pilot"
NAMESPACE = "matched-v3b"
BODIES: tuple[tuple[str, int], ...] = (("walker", 0),)
V3_DISCOUNTING = {"ant": 0.97, "walker": 0.99}      # train_matched / zoo FAMILY_DEFAULTS (unchanged)
WALKER_DISCOUNTING = 0.997
PPO_OVERRIDES = {"walker": {"discounting": WALKER_DISCOUNTING}}
CONTROL_DT = dict(V3.EXPECTED_DT)
LOCAL_VERSION = f"{VERSION}_local"
COMBINED_GATE_NAME = "v3b_combined_gate.json"
COMBINED_GATE_KIND = "matched_v3b_combined_gate"


class V3bError(P.PilotError):
    """Fail-closed refusal (all problems listed)."""


# ====================================================================== rationale

def horizon(family: str, gamma: float) -> dict:
    steps = 1.0 / (1.0 - gamma)
    return {"discounting": gamma, "horizon_steps": round(steps, 1), "horizon_s": round(steps * CONTROL_DT[family], 3)}


def discounted_value(rate: float, steps_alive: int, gamma: float) -> float:
    """Discounted return from reset of a gait earning ``rate`` per step until it falls after ``steps_alive``."""
    return rate * (1.0 - gamma ** steps_alive) / (1.0 - gamma)


def break_even_rate(fall_rate: float, fall_step: int, gamma: float, episode: int = 1000) -> float:
    """Per-step reward a gait that survives the whole episode needs to beat ``fall_rate`` falling at ``fall_step``
    under ``gamma`` (both from reset)."""
    return discounted_value(fall_rate, fall_step, gamma) / ((1.0 - gamma ** episode) / (1.0 - gamma))


def discount_rationale() -> dict:
    cmp = {}
    for g in (V3_DISCOUNTING["walker"], WALKER_DISCOUNTING):
        cmp[str(g)] = {f"fall_at_{t}": round(break_even_rate(4.0, t, g), 2) for t in (250, 500)}
    return {"horizons": {"ant_v3": horizon("ant", V3_DISCOUNTING["ant"]),
                         "walker_v3": horizon("walker", V3_DISCOUNTING["walker"]),
                         "walker_v3b": horizon("walker", WALKER_DISCOUNTING)},
            "break_even_surviving_rate_vs_4_per_step_fall": cmp,
            "v3_walker_per_step_reward": {"failing_rows_alive": [4.0, 4.2], "passing_rows": [4.6, 4.8],
                                          "matched_v1_walker": [3.0, 3.2]},
            "ppo_overrides": PPO_OVERRIDES,
            "unchanged": "task family (config, manifest, band, weights), profiles, splits, roots, budget, rank rule, "
                         "acceptance, strict checker, gate thresholds; Ant not retrained"}


# ====================================================================== protocol spec

class V3bPilotSpec(P.V3PilotSpec):
    """Walker-only v3 re-pilot with ``PPO_OVERRIDES``; keys paired with the matched_v3 Walker rows."""

    VERSION = VERSION
    NAMESPACE = NAMESPACE
    BODIES = BODIES
    PPO_OVERRIDES = PPO_OVERRIDES
    TAG_PREFIX = "v3b_pilot_epoch_"
    ROOT_MARKER = "v3b_pilot_root.json"
    OUTCOMES_NAME = "v3b_pilot_outcomes.json"
    OUTCOMES_KIND = "matched_v3b_pilot_outcomes"
    GATE_NAME = COMBINED_GATE_NAME
    GATE_KIND = COMBINED_GATE_KIND
    RECORD_KEY = "v3b_pilot"
    META_VERSION_KEY = "v3b_pilot_version"
    LEDGER_TOKEN = "v3b_pilot"
    ROOT_KIND = "matched_v3b_pilot_root"
    LOCAL_VERSION = LOCAL_VERSION
    ORIGINAL_ROOT_NAMES = P.V3PilotSpec.ORIGINAL_ROOT_NAMES + (P.VERSION, P.LOCAL_VERSION)

    def __init__(self, n_profiles: int = P.DEFAULT_N_PROFILES, k_roots: int = P.DEFAULT_K_ROOTS):
        super().__init__(n_profiles, k_roots)
        self.v3 = P.V3PilotSpec(n_profiles, k_roots)

    def __repr__(self):
        return f"V3bPilotSpec(n_profiles={self.N_PROFILES}, k_roots={len(self.ROOTS)})"

    # ---- paired keys: init seed is the task family's (unchanged config); selection seed of the v3 lineage
    def v3_lineage_id(self, lid: str) -> str:
        pre = f"{NAMESPACE}/"
        if not lid.startswith(pre):
            raise V3bError(f"{lid} is not a {NAMESPACE} lineage")
        return f"{P.NAMESPACE}/" + lid[len(pre):]

    def selection_seed(self, lid: str, init_seed_: int) -> int:
        return self.v3.selection_seed(self.v3_lineage_id(lid), init_seed_)

    def refuse_root(self, path) -> None:
        super().refuse_root(path)
        import os

        for p in {os.path.abspath(path), os.path.realpath(path)}:
            for part in Path(p).parts:
                if part.startswith(P.VERSION) and not part.startswith(VERSION):
                    raise V3bError(f"{path}: '{part}' is a matched_v3 pilot root; v3b writes only to its own root")

    # ---- records
    def marker(self, smoke: bool, cfg=None) -> dict:
        return dict(super().marker(smoke, cfg), ppo_overrides=PPO_OVERRIDES, paired_with=P.VERSION,
                    key_rule="init / selection / acceptance / progress keys of the matched_v3 Walker row of the same "
                             "(profile, root)")

    def extra_meta(self, row: dict) -> dict:
        return {"v3b_pilot": {"namespace": NAMESPACE, "task_family": self.TASK_FAMILY.cfg.version,
                              "manifest_sha256": V3.MANIFEST_SHA256, "ppo_overrides": PPO_OVERRIDES,
                              "paired_v3_lineage_id": self.v3_lineage_id(row["lineage_id"]),
                              "profile_split": V3.profile_split(int(row["profile"]), self.TASK_FAMILY.cfg)}}

    def outcomes_extra(self, rows: list[dict]) -> dict:
        return dict(super().outcomes_extra(rows), ppo_overrides=PPO_OVERRIDES,
                    paired_v3_lineages={r["lineage_id"]: self.v3_lineage_id(r["lineage_id"]) for r in rows},
                    keys_checked="the matched_v3 Walker rows' keys (paired design), disjoint from legacy keys")

    def next_command(self, a) -> str:
        return (f"JAX_PLATFORMS=cpu uv run --no-sync python scripts/train_matched_v3.py combine --local "
                f"--v3b-root {a.out} {self.grid_args(a)}")

    def gate_stats(self, *args, **kw):
        raise V3bError("matched_v3b is Walker-only: gate it with the v3 Ant rows (train_matched_v3.py combine)")


# ====================================================================== combined gate

def _read(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.is_file() else None


def _grid(sp: P.V3PilotSpec, profiles=None, roots=None) -> tuple[list[int], list[int]]:
    return list(sp.PROFILES if profiles is None else profiles), list(sp.ROOTS if roots is None else roots)


def combine_problems(v3_root: Path, v3b_root: Path, v3: P.V3PilotSpec, v3b: V3bPilotSpec, expected_ppo,
                     smoke: bool = False, profiles=None, roots=None) -> list[str]:
    """Every reason the Ant rows of ``v3_root`` and the Walker rows of ``v3b_root`` may NOT be gated together.
    ``expected_ppo(family, smoke, spec)``: ``train_matched_prospective.expected_ppo``. ``profiles`` / ``roots``
    (smoke subsets only): default the whole pilot grid."""
    bad = []
    profiles, roots = _grid(v3, profiles, roots)
    if not smoke and (profiles, roots) != _grid(v3):
        return ["a production combined gate covers the whole pilot grid (subsets only with smoke)"]
    v3_root, v3b_root = Path(v3_root), Path(v3b_root)
    if v3_root.resolve() == v3b_root.resolve():
        return ["--v3-root and --v3b-root are the same directory"]
    if (v3.N_PROFILES, v3.ROOTS) != (v3b.N_PROFILES, v3b.ROOTS) or v3.PROFILES != v3b.PROFILES:
        bad.append("v3 and v3b specs differ in profiles / roots")
    if v3.TASK_FAMILY.cfg.sha() != v3b.TASK_FAMILY.cfg.sha():
        bad.append("task family config differs")
    for name, root, sp in (("v3", v3_root, v3), ("v3b", v3b_root, v3b)):
        mk = _read(root / sp.ROOT_MARKER)
        if mk != sp.marker(smoke):
            bad.append(f"{name} root {root}: {sp.ROOT_MARKER} missing or != the {sp.VERSION} "
                       f"{'smoke' if smoke else 'production'} marker of this grid")
        elif (mk.get("matched_config_sha"), mk.get("manifest_sha256")) != (V3.DEFAULT.sha(), V3.MANIFEST_SHA256):
            bad.append(f"{name} root: task config / manifest sha differ")
    if bad:
        return bad
    # the per-family PPO configs: Ant exactly the default (not retrained), Walker exactly the override
    ant_ref, wal_ref = expected_ppo("ant", smoke, v3), expected_ppo("walker", smoke, v3)
    if expected_ppo("ant", smoke, v3b) != ant_ref:
        bad.append("v3b would change the Ant PPO config")
    want_w = dict(wal_ref, **PPO_OVERRIDES["walker"])
    if expected_ppo("walker", smoke, v3b) != want_w or want_w == wal_ref:
        bad.append("v3b Walker PPO config is not v3's with the discount override")
    out3, out3b = _read(v3_root / v3.OUTCOMES_NAME), _read(v3b_root / v3b.OUTCOMES_NAME)
    if out3 is None or out3.get("kind") != v3.OUTCOMES_KIND or bool(out3.get("smoke")) != smoke:
        return bad + [f"v3 root: {v3.OUTCOMES_NAME} missing or not a {v3.VERSION} outcomes file (run finalize)"]
    if out3b is None or out3b.get("kind") != v3b.OUTCOMES_KIND or bool(out3b.get("smoke")) != smoke:
        return bad + [f"v3b root: {v3b.OUTCOMES_NAME} missing or not a {v3b.VERSION} outcomes file (run finalize)"]
    if (out3.get("ppo_config") or {}).get("ant") != ant_ref:
        bad.append("v3 outcomes: Ant ppo_config != the default")
    if (out3b.get("ppo_config") or {}).get("walker") != want_w:
        bad.append("v3b outcomes: Walker ppo_config != v3's with the discount override")
    if sorted((out3b.get("ppo_config") or {})) != ["walker"]:
        bad.append("v3b outcomes cover a body other than Walker")
    for name, o in (("v3", out3), ("v3b", out3b)):
        g = o.get("grid") or {}
        if not (set(profiles) <= set(g.get("profiles") or []) and set(roots) <= set(g.get("roots") or [])):
            bad.append(f"{name} outcomes grid does not cover the gated grid")
    ant_plan = v3.plan_rows(bodies=[("ant", 0)], profiles=profiles, roots=roots, full=False)
    wal3 = {(r["profile"], r["root"]): r for r in v3.plan_rows(bodies=[("walker", 0)], profiles=profiles,
                                                                    roots=roots, full=False)}
    by3 = {x["lineage_id"]: x for x in out3.get("rows") or []}
    by3b = {x["lineage_id"]: x for x in out3b.get("rows") or []}
    for r in ant_plan:
        x = by3.get(r["lineage_id"])
        if x is None or x.get("outcome") not in ("pass", "fail"):
            bad.append(f"{r['lineage_id']}: not final in the v3 outcomes "
                       f"({None if x is None else x.get('outcome')})")
    for r in v3b.plan_rows(profiles=profiles, roots=roots, full=not smoke):
        x = by3b.get(r["lineage_id"])
        if x is None or x.get("outcome") not in ("pass", "fail"):
            bad.append(f"{r['lineage_id']}: not final in the v3b outcomes "
                       f"({None if x is None else x.get('outcome')})")
        w = wal3[(r["profile"], r["root"])]
        for k in ("init_seed", "selection_seed", "acceptance_key", "progress_key"):
            if r[k] != w[k]:
                bad.append(f"{r['lineage_id']}: {k} {r[k]} != the paired v3 row's {w[k]}")
    return bad


def combined_rows(v3_root: Path, v3b_root: Path, v3: P.V3PilotSpec, v3b: V3bPilotSpec, MIS, CHK,
                  smoke: bool = False, profiles=None, roots=None):
    """Strict-checker rows: Ant from the v3 root, Walker from the v3b root, each bound to its own finalize record."""
    profiles, roots = _grid(v3, profiles, roots)
    ant_plan = v3.plan_rows(bodies=[("ant", 0)], profiles=profiles, roots=roots, full=False)
    wal_plan = v3b.plan_rows(profiles=profiles, roots=roots, full=not smoke)
    ant = MIS.load_rows(Path(v3_root), ant_plan, v3)
    wal = MIS.load_rows(Path(v3b_root), wal_plan, v3b)
    rows = ant + wal
    CHK.check_rows(rows, [("ant", 0), ("walker", 0)], V3.DEFAULT, CHK.StrictGates(), score=v3.TASK_FAMILY.score_row)
    for root, part, sp in ((v3_root, ant, v3), (v3b_root, wal, v3b)):
        outs = json.loads((Path(root) / sp.OUTCOMES_NAME).read_text())
        MIS.bind_rows(Path(root), part, {x["lineage_id"]: x for x in outs["rows"]}, sp)
    return rows


def combined_gate(v3_root: Path, v3b_root: Path, write: Path, v3: P.V3PilotSpec, v3b: V3bPilotSpec, MIS, CHK,
                  local: bool, smoke: bool = False, profiles=None, roots=None, log=print) -> dict:
    """Write-once combined pilot gate (thresholds unchanged). Refuses (all reasons) unless ``combine_problems`` is
    empty. ``smoke`` (format check on smoke roots / grid subsets): labelled smoke, never FIT_ALLOWED."""
    from .schema import atomic_write_json

    write = Path(write)
    if write.exists():
        raise V3bError(f"{write} exists; the combined gate is evaluated once (write-once)")
    for root in (v3_root, v3b_root):
        if local:
            bad = P.local_problems(root)
            if bad:
                raise V3bError("combine --local refused:\n  " + "\n  ".join(bad))
    v3b.refuse_root(write.parent)
    profiles, roots = _grid(v3, profiles, roots)
    bad = combine_problems(v3_root, v3b_root, v3, v3b, MIS.TP.expected_ppo, smoke, profiles, roots)
    if bad:
        raise V3bError("combined gate refused:\n  " + "\n  ".join(bad))
    rows = combined_rows(v3_root, v3b_root, v3, v3b, MIS, CHK, smoke, profiles, roots)
    g = CHK.StrictGates()
    nb, elig = CHK.grid_layout(g, V3.DEFAULT.push_s)
    if int(elig.sum()) != v3.EXPECTED_ELIGIBLE_BINS:
        raise V3bError(f"{int(elig.sum())} eligible bins != {v3.EXPECTED_ELIGIBLE_BINS}")
    min_n = int(math.ceil(g.min_bin_cover * elig.sum())) * v3.TASK_FAMILY.n_channels
    curves = {(r["family"], r["profile"], r["root"]): r["_curve"] for r in rows if r["status"] == "ok"}
    stats = P.pilot_gate(curves, ["ant", "walker"], profiles, roots, min_n, len(rows), v3.GATE)
    if smoke:                                               # a smoke gate never allows a fit
        stats["gates"]["full_grid"] = False
        stats["failed_gates"].append("full_grid")
        stats["decision"] = "DO_NOT_FIT"
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    def clean(r):
        c = {k: v for k, v in r.items() if not k.startswith("_") and k != "ppo_config"}
        if r.get("_curve") is not None:
            c["response"] = [None if not np.isfinite(x) else round(float(x), 6) for x in r["_curve"]]
        return c

    v3_gate = Path(v3_root) / v3.GATE_NAME
    sc = P.local_scope(v3, profiles, roots) if local else {}
    note = ("COMBINED: Ant rows of the matched_v3 pilot root + Walker rows of the matched_v3b root (Walker PPO "
            f"discounting {WALKER_DISCOUNTING}, keys paired with the v3 Walker rows); thresholds unchanged")
    rep = {"kind": COMBINED_GATE_KIND, "version": VERSION, "namespace": NAMESPACE, "smoke": bool(smoke),
           "decision": stats["decision"], "failed_gates": stats["failed_gates"], "gates": stats["gates"],
           "per_body": stats["per_body"], "cross_body": stats["cross_body"], "gate_config": stats["gate_config"],
           "thresholds": stats["thresholds"], "statistical_unit": stats["statistical_unit"],
           "eligible": [r["lineage_id"] for r in rows if r["status"] == "ok"],
           "summary": {"planned": len(rows), "status_counts": counts},
           "sources": {"ant": {"root": str(Path(v3_root).resolve()), "version": v3.VERSION,
                               "outcomes_sha256": v3.sha256_file(Path(v3_root) / v3.OUTCOMES_NAME),
                               "v3_gate_sha256": v3.sha256_file(v3_gate) if v3_gate.is_file() else None,
                               "v3_gate_decision": (_read(v3_gate) or {}).get("decision"),
                               "v3_gate_failed": (_read(v3_gate) or {}).get("failed_gates")},
                       "walker": {"root": str(Path(v3b_root).resolve()), "version": v3b.VERSION,
                                  "outcomes_sha256": v3b.sha256_file(Path(v3b_root) / v3b.OUTCOMES_NAME),
                                  "ppo_overrides": PPO_OVERRIDES}},
           "grid": {"window_s": g.window_s, "grid_s": g.grid_s, "eligible_bins": int(elig.sum()),
                    "min_overlap_bins": min_n},
           "config": V3.DEFAULT.to_json(), "manifest_sha256": V3.MANIFEST_SHA256,
           "plan": {"bodies": [["ant", 0], ["walker", 0]], "profiles": profiles, "roots": roots},
           "rationale": discount_rationale(), "teachers": [clean(r) for r in rows],
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           **sc, "banner": " | ".join(x for x in (sc.get("local", {}).get("note"), note,
                                                   P.MI.SMOKE_BANNER if smoke else None) if x)}
    write.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(write, rep)
    for f, v in rep["per_body"].items():
        log(f"{f}: valid {v['valid']}/{v['planned']} within " + (
            f"margin {v['within_body']['margin']:+.3f} p {v['within_body']['p_one_sided']:.4g}"
            if v["within_body"].get("ok") else f"FAIL {v['within_body'].get('reason')}"))
    x = rep["cross_body"]
    log("cross body: " + (f"margin {x['margin']:+.3f} p {x['p_one_sided']:.4g}" if x.get("ok") else f"FAIL {x['reason']}"))
    log(json.dumps({"decision": rep["decision"], "failed_gates": rep["failed_gates"], **rep["summary"]}))
    log(f"combined gate -> {write}  sha256 {v3.sha256_file(write)}")
    return rep


__all__ = ["BODIES", "COMBINED_GATE_KIND", "COMBINED_GATE_NAME", "LOCAL_VERSION", "NAMESPACE", "PPO_OVERRIDES",
           "V3bError", "V3bPilotSpec", "VERSION", "WALKER_DISCOUNTING", "break_even_rate", "combine_problems",
           "combined_gate", "combined_rows", "discount_rationale", "discounted_value", "horizon"]
