"""Matched-data pilot: identical public programs, private time-varying speed profiles.

Goal: teachers whose *public* interface (cue ports, phase clock, commands, scheduled
disturbance, body) is identical across identities, while a *private* reward term makes
each behaviour profile track a different speed trace. The same profile is trained on
several bodies (Ant, Walker) and several independent PPO roots, so a weights-only codec
can be taught / tested on cross-body correspondence: same hidden objective, different body.

Public program (identical for every specialist; times in seconds, so identical on every
body whatever its control dt):
  * time-triggered phases only (``phase.progress`` = public clock), commanded speed and
    relative torso height per phase, fixed forward heading (0 rad) on yaw bodies;
  * one scheduled fore-aft impulse (angle pi = backward, no side component);
  * identical coefficients (no gait-asymmetry / vertical terms).

Private profile (reward only): ``offset(u)``, ``u`` = position in the program cycle in
[0, 1), a periodic Catmull-Rom spline through ``n_knots`` knots, normalized on a fine grid
to mean 0 and std ``spread`` (same mean and spread for every profile), bounded by
``bound``, with at least ``min_reversals`` trend reversals per cycle and pairwise
|corr| <= ``max_profile_corr`` to every earlier profile. The tracking target is
``cmd_speed(phase) + offset(u)``. It is passed as ``RewardProgram.private_speed`` (one
entry per control step of the cycle); ``program.cue_vector`` never reads it, so the
observation contains no profile, target, misalignment or identity information.

Profiles are generated in index order from a fixed seed, and profile ``i`` depends only on
profiles ``< i``: expanding the pool never changes earlier profiles.

Splits (no test split in the pilot): profile ``i`` with ``i % heldout_profile_every ==
heldout_profile_every - 1`` is ``val_profile`` (the whole profile, every body and root);
roots ``>= n_train_roots`` are novel ``val_root``; priority val_profile > val_root > train.
Lineages ``matched-v1/<family>/bNN/mNN/rN`` cannot collide with zoo lineages
(``family/bNN/pNN/rN``). PPO init seeds depend on (family, body, root) with a salt distinct
from the zoo manifest, so the profiles of one (body, root) share initialization and
environment noise and differ only through the private reward.

The report (``matched_report``) reads only saved artifacts (run.json, program.json and the
``speed_trace.npz`` of the ordinary final evaluation rollout). It runs no simulation.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

MATCHED_VERSION = "matched-v1"
SPLITS = ("train", "val_profile", "val_root")
# per-family PPO budget (env steps) for the pilot; walker gets more (survival is its bottleneck)
FAMILY_STEPS = {"ant": 20_000_000, "walker": 30_000_000}


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "little")


@dataclass(frozen=True)
class MatchedConfig:
    version: str = MATCHED_VERSION
    seed: int = 20261212
    bodies: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))   # nominal train bodies
    # ---- public program (identical for every specialist)
    phase_seconds: tuple[float, ...] = (2.0, 2.0, 2.0, 2.0)
    phase_speed: tuple[float, ...] = (0.6, 1.0, 0.8, 0.7)          # m/s along the heading
    phase_height_frac: tuple[float, ...] = (1.0, 0.95, 0.9, 0.95)  # x nominal torso height
    heading: float = 0.0
    push_s: float = 3.0                 # scheduled impulse time after reset (s)
    push_mag: float = 0.5               # m/s
    push_angle: float = float(np.pi)    # backward (fore-aft only)
    sigma_speed: float = 0.3
    weights: tuple[tuple[str, float], ...] = (("healthy", 1.0), ("track", 2.0), ("heading", 0.5),
                                              ("height", 0.3), ("energy", 0.05), ("smooth", 0.05),
                                              ("lateral", 0.0), ("vertical", 0.0))
    # ---- private profiles
    n_knots: int = 8
    spread: float = 0.2                 # std of the offset over the cycle (m/s)
    bound: float = 0.4                  # max |offset| (m/s)
    min_reversals: int = 4              # trend reversals (local extrema) per cycle
    max_profile_corr: float = 0.5
    # ---- splits
    heldout_profile_every: int = 4      # profiles 3, 7, 11, ... are val_profile
    n_train_roots: int = 2              # roots >= this are novel val_root
    seed_scope: str = "body_root"       # PPO init seed shared by the profiles of a (body, root)

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]

    def to_json(self) -> dict:
        return dict(asdict(self), sha=self.sha())


DEFAULT = MatchedConfig()


# ---------------------------------------------------------------- lineages, splits, seeds

def lineage_id(family: str, body: int, profile: int, root: int, cfg: MatchedConfig = DEFAULT) -> str:
    return f"{cfg.version}/{family}/b{body:02d}/m{profile:02d}/r{root}"


def parse_lineage(lid: str) -> tuple[str, str, int, int, int]:
    ver, fam, b, m, r = lid.split("/")
    if not (b[0] == "b" and m[0] == "m" and r[0] == "r"):
        raise ValueError(f"not a matched lineage: {lid}")
    return ver, fam, int(b[1:]), int(m[1:]), int(r[1:])


def split_of(profile: int, root: int, cfg: MatchedConfig = DEFAULT) -> str:
    if profile < 0 or root < 0:
        raise ValueError("profile and root must be >= 0")
    if profile % cfg.heldout_profile_every == cfg.heldout_profile_every - 1:
        return "val_profile"
    if root >= cfg.n_train_roots:
        return "val_root"
    return "train"


def init_seed(family: str, body: int, profile: int, root: int, cfg: MatchedConfig = DEFAULT) -> int:
    if cfg.seed_scope == "body_root":
        return _seed(cfg.seed, cfg.version, "init", family, body, root)
    if cfg.seed_scope == "lineage":
        return _seed(cfg.seed, cfg.version, "init", family, body, profile, root)
    raise ValueError(f"seed_scope {cfg.seed_scope}")


def check_train_body(family: str, body: int, zoo_manifest) -> None:
    """Pilot bodies must be train morphologies of the frozen zoo manifest."""
    f = zoo_manifest.families[family]
    if body in f["val_bodies"] or body in f["test_bodies"]:
        raise ValueError(f"{family} body {body} is held out in the zoo manifest")


# ---------------------------------------------------------------- private profiles

def _catmull_rom_basis(n_knots: int, u: np.ndarray) -> np.ndarray:
    """(len(u), n_knots) periodic Catmull-Rom basis; rows sum to 1 (constants reproduced)."""
    u = np.mod(np.asarray(u, np.float64), 1.0)
    x = u * n_knots
    i = np.floor(x).astype(int)
    s = x - i
    w = np.stack([0.5 * (-s + 2 * s**2 - s**3), 0.5 * (2 - 5 * s**2 + 3 * s**3),
                  0.5 * (s + 4 * s**2 - 3 * s**3), 0.5 * (-s**2 + s**3)], 1)
    B = np.zeros((len(u), n_knots))
    for j, off in enumerate((-1, 0, 1, 2)):
        np.add.at(B, (np.arange(len(u)), (i + off) % n_knots), w[:, j])
    return B


GRID = 4096


def profile_curve(knots: np.ndarray, u: np.ndarray) -> np.ndarray:
    return _catmull_rom_basis(len(knots), u) @ np.asarray(knots, np.float64)


def count_reversals(curve: np.ndarray) -> int:
    """Number of slope sign changes of a periodic curve (= local extrema per cycle)."""
    d = np.diff(np.concatenate([curve, curve[:1]]))
    sg = np.sign(d[np.abs(d) > 1e-12])
    return int(np.sum(sg != np.roll(sg, 1)))


def _corr(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


@functools.lru_cache(maxsize=None)
def _profile_knots_cached(cfg: MatchedConfig, i: int) -> tuple[float, ...]:
    grid = np.arange(GRID) / GRID
    B = _catmull_rom_basis(cfg.n_knots, grid)
    prev = [B @ np.asarray(profile_knots(i_, cfg)) for i_ in range(i)]
    rng = np.random.default_rng(_seed(cfg.seed, cfg.version, "profile", i))
    for _ in range(100_000):
        k = rng.standard_normal(cfg.n_knots)
        c = B @ k
        k = (k - c.mean()) * (cfg.spread / c.std())      # exact: the basis reproduces constants
        c = B @ k
        if np.abs(c).max() > cfg.bound or count_reversals(c) < cfg.min_reversals:
            continue
        if any(abs(_corr(c, p)) > cfg.max_profile_corr for p in prev):
            continue
        return tuple(float(x) for x in k)
    raise RuntimeError(f"no admissible profile {i}; relax max_profile_corr / bound")


def profile_knots(i: int, cfg: MatchedConfig = DEFAULT) -> np.ndarray:
    return np.asarray(_profile_knots_cached(cfg, int(i)))


def profile_table(i: int, cycle_steps: int, cfg: MatchedConfig = DEFAULT) -> np.ndarray:
    """Offset at each control step of one cycle (u = step / cycle_steps)."""
    return profile_curve(profile_knots(i, cfg), np.arange(cycle_steps) / cycle_steps).astype(np.float32)


# ---------------------------------------------------------------- programs

def cycle_steps(caps, cfg: MatchedConfig = DEFAULT) -> list[int]:
    steps = []
    for s in cfg.phase_seconds:
        n = int(round(s / caps.control_dt))
        if n < 1 or abs(n * caps.control_dt - s) > 1e-6:
            raise ValueError(f"phase of {s} s is not a whole number of control steps (dt={caps.control_dt})")
        steps.append(n)
    return steps


def public_program(caps, cfg: MatchedConfig = DEFAULT):
    """The identical public program for a body's TaskCaps (no private term)."""
    from .envs import program as P

    if caps.kind != "locomotion" or not caps.has_height:
        raise ValueError("the matched pilot needs a legged locomotion body (height + speed)")
    n = len(cfg.phase_seconds)
    if not (len(cfg.phase_speed) == len(cfg.phase_height_frac) == n and 3 <= n <= P.MAX_PHASES):
        raise ValueError("phase_seconds / phase_speed / phase_height_frac must have 3..5 equal entries")
    if len(set(zip(cfg.phase_speed, cfg.phase_height_frac))) != n:
        raise ValueError("public phase commands must differ so the phase is observable")
    Pn = P.MAX_PHASES
    speed, heading = np.zeros(Pn, np.float32), np.zeros(Pn, np.float32)
    height = np.full(Pn, caps.nominal_height, np.float32)
    trigger, duration, distance = np.zeros(Pn, np.float32), np.ones(Pn, np.float32), np.ones(Pn, np.float32)
    steps = cycle_steps(caps, cfg)
    for k in range(n):
        speed[k] = cfg.phase_speed[k]
        heading[k] = cfg.heading if caps.has_yaw else 0.0
        height[k] = caps.nominal_height * cfg.phase_height_frac[k]
        trigger[k] = P.TRIGGER_TIME
        duration[k] = steps[k]
    w = dict(cfg.weights)
    if not caps.has_yaw:
        w["heading"] = 0.0
    prog = P.RewardProgram(n, speed, heading, height, trigger, duration, distance, w, lateral_sign=1.0,
                           has_yaw=caps.has_yaw, sigma_speed=cfg.sigma_speed,
                           sigma_height=0.1 * caps.nominal_height, has_height=True,
                           meta={"template": "matched_public", "matched_version": cfg.version,
                                 "matched_config_sha": cfg.sha()})
    prog.push_t = int(round(cfg.push_s / caps.control_dt))
    prog.push_mag, prog.push_angle = float(cfg.push_mag), float(cfg.push_angle)
    return prog


def matched_program(caps, profile: int, cfg: MatchedConfig = DEFAULT):
    """Public program + the private offset table of ``profile`` (hidden objective in meta)."""
    prog = public_program(caps, cfg)
    L = int(sum(cycle_steps(caps, cfg)))
    prog.private_speed = profile_table(profile, L, cfg)
    prog.meta = dict(prog.meta, template="matched", matched={
        "version": cfg.version, "config_sha": cfg.sha(), "profile": int(profile),
        "knots": profile_knots(profile, cfg).tolist(), "spread": cfg.spread, "bound": cfg.bound,
        "cycle_steps": L, "control_dt": float(caps.control_dt),
        "rule": "track target = cmd_speed[phase] + private_speed[t mod cycle_steps]"})
    return prog


def make_matched_env(family: str, body: int, zoo_manifest=None, impl: str = "jax",
                     cfg: MatchedConfig = DEFAULT):
    """Body ``body`` of ``family`` (0 = nominal; else the zoo manifest body seed), with the
    public program installed as the env's default program."""
    from .envs import program as P
    from .envs.locomotion import FAMILIES, LocomotionEnv

    fam = FAMILIES[family]
    if zoo_manifest is not None:
        check_train_body(family, body, zoo_manifest)
    if body == 0:
        params = fam.params_cls()
    else:
        if zoo_manifest is None:
            raise ValueError("non-nominal bodies need the zoo manifest")
        params = fam.params_cls.sample(np.random.default_rng(zoo_manifest.body_seed(family, body)))
    env = LocomotionEnv(family, params, impl=impl)
    prog = public_program(env.caps, cfg)
    env.program = prog
    env._prog_n = P.program_arrays(prog, np)
    import jax.numpy as jnp

    env._prog_j = P.program_arrays(prog, jnp)
    return env


# ---------------------------------------------------------------- traces

def schedule(program_json: dict, T: int) -> dict:
    """Per-step public command and private target of a saved program (no simulation)."""
    n = int(program_json["n_phases"])
    dur = np.asarray(program_json["duration"][:n], np.int64)
    L = int(dur.sum())
    t = np.arange(T)
    pos = t % L
    phase = np.searchsorted(np.cumsum(dur), pos, side="right")
    cmd = np.asarray(program_json["speed"], np.float64)[phase]
    table = program_json.get("private_speed")
    off = np.asarray(table, np.float64)[pos] if table is not None else np.zeros(T)
    return {"cycle_steps": L, "pos": pos, "u": pos / L, "phase": phase, "cmd": cmd, "offset": off,
            "target": cmd + off}


def save_trace(path: Path, traj: dict, program) -> dict:
    """Forward speed along the (fixed) heading from the ordinary final evaluation rollout."""
    m = traj["metrics"]
    hd = float(program.heading[0])
    v = np.asarray(m["vx"]) * np.cos(hd) + np.asarray(m["vy"]) * np.sin(hd)
    al = np.asarray(traj["alive"]) & ~np.asarray(traj["done"])
    np.savez_compressed(path, v_fwd=v.astype(np.float32), alive=al, track=np.asarray(m["track"], np.float32),
                        z=np.asarray(m["z"], np.float32))
    return {"steps": int(v.shape[0]), "envs": int(v.shape[1]), "alive_frac_end": float(al[-1].mean())}


def fold_residual(v: np.ndarray, alive: np.ndarray, sched: dict, dt: float, push_t: int,
                  bins: int = 32, warmup_s: float = 1.0, push_skip_s: float = 1.5,
                  min_alive: float = 0.5) -> np.ndarray:
    """Mean (alive-env) forward speed minus public command, folded onto the cycle (bins)."""
    T = v.shape[0]
    w = alive.astype(np.float64)
    frac = w.mean(1)
    vm = (np.nan_to_num(v) * w).sum(1) / np.maximum(w.sum(1), 1.0)
    t = np.arange(T)
    use = (frac >= min_alive) & (t * dt >= warmup_s)
    if push_t >= 0:
        use &= ~((t >= push_t) & (t < push_t + int(round(push_skip_s / dt))))
    resid = vm - sched["cmd"][:T]
    b = np.minimum((sched["u"][:T] * bins).astype(int), bins - 1)
    out = np.full(bins, np.nan)
    for i in range(bins):
        sel = use & (b == i)
        if sel.any():
            out[i] = resid[sel].mean()
    return out


# ---------------------------------------------------------------- report

@dataclass
class ReportGates:
    min_ok_frac: float = 0.75            # accepted, present and not collapsed, of the PLANNED set
    min_cross_body_margin: float = 0.3   # same-profile cross-body corr - shuffled cross-body corr
    min_nearest_acc: float = 0.75        # nearest intended profile, of the PLANNED set
    collapse_gain: float = 0.25          # folded residual std / spread below this = collapsed
    min_bin_cover: float = 0.6          # walker: 1 cycle per 1000-step episode minus warmup / push window
    bins: int = 32
    extra: dict = field(default_factory=dict)


def _load_teacher(out: Path, lid: str) -> dict:
    d = out / lid
    rec = {"lineage_id": lid}
    if not (d / "run.json").exists() or not (d / "program.json").exists():
        return dict(rec, status="missing", reason="no run.json/program.json")
    if not (d / "speed_trace.npz").exists():
        return dict(rec, status="missing", reason="no speed_trace.npz")
    run = json.loads((d / "run.json").read_text())
    prog = json.loads((d / "program.json").read_text())
    tr = np.load(d / "speed_trace.npz")
    return dict(rec, status="loaded", run=run, program=prog, v=tr["v_fwd"], alive=tr["alive"])


def matched_report(out: Path, families_bodies: list[tuple[str, int]], profiles: list[int],
                   roots: list[int], cfg: MatchedConfig = DEFAULT,
                   gates: ReportGates = ReportGates()) -> dict:
    """Behavioural check of the pilot from saved evaluation traces only."""
    out = Path(out)
    planned = [(f, b, p, r) for f, b in families_bodies for p in profiles for r in roots]
    n_prof_all = max(profiles) + 1
    ref_u = (np.arange(gates.bins) + 0.5) / gates.bins
    refs = {p: profile_curve(profile_knots(p, cfg), ref_u) for p in range(n_prof_all)}
    teachers = []
    for f, b, p, r in planned:
        lid = lineage_id(f, b, p, r, cfg)
        t = _load_teacher(out, lid)
        t.update(family=f, body=b, profile=p, root=r, split=split_of(p, r, cfg))
        if t["status"] == "loaded":
            run, prog = t.pop("run"), t.pop("program")
            v, alive = t.pop("v"), t.pop("alive")
            meta = prog.get("meta", {}).get("matched", {})
            if meta.get("profile") != p or meta.get("config_sha") != cfg.sha():
                t.update(status="mismatch", reason=f"program meta {meta.get('profile')}/{meta.get('config_sha')}")
            else:
                dt = float(meta["control_dt"])
                sched = schedule(prog, v.shape[0])
                c = fold_residual(v, alive, sched, dt, int(prog.get("push_t", -1)), gates.bins)
                cover = float(np.isfinite(c).mean())
                gain = float(np.nanstd(c) / cfg.spread) if cover > 0 else 0.0
                surv = float(run["outcomes"]["values"]["survival_frac"]) if "values" in run.get("outcomes", {}) \
                    else float(run["outcomes"].get("survival_frac", np.nan))
                t.update(accepted=bool(run.get("accepted")), survival=surv,
                         mean_track=float(run.get("mean_track", np.nan)), bin_cover=cover, gain=gain,
                         init_seed=run.get("init_seed"), policy_identity=run.get("policy_identity"),
                         curve=c)
                corr = {q: _corr(c, refs[q]) for q in refs} if cover >= gates.min_bin_cover else {}
                t["own_corr"] = corr.get(p, float("nan"))
                others = [corr[q] for q in corr if q != p]
                t["shuffled_corr"] = float(np.mean(others)) if others else float("nan")
                t["nearest_profile"] = int(max(corr, key=corr.get)) if corr else None
                if not t["accepted"]:
                    t.update(status="rejected", reason="survival/track/parity gate")
                elif cover < gates.min_bin_cover:
                    t.update(status="insufficient", reason=f"bin cover {cover:.2f}")
                elif gain < gates.collapse_gain or not (t["own_corr"] > 0):
                    t.update(status="collapsed", reason=f"gain {gain:.2f} own_corr {t['own_corr']:.2f}")
                else:
                    t["status"] = "ok"
        teachers.append(t)

    # pairwise behavioural similarity of folded residual curves
    usable = [t for t in teachers if t.get("curve") is not None and t["status"] in ("ok", "collapsed")]
    groups = {"same_profile_same_body_diff_root": [], "same_profile_cross_body": [],
              "diff_profile_same_body": [], "diff_profile_cross_body": []}
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            a, b = usable[i], usable[j]
            same_p = a["profile"] == b["profile"]
            same_b = (a["family"], a["body"]) == (b["family"], b["body"])
            if same_p and same_b and a["root"] != b["root"]:
                key = "same_profile_same_body_diff_root"
            elif same_p and not same_b:
                key = "same_profile_cross_body"
            elif not same_p and same_b:
                key = "diff_profile_same_body"
            elif not same_p:
                key = "diff_profile_cross_body"
            else:
                continue
            groups[key].append(_corr(a["curve"], b["curve"]))
    pair = {k: {"n": len(v), "mean_corr": float(np.nanmean(v)) if v else None} for k, v in groups.items()}

    def margin(x, y):
        return (pair[x]["mean_corr"] - pair[y]["mean_corr"]
                if pair[x]["mean_corr"] is not None and pair[y]["mean_corr"] is not None else None)

    n_planned = len(planned)
    status_counts = {}
    for t in teachers:
        status_counts[t["status"]] = status_counts.get(t["status"], 0) + 1
    n_ok = status_counts.get("ok", 0)
    nearest_hits = sum(1 for t in teachers if t.get("nearest_profile") == t["profile"])
    xb_margin = margin("same_profile_cross_body", "diff_profile_cross_body")
    missing_profiles = sorted({(t["family"], t["body"], t["profile"]) for t in teachers}
                              - {(t["family"], t["body"], t["profile"]) for t in teachers if t["status"] == "ok"})
    summary = {
        "planned": n_planned, "status_counts": status_counts, "ok_frac_of_planned": n_ok / n_planned,
        "nearest_profile_acc_of_planned": nearest_hits / n_planned, "chance_acc": 1.0 / n_prof_all,
        "own_corr_mean": _nanmean([t.get("own_corr") for t in teachers]),
        "shuffled_corr_mean": _nanmean([t.get("shuffled_corr") for t in teachers]),
        "pairs": pair,
        "margin_within_profile_vs_shuffled_same_body": margin("same_profile_same_body_diff_root",
                                                              "diff_profile_same_body"),
        "margin_cross_body_vs_shuffled": xb_margin,
        "profiles_without_ok_teacher": [list(x) for x in missing_profiles],
    }
    passed = bool(summary["ok_frac_of_planned"] >= gates.min_ok_frac
                  and summary["nearest_profile_acc_of_planned"] >= gates.min_nearest_acc
                  and xb_margin is not None and xb_margin >= gates.min_cross_body_margin)
    summary["verdict"] = "PASS" if passed else "FAIL"
    for t in teachers:
        if t.get("curve") is not None:
            t["curve"] = [None if not np.isfinite(x) else float(x) for x in t["curve"]]
    return {"config": cfg.to_json(), "gates": asdict(gates), "summary": summary, "teachers": teachers,
            "note": "missing / rejected / collapsed / insufficient teachers count as failures in every "
                    "*_of_planned rate; correlations use folded (vx - public command) residuals of the "
                    "saved final evaluation rollout vs the intended private profiles."}


def _nanmean(xs) -> float | None:
    v = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None
