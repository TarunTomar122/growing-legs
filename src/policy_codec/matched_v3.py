"""matched_v3: a richer private-behaviour family (two private channels, 16 knots each, a sealed 352-profile pool).

Why
---
matched-v1 (``matched.DEFAULT``: one speed-offset channel, 8 knots, |corr| <= 0.5, generator exhausted at index 17)
admits at most 10 training behaviours. A weights-to-behaviour encoder cannot generalise from 10 behaviours. v3 is
a new, opt-in family; nothing of matched-v1 / prospective / independent_v1 / scale_v2 changes.

Channels (both bodies can express them and the existing reward terms score them)
--------------------------------------------------------------------------------
Walker is planar (no yaw, no lateral channel), so ``heading`` / ``lateral`` cannot carry a private behaviour shared
with Ant; ``vertical`` (|vz|) and ``energy`` / ``smooth`` are unsigned penalties, not trackable targets. The two
targets both bodies track with the existing terms are forward speed (``track``) and torso height (``height``):
  * speed: target = public phase command + private offset (m/s), exactly matched-v1's ``private_speed`` leaf;
  * height: target = public height + private offset (m), the new opt-in ``RewardProgram.private_height`` leaf
    (``envs/program.py``; absent = unchanged ids / arrays / rewards for every existing program).
Both offsets are reward-only: ``cue_vector`` never reads them (observation unchanged).

Bounds (physically trackable; see ``bounds_rationale``)
------------------------------------------------------
speed: matched-v1's own: std 0.2 m/s over the cycle, |offset| <= 0.4 m/s (unchanged).
height: in units of the body's nominal (grounded home-pose) torso height h0: the public height is a constant
0.90 h0 in every phase and the private offset has std 0.04 h0, |offset| <= 0.08 h0, so every height target lies in
[0.82, 0.98] h0. That is strictly inside both families' own sampled height range (walker ``height_frac`` (0.80,
1.00), ant (0.75, 1.10); the zoo's walker "crouch" template commands 0.80 h0), below h0 (a walker cannot stand
taller than its straight-leg home pose) and far from termination (walker 0.60 h0, ant 0.35 h0). Trained matched-v1
Ant teachers already sit at 0.84..0.99 h0 under the public commands. The same bound / spread ratio (2.0) as speed.
CPU check (``height_feasibility``, ``train_matched_v3.py feasibility``): a grounded balanced pose at 0.82, 0.86,
0.90, 0.94 and 0.98 h0 is held for 3 s of native MuJoCo by a joint PD controller well inside the actuator limits on
both bodies (walker leaning 0.4..0.8 rad, inside its 1.0 rad tilt termination; it sinks <= 0.02 h0 under PD
compliance). Caveat: the Ant's grounded model leaves its feet 0.06 m above the floor at the home pose, so it rests
at 0.90 h0 with ankles at 1.0 rad; 0.98 h0 needs ankles at 1.185 of their 1.222 rad limit (feasible, but near it).

Reward weights: v1's except ``height`` 2.0 (v1 0.3) with sigma_height 0.07 h0 (v1 0.10 h0): ignoring the private
channel then costs a similar per-step reward in each channel at one spread of error (speed 2.0 x (1 - e^-(0.2/0.3)^2)
= 0.72, height 2.0 x (1 - e^-(0.04/0.07)^2) = 0.56). Under v1's 0.3 / 0.10 h0 trained walkers ignored height.

Profiles (non-parametric random smooth curves)
---------------------------------------------
Per channel a periodic Catmull-Rom spline through 16 i.i.d. N(0, 1) knots, normalised on a 512-point grid to mean 0
and the channel's spread (exact in knot space: the basis reproduces constants). A draw is kept only if, per channel,
|offset| <= bound and 4 <= trend reversals <= 8 per cycle (at most 8 extrema = matched-v1's maximum bandwidth: 8
knots cannot make more, so tracking is no faster than v1; 16 knots add shape diversity, not frequency), and
against EVERY earlier profile: |corr| of the concatenated standardised two-channel curve <= 0.6, and per channel a
normalised RMS distance >= 0.6 (no channel nearly copies an earlier profile's; the concatenated distance is
sqrt(2 (1 - corr)) >= 0.89, implied by the correlation rule). Profile i depends only on profiles < i; draws come
from ``default_rng(seed(cfg, "profile", i))`` in batches of 2048, the first admissible draw in order wins.
In a CPU prototype of this generator (other seeds, 400k-draw cap) max |corr| 0.5 ran out near index 190; at 0.6
the whole 352-profile pool exists (largest draw count 79,116 of the 1M cap).

Sealed splits (decided by a hash rule before any training; written to ``splits/matched_v3_manifest.json``)
------------------------------------------------------------------------------------------------------
bucket(i) = seed(cfg, "split", i) mod 10: 0 -> ``val_profile``, 1 -> ``test_profile``, else ``train``. PPO roots
< ``n_train_roots`` (4) are train roots, roots >= 4 are ``heldout_root``. The manifest stores every profile's
knots (the source of truth: training, checking and evaluation read knots from it, never from a re-run of the
generator, so BLAS rounding on another machine cannot change a profile) and its sha256 is pinned in
``MANIFEST_SHA256``; ``verify_manifest(regenerate=True)`` re-runs the generator and checks the stored knots
(tolerance 1e-9) and splits. Training and gate code refuse val_profile / test_profile indices and held-out roots.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import matched as M

VERSION = "matched-v3"
CHANNELS = ("speed", "height")
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "splits" / "matched_v3_manifest.json"
MANIFEST_KIND = "matched_v3_profile_manifest"
# sha256 of the committed manifest file (sealed before any training; ``manifest --write`` prints it)
MANIFEST_SHA256 = "71e11e37c7c3e1c020fb309f016db874ea45b080a75ff04c74a04ea7adf0832c"
SPLITS = ("train", "val_profile", "test_profile")
# nominal (grounded home-pose) torso heights of the b00 bodies (m); a test pins them to the environments
NOMINAL_HEIGHT = {"ant": 0.616698, "walker": 1.212}
EXPECTED_DT = {"ant": 0.05, "walker": 0.008}


class V3Error(ValueError):
    """Fail-closed refusal (all problems listed)."""


@dataclass(frozen=True)
class MatchedV3Config:
    version: str = VERSION
    seed: int = 20261213
    bodies: tuple[tuple[str, int], ...] = (("ant", 0), ("walker", 0))
    # ---- public program (identical for every specialist; speeds / push / clock as matched-v1)
    phase_seconds: tuple[float, ...] = (2.0, 2.0, 2.0, 2.0)
    phase_speed: tuple[float, ...] = (0.6, 1.0, 0.8, 0.7)
    phase_height_frac: tuple[float, ...] = (0.9, 0.9, 0.9, 0.9)   # constant: centre of the private height band
    heading: float = 0.0
    push_s: float = 3.0
    push_mag: float = 0.5
    push_angle: float = float(np.pi)
    sigma_speed: float = 0.3
    sigma_height_frac: float = 0.07      # x nominal height (v1: 0.10)
    weights: tuple[tuple[str, float], ...] = (("healthy", 1.0), ("track", 2.0), ("heading", 0.5),
                                              ("height", 2.0), ("energy", 0.05), ("smooth", 0.05),
                                              ("lateral", 0.0), ("vertical", 0.0))
    # ---- private profiles (two channels)
    n_knots: int = 16
    speed_spread: float = 0.2            # m/s (matched-v1)
    speed_bound: float = 0.4             # m/s (matched-v1)
    height_spread: float = 0.04          # x nominal height
    height_bound: float = 0.08           # x nominal height
    min_reversals: int = 4               # per channel per cycle
    max_reversals: int = 8               # per channel per cycle (matched-v1's 8-knot maximum)
    max_profile_corr: float = 0.6        # |corr| of the concatenated standardised curve vs every earlier profile
    min_channel_distance: float = 0.6    # normalised RMS distance per channel vs every earlier profile
    grid: int = 512                      # per-channel evaluation grid of the generator
    draw_batch: int = 2048
    max_draws: int = 1_000_000           # per profile
    pool_size: int = 352
    # ---- sealed splits
    split_buckets: int = 10              # bucket 0 = val_profile, 1 = test_profile, else train
    n_train_roots: int = 4               # PPO roots >= this are heldout_root

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]

    def to_json(self) -> dict:
        return dict(asdict(self), sha=self.sha())

    def spreads(self) -> np.ndarray:
        return np.array([self.speed_spread, self.height_spread])

    def bounds(self) -> np.ndarray:
        return np.array([self.speed_bound, self.height_bound])


DEFAULT = MatchedV3Config()


def bounds_rationale(cfg: MatchedV3Config = DEFAULT) -> dict:
    lo = min(cfg.phase_height_frac) - cfg.height_bound
    hi = max(cfg.phase_height_frac) + cfg.height_bound
    return {"speed": {"spread_m_s": cfg.speed_spread, "bound_m_s": cfg.speed_bound, "source": "matched-v1 (unchanged)"},
            "height": {"public_frac": list(cfg.phase_height_frac), "spread_frac": cfg.height_spread,
                       "bound_frac": cfg.height_bound, "target_range_frac": [round(lo, 6), round(hi, 6)],
                       "walker_height_frac": [0.8, 1.0], "ant_height_frac": [0.75, 1.1],
                       "termination_frac": {"walker": 0.6, "ant": 0.35},
                       "nominal_height_m": dict(NOMINAL_HEIGHT),
                       "target_range_m": {f: [round(lo * h, 4), round(hi * h, 4)] for f, h in NOMINAL_HEIGHT.items()}},
            "reward": {"height_weight": dict(cfg.weights)["height"], "sigma_height_frac": cfg.sigma_height_frac,
                       "cost_of_ignoring_at_one_spread": {
                           "speed": round(dict(cfg.weights)["track"] * (1 - math.exp(-(cfg.speed_spread / cfg.sigma_speed) ** 2)), 3),
                           "height": round(dict(cfg.weights)["height"]
                                           * (1 - math.exp(-(cfg.height_spread / cfg.sigma_height_frac) ** 2)), 3)}}}


# ====================================================================== generator

@functools.lru_cache(maxsize=None)
def _basis(n_knots: int, n: int) -> np.ndarray:
    return M._catmull_rom_basis(n_knots, np.arange(n) / n)


def _reversals_batch(C: np.ndarray) -> np.ndarray:
    """Slope sign changes of periodic curves along the last axis (== matched.count_reversals without zero steps)."""
    d = np.diff(np.concatenate([C, C[..., :1]], -1), axis=-1)
    s = np.sign(d)
    return (s != np.roll(s, 1, -1)).sum(-1)


def _normalise_knots(K: np.ndarray, B: np.ndarray, spreads: np.ndarray) -> np.ndarray:
    """(…, 2, n_knots) raw knots -> knots whose curves have mean 0 and std = spread on the grid (exact)."""
    C = K @ B.T
    return (K - C.mean(-1, keepdims=True)) * (spreads[:, None] / C.std(-1, keepdims=True))


def standardised(knots: np.ndarray, cfg: MatchedV3Config = DEFAULT) -> np.ndarray:
    """(2, grid) unit-std curves of a profile's knots (generator space)."""
    return (np.asarray(knots, np.float64) @ _basis(cfg.n_knots, cfg.grid).T) / cfg.spreads()[:, None]


def admissible(z: np.ndarray, prev: np.ndarray, cfg: MatchedV3Config = DEFAULT) -> list[str]:
    """Constraints of a standardised (2, grid) candidate against earlier standardised curves (n, 2, grid)."""
    bad = []
    G = cfg.grid
    rb = cfg.bounds() / cfg.spreads()
    for c, name in enumerate(CHANNELS):
        if np.abs(z[c]).max() > rb[c] + 1e-12:
            bad.append(f"{name}: max |offset| {np.abs(z[c]).max() * cfg.spreads()[c]:.4f} > {cfg.bounds()[c]}")
        r = M.count_reversals(z[c])
        if not cfg.min_reversals <= r <= cfg.max_reversals:
            bad.append(f"{name}: {r} reversals not in [{cfg.min_reversals}, {cfg.max_reversals}]")
    if len(prev):
        P = np.asarray(prev).reshape(len(prev), 2, G)
        cc = np.einsum("pcg,cg->pc", P, z) / G
        tot = cc.mean(1)
        if np.abs(tot).max() > cfg.max_profile_corr:
            j = int(np.abs(tot).argmax())
            bad.append(f"|corr| {abs(tot[j]):.3f} with profile {j} > {cfg.max_profile_corr}")
        dist = np.sqrt(np.maximum(2.0 * (1.0 - cc), 0.0))
        if dist.min() < cfg.min_channel_distance:
            j, c = np.unravel_index(int(dist.argmin()), dist.shape)
            bad.append(f"{CHANNELS[c]} distance {dist[j, c]:.3f} to profile {j} < {cfg.min_channel_distance}")
    return bad


def generate_pool(cfg: MatchedV3Config = DEFAULT, n: int | None = None, log=None) -> tuple[np.ndarray, list[int]]:
    """Knots (n, 2, n_knots) in physical units (speed m/s, height x h0) and draws used per profile, in index order."""
    n = cfg.pool_size if n is None else int(n)
    B = _basis(cfg.n_knots, cfg.grid)
    sp = cfg.spreads()
    rb = cfg.bounds() / sp
    G = cfg.grid
    knots, Z, draws = [], np.zeros((0, 2 * G)), []
    for i in range(n):
        rng = np.random.default_rng(M._seed(cfg.seed, cfg.version, "profile", i))
        used, found = 0, None
        while found is None and used < cfg.max_draws:
            K = rng.standard_normal((cfg.draw_batch, 2, cfg.n_knots))
            C = K @ B.T
            C = C - C.mean(-1, keepdims=True)
            C = C / C.std(-1, keepdims=True)
            ok = (np.abs(C).max(-1) <= rb[None, :] + 1e-12).all(-1)
            r = _reversals_batch(C)
            ok &= ((r >= cfg.min_reversals) & (r <= cfg.max_reversals)).all(-1)
            for j in np.flatnonzero(ok):
                if used + j + 1 > cfg.max_draws:
                    break
                z = C[j].reshape(-1)
                if len(Z):
                    cc = np.stack([Z[:, :G] @ z[:G], Z[:, G:] @ z[G:]], 1) / G
                    if np.abs(cc.mean(1)).max() > cfg.max_profile_corr:
                        continue
                    if np.sqrt(np.maximum(2.0 * (1.0 - cc), 0.0)).min() < cfg.min_channel_distance:
                        continue
                k = _normalise_knots(K[j], B, sp)
                zz = standardised(k, cfg)
                if admissible(zz, Z.reshape(len(Z), 2, G), cfg):      # exact re-check (scalar definitions)
                    continue
                found, nd = k, used + int(j) + 1
                break
            used += cfg.draw_batch
        if found is None:
            raise V3Error(f"no admissible profile {i} within {cfg.max_draws} draws (every later index depends on it)")
        knots.append(found)
        Z = np.vstack([Z, standardised(found, cfg).reshape(1, -1)])
        draws.append(nd)
        if log is not None and (i + 1) % 32 == 0:
            log(f"  generated {i + 1}/{n} (draws for the last: {nd})")
    return np.stack(knots), draws


# ====================================================================== splits

def profile_split(i: int, cfg: MatchedV3Config = DEFAULT) -> str:
    if not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i < 0:
        raise V3Error(f"profile index must be an integer >= 0, got {i!r}")
    b = M._seed(cfg.seed, cfg.version, "split", int(i)) % cfg.split_buckets
    return "val_profile" if b == 0 else "test_profile" if b == 1 else "train"


def root_split(r: int, cfg: MatchedV3Config = DEFAULT) -> str:
    if not isinstance(r, (int, np.integer)) or isinstance(r, bool) or r < 0:
        raise V3Error(f"root must be an integer >= 0, got {r!r}")
    return "train" if r < cfg.n_train_roots else "heldout_root"


def split_of(profile: int, root: int, cfg: MatchedV3Config = DEFAULT) -> str:
    """Priority: val_profile / test_profile > heldout_root > train."""
    s = profile_split(profile, cfg)
    if s != "train":
        return s
    return root_split(root, cfg)


# ====================================================================== sealed manifest

def _knots_sha(k: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(k, np.float64).tobytes()).hexdigest()[:16]


def build_manifest(cfg: MatchedV3Config = DEFAULT, log=None) -> dict:
    knots, draws = generate_pool(cfg, log=log)
    prof = []
    for i in range(len(knots)):
        prof.append({"index": i, "split": profile_split(i, cfg), "draws": int(draws[i]),
                     "knots_speed": [float(x) for x in knots[i, 0]], "knots_height": [float(x) for x in knots[i, 1]],
                     "knots_sha": _knots_sha(knots[i])})
    splits = {s: [p["index"] for p in prof if p["split"] == s] for s in SPLITS}
    return {"kind": MANIFEST_KIND, "version": cfg.version, "config": cfg.to_json(), "config_sha": cfg.sha(),
            "channels": list(CHANNELS), "units": {"speed": "m/s", "height": "x nominal torso height (h0)"},
            "pool_size": len(prof), "splits": splits, "counts": {s: len(v) for s, v in splits.items()},
            "roots": {"train": list(range(cfg.n_train_roots)), "heldout_root": f">= {cfg.n_train_roots}"},
            "split_rule": f"bucket = sha256-seed(cfg.seed, version, 'split', i) mod {cfg.split_buckets}: "
                          "0 -> val_profile, 1 -> test_profile, else train; roots >= n_train_roots -> heldout_root",
            "generator": "per channel periodic Catmull-Rom through n_knots N(0,1) knots normalised to (0, spread); "
                         "bound, reversals per channel; |corr| of concatenated standardised curves and per-channel "
                         "normalised RMS distance vs every earlier profile; first admissible draw in batch order",
            "bounds_rationale": bounds_rationale(cfg), "profiles": prof}


def manifest_bytes(man: dict) -> bytes:
    return (json.dumps(man, indent=1, sort_keys=True) + "\n").encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@functools.lru_cache(maxsize=4)
def _load_manifest_cached(path: str, mtime_ns: int, size: int) -> tuple[str, dict]:
    raw = Path(path).read_bytes()
    return sha256_bytes(raw), json.loads(raw)


def load_manifest(path: Path | None = None, expect_sha256: str | None = None,
                  cfg: MatchedV3Config = DEFAULT) -> dict:
    """The sealed manifest, verified against the pinned sha256 (default ``MANIFEST_SHA256``) and the config."""
    path = Path(MANIFEST_PATH if path is None else path)
    want = MANIFEST_SHA256 if expect_sha256 is None else expect_sha256
    if not path.is_file():
        raise V3Error(f"no matched_v3 manifest at {path}")
    st = path.stat()
    sha, man = _load_manifest_cached(str(path.resolve()), st.st_mtime_ns, st.st_size)
    if sha != want:
        raise V3Error(f"{path}: sha256 {sha} != pinned {want} (the manifest is sealed)")
    bad = manifest_problems(man, cfg)
    if bad:
        raise V3Error("manifest refused:\n  " + "\n  ".join(bad))
    return man


def manifest_problems(man: dict, cfg: MatchedV3Config = DEFAULT) -> list[str]:
    """Structural checks that need no generator run: config, splits recomputed from the hash rule, knot hashes."""
    bad = []
    if man.get("kind") != MANIFEST_KIND or man.get("version") != cfg.version or man.get("config_sha") != cfg.sha():
        bad.append("manifest kind / version / config sha differ")
    prof = man.get("profiles") or []
    if len(prof) != cfg.pool_size or [p.get("index") for p in prof] != list(range(cfg.pool_size)):
        bad.append(f"manifest does not list indices 0..{cfg.pool_size - 1}")
        return bad
    for p in prof:
        i = p["index"]
        if p.get("split") != profile_split(i, cfg):
            bad.append(f"profile {i}: split {p.get('split')!r} != hash rule {profile_split(i, cfg)!r}")
        k = np.array([p.get("knots_speed"), p.get("knots_height")], np.float64)
        if k.shape != (2, cfg.n_knots) or _knots_sha(k) != p.get("knots_sha"):
            bad.append(f"profile {i}: knots malformed or knots_sha differs")
    splits = {s: [p["index"] for p in prof if p["split"] == s] for s in SPLITS}
    if man.get("splits") != splits:
        bad.append("manifest split lists differ from the per-profile splits")
    return bad


def verify_manifest(path: Path | None = None, expect_sha256: str | None = None, regenerate: bool = False,
                    n: int | None = None, cfg: MatchedV3Config = DEFAULT, log=None) -> dict:
    """``load_manifest`` plus (``regenerate``) a re-run of the generator over the first ``n`` (default all) indices:
    stored knots within 1e-9 and every stored profile admissible against all earlier stored profiles."""
    man = load_manifest(path, expect_sha256, cfg)
    rep = {"sha256": MANIFEST_SHA256 if expect_sha256 is None else expect_sha256, "counts": man["counts"],
           "regenerated": 0}
    if regenerate:
        n = cfg.pool_size if n is None else int(n)
        knots, _ = generate_pool(cfg, n, log=log)
        stored = manifest_knots(man)[:n]
        diff = float(np.abs(knots - stored).max())
        if not diff <= 1e-9:
            raise V3Error(f"regenerated knots differ from the manifest by {diff:.3e}")
        Z = np.stack([standardised(k, cfg) for k in stored])
        for i in range(n):
            bad = admissible(Z[i], Z[:i], cfg)
            if bad:
                raise V3Error(f"stored profile {i} violates the generator constraints: {bad}")
        rep.update(regenerated=n, max_abs_knot_diff=diff)
    return rep


def manifest_knots(man: dict) -> np.ndarray:
    return np.array([[p["knots_speed"], p["knots_height"]] for p in man["profiles"]], np.float64)


def profile_knots(i: int, cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> np.ndarray:
    """(2, n_knots) knots of profile ``i`` from the sealed manifest (speed m/s, height x h0)."""
    man = load_manifest(cfg=cfg) if man is None else man
    if not isinstance(i, (int, np.integer)) or isinstance(i, bool) or not 0 <= int(i) < len(man["profiles"]):
        raise V3Error(f"profile {i!r} is not in the sealed pool 0..{len(man['profiles']) - 1}")
    p = man["profiles"][int(i)]
    return np.array([p["knots_speed"], p["knots_height"]], np.float64)


def train_profiles(cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> list[int]:
    man = load_manifest(cfg=cfg) if man is None else man
    return list(man["splits"]["train"])


def profile_curves(i: int, u: np.ndarray, cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> np.ndarray:
    """(2, len(u)): speed offset (m/s), height offset (x h0) at cycle positions ``u``."""
    k = profile_knots(i, cfg, man)
    B = M._catmull_rom_basis(cfg.n_knots, np.asarray(u, np.float64))
    return k @ B.T


def profile_tables(i: int, cycle_steps: int, nominal_height: float, cfg: MatchedV3Config = DEFAULT,
                   man: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per control step of one cycle: speed offset (m/s) and height offset (m = frac x h0), float32."""
    c = profile_curves(i, np.arange(cycle_steps) / cycle_steps, cfg, man)
    return c[0].astype(np.float32), (c[1] * float(nominal_height)).astype(np.float32)


# ====================================================================== programs / env

def public_program(caps, cfg: MatchedV3Config = DEFAULT):
    """matched-v1's public program builder with v3's public commands, weights and sigma_height."""
    prog = M.public_program(caps, cfg)                 # duck-typed: phases, speeds, heights, push, weights, meta
    prog.sigma_height = float(cfg.sigma_height_frac * caps.nominal_height)
    prog.meta = dict(prog.meta, template="matched_v3_public", matched_version=cfg.version,
                     matched_config_sha=cfg.sha())
    return prog


def matched_program(caps, profile: int, cfg: MatchedV3Config = DEFAULT, man: dict | None = None):
    """Public program + both private tables of ``profile`` (hidden objective in meta)."""
    man = load_manifest(cfg=cfg) if man is None else man
    prog = public_program(caps, cfg)
    L = int(sum(M.cycle_steps(caps, cfg)))
    h0 = float(caps.nominal_height)
    prog.private_speed, prog.private_height = profile_tables(profile, L, h0, cfg, man)
    k = profile_knots(profile, cfg, man)
    prog.meta = dict(prog.meta, template="matched_v3", matched={
        "version": cfg.version, "config_sha": cfg.sha(), "profile": int(profile),
        "profile_split": profile_split(int(profile), cfg), "manifest_sha256": MANIFEST_SHA256,
        "knots": {"speed": k[0].tolist(), "height": k[1].tolist()},
        "spread": {"speed": cfg.speed_spread, "height": cfg.height_spread},
        "bound": {"speed": cfg.speed_bound, "height": cfg.height_bound},
        "nominal_height": h0, "cycle_steps": L, "control_dt": float(caps.control_dt),
        "rule": "speed target = cmd_speed[phase] + private_speed[t mod L]; height target = height[phase] + "
                "private_height[t mod L] (private_height = height offset frac x nominal_height)"})
    return prog


def make_matched_env(family: str, body: int, zoo_manifest=None, impl: str = "jax", cfg: MatchedV3Config = DEFAULT):
    """matched-v1's env builder with the v3 public program installed as the default program."""
    from .envs import program as P

    env = M.make_matched_env(family, body, zoo_manifest, impl=impl, cfg=M.DEFAULT)
    prog = public_program(env.caps, cfg)
    env.program = prog
    env._prog_n = P.program_arrays(prog, np)
    import jax.numpy as jnp

    env._prog_j = P.program_arrays(prog, jnp)
    return env


def check_program_json(prog: dict, fam: str, p: int, cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> list[str]:
    """Public program as configured and both private tables of profile ``p`` (no simulation)."""
    from .envs.program import RewardProgram

    bad = []
    meta = (prog.get("meta") or {}).get("matched") or {}
    if fam not in EXPECTED_DT:
        return [f"unknown family {fam}"]
    dt, h0 = EXPECTED_DT[fam], NOMINAL_HEIGHT[fam]
    if meta.get("profile") != p:
        bad.append(f"program profile {meta.get('profile')!r} != {p}")
    if meta.get("config_sha") != cfg.sha() or meta.get("version") != cfg.version:
        bad.append("program matched config differs")
    if meta.get("manifest_sha256") != MANIFEST_SHA256:
        bad.append("program manifest sha256 differs from the sealed manifest")
    try:
        k = profile_knots(p, cfg, man)
        mk = meta.get("knots") or {}
        if not (np.array_equal(np.asarray(mk.get("speed"), np.float64), k[0])
                and np.array_equal(np.asarray(mk.get("height"), np.float64), k[1])):
            bad.append("program knots != manifest knots")
    except (V3Error, TypeError, ValueError) as e:
        return bad + [f"profile knots unavailable: {e}"]
    if not math.isclose(float(meta.get("control_dt", -1)), dt, rel_tol=1e-9):
        bad.append(f"control_dt {meta.get('control_dt')} != {dt}")
    if not math.isclose(float(meta.get("nominal_height", -1)), h0, rel_tol=1e-5):
        bad.append(f"nominal_height {meta.get('nominal_height')} != {h0}")
    h0 = float(meta.get("nominal_height", h0))
    n = int(prog.get("n_phases", -1))
    if n != len(cfg.phase_seconds):
        return bad + [f"n_phases {n}"]
    dur = np.asarray(prog["duration"][:n], np.float64)
    if not np.allclose(dur * dt, cfg.phase_seconds, atol=1e-6):
        bad.append("public phase durations differ")
    if not np.allclose(prog["speed"][:n], cfg.phase_speed, atol=1e-6):
        bad.append("public phase speeds differ")
    if not np.allclose(prog["height"][:n], np.asarray(cfg.phase_height_frac) * h0, atol=1e-5):
        bad.append("public phase heights differ")
    if not np.allclose(prog["heading"][:n], 0.0):
        bad.append("heading not 0")
    if not math.isclose(float(prog.get("sigma_height", -1)), cfg.sigma_height_frac * h0, rel_tol=1e-5):
        bad.append("sigma_height differs")
    if not math.isclose(float(prog.get("sigma_speed", -1)), cfg.sigma_speed, rel_tol=1e-6):
        bad.append("sigma_speed differs")
    w = dict(cfg.weights)
    if fam == "walker":
        w["heading"] = 0.0
    if {k_: float(v) for k_, v in (prog.get("weights") or {}).items()} != {k_: float(v) for k_, v in w.items()}:
        bad.append("reward weights differ")
    if not (math.isclose(int(prog.get("push_t", -1)) * dt, cfg.push_s, abs_tol=1e-6)
            and math.isclose(float(prog.get("push_mag", -1)), cfg.push_mag, abs_tol=1e-6)
            and math.isclose(float(prog.get("push_angle", -1)), cfg.push_angle, abs_tol=1e-6)):
        bad.append("common push differs")
    L = int(dur.sum())
    ts, th = profile_tables(p, L, h0, cfg, man)
    for name, want in (("private_speed", ts), ("private_height", th)):
        tab = prog.get(name)
        if tab is None or len(tab) != L or not np.allclose(tab, want, atol=1e-6):
            bad.append(f"{name} != the profile's table")
    try:
        if RewardProgram.from_json(prog).program_id != prog.get("program_id"):
            bad.append("program_id does not recompute")
    except Exception as e:  # noqa: BLE001
        bad.append(f"program unreadable: {e}")
    return bad


def check_program_obj(program, fam: str, p: int, cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> list[str]:
    return check_program_json(json.loads(json.dumps(program.to_json())), fam, p, cfg, man)


# ====================================================================== two-channel response (strict checker grid)

def checker():
    """scripts/check_matched_scale.py as a module (the strict checker; loaded once, shared via sys.modules)."""
    import importlib.util
    import sys

    CHK = sys.modules.get("check_matched_scale")
    if CHK is None:
        spec = importlib.util.spec_from_file_location(
            "check_matched_scale", Path(__file__).resolve().parents[2] / "scripts/check_matched_scale.py")
        CHK = importlib.util.module_from_spec(spec)
        sys.modules["check_matched_scale"] = CHK
        spec.loader.exec_module(CHK)
    return CHK


def response_from_trace(v: np.ndarray, z: np.ndarray, alive: np.ndarray, prog: dict, fam: str, g,
                        cfg: MatchedV3Config = DEFAULT) -> dict:
    """Both channels' residuals on the strict checker's common grid over the shared first ``g.window_s``.

    speed residual = forward speed - public command (m/s); height residual = z / h0 - public height / h0. Each is
    the mean over alive trials per bin (``check_matched_scale.residual_on_grid``); a bin is live only if it is live
    in BOTH channels. Per channel the live bins are centred and divided by the channel's spread, then the two are
    concatenated (speed bins, then height bins) over the same eligible bins: the two-channel response curve."""
    CHK = checker()
    dt = EXPECTED_DT[fam]
    n = int(round(g.window_s / dt))
    sched = M.schedule(prog, n)
    h0 = float(((prog.get("meta") or {}).get("matched") or {}).get("nominal_height", NOMINAL_HEIGHT[fam]))
    hpub = np.asarray(prog["height"], np.float64)[sched["phase"]] / h0
    s, elig = CHK.residual_on_grid(v, alive, sched["cmd"], dt, g, cfg.push_s)
    h, _ = CHK.residual_on_grid(np.asarray(z, np.float64) / h0, alive, hpub, dt, g, cfg.push_s)
    return _assemble(s, h, elig, cfg)


def intended_response(p: int, fam: str, g, cfg: MatchedV3Config = DEFAULT, man: dict | None = None) -> dict:
    """The intended private profile on the same grid (all trials alive)."""
    CHK = checker()
    dt = EXPECTED_DT[fam]
    n = int(round(g.window_s / dt))
    L = int(sum(int(round(s / dt)) for s in cfg.phase_seconds))
    c = profile_curves(p, (np.arange(n) % L) / L, cfg, man)
    ones = np.ones((n, 1), bool)
    zero = np.zeros(n)
    s, elig = CHK.residual_on_grid(c[0][:, None], ones, zero, dt, g, cfg.push_s)
    h, _ = CHK.residual_on_grid(c[1][:, None], ones, zero, dt, g, cfg.push_s)
    return _assemble(s, h, elig, cfg)


def _assemble(s: np.ndarray, h: np.ndarray, elig: np.ndarray, cfg: MatchedV3Config) -> dict:
    live = np.isfinite(s) & np.isfinite(h)
    s, h = np.where(live, s, np.nan), np.where(live, h, np.nan)
    out = {"live": live, "elig": elig, "raw": {"speed": s, "height": h}}
    curves, gains = [], {}
    for name, x, sp in (("speed", s, cfg.speed_spread), ("height", h, cfg.height_spread)):
        xl = x[live]
        mu = float(xl.mean()) if xl.size else 0.0
        gains[name] = float(xl.std() / sp) if xl.size > 1 else 0.0
        curves.append((x - mu) / sp)
    out["curve"] = np.concatenate(curves)
    out["gain"] = gains
    return out


def split_curve(curve: np.ndarray) -> dict[str, np.ndarray]:
    c = np.asarray(curve, np.float64)
    nb = len(c) // 2
    return {"speed": c[:nb], "height": c[nb:]}


def height_share(curve: np.ndarray) -> float:
    """Share of the normalised two-channel response variance carried by the height channel (live bins)."""
    sc = split_curve(curve)
    v = {k: float(np.nanvar(x)) if np.isfinite(x).sum() > 1 else 0.0 for k, x in sc.items()}
    tot = v["speed"] + v["height"]
    return v["height"] / tot if tot > 0 else float("nan")


def score_row(row: dict, cfg: MatchedV3Config, g, man: dict | None = None) -> None:
    """Strict-checker row scoring for v3 (``check_matched_scale.check_rows(score=...)``): the two-channel response,
    live cover, normalised gain (RMS of the per-channel gains) and the correlation with the intended profile."""
    if "_v" not in row:
        row.pop("_z", None)
        return
    CHK = checker()
    fam, p = row["family"], row["profile"]
    v, alive, prog = row.pop("_v"), row.pop("_alive"), row.pop("_prog")
    z = row.pop("_z", None)
    dt = EXPECTED_DT[fam]
    n = int(round(g.window_s / dt))
    if z is None or np.asarray(z).shape != np.asarray(v).shape:
        row["failures"]["incomplete_trace"] = ["speed_trace.npz has no z trace of the same shape (height channel)"]
        return
    got = response_from_trace(v, z, alive, prog, fam, g, cfg)
    want = intended_response(p, fam, g, cfg, man)
    n_elig = int(got["elig"].sum())
    cover = float(got["live"].sum() / max(n_elig, 1))
    gs, gh = got["gain"]["speed"], got["gain"]["height"]
    gain = float(math.sqrt((gs * gs + gh * gh) / 2.0))
    min_n = int(math.ceil(g.min_bin_cover * n_elig))
    own = CHK._corr_overlap(got["curve"], want["curve"], 2 * min_n)
    per = {c: CHK._corr_overlap(split_curve(got["curve"])[c], split_curve(want["curve"])[c], min_n) for c in CHANNELS}
    row.update(live_cover=cover, gain=gain, gain_speed=gs, gain_height=gh, intended_corr=own,
               intended_corr_speed=per["speed"], intended_corr_height=per["height"],
               height_share=height_share(got["curve"]), alive_frac_8s=float(np.asarray(alive)[:n].mean()),
               _curve=got["curve"])
    if cover < g.min_bin_cover:
        row["failures"]["insufficient_live"] = [f"live cover {cover:.2f} < {g.min_bin_cover}"]
    elif gain < g.collapse_gain:
        row["failures"]["collapsed"] = [f"two-channel gain {gain:.3f} < {g.collapse_gain} (speed {gs:.3f}, "
                                        f"height {gh:.3f})"]
    elif not (own > 0):
        row["failures"]["off_profile"] = [f"corr with own intended two-channel profile {own:.3f} <= 0"]


# ====================================================================== CPU feasibility of the height band

def _foot_geoms(m, family: str) -> list[int]:
    import mujoco

    names = [(g, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in range(m.ngeom)]
    if family == "ant":
        return [g for g, n in names if n.endswith("_foot")]
    return [g for g, n in names if n.startswith("foot_")]


def _grounded_pose(env, family: str, frac: float) -> tuple[np.ndarray, dict]:
    """A statically balanced, grounded pose with the torso at ``frac`` x h0 (kinematic search, no dynamics).
    Ant: hips 0, all ankles equal (inside their 30..70 deg range), feet on the floor. Walker: symmetric legs, feet
    flat on the floor, torso pitch searched in [-0.8, 0.8] rad (termination at 1.0), the pose whose whole-body
    centre of mass is closest (in x) to the feet."""
    import mujoco

    m, d, h0 = env.mj_model, mujoco.MjData(env.mj_model), float(env.nominal_height)
    feet = _foot_geoms(m, family)

    def bottom():
        return min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)

    if family == "ant":
        lo, hi = m.jnt_range[2]
        best = None
        for th in np.linspace(lo, hi, 2001):
            q = env.home_qpos.astype(np.float64).copy()
            q[7:] = 0.0
            q[8::2] = th
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            z = q[2] - bottom()
            if best is None or abs(z - frac * h0) < abs(best[1] - frac * h0):
                best = (th, z)
        q = env.home_qpos.astype(np.float64).copy()
        q[7:] = 0.0
        q[8::2] = best[0]
        q[2] = best[1]
        return q, {"ankle_rad": float(best[0]), "pose_height_frac": float(best[1] / h0), "com_offset_m": 0.0}
    z0 = float(m.body_pos[1][2])
    best = None
    for pt in np.linspace(-0.8, 0.8, 33):
        for a in np.linspace(-1.6, 0.0, 41):
            for b in np.linspace(-2.6, 0.0, 66):
                c = pt - a - b                    # rooty is about +y, leg joints about -y: foot parallel to the floor
                if not m.jnt_range[5][0] <= c <= m.jnt_range[5][1]:
                    continue
                q = np.zeros(m.nq)
                q[2], q[3:6], q[6:9] = pt, (a, b, c), (a, b, c)
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                zt = z0 - bottom()
                if abs(zt - frac * h0) > 0.005 * h0:
                    continue
                mujoco.mj_comPos(m, d)
                err = abs(d.subtree_com[1][0] - np.mean([d.geom_xpos[g][0] for g in feet]))
                if best is None or err < best[0]:
                    best = (err, q.copy(), zt)
    if best is None:
        raise V3Error(f"walker: no grounded pose at {frac} h0")
    err, q, zt = best
    q[1] = zt - z0
    return q, {"pitch_rad": float(q[2]), "hip_knee_ankle_rad": [float(x) for x in q[3:6]],
               "pose_height_frac": float(zt / h0), "com_offset_m": float(err)}


def height_feasibility(family: str, fracs=None, seconds: float = 3.0, kp: float = 2.0, kd: float = 0.1,
                       cfg: MatchedV3Config = DEFAULT) -> dict:
    """CPU check that every height target of the v3 band can be held by the body under its actuator limits: for each
    target a grounded, balanced pose (``_grounded_pose``) is held for ``seconds`` of native MuJoCo by a joint PD
    controller (ctrl = clip(kp (q* - q) - kd qdot, -1, 1), torque = gear x ctrl). Static feasibility only; dynamic
    tracking while walking is what the GPU pilot measures."""
    import mujoco

    lo = min(cfg.phase_height_frac) - cfg.height_bound
    hi = max(cfg.phase_height_frac) + cfg.height_bound
    fracs = [round(float(x), 6) for x in (np.linspace(lo, hi, 5) if fracs is None else fracs)]
    env = M.make_matched_env(family, 0)
    m, h0 = env.mj_model, float(env.nominal_height)
    aq = [m.jnt_qposadr[m.actuator_trnid[i][0]] for i in range(m.nu)]
    av = [m.jnt_dofadr[m.actuator_trnid[i][0]] for i in range(m.nu)]
    fam = env.fam
    out = []
    for f in fracs:
        q, info = _grounded_pose(env, family, f)
        d = mujoco.MjData(m)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        tgt = q[aq].copy()
        n = int(round(seconds / m.opt.timestep))
        zs, us = np.empty(n), np.empty(n)
        for t in range(n):
            u = kp * (tgt - d.qpos[aq]) - kd * d.qvel[av]
            us[t] = np.abs(u).max()
            d.ctrl[:] = np.clip(u, -1.0, 1.0)
            mujoco.mj_step(m, d)
            zs[t] = d.xpos[1][2] / h0
        tail = slice(int(2 * n / 3), n)
        held = float(zs[tail].mean())
        alive = bool(zs.min() > fam.min_height_frac and np.isfinite(zs).all())
        out.append(dict(info, target_frac=f, held_frac=held, min_frac=float(zs.min()), alive=alive,
                        median_abs_ctrl=float(np.median(us[tail])), held_within_0_03=bool(abs(held - f) <= 0.03)))
    return {"family": family, "nominal_height": h0, "termination_frac": fam.min_height_frac, "seconds": seconds,
            "controller": {"kp": kp, "kd": kd, "ctrl_limit": 1.0}, "targets": out,
            "feasible": all(r["alive"] and r["held_within_0_03"] and r["median_abs_ctrl"] < 1.0 for r in out)}


class TaskFamily:
    """The hooks ``train_matched_prospective`` / ``matched_prospective.verify_row`` / ``check_matched_scale`` /
    ``train_matched_independent.cmd_check`` read from a protocol whose task family is not matched-v1."""

    name = VERSION
    n_channels = len(CHANNELS)

    def __init__(self, cfg: MatchedV3Config = DEFAULT):
        self.cfg = cfg

    def make_env(self, family: str, body: int, zoo_manifest=None, impl: str = "jax"):
        return make_matched_env(family, body, zoo_manifest, impl=impl, cfg=self.cfg)

    def program(self, caps, profile: int):
        return matched_program(caps, profile, self.cfg)

    def check_program(self, program, family: str, profile: int) -> list[str]:
        return check_program_obj(program, family, profile, self.cfg)

    def check_program_json(self, prog: dict, family: str, profile: int, cfg=None) -> list[str]:
        return check_program_json(prog, family, profile, self.cfg)

    def score_row(self, row: dict, cfg, g) -> None:
        return score_row(row, self.cfg, g)


__all__ = ["CHANNELS", "DEFAULT", "EXPECTED_DT", "MANIFEST_PATH", "MANIFEST_SHA256", "MatchedV3Config",
           "NOMINAL_HEIGHT", "SPLITS", "TaskFamily", "V3Error", "admissible", "bounds_rationale", "build_manifest",
           "check_program_json", "generate_pool", "height_feasibility", "height_share", "intended_response", "load_manifest",
           "make_matched_env", "manifest_bytes", "manifest_problems", "matched_program", "profile_curves",
           "profile_knots", "profile_split", "profile_tables", "public_program", "response_from_trace", "root_split",
           "score_row", "split_curve", "split_of", "train_profiles", "verify_manifest"]
