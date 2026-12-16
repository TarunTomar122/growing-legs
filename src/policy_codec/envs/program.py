"""Non-parametric specialist reward programs: 3-5 phases, event-driven transitions.

A program is a finite-state machine. Each phase k carries *commands* that are exposed
causally through typed cue ports, and a *trigger* whose progress is also a cue:

  * locomotion (ant, hopper, walker, halfcheetah, swimmer): target speed along a
    commanded world heading, torso height; trigger = elapsed time or distance
    travelled along the commanded heading;
  * reach (arm): fingertip target position; trigger = elapsed time or *dwell* (the
    fingertip stayed within ``radius`` of the target for ``dwell`` consecutive steps).

The *coefficients* (term weights, gait-asymmetry sign, vertical-impulse preference,
stillness preference) and the scheduled *disturbance* (time, magnitude, direction of a
velocity impulse) are private to the program and never observed.

Two representations:
  * ``RewardProgram``: host-side record (JSON, program_id, sampler);
  * ``program_arrays(prog, xp)``: a pytree of arrays with a fixed structure for every
    family (``MAX_PHASES`` slots, phase mask, every weight key). Under JAX it is a
    *traced argument*, so one compiled trainer serves every program of a body.
Static facts about the body (task kind, yaw/height availability, target dimension)
live in ``TaskSpec`` and are compile-time constants.

``task_reset`` / ``task_step`` / ``cue_vector`` take an array module ``xp`` (numpy or
jax.numpy) so the MJX environment and the native-MuJoCo mirror share one definition.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..schema import PortSpec

MAX_PHASES = 5
# Locomotion weights (Day 1 order; the summation order is kept so rewards are unchanged).
WEIGHT_KEYS = ("healthy", "track", "heading", "height", "energy", "smooth", "lateral", "vertical")
REACH_WEIGHT_KEYS = ("healthy", "track", "energy", "smooth", "still")
ALL_WEIGHT_KEYS = WEIGHT_KEYS + ("still",)
TRIGGER_TIME, TRIGGER_DISTANCE, TRIGGER_DWELL = 0.0, 1.0, 2.0
TASK_KINDS = ("locomotion", "reach")


@dataclass(frozen=True)
class TaskSpec:
    """Compile-time facts about the body's task interface (hashable, never traced)."""

    kind: str = "locomotion"
    has_yaw: bool = False       # heading commands and heading-error cues are defined
    has_height: bool = True     # a torso-height command is defined (no for swimmer / arm)
    target_dim: int = 0         # reach: 2 (planar arm) or 3

    def weight_keys(self) -> tuple[str, ...]:
        return WEIGHT_KEYS if self.kind == "locomotion" else REACH_WEIGHT_KEYS


@dataclass(frozen=True)
class TaskCaps:
    """What the body supports, derived from G's root joint (never from the robot name)."""

    has_yaw: bool               # free / horizontal-planar root: heading commands are defined
    nominal_height: float       # torso height in the grounded home pose (m)
    speed_range: tuple[float, float]
    reverse_prob: float
    height_frac: tuple[float, float]
    phase_seconds: tuple[float, float]
    control_dt: float
    # Day-2 additions (defaults reproduce the Day-1 sampler bit for bit)
    kind: str = "locomotion"
    has_height: bool = True
    has_asym: bool = False      # planar legged: two declared limb groups (left/right, fore/hind)
    templates: tuple[str, ...] = ()   # empty: Day-1 generic sampler
    push_prob: float = 0.0      # probability that a program schedules a disturbance
    push_range: tuple[float, float] = (0.0, 0.0)   # impulse magnitude (m/s, or rad/s for reach)
    target_dim: int = 0
    reach: float = 0.0          # reach: summed link length (m)
    base: tuple[float, float, float] = (0.0, 0.0, 0.0)   # reach: base joint position (world)
    sigma_speed: float = 0.35   # speed tolerance of the tracking term (m/s)

    def spec(self) -> TaskSpec:
        return TaskSpec(self.kind, self.has_yaw, self.has_height, self.target_dim)


@dataclass
class RewardProgram:
    n_phases: int
    speed: np.ndarray           # (MAX_PHASES,) m/s along commanded heading
    heading: np.ndarray         # (MAX_PHASES,) world yaw (rad); zeros when not has_yaw
    height: np.ndarray          # (MAX_PHASES,) torso height target (m)
    trigger: np.ndarray         # (MAX_PHASES,) 0 = time, 1 = distance, 2 = dwell
    duration: np.ndarray        # (MAX_PHASES,) control steps (time trigger) / timeout
    distance: np.ndarray        # (MAX_PHASES,) metres (distance trigger)
    weights: dict[str, float]   # private coefficients
    lateral_sign: float         # private gait asymmetry preference
    has_yaw: bool
    sigma_speed: float = 0.35
    sigma_height: float = 0.08
    meta: dict = field(default_factory=dict)
    # Day-2 additions. Defaults are "absent" and keep Day-1 program ids unchanged.
    kind: str = "locomotion"
    has_height: bool = True
    target_dim: int = 0
    target: np.ndarray | None = None   # (MAX_PHASES, 3) fingertip targets (world, m)
    dwell: np.ndarray | None = None    # (MAX_PHASES,) dwell steps (dwell trigger)
    radius: float = 0.05               # dwell radius (m), observed through progress only
    sigma_target: float = 0.1
    push_t: int = -1                   # control step of the scheduled impulse; -1 = none
    push_mag: float = 0.0
    push_angle: float = 0.0
    # Opt-in private speed-offset table (matched pilot, ``policy_codec.matched``): one entry per
    # control step of the time-triggered program cycle, added to the tracking target only
    # (never to a cue). None (default) leaves program ids, arrays and rewards unchanged.
    private_speed: np.ndarray | None = None
    # Opt-in private torso-height offset table (metres; matched_v3, ``policy_codec.matched_v3``): one entry
    # per control step of the cycle, added to the height target only (never to a cue). None (default) leaves
    # program ids, arrays and rewards unchanged.
    private_height: np.ndarray | None = None

    def __post_init__(self):
        if self.target is None:
            self.target = np.zeros((MAX_PHASES, 3), np.float32)
        if self.dwell is None:
            self.dwell = np.ones(MAX_PHASES, np.float32)
        self.target = np.asarray(self.target, np.float32).reshape(MAX_PHASES, 3)
        self.dwell = np.asarray(self.dwell, np.float32)
        if self.private_speed is not None:
            self.private_speed = np.asarray(self.private_speed, np.float32).reshape(-1)
        if self.private_height is not None:
            self.private_height = np.asarray(self.private_height, np.float32).reshape(-1)

    @property
    def spec(self) -> TaskSpec:
        return TaskSpec(self.kind, self.has_yaw, self.has_height, self.target_dim)

    @property
    def phase_mask(self) -> np.ndarray:
        return (np.arange(MAX_PHASES) < self.n_phases).astype(np.float32)

    @property
    def program_id(self) -> str:
        h = hashlib.sha256()
        for a in (self.speed, self.heading, self.height, self.trigger, self.duration, self.distance):
            h.update(np.asarray(a, np.float64).tobytes())
        h.update(repr(sorted(self.weights.items())).encode())
        h.update(repr((self.n_phases, self.lateral_sign, self.has_yaw)).encode())
        if self.kind != "locomotion" or not self.has_height:
            h.update(repr((self.kind, self.has_height, self.target_dim, self.radius,
                           self.sigma_target)).encode())
            h.update(np.asarray(self.target, np.float64).tobytes())
            h.update(np.asarray(self.dwell, np.float64).tobytes())
        if self.push_t >= 0:
            h.update(repr((self.push_t, self.push_mag, self.push_angle)).encode())
        if self.private_speed is not None:
            h.update(b"private_speed")
            h.update(np.asarray(self.private_speed, np.float64).tobytes())
        if self.private_height is not None:
            h.update(b"private_height")
            h.update(np.asarray(self.private_height, np.float64).tobytes())
        return h.hexdigest()[:16]

    def to_json(self) -> dict:
        d = {k: np.asarray(getattr(self, k)).tolist() for k in
             ("speed", "heading", "height", "trigger", "duration", "distance", "target", "dwell")}
        d.update(n_phases=self.n_phases, weights=self.weights, lateral_sign=self.lateral_sign,
                 has_yaw=self.has_yaw, sigma_speed=self.sigma_speed,
                 sigma_height=self.sigma_height, program_id=self.program_id, meta=self.meta,
                 kind=self.kind, has_height=self.has_height, target_dim=self.target_dim,
                 radius=self.radius, sigma_target=self.sigma_target, push_t=self.push_t,
                 push_mag=self.push_mag, push_angle=self.push_angle)
        if self.private_speed is not None:
            d["private_speed"] = np.asarray(self.private_speed).tolist()
        if self.private_height is not None:
            d["private_height"] = np.asarray(self.private_height).tolist()
        return d

    @staticmethod
    def from_json(d: dict) -> "RewardProgram":
        arr = {k: np.asarray(d[k], np.float32) for k in
               ("speed", "heading", "height", "trigger", "duration", "distance")}
        extra = {k: np.asarray(d[k], np.float32) for k in ("target", "dwell") if k in d}
        for k, cast in (("kind", str), ("has_height", bool), ("target_dim", int), ("radius", float),
                        ("sigma_target", float), ("push_t", int), ("push_mag", float),
                        ("push_angle", float)):
            if k in d:
                extra[k] = cast(d[k])
        if d.get("private_speed") is not None:
            extra["private_speed"] = np.asarray(d["private_speed"], np.float32)
        if d.get("private_height") is not None:
            extra["private_height"] = np.asarray(d["private_height"], np.float32)
        return RewardProgram(n_phases=int(d["n_phases"]), weights=dict(d["weights"]),
                             lateral_sign=float(d["lateral_sign"]), has_yaw=bool(d["has_yaw"]),
                             sigma_speed=float(d["sigma_speed"]),
                             sigma_height=float(d["sigma_height"]), meta=d.get("meta", {}),
                             **arr, **extra)


# ---------------------------------------------------------------- samplers

def sample_program(rng: np.random.Generator, caps: TaskCaps) -> RewardProgram:
    if caps.kind == "reach":
        return _sample_reach(rng, caps)
    if caps.templates:
        return _sample_template(rng, caps)
    return _sample_generic(rng, caps)


def _sample_weights(rng: np.random.Generator, caps: TaskCaps) -> dict[str, float]:
    """Day-1 weight draws (order preserved). Absent capabilities get zero weight."""
    w = {
        "healthy": float(rng.uniform(0.5, 1.5)),
        "track": float(np.exp(rng.uniform(np.log(1.0), np.log(3.0)))),
        "heading": float(rng.uniform(0.3, 1.0)) if caps.has_yaw else 0.0,
        "height": float(rng.choice([0.0, rng.uniform(0.2, 1.0)])),
        "energy": float(np.exp(rng.uniform(np.log(0.02), np.log(0.5)))),
        "smooth": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
        "lateral": float(rng.choice([0.0, rng.uniform(0.1, 0.4)])) if (caps.has_yaw or caps.has_asym) else 0.0,
        "vertical": float(rng.uniform(-0.3, 0.3)),
    }
    if not caps.has_height:
        w["height"] = w["vertical"] = 0.0
    return w


def _empty(caps: TaskCaps):
    P = MAX_PHASES
    return (np.zeros(P, np.float32), np.zeros(P, np.float32),
            np.full(P, caps.nominal_height, np.float32), np.zeros(P, np.float32),
            np.ones(P, np.float32), np.ones(P, np.float32))


def _sample_generic(rng: np.random.Generator, caps: TaskCaps) -> RewardProgram:
    """The Day-1 sampler (ant, hopper): random speed / heading / height phases."""
    n = int(rng.integers(3, MAX_PHASES + 1))
    speed, heading, height, trigger, duration, distance = _empty(caps)
    yaw = 0.0
    lo, hi = caps.speed_range
    for k in range(n):
        s = rng.uniform(lo, hi)
        if rng.random() < caps.reverse_prob:
            s = -rng.uniform(0.2, 0.5) * hi
        elif rng.random() < 0.15:
            s = 0.0                                   # stand / hop in place
        speed[k] = s
        if caps.has_yaw:
            yaw = yaw + rng.choice([0.0, rng.uniform(-np.pi / 2, np.pi / 2)])
            heading[k] = (yaw + np.pi) % (2 * np.pi) - np.pi
        height[k] = caps.nominal_height * rng.uniform(*caps.height_frac)
        secs = rng.uniform(*caps.phase_seconds)
        steps = max(1.0, round(secs / caps.control_dt))
        if abs(s) > 0.2 and rng.random() < 0.4:
            trigger[k] = TRIGGER_DISTANCE
            distance[k] = abs(s) * secs
            duration[k] = 2.0 * steps               # timeout for distance phases
        else:
            duration[k] = steps
    w = _sample_weights(rng, caps)
    prog = RewardProgram(n, speed, heading, height, trigger, duration, distance, w,
                         lateral_sign=float(rng.choice([-1.0, 1.0])), has_yaw=caps.has_yaw,
                         sigma_height=0.1 * caps.nominal_height if caps.has_height else 1.0,
                         has_height=caps.has_height, sigma_speed=caps.sigma_speed,
                         meta={"template": "generic"})
    _maybe_push(rng, caps, prog)
    return prog


def _sample_template(rng: np.random.Generator, caps: TaskCaps) -> RewardProgram:
    """Skill templates for Day-2 locomotion families (walker, halfcheetah, swimmer).

    The template picks the phase *structure*; numbers are drawn inside the family's
    ranges. The template name goes to ``meta`` and never into the observation.
    """
    tpl = str(rng.choice(list(caps.templates)))
    speed, heading, height, trigger, duration, distance = _empty(caps)
    lo, hi = caps.speed_range
    h0 = caps.nominal_height
    hf = caps.height_frac
    n = int(rng.integers(3, MAX_PHASES + 1))
    yaw = float(rng.uniform(-np.pi, np.pi)) if caps.has_yaw else 0.0
    turn = float(rng.uniform(0.4, 1.0))
    for k in range(n):
        s = float(rng.uniform(lo, hi))
        hk = h0 * float(rng.uniform(*hf))
        if tpl == "stop_reverse":             # forward, stop, backward, stop, forward ...
            s = [s, 0.0, -rng.uniform(0.3, 0.6) * hi, 0.0, s][k]
        elif tpl == "accel_brake":            # rising speeds, final phase brakes to a stop
            s = lo + (hi - lo) * (k + 1) / n * float(rng.uniform(0.8, 1.0)) if k < n - 1 else 0.0
        elif tpl == "crouch":                 # moderate speed, alternating tall / crouched torso
            s = float(rng.uniform(lo, 0.5 * (lo + hi)))
            hk = h0 * (hf[1] if k % 2 == 0 else hf[0])
        elif tpl == "slalom":                 # alternating heading offsets around a base yaw
            heading[k] = yaw + (turn if k % 2 == 0 else -turn)
        elif tpl == "reverse":                # undulate backwards (negative speed) in some phases
            s = -s if k % 2 == 1 or rng.random() < 0.3 else s
        elif tpl == "speed_mod":              # speed changes, heading constant
            s = float(rng.uniform(lo, hi)) * (0.5 if k % 2 else 1.0)
        elif tpl == "heading_hold":           # turn to new headings and hold them
            yaw = yaw + float(rng.choice([0.0, rng.uniform(-np.pi / 2, np.pi / 2)]))
        # "speed_phases", "push_recovery", "asym_swing": generic speeds (below)
        speed[k] = s
        if caps.has_yaw and tpl != "slalom":
            heading[k] = yaw
        height[k] = hk if caps.has_height else h0
        secs = float(rng.uniform(*caps.phase_seconds))
        steps = max(1.0, round(secs / caps.control_dt))
        if abs(s) > 0.2 and (tpl in ("slalom", "accel_brake") or rng.random() < 0.3):
            trigger[k] = TRIGGER_DISTANCE
            distance[k] = abs(s) * secs
            duration[k] = 2.0 * steps
        else:
            duration[k] = steps
    if caps.has_yaw:
        heading[:] = (heading + np.pi) % (2 * np.pi) - np.pi
        heading[n:] = 0.0
    w = _sample_weights(rng, caps)
    if tpl == "crouch":
        w["height"] = float(rng.uniform(0.5, 1.5))
    if tpl == "asym_swing" and caps.has_asym:
        w["lateral"] = float(rng.uniform(0.3, 0.8))
    if tpl == "heading_hold":
        w["heading"] = float(rng.uniform(1.0, 2.0))
    prog = RewardProgram(n, speed, heading, height, trigger, duration, distance, w,
                         lateral_sign=float(rng.choice([-1.0, 1.0])), has_yaw=caps.has_yaw,
                         sigma_height=0.1 * h0 if caps.has_height else 1.0, has_height=caps.has_height,
                         sigma_speed=caps.sigma_speed, meta={"template": tpl})
    _maybe_push(rng, caps, prog, force=(tpl == "push_recovery"))
    return prog


def _sample_reach(rng: np.random.Generator, caps: TaskCaps) -> RewardProgram:
    """Arm: ordered waypoints, dwell, disturbance rejection."""
    tpl = str(rng.choice(list(caps.templates or ("waypoints", "dwell", "disturbance"))))
    n = int(rng.integers(3, MAX_PHASES + 1))
    P = MAX_PHASES
    trigger, duration = np.zeros(P, np.float32), np.ones(P, np.float32)
    dwell, target = np.ones(P, np.float32), np.zeros((P, 3), np.float32)
    base = np.asarray(caps.base, np.float64)
    for k in range(n):
        r = caps.reach * float(rng.uniform(0.3, 0.85))
        az = float(rng.uniform(-np.pi, np.pi))
        el = float(rng.uniform(-0.4, 0.9)) if caps.target_dim == 3 else 0.0
        target[k] = base + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        secs = float(rng.uniform(*caps.phase_seconds))
        steps = max(1.0, round(secs / caps.control_dt))
        if tpl == "waypoints" or (tpl == "dwell" and rng.random() < 0.7) or rng.random() < 0.5:
            trigger[k] = TRIGGER_DWELL
            hold = (rng.uniform(0.5, 1.5) if tpl == "dwell" else rng.uniform(0.1, 0.4)) / caps.control_dt
            dwell[k] = max(1.0, round(hold))
            duration[k] = steps + dwell[k]          # timeout
        else:
            duration[k] = steps
    w = {"healthy": float(rng.uniform(0.0, 0.5)),
         "track": float(np.exp(rng.uniform(np.log(1.0), np.log(3.0)))),
         "energy": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
         "smooth": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
         "still": float(rng.choice([0.0, rng.uniform(0.01, 0.1)])) if tpl != "dwell" else float(rng.uniform(0.05, 0.2))}
    z = np.zeros(P, np.float32)
    prog = RewardProgram(n, z.copy(), z.copy(), z.copy(), trigger, duration, np.ones(P, np.float32), w,
                         lateral_sign=1.0, has_yaw=False, has_height=False, kind="reach",
                         target_dim=caps.target_dim, target=target, dwell=dwell,
                         radius=float(rng.uniform(0.03, 0.06)) * max(caps.reach, 0.5),
                         sigma_target=float(rng.uniform(0.08, 0.15)) * max(caps.reach, 0.5),
                         sigma_height=1.0, meta={"template": tpl})
    _maybe_push(rng, caps, prog, force=(tpl == "disturbance"))
    return prog


def _maybe_push(rng: np.random.Generator, caps: TaskCaps, prog: RewardProgram, force: bool = False):
    """Schedule one velocity impulse 1-4 s after reset (private; repeats every episode)."""
    if caps.push_prob <= 0.0 and not force:
        return
    if not force and rng.random() >= caps.push_prob:
        return
    prog.push_t = int(round(rng.uniform(1.0, 4.0) / caps.control_dt))
    lo, hi = caps.push_range if caps.push_range[1] > 0 else (0.5, 1.0)
    prog.push_mag = float(rng.uniform(lo, hi))
    prog.push_angle = float(rng.uniform(-np.pi, np.pi))


# ---------------------------------------------------------------- cue ports

def cue_ports(spec: TaskSpec | bool) -> list[PortSpec]:
    """Typed cue ports. ``cue_ports(True/False)`` = Day-1 locomotion cues with/without yaw."""
    if isinstance(spec, (bool, np.bool_)):
        spec = TaskSpec("locomotion", bool(spec), True, 0)
    if spec.kind == "reach":
        ports = []
        for name, q in (("cmd.target", "cmd_target"), ("cmd.target_err", "cmd_target_err")):
            for ax in range(spec.target_dim):
                ports.append(PortSpec(f"{name}.{'xyz'[ax]}", "obs", q, "task", "program", "world", ax,
                                      is_global=True, units="m", address=("cue", len(ports))))
        ports.append(PortSpec("phase.progress", "obs", "phase_progress", "task", "program", "world", 0,
                              bounds=(0.0, 1.0), is_global=True, address=("cue", len(ports))))
        return ports
    ports = [PortSpec("cmd.speed", "obs", "cmd_speed", "task", "program", "heading", 0,
                      is_global=True, units="m/s", address=("cue", 0))]
    if spec.has_yaw:
        ports += [PortSpec("cmd.heading.sin", "obs", "cmd_heading", "task", "program", "body", 0,
                           bounds=(-1.0, 1.0), is_global=True, address=("cue", 1)),
                  PortSpec("cmd.heading.cos", "obs", "cmd_heading", "task", "program", "body", 1,
                           bounds=(-1.0, 1.0), is_global=True, address=("cue", 2))]
    if spec.has_height:
        ports += [PortSpec("cmd.height", "obs", "cmd_height", "task", "program", "world", 2,
                           is_global=True, units="m", address=("cue", len(ports)))]
    ports += [PortSpec("phase.progress", "obs", "phase_progress", "task", "program", "world", 0,
                       bounds=(0.0, 1.0), is_global=True, address=("cue", len(ports)))]
    return ports


# ---------------------------------------------------------------- shared task logic

def task_reset(xy, act_dim: int, xp) -> dict:
    return {"phase": xp.zeros((), dtype=xp.int32), "t_phase": xp.zeros(()), "t": xp.zeros(()),
            "origin": xp.asarray(xy, dtype=xp.float32) * 1.0, "hold": xp.zeros(()),
            "prev_action": xp.zeros((act_dim,), dtype=xp.float32)}


def _target_err(kin, prog, k, spec, xp):
    d = spec.target_dim
    return prog["target"][k][:d] - kin["tip"][:d]


def _progress(ts, kin, prog, xp):
    k = ts["phase"]
    xy = kin["xy"]
    hd = prog["heading"][k]
    disp = (xy[0] - ts["origin"][0]) * xp.cos(hd) + (xy[1] - ts["origin"][1]) * xp.sin(hd)
    p_dist = disp * xp.sign(prog["speed"][k] + 1e-6) / prog["distance"][k]
    p_time = ts["t_phase"] / prog["duration"][k]
    p_hold = ts["hold"] / prog["dwell"][k]
    trig = prog["trigger"][k]
    p = xp.where(trig > 1.5, p_hold, xp.where(trig > 0.5, p_dist, p_time))
    return xp.clip(p, 0.0, 1.0), p_time


def cue_vector(ts, kin, prog, xp, spec: TaskSpec):
    k = ts["phase"]
    prog_frac, _ = _progress(ts, kin, prog, xp)
    if spec.kind == "reach":
        d = spec.target_dim
        cues = list(prog["target"][k][:d]) + list(_target_err(kin, prog, k, spec, xp)) + [prog_frac]
        return xp.stack([xp.asarray(c, dtype=xp.float32) for c in cues])
    cues = [prog["speed"][k]]
    if spec.has_yaw:
        err = prog["heading"][k] - kin["yaw"]
        cues += [xp.sin(err), xp.cos(err)]
    if spec.has_height:
        cues += [prog["height"][k]]
    cues += [prog_frac]
    return xp.stack([xp.asarray(c, dtype=xp.float32) for c in cues])


def _terms(ts, kin, action, prog, xp, spec: TaskSpec):
    k = ts["phase"]
    common = {"energy": -xp.mean(xp.square(action)),
              "smooth": -xp.mean(xp.square(action - ts["prev_action"])),
              "healthy": xp.ones(())}
    if spec.kind == "reach":
        err = _target_err(kin, prog, k, spec, xp)
        d2 = xp.sum(xp.square(err))
        near = (d2 < xp.square(prog["radius"])).astype(xp.float32)
        return dict(common, track=xp.exp(-d2 / xp.square(prog["sigma_target"])),
                    still=-near * xp.mean(xp.clip(xp.square(kin["qv"]), 0.0, 100.0))), near
    hd = prog["heading"][k]
    vx, vy = kin["vxy"][0], kin["vxy"][1]
    v_fwd = vx * xp.cos(hd) + vy * xp.sin(hd)
    v_lat = -vx * xp.sin(hd) + vy * xp.cos(hd)
    v_target = prog["speed"][k]
    if "private_speed" in prog:   # opt-in (matched pilot); absent from default program trees
        v_target = v_target + private_speed_offset(ts, prog, xp)
    # gait-asymmetry signal: lateral velocity (yaw bodies) or limb-group height difference (m -> x5)
    style = v_lat if spec.has_yaw else 5.0 * kin["asym"]
    h_target = prog["height"][k]
    if "private_height" in prog:  # opt-in (matched_v3); absent from default and matched-v1 program trees
        h_target = h_target + private_height_offset(ts, prog, xp)
    terms = dict(common,
                 track=xp.exp(-xp.square((v_fwd - v_target) / prog["sigma_speed"])),
                 heading=xp.cos(hd - kin["yaw"]) if spec.has_yaw else xp.zeros(()),
                 height=(xp.exp(-xp.square((kin["z"] - h_target) / prog["sigma_height"]))
                         if spec.has_height else xp.zeros(())),
                 lateral=xp.clip(style * prog["lateral_sign"], -1.0, 1.0),
                 vertical=xp.clip(xp.abs(kin["vz"]), 0.0, 2.0))
    return terms, None


def private_speed_offset(ts, prog, xp):
    """Private speed offset at the current step: ``table[t mod len(table)]`` (reward only)."""
    table = prog["private_speed"]
    n = table.shape[0]
    idx = xp.mod(xp.asarray(ts["t"]), n).astype(xp.int32)
    return table[idx]


def private_height_offset(ts, prog, xp):
    """Private torso-height offset (m) at the current step: ``table[t mod len(table)]`` (reward only)."""
    table = prog["private_height"]
    n = table.shape[0]
    idx = xp.mod(xp.asarray(ts["t"]), n).astype(xp.int32)
    return table[idx]


def task_step(ts, kin, action, prog, xp, spec: TaskSpec):
    """Reward for the current phase command, then advance the phase machine."""
    w = prog["weights"]
    k = ts["phase"]
    terms, near = _terms(ts, kin, action, prog, xp, spec)
    reward = sum(w[key] * terms[key] for key in spec.weight_keys())
    nts = dict(ts, t_phase=ts["t_phase"] + 1.0, t=ts["t"] + 1.0,
               prev_action=xp.asarray(action, dtype=xp.float32))
    if near is not None:
        nts["hold"] = xp.where(near > 0, ts["hold"] + 1.0, 0.0)
    prog_frac, p_time = _progress(nts, kin, prog, xp)
    advance = (prog_frac >= 1.0) | (p_time >= 1.0)
    nts["phase"] = xp.where(advance, (k + 1) % prog["n_phases"], k).astype(xp.int32)
    nts["t_phase"] = xp.where(advance, 0.0, nts["t_phase"])
    nts["hold"] = xp.where(advance, 0.0, nts["hold"])
    nts["origin"] = xp.where(advance, xp.asarray(kin["xy"], dtype=xp.float32), ts["origin"])
    return nts, reward, terms


def program_arrays(prog: RewardProgram, xp) -> dict:
    """Fixed-structure pytree of arrays (same leaves and shapes for every program)."""
    f32 = lambda a: xp.asarray(np.asarray(a, np.float32))  # noqa: E731
    tree = {"speed": f32(prog.speed), "heading": f32(prog.heading), "height": f32(prog.height),
            "trigger": f32(prog.trigger), "duration": f32(prog.duration),
            "distance": f32(prog.distance), "target": f32(prog.target), "dwell": f32(prog.dwell),
            "phase_mask": f32(prog.phase_mask),
            "n_phases": xp.asarray(np.int32(prog.n_phases)),
            "weights": {k: f32(prog.weights.get(k, 0.0)) for k in ALL_WEIGHT_KEYS},
            "lateral_sign": f32(prog.lateral_sign), "sigma_speed": f32(prog.sigma_speed),
            "sigma_height": f32(prog.sigma_height), "sigma_target": f32(prog.sigma_target),
            "radius": f32(prog.radius), "push_t": f32(prog.push_t), "push_mag": f32(prog.push_mag),
            "push_angle": f32(prog.push_angle)}
    if prog.private_speed is not None:   # opt-in leaf: only programs that carry a private table
        tree["private_speed"] = f32(prog.private_speed)
    if prog.private_height is not None:  # opt-in leaf (matched_v3)
        tree["private_height"] = f32(prog.private_height)
    return tree


def stack_programs(progs: list[RewardProgram]) -> dict:
    """Stack several programs into one pytree with a leading axis (numpy)."""
    trees = [program_arrays(p, np) for p in progs]
    import jax

    return jax.tree.map(lambda *xs: np.stack(xs), *trees)
