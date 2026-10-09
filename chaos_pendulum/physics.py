"""Double pendulum physics: equations of motion, RK4 integration, energy, kinematics.

Pure NumPy, no pygame. Every function works on a single pendulum or on any batch.
A state is an array of shape ``(4, *batch)`` whose rows are ``θ1, ω1, θ2, ω2``:
angles are measured from the downward vertical (counter-clockwise positive) and are
never wrapped, so ``|θ| > π`` means that arm has gone over the top.

Cartesian coordinates use the pivot as origin with ``y`` pointing up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    m1: float = 1.0
    m2: float = 1.0
    L1: float = 1.0
    L2: float = 1.0
    g: float = 9.81


def make_state(theta1, theta2, omega1=0.0, omega2=0.0) -> np.ndarray:
    """Stack angles and angular velocities (scalars or broadcastable arrays) into a state."""
    return np.array(np.broadcast_arrays(theta1, omega1, theta2, omega2), dtype=np.float64)


def derivatives(state: np.ndarray, p: Params) -> np.ndarray:
    """Time derivative ``(ω1, θ1'', ω2, θ2'')`` of a state."""
    th1, w1, th2, w2 = state
    m1, m2, L1, L2, g = p.m1, p.m2, p.L1, p.L2, p.g
    delta = th1 - th2
    sin_d = np.sin(delta)
    cos_d = np.cos(delta)
    w1_sq = w1 * w1
    w2_sq = w2 * w2
    # D = 2·m1 + m2 − m2·cos(2Δ), using cos(2Δ) = 2·cos²Δ − 1 to save a trig call.
    den = 2.0 * m1 + 2.0 * m2 - 2.0 * m2 * cos_d * cos_d

    out = np.empty_like(state)
    out[0] = w1
    out[1] = (
        -g * (2.0 * m1 + m2) * np.sin(th1)
        - m2 * g * np.sin(th1 - 2.0 * th2)
        - 2.0 * sin_d * m2 * (w2_sq * L2 + w1_sq * L1 * cos_d)
    ) / (L1 * den)
    out[2] = w2
    out[3] = (
        2.0 * sin_d * (w1_sq * L1 * (m1 + m2) + g * (m1 + m2) * np.cos(th1) + w2_sq * L2 * m2 * cos_d)
    ) / (L2 * den)
    return out


def rk4_step(state: np.ndarray, dt: float, p: Params) -> np.ndarray:
    """Advance a state by one classic 4th-order Runge-Kutta step."""
    k1 = derivatives(state, p)
    k2 = derivatives(state + (0.5 * dt) * k1, p)
    k3 = derivatives(state + (0.5 * dt) * k2, p)
    k4 = derivatives(state + dt * k3, p)
    return state + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)


def simulate(state: np.ndarray, dt: float, steps: int, p: Params) -> np.ndarray:
    """Advance a state by ``steps`` RK4 steps of size ``dt``."""
    for _ in range(steps):
        state = rk4_step(state, dt, p)
    return state


def energy(state: np.ndarray, p: Params) -> np.ndarray:
    """Total mechanical energy (kinetic + potential, zero potential at the pivot)."""
    th1, w1, th2, w2 = state
    m1, m2, L1, L2, g = p.m1, p.m2, p.L1, p.L2, p.g
    v1_sq = (L1 * w1) ** 2
    v2_sq = v1_sq + (L2 * w2) ** 2 + 2.0 * L1 * L2 * w1 * w2 * np.cos(th1 - th2)
    kinetic = 0.5 * m1 * v1_sq + 0.5 * m2 * v2_sq
    potential = -(m1 + m2) * g * L1 * np.cos(th1) - m2 * g * L2 * np.cos(th2)
    return kinetic + potential


def energy_scale(p: Params) -> float:
    """Depth of the potential well; a natural yardstick for energy drift."""
    return (p.m1 + p.m2) * p.g * p.L1 + p.m2 * p.g * p.L2


def flip_energy_threshold(p: Params) -> float:
    """Lowest total energy at which either arm can possibly reach the upright position.

    Below this, conservation of energy forbids a flip, whatever the initial state.
    """
    arm1_up = (p.m1 + p.m2) * p.g * p.L1 - p.m2 * p.g * p.L2  # θ1 = π, θ2 = 0
    arm2_up = -(p.m1 + p.m2) * p.g * p.L1 + p.m2 * p.g * p.L2  # θ1 = 0, θ2 = π
    return min(arm1_up, arm2_up)


def positions(state: np.ndarray, p: Params):
    """Bob positions ``(x1, y1, x2, y2)`` relative to the pivot, y up."""
    th1, _, th2, _ = state
    x1 = p.L1 * np.sin(th1)
    y1 = -p.L1 * np.cos(th1)
    return x1, y1, x1 + p.L2 * np.sin(th2), y1 - p.L2 * np.cos(th2)


def tip_velocity(state: np.ndarray, p: Params):
    """Velocity ``(vx, vy)`` of the second bob."""
    th1, w1, th2, w2 = state
    vx = p.L1 * w1 * np.cos(th1) + p.L2 * w2 * np.cos(th2)
    vy = p.L1 * w1 * np.sin(th1) + p.L2 * w2 * np.sin(th2)
    return vx, vy


def wrap_angle(a):
    """Wrap an angle (or array of angles) into ``[-π, π)``."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def angle_of(x, y, near: float = 0.0) -> float:
    """Angle from the downward vertical of the point ``(x, y)``, unwrapped to lie near ``near``."""
    a = float(np.arctan2(x, -y))
    return near + float(wrap_angle(a - near))


def solve_tip_ik(x: float, y: float, p: Params, theta1_hint: float, theta2_hint: float):
    """Angles ``(θ1, θ2)`` that put the second bob at ``(x, y)``, or as close as the arms reach.

    Of the two elbow solutions, picks the one nearest ``theta1_hint`` so dragging is
    continuous, and returns both angles unwrapped near their hints.
    """
    dist = float(np.hypot(x, y))
    lo = abs(p.L1 - p.L2) + 1e-9
    hi = p.L1 + p.L2 - 1e-9
    d = min(max(dist, lo), hi)
    phi = float(np.arctan2(x, -y)) if dist > 1e-12 else theta1_hint
    cos_a = (p.L1**2 + d**2 - p.L2**2) / (2.0 * p.L1 * d)
    alpha = float(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    # Clamped target: same direction as requested, at a reachable distance.
    tx, ty = d * np.sin(phi), -d * np.cos(phi)

    best = None
    for th1 in (phi + alpha, phi - alpha):
        th1 = angle_of(np.sin(th1), -np.cos(th1), near=theta1_hint)
        bx, by = p.L1 * np.sin(th1), -p.L1 * np.cos(th1)
        th2 = angle_of(tx - bx, ty - by, near=theta2_hint)
        cost = abs(th1 - theta1_hint)
        if best is None or cost < best[0]:
            best = (cost, th1, th2)
    return best[1], best[2]
