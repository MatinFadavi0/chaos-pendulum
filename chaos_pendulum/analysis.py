"""Measuring the chaos. Pure NumPy, no pygame.

* ``separation`` / ``lyapunov``: how fast nearly identical pendulums drift apart. In a
  chaotic system the gap grows exponentially, ``d(t) ≈ d0·e^{λt}``, until it is as big as
  the motion itself; ``λ`` is the (largest) Lyapunov exponent.
* ``section_crossing``: the Poincaré section. Each time the inner arm swings through the
  bottom moving right, note where the outer arm is (``θ2``, ``ω2``). Regular motion leaves
  closed curves of dots; chaotic motion sprays them over an area.
"""

from __future__ import annotations

import math

import numpy as np

from chaos_pendulum.physics import Params, wrap_angle


def separation(state: np.ndarray, ref: int, p: Params) -> np.ndarray:
    """Phase-space distance of every pendulum in a batch from pendulum ``ref``.

    Angles are compared wrapped; angular velocities are weighted by ``sqrt(L/g)`` so that
    angles and velocities count about equally.
    """
    d = state - state[:, ref : ref + 1]
    weight = (0.5 * (p.L1 + p.L2)) / p.g
    return np.sqrt(wrap_angle(d[0]) ** 2 + wrap_angle(d[2]) ** 2 + (d[1] ** 2 + d[3] ** 2) * weight)


def spread(state: np.ndarray, ref: int, p: Params) -> float:
    """log10 of the median separation from the reference: one number for the swarm's spread."""
    d = np.delete(separation(state, ref, p), ref)
    return math.log10(max(float(np.median(d)), 1e-300))


def lyapunov(times, log_spread) -> tuple[float, float] | None:
    """Fit the exponential growth in a spread history; returns ``(λ per second, intercept)``.

    Only the straight part of the log plot counts: from a decade above where it started up
    to a decade below saturation (a gap of ~0.2 rad, when the swarm is visibly scattered).
    ``λ`` is in natural-log units, so the gap grows by ×e every ``1/λ`` seconds.
    """
    t = np.asarray(times, float)
    y = np.asarray(log_spread, float)
    if t.size < 10:
        return None
    use = (y > y[0] + 1.0) & (y < math.log10(0.2))
    if use.sum() < 10 or np.ptp(t[use]) < 0.3:
        return None
    slope, intercept = np.polyfit(t[use], y[use], 1)
    if slope <= 0:
        return None
    return float(slope * math.log(10.0)), float(intercept)


def section_crossing(before: np.ndarray, after: np.ndarray) -> tuple[float, float] | None:
    """``(θ2, ω2)`` where a pendulum crossed ``θ1 = 0`` moving right between two states, else None."""
    a = float(wrap_angle(before[0]))
    b = a + float(after[0] - before[0])  # same branch as a, so a step across ±π doesn't count
    if not (a < 0.0 <= b):
        return None
    f = -a / (b - a)
    theta2 = float(wrap_angle(before[2] + f * (after[2] - before[2])))
    omega2 = float(before[3] + f * (after[3] - before[3]))
    return theta2, omega2
