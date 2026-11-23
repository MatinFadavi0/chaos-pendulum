"""A chain of N pendulums, each hanging from the end of the one above. Pure NumPy, no pygame.

Every link is a massless rod of length ``l`` with a point mass ``m`` at its end; angles are
from the downward vertical, as in ``physics``. Lagrange's equations give, for each link i,

    Σ_j M_ij θ_j'' = −Σ_j l_i l_j μ_ij sin(θ_i − θ_j) ω_j² − g l_i μ_ii sin θ_i

with ``M_ij = l_i l_j μ_ij cos(θ_i − θ_j)`` and ``μ_ij`` the total mass at or below the lower
of links i and j (it is what link i has to drag along). That N×N system is solved at every
step, and RK4 integrates the result. With N = 2 it is exactly the double pendulum.
"""

from __future__ import annotations

import numpy as np


class Chain:
    """A chain of ``links`` equal links, ``length`` long in all, under gravity ``g``.

    ``state`` has shape ``(2, links)``: row 0 the angles, row 1 the angular velocities.
    """

    def __init__(self, links: int, length: float = 2.0, g: float = 9.81, mass: float = 1.0) -> None:
        self.links = links
        self.l = np.full(links, length / links)
        self.m = np.full(links, mass)
        self.g = g
        below = np.cumsum(self.m[::-1])[::-1]  # mass at or below each link
        self.mu = below[np.maximum.outer(np.arange(links), np.arange(links))]
        self.ll_mu = np.outer(self.l, self.l) * self.mu
        self.state = np.zeros((2, links))

    def derivatives(self, state: np.ndarray) -> np.ndarray:
        theta, omega = state
        diff = theta[:, None] - theta[None, :]
        mass_matrix = self.ll_mu * np.cos(diff)
        force = -(self.ll_mu * np.sin(diff)) @ (omega * omega) - self.g * self.l * np.diag(self.mu) * np.sin(theta)
        return np.array([omega, np.linalg.solve(mass_matrix, force)])

    def step(self, dt: float) -> None:
        """One RK4 step."""
        s = self.state
        k1 = self.derivatives(s)
        k2 = self.derivatives(s + 0.5 * dt * k1)
        k3 = self.derivatives(s + 0.5 * dt * k2)
        k4 = self.derivatives(s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)

    def joints(self, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)`` of the end of every link, pivot at the origin, y up."""
        theta = (self.state if state is None else state)[0]
        return np.cumsum(self.l * np.sin(theta)), -np.cumsum(self.l * np.cos(theta))

    def energy(self) -> float:
        theta, omega = self.state
        vx = np.cumsum(self.l * omega * np.cos(theta))
        vy = np.cumsum(self.l * omega * np.sin(theta))
        _, y = self.joints()
        return float(0.5 * np.sum(self.m * (vx * vx + vy * vy)) + self.g * np.sum(self.m * y))

    def energy_scale(self) -> float:
        """Depth of the potential well (all links hanging vs. all upright), for drift."""
        _, y = self.joints(np.zeros((2, self.links)))
        return float(2.0 * self.g * np.sum(self.m * -y))
