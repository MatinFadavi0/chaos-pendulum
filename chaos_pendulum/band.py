"""Pendulum band: three double pendulums, one for each part of the music.

The bass pendulum is big and heavy, so it swings slowly and lands hard; the treble one is
small and light, so it twitches fast; the mid one sits in between. Each one listens only to
its own band: how loud that band is sets how wild it swings, and the band's hits kick it
(kick drums the bass, snares and vocals the mids, hi-hats the treble). Pure NumPy, no pygame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chaos_pendulum import music, physics
from chaos_pendulum.music import MusicFrame
from chaos_pendulum.physics import Params


@dataclass(frozen=True)
class Voice:
    name: str
    hue: float  # colour of its tip and trail
    params: Params


VOICES = (
    Voice("bass", 0.97, Params(m1=2.0, m2=2.0, L1=1.25, L2=1.25)),
    Voice("mid", 0.13, Params()),
    Voice("treble", 0.53, Params(m1=0.5, m2=0.5, L1=0.65, L2=0.65)),
)
START_ANGLES = ((0.4, 0.7), (-0.5, 0.2), (0.3, -0.5))
LOUDNESS_GAIN = 1.3  # band envelopes average ~0.4–0.7 in a loud song; this makes them span the range


class Band:
    """The three pendulums, simulated together as one batch (one column each)."""

    def __init__(self, rng: np.random.Generator, dt: float = 1.0 / 240.0) -> None:
        self.rng = rng
        self.dt = dt
        # Physics works on batches, so the three sets of masses and lengths ride along as arrays.
        self.params = Params(*(np.array([getattr(v.params, f) for v in VOICES]) for f in ("m1", "m2", "L1", "L2", "g")))
        self.reset()

    def reset(self) -> None:
        theta1, theta2 = np.array(START_ANGLES).T
        self.state = physics.make_state(theta1, theta2)
        self.prev_state = self.state.copy()
        self.accumulator = 0.0

    def targets(self, frame: MusicFrame) -> np.ndarray:
        """How wild each pendulum should be (normalized energy), from its band's loudness."""
        loudness = np.clip(LOUDNESS_GAIN * np.array([frame.bass, frame.mid, frame.treble]), 0.0, 1.0)
        return music.QUIET_ENERGY + (music.LOUD_ENERGY - music.QUIET_ENERGY) * loudness

    def advance(self, frame: MusicFrame, sim_dt: float, max_steps: int = 64) -> list[np.ndarray]:
        """Drive with the music and step the physics ``sim_dt`` simulated seconds.

        Returns the state after each physics step, for the trails.
        """
        self.state = music.push(self.state, self.params, self.targets(frame), np.array(frame.hits), sim_dt, self.rng)
        self.accumulator += sim_dt
        steps = min(int(self.accumulator / self.dt), max_steps)
        self.accumulator = min(self.accumulator - steps * self.dt, self.dt)
        visited = []
        for _ in range(steps):
            self.prev_state = self.state
            self.state = physics.rk4_step(self.state, self.dt, self.params)
            visited.append(self.state)
        return visited

    def render_state(self) -> np.ndarray:
        """State interpolated between physics steps, for smooth motion."""
        return self.prev_state + (self.state - self.prev_state) * (self.accumulator / self.dt)
